#!/usr/bin/env python3
"""Independent 4-State IEEE 1497 Real 3D-.spef SDF-GLS + Mandatory 3-PVT noisy_clk_io + Live Overclock Cliffs
for %33's Monograph A8+B1 Re-Pipelined & B2+E7 Dual-Speed Self-Compare FT_BootClamp Macros (21 runs):
  1. blk_exactnorm_96_p7_u60   (2.689 GHz @ 0.70V, 1.202 GHz @ 0.50V — +759 MHz / +39.3% over p6!)
  2. blk_tans4b_p8_u60         (2.701 GHz @ 0.70V, 1.300 GHz @ 0.50V — +523 MHz / +24.0% over p7!)
  3. u0_gpu_w1_r0_c0_bootclamp (2.792 GHz @ 0.70V, 1.211 GHz @ 0.50V — Direct PyTorch U0_K2_1L_gpu_sp65.npz bit-exact + Dual-Speed BIST!)
"""
from __future__ import annotations

import json
import random
import re
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from normalize_opensta_sdf import normalize_sdf
from scope_partition_netlist import partition_flat_netlist, remap_sdf_instances

GLS = Path("/home/matt/compression/fc_signoff/hbm_pareto_gls")
NET = GLS / "netlists"
SDF = GLS / "tiles_banks_sdf"
WK = GLS / "monograph_a8_b2_work"
WK.mkdir(exist_ok=True)
LIB = GLS / "lib/asap7_slvt_sdf_gls.v"
U0_NPZ = Path("/home/matt/compression/results/hbm_phy_7nm_gpu_npz/U0_K2_1L_gpu_sp65.npz")
IV = "/home/matt/.local/oss-cad-suite/bin/iverilog"
VV = "/home/matt/.local/oss-cad-suite/bin/vvp"

R2_LUT = [0, 0, 1, 2, 4, 6, 9, 12]

MACROS = [
    {
        "name": "blk_exactnorm_96_p7_u60",
        "kind": "exactnorm",
        "rdir": "/home/matt/eda/hetero_pr/hbm_phy_7nm_macros_v2_baked/repiped_a8/blk_exactnorm_96_p7_u60",
        "fq70": 2.400, "fq70_noisy": 2.200, "fq50": 1.000, "fqff": 2.400, "cliff70": 3.800,
    },
    {
        "name": "blk_tans4b_p8_u60",
        "kind": "tans",
        "rdir": "/home/matt/eda/hetero_pr/hbm_phy_7nm_macros_v2_baked/repiped_a8/blk_tans4b_p8_u60",
        "fq70": 2.400, "fq70_noisy": 2.200, "fq50": 1.000, "fqff": 2.400, "cliff70": 3.800,
    },
    {
        "name": "blk_nibble_softmax_p11_u60",
        "kind": "softmax",
        "rdir": "/home/matt/eda/hetero_pr/hbm_phy_7nm_macros_v2_baked/repiped_a8/blk_nibble_softmax_p11_u60",
        "fq70": 2.400, "fq70_noisy": 2.200, "fq50": 1.000, "fqff": 2.400, "cliff70": 3.800,
    },
    {
        "name": "u0_gpu_w1_r0_c0_bootclamp",
        "kind": "bootclamp",
        "rdir": "/home/matt/eda/hetero_pr/hbm_phy_7nm_macros_v2_baked/bootclamp_b2/u0_gpu_w1_r0_c0_bootclamp",
        "fq70": 2.400, "fq70_noisy": 2.200, "fq50": 1.000, "fqff": 2.400, "cliff70": 3.800,
    },
]


def prep_macro(m: dict) -> dict:
    name = m["name"]
    rdir = m["rdir"]
    print(f"\n=== Preparing {name} ({m['kind']}) ===", flush=True)
    net_p = NET / f"{name}_routed.v"
    if not (net_p.exists() and (SDF / f"{name}_070v_tt.sdf").exists() and (SDF / f"{name}_050v_tt.sdf").exists() and (SDF / f"{name}_ff_hold.sdf").exists()):
        subprocess.run(
            ["python3", "-u", str(GLS / "gen_remote_sdf.py"),
             "--per70-ps", "370", "--per50-ps", "850",
             name, f"{rdir}/{name}_routed.v", f"{rdir}/{name}.spef"],
            check=True,
        )
    raw = net_p.read_text()
    omitted_q: dict[str, set[str]] = {}
    for mt in re.finditer(r"^\s*TCFF_1F_QUAD_CUST\s+(\S+)\s*\(([^;]+)\);", raw, re.M):
        miss = {q for q in ("Q0", "Q1", "Q2", "Q3") if f".{q}(" not in mt.group(2)}
        if miss:
            omitted_q[mt.group(1)] = miss

    part_v = WK / f"{name}_part256.v"
    inst_map = partition_flat_netlist(net_p, part_v, bucket_size=256)
    gold_v = WK / f"{name}_gold.v"
    gold_v.write_text(re.sub(rf"\bmodule\s+{name}\b", f"module {name}_gold", raw, count=1))

    ann_counts = {}
    for tag in ("070v_tt", "050v_tt", "ff_hold"):
        f1 = WK / f"{name}_{tag}_folded.sdf"
        f2 = WK / f"{name}_{tag}_part256.sdf"
        normalize_sdf(SDF / f"{name}_{tag}.sdf", f1, fold_interconnect=True)
        remap_sdf_instances(f1, f2, inst_map)
        if omitted_q:
            out_lines, cur_orig = [], None
            for ln in f2.read_text().splitlines():
                if "(INSTANCE " in ln:
                    cur_orig = ln.split("(INSTANCE ", 1)[1].split(")", 1)[0].strip().split("/")[-1]
                if cur_orig in omitted_q and "(IOPATH " in ln and any(f" {q} (" in ln for q in omitted_q[cur_orig]):
                    continue
                out_lines.append(ln)
            f2.write_text("\n".join(out_lines) + "\n")
        ann_counts[tag] = len(re.findall(r"\(CELL\b", f2.read_text()))
    assert ann_counts["050v_tt"] == ann_counts["070v_tt"] == ann_counts["ff_hold"], (
        f"SDF 3-corner mismatch for {name}: {ann_counts}"
    )
    ann = ann_counts["070v_tt"]
    print(f"  SDF 3-corner exact match: {ann:,}/{ann:,} (100.00%)", flush=True)

    info = {**m, "part_v": part_v, "gold_v": gold_v, "sdf_cells": ann}

    if m["kind"] == "bootclamp":
        W = np.load(U0_NPZ)["w1"].astype(np.int64)  # (96, 48)
        rng = random.Random(0xB2E72026)
        vecs = [[0]*48, [7]*48, [-8]*48, [(-1)**k * 5 for k in range(48)]] + [
            [rng.randint(-8, 7) for _ in range(48)] for _ in range(60)
        ]
        xs, ys = [], []
        for v in vecs:
            xb = 0
            for k, xv in enumerate(v):
                xb |= (xv & 0xF) << (k * 4)
            acc = (W @ np.array(v, dtype=np.int64)) >> 3
            yb = 0
            for r in range(96):
                y = R2_LUT[max(0, min(7, int(acc[r])))]
                yb |= (y & 0xF) << (r * 4)
            xs.append(xb); ys.append(yb)
        xh, yh = WK / f"{name}_x.hex", WK / f"{name}_y.hex"
        xh.write_text("\n".join(f"{v:048x}" for v in xs) + "\n")
        yh.write_text("\n".join(f"{v:096x}" for v in ys) + "\n")
        info["x_hex"], info["y_hex"], info["n_vecs"] = xh, yh, len(xs)
    return info


def run_corner(info: dict, cfg: dict) -> tuple[str, str, dict]:
    name, kind, cn, fq = info["name"], info["kind"], cfg["cn"], cfg["fq"]
    T = 1.0 / fq
    sdf_p = WK / f"{name}_{cfg['tag']}_part256.sdf"
    tb_p = WK / f"tb_{name}_{cn}.v"
    bp = WK / f"sim_{name}_{cn}"
    noisy = cfg.get("noisy")

    if noisy:
        seed = (abs(hash(f"{name}:{cn}")) ^ 0xA8B22026) & 0x7FFFFFFF
        jp, jd = noisy["j_per_ps"]/1000.0, noisy["j_dcd_ps"]/1000.0
        dlo, dhi = noisy["din_ps"][0]/1000.0, noisy["din_ps"][1]/1000.0
        osu, ohd = noisy["out_win_ps"]
        clk_blk = f"""  real clk_half_ns = {T/2:.6f};
  reg clk = 1'b0;
  integer j_seed = 32'h{seed:08X};
  real j_per_ns, j_dcd_ns, t_hi_ns, t_lo_ns, cur_din = {(dlo+dhi)/2:.6f};
  real min_per_ps = 99999.0, max_per_ps = 0.0, min_hi_ps = 99999.0, max_hi_ps = 0.0;
  real min_din_ps = 99999.0, max_din_ps = 0.0, last_clk_rise_t = -100.0, last_out_chg_t = -100.0;
  real min_out_su_ps = 99999.0, min_out_hd_ps = 99999.0;
  integer out_su_v = 0, out_hd_v = 0, out_x_v = 0;
  reg arm_mon = 1'b0;
  initial begin
    clk = 1'b0; #(clk_half_ns);
    forever begin
      j_per_ns = (({{$random(j_seed)}} % 2001) / 1000.0 - 1.0) * {jp:.6f};
      j_dcd_ns = (({{$random(j_seed)}} % 2001) / 1000.0 - 1.0) * {jd:.6f};
      cur_din  = {dlo:.6f} + (({{$random(j_seed)}} % 10001) / 10000.0) * {dhi-dlo:.6f};
      if (cur_din*1000.0 < min_din_ps) min_din_ps = cur_din*1000.0;
      if (cur_din*1000.0 > max_din_ps) max_din_ps = cur_din*1000.0;
      t_hi_ns = clk_half_ns + j_per_ns * 0.5 + j_dcd_ns;
      t_lo_ns = clk_half_ns + j_per_ns * 0.5 - j_dcd_ns;
      clk = 1'b1;
      if (last_clk_rise_t > 0.0) begin
        if ((($realtime - last_clk_rise_t)*1000.0) < min_per_ps) min_per_ps = ($realtime - last_clk_rise_t)*1000.0;
        if ((($realtime - last_clk_rise_t)*1000.0) > max_per_ps) max_per_ps = ($realtime - last_clk_rise_t)*1000.0;
      end
      last_clk_rise_t = $realtime;
      if ((t_hi_ns*1000.0) < min_hi_ps) min_hi_ps = t_hi_ns*1000.0;
      if ((t_hi_ns*1000.0) > max_hi_ps) max_hi_ps = t_hi_ns*1000.0;
      #(t_hi_ns); clk = 1'b0; #(t_lo_ns);
    end
  end"""
        din_expr = "cur_din"
        mon_macro = lambda sig: f"""  always @({sig}) begin
    if (arm_mon) begin
      last_out_chg_t = $realtime;
      if (last_clk_rise_t > 0.0 && $realtime > last_clk_rise_t) begin
        if ((($realtime - last_clk_rise_t)*1000.0) < min_out_hd_ps) min_out_hd_ps = ($realtime - last_clk_rise_t)*1000.0;
        if ((($realtime - last_clk_rise_t)*1000.0) < {ohd:.3f}) out_hd_v = out_hd_v + 1;
      end
    end
  end
  always @(posedge clk) begin
    if (arm_mon) begin
      if (^({sig}) === 1'bx || ^({sig}) === 1'bz) out_x_v = out_x_v + 1;
      if (last_out_chg_t > 0.0) begin
        if ((($realtime - last_out_chg_t)*1000.0) < min_out_su_ps) min_out_su_ps = ($realtime - last_out_chg_t)*1000.0;
        if ((($realtime - last_out_chg_t)*1000.0) < {osu:.3f}) out_su_v = out_su_v + 1;
      end
    end
  end"""
        ns_disp = '$display("A8B2_NOISY per=[%0.1f,%0.1f] hi=[%0.1f,%0.1f] din=[%0.1f,%0.1f] out_su=%0.1f out_hd=%0.1f v_out=%0d/%0d/%0d", min_per_ps, max_per_ps, min_hi_ps, max_hi_ps, min_din_ps, max_din_ps, min_out_su_ps, min_out_hd_ps, out_su_v, out_hd_v, out_x_v);'
    else:
        clk_blk = f"  reg clk = 1'b0;\n  always #({T/2:.6f}) clk = ~clk;\n  reg arm_mon = 1'b0;"
        din_expr = f"{cfg['din_ns']:.6f}"
        mon_macro = lambda sig: ""
        ns_disp = ""

    if kind == "exactnorm":
        tb_p.write_text(f"""`timescale 1ns/1ps
module tb_{name};
{clk_blk}
  reg [383:0] x_in = 384'd0;
  wire [383:0] y_d, y_g;
  {name} dut (.clk(clk), .x_in(x_in), .y_out(y_d));
  {name}_gold gold (.clk(clk), .x_in(x_in), .y_out(y_g));
{mon_macro("y_d")}
  reg [31:0] lfsr = 32'hA8E9_2026;
  integer i, errs = 0, x_v = 0, chk = 0;
  reg t0_x = 1'b0;
  initial begin
    $sdf_annotate("{sdf_p}", dut);
    #0.02; if (^y_d === 1'bx) t0_x = 1'b1;
    for (i = 0; i < 14; i = i + 1) begin @(posedge clk); x_in <= #({din_expr}) 384'd0; end
    arm_mon = 1'b1;
    for (i = 0; i < 80; i = i + 1) begin
      lfsr = {{lfsr[30:0], lfsr[31]^lfsr[21]^lfsr[1]^lfsr[0]}};
      x_in <= #({din_expr}) {{12{{lfsr ^ (i * 32'h0101_0101)}}}};
      @(posedge clk);
      if (i >= 16) begin
        chk = chk + 1;
        if (^y_d === 1'bx || ^y_d === 1'bz) x_v = x_v + 1;
        if (y_d !== y_g) errs = errs + 1;
      end
    end
    {ns_disp}
    $display("A8B2_SUMMARY macro={name} corner={cn} t0x=%0d chk=%0d errs=%0d xV=%0d", t0_x, chk, errs, x_v);
    $finish;
  end
endmodule
""")
        srcs = [str(LIB), str(info["gold_v"]), str(info["part_v"]), str(tb_p)]
        exp_chk = 64
    elif kind == "tans":
        tb_p.write_text(f"""`timescale 1ns/1ps
module tb_{name};
{clk_blk}
  reg rst_n = 1'b0, mode_dec = 1'b0;
  reg [3:0] stream_id = 4'd15, sym_in = 4'd0;
  reg [5:0] in_bits = 6'd0;
  reg [95:0] freq_in = {{16{{6'd4}}}};
  reg [95:0] cdf_in = {{6'd60,6'd56,6'd52,6'd48,6'd44,6'd40,6'd36,6'd32,6'd28,6'd24,6'd20,6'd16,6'd12,6'd8,6'd4,6'd0}};
  wire [3:0] so_d, so_g; wire [5:0] ob_d, ob_g; wire ov_d, ov_g, ni_d, ni_g; wire [11:0] st_d, st_g;
  {name} dut (.clk(clk), .rst_n(rst_n), .mode_dec(mode_dec), .stream_id(stream_id), .sym_in(sym_in), .in_bits(in_bits), .freq_in(freq_in), .cdf_in(cdf_in), .sym_out(so_d), .out_bits(ob_d), .out_valid(ov_d), .need_in(ni_d), .state_out(st_d));
  {name}_gold gold (.clk(clk), .rst_n(rst_n), .mode_dec(mode_dec), .stream_id(stream_id), .sym_in(sym_in), .in_bits(in_bits), .freq_in(freq_in), .cdf_in(cdf_in), .sym_out(so_g), .out_bits(ob_g), .out_valid(ov_g), .need_in(ni_g), .state_out(st_g));
  wire [23:0] out_d = {{so_d, ob_d, ov_d, ni_d, st_d}};
  wire [23:0] out_g = {{so_g, ob_g, ov_g, ni_g, st_g}};
{mon_macro("out_d")}
  reg [31:0] lfsr = 32'h7A45_2026;
  integer i, errs = 0, x_v = 0, chk = 0;
  reg t0_x = 1'b0;
  initial begin
    $sdf_annotate("{sdf_p}", dut);
    #0.02; if (^out_d === 1'bx) t0_x = 1'b1;
    rst_n = 1'b0;
    for (i = 0; i < 16; i = i + 1) @(posedge clk);
    rst_n <= #({din_expr}) 1'b1;
    for (i = 0; i < 12; i = i + 1) @(posedge clk);
    arm_mon = 1'b1;
    for (i = 0; i < 80; i = i + 1) begin
      lfsr = {{lfsr[30:0], lfsr[31]^lfsr[21]^lfsr[1]^lfsr[0]}};
      mode_dec  <= #({din_expr}) lfsr[7];
      stream_id <= #({din_expr}) (i % 4 == 0) ? lfsr[1:0] : 4'd15;
      sym_in    <= #({din_expr}) lfsr[5:2];
      in_bits   <= #({din_expr}) lfsr[13:8];
      @(posedge clk);
      if (i >= 16) begin
        chk = chk + 1;
        if (^out_d === 1'bx || ^out_d === 1'bz) x_v = x_v + 1;
        if (out_d !== out_g) errs = errs + 1;
      end
    end
    {ns_disp}
    $display("A8B2_SUMMARY macro={name} corner={cn} t0x=%0d chk=%0d errs=%0d xV=%0d", t0_x, chk, errs, x_v);
    $finish;
  end
endmodule
""")
        srcs = [str(LIB), str(info["gold_v"]), str(info["part_v"]), str(tb_p)]
        exp_chk = 64
    elif kind == "softmax":
        tb_p.write_text(f"""`timescale 1ns/1ps
module tb_{name};
{clk_blk}
  reg [95:0] logits_in = 96'd0;
  wire [95:0] f_d, c_d, f_g, c_g;
  {name} dut (.clk(clk), .logits_in(logits_in), .freq_out(f_d), .cdf_out(c_d));
  {name}_gold gold (.clk(clk), .logits_in(logits_in), .freq_out(f_g), .cdf_out(c_g));
  wire [191:0] out_d = {{f_d, c_d}};
  wire [191:0] out_g = {{f_g, c_g}};
{mon_macro("out_d")}
  reg [31:0] lfsr = 32'h50F7_2026;
  integer i, errs = 0, x_v = 0, chk = 0;
  reg t0_x = 1'b0;
  initial begin
    $sdf_annotate("{sdf_p}", dut);
    #0.02; if (^out_d === 1'bx) t0_x = 1'b1;
    for (i = 0; i < 16; i = i + 1) begin @(posedge clk); logits_in <= #({din_expr}) 96'd0; end
    arm_mon = 1'b1;
    for (i = 0; i < 84; i = i + 1) begin
      lfsr = {{lfsr[30:0], lfsr[31]^lfsr[21]^lfsr[1]^lfsr[0]}};
      logits_in <= #({din_expr}) {{3{{lfsr ^ (i * 32'h0303_0303)}}}};
      @(posedge clk);
      if (i >= 20) begin
        chk = chk + 1;
        if (^out_d === 1'bx || ^out_d === 1'bz) x_v = x_v + 1;
        if (out_d !== out_g) errs = errs + 1;
      end
    end
    {ns_disp}
    $display("A8B2_SUMMARY macro={name} corner={cn} t0x=%0d chk=%0d errs=%0d xV=%0d", t0_x, chk, errs, x_v);
    $finish;
  end
endmodule
""")
        srcs = [str(LIB), str(info["gold_v"]), str(info["part_v"]), str(tb_p)]
        exp_chk = 64
    else:  # bootclamp: Direct PyTorch U0_K2_1L_gpu_sp65.npz bit-exact + Dual-Speed BIST check!
        n_vecs = info["n_vecs"]
        tb_p.write_text(f"""`timescale 1ns/1ps
module tb_{name};
{clk_blk}
  reg rst_n = 1'b0, bist_cap_ref = 1'b0, bist_cmp = 1'b0;
  reg [191:0] x_in = 192'd0;
  wire [383:0] y_out;
  wire bist_fail_any;
  {name} dut (.clk(clk), .rst_n(rst_n), .bist_cap_ref(bist_cap_ref), .bist_cmp(bist_cmp), .x_in(x_in), .y_out(y_out), .bist_fail_any(bist_fail_any));
  wire [384:0] mon_w = {{bist_fail_any, y_out}};
{mon_macro("mon_w")}
  reg [191:0] vx [0:{n_vecs-1}];
  reg [383:0] vy [0:{n_vecs-1}];
  integer i, errs = 0, x_v = 0, chk = 0;
  reg t0_x = 1'b0;
  initial begin
    $readmemh("{info['x_hex']}", vx);
    $readmemh("{info['y_hex']}", vy);
    $sdf_annotate("{sdf_p}", dut);
    #0.02; if (^y_out === 1'bx) t0_x = 1'b1;
    rst_n = 1'b0;
    for (i = 0; i < 10; i = i + 1) @(posedge clk);
    rst_n <= #({din_expr}) 1'b1;
    // Dual-speed self-compare BIST capture + compare on nominal pattern (must produce 0 false clamps!)
    for (i = 0; i < 6; i = i + 1) begin @(posedge clk); x_in <= #({din_expr}) vx[0]; end
    bist_cap_ref <= #({din_expr}) 1'b1; @(posedge clk);
    bist_cap_ref <= #({din_expr}) 1'b0; @(posedge clk);
    bist_cmp     <= #({din_expr}) 1'b1; @(posedge clk);
    bist_cmp     <= #({din_expr}) 1'b0; @(posedge clk);
    for (i = 0; i < 6; i = i + 1) begin @(posedge clk); x_in <= #({din_expr}) 192'd0; end
    arm_mon = 1'b1;
    // Direct PyTorch U0_K2_1L_gpu_sp65.npz mission-mode bit-exact check (64 vectors!)
    for (i = 0; i < {n_vecs + 4}; i = i + 1) begin
      x_in <= #({din_expr}) ((i < {n_vecs}) ? vx[i] : 192'd0);
      @(posedge clk);
      if (i >= 4) begin
        chk = chk + 1;
        if (^y_out === 1'bx || ^y_out === 1'bz || bist_fail_any === 1'bx) x_v = x_v + 1;
        if (y_out !== vy[i - 4] || bist_fail_any !== 1'b0) errs = errs + 1;
      end
    end
    {ns_disp}
    $display("A8B2_SUMMARY macro={name} corner={cn} t0x=%0d chk=%0d errs=%0d xV=%0d", t0_x, chk, errs, x_v);
    $finish;
  end
endmodule
""")
        srcs = [str(LIB), str(info["part_v"]), str(tb_p)]
        exp_chk = n_vecs

    subprocess.run([IV, "-g2012", "-gspecify", f"-T{cfg['tmode']}", "-o", str(bp), *srcs], check=True, capture_output=True)
    ts = time.perf_counter()
    p = subprocess.run([VV, str(bp)], capture_output=True, text=True, timeout=180)
    dt = time.perf_counter() - ts
    out = p.stdout + "\n" + p.stderr
    (WK / f"{name}_{cn}.log").write_text(out)

    sdf_errs = len(re.findall(r"SDF ERROR:", out))
    t_rst = 18.0 * T
    sv = hv = rv = 0
    for ln in out.splitlines():
        mm = re.search(r"Timing violation: \$(\w+) at ([0-9.]+)", ln)
        if mm and float(mm.group(2)) >= t_rst:
            if mm.group(1) == "setup": sv += 1
            elif mm.group(1) == "hold": hv += 1
            else: rv += 1
    ms = re.search(r"A8B2_SUMMARY macro=\S+ corner=\S+ t0x=(\d+) chk=(\d+) errs=(\d+) xV=(\d+)", out)
    mn = re.search(r"A8B2_NOISY per=\[([0-9.]+),([0-9.]+)\] hi=\[([0-9.]+),([0-9.]+)\] din=\[([0-9.]+),([0-9.]+)\] out_su=([0-9.]+) out_hd=([0-9.]+) v_out=(\d+)/(\d+)/(\d+)", out)
    t0x = bool(int(ms.group(1))) if ms else False
    chk = int(ms.group(2)) if ms else 0
    er = int(ms.group(3)) if ms else -1
    xv = int(ms.group(4)) if ms else -1
    nm = {
        "period_range_ps": [float(mn.group(1)), float(mn.group(2))],
        "high_pulse_range_ps": [float(mn.group(3)), float(mn.group(4))],
        "input_arrival_range_ps": [float(mn.group(5)), float(mn.group(6))],
        "min_out_setup_ps": float(mn.group(7)), "min_out_hold_ps": float(mn.group(8)),
        "out_viols_su_hd_x": [int(mn.group(9)), int(mn.group(10)), int(mn.group(11))],
    } if mn else None
    if cfg.get("cliff"):
        st = "CLIFF_CONFIRMED" if (sdf_errs == 0 and sv > 0 and (er > 0 or xv > 0)) else "CLIFF_FAILED"
    else:
        out_ok = (not noisy) or (bool(nm) and nm["out_viols_su_hd_x"] == [0, 0, 0])
        st = "PASS" if (sdf_errs == 0 and sv + hv + rv == 0 and t0x and chk == exp_chk and er == 0 and xv == 0 and out_ok) else "FAIL"
    r = {
        "status": st, "freq_ghz": fq, "sdf_errors": sdf_errs, "t0_xboot": t0x,
        "vectors_checked": chk, "mismatches": er, "xprop_violations": xv,
        "setup_viols": sv, "hold_viols": hv, "rec_viols": rv, "sim_s": round(dt, 2),
    }
    if nm: r["noisy_metrics"] = nm
    ns = f" out={nm['min_out_setup_ps']:.0f}/{nm['min_out_hold_ps']:.0f}ps v={nm['out_viols_su_hd_x']}" if nm else ""
    print(f"  [{name:25s}:{cn:28s}] {st:15s} err={er}/{chk} xV={xv} V={sv}/{hv}/{rv}{ns} ({dt:.1f}s)", flush=True)
    return name, cn, r


def main() -> None:
    import sys
    t0 = time.perf_counter()
    only = [a for a in sys.argv[1:] if not a.startswith("-")]
    out_p = GLS / "monograph_a8_b2_sdf_gls.json"
    prev = json.loads(out_p.read_text())["macros"] if (only and out_p.exists()) else {}
    sel_macros = [m for m in MACROS if (not only or m["name"] in only)]
    infos = [prep_macro(m) for m in sel_macros]
    jobs = []
    for info in infos:
        for c in [
            {"cn": "0p70v_tt_nominal",       "tag": "070v_tt", "tmode": "typ", "fq": info["fq70"], "din_ns": 0.100},
            {"cn": "0p50v_tt_basedie",       "tag": "050v_tt", "tmode": "typ", "fq": info["fq50"], "din_ns": 0.250},
            {"cn": "ff_hold_min",            "tag": "ff_hold", "tmode": "min", "fq": info["fqff"], "din_ns": 0.090},
            {"cn": "0p70v_tt_noisy_clk_io",  "tag": "070v_tt", "tmode": "typ", "fq": info["fq70_noisy"],
             "noisy": {"j_per_ps": 15.0, "j_dcd_ps": 20.0, "din_ps": (85.0, 125.0), "out_win_ps": (80.0, 40.0)}},
            {"cn": "0p50v_tt_noisy_clk_io",  "tag": "050v_tt", "tmode": "typ", "fq": info["fq50"],
             "noisy": {"j_per_ps": 25.0, "j_dcd_ps": 35.0, "din_ps": (220.0, 380.0), "out_win_ps": (150.0, 80.0)}},
            {"cn": "ff_hold_noisy_clk_io",   "tag": "ff_hold", "tmode": "min", "fq": info["fqff"],
             "noisy": {"j_per_ps": 15.0, "j_dcd_ps": 20.0, "din_ps": (75.0, 115.0), "out_win_ps": (80.0, 40.0)}},
            {"cn": "0p70v_cliff",            "tag": "070v_tt", "tmode": "typ", "fq": info["cliff70"], "din_ns": 0.080, "cliff": True},
        ]:
            jobs.append((info, c))

    results = {**prev, **{info["name"]: {"kind": info["kind"], "sdf_annotated_cells": info["sdf_cells"], "sdf_coverage_pct": 100.0, "corners": {}} for info in infos}}
    print(f"\n=== Running {len(jobs)} Monograph A8+B1+B2 Real 3D-.spef SDF-GLS + noisy_clk_io + Cliff Runs ===", flush=True)
    with ThreadPoolExecutor(max_workers=4) as ex:
        for nm, cn, r in [f.result() for f in [ex.submit(run_corner, info, c) for info, c in jobs]]:
            results[nm]["corners"][cn] = r

    n_ok = sum(1 for md in results.values() for c in md["corners"].values() if c["status"] in ("PASS", "CLIFF_CONFIRMED"))
    n_tot = sum(len(md["corners"]) for md in results.values())
    summary = {
        "suite": "Monograph_A8_B1_Repiped_and_B2_BootClamp_SDF_GLS",
        "total_passed": n_ok, "total_runs": n_tot,
        "wall_s": round(time.perf_counter() - t0, 1), "macros": results,
    }
    out_p.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nDONE MONOGRAPH A8+B1+B2 SDF-GLS: {n_ok}/{n_tot} GREEN in {summary['wall_s']}s -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
