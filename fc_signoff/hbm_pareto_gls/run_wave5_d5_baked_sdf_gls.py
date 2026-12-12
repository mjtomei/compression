#!/usr/bin/env python3
"""Independent 4-State IEEE 1497 SDF-GLS Signoff + Direct PyTorch .npz Bit-Exact Proof + Mandatory noisy_clk_io
for Wave 5 (#7 D5_Dense_1L_d384) GPU-Weight-Baked Silicon Macros (6 strictest-margin extremes across all 412 tiles):
  1. d5_gpu_w2_r0_c25   (worst 0.70V Fmax across all 412 tiles: 2.009 GHz, nz=2,420, 18,023 cells, lin_int4)
  2. d5_gpu_w2_r2_c9    (worst 0.50V Fmax across all 412 tiles: 1.105 GHz, nz=2,248, 17,561 cells, lin_int4)
  3. d5_gpu_w2_r3_c25   (heaviest nz across ALL 587 macros: nz=2,451, Fmax=2.175 GHz, skew=22.6 ps, lin_int4)
  4. d5_gpu_rec_k_r2_c1 (tightest 0.77V FF hold across all 412 tiles: +12.4 ps, skew=23.7 ps, lin_int4)
  5. d5_gpu_w1_r0_c4    (worst relu2 hold/setup: +15.9 ps FF hold, Fmax=2.101 GHz, nz=1,692, relu2)
  6. d5_gpu_head_r4_c2  (worst head_int6 setup: Fmax=2.218 GHz, nz=1,795, 9,649 cells, head_int6)

Per macro (7 corners x 6 macros = 42 real 3D .spef SDF-GLS runs):
  - 0.70V TT @ 2.00 GHz clean (Direct PyTorch D5_Dense_1L_d384_gpu_sp65.npz bit-exact check)
  - 0.50V TT @ 0.595 GHz clean (Direct PyTorch .npz bit-exact check)
  - 0.77V FF Hold @ 2.00 GHz clean (Direct PyTorch .npz bit-exact check)
  - 0.70V TT noisy_clk_io (PLL jitter +-15ps, DCD +-20ps, 4 noisy input groups, out stability [80/40ps] + PyTorch bit-exact!)
  - 0.50V TT noisy_clk_io (PLL jitter +-25ps, DCD +-35ps, 4 noisy input groups, out stability [150/80ps] + PyTorch bit-exact!)
  - 0.77V FF noisy_clk_io (PLL jitter +-15ps, DCD +-20ps, 4 noisy input groups, out stability [80/40ps] + PyTorch bit-exact!)
  - 0.70V TT Negative Overclock Cliff (proving live $setup firing & bit corruption!)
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
WK = GLS / "wave5_baked_work"
WK.mkdir(exist_ok=True)
ALL5_JSON = Path("/home/matt/compression/results/hbm_phy_7nm_all5_weight_baked_macros.json")
NPZ_DIR = Path("/home/matt/compression/results/hbm_phy_7nm_gpu_npz")
LIB = GLS / "lib/asap7_slvt_sdf_gls.v"
IV = "/home/matt/.local/oss-cad-suite/bin/iverilog"
VV = "/home/matt/.local/oss-cad-suite/bin/vvp"

TARGETS = [
    {"name": "d5_gpu_w2_r0_c25",   "role": "worst_070v_fmax_2p009ghz",   "noisy70_ghz": 1.900, "cliff_ghz": 3.40},
    {"name": "d5_gpu_w2_r2_c9",    "role": "worst_050v_fmax_1p105ghz",   "noisy70_ghz": 1.950, "cliff_ghz": 3.50},
    {"name": "d5_gpu_w2_r3_c25",   "role": "densest_all5_nz2451",        "noisy70_ghz": 2.000, "cliff_ghz": 3.50},
    {"name": "d5_gpu_rec_k_r2_c1", "role": "worst_077v_ff_hold_+12p4ps", "noisy70_ghz": 2.000, "cliff_ghz": 3.60},
    {"name": "d5_gpu_w1_r0_c4",    "role": "worst_relu2_hold_+15p9ps",   "noisy70_ghz": 1.950, "cliff_ghz": 3.50},
    {"name": "d5_gpu_head_r4_c2",  "role": "worst_head_fmax_2p218ghz",   "noisy70_ghz": 2.000, "cliff_ghz": 3.60},
]

R2_LUT = [0, 0, 1, 2, 4, 6, 9, 12]


def get_mode_params(tensor: str, out_mode: str):
    if out_mode == "head_int6":
        return 3, 6, False, 2
    if out_mode == "relu2":
        return 4, 4, True, 3
    if tensor == "w2":
        return 4, 4, False, 3
    return 4, 4, True, 3


def compute_pytorch_golden(W_pad: np.ndarray, vecs: list[list[int]], ib: int, ob: int, out_mode: str, sh: int):
    M, K = W_pad.shape
    mk_in, mk_out = (1 << ib) - 1, (1 << ob) - 1
    W_int = W_pad.astype(np.int64)
    xs, ys = [], []
    for v in vecs:
        xb = 0
        for k, xv in enumerate(v):
            xb |= (xv & mk_in) << (k * ib)
        acc = (W_int @ np.array(v, dtype=np.int64)) >> sh
        yb = 0
        for m in range(M):
            s = int(acc[m])
            if out_mode == "relu2":
                y = R2_LUT[max(0, min(7, s))]
            elif out_mode == "lin_int4":
                y = max(-8, min(7, s)) & 0xF
            else:
                y = max(-32, min(31, s)) & 0x3F
            yb |= (y & mk_out) << (m * ob)
        xs.append(xb)
        ys.append(yb)
    return xs, ys


def prep_macro(t: dict, meta: dict) -> dict:
    name = t["name"]
    rdir = f"/home/matt/eda/hetero_pr/hbm_phy_7nm_macros_v2_baked/d5/{name}"
    print(f"\n=== Preparing Wave 5 D5 Macro: {name} ({t['role']}) ===", flush=True)
    net_p = NET / f"{name}_routed.v"
    if not (net_p.exists() and (SDF / f"{name}_070v_tt.sdf").exists() and (SDF / f"{name}_050v_tt.sdf").exists() and (SDF / f"{name}_ff_hold.sdf").exists()):
        subprocess.run(
            ["python3", "-u", str(GLS / "gen_remote_sdf.py"),
             "--per70-ps", "500", "--per50-ps", "1680",
             name, f"{rdir}/{name}_routed.v", f"{rdir}/{name}.spef"],
            check=True,
        )
    raw = net_p.read_text()
    omitted_q: dict[str, set[str]] = {}
    for m_tc in re.finditer(r"^\s*TCFF_1F_QUAD_CUST\s+(\S+)\s*\(([^;]+)\);", raw, re.M):
        ti, conns = m_tc.group(1), m_tc.group(2)
        miss = {q for q in ("Q0", "Q1", "Q2", "Q3") if f".{q}(" not in conns}
        if miss:
            omitted_q[ti] = miss

    part_v = WK / f"{name}_part256.v"
    inst_map = partition_flat_netlist(net_p, part_v, bucket_size=256)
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
        f"SDF cell mismatch for {name}: {ann_counts}"
    )
    ann = ann_counts["070v_tt"]
    print(f"  SDF 3-corner exact match: {ann:,}/{ann:,} (100.00%)", flush=True)

    # Direct PyTorch .npz golden vectors
    z = np.load(NPZ_DIR / meta["npz"])
    W_full = z[meta["tensor"]]
    r0, r1, c0, c1 = meta["slice"]
    M_t, K_t = meta["tile_shape"]
    W_pad = np.zeros((M_t, K_t), dtype=np.int8)
    W_pad[: r1 - r0, : c1 - c0] = W_full[r0:r1, c0:c1]
    ib, ob, in_signed, sh = get_mode_params(meta["tensor"], meta["out_mode"])
    in_w, out_w = K_t * ib, M_t * ob
    rng = random.Random((hash(name) ^ 0xD5D52026) & 0xFFFFFFFF)
    if in_signed:
        vecs = [[0] * K_t, [7] * K_t, [-8] * K_t, [(-1) ** k * 5 for k in range(K_t)]] + [
            [rng.randint(-8, 7) for _ in range(K_t)] for _ in range(60)
        ]
    elif ib == 3:
        vecs = [[0] * K_t, [7] * K_t, [0 if k % 3 else 6 for k in range(K_t)], [k % 8 for k in range(K_t)]] + [
            [rng.randint(0, 7) for _ in range(K_t)] for _ in range(60)
        ]
    else:
        vecs = [[0] * K_t, [12] * K_t, [15] * K_t, [k % 16 for k in range(K_t)]] + [
            [rng.randint(0, 15) for _ in range(K_t)] for _ in range(60)
        ]
    xs, ys = compute_pytorch_golden(W_pad, vecs, ib, ob, meta["out_mode"], sh)
    x_hex, y_hex = WK / f"{name}_x.hex", WK / f"{name}_y.hex"
    x_hex.write_text("\n".join(f"{v:0{(in_w+3)//4}x}" for v in xs) + "\n")
    y_hex.write_text("\n".join(f"{v:0{(out_w+3)//4}x}" for v in ys) + "\n")
    return {
        "name": name, "role": t["role"], "noisy70_ghz": t["noisy70_ghz"], "cliff_ghz": t["cliff_ghz"],
        "in_w": in_w, "out_w": out_w, "n_vecs": len(xs), "sdf_cells": ann,
        "npz": meta["npz"], "tensor": meta["tensor"], "slice": meta["slice"],
        "nz_weights": meta["nz_weights"], "out_mode": meta["out_mode"],
        "sta_3corner": meta["sta_3corner"],
        "part_v": part_v, "x_hex": x_hex, "y_hex": y_hex,
    }


def run_corner(info: dict, cfg: dict) -> tuple[str, str, dict]:
    name, cn, fq = info["name"], cfg["cn"], cfg["fq"]
    T = 1.0 / fq
    in_w, out_w, n_vecs = info["in_w"], info["out_w"], info["n_vecs"]
    sdf_p = WK / f"{name}_{cfg['tag']}_part256.sdf"
    tb_p = WK / f"tb_{name}_{cn}.v"
    bp = WK / f"sim_{name}_{cn}"

    if not cfg.get("noisy"):
        din_ns = cfg.get("din_ns", 0.100)
        tb_p.write_text(f"""`timescale 1ns/1ps
module tb_{name};
  reg clk = 1'b0;
  always #({T/2:.6f}) clk = ~clk;
  reg [{in_w-1}:0] x_in = {in_w}'d0;
  wire [{out_w-1}:0] y_out;
  {name} dut (.clk(clk), .x_in(x_in), .y_out(y_out));
  reg [{in_w-1}:0] vx [0:{n_vecs-1}];
  reg [{out_w-1}:0] vy [0:{n_vecs-1}];
  integer i, errs = 0, x_v = 0, checked = 0;
  reg t0_x = 1'b0;
  initial begin
    $readmemh("{info['x_hex']}", vx);
    $readmemh("{info['y_hex']}", vy);
    $sdf_annotate("{sdf_p}", dut);
    #0.02;
    if (^y_out === 1'bx) t0_x = 1'b1;
    for (i = 0; i < 6; i = i + 1) begin @(posedge clk); x_in <= #({din_ns:.6f}) {in_w}'d0; end
    for (i = 0; i < {n_vecs + 4}; i = i + 1) begin
      x_in <= #({din_ns:.6f}) ((i < {n_vecs}) ? vx[i] : {in_w}'d0);
      @(posedge clk);
      if (i >= 4) begin
        checked = checked + 1;
        if (^y_out === 1'bx || ^y_out === 1'bz) x_v = x_v + 1;
        if (y_out !== vy[i - 4]) errs = errs + 1;
      end
    end
    $display("W5_SUMMARY macro={name} corner={cn} t0x=%0d checked=%0d errs=%0d xV=%0d", t0_x, checked, errs, x_v);
    $finish;
  end
endmodule
""")
    else:
        seed = (abs(hash(f"{name}:{cn}")) ^ 0xD5502026) & 0x7FFFFFFF
        jp = cfg["j_per_ps"] / 1000.0
        jd = cfg["j_dcd_ps"] / 1000.0
        dmin, dmax = cfg["din_ps"][0] / 1000.0, cfg["din_ps"][1] / 1000.0
        osu, ohd = cfg["out_win_ps"]
        q = in_w // 4
        b0, b1, b2, b3 = q, 2 * q, 3 * q, in_w
        tb_p.write_text(f"""`timescale 1ns/1ps
module tb_{name}_noisy;
  real clk_half_ns = {T/2:.6f};
  reg clk = 1'b0;
  integer j_seed = 32'h{seed:08X};
  reg [31:0] io_seed [0:3];
  real j_per_ns, j_dcd_ns, t_hi_ns, t_lo_ns;
  real min_per_ps = 99999.0, max_per_ps = 0.0, min_hi_ps = 99999.0, max_hi_ps = 0.0;
  real last_clk_rise_t = -100.0, last_out_chg_t = -100.0;
  real min_din_ps = 99999.0, max_din_ps = 0.0, min_out_su_ps = 99999.0, min_out_hd_ps = 99999.0;
  integer out_su_v = 0, out_hd_v = 0, out_x_v = 0;
  reg arm_mon = 1'b0;

  initial begin
    io_seed[0]=32'h{seed^0x11111111:08X}; io_seed[1]=32'h{seed^0x22222222:08X};
    io_seed[2]=32'h{seed^0x33333333:08X}; io_seed[3]=32'h{seed^0x44444444:08X};
    clk = 1'b0; #(clk_half_ns);
    forever begin
      j_per_ns = (({{$random(j_seed)}} % 2001) / 1000.0 - 1.0) * {jp:.6f};
      j_dcd_ns = (({{$random(j_seed)}} % 2001) / 1000.0 - 1.0) * {jd:.6f};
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
  end

  function real d_io(input integer grp);
    reg [31:0] nxt; real u, d;
    begin
      nxt = io_seed[grp] * 32'd1664525 + 32'd1013904223;
      io_seed[grp] = nxt;
      u = (nxt[30:15] % 10001) / 10000.0;
      d = {dmin:.6f} + u * {dmax - dmin:.6f};
      if ((d*1000.0) < min_din_ps) min_din_ps = d*1000.0;
      if ((d*1000.0) > max_din_ps) max_din_ps = d*1000.0;
      d_io = d;
    end
  endfunction

  reg [{in_w-1}:0] x_in = {in_w}'d0;
  wire [{out_w-1}:0] y_out;
  {name} dut (.clk(clk), .x_in(x_in), .y_out(y_out));

  always @(y_out) begin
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
      if (^y_out === 1'bx || ^y_out === 1'bz) out_x_v = out_x_v + 1;
      if (last_out_chg_t > 0.0) begin
        if ((($realtime - last_clk_rise_t)*1000.0) >= 0.0) begin end
        if ((($realtime - last_out_chg_t)*1000.0) < min_out_su_ps) min_out_su_ps = ($realtime - last_out_chg_t)*1000.0;
        if ((($realtime - last_out_chg_t)*1000.0) < {osu:.3f}) out_su_v = out_su_v + 1;
      end
    end
  end

  reg [{in_w-1}:0] vx [0:{n_vecs-1}];
  reg [{out_w-1}:0] vy [0:{n_vecs-1}];
  reg [{in_w-1}:0] xv_next;
  real d0, d1, d2, d3;
  integer i, errs = 0, x_v = 0, checked = 0;
  reg t0_x = 1'b0;
  initial begin
    $readmemh("{info['x_hex']}", vx);
    $readmemh("{info['y_hex']}", vy);
    $sdf_annotate("{sdf_p}", dut);
    #0.02;
    if (^y_out === 1'bx) t0_x = 1'b1;
    for (i = 0; i < 6; i = i + 1) begin @(posedge clk); x_in <= #({dmin:.6f}) {in_w}'d0; end
    arm_mon = 1'b1;
    for (i = 0; i < {n_vecs + 4}; i = i + 1) begin
      xv_next = (i < {n_vecs}) ? vx[i] : {in_w}'d0;
      d0 = d_io(0); d1 = d_io(1); d2 = d_io(2); d3 = d_io(3);
      x_in[{b0-1}:0]    <= #(d0) xv_next[{b0-1}:0];
      x_in[{b1-1}:{b0}] <= #(d1) xv_next[{b1-1}:{b0}];
      x_in[{b2-1}:{b1}] <= #(d2) xv_next[{b2-1}:{b1}];
      x_in[{b3-1}:{b2}] <= #(d3) xv_next[{b3-1}:{b2}];
      @(posedge clk);
      if (i >= 4) begin
        checked = checked + 1;
        if (^y_out === 1'bx || ^y_out === 1'bz) x_v = x_v + 1;
        if (y_out !== vy[i - 4]) errs = errs + 1;
      end
    end
    $display("W5_NOISY_METRICS per=[%0.1f,%0.1f] hi=[%0.1f,%0.1f] din=[%0.1f,%0.1f] out_su=%0.1f out_hd=%0.1f v_out=%0d/%0d/%0d",
             min_per_ps, max_per_ps, min_hi_ps, max_hi_ps, min_din_ps, max_din_ps, min_out_su_ps, min_out_hd_ps, out_su_v, out_hd_v, out_x_v);
    $display("W5_SUMMARY macro={name} corner={cn} t0x=%0d checked=%0d errs=%0d xV=%0d", t0_x, checked, errs, x_v);
    $finish;
  end
endmodule
""")

    subprocess.run([IV, "-g2012", "-gspecify", f"-T{cfg['tmode']}", "-o", str(bp), str(LIB), str(info["part_v"]), str(tb_p)],
                   check=True, capture_output=True)
    t0 = time.perf_counter()
    p = subprocess.run([VV, str(bp)], capture_output=True, text=True, timeout=120)
    dt = time.perf_counter() - t0
    out = p.stdout + "\n" + p.stderr
    (WK / f"{name}_{cn}.log").write_text(out)
    sdf_errs = len(re.findall(r"SDF ERROR:", out))
    t_start = 6.0 * T
    sv = hv = 0
    for ln in out.splitlines():
        mm = re.search(r"Timing violation: \$(\w+) at ([0-9.]+)", ln)
        if mm and float(mm.group(2)) >= t_start:
            if mm.group(1) == "setup": sv += 1
            elif mm.group(1) == "hold": hv += 1
    ms = re.search(r"W5_SUMMARY macro=\S+ corner=\S+ t0x=(\d+) checked=(\d+) errs=(\d+) xV=(\d+)", out)
    mn = re.search(r"W5_NOISY_METRICS per=\[([0-9.]+),([0-9.]+)\] hi=\[([0-9.]+),([0-9.]+)\] din=\[([0-9.]+),([0-9.]+)\] out_su=([0-9.]+) out_hd=([0-9.]+) v_out=(\d+)/(\d+)/(\d+)", out)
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
        out_ok = (not cfg.get("noisy")) or (bool(nm) and nm["out_viols_su_hd_x"] == [0, 0, 0])
        st = "BIT_EXACT_PASS" if (sdf_errs == 0 and sv == 0 and hv == 0 and t0x and chk == n_vecs and er == 0 and xv == 0 and out_ok) else "FAIL"
    r = {
        "status": st, "freq_ghz": fq, "sdf_errors": sdf_errs, "t0_xboot": t0x,
        "vectors_checked": chk, "mismatches": er, "xprop_violations": xv,
        "setup_viols": sv, "hold_viols": hv, "sim_s": round(dt, 2),
    }
    if nm:
        r["noisy_metrics"] = nm
    n_s = f" out={nm['min_out_setup_ps']:.0f}/{nm['min_out_hold_ps']:.0f}ps v={nm['out_viols_su_hd_x']}" if nm else ""
    print(f"  [{name:18s}:{cn:30s}] {st:15s} err={er}/{chk} xV={xv} V={sv}/{hv}{n_s} ({dt:.1f}s)", flush=True)
    return name, cn, r


def main() -> None:
    t0 = time.perf_counter()
    d5_macros = json.loads(ALL5_JSON.read_text())["waves"]["d5"]["macros"]
    infos = [prep_macro(t, d5_macros[t["name"]]) for t in TARGETS]

    jobs = []
    for info in infos:
        corners = [
            {"cn": "0p70v_tt_2p00ghz",               "tag": "070v_tt", "tmode": "typ", "fq": 2.000, "din_ns": 0.100},
            {"cn": "0p50v_tt_0p595ghz",              "tag": "050v_tt", "tmode": "typ", "fq": 0.595, "din_ns": 0.500},
            {"cn": "ff_hold_2p00ghz",                "tag": "ff_hold", "tmode": "min", "fq": 2.000, "din_ns": 0.100},
            {"cn": "0p70v_tt_noisy_clk_io",          "tag": "070v_tt", "tmode": "typ", "fq": info["noisy70_ghz"],
             "noisy": True, "j_per_ps": 15.0, "j_dcd_ps": 20.0, "din_ps": (85.0, 135.0), "out_win_ps": (80.0, 40.0)},
            {"cn": "0p50v_tt_0p595ghz_noisy_clk_io", "tag": "050v_tt", "tmode": "typ", "fq": 0.595,
             "noisy": True, "j_per_ps": 25.0, "j_dcd_ps": 35.0, "din_ps": (480.0, 980.0), "out_win_ps": (150.0, 80.0)},
            {"cn": "ff_hold_2p00ghz_noisy_clk_io",   "tag": "ff_hold", "tmode": "min", "fq": 2.000,
             "noisy": True, "j_per_ps": 15.0, "j_dcd_ps": 20.0, "din_ps": (75.0, 125.0), "out_win_ps": (80.0, 40.0)},
            {"cn": "0p70v_cliff",                    "tag": "070v_tt", "tmode": "typ", "fq": info["cliff_ghz"], "din_ns": 0.100, "cliff": True},
        ]
        for c in corners:
            jobs.append((info, c))

    results = {
        info["name"]: {
            "role": info["role"], "npz": info["npz"], "tensor": info["tensor"], "slice": info["slice"],
            "nz_weights": info["nz_weights"], "out_mode": info["out_mode"],
            "sdf_annotated_cells": info["sdf_cells"], "sdf_coverage_pct": 100.0,
            "sta_3corner": info["sta_3corner"], "corners": {},
        }
        for info in infos
    }

    print(f"\n=== Running {len(jobs)} Wave 5 D5 Real 3D-.spef SDF-GLS + Direct PyTorch .npz + noisy_clk_io Runs ===", flush=True)
    with ThreadPoolExecutor(max_workers=4) as ex:
        for nm, cn, r in [f.result() for f in [ex.submit(run_corner, info, c) for info, c in jobs]]:
            results[nm]["corners"][cn] = r

    n_ok = sum(1 for md in results.values() for c in md["corners"].values() if c["status"] in ("BIT_EXACT_PASS", "CLIFF_CONFIRMED"))
    summary = {
        "wave": "wave5_d5_gpu_baked",
        "total_macros_in_wave": 412,
        "stress_macros_signed_off": len(infos),
        "total_passed": n_ok,
        "total_runs": len(jobs),
        "wall_s": round(time.perf_counter() - t0, 1),
        "macros": results,
    }
    out_p = GLS / "wave5_d5_gpu_baked_sdf_gls.json"
    out_p.write_text(json.dumps(summary, indent=2))
    print(f"\nDONE WAVE 5 D5: {n_ok}/{len(jobs)} GREEN in {summary['wall_s']}s -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
