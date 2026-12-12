#!/usr/bin/env python3
"""Mandatory Imperfect-Clock & Noisy-I/O ('noisy_clk_io') Stress Signoff across:
  1. ALL 9 Wave 1 (U0) / Wave 2 (D1) / Wave 3 (D2) GPU-Weight-Baked Silicon Macros
     (WITH DIRECT PyTorch .npz BIT-EXACT VERIFICATION under jittered PLL + noisy per-slice x_in!)
  2. ALL 3 HFV3 Online Adaptation Controllers (blk_hfv3_online_ctrl_{d78,d162,d384})
     (with randomized rst_n deassertion phase jitter + per-port noisy launch!)
  3. 3 PVT corners each (0.70V TT @ 2.00 GHz, 0.50V TT @ 0.595 GHz, 0.77V FF Hold @ 2.00 GHz)
     = 36 total 100.0% real 3D .spef SDF-GLS runs!
"""
from __future__ import annotations

import json
import re
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

GLS = Path("/home/matt/compression/fc_signoff/hbm_pareto_gls")
MANIFEST = Path("/home/matt/compression/results/hbm_phy_7nm_all5_weight_baked_macros.json")
LIB = GLS / "lib/asap7_slvt_sdf_gls.v"
PT_WK = GLS / "pytorch_vs_silicon_work"
HF_WK = GLS / "hfv3_ctrl_work"
NET = GLS / "netlists"
WK = GLS / "noisy_waves123_hfv3_work"
WK.mkdir(exist_ok=True)
IV = "/home/matt/.local/oss-cad-suite/bin/iverilog"
VV = "/home/matt/.local/oss-cad-suite/bin/vvp"

BAKED_TARGETS = [
    ("u0", "u0_gpu_w1_0",       GLS / "wave1_baked_work"),
    ("u0", "u0_gpu_head_0",     GLS / "wave1_baked_work"),
    ("u0", "u0_gpu_head_1",     GLS / "wave1_baked_work"),
    ("d1", "d1_gpu_w2_r0_c1",   GLS / "wave2_baked_work"),
    ("d1", "d1_gpu_w1_r0_c0",   GLS / "wave2_baked_work"),
    ("d1", "d1_gpu_head_r1_c0", GLS / "wave2_baked_work"),
    ("d2", "d2_gpu_w2_r0_c2",   GLS / "wave3_baked_work"),
    ("d2", "d2_gpu_head_r0_c0", GLS / "wave3_baked_work"),
    ("d2", "d2_gpu_head_r4_c0", GLS / "wave3_baked_work"),
]

HFV3_MODS = [
    "blk_hfv3_online_ctrl_d78",
    "blk_hfv3_online_ctrl_d162",
    "blk_hfv3_online_ctrl_d384",
]

CORNERS = [
    {"cn": "0p70v_tt_2p00ghz_noisy_clk_io",  "tag": "070v_tt", "tmode": "typ", "fq": 2.000,
     "j_per_ps": 15.0, "j_dcd_ps": 20.0, "din_ps": (175.0, 255.0), "rst_jit_ps": 30.0, "out_win_ps": (80.0, 40.0)},
    {"cn": "0p50v_tt_0p595ghz_noisy_clk_io", "tag": "050v_tt", "tmode": "typ", "fq": 0.595,
     "j_per_ps": 25.0, "j_dcd_ps": 35.0, "din_ps": (480.0, 980.0), "rst_jit_ps": 60.0, "out_win_ps": (150.0, 80.0)},
    {"cn": "ff_hold_2p00ghz_noisy_clk_io",   "tag": "ff_hold", "tmode": "min", "fq": 2.000,
     "j_per_ps": 15.0, "j_dcd_ps": 20.0, "din_ps": (145.0, 255.0), "rst_jit_ps": 30.0, "out_win_ps": (80.0, 40.0)},
]


def get_in_out_widths(part_v: Path, mod_name: str) -> tuple[int, int]:
    txt = part_v.read_text()
    m = re.search(rf"module\s+{mod_name}\b.*?;(.*?)(?:\n\s*(?:wire|assign|b0_|\w+_ASAP7_|TCFF))", txt, re.S)
    hdr = m.group(1) if m else txt[:4000]
    mi = re.search(r"input\s+\[(\d+):0\]\s+x_in\b", hdr)
    mo = re.search(r"output\s+\[(\d+):0\]\s+y_out\b", hdr)
    return int(mi.group(1)) + 1, int(mo.group(1)) + 1


def run_baked_job(wave: str, name: str, work_dir: Path, cfg: dict) -> tuple[str, str, dict]:
    cn = cfg["cn"]
    T = 1.0 / cfg["fq"]
    part_v = work_dir / f"{name}_part256.v"
    sdf_p = work_dir / f"{name}_{cfg['tag']}_part256.sdf"
    x_hex = PT_WK / f"{name}_x.hex"
    y_hex = PT_WK / f"{name}_y.hex"
    in_w, out_w = get_in_out_widths(part_v, name)
    n_vecs = len([ln for ln in x_hex.read_text().splitlines() if ln.strip()])

    # Split x_in into 4 independent bit-slices with independent per-cycle launch delays!
    s0 = in_w // 4
    s1 = (2 * in_w) // 4
    s2 = (3 * in_w) // 4
    seed = (abs(hash((name, cn))) ^ 0x51A72026) & 0x7FFFFFFF
    jp, jd = cfg["j_per_ps"] / 1000.0, cfg["j_dcd_ps"] / 1000.0
    dmin, dmax = cfg["din_ps"][0] / 1000.0, cfg["din_ps"][1] / 1000.0
    osu, ohd = cfg["out_win_ps"]

    tb_p = WK / f"tb_noisy_{name}_{cn}.v"
    bp = WK / f"sim_noisy_{name}_{cn}"
    tb_p.write_text(f"""`timescale 1ns/1ps
module tb_noisy_{name};
  reg clk = 1'b0;
  real clk_half_ns = {T/2:.6f};
  integer j_seed = 32'h{seed:08X};
  reg [31:0] io_seed [0:3];
  real j_per_ns, j_dcd_ns, t_hi_ns, t_lo_ns;
  real min_per_ps = 99999.0, max_per_ps = 0.0, min_hi_ps = 99999.0, max_hi_ps = 0.0;
  real min_din_ps = 99999.0, max_din_ps = 0.0;
  real last_clk_t = -100.0, last_out_chg_t = -100.0;
  real min_out_su_ps = 99999.0, min_out_hd_ps = 99999.0;
  integer out_su_v = 0, out_hd_v = 0, out_x_v = 0;
  real d0 = {dmin:.6f}, d1 = {dmin:.6f}, d2 = {dmin:.6f}, d3 = {dmin:.6f};
  reg mon_arm = 1'b0;

  initial begin
    io_seed[0] = 32'h{seed ^ 0x11111111:08X};
    io_seed[1] = 32'h{seed ^ 0x22222222:08X};
    io_seed[2] = 32'h{seed ^ 0x33333333:08X};
    io_seed[3] = 32'h{seed ^ 0x44444444:08X};
    clk = 1'b0; #(clk_half_ns);
    forever begin
      j_per_ns = (({{$random(j_seed)}} % 2001) / 1000.0 - 1.0) * {jp:.6f};
      j_dcd_ns = (({{$random(j_seed)}} % 2001) / 1000.0 - 1.0) * {jd:.6f};
      t_hi_ns = clk_half_ns + j_per_ns * 0.5 + j_dcd_ns;
      t_lo_ns = clk_half_ns + j_per_ns * 0.5 - j_dcd_ns;
      clk = 1'b1;
      if (last_clk_t > 0.0) begin
        if ((($realtime - last_clk_t) * 1000.0) < min_per_ps) min_per_ps = ($realtime - last_clk_t) * 1000.0;
        if ((($realtime - last_clk_t) * 1000.0) > max_per_ps) max_per_ps = ($realtime - last_clk_t) * 1000.0;
      end
      last_clk_t = $realtime;
      if ((t_hi_ns * 1000.0) < min_hi_ps) min_hi_ps = t_hi_ns * 1000.0;
      if ((t_hi_ns * 1000.0) > max_hi_ps) max_hi_ps = t_hi_ns * 1000.0;
      #(t_hi_ns);
      clk = 1'b0;
      #(t_lo_ns);
    end
  end

  function real d_io(input integer grp);
    reg [31:0] nxt; real u, d;
    begin
      nxt = io_seed[grp] * 32'd1664525 + 32'd1013904223;
      io_seed[grp] = nxt;
      u = (nxt[30:15] % 10001) / 10000.0;
      d = {dmin:.6f} + u * {dmax - dmin:.6f};
      if ((d * 1000.0) < min_din_ps) min_din_ps = d * 1000.0;
      if ((d * 1000.0) > max_din_ps) max_din_ps = d * 1000.0;
      d_io = d;
    end
  endfunction

  reg [{in_w-1}:0] x_in = {in_w}'d0;
  wire [{out_w-1}:0] y_out;
  {name} dut (.clk(clk), .x_in(x_in), .y_out(y_out));

  wire y_par = ^y_out;
  always @(y_par) begin
    if (mon_arm) begin
      last_out_chg_t = $realtime;
      if (last_clk_t > 0.0 && $realtime > last_clk_t) begin
        if ((($realtime - last_clk_t) * 1000.0) < min_out_hd_ps) min_out_hd_ps = ($realtime - last_clk_t) * 1000.0;
        if ((($realtime - last_clk_t) * 1000.0) < {ohd:.3f}) out_hd_v = out_hd_v + 1;
      end
    end
  end
  always @(posedge clk) begin
    if (mon_arm) begin
      if (y_par === 1'bx || y_par === 1'bz) out_x_v = out_x_v + 1;
      if (last_out_chg_t > 0.0) begin
        if ((($realtime - last_out_chg_t) * 1000.0) < min_out_su_ps) min_out_su_ps = ($realtime - last_out_chg_t) * 1000.0;
        if ((($realtime - last_out_chg_t) * 1000.0) < {osu:.3f}) out_su_v = out_su_v + 1;
      end
    end
  end
  always @(negedge clk) begin
    d0 = d_io(0); d1 = d_io(1); d2 = d_io(2); d3 = d_io(3);
  end

  reg [{in_w-1}:0] vx [0:{n_vecs-1}];
  reg [{out_w-1}:0] vy [0:{n_vecs-1}];
  reg [{in_w-1}:0] cur_x;
  integer i, errs = 0, x_v = 0, checked = 0;
  reg t0_x = 1'b0;

  initial begin
    $readmemh("{x_hex}", vx);
    $readmemh("{y_hex}", vy);
    $sdf_annotate("{sdf_p}", dut);
    #0.02;
    if (^y_out === 1'bx) t0_x = 1'b1;
    for (i = 0; i < 6; i = i + 1) begin
      @(posedge clk);
      x_in <= #(d0) {in_w}'d0;
    end
    @(posedge clk);
    mon_arm = 1'b1;
    // Drive vx[i] after posedge clk -> captured on next posedge -> 3 pipeline regs -> settled before edge i+4
    for (i = 0; i < {n_vecs + 4}; i = i + 1) begin
      cur_x = (i < {n_vecs}) ? vx[i] : {in_w}'d0;
      x_in[{s0-1}:0]          <= #(d0) cur_x[{s0-1}:0];
      x_in[{s1-1}:{s0}]       <= #(d1) cur_x[{s1-1}:{s0}];
      x_in[{s2-1}:{s1}]       <= #(d2) cur_x[{s2-1}:{s1}];
      x_in[{in_w-1}:{s2}]     <= #(d3) cur_x[{in_w-1}:{s2}];
      @(posedge clk);
      if (i >= 4) begin
        checked = checked + 1;
        if (^y_out === 1'bx || ^y_out === 1'bz) x_v = x_v + 1;
        if (y_out !== vy[i - 4]) begin
          if (errs < 3) $display("[MISMATCH] i=%0d got=%h exp=%h", i-4, y_out, vy[i-4]);
          errs = errs + 1;
        end
      end
    end
    $display("NOISY_MACRO_METRICS per=[%0.1f,%0.1f] hi=[%0.1f,%0.1f] din=[%0.1f,%0.1f] out_su=%0.1f out_hd=%0.1f v_out=%0d/%0d/%0d",
             min_per_ps, max_per_ps, min_hi_ps, max_hi_ps, min_din_ps, max_din_ps, min_out_su_ps, min_out_hd_ps, out_su_v, out_hd_v, out_x_v);
    $display("NOISY_MACRO_SUMMARY macro={name} corner={cn} t0x=%0d checked=%0d errs=%0d xV=%0d", t0_x, checked, errs, x_v);
    $finish;
  end
endmodule
""")
    subprocess.run([IV, "-g2012", "-gspecify", f"-T{cfg['tmode']}", "-o", str(bp), str(LIB), str(part_v), str(tb_p)],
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
    ms = re.search(r"NOISY_MACRO_SUMMARY macro=\S+ corner=\S+ t0x=(\d+) checked=(\d+) errs=(\d+) xV=(\d+)", out)
    mn = re.search(r"NOISY_MACRO_METRICS per=\[([0-9.]+),([0-9.]+)\] hi=\[([0-9.]+),([0-9.]+)\] din=\[([0-9.]+),([0-9.]+)\] out_su=([0-9.]+) out_hd=([0-9.]+) v_out=(\d+)/(\d+)/(\d+)", out)
    t0x = bool(int(ms.group(1))) if ms else False
    chk = int(ms.group(2)) if ms else 0
    er = int(ms.group(3)) if ms else -1
    xv = int(ms.group(4)) if ms else -1
    nm = {
        "period_range_ps": [float(mn.group(1)), float(mn.group(2))],
        "high_pulse_range_ps": [float(mn.group(3)), float(mn.group(4))],
        "input_arrival_range_ps": [float(mn.group(5)), float(mn.group(6))],
        "min_out_setup_ps": float(mn.group(7)),
        "min_out_hold_ps": float(mn.group(8)),
        "out_viols_su_hd_x": [int(mn.group(9)), int(mn.group(10)), int(mn.group(11))],
    } if mn else None
    out_ok = bool(nm) and nm["out_viols_su_hd_x"] == [0, 0, 0]
    ok = (sdf_errs == 0 and sv == 0 and hv == 0 and t0x and chk == n_vecs and er == 0 and xv == 0 and out_ok)
    r = {
        "status": "BIT_EXACT_PASS" if ok else "FAIL",
        "wave": wave, "freq_ghz": cfg["fq"], "sdf_errors": sdf_errs,
        "t0_xboot": t0x, "vectors_checked": chk, "bit_mismatches": er,
        "xprop_violations": xv, "setup_viols": sv, "hold_viols": hv,
        "noisy_metrics": nm, "sim_s": round(dt, 2),
    }
    print(f"  [BAKED:{name:18s}:{cn:30s}] {r['status']:14s} err={er}/{chk} xV={xv} V={sv}/{hv} out={nm['min_out_setup_ps']:.0f}/{nm['min_out_hold_ps']:.0f}ps v={nm['out_viols_su_hd_x']} ({dt:.1f}s)", flush=True)
    return name, cn, r


def run_hfv3_job(name: str, cfg: dict) -> tuple[str, str, dict]:
    cn = cfg["cn"]
    T = 1.0 / cfg["fq"]
    raw = (NET / f"{name}_routed.v").read_text()
    port_decls = [(m.group(1), (int(m.group(2)) - int(m.group(3)) + 1) if m.group(2) else 1, m.group(4))
                  for m in re.finditer(r"^\s*(input|output)\s+(?:\[(\d+):(\d+)\]\s+)?(\w+)\s*;", raw, re.M)]
    part_v = HF_WK / f"{name}_part256.v"
    gold_v = HF_WK / f"{name}_gold.v"
    sdf_p = HF_WK / f"{name}_{cfg['tag']}_part256.sdf"

    seed = (abs(hash((name, cn))) ^ 0x7F312026) & 0x7FFFFFFF
    jp, jd = cfg["j_per_ps"] / 1000.0, cfg["j_dcd_ps"] / 1000.0
    dmin, dmax = cfg["din_ps"][0] / 1000.0, cfg["din_ps"][1] / 1000.0
    rjit = cfg["rst_jit_ps"] / 1000.0
    osu, ohd = cfg["out_win_ps"]

    decls, conns_d, conns_g, drv_lines, out_pars, cmp_exprs, x_exprs, t0_exprs = [], [], [], [], [], [], [], []
    in_idx = 0
    for d, w, nm in port_decls:
        rng = f"[{w-1}:0] " if w > 1 else ""
        if d == "input":
            if nm == "clk": decls.append("  reg clk = 1'b0;")
            elif nm == "rst_n": decls.append("  reg rst_n = 1'b0;")
            else:
                decls.append(f"  reg {rng}{nm} = {w}'h0;")
                nrep = (w + 31) // 32
                grp = in_idx % 4
                in_idx += 1
                drv_lines.append(f"      {nm} <= #(d{grp}) {{{nrep}{{lfsr ^ 32'h{abs(hash(nm)) & 0xFFFF:04X}}}}};")
            conns_d.append(f".{nm}({nm})")
            conns_g.append(f".{nm}({nm})")
        else:
            decls.append(f"  wire {rng}d_{nm}, g_{nm};")
            conns_d.append(f".{nm}(d_{nm})")
            conns_g.append(f".{nm}(g_{nm})")
            out_pars.append(f"^d_{nm}")
            x_exprs.append(f"(^d_{nm} === 1'bx || ^d_{nm} === 1'bz)")
            t0_exprs.append(f"(^d_{nm} === 1'bx)")
            cmp_exprs.append(f"(d_{nm} !== g_{nm})")

    tb_p = WK / f"tb_noisy_{name}_{cn}.v"
    bp = WK / f"sim_noisy_{name}_{cn}"
    tb_p.write_text(f"""`timescale 1ns/1ps
module tb_noisy_{name};
{chr(10).join(decls)}
  real clk_half_ns = {T/2:.6f};
  integer j_seed = 32'h{seed:08X};
  reg [31:0] io_seed [0:3];
  real j_per_ns, j_dcd_ns, t_hi_ns, t_lo_ns;
  real min_per_ps = 99999.0, max_per_ps = 0.0, min_hi_ps = 99999.0, max_hi_ps = 0.0;
  real min_din_ps = 99999.0, max_din_ps = 0.0;
  real last_clk_t = -100.0, last_out_chg_t = -100.0;
  real min_out_su_ps = 99999.0, min_out_hd_ps = 99999.0;
  integer out_su_v = 0, out_hd_v = 0, out_x_v = 0;
  real d0 = {dmin:.6f}, d1 = {dmin:.6f}, d2 = {dmin:.6f}, d3 = {dmin:.6f};
  reg mon_arm = 1'b0;

  initial begin
    io_seed[0] = 32'h{seed ^ 0x11111111:08X};
    io_seed[1] = 32'h{seed ^ 0x22222222:08X};
    io_seed[2] = 32'h{seed ^ 0x33333333:08X};
    io_seed[3] = 32'h{seed ^ 0x44444444:08X};
    clk = 1'b0; #(clk_half_ns);
    forever begin
      j_per_ns = (({{$random(j_seed)}} % 2001) / 1000.0 - 1.0) * {jp:.6f};
      j_dcd_ns = (({{$random(j_seed)}} % 2001) / 1000.0 - 1.0) * {jd:.6f};
      t_hi_ns = clk_half_ns + j_per_ns * 0.5 + j_dcd_ns;
      t_lo_ns = clk_half_ns + j_per_ns * 0.5 - j_dcd_ns;
      clk = 1'b1;
      if (last_clk_t > 0.0) begin
        if ((($realtime - last_clk_t) * 1000.0) < min_per_ps) min_per_ps = ($realtime - last_clk_t) * 1000.0;
        if ((($realtime - last_clk_t) * 1000.0) > max_per_ps) max_per_ps = ($realtime - last_clk_t) * 1000.0;
      end
      last_clk_t = $realtime;
      if ((t_hi_ns * 1000.0) < min_hi_ps) min_hi_ps = t_hi_ns * 1000.0;
      if ((t_hi_ns * 1000.0) > max_hi_ps) max_hi_ps = t_hi_ns * 1000.0;
      #(t_hi_ns);
      clk = 1'b0;
      #(t_lo_ns);
    end
  end

  function real d_io(input integer grp);
    reg [31:0] nxt; real u, d;
    begin
      nxt = io_seed[grp] * 32'd1664525 + 32'd1013904223;
      io_seed[grp] = nxt;
      u = (nxt[30:15] % 10001) / 10000.0;
      d = {dmin:.6f} + u * {dmax - dmin:.6f};
      if ((d * 1000.0) < min_din_ps) min_din_ps = d * 1000.0;
      if ((d * 1000.0) > max_din_ps) max_din_ps = d * 1000.0;
      d_io = d;
    end
  endfunction

  {name} dut({", ".join(conns_d)});
  {name}_gold gold({", ".join(conns_g)});

  wire [{len(out_pars)-1}:0] mon_outs = {{{", ".join(out_pars)}}};
  always @(mon_outs) begin
    if (mon_arm) begin
      last_out_chg_t = $realtime;
      if (last_clk_t > 0.0 && $realtime > last_clk_t) begin
        if ((($realtime - last_clk_t) * 1000.0) < min_out_hd_ps) min_out_hd_ps = ($realtime - last_clk_t) * 1000.0;
        if ((($realtime - last_clk_t) * 1000.0) < {ohd:.3f}) out_hd_v = out_hd_v + 1;
      end
    end
  end
  always @(posedge clk) begin
    if (mon_arm) begin
      if (^mon_outs === 1'bx || ^mon_outs === 1'bz) out_x_v = out_x_v + 1;
      if (last_out_chg_t > 0.0) begin
        if ((($realtime - last_out_chg_t) * 1000.0) < min_out_su_ps) min_out_su_ps = ($realtime - last_out_chg_t) * 1000.0;
        if ((($realtime - last_out_chg_t) * 1000.0) < {osu:.3f}) out_su_v = out_su_v + 1;
      end
    end
  end
  always @(negedge clk) begin
    d0 = d_io(0); d1 = d_io(1); d2 = d_io(2); d3 = d_io(3);
  end

  reg [31:0] lfsr = 32'h1357_9BDF;
  integer k, errs = 0, xerr = 0;
  reg t0_x = 1'b0;
  initial begin
    $sdf_annotate("{sdf_p}", dut);
    #0.02;
    if ({" || ".join(t0_exprs)}) t0_x = 1'b1;
    rst_n = 1'b0;
    repeat (10) @(posedge clk);
    // Randomized rst_n deassertion phase jitter (well away from setup/recovery edge)
    #({dmin + (dmax - dmin) * 0.5:.6f} + (({{$random(j_seed)}} % 2001)/1000.0 - 1.0) * {rjit:.6f});
    rst_n = 1'b1;
    @(posedge clk);
    mon_arm = 1'b1;
    for (k = 0; k < 96; k = k + 1) begin
      lfsr = {{lfsr[30:0], lfsr[31]^lfsr[21]^lfsr[1]^lfsr[0]}};
{chr(10).join(drv_lines)}
      @(posedge clk);
      if (k >= 16) begin
        if ({" || ".join(x_exprs)}) xerr = xerr + 1;
        if ({" || ".join(cmp_exprs)}) errs = errs + 1;
      end
    end
    $display("NOISY_HFV3_METRICS per=[%0.1f,%0.1f] hi=[%0.1f,%0.1f] din=[%0.1f,%0.1f] out_su=%0.1f out_hd=%0.1f v_out=%0d/%0d/%0d",
             min_per_ps, max_per_ps, min_hi_ps, max_hi_ps, min_din_ps, max_din_ps, min_out_su_ps, min_out_hd_ps, out_su_v, out_hd_v, out_x_v);
    $display("NOISY_HFV3_SUMMARY mod={name} corner={cn} t0x=%0d errs=%0d xerr=%0d", t0_x, errs, xerr);
    $finish;
  end
endmodule
""")
    subprocess.run([IV, "-g2012", "-gspecify", f"-T{cfg['tmode']}", "-o", str(bp), str(LIB), str(part_v), str(gold_v), str(tb_p)],
                   check=True, capture_output=True)
    t0 = time.perf_counter()
    p = subprocess.run([VV, str(bp)], capture_output=True, text=True, timeout=120)
    dt = time.perf_counter() - t0
    out = p.stdout + "\n" + p.stderr
    (WK / f"{name}_{cn}.log").write_text(out)
    sdf_errs = len(re.findall(r"SDF ERROR:", out))
    t_start = 12.0 * T
    sv = hv = rv = 0
    for ln in out.splitlines():
        mm = re.search(r"Timing violation: \$(\w+) at ([0-9.]+)", ln)
        if mm and float(mm.group(2)) >= t_start:
            k = mm.group(1)
            if k == "setup": sv += 1
            elif k == "hold": hv += 1
            else: rv += 1
    ms = re.search(r"NOISY_HFV3_SUMMARY mod=\S+ corner=\S+ t0x=(\d+) errs=(\d+) xerr=(\d+)", out)
    mn = re.search(r"NOISY_HFV3_METRICS per=\[([0-9.]+),([0-9.]+)\] hi=\[([0-9.]+),([0-9.]+)\] din=\[([0-9.]+),([0-9.]+)\] out_su=([0-9.]+) out_hd=([0-9.]+) v_out=(\d+)/(\d+)/(\d+)", out)
    t0x = bool(int(ms.group(1))) if ms else False
    er = int(ms.group(2)) if ms else -1
    xe = int(ms.group(3)) if ms else -1
    nm = {
        "period_range_ps": [float(mn.group(1)), float(mn.group(2))],
        "high_pulse_range_ps": [float(mn.group(3)), float(mn.group(4))],
        "input_arrival_range_ps": [float(mn.group(5)), float(mn.group(6))],
        "min_out_setup_ps": float(mn.group(7)),
        "min_out_hold_ps": float(mn.group(8)),
        "out_viols_su_hd_x": [int(mn.group(9)), int(mn.group(10)), int(mn.group(11))],
    } if mn else None
    out_ok = bool(nm) and nm["out_viols_su_hd_x"] == [0, 0, 0]
    ok = (sdf_errs == 0 and sv == 0 and hv == 0 and rv == 0 and t0x and er == 0 and xe == 0 and out_ok)
    r = {
        "status": "PASS" if ok else "FAIL",
        "freq_ghz": cfg["fq"], "sdf_errors": sdf_errs, "t0_xboot": t0x,
        "mismatches": er, "xprop_violations": xe,
        "setup_viols": sv, "hold_viols": hv, "rec_viols": rv,
        "noisy_metrics": nm, "sim_s": round(dt, 2),
    }
    print(f"  [HFV3 :{name:25s}:{cn:30s}] {r['status']:14s} err={er}/80 xV={xe} V={sv}/{hv}/{rv} out={nm['min_out_setup_ps']:.0f}/{nm['min_out_hold_ps']:.0f}ps v={nm['out_viols_su_hd_x']} ({dt:.1f}s)", flush=True)
    return name, cn, r


def main() -> None:
    t0 = time.perf_counter()
    baked_res: dict[str, dict] = {nm: {"wave": w, "corners": {}} for w, nm, _ in BAKED_TARGETS}
    hfv3_res: dict[str, dict] = {nm: {"corners": {}} for nm in HFV3_MODS}

    print("=== Mandatory noisy_clk_io Signoff: Waves 1-3 (PyTorch .npz vs Silicon) + HFV3 Online Ctrls (36 runs) ===", flush=True)
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs_b = [ex.submit(run_baked_job, w, nm, wd, cfg) for w, nm, wd in BAKED_TARGETS for cfg in CORNERS]
        futs_h = [ex.submit(run_hfv3_job, nm, cfg) for nm in HFV3_MODS for cfg in CORNERS]
        for f in futs_b:
            nm, cn, r = f.result()
            baked_res[nm]["corners"][cn] = r
        for f in futs_h:
            nm, cn, r = f.result()
            hfv3_res[nm]["corners"][cn] = r

    n_b_ok = sum(1 for md in baked_res.values() for c in md["corners"].values() if c["status"] == "BIT_EXACT_PASS")
    n_h_ok = sum(1 for md in hfv3_res.values() for c in md["corners"].values() if c["status"] == "PASS")
    tot_ok = n_b_ok + n_h_ok
    tot = len(BAKED_TARGETS) * len(CORNERS) + len(HFV3_MODS) * len(CORNERS)
    summary = {
        "total_passed": tot_ok,
        "total_runs": tot,
        "baked_waves123_pytorch_bit_exact_passed": n_b_ok,
        "baked_waves123_total": len(BAKED_TARGETS) * len(CORNERS),
        "hfv3_online_ctrl_passed": n_h_ok,
        "hfv3_online_ctrl_total": len(HFV3_MODS) * len(CORNERS),
        "wall_s": round(time.perf_counter() - t0, 1),
        "baked_waves123": baked_res,
        "hfv3_online_ctrls": hfv3_res,
    }
    out_p = GLS / "noisy_clk_io_waves123_hfv3.json"
    out_p.write_text(json.dumps(summary, indent=2))
    print(f"\nDONE: {tot_ok}/{tot} PASS (Waves 1-3 PyTorch Bit-Exact: {n_b_ok}/27, HFV3: {n_h_ok}/9) in {summary['wall_s']}s -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
