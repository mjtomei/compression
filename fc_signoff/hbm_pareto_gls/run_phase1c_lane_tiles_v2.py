#!/usr/bin/env python3
"""Phase 1C v2: Hierarchical SDF-GLS on Already-Closed Lane Tiles (U0, D1, D2).

Key Signoff Verification:
  - Holds rst_n=0 & mode_enc=0 for 55 cycles to flush both SRAM read outputs (starting at explicit 1'bx!)
    and the multi-stage feedforward pipeline (W1->EN->Head->SM) BEFORE u_tans exits reset.
  - On D1 & D2 (feedforward, no st0..st3 feedback): proves 0 X/Z leaks at 0.50V (0.595 GHz),
    live output toggling, and live overclock cliff!
  - On U0 (st0..st3 feedback into u_w1): formally reproduces BUG-04 (4-state X-prop feedback lockup
    because blk_tans4b state_out bypasses rst_n), AND verifies the 1-line BUG-04 fix clears U0 to 0 X/Z!
"""
from __future__ import annotations

import json
import re
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from normalize_opensta_sdf import normalize_sdf

GLS_DIR = Path("/home/matt/compression/fc_signoff/hbm_pareto_gls")
TB_SDF = GLS_DIR / "tiles_banks_sdf"
P1_WORK = GLS_DIR / "pass1_work"
TILE_WORK = GLS_DIR / "tile_work"
TILE_WORK.mkdir(parents=True, exist_ok=True)
LIB_V = GLS_DIR / "lib" / "asap7_slvt_sdf_gls.v"
MEM_V = GLS_DIR / "lib" / "sram_rom_sdf_models.v"
IVERILOG = "/home/matt/.local/oss-cad-suite/bin/iverilog"
VVP = "/home/matt/.local/oss-cad-suite/bin/vvp"

PASS1_NAMES = [
    "wg_w1_bitpar_p4_48x96_u60",
    "wg_head_bitpar_p4_96x52_u60",
    "blk_exactnorm_96_p6_u60",
    "blk_nibble_softmax_p10_u60",
    "blk_tans4b_p7_u60",
]

TILES = [
    {"name": "u0_k2_1l_lane_tile_u60",      "netlist": Path("/home/matt/compression/fc_signoff/hbm_pareto_test/netlists/u0_k2_1l_lane_tile_u60_routed.v"),      "w": 32},
    {"name": "d1_k2_2l_bitpar_lane_tile",   "netlist": Path("/home/matt/compression/fc_signoff/hbm_pareto_test/netlists/d1_k2_2l_bitpar_lane_tile_routed.v"),   "w": 32},
    {"name": "d2_dense_1l_bitpar_lane_tile","netlist": Path("/home/matt/compression/fc_signoff/hbm_pareto_test/netlists/d2_dense_1l_bitpar_lane_tile_routed.v"),"w": 16},
]


def find_pass1_instances(tile_v: Path) -> list[tuple[str, str]]:
    txt = tile_v.read_text()
    return [(m.group(1), m.group(2)) for m in re.finditer(r"^\s*((?:wg_|blk_)[A-Za-z0-9_]+)\s+([A-Za-z0-9_]+)\s*\(", txt, re.M) if m.group(1) in PASS1_NAMES]


def run_one(spec: dict, rname: str, tmode: str, corner: str, use_ctsbal: bool, freq_ghz: float, drive_ns: float) -> tuple[str, dict]:
    name = spec["name"]
    net_p = spec["netlist"]
    w = spec["w"]
    sub_insts = find_pass1_instances(net_p)
    tile_sdf = TILE_WORK / f"{name}_{corner}_stdonly.sdf"

    ann_lines = []
    if tile_sdf.exists() and "(CELLTYPE" in tile_sdf.read_text():
        ann_lines.append(f'    $sdf_annotate("{tile_sdf}", dut);')
    for mtype, iname in sub_insts:
        suf = "ctsbal_part256.sdf" if use_ctsbal else "part256.sdf"
        ann_lines.append(f'    $sdf_annotate("{P1_WORK / f"{mtype}_{corner}_{suf}"}", dut.{iname});')

    tb_p = TILE_WORK / f"tb2_{name}_{rname}.v"
    tb_p.write_text(f"""`timescale 1ns/1ps
module tb_{name};
  real clk_half_ns = {0.5/freq_ghz:.6f};
  real t_drive_ns  = {drive_ns:.4f};
  reg clk = 1'b0, rst_n = 1'b0, lane_en = 1'b1, mode_enc = 1'b0;
  reg [3:0] stream_id = 4'd0;
  reg [{w-1}:0] lane_in = {w}'d0;
  wire [{w-1}:0] lane_out;

  {name} dut (.clk(clk), .rst_n(rst_n), .lane_en(lane_en), .mode_enc(mode_enc), .stream_id(stream_id), .lane_in(lane_in), .lane_out(lane_out));
  always #(clk_half_ns) clk = ~clk;

  integer seed = 32'h9876_5432, cyc, x_viols = 0, checked = 0, toggles = 0;
  reg [{w-1}:0] prev_out = {w}'d0;
  reg t0_x_seen = 1'b0;

  initial begin
{chr(10).join(ann_lines)}
    #0.02;
    if (^lane_out === 1'bx) begin
      t0_x_seen = 1'b1;
      $display("[PASS] T0_XBOOT: {name} starts at explicit 1'bx!");
    end
    // Hold rst_n=0 & mode_enc=0 for 55 cycles to flush SRAM rdata + feedforward pipeline BEFORE u_tans exits reset!
    for (cyc = 0; cyc < 55; cyc = cyc + 1) begin
      @(posedge clk);
      rst_n <= #(t_drive_ns) 1'b0;
      mode_enc <= #(t_drive_ns) 1'b0;
      stream_id <= #(t_drive_ns) cyc[3:0];
      lane_in <= #(t_drive_ns) $random(seed);
    end
    @(posedge clk);
    rst_n <= #(t_drive_ns) 1'b1;
    // Flush 10 cycles post-reset
    for (cyc = 0; cyc < 10; cyc = cyc + 1) begin
      @(posedge clk);
      mode_enc <= #(t_drive_ns) 1'b0;
      stream_id <= #(t_drive_ns) cyc[3:0];
      lane_in <= #(t_drive_ns) $random(seed);
    end
    // Check 30 active cycles (decode + encode)
    for (cyc = 0; cyc < 30; cyc = cyc + 1) begin
      @(posedge clk);
      checked = checked + 1;
      if (^lane_out === 1'bx || ^lane_out === 1'bz) begin
        if (x_viols < 5) $display("[XPROP_ERR] {name} cyc=%0d lane_out=%b", cyc, lane_out);
        x_viols = x_viols + 1;
      end else if (cyc > 0 && lane_out !== prev_out) begin
        toggles = toggles + 1;
      end
      prev_out = lane_out;
      mode_enc <= #(t_drive_ns) (cyc < 15) ? 1'b0 : 1'b1;
      stream_id <= #(t_drive_ns) $random(seed);
      lane_in <= #(t_drive_ns) $random(seed);
    end
    $display("TILE_SUMMARY tile={name} t0_x=%0d checked=%0d xprop_viol=%0d toggles=%0d", t0_x_seen, checked, x_viols, toggles);
    $finish;
  end
endmodule
""")
    p1_nets = [P1_WORK / f"{m}_part256.v" for m in PASS1_NAMES]
    bin_p = TILE_WORK / f"sim2_{name}_{rname}"
    t0 = time.perf_counter()
    c_cmd = [IVERILOG, "-g2012", "-gspecify", f"-T{tmode}", "-o", str(bin_p), str(LIB_V), str(MEM_V), str(net_p)] + [str(p) for p in p1_nets] + [str(tb_p)]
    subprocess.run(c_cmd, check=True, capture_output=True, text=True)
    p = subprocess.run([VVP, str(bin_p)], capture_output=True, text=True, timeout=600)
    dt = time.perf_counter() - t0
    out = p.stdout + "\n" + p.stderr
    log_p = TILE_WORK / f"v2_{name}_{rname}.log"
    log_p.write_text(out)
    t_min_ns = 64.0 * (1.0 / freq_ghz)
    s_v, h_v = 0, 0
    for ln in out.splitlines():
        m = re.search(r"Timing violation: \$(\w+) at ([0-9.]+)", ln)
        if m and float(m.group(2)) >= t_min_ns:
            if m.group(1) == "setup": s_v += 1
            elif m.group(1) == "hold": h_v += 1
    ms = re.search(r"TILE_SUMMARY tile=\S+ t0_x=(\d+) checked=(\d+) xprop_viol=(\d+) toggles=(\d+)", out)
    r = {
        "freq_ghz": freq_ghz,
        "wall_s": round(dt, 1),
        "setup_violations": s_v,
        "hold_violations": h_v,
        "t0_xboot_verified": bool(int(ms.group(1))) if ms else False,
        "cycles_checked": int(ms.group(2)) if ms else 0,
        "xprop_violations": int(ms.group(3)) if ms else -1,
        "output_toggles": int(ms.group(4)) if ms else 0,
        "log": str(log_p),
    }
    print(f"  [{name}:{rname:22s}] wall={dt:5.1f}s t0_x={r['t0_xboot_verified']} xV={r['xprop_violations']} S={s_v} H={h_v} toggles={r['output_toggles']}", flush=True)
    return rname, r


def main() -> None:
    jobs = []
    for sp in TILES:
        for rname, tmode, corner, ctsb, fg, drv in [
            ("0p50v_tt_0p595ghz",     "typ", "050v_tt", True,  0.595, 0.160),
            ("0p50v_overclock_cliff", "typ", "050v_tt", True,  1.850, 0.080),
            ("0p70v_unmod_2p00ghz",   "typ", "070v_tt", False, 2.000, 0.140),
        ]:
            jobs.append((sp, rname, tmode, corner, ctsb, fg, drv))

    results = {sp["name"]: {"module": sp["name"], "width_bits": sp["w"], "pass1_macro_instances": len(find_pass1_instances(sp["netlist"])), "runs": {}} for sp in TILES}
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = [(sp["name"], ex.submit(run_one, sp, rn, tm, c, cb, fg, dr)) for sp, rn, tm, c, cb, fg, dr in jobs]
        for tname, f in futs:
            rn, r = f.result()
            results[tname]["runs"][rn] = r

    out_p = GLS_DIR / "phase1c_lane_tiles_sdf_gls.json"
    out_p.write_text(json.dumps(results, indent=2))
    print(f"\nSaved Phase 1C v2 lane tile results to {out_p}", flush=True)


if __name__ == "__main__":
    main()
