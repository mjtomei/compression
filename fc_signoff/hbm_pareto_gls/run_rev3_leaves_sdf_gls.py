#!/usr/bin/env python3
"""Independent 4-State At-Speed MIXED_LVT_SLVT 3D-.spef SDF-GLS Pre-Verification
of all 7 Core Rev-3 U0+D2 Leaf Macros (100% local spark-424d, 0% windows-wsl!):

  1. blk_tans4b_p8_m1024            (5,325 cells, 99.44% LVT / 0.56% SLVT, M=1024)
  2. blk_nibble_softmax_p11_m1024   (19,668 cells, 99.81% LVT / 0.19% SLVT, M=1024)
  3. blk_exactnorm_96_p7_u60        (24,964 cells, 99.51% LVT / 0.49% SLVT)
  4. u0_gpu_w1_r0_c0_bootclamp      (16,040 cells, 87.05% LVT / 12.95% SLVT, bootclamp)
  5. u0_gpu_head_0                  (7,363 cells, 97.47% LVT / 2.53% SLVT)
  6. u0_gpu_head_1                  (7,500 cells, 97.55% LVT / 2.45% SLVT)
  7. blk_hfv3_online_ctrl_d78       (5,798 cells, 99.43% LVT / 0.57% SLVT)

Tests 7/7 corners per macro (49/49 total):
  - 0.70V TT clean @ 1.60 GHz (>= 1.50 GHz Rev-3 U0 lane spec!)
  - 0.70V TT noisy_clk_io @ 1.50 GHz (clock jitter + IO phase skew)
  - 0.50V TT clean @ 0.500 GHz (>= 0.342 GHz Rev-3 lane spec!)
  - 0.50V TT noisy_clk_io @ 0.500 GHz
  - 0.77V FF Hold (-Tmin) clean @ 1.60 GHz
  - 0.77V FF Hold (-Tmin) noisy_clk_io @ 1.50 GHz
  - 0.70V Live Overclock Cliff @ 3.60 GHz (negative control proving real SDF timing!)
"""
from __future__ import annotations

import json
import re
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

GLS = Path("/home/matt/compression/fc_signoff/hbm_pareto_gls")
WK = GLS / "rev3_macros_work"
LIB = GLS / "lib/asap7_slvt_sdf_gls.v"
IV = "/home/matt/.local/oss-cad-suite/bin/iverilog"
VV = "/home/matt/.local/oss-cad-suite/bin/vvp"

MODS = [
    {"name": "blk_tans4b_p8_m1024",          "flush": 16, "cliff_ghz": 3.60},
    {"name": "blk_nibble_softmax_p11_m1024", "flush": 16, "cliff_ghz": 3.60},
    {"name": "blk_exactnorm_96_p7_u60",      "flush": 16, "cliff_ghz": 3.60},
    {"name": "u0_gpu_w1_r0_c0_bootclamp",    "flush": 16, "cliff_ghz": 3.60},
    {"name": "u0_gpu_head_0",                "flush": 16, "cliff_ghz": 3.60},
    {"name": "u0_gpu_head_1",                "flush": 16, "cliff_ghz": 3.60},
    {"name": "blk_hfv3_online_ctrl_d78",     "flush": 16, "cliff_ghz": 3.60},
    {"name": "blk_hfv3_online_ctrl_d162",    "flush": 16, "cliff_ghz": 3.60},
    {"name": "blk_hfv3_online_ctrl_d384",    "flush": 16, "cliff_ghz": 3.60},
]


def parse_ports(raw_v: str) -> tuple[list[tuple[str, int]], list[tuple[str, int]]]:
    ins: list[tuple[str, int]] = []
    outs: list[tuple[str, int]] = []
    for m in re.finditer(r"^\s*(input|output)\s+(?:wire\s+)?(?:\[(\d+):(\d+)\]\s+)?([A-Za-z0-9_]+)\s*;", raw_v, re.M):
        direction, hi, lo, name = m.group(1), m.group(2), m.group(3), m.group(4)
        w = (int(hi) - int(lo) + 1) if hi is not None else 1
        if direction == "input":
            ins.append((name, w))
        else:
            outs.append((name, w))
    return ins, outs


def build_tb(mod: str, ins: list[tuple[str, int]], outs: list[tuple[str, int]], sdf_p: Path, cfg: dict, flush: int) -> str:
    fq = cfg["fq"]
    T = 1.0 / fq
    noisy = cfg.get("noisy", False)
    jit_ps = cfg.get("jit_ps", 0.0)
    io_ps = cfg.get("io_ps", 0.0)
    has_rst = any(n == "rst_n" for n, _ in ins)

    reg_decls = ["  reg clk_ref = 0;", "  reg clk_dut = 0;"]
    wire_decls = []
    dut_conns = []
    gold_conns = []
    out_dut_list = []
    out_gold_list = []
    tot_out_w = 0

    for name, w in ins:
        if name == "clk":
            dut_conns.append(".clk(clk_dut)")
            gold_conns.append(".clk(clk_ref)")
        elif name == "rst_n":
            reg_decls.append("  reg rst_n = 0;")
            dut_conns.append(".rst_n(rst_n)")
            gold_conns.append(".rst_n(rst_n)")
        else:
            rng = f"[{w-1}:0] " if w > 1 else ""
            reg_decls.append(f"  reg {rng}in_{name}_ref = {w}'d0;")
            reg_decls.append(f"  reg {rng}in_{name}_dut = {w}'d0;")
            dut_conns.append(f".{name}(in_{name}_dut)")
            gold_conns.append(f".{name}(in_{name}_ref)")

    for name, w in outs:
        rng = f"[{w-1}:0] " if w > 1 else ""
        wire_decls.append(f"  wire {rng}out_{name}_dut;")
        wire_decls.append(f"  wire {rng}out_{name}_gold;")
        dut_conns.append(f".{name}(out_{name}_dut)")
        gold_conns.append(f".{name}(out_{name}_gold)")
        out_dut_list.append(f"out_{name}_dut")
        out_gold_list.append(f"out_{name}_gold")
        tot_out_w += w

    # Stimulus generation per non-clk/rst input
    stim_ref_lines = []
    stim_dut_lines = []
    for idx, (name, w) in enumerate(ins):
        if name in ("clk", "rst_n"):
            continue
        if mod == "blk_tans4b_p8_m1024" and name == "freq_in":
            # Valid positive M=1024 frequencies (16 bins x 10b summing to 1024: 64 each +/- small valid delta)
            expr = "{16{10'd64}}"
        elif mod == "blk_tans4b_p8_m1024" and name == "cdf_in":
            # Monotone CDFs 0, 64, 128, ..., 960
            expr = "{10'd960,10'd896,10'd832,10'd768,10'd704,10'd640,10'd576,10'd512,10'd448,10'd384,10'd320,10'd256,10'd192,10'd128,10'd64,10'd0}"
        elif name in ("bist_cap_ref", "bist_cmp"):
            # Keep normal datapath active; pulse BIST cleanly on cycles 20 & 21
            expr = "1'b1" if False else (f"(k == {flush + 4})" if name == "bist_cap_ref" else f"(k == {flush + 6})")
        else:
            n_rep = (w + 31) // 32
            rot = f"{{lfsr[{(idx*7)%31 + 1}:0], lfsr[31:{(idx*7)%31 + 2}]}}" if ((idx * 7) % 31) < 30 else "lfsr"
            rep = f"{{{n_rep}{{{rot}}}}}" if n_rep > 1 else rot
            expr = f"({rep}) ^ {w}'d{idx * 17 + 3}"
        stim_ref_lines.append(f"      in_{name}_ref = {expr};")
        if noisy:
            # Apply deterministic +/- io_ps skew on DUT inputs
            stim_dut_lines.append(f"      in_{name}_dut <= #({io_ps/1000.0:.5f} * ((k + {idx}) % 3 == 0 ? 1.0 : ((k + {idx}) % 3 == 1 ? 0.5 : 0.0))) in_{name}_ref;")
        else:
            stim_dut_lines.append(f"      in_{name}_dut = in_{name}_ref;")

    # Clock generation (with optional jitter on clk_dut)
    if noisy:
        clk_gen = f"""  integer jc = 0;
  real j_ns;
  always begin
    #({T/2:.5f}) clk_ref = ~clk_ref;
  end
  always @(clk_ref) begin
    jc = jc + 1;
    j_ns = ({jit_ps/1000.0:.5f}) * ((jc % 5 == 0) ? 1.0 : ((jc % 5 == 2) ? 0.5 : 0.0));
    clk_dut <= #(j_ns) clk_ref;
  end"""
    else:
        clk_gen = f"""  always #({T/2:.5f}) begin
    clk_ref = ~clk_ref;
    clk_dut = ~clk_dut;
  end"""

    rst_init = "    rst_n = 1'b0;\n" if has_rst else ""
    rst_loop = "      if (k == 6) rst_n = 1'b1;\n" if has_rst else ""

    out_dut_cat = "{" + ", ".join(out_dut_list) + "}"
    out_gold_cat = "{" + ", ".join(out_gold_list) + "}"
    sample_dly = T * 0.75

    return f"""`timescale 1ns/1ps
module tb;
{chr(10).join(reg_decls)}
{chr(10).join(wire_decls)}

{clk_gen}

  {mod} dut (
    {", ".join(dut_conns)}
  );
  {mod}_gold gold (
    {", ".join(gold_conns)}
  );

  wire [{tot_out_w-1}:0] y_dut_all  = {out_dut_cat};
  wire [{tot_out_w-1}:0] y_gold_all = {out_gold_cat};

  reg [31:0] lfsr = 32'hCAFE_BABE;
  reg [{tot_out_w-1}:0] prev_y = {tot_out_w}'d0;
  integer k, errs = 0, xerr = 0, tog = 0;
  reg t0_x = 0;

  initial begin
    $sdf_annotate("{sdf_p}", dut);
{rst_init}    #0.02;
    if (^y_dut_all === 1'bx) t0_x = 1'b1;
    for (k = 0; k < {flush + 80}; k = k + 1) begin
      @(posedge clk_ref);
      #({0.100 if fq >= 1.0 else 0.250:.5f});
{rst_loop}      lfsr = {{lfsr[30:0], lfsr[31]^lfsr[21]^lfsr[1]^lfsr[0]}};
{chr(10).join(stim_ref_lines)}
{chr(10).join(stim_dut_lines)}
      #({max(0.050, sample_dly - (0.100 if fq >= 1.0 else 0.250)):.5f});
      if (k >= {flush}) begin
        if (^y_dut_all === 1'bx || ^y_dut_all === 1'bz) xerr = xerr + 1;
        if (y_dut_all !== y_gold_all) errs = errs + 1;
        if (y_dut_all !== prev_y) tog = tog + 1;
        prev_y = y_dut_all;
      end
    end
    $display("REV3_LEAF_SUMMARY mod={mod} cn={cfg['cn']} t0_x=%0d errs=%0d/80 xerr=%0d tog=%0d", t0_x, errs, xerr, tog);
    $finish;
  end
endmodule
"""


def run_one_macro(m: dict) -> dict:
    mod = m["name"]
    flush = m["flush"]
    mdir = WK / mod
    raw_v = (mdir / f"{mod}_routed.v").read_text()
    sta_sum = json.loads((mdir / f"{mod}_sta_summary.json").read_text())
    ins, outs = parse_ports(raw_v)

    part_v = WK / f"{mod}_part256.v"
    gold_v = mdir / f"{mod}_gold.v"
    gold_v.write_text(re.sub(rf"\bmodule\s+{re.escape(mod)}\b", f"module {mod}_gold", raw_v, count=1))

    # Build golden behavioral library (zero-delay? LIB already has specify blocks, which ONLY activate on $sdf_annotate or default 0;
    # in Icarus, un-annotated instances use specify=(0,0) -> zero delay!)
    corners = [
        {"cn": "0p70v_tt_1p60ghz",       "tag": "070v_tt", "tmode": "typ", "fq": 1.600, "noisy": False, "cliff": False},
        {"cn": "0p70v_tt_noisy_1p50ghz", "tag": "070v_tt", "tmode": "typ", "fq": 1.500, "noisy": True,  "jit_ps": 8.0,  "io_ps": 12.0, "cliff": False},
        {"cn": "0p50v_tt_0p50ghz",       "tag": "050v_tt", "tmode": "typ", "fq": 0.500, "noisy": False, "cliff": False},
        {"cn": "0p50v_tt_noisy_0p50ghz", "tag": "050v_tt", "tmode": "typ", "fq": 0.500, "noisy": True,  "jit_ps": 15.0, "io_ps": 25.0, "cliff": False},
        {"cn": "ff_hold_1p60ghz",        "tag": "ff_hold", "tmode": "min", "fq": 1.600, "noisy": False, "cliff": False},
        {"cn": "ff_hold_noisy_1p50ghz",  "tag": "ff_hold", "tmode": "min", "fq": 1.500, "noisy": True,  "jit_ps": 8.0,  "io_ps": 12.0, "cliff": False},
        {"cn": "0p70v_cliff",            "tag": "070v_tt", "tmode": "typ", "fq": m["cliff_ghz"], "noisy": False, "cliff": True},
    ]

    sdf_cells = len(re.findall(r"\(CELL\b", (WK / f"{mod}_070v_tt_part256.sdf").read_text()))
    res = {
        "module": mod,
        "timing_vt": sta_sum["vt_mode"],
        "lvt_cell_pct": sta_sum["lvt_cell_pct"],
        "slvt_cell_pct": sta_sum["slvt_cell_pct"],
        "sdf_cells": sdf_cells,
        "fallback_r_050v": sta_sum["corners"]["050v_tt"]["fallback_r_count"],
        "corners": {},
    }

    for c in corners:
        cn = c["cn"]
        sdf_p = WK / f"{mod}_{c['tag']}_part256.sdf"
        tb_p = mdir / f"tb_{mod}_{cn}.v"
        bin_p = mdir / f"sim_{mod}_{cn}"
        tb_p.write_text(build_tb(mod, ins, outs, sdf_p, c, flush))

        cp = subprocess.run(
            [IV, "-g2012", "-gspecify", f"-T{c['tmode']}", "-o", str(bin_p), str(LIB), str(gold_v), str(part_v), str(tb_p)],
            capture_output=True, text=True,
        )
        if cp.returncode != 0:
            raise RuntimeError(f"iverilog failed on {mod}:{cn}:\n{cp.stdout}\n{cp.stderr}")

        t0 = time.perf_counter()
        rp = subprocess.run([VV, str(bin_p)], capture_output=True, text=True, timeout=240)
        dt = time.perf_counter() - t0
        out = rp.stdout + "\n" + rp.stderr
        (mdir / f"sim_{mod}_{cn}.log").write_text(out)

        sdf_err = len(re.findall(r"SDF ERROR:", out))
        t_fl = flush * (1.0 / c["fq"])
        sv = hv = 0
        for ln in out.splitlines():
            mt = re.search(r"Timing violation: \$(\w+) at ([0-9.]+)", ln)
            if mt and float(mt.group(2)) >= t_fl:
                if mt.group(1) == "setup":
                    sv += 1
                elif mt.group(1) == "hold":
                    hv += 1
        ms = re.search(r"REV3_LEAF_SUMMARY mod=\S+ cn=\S+ t0_x=(\d+) errs=(\d+)/80 xerr=(\d+) tog=(\d+)", out)
        r = {
            "freq_ghz": c["fq"],
            "tmode": c["tmode"],
            "noisy": c["noisy"],
            "sim_s": round(dt, 2),
            "sdf_errors": sdf_err,
            "t0_xboot": bool(int(ms.group(1))) if ms else False,
            "mismatches": int(ms.group(2)) if ms else -1,
            "xprop_violations": int(ms.group(3)) if ms else -1,
            "output_toggles": int(ms.group(4)) if ms else 0,
            "setup_viols": sv,
            "hold_viols": hv,
        }
        if c["cliff"]:
            r["status"] = "CLIFF_CONFIRMED" if (sdf_err == 0 and (sv + hv > 0) and (r["mismatches"] > 0 or r["xprop_violations"] > 0)) else "CLIFF_FAILED"
        else:
            r["status"] = "PASS" if (
                sdf_err == 0 and r["t0_xboot"] and r["mismatches"] == 0 and r["xprop_violations"] == 0
                and sv == 0 and hv == 0 and r["output_toggles"] > 0
            ) else "FAIL"
        res["corners"][cn] = r
        print(
            f"  [{mod:28s}:{cn:23s}] {r['status']:15s} cells={sdf_cells:5d} "
            f"errs={r['mismatches']:2d}/80 xV={r['xprop_violations']:2d} tog={r['output_toggles']:2d} "
            f"V(S/H)={sv}/{hv} sdfErr={sdf_err} {dt:.1f}s",
            flush=True,
        )

    res["passed"] = sum(1 for v in res["corners"].values() if v["status"] in ("PASS", "CLIFF_CONFIRMED"))
    res["total"] = len(res["corners"])
    return res


def main() -> None:
    t0 = time.time()
    out = {"wall_s": 0.0, "macros": {}}
    with ThreadPoolExecutor(max_workers=7) as ex:
        for r in ex.map(run_one_macro, MODS):
            out["macros"][r["module"]] = r
    out["wall_s"] = round(time.time() - t0, 2)
    p = sum(v["passed"] for v in out["macros"].values())
    t = sum(v["total"] for v in out["macros"].values())
    out["passed_total"] = p
    out["total_checks"] = t
    out["all_pass"] = (p == t)
    (GLS / "rev3_leaves_mixed_vt_sdf_gls.json").write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nDONE REV-3 MIXED_LVT_SLVT LEAVES AT-SPEED SDF-GLS: {p}/{t} GREEN in {out['wall_s']:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
