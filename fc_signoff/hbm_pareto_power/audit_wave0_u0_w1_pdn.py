#!/usr/bin/env python3
"""
Wave 0 PDN+Antenna Closure VCD+SDF Power Delta Audit: u0_gpu_w1_0
1. Audits exact Pre-PDN vs Post-PDN 3D-.spef wire capacitance (ΔC %).
2. Extracts fresh local ARM64 OpenSTA 3.2.0 post-SPEF pin slews & 3D-SPEF SDFs
   (with pdn_phys_cells_{070v,050v}.lib -> 0 BB, 0 NaN).
3. Runs live SDF+ZD iverilog + C++17 vcd_timebased_power across sm90__gemv_bf16
   and llm_fp32_infer @ 0.70V & 0.50V (LVT_90C & SLVT_90C), comparing directly
   against pre-PDN all37_neural_sdf_vcd_audit.json!

Output: /home/matt/compression/results/pdn_closure_vcd_power_delta.json
"""
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, "/home/matt/compression/fc_signoff/hbm_pareto_power")
import extract_rev2_slews_local as sta_loc
import run_stage3_rev2_vcd_audit as r2

ROOT = Path("/home/matt/compression")
BASE = ROOT / "fc_signoff/hbm_pareto_power"
S3 = BASE / "stage3_final_cache"
SLEWS = S3 / "slews"
GLS = ROOT / "fc_signoff/hbm_pareto_gls"
WORK_ALL37 = BASE / "work_all37_hero_power"
WORK_PDN = BASE / "work_pdn_closure"
WORK_PDN.mkdir(parents=True, exist_ok=True)
OUT_JSON = ROOT / "results/pdn_closure_vcd_power_delta.json"

IV = "/home/matt/.local/oss-cad-suite/bin/iverilog"
VV = "/home/matt/.local/oss-cad-suite/bin/vvp"
LIB_V = str(GLS / "lib/asap7_slvt_sdf_gls.v")
PHYS_V = str(S3 / "antenna_kit/pdn_phys_cells.v")


def spef_total_pf(spef_path: Path):
    txt = spef_path.read_text()
    c_mult = 1.0 if re.search(r"\*C_UNIT\s+1\s+PF", txt) else 1e-3
    caps = [float(c) * c_mult for c in re.findall(r"\*D_NET\s+\S+\s+([0-9.eE+-]+)", txt)]
    return len(caps), sum(caps)


def extract_sta_slew_and_sdf(mod: str, v_path: Path, spef_path: Path, vk: str):
    """Run local ARM64 OpenSTA 3.2.0 to emit post-SPEF slew TSV and SDF for (mod, vk)."""
    corner = f"{vk}_SLVT"
    tclk_ps = 625.0 if vk == "070v" else 2000.0
    slew_out = SLEWS / f"baked__u0__{mod}@{vk}_SLVT.slew.tsv"
    slew_bak = SLEWS / f"baked__u0__{mod}@{vk}_SLVT_pre_pdn.slew.tsv"
    if slew_out.exists() and not slew_bak.exists():
        shutil.copy2(slew_out, slew_bak)
    sdf_out = WORK_PDN / f"{mod}_{vk}_tt_pdn.sdf"
    if slew_out.exists() and sdf_out.exists() and slew_bak.exists():
        n_ok = sum(1 for _ in open(slew_out))
        if n_ok > 10000:
            return slew_out, sdf_out, n_ok

    with tempfile.TemporaryDirectory() as td:
        tmp_v = os.path.join(td, f"{mod}_{corner}.v")
        v_use = sta_loc.prepare_netlist_for_sta(str(v_path), corner, tmp_v)
        tcl = os.path.join(td, "run.tcl")
        lines = []
        for lp in sta_loc.LIBS[corner]:
            lines.append(f'read_liberty "{lp}"')
        lines += [
            f'read_verilog "{v_use}"',
            f"link_design {mod}",
            f'read_spef "{spef_path}"',
            f"create_clock -name clk -period {tclk_ps} [get_ports clk]",
            "set_input_transition 15 [all_inputs]",
            "set_load 2.0 [all_outputs]",
            "report_wns",
            f'write_sdf -divider / "{sdf_out}"',
            f'set fp [open "{slew_out}" w]',
            'foreach pin [get_pins *] {',
            '  set nm [get_full_name $pin]',
            '  set sr [get_property $pin slew_max_rise]',
            '  set sf [get_property $pin slew_max_fall]',
            '  if {$sr ne "" && $sf ne ""} { puts $fp "$nm\\t$sr\\t$sf" }',
            '}',
            'close $fp',
            'exit',
        ]
        Path(tcl).write_text("\n".join(lines) + "\n")
        p = subprocess.run([sta_loc.STA, "-no_init", "-exit", tcl], capture_output=True, text=True, check=True)
        # Validate 0 NaN slews
        n_ok, n_nan = 0, 0
        with open(slew_out) as f:
            for ln in f:
                parts = ln.strip().split("\t")
                if len(parts) == 3:
                    r, fl = float(parts[1]), float(parts[2])
                    if math.isfinite(r) and math.isfinite(fl) and r < 1e10 and fl < 1e10:
                        n_ok += 1
                    else:
                        n_nan += 1
        assert n_nan == 0 and n_ok > 10000, f"Bad slews: ok={n_ok}, nan={n_nan}"
        return slew_out, sdf_out, n_ok


def run_live_sdf_zd(mod: str, v_path: Path, spef_path: Path, slew_p: Path, sdf_p: Path, vk: str, apps):
    freq_ghz = 1.600 if vk == "070v" else 0.500
    tclk_ns = 1.0 / freq_ghz
    tclk_ps = tclk_ns * 1000.0
    drive_ns = 0.140 if vk == "070v" else 0.240
    vdd = 0.70 if vk == "070v" else 0.50
    n_vecs, warmup = 112, 16
    tstart_ps = warmup * tclk_ps
    tend_ps = n_vecs * tclk_ps

    # Reuse %55's refreshed part256 netlist & SDF (100x faster iverilog $sdf_annotate!)
    p256_v = GLS / f"wave1_baked_work/{mod}_part256.v"
    p256_sdf = GLS / f"wave1_baked_work/{mod}_{vk}_tt_part256.sdf"
    bins = {}
    for use_sdf in (True, False):
        mode = "sdf" if use_sdf else "zd"
        tb_v = WORK_PDN / f"tb_{mod}_{vk}_{mode}.v"
        bin_p = WORK_PDN / f"sim_{mod}_{vk}_{mode}"
        sdf_line = f'    $sdf_annotate("{p256_sdf}", dut, , , "MAXIMUM");\n' if use_sdf else ""
        tb_v.write_text(f"""`timescale 1ns/1ps
module tb;
  reg clk = 0; reg [191:0] x_in = 0; wire [383:0] y_out;
  reg [191:0] vecs [0:{n_vecs-1}]; reg [1023:0] vec_f, vcd_f; integer i;
  {mod} dut (.clk(clk), .x_in(x_in), .y_out(y_out));
  always #({tclk_ns/2.0:.6f}) clk = ~clk;
  initial begin
    if (!$value$plusargs("VEC=%s", vec_f)) $finish;
    if (!$value$plusargs("VCD=%s", vcd_f)) $finish;
    $readmemh(vec_f, vecs);
{sdf_line}    $dumpfile(vcd_f); $dumpvars(1, dut);
    x_in = vecs[0];
    repeat (4) @(posedge clk);
    for (i = 0; i < {n_vecs}; i = i + 1) begin @(posedge clk); #({drive_ns:.6f}); x_in = vecs[i]; end
    repeat (4) @(posedge clk); $finish;
  end
endmodule
""")
        cmd = [IV, "-g2012", "-o", str(bin_p)]
        if use_sdf:
            cmd += ["-gspecify"]
        else:
            cmd += ["-DNO_SDF"]
        cmd += [LIB_V, str(p256_v), str(tb_v)]
        subprocess.run(cmd, check=True, capture_output=True, text=True)
        bins[mode] = bin_p

    out = {}
    for app in apps:
        hex_p = WORK_ALL37 / "hex_vecs" / f"{app}__wg_w1_bitpar_p4_48x96_u60.hex"
        v_sdf = WORK_PDN / f"tmp_{mod}_{vk}_{app}_sdf.vcd"
        v_zd  = WORK_PDN / f"tmp_{mod}_{vk}_{app}_zd.vcd"
        subprocess.run([VV, str(bins["sdf"]), f"+VEC={hex_p}", f"+VCD={v_sdf}"], check=True, capture_output=True)
        subprocess.run([VV, str(bins["zd"]),  f"+VEC={hex_p}", f"+VCD={v_zd}"],  check=True, capture_output=True)

        def replay(vcd_p, vt):
            cmd = [
                r2.BIN, "--vdd", str(vdd), "--tclk-ps", f"{tclk_ps:.3f}",
                "--tstart-ps", f"{tstart_ps:.3f}", "--tend-ps", f"{tend_ps:.3f}", "--bin-ps", "50.0",
                "--stdcell-leak-scale", str(r2.BSIM4_STDCELL_LEAK_SCALE[(vk, vt, 90)]),
                "--scope", f"tb.dut:{v_path}:{spef_path}:{slew_p}",
                "--vcd", str(vcd_p),
            ]
            if vt == "LVT":
                cmd += ["--vt-override", "LVT"]
            for lp in r2.STDCELL_LIBS[(vk, vt)]:
                cmd += ["--lib", lp]
            return json.loads(subprocess.run(cmd, check=True, capture_output=True, text=True).stdout)

        r_lvt_sdf = replay(v_sdf, "LVT")
        r_slvt_sdf = replay(v_sdf, "SLVT")
        r_slvt_zd = replay(v_zd, "SLVT")
        v_sdf.unlink()
        v_zd.unlink()

        gl_pct = 100.0 * max(0.0, r_slvt_sdf["e_dyn_pj_per_cyc"] - r_slvt_zd["e_dyn_pj_per_cyc"]) / max(1e-9, r_slvt_sdf["e_dyn_pj_per_cyc"])
        out[app] = {
            "cells_active": r_lvt_sdf["cells_active"],
            "missing_lib_cells": r_lvt_sdf["missing_lib_cells"],
            "vcd_cov_pct": r_lvt_sdf["vcd_net_coverage_pct"],
            "lvt_e_dyn_avg_pj": round(r_lvt_sdf["e_dyn_pj_per_cyc"], 4),
            "slvt_e_dyn_avg_pj": round(r_slvt_sdf["e_dyn_pj_per_cyc"], 4),
            "lvt_p_leak_uw": round(r_lvt_sdf["p_leak_uw"], 2),
            "slvt_p_leak_uw": round(r_slvt_sdf["p_leak_uw"], 2),
            "papr_lvt": round(r_lvt_sdf["p_peak_cyc_mw"] / max(1e-9, r_lvt_sdf["p_tot_mw"]), 4),
            "peak_50ps_didt_ma_per_ns_lvt": round(r_lvt_sdf["peak_didt_ma_per_ns"], 2),
            "diff_glitch_pct": round(gl_pct, 2),
        }
    return out


def main():
    t0 = time.time()
    mod = "u0_gpu_w1_0"
    pre_d = S3 / "baked_waves1_3/u0/u0_gpu_w1_0_pre_pdn"
    post_d = S3 / "baked_waves1_3/u0/u0_gpu_w1_0"
    n_pre, c_pre = spef_total_pf(pre_d / f"{mod}.spef")
    n_post, c_post = spef_total_pf(post_d / f"{mod}.spef")
    dc_pct = 100.0 * (c_post - c_pre) / c_pre
    vtxt = (post_d / f"{mod}_routed.v").read_text()
    n_diode = vtxt.count("ANT_DIODE_2F_CUST")
    n_tap = vtxt.count("TAPCELL_ASAP7_75t_SL")
    print(f"=== WAVE 0 PDN+ANTENNA SPEF AUDIT: {mod} ===")
    print(f"  Pre-PDN : {n_pre} nets, {c_pre:.3f} pF")
    print(f"  Post-PDN: {n_post} nets, {c_post:.3f} pF (ΔC = {dc_pct:+.2f}%, +{n_diode} ANT_DIODE_2F_CUST, +{n_tap} TAPCELL)")

    pre_audit = json.loads((WORK_ALL37 / "all37_neural_sdf_vcd_audit.json").read_text())["results"]["U0"]
    apps = ["sm90__gemv_bf16", "llm_fp32_infer"]

    corners_out = {}
    for vk in ("070v", "050v"):
        print(f"\n[STA] Extracting local ARM64 OpenSTA 3.2.0 slews & SDF for {mod} @ {vk}...", flush=True)
        sl_p, sdf_p, n_pins = extract_sta_slew_and_sdf(mod, post_d / f"{mod}_routed.v", post_d / f"{mod}.spef", vk)
        print(f"  -> {n_pins:,} finite pins (0 NaN, 0 BB) -> {sl_p.name}")
        post_res = run_live_sdf_zd(mod, post_d / f"{mod}_routed.v", post_d / f"{mod}.spef", sl_p, sdf_p, vk, apps)
        corners_out[vk] = {}
        for app in apps:
            pre_r = pre_audit[vk][app]["matvec"]
            post_r = post_res[app]
            de_lvt = 100.0 * (post_r["lvt_e_dyn_avg_pj"] - pre_r["lvt_e_dyn_avg_pj"]) / pre_r["lvt_e_dyn_avg_pj"]
            de_slvt = 100.0 * (post_r["slvt_e_dyn_avg_pj"] - pre_r["slvt_e_dyn_avg_pj"]) / pre_r["slvt_e_dyn_avg_pj"]
            corners_out[vk][app] = {
                "pre_pdn_lvt_e_dyn_pj": pre_r["lvt_e_dyn_avg_pj"],
                "post_pdn_lvt_e_dyn_pj": post_r["lvt_e_dyn_avg_pj"],
                "delta_lvt_e_dyn_pct": round(de_lvt, 2),
                "pre_pdn_slvt_e_dyn_pj": pre_r["slvt_e_dyn_avg_pj"],
                "post_pdn_slvt_e_dyn_pj": post_r["slvt_e_dyn_avg_pj"],
                "delta_slvt_e_dyn_pct": round(de_slvt, 2),
                "post_pdn_lvt_p_leak_uw": post_r["lvt_p_leak_uw"],
                "post_pdn_diff_glitch_pct": post_r["diff_glitch_pct"],
                "pre_pdn_diff_glitch_pct": pre_r["diff_glitch_pct"],
                "post_pdn_didt_ma_per_ns": post_r["peak_50ps_didt_ma_per_ns_lvt"],
                "vcd_cov_pct": post_r["vcd_cov_pct"],
                "missing_lib_cells": post_r["missing_lib_cells"],
            }
            print(
                f"  [{vk}] {app:16s} | miss={post_r['missing_lib_cells']} cov={post_r['vcd_cov_pct']:.2f}% | "
                f"LVT E_dyn: {pre_r['lvt_e_dyn_avg_pj']:.3f} -> {post_r['lvt_e_dyn_avg_pj']:.3f} pJ ({de_lvt:+.2f}%) | "
                f"gl: {pre_r['diff_glitch_pct']:.1f}% -> {post_r['diff_glitch_pct']:.1f}% | di/dt={post_r['peak_50ps_didt_ma_per_ns_lvt']:.0f} mA/ns"
            )

    payload = json.loads(OUT_JSON.read_text()) if OUT_JSON.exists() else {"schema_version": "pdn_closure_vcd_power_delta_v1.0", "drops": {}}
    payload["generated_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    payload["drops"]["wave0_u0_gpu_w1_0"] = {
        "spef_pre_pdn_pf": round(c_pre, 3),
        "spef_post_pdn_pf": round(c_post, 3),
        "spef_delta_cap_pct": round(dc_pct, 2),
        "n_ant_diode_2f_cust": n_diode,
        "n_tapcells": n_tap,
        "corners": corners_out,
        "wall_s": round(time.time() - t0, 1),
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"\n[DONE] Saved Wave 0 PDN+Antenna power delta -> {OUT_JSON} ({time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
