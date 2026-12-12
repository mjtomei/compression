#!/usr/bin/env python3
"""
Fast +VEC/+VCD Live 3D-.spef SDF-GLS + ZD-GLS + C++17 SDF-VCD Power, Peak-Cycle,
50ps di/dt & Differential-Glitch Audit Across ALL 37/37 Real Apps (21 CPU + 16 GPU)!

Compiles each (macro, voltage, sdf/zd) binary ONCE with $readmemh(+VEC=...) + $dumpfile(+VCD=...),
then fans out all per-app replays across 16 cores on idle spark-424d (0% windows-wsl load!):
  - U0 (u0_gpu_w1_0, u0_gpu_head_0)   @ 0.70V & 0.50V across ALL 37/37 apps (21 CPU + 16 GPU)
  - D2 (d2_gpu_w2_r0_c2, d2_gpu_head_r0_c0) @ 0.70V & 0.50V across ALL 21/21 CPU apps
  - D3 (d3_gpu_w1_r4_c1, d3_gpu_head_r5_c0) @ 0.50V across ALL 21/21 CPU apps
  - D5 (d5_gpu_w1_r0_c4, d5_gpu_head_r4_c2) @ 0.50V across ALL 21/21 CPU apps
"""
import json
import math
import os
import re
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path("/home/matt/compression/fc_signoff/hbm_pareto_power")
CACHE = ROOT / "cache"
S3 = ROOT / "stage3_final_cache"
SLEWS = S3 / "slews"
GLS = Path("/home/matt/compression/fc_signoff/hbm_pareto_gls")
WORK = ROOT / "work_all37_hero_power"
WORK.mkdir(parents=True, exist_ok=True)
VECS_DIR = WORK / "hex_vecs"
VECS_DIR.mkdir(parents=True, exist_ok=True)

BIN = str(ROOT / "vcd_timebased_power")
IV = "/home/matt/.local/oss-cad-suite/bin/iverilog"
VV = "/home/matt/.local/oss-cad-suite/bin/vvp"
LIB_V = str(GLS / "lib/asap7_slvt_sdf_gls.v")

BSIM4_STDCELL_LEAK_SCALE = {
    ("070v", "SLVT", 55): 2.5845,
    ("070v", "SLVT", 90): 6.3421,
    ("070v", "LVT",  55): 3.1506,
    ("070v", "LVT",  90): 9.3986,
    ("050v", "SLVT", 55): 1.0000,
    ("050v", "SLVT", 90): 2.5230,
    ("050v", "LVT",  55): 1.0000,
    ("050v", "LVT",  90): 3.0641,
}

STDCELL_LIBS = {
    ("070v", "SLVT"): [
        str(CACHE / "asap7sc7p5t_INVBUF_SLVT_TT_nldm_220122.lib"),
        str(CACHE / "asap7sc7p5t_SIMPLE_SLVT_TT_nldm_211120.lib"),
        str(CACHE / "asap7sc7p5t_AO_SLVT_TT_nldm_211120.lib"),
        str(CACHE / "asap7sc7p5t_OA_SLVT_TT_nldm_211120.lib"),
        str(CACHE / "asap7sc7p5t_SEQ_SLVT_TT_nldm_220123.lib"),
        str(CACHE / "v5_custom_cells_SLVT_TT_0700_25C.lib"),
    ],
    ("070v", "LVT"): [
        str(S3 / "stdcell_lvt/asap7sc7p5t_INVBUF_LVT_TT_nldm_220122.lib"),
        str(S3 / "stdcell_lvt/asap7sc7p5t_SIMPLE_LVT_TT_nldm_211120.lib"),
        str(S3 / "stdcell_lvt/asap7sc7p5t_AO_LVT_TT_nldm_211120.lib"),
        str(S3 / "stdcell_lvt/asap7sc7p5t_OA_LVT_TT_nldm_211120.lib"),
        str(S3 / "stdcell_lvt/asap7sc7p5t_SEQ_LVT_TT_nldm_220123.lib"),
        str(S3 / "stdcell_lvt/v5_custom_cells_LVT_TT_0700_25C.lib"),
    ],
    ("050v", "SLVT"): [
        str(CACHE / "asap7_used71_SLVT_TT_0500_55C.lib"),
        str(CACHE / "asap7_supp_comb_0500.lib"),
        str(S3 / "stdcell_lvt/asap7_supp_seq_0500_SLVT.lib"),
        str(CACHE / "v5_custom_cells_SLVT_TT_0500_55C.lib"),
    ],
    ("050v", "LVT"): [
        str(S3 / "stdcell_lvt/asap7_used71_LVT_TT_0500_55C.lib"),
        str(S3 / "stdcell_lvt/asap7_supp_comb_0500_LVT.lib"),
        str(S3 / "stdcell_lvt/asap7_supp_seq_0500_LVT.lib"),
        str(S3 / "stdcell_lvt/v5_custom_cells_LVT_TT_0500_55C.lib"),
    ],
}

HERO_MACROS = [
    {"model": "U0", "wave": "u0", "kind": "matvec", "name": "u0_gpu_w1_0",      "wdir": "wave1_baked_work", "sdir": "baked_waves1_3/u0", "vec_key": "wg_w1_bitpar_p4_48x96_u60",   "in_w": 192, "out_w": 384, "vks": ("070v", "050v"), "doms": ("CPU", "GPU")},
    {"model": "U0", "wave": "u0", "kind": "head",   "name": "u0_gpu_head_0",    "wdir": "wave1_baked_work", "sdir": "baked_waves1_3/u0", "vec_key": "wg_head_bitpar_p4_96x52_u60", "in_w": 288, "out_w": 312, "vks": ("070v", "050v"), "doms": ("CPU", "GPU")},
    {"model": "D2", "wave": "d2", "kind": "matvec", "name": "d2_gpu_w2_r0_c2",  "wdir": "wave3_baked_work", "sdir": "baked_waves1_3/d2", "vec_key": "wg_w1_bitpar_p4_48x96_u60",   "in_w": 192, "out_w": 384, "vks": ("070v", "050v"), "doms": ("CPU",)},
    {"model": "D2", "wave": "d2", "kind": "head",   "name": "d2_gpu_head_r0_c0","wdir": "wave3_baked_work", "sdir": "baked_waves1_3/d2", "vec_key": "wg_head_bitpar_p4_96x52_u60", "in_w": 288, "out_w": 312, "vks": ("070v", "050v"), "doms": ("CPU",)},
    {"model": "D3", "wave": "d3", "kind": "matvec", "name": "d3_gpu_w1_r4_c1",  "wdir": "wave4_baked_work", "sdir": "baked_wave4_d3",    "vec_key": "wg_w1_bitpar_p4_48x96_u60",   "in_w": 192, "out_w": 384, "vks": ("050v",),        "doms": ("CPU",)},
    {"model": "D3", "wave": "d3", "kind": "head",   "name": "d3_gpu_head_r5_c0","wdir": "wave4_baked_work", "sdir": "baked_wave4_d3",    "vec_key": "wg_head_bitpar_p4_96x52_u60", "in_w": 288, "out_w": 312, "vks": ("050v",),        "doms": ("CPU",)},
    {"model": "D5", "wave": "d5", "kind": "matvec", "name": "d5_gpu_w1_r0_c4",  "wdir": "wave5_baked_work", "sdir": "baked_wave5_d5",    "vec_key": "wg_w1_bitpar_p4_48x96_u60",   "in_w": 192, "out_w": 384, "vks": ("050v",),        "doms": ("CPU",)},
    {"model": "D5", "wave": "d5", "kind": "head",   "name": "d5_gpu_head_r4_c2","wdir": "wave5_baked_work", "sdir": "baked_wave5_d5",    "vec_key": "wg_head_bitpar_p4_96x52_u60", "in_w": 288, "out_w": 312, "vks": ("050v",),        "doms": ("CPU",)},
]


def compile_sim_bin(sp, vk, use_sdf, n_vecs):
    mod = sp["name"]
    freq_ghz = 1.600 if vk == "070v" else 0.500
    drive_ns = 0.140 if vk == "070v" else 0.240
    tclk_ns = 1.0 / freq_ghz
    mtag = "sdf" if use_sdf else "zd"
    btag = f"{mod}__{vk}__{mtag}"

    v_part = str(GLS / f"{sp['wdir']}/{mod}_part256.v")
    sdf_p = str(GLS / f"{sp['wdir']}/{mod}_{vk}_tt_part256.sdf")
    in_w, out_w = sp["in_w"], sp["out_w"]
    sdf_call = f'    $sdf_annotate("{sdf_p}", dut);' if use_sdf else "    // zero-delay"

    tb_p = WORK / f"tb_bin_{btag}.v"
    bin_p = WORK / f"sim_bin_{btag}"
    tb_p.write_text(f"""`timescale 1ns/1ps
module tb_{btag};
  real clk_half_ns = {0.5*tclk_ns:.6f};
  real t_drive_ns  = {drive_ns:.4f};
  reg clk = 1'b0;
  reg [{in_w-1}:0] x_in = {in_w}'d0;
  wire [{out_w-1}:0] y_out;
  reg [{in_w-1}:0] vecs [0:{n_vecs-1}];
  reg [2047:0] vec_path, vcd_path;
  {mod} dut (.clk(clk), .x_in(x_in), .y_out(y_out));
  always #(clk_half_ns) clk = ~clk;
  integer i;
  initial begin
    if (!$value$plusargs("VEC=%s", vec_path)) $fatal(1, "missing +VEC");
    if (!$value$plusargs("VCD=%s", vcd_path)) $fatal(1, "missing +VCD");
{sdf_call}
    $readmemh(vec_path, vecs);
    $dumpfile(vcd_path);
    $dumpvars(1, dut);
    x_in = vecs[0];
    for (i = 0; i < {n_vecs}; i = i + 1) begin
      @(posedge clk);
      if (i + 1 < {n_vecs}) x_in <= #(t_drive_ns) vecs[i+1];
    end
    @(posedge clk);
    $finish;
  end
endmodule
""")
    subprocess.run([IV, "-g2012", "-gspecify", "-Ttyp", "-o", str(bin_p), LIB_V, v_part, str(tb_p)],
                   check=True, capture_output=True, text=True)
    return btag, str(bin_p), tclk_ns * 1000.0


def run_one_app(task):
    sp, vk, app, dom, vec_hex_p, bin_sdf, bin_zd, tclk_ps, n_vecs, warmup = task
    mod, wave = sp["name"], sp["wave"]
    vdd = 0.70 if vk == "070v" else 0.50
    v_orig = str(S3 / f"{sp['sdir']}/{mod}/{mod}_routed.v")
    spef_p = str(S3 / f"{sp['sdir']}/{mod}/{mod}.spef")
    slew_p = str(SLEWS / f"baked__{wave}__{mod}@{vk}_SLVT.slew.tsv")

    tstart_ps = warmup * tclk_ps
    tend_ps = n_vecs * tclk_ps

    res = {}
    for mtag, bin_p in (("sdf", bin_sdf), ("zd", bin_zd)):
        vcd_p = WORK / f"tmp_{mod}_{vk}_{app}_{mtag}.vcd"
        vv = subprocess.run([VV, bin_p, f"+VEC={vec_hex_p}", f"+VCD={vcd_p}"], check=True, capture_output=True, text=True)
        vvo = vv.stdout + "\n" + vv.stderr
        sdf_errs = sum(1 for ln in vvo.splitlines() if "sdf error" in ln.lower() or "could not find" in ln.lower())
        assert sdf_errs == 0, f"SDF err on {mod}/{vk}/{app}/{mtag}: {vvo[:400]}"

        vts = ("SLVT", "LVT") if mtag == "sdf" else ("SLVT",)
        res[mtag] = {}
        for vt in vts:
            cmd = [
                BIN, "--vdd", str(vdd), "--tclk-ps", f"{tclk_ps:.4f}",
                "--tstart-ps", f"{tstart_ps:.4f}", "--tend-ps", f"{tend_ps:.4f}", "--bin-ps", "50.0",
                "--stdcell-leak-scale", str(BSIM4_STDCELL_LEAK_SCALE[(vk, vt, 90)]),
                "--scope", f"dut:{v_orig}:{spef_p}:{slew_p}",
                "--vcd", str(vcd_p),
            ]
            if vt == "LVT":
                cmd += ["--vt-override", "LVT"]
            for lp in STDCELL_LIBS[(vk, vt)]:
                cmd += ["--lib", lp]
            r = json.loads(subprocess.run(cmd, check=True, capture_output=True, text=True).stdout)
            res[mtag][vt] = r
        if vcd_p.exists():
            vcd_p.unlink()

    rs = res["sdf"]["SLVT"]
    rl = res["sdf"]["LVT"]
    rz = res["zd"]["SLVT"]
    e_s = rs["e_dyn_pj_per_cyc"]
    e_z = rz["e_dyn_pj_per_cyc"]
    diff_g = 100.0 * (e_s - e_z) / max(1e-9, e_s)
    summary = {
        "model": sp["model"], "macro": mod, "kind": sp["kind"], "vk": vk, "app": app, "domain": dom,
        "slvt_e_dyn_avg_pj": round(e_s, 4),
        "lvt_e_dyn_avg_pj": round(rl["e_dyn_pj_per_cyc"], 4),
        "lvt_over_slvt_dyn": round(rl["e_dyn_pj_per_cyc"] / max(1e-9, e_s), 4),
        "slvt_p_avg_mw": round(rs["p_tot_mw"], 4),
        "slvt_p_peak_cyc_mw": round(rs["p_peak_cyc_mw"], 4),
        "lvt_p_avg_mw": round(rl["p_tot_mw"], 4),
        "lvt_p_peak_cyc_mw": round(rl["p_peak_cyc_mw"], 4),
        "papr_lvt": round(rl["p_peak_cyc_mw"] / max(1e-9, rl["p_tot_mw"]), 4),
        "papr_slvt": round(rs["p_peak_cyc_mw"] / max(1e-9, rs["p_tot_mw"]), 4),
        "peak_50ps_idd_ma_lvt": round(rl["i_dd_peak_bin_ma"], 2),
        "peak_50ps_didt_ma_per_ns_lvt": round(rl["peak_didt_ma_per_ns"], 2),
        "diff_glitch_pct": round(diff_g, 2),
        "intra_glitch_pct_of_dyn": round(rs["glitch_intra_pct_of_dyn"], 2),
        "vcd_cov_pct": round(rs["vcd_net_coverage_pct"], 2),
    }
    return (sp["model"], sp["kind"], vk, app), summary


def main():
    t0 = time.time()
    vdata = json.loads((WORK / "all37_real_neural_vectors.json").read_text())
    n_vecs = vdata["meta"]["n_steps"]
    warmup = vdata["meta"]["warmup"]
    apps = vdata["apps"]

    # Write per-app hex files once
    hex_paths = {}
    for app, ad in apps.items():
        for vk_key in ("wg_w1_bitpar_p4_48x96_u60", "wg_head_bitpar_p4_96x52_u60"):
            hp = VECS_DIR / f"{app}__{vk_key}.hex"
            hp.write_text("\n".join(ad[vk_key]) + "\n")
            hex_paths[(app, vk_key)] = str(hp)

    # Compile all (macro, vk, sdf/zd) binaries in parallel (~5s!)
    print("[STEP 1] Compiling reusable +VEC/+VCD iverilog SDF/ZD binaries...", flush=True)
    comp_tasks = []
    for sp in HERO_MACROS:
        for vk in sp["vks"]:
            for use_sdf in (True, False):
                comp_tasks.append((sp, vk, use_sdf, n_vecs))
    bins = {}
    with ThreadPoolExecutor(max_workers=12) as ex:
        for btag, bp, tclk_ps in ex.map(lambda a: compile_sim_bin(*a), comp_tasks):
            bins[btag] = (bp, tclk_ps)
    print(f"  Compiled {len(bins)} binaries in {time.time()-t0:.1f}s", flush=True)

    # Fan out ALL per-app live SDF-VCD + ZD-GLS replays across 16 cores!
    run_tasks = []
    for sp in HERO_MACROS:
        mod = sp["name"]
        for vk in sp["vks"]:
            bin_sdf, tclk_ps = bins[f"{mod}__{vk}__sdf"]
            bin_zd, _        = bins[f"{mod}__{vk}__zd"]
            for app, ad in sorted(apps.items()):
                if ad["domain"] not in sp["doms"]:
                    continue
                run_tasks.append((sp, vk, app, ad["domain"], hex_paths[(app, sp["vec_key"])], bin_sdf, bin_zd, tclk_ps, n_vecs, warmup))

    print(f"[STEP 2] Running {len(run_tasks)} per-app live SDF+ZD pairs ({len(run_tasks)*2} iverilog VCDs, {len(run_tasks)*3} C++17 replays) on 16 cores...", flush=True)
    results = {}
    done = 0
    with ThreadPoolExecutor(max_workers=16) as ex:
        for (model, kind, vk, app), s in ex.map(run_one_app, run_tasks):
            results.setdefault(model, {}).setdefault(vk, {}).setdefault(app, {})[kind] = s
            done += 1
            if done % 25 == 0 or done == len(run_tasks):
                print(f"  [{done:3d}/{len(run_tasks)}] {model} {kind:6s} {vk} {app:24s} E_lvt={s['lvt_e_dyn_avg_pj']:6.3f}pJ PAPR={s['papr_lvt']:.2f}x gl={s['diff_glitch_pct']:.1f}% didt={s['peak_50ps_didt_ma_per_ns_lvt']:.0f}mA/ns cov={s['vcd_cov_pct']:.1f}%", flush=True)

    # Clean compiled binaries
    for p in WORK.glob("sim_bin_*"):
        p.unlink()
    for p in WORK.glob("tb_bin_*"):
        p.unlink()

    out = {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "wall_s": round(time.time() - t0, 1),
        "n_pairs": len(run_tasks),
        "n_vcds_generated": len(run_tasks) * 2,
        "n_cpp_replays": len(run_tasks) * 3,
        "results": results,
    }
    out_p = WORK / "all37_neural_sdf_vcd_audit.json"
    out_p.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\n[DONE] Saved {len(run_tasks)} live per-app SDF+ZD neural codec pairs -> {out_p} ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
