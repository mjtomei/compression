#!/usr/bin/env python3
"""Step 1: Gold-Standard Cross-Validation of C++17 SDF-VCD Time-Based Power Engine
against %52's real ngspice-42 3,350-FinFET BSIM4 transient (Exp 2 on wg_w1_bitpar_p4_48x96_u60)
AND OpenSTA -global -activity 0.25 vectorless power baselines!
"""
from __future__ import annotations
import json, random, subprocess, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT  = Path("/home/matt/compression/fc_signoff/hbm_pareto_power")
CACHE = ROOT / "cache"
GLS   = Path("/home/matt/compression/fc_signoff/hbm_pareto_gls")
S1    = ROOT / "work_step1"
S1.mkdir(parents=True, exist_ok=True)

ENG = str(ROOT / "vcd_timebased_power")
IV  = "/home/matt/.local/oss-cad-suite/bin/iverilog"
VV  = "/home/matt/.local/oss-cad-suite/bin/vvp"

LIBS_070 = [
    str(CACHE / "asap7sc7p5t_INVBUF_SLVT_TT_nldm_220122.lib"),
    str(CACHE / "asap7sc7p5t_SIMPLE_SLVT_TT_nldm_211120.lib"),
    str(CACHE / "asap7sc7p5t_AO_SLVT_TT_nldm_211120.lib"),
    str(CACHE / "asap7sc7p5t_OA_SLVT_TT_nldm_211120.lib"),
    str(CACHE / "asap7sc7p5t_SEQ_SLVT_TT_nldm_220123.lib"),
    str(CACHE / "v5_custom_cells_SLVT_TT_0700_25C.lib"),
]
LIBS_050 = [
    str(CACHE / "asap7_used71_SLVT_TT_0500_55C.lib"),
    str(CACHE / "asap7_supp_comb_0500.lib"),
    str(CACHE / "asap7_supp_seq_0500.lib"),
    str(CACHE / "v5_custom_cells_SLVT_TT_0500_55C.lib"),
]

W1_V_ORIG = str(GLS / "pass1_netlists/wg_w1_bitpar_p4_48x96_u60_routed.v")
W1_SPEF   = str(CACHE / "wg_w1_bitpar_p4_48x96_u60.spef")
W1_PART   = str(GLS / "pass1_bug03fix_work/wg_w1_bitpar_p4_48x96_u60_part256.v")
LIB_V     = str(GLS / "lib/asap7_slvt_sdf_gls.v")
SDF_070   = str(GLS / "pass1_bug03fix_work/wg_w1_bitpar_p4_48x96_u60_070v_tt_part256.sdf")
SDF_050   = str(GLS / "pass1_bug03fix_work/wg_w1_bitpar_p4_48x96_u60_050v_tt_part256.sdf")
SLEW_070  = str(CACHE / "slews/wg_w1_bitpar_p4_48x96_u60_070v.slew")
SLEW_050  = str(CACHE / "slews/wg_w1_bitpar_p4_48x96_u60_050v.slew")

cone = json.loads((CACHE / "exp2_ch10_cone.json").read_text())
xin_14 = cone["xin_hex_14cyc"]
golden_ch10 = cone["golden_yout_ch10_11cyc"][:10]
inst_list_p = S1 / "exp2_ch10_insts.txt"
inst_list_p.write_text("\n".join(sorted(cone["instances"].keys())) + "\n")

rng = random.Random(20260425)
a25_vecs = []
cur = rng.getrandbits(192)
for _ in range(86):
    mask = 0
    for b in range(192):
        if rng.random() < 0.25:
            mask |= (1 << b)
    cur ^= mask
    a25_vecs.append(f"{cur:048x}")

# Also build static DC leakage test (constant inputs, clock stopped after pipeline settles)
dc_vecs = ["0" * 48] * 12

def run_case(cfg: dict) -> tuple[str, dict]:
    tag = cfg["tag"]
    vecs = cfg["vecs"]
    vdd = cfg["vdd"]
    freq_ghz = cfg["freq_ghz"]
    drive_ns = cfg["drive_ns"]
    use_sdf = cfg["use_sdf"]
    corner = cfg["corner"]
    skip_cyc = cfg["skip_cyc"]
    eval_cyc = cfg["eval_cyc"]
    also_cone = cfg.get("also_cone", False)
    stop_clk_after = cfg.get("stop_clk_after", -1)

    tclk_ns = 1.0 / freq_ghz
    tclk_ps = tclk_ns * 1000.0
    vcd_p = S1 / f"{tag}.vcd"
    tb_p  = S1 / f"tb_{tag}.v"
    bin_p = S1 / f"sim_{tag}"
    sdf_p = SDF_070 if corner == "070v" else SDF_050
    libs  = LIBS_070 if corner == "070v" else LIBS_050
    slew  = SLEW_070 if corner == "070v" else SLEW_050

    vec_lines = "\n".join(f"    vecs[{i}] = 192'h{h};" for i, h in enumerate(vecs))
    sdf_call = f'    $sdf_annotate("{sdf_p}", dut);' if use_sdf else "    // zero-delay mode"
    clk_gen = (
        f"  reg clk_en = 1'b1;\n  always #(clk_half_ns) if (clk_en) clk = ~clk;"
        if stop_clk_after >= 0 else
        f"  always #(clk_half_ns) clk = ~clk;"
    )
    stop_logic = (
        f"    clk_en = 1'b0; clk = 1'b0; #({eval_cyc * tclk_ns:.6f});"
        if stop_clk_after >= 0 else
        "    @(posedge clk);"
    )

    tb_p.write_text(f"""`timescale 1ns/1ps
module tb_{tag};
  real clk_half_ns = {0.5*tclk_ns:.6f};
  real t_drive_ns  = {drive_ns:.4f};
  reg clk = 1'b0;
  reg [191:0] x_in = 192'd0;
  wire [383:0] y_out;
  reg [191:0] vecs [0:{len(vecs)-1}];
  wg_w1_bitpar_p4_48x96_u60 dut (.clk(clk), .x_in(x_in), .y_out(y_out));
{clk_gen}
  integer i;
  initial begin
{sdf_call}
{vec_lines}
    $dumpfile("{vcd_p}");
    $dumpvars(1, dut);
    x_in = vecs[0];
    for (i = 0; i < {len(vecs)}; i = i + 1) begin
      @(posedge clk);
      if (i + 1 < {len(vecs)}) x_in <= #(t_drive_ns) vecs[i+1];
      @(negedge clk);
      if (i >= 3 && i < 13) $display("CH10 cyc=%0d yout_ch10=%0d", i-3, y_out[43:40]);
    end
{stop_logic}
    $finish;
  end
endmodule
""")
    cmd_c = [IV, "-g2012"] + (["-gspecify", "-Ttyp"] if use_sdf else []) + ["-o", str(bin_p), LIB_V, W1_PART, str(tb_p)]
    subprocess.run(cmd_c, check=True, capture_output=True)
    t0 = time.perf_counter()
    p = subprocess.run([VV, str(bin_p)], check=True, capture_output=True, text=True)
    dt_sim = time.perf_counter() - t0
    ch10_obs = []
    for ln in p.stdout.splitlines():
        if "yout_ch10=" in ln:
            s = ln.split("yout_ch10=")[1].strip()
            ch10_obs.append(int(s) if s.isdigit() else s)

    tstart_ps = (skip_cyc + 0.5) * tclk_ps
    tend_ps   = tstart_ps + eval_cyc * tclk_ps
    if stop_clk_after >= 0:
        tstart_ps = (len(vecs) + 0.5) * tclk_ps
        tend_ps   = tstart_ps + eval_cyc * tclk_ps

    out_j = S1 / f"{tag}_full.json"
    out_c = S1 / f"{tag}_cycles.csv"
    out_b = S1 / f"{tag}_bins.csv"
    cmd_p = [
        ENG, "--vdd", f"{vdd:.4f}", "--tclk-ps", f"{tclk_ps:.4f}",
        "--tstart-ps", f"{tstart_ps:.4f}", "--tend-ps", f"{tend_ps:.4f}",
        "--bin-ps", f"{tclk_ps/20.0:.4f}", "--output-load-ff", "12.0",
        "--default-slew-ps", "20.0" if corner == "070v" else "60.0",
        "--scope", f"dut:{W1_V_ORIG}:{W1_SPEF}:{slew}",
        "--vcd", str(vcd_p), "--out-json", str(out_j),
        "--out-cycles", str(out_c), "--out-bins", str(out_b),
    ]
    for lb in libs:
        cmd_p += ["--lib", lb]
    t1 = time.perf_counter()
    subprocess.run(cmd_p, check=True)
    dt_pwr = time.perf_counter() - t1
    res_full = json.loads(out_j.read_text())
    res_full["sim_s"] = round(dt_sim, 2)
    res_full["replay_s"] = round(dt_pwr, 2)
    res_full["ch10_obs"] = ch10_obs
    if also_cone:
        res_full["ch10_bit_exact_40b"] = (ch10_obs == golden_ch10)

    res_cone = None
    if also_cone:
        out_jc = S1 / f"{tag}_cone.json"
        cmd_pc = [
            ENG, "--vdd", f"{vdd:.4f}", "--tclk-ps", f"{tclk_ps:.4f}",
            "--tstart-ps", f"{tstart_ps:.4f}", "--tend-ps", f"{tend_ps:.4f}",
            "--bin-ps", f"{tclk_ps/20.0:.4f}", "--output-load-ff", "12.0",
            "--default-slew-ps", "20.0" if corner == "070v" else "60.0",
            "--scope", f"dut:{W1_V_ORIG}:{W1_SPEF}:{slew}",
            "--vcd", str(vcd_p), "--out-json", str(out_jc),
            "--inst-filter", str(inst_list_p),
        ]
        for lb in libs:
            cmd_pc += ["--lib", lb]
        subprocess.run(cmd_pc, check=True)
        res_cone = json.loads(out_jc.read_text())

    vcd_mb = vcd_p.stat().st_size / 1e6
    vcd_p.unlink()
    bin_p.unlink()
    print(f"[{tag:26s}] VCD={vcd_mb:5.1f}MB sim={dt_sim:4.1f}s rep={dt_pwr:.2f}s cov={res_full['vcd_net_coverage_pct']:.1f}% "
          f"E={res_full['e_tot_pj_per_cyc']:6.3f}pJ (sw={res_full['e_sw_pj_per_cyc']:.3f} int={res_full['e_int_pj_per_cyc']:.3f} "
          f"lk={res_full['e_leak_pj_per_cyc']:.4f} g_intra={res_full['glitch_intra_pct_of_dyn']:4.1f}%) "
          f"PAPR={res_full['papr']:.2f} a={res_full['alpha_eff_nonclk']:.3f} exact={res_full.get('ch10_bit_exact_40b')}", flush=True)
    if res_cone:
        print(f"   -> ch10 cone ({res_cone['cells_active']} cells): E={res_cone['e_tot_pj_per_cyc']*1000:.1f} fJ/cyc "
              f"(sw={res_cone['e_sw_pj_per_cyc']*1000:.1f} int={res_cone['e_int_pj_per_cyc']*1000:.1f} lk={res_cone['e_leak_pj_per_cyc']*1000:.2f})", flush=True)
    return tag, {"full": res_full, "cone": res_cone}

def main():
    cases = [
        {"tag": "exp2_070v_2p00ghz_sdf",  "vecs": xin_14,   "vdd": 0.70, "freq_ghz": 2.000, "drive_ns": 0.140, "use_sdf": True,  "corner": "070v", "skip_cyc": 4, "eval_cyc": 10, "also_cone": True},
        {"tag": "exp2_070v_2p00ghz_zd",   "vecs": xin_14,   "vdd": 0.70, "freq_ghz": 2.000, "drive_ns": 0.140, "use_sdf": False, "corner": "070v", "skip_cyc": 4, "eval_cyc": 10, "also_cone": True},
        {"tag": "exp2_050v_0p595ghz_sdf", "vecs": xin_14,   "vdd": 0.50, "freq_ghz": 0.595, "drive_ns": 0.240, "use_sdf": True,  "corner": "050v", "skip_cyc": 4, "eval_cyc": 10, "also_cone": True},
        {"tag": "exp2_050v_0p595ghz_zd",  "vecs": xin_14,   "vdd": 0.50, "freq_ghz": 0.595, "drive_ns": 0.240, "use_sdf": False, "corner": "050v", "skip_cyc": 4, "eval_cyc": 10, "also_cone": True},
        {"tag": "exp2_050v_0p830ghz_sdf", "vecs": xin_14,   "vdd": 0.50, "freq_ghz": 0.830, "drive_ns": 0.240, "use_sdf": True,  "corner": "050v", "skip_cyc": 4, "eval_cyc": 10, "also_cone": True},
        {"tag": "a25_070v_2p00ghz_sdf",   "vecs": a25_vecs, "vdd": 0.70, "freq_ghz": 2.000, "drive_ns": 0.140, "use_sdf": True,  "corner": "070v", "skip_cyc": 6, "eval_cyc": 80},
        {"tag": "a25_070v_2p00ghz_zd",    "vecs": a25_vecs, "vdd": 0.70, "freq_ghz": 2.000, "drive_ns": 0.140, "use_sdf": False, "corner": "070v", "skip_cyc": 6, "eval_cyc": 80},
        {"tag": "a25_050v_0p595ghz_sdf",  "vecs": a25_vecs, "vdd": 0.50, "freq_ghz": 0.595, "drive_ns": 0.240, "use_sdf": True,  "corner": "050v", "skip_cyc": 6, "eval_cyc": 80},
        {"tag": "a25_050v_0p595ghz_zd",   "vecs": a25_vecs, "vdd": 0.50, "freq_ghz": 0.595, "drive_ns": 0.240, "use_sdf": False, "corner": "050v", "skip_cyc": 6, "eval_cyc": 80},
        {"tag": "dc_leak_070v",           "vecs": dc_vecs,  "vdd": 0.70, "freq_ghz": 2.000, "drive_ns": 0.140, "use_sdf": False, "corner": "070v", "skip_cyc": 6, "eval_cyc": 10, "stop_clk_after": 12},
        {"tag": "dc_leak_050v",           "vecs": dc_vecs,  "vdd": 0.50, "freq_ghz": 0.595, "drive_ns": 0.240, "use_sdf": False, "corner": "050v", "skip_cyc": 6, "eval_cyc": 10, "stop_clk_after": 12},
    ]
    res = {}
    with ThreadPoolExecutor(max_workers=6) as ex:
        for tag, r in ex.map(run_case, cases):
            res[tag] = r

    sta = json.loads((CACHE / "opensta_power_baselines.json").read_text())["wg_w1_bitpar_p4_48x96_u60"]
    e70_sdf = res["exp2_070v_2p00ghz_sdf"]["full"]["e_tot_pj_per_cyc"]
    e70_zd  = res["exp2_070v_2p00ghz_zd"]["full"]["e_tot_pj_per_cyc"]
    e50_sdf = res["exp2_050v_0p595ghz_sdf"]["full"]["e_tot_pj_per_cyc"]
    e50_zd  = res["exp2_050v_0p595ghz_zd"]["full"]["e_tot_pj_per_cyc"]
    e50_83  = res["exp2_050v_0p830ghz_sdf"]["full"]["e_tot_pj_per_cyc"]
    a25_70_sdf = res["a25_070v_2p00ghz_sdf"]["full"]["e_tot_pj_per_cyc"]
    a25_70_zd  = res["a25_070v_2p00ghz_zd"]["full"]["e_tot_pj_per_cyc"]
    a25_50_sdf = res["a25_050v_0p595ghz_sdf"]["full"]["e_tot_pj_per_cyc"]
    a25_50_zd  = res["a25_050v_0p595ghz_zd"]["full"]["e_tot_pj_per_cyc"]

    summary = {
        "module": "wg_w1_bitpar_p4_48x96_u60",
        "spice_exp2_ref": {
            "070v_96ch_tb_a50_pj_cyc": 14.83,
            "070v_96ch_scaled_a25_pj_cyc": 8.222,
            "050v_96ch_tb_a50_pj_cyc": 6.835,
            "050v_over_070v_ratio": 0.4609,
            "opensta_pre_bug03_a25_pj_cyc": 10.255,
            "ch10_core_fj_cyc_070v": 148.62,
            "ch10_xtree_fj_cyc_070v": 225.01,
            "ch10_io_fj_cyc_070v": 15.68,
            "ch10_core_fj_cyc_050v": 68.4,
        },
        "opensta_post_bug03_ref": sta,
        "comparisons": {
            "exp2_070v_sdf_pj_cyc": round(e70_sdf, 4),
            "exp2_070v_zd_pj_cyc": round(e70_zd, 4),
            "exp2_070v_diff_glitch_pct": round(100.0 * (e70_sdf - e70_zd) / e70_sdf, 2),
            "exp2_070v_sdf_over_spice_ratio": round(e70_sdf / 14.83, 4),
            "exp2_070v_zd_over_spice_ratio": round(e70_zd / 14.83, 4),
            "exp2_050v_595mhz_sdf_pj_cyc": round(e50_sdf, 4),
            "exp2_050v_830mhz_sdf_pj_cyc": round(e50_83, 4),
            "exp2_050v_zd_pj_cyc": round(e50_zd, 4),
            "exp2_050v_diff_glitch_pct": round(100.0 * (e50_sdf - e50_zd) / e50_sdf, 2),
            "exp2_050v_830mhz_over_spice_ratio": round(e50_83 / 6.835, 4),
            "exp2_050v_over_070v_sdf_ratio": round(e50_83 / e70_sdf, 4),
            "exp2_050v_over_070v_zd_ratio": round(e50_zd / e70_zd, 4),
            "a25_070v_sdf_pj_cyc": round(a25_70_sdf, 4),
            "a25_070v_zd_pj_cyc": round(a25_70_zd, 4),
            "a25_070v_diff_glitch_pct": round(100.0 * (a25_70_sdf - a25_70_zd) / a25_70_sdf, 2),
            "a25_070v_zd_over_opensta_ratio": round(a25_70_zd / sta["070v"]["a25"]["e_tot_pj_cyc"], 4),
            "a25_070v_sdf_over_opensta_ratio": round(a25_70_sdf / sta["070v"]["a25"]["e_tot_pj_cyc"], 4),
            "a25_050v_sdf_pj_cyc": round(a25_50_sdf, 4),
            "a25_050v_zd_pj_cyc": round(a25_50_zd, 4),
            "a25_050v_diff_glitch_pct": round(100.0 * (a25_50_sdf - a25_50_zd) / a25_50_sdf, 2),
            "a25_050v_zd_over_opensta_ratio": round(a25_50_zd / sta["050v"]["a25"]["e_tot_pj_cyc"], 4),
        },
        "runs": res,
    }
    out_p = S1 / "step1_results.json"
    out_p.write_text(json.dumps(summary, indent=2))
    print("\n=== STEP 1 CROSS-VALIDATION SUMMARY ===")
    print(json.dumps(summary["comparisons"], indent=2))

if __name__ == "__main__":
    main()
