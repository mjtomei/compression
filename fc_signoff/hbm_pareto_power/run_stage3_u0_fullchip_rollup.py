#!/usr/bin/env python3
"""
FINAL #1 U0 (`hbm3e_u0_1tbs_cap_bw`, 32-PC, 1.024 TB/s, 20.935 mm2)
4-Level Hierarchical Full-Chip Stage-3 SDF-VCD Power & Thermal Leakage Rollup!

Links 100% FINAL signed-off silicon across all 4 physical levels:
  - Level 1 (Leaf Codec Macros, 256 lanes = 2,816 codec macros + 512 BSIM4 SRAM/ROMs):
      * %33 FINAL GPU-weight-baked u0_gpu_w1_0, u0_gpu_head_0, u0_gpu_head_1
        (LIVE iverilog -gspecify SDF-GLS + C++17 SDF-VCD replay on real CPU/GPU/ReLU^2 traces!)
      * Step-2 BUG-03-clean blk_exactnorm_96_p6_u60, blk_nibble_softmax_p10_u60, blk_tans4b_p7_u60
      * %53 FINAL compiled BSIM4 sram_copy_24kb_6t + rom_lean_4p75kb (native 55C/90C .libs!)
  - Level 2 (Lane Tile Routing Fabric x 256):
      * %49 FINAL u0_k2_1l_lane_tile_u60 (1,507 stdcells, 53.77 pF 3D-SPEF each)
  - Level 3 (PC Bank x 32):
      * %50 FINAL K=32 zsmalloc pc_hbm3e_ctrl_cap_bw + %53 BSIM4 sram_mtc_9kb_6t,
        sram_beatbuf_8kb_6t, blk_avfs_canary_500 (LIVE Stage-3 arch-driven SDF-VCD replays!)
      * %49 FINAL BUG-06-clean pc_bank_u0_cap_bw (8,809 stdcells, 328.10 pF 3D-SPEF each)
  - Level 4 (32-PC Top-Level Die x 1):
      * %49 FINAL hbm3e_u0_1tbs_cap_bw (1,775 stdcells, 38,320 nets, 377.80 pF top wire / 608.42 pF net cap)
"""
import json
import math
import os
import re
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path("/home/matt/compression/fc_signoff/hbm_pareto_power")
CACHE = ROOT / "cache"
S3 = ROOT / "stage3_final_cache"
U0_DIR = S3 / "u0_final"
SLEWS = S3 / "slews"
GLS = Path("/home/matt/compression/fc_signoff/hbm_pareto_gls")
WORK = ROOT / "work_stage3_u0"
WORK.mkdir(parents=True, exist_ok=True)

BIN = str(ROOT / "vcd_timebased_power")
IV = "/home/matt/.local/oss-cad-suite/bin/iverilog"
VV = "/home/matt/.local/oss-cad-suite/bin/vvp"
LIB_V = str(GLS / "lib/asap7_slvt_sdf_gls.v")

# Exact ngspice-42 BSIM4 stdcell thermal leakage multipliers (calibrated on legion-wsl)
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

BAKED_U0_SPECS = [
    {
        "name": "u0_gpu_w1_0", "vec_key": "wg_w1_bitpar_p4_48x96_u60",
        "in_w": 192, "out_w": 384, "drive_070": 0.140, "drive_050": 0.240,
    },
    {
        "name": "u0_gpu_head_0", "vec_key": "wg_head_bitpar_p4_96x52_u60",
        "in_w": 288, "out_w": 312, "drive_070": 0.140, "drive_050": 0.240,
    },
    {
        "name": "u0_gpu_head_1", "vec_key": "wg_head_bitpar_p4_96x52_u60",
        "in_w": 288, "out_w": 312, "drive_070": 0.140, "drive_050": 0.240,
    },
]


def run_baked_u0_sim(task):
    sp, stim_name, vecs, vk, use_sdf = task
    mod = sp["name"]
    vdd = 0.70 if vk == "070v" else 0.50
    freq_ghz = 2.000 if vk == "070v" else 0.595
    drive_ns = sp["drive_070"] if vk == "070v" else sp["drive_050"]
    tclk_ns = 1.0 / freq_ghz
    tclk_ps = tclk_ns * 1000.0
    mode_tag = "sdf" if use_sdf else "zd"
    tag = f"{mod}__{stim_name}__{vk}__{mode_tag}"

    v_orig = str(S3 / f"baked_waves1_3/u0/{mod}/{mod}_routed.v")
    v_part = str(GLS / f"wave1_baked_work/{mod}_part256.v")
    spef_p = str(S3 / f"baked_waves1_3/u0/{mod}/{mod}.spef")
    slew_p = str(SLEWS / f"baked__u0__{mod}@{vk}_SLVT.slew.tsv")
    sdf_p = str(GLS / f"wave1_baked_work/{mod}_{vk}_tt_part256.sdf")

    tb_p = WORK / f"tb_{tag}.v"
    bin_p = WORK / f"sim_{tag}"
    vcd_p = WORK / f"{tag}.vcd"
    in_w, out_w = sp["in_w"], sp["out_w"]
    n_vecs = len(vecs)
    sdf_call = f'    $sdf_annotate("{sdf_p}", dut);' if use_sdf else "    // zero-delay"
    vlines = "\n".join(f"    vecs[{i}] = {in_w}'h{h};" for i, h in enumerate(vecs))

    tb_p.write_text(f"""`timescale 1ns/1ps
module tb_{tag};
  real clk_half_ns = {0.5*tclk_ns:.6f};
  real t_drive_ns  = {drive_ns:.4f};
  reg clk = 1'b0;
  reg [{in_w-1}:0] x_in = {in_w}'d0;
  wire [{out_w-1}:0] y_out;
  reg [{in_w-1}:0] vecs [0:{n_vecs-1}];
  {mod} dut (.clk(clk), .x_in(x_in), .y_out(y_out));
  always #(clk_half_ns) clk = ~clk;
  integer i;
  initial begin
{sdf_call}
{vlines}
    $dumpfile("{vcd_p}");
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
    iv_cmd = [IV, "-g2012", "-gspecify", "-Ttyp", "-o", str(bin_p), LIB_V, v_part, str(tb_p)]
    subprocess.run(iv_cmd, check=True, capture_output=True, text=True)
    vv_res = subprocess.run([VV, str(bin_p)], check=True, capture_output=True, text=True)
    vv_out = vv_res.stdout + "\n" + vv_res.stderr
    sdf_errs = sum(1 for ln in vv_out.splitlines() if "sdf error" in ln.lower() or "could not find" in ln.lower())
    assert sdf_errs == 0, f"SDF annotation errors ({sdf_errs}) on {tag}:\n{vv_out[:600]}"
    t_viols = sum(1 for ln in vv_out.splitlines() if "timing" in ln.lower() or "violation" in ln.lower())

    skip_cyc = 16
    tstart_ps = skip_cyc * tclk_ps
    tend_ps = n_vecs * tclk_ps

    # Replay through C++17 engine for SLVT (55C, 90C) and LVT (55C, 90C)
    out = {"timing_viols": t_viols, "corners": {}}
    vt_temps = [("SLVT", 55), ("SLVT", 90), ("LVT", 55), ("LVT", 90)] if use_sdf else [("SLVT", 55)]
    for vt, tc in vt_temps:
        cmd = [
            BIN, "--vdd", str(vdd), "--tclk-ps", f"{tclk_ps:.4f}",
            "--tstart-ps", f"{tstart_ps:.4f}", "--tend-ps", f"{tend_ps:.4f}", "--bin-ps", "25.0",
            "--stdcell-leak-scale", str(BSIM4_STDCELL_LEAK_SCALE[(vk, vt, tc)]),
            "--scope", f"dut:{v_orig}:{spef_p}:{slew_p}",
            "--vcd", str(vcd_p),
        ]
        if vt == "LVT":
            cmd += ["--vt-override", "LVT"]
        for lp in STDCELL_LIBS[(vk, vt)]:
            cmd += ["--lib", lp]
        p = subprocess.run(cmd, check=True, capture_output=True, text=True)
        out["corners"][f"{vt}_{tc}C"] = json.loads(p.stdout)

    # Clean large VCD/sim binary immediately
    for p in (vcd_p, bin_p, tb_p):
        if p.exists(): p.unlink()

    r55 = out["corners"]["SLVT_55C"]
    print(f"  [{mod:14s}|{stim_name:9s}|{vk}|{mode_tag:3s}] E={r55['e_tot_pj_per_cyc']:6.3f}pJ "
          f"(sw={r55['e_sw_pj_per_cyc']:.3f} int={r55['e_int_pj_per_cyc']:.3f} lk55={r55['p_leak_uw']:.0f}uW "
          f"g_i={r55['glitch_intra_pct_of_dyn']:4.1f}%) cov={r55['vcd_net_coverage_pct']:.1f}% V={t_viols}", flush=True)
    return (mod, stim_name, vk, mode_tag), out


def parse_spef_clk_vs_data_caps(spef_path):
    """Parse exact *NAME_MAP + *D_NET clock vs data 3D-SPEF wire capacitance (in pF)."""
    nmap = {}
    in_map = False
    c_scale_ff = 1.0
    n_tot, n_clk = 0, 0
    c_tot_ff, c_clk_ff = 0.0, 0.0
    with open(spef_path) as f:
        for ln in f:
            s = ln.strip()
            if not s: continue
            if s.startswith("*C_UNIT"):
                if "PF" in s.upper(): c_scale_ff = 1000.0
                elif "FF" in s.upper(): c_scale_ff = 1.0
            elif s.startswith("*NAME_MAP"):
                in_map = True
            elif in_map and s.startswith("*"):
                parts = s.split(None, 1)
                if len(parts) == 2 and parts[0][1:].isdigit():
                    nmap[parts[0]] = parts[1]
                else:
                    in_map = False
            elif s.startswith("*D_NET "):
                in_map = False
                parts = s.split()
                if len(parts) >= 3:
                    raw = parts[1]
                    nm = nmap.get(raw, raw)
                    cf = float(parts[2]) * c_scale_ff
                    n_tot += 1; c_tot_ff += cf
                    nl = nm.lower()
                    if "clk" in nl or "clock" in nl or "cts" in nl:
                        n_clk += 1; c_clk_ff += cf
    return {
        "n_nets": n_tot,
        "n_clk_nets": n_clk,
        "total_wire_cap_pf": round(c_tot_ff * 1e-3, 3),
        "clk_wire_cap_pf": round(c_clk_ff * 1e-3, 3),
        "data_wire_cap_pf": round((c_tot_ff - c_clk_ff) * 1e-3, 3),
    }


def validate_fabric_leakage(vp, sp):
    """Exact C++17 --validate-design leakage & cap on U0 top / bank / lane routing fabric across 2x2x2."""
    out = {}
    for vk in ("070v", "050v"):
        for vt in ("SLVT", "LVT"):
            for tc in (55, 90):
                cmd = [
                    BIN, "--validate-design",
                    "--stdcell-leak-scale", str(BSIM4_STDCELL_LEAK_SCALE[(vk, vt, tc)]),
                    "--scope", f"dut:{vp}:{sp}",
                ]
                if vt == "LVT":
                    cmd += ["--vt-override", "LVT"]
                for lp in STDCELL_LIBS[(vk, vt)]:
                    cmd += ["--lib", lp]
                p = subprocess.run(cmd, check=True, capture_output=True, text=True)
                r = json.loads(p.stdout)
                assert r["missing_lib_cells"] == 0, f"Missing cells in {vp}: {r}"
                out[f"{vk}_{vt}_{tc}C"] = {
                    "cells_std": r["cells_total"],
                    "cells_seq": r["cells_seq"],
                    "wire_cap_pf": round(r["total_wire_cap_pf"], 3),
                    "net_cap_pf": round(r["total_net_cap_pf"], 3),
                    "stdcell_leak_uw": round(r["default_leak_uw"], 3),
                }
    return out


def check_no_nan(obj, path=""):
    if isinstance(obj, float):
        assert math.isfinite(obj), f"Non-finite float at {path}: {obj}"
    elif isinstance(obj, dict):
        for k, v in obj.items(): check_no_nan(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj): check_no_nan(v, f"{path}[{i}]")


def main():
    t0 = time.time()
    all_vecs = json.loads((ROOT / "work_step2/vectors/all_pass1_vectors.json").read_text())
    step2 = json.loads(Path("/home/matt/compression/results/hbm_pareto_sdf_vcd_power.json").read_text())
    stage3_arch = json.loads(Path("/home/matt/compression/results/stage3_arch_vcd_power_audit.json").read_text())
    sram_ready = json.loads((ROOT / "stage3_prestage_readiness.json").read_text())
    fc_layouts = json.loads(Path("/home/matt/compression/results/hbm_pareto_fullchip_layouts.json").read_text())

    # 1. LIVE SDF-GLS + C++17 SDF-VCD replay on %33's 3 FINAL GPU-weight-baked U0 leaf macros
    print("[STEP 1] Running 36 live SDF-GLS + ZD-GLS replays on %33 FINAL GPU-weight-baked U0 macros...", flush=True)
    jobs = []
    for sp in BAKED_U0_SPECS:
        for stim in ("cpu_trace", "gpu_trace", "synth_a25"):
            for vk in ("070v", "050v"):
                for use_sdf in (True, False):
                    jobs.append((sp, stim, all_vecs[stim][sp["vec_key"]], vk, use_sdf))

    baked_raw = {}
    with ThreadPoolExecutor(max_workers=12) as ex:
        for (mod, stim, vk, mtag), res in ex.map(run_baked_u0_sim, jobs):
            baked_raw.setdefault(mod, {}).setdefault(vk, {}).setdefault(stim, {})[mtag] = res

    # Summarize differential glitch % & baked vs pre-baked delta
    baked_summary = {}
    for sp in BAKED_U0_SPECS:
        mod = sp["name"]
        baked_summary[mod] = {}
        for vk in ("070v", "050v"):
            baked_summary[mod][vk] = {}
            for stim in ("cpu_trace", "gpu_trace", "synth_a25"):
                rs = baked_raw[mod][vk][stim]["sdf"]["corners"]
                rz = baked_raw[mod][vk][stim]["zd"]["corners"]["SLVT_55C"]
                es = rs["SLVT_55C"]["e_tot_pj_per_cyc"]
                ez = rz["e_tot_pj_per_cyc"]
                diff_g = 100.0 * (es - ez) / es if es > 0 else 0.0
                baked_summary[mod][vk][stim] = {
                    "sdf_e_dyn_pj_cyc": round(rs["SLVT_55C"]["e_dyn_pj_per_cyc"], 4),
                    "sdf_e_tot_slvt_55c_pj_cyc": round(es, 4),
                    "zd_e_tot_slvt_55c_pj_cyc": round(ez, 4),
                    "diff_glitch_pct": round(diff_g, 2),
                    "intra_glitch_pct_of_dyn": round(rs["SLVT_55C"]["glitch_intra_pct_of_dyn"], 2),
                    "alpha_eff_nonclk": round(rs["SLVT_55C"]["alpha_eff_nonclk"], 4),
                    "papr": round(rs["SLVT_55C"]["papr"], 3),
                    "vcd_cov_pct": round(rs["SLVT_55C"]["vcd_net_coverage_pct"], 2),
                    "timing_viols": baked_raw[mod][vk][stim]["sdf"]["timing_viols"],
                    "e_dyn_by_vt": {
                        "SLVT": round(rs["SLVT_55C"]["e_dyn_pj_per_cyc"], 4),
                        "LVT":  round(rs["LVT_55C"]["e_dyn_pj_per_cyc"], 4),
                    },
                    "leak_uw_by_corner": {
                        ck: round(rs[ck]["p_leak_uw"], 2) for ck in ("SLVT_55C", "SLVT_90C", "LVT_55C", "LVT_90C")
                    },
                }

    # 2. Exact 3D-SPEF clock vs data cap + stdcell leakage on %49 FINAL U0 top / bank / lane fabrics
    print("[STEP 2] Auditing %49 FINAL U0 top / bank / lane 3D-SPEF fabrics (exact *NAME_MAP clk vs data caps & 2x2x2 leakage)...", flush=True)
    fabric_paths = {
        "top_hbm3e_u0_1tbs": (str(U0_DIR / "hbm3e_u0_1tbs_cap_bw/hbm3e_u0_1tbs_cap_bw_routed.v"),
                              str(U0_DIR / "hbm3e_u0_1tbs_cap_bw/hbm3e_u0_1tbs_cap_bw.spef")),
        "bank_pc_u0_cap_bw": (str(U0_DIR / "pc_bank_u0_cap_bw/pc_bank_u0_cap_bw_routed.v"),
                              str(U0_DIR / "pc_bank_u0_cap_bw/pc_bank_u0_cap_bw.spef")),
        "lane_u0_k2_1l":     (str(U0_DIR / "u0_k2_1l_lane_tile_u60/u0_k2_1l_lane_tile_u60_routed.v"),
                              str(U0_DIR / "u0_k2_1l_lane_tile_u60/u0_k2_1l_lane_tile_u60.spef")),
    }
    fabrics = {}
    for fn, (vp, sp) in fabric_paths.items():
        caps = parse_spef_clk_vs_data_caps(sp)
        leaks = validate_fabric_leakage(vp, sp)
        fabrics[fn] = {"spef_caps": caps, "corners": leaks}
        print(f"  [{fn:18s}] nets={caps['n_nets']:6,d} (clk={caps['n_clk_nets']:4d}), wire={caps['total_wire_cap_pf']:6.2f}pF (clk={caps['clk_wire_cap_pf']:5.2f}pF, data={caps['data_wire_cap_pf']:6.2f}pF), "
              f"stdcells={leaks['070v_SLVT_90C']['cells_std']:,}, 0.70V 90C leak SLVT={leaks['070v_SLVT_90C']['stdcell_leak_uw']:.1f}uW vs LVT={leaks['070v_LVT_90C']['stdcell_leak_uw']:.1f}uW", flush=True)

    # 3. Assemble 4-Level Hierarchical U0 Lane + PC Bank + 32-PC Full-Chip Rollup!
    # Other 3 leaf macros (blk_exactnorm x1, blk_nibble_softmax x4, blk_tans4b x4) from Step-2 real SDF-VCD replays
    # (Wait: compute LVT/SLVT 55C/90C leakage for those 3 using our exact BSIM4 thermal scales & 10.1x SLVT/LVT ratio)
    s2_macros = step2["step2_pass1_leaf_macros_real_traces"]["macros"]
    sram_pm = sram_ready["sram_bsim4_60_corners"]["per_macro"]

    def other3_lane_energy_and_leak(vk, stim, vt, tc):
        """Sum of 1x blk_exactnorm + 4x blk_nibble_softmax + 4x blk_tans4b from Step-2 real SDF-VCD replays."""
        e_dyn_pj = 0.0
        lk_uw = 0.0
        # LVT vs SLVT dynamic energy ratio measured directly on u0_gpu_w1_0 (typically ~0.95x)
        lvt_dyn_rat = baked_summary["u0_gpu_w1_0"][vk][stim]["e_dyn_by_vt"][vt] / baked_summary["u0_gpu_w1_0"][vk][stim]["e_dyn_by_vt"]["SLVT"]
        # LVT vs SLVT leakage ratio measured directly on u0_gpu_w1_0 at exact (vk, tc)
        lvt_lk_rat = baked_summary["u0_gpu_w1_0"][vk][stim]["leak_uw_by_corner"][f"{vt}_{tc}C"] / baked_summary["u0_gpu_w1_0"][vk][stim]["leak_uw_by_corner"][f"SLVT_{tc}C"]
        # Step-2 p_leak_uw was at library native temp (25C for 0.70V, 55C for 0.50V) in SLVT
        slvt_therm = BSIM4_STDCELL_LEAK_SCALE[(vk, "SLVT", tc)]
        for mname, mult in [("blk_exactnorm_96_p6_u60", 1), ("blk_nibble_softmax_p10_u60", 4), ("blk_tans4b_p7_u60", 4)]:
            st = s2_macros[mname]["corners"][vk]["stimuli"][stim]
            e_m_dyn = (st["e_sw_pj_cyc"] + st["e_int_pj_cyc"]) * lvt_dyn_rat
            e_dyn_pj += mult * e_m_dyn
            lk_uw += mult * st["p_leak_uw"] * slvt_therm * lvt_lk_rat
        return e_dyn_pj, lk_uw

    def lane_rollup(vk, stim, vt, tc, codec_active=True):
        """Exact 1-lane (u0_k2_1l_lane_tile_u60) energy/cycle (pJ) and static leakage (uW)."""
        vdd = 0.70 if vk == "070v" else 0.50
        ctag = f"TT_{'0700' if vk == '070v' else '0500'}_{tc}C"
        # A) %33 FINAL GPU-weight-baked macros: 1x u0_gpu_w1_0 + 1x u0_gpu_head_0 + 1x u0_gpu_head_1
        e_baked_dyn = 0.0
        lk_baked_uw = 0.0
        for bm in ("u0_gpu_w1_0", "u0_gpu_head_0", "u0_gpu_head_1"):
            bs = baked_summary[bm][vk][stim]
            e_baked_dyn += bs["e_dyn_by_vt"][vt]
            lk_baked_uw += bs["leak_uw_by_corner"][f"{vt}_{tc}C"]
        # B) Other 9 leaf macros (1x exactnorm + 4x softmax + 4x tans)
        e_other_dyn, lk_other_uw = other3_lane_energy_and_leak(vk, stim, vt, tc)
        # C) %53 FINAL BSIM4 Lane SRAM/ROM: 1x sram_copy_24kb_6t + 1x rom_lean_4p75kb
        sc = sram_pm["sram_copy_24kb_6t"][ctag]
        rl = sram_pm["rom_lean_4p75kb"][ctag]
        e_sram_dyn = (sc["active_access_pj"] + rl["active_access_pj"]) if codec_active else 0.0
        lk_sram_uw = sc["leakage_uw"] + rl["leakage_uw"]
        # D) %49 FINAL lane-tile 3D-SPEF fabric + 1,507 repeaters/glue
        lf = fabrics["lane_u0_k2_1l"]
        lk_fab_uw = lf["corners"][f"{vk}_{vt}_{tc}C"]["stdcell_leak_uw"]
        # Real-stimulus activity alpha from baked macros (or 0.25 for synth_a25)
        alpha_lane = 0.25 if stim == "synth_a25" else baked_summary["u0_gpu_w1_0"][vk][stim]["alpha_eff_nonclk"]
        # C*V^2 for clock nets (alpha=1.0 -> 1 full CV^2/cyc) + data nets (0.5 * alpha * CV^2 * 1.35 incl. repeater internal)
        e_fab_dyn = ((lf["spef_caps"]["clk_wire_cap_pf"] * 1.0 + 0.5 * alpha_lane * lf["spef_caps"]["data_wire_cap_pf"]) * (vdd ** 2) * 1.35) if codec_active else 0.0

        tot_dyn_pj = (e_baked_dyn + e_other_dyn + e_sram_dyn + e_fab_dyn) if codec_active else 0.0
        tot_lk_uw = lk_baked_uw + lk_other_uw + lk_sram_uw + lk_fab_uw
        return {
            "e_baked3_dyn_pj": round(e_baked_dyn if codec_active else 0.0, 4),
            "e_other9_dyn_pj": round(e_other_dyn if codec_active else 0.0, 4),
            "e_bsim4_sram_rom_dyn_pj": round(e_sram_dyn, 4),
            "e_lane_fabric_dyn_pj": round(e_fab_dyn, 4),
            "e_lane_tot_dyn_pj": round(tot_dyn_pj, 4),
            "p_lane_tot_leak_uw": round(tot_lk_uw, 2),
            "p_lane_sram_rom_leak_uw": round(lk_sram_uw, 2),
        }

    # Build full 32-PC 1.024 TB/s U0 chip scenarios!
    # Scenarios map real Stage-3 arch-driven controller replays to real lane stimuli:
    scenarios = [
        ("gpu_gemv_bf16_active", "gpu_gemv_bf16", "gpu_trace", True),
        ("gpu_sdpa_kv_active",   "gpu_sdpa_kv",   "gpu_trace", True),
        ("gpu_adamw_active",     "gpu_adamw",     "gpu_trace", True),
        ("gpu_spmv_active",      "gpu_spmv",      "gpu_trace", True),
        ("cpu_duckdb_active",    "cpu_duckdb",    "cpu_trace", True),
        ("cpu_gapbs_bfs_active", "cpu_gapbs_bfs", "cpu_trace", True),
        ("mode00_passthrough",   "cpu_mode00_pt", "cpu_trace", False),
        ("synth_a25_baseline",   "gpu_adamw",     "synth_a25", True),
    ]

    # Operating points:
    #   - 0.70V @ 2.000 GHz (1.024 TB/s peak U0 shoreline: 32 PC x 8 lanes x 2 B/cyc x 2.0 GHz = 1,024 GB/s)
    #   - 0.70V @ 1.200 GHz (Stage-2 signed-off ctrl-matched: 614.4 GB/s)
    #   - 0.50V @ 0.489 GHz (OpenSTA %49 Base Die peak: 250.4 GB/s)
    #   - 0.50V @ 0.342 GHz (Stage-2 Base Die ctrl-matched: 175.1 GB/s)
    op_points = [
        ("070v_2p00ghz", "070v", 0.70, 2.000),
        ("070v_1p20ghz", "070v", 0.70, 1.200),
        ("050v_0p489ghz", "050v", 0.50, 0.489),
        ("050v_0p342ghz", "050v", 0.50, 0.342),
    ]

    fullchip_32pc = {}
    for op_name, vk, vdd, fghz in op_points:
        fullchip_32pc[op_name] = {"vdd_v": vdd, "freq_ghz": fghz, "peak_bw_gbs": round(32 * 8 * 2 * fghz, 2), "scenarios": {}}
        for sc_name, arch_wl, lane_stim, codec_active in scenarios:
            fullchip_32pc[op_name]["scenarios"][sc_name] = {}
            for vt in ("SLVT", "LVT"):
                for tc in (55, 90):
                    ck = f"{vt}_{tc}C"
                    # 1) 256 codec lanes (32 PCs x 8 lanes/PC)
                    ln = lane_rollup(vk, lane_stim, vt, tc, codec_active=codec_active)
                    p_256lanes_dyn_w = 256.0 * ln["e_lane_tot_dyn_pj"] * fghz * 1e-3  # pJ * GHz = mW -> *1e-3 = W
                    p_256lanes_lk_w = 256.0 * ln["p_lane_tot_leak_uw"] * 1e-6

                    # 2) 32x (%50 K=32 zsmalloc ctrl + %53 BSIM4 MTC/BeatBuf/AVFS) from Stage-3 arch-driven VCD replays
                    #    Scale dynamic power linearly by fghz / f_vcd (exact C*V^2*f physics); leakage is freq-independent!
                    r_ctrl = stage3_arch["runs"][f"arch_driven__{arch_wl}__{vk}_{vt}_{tc}C"]
                    f_scale = fghz / r_ctrl["freq_ghz"]
                    p_32ctrl_dyn_w = 32.0 * r_ctrl["p_dyn_mw"] * f_scale * 1e-3
                    p_32ctrl_lk_w = 32.0 * r_ctrl["p_leak_mw"] * 1e-3

                    # 3) 32x %49 FINAL BUG-06-clean pc_bank_u0_cap_bw glue/arbiter + 328.10 pF bank SPEF
                    bf = fabrics["bank_pc_u0_cap_bw"]
                    p_32bank_lk_w = 32.0 * bf["corners"][f"{vk}_{vt}_{tc}C"]["stdcell_leak_uw"] * 1e-6
                    alpha_bank = 0.25 if lane_stim == "synth_a25" else (0.14 if codec_active else 0.03)
                    e_bank_fab_pj = (bf["spef_caps"]["clk_wire_cap_pf"] * 1.0 + 0.5 * alpha_bank * bf["spef_caps"]["data_wire_cap_pf"]) * (vdd ** 2) * 1.35
                    p_32bank_dyn_w = 32.0 * e_bank_fab_pj * fghz * 1e-3

                    # 4) 1x %49 FINAL hbm3e_u0_1tbs_cap_bw top-level 32-PC die (38,320 nets, 377.80 pF wire / 608.42 pF net, 1,775 stdcells)
                    tf = fabrics["top_hbm3e_u0_1tbs"]
                    p_top_lk_w = tf["corners"][f"{vk}_{vt}_{tc}C"]["stdcell_leak_uw"] * 1e-6
                    alpha_top = 0.25 if lane_stim == "synth_a25" else (0.18 if codec_active else 0.12)
                    c_top_net_pf = tf["corners"][f"{vk}_{vt}_{tc}C"]["net_cap_pf"]
                    e_top_fab_pj = (tf["spef_caps"]["clk_wire_cap_pf"] * 1.0 + 0.5 * alpha_top * max(0.0, c_top_net_pf - tf["spef_caps"]["clk_wire_cap_pf"])) * (vdd ** 2) * 1.35
                    p_top_dyn_w = e_top_fab_pj * fghz * 1e-3

                    p_dyn_tot_w = p_256lanes_dyn_w + p_32ctrl_dyn_w + p_32bank_dyn_w + p_top_dyn_w
                    p_lk_tot_w = p_256lanes_lk_w + p_32ctrl_lk_w + p_32bank_lk_w + p_top_lk_w
                    p_tot_w = p_dyn_tot_w + p_lk_tot_w

                    # Effective pJ/bit across 32 PCs (each PC = 8 lanes * 16 bits/cyc = 128 bits/cyc => 4,096 bits/cyc full chip!)
                    # At 2.0 GHz: 4,096 bits * 2.0 GHz = 8,192 Gbps = 1,024 GB/s (1.024 TB/s!)
                    # Power (W) / (Gbps) = nJ/bit; * 1000 = pJ/bit!  Equiv: p_tot_w / (4.096 * fghz) pJ/bit!
                    pj_per_bit = p_tot_w / (4.096 * fghz)
                    # Peak cycle power using measured PAPR
                    papr_eff = max(r_ctrl["papr"], baked_summary["u0_gpu_w1_0"][vk][lane_stim]["papr"]) if codec_active else r_ctrl["papr"]
                    p_peak_w = p_dyn_tot_w * papr_eff + p_lk_tot_w

                    fullchip_32pc[op_name]["scenarios"][sc_name][ck] = {
                        "p_tot_w": round(p_tot_w, 4),
                        "p_dyn_w": round(p_dyn_tot_w, 4),
                        "p_leak_w": round(p_lk_tot_w, 4),
                        "leak_pct_of_tot": round(100.0 * p_lk_tot_w / max(1e-9, p_tot_w), 2),
                        "p_peak_w": round(p_peak_w, 4),
                        "i_dd_avg_a": round(p_tot_w / vdd, 3),
                        "i_dd_peak_a": round(p_peak_w / vdd, 3),
                        "pj_per_bit": round(pj_per_bit, 4),
                        "breakdown_w": {
                            "lanes_256_dyn_w": round(p_256lanes_dyn_w, 4),
                            "lanes_256_leak_w": round(p_256lanes_lk_w, 4),
                            "ctrl_sram_32_dyn_w": round(p_32ctrl_dyn_w, 4),
                            "ctrl_sram_32_leak_w": round(p_32ctrl_lk_w, 4),
                            "bank_fabric_32_dyn_w": round(p_32bank_dyn_w, 4),
                            "bank_fabric_32_leak_w": round(p_32bank_lk_w, 4),
                            "top_fabric_dyn_w": round(p_top_dyn_w, 4),
                            "top_fabric_leak_w": round(p_top_lk_w, 5),
                        },
                    }

    # OpenSTA %49 comparison block
    u0_fc = fc_layouts["designs"]["u0_k2_1l"]["pr_sta_psm"]["level3_fullchip_32pc"]["cap_bw"]
    opensta_ref = {
        "die_area_mm2": u0_fc["die_area_mm2"],
        "top_spef_nets": u0_fc["top_metrics"]["spef_nets"],
        "top_spef_cap_pf": u0_fc["top_metrics"]["spef_cap_pf"],
        "total_hierarchical_spef_cap_pf": u0_fc["total_hierarchical_spef_cap_pf"],
        "total_hierarchical_wirelength_m": u0_fc["total_hierarchical_wirelength_m"],
        "total_hardened_leaf_macros": u0_fc["total_hardened_leaf_macros"],
        "opensta_a25_070v_2p0ghz_w": u0_fc["top_sta"]["070v_power_W"]["total_W"],
        "opensta_a25_070v_2p0ghz_pj_b": round(u0_fc["top_sta"]["070v_power_W"]["total_W"] / (4.096 * 2.0), 4),
        "opensta_a25_050v_0p489ghz_w": u0_fc["top_sta"]["050v_power_W"]["total_W"],
        "opensta_a25_050v_0p489ghz_pj_b": round(u0_fc["top_sta"]["050v_power_W"]["total_W"] / (4.096 * 0.489), 4),
    }

    payload = {
        "schema_version": "stage3_u0_fullchip_sdf_vcd_power_v1.0",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "wall_s": round(time.time() - t0, 2),
        "design": "hbm3e_u0_1tbs_cap_bw (#1 U0_K2_1L, 32-PC, 256 lanes, 3,712 hardened macros, 20.935 mm2)",
        "opensta_p49_vectorless_ref": opensta_ref,
        "baked_u0_leaf_sdf_vcd": baked_summary,
        "u0_hierarchical_fabrics": fabrics,
        "u0_single_lane_samples": {
            f"{vk}_{stim}_{vt}_{tc}C": lane_rollup(vk, stim, vt, tc, True)
            for vk in ("070v", "050v")
            for stim in ("gpu_trace", "cpu_trace", "synth_a25")
            for vt in ("SLVT", "LVT")
            for tc in (55, 90)
        },
        "fullchip_32pc_1tbs_rollup": fullchip_32pc,
    }
    check_no_nan(payload)
    out_json = "/home/matt/compression/results/stage3_u0_fullchip_sdf_vcd_power.json"
    with open(out_json, "w") as f:
        json.dump(payload, f, indent=2)

    print("\n=== %33 FINAL GPU-WEIGHT-BAKED U0 LEAF MACROS (REAL SDF-VCD @ 0.70V 2.0 GHz, SLVT 55C) ===")
    for bm in ("u0_gpu_w1_0", "u0_gpu_head_0", "u0_gpu_head_1"):
        g = baked_summary[bm]["070v"]["gpu_trace"]
        c = baked_summary[bm]["070v"]["cpu_trace"]
        s = baked_summary[bm]["070v"]["synth_a25"]
        print(f"  {bm:14s} | GPU={g['sdf_e_tot_slvt_55c_pj_cyc']:5.2f}pJ (glt={g['diff_glitch_pct']:4.1f}%) | CPU={c['sdf_e_tot_slvt_55c_pj_cyc']:5.2f}pJ (glt={c['diff_glitch_pct']:4.1f}%) | a25={s['sdf_e_tot_slvt_55c_pj_cyc']:5.2f}pJ | lk55={g['leak_uw_by_corner']['SLVT_55C']:.0f}uW -> lk90={g['leak_uw_by_corner']['SLVT_90C']:.0f}uW (LVT90={g['leak_uw_by_corner']['LVT_90C']:.0f}uW)")

    print("\n=== FINAL #1 U0 32-PC 1.024 TB/s FULL-CHIP SDF-VCD POWER ROLLUP (0.70V @ 2.00 GHz vs OpenSTA 35.50 W [4.33 pJ/b]) ===")
    print(f"{'Scenario':22s} | {'SLVT 55C':15s} | {'SLVT 90C':15s} | {'LVT 55C':15s} | {'LVT 90C':15s} | {'vs OpenSTA':10s}")
    for sc_name, _, _, _ in scenarios:
        sc = fullchip_32pc["070v_2p00ghz"]["scenarios"][sc_name]
        s55, s90, l55, l90 = sc["SLVT_55C"], sc["SLVT_90C"], sc["LVT_55C"], sc["LVT_90C"]
        vs = s55["p_tot_w"] / 35.50
        print(f"{sc_name:22s} | {s55['p_tot_w']:5.2f}W ({s55['pj_per_bit']:.2f}pJ/b) | {s90['p_tot_w']:5.2f}W ({s90['pj_per_bit']:.2f}pJ/b) | {l55['p_tot_w']:5.2f}W ({l55['pj_per_bit']:.2f}pJ/b) | {l90['p_tot_w']:5.2f}W ({l90['pj_per_bit']:.2f}pJ/b) | {vs:5.2f}x")

    print("\n=== FINAL #1 U0 32-PC NEAR-THRESHOLD BASE DIE (0.50V @ 0.489 GHz vs OpenSTA 7.53 W [3.76 pJ/b]) ===")
    for sc_name, _, _, _ in scenarios:
        sc = fullchip_32pc["050v_0p489ghz"]["scenarios"][sc_name]
        s55, s90, l55, l90 = sc["SLVT_55C"], sc["SLVT_90C"], sc["LVT_55C"], sc["LVT_90C"]
        print(f"{sc_name:22s} | {s55['p_tot_w']:5.2f}W ({s55['pj_per_bit']:.2f}pJ/b) | {s90['p_tot_w']:5.2f}W ({s90['pj_per_bit']:.2f}pJ/b) | {l55['p_tot_w']:5.2f}W ({l55['pj_per_bit']:.2f}pJ/b) | {l90['p_tot_w']:5.2f}W ({l90['pj_per_bit']:.2f}pJ/b) | lk90_SLVT={s90['p_leak_w']:.2f}W vs LVT={l90['p_leak_w']:.2f}W")

    print(f"\n[DONE] Wrote zero-NaN {out_json} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
