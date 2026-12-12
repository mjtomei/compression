#!/usr/bin/env python3
"""
Stage-3 Arch-Driven SDF-VCD Power, di/dt, Glitch, Idle-Bubble & 55C/90C Thermal
Audit (POST_SIGNOFF_COSIM_SPEC.md Stage 3)

Consumes:
  - %55's 16 FINAL 3D-SPEF SDF-GLS arch-driven Stage-2 VCDs (8 workloads x 0.70V/0.50V,
    12,227 verified cycles, 0 mismatches, 0 X-prop)
  - Bonus: %55's 14 real-4KB-page Stage-2 VCDs (7 workloads x 0.70V/0.50V)

Replays EVERY VCD through our C++17 event-driven engine (`vcd_timebased_power`)
across the full 2x2x2 corner matrix:
  (0.70V @ 1.20 GHz, 0.50V @ 0.342 GHz) x (SLVT, LVT) x (55C, 90C)
linking 100% FINAL signed-off silicon:
  - %50 FINAL K=32 zsmalloc `pc_hbm3e_ctrl_cap_bw` (27,427 cells, 90,430 OpenSTA 2.3.1
    post-SPEF pin slews, 3D SPEF C*V^2, state-dependent leakage + ngspice-42 BSIM4
    thermal scaling)
  - %53 FINAL compiled `sram_mtc_9kb_6t`, `sram_beatbuf_8kb_6t`, `blk_avfs_canary_500`
    (native ngspice-42 BSIM4 55C & 90C .libs + live CE-gated active/standby array energy)
"""
import csv
import glob
import json
import math
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

BASE = "/home/matt/compression/fc_signoff/hbm_pareto_power"
BIN = os.path.join(BASE, "vcd_timebased_power")
CACHE = os.path.join(BASE, "cache")
S3 = os.path.join(BASE, "stage3_final_cache")
SLEWS = os.path.join(S3, "slews")
GLS_MANIFEST = "/home/matt/compression/fc_signoff/hbm_pareto_gls/stage2_arch_driven_sdf_gls.json"
BONUS_ROOT = "/home/matt/compression/cosim_stage2_traces"
OUT_DIR = os.path.join(BASE, "stage3_arch_audit_out")
OUT_JSON = "/home/matt/compression/results/stage3_arch_vcd_power_audit.json"

# Exact ngspice-42 BSIM4 stdcell thermal leakage multipliers (calibrated on legion-wsl):
#   - 0.70V official ASAP7 NLDM libs are at 25C -> scale stdcells to 55C / 90C
#   - 0.50V BSIM4 asap7_used71 + v5_custom_cells libs are natively at 55C -> 55C=1.0, 90C=BSIM4 ratio
#   - %53 SRAM/ROM/AVFS macros ALWAYS use native 55C / 90C BSIM4 .libs (never scaled)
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
        f"{CACHE}/asap7sc7p5t_INVBUF_SLVT_TT_nldm_220122.lib",
        f"{CACHE}/asap7sc7p5t_SIMPLE_SLVT_TT_nldm_211120.lib",
        f"{CACHE}/asap7sc7p5t_AO_SLVT_TT_nldm_211120.lib",
        f"{CACHE}/asap7sc7p5t_OA_SLVT_TT_nldm_211120.lib",
        f"{CACHE}/asap7sc7p5t_SEQ_SLVT_TT_nldm_220123.lib",
        f"{CACHE}/v5_custom_cells_SLVT_TT_0700_25C.lib",
    ],
    ("070v", "LVT"): [
        f"{S3}/stdcell_lvt/asap7sc7p5t_INVBUF_LVT_TT_nldm_220122.lib",
        f"{S3}/stdcell_lvt/asap7sc7p5t_SIMPLE_LVT_TT_nldm_211120.lib",
        f"{S3}/stdcell_lvt/asap7sc7p5t_AO_LVT_TT_nldm_211120.lib",
        f"{S3}/stdcell_lvt/asap7sc7p5t_OA_LVT_TT_nldm_211120.lib",
        f"{S3}/stdcell_lvt/asap7sc7p5t_SEQ_LVT_TT_nldm_220123.lib",
        f"{S3}/stdcell_lvt/v5_custom_cells_LVT_TT_0700_25C.lib",
    ],
    ("050v", "SLVT"): [
        f"{CACHE}/asap7_used71_SLVT_TT_0500_55C.lib",
        f"{CACHE}/asap7_supp_comb_0500.lib",
        f"{S3}/stdcell_lvt/asap7_supp_seq_0500_SLVT.lib",
        f"{CACHE}/v5_custom_cells_SLVT_TT_0500_55C.lib",
    ],
    ("050v", "LVT"): [
        f"{S3}/stdcell_lvt/asap7_used71_LVT_TT_0500_55C.lib",
        f"{S3}/stdcell_lvt/asap7_supp_comb_0500_LVT.lib",
        f"{S3}/stdcell_lvt/asap7_supp_seq_0500_LVT.lib",
        f"{S3}/stdcell_lvt/v5_custom_cells_LVT_TT_0500_55C.lib",
    ],
}

SRAM_MACROS = ["sram_mtc_9kb_6t", "sram_beatbuf_8kb_6t", "blk_avfs_canary_500"]
DUT_TELEM_SIGNALS = [
    "clk", "rst_n",
    "host_req_valid", "host_req_ready", "host_req_wr",
    "host_wdata_valid", "host_wdata_ready",
    "host_rdata_valid", "host_rdata_ready",
    "host_resp_valid", "host_resp_passthrough", "host_resp_mtc_hit", "host_resp_inplace",
    "hbm_cmd_valid", "hbm_cmd_ready",
    "hbm_wdata_valid", "hbm_wdata_ready",
    "hbm_rdata_valid", "hbm_rdata_ready",
    "codec_clk_en", "mtc_sram_ce", "buf_sram_ce",
]


def sram_libs_for_corner(volt_key, temp_c):
    vtag = "0700" if volt_key == "070v" else "0500"
    ctag = f"TT_{vtag}_{temp_c}C"
    return [f"{S3}/sram_libs/{m}/{m}_{ctag}.lib" for m in SRAM_MACROS]


def ensure_bank_macro_wrapper():
    wdir = os.path.join(S3, "stage3_wrappers")
    os.makedirs(wdir, exist_ok=True)
    vp = os.path.join(wdir, "cosim_bank_macros_only.v")
    sp = os.path.join(wdir, "cosim_bank_macros_only.spef")
    with open(vp, "w") as f:
        f.write("""module cosim_bank_macros_only (
  clk, rst_n, avfs_vdd_trim, avfs_canary_code,
  mtc_sram_ce, mtc_sram_we, mtc_sram_addr, mtc_data_wdata, mtc_data_rdata,
  mtc_tag_wdata, mtc_tag_way_we, mtc_tag_rdata,
  buf_sram_ce, buf_sram_we, buf_sram_addr, buf_sram_wdata, buf_sram_rdata
);
  input clk, rst_n, mtc_sram_ce, mtc_sram_we, buf_sram_ce, buf_sram_we;
  input [7:0] avfs_vdd_trim, mtc_sram_addr, buf_sram_addr;
  input [3:0] mtc_tag_way_we;
  input [71:0] mtc_tag_wdata;
  input [255:0] mtc_data_wdata, buf_sram_wdata;
  output [7:0] avfs_canary_code;
  output [71:0] mtc_tag_rdata;
  output [255:0] mtc_data_rdata, buf_sram_rdata;
  blk_avfs_canary_500 u_avfs (.clk(clk), .rst_n(rst_n), .vdd_trim(avfs_vdd_trim), .canary_code(avfs_canary_code));
  sram_mtc_9kb_6t u_meta_sram (.clk(clk), .ce(mtc_sram_ce), .we(mtc_sram_we), .addr(mtc_sram_addr),
    .data_wdata(mtc_data_wdata), .data_rdata(mtc_data_rdata),
    .tag_wdata(mtc_tag_wdata), .tag_way_we(mtc_tag_way_we), .tag_rdata(mtc_tag_rdata));
  sram_beatbuf_8kb_6t u_buf_sram (.clk(clk), .ce(buf_sram_ce), .we(buf_sram_we), .addr(buf_sram_addr),
    .wdata(buf_sram_wdata), .rdata(buf_sram_rdata));
endmodule
""")
    with open(sp, "w") as f:
        f.write('*SPEF "IEEE 1481-1998"\n*T_UNIT 1 PS\n*C_UNIT 1 FF\n*D_NET clk 12.0\n*END\n')
    return vp, sp


def profile_vcd_telemetry(vcd_path):
    """Single streaming pass over top-level `dut` pins: extracts exact scope, tclk_ps,
    tstart_ps, tend_ps, per-cycle active/idle flags, host/HBM beats, codec_clk_en duty,
    MTC/buf SRAM CE duty, and host response stats."""
    stack = []
    ctrl_scope = None
    bank_scope = None
    timescale_ps = 1.0
    in_ts = False
    id_to_sigs = {}
    sig_to_id = {}

    with open(vcd_path, "r", errors="replace") as f:
        for line in f:
            s = line.strip()
            if in_ts:
                if "1ps" in s: timescale_ps = 1.0
                elif "10ps" in s: timescale_ps = 10.0
                elif "1ns" in s: timescale_ps = 1000.0
                elif "1fs" in s: timescale_ps = 1e-3
                if "$end" in s: in_ts = False
                continue
            if s.startswith("$timescale"):
                if "1ps" in s: timescale_ps = 1.0
                elif "10ps" in s: timescale_ps = 10.0
                elif "1ns" in s: timescale_ps = 1000.0
                elif "1fs" in s: timescale_ps = 1e-3
                if "$end" not in s: in_ts = True
            elif s.startswith("$scope"):
                parts = s.split()
                if len(parts) >= 3:
                    stack.append(parts[2])
                    if parts[2] == "u_ctrl" and ctrl_scope is None:
                        rel = stack[1:] if len(stack) > 1 else list(stack)
                        ctrl_scope = ".".join(rel)
                        bank_scope = ".".join(rel[:-1]) if len(rel) > 1 else None
            elif s.startswith("$upscope"):
                if stack: stack.pop()
            elif s.startswith("$var"):
                parts = s.split()
                if len(parts) >= 5 and len(stack) == 2 and stack[1] == "dut":
                    vname = parts[4]
                    if vname in DUT_TELEM_SIGNALS and vname not in sig_to_id:
                        vid = parts[3]
                        sig_to_id[vname] = vid
                        id_to_sigs.setdefault(vid, []).append(vname)
            elif s.startswith("$enddefinitions"):
                break

        # Stream value changes tracking only our ~22 scalar dut telemetry signals
        vals = {k: 0 for k in DUT_TELEM_SIGNALS}
        cur_t = 0.0
        max_t = 0.0
        clk_rises = []
        # Record per-cycle snapshot right at each rising edge of clk (after reset)
        cycle_snaps = []
        clk_id = sig_to_id.get("clk")
        watched = set(id_to_sigs.keys())

        for line in f:
            if not line: continue
            c0 = line[0]
            if c0 == "#":
                cur_t = float(line[1:].strip()) * timescale_ps
                if cur_t > max_t: max_t = cur_t
            elif c0 in ("0", "1", "x", "X", "z", "Z"):
                vid = line[1:].strip()
                if vid in watched:
                    v = 1 if c0 == "1" else 0
                    if vid == clk_id and v == 1 and vals["clk"] == 0:
                        clk_rises.append(cur_t)
                        # Sample pre-edge registered/handshake values
                        cycle_snaps.append((
                            cur_t,
                            vals["rst_n"],
                            vals["host_req_valid"] & vals["host_req_ready"],
                            vals["host_wdata_valid"] & vals["host_wdata_ready"],
                            vals["host_rdata_valid"] & vals["host_rdata_ready"],
                            vals["hbm_cmd_valid"] & vals["hbm_cmd_ready"],
                            vals["hbm_wdata_valid"] & vals["hbm_wdata_ready"],
                            vals["hbm_rdata_valid"] & vals["hbm_rdata_ready"],
                            vals["codec_clk_en"],
                            vals["mtc_sram_ce"],
                            vals["buf_sram_ce"],
                            vals["host_resp_valid"],
                            vals["host_resp_valid"] & vals["host_resp_passthrough"],
                            vals["host_resp_valid"] & vals["host_resp_mtc_hit"],
                            vals["host_resp_valid"] & vals["host_resp_inplace"],
                            vals["host_req_valid"] | vals["host_wdata_valid"] | vals["host_rdata_valid"] |
                            vals["hbm_cmd_valid"] | vals["hbm_wdata_valid"] | vals["hbm_rdata_valid"] |
                            vals["mtc_sram_ce"] | vals["buf_sram_ce"] | vals["host_resp_valid"],
                        ))
                    for sn in id_to_sigs[vid]:
                        vals[sn] = v

    tclk_ps = round(clk_rises[10] - clk_rises[9], 4) if len(clk_rises) > 12 else 834.0
    # Start analysis cleanly right after reset deasserts (at cycle 10 -> matches 1490/1492 checked cycles!)
    tstart_ps = clk_rises[10] if len(clk_rises) > 12 else 0.0
    tend_ps = max_t

    # Filter snaps inside [tstart_ps, tend_ps)
    win_snaps = [s for s in cycle_snaps if s[0] >= tstart_ps and s[0] < tend_ps]
    n_cyc = max(1, len(win_snaps))
    host_reqs = sum(s[2] for s in win_snaps)
    host_wbeats = sum(s[3] for s in win_snaps)
    host_rbeats = sum(s[4] for s in win_snaps)
    hbm_cmds = sum(s[5] for s in win_snaps)
    hbm_wbeats = sum(s[6] for s in win_snaps)
    hbm_rbeats = sum(s[7] for s in win_snaps)
    codec_en_cyc = sum(s[8] for s in win_snaps)
    mtc_ce_cyc = sum(s[9] for s in win_snaps)
    buf_ce_cyc = sum(s[10] for s in win_snaps)
    host_resps = sum(s[11] for s in win_snaps)
    pt_resps = sum(s[12] for s in win_snaps)
    mtc_hits = sum(s[13] for s in win_snaps)
    inplace_resps = sum(s[14] for s in win_snaps)
    active_cyc = sum(s[15] for s in win_snaps)
    idle_cyc = n_cyc - active_cyc
    active_flags = [int(s[15]) for s in win_snaps]

    return {
        "ctrl_scope": ctrl_scope or "dut.u_ctrl",
        "bank_scope": bank_scope or "dut",
        "timescale_ps": timescale_ps,
        "tclk_ps": tclk_ps,
        "tstart_ps": round(tstart_ps, 4),
        "tend_ps": round(tend_ps, 4),
        "telemetry": {
            "window_cycles": n_cyc,
            "active_cycles": active_cyc,
            "idle_bubble_cycles": idle_cyc,
            "active_duty_pct": round(100.0 * active_cyc / n_cyc, 2),
            "idle_bubble_pct": round(100.0 * idle_cyc / n_cyc, 2),
            "codec_clk_en_cycles": codec_en_cyc,
            "codec_clk_en_duty_pct": round(100.0 * codec_en_cyc / n_cyc, 2),
            "mtc_sram_ce_cycles": mtc_ce_cyc,
            "mtc_sram_ce_duty_pct": round(100.0 * mtc_ce_cyc / n_cyc, 2),
            "buf_sram_ce_cycles": buf_ce_cyc,
            "buf_sram_ce_duty_pct": round(100.0 * buf_ce_cyc / n_cyc, 2),
            "host_reqs": host_reqs,
            "host_wbeats_256b": host_wbeats,
            "host_rbeats_256b": host_rbeats,
            "host_total_beats_256b": host_wbeats + host_rbeats,
            "host_total_bits": (host_wbeats + host_rbeats) * 256,
            "hbm_cmds": hbm_cmds,
            "hbm_wbeats_256b": hbm_wbeats,
            "hbm_rbeats_256b": hbm_rbeats,
            "hbm_total_beats_256b": hbm_wbeats + hbm_rbeats,
            "host_resps": host_resps,
            "pt_resps": pt_resps,
            "mtc_hits": mtc_hits,
            "inplace_resps": inplace_resps,
        },
        "active_flags": active_flags,
    }


def correlate_idle_vs_active_power(cycles_csv, active_flags):
    """Exact per-cycle correlation of active vs idle-bubble power and idle-bubble clock-tree burn."""
    act_p, idl_p = [], []
    act_clk_e, idl_clk_e = 0.0, 0.0
    tot_e, idl_tot_e, act_tot_e = 0.0, 0.0, 0.0
    with open(cycles_csv) as f:
        rd = csv.DictReader(f)
        for i, row in enumerate(rd):
            pmw = float(row["p_tot_mw"])
            etot = float(row["e_tot_pj"])
            eclk = float(row["e_int_clk_pj"]) + float(row["e_sw_clk_pj"])
            tot_e += etot
            is_act = active_flags[i] if i < len(active_flags) else 1
            if is_act:
                act_p.append(pmw)
                act_clk_e += eclk
                act_tot_e += etot
            else:
                idl_p.append(pmw)
                idl_clk_e += eclk
                idl_tot_e += etot
    return {
        "n_active_cycles": len(act_p),
        "n_idle_bubble_cycles": len(idl_p),
        "p_active_avg_mw": round(sum(act_p) / len(act_p), 4) if act_p else 0.0,
        "p_idle_bubble_avg_mw": round(sum(idl_p) / len(idl_p), 4) if idl_p else 0.0,
        "idle_bubble_energy_pct_of_total": round(100.0 * idl_tot_e / tot_e, 2) if tot_e > 0 else 0.0,
        "idle_bubble_clk_burn_pct_of_total": round(100.0 * idl_clk_e / tot_e, 2) if tot_e > 0 else 0.0,
        "total_clk_tree_pct_of_total": round(100.0 * (act_clk_e + idl_clk_e) / tot_e, 2) if tot_e > 0 else 0.0,
    }


def run_one_replay(task):
    suite, w, vk, vt, temp_c, vcd_path, meta, wrap_v, wrap_spef, keep_csv = task
    vdd = 0.70 if vk == "070v" else 0.50
    ctrl_v = f"{S3}/ctrl_zsmalloc/pc_hbm3e_ctrl_cap_bw_LVT.v" if vt == "LVT" else f"{S3}/ctrl_zsmalloc/pc_hbm3e_ctrl_cap_bw_routed.v"
    ctrl_spef = f"{S3}/ctrl_zsmalloc/pc_hbm3e_ctrl_cap_bw.spef"
    ctrl_slew = f"{SLEWS}/ctrl_zsmalloc@{vk}_{vt}.slew.tsv"

    tag = f"{suite}__{w}__{vk}_{vt}_{temp_c}C"
    cyc_csv = os.path.join(OUT_DIR, f"{tag}_cycles.csv")
    bin_csv = os.path.join(OUT_DIR, f"{tag}_bins50ps.csv")

    cmd = [
        BIN,
        "--vdd", str(vdd),
        "--tclk-ps", str(meta["tclk_ps"]),
        "--tstart-ps", str(meta["tstart_ps"]),
        "--tend-ps", str(meta["tend_ps"]),
        "--bin-ps", "50.0",
        "--stdcell-leak-scale", str(BSIM4_STDCELL_LEAK_SCALE[(vk, vt, temp_c)]),
        "--scope", f"{meta['ctrl_scope']}:{ctrl_v}:{ctrl_spef}:{ctrl_slew}",
        "--scope", f"{meta['bank_scope']}:{wrap_v}:{wrap_spef}",
        "--vcd", vcd_path,
        "--out-cycles", cyc_csv,
    ]
    if keep_csv:
        cmd += ["--out-bins", bin_csv]
    if vt == "LVT":
        cmd += ["--vt-override", "LVT"]
    for lp in STDCELL_LIBS[(vk, vt)] + sram_libs_for_corner(vk, temp_c):
        cmd += ["--lib", lp]

    p = subprocess.run(cmd, capture_output=True, text=True, check=True)
    res = json.loads(p.stdout)

    # Correlate active vs idle-bubble power from cycles CSV
    idle_corr = correlate_idle_vs_active_power(cyc_csv, meta["active_flags"])
    if not keep_csv and os.path.exists(cyc_csv):
        os.remove(cyc_csv)

    # Derived metrics: non-clock logic glitch %, pJ/bit (window actual + full-BW peak)
    e_nonclk_logic_pj = max(1e-9, res["e_dyn_pj_per_cyc"] - res["e_clk_total_pj_per_cyc"] - res["e_macro_dyn_pj_per_cyc"])
    glitch_pct_of_nonclk_logic = 100.0 * res["e_glitch_intra_pj_per_cyc"] / e_nonclk_logic_pj
    telem = meta["telemetry"]
    tot_win_e_pj = res["e_tot_pj_per_cyc"] * res["n_cycles"]
    host_bits = telem["host_total_bits"]
    pj_per_host_bit_window = (tot_win_e_pj / host_bits) if host_bits > 0 else None
    # Peak streaming pJ/bit at 256 bits/cyc (1.0x full-rate channel, e.g., 38.4 GB/s per PC @ 1.2 GHz)
    pj_per_bit_full_rate_256b = res["e_tot_pj_per_cyc"] / 256.0
    # Active-cycle pJ/bit (normalized by active cycles only)
    pj_per_bit_active_256b = (idle_corr["p_active_avg_mw"] * meta["tclk_ps"] * 1e-3) / 256.0

    res["suite"] = suite
    res["workload"] = w
    res["voltage_corner"] = vk
    res["vt"] = vt
    res["temp_c"] = temp_c
    res["vcd_file"] = vcd_path
    res["glitch_intra_pct_of_nonclk_logic"] = round(glitch_pct_of_nonclk_logic, 3)
    res["clk_tree_pct_of_dyn"] = round(100.0 * res["p_clk_mw"] / max(1e-9, res["p_dyn_mw"]), 2)
    res["leak_pct_of_tot"] = round(100.0 * res["p_leak_mw"] / max(1e-9, res["p_tot_mw"]), 2)
    res["idle_bubble_analysis"] = idle_corr
    res["telemetry"] = telem
    res["pj_per_host_bit_window"] = round(pj_per_host_bit_window, 5) if pj_per_host_bit_window is not None else None
    res["pj_per_bit_at_256b_per_cyc"] = round(pj_per_bit_full_rate_256b, 5)
    res["pj_per_bit_active_256b"] = round(pj_per_bit_active_256b, 5)
    if keep_csv:
        res["cycles_csv"] = cyc_csv
        res["bins50ps_csv"] = bin_csv
    return tag, res


def check_no_nan(obj, path=""):
    if isinstance(obj, float):
        assert math.isfinite(obj), f"Non-finite float at {path}: {obj}"
    elif isinstance(obj, dict):
        for k, v in obj.items():
            check_no_nan(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            check_no_nan(v, f"{path}[{i}]")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    gls = json.load(open(GLS_MANIFEST))
    wrap_v, wrap_spef = ensure_bank_macro_wrapper()

    # 1. Collect all 16 arch-driven VCDs from %55 manifest + 14 bonus real-4KB-page VCDs
    vcd_entries = []
    for item in gls["vcd_manifest_for_57"]:
        vk = "070v" if "0p70v" in item["corner"] else "050v"
        vcd_entries.append(("arch_driven", item["workload"], vk, item["vcd_path"]))

    for vp in sorted(glob.glob(f"{BONUS_ROOT}/*/sdf_gls_ctrl_k32_*.vcd")):
        wl = os.path.basename(os.path.dirname(vp))
        if wl == "arch_driven":
            continue
        vk = "070v" if "0p70v" in os.path.basename(vp) else "050v"
        vcd_entries.append(("real_4kb_page", wl, vk, vp))

    print(f"[INFO] Profiling telemetry & exact tstart/tend on {len(vcd_entries)} VCDs in parallel...", flush=True)
    metas = {}
    with ThreadPoolExecutor(max_workers=12) as ex:
        futs = [(e, ex.submit(profile_vcd_telemetry, e[3])) for e in vcd_entries]
        for e, fut in futs:
            metas[(e[0], e[1], e[2])] = fut.result()

    for (suite, wl, vk), m in sorted(metas.items()):
        t = m["telemetry"]
        if suite == "arch_driven":
            print(f"  [{suite}] {wl:15s} {vk}: cyc={t['window_cycles']:4d}, act={t['active_duty_pct']:5.1f}%, idle={t['idle_bubble_pct']:5.1f}%, codec_en={t['codec_clk_en_duty_pct']:5.1f}%, mtc_ce={t['mtc_sram_ce_duty_pct']:4.1f}%, buf_ce={t['buf_sram_ce_duty_pct']:4.1f}%, host_beats={t['host_total_beats_256b']:4d}, hbm_beats={t['hbm_total_beats_256b']:4d}", flush=True)

    # 2. Launch ALL 120 C++17 event-driven SDF-VCD replays (16 arch + 14 bonus) x 2 VT x 2 Temps
    tasks = []
    for suite, wl, vk, vp in vcd_entries:
        meta = metas[(suite, wl, vk)]
        for vt in ("SLVT", "LVT"):
            for temp_c in (55, 90):
                # Keep full cycle + 50ps bin CSVs for arch_driven SLVT@90C & LVT@90C (and SLVT@55C) for plotting
                keep_csv = (suite == "arch_driven" and temp_c == 90)
                tasks.append((suite, wl, vk, vt, temp_c, vp, meta, wrap_v, wrap_spef, keep_csv))

    print(f"[INFO] Launching {len(tasks)} C++17 event-driven SDF-VCD replays across 12 threads...", flush=True)
    results = {}
    done = 0
    with ThreadPoolExecutor(max_workers=12) as ex:
        for tag, res in ex.map(run_one_replay, tasks):
            results[tag] = res
            done += 1
            if done % 16 == 0 or done == len(tasks):
                print(f"  progress: {done}/{len(tasks)}", flush=True)

    # 3. Build structured summary + 32-PC Regime-1 & 64-sub-ctrl GPU Regime-2 controller+SRAM rollups
    # Load %50 nway_glue_n2 baseline from stage3_prestage_readiness.json for Regime-2 overhead
    ready = json.load(open(os.path.join(BASE, "stage3_prestage_readiness.json")))
    glue_n2 = ready["p50_nway_glue_opensta"]["n2"]

    rollups_32pc = {}
    arch_wls = [
        "gpu_gemv_bf16", "gpu_sdpa_kv", "gpu_adamw", "gpu_spmv", "gpu_mode00_pt",
        "cpu_gapbs_bfs", "cpu_duckdb", "cpu_mode00_pt",
    ]
    for wl in arch_wls:
        rollups_32pc[wl] = {}
        for vk in ("070v", "050v"):
            for vt in ("SLVT", "LVT"):
                for temp_c in (55, 90):
                    r = results[f"arch_driven__{wl}__{vk}_{vt}_{temp_c}C"]
                    # Regime 1 (32x1 = 32 sub-controllers + 32x MTC/BeatBuf/AVFS)
                    r1_tot_w = 32.0 * r["p_tot_mw"] * 1e-3
                    r1_leak_w = 32.0 * r["p_leak_mw"] * 1e-3
                    r1_clk_w = 32.0 * r["p_clk_mw"] * 1e-3
                    # Regime 2 (32x2 = 64 sub-controllers + 32x nway_glue_n2)
                    gk = f"{vk}_{vt}" if f"{vk}_{vt}" in glue_n2 else f"{vk}_SLVT"
                    g_tot_mw = glue_n2[gk]["p_tot_mw"]
                    g_leak_mw = glue_n2[gk]["p_leak_uw"] * 1e-3 * BSIM4_STDCELL_LEAK_SCALE[(vk, vt, temp_c)]
                    r2_tot_w = (64.0 * r["p_tot_mw"] + 32.0 * g_tot_mw) * 1e-3
                    r2_leak_w = (64.0 * r["p_leak_mw"] + 32.0 * g_leak_mw) * 1e-3
                    rollups_32pc[wl][f"{vk}_{vt}_{temp_c}C"] = {
                        "per_pc_r1_tot_mw": round(r["p_tot_mw"], 3),
                        "per_pc_r1_leak_mw": round(r["p_leak_mw"], 4),
                        "chip_32pc_r1_ctrl_sram_w": round(r1_tot_w, 4),
                        "chip_32pc_r1_leak_w": round(r1_leak_w, 4),
                        "chip_32pc_r1_clk_w": round(r1_clk_w, 4),
                        "chip_32pc_r2_gpu_ctrl_sram_glue_w": round(r2_tot_w, 4),
                        "chip_32pc_r2_gpu_leak_w": round(r2_leak_w, 4),
                        "peak_32pc_r1_w": round(32.0 * r["p_peak_cyc_mw"] * 1e-3, 4),
                        "peak_32pc_r2_w": round((64.0 * r["p_peak_cyc_mw"] + 32.0 * g_tot_mw) * 1e-3, 4),
                    }

    payload = {
        "schema_version": "stage3_arch_vcd_power_audit_v1.0",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source_gls_manifest": GLS_MANIFEST,
        "silicon_artifacts": {
            "ctrl": "%50 FINAL K=32 zsmalloc pc_hbm3e_ctrl_cap_bw (27,427 cells, 90,430 post-SPEF pin slews)",
            "sram_macros": "%53 FINAL 60-corner ngspice-42 BSIM4 sram_mtc_9kb_6t + sram_beatbuf_8kb_6t + blk_avfs_canary_500",
            "nway_glue": "%50 FINAL pc_hbm3e_nway_glue_n2 (for GPU Regime-2 32x2 rollup)",
        },
        "bsim4_stdcell_thermal_scales": {f"{k[0]}_{k[1]}_{k[2]}C": v for k, v in BSIM4_STDCELL_LEAK_SCALE.items()},
        "n_vcds_total": len(vcd_entries),
        "n_replays_total": len(results),
        "arch_driven_workloads": arch_wls,
        "rollups_32pc_ctrl_sram": rollups_32pc,
        "runs": results,
    }
    check_no_nan(payload)
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w") as f:
        json.dump(payload, f, indent=2)

    print("\n=== STAGE-3 ARCH-DRIVEN SUMMARY (0.70V @ 1.20 GHz, 90C Stacked HBM4 Junction) ===")
    print(f"{'Workload':15s} | {'Act%':5s} {'Idle%':5s} {'Cdc%':5s} | {'SLVT mW':8s} {'(Leak)':7s} | {'LVT mW':8s} {'(Leak)':7s} | {'Clk%':5s} {'IdlClk%':7s} | {'Glt%(nc)':8s} | {'PAPR':5s} {'di/dt':7s} | {'pJ/b(win)':9s}")
    for wl in arch_wls:
        rs = results[f"arch_driven__{wl}__070v_SLVT_90C"]
        rl = results[f"arch_driven__{wl}__070v_LVT_90C"]
        t = rs["telemetry"]
        ib = rs["idle_bubble_analysis"]
        pjb = f"{rs['pj_per_host_bit_window']:.4f}" if rs["pj_per_host_bit_window"] is not None else "   N/A"
        print(f"{wl:15s} | {t['active_duty_pct']:5.1f} {t['idle_bubble_pct']:5.1f} {t['codec_clk_en_duty_pct']:5.1f} | {rs['p_tot_mw']:8.3f} {rs['p_leak_mw']:7.3f} | {rl['p_tot_mw']:8.3f} {rl['p_leak_mw']:7.3f} | {rs['clk_tree_pct_of_dyn']:5.1f} {ib['idle_bubble_clk_burn_pct_of_total']:7.1f} | {rs['glitch_intra_pct_of_nonclk_logic']:8.2f} | {rs['papr']:5.2f} {rs['peak_didt_ma_per_ns']:7.1f} | {pjb:>9s}")

    print("\n=== STAGE-3 ARCH-DRIVEN SUMMARY (0.50V @ 0.342 GHz, 55C vs 90C, SLVT vs LVT) ===")
    print(f"{'Workload':15s} | {'SLVT 55C':9s} {'SLVT 90C':9s} | {'LVT 55C':9s} {'LVT 90C':9s} | {'Glt%(nc)':8s} | {'PAPR':5s} {'di/dt':7s}")
    for wl in arch_wls:
        s55 = results[f"arch_driven__{wl}__050v_SLVT_55C"]
        s90 = results[f"arch_driven__{wl}__050v_SLVT_90C"]
        l55 = results[f"arch_driven__{wl}__050v_LVT_55C"]
        l90 = results[f"arch_driven__{wl}__050v_LVT_90C"]
        print(f"{wl:15s} | {s55['p_tot_mw']:6.3f} mW {s90['p_tot_mw']:6.3f} mW | {l55['p_tot_mw']:6.3f} mW {l90['p_tot_mw']:6.3f} mW | {s90['glitch_intra_pct_of_nonclk_logic']:8.2f} | {s90['papr']:5.2f} {s90['peak_didt_ma_per_ns']:7.1f}")
    print(f"\n[DONE] Zero-NaN Stage-3 JSON written to {OUT_JSON} ({len(results)} replays)")


if __name__ == "__main__":
    main()
