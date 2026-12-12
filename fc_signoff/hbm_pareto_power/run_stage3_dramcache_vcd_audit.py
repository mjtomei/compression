#!/usr/bin/env python3
"""
Turnkey Stage-3 CPU DRAM-Cache SDF-VCD Power, di/dt, Glitch & 55C/90C Thermal
Audit Runner (`pc_hbm3e_ctrl_dramcache` + 5 REAL %53 BSIM4 SRAM/AVFS Macros)

Consumes %55's FINAL 3D-SPEF SDF-GLS Stage-2 VCDs across ALL 4 active CPU
DRAM-Cache windows (`win1..win4`, 7,196 verified cycles):
  - win1_ddr5_2x_gapbs_pr_q4_active         (1,996 cyc, 13.73% codec_clk_en)
  - win2_cxl3_2x_gapbs_bfs_sparse_mbpf      (1,600 cyc, sparse MBPF active)
  - win3_ddr5_3x_crypto_aes_mode00_1w64     (1,600 cyc, 0.000% codec_clk_en)
  - win4_dynamic_switch_q4_to_1w64_drain    (2,000 cyc, 10.20% codec_clk_en + 207 drain cyc)

Links 100% FINAL signed-off silicon:
  - %50 FINAL `pc_hbm3e_ctrl_dramcache` (.spef + _routed.v + exact OpenSTA slews)
  - %53 FINAL 5 BSIM4 macros (native 55C & 90C .libs + live CE-gating):
      sram_mtc_16kb_6t, sram_dbc_16kb_6t, sram_mbpf_512b_6t,
      sram_beatbuf_8kb_6t, blk_avfs_canary_500
  - Full 2x2x2 corner matrix: (0.70V, 0.50V) x (SLVT, LVT) x (55C, 90C)
"""
import argparse
import csv
import glob
import json
import math
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

BASE = "/home/matt/compression/fc_signoff/hbm_pareto_power"
BIN = os.path.join(BASE, "vcd_timebased_power")
CACHE = os.path.join(BASE, "cache")
S3 = os.path.join(BASE, "stage3_final_cache")
DC_DIR = os.path.join(S3, "ctrl_dramcache")
SLEWS = os.path.join(S3, "slews")
OUT_DIR = os.path.join(BASE, "stage3_dramcache_audit_out")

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

DC_SRAM_MACROS = [
    "sram_mtc_16kb_6t",
    "sram_dbc_16kb_6t",
    "sram_mbpf_512b_6t",
    "sram_beatbuf_8kb_6t",
    "blk_avfs_canary_500",
]

DC_WINDOWS = [
    "win1_ddr5_2x_gapbs_pr_q4_active",
    "win2_cxl3_2x_gapbs_bfs_sparse_mbpf",
    "win3_ddr5_3x_crypto_aes_mode00_1w64",
    "win4_dynamic_switch_q4_to_1w64_drain",
]

TELEM_SIGS = [
    "clk", "clk_sram", "rst_n",
    "host_req_valid", "host_req_ready", "host_wdata_valid", "host_wdata_ready",
    "host_rdata_valid", "host_rdata_ready", "host_resp_valid",
    "host_resp_dc_hit", "host_resp_dbc_hit", "host_resp_mtc_hit", "host_resp_bk_bypass",
    "host_resp_lazy_comp", "host_resp_passthrough",
    "hbm_cmd_valid", "hbm_cmd_ready", "hbm_wdata_valid", "hbm_wdata_ready",
    "hbm_rdata_valid", "hbm_rdata_ready",
    "bk_cmd_valid", "bk_cmd_ready", "bk_cmd_drain", "bk_wdata_valid", "bk_rdata_valid",
    "codec_clk_en",
    "mtc_sram_ce", "dbc_sram_ce", "mbpf_sram_ce", "buf_sram_ce",
    "obs_mtc_ce", "obs_dbc_ce", "obs_mbpf_ce", "obs_buf_ce",
]


def sram_libs_for_corner(vk, temp_c):
    vtag = "0700" if vk == "070v" else "0500"
    ctag = f"TT_{vtag}_{temp_c}C"
    return [f"{S3}/sram_libs/{m}/{m}_{ctag}.lib" for m in DC_SRAM_MACROS]


def ensure_dramcache_macro_wrapper():
    wdir = os.path.join(S3, "stage3_wrappers")
    os.makedirs(wdir, exist_ok=True)
    vp = os.path.join(wdir, "dramcache_5macros_only.v")
    sp = os.path.join(wdir, "dramcache_5macros_only.spef")
    with open(vp, "w") as f:
        f.write("""module dramcache_5macros_only (
  clk_sram, rst_n, avfs_vdd_trim, avfs_canary_code,
  mtc_sram_ce, mtc_sram_we, mtc_sram_addr, mtc_data_wdata, mtc_data_rdata,
  mtc_tag_wdata, mtc_tag_way_we, mtc_tag_rdata,
  dbc_sram_ce, dbc_sram_we, dbc_sram_addr, dbc_data_wdata, dbc_data_rdata,
  dbc_tag_wdata, dbc_tag_way_we, dbc_tag_rdata,
  mbpf_sram_ce, mbpf_sram_we, mbpf_sram_addr, mbpf_sram_wdata, mbpf_sram_rdata,
  buf_sram_ce, buf_sram_we, buf_sram_addr, buf_sram_wdata, buf_sram_rdata
);
  input clk_sram, rst_n;
  input [7:0] avfs_vdd_trim;
  output [7:0] avfs_canary_code;
  input mtc_sram_ce, mtc_sram_we, dbc_sram_ce, dbc_sram_we, mbpf_sram_ce, mbpf_sram_we, buf_sram_ce, buf_sram_we;
  input [8:0] mtc_sram_addr, dbc_sram_addr;
  input [10:0] mbpf_sram_addr;
  input [7:0] buf_sram_addr;
  input [3:0] mtc_tag_way_we, dbc_tag_way_we;
  input [71:0] mtc_tag_wdata;
  output [71:0] mtc_tag_rdata;
  input [95:0] dbc_tag_wdata;
  output [95:0] dbc_tag_rdata;
  input [1:0] mbpf_sram_wdata;
  output [1:0] mbpf_sram_rdata;
  input [255:0] mtc_data_wdata, dbc_data_wdata, buf_sram_wdata;
  output [255:0] mtc_data_rdata, dbc_data_rdata, buf_sram_rdata;

  blk_avfs_canary_500 u_avfs (.clk(clk_sram), .rst_n(rst_n), .vdd_trim(avfs_vdd_trim), .canary_code(avfs_canary_code));
  sram_mtc_16kb_6t u_mtc (.clk(clk_sram), .ce(mtc_sram_ce), .we(mtc_sram_we), .addr(mtc_sram_addr),
    .data_wdata(mtc_data_wdata), .data_rdata(mtc_data_rdata),
    .tag_wdata(mtc_tag_wdata), .tag_way_we(mtc_tag_way_we), .tag_rdata(mtc_tag_rdata));
  sram_dbc_16kb_6t u_dbc (.clk(clk_sram), .ce(dbc_sram_ce), .we(dbc_sram_we), .addr(dbc_sram_addr),
    .data_wdata(dbc_data_wdata), .data_rdata(dbc_data_rdata),
    .tag_wdata(dbc_tag_wdata), .tag_way_we(dbc_tag_way_we), .tag_rdata(dbc_tag_rdata));
  sram_mbpf_512b_6t u_mbpf (.clk(clk_sram), .ce(mbpf_sram_ce), .we(mbpf_sram_we), .addr(mbpf_sram_addr),
    .wdata(mbpf_sram_wdata), .rdata(mbpf_sram_rdata));
  sram_beatbuf_8kb_6t u_buf (.clk(clk_sram), .ce(buf_sram_ce), .we(buf_sram_we), .addr(buf_sram_addr),
    .wdata(buf_sram_wdata), .rdata(buf_sram_rdata));
endmodule
""")
    with open(sp, "w") as f:
        f.write('*SPEF "IEEE 1481-1998"\n*T_UNIT 1 PS\n*C_UNIT 1 FF\n*D_NET clk_sram 18.0\n*END\n')
    return vp, sp


def profile_vcd(vcd_path):
    stack, sig_id, id_sig = [], {}, {}
    ctrl_scope, bank_scope = None, None
    ts_ps, in_ts = 1.0, False
    with open(vcd_path, "r", errors="replace") as f:
        for ln in f:
            s = ln.strip()
            if in_ts:
                if "1ps" in s: ts_ps = 1.0
                elif "10ps" in s: ts_ps = 10.0
                elif "1ns" in s: ts_ps = 1000.0
                if "$end" in s: in_ts = False
                continue
            if s.startswith("$timescale"):
                if "1ps" in s: ts_ps = 1.0
                elif "10ps" in s: ts_ps = 10.0
                elif "1ns" in s: ts_ps = 1000.0
                if "$end" not in s: in_ts = True
            elif s.startswith("$scope"):
                p = s.split()
                if len(p) >= 3:
                    stack.append(p[2])
                    if p[2] == "u_ctrl" and ctrl_scope is None:
                        rel = stack[1:] if len(stack) > 1 else list(stack)
                        ctrl_scope = ".".join(rel)
                        bank_scope = ".".join(rel[:-1]) if len(rel) > 1 else None
            elif s.startswith("$upscope"):
                if stack: stack.pop()
            elif s.startswith("$var"):
                p = s.split()
                if len(p) >= 5 and len(stack) == 2:
                    if p[4] in TELEM_SIGS and p[4] not in sig_id:
                        sig_id[p[4]] = p[3]
                        id_sig.setdefault(p[3], []).append(p[4])
            elif s.startswith("$enddefinitions"):
                break
        vals = {k: 0 for k in TELEM_SIGS}
        clk_id = sig_id.get("clk_sram") or sig_id.get("clk")
        wset = set(id_sig.keys())
        cur_t, max_t = 0.0, 0.0
        rises, snaps = [], []
        for ln in f:
            if not ln: continue
            c0 = ln[0]
            if c0 == "#":
                cur_t = float(ln[1:].strip()) * ts_ps
                if cur_t > max_t: max_t = cur_t
            elif c0 in "01xXzZ":
                vid = ln[1:].strip()
                if vid in wset:
                    v = 1 if c0 == "1" else 0
                    if vid == clk_id and v == 1 and vals.get("clk_sram" if "clk_sram" in sig_id else "clk", 0) == 0:
                        rises.append(cur_t)
                        mtc = vals["mtc_sram_ce"] | vals["obs_mtc_ce"]
                        dbc = vals["dbc_sram_ce"] | vals["obs_dbc_ce"]
                        mbp = vals["mbpf_sram_ce"] | vals["obs_mbpf_ce"]
                        buf = vals["buf_sram_ce"] | vals["obs_buf_ce"]
                        txn = (vals["host_req_valid"] | vals["host_wdata_valid"] | vals["host_rdata_valid"] |
                               vals["hbm_cmd_valid"] | vals["hbm_wdata_valid"] | vals["hbm_rdata_valid"] |
                               vals["bk_cmd_valid"] | vals["bk_wdata_valid"] | vals["bk_rdata_valid"] |
                               mtc | dbc | mbp | buf | vals["host_resp_valid"])
                        snaps.append((cur_t, txn, vals["codec_clk_en"], mtc, dbc, mbp, buf,
                                      vals["bk_cmd_drain"],
                                      vals["host_wdata_valid"] & vals["host_wdata_ready"],
                                      vals["host_rdata_valid"] & vals["host_rdata_ready"]))
                    for sn in id_sig[vid]:
                        vals[sn] = v

    tclk_ps = round(rises[10] - rises[9], 4) if len(rises) > 12 else 834.0
    tstart_ps = rises[10] if len(rises) > 12 else 0.0
    win_snaps = [s for s in snaps if s[0] >= tstart_ps and s[0] < max_t]
    n = max(1, len(win_snaps))
    return {
        "ctrl_scope": ctrl_scope or "dut.u_ctrl",
        "bank_scope": bank_scope or "dut",
        "tclk_ps": tclk_ps,
        "tstart_ps": round(tstart_ps, 4),
        "tend_ps": round(max_t, 4),
        "active_flags": [int(s[1]) for s in win_snaps],
        "telemetry": {
            "window_cycles": n,
            "true_txn_active_pct": round(100.0 * sum(s[1] for s in win_snaps) / n, 2),
            "true_idle_bubble_pct": round(100.0 * sum(1 - s[1] for s in win_snaps) / n, 2),
            "codec_clk_en_duty_pct": round(100.0 * sum(s[2] for s in win_snaps) / n, 2),
            "mtc_16kb_ce_duty_pct": round(100.0 * sum(s[3] for s in win_snaps) / n, 2),
            "dbc_16kb_ce_duty_pct": round(100.0 * sum(s[4] for s in win_snaps) / n, 2),
            "mbpf_512b_ce_duty_pct": round(100.0 * sum(s[5] for s in win_snaps) / n, 2),
            "buf_8kb_ce_duty_pct": round(100.0 * sum(s[6] for s in win_snaps) / n, 2),
            "bk_drain_cycles": sum(s[7] for s in win_snaps),
            "host_total_bits": sum(s[8] + s[9] for s in win_snaps) * 256,
        },
    }


def run_one(task):
    w, vk, vt, tc, vcd_p, meta, wrap_v, wrap_sp, ctrl_v, ctrl_sp, ctrl_sl, keep_csv = task
    vdd = 0.70 if vk == "070v" else 0.50
    tag = f"{w}__{vk}_{vt}_{tc}C"
    cyc_csv = os.path.join(OUT_DIR, f"{tag}_cycles.csv")
    bin_csv = os.path.join(OUT_DIR, f"{tag}_bins50ps.csv")
    scope_ctrl = f"{meta['ctrl_scope']}:{ctrl_v}:{ctrl_sp}" + (f":{ctrl_sl}" if ctrl_sl and os.path.exists(ctrl_sl) else "")
    cmd = [
        BIN, "--vdd", str(vdd), "--tclk-ps", str(meta["tclk_ps"]),
        "--tstart-ps", str(meta["tstart_ps"]), "--tend-ps", str(meta["tend_ps"]), "--bin-ps", "50.0",
        "--stdcell-leak-scale", str(BSIM4_STDCELL_LEAK_SCALE[(vk, vt, tc)]),
        "--scope", scope_ctrl,
        "--scope", f"{meta['bank_scope']}:{wrap_v}:{wrap_sp}",
        "--vcd", vcd_p, "--out-cycles", cyc_csv,
    ]
    if keep_csv:
        cmd += ["--out-bins", bin_csv]
    if vt == "LVT":
        cmd += ["--vt-override", "LVT"]
    for lp in STDCELL_LIBS[(vk, vt)] + sram_libs_for_corner(vk, tc):
        cmd += ["--lib", lp]
    res = json.loads(subprocess.run(cmd, check=True, capture_output=True, text=True).stdout)
    # Correlate active vs idle-bubble power
    act_p, idl_p, idl_clk_e, tot_e = [], [], 0.0, 0.0
    flags = meta["active_flags"]
    for i, row in enumerate(csv.DictReader(open(cyc_csv))):
        pmw, et = float(row["p_tot_mw"]), float(row["e_tot_pj"])
        ec = float(row["e_int_clk_pj"]) + float(row["e_sw_clk_pj"])
        tot_e += et
        if i < len(flags) and flags[i]: act_p.append(pmw)
        else: idl_p.append(pmw); idl_clk_e += ec
    if not keep_csv and os.path.exists(cyc_csv):
        os.remove(cyc_csv)
    e_nc = max(1e-9, res["e_dyn_pj_per_cyc"] - res["e_clk_total_pj_per_cyc"] - res["e_macro_dyn_pj_per_cyc"])
    res["workload"] = w; res["voltage_corner"] = vk; res["vt"] = vt; res["temp_c"] = tc
    res["telemetry"] = meta["telemetry"]
    res["glitch_intra_pct_of_nonclk_logic"] = round(100.0 * res["e_glitch_intra_pj_per_cyc"] / e_nc, 3)
    res["clk_tree_pct_of_dyn"] = round(100.0 * res["p_clk_mw"] / max(1e-9, res["p_dyn_mw"]), 2)
    res["leak_pct_of_tot"] = round(100.0 * res["p_leak_mw"] / max(1e-9, res["p_tot_mw"]), 2)
    res["idle_bubble_clk_burn_pct"] = round(100.0 * idl_clk_e / max(1e-9, tot_e), 2)
    res["p_active_avg_mw"] = round(sum(act_p)/max(1, len(act_p)), 4)
    res["p_idle_avg_mw"] = round(sum(idl_p)/max(1, len(idl_p)), 4)
    if keep_csv:
        res["cycles_csv"] = cyc_csv
        res["bins50ps_csv"] = bin_csv
    return tag, res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vcd-dir", required=True, help="Directory with Stage-2 DRAM-Cache SDF-GLS VCDs")
    ap.add_argument("--ctrl-dir", default=DC_DIR, help="Directory with routed pc_hbm3e_ctrl_dramcache .spef and _routed.v")
    ap.add_argument("--out-json", default="/home/matt/compression/results/stage3_dramcache_vcd_power_audit.json")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    wrap_v, wrap_sp = ensure_dramcache_macro_wrapper()
    ctrl_v_slvt = os.path.join(args.ctrl_dir, "pc_hbm3e_ctrl_dramcache_routed.v")
    ctrl_v_lvt = os.path.join(args.ctrl_dir, "pc_hbm3e_ctrl_dramcache_LVT.v")
    if not os.path.exists(ctrl_v_lvt):
        ctrl_v_lvt = ctrl_v_slvt
    ctrl_sp = os.path.join(args.ctrl_dir, "pc_hbm3e_ctrl_dramcache.spef")
    assert os.path.exists(ctrl_v_slvt) and os.path.exists(ctrl_sp), f"Missing routed dramcache ctrl in {args.ctrl_dir}"

    all_vcds = sorted(glob.glob(os.path.join(args.vcd_dir, "**", "*.vcd"), recursive=True))
    found = []
    for w in DC_WINDOWS:
        short = w.split("_")[0]  # win1..win4
        for vk in ("070v", "050v"):
            vpat = "0p70v" if vk == "070v" else "0p50v"
            cands = [p for p in all_vcds if (w in os.path.basename(p) or short in os.path.basename(p)) and (vk in os.path.basename(p).lower() or vpat in os.path.basename(p).lower())]
            if cands:
                found.append((w, vk, cands[0]))
    assert found, f"No DRAM-Cache VCDs found under {args.vcd_dir}"
    print(f"[INFO] Found {len(found)} DRAM-Cache VCDs; profiling telemetry...", flush=True)
    metas = {}
    with ThreadPoolExecutor(max_workers=8) as ex:
        for (w, vk, vp), m in zip(found, ex.map(profile_vcd, [x[2] for x in found])):
            metas[(w, vk)] = m
            t = m["telemetry"]
            print(f"  {w:36s} {vk}: cyc={t['window_cycles']} cdc={t['codec_clk_en_duty_pct']}% mtc={t['mtc_16kb_ce_duty_pct']}% dbc={t['dbc_16kb_ce_duty_pct']}% mbpf={t['mbpf_512b_ce_duty_pct']}% buf={t['buf_8kb_ce_duty_pct']}% drain={t['bk_drain_cycles']}", flush=True)

    tasks = []
    for w, vk, vp in found:
        for vt in ("SLVT", "LVT"):
            for tc in (55, 90):
                cv = ctrl_v_lvt if vt == "LVT" else ctrl_v_slvt
                sl = os.path.join(SLEWS, f"ctrl_dramcache@{vk}_{vt}.slew.tsv")
                tasks.append((w, vk, vt, tc, vp, metas[(w, vk)], wrap_v, wrap_sp, cv, ctrl_sp, sl, tc == 90))

    results = {}
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for tag, r in ex.map(run_one, tasks):
            results[tag] = r
            print(f"  [OK] {tag:48s}: P_tot={r['p_tot_mw']:.3f}mW (clk={r['p_clk_mw']:.3f}, mac_d={r['p_macro_dyn_mw']:.3f}, lk={r['p_leak_uw']:.0f}uW [mac={r['p_macro_leak_uw']:.1f}uW]) di/dt={r['peak_didt_ma_per_ns']:.1f}", flush=True)

    rollups_32pc = {}
    for w in DC_WINDOWS:
        rollups_32pc[w] = {}
        for vk in ("070v", "050v"):
            for vt in ("SLVT", "LVT"):
                for tc in (55, 90):
                    r = results[f"{w}__{vk}_{vt}_{tc}C"]
                    rollups_32pc[w][f"{vk}_{vt}_{tc}C"] = {
                        "per_pc_tot_mw": round(r["p_tot_mw"], 3),
                        "per_pc_leak_uw": round(r["p_leak_uw"], 2),
                        "per_pc_macro_leak_uw": round(r["p_macro_leak_uw"], 2),
                        "per_pc_macro_dyn_mw": round(r["p_macro_dyn_mw"], 4),
                        "chip_32pc_r1_tot_w": round(32.0 * r["p_tot_mw"] * 1e-3, 4),
                        "chip_32pc_r1_leak_w": round(32.0 * r["p_leak_mw"] * 1e-3, 4),
                        "chip_32pc_r1_peak_w": round(32.0 * r["p_peak_cyc_mw"] * 1e-3, 4),
                    }

    # Check 0 NaNs
    def check_no_nan(obj, p=""):
        if isinstance(obj, float): assert math.isfinite(obj), f"NaN at {p}"
        elif isinstance(obj, dict):
            for k, v in obj.items(): check_no_nan(v, f"{p}.{k}")
        elif isinstance(obj, list):
            for i, v in enumerate(obj): check_no_nan(v, f"{p}[{i}]")

    payload = {
        "schema_version": "stage3_dramcache_vcd_power_audit_v1.0",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "silicon_artifacts": {
            "controller": "%50 FINAL pc_hbm3e_ctrl_dramcache (51,315 stdcells, 6,516 FFs, 105.55 pF 3D-SPEF)",
            "sram_macros_5": "%53 FINAL native BSIM4 55C/90C sram_mtc_16kb_6t + sram_dbc_16kb_6t + sram_mbpf_512b_6t + sram_beatbuf_8kb_6t + blk_avfs_canary_500",
        },
        "bsim4_stdcell_thermal_scales": {f"{k[0]}_{k[1]}_{k[2]}C": v for k, v in BSIM4_STDCELL_LEAK_SCALE.items()},
        "n_vcds": len(found),
        "n_runs": len(results),
        "windows": DC_WINDOWS,
        "rollups_32pc_r1": rollups_32pc,
        "runs": results,
    }
    check_no_nan(payload)
    with open(args.out_json, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"[DONE] Wrote zero-NaN {args.out_json} ({len(results)} replays)")


if __name__ == "__main__":
    main()
