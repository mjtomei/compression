#!/usr/bin/env python3
"""
Turnkey Stage-3 Unified Rev-2 CPU+GPU SDF-VCD Power, C5 ICG Clock-Gating Proof,
di/dt, Glitch & 55C/90C Thermal Audit Runner
(`pc_hbm3e_ctrl_rev2` + 6 REAL %53 B11 Compact-v2 8T BSIM4 SRAM/AVFS Macros)

Consumes %55's FINAL 3D-SPEF SDF-GLS Stage-2 VCDs across ALL 6 Unified Rev-2
CPU+GPU windows (win1..win6 x 0.70V & 0.50V = 12 SDF-VCDs):
  CPU DRAM-Cache (cfg_gpu_flat_mode=0):
    - win1_ddr5_2x_gapbs_pr_rev2_hum_vbq_2bankdbc
    - win2_cxl3_2x_gapbs_bfs_sparse_mbpf_mshr
    - win3_ddr5_3x_crypto_aes_mode00_1w64_icg      (0.000% codec_clk_en + ICG)
    - win4_dynamic_switch_q4_to_1w64_drain_rev2
  GPU Flat 512B (cfg_gpu_flat_mode=1):
    - win5_gpu_gemv_512b_active
    - win6_gpu_sparse_idletag_pt                   (0.000% codec_clk_en + ICG)

Links 100% FINAL signed-off silicon:
  - %50 FINAL `pc_hbm3e_ctrl_rev2` (168,463 stdcells, 15,365 DFFs, 4 native ASAP7
    ICGx* cells [1x ICGx4 + 3x ICGx2], 3D .spef + exact 582,115-pin OpenSTA slews)
  - %53 FINAL B11 Compact-v2 8T Dual-Vt BSIM4 SRAMs + AVFS (6 macros/PC, native
    55C & 90C .libs + live CE-gating on CTS-matched clk_sram):
      1x sram_mtc_16kb_8t, 2x sram_dbc_16kb_8t (u_dbc0 + u_dbc1 = 32 KB/PC),
      1x sram_mbpf_512b_8t, 1x sram_beatbuf_8kb_8t, 1x blk_avfs_canary_500
  - Full 2x2x2 corner matrix: (0.70V, 0.50V) x (SLVT, LVT) x (55C, 90C) -> 48 replays!
"""
import argparse
import csv
import glob
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

BASE = "/home/matt/compression/fc_signoff/hbm_pareto_power"
BIN = os.path.join(BASE, "vcd_timebased_power")
CACHE = os.path.join(BASE, "cache")
S3 = os.path.join(BASE, "stage3_final_cache")
REV2_DIR = os.path.join(S3, "ctrl_rev2")
SLEWS = os.path.join(S3, "slews")
OUT_DIR = os.path.join(BASE, "stage3_rev2_audit_out")
REV1_AUDIT_JSON = "/home/matt/compression/results/stage3_dramcache_vcd_power_audit.json"

# Exact ngspice-42 BSIM4 stdcell thermal leakage calibration (measured on legion-wsl)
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
        f"{S3}/antenna_kit/pdn_phys_cells_070v.lib",
    ],
    ("070v", "LVT"): [
        f"{S3}/stdcell_lvt/asap7sc7p5t_INVBUF_LVT_TT_nldm_220122.lib",
        f"{S3}/stdcell_lvt/asap7sc7p5t_SIMPLE_LVT_TT_nldm_211120.lib",
        f"{S3}/stdcell_lvt/asap7sc7p5t_AO_LVT_TT_nldm_211120.lib",
        f"{S3}/stdcell_lvt/asap7sc7p5t_OA_LVT_TT_nldm_211120.lib",
        f"{S3}/stdcell_lvt/asap7sc7p5t_SEQ_LVT_TT_nldm_220123.lib",
        f"{S3}/stdcell_lvt/v5_custom_cells_LVT_TT_0700_25C.lib",
        f"{S3}/antenna_kit/pdn_phys_cells_070v.lib",
    ],
    ("050v", "SLVT"): [
        f"{CACHE}/asap7_used71_SLVT_TT_0500_55C.lib",
        f"{CACHE}/asap7_supp_comb_0500.lib",
        f"{S3}/stdcell_lvt/asap7_supp_seq_0500_SLVT.lib",
        f"{CACHE}/v5_custom_cells_SLVT_TT_0500_55C.lib",
        f"{S3}/antenna_kit/pdn_phys_cells_050v.lib",
    ],
    ("050v", "LVT"): [
        f"{S3}/stdcell_lvt/asap7_used71_LVT_TT_0500_55C.lib",
        f"{S3}/stdcell_lvt/asap7_supp_comb_0500_LVT.lib",
        f"{S3}/stdcell_lvt/asap7_supp_seq_0500_LVT.lib",
        f"{S3}/stdcell_lvt/v5_custom_cells_LVT_TT_0500_55C.lib",
        f"{S3}/antenna_kit/pdn_phys_cells_050v.lib",
    ],
}

# Verified physical FF partition of BUG-17-clean pc_hbm3e_ctrl_rev2_routed.v (0 unmapped DFFs)
REV2_CLK_DOMAINS = {
    "rtl_sha256": "e8afff8986a0ed276fd45a94b4348090e1c566efd8ba31a52ec1a52b196da431",
    "stdcells_total": 165138,
    "total_dffs": 15365,
    "ungated_root_cell": "BUFx16f_ASAP7_75t_SL",
    "ungated_root_dffs": 11964,
    "icg_mshr_dffs": 1600,
    "icg_q4_dffs": 1465,
    "icg_vbq_dffs": 336,
    "gated_dffs_total": 3401,
    "icg_cells": 3,
    "cts_bufs_ungated": 558,
    "cts_bufs_gated": 232,
}

REV2_WINDOWS = [
    ("win1_ddr5_2x_gapbs_pr_rev2_hum_vbq_2bankdbc", "CPU"),
    ("win2_cxl3_2x_gapbs_bfs_sparse_mbpf_mshr",     "CPU"),
    ("win3_ddr5_3x_crypto_aes_mode00_1w64_icg",     "CPU"),
    ("win4_dynamic_switch_q4_to_1w64_drain_rev2",   "CPU"),
    ("win5_gpu_gemv_512b_active",                   "GPU"),
    ("win6_gpu_sparse_idletag_pt",                  "GPU"),
]

TELEM_SIGS = [
    "clk", "clk_sram", "rst_n",
    "cfg_gpu_flat_mode", "stat_gpu_active_pt",
    "stat_icg_mshr_en", "stat_icg_vbq_en", "stat_icg_q4_en",
    "codec_clk_en",
    "host_req_valid", "host_req_ready", "host_wdata_valid", "host_wdata_ready",
    "host_rdata_valid", "host_rdata_ready", "host_resp_valid",
    "host_resp_dc_hit", "host_resp_dbc_hit", "host_resp_mtc_hit", "host_resp_bk_bypass",
    "host_resp_lazy_comp", "host_resp_passthrough", "host_resp_cwf", "host_resp_coalesced",
    "hbm_cmd_valid", "hbm_cmd_ready", "hbm_wdata_valid", "hbm_wdata_ready",
    "hbm_rdata_valid", "hbm_rdata_ready",
    "bk_cmd_valid", "bk_cmd_ready", "bk_cmd_drain", "bk_wdata_valid", "bk_rdata_valid",
    "mtc_sram_ce", "dbc0_sram_ce", "dbc1_sram_ce", "mbpf_sram_ce", "buf_sram_ce",
    "obs_mtc_ce", "obs_dbc0_ce", "obs_dbc1_ce", "obs_mbpf_ce", "obs_buf_ce",
]


def sram_libs_for_corner(vk, temp_c, sram_family="8t"):
    vtag = "0700" if vk == "070v" else "0500"
    ctag = f"TT_{vtag}_{temp_c}C"
    suf = "8t" if sram_family == "8t" else "6t"
    sdir = f"{S3}/sram_libs_8t" if sram_family == "8t" else f"{S3}/sram_libs"
    srams = [
        f"sram_mtc_16kb_{suf}",
        f"sram_dbc_16kb_{suf}",
        f"sram_mbpf_512b_{suf}",
        f"sram_beatbuf_8kb_{suf}",
    ]
    libs = [f"{sdir}/{m}/{m}_{ctag}.lib" for m in srams]
    libs.append(f"{S3}/sram_libs/blk_avfs_canary_500/blk_avfs_canary_500_{ctag}.lib")
    return libs


def ensure_rev2_macro_wrapper(sram_family="8t"):
    """Wrapper matching exact rev2_stage1_top_sdf.v macro instance & wire names
    (1x MTC + 2x DBC [u_dbc0, u_dbc1] + 1x MBPF + 1x BeatBuf + 1x AVFS on clk_sram)."""
    suf = "8t" if sram_family == "8t" else "6t"
    wdir = os.path.join(S3, "stage3_wrappers")
    os.makedirs(wdir, exist_ok=True)
    vp = os.path.join(wdir, f"rev2_6macros_{suf}_only.v")
    sp = os.path.join(wdir, f"rev2_6macros_{suf}_only.spef")
    with open(vp, "w") as f:
        f.write(f"""module rev2_6macros_{suf}_only (
  clk_sram, rst_n, avfs_vdd_trim, avfs_canary_code,
  mtc_sram_ce, mtc_sram_we, mtc_sram_addr, mtc_data_wdata, mtc_data_rdata,
  mtc_tag_wdata, mtc_tag_way_we, mtc_tag_rdata,
  dbc0_sram_ce, dbc0_sram_we, dbc0_sram_addr, dbc0_data_wdata, dbc0_data_rdata,
  dbc0_tag_wdata, dbc0_tag_way_we, dbc0_tag_rdata,
  dbc1_sram_ce, dbc1_sram_we, dbc1_sram_addr, dbc1_data_wdata, dbc1_data_rdata,
  dbc1_tag_wdata, dbc1_tag_way_we, dbc1_tag_rdata,
  mbpf_sram_ce, mbpf_sram_we, mbpf_sram_addr, mbpf_sram_wdata, mbpf_sram_rdata,
  buf_sram_ce, buf_sram_we, buf_sram_addr, buf_sram_wdata, buf_sram_rdata
);
  input clk_sram, rst_n;
  input [7:0] avfs_vdd_trim;
  output [7:0] avfs_canary_code;
  input mtc_sram_ce, mtc_sram_we;
  input dbc0_sram_ce, dbc0_sram_we, dbc1_sram_ce, dbc1_sram_we;
  input mbpf_sram_ce, mbpf_sram_we, buf_sram_ce, buf_sram_we;
  input [8:0] mtc_sram_addr, dbc0_sram_addr, dbc1_sram_addr;
  input [10:0] mbpf_sram_addr;
  input [7:0] buf_sram_addr;
  input [3:0] mtc_tag_way_we, dbc0_tag_way_we, dbc1_tag_way_we;
  input [71:0] mtc_tag_wdata;
  output [71:0] mtc_tag_rdata;
  input [95:0] dbc0_tag_wdata, dbc1_tag_wdata;
  output [95:0] dbc0_tag_rdata, dbc1_tag_rdata;
  input [1:0] mbpf_sram_wdata;
  output [1:0] mbpf_sram_rdata;
  input [255:0] mtc_data_wdata, dbc0_data_wdata, dbc1_data_wdata, buf_sram_wdata;
  output [255:0] mtc_data_rdata, dbc0_data_rdata, dbc1_data_rdata, buf_sram_rdata;

  blk_avfs_canary_500 u_avfs (.clk(clk_sram), .rst_n(rst_n), .vdd_trim(avfs_vdd_trim), .canary_code(avfs_canary_code));
  sram_mtc_16kb_{suf} u_mtc (.clk(clk_sram), .ce(mtc_sram_ce), .we(mtc_sram_we), .addr(mtc_sram_addr),
    .data_wdata(mtc_data_wdata), .data_rdata(mtc_data_rdata),
    .tag_wdata(mtc_tag_wdata), .tag_way_we(mtc_tag_way_we), .tag_rdata(mtc_tag_rdata));
  sram_dbc_16kb_{suf} u_dbc0 (.clk(clk_sram), .ce(dbc0_sram_ce), .we(dbc0_sram_we), .addr(dbc0_sram_addr),
    .data_wdata(dbc0_data_wdata), .data_rdata(dbc0_data_rdata),
    .tag_wdata(dbc0_tag_wdata), .tag_way_we(dbc0_tag_way_we), .tag_rdata(dbc0_tag_rdata));
  sram_dbc_16kb_{suf} u_dbc1 (.clk(clk_sram), .ce(dbc1_sram_ce), .we(dbc1_sram_we), .addr(dbc1_sram_addr),
    .data_wdata(dbc1_data_wdata), .data_rdata(dbc1_data_rdata),
    .tag_wdata(dbc1_tag_wdata), .tag_way_we(dbc1_tag_way_we), .tag_rdata(dbc1_tag_rdata));
  sram_mbpf_512b_{suf} u_mbpf (.clk(clk_sram), .ce(mbpf_sram_ce), .we(mbpf_sram_we), .addr(mbpf_sram_addr),
    .wdata(mbpf_sram_wdata), .rdata(mbpf_sram_rdata));
  sram_beatbuf_8kb_{suf} u_buf (.clk(clk_sram), .ce(buf_sram_ce), .we(buf_sram_we), .addr(buf_sram_addr),
    .wdata(buf_sram_wdata), .rdata(buf_sram_rdata));
endmodule
""")
    with open(sp, "w") as f:
        f.write('*SPEF "IEEE 1481-1998"\n*T_UNIT 1 PS\n*C_UNIT 1 FF\n*D_NET clk_sram 22.0\n*END\n')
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
        clk_name = "clk_sram" if "clk_sram" in sig_id else "clk"
        clk_id = sig_id.get(clk_name)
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
                    if vid == clk_id and v == 1 and vals.get(clk_name, 0) == 0:
                        rises.append(cur_t)
                        mtc = vals["mtc_sram_ce"] | vals["obs_mtc_ce"]
                        dbc0 = vals["dbc0_sram_ce"] | vals["obs_dbc0_ce"]
                        dbc1 = vals["dbc1_sram_ce"] | vals["obs_dbc1_ce"]
                        mbp = vals["mbpf_sram_ce"] | vals["obs_mbpf_ce"]
                        buf = vals["buf_sram_ce"] | vals["obs_buf_ce"]
                        txn = (vals["host_req_valid"] | vals["host_wdata_valid"] | vals["host_rdata_valid"] |
                               vals["hbm_cmd_valid"] | vals["hbm_wdata_valid"] | vals["hbm_rdata_valid"] |
                               vals["bk_cmd_valid"] | vals["bk_wdata_valid"] | vals["bk_rdata_valid"] |
                               mtc | dbc0 | dbc1 | mbp | buf | vals["host_resp_valid"])
                        snaps.append((
                            cur_t, txn, vals["codec_clk_en"],
                            vals["stat_icg_mshr_en"], vals["stat_icg_q4_en"], vals["stat_icg_vbq_en"],
                            mtc, dbc0, dbc1, mbp, buf,
                            vals["bk_cmd_drain"],
                            vals["host_wdata_valid"] & vals["host_wdata_ready"],
                            vals["host_rdata_valid"] & vals["host_rdata_ready"],
                            vals["cfg_gpu_flat_mode"], vals["stat_gpu_active_pt"],
                        ))
                    for sn in id_sig[vid]:
                        vals[sn] = v

    tclk_ps = round(rises[10] - rises[9], 4) if len(rises) > 12 else 1000.0
    tstart_ps = rises[10] if len(rises) > 12 else 0.0
    win_snaps = [s for s in snaps if s[0] >= tstart_ps and s[0] < max_t]
    n = max(1, len(win_snaps))
    d_mshr = 100.0 * sum(s[3] for s in win_snaps) / n
    d_q4   = 100.0 * sum(s[4] for s in win_snaps) / n
    d_vbq  = 100.0 * sum(s[5] for s in win_snaps) / n
    gated_ff_act_pct = (
        d_mshr * REV2_CLK_DOMAINS["icg_mshr_dffs"] +
        d_q4   * REV2_CLK_DOMAINS["icg_q4_dffs"] +
        d_vbq  * REV2_CLK_DOMAINS["icg_vbq_dffs"]
    ) / REV2_CLK_DOMAINS["gated_dffs_total"]
    all_ff_act_pct = (
        100.0 * REV2_CLK_DOMAINS["ungated_root_dffs"] +
        gated_ff_act_pct * REV2_CLK_DOMAINS["gated_dffs_total"]
    ) / REV2_CLK_DOMAINS["total_dffs"]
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
            "codec_clk_en_duty_pct": round(100.0 * sum(s[2] for s in win_snaps) / n, 3),
            "icg_mshr_en_duty_pct": round(d_mshr, 2),
            "icg_q4_en_duty_pct": round(d_q4, 2),
            "icg_vbq_en_duty_pct": round(d_vbq, 2),
            "gated_ff_clk_duty_pct": round(gated_ff_act_pct, 2),
            "all_ff_effective_clk_duty_pct": round(all_ff_act_pct, 2),
            "mtc_16kb_ce_duty_pct": round(100.0 * sum(s[6] for s in win_snaps) / n, 2),
            "dbc0_16kb_ce_duty_pct": round(100.0 * sum(s[7] for s in win_snaps) / n, 2),
            "dbc1_16kb_ce_duty_pct": round(100.0 * sum(s[8] for s in win_snaps) / n, 2),
            "dbc_2bank_any_ce_duty_pct": round(100.0 * sum(s[7] | s[8] for s in win_snaps) / n, 2),
            "mbpf_512b_ce_duty_pct": round(100.0 * sum(s[9] for s in win_snaps) / n, 2),
            "buf_8kb_ce_duty_pct": round(100.0 * sum(s[10] for s in win_snaps) / n, 2),
            "bk_drain_cycles": sum(s[11] for s in win_snaps),
            "host_total_bits": sum(s[12] + s[13] for s in win_snaps) * 256,
            "gpu_flat_mode_pct": round(100.0 * sum(s[14] for s in win_snaps) / n, 2),
            "gpu_active_pt_pct": round(100.0 * sum(s[15] for s in win_snaps) / n, 2),
        },
    }


def run_one(task):
    w, dom, vk, vt, tc, vcd_p, meta, wrap_v, wrap_sp, ctrl_v, ctrl_sp, ctrl_sl, sram_fam, keep_csv = task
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
    for lp in STDCELL_LIBS[(vk, vt)] + sram_libs_for_corner(vk, tc, sram_fam):
        cmd += ["--lib", lp]
    res = json.loads(subprocess.run(cmd, check=True, capture_output=True, text=True).stdout)

    # Correlate active vs idle-bubble power
    act_p, idl_p, idl_clk_e, tot_e = [], [], 0.0, 0.0
    flags = meta["active_flags"]
    with open(cyc_csv) as cf:
        for i, row in enumerate(csv.DictReader(cf)):
            pmw, et = float(row["p_tot_mw"]), float(row["e_tot_pj"])
            ec = float(row["e_int_clk_pj"]) + float(row["e_sw_clk_pj"])
            tot_e += et
            if i < len(flags) and flags[i]:
                act_p.append(pmw)
            else:
                idl_p.append(pmw)
                idl_clk_e += ec
    if not keep_csv and os.path.exists(cyc_csv):
        os.remove(cyc_csv)

    e_nc = max(1e-9, res["e_dyn_pj_per_cyc"] - res["e_clk_total_pj_per_cyc"] - res["e_macro_dyn_pj_per_cyc"])
    res["workload"] = w
    res["domain"] = dom
    res["voltage_corner"] = vk
    res["vt"] = vt
    res["temp_c"] = tc
    res["sram_family"] = sram_fam
    res["telemetry"] = meta["telemetry"]
    res["glitch_intra_pct_of_nonclk_logic"] = round(100.0 * res["e_glitch_intra_pj_per_cyc"] / e_nc, 3)
    res["clk_tree_pct_of_dyn"] = round(100.0 * res["p_clk_mw"] / max(1e-9, res["p_dyn_mw"]), 2)
    res["leak_pct_of_tot"] = round(100.0 * res["p_leak_mw"] / max(1e-9, res["p_tot_mw"]), 2)
    res["idle_bubble_clk_burn_pct"] = round(100.0 * idl_clk_e / max(1e-9, tot_e), 2)
    res["p_active_avg_mw"] = round(sum(act_p) / max(1, len(act_p)), 4)
    res["p_idle_avg_mw"] = round(sum(idl_p) / max(1, len(idl_p)), 4)
    res["p_clk_uw_per_ff"] = round(res["p_clk_mw"] * 1000.0 / REV2_CLK_DOMAINS["total_dffs"], 4)
    res["e_clk_fj_per_cyc_per_ff"] = round(res["e_clk_total_pj_per_cyc"] * 1000.0 / REV2_CLK_DOMAINS["total_dffs"], 4)
    res["p_tot_32pc_w"] = round(res["p_tot_mw"] * 32.0 / 1000.0, 5)
    res["p_leak_32pc_mw"] = round(res["p_leak_mw"] * 32.0, 3)
    res["p_clk_32pc_mw"] = round(res["p_clk_mw"] * 32.0, 3)
    if keep_csv:
        res["cycles_csv"] = cyc_csv
        res["bins50ps_csv"] = bin_csv
    return tag, res


def main():
    ap = argparse.ArgumentParser(description="Stage-3 Unified Rev-2 CPU+GPU SDF-VCD Power & C5 ICG Audit Runner")
    ap.add_argument("--vcd-dir", default="/home/matt/compression/results/rev2_stage2_windows",
                    help="Directory containing Stage-2 Rev-2 SDF-GLS VCDs (win1..win6 x 0p70v/0p50v)")
    ap.add_argument("--ctrl-dir", default=REV2_DIR, help="Directory with pc_hbm3e_ctrl_rev2 .spef and _routed.v")
    ap.add_argument("--sram-family", choices=["8t", "6t"], default="8t",
                    help="BSIM4 SRAM family (default: 8t B11 Compact-v2 Dual-Vt)")
    ap.add_argument("--out-json", default="/home/matt/compression/results/stage3_rev2_vcd_power_audit.json")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--skip-quiescent-check", action="store_true")
    args = ap.parse_args()

    if not args.skip_quiescent_check:
        ps = subprocess.run(["bash", "-lc", "ps -eo pid,cmd | grep -E 'vvp.*sim_s2r2' | grep -v grep || true"],
                            capture_output=True, text=True).stdout.strip()
        if ps:
            print(f"[ABORT] Active Stage-2 Rev-2 vvp process detected (VCDs may still be writing):\n{ps}", file=sys.stderr)
            sys.exit(2)

    os.makedirs(OUT_DIR, exist_ok=True)
    wrap_v, wrap_sp = ensure_rev2_macro_wrapper(args.sram_family)
    ctrl_v_slvt = os.path.join(args.ctrl_dir, "pc_hbm3e_ctrl_rev2_routed.v")
    ctrl_v_lvt = os.path.join(args.ctrl_dir, "pc_hbm3e_ctrl_rev2_LVT.v")
    if not os.path.exists(ctrl_v_lvt):
        ctrl_v_lvt = ctrl_v_slvt
    ctrl_sp = os.path.join(args.ctrl_dir, "pc_hbm3e_ctrl_rev2.spef")
    assert os.path.exists(ctrl_v_slvt) and os.path.exists(ctrl_sp), f"Missing routed Rev-2 ctrl in {args.ctrl_dir}"

    all_vcds = sorted(glob.glob(os.path.join(args.vcd_dir, "**", "*.vcd"), recursive=True))
    found = []
    for w, dom in REV2_WINDOWS:
        short = w.split("_")[0]
        for vk in ("070v", "050v"):
            vpat = "0p70v" if vk == "070v" else "0p50v"
            cands = [p for p in all_vcds
                     if (w in os.path.basename(p) or os.path.basename(p).startswith(short + "_"))
                     and (vk in os.path.basename(p).lower() or vpat in os.path.basename(p).lower())]
            if cands:
                found.append((w, dom, vk, cands[0]))
    assert found, f"No Unified Rev-2 SDF-GLS VCDs found under {args.vcd_dir}"

    print(f"[INFO] Found {len(found)} Unified Rev-2 VCDs (SRAM={args.sram_family}); profiling telemetry & ICG duty...", flush=True)
    metas = {}
    with ThreadPoolExecutor(max_workers=min(8, len(found))) as ex:
        for (w, dom, vk, vp), m in zip(found, ex.map(profile_vcd, [x[3] for x in found])):
            metas[(w, vk)] = m
            t = m["telemetry"]
            print(f"  [{dom}] {w:45s} {vk}: cyc={t['window_cycles']} cdc={t['codec_clk_en_duty_pct']}% "
                  f"icg(mshr/q4/vbq)={t['icg_mshr_en_duty_pct']}/{t['icg_q4_en_duty_pct']}/{t['icg_vbq_en_duty_pct']}% "
                  f"mtc={t['mtc_16kb_ce_duty_pct']}% dbc0/1={t['dbc0_16kb_ce_duty_pct']}/{t['dbc1_16kb_ce_duty_pct']}% "
                  f"mbpf={t['mbpf_512b_ce_duty_pct']}% buf={t['buf_8kb_ce_duty_pct']}%", flush=True)

    tasks = []
    for w, dom, vk, vp in found:
        for vt in ("SLVT", "LVT"):
            for tc in (55, 90):
                cv = ctrl_v_lvt if vt == "LVT" else ctrl_v_slvt
                sl = os.path.join(SLEWS, f"ctrl_rev2@{vk}_{vt}.slew.tsv")
                tasks.append((w, dom, vk, vt, tc, vp, metas[(w, vk)], wrap_v, wrap_sp, cv, ctrl_sp, sl, args.sram_family, tc == 90))

    print(f"[INFO] Running {len(tasks)} full SDF-VCD time-based power replays ({args.workers} workers)...", flush=True)
    results = {}
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for tag, r in ex.map(run_one, tasks):
            results[tag] = r
            print(f"  [{tag:58s}] P_tot={r['p_tot_mw']:.3f}mW (32PC={r['p_tot_32pc_w']:.4f}W) "
                  f"clk={r['p_clk_mw']:.3f}mW ({r['clk_tree_pct_of_dyn']:.1f}%dyn) "
                  f"leak={r['p_leak_mw']:.3f}mW idl_clk={r['idle_bubble_clk_burn_pct']:.1f}% "
                  f"glitch={r['glitch_intra_pct_of_nonclk_logic']:.2f}% "
                  f"didt={r['peak_didt_ma_per_ns']:.1f}mA/ns cov={r['vcd_net_coverage_pct']:.2f}%", flush=True)

    # Load Rev-1 baseline for direct C5 delta comparison
    rev1_ref = {}
    if os.path.exists(REV1_AUDIT_JSON):
        r1 = json.load(open(REV1_AUDIT_JSON))
        r1_runs = r1.get("runs", {})
        for corner in ("070v_LVT_90C", "050v_LVT_90C", "070v_SLVT_90C", "050v_SLVT_90C"):
            vals = [v for k, v in r1_runs.items() if k.endswith(corner)]
            if vals:
                rev1_ref[corner] = {
                    "n_windows": len(vals),
                    "p_tot_mw_range": [round(min(v["p_tot_mw"] for v in vals), 3), round(max(v["p_tot_mw"] for v in vals), 3)],
                    "p_clk_mw_range": [round(min(v["p_clk_mw"] for v in vals), 3), round(max(v["p_clk_mw"] for v in vals), 3)],
                    "p_clk_uw_per_ff_range": [round(min(v["p_clk_mw"]*1000.0/6516.0 for v in vals), 3),
                                              round(max(v["p_clk_mw"]*1000.0/6516.0 for v in vals), 3)],
                    "idle_bubble_clk_burn_pct_range": [round(min(v["idle_bubble_clk_burn_pct"] for v in vals), 2),
                                                       round(max(v["idle_bubble_clk_burn_pct"] for v in vals), 2)],
                }

    # Build concise corner rollups
    rollup = {}
    for vk in ("070v", "050v"):
        for vt in ("SLVT", "LVT"):
            for tc in (55, 90):
                ck = f"{vk}_{vt}_{tc}C"
                c_runs = [v for k, v in results.items() if k.endswith(ck)]
                if not c_runs:
                    continue
                cpu_r = [v for v in c_runs if v["domain"] == "CPU"]
                gpu_r = [v for v in c_runs if v["domain"] == "GPU"]
                rollup[ck] = {
                    "all_n": len(c_runs),
                    "p_tot_mw_range": [round(min(v["p_tot_mw"] for v in c_runs), 3), round(max(v["p_tot_mw"] for v in c_runs), 3)],
                    "p_tot_32pc_w_range": [round(min(v["p_tot_32pc_w"] for v in c_runs), 4), round(max(v["p_tot_32pc_w"] for v in c_runs), 4)],
                    "p_clk_mw_range": [round(min(v["p_clk_mw"] for v in c_runs), 3), round(max(v["p_clk_mw"] for v in c_runs), 3)],
                    "p_clk_uw_per_ff_range": [round(min(v["p_clk_uw_per_ff"] for v in c_runs), 3), round(max(v["p_clk_uw_per_ff"] for v in c_runs), 3)],
                    "p_leak_mw_range": [round(min(v["p_leak_mw"] for v in c_runs), 3), round(max(v["p_leak_mw"] for v in c_runs), 3)],
                    "idle_bubble_clk_burn_pct_range": [round(min(v["idle_bubble_clk_burn_pct"] for v in c_runs), 2),
                                                       round(max(v["idle_bubble_clk_burn_pct"] for v in c_runs), 2)],
                    "cpu_p_tot_32pc_w_range": [round(min(v["p_tot_32pc_w"] for v in cpu_r), 4), round(max(v["p_tot_32pc_w"] for v in cpu_r), 4)] if cpu_r else None,
                    "gpu_p_tot_32pc_w_range": [round(min(v["p_tot_32pc_w"] for v in gpu_r), 4), round(max(v["p_tot_32pc_w"] for v in gpu_r), 4)] if gpu_r else None,
                    "vcd_coverage_min_pct": round(min(v["vcd_net_coverage_pct"] for v in c_runs), 4),
                }

    out = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "module": "pc_hbm3e_ctrl_rev2",
        "sram_family": args.sram_family,
        "macros_per_pc": [
            f"sram_mtc_16kb_{args.sram_family}",
            f"sram_dbc_16kb_{args.sram_family} (x2: u_dbc0 + u_dbc1)",
            f"sram_mbpf_512b_{args.sram_family}",
            f"sram_beatbuf_8kb_{args.sram_family}",
            "blk_avfs_canary_500",
        ],
        "clock_domains_physical": REV2_CLK_DOMAINS,
        "bsim4_stdcell_leak_scale": {f"{k[0]}_{k[1]}_{k[2]}C": v for k, v in BSIM4_STDCELL_LEAK_SCALE.items()},
        "n_vcds": len(found),
        "n_replays": len(results),
        "rev1_baseline_ref": rev1_ref,
        "corner_rollup_32pc": rollup,
        "runs": results,
    }
    with open(args.out_json, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n[DONE] Saved {len(results)} Unified Rev-2 SDF-VCD replays -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
