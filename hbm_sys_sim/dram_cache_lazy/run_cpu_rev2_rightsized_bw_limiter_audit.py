#!/usr/bin/env python3
"""Cycle-Accurate Right-Sized Hardware Codec-Lane BW Rate-Limiter Audit (ALL 5 Codecs x ALL 21 CPU Apps).

Enforces explicit cycle-by-cycle per-PC + aggregate hardware codec-lane rate limiters in live Verilator 5.055
on locked hardened e8afff89 (`f_ctrl = 0.4535 GHz`, `N_sub = 3`, `n_rtl_insts = 6`, Scaled-DBC `active_recs = 4096`):
  - Hero 3 CPU DDR5 IOD (100 ns / 256 GB/s backing):
      * Baseline: 1,000 GB/s (31.25 GB/s/PC)
      * Right-Sized Primary: 256 GB/s (8.0 GB/s/PC)
      * Auto Fallback Guardband Sweep (if IPC delta < -1.0%): 384 GB/s (12.0/PC) -> 512 GB/s (16.0/PC)
  - Hero 4 CXL 3.0 AIC (300 ns / 64 GB/s backing):
      * Baseline: 1,000 GB/s (31.25 GB/s/PC)
      * Right-Sized Primary: 128 GB/s (4.0 GB/s/PC)
      * Auto Fallback Guardband Sweep (if IPC delta < -1.0%): 256 GB/s (8.0/PC) -> 384 GB/s (12.0/PC)

Evaluates ALL 5 codecs (U0, D1, D2, D3, D5) x ALL 21 CPU workloads (Seen 21WL & Held-Out Fold-0 5WL) x
{nominal, die_p99_95_ip_avg} from results/e1_m1024_bist_clamped_eval.json, joined against right-sized 3nm/7nm
silicon areas & lane counts in results/hero4_all5_rightsized_silicon_spec.json.

ZERO overwrites of prior CPU JSONs! Writes ONLY:
  - /home/matt/compression/results/cpu_rev2_rightsized_bw_limiter_audit.json
  - /home/matt/compression/results/cpu_rev2_rightsized_bw_peak_audit.json (symlink alias)
  - /home/matt/compression/CPU_REV2_RIGHTSIZED_BW_LIMITER_AUDIT_REPORT.md
  - /home/matt/compression/results/.cpu_rev2_rightsized_bw_limiter_audit_done
"""
from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np

SIM_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SIM_DIR))
sys.path.insert(0, str(SIM_DIR.parent))

from run_cpu_rev2_4561851b_unified_all21 import (
    ALL_21_WLS,
    BACKING_TIERS,
    DRIVER_SO,
    PAGE_DISTS,
    ROOT,
    RTL_SO_PATH,
    RTL_V_PATH,
    TRACES_NPZ,
    Rev2Stage1RtlCosimOutput,
    make_loo_burst_cdf_512,
    out_to_dict,
    sha256_file,
)
from run_cpu_rev2_e1_m1024_bist_clamped import (
    DEFAULT_EVAL_JSON,
    DEFAULT_F_CTRL_GHZ,
    DEFAULT_N_RTL_INSTS,
    DEFAULT_N_SUB,
    MODEL_BY_ALIAS,
    MODEL_SPECS,
    parse_e1_bist_eval_json,
)
from run_cpu_rev2_scaled_dbc_all21_2x import gmean

HERO_SPEC_JSON = ROOT / "results/hero4_all5_rightsized_silicon_spec.json"
OUT_JSON = ROOT / "results/cpu_rev2_rightsized_bw_limiter_audit.json"
OUT_JSON_ALIAS = ROOT / "results/cpu_rev2_rightsized_bw_peak_audit.json"
OUT_MD = ROOT / "CPU_REV2_RIGHTSIZED_BW_LIMITER_AUDIT_REPORT.md"
SENTINEL = ROOT / "results/.cpu_rev2_rightsized_bw_limiter_audit_done"
CKPT_DIR = Path("/home/matt/.gemini/antigravity-cli/brain/ab460672-525d-44a2-b4e7-6c6d0143c9de/scratch/rev2_rightsized_bw_ckpt")

AUDIT_DIES = ["nominal", "die_p99_95_ip_avg"]
AUDIT_SPLITS = ["seen", "heldout"]
ALL_5_MODELS = [s[0] for s in MODEL_SPECS]

# (backing_key, bw_gbs, rtt_ns, bw_cap, base_codec_cap, primary_codec_cap, fallback_caps)
TIER_CAP_PLANS = [
    ("ddr5", 256.0, 100.0, 257.0, 1000.0, 256.0, [384.0, 512.0]),
    ("cxl3",  64.0, 300.0,  64.5, 1000.0, 128.0, [256.0, 384.0]),
]


class Rev2CodecQueueStats(ctypes.Structure):
    _fields_ = [
        ("codec_bw_cap_gbs", ctypes.c_double),
        ("per_pc_codec_bw_gbs", ctypes.c_double),
        ("avg_codec_dec_bw_gbs", ctypes.c_double),
        ("avg_codec_enc_bw_gbs", ctypes.c_double),
        ("avg_codec_total_bw_gbs", ctypes.c_double),
        ("peak_inst_100ns_codec_bw_gbs", ctypes.c_double),
        ("peak_inst_1us_codec_bw_gbs", ctypes.c_double),
        ("codec_q_stall_op_pct", ctypes.c_double),
        ("codec_q_busy_cyc_pct", ctypes.c_double),
        ("codec_q_avg_wait_ns", ctypes.c_double),
        ("codec_q_max_wait_ns", ctypes.c_double),
        ("codec_dec_ops", ctypes.c_uint64),
        ("codec_enc_ops", ctypes.c_uint64),
        ("codec_dec_stalled_ops", ctypes.c_uint64),
    ]


_LIB_BW = None


def get_lib_bw():
    global _LIB_BW
    if _LIB_BW is None:
        lib = ctypes.CDLL(str(DRIVER_SO))
        lib.run_cpu_rev2_stage1_rtl_cosim_bwcap.argtypes = [
            ctypes.c_char_p,
            ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_uint16), ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_int, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int64,
            ctypes.c_int, ctypes.c_int, ctypes.c_double,
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_uint16), ctypes.c_uint32,
            ctypes.c_uint64, ctypes.c_int, ctypes.c_double,
            ctypes.POINTER(Rev2Stage1RtlCosimOutput), ctypes.POINTER(Rev2CodecQueueStats),
        ]
        lib.run_cpu_rev2_stage1_rtl_cosim_bwcap.restype = ctypes.c_int
        _LIB_BW = lib
    return _LIB_BW


def qstats_to_dict(q: Rev2CodecQueueStats) -> dict[str, Any]:
    return {
        "codec_bw_cap_gbs": round(float(q.codec_bw_cap_gbs), 2),
        "per_pc_codec_bw_gbs": round(float(q.per_pc_codec_bw_gbs), 3),
        "avg_codec_dec_bw_gbs": round(float(q.avg_codec_dec_bw_gbs), 3),
        "avg_codec_enc_bw_gbs": round(float(q.avg_codec_enc_bw_gbs), 3),
        "avg_codec_total_bw_gbs": round(float(q.avg_codec_total_bw_gbs), 3),
        "peak_inst_100ns_codec_bw_gbs": round(float(q.peak_inst_100ns_codec_bw_gbs), 2),
        "peak_inst_1us_codec_bw_gbs": round(float(q.peak_inst_1us_codec_bw_gbs), 2),
        "codec_q_stall_op_pct": round(float(q.codec_q_stall_op_pct), 2),
        "codec_q_busy_cyc_pct": round(float(q.codec_q_busy_cyc_pct), 2),
        "codec_q_avg_wait_ns": round(float(q.codec_q_avg_wait_ns), 2),
        "codec_q_max_wait_ns": round(float(q.codec_q_max_wait_ns), 2),
        "codec_dec_ops": int(q.codec_dec_ops),
        "codec_enc_ops": int(q.codec_enc_ops),
        "codec_dec_stalled_ops": int(q.codec_dec_stalled_ops),
    }


def eval_wl_model_bw_bundle(args_tuple: tuple) -> tuple[str, str, dict]:
    """Run baseline (1000 GB/s) vs right-sized (256 DDR5 / 128 CXL) + auto fallback guardbands for ONE (wl, model)."""
    wl, mc, jobs, active_recs, n_rtl_insts, f_ctrl_ghz = args_tuple
    try:
        os.nice(10)
    except OSError:
        pass

    lib = get_lib_bw()
    tr = np.load(TRACES_NPZ)
    pd = np.load(PAGE_DISTS)

    addrs_2d = tr[f"{wl}__addr"]
    wr_2d = np.ascontiguousarray(tr[f"{wl}__wr"], dtype=np.uint8)
    bub_2d = np.ascontiguousarray(tr[f"{wl}__bub"], dtype=np.uint16)
    zero_2d = np.ascontiguousarray(tr[f"{wl}__zero"], dtype=np.uint8)
    n_cores, seg_len = addrs_2d.shape
    all_a = np.empty((n_cores, seg_len), dtype=np.uint64)
    for c in range(n_cores):
        all_a[c] = (np.uint64(c) << np.uint64(26)) | (addrs_2d[c] & np.uint64(0x03FFFFC0))

    mean_bub = max(10.0, float(bub_2d[:, :active_recs].mean()))
    exp_inst = int(max(12_000, min(60_000, round(180.0 * mean_bub))))

    p_a = all_a.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64))
    p_w = wr_2d.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
    p_b = bub_2d.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16))
    p_z = zero_2d.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
    rtl_so_b = str(RTL_SO_PATH).encode("utf-8")

    base_shape = pd[f"{mc}__{wl}__512b"].astype(np.float64)
    spec = MODEL_BY_ALIAS[mc.lower()]
    dec_ns, ucie_ns = spec[4], spec[5]

    sim_cache: dict[tuple, dict] = {}
    n_sims = 0
    n_fallbacks = 0
    t0 = time.time()

    def run_sim(bpb: float, bw_gbs: float, rtt_ns: float, bw_cap: float, codec_cap: float) -> dict:
        nonlocal n_sims
        key = (round(bpb, 6), bw_gbs, rtt_ns, codec_cap)
        if key in sim_cache:
            return dict(sim_cache[key], deduplicated=True)
        cdf = make_loo_burst_cdf_512(base_shape, bpb)
        out = Rev2Stage1RtlCosimOutput()
        qs = Rev2CodecQueueStats()
        rc = lib.run_cpu_rev2_stage1_rtl_cosim_bwcap(
            rtl_so_b, p_a, p_w, p_b, p_z,
            n_cores, seg_len, active_recs, exp_inst,
            1, 0, 2.0, bw_gbs, rtt_ns, f_ctrl_ghz, dec_ns, ucie_ns, 1, 1,
            cdf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)), len(cdf),
            42, n_rtl_insts, codec_cap, ctypes.byref(out), ctypes.byref(qs),
        )
        assert rc == 0, f"Driver rc={rc} on {wl}/{mc}/cap={codec_cap}"
        d = out_to_dict(out)
        assert d["rtl_timeouts"] == 0, f"RTL TIMEOUT on {wl}/{mc}/cap={codec_cap}!"
        assert d["hw_n_mshr"] == 32
        assert d["backing_rd_bw_gbs"] <= bw_cap and d["backing_wr_bw_gbs"] <= bw_cap
        d["bpb_512b_input"] = round(float(bpb), 4)
        d["cr_512b_input"] = round(8.0 / max(1e-6, float(bpb)), 3)
        d["codec_q"] = qstats_to_dict(qs)
        d["deduplicated"] = False
        sim_cache[key] = d
        n_sims += 1
        return d

    out_map: dict[str, Any] = {}
    for sp, die, bpb in jobs:
        ckey = f"{mc}__{sp}__{die}"
        bk_map: dict[str, Any] = {}
        for bkey, bw_gbs, rtt_ns, bw_cap, base_cap, prim_cap, fb_caps in TIER_CAP_PLANS:
            base_r = run_sim(bpb, bw_gbs, rtt_ns, bw_cap, base_cap)
            prim_r = run_sim(bpb, bw_gbs, rtt_ns, bw_cap, prim_cap)
            base_ipc = max(1e-9, base_r["agg_ipc"])
            prim_delta_pct = round(100.0 * (prim_r["agg_ipc"] / base_ipc - 1.0), 3)

            caps_tested: dict[str, Any] = {
                f"cap_{int(base_cap)}": dict(base_r, ipc_delta_pct_vs_1tbs=0.0),
                f"cap_{int(prim_cap)}": dict(prim_r, ipc_delta_pct_vs_1tbs=prim_delta_pct),
            }
            closed_cap = prim_cap if prim_delta_pct >= -1.0 else None
            # Automatic fallback guardband sweep whenever primary cap drops > 1.0% IPC!
            if closed_cap is None:
                for fcap in fb_caps:
                    fr = run_sim(bpb, bw_gbs, rtt_ns, bw_cap, fcap)
                    n_fallbacks += 1
                    fdelta = round(100.0 * (fr["agg_ipc"] / base_ipc - 1.0), 3)
                    caps_tested[f"cap_{int(fcap)}"] = dict(fr, ipc_delta_pct_vs_1tbs=fdelta)
                    if fdelta >= -1.0 and closed_cap is None:
                        closed_cap = fcap
                        break
            bk_map[bkey] = {
                "base_cap_gbs": base_cap,
                "primary_cap_gbs": prim_cap,
                "primary_ipc_delta_pct": prim_delta_pct,
                "triggered_fallback": prim_delta_pct < -1.0,
                "closed_le_1pct_cap_gbs": closed_cap if closed_cap is not None else base_cap,
                "caps": caps_tested,
            }
        out_map[ckey] = bk_map

    print(
        f"  [{wl:22s} | {mc:16s}] {n_sims:2d} sims ({n_fallbacks} fallbacks) in {time.time()-t0:5.1f}s",
        flush=True,
    )
    return wl, mc, out_map


def build_report(payload: dict) -> str:
    m = payload["meta"]
    s = payload["summary"]
    hs = payload["hero_silicon_spec_070v"]
    lines = [
        "# CPU Rev-2 Cycle-Accurate Right-Sized Hardware Codec-Lane BW Rate-Limiter Audit (ALL 5 Codecs × ALL 21 Apps)",
        "",
        f"- **Hardened RTL:** `{m['rtl_v_path']}` (`sha256: {m['rtl_v_sha256'][:12]}...`, `f_ctrl = {m['f_ctrl_ghz']} GHz`, `N_sub = {m['n_sub']}`, `n_rtl_insts = {m['n_rtl_insts']}`, `N_MSHR = 32`, `N_VBQ = 4`)",
        f"- **Bridge `.so`:** `{m['rtl_so_path']}` (`sha256: {m['rtl_so_sha256'][:12]}...`, `Bridge-R2-04a/04b`)",
        f"- **E1 Input:** `{m['eval_json_path']}` (`sha256: {m['eval_json_sha256'][:12]}...`, `Nominal` & `die_p99_95_ip_avg`)",
        f"- **Verification Sign-Off:** `{m['total_unique_sims']}` live Verilator 5.055 runs · **`{m['total_timeouts']}` timeouts** · DDR5 & CXL3 BW caps respected · automatic `<= 1.0%` fallback guardband closure (`384/512 GB/s` DDR5, `256/384 GB/s` CXL).",
        "",
        "## 1. Silicon Unlock Under Right-Sizing (`0.70V`, Global-Safe 99.95% Full-IP Yield, ZERO AVFS)",
        "",
        "| Codec | 1.0 TB/s R1 (`3nm` / `7nm` mm²) | Hero 3 DDR5 `256 GB/s` (`3nm` / lanes) | Fallback `384 GB/s` (`3nm`) | Fallback `512 GB/s` (`3nm`) | Hero 4 CXL `128 GB/s` (`3nm` / lanes) | 3nm Savings (`256` / `128` vs `1 TB/s`) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for mc, ms, *_ in MODEL_SPECS:
        h1 = hs["HERO_1_1000GBs"][ms]
        h3 = hs["HERO_3_DDR5_256GBs"][ms]
        f384 = hs["FALLBACK_DDR5_384GBs"][ms]
        f512 = hs["FALLBACK_DDR5_512GBs"][ms]
        h4 = hs["HERO_4_CXL_128GBs"][ms]
        s256 = 100.0 * (1.0 - h3["area_3nm_mm2"] / h1["area_3nm_mm2"])
        s128 = 100.0 * (1.0 - h4["area_3nm_mm2"] / h1["area_3nm_mm2"])
        lines.append(
            f"| `{mc}` | {h1['area_3nm_mm2']:.2f} / {h1['area_7nm_mm2']:.2f} | **{h3['area_3nm_mm2']:.2f} mm²** ({h3['lanes_total']}L) | "
            f"{f384['area_3nm_mm2']:.2f} mm² | {f512['area_3nm_mm2']:.2f} mm² | **{h4['area_3nm_mm2']:.2f} mm²** ({h4['lanes_total']}L) | "
            f"**-{s256:.1f}%** / **-{s128:.1f}%** |"
        )
    lines.append("")

    for bkey, cap_lbl, prim_cap in [
        ("ddr5", "Hero 3 — CPU DDR5 IOD (`256 GB/s = 8.0 GB/s/PC` vs `1.0 TB/s`)", 256),
        ("cxl3", "Hero 4 — CXL 3.0 AIC (`128 GB/s = 4.0 GB/s/PC` vs `1.0 TB/s`)", 128),
    ]:
        lines.append(f"## 2.{1 if bkey == 'ddr5' else 2} {cap_lbl} — All-5-Codec Summary (`Seen 21WL` & `Held-Out F0-5WL`)")
        lines.append("")
        lines.append(
            "| Codec | Split | Corner | Geomean IPC Δ (`Prim` vs `1 TB/s`) | Worst-App Δ (`Prim`) | Apps `<-1.0%` @ Prim | Mean / Max Avg Codec BW | Max Peak `100ns` / `1us` BW | Mean / Max Queue Stall% | Closed Guardband (`≤1%`) |"
        )
        lines.append("|---|---|---|---:|---:|---:|---:|---:|---:|---:|")
        for mc in ALL_5_MODELS:
            for sp in AUDIT_SPLITS:
                for die in AUDIT_DIES:
                    sk = f"{mc}__{sp}__{die}"
                    if sk not in s[bkey]:
                        continue
                    r = s[bkey][sk]
                    lines.append(
                        f"| `{mc}` | `{sp}` ({r['n_wls']}WL) | `{die}` | **{r['gmean_ipc_delta_pct']:+.2f}%** | {r['worst_app_ipc_delta_pct']:+.2f}% (`{r['worst_app']}`) | "
                        f"{r['n_drop_gt_1pct']}/{r['n_wls']} | {r['mean_avg_codec_bw_gbs']:.1f} / {r['max_avg_codec_bw_gbs']:.1f} | "
                        f"{r['max_peak_100ns_bw_gbs']:.1f} / {r['max_peak_1us_bw_gbs']:.1f} | "
                        f"{r['mean_stall_op_pct']:.1f}% / {r['max_stall_op_pct']:.1f}% | **`{int(r['locked_zero_reg_cap_gbs'])} GB/s`** |"
                    )
        lines.append("")

    # Per-workload breakdown for D2 (P99.95 Seen) on BOTH DDR5 256 GB/s and CXL 128 GB/s
    lines.append("## 3. Per-Workload Instantaneous Peak BW, Codec Queue Stall & IPC Delta (`D2_Dense_1L_HFV3`, Seen `die_p99_95_ip_avg`)")
    lines.append("")
    lines.append("| Workload | DDR5 `256` ΔIPC | DDR5 Avg / Pk100ns BW | DDR5 StallOp% (`avgWait`) | DDR5 Closed Cap | CXL `128` ΔIPC | CXL Avg / Pk100ns BW | CXL StallOp% (`avgWait`) | CXL Closed Cap |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    ck = "D2_Dense_1L_HFV3__seen__die_p99_95_ip_avg"
    for wl in ALL_21_WLS:
        wd = payload["workloads"][wl][ck]["ddr5"]
        wc = payload["workloads"][wl][ck]["cxl3"]
        dp = wd["caps"]["cap_256"]["codec_q"]
        cp = wc["caps"]["cap_128"]["codec_q"]
        lines.append(
            f"| `{wl}` | **{wd['primary_ipc_delta_pct']:+.2f}%** | {dp['avg_codec_total_bw_gbs']:.2f} / {dp['peak_inst_100ns_codec_bw_gbs']:.1f} | "
            f"{dp['codec_q_stall_op_pct']:.1f}% ({dp['codec_q_avg_wait_ns']:.1f}ns) | `{int(wd['closed_le_1pct_cap_gbs'])}` | "
            f"**{wc['primary_ipc_delta_pct']:+.2f}%** | {cp['avg_codec_total_bw_gbs']:.2f} / {cp['peak_inst_100ns_codec_bw_gbs']:.1f} | "
            f"{cp['codec_q_stall_op_pct']:.1f}% ({cp['codec_q_avg_wait_ns']:.1f}ns) | `{int(wc['closed_le_1pct_cap_gbs'])}` |"
        )
    lines.append("")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--active-recs", type=int, default=4096)
    ap.add_argument("--n-rtl-insts", type=int, default=DEFAULT_N_RTL_INSTS)
    ap.add_argument("--f-ctrl-ghz", type=float, default=DEFAULT_F_CTRL_GHZ)
    ap.add_argument("--no-ckpt", action="store_true")
    args = ap.parse_args()

    try:
        os.nice(10)
    except OSError:
        pass

    rtl_v_sha = sha256_file(RTL_V_PATH)
    rtl_so_sha = sha256_file(RTL_SO_PATH)
    drv_so_sha = sha256_file(DRIVER_SO)
    eval_sha = sha256_file(DEFAULT_EVAL_JSON)
    parsed = parse_e1_bist_eval_json(DEFAULT_EVAL_JSON, ALL_5_MODELS, AUDIT_SPLITS, AUDIT_DIES, ALL_21_WLS)
    assert not parsed["missing"], f"Missing cells in E1 eval JSON: {parsed['missing']}"

    hero_raw = json.loads(HERO_SPEC_JSON.read_text())
    hero_070 = {
        "HERO_1_1000GBs": hero_raw["heroes"]["HERO_1_GPU_R1_BASEDIE_1000GBs"]["by_vdd"]["0.70V"],
        "HERO_3_DDR5_256GBs": hero_raw["heroes"]["HERO_3_CPU_DDR5_IOD_256GBs"]["by_vdd"]["0.70V"],
        "FALLBACK_DDR5_384GBs": hero_raw["heroes"]["FALLBACK_CPU_DDR5_IOD_384GBs"]["by_vdd"]["0.70V"],
        "FALLBACK_DDR5_512GBs": hero_raw["heroes"]["FALLBACK_CPU_DDR5_IOD_512GBs"]["by_vdd"]["0.70V"],
        "HERO_4_CXL_128GBs": hero_raw["heroes"]["HERO_4_CXL3_AIC_128GBs"]["by_vdd"]["0.70V"],
    }

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    tag = f"{rtl_v_sha[:8]}_{rtl_so_sha[:8]}_{drv_so_sha[:8]}_{eval_sha[:8]}_r{args.active_recs}_p{args.n_rtl_insts}_f{int(round(args.f_ctrl_ghz*10000))}"

    print(f"=== CPU Rev-2 Right-Sized Codec-Lane BW Rate-Limiter Audit (ALL 5 Codecs x ALL 21 Apps) ===", flush=True)
    print(f"  RTL={rtl_v_sha[:12]} | SO={rtl_so_sha[:12]} | f_ctrl={args.f_ctrl_ghz} GHz | n_rtl_insts={args.n_rtl_insts} | workers={args.workers}", flush=True)

    t0 = time.time()
    workloads_out: dict[str, dict] = {wl: {} for wl in ALL_21_WLS}
    todo = []
    for wl in ALL_21_WLS:
        for mc in ALL_5_MODELS:
            cp = CKPT_DIR / f"bw_{wl}_{mc}_{tag}.json"
            if not args.no_ckpt and cp.exists():
                workloads_out[wl].update(json.loads(cp.read_text()))
                continue
            jobs = []
            for sp in AUDIT_SPLITS:
                for die in AUDIT_DIES:
                    bmap = parsed["cells"][mc][sp][die]["bpb_512b_by_wl"]
                    if wl in bmap:
                        jobs.append((sp, die, bmap[wl]))
            if jobs:
                todo.append((wl, mc, jobs, args.active_recs, args.n_rtl_insts, args.f_ctrl_ghz))

    if todo:
        print(f"Running {len(todo)} (WL, codec) bundles across {min(args.workers, len(todo))} workers (nice -n 10)...", flush=True)
        done = 0
        with ProcessPoolExecutor(max_workers=min(args.workers, len(todo))) as ex:
            futs = {ex.submit(eval_wl_model_bw_bundle, item): (item[0], item[1]) for item in todo}
            for fut in as_completed(futs):
                wl, mc, res = fut.result()
                workloads_out[wl].update(res)
                cp = CKPT_DIR / f"bw_{wl}_{mc}_{tag}.json"
                cp.write_text(json.dumps(res, indent=2))
                done += 1
                if done % 15 == 0 or done == len(todo):
                    print(f"  [PROGRESS] {done}/{len(todo)} bundles complete ({time.time()-t0:.0f}s elapsed)", flush=True)

    # Build global summary & audit invariants
    tot_unique_sims = 0
    tot_timeouts = 0
    summary: dict[str, dict] = {"ddr5": {}, "cxl3": {}}
    for bkey, _bw, _rtt, _cap, base_cap, prim_cap, _fbs in TIER_CAP_PLANS:
        pk = f"cap_{int(prim_cap)}"
        bk = f"cap_{int(base_cap)}"
        for mc in ALL_5_MODELS:
            for sp in AUDIT_SPLITS:
                for die in AUDIT_DIES:
                    sk = f"{mc}__{sp}__{die}"
                    cell_wls = [w for w in ALL_21_WLS if sk in workloads_out[w]]
                    if not cell_wls:
                        continue
                    ratios = []
                    deltas = []
                    avg_bws = []
                    pk100s = []
                    pk1us = []
                    stalls = []
                    closed_caps = []
                    worst_d = 1e9
                    worst_w = cell_wls[0]
                    for w in cell_wls:
                        node = workloads_out[w][sk][bkey]
                        for cnode in node["caps"].values():
                            if not cnode.get("deduplicated", False):
                                tot_unique_sims += 1
                            tot_timeouts += int(cnode["rtl_timeouts"])
                        pr = node["caps"][pk]
                        br = node["caps"][bk]
                        ratios.append(pr["agg_ipc"] / max(1e-9, br["agg_ipc"]))
                        d_pct = node["primary_ipc_delta_pct"]
                        deltas.append(d_pct)
                        if d_pct < worst_d:
                            worst_d = d_pct
                            worst_w = w
                        cq = pr["codec_q"]
                        avg_bws.append(cq["avg_codec_total_bw_gbs"])
                        pk100s.append(cq["peak_inst_100ns_codec_bw_gbs"])
                        pk1us.append(cq["peak_inst_1us_codec_bw_gbs"])
                        stalls.append(cq["codec_q_stall_op_pct"])
                        closed_caps.append(float(node["closed_le_1pct_cap_gbs"]))
                    gm_delta = round(100.0 * (gmean(ratios) - 1.0), 3)
                    summary[bkey][sk] = {
                        "n_wls": len(cell_wls),
                        "gmean_ipc_delta_pct": gm_delta,
                        "worst_app": worst_w,
                        "worst_app_ipc_delta_pct": round(worst_d, 3),
                        "n_drop_gt_1pct": int(sum(1 for x in deltas if x < -1.0)),
                        "mean_avg_codec_bw_gbs": round(float(np.mean(avg_bws)), 2),
                        "max_avg_codec_bw_gbs": round(float(np.max(avg_bws)), 2),
                        "max_peak_100ns_bw_gbs": round(float(np.max(pk100s)), 2),
                        "max_peak_1us_bw_gbs": round(float(np.max(pk1us)), 2),
                        "mean_stall_op_pct": round(float(np.mean(stalls)), 2),
                        "max_stall_op_pct": round(float(np.max(stalls)), 2),
                        "locked_zero_reg_cap_gbs": float(max(closed_caps)),
                    }

    assert tot_timeouts == 0, f"Found {tot_timeouts} RTL timeouts!"
    payload = {
        "meta": {
            "schema": "cpu_rev2_rightsized_bw_limiter_audit_v1",
            "rtl_v_path": str(RTL_V_PATH),
            "rtl_v_sha256": rtl_v_sha,
            "rtl_so_path": str(RTL_SO_PATH),
            "rtl_so_sha256": rtl_so_sha,
            "driver_so_sha256": drv_so_sha,
            "eval_json_path": str(DEFAULT_EVAL_JSON),
            "eval_json_sha256": eval_sha,
            "hero_spec_json": str(HERO_SPEC_JSON),
            "f_ctrl_ghz": args.f_ctrl_ghz,
            "n_sub": DEFAULT_N_SUB,
            "n_rtl_insts": args.n_rtl_insts,
            "active_recs": args.active_recs,
            "models": ALL_5_MODELS,
            "splits": AUDIT_SPLITS,
            "dies": AUDIT_DIES,
            "workloads": ALL_21_WLS,
            "total_unique_sims": tot_unique_sims,
            "total_timeouts": tot_timeouts,
            "wall_sec": round(time.time() - t0, 2),
        },
        "hero_silicon_spec_070v": hero_070,
        "summary": summary,
        "workloads": workloads_out,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n")
    if OUT_JSON_ALIAS.is_symlink() or OUT_JSON_ALIAS.exists():
        OUT_JSON_ALIAS.unlink()
    OUT_JSON_ALIAS.symlink_to(OUT_JSON.name)
    OUT_MD.write_text(build_report(payload))
    SENTINEL.touch()
    print(
        f"\nDONE in {time.time()-t0:.1f}s! Wrote {OUT_JSON} ({OUT_JSON.stat().st_size/1024:.1f} KB), "
        f"symlink {OUT_JSON_ALIAS.name}, and {OUT_MD} ({OUT_MD.stat().st_size/1024:.1f} KB)",
        flush=True,
    )


if __name__ == "__main__":
    main()
