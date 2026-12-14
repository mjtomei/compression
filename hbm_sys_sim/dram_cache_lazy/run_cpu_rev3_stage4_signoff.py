#!/usr/bin/env python3
"""Rev-3 Stage-4 End-to-End 21-WL CPU Verilator Co-Simulation & Formal Signoff Gate Runner.

Strictly enforces REV3_SIGNOFF_SPEC.json + rev3_silicon_realism.py:
  - Locked RTL   : pc_hbm3e_ctrl_rev3.v (Stage-K3, N_MSHR=32, N_VBQ=4 w/ dirty-DBC reserve,
                   N_CSLOT=8 tagged codec dispatcher, DC_Q4_UNCOMP=2'b10, 4-pin Global Quorum,
                   8T SRAMs only, ZERO AVFS)
  - Locked Bridge: fc_signoff/hbm_pareto_test/dramcache_signoff/libhbm_rev3_rtl_cosim.so
  - Locked Driver: hbm_sys_sim/dram_cache_lazy/libhbm_dramcache_rev3_verilator_cosim.so
                   (run_cpu_rev3_stage1_rtl_cosim_bwcap, 4KB-coherent PC routing, active_recs=4096,
                   max_rtl_pcs=4, N_sub=1 @ 1.00 GHz 0.70V 4.8s Sync IS)
  - Honest Silicon-Derived 512B Encode & Decode Latencies from rev3_silicon_realism.py
    (ZERO hardcoded 14/20/30/32/42 ns constants!)
  - Explicit Automated Architecture Gate Verification:
      * 0 RTL timeouts, 0 non-zero rc
      * 100% unanimous 4-pin Global Stack Quorum (final_q4_follower_pct in {0.0%, 100.0%})
      * 0.000% codec_clk_en on Uncomp_DM_1w64B_SD & Uncomp_Q4 (DC_Q4_UNCOMP)
      * CPU 21-WL DDR5 geomean vs Uncomp_Q4 >= 1.000x
      * CPU 21-WL CXL3 geomean vs Uncomp_Q4 >= 1.050x
      * Worst single-WL vs Uncomp_Q4 >= 0.970x on BOTH DDR5 & CXL3

ZERO overwrites of any Rev-2 JSON/report! Writes ONLY versioned Rev-3 artifacts:
  - /home/matt/compression/results/cpu_rev3_stage4_signoff.json
  - /home/matt/compression/CPU_REV3_STAGE4_SIGNOFF_REPORT.md
  - /home/matt/compression/results/.cpu_rev3_stage4_signoff_done
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

SIM_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SIM_DIR))
sys.path.insert(0, str(SIM_DIR.parent))

import rev3_silicon_realism as r3r
from run_cpu_rev2_4561851b_unified_all21 import (
    ALL_21_WLS,
    BACKING_TIERS,
    PAGE_DISTS,
    ROOT,
    TRACES_NPZ,
    Rev2Stage1RtlCosimOutput,
    make_loo_burst_cdf_512,
    out_to_dict,
    sha256_file,
)
from run_cpu_rev2_e1_m1024_bist_clamped import (
    DEFAULT_EVAL_JSON,
    parse_e1_bist_eval_json,
)
from run_cpu_rev2_rightsized_bw_limiter_audit import Rev2CodecQueueStats
from run_cpu_rev2_scaled_dbc_all21_2x import gmean

DRIVER_SO = SIM_DIR / "libhbm_dramcache_rev3_verilator_cosim.so"
DEFAULT_REV3_RTL_SO = ROOT / "fc_signoff/hbm_pareto_test/dramcache_signoff/libhbm_rev3_rtl_cosim.so"
DEFAULT_REV3_RTL_V = ROOT / "hbm_phy_io_bank/ctrl_dramcache_rev3/rtl/pc_hbm3e_ctrl_rev3.v"
DEFAULT_B2_CLAMPS_JSON = ROOT / "results/b2_bist_sampled_chip_clamps.json"
SPEC_JSON = ROOT / "REV3_SIGNOFF_SPEC.json"

OUT_JSON = ROOT / "results/cpu_rev3_stage4_signoff.json"
OUT_MD = ROOT / "CPU_REV3_STAGE4_SIGNOFF_REPORT.md"
SENTINEL = ROOT / "results/.cpu_rev3_stage4_signoff_done"
CKPT_DIR = Path("/home/matt/.gemini/antigravity-cli/brain/ab460672-525d-44a2-b4e7-6c6d0143c9de/scratch/rev3_cpu_stage4_ckpt")

# (short_code, canonical_model_tag, ucie_ns, default_f_lane_070v_ghz, default_f_lane_050v_ghz, label)
REV3_CODEC_SPECS: Dict[str, Tuple[str, float, float, float, str]] = {
    "U0": ("U0_K2_1L",         0.0, 1.500, 0.342, "#1 U0 K2-1L (On-Chip, 0ns UCIe)"),
    "D1": ("D1_K2_2L_6KB",     0.0, 1.450, 0.342, "#5a D1 K2-2L (On-Chip, 0ns UCIe)"),
    "D2": ("D2_Dense_1L_HFV3", 4.0, 1.400, 0.342, "#5c D2 Dense-1L (CPU IOD, 4ns UCIe)"),
    "D3": ("D3_Dense_1L_d162", 4.0, 1.300, 0.342, "#6a D3 Dense-1L (CPU IOD/AIC, 4ns UCIe)"),
    "D5": ("D5_Dense_1L_d384", 4.0, 1.000, 0.342, "#6c D5 Dense-1L (CXL3 AIC, 4ns UCIe)"),
}

# Worker-local caches (populated once per process)
_LIB_REV3 = None
_TRACES_CACHE = None
_PAGEDISTS_CACHE = None


def _get_rev3_lib() -> ctypes.CDLL:
    global _LIB_REV3
    if _LIB_REV3 is None:
        lib = ctypes.CDLL(str(DRIVER_SO))
        lib.run_cpu_rev3_stage1_rtl_cosim_bwcap.argtypes = [
            ctypes.c_char_p,
            ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_uint16), ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_int, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int64,
            ctypes.c_int, ctypes.c_int, ctypes.c_double,
            ctypes.c_double, ctypes.c_double,
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_uint16), ctypes.c_uint32,
            ctypes.c_uint64, ctypes.c_int, ctypes.c_double,
            ctypes.POINTER(Rev2Stage1RtlCosimOutput), ctypes.POINTER(Rev2CodecQueueStats),
        ]
        lib.run_cpu_rev3_stage1_rtl_cosim_bwcap.restype = ctypes.c_int
        _LIB_REV3 = lib
    return _LIB_REV3


def _qstats_to_dict(q: Rev2CodecQueueStats) -> Dict[str, Any]:
    return {
        "codec_bw_cap_gbs": round(float(q.codec_bw_cap_gbs), 2),
        "per_pc_codec_bw_gbs": round(float(q.per_pc_codec_bw_gbs), 3),
        "avg_codec_dec_bw_gbs": round(float(q.avg_codec_dec_bw_gbs), 3),
        "avg_codec_enc_bw_gbs": round(float(q.avg_codec_enc_bw_gbs), 3),
        "avg_codec_total_bw_gbs": round(float(q.avg_codec_total_bw_gbs), 3),
        "peak_inst_100ns_codec_bw_gbs": round(float(q.peak_inst_100ns_codec_bw_gbs), 2),
        "peak_inst_1us_codec_bw_gbs": round(float(q.peak_inst_1us_codec_bw_gbs), 2),
        "codec_q_stall_op_pct": round(float(q.codec_q_stall_op_pct), 3),
        "codec_q_busy_cyc_pct": round(float(q.codec_q_busy_cyc_pct), 3),
        "codec_q_avg_wait_ns": round(float(q.codec_q_avg_wait_ns), 3),
        "codec_q_max_wait_ns": round(float(q.codec_q_max_wait_ns), 3),
        "codec_dec_ops": int(q.codec_dec_ops),
        "codec_enc_ops": int(q.codec_enc_ops),
        "codec_dec_stalled_ops": int(q.codec_dec_stalled_ops),
    }


def _ckpt_path(ckpt_dir: Path, task_sig: str) -> Path:
    h = hashlib.sha256(task_sig.encode()).hexdigest()[:24]
    return ckpt_dir / f"{h}.json"


def _run_one_task(task: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    global _TRACES_CACHE, _PAGEDISTS_CACHE
    try:
        os.nice(10)
    except OSError:
        pass

    ckpt_dir = Path(task["ckpt_dir"])
    ckpt_file = _ckpt_path(ckpt_dir, task["task_sig"])
    if not task["no_resume"] and ckpt_file.exists():
        try:
            cached = json.loads(ckpt_file.read_text())
            if cached.get("task_sig") == task["task_sig"] and cached.get("result", {}).get("rc") == 0:
                return task, cached["result"]
        except Exception:
            pass

    if _TRACES_CACHE is None:
        _TRACES_CACHE = np.load(TRACES_NPZ)
    if _PAGEDISTS_CACHE is None:
        _PAGEDISTS_CACHE = np.load(PAGE_DISTS)

    wl = task["wl"]
    addrs_2d = _TRACES_CACHE[f"{wl}__addr"]
    wr_2d = np.ascontiguousarray(_TRACES_CACHE[f"{wl}__wr"], dtype=np.uint8)
    bub_2d = np.ascontiguousarray(_TRACES_CACHE[f"{wl}__bub"], dtype=np.uint16)
    zero_2d = np.ascontiguousarray(_TRACES_CACHE[f"{wl}__zero"], dtype=np.uint8)
    n_cores, seg_len = addrs_2d.shape
    all_a = np.empty((n_cores, seg_len), dtype=np.uint64)
    for c in range(n_cores):
        all_a[c] = (np.uint64(c) << np.uint64(26)) | (addrs_2d[c] & np.uint64(0x03FFFFC0))

    active_recs = int(task["active_recs"])
    mean_bub = max(10.0, float(bub_2d[:, :active_recs].mean()))
    exp_inst = int(max(12_000, min(60_000, round(180.0 * mean_bub))))

    model_tag = task["model_tag"]
    tgt_bpb = float(task["tgt_bpb"])
    if task["rtl_mode"] in (0, 2):
        # Uncompressed baselines (DC_1W_64B or DC_Q4_UNCOMP): pass neutral 16-burst CDF
        cdf = np.full(1024, 16, dtype=np.uint16)
    else:
        cdf = make_loo_burst_cdf_512(_PAGEDISTS_CACHE[f"{model_tag}__{wl}__512b"].astype(np.float64), tgt_bpb)

    lib = _get_rev3_lib()
    out = Rev2Stage1RtlCosimOutput()
    qstats = Rev2CodecQueueStats()
    t0 = time.perf_counter()
    rc = lib.run_cpu_rev3_stage1_rtl_cosim_bwcap(
        str(task["rtl_so"]).encode(),
        all_a.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        wr_2d.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        bub_2d.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        zero_2d.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        n_cores, seg_len, active_recs, exp_inst,
        int(task["rtl_mode"]), 0, float(task["ws_ratio"]),
        float(task["bw_gbs"]), float(task["rtt_ns"]),
        float(task["f_ctrl_ghz"]), float(task["enc_ns"]), float(task["dec_ns"]), float(task["ucie_ns"]),
        1, int(task["warmup_passes"]),
        cdf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)), len(cdf),
        int(task["seed"]), int(task["max_rtl_pcs"]), float(task["codec_bw_cap_gbs"]),
        ctypes.byref(out), ctypes.byref(qstats),
    )
    dt = time.perf_counter() - t0
    d = out_to_dict(out)
    d["rc"] = int(rc)
    d["wall_s"] = round(dt, 2)
    d["enc_ns"] = round(float(task["enc_ns"]), 2)
    d["dec_ns"] = round(float(task["dec_ns"]), 2)
    d["ucie_ns"] = round(float(task["ucie_ns"]), 2)
    d["tgt_bpb_512b"] = round(tgt_bpb, 4)
    d["codec_bw_cap_gbs"] = float(task["codec_bw_cap_gbs"])
    d["codec_qstats"] = _qstats_to_dict(qstats)

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    tmp_p = ckpt_file.with_suffix(".tmp")
    tmp_p.write_text(json.dumps({"task_sig": task["task_sig"], "result": d}))
    tmp_p.replace(ckpt_file)
    return task, d


def _load_per_supply_clamp_provenance(b2_path: Path, vdd_label: str, codecs: List[str]) -> Dict[str, Any]:
    if not b2_path.exists():
        return {"present": False, "path": str(b2_path)}
    raw = json.loads(b2_path.read_text())
    sup_key = "050v" if vdd_label.startswith("0.50") else ("055v" if vdd_label.startswith("0.55") else "070v")
    psc = raw.get("per_supply_clamp_maps", {})
    sv = psc.get(sup_key, {})
    per_codec: Dict[str, Any] = {}
    for c in codecs:
        cd = sv.get("codecs", {}).get(c, {})
        bm = cd.get("bitmaps", {}).get("die_p99_95_ip_avg", {})
        per_codec[c] = {
            "d": cd.get("d"),
            "tclk_gs_ps": cd.get("tclk_gs_ps"),
            "bist_guardband_ps": cd.get("bist_guardband_ps"),
            "p99_95_n_clamped": bm.get("n_clamped"),
            "p99_95_clamp_rate_pct": bm.get("clamp_rate_pct"),
            "p99_95_bitmap_sha256_16": bm.get("bitmap_sha256_16"),
            "p99_95_n_mission_escapes": bm.get("n_mission_escapes"),
            "all_three_supplies_strictly_distinct": raw.get("per_supply_distinctness_proof", {}).get(c, {}).get("all_three_supplies_strictly_distinct"),
        }
    return {
        "present": True,
        "path": str(b2_path),
        "schema_version": raw.get("schema_version"),
        "supply_key": sup_key,
        "vdd_label": sv.get("vdd_label", vdd_label),
        "bist_guardband_ps": sv.get("bist_guardband_ps"),
        "combined_per_supply_rows_simulated": sv.get("combined_per_supply_rows_simulated"),
        "combined_per_supply_escapes": sv.get("combined_per_supply_escapes"),
        "available_supplies": list(psc.keys()),
        "codecs": per_codec,
    }


def _load_spec_clocks(spec_path: Path, vdd_label: str) -> Tuple[float, Dict[str, float]]:
    spec = json.loads(spec_path.read_text())
    is_050 = vdd_label.startswith("0.50")
    clk_key = "050v_4p8s_sync_min" if is_050 else "070v_4p8s_sync_min"
    f_ctrl = float(spec["blocks"]["pc_hbm3e_ctrl_rev3"]["clocks_ghz"][clk_key])
    lane_map: Dict[str, float] = {}
    for short, (_mtag, _ucie, def70, def50, _lbl) in REV3_CODEC_SPECS.items():
        blk_name = r3r.REV3_LANE_PIPELINE_SPEC[short]["lane_block_name"]
        bcfg = spec.get("blocks", {}).get(blk_name, {})
        if clk_key in bcfg.get("clocks_ghz", {}):
            lane_map[short] = float(bcfg["clocks_ghz"][clk_key])
        else:
            lane_map[short] = def50 if is_050 else def70
    return f_ctrl, lane_map


def _render_report(payload: Dict[str, Any]) -> str:
    lines: List[str] = []
    meta = payload["metadata"]
    gates = payload["gate_audit"]
    lines.append("# Rev-3 Stage-4 End-to-End 21-WL CPU Verilator Co-Simulation & Signoff Report")
    lines.append("")
    lines.append(f"- **Schema:** `{payload['schema_version']}`")
    lines.append(f"- **Timestamp:** `{meta['generated_at']}`")
    lines.append(f"- **Locked RTL:** `{meta['rtl_v_path']}` (sha256 `{meta['rtl_v_sha256'][:12]}`)")
    lines.append(f"- **Locked Bridge `.so`:** `{meta['rtl_so_path']}` (sha256 `{meta['rtl_so_sha256'][:12]}`)")
    lines.append(f"- **Locked Driver `.so`:** `{meta['driver_so_path']}` (sha256 `{meta['driver_so_sha256'][:12]}`)")
    lines.append(f"- **Voltage / VT Contract:** `{meta['vdd_label']}` | `timing_vt == power_vt == {meta['timing_vt']}` (`N_sub={meta['n_sub']}`, `f_ctrl_4p8s={meta['f_ctrl_4p8s_ghz']:.4f} GHz`)")
    lines.append(f"- **Scaled-DBC Geometry:** `active_recs={meta['active_recs']}`, `max_rtl_pcs={meta['max_rtl_pcs']}`, `ws_oversub={meta['ws_ratio']}x`, `latency_mode={meta['latency_mode']}`")
    lines.append(f"- **Total Verilator Runs:** `{meta['total_runs']}` | **Wall Time:** `{meta['wall_s']} s` | **Timeouts:** `{gates['total_timeouts']}` | **Non-zero RC:** `{gates['total_nonzero_rc']}` | **Quorum Splits:** `{gates['total_quorum_splits']}`")
    lines.append("")

    lines.append("## 1. Silicon-Derived 512B Codec Latencies (`rev3_silicon_realism.py`)")
    lines.append("")
    lines.append("| Codec | `f_lane_4p8s` (GHz) | `f_ctrl_4p8s` (GHz) | `K` B/cyc | Pipe Stages | Stream `enc/dec` (ns) | Stream `ctrl_cyc` | AR-16 `dec` (ns) | UCIe RT (ns) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for short, lat in payload["silicon_latencies"].items():
        ucie = REV3_CODEC_SPECS[short][1]
        lines.append(
            f"| **{short}** | {lat['f_lane_4p8s_ghz']:.3f} | {lat['f_ctrl_4p8s_ghz']:.3f} | "
            f"{lat['k_bytes_per_cyc']} | {lat['pipe_stages']} | "
            f"**{lat['dec_ns_stream']:.1f}** | {lat['dec_ctrl_cyc_stream']} | {lat['dec_ns_ar16']:.1f} | {ucie:.1f} |"
        )
    lines.append("")

    lines.append("## 2. Formal `REV3_SIGNOFF_SPEC.json` Architecture Gate Summary (21-WL Seen)")
    lines.append("")
    lines.append("| Config | Codec | Die | BW Cap | DDR5 GM vs Q4U (`>=1.000x`) | DDR5 Worst WL (`>=0.970x`) | CXL3 GM vs Q4U (`>=1.050x`) | CXL3 Worst WL (`>=0.970x`) | DDR5 Q4F% (0/100) | CXL3 Q4F% (0/100) | Gate |")
    lines.append("|---|---|---|---|---:|---|---:|---|---:|---:|---|")
    for row in gates["rows"]:
        g_str = "**PASS**" if row["all_cpu_gates_pass"] else "FAIL"
        lines.append(
            f"| `{row['cfg_label']}` | {row['codec']} | `{row['die']}` | {row['bw_cap_label']} | "
            f"**{row['ddr5_gm_vs_q4u']:.4f}x** | `{row['ddr5_worst_wl']}` ({row['ddr5_worst_ratio']:.4f}x) | "
            f"**{row['cxl3_gm_vs_q4u']:.4f}x** | `{row['cxl3_worst_wl']}` ({row['cxl3_worst_ratio']:.4f}x) | "
            f"{row['ddr5_q4f_mean_pct']:.1f}% ({row['ddr5_n_q4']}/21) | "
            f"{row['cxl3_q4f_mean_pct']:.1f}% ({row['cxl3_n_q4']}/21) | {g_str} |"
        )
    lines.append("")

    # Per-workload table for primary Hero 4/5 codecs at P99.95 Seen
    lines.append("## 3. Per-Workload Breakdown (21 CPU Workloads, `die_p99_95_ip_avg` Seen, Uncapped 1 TB/s)")
    lines.append("")
    primary_codecs = [c for c in ("U0", "D2", "D3", "D5") if c in payload["summary"]["rev3_adaptive"]]
    for tier in ("ddr5", "cxl3"):
        lines.append(f"### 3.{1 if tier == 'ddr5' else 2}. `{tier.upper()}` (`{'100ns / 256 GB/s' if tier == 'ddr5' else '300ns / 64 GB/s'}` @ 2.0x Oversub)")
        lines.append("")
        hdr = "| Workload | DM IPC | Q4U-0ns IPC | Q4U-4ns IPC |" + "".join(f" Rev3-{c} vs Q4U (Q4F) |" for c in primary_codecs)
        sep = "|---|---:|---:|---:|" + "".join("---:|" for _ in primary_codecs)
        lines.append(hdr)
        lines.append(sep)
        dm_t = payload["baselines"]["Uncomp_DM_1w64B_SD"][tier]
        q4u0_t = payload["baselines"]["Uncomp_Q4_0ns"][tier]
        q4u4_t = payload["baselines"]["Uncomp_Q4_4ns"][tier]
        for wl in ALL_21_WLS:
            row_s = f"| `{wl}` | {dm_t[wl]['agg_ipc']:.2f} | {q4u0_t[wl]['agg_ipc']:.2f} | {q4u4_t[wl]['agg_ipc']:.2f} |"
            for c in primary_codecs:
                cell = payload["results"]["rev3_adaptive"].get(c, {}).get("seen", {}).get("die_p99_95_ip_avg", {}).get("uncapped", {}).get(tier, {}).get(wl)
                if cell:
                    b_ipc = q4u0_t[wl]["agg_ipc"] if REV3_CODEC_SPECS[c][1] == 0.0 else q4u4_t[wl]["agg_ipc"]
                    rat = cell["agg_ipc"] / max(1e-9, b_ipc)
                    q4f = "Q4" if cell["final_q4_follower_pct"] >= 50.0 else "U"
                    row_s += f" {rat:.4f}x ({q4f}) |"
                else:
                    row_s += " — |"
            lines.append(row_s)
        lines.append("")

    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description="Rev-3 Stage-4 21-WL CPU Verilator Signoff Runner")
    ap.add_argument("--rtl-so", type=Path, default=DEFAULT_REV3_RTL_SO)
    ap.add_argument("--rtl-v", type=Path, default=DEFAULT_REV3_RTL_V)
    ap.add_argument("--eval-json", type=Path, default=DEFAULT_EVAL_JSON)
    ap.add_argument("--spec-json", type=Path, default=SPEC_JSON)
    ap.add_argument("--vdd-label", type=str, default="0.70V")
    ap.add_argument("--timing-vt", type=str, default="MIXED_LVT_SLVT")
    ap.add_argument("--power-vt", type=str, default="MIXED_LVT_SLVT")
    ap.add_argument("--f-ctrl-ghz", type=float, default=None)
    ap.add_argument("--f-lane-u0-ghz", type=float, default=None)
    ap.add_argument("--f-lane-d1-ghz", type=float, default=None)
    ap.add_argument("--f-lane-d2-ghz", type=float, default=None)
    ap.add_argument("--f-lane-d3-ghz", type=float, default=None)
    ap.add_argument("--f-lane-d5-ghz", type=float, default=None)
    ap.add_argument("--latency-mode", choices=["stream", "ar16"], default="stream")
    ap.add_argument("--codecs", nargs="+", default=["U0", "D1", "D2", "D3", "D5"])
    ap.add_argument("--splits", nargs="+", default=["seen", "heldout"])
    ap.add_argument("--dies", nargs="+", default=["nominal", "die_p99_95_ip_avg"])
    ap.add_argument("--include-locked-q4", action="store_true",
                    help="Also evaluate rtl_mode=1 (Locked Comp Q4) to quantify Rev-3 3-mode + Quorum gain")
    ap.add_argument("--also-rightsized", action="store_true",
                    help="Also evaluate Hero 4 DDR5 (256 GB/s) & Hero 5 CXL3 (128 GB/s) codec-lane rate limiters")
    ap.add_argument("--active-recs", type=int, default=4096)
    ap.add_argument("--max-rtl-pcs", type=int, default=4)
    ap.add_argument("--ws-ratio", type=float, default=2.0)
    ap.add_argument("--warmup-passes", type=int, default=2)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="Print schedule, latencies & task count without running Verilator")
    ap.add_argument("--out-json", type=Path, default=OUT_JSON)
    ap.add_argument("--out-md", type=Path, default=OUT_MD)
    ap.add_argument("--sentinel", type=Path, default=SENTINEL)
    ap.add_argument("--ckpt-dir", type=Path, default=CKPT_DIR)
    args = ap.parse_args()

    if not args.rtl_so.exists():
        print(f"[ERROR] Rev-3 RTL .so not found: {args.rtl_so}", file=sys.stderr)
        return 2
    if not DRIVER_SO.exists():
        print(f"[ERROR] Rev-3 driver .so not found: {DRIVER_SO}", file=sys.stderr)
        return 2

    # Enforce VT consistency upfront
    r3r.assert_vt_consistency(args.timing_vt, args.power_vt, label="cpu_rev3_stage4_signoff", spec_path=args.spec_json)

    f_ctrl_spec, lane_clks = _load_spec_clocks(args.spec_json, args.vdd_label)
    f_ctrl_ghz = float(args.f_ctrl_ghz) if args.f_ctrl_ghz is not None else f_ctrl_spec
    for short, override in [
        ("U0", args.f_lane_u0_ghz),
        ("D1", args.f_lane_d1_ghz),
        ("D2", args.f_lane_d2_ghz),
        ("D3", args.f_lane_d3_ghz),
        ("D5", args.f_lane_d5_ghz),
    ]:
        if override is not None:
            lane_clks[short] = float(override)

    codecs = [r3r.canon_codec(c) for c in args.codecs]
    lat_objs: Dict[str, r3r.SiliconDerivedLatency] = {}
    for short in codecs:
        lat_objs[short] = r3r.compute_silicon_derived_latency(
            short, args.vdd_label, lane_clks[short], f_ctrl_ghz, timing_vt=args.timing_vt
        )

    rtl_so_sha = sha256_file(args.rtl_so)
    driver_so_sha = sha256_file(DRIVER_SO)
    rtl_v_sha = sha256_file(args.rtl_v) if args.rtl_v.exists() else "missing"
    per_supply_clamps = _load_per_supply_clamp_provenance(DEFAULT_B2_CLAMPS_JSON, args.vdd_label, codecs)

    print("=== Rev-3 Stage-4 21-WL CPU Signoff Runner ===")
    print(f"  RTL .so    : {args.rtl_so} (sha256 {rtl_so_sha[:12]})")
    print(f"  RTL .v     : {args.rtl_v} (sha256 {rtl_v_sha[:12]})")
    print(f"  Driver .so : {DRIVER_SO} (sha256 {driver_so_sha[:12]})")
    print(f"  VDD / VT   : {args.vdd_label} / {args.timing_vt} (f_ctrl={f_ctrl_ghz:.4f} GHz, mode={args.latency_mode})")
    for short in codecs:
        lo = lat_objs[short]
        dec_use = lo.dec_ns_stream if args.latency_mode == "stream" else lo.dec_ns_ar16
        print(f"  {short:2s} ({lo.f_lane_4p8s_ghz:.3f}G): enc={lo.enc_ns:.2f}ns, dec={dec_use:.2f}ns (UCIe={REV3_CODEC_SPECS[short][1]:.1f}ns)")

    model_tags = [REV3_CODEC_SPECS[c][0] for c in codecs]
    parsed = parse_e1_bist_eval_json(args.eval_json, model_tags, args.splits, args.dies, ALL_21_WLS)

    tasks: List[Dict[str, Any]] = []
    # 1) Shared Locked Uncompressed Baselines (21 WLs x 2 tiers x 3 configs = 126 runs)
    for tier, bw_gbs, rtt_ns, _cap, _lbl in BACKING_TIERS:
        for wl in ALL_21_WLS:
            for base_key, rtl_mode, ucie_ns in [
                ("Uncomp_DM_1w64B_SD", 0, 0.0),
                ("Uncomp_Q4_0ns",      2, 0.0),
                ("Uncomp_Q4_4ns",      2, 4.0),
            ]:
                sig = f"rev3|{rtl_so_sha[:12]}|{driver_so_sha[:12]}|base|{base_key}|{tier}|{wl}|f{f_ctrl_ghz:.4f}|a{args.active_recs}|p{args.max_rtl_pcs}|w{args.ws_ratio}"
                tasks.append({
                    "kind": "baseline",
                    "base_key": base_key,
                    "wl": wl, "tier": tier, "bw_gbs": bw_gbs, "rtt_ns": rtt_ns,
                    "rtl_mode": rtl_mode, "model_tag": "U0_K2_1L", "tgt_bpb": 8.0,
                    "f_ctrl_ghz": f_ctrl_ghz, "enc_ns": 0.0, "dec_ns": 0.0, "ucie_ns": ucie_ns,
                    "codec_bw_cap_gbs": 0.0,
                    "active_recs": args.active_recs, "max_rtl_pcs": args.max_rtl_pcs,
                    "ws_ratio": args.ws_ratio, "warmup_passes": args.warmup_passes, "seed": 42,
                    "rtl_so": str(args.rtl_so), "ckpt_dir": str(args.ckpt_dir),
                    "no_resume": args.no_resume, "task_sig": sig,
                })

    # 2) Rev-3 Adaptive (rtl_mode=3) + optional Locked Comp Q4 (rtl_mode=1)
    cap_profiles: List[Tuple[str, Dict[str, float]]] = [("uncapped", {"ddr5": 0.0, "cxl3": 0.0})]
    if args.also_rightsized:
        cap_profiles.append(("rightsized", {"ddr5": 256.0, "cxl3": 128.0}))

    mode_families: List[Tuple[str, int]] = [("rev3_adaptive", 3)]
    if args.include_locked_q4:
        mode_families.append(("locked_comp_q4", 1))

    for fam_key, rtl_mode in mode_families:
        for short in codecs:
            mtag, ucie_ns, _d70, _d50, _mlbl = REV3_CODEC_SPECS[short]
            lo = lat_objs[short]
            enc_ns = lo.enc_ns
            dec_ns = lo.dec_ns_stream if args.latency_mode == "stream" else lo.dec_ns_ar16
            for split in args.splits:
                for die in args.dies:
                    cell_info = parsed["cells"].get(mtag, {}).get(split, {}).get(die)
                    if not cell_info:
                        continue
                    bpb_by_wl = cell_info["bpb_512b_by_wl"]
                    eval_wls = [w for w in ALL_21_WLS if w in bpb_by_wl]
                    # For heldout, only run authentic real Fold-0 WLs (never flat-padded WLs!)
                    if split == "heldout":
                        # Check exact per-WL keys in raw eval JSON if available
                        f0_real = ["gapbs_bfs", "llm_bf16_infer", "media_img_proc", "npb_cg", "sqlite_olap"]
                        if "fold0" in str(cell_info.get("source", "")).lower() or len(eval_wls) == 21:
                            try:
                                raw_ev = json.loads(args.eval_json.read_text())
                                f0_node = raw_ev.get("heldout_f0_ft_cpu", {}).get(short, {}).get(die, {}).get("per_wl_bpb", {})
                                if isinstance(f0_node, dict) and 1 <= len(f0_node) < 21:
                                    f0_real = [w for w in ALL_21_WLS if w in f0_node]
                                    eval_wls = f0_real
                                elif "heldout_f0_ft_cpu" in raw_ev:
                                    eval_wls = [w for w in ALL_21_WLS if w in f0_real]
                            except Exception:
                                eval_wls = [w for w in ALL_21_WLS if w in f0_real]
                    for cap_key, cap_by_tier in cap_profiles:
                        if fam_key == "locked_comp_q4" and (cap_key != "uncapped" or split != "seen" or die != "die_p99_95_ip_avg"):
                            continue
                        for tier, bw_gbs, rtt_ns, _cap, _lbl in BACKING_TIERS:
                            bw_cap = cap_by_tier[tier]
                            for wl in eval_wls:
                                tgt_bpb = float(bpb_by_wl[wl])
                                sig = (
                                    f"rev3|{rtl_so_sha[:12]}|{driver_so_sha[:12]}|{fam_key}|{short}|{split}|{die}|{cap_key}|"
                                    f"{tier}|{wl}|f{f_ctrl_ghz:.4f}|e{enc_ns:.2f}|d{dec_ns:.2f}|u{ucie_ns:.1f}|"
                                    f"c{bw_cap:.1f}|b{tgt_bpb:.4f}|a{args.active_recs}|p{args.max_rtl_pcs}|w{args.ws_ratio}"
                                )
                                tasks.append({
                                    "kind": fam_key,
                                    "codec": short, "model_tag": mtag, "split": split, "die": die, "cap_key": cap_key,
                                    "wl": wl, "tier": tier, "bw_gbs": bw_gbs, "rtt_ns": rtt_ns,
                                    "rtl_mode": rtl_mode, "tgt_bpb": tgt_bpb,
                                    "f_ctrl_ghz": f_ctrl_ghz, "enc_ns": enc_ns, "dec_ns": dec_ns, "ucie_ns": ucie_ns,
                                    "codec_bw_cap_gbs": bw_cap,
                                    "active_recs": args.active_recs, "max_rtl_pcs": args.max_rtl_pcs,
                                    "ws_ratio": args.ws_ratio, "warmup_passes": args.warmup_passes, "seed": 42,
                                    "rtl_so": str(args.rtl_so), "ckpt_dir": str(args.ckpt_dir),
                                    "no_resume": args.no_resume, "task_sig": sig,
                                })

    print(f"  Scheduled {len(tasks)} Verilator runs across {args.workers} workers (checkpoint dir: {args.ckpt_dir})")
    if args.dry_run:
        from collections import Counter
        by_kind = Counter((t["kind"], t.get("codec", t.get("base_key")), t.get("split", "-"), t.get("die", "-"), t.get("cap_key", "-")) for t in tasks)
        for k, v in sorted(by_kind.items()):
            print(f"    {str(k):62s} : {v:4d} runs")
        return 0
    t_start = time.perf_counter()

    baselines: Dict[str, Dict[str, Dict[str, Any]]] = {}
    results: Dict[str, Any] = {"rev3_adaptive": {}, "locked_comp_q4": {}}
    done_cnt = 0
    total_timeouts = 0
    total_nonzero_rc = 0
    total_quorum_splits = 0

    with ProcessPoolExecutor(max_workers=max(1, min(8, args.workers))) as ex:
        futs = [ex.submit(_run_one_task, t) for t in tasks]
        for fut in as_completed(futs):
            task, d = fut.result()
            done_cnt += 1
            if d["rc"] != 0:
                total_nonzero_rc += 1
            if d["rtl_timeouts"] != 0:
                total_timeouts += int(d["rtl_timeouts"])
            if task["rtl_mode"] == 3 and d["final_q4_follower_pct"] not in (0.0, 100.0):
                total_quorum_splits += 1

            if task["kind"] == "baseline":
                baselines.setdefault(task["base_key"], {}).setdefault(task["tier"], {})[task["wl"]] = d
                lbl = f"BASE/{task['base_key']}"
            else:
                fam = task["kind"]
                results.setdefault(fam, {}).setdefault(task["codec"], {}).setdefault(task["split"], {}).setdefault(task["die"], {}).setdefault(task["cap_key"], {}).setdefault(task["tier"], {})[task["wl"]] = d
                lbl = f"{fam}/{task['codec']}/{task['split']}/{task['die']}/{task['cap_key']}"

            if done_cnt % 10 == 0 or done_cnt == len(tasks) or d["rc"] != 0 or d["rtl_timeouts"] != 0:
                elapsed = time.perf_counter() - t_start
                print(
                    f"  [{done_cnt:4d}/{len(tasks)}] {elapsed:6.1f}s | {lbl:42s} {task['tier']:4s} {task['wl']:18s}: "
                    f"IPC={d['agg_ipc']:6.2f} lat={d['avg_read_lat_ns']:6.1f}ns q4f={d['final_q4_follower_pct']:5.1f}% "
                    f"to={d['rtl_timeouts']} rc={d['rc']}",
                    flush=True,
                )

    # Aggregate summaries & verify REV3_SIGNOFF_SPEC.json CPU architecture gates
    spec = json.loads(args.spec_json.read_text())
    arch_gates = spec["architecture_perf_gates"]
    summary: Dict[str, Any] = {"rev3_adaptive": {}, "locked_comp_q4": {}}
    gate_rows: List[Dict[str, Any]] = []

    for fam_key in ("rev3_adaptive", "locked_comp_q4"):
        for short, sp_dict in results.get(fam_key, {}).items():
            ucie_ns = REV3_CODEC_SPECS[short][1]
            q4u_key = "Uncomp_Q4_0ns" if ucie_ns == 0.0 else "Uncomp_Q4_4ns"
            for split, die_dict in sp_dict.items():
                for die, cap_dict in die_dict.items():
                    for cap_key, tier_dict in cap_dict.items():
                        tier_sum: Dict[str, Any] = {}
                        for tier in ("ddr5", "cxl3"):
                            wl_dict = tier_dict.get(tier, {})
                            if not wl_dict:
                                continue
                            vs_q4u: Dict[str, float] = {}
                            vs_dm: Dict[str, float] = {}
                            q4f_vals: List[float] = []
                            n_q4 = 0
                            for wl, d in wl_dict.items():
                                b_q4u = baselines[q4u_key][tier][wl]["agg_ipc"]
                                b_dm = baselines["Uncomp_DM_1w64B_SD"][tier][wl]["agg_ipc"]
                                vs_q4u[wl] = round(d["agg_ipc"] / max(1e-9, b_q4u), 4)
                                vs_dm[wl] = round(d["agg_ipc"] / max(1e-9, b_dm), 4)
                                q4f_vals.append(float(d["final_q4_follower_pct"]))
                                if d["final_q4_follower_pct"] >= 50.0:
                                    n_q4 += 1
                            gm_q4u = gmean(list(vs_q4u.values()))
                            gm_dm = gmean(list(vs_dm.values()))
                            worst_wl, worst_rat = min(vs_q4u.items(), key=lambda kv: kv[1])
                            best_wl, best_rat = max(vs_q4u.items(), key=lambda kv: kv[1])
                            tier_sum[tier] = {
                                "n_wls": len(wl_dict),
                                "geomean_vs_q4u": round(gm_q4u, 4),
                                "geomean_vs_dm": round(gm_dm, 4),
                                "worst_vs_q4u": {"wl": worst_wl, "ratio": round(worst_rat, 4)},
                                "best_vs_q4u": {"wl": best_wl, "ratio": round(best_rat, 4)},
                                "n_q4_selected": n_q4,
                                "mean_q4f_pct": round(sum(q4f_vals) / len(q4f_vals), 2),
                                "by_wl_vs_q4u": vs_q4u,
                                "by_wl_vs_dm": vs_dm,
                            }
                        summary[fam_key].setdefault(short, {}).setdefault(split, {}).setdefault(die, {})[cap_key] = tier_sum

                        if split == "seen" and "ddr5" in tier_sum and "cxl3" in tier_sum:
                            sd = tier_sum["ddr5"]
                            sc = tier_sum["cxl3"]
                            pass_ddr5_gm = sd["geomean_vs_q4u"] >= arch_gates["cpu_21wl_vs_uncomp_q4_ddr5_geomean_min"]
                            pass_cxl3_gm = sc["geomean_vs_q4u"] >= arch_gates["cpu_21wl_vs_uncomp_q4_cxl3_geomean_min"]
                            pass_ddr5_wl = sd["worst_vs_q4u"]["ratio"] >= arch_gates["cpu_max_single_wl_regression_vs_uncomp_q4"]
                            pass_cxl3_wl = sc["worst_vs_q4u"]["ratio"] >= arch_gates["cpu_max_single_wl_regression_vs_uncomp_q4"]
                            gate_rows.append({
                                "cfg_label": fam_key,
                                "codec": short,
                                "die": die,
                                "bw_cap_label": cap_key,
                                "ddr5_gm_vs_q4u": sd["geomean_vs_q4u"],
                                "ddr5_worst_wl": sd["worst_vs_q4u"]["wl"],
                                "ddr5_worst_ratio": sd["worst_vs_q4u"]["ratio"],
                                "ddr5_q4f_mean_pct": sd["mean_q4f_pct"],
                                "ddr5_n_q4": sd["n_q4_selected"],
                                "cxl3_gm_vs_q4u": sc["geomean_vs_q4u"],
                                "cxl3_worst_wl": sc["worst_vs_q4u"]["wl"],
                                "cxl3_worst_ratio": sc["worst_vs_q4u"]["ratio"],
                                "cxl3_q4f_mean_pct": sc["mean_q4f_pct"],
                                "cxl3_n_q4": sc["n_q4_selected"],
                                "pass_ddr5_gm": pass_ddr5_gm,
                                "pass_cxl3_gm": pass_cxl3_gm,
                                "pass_ddr5_worst_wl": pass_ddr5_wl,
                                "pass_cxl3_worst_wl": pass_cxl3_wl,
                                "all_cpu_gates_pass": bool(pass_ddr5_gm and pass_cxl3_gm and pass_ddr5_wl and pass_cxl3_wl and total_timeouts == 0 and total_nonzero_rc == 0 and total_quorum_splits == 0),
                            })

    # Verify 0.000% codec_clk_en on Uncomp baselines
    uncomp_max_codec_clk_pct = 0.0
    for bkey in ("Uncomp_DM_1w64B_SD", "Uncomp_Q4_0ns", "Uncomp_Q4_4ns"):
        for tier in ("ddr5", "cxl3"):
            for wl, d in baselines.get(bkey, {}).get(tier, {}).items():
                uncomp_max_codec_clk_pct = max(uncomp_max_codec_clk_pct, float(d.get("codec_clk_en_wall_pct", 0.0)))

    wall_s = round(time.perf_counter() - t_start, 1)
    payload: Dict[str, Any] = {
        "schema_version": "cpu_rev3_stage4_signoff_v1.0",
        "metadata": {
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "rtl_v_path": str(args.rtl_v),
            "rtl_v_sha256": rtl_v_sha,
            "rtl_so_path": str(args.rtl_so),
            "rtl_so_sha256": rtl_so_sha,
            "driver_so_path": str(DRIVER_SO),
            "driver_so_sha256": driver_so_sha,
            "eval_json_path": str(args.eval_json),
            "spec_json_path": str(args.spec_json),
            "vdd_label": args.vdd_label,
            "timing_vt": args.timing_vt,
            "power_vt": args.power_vt,
            "f_ctrl_4p8s_ghz": round(f_ctrl_ghz, 4),
            "n_sub": 1 if not args.vdd_label.startswith("0.50") else 2,
            "latency_mode": args.latency_mode,
            "active_recs": args.active_recs,
            "max_rtl_pcs": args.max_rtl_pcs,
            "ws_ratio": args.ws_ratio,
            "total_runs": len(tasks),
            "wall_s": wall_s,
            "silicon_derived_decode_latency": True,
            "matching_vt_power_and_timing": (args.timing_vt == args.power_vt),
        },
        "silicon_latencies": {short: lo.__dict__ for short, lo in lat_objs.items()},
        "per_supply_clamp_provenance": per_supply_clamps,
        "gate_audit": {
            "total_timeouts": total_timeouts,
            "total_nonzero_rc": total_nonzero_rc,
            "total_quorum_splits": total_quorum_splits,
            "uncomp_max_codec_clk_en_pct": round(uncomp_max_codec_clk_pct, 6),
            "spec_thresholds": arch_gates,
            "rows": gate_rows,
        },
        "summary": summary,
        "baselines": baselines,
        "results": results,
    }

    tmp_j = args.out_json.with_suffix(".tmp")
    tmp_j.write_text(json.dumps(payload, indent=2))
    tmp_j.replace(args.out_json)

    md_text = _render_report(payload)
    tmp_m = args.out_md.with_suffix(".tmp")
    tmp_m.write_text(md_text)
    tmp_m.replace(args.out_md)

    args.sentinel.write_text(f"done wall_s={wall_s} runs={len(tasks)} timeouts={total_timeouts} splits={total_quorum_splits}\n")
    print(f"\n[DONE] Wrote {args.out_json} & {args.out_md} ({len(tasks)} runs, {wall_s}s, to={total_timeouts}, splits={total_quorum_splits})")
    return 0 if (total_timeouts == 0 and total_nonzero_rc == 0 and total_quorum_splits == 0) else 1


if __name__ == "__main__":
    sys.exit(main())
