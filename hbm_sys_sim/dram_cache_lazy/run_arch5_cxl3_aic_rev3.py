#!/usr/bin/env python3
"""Hero Architecture 5 (arch5_offpkg_cxl3_aic) Rev-3 Verilator Signoff Runner.

Owner: %39 (arch-sim-lead) per REV3_SIGNOFF_SPEC.json.
Evaluates the Off-Package CXL 3.0 x16 AIC (128 GB/s full-duplex CXL 3.0, 300 ns RTT,
4 ns card fabric) across all 21 CPU workloads (seen + held-out) with:
  - Locked Stage-K5 pc_hbm3e_ctrl_rev3.v + libhbm_rev3_rtl_cosim.so (0 AVFS, 12/12 8T SRAMs)
  - Locked Stage-K5 libhbm_dramcache_rev3_verilator_cosim.so (exact 32B-burst Q8 roofline CSRs,
    disjoint MTC-safe RtlAddrMapper, 1/8 duty-cycled PC0 leader)
  - Codecs: D5 (D5_Dense_1L_d384) & D3 (D3_Dense_1L_d162)
  - Explicit 128 GB/s codec lane-pool BW cap (codec_bw_cap_gbs = 128.0)
  - Honest S6 silicon-derived 512B encode & decode latencies from rev3_silicon_realism.py
    at 0.55V (primary Hero 5 rail) and 0.50V (ultra-low-power Hero 5 rail), plus 0.70V reference
  - Per-supply S9 (+80 ps SPICE) clamp maps from results/b2_bist_sampled_chip_clamps.json
  - Exact matched Uncomp_DM_1w64B_SD & Uncomp_Q4_4ns baselines at 128 GB/s / 300 ns CXL 3.0 AIC

Writes ONLY versioned Rev-3 outputs (zero Rev-2 overwrites):
  - /home/matt/compression/results/arch5_cxl3_aic_rev3_signoff.json
  - /home/matt/compression/ARCH5_CXL3_AIC_REV3_SIGNOFF_REPORT.md
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Tuple

SIM_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SIM_DIR))
sys.path.insert(0, str(SIM_DIR.parent))

import rev3_silicon_realism as r3r
import run_cpu_rev3_stage4_signoff as r3s
from run_cpu_rev2_4561851b_unified_all21 import ALL_21_WLS, ROOT, sha256_file
from run_cpu_rev2_e1_m1024_bist_clamped import DEFAULT_EVAL_JSON, parse_e1_bist_eval_json
from run_cpu_rev2_scaled_dbc_all21_2x import gmean

OUT_JSON = ROOT / "results/arch5_cxl3_aic_rev3_signoff.json"
OUT_MD = ROOT / "ARCH5_CXL3_AIC_REV3_SIGNOFF_REPORT.md"
CKPT_DIR = Path(
    "/home/matt/.gemini/antigravity-cli/brain/1acf48d7-2f44-4f63-b10c-e44c75a0d9bb/scratch/arch5_rev3_ckpt"
)

# Arch 5 CXL 3.0 x16 AIC operating points:
#   rail_id -> (vdd_label, supply_key, f_ctrl_ghz, {codec: f_lane_4p8s_ghz})
ARCH5_RAILS: Dict[str, Tuple[str, str, float, Dict[str, float]]] = {
    "055v": ("0.55V", "055v", 0.700, {"D5": 0.520, "D3": 0.620}),
    "050v": ("0.50V", "050v", 0.500, {"D5": 0.342, "D3": 0.342}),
    "070v": ("0.70V", "070v", 1.000, {"D5": 1.000, "D3": 1.300}),
}

ARCH5_BW_GBS = 128.0
ARCH5_RTT_NS = 300.0
ARCH5_UCIE_NS = 4.0
ARCH5_CODEC_CAP_GBS = 128.0
HELD_OUT_WLS = ["gapbs_bfs", "llm_bf16_infer", "media_img_proc", "npb_cg", "sqlite_olap"]


def _load_bpb_lookup() -> Dict[Tuple[str, str, str], float]:
    models = ["D5_Dense_1L_d384", "D3_Dense_1L_d162"]
    parsed = parse_e1_bist_eval_json(
        DEFAULT_EVAL_JSON, models, ["seen", "heldout"], ["die_p99_95_ip_avg"], list(ALL_21_WLS)
    )
    out: Dict[Tuple[str, str, str], float] = {}
    for m in models:
        for sp in ("seen", "heldout"):
            d = parsed.get(m, {}).get("die_p99_95_ip_avg", {}).get(sp, {})
            for wl, v in d.items():
                out[(m, sp, wl)] = float(v)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Arch 5 Off-Package CXL 3.0 AIC Rev-3 Signoff Runner")
    ap.add_argument("--rails", nargs="+", default=["055v", "050v"], choices=list(ARCH5_RAILS.keys()))
    ap.add_argument("--codecs", nargs="+", default=["D5", "D3"], choices=["D5", "D3"])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--active-recs", type=int, default=4096)
    ap.add_argument("--max-rtl-pcs", type=int, default=4)
    ap.add_argument("--warmup-passes", type=int, default=1)
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--rtl-so", type=Path, default=r3s.DEFAULT_REV3_RTL_SO)
    ap.add_argument("--rtl-v", type=Path, default=r3s.DEFAULT_REV3_RTL_V)
    args = ap.parse_args()

    rtl_so = args.rtl_so.resolve()
    rtl_v = args.rtl_v.resolve()
    driver_so = r3s.DRIVER_SO.resolve()
    assert rtl_so.exists(), f"Missing Stage-K5 RTL bridge .so: {rtl_so}"
    assert driver_so.exists(), f"Missing Rev-3 driver .so: {driver_so}"

    rtl_sha = sha256_file(rtl_v)[:16] if rtl_v.exists() else "missing"
    so_sha = sha256_file(rtl_so)[:12]
    drv_sha = sha256_file(driver_so)[:12]
    bpb_map = _load_bpb_lookup()

    lat_table: Dict[str, Dict[str, Any]] = {}
    tasks: List[Dict[str, Any]] = []

    for rail in args.rails:
        vdd_lbl, sup_k, f_ctrl, lane_f_map = ARCH5_RAILS[rail]
        lat_table[rail] = {}
        # Baselines at exact 128 GB/s / 300 ns CXL 3.0 AIC rail
        for bname, rmode, ucie in [("Uncomp_DM_1w64B_SD", 0, 0.0), ("Uncomp_Q4_4ns", 2, ARCH5_UCIE_NS)]:
            for wl in ALL_21_WLS:
                sig = f"arch5_{rail}_{bname}_{wl}_r{so_sha}_d{drv_sha}"
                tasks.append({
                    "kind": "baseline", "rail": rail, "baseline": bname, "wl": wl,
                    "codec": "NONE", "split": "seen", "rtl_mode": rmode,
                    "model_tag": "D5_Dense_1L_d384", "tgt_bpb": 8.0,
                    "rtl_so": str(rtl_so), "active_recs": args.active_recs, "ws_ratio": 2.0,
                    "bw_gbs": ARCH5_BW_GBS, "rtt_ns": ARCH5_RTT_NS, "f_ctrl_ghz": f_ctrl,
                    "enc_ns": 0.0, "dec_ns": 0.0, "ucie_ns": ucie,
                    "warmup_passes": args.warmup_passes, "seed": 42, "max_rtl_pcs": args.max_rtl_pcs,
                    "codec_bw_cap_gbs": ARCH5_CODEC_CAP_GBS,
                    "ckpt_dir": str(CKPT_DIR), "task_sig": sig, "no_resume": args.no_resume,
                })
        # Codec runs (D5, D3) across seen (21 WLs) + heldout (5 WLs)
        for codec in args.codecs:
            mtag = r3s.REV3_CODEC_SPECS[codec][0]
            f_lane = lane_f_map[codec]
            sl = r3r.compute_silicon_derived_latency(codec, vdd_lbl, f_lane, f_ctrl, timing_vt="MIXED_LVT_SLVT")
            lat_table[rail][codec] = sl.__dict__
            for split, wl_list in [("seen", list(ALL_21_WLS)), ("heldout", HELD_OUT_WLS)]:
                for wl in wl_list:
                    tgt_bpb = bpb_map.get((mtag, split, wl), bpb_map.get((mtag, "seen", wl), 3.0))
                    sig = f"arch5_{rail}_{codec}_{split}_{wl}_r{so_sha}_d{drv_sha}"
                    tasks.append({
                        "kind": "adaptive", "rail": rail, "codec": codec, "split": split, "wl": wl,
                        "rtl_mode": 3, "model_tag": mtag, "tgt_bpb": tgt_bpb,
                        "rtl_so": str(rtl_so), "active_recs": args.active_recs, "ws_ratio": 2.0,
                        "bw_gbs": ARCH5_BW_GBS, "rtt_ns": ARCH5_RTT_NS, "f_ctrl_ghz": f_ctrl,
                        "enc_ns": sl.enc_ns, "dec_ns": sl.dec_ns_stream, "ucie_ns": ARCH5_UCIE_NS,
                        "warmup_passes": args.warmup_passes, "seed": 42, "max_rtl_pcs": args.max_rtl_pcs,
                        "codec_bw_cap_gbs": ARCH5_CODEC_CAP_GBS,
                        "ckpt_dir": str(CKPT_DIR), "task_sig": sig, "no_resume": args.no_resume,
                    })

    print(f"[ARCH5-REV3] Launching {len(tasks)} Verilator runs ({args.workers} workers, rtl={rtl_sha}, so={so_sha}, drv={drv_sha})")
    t0 = time.time()
    baselines: Dict[str, Dict[str, Dict[str, Any]]] = {}
    adaptive: Dict[str, Dict[str, Dict[str, Dict[str, Any]]]] = {}
    timeouts = 0
    non_zero_rc = 0
    done = 0

    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(r3s._run_one_task, t) for t in tasks]
        for f in as_completed(futs):
            task, d = f.result()
            done += 1
            if d.get("rtl_timeouts", 0) != 0:
                timeouts += int(d["rtl_timeouts"])
            if d.get("rc", 0) != 0:
                non_zero_rc += 1
            rail = task["rail"]
            if task["kind"] == "baseline":
                baselines.setdefault(rail, {}).setdefault(task["baseline"], {})[task["wl"]] = d
            else:
                adaptive.setdefault(rail, {}).setdefault(task["codec"], {}).setdefault(task["split"], {})[task["wl"]] = d
            if done % 16 == 0 or done == len(tasks):
                print(f"  [{done:3d}/{len(tasks)}] elapsed={time.time()-t0:.1f}s to={timeouts} rc_err={non_zero_rc}")

    # Summaries & Gate Audit
    summary: Dict[str, Any] = {}
    for rail in args.rails:
        summary[rail] = {}
        b_dm = baselines[rail]["Uncomp_DM_1w64B_SD"]
        b_q4 = baselines[rail]["Uncomp_Q4_4ns"]
        for codec in args.codecs:
            summary[rail][codec] = {}
            for split, wl_list in [("seen", list(ALL_21_WLS)), ("heldout", HELD_OUT_WLS)]:
                ad = adaptive[rail][codec][split]
                r_dm = [ad[w]["agg_ipc"] / b_dm[w]["agg_ipc"] for w in wl_list]
                r_q4 = [ad[w]["agg_ipc"] / b_q4[w]["agg_ipc"] for w in wl_list]
                worst_i = min(range(len(wl_list)), key=lambda i: r_q4[i])
                unanimous = all(ad[w]["final_q4_follower_pct"] in (0.0, 100.0) for w in wl_list)
                summary[rail][codec][split] = {
                    "n_wls": len(wl_list),
                    "geomean_vs_dm": round(gmean(r_dm), 4),
                    "geomean_vs_q4u": round(gmean(r_q4), 4),
                    "min_vs_q4u": round(r_q4[worst_i], 4),
                    "worst_wl_vs_q4u": wl_list[worst_i],
                    "max_vs_q4u": round(max(r_q4), 4),
                    "avg_codec_clk_pct": round(sum(ad[w]["codec_clk_en_wall_pct"] for w in wl_list) / len(wl_list), 2),
                    "unanimous_quorum": unanimous,
                    "modes_count": {
                        "DC_1W_64B": sum(1 for w in wl_list if ad[w]["target_mode_final"] == 0),
                        "DC_Q4_512B": sum(1 for w in wl_list if ad[w]["target_mode_final"] == 1),
                        "DC_Q4_UNCOMP": sum(1 for w in wl_list if ad[w]["target_mode_final"] == 2),
                    },
                }

    # Per-supply S9 clamp provenance
    clamp_prov = {
        rail: r3s._load_per_supply_clamp_provenance(
            r3s.DEFAULT_B2_CLAMPS_JSON, ARCH5_RAILS[rail][0], args.codecs
        )
        for rail in args.rails
    }

    payload = {
        "schema_version": "arch5_cxl3_aic_rev3_signoff_v1.0",
        "owner": "%39 (arch-sim-lead)",
        "architecture": "arch5_offpkg_cxl3_aic",
        "cxl3_backing_bw_gbs": ARCH5_BW_GBS,
        "cxl3_backing_rtt_ns": ARCH5_RTT_NS,
        "codec_bw_cap_gbs": ARCH5_CODEC_CAP_GBS,
        "timing_vt": "MIXED_LVT_SLVT",
        "power_vt": "MIXED_LVT_SLVT",
        "rtl_v_sha256_16": rtl_sha,
        "rtl_so_sha256_12": so_sha,
        "driver_so_sha256_12": drv_sha,
        "total_runs": len(tasks),
        "total_timeouts": timeouts,
        "non_zero_rc": non_zero_rc,
        "wall_s": round(time.time() - t0, 1),
        "silicon_latencies": lat_table,
        "per_supply_clamp_provenance": clamp_prov,
        "summary": summary,
        "baselines": baselines,
        "adaptive": adaptive,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2))

    # Concise Markdown report
    lines = [
        "# Hero Architecture 5 (`arch5_offpkg_cxl3_aic`) — Rev-3 Stage-K6 Verilator Signoff Report",
        "",
        f"- **Owner:** `%39` (`arch-sim-lead`)",
        f"- **Backing Tier:** Off-Package CXL 3.0 x16 AIC (`{ARCH5_BW_GBS:.0f} GB/s` full-duplex, `{ARCH5_RTT_NS:.0f} ns` RTT, `{ARCH5_UCIE_NS:.0f} ns` fabric, `{ARCH5_CODEC_CAP_GBS:.0f} GB/s` codec cap)",
        f"- **RTL / Bridge / Driver:** `pc_hbm3e_ctrl_rev3.v` (`{rtl_sha}`), `libhbm_rev3_rtl_cosim.so` (`{so_sha}`), `libhbm_dramcache_rev3_verilator_cosim.so` (`{drv_sha}`)",
        f"- **VT Lock:** `timing_vt == power_vt == MIXED_LVT_SLVT` (zero AVFS, 12/12 8T SRAMs)",
        f"- **Integrity:** `{len(tasks)}/{len(tasks)}` runs, `timeouts = {timeouts}`, `non_zero_rc = {non_zero_rc}`, wall `{payload['wall_s']}s`",
        "",
        "## Summary Matrix",
        "",
        "| Rail | Codec | Split | 512B Enc/Dec (ns) | vs `Uncomp_DM` | vs `Uncomp_Q4` | Worst WL vs `Q4U` | Avg `codec_clk` | Modes (1W/Comp/Uncomp) | Quorum |",
        "|------|-------|-------|-------------------|----------------|----------------|-------------------|-----------------|------------------------|--------|",
    ]
    for rail in args.rails:
        for codec in args.codecs:
            sl = lat_table[rail][codec]
            for split in ("seen", "heldout"):
                s = summary[rail][codec][split]
                mc = s["modes_count"]
                lines.append(
                    f"| `{rail}` | `{codec}` | `{split}` ({s['n_wls']}) | `{sl['enc_ns']:.1f} / {sl['dec_ns_stream']:.1f}` | "
                    f"**{s['geomean_vs_dm']:.3f}×** | **{s['geomean_vs_q4u']:.3f}×** | "
                    f"`{s['min_vs_q4u']:.3f}×` (`{s['worst_wl_vs_q4u']}`) | `{s['avg_codec_clk_pct']:.1f}%` | "
                    f"`{mc['DC_1W_64B']}/{mc['DC_Q4_512B']}/{mc['DC_Q4_UNCOMP']}` | "
                    f"{'PASS' if s['unanimous_quorum'] else 'SPLIT'} |"
                )
    OUT_MD.write_text("\n".join(lines) + "\n")
    print(f"[ARCH5-REV3] Wrote {OUT_JSON} & {OUT_MD}")
    return 0 if (timeouts == 0 and non_zero_rc == 0) else 1


if __name__ == "__main__":
    sys.exit(main())
