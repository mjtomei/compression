#!/usr/bin/env python3
"""CPU HBM Cache Oversubscription Crossover Sweep (4x & 8x Working Set, U0 vs D2).

Measures exact crossover where real silicon-derived U0 (195.3ns) and D2 (393.6ns)
compression pull ahead of Uncomp_Q4 on locked Stage-K6 pc_hbm3e_ctrl_rev3 (e5c14be69c9e)
when HBM-to-DRAM/CXL oversubscription reflects realistic 4x-8x server ratios
(e.g., 64 GB on-package HBM caching 256-512 GB DDR5/CXL3).
"""
from __future__ import annotations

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

import run_cpu_rev3_stage4_signoff as r3s
from run_cpu_rev2_4561851b_unified_all21 import ROOT, sha256_file
from run_cpu_rev2_scaled_dbc_all21_2x import gmean

OUT_JSON = ROOT / "results/cpu_rev3_oversub_crossover_4x_8x.json"
CKPT_DIR = Path(
    "/home/matt/.gemini/antigravity-cli/brain/1acf48d7-2f44-4f63-b10c-e44c75a0d9bb/scratch/cpu_oversub_sweep_ckpt"
)

WLS = [
    "audio_whisper_cpp",
    "gapbs_pr",
    "runtime_py_gc_heap",
    "gcc_compile",
    "llm_q4km_llamacpp",
    "json_kv_parse",
]

# (point_id, tier, bw_gbs, rtt_ns, ws_oversub)
POINTS = [
    ("cxl3_4x", "cxl3", 64.0, 300.0, 4.0),
    ("cxl3_8x", "cxl3", 64.0, 300.0, 8.0),
    ("ddr5_8x", "ddr5", 128.0, 100.0, 8.0),
]

# (cfg_name, codec, rtl_mode, ucie_ns)
CONFIGS = [
    ("Uncomp_Q4", "U0", 2, 4.0),
    ("Locked_U0", "U0", 1, 0.0),
    ("Rev3_U0",   "U0", 3, 0.0),
    ("Locked_D2", "D2", 1, 4.0),
    ("Rev3_D2",   "D2", 3, 4.0),
]


def main() -> int:
    c2 = json.loads((ROOT / "results/cpu_rev3_stage4_signoff.json").read_text())
    rtl_so = r3s.DEFAULT_REV3_RTL_SO.resolve()
    so_sha = sha256_file(rtl_so)[:12]
    drv_sha = sha256_file(r3s.DRIVER_SO.resolve())[:12]

    tasks: List[Dict[str, Any]] = []
    for pid, tier, bw, rtt, ws in POINTS:
        for wl in WLS:
            for cname, codec, rmode, ucie in CONFIGS:
                ref = c2["results"]["rev3_adaptive"][codec]["seen"]["die_p99_95_ip_avg"]["uncapped"][tier][wl]
                mtag = r3s.REV3_CODEC_SPECS[codec][0]
                sig = f"ov_{pid}_{cname}_{wl}_r{so_sha}_d{drv_sha}"
                tasks.append({
                    "point_id": pid, "tier": tier, "ws_ratio": ws, "wl": wl,
                    "cfg_name": cname, "codec": codec, "rtl_mode": rmode,
                    "model_tag": mtag,
                    "tgt_bpb": 8.0 if rmode == 2 else float(ref["tgt_bpb_512b"]),
                    "rtl_so": str(rtl_so), "active_recs": 4096,
                    "bw_gbs": bw, "rtt_ns": rtt, "f_ctrl_ghz": 1.0,
                    "enc_ns": 0.0 if rmode == 2 else float(ref["enc_ns"]),
                    "dec_ns": 0.0 if rmode == 2 else float(ref["dec_ns"]),
                    "ucie_ns": ucie,
                    "warmup_passes": 1, "seed": 42, "max_rtl_pcs": 4, "codec_bw_cap_gbs": 0.0,
                    "ckpt_dir": str(CKPT_DIR), "task_sig": sig, "no_resume": False,
                })

    print(f"[OVERSUB-SWEEP] Launching {len(tasks)} runs (3 workers, so={so_sha}, drv={drv_sha})")
    t0 = time.time()
    res: Dict[str, Dict[str, Dict[str, Any]]] = {}
    done = 0
    timeouts = 0
    with ProcessPoolExecutor(max_workers=3) as ex:
        futs = [ex.submit(r3s._run_one_task, t) for t in tasks]
        for f in as_completed(futs):
            t, d = f.result()
            done += 1
            timeouts += int(d.get("rtl_timeouts", 0))
            res.setdefault(t["point_id"], {}).setdefault(t["wl"], {})[t["cfg_name"]] = d
            if done % 15 == 0 or done == len(tasks):
                print(f"  [{done:2d}/{len(tasks)}] elapsed={time.time()-t0:.1f}s to={timeouts}")

    summary: Dict[str, Any] = {}
    for pid, tier, bw, rtt, ws in POINTS:
        print(f"\n=== {pid.upper()} ({tier.upper()} {bw:.0f} GB/s / {rtt:.0f} ns, ws_oversub={ws:.1f}x) ===")
        summary[pid] = {}
        for cname in ("Locked_U0", "Rev3_U0", "Locked_D2", "Rev3_D2"):
            rats = [res[pid][w][cname]["agg_ipc"] / res[pid][w]["Uncomp_Q4"]["agg_ipc"] for w in WLS]
            hits_c = [res[pid][w][cname]["dram_cache_hit_pct"] for w in WLS]
            hits_q = [res[pid][w]["Uncomp_Q4"]["dram_cache_hit_pct"] for w in WLS]
            n_comp = sum(1 for w in WLS if res[pid][w][cname]["target_mode_final"] == 1)
            summary[pid][cname] = {
                "geomean_vs_q4u": round(gmean(rats), 4),
                "min_vs_q4u": round(min(rats), 4),
                "max_vs_q4u": round(max(rats), 4),
                "avg_hit_pct": round(sum(hits_c) / len(hits_c), 2),
                "q4u_avg_hit_pct": round(sum(hits_q) / len(hits_q), 2),
                "n_wls_comp_mode": n_comp,
            }
        for w in WLS:
            q = res[pid][w]["Uncomp_Q4"]
            lu = res[pid][w]["Locked_U0"]; ru = res[pid][w]["Rev3_U0"]
            ld = res[pid][w]["Locked_D2"]; rd = res[pid][w]["Rev3_D2"]
            print(
                f"  {w:20s} | Q4U h={q['dram_cache_hit_pct']:4.1f}% | "
                f"LU0={lu['agg_ipc']/q['agg_ipc']:.3f}x(h={lu['dram_cache_hit_pct']:4.1f}%) "
                f"RU0={ru['agg_ipc']/q['agg_ipc']:.3f}x(t={ru['target_mode_final']}) | "
                f"LD2={ld['agg_ipc']/q['agg_ipc']:.3f}x(h={ld['dram_cache_hit_pct']:4.1f}%) "
                f"RD2={rd['agg_ipc']/q['agg_ipc']:.3f}x(t={rd['target_mode_final']})"
            )
        print("  GEOMEAN:", {k: v["geomean_vs_q4u"] for k, v in summary[pid].items()})

    OUT_JSON.write_text(json.dumps({
        "schema_version": "cpu_rev3_oversub_crossover_v1.0",
        "so_sha256_12": so_sha,
        "drv_sha256_12": drv_sha,
        "wls": WLS,
        "total_runs": len(tasks),
        "timeouts": timeouts,
        "wall_s": round(time.time() - t0, 1),
        "summary": summary,
        "results": res,
    }, indent=2))
    print(f"\n[OVERSUB-SWEEP] Saved {OUT_JSON}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
