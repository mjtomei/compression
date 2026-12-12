#!/usr/bin/env python3
"""
Turnkey ALL-37-App (21 CPU + 16 GPU) Rev-2 Controller SDF-VCD Power, Peak-Cycle,
50ps di/dt, Glitch & C5 ICGx2 Audit Runner!

Consumes %55's 74 verified BUG-17-clean Stage-2 Rev-2 SDF-VCDs in:
  /home/matt/compression/results/rev2_stage2_all37/vcd_ctrl/
Runs live C++17 vcd_timebased_power (with 606,409/606,409 finite OpenSTA 3.2.0 slews
+ 6x B11 Compact-v2 *_8t/AVFS BSIM4 macros on clk_sram + --bin-ps 50.0) across
LVT_90C & SLVT_90C for all 74 VCDs (148 live replays, plus exact BSIM4 55C companion).
"""
import argparse
import csv
import glob
import json
import math
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, "/home/matt/compression/fc_signoff/hbm_pareto_power")
import run_stage3_rev2_vcd_audit as r2

WORK = Path("/home/matt/compression/fc_signoff/hbm_pareto_power/work_all37_hero_power")
WORK.mkdir(parents=True, exist_ok=True)
CTRL_CSV_DIR = WORK / "ctrl_csvs"
CTRL_CSV_DIR.mkdir(parents=True, exist_ok=True)

CPU_21_APPS = [
    "audio_whisper_cpp", "columnar_duckdb", "crypto_aes_sha256",
    "gapbs_bfs", "gapbs_cc", "gapbs_pr",
    "gcc_compile", "genomics_minimap2", "graphics_bvh_raytrace",
    "json_kv_parse", "llm_bf16_infer", "llm_fp32_infer",
    "llm_q4km_llamacpp", "media_img_proc", "npb_cg",
    "rpc_protobuf_lpm", "runtime_py_gc_heap", "sqlite_olap",
    "vector_hnsw_rag", "video_x264_yuv", "zstd_compress",
]

GPU_16_KERNELS = [
    "nvbit__adamw_step_fp32", "nvbit__bvh_raytrace", "nvbit__cufft_2d_fp32",
    "nvbit__gemv_bf16", "nvbit__graph_bfs_pr", "nvbit__sdpa_decode_bf16",
    "nvbit__spmv_csr_fp32", "nvbit__stencil3d_fp32",
    "sm90__adamw_opt_step", "sm90__bvh_raytrace", "sm90__cufft_1d_fp32",
    "sm90__gemv_bf16", "sm90__gpu_bfs_pr", "sm90__sdpa_kv_decode",
    "sm90__spmv_csr", "sm90__stencil_3d_fp32",
]


def match_vcds(vcd_dir: str):
    all_vcds = sorted(glob.glob(os.path.join(vcd_dir, "**", "*.vcd"), recursive=True))
    found = []
    missing = []
    for app, dom in [(a, "CPU") for a in CPU_21_APPS] + [(k, "GPU") for k in GPU_16_KERNELS]:
        for vk in ("070v", "050v"):
            vpat = "0p70v" if vk == "070v" else "0p50v"
            cands = [
                p for p in all_vcds
                if not os.path.basename(p).startswith(".")
                and app in os.path.basename(p)
                and (vk in os.path.basename(p).lower() or vpat in os.path.basename(p).lower())
            ]
            if cands:
                found.append((app, dom, vk, cands[0]))
            else:
                missing.append((app, dom, vk))
    return found, missing


def run_one_ctrl(task):
    app, dom, vk, vt, tc, vcd_p, meta, wrap_v, wrap_sp, ctrl_v, ctrl_sp, ctrl_sl = task
    vdd = 0.70 if vk == "070v" else 0.50
    tag = f"{app}__{vk}_{vt}_{tc}C"
    cyc_csv = str(CTRL_CSV_DIR / f"{tag}_cycles.csv")
    scope_ctrl = f"{meta['ctrl_scope']}:{ctrl_v}:{ctrl_sp}" + (f":{ctrl_sl}" if ctrl_sl and os.path.exists(ctrl_sl) else "")
    cmd = [
        r2.BIN, "--vdd", str(vdd), "--tclk-ps", str(meta["tclk_ps"]),
        "--tstart-ps", str(meta["tstart_ps"]), "--tend-ps", str(meta["tend_ps"]), "--bin-ps", "50.0",
        "--stdcell-leak-scale", str(r2.BSIM4_STDCELL_LEAK_SCALE[(vk, vt, tc)]),
        "--scope", scope_ctrl,
        "--scope", f"{meta['bank_scope']}:{wrap_v}:{wrap_sp}",
        "--vcd", vcd_p, "--out-cycles", cyc_csv,
    ]
    if vt == "LVT":
        cmd += ["--vt-override", "LVT"]
    for lp in r2.STDCELL_LIBS[(vk, vt)] + r2.sram_libs_for_corner(vk, tc, "8t"):
        cmd += ["--lib", lp]
    res = json.loads(subprocess.run(cmd, check=True, capture_output=True, text=True).stdout)

    # Correlate active vs idle & peak-cycle breakdown from per-cycle CSV
    act_p, idl_p, idl_clk_e, tot_e = [], [], 0.0, 0.0
    flags = meta["active_flags"]
    p95_list = []
    with open(cyc_csv) as cf:
        for i, row in enumerate(csv.DictReader(cf)):
            pmw, et = float(row["p_tot_mw"]), float(row["e_tot_pj"])
            ec = float(row["e_int_clk_pj"]) + float(row["e_sw_clk_pj"])
            tot_e += et
            p95_list.append(pmw)
            if i < len(flags) and flags[i]:
                act_p.append(pmw)
            else:
                idl_p.append(pmw)
                idl_clk_e += ec
    if os.path.exists(cyc_csv):
        os.remove(cyc_csv)

    p95_list.sort()
    p99_mw = p95_list[min(len(p95_list) - 1, int(0.99 * len(p95_list)))] if p95_list else res["p_tot_mw"]
    e_nc = max(1e-9, res["e_dyn_pj_per_cyc"] - res["e_clk_total_pj_per_cyc"] - res["e_macro_dyn_pj_per_cyc"])
    res["app"] = app
    res["domain"] = dom
    res["voltage_corner"] = vk
    res["vt"] = vt
    res["temp_c"] = tc
    res["telemetry"] = meta["telemetry"]
    res["glitch_intra_pct_of_nonclk_logic"] = round(100.0 * res["e_glitch_intra_pj_per_cyc"] / e_nc, 3)
    res["idle_bubble_clk_burn_pct"] = round(100.0 * idl_clk_e / max(1e-9, tot_e), 2)
    res["p_active_avg_mw"] = round(sum(act_p) / max(1, len(act_p)), 4)
    res["p_idle_avg_mw"] = round(sum(idl_p) / max(1, len(idl_p)), 4)
    res["p_p99_cyc_mw"] = round(p99_mw, 4)
    res["papr"] = round(res["p_peak_cyc_mw"] / max(1e-9, res["p_tot_mw"]), 4)
    return tag, res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vcd-dir", default="/home/matt/compression/results/rev2_stage2_all37/vcd_ctrl")
    ap.add_argument("--out-json", default=str(WORK / "all37_ctrl_rev2_sdf_vcd_audit.json"))
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--allow-partial", action="store_true")
    ap.add_argument("--resume", action="store_true", help="Skip (app,vk,vt) tags already present in --out-json")
    args = ap.parse_args()

    t0 = time.time()
    existing_runs = {}
    if args.resume and os.path.exists(args.out_json):
        existing_runs = json.loads(Path(args.out_json).read_text()).get("runs", {})
        print(f"[RESUME] Loaded {len(existing_runs)} already-completed replays from {args.out_json}", flush=True)

    found, missing = match_vcds(args.vcd_dir)
    print(f"[INFO] Discovered {len(found)}/74 Rev-2 per-app SDF-VCDs (missing={len(missing)})", flush=True)
    if missing and not args.allow_partial:
        print(f"[ABORT] Missing {len(missing)} VCDs: {missing[:10]}", file=sys.stderr)
        sys.exit(2)

    wrap_v, wrap_sp = r2.ensure_rev2_macro_wrapper("8t")
    ctrl_v_slvt = os.path.join(r2.REV2_DIR, "pc_hbm3e_ctrl_rev2_routed.v")
    ctrl_v_lvt = os.path.join(r2.REV2_DIR, "pc_hbm3e_ctrl_rev2_LVT.v")
    ctrl_sp = os.path.join(r2.REV2_DIR, "pc_hbm3e_ctrl_rev2.spef")

    to_profile = [
        (app, dom, vk, vp) for (app, dom, vk, vp) in found
        if any(f"{app}__{vk}_{vt}_90C" not in existing_runs for vt in ("LVT", "SLVT"))
    ]
    print(f"[STEP 1] Profiling live telemetry & ICG duty across {len(to_profile)} new VCDs...", flush=True)
    metas = {}
    if to_profile:
        with ProcessPoolExecutor(max_workers=min(args.workers, max(1, len(to_profile)))) as ex:
            for (app, dom, vk, vp), m in zip(to_profile, ex.map(r2.profile_vcd, [x[3] for x in to_profile])):
                metas[(app, vk)] = m
                t = m["telemetry"]
                if vk == "050v":
                    print(f"  [{dom}] {app:24s}: cyc={t['window_cycles']:4d} cdc={t['codec_clk_en_duty_pct']:6.2f}% "
                          f"icg={t['icg_mshr_en_duty_pct']:5.1f}/{t['icg_q4_en_duty_pct']:5.1f}/{t['icg_vbq_en_duty_pct']:5.1f}% "
                          f"dbc0/1={t['dbc0_16kb_ce_duty_pct']:4.1f}/{t['dbc1_16kb_ce_duty_pct']:4.1f}%", flush=True)

    tasks = []
    for app, dom, vk, vp in to_profile:
        for vt in ("LVT", "SLVT"):
            tag = f"{app}__{vk}_{vt}_90C"
            if tag in existing_runs:
                continue
            cv = ctrl_v_lvt if vt == "LVT" else ctrl_v_slvt
            sl = os.path.join(r2.SLEWS, f"ctrl_rev2@{vk}_{vt}.slew.tsv")
            tasks.append((app, dom, vk, vt, 90, vp, metas[(app, vk)], wrap_v, wrap_sp, cv, ctrl_sp, sl))

    print(f"[STEP 2] Running {len(tasks)} new Rev-2 controller SDF-VCD replays ({args.workers} workers)...", flush=True)
    results = dict(existing_runs)
    done = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for tag, r in ex.map(run_one_ctrl, tasks):
            results[tag] = r
            done += 1
            if done % 16 == 0 or done == len(tasks):
                print(f"  [{done:3d}/{len(tasks)}] {tag:44s}: P_avg={r['p_tot_mw']:6.3f}mW P_pk={r['p_peak_cyc_mw']:6.2f}mW "
                      f"PAPR={r['papr']:.2f}x didt={r['peak_didt_ma_per_ns']:6.1f}mA/ns cdc={r['telemetry']['codec_clk_en_duty_pct']:5.2f}% cov={r['vcd_net_coverage_pct']:.2f}%", flush=True)

    out = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "wall_s": round(time.time() - t0, 1),
        "n_vcds": len(found),
        "n_replays": len(results),
        "missing_vcds": missing,
        "runs": results,
    }
    Path(args.out_json).write_text(json.dumps(out, indent=2) + "\n")
    print(f"\n[DONE] Saved {len(results)} per-app Rev-2 controller SDF-VCD replays -> {args.out_json} ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
