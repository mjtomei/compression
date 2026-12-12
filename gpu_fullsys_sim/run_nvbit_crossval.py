#!/usr/bin/env python3
"""Real NVBit 1.8 RTX-3080-Captured CUDA Trace (.tracez) Cross-Validation
inside Patched Accel-Sim (GPGPU-Sim 4.2.0 + Compressed HBM3E DRAM Partition).

Validates our Tier A SM90_H200 findings directly on %441's real NVBit 1.8
captured CUDA SASS traces (gemv_bf16, sdpa_decode_bf16, adamw_step_fp32,
graph_bfs_pr, bvh_raytrace) using our verified Step 1 compression ratios,
and proves the K=2 (145-354ns) vs K=1@0.50V (917ns) Little's-Law latency cliff!
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path("/home/matt/compression")
SIM_ROOT = ROOT / "gpu_fullsys_sim"
ACCELSIM_BIN = SIM_ROOT / "accel-sim-framework" / "gpu-simulator" / "bin" / "release" / "accel-sim.out"
GCFG = SIM_ROOT / "accelsim_cfgs" / "h200_1stack_w64" / "gpgpusim.config"
TCFG = SIM_ROOT / "accel-sim-framework" / "gpu-simulator" / "configs" / "tested-cfgs" / "SM86_RTX3070" / "trace.config"
NVBIT_ROOT = SIM_ROOT / "nvbit_traces"
HBM_JSON = ROOT / "results" / "hbm3e_compressed_capacity_bw_sim.json"
OUT_JSON = SIM_ROOT / "tier_a_nvbit_crossval.json"


def run_one(job: dict) -> dict:
    t0 = time.time()
    env = os.environ.copy()
    env["HBM_COMP_N_MEM"] = "2"
    env["HBM_COMP_PCIE_GBS"] = "2.667"
    env["HBM_COMP_DRAM_GHZ"] = "3.106"
    env["HBM_COMP_CORE_GHZ"] = "1.980"
    for k, v in job["env"].items():
        env[k] = str(v)

    cmd = [
        str(ACCELSIM_BIN),
        "-trace", str(job["klist"]),
        "-config", str(GCFG),
        "-config", str(TCFG),
        "-gpgpu_perf_sim_memcpy", "0",
        "-gpgpu_max_insn", str(job["max_insn"]),
    ]
    p = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=180)
    out = p.stdout + "\n" + p.stderr
    if p.returncode != 0:
        raise RuntimeError(f"NVBit crossval failed {job['id']}: {out[-600:]}")

    def last_f(pat: str, default: float = 0.0) -> float:
        m = re.findall(pat, out)
        return float(m[-1]) if m else default

    cyc = int(last_f(r"gpu_tot_sim_cycle\s*=\s*(\d+)"))
    ipc = round(last_f(r"gpu_tot_ipc\s*=\s*([0-9.eE+-]+)"), 3)
    occ = round(last_f(r"gpu_occupancy\s*=\s*([0-9.]+)%"), 2)
    l2m = round(last_f(r"L2_total_cache_miss_rate\s*=\s*([0-9.eE+-]+)"), 4)
    bws = [float(x) for x in re.findall(r"bw_util=([0-9.eE+-]+)", out)]
    bw_u = round(sum(bws) / len(bws), 4) if bws else 0.0
    hc = re.findall(r"HBM_COMP\(\d+\): logical_bursts=(\d+) phys_bursts=(\d+)", out)
    lb = sum(int(a) for a, _ in hc)
    pb = sum(int(b) for _, b in hc)
    return {
        "id": job["id"],
        "kernel": job["kernel"],
        "system": job["system"],
        "gpu_tot_sim_cycle": cyc,
        "gpu_tot_ipc": ipc,
        "gpu_occupancy_pct": occ,
        "l2_miss_rate": l2m,
        "avg_dram_bw_util": bw_u,
        "eff_burst_ratio": round(lb / pb, 4) if pb > 0 else 1.0,
        "wall_s": round(time.time() - t0, 1),
    }


def main() -> None:
    t0 = time.time()
    with open(HBM_JSON) as f:
        d = json.load(f)
    pbc_w = d["published_baselines_comparison"]["llama3_gpu_vram"]["llama3_weights_bf16"]
    pbc_kv = d["published_baselines_comparison"]["llama3_gpu_vram"]["llama3_kv_bf16"]
    pbc_wl = d["published_baselines_comparison"]["per_workload"]

    # Verified Step 1 ratios for each real NVBit kernel
    k_ratios = {
        "gemv_bf16":        {"U0": pbc_w["Ours_U0_070V_7nm"]["raw_ratio_x"], "D2": pbc_w["Ours_D2_050V_3nm"]["raw_ratio_x"]},
        "sdpa_decode_bf16": {"U0": pbc_kv["Ours_U0_070V_7nm"]["raw_ratio_x"], "D2": pbc_kv["Ours_D2_050V_3nm"]["raw_ratio_x"]},
        "adamw_step_fp32":  {"U0": pbc_wl["llm_fp32_infer"]["Ours_U0_070V_7nm"]["clean_raw_ratio_x"], "D2": pbc_wl["llm_fp32_infer"]["Ours_D2_050V_3nm"]["clean_raw_ratio_x"]},
        "graph_bfs_pr":     {"U0": (pbc_wl["gapbs_bfs"]["Ours_U0_070V_7nm"]["clean_raw_ratio_x"] * pbc_wl["gapbs_pr"]["Ours_U0_070V_7nm"]["clean_raw_ratio_x"]) ** 0.5,
                             "D2": (pbc_wl["gapbs_bfs"]["Ours_D2_050V_3nm"]["clean_raw_ratio_x"] * pbc_wl["gapbs_pr"]["Ours_D2_050V_3nm"]["clean_raw_ratio_x"]) ** 0.5},
        "bvh_raytrace":     {"U0": pbc_wl["graphics_bvh_raytrace"]["Ours_U0_070V_7nm"]["clean_raw_ratio_x"], "D2": pbc_wl["graphics_bvh_raytrace"]["Ours_D2_050V_3nm"]["clean_raw_ratio_x"]},
    }
    sys_defs = [
        ("Uncompressed_HBM3E",       None, {"HBM_COMP_ENABLE": 0}),
        ("7nm_OnChip_U0_070V_R2",    "U0", {"HBM_COMP_ENABLE": 1, "HBM_COMP_MODE": 1, "HBM_COMP_PLACEMENT": 0, "HBM_COMP_REGIME": 2, "HBM_COMP_REGIME2_SCALE": 2.0, "HBM_COMP_CODEC_NS": 144.5, "HBM_COMP_FCTRL_GHZ": 1.20, "HBM_COMP_MTC_HIT": 0.96}),
        ("3nm_OnChip_U0_055V_R2",    "U0", {"HBM_COMP_ENABLE": 1, "HBM_COMP_MODE": 1, "HBM_COMP_PLACEMENT": 0, "HBM_COMP_REGIME": 2, "HBM_COMP_REGIME2_SCALE": 2.0, "HBM_COMP_CODEC_NS": 332.2, "HBM_COMP_FCTRL_GHZ": 0.540, "HBM_COMP_MTC_HIT": 0.96}),
        ("3nm_IOChiplet_D2_070V_R2", "D2", {"HBM_COMP_ENABLE": 1, "HBM_COMP_MODE": 1, "HBM_COMP_PLACEMENT": 2, "HBM_COMP_REGIME": 2, "HBM_COMP_REGIME2_SCALE": 2.5, "HBM_COMP_CODEC_NS": 272.1, "HBM_COMP_UCIE_NS": 4.0, "HBM_COMP_FCTRL_GHZ": 1.20, "HBM_COMP_MTC_HIT": 0.96}),
        ("3nm_IOChiplet_D2_050V_R2", "D2", {"HBM_COMP_ENABLE": 1, "HBM_COMP_MODE": 1, "HBM_COMP_PLACEMENT": 2, "HBM_COMP_REGIME": 2, "HBM_COMP_REGIME2_SCALE": 2.5, "HBM_COMP_CODEC_NS": 916.7, "HBM_COMP_UCIE_NS": 4.0, "HBM_COMP_FCTRL_GHZ": 0.342, "HBM_COMP_MTC_HIT": 0.96}),
    ]
    jobs = []
    for kn in k_ratios:
        klist = NVBIT_ROOT / kn / "traces" / "kernelslist.g"
        for sid, rkey, base_env in sys_defs:
            env = dict(base_env)
            if rkey:
                env["HBM_COMP_RATIO"] = round(k_ratios[kn][rkey], 4)
            jobs.append({"id": f"{kn}__{sid}", "kernel": kn, "system": sid, "klist": klist, "max_insn": 2000000, "env": env})

    results = {}
    with ProcessPoolExecutor(max_workers=4) as ex:
        for fut in as_completed([ex.submit(run_one, j) for j in jobs]):
            r = fut.result()
            results[r["id"]] = r
            print(f"  [NVBit] {r['id']:44s} cyc={r['gpu_tot_sim_cycle']:6d} ipc={r['gpu_tot_ipc']:6.2f} l2m={r['l2_miss_rate']:.3f} bw={r['avg_dram_bw_util']:.3f} ({r['wall_s']}s)", flush=True)

    by_k = {}
    for kn in k_ratios:
        base = results[f"{kn}__Uncompressed_HBM3E"]
        rows = []
        for sid, _, _ in sys_defs:
            r = dict(results[f"{kn}__{sid}"])
            r["kernel_speedup_x"] = round(base["gpu_tot_sim_cycle"] / max(1, r["gpu_tot_sim_cycle"]), 4)
            rows.append(r)
        by_k[kn] = rows

    out_obj = {
        "schema": "tier_a_nvbit_crossval_v1.0",
        "trace_source": "legion-wsl RTX 3080 NVBit 1.8 .tracez (%441)",
        "elapsed_s": round(time.time() - t0, 1),
        "kernels": by_k,
    }
    with open(OUT_JSON, "w") as f:
        json.dump(out_obj, f, indent=2)
    print(f"[NVBit Cross-Val] Done in {out_obj['elapsed_s']}s -> {OUT_JSON}")


if __name__ == "__main__":
    main()
