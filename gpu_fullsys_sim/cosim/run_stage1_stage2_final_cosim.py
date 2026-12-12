#!/usr/bin/env python3
"""run_stage1_stage2_final_cosim.py — Stage-1 Closed-Loop Accel-Sim <-> FINAL
Verilator 5.055 RTL Co-Sim + Stage-2 Arch-Driven $readmemh GPU Window Dumper.

Constraints strictly enforced:
  - <= 2 concurrent workers (<= 2 threads, < 2 GB peak RAM on spark-424d)
  - Step 1 / Step 2 baseline JSONs/reports & FULL_FLOW_ASAP7_REPORT.md UNTOUCHED
  - Links 100% FINAL signed-off Verilator 5.055 RTL:
      /home/matt/compression/fc_signoff/hbm_pareto_test/cosim_stage1/libhbm_final_rtl_cosim.so
      via /home/matt/compression/gpu_fullsys_sim/cosim/libhbm_cosim_verilator_final_adapter.so
  - Writes:
      1) /home/matt/compression/results/gpu_stage1_verilator_cosim.json
      2) /home/matt/compression/cosim_stage2_traces/arch_driven/
           {gpu_gemv_bf16,gpu_sdpa_kv,gpu_adamw,gpu_spmv,gpu_mode00_pt}/
           {stimulus.hex, golden_expected.hex, meta.json}
"""
from __future__ import annotations

import concurrent.futures
import hashlib
import json
import math
import os
import re
import subprocess
import time
from pathlib import Path
from typing import Any

ROOT = Path("/home/matt/compression")
SIM_DIR = ROOT / "gpu_fullsys_sim"
COSIM_DIR = SIM_DIR / "cosim"
ACCELSIM_BIN = SIM_DIR / "accel-sim-framework" / "gpu-simulator" / "bin" / "release" / "accel-sim.out"
H200_CFG = SIM_DIR / "accelsim_cfgs" / "h200_1stack_w64" / "gpgpusim.config"
H200_TRACE_CFG = SIM_DIR / "accel-sim-framework" / "gpu-simulator" / "configs" / "tested-cfgs" / "SM90_H200" / "trace.config"
ADAPTER_SO = COSIM_DIR / "libhbm_cosim_verilator_final_adapter.so"
FINAL_VERILATOR_SO = ROOT / "fc_signoff" / "hbm_pareto_test" / "cosim_stage1" / "libhbm_final_rtl_cosim.so"
GPU_PAGES_DIR = ROOT / "data" / "hbm_real_gpu_pages"

STAGE1_OUT_JSON = ROOT / "results" / "gpu_stage1_verilator_cosim.json"
STAGE2_ARCH_ROOT = ROOT / "cosim_stage2_traces" / "arch_driven"


def assert_no_nan_inf(obj: Any, path: str = "root") -> None:
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            raise ValueError(f"NaN/Inf detected at {path}: {obj}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            assert_no_nan_inf(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            assert_no_nan_inf(v, f"{path}[{i}]")


def sha256_file(path: Path, max_bytes: int | None = None) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        if max_bytes is None:
            while chunk := f.read(65536):
                h.update(chunk)
        else:
            h.update(f.read(max_bytes))
    return h.hexdigest()


def parse_accelsim_output(stdout: str, stderr: str) -> dict[str, Any]:
    both = stdout + "\n" + stderr

    def last_num(pat: str, cast=float, default=0.0):
        m = re.findall(pat, both)
        return cast(m[-1]) if m else default

    cycles = last_num(r"gpu_tot_sim_cycle\s*=\s*(\d+)", int, 0)
    insns = last_num(r"gpu_tot_sim_insn\s*=\s*(\d+)", int, 0)
    ipc = last_num(r"gpu_tot_ipc\s*=\s*([0-9.eE+-]+)", float, 0.0)
    occ = last_num(r"gpu_occupancy\s*=\s*([0-9.eE+-]+)%", float, 0.0)
    bw_util = last_num(r"bw_util=([0-9.eE+-]+)", float, 0.0)

    # Parse HBM_COMP per-channel lines
    log_b = phys_b = coal = mtc_m = 0
    for m in re.finditer(
        r"HBM_COMP\(\d+\): logical_bursts=(\d+) phys_bursts=(\d+) coalesced=(\d+) mtc_misses=(\d+)",
        both,
    ):
        log_b += int(m.group(1))
        phys_b += int(m.group(2))
        coal += int(m.group(3))
        mtc_m += int(m.group(4))

    telem: dict[str, Any] = {}
    t_matches = re.findall(r"\[VERILATOR_STAGE1_TELEMETRY\]\s*(\{[^\n]+\})", both)
    if t_matches:
        telem = json.loads(t_matches[-1])

    return {
        "gpu_tot_sim_cycle": cycles,
        "gpu_tot_sim_insn": insns,
        "gpu_tot_ipc": round(ipc, 4),
        "gpu_occupancy_pct": round(occ, 2),
        "avg_dram_bw_util": round(bw_util, 4),
        "dram_logical_bursts": log_b,
        "dram_phys_bursts": phys_b,
        "dram_coalesced_reqs": coal,
        "dram_mtc_misses": mtc_m,
        "verilator_rtl_telemetry": telem,
    }


def run_one_job(job: dict[str, Any], use_cache: bool = True) -> dict[str, Any]:
    cache_dir = COSIM_DIR / "stage1_verilator_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"{job['id']}.json"
    if use_cache and job["suite"] != "stage2_arch_driven" and cache_file.exists():
        cached = json.loads(cache_file.read_text())
        telem = cached.get("verilator_rtl_telemetry", {})
        print(
            f"  [CACHED     ] {job['id']:44s} cyc={cached['gpu_tot_sim_cycle']:6d} "
            f"IPC={cached['gpu_tot_ipc']:6.3f} "
            f"rtl_txns={telem.get('txns', 0):5d} mtc_hit={telem.get('mtc_hit_rate', 0.0):.3f} "
            f"inplace={telem.get('inplace_reuses', 0):4d} "
            f"clk_en={telem.get('codec_clk_en_duty_pct', 0.0):5.1f}% "
            f"eff_R={telem.get('eff_burst_ratio', 1.0):.3f}",
            flush=True,
        )
        return cached

    t0 = time.time()
    env = os.environ.copy()
    for k in list(env.keys()):
        if k.startswith("HBM_COMP_") or k.startswith("HBM_COSIM_"):
            del env[k]
    env["HBM_COMP_N_MEM"] = "2"
    env["HBM_COMP_PCIE_GBS"] = "2.667"
    env["HBM_COMP_DRAM_GHZ"] = "3.106"
    env["HBM_COMP_CORE_GHZ"] = "1.980"
    for k, v in job["env"].items():
        env[k] = str(v)

    cmd = [
        str(ACCELSIM_BIN),
        "-trace", str(job["klist"]),
        "-config", str(H200_CFG),
        "-config", str(H200_TRACE_CFG),
    ] + job.get("extra_args", [])

    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=360)
    dt = time.time() - t0
    if proc.returncode != 0:
        raise RuntimeError(
            f"Job {job['id']} failed (rc={proc.returncode}):\n"
            f"STDERR tail:\n{proc.stderr[-800:]}"
        )
    parsed = parse_accelsim_output(proc.stdout, proc.stderr)
    parsed["id"] = job["id"]
    parsed["suite"] = job["suite"]
    parsed["workload"] = job["workload"]
    parsed["mode"] = job["mode"]
    parsed["wall_s"] = round(dt, 2)
    telem = parsed.get("verilator_rtl_telemetry", {})
    if telem:
        assert telem.get("timed_out_txns", 0) == 0, f"RTL timeout in {job['id']}: {telem}"
    if use_cache and job["suite"] != "stage2_arch_driven":
        cache_file.write_text(json.dumps(parsed, indent=2) + "\n")
    print(
        f"  [DONE {dt:5.1f}s] {job['id']:44s} cyc={parsed['gpu_tot_sim_cycle']:6d} "
        f"IPC={parsed['gpu_tot_ipc']:6.3f} "
        f"rtl_txns={telem.get('txns', 0):5d} mtc_hit={telem.get('mtc_hit_rate', 0.0):.3f} "
        f"inplace={telem.get('inplace_reuses', 0):4d} "
        f"clk_en={telem.get('codec_clk_en_duty_pct', 0.0):5.1f}% "
        f"eff_R={telem.get('eff_burst_ratio', 1.0):.3f}",
        flush=True,
    )
    return parsed


def build_stage1_jobs() -> list[dict[str, Any]]:
    sm90_wls = [
        # (name, klist, real_bin, rtl_mode, comp_4k, comp_512, zsmalloc_jitter, max_insn)
        ("gemv_bf16",      SIM_DIR / "accelsim_traces" / "gemv_bf16" / "kernelslist.g",      "gpu_llm_bf16_weights_test_4kb.bin",    2,  92, 12, 0, 200000),
        ("sdpa_kv",        SIM_DIR / "accelsim_traces" / "sdpa_kv_decode" / "kernelslist.g", "gpu_llm_bf16_kvcache_test_4kb.bin",    2,  90, 11, 1, 200000),
        ("adamw",          SIM_DIR / "accelsim_traces" / "adamw_opt_step" / "kernelslist.g", "gpu_train_adamw_moments_test_4kb.bin", 2, 100, 13, 1, 200000),
        ("spmv",           SIM_DIR / "accelsim_traces" / "spmv_csr" / "kernelslist.g",       "gpu_hpc_spmv_csr_test_4kb.bin",        1,  75, 10, 0, 200000),
    ]
    nvbit_wls = [
        ("nvbit_gemv_bf16", SIM_DIR / "nvbit_traces" / "gemv_bf16" / "traces" / "kernelslist.g",        "gpu_llm_bf16_weights_test_4kb.bin",    2,  92, 12, 0, 1500000),
        ("nvbit_sdpa_kv",   SIM_DIR / "nvbit_traces" / "sdpa_decode_bf16" / "traces" / "kernelslist.g", "gpu_llm_bf16_kvcache_test_4kb.bin",    2,  90, 11, 1, 1500000),
        ("nvbit_adamw",     SIM_DIR / "nvbit_traces" / "adamw_step_fp32" / "traces" / "kernelslist.g",  "gpu_train_adamw_moments_test_4kb.bin", 2, 100, 13, 1, 1500000),
        ("nvbit_spmv",      SIM_DIR / "nvbit_traces" / "spmv_csr_fp32" / "traces" / "kernelslist.g",    "gpu_hpc_spmv_csr_test_4kb.bin",        1,  75, 10, 0, 1500000),
    ]

    jobs: list[dict[str, Any]] = []

    def add_modes(suite: str, wls: list[tuple], is_nvbit: bool) -> None:
        for wname, klist, bin_name, rtl_mode, c4k, c512, zjit, max_insn in wls:
            extra = ["-gpgpu_max_insn", str(max_insn)]
            if is_nvbit:
                extra = ["-gpgpu_perf_sim_memcpy", "0"] + extra
            ratio_f = round((128.0 / c4k) if rtl_mode == 2 else (16.0 / c512), 4)
            bin_path = str(GPU_PAGES_DIR / bin_name)

            # 1) Uncompressed HBM3E baseline (exact same insn limit)
            jobs.append({
                "id": f"{suite}__{wname}__Uncompressed_HBM3E",
                "suite": suite, "workload": wname, "mode": "Uncompressed_HBM3E",
                "klist": klist, "extra_args": extra,
                "env": {"HBM_COMP_ENABLE": 0},
            })
            # 2) Regime 1 (N=1, 32x1 Base-Die/CPU style @ 0.50V 0.342 GHz, 1.0x nominal BW)
            jobs.append({
                "id": f"{suite}__{wname}__Verilator_R1_N1_U0",
                "suite": suite, "workload": wname, "mode": "Verilator_R1_N1_U0",
                "klist": klist, "extra_args": extra,
                "env": {
                    "HBM_COMP_ENABLE": 1, "HBM_COMP_MODE": 1, "HBM_COMP_PLACEMENT": 1,
                    "HBM_COMP_REGIME": 1, "HBM_COMP_REGIME2_SCALE": 1.0,
                    "HBM_COMP_RATIO": ratio_f, "HBM_COMP_FCTRL_GHZ": 0.342,
                    "HBM_COSIM_SO": str(ADAPTER_SO), "HBM_COSIM_N_WAY": 1,
                    "HBM_COSIM_REGIME_MODE": 1, "HBM_COSIM_RTL_MODE": rtl_mode,
                    "HBM_COSIM_TIER_B": 1, "HBM_COSIM_CODEC_ID": 0,
                    "HBM_COSIM_COMP_4K": c4k, "HBM_COSIM_COMP_512": c512,
                    "HBM_COSIM_ZSMALLOC_JITTER": zjit, "HBM_COSIM_HBM_RD_LAT": 2,
                    "HBM_COSIM_HBM_WR_LAT": 2, "HBM_COSIM_DATA_BIN": bin_path,
                },
            })
            # 3) GPU Regime 2 (N=2 via %50 hardened pc_hbm3e_nway_glue_n2 @ 0.70V 1.20 GHz, 2.0x BW)
            jobs.append({
                "id": f"{suite}__{wname}__Verilator_R2_N2_U0",
                "suite": suite, "workload": wname, "mode": "Verilator_R2_N2_U0",
                "klist": klist, "extra_args": extra,
                "env": {
                    "HBM_COMP_ENABLE": 1, "HBM_COMP_MODE": 1, "HBM_COMP_PLACEMENT": 0,
                    "HBM_COMP_REGIME": 2, "HBM_COMP_REGIME2_SCALE": 2.0,
                    "HBM_COMP_RATIO": ratio_f, "HBM_COMP_FCTRL_GHZ": 1.20,
                    "HBM_COSIM_SO": str(ADAPTER_SO), "HBM_COSIM_N_WAY": 2,
                    "HBM_COSIM_REGIME_MODE": 2, "HBM_COSIM_RTL_MODE": rtl_mode,
                    "HBM_COSIM_TIER_B": 1, "HBM_COSIM_CODEC_ID": 0,
                    "HBM_COSIM_COMP_4K": c4k, "HBM_COSIM_COMP_512": c512,
                    "HBM_COSIM_ZSMALLOC_JITTER": zjit, "HBM_COSIM_HBM_RD_LAT": 2,
                    "HBM_COSIM_HBM_WR_LAT": 2, "HBM_COSIM_DATA_BIN": bin_path,
                },
            })
            # 4) Pass-Through mode=2'b00 on gemv_bf16 & nvbit_gemv_bf16 (proves codec_clk_en==0!)
            if wname in ("gemv_bf16", "nvbit_gemv_bf16"):
                jobs.append({
                    "id": f"{suite}__{wname}__Verilator_Mode00_PassThrough",
                    "suite": suite, "workload": wname, "mode": "Verilator_Mode00_PassThrough",
                    "klist": klist, "extra_args": extra,
                    "env": {
                        "HBM_COMP_ENABLE": 1, "HBM_COMP_MODE": 2, "HBM_COMP_PLACEMENT": 0,
                        "HBM_COMP_REGIME": 1, "HBM_COMP_REGIME2_SCALE": 1.0,
                        "HBM_COMP_RATIO": 1.0, "HBM_COMP_FCTRL_GHZ": 1.20,
                        "HBM_COSIM_SO": str(ADAPTER_SO), "HBM_COSIM_N_WAY": 2,
                        "HBM_COSIM_REGIME_MODE": 2, "HBM_COSIM_RTL_MODE": 0,
                        "HBM_COSIM_PT_ALL": 1, "HBM_COSIM_CODEC_ID": 0,
                        "HBM_COSIM_HBM_RD_LAT": 2, "HBM_COSIM_HBM_WR_LAT": 2,
                        "HBM_COSIM_DATA_BIN": bin_path,
                    },
                })

    add_modes("sm90_h200", sm90_wls, is_nvbit=False)
    add_modes("nvbit_real_cuda", nvbit_wls, is_nvbit=True)
    return jobs


def verify_readmemh_window(stim_path: Path, exp_path: Path) -> tuple[int, int]:
    stim_lines = [ln.strip() for ln in stim_path.read_text().splitlines() if ln.strip()]
    exp_lines = [ln.strip() for ln in exp_path.read_text().splitlines() if ln.strip()]
    assert len(stim_lines) == len(exp_lines), f"Line mismatch {len(stim_lines)} != {len(exp_lines)}"
    n = len(stim_lines)
    assert 1200 <= n <= 2000, f"Stage-2 window {stim_path} has {n} cycles (expected 1200..2000!)"
    hex_re = re.compile(r"^[0-9a-fA-F]+$")
    codec_en_cycles = 0
    for i, (s, e) in enumerate(zip(stim_lines, exp_lines)):
        assert len(s) == 160 and hex_re.match(s), f"Bad stim line {i}: len={len(s)}"
        assert len(e) == 144 and hex_re.match(e), f"Bad exp line {i}: len={len(e)}"
        # exp_flags is top 36 bits = first 9 hex chars; codec_clk_en is bit 542 -> bit 2 of exp_flags!
        exp_flags = int(e[:9], 16)
        if (exp_flags >> 2) & 1:
            codec_en_cycles += 1
    return n, codec_en_cycles


def run_stage2_arch_driven_windows() -> dict[str, Any]:
    """Dump 5 ARCH-DRIVEN 1,200-2,000-cycle $readmemh pin-level windows via
    live Accel-Sim <-> FINAL Verilator RTL rtl_pc_trace_open_readmemh()."""
    STAGE2_ARCH_ROOT.mkdir(parents=True, exist_ok=True)
    window_specs = [
        {
            "window": "gpu_gemv_bf16",
            "description": "Arch-driven Accel-Sim SM90 GEMV BF16 peak streaming (4KB GPU R2 N=2, real weights, real SM idle bubbles + MTC cold/hit)",
            "klist": SIM_DIR / "accelsim_traces" / "gemv_bf16" / "kernelslist.g",
            "bin": GPU_PAGES_DIR / "gpu_llm_bf16_weights_test_4kb.bin",
            "rtl_mode": 2, "comp_4k": 92, "comp_512": 12, "max_cyc": 1400,
            "idle_scale": 2, "max_idle": 16, "ws_pages": 3, "zjit": 0, "force_rw": -1, "mode_sweep": 0,
            "pt_all": 0, "comp_mode": 1,
        },
        {
            "window": "gpu_sdpa_kv",
            "description": "Arch-driven Accel-Sim SM90 SDPA BF16 KV-cache (4KB GPU R2 N=2, real KV pages, MTC hits + zsmalloc same/cross-class overwrites)",
            "klist": SIM_DIR / "accelsim_traces" / "sdpa_kv_decode" / "kernelslist.g",
            "bin": GPU_PAGES_DIR / "gpu_llm_bf16_kvcache_test_4kb.bin",
            "rtl_mode": 2, "comp_4k": 90, "comp_512": 11, "max_cyc": 1400,
            "idle_scale": 2, "max_idle": 20, "ws_pages": 2, "zjit": 1, "force_rw": 45, "mode_sweep": 0,
            "pt_all": 0, "comp_mode": 1,
        },
        {
            "window": "gpu_adamw",
            "description": "Arch-driven Accel-Sim SM90 AdamW FP32 optimizer RMW (4KB GPU R2 N=2, real AdamW moments, heavy zsmalloc same-class & LIFO cross-class reuse)",
            "klist": SIM_DIR / "accelsim_traces" / "adamw_opt_step" / "kernelslist.g",
            "bin": GPU_PAGES_DIR / "gpu_train_adamw_moments_test_4kb.bin",
            "rtl_mode": 2, "comp_4k": 100, "comp_512": 13, "max_cyc": 1400,
            "idle_scale": 2, "max_idle": 20, "ws_pages": 2, "zjit": 1, "force_rw": 55, "mode_sweep": 0,
            "pt_all": 0, "comp_mode": 1,
        },
        {
            "window": "gpu_spmv",
            "description": "Arch-driven Accel-Sim SM90 SpMV CSR sparse irregular (512B GPU R2 N=2, real CSR pages, high MTC miss + long SM idle bubbles for leakage/ICG)",
            "klist": SIM_DIR / "accelsim_traces" / "spmv_csr" / "kernelslist.g",
            "bin": GPU_PAGES_DIR / "gpu_hpc_spmv_csr_test_4kb.bin",
            "rtl_mode": 1, "comp_4k": 75, "comp_512": 10, "max_cyc": 1550,
            "idle_scale": 5, "max_idle": 56, "ws_pages": 0, "zjit": 0, "force_rw": 15, "mode_sweep": 0,
            "pt_all": 0, "comp_mode": 1,
        },
        {
            "window": "gpu_mode00_pt",
            "description": "Arch-driven Accel-Sim SM90 Consumer Pass-Through (mode=2'b00 codec_clk_en=0) + live dynamic transitions (PT->4KB->512B->global cfg_passthrough_all=1 kill-switch)",
            "klist": SIM_DIR / "accelsim_traces" / "gemv_bf16" / "kernelslist.g",
            "bin": GPU_PAGES_DIR / "gpu_llm_bf16_weights_test_4kb.bin",
            "rtl_mode": 0, "comp_4k": 92, "comp_512": 12, "max_cyc": 1500,
            "idle_scale": 2, "max_idle": 24, "ws_pages": 2, "zjit": 0, "force_rw": -1, "mode_sweep": 1,
            "pt_all": 0, "comp_mode": 1,
        },
    ]

    results: dict[str, Any] = {}
    for ws in window_specs:
        wdir = STAGE2_ARCH_ROOT / ws["window"]
        wdir.mkdir(parents=True, exist_ok=True)
        stim_hex = wdir / "stimulus.hex"
        exp_hex = wdir / "golden_expected.hex"
        ratio_f = round((128.0 / ws["comp_4k"]) if ws["rtl_mode"] == 2 else (16.0 / ws["comp_512"]), 4)
        job = {
            "id": f"stage2_dump__{ws['window']}",
            "suite": "stage2_arch_driven",
            "workload": ws["window"],
            "mode": "Verilator_R2_N2_Stage2_Dump",
            "klist": ws["klist"],
            "extra_args": ["-gpgpu_max_insn", "80000"],
            "env": {
                "HBM_COMP_ENABLE": 1,
                "HBM_COMP_MODE": ws["comp_mode"],
                "HBM_COMP_PLACEMENT": 0,
                "HBM_COMP_REGIME": 2,
                "HBM_COMP_REGIME2_SCALE": 2.0,
                "HBM_COMP_RATIO": ratio_f,
                "HBM_COMP_FCTRL_GHZ": 1.20,
                "HBM_COSIM_SO": str(ADAPTER_SO),
                "HBM_COSIM_N_WAY": 2,
                "HBM_COSIM_REGIME_MODE": 2,
                "HBM_COSIM_RTL_MODE": ws["rtl_mode"],
                "HBM_COSIM_TIER_B": 1,
                "HBM_COSIM_PT_ALL": ws["pt_all"],
                "HBM_COSIM_CODEC_ID": 0,
                "HBM_COSIM_COMP_4K": ws["comp_4k"],
                "HBM_COSIM_COMP_512": ws["comp_512"],
                "HBM_COSIM_HBM_RD_LAT": 2,
                "HBM_COSIM_HBM_WR_LAT": 2,
                "HBM_COSIM_ZSMALLOC_JITTER": ws["zjit"],
                "HBM_COSIM_FORCE_RW_PCT": ws["force_rw"],
                "HBM_COSIM_STAGE2_MODE_SWEEP": ws["mode_sweep"],
                "HBM_COSIM_STAGE2_SUB": 0,
                "HBM_COSIM_STAGE2_IDLE_SCALE": ws["idle_scale"],
                "HBM_COSIM_STAGE2_MAX_IDLE": ws["max_idle"],
                "HBM_COSIM_STAGE2_WS_PAGES": ws["ws_pages"],
                "HBM_COSIM_STAGE2_MAX_CYC": ws["max_cyc"],
                "HBM_COSIM_STAGE2_STIM_HEX": str(stim_hex),
                "HBM_COSIM_STAGE2_EXP_HEX": str(exp_hex),
                "HBM_COSIM_DATA_BIN": str(ws["bin"]),
            },
        }
        res = run_one_job(job)
        n_cyc, clk_en_cyc = verify_readmemh_window(stim_hex, exp_hex)
        telem = res["verilator_rtl_telemetry"]

        meta = {
            "schema": "HBM3E_STAGE2_READMEMH v1.0",
            "window": ws["window"],
            "description": ws["description"],
            "arch_driven": True,
            "arch_simulator": "Accel-Sim (GPGPU-Sim 4.2.0 SM90_H200)",
            "design_id": "1_U0_K2_1L_GPU_R2",
            "model_id": 0,
            "regime_mode": 2,
            "n_way": 2,
            "recorded_sub_id": 0,
            "comp_4k_default": ws["comp_4k"],
            "comp_512_default": ws["comp_512"],
            "btt_base_burst": "0x0800000",
            "slab_base_id": 4,
            "cycles": n_cyc,
            "txns": int(telem.get("stage2_txns", 0)),
            "arch_idle_cycles": int(telem.get("stage2_idle_cycles", 0)),
            "arch_idle_pct": round(100.0 * telem.get("stage2_idle_cycles", 0) / max(1, n_cyc), 2),
            "mode_transitions": int(telem.get("stage2_mode_transitions", 0)),
            "mtc_hits_run": int(telem.get("mtc_hits", 0)),
            "mtc_misses_run": int(telem.get("mtc_misses", 0)),
            "zsmalloc_inplaces_run": int(telem.get("inplace_reuses", 0)),
            "zsmalloc_cross_class_run": int(telem.get("cross_class_reallocs", 0)),
            "codec_clk_en_cycles": clk_en_cyc,
            "codec_clk_en_duty_pct": round(100.0 * clk_en_cyc / max(1, n_cyc), 2),
            "pt_codec_clk_en_cycles": int(telem.get("pt_codec_clk_en_cycles", 0)),
            "stage1_errs": int(telem.get("timed_out_txns", 0)),
            "gpu_tot_sim_cycle": res["gpu_tot_sim_cycle"],
            "gpu_tot_ipc": res["gpu_tot_ipc"],
            "real_4kb_source_bin": str(ws["bin"]),
            "real_4kb_source_sha256_64kb": sha256_file(ws["bin"], max_bytes=65536),
            "stimulus_hex": {
                "file": str(stim_hex),
                "width_bits": 640,
                "hex_chars_per_line": 160,
                "sha256": sha256_file(stim_hex),
            },
            "golden_expected_hex": {
                "file": str(exp_hex),
                "width_bits": 576,
                "hex_chars_per_line": 144,
                "sha256": sha256_file(exp_hex),
            },
        }
        (wdir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
        results[ws["window"]] = meta
        print(
            f"  [STAGE-2 VERIFIED] {ws['window']:16s} cycles={n_cyc:4d} "
            f"txns={meta['txns']:3d} idle={meta['arch_idle_cycles']:3d} ({meta['arch_idle_pct']:4.1f}%) "
            f"clk_en={clk_en_cyc:4d} ({meta['codec_clk_en_duty_pct']:5.1f}%) "
            f"trans={meta['mode_transitions']} inplace={meta['zsmalloc_inplaces_run']} "
            f"cross_cls={meta['zsmalloc_cross_class_run']}",
            flush=True,
        )
    return results


def main() -> None:
    assert ADAPTER_SO.exists(), f"Missing {ADAPTER_SO}"
    assert FINAL_VERILATOR_SO.exists(), f"Missing {FINAL_VERILATOR_SO}"
    t0 = time.time()

    print("=== PART 1: STAGE-1 CLOSED-LOOP ACCEL-SIM <-> FINAL VERILATOR 5.055 RTL (max_workers=2) ===", flush=True)
    jobs = build_stage1_jobs()
    rows: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        futs = [pool.submit(run_one_job, j) for j in jobs]
        for fut in futs:
            rows.append(fut.result())

    # Compute speedups vs Uncompressed_HBM3E within each (suite, workload)
    by_sw: dict[tuple[str, str], dict[str, dict[str, Any]]] = {}
    for r in rows:
        by_sw.setdefault((r["suite"], r["workload"]), {})[r["mode"]] = r

    for (suite, wl), mdict in by_sw.items():
        base = mdict["Uncompressed_HBM3E"]
        base_cyc = max(1, base["gpu_tot_sim_cycle"])
        base_ipc = max(1e-9, base["gpu_tot_ipc"])
        for mname, r in mdict.items():
            r["speedup_vs_uncompressed_x"] = round(base_cyc / max(1, r["gpu_tot_sim_cycle"]), 4)
            r["ipc_ratio_vs_uncompressed_x"] = round(r["gpu_tot_ipc"] / base_ipc, 4)

    # Geomean summary per suite & mode
    geomeans: dict[str, dict[str, float]] = {}
    for suite in ("sm90_h200", "nvbit_real_cuda"):
        geomeans[suite] = {}
        for mode in ("Verilator_R1_N1_U0", "Verilator_R2_N2_U0", "Verilator_Mode00_PassThrough"):
            vals = [
                r["speedup_vs_uncompressed_x"]
                for r in rows
                if r["suite"] == suite and r["mode"] == mode and r["speedup_vs_uncompressed_x"] > 0
            ]
            if vals:
                gm = math.exp(sum(math.log(v) for v in vals) / len(vals))
                geomeans[suite][mode] = round(gm, 4)

    print("\n=== PART 2: STAGE-2 ARCH-DRIVEN 1,200-2,000-CYCLE $readmemh GPU WINDOWS ===", flush=True)
    stage2_windows = run_stage2_arch_driven_windows()

    out_doc = {
        "schema": "gpu_stage1_verilator_cosim_v1",
        "rtl_library": str(FINAL_VERILATOR_SO),
        "rtl_abi_header": "/home/matt/compression/fc_signoff/hbm_pareto_test/cosim_stage1/cosim_stage1_abi.h",
        "adapter_library": str(ADAPTER_SO),
        "simulator": "Accel-Sim (GPGPU-Sim 4.2.0 SM90_H200 + real NVBit 1.8 .tracez)",
        "signed_off_rtl_blocks": [
            "pc_hbm3e_ctrl_cap_bw (K=32 4KB / K=16 512B hardware zsmalloc + 4-way PLRU MTC + mode=00 PT)",
            "pc_codec_lane_arbiter (BUG-02 sync-reset fixed)",
            "pc_hbm3e_nway_glue_n2 (hardened GPU Regime 2 N=2 bank-interleaving glue)",
            "sram_mtc_9kb_6t (BUG-07 fixed) + sram_beatbuf_8kb_6t + blk_avfs_canary_500",
        ],
        "total_stage1_runs": len(rows),
        "elapsed_s": round(time.time() - t0, 2),
        "geomean_speedup_vs_uncompressed": geomeans,
        "stage1_runs": rows,
        "stage2_arch_driven_windows": stage2_windows,
    }
    assert_no_nan_inf(out_doc, "gpu_stage1_verilator_cosim")
    STAGE1_OUT_JSON.write_text(json.dumps(out_doc, indent=2) + "\n")
    print(f"\n[COMPLETE] Wrote {STAGE1_OUT_JSON} ({STAGE1_OUT_JSON.stat().st_size/1024:.1f} KB, 0 NaNs/0 Infs) in {out_doc['elapsed_s']:.1f}s!")
    print(f"  Geomeans: {json.dumps(geomeans)}")


if __name__ == "__main__":
    main()
