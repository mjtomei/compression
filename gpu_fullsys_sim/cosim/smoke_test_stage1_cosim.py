#!/usr/bin/env python3
"""smoke_test_stage1_cosim.py — End-to-End Stage-1 dlopen() + Zero-Regression
+ Stage-2 Accel-Sim Event Capture Verification (RAM < 1 GB, 1 thread).
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path("/home/matt/compression")
SIM_DIR = ROOT / "gpu_fullsys_sim"
COSIM_DIR = SIM_DIR / "cosim"
ACCELSIM_BIN = SIM_DIR / "accel-sim-framework" / "gpu-simulator" / "bin" / "release" / "accel-sim.out"
CFG_DIR = SIM_DIR / "accelsim_cfgs" / "h200_1stack_w64"
TRACE_CFG = SIM_DIR / "accel-sim-framework" / "gpu-simulator" / "configs" / "tested-cfgs" / "SM90_H200" / "trace.config"
TRACE_KLIST = SIM_DIR / "accelsim_traces" / "gemv_bf16" / "kernelslist.g"
MOCK_SO = COSIM_DIR / "libhbm_cosim_mock_testonly.so"
WEIGHTS_BIN = ROOT / "data" / "hbm_real_gpu_pages" / "gpu_llm_bf16_weights_test_4kb.bin"
STEP1_CACHE = SIM_DIR / "accelsim_cache" / "main__gemv_bf16__7nm_OnChip_U0_070V_R2.json"


def run_accelsim(extra_env: dict[str, str]) -> tuple[int, str, str]:
    env = os.environ.copy()
    for k in list(env.keys()):
        if k.startswith("HBM_COMP_") or k.startswith("HBM_COSIM_"):
            del env[k]
    env.update(extra_env)
    cmd = [
        str(ACCELSIM_BIN),
        "-trace", str(TRACE_KLIST),
        "-config", str(CFG_DIR / "gpgpusim.config"),
        "-config", str(TRACE_CFG),
    ]
    p = subprocess.run(cmd, cwd=str(CFG_DIR), env=env, capture_output=True, text=True, timeout=180)
    return p.returncode, p.stdout, p.stderr


def parse_cycles(stdout: str) -> int:
    m = re.findall(r"gpu_tot_sim_cycle\s*=\s*(\d+)", stdout)
    return int(m[-1]) if m else -1


def main() -> None:
    assert ACCELSIM_BIN.exists(), f"Missing {ACCELSIM_BIN}"
    assert MOCK_SO.exists(), f"Missing {MOCK_SO}"
    assert STEP1_CACHE.exists(), f"Missing {STEP1_CACHE}"

    # 1) Zero-regression check (HBM_COSIM_SO UNSET) against exact Step 1 cached run
    s1_cached = json.loads(STEP1_CACHE.read_text())
    s1_env = {
        "HBM_COMP_ENABLE": "1",
        "HBM_COMP_MODE": "1",
        "HBM_COMP_PLACEMENT": "0",
        "HBM_COMP_REGIME": "2",
        "HBM_COMP_RATIO": "1.3684",
        "HBM_COMP_REGIME2_SCALE": "2.0",
        "HBM_COMP_CODEC_NS": "144.5",
        "HBM_COMP_UCIE_NS": "0.0",
        "HBM_COMP_FCTRL_GHZ": "1.20",
        "HBM_COMP_MTC_HIT": "0.96",
        "HBM_COMP_N_MEM": "2",
        "HBM_COMP_PCIE_GBS": "2.667",
        "HBM_COMP_DRAM_GHZ": "3.106",
        "HBM_COMP_CORE_GHZ": "1.980",
    }
    rc, out, err = run_accelsim(s1_env)
    assert rc == 0, f"Zero-regression run failed (rc={rc}): {err[-500:]}"
    cyc_now = parse_cycles(out)
    cyc_ref = int(s1_cached["gpu_tot_sim_cycle"])
    print(f"[TEST 1: Zero-Regression] new_cycles={cyc_now} vs Step1_cached={cyc_ref} (diff={cyc_now - cyc_ref})")
    assert cyc_now == cyc_ref, f"REGRESSION! {cyc_now} != {cyc_ref}"
    assert "[HBM_COSIM] STAGE-1 RTL ACTIVE" not in err, "dlopen should NOT trigger when HBM_COSIM_SO unset!"

    # 2) Stage-1 dlopen() Closed-Loop RTL + real 256b GPU beats + Stage-2 event logger (Compressed)
    trace_dir = COSIM_DIR / "smoke_accelsim_traces"
    trace_dir.mkdir(parents=True, exist_ok=True)
    trace_gemv = trace_dir / "gpu_gemv_bf16_events.jsonl"
    cosim_env = dict(s1_env)
    cosim_env.update({
        "HBM_COSIM_SO": str(MOCK_SO),
        "HBM_COSIM_N_WAY": "2",
        "HBM_COSIM_RTL_MODE": "2",
        "HBM_COSIM_TIER_B": "1",
        "HBM_COSIM_CODEC_ID": "0",
        "HBM_COSIM_DATA_BIN": str(WEIGHTS_BIN),
        "HBM_COSIM_TRACE_OUT": str(trace_gemv),
        "HBM_COSIM_TRACE_PC": "0",
        "HBM_COSIM_TRACE_MAX_EVENTS": "1024",
    })
    rc, out, err = run_accelsim(cosim_env)
    assert rc == 0, f"Stage-1 dlopen compressed run failed (rc={rc}): {err[-500:]}"
    cyc_rtl = parse_cycles(out)
    assert "[HBM_COSIM] STAGE-1 RTL ACTIVE" in err
    assert "[HBM_COSIM_STATS]" in err
    stats_line = [ln for ln in err.splitlines() if "[HBM_COSIM_STATS]" in ln][-1]
    n_ev = sum(1 for _ in trace_gemv.open())
    print(f"[TEST 2: Stage-1 dlopen Compressed] cycles={cyc_rtl}, logged_events={n_ev}")
    print(f"  {stats_line}")
    assert n_ev > 10, f"Expected logged Accel-Sim memory events, got {n_ev}"

    # 3) Stage-1 dlopen() Pass-Through mode=2'b00 check (codec_clk_en=0, eff_burst_ratio=1.0)
    trace_pt = trace_dir / "mode00_passthrough_events.jsonl"
    pt_env = {
        "HBM_COMP_ENABLE": "1",
        "HBM_COMP_MODE": "2",
        "HBM_COMP_PLACEMENT": "0",
        "HBM_COMP_REGIME": "1",
        "HBM_COMP_RATIO": "1.0",
        "HBM_COMP_FCTRL_GHZ": "1.20",
        "HBM_COMP_N_MEM": "2",
        "HBM_COMP_DRAM_GHZ": "3.106",
        "HBM_COMP_CORE_GHZ": "1.980",
        "HBM_COSIM_SO": str(MOCK_SO),
        "HBM_COSIM_N_WAY": "2",
        "HBM_COSIM_RTL_MODE": "0",
        "HBM_COSIM_PT_ALL": "1",
        "HBM_COSIM_TRACE_OUT": str(trace_pt),
        "HBM_COSIM_TRACE_PC": "0",
        "HBM_COSIM_TRACE_MAX_EVENTS": "512",
    }
    rc, out, err = run_accelsim(pt_env)
    assert rc == 0, f"Stage-1 dlopen Pass-Through run failed (rc={rc}): {err[-500:]}"
    cyc_pt = parse_cycles(out)
    pt_stats = [ln for ln in err.splitlines() if "[HBM_COSIM_STATS]" in ln][-1]
    print(f"[TEST 3: Stage-1 dlopen Pass-Through] cycles={cyc_pt}")
    print(f"  {pt_stats}")
    assert "avg_ctrl_cyc=1.00" in pt_stats and "eff_burst_ratio=1.0000" in pt_stats
    # Assert every logged PT event had clk_en=0 and pt=1
    pt_events = [json.loads(ln) for ln in trace_pt.open() if ln.strip()]
    assert len(pt_events) > 10
    assert all(e["clk_en"] == 0 and e["pt"] == 1 for e in pt_events)

    # 4) Test feeding real Accel-Sim event trace into Stage-2 stimulus generator
    p2 = subprocess.run(
        [
            sys.executable,
            str(COSIM_DIR / "stage2_gpu_stimulus_gen.py"),
            "--out-dir", str(COSIM_DIR / "smoke_stage2_from_accelsim"),
            "--accelsim-trace-dir", str(trace_dir),
            "--phases", "gpu_gemv_bf16", "mode00_passthrough",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    print("[TEST 4: Stage-2 Accel-Sim -> Pin Stimulus Integration]")
    print(p2.stdout.strip())
    assert "src=accelsim_real_trace" in p2.stdout
    print("\nALL 4 STAGE-1 & STAGE-2 CO-SIM PLUMBING TESTS PASSED (0 regressions)!")


if __name__ == "__main__":
    main()
