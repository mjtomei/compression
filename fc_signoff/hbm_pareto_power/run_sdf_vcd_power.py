#!/usr/bin/env python3
"""Master End-to-End Runner for True Event-Driven Time-Based SDF-VCD Stimulus Power Analysis.
Executes:
  --step 1 : BSIM4 ngspice-42 Exp 2 + OpenSTA cross-validation on wg_w1_bitpar_p4_48x96_u60
  --step 2 : Real CPU & GPU memory-trace (incl. ReLU^2 act_z=86.8%) power on all 5 Pass-1 leaf macros
  --step 3 : Tri-Mode pc_hbm3e_ctrl_cap_bw (31,721 cells) P(t) & pJ/bit
  --step 4 : Full 43,511-cell hierarchical pc_bank_u0_cap_bw P(t) & 32-PC 1.0 TB/s rollup
  --step assemble : Build results/hbm_pareto_sdf_vcd_power.json + 4 PNGs + Report MD
  --step all : Run all steps end-to-end
"""
from __future__ import annotations
import argparse, subprocess, sys
from pathlib import Path

ROOT = Path("/home/matt/compression/fc_signoff/hbm_pareto_power")
TORCH_PY = "/home/matt/ai_detect_env/bin/python3"

def run(cmd: list[str]) -> None:
    print(f"\n>>> {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True)

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", default="all", choices=["1", "2", "3", "4", "assemble", "all"])
    args = ap.parse_args()

    # Ensure C++17 engine is compiled
    bin_p = ROOT / "vcd_timebased_power"
    src_p = ROOT / "vcd_timebased_power.cpp"
    if not bin_p.exists() or src_p.stat().st_mtime > bin_p.stat().st_mtime:
        run(["g++", "-O3", "-std=c++17", "-Wall", "-Wextra", "-o", str(bin_p), str(src_p)])

    if args.step in ("1", "all"):
        run([sys.executable, str(ROOT / "run_step1.py")])
    if args.step in ("2", "all"):
        if not (ROOT / "work_step2/vectors/all_pass1_vectors.json").exists():
            run([TORCH_PY, str(ROOT / "gen_real_trace_vectors.py")])
        run([sys.executable, str(ROOT / "run_step2.py")])
    if args.step in ("3", "all"):
        run([sys.executable, str(ROOT / "run_step3.py")])
    if args.step in ("4", "all"):
        run([sys.executable, str(ROOT / "run_step4.py")])
    if args.step in ("assemble", "all"):
        run([sys.executable, str(ROOT / "assemble_deliverables.py")])

if __name__ == "__main__":
    main()
