#!/usr/bin/env python3
"""Stage-2 ARCH-DRIVEN 8/8 Pin-Level Trace Replay (12,227 Real Workload Cycles!)
through FINAL 100.00% Real 3D .spef SDF-GLS + Mandatory noisy_clk_io + 16 Real SDF-VCDs for %57!

Replays ALL 8/8 arch-driven windows from %39 (/home/matt/compression/cosim_stage2_traces/arch_driven/):
  gpu_gemv_bf16 (1500c), gpu_sdpa_kv (1454c), gpu_adamw (1646c), gpu_spmv (1585c),
  gpu_mode00_pt (1562c), cpu_gapbs_bfs (1494c), cpu_duckdb (1659c), cpu_mode00_pt (1327c)

Reuses the pre-compiled FINAL K=32 zsmalloc pc_hbm3e_ctrl_cap_bw (25,262 SDF cells, 4,473 flops) +
BUG-07-fixed BSIM4 SRAM + BUG-06-matched arbiter binaries across all 4 mandatory corners:
  1. 0.70V TT @ 1.20 GHz (+ VCD_OUT -> arch_driven/<wl>/sdf_gls_ctrl_k32_0p70v_tt_1p20ghz.vcd)
  2. 0.50V TT @ 0.342 GHz (+ VCD_OUT -> arch_driven/<wl>/sdf_gls_ctrl_k32_0p50v_tt_0p342ghz.vcd)
  3. 0.77V FF Hold @ 1.20 GHz (-Tmin)
  4. 0.70V TT @ 1.20 GHz noisy_clk_io (PLL +-15ps jitter, +-20ps DCD, 6-grp [305,455]ps I/O, [80/40]ps out monitor)
"""
from __future__ import annotations

import json
import re
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

GLS = Path("/home/matt/compression/fc_signoff/hbm_pareto_gls")
ARCH_ROOT = Path("/home/matt/compression/cosim_stage2_traces/arch_driven")
WK = GLS / "stage2_cosim_sdf_work"
VV = "/home/matt/.local/oss-cad-suite/bin/vvp"

WINDOWS = [
    "gpu_gemv_bf16",
    "gpu_sdpa_kv",
    "gpu_adamw",
    "gpu_spmv",
    "gpu_mode00_pt",
    "cpu_gapbs_bfs",
    "cpu_duckdb",
    "cpu_mode00_pt",
]

CORNERS = [
    {"name": "0p70v_tt_1p20ghz",             "fq": 1.200, "cts": 0.232, "sram": 0.147, "arb": 0.080, "dump_vcd": True,  "noisy": False},
    {"name": "0p50v_tt_0p342ghz",            "fq": 0.342, "cts": 0.363, "sram": 0.546, "arb": 0.140, "dump_vcd": True,  "noisy": False},
    {"name": "ff_hold_1p20ghz",              "fq": 1.200, "cts": 0.184, "sram": 0.125, "arb": 0.065, "dump_vcd": False, "noisy": False},
    {"name": "0p70v_tt_1p20ghz_noisy_clk_io","fq": 1.200, "cts": 0.232, "sram": 0.147, "arb": 0.080, "dump_vcd": False, "noisy": True},
]


def main() -> None:
    manifest = json.loads((ARCH_ROOT / "arch_driven_stage2_manifest.json").read_text())
    print(f"=== Stage-2 ARCH-DRIVEN 8/8 x 4 Corners = 32 Real 3D-SPEF SDF-GLS Replays ({manifest['total_verified_cycles']:,} cycles) ===", flush=True)

    def run_one(wl: str, c: dict) -> tuple[str, str, dict]:
        cn = c["name"]
        wdir = ARCH_ROOT / wl
        stim = wdir / "stimulus.hex"
        exp = wdir / "golden_expected.hex"
        ncyc = manifest["windows"][wl]["cycles"]
        bp = WK / f"sim_s2_{cn}"
        assert bp.exists(), f"Missing binary {bp}"
        args = [
            VV, str(bp),
            f"+STIM={stim}", f"+EXP={exp}", f"+NCYC={ncyc}",
            f"+CTS_MATCH_NS={c['cts']:.4f}", f"+SRAM_DELAY_NS={c['sram']:.4f}", f"+ARB_CQ_NS={c['arb']:.4f}",
        ]
        vcd_p = None
        if c["dump_vcd"]:
            vcd_p = wdir / f"sdf_gls_ctrl_k32_{cn}.vcd"
            args.append(f"+VCD_OUT={vcd_p}")
        t0 = time.perf_counter()
        p = subprocess.run(args, capture_output=True, text=True, timeout=300)
        dt = time.perf_counter() - t0
        out = p.stdout + "\n" + p.stderr
        (WK / f"arch_{wl}_{cn}.log").write_text(out)
        sdf_err = len(re.findall(r"SDF ERROR:", out))
        T = 1.0 / c["fq"]
        t_rst = 10.0 * T
        sv = hv = rv = 0
        for ln in out.splitlines():
            mt = re.search(r"Timing violation: \$(\w+) at ([0-9.]+)", ln)
            if mt and float(mt.group(2)) >= t_rst:
                kk = mt.group(1)
                if kk == "setup": sv += 1
                elif kk == "hold": hv += 1
                else: rv += 1
        ms = re.search(r"STAGE2_SDF_SUMMARY t0x=(\d+) cycles=(\d+) checked=(\d+) ctrl_mm=(\d+) data_mm=(\d+) xprop=(\d+)", out)
        mn = re.search(r"STAGE2_NOISY_METRICS per=\[([0-9.]+),([0-9.]+)\] hi=\[([0-9.]+),([0-9.]+)\] din=\[([0-9.]+),([0-9.]+)\] out_su=([0-9.]+) out_hd=([0-9.]+) v_out=(\d+)/(\d+)/(\d+)", out)
        r = {
            "workload": wl, "corner": cn, "freq_ghz": c["fq"], "sim_s": round(dt, 1),
            "sdf_errors": sdf_err, "setup_viols": sv, "hold_viols": hv, "rec_viols": rv,
            "t0_xboot": bool(int(ms.group(1))) if ms else False,
            "cycles": int(ms.group(2)) if ms else 0,
            "checked": int(ms.group(3)) if ms else 0,
            "ctrl_mismatches": int(ms.group(4)) if ms else -1,
            "data_mismatches": int(ms.group(5)) if ms else -1,
            "xprop_violations": int(ms.group(6)) if ms else -1,
        }
        if vcd_p and vcd_p.exists():
            r["vcd_path"] = str(vcd_p)
            r["vcd_mb"] = round(vcd_p.stat().st_size / 1e6, 2)
        if mn:
            r["noisy_metrics"] = {
                "period_range_ps": [float(mn.group(1)), float(mn.group(2))],
                "high_pulse_range_ps": [float(mn.group(3)), float(mn.group(4))],
                "input_arrival_range_ps": [float(mn.group(5)), float(mn.group(6))],
                "min_out_setup_ps": float(mn.group(7)),
                "min_out_hold_ps": float(mn.group(8)),
                "out_viols_su_hd_x": [int(mn.group(9)), int(mn.group(10)), int(mn.group(11))],
            }
        out_ok = (not c["noisy"]) or (bool(mn) and int(mn.group(9)) == 0 and int(mn.group(10)) == 0 and int(mn.group(11)) == 0)
        ok = (sdf_err == 0 and sv == 0 and hv == 0 and rv == 0 and r["t0_xboot"]
              and r["checked"] > 100 and r["ctrl_mismatches"] == 0 and r["data_mismatches"] == 0
              and r["xprop_violations"] == 0 and out_ok)
        r["status"] = "PASS" if ok else "FAIL"
        extra = f"vcd={r.get('vcd_mb',0):.1f}MB" if vcd_p else (f"out={r['noisy_metrics']['min_out_setup_ps']:.0f}/{r['noisy_metrics']['min_out_hold_ps']:.0f}ps v_out={r['noisy_metrics']['out_viols_su_hd_x']}" if mn else "")
        print(f"  [arch:{wl:14s}:{cn:30s}] {r['status']:4s} cyc={r['cycles']:4d} mm={r['ctrl_mismatches']}/{r['data_mismatches']} x={r['xprop_violations']} V={sv}/{hv}/{rv} {extra} ({dt:.1f}s)", flush=True)
        return wl, cn, r

    results = {wl: {} for wl in WINDOWS}
    jobs = [(wl, c) for wl in WINDOWS for c in CORNERS]
    with ThreadPoolExecutor(max_workers=4) as ex:
        for wl, cn, r in [f.result() for f in [ex.submit(run_one, w, c) for w, c in jobs]]:
            results[wl][cn] = r

    n_pass = sum(1 for w in results.values() for c in w.values() if c["status"] == "PASS")
    n_tot = len(jobs)
    vcds = []
    for wl in WINDOWS:
        for cn in ("0p70v_tt_1p20ghz", "0p50v_tt_0p342ghz"):
            if "vcd_path" in results[wl][cn]:
                vcds.append({"workload": wl, "corner": cn, "vcd_path": results[wl][cn]["vcd_path"], "vcd_mb": results[wl][cn]["vcd_mb"]})

    summary = {
        "schema": "stage2_arch_driven_sdf_gls_spotcheck_v1",
        "ctrl_revision": "FINAL_K32_ZSMALLOC_25262_CELLS_4473_FFS",
        "sram_revision": "BUG07_FIXED_BSIM4_TIMED",
        "total_cycles_per_corner": manifest["total_verified_cycles"],
        "total_passed": n_pass,
        "total_runs": n_tot,
        "vcd_manifest_for_57": vcds,
        "workloads": results,
    }
    out_p = GLS / "stage2_arch_driven_sdf_gls.json"
    out_p.write_text(json.dumps(summary, indent=2))
    print(f"\n=== STAGE-2 ARCH-DRIVEN SDF-GLS SPOT-CHECK: {n_pass}/{n_tot} PASS ({len(vcds)} VCDs) -> {out_p} ===", flush=True)


if __name__ == "__main__":
    main()
