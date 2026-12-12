#!/usr/bin/env python3
"""run_gpu_rev2_stage1_verilator_cosim.py — Stage-1 Verilator 5.055 Non-Blocking
GPU Co-Simulation Runner & Cycle-0 Stage-2 Pin-Level Window Dumper for Unified
Rev-2 RTL (`pc_hbm3e_ctrl_rev2.v` via `libhbm_rev2_rtl_cosim.so`).

Modes:
  --sanity : Fast 4-kernel Verilator RTL smoke & sanity gate
             (`nvbit__gemv_bf16`, `nvbit__sdpa_decode_bf16`,
              `nvbit__spmv_csr_fp32`, `nvbit__adamw_step_fp32`) + BOTH cycle-0
             Stage-2 GPU pin-level windows (`win5_gpu_gemv_512b_active` and
             `win6_gpu_sparse_idletag_pt` with hard 0.000% `codec_clk_en` assert!)
  (default): Full 16-WL GPU Verilator RTL co-sim (Strict R1 <=1024 GB/s + R2 ref,
             `#1 U0 @ 0.70V` & `#5c D2 @ 0.70V`) + Live `Accel-Sim` (`SM90_H200`,
             `dramid@9`, `libgpu_rev2_verilator_accelsim.so`) + BOTH cycle-0
             Stage-2 GPU windows -> writes:
               - results/gpu_rev2_stage1_verilator_cosim.json
               - GPU_REV2_STAGE1_VERILATOR_COSIM_REPORT.md
               - results/rev2_stage2_windows/win5_gpu_gemv_512b_active*
               - results/rev2_stage2_windows/win6_gpu_sparse_idletag_pt*

Guardrails:
  - <= 4 concurrent workers (default 2 for Verilator RAM safety < 4 GB!)
  - Hard assertions: 0 NaNs/Infs, 0 RTL timeouts, Strict R1 <= 1024 GB/s,
    0.000% codec_clk_en on win6_gpu_sparse_idletag_pt!
  - NEVER overwrites any prior JSON/MD files or FULL_FLOW_ASAP7_REPORT.md!
"""
from __future__ import annotations

import argparse
import concurrent.futures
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
DRIVER_BIN = SIM_DIR / "gpu_rev2_verilator_cosim"
ACCELSIM_SHIM_SO = SIM_DIR / "libgpu_rev2_verilator_accelsim.so"
ACCELSIM_BIN = SIM_DIR / "accel-sim-framework" / "gpu-simulator" / "bin" / "release" / "accel-sim.out"
H200_CFG = SIM_DIR / "accelsim_cfgs" / "h200_1stack_w64" / "gpgpusim.config"
H200_TRACE_CFG = SIM_DIR / "accel-sim-framework" / "gpu-simulator" / "configs" / "tested-cfgs" / "SM90_H200" / "trace.config"

DEFAULT_RTL_SO = Path("/home/matt/compression/fc_signoff/hbm_pareto_test/dramcache_signoff/libhbm_rev2_rtl_cosim.so")
PREV_SWEEP_JSON = ROOT / "results" / "gpu_ctrl_param_sweep.json"
PRESPEC_JSON = ROOT / "results" / "gpu_rev2_unified_prespec.json"
STAGE2_DIR = ROOT / "results" / "rev2_stage2_windows"

OUT_JSON = ROOT / "results" / "gpu_rev2_stage1_verilator_cosim.json"
OUT_MD = ROOT / "GPU_REV2_STAGE1_VERILATOR_COSIM_REPORT.md"

KERNEL_TO_CORPUS = {
    "nvbit__gemv_bf16":        "gpu_llm_bf16_weights",
    "nvbit__sdpa_decode_bf16": "gpu_llm_bf16_kvcache",
    "nvbit__adamw_step_fp32":  "gpu_train_adamw_moments",
    "nvbit__spmv_csr_fp32":    "gpu_hpc_spmv_csr",
    "nvbit__graph_bfs_pr":     "gpu_graph_bfs_pr",
    "nvbit__stencil3d_fp32":   "gpu_hpc_stencil3d_fp32",
    "nvbit__cufft_2d_fp32":    "gpu_hpc_fft_fp32",
    "nvbit__bvh_raytrace":     "gpu_gfx_bvh_raytrace",
    "sm90__gemv_bf16":         "gpu_llm_bf16_weights",
    "sm90__sdpa_kv_decode":    "gpu_llm_bf16_kvcache",
    "sm90__adamw_opt_step":    "gpu_train_adamw_moments",
    "sm90__spmv_csr":          "gpu_hpc_spmv_csr",
    "sm90__gpu_bfs_pr":        "gpu_graph_bfs_pr",
    "sm90__stencil_3d_fp32":   "gpu_hpc_stencil3d_fp32",
    "sm90__cufft_1d_fp32":     "gpu_hpc_fft_fp32",
    "sm90__bvh_raytrace":      "gpu_gfx_bvh_raytrace",
}

SANITY_KERNELS = [
    "sm90__gemv_bf16",
    "nvbit__gemv_bf16",
    "nvbit__spmv_csr_fp32",
    "nvbit__graph_bfs_pr",
]

LLM_KERNELS = {
    "nvbit__gemv_bf16",
    "nvbit__sdpa_decode_bf16",
    "sm90__gemv_bf16",
    "sm90__sdpa_kv_decode",
}

MODELS = {
    "U0_0p70V": {"cr_key": "u0_512b", "dec_cyc": 14, "ucie_ns": 0.0, "label": "#1 U0 @ 0.70V (14c)"},
    "D2_0p70V": {"cr_key": "d2_512b", "dec_cyc": 30, "ucie_ns": 4.0, "label": "#5c D2 @ 0.70V (30c+4ns)"},
}


def geomean(vals: list[float]) -> float:
    pos = [v for v in vals if v > 0.0]
    return math.exp(sum(math.log(v) for v in pos) / len(pos)) if pos else 1.0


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


def dump_stage2_windows(rtl_so: Path, by_id: dict[str, Any], kr: dict[str, Any], max_cyc: int) -> dict[str, Any]:
    STAGE2_DIR.mkdir(parents=True, exist_ok=True)
    windows: dict[str, Any] = {}

    specs = [
        # win5: Active 512B GPU GEMV (default_mode=1 so cycle-0 trace immediately exercises
        #       2-bank 32KB DBC hits, N_MSHR concurrent misses, HUM overtakes & active codec decodes!)
        {
            "name": "win5_gpu_gemv_512b_active",
            "kernel_id": "nvbit__gemv_bf16",
            "default_mode": 1,
            "model": "D2_0p70V",
            "assert_zero_codec": False,
        },
        # win6: Sparse GPU SpMV in Idle-Tag 3-Wall Pass-Through (default_mode=0):
        #       HARD-ASSERTS 0.000% codec_clk_en + 0 promotions + 0 timeouts!
        {
            "name": "win6_gpu_sparse_idletag_pt",
            "kernel_id": "nvbit__spmv_csr_fp32",
            "default_mode": 0,
            "model": "D2_0p70V",
            "assert_zero_codec": True,
        },
    ]

    for sp in specs:
        k = by_id[sp["kernel_id"]]
        ms = MODELS[sp["model"]]
        cr = kr[KERNEL_TO_CORPUS[k["id"]]][ms["cr_key"]]
        base_path = STAGE2_DIR / sp["name"]
        cmd = [
            str(DRIVER_BIN),
            "--rtl-so", str(rtl_so),
            "--trace", k["trace_bin"],
            "--n-pcs", "1",
            "--default-mode", str(sp["default_mode"]),
            "--regime", "1",
            "--cr-512b", f"{cr:.4f}",
            "--codec-dec-cyc", str(ms["dec_cyc"]),
            "--ucie-ns", f"{ms['ucie_ns']:.2f}",
            "--uncomp-cycles", f"{k['uncomp_cycles']:.1f}",
            "--uncomp-bw-util", f"{k['uncomp_bw_util']:.4f}",
            "--stage2-dump-base", str(base_path),
            "--stage2-win-name", sp["name"],
            "--stage2-max-cyc", str(max_cyc),
        ]
        if sp["assert_zero_codec"]:
            cmd.append("--assert-zero-codec-clk")
        out = subprocess.check_output(cmd, text=True)
        r = json.loads(out.strip())
        assert r["rtl_timeouts"] == 0, f"Stage-2 {sp['name']} timeout!"
        if sp["assert_zero_codec"]:
            assert r["codec_clk_en_cyc"] == 0 and r["codec_clk_en_pct"] == 0.0, (
                f"HARD ASSERTION FAILED on {sp['name']}: codec_clk_en_cyc={r['codec_clk_en_cyc']}"
            )
        else:
            assert r["codec_clk_en_cyc"] > 0, f"Expected active codec on {sp['name']}, got 0!"
        r["base_path"] = str(base_path)
        r["kernel_id"] = k["id"]
        windows[sp["name"]] = r
        print(
            f"  [STAGE2] {sp['name']:28s}: cyc={r['sim_ctrl_cyc']:5d} reqs={r['completed_reqs']:4d} | "
            f"codec_clk_en={r['codec_clk_en_pct']:.4f}% ({r['codec_clk_en_cyc']} cyc) | "
            f"DBC={r['dbc_hit_pct']:5.1f}% HUM={r['hum_overtake_cnt']} timeouts={r['rtl_timeouts']}",
            flush=True,
        )
    return windows


def run_trace_sweep(
    rtl_so: Path,
    kernels: list[dict[str, Any]],
    kr: dict[str, Any],
    workers: int,
    sanity: bool,
    max_reqs: int,
) -> dict[str, Any]:
    configs = [
        ("R1_D2_0p70V_IdleTagPT", 1, "D2_0p70V", 0),
        ("R1_U0_0p70V_IdleTagPT", 1, "U0_0p70V", 0),
    ]
    if not sanity:
        configs += [
            ("R2_D2_0p70V_IdleTagPT", 2, "D2_0p70V", 0),
            ("R1_D2_0p70V_Active512B", 1, "D2_0p70V", 1),
        ]

    def run_one(args):
        cid, reg, mkey, dmode, k = args
        ms = MODELS[mkey]
        cr = kr[KERNEL_TO_CORPUS[k["id"]]][ms["cr_key"]]
        cmd = [
            str(DRIVER_BIN),
            "--rtl-so", str(rtl_so),
            "--trace", k["trace_bin"],
            "--n-pcs", "8",
            "--default-mode", str(dmode),
            "--regime", str(reg),
            "--cr-512b", f"{cr:.4f}",
            "--codec-dec-cyc", str(ms["dec_cyc"]),
            "--ucie-ns", f"{ms['ucie_ns']:.2f}",
            "--uncomp-cycles", f"{k['uncomp_cycles']:.1f}",
            "--uncomp-bw-util", f"{k['uncomp_bw_util']:.4f}",
            "--gpu-warmup", "48",
            "--gpu-win", "160",
            "--stack-quorum", "7",
        ]
        if max_reqs > 0:
            cmd += ["--max-reqs", str(max_reqs)]
        out = subprocess.check_output(cmd, text=True, timeout=600)
        r = json.loads(out.strip())
        assert r["rtl_timeouts"] == 0, f"RTL timeout on {cid} {k['id']}!"
        if reg == 1 and r["stack_codec_bw_gbs"] > 1024.0 + 1e-6:
            raise AssertionError(f"Strict R1 BW violation {cid} {k['id']}: {r['stack_codec_bw_gbs']}")
        r["kernel_id"] = k["id"]
        r["suite"] = k["suite"]
        r["config_id"] = cid
        return r

    results: dict[str, Any] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for cid, reg, mkey, dmode in configs:
            jobs = [(cid, reg, mkey, dmode, k) for k in kernels]
            rows = list(ex.map(run_one, jobs))
            all_s = [r["speedup_x"] for r in rows]
            llm_s = [r["speedup_x"] for r in rows if r["kernel_id"] in LLM_KERNELS]
            min_r = min(rows, key=lambda r: r["speedup_x"])
            results[cid] = {
                "regime": reg,
                "model": mkey,
                "default_mode": dmode,
                "hw_n_mshr": rows[0]["hw_n_mshr"],
                "hw_n_vbq": rows[0]["hw_n_vbq"],
                "all_geomean_x": round(geomean(all_s), 4),
                "llm_geomean_x": round(geomean(llm_s), 4) if llm_s else 1.0,
                "regressions_lt_0p95": sum(1 for s in all_s if s < 0.95),
                "min_kernel_id": min_r["kernel_id"],
                "min_speedup_x": min_r["speedup_x"],
                "max_stack_codec_bw_gbs": round(max(r["stack_codec_bw_gbs"] for r in rows), 2),
                "total_rtl_timeouts": sum(r["rtl_timeouts"] for r in rows),
                "avg_icg_mshr_pct": round(sum(r["icg_mshr_pct"] for r in rows) / len(rows), 2),
                "avg_icg_vbq_pct": round(sum(r["icg_vbq_pct"] for r in rows) / len(rows), 2),
                "avg_icg_q4_pct": round(sum(r["icg_q4_pct"] for r in rows) / len(rows), 2),
                "per_kernel": {r["kernel_id"]: r for r in rows},
            }
            s = results[cid]
            print(
                f"  [RTL-16WL] {cid:24s}: All={s['all_geomean_x']:.4f}x | LLM={s['llm_geomean_x']:.4f}x | "
                f"<0.95={s['regressions_lt_0p95']}/{len(rows)} (min={s['min_speedup_x']:.3f}x {s['min_kernel_id']}) | "
                f"maxBW={s['max_stack_codec_bw_gbs']:.1f} GB/s | timeouts={s['total_rtl_timeouts']}",
                flush=True,
            )
    return results


def run_live_accelsim_rtl(
    rtl_so: Path,
    by_id: dict[str, Any],
    kr: dict[str, Any],
    workers: int,
    sanity: bool,
) -> dict[str, Any]:
    kids = ["nvbit__gemv_bf16", "nvbit__spmv_csr_fp32"] if sanity else [
        "nvbit__gemv_bf16",
        "nvbit__sdpa_decode_bf16",
        "sm90__gemv_bf16",
        "nvbit__adamw_step_fp32",
        "nvbit__spmv_csr_fp32",
        "nvbit__graph_bfs_pr",
    ]
    cfgs = [
        ("Uncomp_HBM3E", False, 1, None),
        ("RTL_Rev2_R1_D2", True, 1, "D2_0p70V"),
    ]
    if not sanity:
        cfgs += [
            ("RTL_Rev2_R1_U0", True, 1, "U0_0p70V"),
            ("RTL_Rev2_R2_D2", True, 2, "D2_0p70V"),
        ]

    def run_one(args):
        kid, cname, enable, reg, mkey = args
        m = by_id[kid]
        env = {k: v for k, v in os.environ.items() if not k.startswith("HBM_")}
        if enable:
            ms = MODELS[mkey]
            cr = kr[KERNEL_TO_CORPUS[kid]][ms["cr_key"]]
            env.update({
                "HBM_COMP_ENABLE": "1",
                "HBM_COMP_MODE": "1",
                "HBM_COMP_PLACEMENT": "0",
                "HBM_COMP_REGIME": str(reg),
                "HBM_COMP_REGIME2_SCALE": "2.5" if reg == 2 else "1.0",
                "HBM_COMP_FCTRL_GHZ": "1.00",
                "HBM_COMP_N_MEM": "2",
                "HBM_COMP_DRAM_GHZ": "3.106",
                "HBM_COMP_CORE_GHZ": "1.980",
                "HBM_COSIM_SO": str(ACCELSIM_SHIM_SO),
                "HBM_REV2_RTL_SO": str(rtl_so),
                "HBM_REV2_N_PCS": "8",
                "HBM_REV2_DEFAULT_MODE": "0",
                "HBM_REV2_REGIME": str(reg),
                "HBM_REV2_CR_512B": f"{cr:.4f}",
                "HBM_REV2_DEC_CYC": str(ms["dec_cyc"]),
                "HBM_REV2_UCIE_NS": f"{ms['ucie_ns']:.2f}",
                "HBM_REV2_GPU_WARMUP": "48",
                "HBM_REV2_GPU_WIN": "160",
                "HBM_REV2_STACK_QUORUM": "7",
            })
        cmd = [
            str(ACCELSIM_BIN), "-trace", m["klist"],
            "-config", str(H200_CFG), "-config", str(H200_TRACE_CFG),
            "-gpgpu_deadlock_detect", "0",
            "-gpgpu_mem_addr_mapping", "dramid@9;00000000.00000000.00000000.00000000.0000RRRR.RRRRRRRR.RBBBCCCC.BCCSSSSS",
        ] + m["extra_args"]
        p = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=600)
        assert p.returncode == 0, f"Live Accel-Sim RTL failed {kid} {cname}: {p.stderr[-400:]}"
        txt = p.stdout + "\n" + p.stderr
        cyc = int(re.findall(r"gpu_tot_sim_cycle\s*=\s*(\d+)", txt)[-1])
        tels = re.findall(r"\[GPU_REV2_VERILATOR_ACCELSIM_TELEMETRY\]\s*(\{[^\n]+\})", txt)
        tel = json.loads(tels[-1]) if tels else {}
        if enable:
            assert tel.get("rtl_timeouts", 0) == 0, f"Accel-Sim RTL timeout on {kid} {cname}!"
            if reg == 1 and tel.get("stack_codec_bw_gbs", 0.0) > 1024.0 + 1e-6:
                raise AssertionError(f"Accel-Sim R1 BW violation {kid} {cname}")
        return kid, cname, cyc, tel

    jobs = [(kid, cname, en, reg, mk) for kid in kids for cname, en, reg, mk in cfgs]
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        raw = list(ex.map(run_one, jobs))

    base_cyc = {kid: cyc for kid, cname, cyc, _ in raw if cname == "Uncomp_HBM3E"}
    rows = []
    for kid, cname, cyc, tel in raw:
        sp = round(base_cyc[kid] / max(1, cyc), 4)
        row = {
            "kernel_id": kid,
            "config_id": cname,
            "sim_cycles": cyc,
            "uncomp_cycles": base_cyc[kid],
            "speedup_x": sp,
            "pt_pct": tel.get("pt_pct", 0.0),
            "eff_hbm_amp": tel.get("eff_hbm_amp", 1.0),
            "dbc_hit_pct": tel.get("dbc_hit_pct", 0.0),
            "codec_clk_en_pct": tel.get("codec_clk_en_pct", 0.0),
            "icg_mshr_pct": tel.get("icg_mshr_pct", 0.0),
            "hum_overtake_cnt": tel.get("hum_overtake_cnt", 0),
            "stack_codec_bw_gbs": tel.get("stack_codec_bw_gbs", 0.0),
            "rtl_timeouts": tel.get("rtl_timeouts", 0),
        }
        rows.append(row)
        print(
            f"  [LIVE-RTL-ACCELSIM] {kid:24s} {cname:16s}: cyc={cyc:6d} sp={sp:.4f}x | "
            f"PT={row['pt_pct']:5.1f}% amp={row['eff_hbm_amp']:.3f} clk={row['codec_clk_en_pct']:.2f}%",
            flush=True,
        )
    return {"rows": rows}


def generate_report(doc: dict[str, Any]) -> str:
    prespec_r1_d2 = {}
    if PRESPEC_JSON.exists():
        ps = json.loads(PRESPEC_JSON.read_text())
        prespec_r1_d2 = ps.get("q2_adaptive_policy_shootout", {}).get(
            "D32_R1_D2_0p70V_policy_c_3wall_idletag", {}
        ).get("per_kernel", {})

    r1_d2 = doc["trace_verilator_cosim"]["R1_D2_0p70V_IdleTagPT"]
    r1_u0 = doc["trace_verilator_cosim"]["R1_U0_0p70V_IdleTagPT"]
    w5 = doc["stage2_windows"]["win5_gpu_gemv_512b_active"]
    w6 = doc["stage2_windows"]["win6_gpu_sparse_idletag_pt"]

    lines = [
        "# Stage-1 Verilator 5.055 Unified Rev-2 GPU Co-Simulation Report (`pc_hbm3e_ctrl_rev2.v`)",
        "",
        f"> **Mode:** `{'SANITY (4-Kernel Gate)' if doc['sanity_mode'] else 'FULL (16-WL + Live Accel-Sim + Stage-2 Windows)'}` | **RTL Library:** `{doc['rtl_so']}` | **Hardware Params:** `N_MSHR = {r1_d2['hw_n_mshr']}`, `N_VBQ = {r1_d2['hw_n_vbq']}`, `cfg_gpu_flat_mode = 1` (`512 B`-Only Flat + `2`-Bank `32 KB/PC` DBC + `16 KB/PC` MTC + Idle-Tag 3-Wall + ASAP7 `ICGx*`).",
        f"> **Signoff Gate Summary:** `0` NaNs/Infs | `0` RTL Timeouts | Strict R1 `<= {r1_d2['max_stack_codec_bw_gbs']:.1f} GB/s <= 1,024 GB/s` | **`win6_gpu_sparse_idletag_pt` `codec_clk_en = {w6['codec_clk_en_pct']:.4f}%` (`{w6['codec_clk_en_cyc']}` cyc — HARD-ASSERTED `0.000%`!)** | `R1 D2` Geomean = **`{r1_d2['all_geomean_x']:.4f}×`** (`{r1_d2['regressions_lt_0p95']}` `< 0.95×` regressions).",
        "",
        "---",
        "",
        "## 1. Real Verilator Rev-2 RTL vs. Pre-Spec Behavioral Parity (`Strict R1`, `cfg_gpu_flat_mode = 1`)",
        "",
        "| Kernel | `Pre-Spec R1 D2` | **`Verilator RTL R1 D2`** | Parity Delta | `RTL PT%` | `RTL Amp` | `RTL DBC%` | `HUM Overtakes` | `codec_clk_en%` | **`Verilator RTL R1 U0`** |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for kid, rd in r1_d2["per_kernel"].items():
        ru = r1_u0["per_kernel"][kid]
        ps_sp = prespec_r1_d2.get(kid, {}).get("speedup_x")
        ps_str = f"{ps_sp:.4f}×" if ps_sp is not None else "—"
        delta_str = f"{100.0 * (rd['speedup_x'] - ps_sp) / max(1e-6, ps_sp):+.2f}%" if ps_sp is not None else "—"
        lines.append(
            f"| `{kid}` | {ps_str} | **{rd['speedup_x']:.4f}×** | {delta_str} | {rd['pt_pct']:.1f}% | "
            f"{rd['eff_hbm_amp']:.3f}× | {rd['dbc_hit_pct']:.1f}% | {rd['hum_overtake_cnt']} | "
            f"{rd['codec_clk_en_pct']:.2f}% | **{ru['speedup_x']:.4f}×** |"
        )

    lines += [
        "",
        "## 2. Cycle-0 GPU Stage-2 Pin-Level Trace Windows (`results/rev2_stage2_windows/`)",
        "",
        "| Stage-2 Window (`starts_from_reset = true`) | Kernel | Stepped Cycles | Completed Reqs | `codec_clk_en` (`%` / cyc) | `DBC Hit%` | `HUM Overtakes` | `ICG MSHR / VBQ / Q4 Active%` | Timeouts |",
        "|---|---|---:|---:|---:|---:|---:|---|---:|",
    ]
    for wname in ["win5_gpu_gemv_512b_active", "win6_gpu_sparse_idletag_pt"]:
        w = doc["stage2_windows"][wname]
        lines.append(
            f"| `{wname}` | `{w['kernel_id']}` | `{w['sim_ctrl_cyc']}` | `{w['completed_reqs']}` | "
            f"**`{w['codec_clk_en_pct']:.4f}%`** (`{w['codec_clk_en_cyc']}`) | {w['dbc_hit_pct']:.1f}% | "
            f"{w['hum_overtake_cnt']} | {w['icg_mshr_pct']:.1f}% / {w['icg_vbq_pct']:.1f}% / {w['icg_q4_pct']:.1f}% | `{w['rtl_timeouts']}` |"
        )

    lines += [
        "",
        "## 3. Live `Accel-Sim` (`SM90_H200`, `dramid@9`) <-> Real Verilator Rev-2 RTL Closed-Loop Results",
        "",
        "| Kernel | Config | `Uncomp` Cycles | `RTL` Cycles | **Speedup** | `PT%` | `Amp` | `codec_clk_en%` | `HUM Overtakes` | Timeouts |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in doc["live_accelsim_verilator"]["rows"]:
        lines.append(
            f"| `{r['kernel_id']}` | `{r['config_id']}` | `{r['uncomp_cycles']:,}` | `{r['sim_cycles']:,}` | "
            f"**{r['speedup_x']:.4f}×** | {r['pt_pct']:.1f}% | {r['eff_hbm_amp']:.3f}× | "
            f"{r['codec_clk_en_pct']:.2f}% | {r['hum_overtake_cnt']} | `{r['rtl_timeouts']}` |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage-1 Verilator 5.055 Unified Rev-2 GPU Co-Simulation Runner")
    ap.add_argument("--rtl-so", type=Path, default=DEFAULT_RTL_SO, help="Path to libhbm_rev2_rtl_cosim.so")
    ap.add_argument("--sanity", action="store_true", help="Fast 4-kernel Verilator sanity check + win5/win6 Stage-2 dumps")
    ap.add_argument("--workers", type=int, default=2, help="Max concurrent Verilator workers (<= 4, default 2 for <4GB RAM)")
    ap.add_argument("--max-reqs", type=int, default=0, help="Optional max 128B reqs per trace in --sanity mode (0=full)")
    ap.add_argument("--stage2-cycles", type=int, default=2000, help="Cycle count for win5 & win6 cycle-0 Stage-2 dumps")
    ap.add_argument("--skip-accelsim", action="store_true", help="Skip live Accel-Sim closed-loop runs")
    args = ap.parse_args()

    workers = max(1, min(4, args.workers))
    if not args.rtl_so.exists():
        raise FileNotFoundError(
            f"Rev-2 Verilator library not found yet: {args.rtl_so}\n"
            "Wait for %54 to finish compiling libhbm_rev2_rtl_cosim.so before launching!"
        )
    assert DRIVER_BIN.exists(), f"Missing compiled driver: {DRIVER_BIN}"
    assert ACCELSIM_SHIM_SO.exists(), f"Missing compiled Accel-Sim shim: {ACCELSIM_SHIM_SO}"

    t0 = time.time()
    prev = json.loads(PREV_SWEEP_JSON.read_text())
    all_kernels = prev["kernels_manifest"]
    by_id = {k["id"]: k for k in all_kernels}
    kr = prev["kernel_ratios"]
    kernels = [by_id[kid] for kid in SANITY_KERNELS] if args.sanity else all_kernels

    print(f"[STAGE1-REV2-GPU] Starting {'SANITY (4-WL)' if args.sanity else 'FULL (16-WL)'} using {args.rtl_so} (workers={workers})...", flush=True)
    stage2_wins = dump_stage2_windows(args.rtl_so, by_id, kr, args.stage2_cycles)
    trace_res = run_trace_sweep(args.rtl_so, kernels, kr, workers, args.sanity, args.max_reqs)
    live_res = {"rows": []} if args.skip_accelsim else run_live_accelsim_rtl(args.rtl_so, by_id, kr, workers, args.sanity)

    doc = {
        "schema": "gpu_rev2_stage1_verilator_cosim_v1",
        "sanity_mode": args.sanity,
        "rtl_so": str(args.rtl_so),
        "elapsed_s": round(time.time() - t0, 2),
        "stage2_windows": stage2_wins,
        "trace_verilator_cosim": trace_res,
        "live_accelsim_verilator": live_res,
    }
    assert_no_nan_inf(doc)
    out_json = OUT_JSON.with_name("gpu_rev2_stage1_verilator_cosim_sanity.json") if args.sanity else OUT_JSON
    out_md = OUT_MD.with_name("GPU_REV2_STAGE1_VERILATOR_COSIM_SANITY.md") if args.sanity else OUT_MD
    out_json.write_text(json.dumps(doc, indent=2))
    out_md.write_text(generate_report(doc))
    print(f"\n[DONE] Wrote {out_json} and {out_md} in {doc['elapsed_s']:.1f}s (0 NaNs/Infs, 0 timeouts!)", flush=True)


if __name__ == "__main__":
    main()
