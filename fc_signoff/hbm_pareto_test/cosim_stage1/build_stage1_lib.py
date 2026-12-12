#!/usr/bin/env python3
"""Build Final Stage-1 Verilator 5.055 C Shared Library (`libhbm_final_rtl_cosim.so`),
benchmark >100K cyc/s across Regime 1 (N=1) and GPU Regime 2 (N=2 w/ %50 hardened
pc_hbm3e_nway_glue_n2), generate all 7 Real-Page Stage-2 $readmemh Trace Windows under
`/home/matt/compression/cosim_stage2_traces/<window>/{stimulus.hex,golden_expected.hex,meta.json}`,
and prove 0-cycle / 0-bit match & 0 X-prop by replaying ALL 7 windows directly on %50's
FINAL 2.89 MB post-route `pc_hbm3e_ctrl_cap_bw_routed.v` in 4-state `iverilog`!

Strictly obeys spark-424d cap: <= 4 build threads (`-j 4`), < 4 GB RAM, 0 GPU!
"""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
import time
from pathlib import Path

ROOT = Path("/home/matt/compression/fc_signoff/hbm_pareto_test")
C1_DIR = ROOT / "cosim_stage1"
RTL_DIR = C1_DIR / "rtl"
TRACE_ROOT = Path("/home/matt/compression/cosim_stage2_traces")
OBJ_DIR = C1_DIR / "obj_dir"
RPT_DIR = ROOT / "reports"
OBJ_DIR.mkdir(parents=True, exist_ok=True)

VERILATOR = "/home/matt/.local/oss-cad-suite/bin/verilator"
IVERILOG = "/home/matt/.local/oss-cad-suite/bin/iverilog"
VVP = "/home/matt/.local/oss-cad-suite/bin/vvp"

RTL_CTRL = Path("/home/matt/compression/hbm_phy_io_bank/rtl/pc_hbm3e_ctrl_cap_bw.v")
ROUTED_CTRL = ROOT / "netlists" / "pc_hbm3e_ctrl_cap_bw_routed.v"
ASAP7_LIB = ROOT / "netlists" / "asap7_slvt_behav.v"
GLUE_RTL = C1_DIR / "pc_hbm3e_nway_glue.v"
ARB_RTL = RTL_DIR / "pc_codec_lane_arbiter.v"
SUBSYS_RTL = RTL_DIR / "cosim_pc_subsys_top.v"
SRAM_SRCS = [
    RTL_DIR / "sram_mtc_9kb_6t.v",
    RTL_DIR / "sram_beatbuf_8kb_6t.v",
    RTL_DIR / "blk_avfs_canary_500.v",
]

WINDOWS = [
    ("gpu_gemv_bf16",      "/home/matt/compression/data/hbm_real_gpu_pages/gpu_llm_bf16_weights_test_4kb.bin",   "4KB GPU BF16 GEMV peak streaming"),
    ("gpu_sdpa_kv",        "/home/matt/compression/data/hbm_real_gpu_pages/gpu_llm_bf16_kvcache_test_4kb.bin",   "4KB GPU SDPA KV-cache + zsmalloc same-class in-place"),
    ("gpu_adamw",          "/home/matt/compression/data/hbm_real_gpu_pages/gpu_train_adamw_moments_test_4kb.bin","4KB GPU AdamW RMW + zsmalloc O(1) LIFO reuse"),
    ("gpu_spmv",           "/home/matt/compression/data/hbm_real_gpu_pages/gpu_hpc_spmv_csr_test_4kb.bin",       "512B GPU SpMV sparse CSR + idle bubbles"),
    ("cpu_gapbs_bfs",      "/home/matt/compression/data/hbm_real_gpu_pages/gpu_graph_bfs_pr_test_4kb.bin",       "512B CPU GAPBS-BFS 4-way MTC thrashing + BTT refill"),
    ("cpu_duckdb",         "/home/matt/compression/data/hbm_real_gpu_pages/gpu_llm_fp8_weights_kv_test_4kb.bin", "Mixed 4KB scan + 512B index lookup + idle bubbles"),
    ("mode00_passthrough", "/home/matt/compression/data/hbm_real_gpu_pages/gpu_gfx_gbuffer_rgba_z_test_4kb.bin", "Consumer Pass-Through (mode=00 & kill-switch, 32B-4KB, clk_en=0)"),
]


def build_shared_lib() -> dict:
    t0 = time.perf_counter()
    v_cmd = [
        VERILATOR,
        "--cc", "--build", "-j", "4",
        "-O2", "--output-split", "2000", "--x-assign", "0",
        "-Wno-WIDTH", "-Wno-UNUSED", "-Wno-UNOPTFLAT", "-Wno-PINMISSING", "-Wno-BLKSEQ",
        "-Wno-WIDTHTRUNC", "-Wno-WIDTHEXPAND", "-Wno-TIMESCALEMOD", "-Wno-MULTIDRIVEN", "-Wno-USEBEFOREDECL",
        "--top-module", "cosim_pc_subsys_top",
        "--Mdir", str(OBJ_DIR),
        "-CFLAGS", "-O2 -fPIC",
        str(RTL_CTRL), str(GLUE_RTL), str(ARB_RTL), *(str(s) for s in SRAM_SRCS), str(SUBSYS_RTL),
    ]
    p1 = subprocess.run(v_cmd, capture_output=True, text=True)
    if p1.returncode != 0:
        raise RuntimeError(f"Verilator build failed:\n{p1.stdout[-1500:]}\n{p1.stderr[-1500:]}")

    v_inc = "/home/matt/.local/oss-cad-suite/share/verilator/include"
    so_path = C1_DIR / "libhbm_final_rtl_cosim.so"
    obj_wrap = OBJ_DIR / "hbm3e_cosim_stage1.o"
    obj_v1 = OBJ_DIR / "verilated.o"
    obj_v2 = OBJ_DIR / "verilated_threads.o"
    for src_cpp, dst_o in [
        (C1_DIR / "hbm3e_cosim_stage1.cpp", obj_wrap),
        (Path(v_inc) / "verilated.cpp", obj_v1),
        (Path(v_inc) / "verilated_threads.cpp", obj_v2),
    ]:
        subprocess.run(
            ["g++", "-O2", "-fPIC", "-std=c++17", f"-I{C1_DIR}", f"-I{OBJ_DIR}", f"-I{v_inc}", f"-I{v_inc}/vltstd",
             "-c", str(src_cpp), "-o", str(dst_o)],
            check=True, capture_output=True, text=True,
        )

    lib_all = OBJ_DIR / "libVcosim_pc_subsys_top.a"
    subprocess.run(
        ["g++", "-shared", "-O2", "-fPIC", "-o", str(so_path),
         str(obj_wrap), str(obj_v1), str(obj_v2), "-Wl,--whole-archive", str(lib_all), "-Wl,--no-whole-archive",
         "-lpthread"],
        check=True, capture_output=True, text=True,
    )

    bench_bin = C1_DIR / "bench_and_gen_traces"
    subprocess.run(
        ["g++", "-O2", "-std=c++17", f"-I{C1_DIR}", str(C1_DIR / "bench_and_gen_traces.cpp"),
         f"-L{C1_DIR}", f"-Wl,-rpath,{C1_DIR}", "-lhbm_final_rtl_cosim", "-o", str(bench_bin)],
        check=True, capture_output=True, text=True,
    )
    t_build = time.perf_counter() - t0
    print(f"[BUILD] Built {so_path.name} ({so_path.stat().st_size/1024:.1f} KB) + bench_and_gen_traces in {t_build:.2f}s (<=4T)", flush=True)
    return {"so_path": str(so_path), "header_path": str(C1_DIR / "cosim_stage1_abi.h"), "so_bytes": so_path.stat().st_size, "build_s": round(t_build, 2), "threads": 4}


def run_bench_and_traces() -> dict:
    for wname, _, _ in WINDOWS:
        (TRACE_ROOT / wname).mkdir(parents=True, exist_ok=True)
    bench_bin = C1_DIR / "bench_and_gen_traces"
    p = subprocess.run([str(bench_bin), str(TRACE_ROOT)], check=True, capture_output=True, text=True, timeout=120)
    print(p.stdout, flush=True)

    benches = {}
    for m in re.finditer(r"\[BENCH\] REGIME=(\d+) N_WAY=(\d+).*?:\s+(\d+) cycles in ([0-9.]+)s = ([0-9.]+) Kcyc/s \(errs=(\d+)\)", p.stdout):
        benches[f"regime{m.group(1)}_n{m.group(2)}"] = {
            "cycles": int(m.group(3)), "wall_s": float(m.group(4)),
            "kcps": float(m.group(5)), "errs": int(m.group(6)),
        }

    traces = {}
    for wname, bin_p, desc in WINDOWS:
        m = re.search(rf"\[TRACE\]\s+{re.escape(wname)}\s+\|\s+cycles=\s*(\d+)\s+\|\s+txns=\s*(\d+)\s+\|\s+hits=\s*(\d+)\s+\|\s+inplace=(\d+)\s+\|\s+clk_en_cyc=\s*(\d+)\s+\|\s+errs=(\d+)", p.stdout)
        wdir = TRACE_ROOT / wname
        stim_p = wdir / "stimulus.hex"
        exp_p = wdir / "golden_expected.hex"
        # SHA-256 of first 64 KB of real source 4KB pages + stimulus/expected hex files
        src_sha = hashlib.sha256(Path(bin_p).read_bytes()[:65536]).hexdigest() if Path(bin_p).exists() else "synthetic"
        stim_sha = hashlib.sha256(stim_p.read_bytes()).hexdigest()
        exp_sha = hashlib.sha256(exp_p.read_bytes()).hexdigest()
        meta = {
            "schema": "HBM3E_STAGE2_READMEMH v1.0",
            "window": wname,
            "description": desc,
            "design_id": "1_U0_K2_1L",
            "model_id": 0,
            "regime_mode": 1,
            "n_way": 1,
            "comp_4k_default": 67,
            "comp_512_default": 9,
            "btt_base_burst": "0x0800000",
            "slab_base_id": 4,
            "cycles": int(m.group(1)) if m else 0,
            "txns": int(m.group(2)) if m else 0,
            "mtc_hits": int(m.group(3)) if m else 0,
            "zsmalloc_inplaces": int(m.group(4)) if m else 0,
            "codec_clk_en_cycles": int(m.group(5)) if m else 0,
            "stage1_errs": int(m.group(6)) if m else -1,
            "real_4kb_source_bin": bin_p,
            "real_4kb_source_sha256_64kb": src_sha,
            "stimulus_hex": {"file": str(stim_p), "width_bits": 640, "hex_chars_per_line": 160, "sha256": stim_sha},
            "golden_expected_hex": {"file": str(exp_p), "width_bits": 576, "hex_chars_per_line": 144, "sha256": exp_sha},
        }
        (wdir / "meta.json").write_text(json.dumps(meta, indent=2))
        traces[wname] = meta
    return {"benchmarks": benches, "traces": traces}


def replay_stage2_post_route_gls() -> dict:
    gls_dir = C1_DIR / "gls_replay"
    gls_dir.mkdir(parents=True, exist_ok=True)
    gls_srcs = []
    for src in [*SRAM_SRCS, ARB_RTL, SUBSYS_RTL]:
        dst = gls_dir / src.name
        dst.write_text(src.read_text().replace(" <= ", " <= #0.02 "))
        gls_srcs.append(dst)
    sub_txt = (gls_dir / SUBSYS_RTL.name).read_text()
    (gls_dir / SUBSYS_RTL.name).write_text(sub_txt.split("module cosim_pc_subsys_top")[0])

    sim_bin = gls_dir / "sim_stage2_gls_replay"
    subprocess.run(
        [IVERILOG, "-g2005", "-o", str(sim_bin),
         str(ASAP7_LIB), str(ROUTED_CTRL), *(str(s) for s in gls_srcs), str(C1_DIR / "tb_stage2_trace_replay.v")],
        check=True, capture_output=True, text=True,
    )

    replays = {}
    for wname, _, _ in WINDOWS:
        wdir = TRACE_ROOT / wname
        meta = json.loads((wdir / "meta.json").read_text())
        t0 = time.perf_counter()
        p = subprocess.run(
            [VVP, str(sim_bin), f"+STIM={wdir/'stimulus.hex'}", f"+EXP={wdir/'golden_expected.hex'}", f"+NCYC={meta['cycles']}"],
            check=True, capture_output=True, text=True, timeout=120,
        )
        dt = time.perf_counter() - t0
        m = re.search(r"STAGE2_REPLAY_SUMMARY cycles=(\d+) ctrl_mismatches=(\d+) data_mismatches=(\d+) xprop_viols=(\d+)", p.stdout)
        replays[wname] = {
            "cycles": int(m.group(1)) if m else 0,
            "ctrl_mismatches": int(m.group(2)) if m else -1,
            "data_mismatches": int(m.group(3)) if m else -1,
            "xprop_viols": int(m.group(4)) if m else -1,
            "wall_s": round(dt, 2),
            "pass_0cycle_0bit": bool(m and int(m.group(2)) == 0 and int(m.group(3)) == 0 and int(m.group(4)) == 0),
        }
        print(
            f"[STAGE-2 POST-ROUTE GLS REPLAY] {wname:18s} | PASS={replays[wname]['pass_0cycle_0bit']} | "
            f"cycles={replays[wname]['cycles']:4d} ctrl_mis={replays[wname]['ctrl_mismatches']} "
            f"data_mis={replays[wname]['data_mismatches']} xprop={replays[wname]['xprop_viols']} ({dt:.1f}s)",
            flush=True,
        )
        if not replays[wname]["pass_0cycle_0bit"]:
            print("  EXCERPT:", "\n  ".join(p.stdout.splitlines()[:8]), flush=True)
    return replays


def main():
    build_info = build_shared_lib()
    stage1_res = run_bench_and_traces()
    gls_replays = replay_stage2_post_route_gls()

    summary = {
        "stage": "Stage-1 Final Verilator C Shared Library (`libhbm_final_rtl_cosim.so`) + Stage-2 Real-Page $readmemh Traces & Post-Route GLS Replay",
        "artifacts_linked": {
            "controller": "%50 FINAL K=32/K=16 zsmalloc pc_hbm3e_ctrl_cap_bw.v (replayed on 2.89MB post-route pc_hbm3e_ctrl_cap_bw_routed.v)",
            "arbiter": "%49 FINAL BUG-02-fixed sync-reset pc_codec_lane_arbiter",
            "nway_glue": "%50 FINAL hardened pc_hbm3e_nway_glue_n2",
            "srams_avfs": "%53 FINAL canonical BUG-07-fixed sram_mtc_9kb_6t.v, sram_beatbuf_8kb_6t.v, nominal-bounded blk_avfs_canary_500.v",
        },
        "build": build_info,
        "stage1_verilator": stage1_res,
        "stage2_post_route_gls_replay": gls_replays,
        "trace_root": str(TRACE_ROOT),
        "trace_schema": str(C1_DIR / "COSIM_STAGE2_TRACE_SCHEMA.md"),
        "c_header": str(C1_DIR / "cosim_stage1_abi.h"),
        "replay_tb": str(C1_DIR / "tb_stage2_trace_replay.v"),
    }
    out_p = RPT_DIR / "cosim_stage1_stage2_ready.json"
    out_p.write_text(json.dumps(summary, indent=2))
    print(f"[DONE] Wrote {out_p}", flush=True)


if __name__ == "__main__":
    main()
