#!/usr/bin/env python3
"""Pass 2 Unified Driver on 21 Large-Footprint Real DynamoRIO Traces (/home/matt/arch_sim/traces_large/):

Runs ALL FOUR required Pass 2 memory-only HBM3E studies WITHOUT touching or overwriting ANY
of %440's baseline files (HBM3E_COMPRESSED_CAPACITY_BW_SIM_REPORT.md,
results/hbm3e_compressed_capacity_bw_sim.json, trace_profile_21wl.json,
published_baselines_study.json, zsmalloc_study.json):

  (1) Full 5x4x3 Tri-Mode Design B HBM3E capacity / latency / BW / energy matrix
      (7nm & 3nm, On-Chip / HBM4 Base Die / I/O Chiplet, Regime 1 & Regime 2,
      #1 U0 / #5a D1 / #5c D2 / #6a D3 / #7 D5 + Uncompressed / PassThrough / LZ4 / zstd-3 / zstd-19,
      4 KB & 512 B, Intra & Inter Unseen, Clean & Full w/ 1-bit Zero/Const Bypass,
      GC threshold sweep 15/25/50/75%, UCIe sensitivity 3/4/6 ns, load saturation curves).
  (2) Real 128 MB / 256 MB / 512 MB 32-PC MTC overflow hit-rate & latency stress across
      the REAL 274-787 MB working sets (direct 32-PC MTC sweep + companion WS-scaled stress).
  (3) Multi-generation K=32 zsmalloc 64 KB & 16 KB slab GC steady-state study on 10M-15M records.
  (4) 11 Published Baselines comparison (LCP-BDI, Compresso-BDI/FPC, C-Pack Buddy/zs,
      BPC Buddy/zs, Buddy Compression ISCA'20, HyComp-Best, DFloat11/ZipNN, IBM MXT,
      HW ZRAM/CXL-LZ4, zstd-3 vs Our 5 Neural Pareto Models w/ K=32 zsmalloc).

RAM-safe for legion-wsl (<6 GB RAM, default --workers 4, nice -n 15, ZERO GPU touch!).
Writes NEW clean artifacts:
  - /home/matt/compression/results/hbm3e_compressed_capacity_bw_sim_large.json
  - /home/matt/compression/hbm_sys_sim/zsmalloc_study_large.json
  - /home/matt/compression/hbm_sys_sim/published_baselines_study_large.json
"""
from __future__ import annotations

import argparse
import ctypes
import gc
import hashlib
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/matt/compression")
sys.path.insert(0, "/home/matt/compression/hbm_sys_sim")

from build_hbm_real_mem_pages import CATEGORIES, REC_DTYPE, RESULTS_DIR, WORKLOADS
import sim_compressed_hbm3e as sch
import run_mtc_ws_stress as mws
import sim_zsmalloc_study as szs
import published_baselines_study as pbs

SIM_DIR = Path("/home/matt/compression/hbm_sys_sim")
LARGE_TRACES_DIR = Path("/home/matt/arch_sim/traces_large")
PROF_LARGE_PATH = SIM_DIR / "trace_profile_21wl_large.json"
OUT_MASTER_JSON = RESULTS_DIR / "hbm3e_compressed_capacity_bw_sim_large.json"
OUT_ZS_JSON = SIM_DIR / "zsmalloc_study_large.json"
OUT_PUB_JSON = SIM_DIR / "published_baselines_study_large.json"


# =============================================================================
# Study 3 Helper: zsmalloc pointing at --trace-dir (Pass 2 10M-15M records!)
# =============================================================================
def run_one_zs_large(args_tuple) -> tuple[str, dict]:
    workload, npz_path, prof, trace_dir_str = args_tuple
    t0 = time.perf_counter()
    lib = szs.get_lib()
    npz = np.load(npz_path)

    arr = np.memmap(Path(trace_dir_str) / f"{workload}.llctrc", dtype=REC_DTYPE, mode="r", offset=64)
    addrs = np.array(arr["line_addr"], dtype=np.uint64)
    flags = np.array(arr["flags"], dtype=np.uint32)
    vm = np.array(arr["valid_mask"], dtype=np.uint32)
    del arr
    valid = vm == 15
    if not np.all(valid):
        addrs = addrs[valid]
        flags = flags[valid]
    is_wr = ((flags & 3) == 1).astype(np.uint8)

    cfgs_4k, cfgs_512 = szs.make_configs()
    models = ["U0_K2_1L", "D2_Dense_1L_HFV3", "D5_Dense_1L_d384"]
    res = {"4kb": {}, "512b": {}}

    for mkey, mode4k, shift, bsz, cfgs in [("4kb", 1, 12, 4096, cfgs_4k), ("512b", 0, 9, 512, cfgs_512)]:
        blk = addrs >> np.uint64(shift)
        chg = np.empty(len(blk), dtype=bool)
        chg[0] = True
        chg[1:] = (blk[1:] != blk[:-1]) | (is_wr[1:] != is_wr[:-1])
        c_blk = np.ascontiguousarray(blk[chg], dtype=np.uint64)
        c_wr = np.ascontiguousarray(is_wr[chg], dtype=np.uint8)
        c_const = np.zeros(len(c_blk), dtype=np.uint8)

        raw_b = 128 if mode4k else 16
        ow_z3 = prof[f"overwrite_{mkey}_zstd3"]
        p_same = 1.0 if CATEGORIES[workload] == "adversarial_crypto" else float(ow_z3["p_same"])
        z3_raw = npz[f"zstd_-3__{workload}__{mkey}"]
        z3_b = np.where(
            (np.minimum(z3_raw, bsz + (4 if mode4k else 2)) + 31) // 32 > (126 if mode4k else 15),
            raw_b,
            (np.minimum(z3_raw, bsz + (4 if mode4k else 2)) + 31) // 32,
        )
        if CATEGORIES[workload] == "adversarial_crypto":
            ow_rstd = 0.0
        else:
            ow_rstd = min(0.06, max(0.0, (float(ow_z3["std_delta_bursts"]) / max(0.25 * raw_b, float(np.std(z3_b)))) * 0.2887))
            if ow_z3["n_ow"] > 0 and ow_z3["p_grow"] > 0 and ow_rstd < 0.008:
                ow_rstd = 0.008

        for m in models:
            res[mkey][m] = {}
            cb, ce = szs.comp_bytes_to_cdf(npz[f"{m}__{workload}__{mkey}"], bsz)
            seed = int(hashlib.sha256(f"{workload}:{m}:{mkey}:zs".encode()).hexdigest()[:12], 16)
            for cname, slab_b, k, kind, c_arr in cfgs:
                st32 = szs.ZsSimOut()
                lib.run_zsmalloc_sim(
                    c_blk.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                    c_wr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    c_const.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    ctypes.c_uint32(len(c_blk)), ctypes.c_int(mode4k), ctypes.c_int(0),
                    ctypes.c_int(32), ctypes.c_int(slab_b),
                    c_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)), ctypes.c_int(len(c_arr)),
                    cb.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                    ce.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)), ctypes.c_uint32(len(cb)),
                    ctypes.c_double(p_same), ctypes.c_double(ow_rstd), ctypes.c_uint64(seed),
                    ctypes.byref(st32),
                )
                st1 = szs.ZsSimOut()
                lib.run_zsmalloc_sim(
                    c_blk.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                    c_wr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    c_const.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    ctypes.c_uint32(len(c_blk)), ctypes.c_int(mode4k), ctypes.c_int(0),
                    ctypes.c_int(1), ctypes.c_int(slab_b),
                    c_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)), ctypes.c_int(len(c_arr)),
                    cb.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                    ce.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)), ctypes.c_uint32(len(cb)),
                    ctypes.c_double(p_same), ctypes.c_double(ow_rstd), ctypes.c_uint64(seed),
                    ctypes.byref(st1),
                )
                m32 = szs.eval_zs_metrics(st32, bsz, k, slab_b)
                m1 = szs.eval_zs_metrics(st1, bsz, k, slab_b)
                # Preserve BOTH exact 32-PC large-trace metrics AND Single-PC-Folded steady-state metrics!
                m32["net_cap_32pc_large_steady_x"] = m32["net_cap_36gb_steady_x"]
                m32["net_cap_36gb_steady_x"] = m1["net_cap_36gb_steady_x"]
                m32["net_cap_1pc_folded_exact_x"] = m1["net_cap_32pc_trace_exact_x"]
                m32["dyn_free_slot_frag_pct_32pc"] = m32["dyn_free_slot_frag_pct"]
                m32["dyn_free_slot_frag_pct"] = m1["dyn_free_slot_frag_pct"]
                m32["total_slab_oh_steady_pct"] = m1["total_slab_oh_steady_pct"]
                m32["slab_kb"] = slab_b // 32
                m32["k_classes"] = k
                m32["kind"] = kind
                res[mkey][m][cname] = m32
    print(
        f"  [ZS-LARGE] {workload:22s} | 4KB U0 K32 unif: 32PC_exact={res['4kb']['U0_K2_1L']['zs_64KB_unif_K32']['net_cap_32pc_trace_exact_x']:.2f}x "
        f"steady={res['4kb']['U0_K2_1L']['zs_64KB_unif_K32']['net_cap_36gb_steady_x']:.2f}x "
        f"reuses={res['4kb']['U0_K2_1L']['zs_64KB_unif_K32']['free_slot_reuses']} ({time.perf_counter()-t0:.1f}s)",
        flush=True,
    )
    return workload, res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace-dir", type=str, default=str(LARGE_TRACES_DIR))
    ap.add_argument("--workers", type=int, default=4, help="Keep <=4 on legion-wsl so RAM < 6GB and %441 NVBit stays clean")
    ap.add_argument("--out", type=str, default=str(OUT_MASTER_JSON))
    args = ap.parse_args()

    t_all = time.perf_counter()
    trace_dir = Path(args.trace_dir)
    out_path = Path(args.out)
    npz_path = SIM_DIR / "page_byte_dists.npz"
    assert trace_dir.exists(), f"Missing {trace_dir}"
    assert npz_path.exists(), f"Missing {npz_path}"
    assert PROF_LARGE_PATH.exists(), f"Run extract_trace_profile_large.py first! Missing {PROF_LARGE_PATH}"

    sel_wls = [w for w in WORKLOADS if (trace_dir / f"{w}.llctrc").exists()]
    assert len(sel_wls) == 21, f"Expected 21 large traces, found {len(sel_wls)}"

    trace_profiles = json.loads(PROF_LARGE_PATH.read_text())["workloads"]
    pareto = json.loads((RESULTS_DIR / "hbm_phy_7nm_memtrace_pareto_results.json").read_text())
    inter_bpb_table = {
        m: {
            "4kb": pareto["stage2_inter_cv"][m]["inter_eval_4kb"]["per_workload_bpb"],
            "512b": pareto["stage2_inter_cv"][m]["inter_eval_512b"]["per_workload_bpb"],
        }
        for m in sch.NEURAL_MODELS
    }

    # Pre-compile / verify C++ libraries in main process before forking workers
    sch.load_cpp_engine()
    mws.get_lib()
    szs.get_lib()
    pbs.get_pub_lib()

    # =========================================================================
    # STUDY 1: Full 5x4x3 Tri-Mode Design B Cycle-Accurate Matrix + Real 32-PC MTC + Load/GC/UCIe Sweeps
    # =========================================================================
    print(f"\n=== [STUDY 1/4] Full 5x4x3 Tri-Mode Cycle-Accurate Sim on 21 traces_large/ ({args.workers} workers) ===", flush=True)
    t1 = time.perf_counter()
    jobs1 = [(w, str(npz_path), trace_profiles[w], inter_bpb_table, str(trace_dir)) for w in sel_wls]
    per_wl = {}
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(sch.simulate_one_workload, j) for j in jobs1]
        for fut in as_completed(futs):
            w, r = fut.result()
            per_wl[w] = r
    per_wl = {w: per_wl[w] for w in sel_wls}
    agg = sch.aggregate_all(per_wl, sel_wls)
    heroes = sch.build_hero_summary(agg)
    r1_vs_r2 = sch.build_regime1_vs_regime2(agg)
    print(f"=== [STUDY 1/4 DONE in {time.perf_counter()-t1:.1f}s] ===", flush=True)
    gc.collect()

    # =========================================================================
    # STUDY 2: Real-WS MTC Overflow Stress (Single-PC-Folded + WS-Proportional + Real 32-PC summary)
    # =========================================================================
    print(f"\n=== [STUDY 2/4] Real-WS MTC Overflow Stress Suite on 21 traces_large/ ({args.workers} workers) ===", flush=True)
    t2 = time.perf_counter()
    mtc_per_wl = {}
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(mws.run_one_wl, (w, str(trace_dir))) for w in sel_wls]
        for fut in as_completed(futs):
            w, r = fut.result()
            mtc_per_wl[w] = r
    mtc_per_wl = {w: mtc_per_wl[w] for w in sel_wls}
    nc = [w for w in sel_wls if CATEGORIES.get(w, "other") != "adversarial_crypto"]

    def _agg_mtc_block(vals_dicts):
        return {
            "hit_rate_pct": round(float(np.mean([x["hit_rate_pct"] for x in vals_dicts])), 3),
            "min_hit_rate_pct": round(float(np.min([x["hit_rate_pct"] for x in vals_dicts])), 3),
            "meta_bw_oh_at_2p2x_pct": round(float(np.mean([x["meta_bw_oh_at_2p2x_pct"] for x in vals_dicts])), 3),
            "btt_miss_lat_adder_ns": round(float(np.mean([x["btt_miss_lat_adder_ns"] for x in vals_dicts])), 2),
        }

    mtc_agg = {"4kb": {"single_pc_folded": {}, "ws_proportional": {}}, "512b": {"single_pc_folded": {}, "ws_proportional": {}}}
    w0 = sel_wls[0]
    for mkey in ("4kb", "512b"):
        mtc_agg[mkey]["mean_ws_mb_avg20"] = round(float(np.mean([mtc_per_wl[w][mkey]["working_set_mb"] for w in nc])), 2)
        mtc_agg[mkey]["min_ws_mb_avg21"] = round(float(np.min([mtc_per_wl[w][mkey]["working_set_mb"] for w in sel_wls])), 2)
        mtc_agg[mkey]["max_ws_mb_avg21"] = round(float(np.max([mtc_per_wl[w][mkey]["working_set_mb"] for w in sel_wls])), 2)
        for cfg in mtc_per_wl[w0][mkey]["single_pc_folded"]:
            mtc_agg[mkey]["single_pc_folded"][cfg] = {
                "avg20": _agg_mtc_block([mtc_per_wl[w][mkey]["single_pc_folded"][cfg] for w in nc]),
                "avg21": _agg_mtc_block([mtc_per_wl[w][mkey]["single_pc_folded"][cfg] for w in sel_wls]),
            }
        for ckey in mtc_per_wl[w0][mkey]["ws_proportional"]:
            mtc_agg[mkey]["ws_proportional"][ckey] = {}
            for nk in ("N1", "N2", "N3", "N6"):
                mtc_agg[mkey]["ws_proportional"][ckey][nk] = {
                    "avg20": _agg_mtc_block([mtc_per_wl[w][mkey]["ws_proportional"][ckey][nk] for w in nc]),
                    "avg21": _agg_mtc_block([mtc_per_wl[w][mkey]["ws_proportional"][ckey][nk] for w in sel_wls]),
                }

    mtc_stress = {
        "note": "Pass 2 REAL 274-787 MB working-set MTC overflow stress (32-PC 128MB MTC genuinely overflows on every workload in Study 1 aggregate.mtc_sweep; Single-PC-Folded and WS-Proportional also computed for exact apples-to-apples delta vs Pass 1).",
        "trace_dir": str(trace_dir),
        "elapsed_s": round(time.perf_counter() - t2, 1),
        "aggregate": mtc_agg,
        "per_workload": mtc_per_wl,
    }
    print(f"=== [STUDY 2/4 DONE in {mtc_stress['elapsed_s']}s] ===", flush=True)
    gc.collect()

    # =========================================================================
    # STUDY 3: Multi-Generation K=32 zsmalloc 64 KB & 16 KB Slab Study (10M-15M recs!)
    # =========================================================================
    print(f"\n=== [STUDY 3/4] Multi-Gen K=32 zsmalloc 64KB/16KB Slab Study on 21 traces_large/ ({args.workers} workers) ===", flush=True)
    t3 = time.perf_counter()
    zs_per_wl = {}
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(run_one_zs_large, (w, str(npz_path), trace_profiles[w], str(trace_dir))) for w in sel_wls]
        for fut in as_completed(futs):
            w, r = fut.result()
            zs_per_wl[w] = r
    zs_per_wl = {w: zs_per_wl[w] for w in sel_wls}

    # Aggregate zsmalloc (including net_cap_32pc_large_steady_x!)
    harm_keys = {
        "raw_ratio_x", "post_32b_ratio_x", "net_cap_36gb_steady_x",
        "net_cap_32pc_trace_exact_x", "net_cap_1pc_folded_exact_x", "net_cap_32pc_large_steady_x",
    }
    zs_agg = {"4kb": {}, "512b": {}}
    for mkey in ("4kb", "512b"):
        for m in zs_per_wl[w0][mkey]:
            zs_agg[mkey][m] = {}
            for cname in zs_per_wl[w0][mkey][m]:
                ds20 = [zs_per_wl[w][mkey][m][cname] for w in nc]
                ds21 = [zs_per_wl[w][mkey][m][cname] for w in sel_wls]

                def _agg_zs(ds):
                    o = {}
                    for k, v0 in ds[0].items():
                        if isinstance(v0, (int, float)):
                            vals = [float(x[k]) for x in ds]
                            if k in harm_keys:
                                o[k] = round(len(vals) / sum(1.0 / max(1e-9, x) for x in vals), 4)
                            else:
                                o[k] = round(float(np.mean(vals)), 3)
                        else:
                            o[k] = v0
                    return o

                zs_agg[mkey][m][cname] = {"avg20": _agg_zs(ds20), "avg21": _agg_zs(ds21)}

    cfgs_4k, cfgs_512 = szs.make_configs()
    zs_vram = szs.run_llama3_zsmalloc(npz_path)
    zs_study = {
        "schema": "segregated_zsmalloc_vs_loggc_large_v2.0",
        "trace_dir": str(trace_dir),
        "elapsed_s": round(time.perf_counter() - t3, 1),
        "size_classes_4kb": {c[0]: c[4].tolist() for c in cfgs_4k if c[1] == 2048},
        "size_classes_512b": {c[0]: c[4].tolist() for c in cfgs_512 if c[1] == 2048},
        "aggregate": zs_agg,
        "llama3_gpu_vram": zs_vram,
        "per_workload": zs_per_wl,
    }
    OUT_ZS_JSON.write_text(json.dumps(zs_study, indent=2))
    print(f"=== [STUDY 3/4 DONE in {zs_study['elapsed_s']}s -> {OUT_ZS_JSON}] ===", flush=True)
    gc.collect()

    # =========================================================================
    # STUDY 4: 11 Published Baselines Comparison on 21 traces_large/
    # =========================================================================
    print(f"\n=== [STUDY 4/4] 11 Published Baselines Comparison on 21 traces_large/ ({args.workers} workers) ===", flush=True)
    t4 = time.perf_counter()
    pub_dists = pbs.extract_published_distributions()
    pub_per_wl = {}
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(pbs.sim_one_workload, (w, str(trace_dir), str(npz_path), pub_dists, trace_profiles[w])) for w in sel_wls]
        for fut in as_completed(futs):
            w, r = fut.result()
            pub_per_wl[w] = r
    pub_per_wl = {w: pub_per_wl[w] for w in sel_wls}

    pub_harm = {"clean_raw_ratio_x", "clean_net_cap_x", "full_net_cap_x", "pin_bw_amp_x"}

    def _agg_pub(wls):
        out = {}
        for sname in pbs.SYS_ORDER:
            ds = [pub_per_wl[w][sname] for w in wls]
            row = {}
            for k in ds[0]:
                vals = [float(x[k]) for x in ds]
                if k in pub_harm:
                    row[k] = round(len(vals) / sum(1.0 / max(1e-9, v) for v in vals), 4)
                else:
                    row[k] = round(float(np.mean(vals)), 3)
            out[sname] = row
        return out

    pub_vram = pbs.run_llama3_published(pub_dists, npz_path)
    buddy_spill = {
        "avg20_clean_spill_pct": round(float(np.mean([100.0 * float(np.mean(pub_dists[f"Buddy_Comp_ISCA20__{w}"] > 2048)) for w in nc])), 2),
        "llama3_weights_spill_pct": round(100.0 * float(np.mean(pub_dists["Buddy_Comp_ISCA20__llama3_weights_bf16"] > 2048)), 2),
        "llama3_kv_spill_pct": round(100.0 * float(np.mean(pub_dists["Buddy_Comp_ISCA20__llama3_kv_bf16"] > 2048)), 2),
    }
    pub_study = {
        "schema": "published_compressed_memory_baselines_large_v2.0",
        "trace_dir": str(trace_dir),
        "elapsed_s": round(time.perf_counter() - t4, 1),
        "system_specs": pbs.PUBLISHED_SPECS,
        "buddy_isca20_spill_stats": buddy_spill,
        "aggregate_avg20": _agg_pub(nc),
        "aggregate_avg21": _agg_pub(sel_wls),
        "llama3_gpu_vram": pub_vram,
        "per_workload": pub_per_wl,
    }
    OUT_PUB_JSON.write_text(json.dumps(pub_study, indent=2))
    print(f"=== [STUDY 4/4 DONE in {pub_study['elapsed_s']}s -> {OUT_PUB_JSON}] ===", flush=True)

    # =========================================================================
    # Assemble & Write Final Clean Master Pass-2 JSON
    # =========================================================================
    # Also include companion Llama-3 VRAM from baseline or run it cleanly (purely synthetic 75K/2K pages, ~1s)
    vram_res = sch.simulate_llama3_vram(npz_path)

    master = {
        "schema_version": "hbm3e_holistic_cycle_accurate_sim_large_pass2_v2.2",
        "pass": "Pass 2 (Large-Footprint 274-787 MB WS, 10M-15M Real LLC Records)",
        "trace_dir": str(trace_dir),
        "n_workloads": len(sel_wls),
        "workloads": sel_wls,
        "trace_profile_large": trace_profiles,
        "controller_architecture": "Tri-Mode Design B (pc_hbm3e_ctrl_cap_bw BUG-01 ECO: 1.415 GHz nom @ 0.70V, Single-Rail N=1/2/3/6 Verilator-verified by %432 [0 errs, glue <=25 um2/PC, >1.02 TB/s at all 4 VDDs], 32 PCs x 16 DRAM banks, 64KB slabs, 32b BTT, 4-way PLRU MTC, 1-bit zero/const bypass, bypass=1 zero-expansion, live GC, Regime 1 vs Regime 2 sizing)",
        "silicon_specs": {
            "ctrl_vdd_spec": sch.CTRL_VDD_SPEC,
            "model_silicon_7nm": sch.MODEL_SILICON_7NM,
            "regime2_scale_factors": sch.REGIME2_SCALE,
            "scale_3nm_area": sch.SCALE_3NM_AREA,
            "scale_3nm_energy": sch.SCALE_3NM_ENERGY,
            "spice_vs_opensta": sch.SPICE_VS_OPENSTA,
            "hbm_stack_bg_w": sch.HBM_STACK_BG_W,
            "ucie_d2d_pjb": sch.UCIE_D2D_PJB,
        },
        "elapsed_s": round(time.perf_counter() - t_all, 1),
        "hero_operating_points": heroes,
        "regime1_vs_regime2_comparison": r1_vs_r2,
        "aggregate": agg,
        "mtc_working_set_stress": mtc_stress,
        "segregated_zsmalloc_study": zs_study,
        "published_baselines_comparison": pub_study,
        "llama3_gpu_vram": vram_res,
        "per_workload": per_wl,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(master, indent=2))
    print(f"\n=== ALL 4 PASS-2 STUDIES COMPLETE in {master['elapsed_s']}s -> {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
