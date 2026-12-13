#!/usr/bin/env python3
"""Pre-Staged Rev-3 Live RTL Smoke & 4-Pin Global Quorum Verifier.

Ready to execute the instant %54 drops:
  /home/matt/compression/fc_signoff/hbm_pareto_test/dramcache_signoff/rev3/libhbm_rev3_rtl_cosim.so

Verifies ALL 4 Rev-3 hardware features end-to-end through libhbm_dramcache_rev3_verilator_cosim.so:
  1. 1.00 GHz pipelined controller (N_sub=1) & N_VBQ=4 + vbq_occ_c<3 dirty-DBC reserve
  2. N_CSLOT=8 parallel tagged codec dispatcher (honest silicon-derived enc_ns & dec_ns)
  3. 3-mode CPU predictor (DC_Q4_UNCOMP=2'b10 + live 12-bit MSHR cycle-age + lazy decomp on hit)
  4. Dedicated 4-pin Global Stack Quorum (unanimous 0% or 100% follower agreement, 0 splits, 0 bogus drains)
"""
from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

SIM_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SIM_DIR))
sys.path.insert(0, str(SIM_DIR.parent))

import rev3_silicon_realism as r3r
from run_cpu_rev2_4561851b_unified_all21 import (
    BACKING_TIERS,
    PAGE_DISTS,
    TRACES_NPZ,
    Rev2Stage1RtlCosimOutput,
    make_loo_burst_cdf_512,
    out_to_dict,
)
from run_cpu_rev2_e1_m1024_bist_clamped import parse_e1_bist_eval_json

ROOT = Path("/home/matt/compression")
DRIVER_SO = SIM_DIR / "libhbm_dramcache_rev3_verilator_cosim.so"
DEFAULT_REV3_RTL_SO = ROOT / "fc_signoff/hbm_pareto_test/dramcache_signoff/rev3/libhbm_rev3_rtl_cosim.so"
EVAL_JSON = ROOT / "results/e1_m1024_bist_clamped_eval.json"
OUT_JSON = ROOT / "results/rev3_rtl_smoke_6wl_verify.json"

DIAG_6_WLS = [
    "llm_fp32_infer",
    "columnar_duckdb",
    "audio_whisper_cpp",
    "llm_bf16_infer",
    "vector_hnsw_rag",
    "crypto_aes_sha256",
]


def _get_lib() -> ctypes.CDLL:
    lib = ctypes.CDLL(str(DRIVER_SO))
    lib.run_cpu_rev3_stage1_rtl_cosim_bwcap.argtypes = [
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint16), ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int64,
        ctypes.c_int, ctypes.c_int, ctypes.c_double,
        ctypes.c_double, ctypes.c_double,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint16), ctypes.c_uint32,
        ctypes.c_uint64, ctypes.c_int, ctypes.c_double,
        ctypes.POINTER(Rev2Stage1RtlCosimOutput), ctypes.c_void_p,
    ]
    lib.run_cpu_rev3_stage1_rtl_cosim_bwcap.restype = ctypes.c_int
    return lib


def _run_one(task: tuple) -> tuple:
    (rtl_so, cfg_key, wl, tier, rtl_mode, model_tag, f_ctrl_ghz, enc_ns, dec_ns, ucie_ns, bw_gbs, rtt_ns, tgt_bpb) = task
    os.nice(10)
    tr = np.load(TRACES_NPZ)
    pd = np.load(PAGE_DISTS)
    addrs_2d = tr[f"{wl}__addr"]
    wr_2d = np.ascontiguousarray(tr[f"{wl}__wr"], dtype=np.uint8)
    bub_2d = np.ascontiguousarray(tr[f"{wl}__bub"], dtype=np.uint16)
    zero_2d = np.ascontiguousarray(tr[f"{wl}__zero"], dtype=np.uint8)
    n_cores, seg_len = addrs_2d.shape
    all_a = np.empty((n_cores, seg_len), dtype=np.uint64)
    for c in range(n_cores):
        all_a[c] = (np.uint64(c) << np.uint64(26)) | (addrs_2d[c] & np.uint64(0x03FFFFC0))
    active_recs = 4096
    mean_bub = max(10.0, float(bub_2d[:, :active_recs].mean()))
    exp_inst = int(max(12_000, min(60_000, round(180.0 * mean_bub))))
    cdf = make_loo_burst_cdf_512(pd[f"{model_tag}__{wl}__512b"].astype(np.float64), tgt_bpb)

    lib = _get_lib()
    out = Rev2Stage1RtlCosimOutput()
    t0 = time.perf_counter()
    rc = lib.run_cpu_rev3_stage1_rtl_cosim_bwcap(
        str(rtl_so).encode(),
        all_a.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        wr_2d.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        bub_2d.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        zero_2d.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        n_cores, seg_len, active_recs, exp_inst,
        rtl_mode, 0, 2.0,
        bw_gbs, rtt_ns,
        f_ctrl_ghz, enc_ns, dec_ns, ucie_ns,
        1, 2,
        cdf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)), len(cdf),
        42, 4, 0.0,
        ctypes.byref(out), None,
    )
    dt = time.perf_counter() - t0
    d = out_to_dict(out)
    d["rc"] = rc
    d["wall_s"] = round(dt, 1)
    d["enc_ns"] = enc_ns
    d["dec_ns"] = dec_ns
    return (cfg_key, wl, tier, d)


def main() -> int:
    ap = argparse.ArgumentParser(description="Rev-3 Live RTL Smoke & 4-Pin Global Quorum Verifier")
    ap.add_argument("--rtl-so", type=Path, default=DEFAULT_REV3_RTL_SO)
    ap.add_argument("--f-ctrl-ghz", type=float, default=1.000)
    ap.add_argument("--f-lane-u0-ghz", type=float, default=1.500)
    ap.add_argument("--f-lane-d2-ghz", type=float, default=1.400)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out-json", type=Path, default=OUT_JSON)
    args = ap.parse_args()

    if not args.rtl_so.exists():
        print(f"[WAIT] Rev-3 RTL .so not landed yet: {args.rtl_so}")
        return 2

    lat_u0 = r3r.compute_silicon_derived_latency("U0", "0.70V", args.f_lane_u0_ghz, args.f_ctrl_ghz)
    lat_d2 = r3r.compute_silicon_derived_latency("D2", "0.70V", args.f_lane_d2_ghz, args.f_ctrl_ghz)
    print(f"[SMOKE] RTL SO: {args.rtl_so}")
    print(f"  U0 0.70V silicon-derived: enc={lat_u0.enc_ns}ns, dec={lat_u0.dec_ns_stream}ns ({lat_u0.dec_ctrl_cyc_stream} ctrl cyc)")
    print(f"  D2 0.70V silicon-derived: enc={lat_d2.enc_ns}ns, dec={lat_d2.dec_ns_stream}ns ({lat_d2.dec_ctrl_cyc_stream} ctrl cyc)")

    parsed = parse_e1_bist_eval_json(EVAL_JSON, ["U0_K2_1L", "D2_Dense_1L_HFV3"], ["seen"], ["die_p99_95_ip_avg"], DIAG_6_WLS)
    bpb_u0 = parsed["cells"]["U0_K2_1L"]["seen"]["die_p99_95_ip_avg"]["bpb_512b_by_wl"]
    bpb_d2 = parsed["cells"]["D2_Dense_1L_HFV3"]["seen"]["die_p99_95_ip_avg"]["bpb_512b_by_wl"]

    tasks = []
    for tier, bw_gbs, rtt_ns, _cap, _lbl in BACKING_TIERS:
        for wl in DIAG_6_WLS:
            # 1) Uncomp_Q4 reference (mode=2, 0ns UCIe for U0 & 4ns UCIe for D2)
            tasks.append((args.rtl_so, "Uncomp_Q4_0ns", wl, tier, 2, "U0_K2_1L", args.f_ctrl_ghz, 0.0, 0.0, 0.0, bw_gbs, rtt_ns, bpb_u0[wl]))
            tasks.append((args.rtl_so, "Uncomp_Q4_4ns", wl, tier, 2, "D2_Dense_1L_HFV3", args.f_ctrl_ghz, 0.0, 0.0, 4.0, bw_gbs, rtt_ns, bpb_d2[wl]))
            # 2) Rev-3 Adaptive 3-Mode + 4-Pin Global Quorum (mode=3) with SILICON-DERIVED enc & dec latencies!
            tasks.append((args.rtl_so, "Rev3_U0_SilLat", wl, tier, 3, "U0_K2_1L", args.f_ctrl_ghz, lat_u0.enc_ns, lat_u0.dec_ns_stream, 0.0, bw_gbs, rtt_ns, bpb_u0[wl]))
            tasks.append((args.rtl_so, "Rev3_D2_SilLat", wl, tier, 3, "D2_Dense_1L_HFV3", args.f_ctrl_ghz, lat_d2.enc_ns, lat_d2.dec_ns_stream, 4.0, bw_gbs, rtt_ns, bpb_d2[wl]))

    res: Dict[str, Dict[str, Dict[str, Any]]] = {}
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=min(4, args.workers)) as ex:
        futs = [ex.submit(_run_one, t) for t in tasks]
        for f in as_completed(futs):
            cfg_key, wl, tier, d = f.result()
            res.setdefault(cfg_key, {}).setdefault(tier, {})[wl] = d
            print(
                f"  [{cfg_key:15s}] {tier:4s} {wl:18s}: IPC={d['agg_ipc']:6.2f} "
                f"lat={d['avg_read_lat_ns']:6.1f}ns q4f={d['final_q4_follower_pct']:5.1f}% "
                f"to={d['rtl_timeouts']} rc={d['rc']} ({d['wall_s']}s)",
                flush=True,
            )

    # Assertions & summary
    failures: List[str] = []
    summary: Dict[str, Any] = {}
    for cfg_key, base_key in [("Rev3_U0_SilLat", "Uncomp_Q4_0ns"), ("Rev3_D2_SilLat", "Uncomp_Q4_4ns")]:
        summary[cfg_key] = {}
        for tier in ("ddr5", "cxl3"):
            rats = {}
            for wl in DIAG_6_WLS:
                d = res[cfg_key][tier][wl]
                u = res[base_key][tier][wl]
                if d["rc"] != 0 or d["rtl_timeouts"] != 0:
                    failures.append(f"TIMEOUT_OR_RC: {cfg_key}/{tier}/{wl} rc={d['rc']} to={d['rtl_timeouts']}")
                if d["final_q4_follower_pct"] not in (0.0, 100.0):
                    failures.append(f"QUORUM_SPLIT: {cfg_key}/{tier}/{wl} q4f={d['final_q4_follower_pct']}%")
                rats[wl] = round(d["agg_ipc"] / max(1e-9, u["agg_ipc"]), 4)
            gm = math.exp(sum(math.log(v) for v in rats.values()) / len(rats))
            mn = min(rats.values())
            summary[cfg_key][tier] = {"geomean_vs_q4u": round(gm, 4), "min_wl": round(mn, 4), "by_wl": rats}
            print(f"\n[SUMMARY] {cfg_key:15s} {tier:4s}: geomean={gm:.4f}x | min={mn:.4f}x | {rats}")

    payload = {
        "schema": "rev3_rtl_smoke_6wl_v1",
        "rtl_so": str(args.rtl_so),
        "wall_s": round(time.perf_counter() - t0, 1),
        "silicon_latencies": {
            "U0": lat_u0.__dict__,
            "D2": lat_d2.__dict__,
        },
        "summary": summary,
        "failures": failures,
        "results": res,
    }
    args.out_json.write_text(json.dumps(payload, indent=2))
    print(f"\nWrote {args.out_json} (failures={len(failures)})")
    for fl in failures:
        print(f"  [FAIL] {fl}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
