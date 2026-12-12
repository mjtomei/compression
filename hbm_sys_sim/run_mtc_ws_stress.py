#!/usr/bin/env python3
"""Rigor Safeguard (%408): Working-Set-Scaled & Single-PC-Folded MTC Stress Suite.

Because our 21 .llctrc traces touch 6-57 MB of unique 4KB pages while a full 32-PC
MTC (32 x 4/8/16 KB = 128/256/512 MB coverage in 4KB mode) covers >100% of a small
trace working set, raw 32-PC runs produce 99.8-100.0% MTC hit rates.

This fast C++17 (-O3) stress suite complements the nominal 32-PC runs with TWO
realistic full-HBM3E-stack stress models across all 21 real .llctrc traces:
  1. Single-PC-Folded (all trace accesses routed to 1 PC -> 4/8/16 MB 4KB coverage
     and 0.5/1/2 MB 512B coverage vs 6-57 MB working sets = realistic 10-65% coverage!),
     including Single-Rail N = 1/2/3/6 bank-interleaved sub-controller partitioning!
  2. Working-Set-Proportional MTC Coverage Sweep (MTC sized to cover 0.5%, 1.0%,
     5.0%, and 10.0% of each workload's exact unique working set — accurately modeling
     a 128-256 MB MTC fronting a 1.3-50 GB HBM3E stack!), across both 4KB & 512B and
     Single-Rail N = 1/2/3/6!

Merges cleanly into results/hbm3e_compressed_capacity_bw_sim.json under
`mtc_working_set_stress`.
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/matt/compression")
from build_hbm_real_mem_pages import CATEGORIES, REC_DTYPE, RESULTS_DIR, TRACES_DIR, WORKLOADS

SIM_DIR = Path("/home/matt/compression/hbm_sys_sim")
MASTER_JSON = RESULTS_DIR / "hbm3e_compressed_capacity_bw_sim.json"

_MTC_STRESS_CPP = r"""
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>

static inline uint8_t next_plru(uint8_t cur, uint8_t way) {
    if (way == 0) return static_cast<uint8_t>((cur & 0x01) | 0x06);
    if (way == 1) return static_cast<uint8_t>((cur & 0x01) | 0x04);
    if (way == 2) return static_cast<uint8_t>((cur & 0x02) | 0x01);
    return static_cast<uint8_t>(cur & 0x02);
}

static inline uint8_t plru_victim(uint8_t cur) {
    if (cur & 0x04) return (cur & 0x01) ? 3 : 2;
    return (cur & 0x02) ? 1 : 0;
}

extern "C" {

struct MtcStressOut {
    uint64_t hits;
    uint64_t misses;
    uint64_t dirty_evicts;
    uint64_t total_ops;
};

// Single-PC-folded 4-way PLRU MTC simulation with N-way bank-interleaved sub-controllers.
// All logical blocks route into 1 PC (zero PC striping loss) so btt_line = blk_id >> 3
// (8 contiguous 4KB pages = 32 KB window per 32B BTT line in 4KB mode; 4 KB in 512B mode!).
// Each sub-controller sc = (btt_line & 15) % n_sub owns n_sets_per_sub x 4 ways x 32 B.
void sim_mtc_single_pc(
    const uint64_t *blk_ids,
    const uint8_t  *is_wr,
    uint32_t n_events,
    int n_sub,
    int n_sets_per_sub,
    MtcStressOut *out
) {
    std::memset(out, 0, sizeof(MtcStressOut));
    int ns = std::max(1, std::min(6, n_sub));
    int sets = std::max(1, n_sets_per_sub);
    int max_banks = (16 + ns - 1) / ns;

    size_t tot_sets = static_cast<size_t>(ns) * static_cast<size_t>(sets);
    std::vector<uint64_t> tags(tot_sets * 4, 0ULL);
    std::vector<uint8_t>  valid(tot_sets * 4, 0);
    std::vector<uint8_t>  dirty(tot_sets * 4, 0);
    std::vector<uint8_t>  plru(tot_sets, 0);

    for (uint32_t i = 0; i < n_events; i++) {
        uint64_t btt_line = blk_ids[i] >> 3; // 8 contiguous descriptors per 32B BTT burst!
        int bank = static_cast<int>(btt_line & 15ULL);
        int sc = (ns == 1) ? 0 : (bank % ns);
        uint64_t sc_key = (ns == 1) ? btt_line
            : ((btt_line >> 4) * static_cast<uint64_t>(max_banks) + static_cast<uint64_t>(bank / ns));

        uint32_t s = static_cast<uint32_t>(sc_key % static_cast<uint64_t>(sets));
        size_t gset = static_cast<size_t>(sc) * static_cast<size_t>(sets) + static_cast<size_t>(s);
        size_t base = gset * 4;

        int hw = -1;
        for (int w = 0; w < 4; w++) {
            if (valid[base + w] && tags[base + w] == btt_line) { hw = w; break; }
        }
        out->total_ops++;
        if (hw >= 0) {
            out->hits++;
            if (is_wr[i]) dirty[base + hw] = 1;
            plru[gset] = next_plru(plru[gset], static_cast<uint8_t>(hw));
        } else {
            out->misses++;
            int rep = -1;
            for (int w = 0; w < 4; w++) { if (!valid[base + w]) { rep = w; break; } }
            if (rep < 0) {
                rep = static_cast<int>(plru_victim(plru[gset]));
                if (dirty[base + rep]) out->dirty_evicts++;
            }
            valid[base + rep] = 1;
            dirty[base + rep] = is_wr[i] ? 1 : 0;
            tags[base + rep]  = btt_line;
            plru[gset] = next_plru(plru[gset], static_cast<uint8_t>(rep));
        }
    }
}

} // extern "C"
"""


class MtcStressOut(ctypes.Structure):
    _fields_ = [
        ("hits", ctypes.c_uint64),
        ("misses", ctypes.c_uint64),
        ("dirty_evicts", ctypes.c_uint64),
        ("total_ops", ctypes.c_uint64),
    ]


_LIB = None


def get_lib():
    global _LIB
    if _LIB is not None:
        return _LIB
    h = hashlib.sha256(_MTC_STRESS_CPP.encode()).hexdigest()[:10]
    so = SIM_DIR / f"libmtc_stress_{h}.so"
    cpp = SIM_DIR / f"mtc_stress_{h}.cpp"
    if not so.exists():
        cpp.write_text(_MTC_STRESS_CPP)
        tmp = SIM_DIR / f"libmtc_stress_{h}.{os.getpid()}.so"
        subprocess.run(["g++", "-O3", "-std=c++17", "-shared", "-fPIC", str(cpp), "-o", str(tmp)], check=True)
        os.replace(tmp, so)
    lib = ctypes.CDLL(str(so))
    lib.sim_mtc_single_pc.argtypes = [
        ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_uint32, ctypes.c_int, ctypes.c_int, ctypes.POINTER(MtcStressOut),
    ]
    _LIB = lib
    return lib


def run_one_wl(args_tuple: tuple[str, str]) -> tuple[str, dict]:
    workload, trace_dir_str = args_tuple
    lib = get_lib()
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

    out = {"category": CATEGORIES[workload], "4kb": {}, "512b": {}}

    for mkey, shift, bsz in [("4kb", 12, 4096), ("512b", 9, 512)]:
        blk = addrs >> np.uint64(shift)
        chg = np.empty(len(blk), dtype=bool)
        chg[0] = True
        chg[1:] = (blk[1:] != blk[:-1]) | (is_wr[1:] != is_wr[:-1])
        c_blk = np.ascontiguousarray(blk[chg], dtype=np.uint64)
        c_wr = np.ascontiguousarray(is_wr[chg], dtype=np.uint8)
        n_ev = len(c_blk)

        n_uniq_blks = int(len(np.unique(c_blk)))
        n_uniq_btt_lines = int(len(np.unique(c_blk >> np.uint64(3))))
        ws_mb = n_uniq_blks * bsz / (1024.0 * 1024.0)

        def _eval(n_sub: int, sets_per_sub: int) -> dict:
            st = MtcStressOut()
            lib.sim_mtc_single_pc(
                c_blk.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                c_wr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                ctypes.c_uint32(n_ev), ctypes.c_int(n_sub), ctypes.c_int(sets_per_sub),
                ctypes.byref(st),
            )
            tot = max(1, int(st.total_ops))
            hr = 100.0 * int(st.hits) / tot
            mr = 1.0 - (int(st.hits) / tot)
            # Metadata pin traffic per logical block access (assuming ~2.2x avg compressed burst size for ref %):
            ref_comp_bytes = (bsz / 2.2)
            meta_bytes_per_op = 32.0 * (int(st.misses) + int(st.dirty_evicts)) / tot
            meta_bw_oh_pct = 100.0 * meta_bytes_per_op / (ref_comp_bytes + meta_bytes_per_op)
            btt_lat_adder_ns = mr * 35.0
            return {
                "n_sub": n_sub,
                "sets_per_sub": sets_per_sub,
                "total_lines_cached": n_sub * sets_per_sub * 4,
                "hit_rate_pct": round(hr, 3),
                "miss_rate_pct": round(100.0 * mr, 3),
                "meta_bw_oh_at_2p2x_pct": round(meta_bw_oh_pct, 3),
                "btt_miss_lat_adder_ns": round(btt_lat_adder_ns, 2),
                "misses": int(st.misses),
                "dirty_evicts": int(st.dirty_evicts),
            }

        # (1) Single-PC-Folded: 4/8/16 KB MTC (32/64/128 sets @ N=1) + Single-Rail N=2/3/6 fixed 4KB/sc & fixed total 8KB/PC!
        folded = {}
        folded["N1_4KB"] = _eval(1, 32)
        folded["N1_8KB"] = _eval(1, 64)
        folded["N1_16KB"] = _eval(1, 128)
        for n_sub in (2, 3, 6):
            folded[f"N{n_sub}_fixed4KB_per_sc"] = _eval(n_sub, 32)
            folded[f"N{n_sub}_fixedTot8KB"] = _eval(n_sub, max(1, int(round(64 / n_sub))))
            folded[f"N{n_sub}_fixedTot16KB"] = _eval(n_sub, max(1, int(round(128 / n_sub))))

        # (2) Working-Set-Proportional MTC Coverage Sweep: 0.5%, 1.0%, 5.0%, 10.0% of unique BTT lines!
        # Also sweep N = 1, 2, 3, 6 at fixed total working-set coverage (to expose true N-way partitioning delta!)
        ws_prop = {}
        for cov_pct in (0.5, 1.0, 5.0, 10.0):
            # Total 4-way cache lines needed to cover cov_pct% of unique BTT lines
            tot_lines = max(4, int(round(n_uniq_btt_lines * (cov_pct / 100.0))))
            tot_sets = max(1, int(round(tot_lines / 4.0)))
            ckey = f"cov_{cov_pct:.1f}pct"
            ws_prop[ckey] = {}
            for n_sub in (1, 2, 3, 6):
                sets_sc = max(1, int(round(tot_sets / n_sub)))
                ws_prop[ckey][f"N{n_sub}"] = _eval(n_sub, sets_sc)

        out[mkey] = {
            "unique_blocks": n_uniq_blks,
            "unique_btt_lines": n_uniq_btt_lines,
            "working_set_mb": round(ws_mb, 2),
            "single_pc_folded": folded,
            "ws_proportional": ws_prop,
        }
    return workload, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace-dir", type=str, default=str(TRACES_DIR))
    ap.add_argument("--json", type=str, default=str(MASTER_JSON))
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    t0 = time.perf_counter()
    trace_dir = Path(args.trace_dir)
    sel_wls = [w for w in WORKLOADS if (trace_dir / f"{w}.llctrc").exists()]
    assert sel_wls, f"No matching *.llctrc traces in {trace_dir}"
    get_lib()
    per_wl = {}
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(run_one_wl, (w, str(trace_dir))) for w in sel_wls]
        for fut in as_completed(futs):
            w, r = fut.result()
            per_wl[w] = r

    per_wl = {w: per_wl[w] for w in sel_wls}
    nc = [w for w in sel_wls if CATEGORIES.get(w, "other") != "adversarial_crypto"] or sel_wls

    def _agg_block(vals_dicts):
        return {
            "hit_rate_pct": round(float(np.mean([x["hit_rate_pct"] for x in vals_dicts])), 3),
            "min_hit_rate_pct": round(float(np.min([x["hit_rate_pct"] for x in vals_dicts])), 3),
            "meta_bw_oh_at_2p2x_pct": round(float(np.mean([x["meta_bw_oh_at_2p2x_pct"] for x in vals_dicts])), 3),
            "btt_miss_lat_adder_ns": round(float(np.mean([x["btt_miss_lat_adder_ns"] for x in vals_dicts])), 2),
        }

    agg = {"4kb": {"single_pc_folded": {}, "ws_proportional": {}}, "512b": {"single_pc_folded": {}, "ws_proportional": {}}}
    w0 = sel_wls[0]
    for mkey in ("4kb", "512b"):
        agg[mkey]["mean_ws_mb_avg20"] = round(float(np.mean([per_wl[w][mkey]["working_set_mb"] for w in nc])), 2)
        agg[mkey]["min_ws_mb_avg21"] = round(float(np.min([per_wl[w][mkey]["working_set_mb"] for w in sel_wls])), 2)
        agg[mkey]["max_ws_mb_avg21"] = round(float(np.max([per_wl[w][mkey]["working_set_mb"] for w in sel_wls])), 2)

        for cfg in per_wl[w0][mkey]["single_pc_folded"]:
            agg[mkey]["single_pc_folded"][cfg] = {
                "avg20": _agg_block([per_wl[w][mkey]["single_pc_folded"][cfg] for w in nc]),
                "avg21": _agg_block([per_wl[w][mkey]["single_pc_folded"][cfg] for w in sel_wls]),
            }
        for ckey in per_wl[w0][mkey]["ws_proportional"]:
            agg[mkey]["ws_proportional"][ckey] = {}
            for nk in ("N1", "N2", "N3", "N6"):
                agg[mkey]["ws_proportional"][ckey][nk] = {
                    "avg20": _agg_block([per_wl[w][mkey]["ws_proportional"][ckey][nk] for w in nc]),
                    "avg21": _agg_block([per_wl[w][mkey]["ws_proportional"][ckey][nk] for w in sel_wls]),
                }

    stress_data = {
        "note": "Working-set-scaled & Single-PC-folded MTC rigor stress tests eliminating the small-trace (<57 MB) vs 32-PC MTC (128-512 MB coverage) artifact!",
        "trace_dir": str(trace_dir),
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "aggregate": agg,
        "per_workload": per_wl,
    }

    # Merge into master JSON
    json_path = Path(args.json)
    master = json.loads(json_path.read_text())
    master["mtc_working_set_stress"] = stress_data
    json_path.write_text(json.dumps(master, indent=2))
    print(f"=== MTC WORKING-SET STRESS COMPLETE in {stress_data['elapsed_s']}s -> merged into {json_path} ===", flush=True)

    for mkey in ("4kb", "512b"):
        print(f"\n--- {mkey.upper()} SINGLE-PC-FOLDED (Trace WS = {agg[mkey]['min_ws_mb_avg21']:.1f}-{agg[mkey]['max_ws_mb_avg21']:.1f} MB, mean {agg[mkey]['mean_ws_mb_avg20']:.1f} MB) ---")
        for cfg in ["N1_4KB", "N1_8KB", "N1_16KB", "N2_fixed4KB_per_sc", "N3_fixed4KB_per_sc", "N6_fixed4KB_per_sc", "N2_fixedTot8KB", "N3_fixedTot8KB", "N6_fixedTot8KB"]:
            x = agg[mkey]["single_pc_folded"][cfg]["avg20"]
            print(f"  {cfg:22s} | Hit={x['hit_rate_pct']:6.2f}% (min={x['min_hit_rate_pct']:5.1f}%) | MetaBW_OH={x['meta_bw_oh_at_2p2x_pct']:5.2f}% | BTT_Lat=+{x['btt_miss_lat_adder_ns']:.2f}ns")
        print(f"--- {mkey.upper()} WORKING-SET-PROPORTIONAL COVERAGE (0.5% / 1% / 5% / 10% of Trace WS = 128-256MB MTC vs 1.3-50GB HBM3E!) ---")
        for ckey in ["cov_0.5pct", "cov_1.0pct", "cov_5.0pct", "cov_10.0pct"]:
            r = agg[mkey]["ws_proportional"][ckey]
            print(
                f"  {ckey:12s} | N1={r['N1']['avg20']['hit_rate_pct']:6.2f}% (BW_OH={r['N1']['avg20']['meta_bw_oh_at_2p2x_pct']:.2f}%, +{r['N1']['avg20']['btt_miss_lat_adder_ns']:.2f}ns) "
                f"| N2={r['N2']['avg20']['hit_rate_pct']:6.2f}% | N3={r['N3']['avg20']['hit_rate_pct']:6.2f}% | N6={r['N6']['avg20']['hit_rate_pct']:6.2f}%"
            )


if __name__ == "__main__":
    main()
