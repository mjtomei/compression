#!/usr/bin/env python3
"""Pass 2 Stage A (CPU-Only, ZERO GPU touch!):
Stream all 21 large-footprint .llctrc traces from /home/matt/arch_sim/traces_large/
via np.memmap (<400 MB/worker, 4 workers -> <2 GB total RAM) and extract:
  1. Exact unique 4KB pages, complete 4KB pages, unique 512B blocks, working-set MB.
  2. Exact 1-bit zero/const-u32 bypass rates (complete & touched 4KB / 512B + dynamic).
  3. Real empirical overwrite compressed-size deltas on multi-written 4KB pages & 512B blocks
     (LZ4 & zstd -3) directly on the 10M-15M record large-footprint traces!
  4. Classical compressibility sanity check (LZ4 & zstd -3 on 64 strided complete 4KB pages
     from each large trace) for comparison against Pass 1 small traces.

Writes NEW /home/matt/compression/hbm_sys_sim/trace_profile_21wl_large.json
(NEVER overwrites baseline trace_profile_21wl.json or page_byte_dists.npz!).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import lz4.block
import numpy as np
import zstandard as zstd

sys.path.insert(0, "/home/matt/compression")
from build_hbm_real_mem_pages import CATEGORIES, REC_DTYPE, WORKLOADS, strided_indices

OUT_PATH = Path("/home/matt/compression/hbm_sys_sim/trace_profile_21wl_large.json")
LARGE_TRACES_DIR = Path("/home/matt/arch_sim/traces_large")


def profile_one_large_trace(args_tuple: tuple[str, str]) -> tuple[str, dict]:
    w, trace_dir_str = args_tuple
    t0 = time.perf_counter()
    c_lz4 = lambda b: lz4.block.compress(b, store_size=False)
    c_z3 = zstd.ZstdCompressor(level=3, write_checksum=False, write_content_size=False).compress

    tp = Path(trace_dir_str) / f"{w}.llctrc"
    arr = np.memmap(tp, dtype=REC_DTYPE, mode="r", offset=64)
    n_rec = len(arr)

    addrs = np.array(arr["line_addr"], dtype=np.uint64)
    flags = np.array(arr["flags"], dtype=np.uint32)
    vm = np.array(arr["valid_mask"], dtype=np.uint32)
    valid_idx = np.flatnonzero(vm == 15)
    if len(valid_idx) < n_rec:
        addrs = addrs[valid_idx]
        flags = flags[valid_idx]
    else:
        valid_idx = None

    is_wr = (flags & 3) == 1
    line256 = addrs & ~np.uint64(255)
    p4k = addrs >> np.uint64(12)
    b512 = addrs >> np.uint64(9)

    n_v = len(addrs)
    rec_is_const = np.zeros(n_v, dtype=bool)
    rec_is_zero = np.zeros(n_v, dtype=bool)
    rec_const_val = np.zeros(n_v, dtype=np.uint32)
    for s in range(0, n_v, 100000):
        e = min(n_v, s + 100000)
        d = np.array(arr["data"][s:e] if valid_idx is None else arr["data"][valid_idx[s:e]]).view(np.uint32)
        c = np.all(d == d[:, :1], axis=1)
        rec_is_const[s:e] = c
        rec_const_val[s:e] = d[:, 0]
        rec_is_zero[s:e] = c & (d[:, 0] == 0)

    rev_l = line256[::-1]
    u_l, rev_i = np.unique(rev_l, return_index=True)
    orig_i = (n_v - 1) - rev_i
    u_const = rec_is_const[orig_i]
    u_val = rec_const_val[orig_i]
    u_zero = rec_is_zero[orig_i]

    # Complete 4KB pages (all 16 sublines)
    u_p4 = u_l >> np.uint64(12)
    up4, fp4, cp4 = np.unique(u_p4, return_index=True, return_counts=True)
    m4 = cp4 == 16
    fs4 = fp4[m4]
    n_full4 = int(len(fs4))
    if n_full4 > 0:
        offs16 = np.arange(16, dtype=np.int64)[None, :]
        g4 = fs4[:, None] + offs16
        all_c4 = np.all(u_const[g4], axis=1)
        same_v4 = np.all(u_val[g4] == u_val[g4[:, :1]], axis=1)
        const_4k = all_c4 & same_v4
        zero_4k = np.all(u_zero[g4], axis=1)
        const_4k_pct = 100.0 * float(const_4k.sum()) / n_full4
        zero_4k_pct = 100.0 * float(zero_4k.sum()) / n_full4
    else:
        const_4k_pct, zero_4k_pct = 0.0, 0.0

    seg_const4 = np.logical_and.reduceat(u_const, fp4)
    seg_samev4 = np.logical_and.reduceat(u_val == np.repeat(u_val[fp4], cp4), fp4)
    touched_const_4k_pct = 100.0 * float((seg_const4 & seg_samev4).sum()) / max(1, len(up4))

    # Complete 512B blocks
    u_b5 = u_l >> np.uint64(9)
    ub5, fp5, cp5 = np.unique(u_b5, return_index=True, return_counts=True)
    m5 = cp5 == 2
    fs5 = fp5[m5]
    n_full5 = int(len(fs5))
    if n_full5 > 0:
        const_512 = u_const[fs5] & u_const[fs5 + 1] & (u_val[fs5] == u_val[fs5 + 1])
        zero_512 = u_zero[fs5] & u_zero[fs5 + 1]
        const_512_pct = 100.0 * float(const_512.sum()) / n_full5
        zero_512_pct = 100.0 * float(zero_512.sum()) / n_full5
    else:
        const_512_pct, zero_512_pct = 0.0, 0.0

    seg_const5 = np.logical_and.reduceat(u_const, fp5)
    seg_samev5 = np.logical_and.reduceat(u_val == np.repeat(u_val[fp5], cp5), fp5)
    touched_const_512_pct = 100.0 * float((seg_const5 & seg_samev5).sum()) / max(1, len(ub5))

    dyn_const_rec_pct = 100.0 * float(rec_is_const.sum()) / max(1, n_v)
    dyn_zero_rec_pct = 100.0 * float(rec_is_zero.sum()) / max(1, n_v)

    # Sanity check classical LZ4 / zstd-3 ratio on up to 64 non-trivial complete 4KB pages from traces_large/
    large_sample_lz4_x, large_sample_z3_x = None, None
    if n_full4 > 0:
        nt_fs4 = fs4[~const_4k]
        if len(nt_fs4) > 0:
            pick = nt_fs4[strided_indices(len(nt_fs4), min(64, len(nt_fs4)))]
            lz_sum, z3_sum = 0, 0
            for f_pos in pick:
                raw_rows = orig_i[f_pos : f_pos + 16]
                if valid_idx is not None:
                    raw_rows = valid_idx[raw_rows]
                pg_bytes = np.array(arr["data"][raw_rows], dtype=np.uint8).tobytes()
                lz_sum += min(len(c_lz4(pg_bytes)), 4096) + 4
                z3_sum += min(len(c_z3(pg_bytes)), 4100)
            large_sample_lz4_x = round((len(pick) * 4096.0) / max(1, lz_sum), 3)
            large_sample_z3_x = round((len(pick) * 4096.0) / max(1, z3_sum), 3)

    # Real empirical overwrite size changes on repeated dirty writebacks
    wr_pos = np.flatnonzero(is_wr)
    wr_p4 = p4k[wr_pos]
    wr_b5 = b512[wr_pos]
    up4_wr, cp4_wr = np.unique(wr_p4, return_counts=True)
    hot_p4 = up4_wr[cp4_wr >= 2]
    if len(hot_p4) > 128:
        hot_p4 = hot_p4[strided_indices(len(hot_p4), 128)]
    hot_p4_set = set(hot_p4.tolist())

    ub5_wr, cp5_wr = np.unique(wr_b5, return_counts=True)
    hot_b5 = ub5_wr[cp5_wr >= 2]
    if len(hot_b5) > 256:
        hot_b5 = hot_b5[strided_indices(len(hot_b5), 256)]
    hot_b5_set = set(hot_b5.tolist())

    p4_buf, p4_prev_b = {}, {}
    d4_lz4, d4_z3 = [], []
    b5_buf, b5_prev_b = {}, {}
    d5_lz4, d5_z3 = [], []

    mask_hot = np.isin(p4k, hot_p4) | np.isin(b512, hot_b5)
    hot_idx = np.flatnonzero(mask_hot)
    if len(hot_idx) > 60000:
        hot_idx = hot_idx[strided_indices(len(hot_idx), 60000)]

    for k_i in hot_idx:
        raw_i = int(valid_idx[k_i]) if valid_idx is not None else int(k_i)
        a = int(addrs[k_i])
        wflag = bool(is_wr[k_i])
        pg = a >> 12
        sub16 = (a >> 8) & 15
        blk5 = a >> 9
        sub2 = (a >> 8) & 1
        dat = np.array(arr["data"][raw_i], dtype=np.uint8)

        if pg in hot_p4_set:
            buf = p4_buf.get(pg)
            if buf is None:
                buf = np.zeros((16, 256), dtype=np.uint8)
                p4_buf[pg] = buf
            buf[sub16] = dat
            if wflag:
                raw_b = buf.tobytes()
                l_b = min(128, (min(len(c_lz4(raw_b)), 4096) + 4 + 31) // 32)
                if l_b > 126:
                    l_b = 128
                z_b = min(128, (min(len(c_z3(raw_b)), 4100) + 31) // 32)
                if z_b > 126:
                    z_b = 128
                prev = p4_prev_b.get(pg)
                if prev is not None:
                    d4_lz4.append(l_b - prev[0])
                    d4_z3.append(z_b - prev[1])
                p4_prev_b[pg] = (l_b, z_b)

        if blk5 in hot_b5_set:
            buf5 = b5_buf.get(blk5)
            if buf5 is None:
                buf5 = np.zeros((2, 256), dtype=np.uint8)
                b5_buf[blk5] = buf5
            buf5[sub2] = dat
            if wflag:
                raw_b = buf5.tobytes()
                l_b = min(16, (min(len(c_lz4(raw_b)), 512) + 2 + 31) // 32)
                if l_b > 15:
                    l_b = 16
                z_b = min(16, (min(len(c_z3(raw_b)), 514) + 31) // 32)
                if z_b > 15:
                    z_b = 16
                prev = b5_prev_b.get(blk5)
                if prev is not None:
                    d5_lz4.append(l_b - prev[0])
                    d5_z3.append(z_b - prev[1])
                b5_prev_b[blk5] = (l_b, z_b)

    def _ow_stats(deltas):
        if not deltas:
            return {"n_ow": 0, "p_grow": 0.0, "p_shrink": 0.0, "p_same": 1.0, "std_delta_bursts": 0.0, "mean_abs_delta_bursts": 0.0}
        a = np.array(deltas, dtype=np.float64)
        return {
            "n_ow": int(len(a)),
            "p_grow": round(float(np.mean(a > 0)), 4),
            "p_shrink": round(float(np.mean(a < 0)), 4),
            "p_same": round(float(np.mean(a == 0)), 4),
            "std_delta_bursts": round(float(np.std(a)), 3),
            "mean_abs_delta_bursts": round(float(np.mean(np.abs(a))), 3),
        }

    del arr
    prof = {
        "category": CATEGORIES[w],
        "n_valid_records": int(n_v),
        "n_writebacks": int(is_wr.sum()),
        "write_frac_pct": round(100.0 * float(is_wr.sum()) / max(1, n_v), 2),
        "unique_4kb_pages": int(len(up4)),
        "working_set_4kb_mb": round(len(up4) * 4096.0 / (1024.0 * 1024.0), 2),
        "complete_4kb_pages": int(n_full4),
        "unique_512b_blocks": int(len(ub5)),
        "complete_512b_blocks": int(n_full5),
        "const_u32_4kb_complete_pct": round(const_4k_pct, 2),
        "zero_4kb_complete_pct": round(zero_4k_pct, 2),
        "const_u32_4kb_touched_pct": round(touched_const_4k_pct, 2),
        "const_u32_512b_complete_pct": round(const_512_pct, 2),
        "zero_512b_complete_pct": round(zero_512_pct, 2),
        "const_u32_512b_touched_pct": round(touched_const_512_pct, 2),
        "dyn_const_256b_rec_pct": round(dyn_const_rec_pct, 2),
        "dyn_zero_256b_rec_pct": round(dyn_zero_rec_pct, 2),
        "large_sample_lz4_4kb_x": large_sample_lz4_x,
        "large_sample_zstd3_4kb_x": large_sample_z3_x,
        "overwrite_4kb_lz4": _ow_stats(d4_lz4),
        "overwrite_4kb_zstd3": _ow_stats(d4_z3),
        "overwrite_512b_lz4": _ow_stats(d5_lz4),
        "overwrite_512b_zstd3": _ow_stats(d5_z3),
    }
    print(
        f"  [PROF-LARGE] {w:22s} | WS={prof['working_set_4kb_mb']:6.1f}MB ({n_v/1e6:4.1f}M) | "
        f"4KB_const={const_4k_pct:5.1f}% wr={prof['write_frac_pct']:4.1f}% | "
        f"OW4_z3 grow={prof['overwrite_4kb_zstd3']['p_grow']:.2f} std={prof['overwrite_4kb_zstd3']['std_delta_bursts']:.1f}B | "
        f"z3_sample={large_sample_z3_x}x ({time.perf_counter()-t0:.1f}s)",
        flush=True,
    )
    return w, prof


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace-dir", type=str, default=str(LARGE_TRACES_DIR))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", type=str, default=str(OUT_PATH))
    args = ap.parse_args()

    t0 = time.perf_counter()
    tdir = Path(args.trace_dir)
    sel_wls = [w for w in WORKLOADS if (tdir / f"{w}.llctrc").exists()]
    print(f"=== Pass 2 Stage A: Profiling {len(sel_wls)} large traces in {tdir} ({args.workers} workers, CPU-only) ===", flush=True)

    profiles = {}
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(profile_one_large_trace, (w, str(tdir))) for w in sel_wls]
        for fut in as_completed(futs):
            w, p = fut.result()
            profiles[w] = p

    profiles = {w: profiles[w] for w in sel_wls}
    out = {
        "schema": "trace_profile_21wl_large_v1",
        "trace_dir": str(tdir),
        "n_workloads": len(sel_wls),
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "workloads": profiles,
    }
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(f"=== Pass 2 Stage A COMPLETE in {out['elapsed_s']}s -> {args.out} ===", flush=True)


if __name__ == "__main__":
    main()
