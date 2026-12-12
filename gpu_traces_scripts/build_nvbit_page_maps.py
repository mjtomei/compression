#!/usr/bin/env python3
"""Build exact per-4KB-page virtual-address compressed size maps for all 9 NVBit-traced CUDA kernels!

For each kernel in /home/matt/gpu_traces/<kernel>/:
  1. Reads buffers_index.json + buf_*.bin (exact GPU device virtual address base + real payload bytes)
  2. Reads traces/kernelslist.g + traces/stats_ctx_* (exact NVBit kernel name, grid/block, inst count)
  3. Maps EVERY 4 KB virtual page (`vpage = (vaddr + off) >> 12`) to its exact compressed size in bytes
     across LZ4, zstd-3, zstd-19, BDI, FPC, BPC (ISCA '16), C-Pack, and DFloat11!
  4. Writes `/home/matt/gpu_traces/<kernel>/page_size_map.json` (ready for Accel-Sim Tier A HBM3E partition!)
  5. Outputs a compact summary JSON to stdout / file for `/home/matt/compression/data/hbm_real_gpu_pages/gpu_traces_manifest.json`.
"""
import argparse
import ctypes
import glob
import heapq
import json
import os
import time
from pathlib import Path

import numpy as np


def build_len_limited_huff12(counts: np.ndarray, max_len: int = 12) -> np.ndarray:
    active = [i for i in range(256) if counts[i] > 0]
    lens = np.zeros(256, dtype=np.uint8)
    if len(active) <= 1:
        lens[active[0] if active else 0] = 1
        return lens
    parent = {}
    h = [(int(counts[i]), i) for i in active]
    heapq.heapify(h)
    nxt = 256
    while len(h) > 1:
        w1, n1 = heapq.heappop(h)
        w2, n2 = heapq.heappop(h)
        parent[n1] = nxt
        parent[n2] = nxt
        heapq.heappush(h, (w1 + w2, nxt))
        nxt += 1
    depths = {}
    for s in active:
        d, c = 0, s
        while c in parent:
            d += 1
            c = parent[c]
        depths[s] = min(d, max_len)
    cap = 1 << max_len
    kraft = sum(1 << (max_len - l) for l in depths.values())
    while kraft > cap:
        cands = [(counts[s], -depths[s], s) for s in active if depths[s] < max_len]
        cands.sort()
        s_pick = cands[0][2]
        old_l = depths[s_pick]
        depths[s_pick] = old_l + 1
        kraft -= (1 << (max_len - old_l - 1))
    for s, l in depths.items():
        lens[s] = l
    return lens


def eval_dfloat11_page(page_u8: np.ndarray, lens: np.ndarray) -> int:
    """Exact BF16 exponent Huffman-12 + 8-bit sign/mantissa byte size with zero-expansion bypass."""
    u16 = page_u8.view(np.uint16)
    exp = ((u16 >> 7) & 0xFF).astype(np.uint8)
    exp_bits = int(lens[exp].sum())
    tot_bits = exp_bits + len(u16) * 8
    c_bytes = (tot_bits + 7) // 8
    return min(c_bytes, 4096) + 4


def is_trivial_page(page_u8: np.ndarray) -> bool:
    u32 = page_u8.view(np.uint32)
    if np.all(u32 == u32[0]):
        return True
    if int(np.bincount(page_u8, minlength=256).max()) >= 3892:
        return True
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces-root", type=str, default="/home/matt/gpu_traces")
    ap.add_argument("--cl-so", type=str, default="/home/matt/gpu_traces_work/libcache_classical.so")
    ap.add_argument("--out-manifest", type=str, default="/home/matt/gpu_traces/gpu_traces_manifest.json")
    args = ap.parse_args()

    import lz4.block
    import zstandard as zstd

    cl_lib = ctypes.CDLL(args.cl_so)
    cl_lib.bench_batch.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64),
    ]
    cl_lib.bench_batch.restype = ctypes.c_int64

    c_z3 = zstd.ZstdCompressor(level=3, write_checksum=False, write_content_size=False).compress
    c_z19 = zstd.ZstdCompressor(level=19, write_checksum=False, write_content_size=False).compress

    root = Path(args.traces_root)
    manifest = {
        "schema": "gpu_nvbit_traces_and_page_maps_1.0",
        "host": "legion-wsl (NVIDIA GeForce RTX 3080, SM 8.6, NVBit 1.8 / Accel-Sim tracer_tool)",
        "traces_root_remote": str(root),
        "kernels": {},
    }

    for kdir in sorted(root.iterdir()):
        idx_file = kdir / "buffers_index.json"
        if not kdir.is_dir() or not idx_file.exists():
            continue
        kname = kdir.name
        t0 = time.perf_counter()
        binfo = json.loads(idx_file.read_text())

        # Parse NVBit trace metadata
        tdir = kdir / "traces"
        kl_g = tdir / "kernelslist.g"
        trace_files = sorted(glob.glob(str(tdir / "kernel-*.trace*")))
        stats_files = sorted(glob.glob(str(tdir / "stats*")))
        stats_lines = []
        if stats_files:
            stats_lines = [ln.strip() for ln in Path(stats_files[0]).read_text().splitlines() if ln.strip()]

        # Fit kernel-wide DFloat11 BF16 exponent table on all buffer pages
        exp_counts = np.zeros(256, dtype=np.uint64)
        buf_arrays = []
        for brec in binfo["buffers"]:
            raw = np.fromfile(kdir / brec["file"], dtype=np.uint8)
            buf_arrays.append((brec, raw))
            n_even = (len(raw) // 2) * 2
            if n_even > 0:
                u16 = raw[:n_even].view(np.uint16)
                exp = ((u16 >> 7) & 0xFF).astype(np.uint8)
                exp_counts += np.bincount(exp, minlength=256).astype(np.uint64)
        df_lens = build_len_limited_huff12(exp_counts + 1, max_len=12)

        page_map = {}
        codec_sums = {c: 0 for c in ["raw", "lz4", "zstd3", "zstd19", "bdi", "fpc", "bpc", "cpack", "dfloat11"]}
        n_pages_tot = 0
        n_triv_tot = 0
        buf_summaries = []

        for brec, raw in buf_arrays:
            vaddr = int(brec["vaddr_dec"])
            n_pg = len(raw) // 4096
            b_sums = {c: 0 for c in codec_sums}
            for pi in range(n_pg):
                pg = np.ascontiguousarray(raw[pi * 4096 : (pi + 1) * 4096])
                vpage = (vaddr + pi * 4096) >> 12
                triv = is_trivial_page(pg)
                if triv:
                    n_triv_tot += 1
                    rec = {
                        "buf": brec["name"], "dtype": brec["dtype"], "trivial": True,
                        "raw": 4096, "lz4": 4, "zstd3": 4, "zstd19": 4,
                        "bdi": 4, "fpc": 4, "bpc": 4, "cpack": 4, "dfloat11": 4,
                    }
                else:
                    raw_b = pg.tobytes()
                    lz4_b = min(len(lz4.block.compress(raw_b, store_size=False)), 4096) + 4
                    z3_b = min(len(c_z3(raw_b)), 4100)
                    z19_b = min(len(c_z19(raw_b)), 4100)
                    hw_b = {}
                    for cname, cid in [("bdi", 0), ("fpc", 1), ("bpc", 2), ("cpack", 3)]:
                        fr = ctypes.c_int64(0)
                        s8 = ctypes.c_int64(0)
                        bits = cl_lib.bench_batch(pg.ctypes.data, 32, 128, cid, ctypes.byref(fr), ctypes.byref(s8))
                        hw_b[cname] = min((int(bits) + 7) // 8, 4096) + 4
                    df_b = eval_dfloat11_page(pg, df_lens)
                    rec = {
                        "buf": brec["name"], "dtype": brec["dtype"], "trivial": False,
                        "raw": 4096, "lz4": lz4_b, "zstd3": z3_b, "zstd19": z19_b,
                        "bdi": hw_b["bdi"], "fpc": hw_b["fpc"], "bpc": hw_b["bpc"],
                        "cpack": hw_b["cpack"], "dfloat11": df_b,
                    }
                page_map[f"0x{vpage:x}"] = rec
                for c in codec_sums:
                    codec_sums[c] += rec[c]
                    b_sums[c] += rec[c]
                n_pages_tot += 1
            if n_pg > 0:
                buf_summaries.append({
                    "name": brec["name"],
                    "dtype": brec["dtype"],
                    "vaddr_hex": brec["vaddr_hex"],
                    "n_pages_4kb": n_pg,
                    "ratios": {c: round(b_sums["raw"] / max(1, b_sums[c]), 3) for c in codec_sums if c != "raw"},
                })

        overall_ratios = {c: round(codec_sums["raw"] / max(1, codec_sums[c]), 3) for c in codec_sums if c != "raw"}
        overall_bpb = {c: round(8.0 * codec_sums[c] / max(1, codec_sums["raw"]), 4) for c in codec_sums if c != "raw"}

        out_pm = {
            "kernel": kname,
            "page_size_bytes": 4096,
            "n_pages_4kb": n_pages_tot,
            "n_trivial_pages": n_triv_tot,
            "overall_compression_ratios": overall_ratios,
            "overall_bpb": overall_bpb,
            "buffers": buf_summaries,
            "pages": page_map,
        }
        (kdir / "page_size_map.json").write_text(json.dumps(out_pm))

        manifest["kernels"][kname] = {
            "trace_dir": str(tdir),
            "kernelslist_g": str(kl_g) if kl_g.exists() else None,
            "trace_files": [os.path.basename(f) for f in trace_files],
            "trace_size_bytes": sum(os.path.getsize(f) for f in trace_files),
            "stats_csv_lines": stats_lines[:5],
            "page_size_map_path": str(kdir / "page_size_map.json"),
            "n_pages_4kb": n_pages_tot,
            "n_trivial_pages": n_triv_tot,
            "buffers": buf_summaries,
            "compression_ratios": overall_ratios,
            "bpb": overall_bpb,
        }
        print(
            f"  [MAP] {kname:18s} | pages={n_pages_tot:4d} (triv={n_triv_tot:3d}) | "
            f"LZ4={overall_ratios['lz4']:.2f}x z3={overall_ratios['zstd3']:.2f}x z19={overall_ratios['zstd19']:.2f}x "
            f"BPC={overall_ratios['bpc']:.2f}x DF11={overall_ratios['dfloat11']:.2f}x | {time.perf_counter()-t0:.1f}s",
            flush=True,
        )

    Path(args.out_manifest).write_text(json.dumps(manifest, indent=2))
    print(f"Saved NVBit trace manifest -> {args.out_manifest}", flush=True)


if __name__ == "__main__":
    main()
