#!/usr/bin/env python3
"""Build a 100% DISJOINT 32 MB Realistic Memory/Cache-Line Workload Training Mix
and blend it with our 14-domain universal corpus -> data/_cache_univ_plus_mem_256mb.bin!

Strictly disjoint from eval MemTrace-6:
  - Different RNG seed (99991 vs 20261201)
  - Randomized canonical 48-bit virtual address bases per page (0x55../0x56../0x7f.. randomized!)
  - Diverse C struct layouts (varying field widths, timestamps, floats, tags, counters)
  - Diverse BF16 activations (varying sparsity 20%-80%, layer scales, positive/signed)
  - Diverse FP32 tensors (varying frequencies, multi-channel strided, gradients, activations)
  - Diverse 64-bit x86-64/ARM64 PTEs + sorted CSR/B-tree index blocks
  - Real .rodata/.got/.data slices from DIFFERENT system binaries (/usr/bin/python3, /usr/bin/gcc, /usr/lib/x86_64-linux-gnu/libc.so.6 — NEVER /usr/bin/sqlite3!)
"""
import struct
import time
from pathlib import Path
import numpy as np

DATA_DIR = Path("/home/matt/compression/data")
OUT_MEM = DATA_DIR / "_cache_mem_train_32mb.bin"
UNIV_IN = DATA_DIR / "_cache_univ_14dom_224mb.bin"
OUT_MIX = DATA_DIR / "_cache_univ_plus_mem_256mb.bin"


def build_disjoint_mem_train(mb_total: int = 36):
    t0 = time.perf_counter()
    rng = np.random.default_rng(99991)  # Strictly disjoint seed from eval MemTrace-6!
    n_blocks_4k_each = (mb_total * 1024 * 1024) // (6 * 4096)  # ~1536 x 4KB = 6 MB per category!
    blocks = []

    # 1. Pointer-rich heap & linked nodes (6 MB, randomized 48-bit VA bases per 4KB page!)
    for _ in range(n_blocks_4k_each):
        buf = bytearray(4096)
        base_h = (int(rng.integers(0x550000, 0x7FFF00)) << 24)
        base_t = (int(rng.integers(0x7F0000, 0x7FFFFF)) << 24)
        tptrs = [base_t + int(rng.integers(1, 64)) * 0x80 for _ in range(12)]
        cur = base_h
        for i in range(64):
            kind = i % 5
            if kind == 4:
                for j in range(8):
                    p = 0 if rng.random() < 0.22 else (base_h + int(rng.integers(0, 8192)) * 64)
                    struct.pack_into("<Q", buf, i * 64 + j * 8, p)
            else:
                np_ = cur + 64 * int(rng.choice([1, 1, 2, 3, 4, -1, -2])) if rng.random() > 0.1 else 0
                pp_ = cur - 64 if rng.random() > 0.1 else 0
                tp_ = tptrs[int(rng.integers(0, len(tptrs)))]
                rc = int(rng.choice([0, 1, 1, 2, 3, 5, 8, 32]))
                fl = int(rng.integers(0, 256)) | (int(rng.integers(0, 128)) << 16)
                v0 = int(rng.integers(-2000, 2000)) & 0xFFFFFFFFFFFFFFFF
                v1 = int(rng.integers(0, 1 << 20))
                ap = base_h + int(rng.integers(0, 256)) * 256 if rng.random() > 0.35 else 0
                struct.pack_into("<QQQQQQQQ", buf, i * 64, np_, pp_, tp_, rc, fl, v0, v1, ap)
                cur += 64
        blocks.append(np.frombuffer(bytes(buf), dtype=np.uint8).copy())
    print(f"  [1/6] ptr_heap: {len(blocks)*4/1024:.1f} MB ({time.perf_counter()-t0:.1f}s)", flush=True)

    # 2. Diverse 64B C structs (6 MB, randomized schemas & tags!)
    tag_pool = [b"worker-01\x00\x00\x00", b"req-http2\x00\x00\x00", b"rpc-grpc\x00\x00\x00\x00",
                b"storage-0\x00\x00\x00", b"index-btr\x00\x00\x00", b"tx-commit\x00\x00\x00",
                b"gpu-kern0\x00\x00\x00", b"mem-alloc\x00\x00\x00"]
    for _ in range(n_blocks_4k_each):
        buf = bytearray(4096)
        ts = int(rng.integers(1600000000, 1900000000)) * 1_000_000_000
        uid = int(rng.integers(1000, 500000))
        c0, c1 = float(rng.uniform(-90, 90)), float(rng.uniform(-180, 180))
        for i in range(64):
            ts += int(rng.integers(100, 100000))
            uid += int(rng.choice([0, 1, 1, 2, 4, -1]))
            st = int(rng.choice([0, 1, 200, 201, 301, 400, 403, 502]))
            f0 = float(c0 + rng.normal(0, 0.05))
            f1 = float(c1 + rng.normal(0, 0.05))
            f2 = float(rng.normal(0.0, 5.0))
            f3 = float(rng.exponential(1.2))
            ln = int(rng.integers(16, 16384))
            vr = int(rng.integers(1, 8))
            tg = tag_pool[int(rng.integers(0, len(tag_pool)))]
            struct.pack_into("<QIIIffffHH12sIII", buf, i * 64,
                             ts, uid, i, st, f0, f1, f2, f3, ln, vr, tg,
                             int(rng.integers(0, 32)), int(rng.choice([0, 0, 0, 1])), 0)
        blocks.append(np.frombuffer(bytes(buf), dtype=np.uint8).copy())
    print(f"  [2/6] c_structs: {n_blocks_4k_each*4/1024:.1f} MB ({time.perf_counter()-t0:.1f}s)", flush=True)

    # 3. BF16 activations & weights (6 MB, varying sparsity & channel scales!)
    for _ in range(n_blocks_4k_each):
        ch_s = np.exp(rng.normal(-1.0, 0.8, size=(32,))).astype(np.float32)
        arr = np.zeros((64, 32), dtype=np.float32)
        sp_thr = float(rng.uniform(0.0, 0.7))
        for i in range(64):
            z = rng.normal(0.0, 1.0, size=(32,)).astype(np.float32)
            if i % 2 == 0:
                arr[i] = (np.maximum(0.0, z - sp_thr) ** 2) * ch_s
            else:
                arr[i] = z * ch_s
        u32 = arr.view(np.uint32)
        bf16 = ((u32 + np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16)).astype(np.uint16)
        blocks.append(np.frombuffer(bf16.tobytes(), dtype=np.uint8).copy())
    print(f"  [3/6] bf16_act: {n_blocks_4k_each*4/1024:.1f} MB ({time.perf_counter()-t0:.1f}s)", flush=True)

    # 4. Smooth FP32 tensors / gradients / physics fields (6 MB!)
    t_grid = np.linspace(0, 1, 16, dtype=np.float32)
    for _ in range(n_blocks_4k_each):
        arr = np.zeros((64, 16), dtype=np.float32)
        freq = float(rng.uniform(0.05, 0.5))
        for i in range(64):
            amp = float(rng.uniform(0.05, 10.0))
            dc = float(rng.normal(0.0, 3.0))
            sl = float(rng.normal(0.0, 0.5))
            noise = rng.normal(0.0, 0.01 * amp, size=(16,)).astype(np.float32)
            arr[i] = dc + amp * np.sin(2 * np.pi * (freq * t_grid + i * 0.05)) + sl * t_grid + noise
        blocks.append(np.frombuffer(arr.tobytes(), dtype=np.uint8).copy())
    print(f"  [4/6] fp32_tensor: {n_blocks_4k_each*4/1024:.1f} MB ({time.perf_counter()-t0:.1f}s)", flush=True)

    # 5. Page Table Entries (x86-64/ARM64) & sorted CSR / B-tree indices (6 MB!)
    for _ in range(n_blocks_4k_each):
        buf = bytearray(4096)
        pfn = int(rng.integers(0x1000, 0x800000))
        idx_v = int(rng.integers(0, 100000))
        fl_base = (int(rng.choice([0, 1])) << 63) | int(rng.choice([0x67, 0x27, 0x65, 0x07]))
        for i in range(64):
            if i % 2 == 0:
                for j in range(8):
                    if rng.random() < 0.15:
                        pte = 0
                    else:
                        pfn += int(rng.choice([1, 1, 1, 2, 4, 8, 32]))
                        pte = fl_base | ((pfn & 0xFFFFFFFFF) << 12)
                    struct.pack_into("<Q", buf, i * 64 + j * 8, pte)
            else:
                for j in range(16):
                    idx_v += int(rng.integers(1, 64))
                    struct.pack_into("<I", buf, i * 64 + j * 4, idx_v & 0xFFFFFFFF)
        blocks.append(np.frombuffer(bytes(buf), dtype=np.uint8).copy())
    print(f"  [5/6] pte_idx: {n_blocks_4k_each*4/1024:.1f} MB ({time.perf_counter()-t0:.1f}s)", flush=True)

    # 6. Disjoint real system ELF binaries (.rodata/.got/.rela) — NEVER /usr/bin/sqlite3!
    cand_bins = [Path(p) for p in ["/usr/bin/python3", "/usr/bin/gcc", "/usr/bin/git", "/usr/bin/tar", "/usr/bin/bash", "/usr/bin/zstd"] if Path(p).exists()]
    raw_pool = bytearray()
    for bp in cand_bins:
        raw_pool.extend(bp.read_bytes())
    n_avail = len(raw_pool) // 4096
    for _ in range(n_blocks_4k_each):
        p = int(rng.integers(0, n_avail))
        blocks.append(np.frombuffer(bytes(raw_pool[p * 4096 : (p + 1) * 4096]), dtype=np.uint8).copy())
    print(f"  [6/6] disjoint_elf_rodata: {n_blocks_4k_each*4/1024:.1f} MB ({time.perf_counter()-t0:.1f}s)", flush=True)

    # Blend with existing 224 MB 14-domain universal corpus (4KB block shuffle!)
    univ_mm = np.memmap(UNIV_IN, dtype=np.uint8, mode="r")
    n_univ = len(univ_mm) // 4096
    print(f"Blending {n_univ} univ 4KB blocks + {len(blocks)} mem-workload 4KB blocks...", flush=True)
    # Write interleaved randomly
    tot = n_univ + len(blocks)
    order = np.arange(tot)
    rng.shuffle(order)
    with open(OUT_MIX, "wb") as fh:
        for idx in order:
            if idx < n_univ:
                fh.write(univ_mm[idx * 4096 : (idx + 1) * 4096].tobytes())
            else:
                fh.write(blocks[idx - n_univ].tobytes())
    print(f"Built {OUT_MIX} ({OUT_MIX.stat().st_size/1e6:.1f} MB) in {time.perf_counter()-t0:.1f}s")


if __name__ == "__main__":
    build_disjoint_mem_train(36)
