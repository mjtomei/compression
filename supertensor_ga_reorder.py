#!/usr/bin/env python3
"""
Phase 2: Genetic Algorithm for joint dimension ordering + within-dimension
reordering of an ML FC supertensor under LZ-style compressors (Zstd-1, LZ4),
strictly accounting for exact index-mapping storage and verifying bit-exact
lossless round-trip reconstruction.

No per-field bit manipulation — purely raw bytes.
"""

import ctypes
import glob
import json
import os
import struct
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import torch
from safetensors import safe_open

# --- Native Zstd & LZ4 bindings ---
_libzstd = ctypes.CDLL("libzstd.so.1")
_libzstd.ZSTD_compressBound.argtypes = [ctypes.c_size_t]
_libzstd.ZSTD_compressBound.restype = ctypes.c_size_t
_libzstd.ZSTD_createCCtx.argtypes = []
_libzstd.ZSTD_createCCtx.restype = ctypes.c_void_p
_libzstd.ZSTD_freeCCtx.argtypes = [ctypes.c_void_p]
_libzstd.ZSTD_freeCCtx.restype = ctypes.c_size_t
_libzstd.ZSTD_compressCCtx.argtypes = [
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_size_t,
    ctypes.c_void_p,
    ctypes.c_size_t,
    ctypes.c_int,
]
_libzstd.ZSTD_compressCCtx.restype = ctypes.c_size_t
_libzstd.ZSTD_decompress.argtypes = [
    ctypes.c_void_p,
    ctypes.c_size_t,
    ctypes.c_void_p,
    ctypes.c_size_t,
]
_libzstd.ZSTD_decompress.restype = ctypes.c_size_t
_libzstd.ZSTD_isError.argtypes = [ctypes.c_size_t]
_libzstd.ZSTD_isError.restype = ctypes.c_uint

_liblz4 = ctypes.CDLL("liblz4.so.1")
_liblz4.LZ4_compressBound.argtypes = [ctypes.c_int]
_liblz4.LZ4_compressBound.restype = ctypes.c_int
_liblz4.LZ4_compress_default.argtypes = [
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_int,
    ctypes.c_int,
]
_liblz4.LZ4_compress_default.restype = ctypes.c_int
_liblz4.LZ4_decompress_safe.argtypes = [
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_int,
    ctypes.c_int,
]
_liblz4.LZ4_decompress_safe.restype = ctypes.c_int

_libreorder = ctypes.CDLL("/home/matt/compression/libtensor_reorder.so")
_libreorder.gather_transpose_4d.argtypes = [
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_int,
    ctypes.c_void_p,
    ctypes.c_void_p,
]

_tls = threading.local()


def _get_thread_buffers(nbytes: int):
    bufs = getattr(_tls, "bufs", None)
    if bufs is None or bufs["nbytes"] < nbytes:
        cctx = _libzstd.ZSTD_createCCtx()
        bound = max(int(_libzstd.ZSTD_compressBound(nbytes)), int(_liblz4.LZ4_compressBound(nbytes)))
        work = np.empty(nbytes, dtype=np.uint8)
        dst = np.empty(bound, dtype=np.uint8)
        _tls.bufs = {"nbytes": nbytes, "cctx": cctx, "work": work, "dst": dst}
    return _tls.bufs


def compress_zstd_size(buf: np.ndarray, level: int = 1) -> int:
    b = _get_thread_buffers(buf.nbytes)
    dst = b["dst"]
    sz = _libzstd.ZSTD_compressCCtx(b["cctx"], dst.ctypes.data, dst.nbytes, buf.ctypes.data, buf.nbytes, level)
    if _libzstd.ZSTD_isError(sz):
        raise RuntimeError(f"ZSTD error {sz}")
    return int(sz)


def compress_zstd_bytes(buf: np.ndarray, level: int = 1) -> bytes:
    b = _get_thread_buffers(buf.nbytes)
    dst = b["dst"]
    sz = _libzstd.ZSTD_compressCCtx(b["cctx"], dst.ctypes.data, dst.nbytes, buf.ctypes.data, buf.nbytes, level)
    if _libzstd.ZSTD_isError(sz):
        raise RuntimeError(f"ZSTD error {sz}")
    return dst[: int(sz)].tobytes()


def decompress_zstd_bytes(data: bytes, raw_nbytes: int) -> np.ndarray:
    src = np.frombuffer(data, dtype=np.uint8)
    out = np.empty(raw_nbytes, dtype=np.uint8)
    sz = _libzstd.ZSTD_decompress(out.ctypes.data, raw_nbytes, src.ctypes.data, src.nbytes)
    if _libzstd.ZSTD_isError(sz) or int(sz) != raw_nbytes:
        raise RuntimeError(f"ZSTD decompress error {sz} != {raw_nbytes}")
    return out


def compress_lz4_size(buf: np.ndarray) -> int:
    b = _get_thread_buffers(buf.nbytes)
    dst = b["dst"]
    sz = _liblz4.LZ4_compress_default(buf.ctypes.data, dst.ctypes.data, buf.nbytes, dst.nbytes)
    if sz <= 0:
        raise RuntimeError(f"LZ4 error {sz}")
    return int(sz)


# --- Genome & exact serialization ---
@dataclass
class Genome:
    dim_order: tuple[int, int, int, int]  # permutation of (0=L, 1=D_out, 2=D_in, 3=B)
    perm_L: np.ndarray       # shape (L,), uint16
    perm_D_out: np.ndarray   # shape (D_out,), uint16  OR (L, D_out) if per_layer_dout
    perm_D_in: np.ndarray    # shape (D_in,), uint16
    per_layer_dout: bool = False

    def copy(self) -> "Genome":
        return Genome(
            dim_order=self.dim_order,
            perm_L=self.perm_L.copy(),
            perm_D_out=self.perm_D_out.copy(),
            perm_D_in=self.perm_D_in.copy(),
            per_layer_dout=self.per_layer_dout,
        )


def is_identity_1d(p: np.ndarray) -> bool:
    return bool(np.array_equal(p, np.arange(len(p), dtype=p.dtype)))


def serialize_index_map(g: Genome) -> bytes:
    """
    Exact, unambiguous binary encoding of dim_order + all non-identity permutations.
    Stored raw (uncompressed) so the index-mapping storage cost is 100% transparent & strict.
    Header: 4 bytes dim_order (uint8 x 4) + 1 byte flags:
      bit 0: perm_L present
      bit 1: perm_D_out present (global)
      bit 2: perm_D_in present
      bit 3: perm_D_out present (per-layer L x D_out)
    """
    flags = 0
    chunks = []
    if not is_identity_1d(g.perm_L):
        flags |= 1
        chunks.append(g.perm_L.astype(np.uint8).tobytes())
    if g.per_layer_dout:
        flags |= 8
        chunks.append(g.perm_D_out.astype(np.uint16).tobytes())
    else:
        if not is_identity_1d(g.perm_D_out):
            flags |= 2
            chunks.append(g.perm_D_out.astype(np.uint16).tobytes())
    if not is_identity_1d(g.perm_D_in):
        flags |= 4
        chunks.append(g.perm_D_in.astype(np.uint16).tobytes())
    header = struct.pack("5B", *g.dim_order, flags)
    return header + b"".join(chunks)


def apply_genome_into(arr: np.ndarray, g: Genome, work: np.ndarray) -> np.ndarray:
    """Single-pass fused C gather + transpose into preallocated thread-local buffer."""
    L, D_out, D_in, B = arr.shape
    pL = np.ascontiguousarray(g.perm_L, dtype=np.uint16)
    pO = np.ascontiguousarray(g.perm_D_out, dtype=np.uint16)
    pI = np.ascontiguousarray(g.perm_D_in, dtype=np.uint16)
    da = np.array(g.dim_order, dtype=np.int32)
    _libreorder.gather_transpose_4d(
        arr.ctypes.data,
        work.ctypes.data,
        L,
        D_out,
        D_in,
        B,
        pL.ctypes.data,
        pO.ctypes.data,
        1 if g.per_layer_dout else 0,
        pI.ctypes.data,
        da.ctypes.data,
    )
    return work[: arr.nbytes]


def apply_genome(arr: np.ndarray, g: Genome) -> np.ndarray:
    out = np.empty(arr.nbytes, dtype=np.uint8)
    return apply_genome_into(arr, g, out)


def invert_genome_from_bytes(
    compressed_stream: bytes,
    index_map_bytes: bytes,
    orig_shape: tuple[int, int, int, int],
) -> np.ndarray:
    """Reconstruct exact original 4D uint8 supertensor from compressed stream + index map."""
    L, D_out, D_in, B = orig_shape
    raw_nbytes = L * D_out * D_in * B
    d0, d1, d2, d3, flags = struct.unpack("5B", index_map_bytes[:5])
    dim_order = (d0, d1, d2, d3)
    off = 5

    perm_L = np.arange(L, dtype=np.uint16)
    if flags & 1:
        perm_L = np.frombuffer(index_map_bytes[off : off + L], dtype=np.uint8).astype(np.uint16)
        off += L

    per_layer_dout = bool(flags & 8)
    if per_layer_dout:
        sz = L * D_out * 2
        perm_D_out = np.frombuffer(index_map_bytes[off : off + sz], dtype=np.uint16).reshape(L, D_out)
        off += sz
    elif flags & 2:
        sz = D_out * 2
        perm_D_out = np.frombuffer(index_map_bytes[off : off + sz], dtype=np.uint16)
        off += sz
    else:
        perm_D_out = np.arange(D_out, dtype=np.uint16)

    if flags & 4:
        sz = D_in * 2
        perm_D_in = np.frombuffer(index_map_bytes[off : off + sz], dtype=np.uint16)
        off += sz
    else:
        perm_D_in = np.arange(D_in, dtype=np.uint16)

    assert off == len(index_map_bytes), f"Trailing bytes in index map: {off} != {len(index_map_bytes)}"

    # Decompress and undo transpose
    flat = decompress_zstd_bytes(compressed_stream, raw_nbytes)
    trans_shape = tuple(orig_shape[i] for i in dim_order)
    inv_dim = np.argsort(dim_order)
    x = flat.reshape(trans_shape).transpose(inv_dim)

    # Undo D_in, D_out, L in reverse order
    if flags & 4:
        inv_in = np.argsort(perm_D_in)
        x = x[:, :, inv_in]
    if per_layer_dout:
        inv_out = np.argsort(perm_D_out, axis=1)
        L_idx = np.arange(L)[:, None]
        x = x[L_idx, inv_out]
    elif flags & 2:
        inv_out = np.argsort(perm_D_out)
        x = x[:, inv_out]
    if flags & 1:
        inv_L = np.argsort(perm_L)
        x = x[inv_L]
    return np.ascontiguousarray(x)


def eval_genome(arr: np.ndarray, g: Genome, codec: str = "zstd1") -> tuple[int, int, int]:
    """Returns (total_bytes, stream_bytes, map_bytes)."""
    b = _get_thread_buffers(arr.nbytes)
    buf = apply_genome_into(arr, g, b["work"])
    if codec == "zstd1":
        stream_sz = compress_zstd_size(buf, level=1)
    elif codec == "zstd3":
        stream_sz = compress_zstd_size(buf, level=3)
    elif codec == "lz4":
        stream_sz = compress_lz4_size(buf)
    else:
        raise ValueError(codec)
    map_sz = len(serialize_index_map(g))
    return stream_sz + map_sz, stream_sz, map_sz


# --- Permutation GA operators ---
def ox1_crossover(p1: np.ndarray, p2: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Order Crossover (OX1) preserving relative adjacency."""
    n = len(p1)
    a, b = sorted(rng.integers(0, n, size=2))
    if a == b:
        return p1.copy()
    child = np.full(n, -1, dtype=np.int32)
    child[a:b] = p1[a:b]
    present = np.zeros(n, dtype=np.bool_)
    present[p1[a:b]] = True
    # Fill remaining slots in order from p2 starting at b
    rem = p2[~present[p2]]
    n_tail = n - b
    child[b:] = rem[:n_tail]
    child[:a] = rem[n_tail:]
    return child.astype(p1.dtype)


def mutate_perm(p: np.ndarray, rng: np.random.Generator, scale: float = 1.0) -> np.ndarray:
    """Multi-scale permutation mutation: block move, segment reversal (2-opt), or multi-swap."""
    out = p.copy()
    n = len(out)
    op = rng.random()
    if op < 0.40:
        # Block relocation: move contiguous block of length k to another position
        max_k = max(2, int(n * 0.20 * scale))
        k = int(rng.integers(1, max(2, min(max_k, n // 2))))
        src = int(rng.integers(0, n - k + 1))
        block = out[src : src + k].copy()
        rest = np.concatenate([out[:src], out[src + k :]])
        dst = int(rng.integers(0, len(rest) + 1))
        out = np.concatenate([rest[:dst], block, rest[dst:]])
    elif op < 0.70:
        # 2-opt segment reversal
        max_k = max(3, int(n * 0.25 * scale))
        k = int(rng.integers(2, max(3, min(max_k, n))))
        src = int(rng.integers(0, n - k + 1))
        out[src : src + k] = out[src : src + k][::-1]
    else:
        # Multi-swap
        max_s = max(2, int(max(2, n * 0.04 * scale)))
        num_swaps = int(rng.integers(1, max_s + 1))
        idx1 = rng.integers(0, n, size=num_swaps)
        idx2 = rng.integers(0, n, size=num_swaps)
        for i, j in zip(idx1, idx2):
            out[i], out[j] = out[j], out[i]
    return out


def mutate_genome(g: Genome, rng: np.random.Generator, scale: float = 1.0, evolve_dim: bool = True) -> Genome:
    c = g.copy()
    # Pick 1 or 2 genes to mutate so credit assignment is sharp
    r = rng.random()
    if evolve_dim and r < 0.08:
        d = list(c.dim_order)
        i, j = rng.choice(4, size=2, replace=False)
        d[i], d[j] = d[j], d[i]
        c.dim_order = tuple(d)
    elif r < 0.30:
        c.perm_L = mutate_perm(c.perm_L, rng, scale=scale)
    elif r < 0.65:
        c.perm_D_in = mutate_perm(c.perm_D_in, rng, scale=scale)
    else:
        if c.per_layer_dout:
            # Mutate 1..4 layers' D_out permutations
            n_layers = int(rng.integers(1, 5))
            for l in rng.choice(len(c.perm_D_out), size=n_layers, replace=False):
                c.perm_D_out[l] = mutate_perm(c.perm_D_out[l], rng, scale=scale)
        else:
            c.perm_D_out = mutate_perm(c.perm_D_out, rng, scale=scale)
    return c


def crossover_genome(g1: Genome, g2: Genome, rng: np.random.Generator) -> Genome:
    c = g1.copy()
    if rng.random() < 0.5:
        c.dim_order = g2.dim_order
    if rng.random() < 0.5:
        c.perm_L = ox1_crossover(g1.perm_L, g2.perm_L, rng)
    if rng.random() < 0.5:
        c.perm_D_in = ox1_crossover(g1.perm_D_in, g2.perm_D_in, rng)
    if rng.random() < 0.5:
        if c.per_layer_dout:
            for l in range(len(c.perm_D_out)):
                if rng.random() < 0.3:
                    c.perm_D_out[l] = ox1_crossover(g1.perm_D_out[l], g2.perm_D_out[l], rng)
        else:
            c.perm_D_out = ox1_crossover(g1.perm_D_out, g2.perm_D_out, rng)
    return c


def run_ga(
    name: str,
    arr: np.ndarray,
    init_pop: list[Genome],
    codec: str,
    generations: int,
    pop_size: int,
    evolve_dim: bool = True,
    workers: int = 12,
    seed: int = 123,
):
    print(f"\n{'='*80}", flush=True)
    print(f"GA RUN: {name} | codec={codec} | gens={generations} | pop={pop_size}", flush=True)
    print(f"{'='*80}", flush=True)
    rng = np.random.default_rng(seed)
    t_start = time.time()

    pop = [g.copy() for g in init_pop[:pop_size]]
    while len(pop) < pop_size:
        parent = pop[int(rng.integers(0, len(init_pop)))]
        pop.append(mutate_genome(parent, rng, scale=1.0, evolve_dim=evolve_dim))

    with ThreadPoolExecutor(max_workers=workers) as ex:
        fits = list(ex.map(lambda g: eval_genome(arr, g, codec=codec), pop))

        order = np.argsort([f[0] for f in fits])
        pop = [pop[i] for i in order]
        fits = [fits[i] for i in order]

        best_g = pop[0].copy()
        best_f = fits[0]
        init_best_f = best_f
        history = [{"gen": 0, "total": best_f[0], "stream": best_f[1], "map": best_f[2], "dim": list(best_g.dim_order)}]
        print(
            f"Gen   0: total={best_f[0]:12,d} (stream={best_f[1]:12,d} + map={best_f[2]:6,d}) "
            f"[{100*best_f[0]/arr.nbytes:.4f}%] dim={best_g.dim_order}",
            flush=True,
        )

        for gen in range(1, generations + 1):
            # Anneal mutation scale smoothly from 1.0 -> 0.12
            scale = max(0.12, 1.0 - 0.88 * (gen / generations))
            new_pop = [pop[0].copy(), pop[1].copy()]  # elitism top 2
            new_candidates = []
            while len(new_pop) + len(new_candidates) < pop_size:
                # Tournament selection (k=3)
                t1 = min(rng.choice(pop_size, size=3, replace=False))
                if rng.random() < 0.35:
                    t2 = min(rng.choice(pop_size, size=3, replace=False))
                    child = crossover_genome(pop[t1], pop[t2], rng)
                    if rng.random() < 0.85:
                        child = mutate_genome(child, rng, scale=scale, evolve_dim=evolve_dim)
                else:
                    child = mutate_genome(pop[t1], rng, scale=scale, evolve_dim=evolve_dim)
                new_candidates.append(child)

            cand_fits = list(ex.map(lambda g: eval_genome(arr, g, codec=codec), new_candidates))
            all_pop = new_pop + new_candidates
            all_fits = [fits[0], fits[1]] + cand_fits
            order = np.argsort([f[0] for f in all_fits])
            pop = [all_pop[i] for i in order]
            fits = [all_fits[i] for i in order]

            if fits[0][0] < best_f[0]:
                best_f = fits[0]
                best_g = pop[0].copy()
            if gen % 5 == 0 or gen == generations:
                elapsed = time.time() - t_start
                delta = best_f[0] - init_best_f[0]
                print(
                    f"Gen {gen:3d}: total={best_f[0]:12,d} (stream={best_f[1]:12,d} + map={best_f[2]:6,d}) "
                    f"[{100*best_f[0]/arr.nbytes:.4f}%] delta={delta:+9,d} B | dim={best_g.dim_order} ({elapsed:.1f}s)",
                    flush=True,
                )
                history.append(
                    {"gen": gen, "total": best_f[0], "stream": best_f[1], "map": best_f[2], "dim": list(best_g.dim_order)}
                )

    return best_g, best_f, history


# --- Pure raw-byte unsupervised seriation (NO float/BF16 field knowledge!) ---
def compute_raw_byte_seriations(arr: np.ndarray):
    """
    Compute axis permutations purely from raw byte distributions (256-bin histograms
    per slice along each axis, sorted by 1st principal component / entropy).
    Completely agnostic to float format — treats tensor purely as uint8.
    """
    L, D_out, D_in, B = arr.shape
    t0 = time.time()

    # 1. Layer seriation: 256-bin byte histogram per layer (concatenated over B=2 -> 512-d)
    feat_L = np.zeros((L, B * 256), dtype=np.float32)
    for l in range(L):
        for b in range(B):
            feat_L[l, b * 256 : (b + 1) * 256] = np.bincount(arr[l, :, :, b].ravel(), minlength=256)
    feat_L /= feat_L.sum(axis=1, keepdims=True) + 1e-9
    # PCA-1 ordering
    fc = feat_L - feat_L.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(fc, full_matrices=False)
    perm_L_pca = np.argsort(fc @ vt[0]).astype(np.uint16)
    # Entropy ordering
    p = feat_L + 1e-12
    ent_L = -(p * np.log2(p)).sum(axis=1)
    perm_L_ent = np.argsort(ent_L).astype(np.uint16)

    # 2. D_in seriation (1024 channels): byte histogram per D_in channel
    feat_in = np.zeros((D_in, B * 256), dtype=np.float32)
    for b in range(B):
        # Vectorized bincount via offsets
        vals = arr[:, :, :, b].transpose(2, 0, 1).reshape(D_in, -1)
        for j in range(D_in):
            feat_in[j, b * 256 : (b + 1) * 256] = np.bincount(vals[j], minlength=256)
    feat_in /= feat_in.sum(axis=1, keepdims=True) + 1e-9
    fc_in = feat_in - feat_in.mean(axis=0, keepdims=True)
    _, _, vt_in = np.linalg.svd(fc_in, full_matrices=False)
    perm_in_pca = np.argsort(fc_in @ vt_in[0]).astype(np.uint16)
    p_in = feat_in + 1e-12
    perm_in_ent = np.argsort(-(p_in * np.log2(p_in)).sum(axis=1)).astype(np.uint16)

    # Greedy nearest-neighbor TSP seriation on D_in raw-byte histograms
    norm_in = feat_in / (np.linalg.norm(feat_in, axis=1, keepdims=True) + 1e-9)
    sim = norm_in @ norm_in.T  # (1024, 1024)
    np.fill_diagonal(sim, -2.0)
    visited = np.zeros(D_in, dtype=np.bool_)
    cur = int(perm_in_ent[0])
    nn_order = [cur]
    visited[cur] = True
    for _ in range(D_in - 1):
        row = sim[cur].copy()
        row[visited] = -2.0
        cur = int(np.argmax(row))
        visited[cur] = True
        nn_order.append(cur)
    perm_in_nn = np.array(nn_order, dtype=np.uint16)

    # 3. Global D_out seriation (3072 neurons): byte histogram per D_out
    feat_out = np.zeros((D_out, B * 256), dtype=np.float32)
    for b in range(B):
        vals = arr[:, :, :, b].transpose(1, 0, 2).reshape(D_out, -1)
        for i in range(D_out):
            feat_out[i, b * 256 : (b + 1) * 256] = np.bincount(vals[i], minlength=256)
    feat_out /= feat_out.sum(axis=1, keepdims=True) + 1e-9
    fc_out = feat_out - feat_out.mean(axis=0, keepdims=True)
    _, _, vt_out = np.linalg.svd(fc_out, full_matrices=False)
    perm_out_pca = np.argsort(fc_out @ vt_out[0]).astype(np.uint16)
    p_out = feat_out + 1e-12
    perm_out_ent = np.argsort(-(p_out * np.log2(p_out)).sum(axis=1)).astype(np.uint16)

    # 4. Per-layer independent D_out seriation (28 x 3072): sort each layer's D_out by raw byte entropy & PCA-1
    perm_out_per_layer_ent = np.zeros((L, D_out), dtype=np.uint16)
    perm_out_per_layer_pca = np.zeros((L, D_out), dtype=np.uint16)
    for l in range(L):
        # Use both bytes' histograms concatenated (512-d) for layer l's 3072 rows
        f_l = np.zeros((D_out, B * 256), dtype=np.float32)
        for b in range(B):
            rows = arr[l, :, :, b]  # (3072, 1024)
            # Fast vectorized histogram using row offsets
            offsets = (np.arange(D_out, dtype=np.int32) * 256)[:, None]
            counts = np.bincount((rows.astype(np.int32) + offsets).ravel(), minlength=D_out * 256)
            f_l[:, b * 256 : (b + 1) * 256] = counts.reshape(D_out, 256)
        f_l /= f_l.sum(axis=1, keepdims=True) + 1e-9
        pl = f_l + 1e-12
        perm_out_per_layer_ent[l] = np.argsort(-(pl * np.log2(pl)).sum(axis=1)).astype(np.uint16)
        fcl = f_l - f_l.mean(axis=0, keepdims=True)
        _, _, vtl = np.linalg.svd(fcl, full_matrices=False)
        perm_out_per_layer_pca[l] = np.argsort(fcl @ vtl[0]).astype(np.uint16)

    print(f"Computed pure raw-byte seriations in {time.time()-t0:.2f}s", flush=True)
    return {
        "perm_L_pca": perm_L_pca,
        "perm_L_ent": perm_L_ent,
        "perm_in_pca": perm_in_pca,
        "perm_in_ent": perm_in_ent,
        "perm_in_nn": perm_in_nn,
        "perm_out_pca": perm_out_pca,
        "perm_out_ent": perm_out_ent,
        "perm_out_per_layer_ent": perm_out_per_layer_ent,
        "perm_out_per_layer_pca": perm_out_per_layer_pca,
    }


def main():
    path = sorted(
        glob.glob(
            os.path.expanduser(
                "~/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B-Base/snapshots/*/*.safetensors"
            )
        )
    )[0]
    with safe_open(path, framework="pt") as f:
        keys = sorted(
            [k for k in f.keys() if k.endswith("mlp.up_proj.weight")],
            key=lambda s: int(s.split(".")[2]),
        )
        tensors = [f.get_tensor(k).view(torch.uint8).numpy() for k in keys]
    arr = np.stack(tensors, axis=0).reshape(len(keys), 3072, 1024, 2)
    L, D_out, D_in, B = arr.shape
    print(f"Loaded Qwen3-0.6B-Base mlp.up_proj: shape={arr.shape} ({arr.nbytes:,} bytes)", flush=True)

    id_L = np.arange(L, dtype=np.uint16)
    id_out = np.arange(D_out, dtype=np.uint16)
    id_in = np.arange(D_in, dtype=np.uint16)

    # Baselines (dimension ordering only, identity within-dimension)
    baselines = {}
    for label, dim in [
        ("default (L,D_out,D_in,B)", (0, 1, 2, 3)),
        ("phase1_best_zstd3 (L,B,D_in,D_out)", (0, 3, 2, 1)),
        ("phase1_best_zstd1 (B,D_in,L,D_out)", (3, 2, 0, 1)),
        ("phase1_best_lz4 (B,L,D_in,D_out)", (3, 0, 2, 1)),
        ("layer_inner (B,D_in,D_out,L)", (3, 2, 1, 0)),
    ]:
        g = Genome(dim, id_L, id_out, id_in)
        z1 = eval_genome(arr, g, "zstd1")
        z3 = eval_genome(arr, g, "zstd3")
        l4 = eval_genome(arr, g, "lz4")
        baselines[label] = {"dim": list(dim), "zstd1": z1, "zstd3": z3, "lz4": l4}
        print(
            f"BASE {label:<38} | Zstd1={z1[0]:12,d} ({100*z1[0]/arr.nbytes:.4f}%) "
            f"| Zstd3={z3[0]:12,d} ({100*z3[0]/arr.nbytes:.4f}%) "
            f"| LZ4={l4[0]:12,d} ({100*l4[0]/arr.nbytes:.4f}%)",
            flush=True,
        )

    # ------------------------------------------------------------------
    # EXPERIMENT 2A: Pure Black-Box GA (Zstd-1) — starts ONLY from
    # dimension orderings + random within-dimension mutations (zero heuristics!)
    # ------------------------------------------------------------------
    rng0 = np.random.default_rng(7)
    init_pure_z1 = [
        Genome((3, 2, 0, 1), id_L, id_out, id_in),
        Genome((0, 3, 2, 1), id_L, id_out, id_in),
        Genome((3, 0, 2, 1), id_L, id_out, id_in),
        Genome((0, 3, 1, 2), id_L, id_out, id_in),
        Genome((3, 2, 1, 0), id_L, id_out, id_in),
    ]
    for _ in range(5):
        init_pure_z1.append(
            Genome(
                (3, 2, 0, 1),
                rng0.permutation(L).astype(np.uint16),
                rng0.permutation(D_out).astype(np.uint16),
                rng0.permutation(D_in).astype(np.uint16),
            )
        )
    best_g_2a, best_f_2a, hist_2a = run_ga(
        "2A: Pure Black-Box GA (Zstd-1, global axis perms + dim_order)",
        arr,
        init_pure_z1,
        codec="zstd1",
        generations=25,
        pop_size=12,
        evolve_dim=True,
        workers=10,
        seed=101,
    )

    # ------------------------------------------------------------------
    # EXPERIMENT 2B: Pure Black-Box GA (LZ4 — pure LZ77 match finder!)
    # ------------------------------------------------------------------
    init_pure_lz4 = [
        Genome((3, 0, 2, 1), id_L, id_out, id_in),
        Genome((3, 2, 0, 1), id_L, id_out, id_in),
        Genome((0, 3, 2, 1), id_L, id_out, id_in),
        Genome((3, 2, 1, 0), id_L, id_out, id_in),
    ]
    best_g_2b, best_f_2b, hist_2b = run_ga(
        "2B: Pure Black-Box GA (LZ4 pure LZ77, global axis perms + dim_order)",
        arr,
        init_pure_lz4,
        codec="lz4",
        generations=25,
        pop_size=12,
        evolve_dim=True,
        workers=10,
        seed=202,
    )

    # ------------------------------------------------------------------
    # EXPERIMENT 2C: Pure Raw-Byte Seriation Candidates + Memetic GA Refinement
    # ------------------------------------------------------------------
    ser = compute_raw_byte_seriations(arr)
    ser_candidates = [
        ("ser_global_pca (B,D_in,L,D_out)", Genome((3, 2, 0, 1), ser["perm_L_pca"], ser["perm_out_pca"], ser["perm_in_pca"])),
        ("ser_global_ent (B,D_in,L,D_out)", Genome((3, 2, 0, 1), ser["perm_L_ent"], ser["perm_out_ent"], ser["perm_in_ent"])),
        ("ser_global_nn  (B,D_in,L,D_out)", Genome((3, 2, 0, 1), ser["perm_L_pca"], ser["perm_out_ent"], ser["perm_in_nn"])),
        ("ser_global_ent (L,B,D_in,D_out)", Genome((0, 3, 2, 1), ser["perm_L_ent"], ser["perm_out_ent"], ser["perm_in_ent"])),
        ("ser_global_nn  (L,B,D_in,D_out)", Genome((0, 3, 2, 1), ser["perm_L_pca"], ser["perm_out_pca"], ser["perm_in_nn"])),
        ("ser_global_ent (L,B,D_out,D_in)", Genome((0, 3, 1, 2), ser["perm_L_ent"], ser["perm_out_ent"], ser["perm_in_ent"])),
        ("ser_global_nn  (B,L,D_in,D_out)", Genome((3, 0, 2, 1), ser["perm_L_pca"], ser["perm_out_ent"], ser["perm_in_nn"])),
        ("ser_global_ent (B,D_in,D_out,L)", Genome((3, 2, 1, 0), ser["perm_L_ent"], ser["perm_out_ent"], ser["perm_in_ent"])),
        ("ser_perlayer_ent (L,B,D_out,D_in)", Genome((0, 3, 1, 2), ser["perm_L_ent"], ser["perm_out_per_layer_ent"][ser["perm_L_ent"]], ser["perm_in_ent"], per_layer_dout=True)),
        ("ser_perlayer_pca (L,B,D_out,D_in)", Genome((0, 3, 1, 2), ser["perm_L_pca"], ser["perm_out_per_layer_pca"][ser["perm_L_pca"]], ser["perm_in_pca"], per_layer_dout=True)),
        ("ser_perlayer_ent (B,L,D_out,D_in)", Genome((3, 0, 1, 2), ser["perm_L_ent"], ser["perm_out_per_layer_ent"][ser["perm_L_ent"]], ser["perm_in_ent"], per_layer_dout=True)),
        ("ser_perlayer_ent (B,D_out,D_in,L)", Genome((3, 1, 2, 0), ser["perm_L_ent"], ser["perm_out_per_layer_ent"][ser["perm_L_ent"]], ser["perm_in_ent"], per_layer_dout=True)),
        ("ser_perlayer_ent (B,D_in,D_out,L)", Genome((3, 2, 1, 0), ser["perm_L_ent"], ser["perm_out_per_layer_ent"][ser["perm_L_ent"]], ser["perm_in_ent"], per_layer_dout=True)),
        ("ser_perlayer_ent (L,B,D_in,D_out)", Genome((0, 3, 2, 1), ser["perm_L_ent"], ser["perm_out_per_layer_ent"][ser["perm_L_ent"]], ser["perm_in_ent"], per_layer_dout=True)),
    ]

    print(f"\n{'='*80}", flush=True)
    print("RAW-BYTE SERIATION CANDIDATES (exact total = stream + map)", flush=True)
    print(f"{'='*80}", flush=True)
    ser_results = {}
    with ThreadPoolExecutor(max_workers=10) as ex:
        def _eval_all(item):
            label, g = item
            return label, eval_genome(arr, g, "zstd1"), eval_genome(arr, g, "zstd3"), eval_genome(arr, g, "lz4")
        for label, z1, z3, l4 in ex.map(_eval_all, ser_candidates):
            ser_results[label] = {"zstd1": z1, "zstd3": z3, "lz4": l4}
            print(
                f"{label:<36} | Zstd1={z1[0]:12,d} (map={z1[2]:6,d}, {100*z1[0]/arr.nbytes:.4f}%) "
                f"| Zstd3={z3[0]:12,d} ({100*z3[0]/arr.nbytes:.4f}%) "
                f"| LZ4={l4[0]:12,d} ({100*l4[0]/arr.nbytes:.4f}%)",
                flush=True,
            )

    init_memetic = [best_g_2a] + [g for _, g in ser_candidates[:8]]
    best_g_2c, best_f_2c, hist_2c = run_ga(
        "2C: Memetic GA (Zstd-1, global axis perms seeded with raw-byte seriation)",
        arr,
        init_memetic,
        codec="zstd1",
        generations=20,
        pop_size=12,
        evolve_dim=True,
        workers=10,
        seed=303,
    )

    init_perlayer = [g for _, g in ser_candidates[8:]]
    best_g_2d, best_f_2d, hist_2d = run_ga(
        "2D: Memetic GA (Zstd-1, per-layer D_out + global L/D_in, exact 172KB map tax)",
        arr,
        init_perlayer,
        codec="zstd1",
        generations=15,
        pop_size=12,
        evolve_dim=True,
        workers=10,
        seed=404,
    )

    # 2E: Deep 200-gen Pure Black-Box GA on 4-layer slice (25.2 MB) to test long-horizon convergence
    arr4 = np.ascontiguousarray(arr[:4])
    id_L4 = np.arange(4, dtype=np.uint16)
    init_deep = [
        Genome((3, 2, 0, 1), id_L4, id_out, id_in),
        Genome((0, 3, 2, 1), id_L4, id_out, id_in),
        Genome((3, 0, 2, 1), id_L4, id_out, id_in),
    ]
    best_g_2e, best_f_2e, hist_2e = run_ga(
        "2E: Deep 200-gen Pure Black-Box GA on layers 0..3 (25.2 MB, Zstd-1)",
        arr4,
        init_deep,
        codec="zstd1",
        generations=200,
        pop_size=12,
        evolve_dim=True,
        workers=10,
        seed=505,
    )

    # Pick overall Zstd-1 winner and perform FULL BIT-EXACT ROUND-TRIP VERIFICATION!
    all_winners = [
        ("2A_pure_GA_zstd1", best_g_2a, best_f_2a),
        ("2C_memetic_global_zstd1", best_g_2c, best_f_2c),
        ("2D_memetic_perlayer_zstd1", best_g_2d, best_f_2d),
    ]
    win_name, win_g, win_f = min(all_winners, key=lambda x: x[2][0])

    print(f"\n{'='*80}", flush=True)
    print(f"BIT-EXACT ROUND-TRIP VERIFICATION ON OVERALL WINNER: {win_name}", flush=True)
    print(f"{'='*80}", flush=True)
    buf_win = apply_genome(arr, win_g)
    comp_stream = compress_zstd_bytes(buf_win, level=1)
    idx_map = serialize_index_map(win_g)
    recon = invert_genome_from_bytes(comp_stream, idx_map, arr.shape)
    exact_match = bool(np.array_equal(recon, arr))
    print(f"Compressed stream bytes : {len(comp_stream):,}", flush=True)
    print(f"Index map bytes         : {len(idx_map):,}", flush=True)
    print(f"Total lossless bytes    : {len(comp_stream) + len(idx_map):,} ({100*(len(comp_stream)+len(idx_map))/arr.nbytes:.4f}%)", flush=True)
    print(f"Also check Zstd-3 total : {compress_zstd_size(buf_win, 3) + len(idx_map):,} ({100*(compress_zstd_size(buf_win, 3)+len(idx_map))/arr.nbytes:.4f}%)", flush=True)
    print(f"Also check LZ4 total    : {compress_lz4_size(buf_win) + len(idx_map):,} ({100*(compress_lz4_size(buf_win)+len(idx_map))/arr.nbytes:.4f}%)", flush=True)
    print(f"Bit-exact reconstruction: {exact_match}", flush=True)
    assert exact_match, "ROUND-TRIP MISMATCH!"

    # Also evaluate Zstd-1, Zstd-3, LZ4 on 2A, 2B, 2C, 2D winners for clean comparison table
    summary = {
        "raw_bytes": arr.nbytes,
        "baselines": baselines,
        "seriation_candidates": ser_results,
        "ga_2a_pure_zstd1": {
            "best": best_f_2a,
            "dim": list(best_g_2a.dim_order),
            "zstd3_total": eval_genome(arr, best_g_2a, "zstd3")[0],
            "lz4_total": eval_genome(arr, best_g_2a, "lz4")[0],
            "history": hist_2a,
        },
        "ga_2b_pure_lz4": {
            "best": best_f_2b,
            "dim": list(best_g_2b.dim_order),
            "zstd1_total": eval_genome(arr, best_g_2b, "zstd1")[0],
            "zstd3_total": eval_genome(arr, best_g_2b, "zstd3")[0],
            "history": hist_2b,
        },
        "ga_2c_memetic_global_zstd1": {
            "best": best_f_2c,
            "dim": list(best_g_2c.dim_order),
            "zstd3_total": eval_genome(arr, best_g_2c, "zstd3")[0],
            "lz4_total": eval_genome(arr, best_g_2c, "lz4")[0],
            "history": hist_2c,
        },
        "ga_2d_memetic_perlayer_zstd1": {
            "best": best_f_2d,
            "dim": list(best_g_2d.dim_order),
            "zstd3_total": eval_genome(arr, best_g_2d, "zstd3")[0],
            "lz4_total": eval_genome(arr, best_g_2d, "lz4")[0],
            "history": hist_2d,
        },
        "ga_2e_deep200_4layer_zstd1": {
            "raw_bytes": arr4.nbytes,
            "best": best_f_2e,
            "dim": list(best_g_2e.dim_order),
            "history": hist_2e,
        },
        "winner": {
            "name": win_name,
            "stream_bytes": len(comp_stream),
            "map_bytes": len(idx_map),
            "total_bytes": len(comp_stream) + len(idx_map),
            "exact_roundtrip": exact_match,
        },
    }
    os.makedirs("results", exist_ok=True)
    with open("results/supertensor_phase2_ga.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("\nSaved results to results/supertensor_phase2_ga.json", flush=True)


if __name__ == "__main__":
    main()
