#!/usr/bin/env python3
"""
Phase 1: Exhaustive dimension-ordering & cross-tensor interleaving sweep
for ML model FC supertensors using raw-byte LZ-style compressors (LZ4, Zstd).
No per-field bit manipulation — purely raw byte-tensor transpositions.
"""

import ctypes
import glob
import itertools
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from safetensors import safe_open

# --- Native LZ4 & Zstd bindings (releases GIL during compression!) ---
_libzstd = ctypes.CDLL("libzstd.so.1")
_libzstd.ZSTD_compressBound.argtypes = [ctypes.c_size_t]
_libzstd.ZSTD_compressBound.restype = ctypes.c_size_t
_libzstd.ZSTD_compress.argtypes = [
    ctypes.c_void_p,
    ctypes.c_size_t,
    ctypes.c_void_p,
    ctypes.c_size_t,
    ctypes.c_int,
]
_libzstd.ZSTD_compress.restype = ctypes.c_size_t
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


def zstd_size(buf: np.ndarray, level: int = 3) -> int:
    assert buf.flags["C_CONTIGUOUS"]
    n = buf.nbytes
    bound = _libzstd.ZSTD_compressBound(n)
    dst = np.empty(bound, dtype=np.uint8)
    sz = _libzstd.ZSTD_compress(dst.ctypes.data, bound, buf.ctypes.data, n, level)
    if _libzstd.ZSTD_isError(sz):
        raise RuntimeError(f"ZSTD_compress failed with code {sz}")
    return int(sz)


def lz4_size(buf: np.ndarray) -> int:
    assert buf.flags["C_CONTIGUOUS"]
    n = buf.nbytes
    # LZ4_compress_default takes signed int; chunk at 1GB if needed
    chunk_limit = 1 << 30
    total = 0
    raw_u8 = buf.view(np.uint8).ravel()
    for off in range(0, n, chunk_limit):
        chunk = raw_u8[off : off + chunk_limit]
        cn = chunk.nbytes
        bound = _liblz4.LZ4_compressBound(cn)
        dst = np.empty(bound, dtype=np.uint8)
        sz = _liblz4.LZ4_compress_default(chunk.ctypes.data, dst.ctypes.data, cn, bound)
        if sz <= 0:
            raise RuntimeError(f"LZ4_compress_default failed (ret={sz}, cn={cn})")
        total += int(sz)
    return total


def eval_ordering(arr: np.ndarray, axis_names: list[str], perm: tuple[int, ...], levels=(1, 3)):
    t0 = time.time()
    buf = np.ascontiguousarray(arr.transpose(perm))
    t_trans = time.time() - t0
    res = {
        "perm": list(perm),
        "order": "(" + ", ".join(axis_names[i] for i in perm) + ")",
        "raw_bytes": buf.nbytes,
        "transpose_s": round(t_trans, 3),
    }
    res["lz4_bytes"] = lz4_size(buf)
    res["lz4_ratio"] = res["lz4_bytes"] / buf.nbytes
    for lvl in levels:
        sz = zstd_size(buf, lvl)
        res[f"zstd{lvl}_bytes"] = sz
        res[f"zstd{lvl}_ratio"] = sz / buf.nbytes
        res[f"zstd{lvl}_bpb"] = 8.0 * sz / buf.nbytes
    return res


def load_qwen3_up_proj():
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
    arr = np.stack(tensors, axis=0)
    # shape (L, D_out, D_in, B=2)
    L, D_out, D_in_bytes = arr.shape
    arr = arr.reshape(L, D_out, D_in_bytes // 2, 2)
    return arr, ["L", "D_out", "D_in", "B"]


def load_qwen3_mlp_5d():
    path = sorted(
        glob.glob(
            os.path.expanduser(
                "~/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B-Base/snapshots/*/*.safetensors"
            )
        )
    )[0]
    with safe_open(path, framework="pt") as f:
        L = len([k for k in f.keys() if k.endswith("mlp.up_proj.weight")])
        layers = []
        for l in range(L):
            g = f.get_tensor(f"model.layers.{l}.mlp.gate_proj.weight")  # (3072, 1024)
            u = f.get_tensor(f"model.layers.{l}.mlp.up_proj.weight")  # (3072, 1024)
            d = f.get_tensor(f"model.layers.{l}.mlp.down_proj.weight").T.contiguous()  # (3072, 1024)
            # Stack M=3 -> (3, 3072, 1024) bf16 -> (3, 3072, 1024, 2) uint8
            m = torch.stack([g, u, d], dim=0).view(torch.uint8).numpy().reshape(3, 3072, 1024, 2)
            layers.append(m)
    arr = np.stack(layers, axis=0)  # (L=28, M=3, D_out=3072, D_in=1024, B=2)
    return arr, ["L", "M", "D_out", "D_in", "B"]


def load_gpt2_fc():
    path = sorted(
        glob.glob(
            os.path.expanduser("~/.cache/huggingface/hub/models--gpt2/snapshots/*/*.safetensors")
        )
    )[0]
    with safe_open(path, framework="pt") as f:
        keys = sorted(
            [k for k in f.keys() if k.endswith("mlp.c_fc.weight")],
            key=lambda s: int(s.split(".")[1]),
        )
        tensors = [f.get_tensor(k).contiguous().view(torch.uint8).numpy() for k in keys]
    arr = np.stack(tensors, axis=0)
    L, D_in, D_out_bytes = arr.shape
    arr = arr.reshape(L, D_in, D_out_bytes // 4, 4)
    return arr, ["L", "D_in", "D_out", "B"]


def run_4d_sweep(name: str, arr: np.ndarray, axis_names: list[str], workers: int = 8):
    print(f"\n{'='*78}")
    print(f"4D EXHAUSTIVE SWEEP: {name} | shape={arr.shape} axes={axis_names} ({arr.nbytes/1e6:.2f} MB)")
    print(f"{'='*78}")
    perms = list(itertools.permutations(range(4)))
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        results = list(ex.map(lambda p: eval_ordering(arr, axis_names, p, levels=(1, 3)), perms))
    print(f"Completed 24 orderings in {time.time()-t0:.1f}s")

    # Random element-shuffle control (destroys spatial/layer correlation, preserves marginal)
    rng = np.random.default_rng(42)
    flat_elems = arr.reshape(-1, arr.shape[-1]).copy()
    rng.shuffle(flat_elems, axis=0)
    shuf_interleaved = np.ascontiguousarray(flat_elems)
    shuf_byteplane = np.ascontiguousarray(flat_elems.T)
    controls = {
        "random_shuffle_elem_major": {
            "lz4_bytes": lz4_size(shuf_interleaved),
            "lz4_ratio": lz4_size(shuf_interleaved) / arr.nbytes,
            "zstd3_bytes": zstd_size(shuf_interleaved, 3),
            "zstd3_ratio": zstd_size(shuf_interleaved, 3) / arr.nbytes,
            "zstd3_bpb": 8.0 * zstd_size(shuf_interleaved, 3) / arr.nbytes,
        },
        "random_shuffle_byte_plane": {
            "lz4_bytes": lz4_size(shuf_byteplane),
            "lz4_ratio": lz4_size(shuf_byteplane) / arr.nbytes,
            "zstd3_bytes": zstd_size(shuf_byteplane, 3),
            "zstd3_ratio": zstd_size(shuf_byteplane, 3) / arr.nbytes,
            "zstd3_bpb": 8.0 * zstd_size(shuf_byteplane, 3) / arr.nbytes,
        },
    }

    # Also check zstd-9 on top 3 and default
    results_sorted = sorted(results, key=lambda r: r["zstd3_bytes"])
    top_perms = [tuple(r["perm"]) for r in results_sorted[:3]]
    if (0, 1, 2, 3) not in top_perms:
        top_perms.append((0, 1, 2, 3))
    zstd9_map = {}
    for p in top_perms:
        buf = np.ascontiguousarray(arr.transpose(p))
        sz9 = zstd_size(buf, 9)
        zstd9_map[p] = sz9

    print(f"\n{'Rank':>4} {'Order':<28} {'LZ4 %':>8} {'Zstd1 %':>8} {'Zstd3 %':>8} {'Zstd3 bpb':>10} {'Zstd3 bytes':>14}")
    print("-" * 86)
    for rank, r in enumerate(results_sorted, 1):
        p = tuple(r["perm"])
        extra = f"  (zstd9={100*zstd9_map[p]/arr.nbytes:.3f}%)" if p in zstd9_map else ""
        print(
            f"{rank:4d} {r['order']:<28} {100*r['lz4_ratio']:7.3f}% "
            f"{100*r['zstd1_ratio']:7.3f}% {100*r['zstd3_ratio']:7.3f}% "
            f"{r['zstd3_bpb']:10.4f} {r['zstd3_bytes']:14,d}{extra}"
        )
    print("-" * 86)
    for cname, c in controls.items():
        print(
            f"CTRL {cname:<28} {100*c['lz4_ratio']:7.3f}% {'':>8} "
            f"{100*c['zstd3_ratio']:7.3f}% {c['zstd3_bpb']:10.4f} {c['zstd3_bytes']:14,d}"
        )
    return {"results": results_sorted, "controls": controls, "zstd9": {str(k): v for k, v in zstd9_map.items()}}


def run_5d_sweep(arr: np.ndarray, axis_names: list[str], workers: int = 4):
    print(f"\n{'='*78}")
    print(f"5D CROSS-TENSOR SWEEP: Qwen3-0.6B MLP (gate, up, down.T) | shape={arr.shape} ({arr.nbytes/1e6:.2f} MB)")
    print(f"{'='*78}")
    # Key structural orderings for (L=0, M=1, D_out=2, D_in=3, B=4)
    candidate_perms = [
        (0, 1, 2, 3, 4),  # default per-layer: (L, M, D_out, D_in, B)
        (1, 0, 2, 3, 4),  # separate tensor types: (M, L, D_out, D_in, B)
        (4, 0, 1, 2, 3),  # byte-plane, separate tensors: (B, L, M, D_out, D_in)
        (4, 1, 0, 2, 3),  # byte-plane, grouped by type: (B, M, L, D_out, D_in)
        (4, 0, 2, 3, 1),  # byte-plane, interleave M innermost: (B, L, D_out, D_in, M)
        (4, 0, 3, 2, 1),  # byte-plane, col-major, M innermost: (B, L, D_in, D_out, M)
        (4, 0, 2, 1, 3),  # byte-plane, M next to D_in: (B, L, D_out, M, D_in)
        (4, 0, 3, 1, 2),  # byte-plane, M next to D_out: (B, L, D_in, M, D_out)
        (4, 2, 3, 0, 1),  # byte-plane, interleave L then M: (B, D_out, D_in, L, M)
        (4, 2, 3, 1, 0),  # byte-plane, interleave M then L: (B, D_out, D_in, M, L)
        (4, 3, 2, 0, 1),  # byte-plane, col-major, interleave L, M: (B, D_in, D_out, L, M)
        (4, 3, 2, 1, 0),  # byte-plane, col-major, interleave M, L: (B, D_in, D_out, M, L)
        (4, 1, 2, 3, 0),  # byte-plane, per-type, L innermost: (B, M, D_out, D_in, L)
        (4, 1, 3, 2, 0),  # byte-plane, per-type, col-major, L innermost: (B, M, D_in, D_out, L)
        (0, 2, 3, 1, 4),  # raw bytes, interleave M before B: (L, D_out, D_in, M, B)
        (0, 2, 3, 4, 1),  # raw bytes, B then M innermost: (L, D_out, D_in, B, M)
        (4, 2, 0, 1, 3),  # (B, D_out, L, M, D_in)
        (4, 3, 0, 1, 2),  # (B, D_in, L, M, D_out)
    ]
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        results = list(ex.map(lambda p: eval_ordering(arr, axis_names, p, levels=(3,)), candidate_perms))
    print(f"Completed {len(candidate_perms)} 5D orderings in {time.time()-t0:.1f}s")
    results_sorted = sorted(results, key=lambda r: r["zstd3_bytes"])

    print(f"\n{'Rank':>4} {'Order':<34} {'LZ4 %':>8} {'Zstd3 %':>8} {'Zstd3 bpb':>10} {'Zstd3 bytes':>14}")
    print("-" * 84)
    for rank, r in enumerate(results_sorted, 1):
        print(
            f"{rank:4d} {r['order']:<34} {100*r['lz4_ratio']:7.3f}% "
            f"{100*r['zstd3_ratio']:7.3f}% {r['zstd3_bpb']:10.4f} {r['zstd3_bytes']:14,d}"
        )
    return results_sorted


def main():
    os.makedirs("results", exist_ok=True)
    out = {}

    q_arr, q_axes = load_qwen3_up_proj()
    out["qwen3_up_proj_4d"] = run_4d_sweep("Qwen3-0.6B-Base mlp.up_proj (BF16)", q_arr, q_axes, workers=8)
    del q_arr

    g_arr, g_axes = load_gpt2_fc()
    out["gpt2_c_fc_4d"] = run_4d_sweep("GPT-2 mlp.c_fc (FP32)", g_arr, g_axes, workers=8)
    del g_arr

    q5_arr, q5_axes = load_qwen3_mlp_5d()
    out["qwen3_mlp_5d"] = run_5d_sweep(q5_arr, q5_axes, workers=4)
    del q5_arr

    with open("results/supertensor_phase1.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\nSaved results to results/supertensor_phase1.json")


if __name__ == "__main__":
    main()
