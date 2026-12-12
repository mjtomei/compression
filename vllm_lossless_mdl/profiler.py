"""Auto-Profiler, GPU Micro-Tuner, Multi-Precision OpenMP Packers (BF16/FP8/NVFP4) & Disk Cache."""
import ctypes
import hashlib
import json
import logging
import os
import re
import shutil
import subprocess
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch

from .kernels import CACHE_ROOT, CSRC_DIR

logger = logging.getLogger("vllm_lossless_mdl")


@dataclass
class GPUProfile:
    device_name: str
    sm: str
    sms: int
    total_vram_gb: float
    best_k_tile: int
    b_switch: int
    b1_speedup: float
    b2_speedup: float
    b4_speedup: float
    b8_speedup: float
    cublas_b1_us: float
    fused_b1_us: float


_PACKER_LIB = None


def _get_packer_lib():
    global _PACKER_LIB
    if _PACKER_LIB is not None:
        return _PACKER_LIB

    so_path = CSRC_DIR / "librans_packer.so"
    if not so_path.exists():
        cache_so = CACHE_ROOT / "librans_packer.so"
        cache_so.parent.mkdir(parents=True, exist_ok=True)
        if not cache_so.exists():
            gcc = shutil.which("gcc") or "gcc"
            subprocess.run(
                [gcc, "-O3", "-march=native", "-fopenmp", "-shared", "-fPIC",
                 str(CSRC_DIR / "rans_packer.c"), "-o", str(cache_so), "-lm"],
                check=True,
            )
        so_path = cache_so

    lib = ctypes.CDLL(str(so_path))
    lib.quantize_counts_to_M.argtypes = [
        ctypes.POINTER(ctypes.c_uint64), ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint16), ctypes.POINTER(ctypes.c_uint16),
    ]
    lib.build_preshifted_lut10_u32.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    lib.build_u8_lut10_u32.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    lib.build_nvfp4_luts16_u32.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]

    lib.pack_bf16_ilp2_rans10.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int64, ctypes.c_int,
    ]
    lib.pack_bf16_ilp2_rans10.restype = ctypes.c_int64

    lib.pack_u8_ilp2_rans10.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int64, ctypes.c_int,
    ]
    lib.pack_u8_ilp2_rans10.restype = ctypes.c_int64

    lib.pack_nvfp4_vert16_rans9.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int64, ctypes.c_int,
    ]
    lib.pack_nvfp4_vert16_rans9.restype = ctypes.c_int64

    _PACKER_LIB = lib
    return lib


# ===================== 1. BF16 Packer & Scout =====================
def pack_bf16_cpu(w_bf16_cpu: torch.Tensor, k_tile: int, verify: bool = True) -> dict:
    lib = _get_packer_lib()
    w_c = w_bf16_cpu.detach().contiguous().cpu()
    M_rows, K_cols = w_c.shape
    w_u16 = w_c.view(torch.uint16).numpy()

    exp = ((w_u16 >> 7) & 0xFF).astype(np.uint8)
    cnts = np.bincount(exp.reshape(-1), minlength=256).astype(np.uint64)
    freq = np.zeros(256, dtype=np.uint16)
    cum = np.zeros(256, dtype=np.uint16)
    lib.quantize_counts_to_M(
        cnts.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        256, 1024,
        freq.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        cum.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
    )
    lut_np = np.zeros(1024, dtype=np.uint32)
    lib.build_preshifted_lut10_u32(freq.ctypes.data, cum.ctypes.data, lut_np.ctypes.data)

    n_tiles = (M_rows // 32) * (K_cols // k_tile)
    sm_packed = np.empty((n_tiles, k_tile // 4, 32), dtype=np.uint32)
    init_states = np.empty((n_tiles, 2, 32), dtype=np.uint32)
    tile_bases = np.empty(n_tiles + 1, dtype=np.uint32)
    lane_rel_off = np.empty((n_tiles, 32), dtype=np.uint16)
    cap_u16 = (M_rows * K_cols) // 2 + n_tiles * 128 + 65536
    stream = np.empty(cap_u16, dtype=np.uint16)

    n_words = lib.pack_bf16_ilp2_rans10(
        w_u16.ctypes.data, M_rows, K_cols, k_tile,
        freq.ctypes.data, cum.ctypes.data,
        sm_packed.ctypes.data, init_states.ctypes.data,
        tile_bases.ctypes.data, lane_rel_off.ctypes.data, stream.ctypes.data,
        cap_u16, 1 if verify else 0,
    )
    if n_words < 0:
        raise RuntimeError(f"pack_bf16_ilp2_rans10 failed with code {n_words}")
    stream = np.ascontiguousarray(stream[:n_words], dtype=np.uint16)
    max_tile_u16 = int(((int(np.diff(tile_bases).max()) + 3) // 4) * 4)

    return {
        "dtype_tag": "bf16",
        "sm_packed": torch.from_numpy(sm_packed.view(np.int32).copy()),
        "init_states": torch.from_numpy(init_states.view(np.int32).copy()),
        "tile_bases": torch.from_numpy(tile_bases.view(np.int32).copy()),
        "lane_rel_off": torch.from_numpy(lane_rel_off.view(np.int16).copy()),
        "stream": torch.from_numpy(stream.view(np.int16).copy()),
        "lut": torch.from_numpy(lut_np.view(np.int32).copy()),
        "M_rows": int(M_rows), "K_cols": int(K_cols),
        "k_tile": int(k_tile), "max_tile_u16": max_tile_u16,
    }


def scout_bf16_tensor(w: torch.Tensor, k_tile: int, min_ratio: float = 1.12) -> Tuple[bool, float]:
    if w.ndim != 2 or w.dtype != torch.bfloat16:
        return False, 1.0
    M, K = w.shape
    if (M % 32) != 0 or (K % k_tile) != 0 or (M * K) < 262144:
        return False, 1.0
    flat = w.view(torch.int16).reshape(-1)
    step = max(1, flat.numel() // 1_048_576)
    sample = flat[::step].to(torch.int32)
    exp = ((sample >> 7) & 0xFF).to(torch.int64)
    cnts = torch.bincount(exp, minlength=256).float()
    p = cnts[cnts > 0] / float(sample.numel())
    h_exp = float(-(p * torch.log2(p)).sum().item())
    overhead_bpe = (320.0 * 8.0) / float(32 * k_tile) + 0.05
    pred_ratio = 16.0 / (8.0 + h_exp + overhead_bpe)
    return (pred_ratio >= min_ratio), pred_ratio


# ===================== 2. FP8-E4M3 Packer & Scout =====================
def pack_fp8_cpu(w_fp8_cpu: torch.Tensor, k_tile: int = 128, verify: bool = True) -> dict:
    lib = _get_packer_lib()
    w_c = w_fp8_cpu.detach().contiguous().cpu().view(torch.uint8)
    M_rows, K_cols = w_c.shape
    w_u8 = w_c.numpy()

    cnts = np.bincount(w_u8.reshape(-1), minlength=256).astype(np.uint64)
    freq = np.zeros(256, dtype=np.uint16)
    cum = np.zeros(256, dtype=np.uint16)
    lib.quantize_counts_to_M(
        cnts.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        256, 1024,
        freq.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        cum.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
    )
    lut_np = np.zeros(1024, dtype=np.uint32)
    lib.build_u8_lut10_u32(freq.ctypes.data, cum.ctypes.data, lut_np.ctypes.data)

    n_tiles = (M_rows // 32) * (K_cols // k_tile)
    init_states = np.empty((n_tiles, 2, 32), dtype=np.uint32)
    tile_bases = np.empty(n_tiles + 1, dtype=np.uint32)
    lane_rel_off = np.empty((n_tiles, 32), dtype=np.uint16)
    cap_u16 = (M_rows * K_cols) + n_tiles * 128 + 65536
    stream = np.empty(cap_u16, dtype=np.uint16)

    n_words = lib.pack_u8_ilp2_rans10(
        w_u8.ctypes.data, M_rows, K_cols, k_tile,
        freq.ctypes.data, cum.ctypes.data,
        init_states.ctypes.data, tile_bases.ctypes.data, lane_rel_off.ctypes.data, stream.ctypes.data,
        cap_u16, 1 if verify else 0,
    )
    if n_words < 0:
        raise RuntimeError(f"pack_u8_ilp2_rans10 failed with code {n_words}")
    stream = np.ascontiguousarray(stream[:n_words], dtype=np.uint16)
    max_tile_u16 = int(((int(np.diff(tile_bases).max()) + 3) // 4) * 4)

    return {
        "dtype_tag": "fp8_e4m3",
        "init_states": torch.from_numpy(init_states.view(np.int32).copy()),
        "tile_bases": torch.from_numpy(tile_bases.view(np.int32).copy()),
        "lane_rel_off": torch.from_numpy(lane_rel_off.view(np.int16).copy()),
        "stream": torch.from_numpy(stream.view(np.int16).copy()),
        "lut": torch.from_numpy(lut_np.view(np.int32).copy()),
        "M_rows": int(M_rows), "K_cols": int(K_cols),
        "k_tile": int(k_tile), "max_tile_u16": max_tile_u16,
    }


def scout_fp8_tensor(w: torch.Tensor, k_tile: int = 128, min_ratio: float = 1.08) -> Tuple[bool, float]:
    if w.ndim != 2 or w.dtype != torch.float8_e4m3fn:
        return False, 1.0
    M, K = w.shape
    if (M % 32) != 0 or (K % k_tile) != 0 or (M * K) < 262144:
        return False, 1.0
    flat = w.view(torch.uint8).reshape(-1)
    step = max(1, flat.numel() // 1_048_576)
    sample = flat[::step].to(torch.int64)
    cnts = torch.bincount(sample, minlength=256).float()
    p = cnts[cnts > 0] / float(sample.numel())
    h_byte = float(-(p * torch.log2(p)).sum().item())
    overhead_bpb = (320.0 * 8.0) / float(32 * k_tile) + 0.05
    pred_ratio = 8.0 / (h_byte + overhead_bpb)
    return (pred_ratio >= min_ratio), pred_ratio


# ===================== 3. NVFP4 16-Ctx Vertical-Nibble Packer =====================
def pack_nvfp4_vert16_cpu(w_packed_u8: torch.Tensor, r_tile: int = 256, verify: bool = True) -> dict:
    """Pack [M_rows, K_bytes] uint8 NVFP4 weights using 16-context vertical-nibble rANS9 (M=512)."""
    lib = _get_packer_lib()
    w_c = w_packed_u8.detach().contiguous().cpu().view(torch.uint8)
    M_rows, K_bytes = w_c.shape
    w_np = w_c.numpy()

    # Build 16x16 vertical nibble transition table
    n0 = w_np & 0xF
    n1 = (w_np >> 4) & 0xF
    nibs = np.stack([n0, n1], axis=-1).reshape(M_rows, K_bytes * 2)  # [M_rows, K_nibs]
    prev = np.zeros_like(nibs)
    prev[1:, :] = nibs[:-1, :]
    # Reset prev at every r_tile boundary (matches GPU kernel ctx=0 at r==0!)
    prev[0::r_tile, :] = 0
    joint = prev.reshape(-1).astype(np.int64) * 16 + nibs.reshape(-1).astype(np.int64)
    cnts_2d = np.bincount(joint, minlength=256).reshape(16, 16).astype(np.uint64)

    freq16 = np.zeros((16, 16), dtype=np.uint16)
    cum16 = np.zeros((16, 16), dtype=np.uint16)
    for c in range(16):
        row_c = cnts_2d[c]
        if row_c.sum() == 0:
            row_c = np.ones(16, dtype=np.uint64)
        lib.quantize_counts_to_M(
            row_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            16, 512,
            freq16[c].ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            cum16[c].ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        )
    luts16_np = np.zeros((16, 512), dtype=np.uint32)
    lib.build_nvfp4_luts16_u32(freq16.ctypes.data, cum16.ctypes.data, luts16_np.ctypes.data)

    n_tiles = (M_rows // r_tile) * (K_bytes // 16)
    init_states = np.empty((n_tiles, 32), dtype=np.uint32)
    tile_bases = np.empty(n_tiles + 1, dtype=np.uint32)
    lane_rel_off = np.empty((n_tiles, 32), dtype=np.uint16)
    cap_u16 = (M_rows * K_bytes) + n_tiles * 128 + 65536
    stream = np.empty(cap_u16, dtype=np.uint16)

    n_words = lib.pack_nvfp4_vert16_rans9(
        w_np.ctypes.data, M_rows, K_bytes, r_tile,
        freq16.ctypes.data, cum16.ctypes.data,
        init_states.ctypes.data, tile_bases.ctypes.data, lane_rel_off.ctypes.data, stream.ctypes.data,
        cap_u16, 1 if verify else 0,
    )
    if n_words < 0:
        raise RuntimeError(f"pack_nvfp4_vert16_rans9 failed with code {n_words}")
    stream = np.ascontiguousarray(stream[:n_words], dtype=np.uint16)
    max_tile_u16 = int(((int(np.diff(tile_bases).max()) + 3) // 4) * 4)

    return {
        "dtype_tag": "nvfp4_vert16",
        "init_states": torch.from_numpy(init_states.view(np.int32).copy()),
        "tile_bases": torch.from_numpy(tile_bases.view(np.int32).copy()),
        "lane_rel_off": torch.from_numpy(lane_rel_off.view(np.int16).copy()),
        "stream": torch.from_numpy(stream.view(np.int16).copy()),
        "luts16": torch.from_numpy(luts16_np.view(np.int32).copy()),
        "M_rows": int(M_rows), "K_bytes": int(K_bytes),
        "r_tile": int(r_tile), "max_tile_u16": max_tile_u16,
    }


# ===================== Content-Addressed Disk Cache =====================
def _tensor_fingerprint(w_cpu: torch.Tensor, tag: str) -> str:
    raw = w_cpu.view(torch.uint8).reshape(-1).numpy()
    n = raw.size
    h = hashlib.sha256()
    h.update(f"{tuple(w_cpu.shape)}:{tag}".encode())
    for idx in range(8):
        off = (idx * (n - 4096)) // 7 if n > 4096 else 0
        h.update(raw[off : off + min(4096, n)].tobytes())
    return h.hexdigest()[:20]


def pack_or_load_bf16(w: torch.Tensor, k_tile: int, use_disk_cache: bool = True, verify: bool = True) -> dict:
    w_cpu = w.detach().contiguous().cpu()
    cache_path = None
    if use_disk_cache:
        cache_dir = CACHE_ROOT / "tensors"
        cache_dir.mkdir(parents=True, exist_ok=True)
        fp = _tensor_fingerprint(w_cpu, f"bf16:kt{k_tile}:v4")
        cache_path = cache_dir / f"bf16_{w_cpu.shape[0]}x{w_cpu.shape[1]}_kt{k_tile}_{fp}.pt"
        if cache_path.exists():
            try:
                packed = torch.load(cache_path, map_location="cpu", weights_only=True)
                if packed.get("M_rows") == w_cpu.shape[0] and packed.get("K_cols") == w_cpu.shape[1]:
                    return packed
            except Exception:
                pass
    packed = pack_bf16_cpu(w_cpu, k_tile=k_tile, verify=verify)
    if cache_path is not None:
        tmp = cache_path.with_suffix(".tmp")
        try:
            torch.save(packed, tmp)
            os.replace(tmp, cache_path)
        except Exception:
            if tmp.exists():
                tmp.unlink(missing_ok=True)
    return packed


def pack_or_load_fp8(w: torch.Tensor, k_tile: int = 128, use_disk_cache: bool = True, verify: bool = True) -> dict:
    w_cpu = w.detach().contiguous().cpu()
    cache_path = None
    if use_disk_cache:
        cache_dir = CACHE_ROOT / "tensors"
        cache_dir.mkdir(parents=True, exist_ok=True)
        fp = _tensor_fingerprint(w_cpu, f"fp8:kt{k_tile}:v4")
        cache_path = cache_dir / f"fp8_{w_cpu.shape[0]}x{w_cpu.shape[1]}_kt{k_tile}_{fp}.pt"
        if cache_path.exists():
            try:
                packed = torch.load(cache_path, map_location="cpu", weights_only=True)
                if packed.get("M_rows") == w_cpu.shape[0] and packed.get("K_cols") == w_cpu.shape[1]:
                    return packed
            except Exception:
                pass
    packed = pack_fp8_cpu(w_cpu, k_tile=k_tile, verify=verify)
    if cache_path is not None:
        tmp = cache_path.with_suffix(".tmp")
        try:
            torch.save(packed, tmp)
            os.replace(tmp, cache_path)
        except Exception:
            if tmp.exists():
                tmp.unlink(missing_ok=True)
    return packed


# ===================== Per-GPU Micro-Tuner =====================
def _time_cuda(fn, warmup: int = 10, iters: int = 40) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    e0 = torch.cuda.Event(enable_timing=True)
    e1 = torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(iters):
        fn()
    e1.record()
    torch.cuda.synchronize()
    return (e0.elapsed_time(e1) * 1000.0) / iters


_GPU_PROFILE_MEMO: Dict[int, GPUProfile] = {}


def get_or_tune_gpu_profile(device_index: Optional[int] = None, force: bool = False) -> GPUProfile:
    if device_index is None:
        device_index = torch.cuda.current_device()
    if not force and device_index in _GPU_PROFILE_MEMO:
        return _GPU_PROFILE_MEMO[device_index]

    props = torch.cuda.get_device_properties(device_index)
    safe_name = re.sub(r"[^a-zA-Z0-9_.-]+", "_", props.name)
    prof_dir = CACHE_ROOT / "gpu_profiles"
    prof_dir.mkdir(parents=True, exist_ok=True)
    prof_path = prof_dir / f"{safe_name}_sm{props.major}{props.minor}_v4_1.json"

    if not force and prof_path.exists():
        try:
            prof = GPUProfile(**json.loads(prof_path.read_text()))
            _GPU_PROFILE_MEMO[device_index] = prof
            return prof
        except Exception:
            pass

    logger.info(f"[lossless_mdl] Auto-profiling GPU '{props.name}' (SM {props.major}.{props.minor})...")
    t0 = time.perf_counter()
    M_test, K_test = 14336, 4096
    torch.manual_seed(0)
    w_cpu = (torch.randn((M_test, K_test), dtype=torch.float32) * 0.02).to(torch.bfloat16)
    dev = torch.device(f"cuda:{device_index}")
    w_gpu = w_cpu.to(dev)

    best_kt = 128
    best_b1_us = 1e18
    best_stats = {}

    for kt in [128, 256]:
        packed = pack_bf16_cpu(w_cpu, k_tile=kt, verify=True)
        sm_p, ist, tb, lro, st, lut = [
            packed[k].to(dev) for k in ("sm_packed", "init_states", "tile_bases", "lane_rel_off", "stream", "lut")
        ]
        mtu = packed["max_tile_u16"]
        rec = torch.ops.lossless_mdl.bf16_rans_decompress(sm_p, ist, tb, lro, st, lut, M_test, K_test, kt, mtu)
        assert torch.equal(rec.view(torch.uint16), w_gpu.view(torch.uint16)), "GPU auto-tune verify failed!"
        del rec

        stats_kt = {}
        for B in [1, 2, 4, 8]:
            x = torch.randn((B, K_test), dtype=torch.bfloat16, device=dev)
            us_cub = _time_cuda(lambda: torch.nn.functional.linear(x, w_gpu))
            us_fus = _time_cuda(
                lambda: torch.ops.lossless_mdl.bf16_rans_linear(
                    x, sm_p, ist, tb, lro, st, lut, None, M_test, K_test, kt, mtu, 8
                )
            )
            stats_kt[B] = (us_cub, us_fus, us_cub / us_fus)

        if stats_kt[1][1] < best_b1_us:
            best_b1_us = stats_kt[1][1]
            best_kt = kt
            best_stats = stats_kt
        del sm_p, ist, tb, lro, st, lut
        torch.cuda.empty_cache()

    del w_gpu
    torch.cuda.empty_cache()

    b_switch = 1
    for B in [1, 2, 4, 8]:
        if best_stats[B][2] >= 0.90:
            b_switch = B

    prof = GPUProfile(
        device_name=props.name,
        sm=f"{props.major}.{props.minor}",
        sms=props.multi_processor_count,
        total_vram_gb=round(props.total_memory / 1e9, 2),
        best_k_tile=best_kt,
        b_switch=b_switch,
        b1_speedup=round(best_stats[1][2], 3),
        b2_speedup=round(best_stats[2][2], 3),
        b4_speedup=round(best_stats[4][2], 3),
        b8_speedup=round(best_stats[8][2], 3),
        cublas_b1_us=round(best_stats[1][0], 2),
        fused_b1_us=round(best_stats[1][1], 2),
    )
    prof_path.write_text(json.dumps(asdict(prof), indent=2))
    _GPU_PROFILE_MEMO[device_index] = prof
    logger.info(
        f"[lossless_mdl] GPU profile saved ({time.perf_counter()-t0:.2f}s): "
        f"K_TILE={prof.best_k_tile}, B_switch={prof.b_switch}, "
        f"B1={prof.b1_speedup:.2f}x, B2={prof.b2_speedup:.2f}x, B4={prof.b4_speedup:.2f}x, B8={prof.b8_speedup:.2f}x"
    )
    return prof
