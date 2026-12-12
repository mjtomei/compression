"""CUDA Driver Runtime + torch.library.custom_op wrappers for vllm-lossless-mdl (V4.1 Multi-Precision).

Supports:
  - BF16 V4.1 Dual-Path Fused rANS10 + GEMV (B in {1, 2, 3, 4, 8}, SMEM-preconverted x for B>=3) + Prefill cuBLAS
  - FP8-E4M3 V4.1 Dual-Path Fused rANS10 + GEMV (B in {1, 2, 4, 8}) + Fast GPU Decompress
  - NVFP4 16-Context Vertical-Nibble rANS9 Bit-Exact GPU Decompress (1.43x lossless ON TOP of 4-bit FP4!)
  - CUDA-Graph & torch.compile safe custom ops with shared reusable scratchpads
"""
import ctypes
import os
import shutil
import subprocess
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F

CSRC_DIR = Path(__file__).resolve().parent / "csrc"
CACHE_ROOT = Path(os.environ.get("VLLM_LOSSLESS_MDL_CACHE", Path.home() / ".cache" / "vllm_lossless_mdl"))


class CudaDriverRuntime:
    """Singleton per-device CUDA Driver API module loader (supports CUBIN & PTX)."""
    _instances: Dict[int, "CudaDriverRuntime"] = {}

    @classmethod
    def get(cls, device_index: Optional[int] = None) -> "CudaDriverRuntime":
        if device_index is None:
            device_index = torch.cuda.current_device()
        if device_index not in cls._instances:
            cls._instances[device_index] = cls(device_index)
        return cls._instances[device_index]

    def __init__(self, device_index: int):
        with torch.cuda.device(device_index):
            _ = torch.empty(1, device=f"cuda:{device_index}")

        self.device_index = device_index
        self.libcuda = ctypes.CDLL("libcuda.so.1")
        self.libcuda.cuModuleLoadData.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
        self.libcuda.cuModuleLoadData.restype = ctypes.c_int
        self.libcuda.cuModuleGetFunction.argtypes = [
            ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p
        ]
        self.libcuda.cuModuleGetFunction.restype = ctypes.c_int
        self.libcuda.cuFuncSetAttribute.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        self.libcuda.cuFuncSetAttribute.restype = ctypes.c_int
        self.libcuda.cuLaunchKernel.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
            ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_void_p,
        ]
        self.libcuda.cuLaunchKernel.restype = ctypes.c_int

        img = self._resolve_or_compile_image(device_index)
        data = img.read_bytes()
        if img.suffix == ".ptx":
            data = data + b"\x00"
        self._buf = ctypes.create_string_buffer(data)
        self.mod = ctypes.c_void_p()
        rc = self.libcuda.cuModuleLoadData(ctypes.byref(self.mod), self._buf)
        if rc != 0:
            raise RuntimeError(f"cuModuleLoadData({img}) failed with CUDA error {rc}")
        self.funcs: Dict[str, ctypes.c_void_p] = {}
        self.image_path = img

        self._y_f32_scratch: Optional[torch.Tensor] = None
        self._w_bf16_scratch: Optional[torch.Tensor] = None
        self._w_u8_scratch: Optional[torch.Tensor] = None
        self._fp8_deq_lut: Optional[torch.Tensor] = None

    def _resolve_or_compile_image(self, device_index: int) -> Path:
        p = torch.cuda.get_device_properties(device_index)
        sm = p.major * 10 + p.minor
        for cand in [
            CSRC_DIR / f"fused_rans_vllm_sm{sm}.cubin",
            CSRC_DIR / f"fused_rans_vllm_sm{sm}.ptx",
        ]:
            if cand.exists():
                return cand
        if p.major >= 12 and (CSRC_DIR / "fused_rans_vllm_sm120.ptx").exists():
            return CSRC_DIR / "fused_rans_vllm_sm120.ptx"
        jit_dir = CACHE_ROOT / "ptx"
        jit_dir.mkdir(parents=True, exist_ok=True)
        jit_ptx = jit_dir / f"fused_rans_vllm_sm{sm}.ptx"
        if jit_ptx.exists():
            return jit_ptx
        nvcc = shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"
        if Path(nvcc).exists():
            arch = f"sm_{min(sm, 120)}"
            subprocess.run(
                [nvcc, "-O3", "-ptx", f"-arch={arch}", str(CSRC_DIR / "fused_rans_vllm.cu"), "-o", str(jit_ptx)],
                check=True,
            )
            return jit_ptx
        fallback = CSRC_DIR / "fused_rans_vllm_sm86.ptx"
        if fallback.exists():
            return fallback
        raise FileNotFoundError(f"No compatible CUDA image found for SM {p.major}.{p.minor}")

    def get_func(self, name: str) -> ctypes.c_void_p:
        if name not in self.funcs:
            fn = ctypes.c_void_p()
            rc = self.libcuda.cuModuleGetFunction(ctypes.byref(fn), self.mod, name.encode())
            if rc != 0:
                raise RuntimeError(f"cuModuleGetFunction({name}) failed with error {rc}")
            self.libcuda.cuFuncSetAttribute(fn, 8, 65536)
            self.funcs[name] = fn
        return self.funcs[name]

    def launch(self, name: str, grid: Tuple[int, int, int], block: Tuple[int, int, int], smem: int, args: list):
        fn = self.get_func(name)
        c_args = []
        ptrs = (ctypes.c_void_p * len(args))()
        for i, a in enumerate(args):
            if a is None:
                v = ctypes.c_uint64(0)
            elif isinstance(a, torch.Tensor):
                v = ctypes.c_uint64(a.data_ptr())
            elif isinstance(a, int):
                v = ctypes.c_int32(a)
            else:
                raise TypeError(f"Unsupported kernel arg type: {type(a)}")
            c_args.append(v)
            ptrs[i] = ctypes.cast(ctypes.byref(v), ctypes.c_void_p)
        stream = ctypes.c_void_p(torch.cuda.current_stream(self.device_index).cuda_stream)
        rc = self.libcuda.cuLaunchKernel(
            fn,
            grid[0], grid[1], grid[2],
            block[0], block[1], block[2],
            smem, stream, ptrs, None,
        )
        if rc != 0:
            raise RuntimeError(f"cuLaunchKernel({name}) failed with CUDA error {rc}")

    def get_f32_accum(self, B: int, M: int) -> torch.Tensor:
        need = B * M
        if self._y_f32_scratch is None or self._y_f32_scratch.numel() < need:
            cap = max(need, 8 * 32768)
            self._y_f32_scratch = torch.zeros(cap, dtype=torch.float32, device=f"cuda:{self.device_index}")
        return self._y_f32_scratch[:need].view(B, M)

    def get_bf16_scratch(self, M: int, K: int) -> torch.Tensor:
        need = M * K
        if self._w_bf16_scratch is None or self._w_bf16_scratch.numel() < need:
            self._w_bf16_scratch = torch.empty(need, dtype=torch.bfloat16, device=f"cuda:{self.device_index}")
        return self._w_bf16_scratch[:need].view(M, K)

    def get_u8_scratch(self, M: int, K: int) -> torch.Tensor:
        need = M * K
        if self._w_u8_scratch is None or self._w_u8_scratch.numel() < need:
            self._w_u8_scratch = torch.empty(need, dtype=torch.uint8, device=f"cuda:{self.device_index}")
        return self._w_u8_scratch[:need].view(M, K)

    def get_fp8_deq_lut(self) -> torch.Tensor:
        if self._fp8_deq_lut is None:
            lut = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).float()
            lut = torch.nan_to_num(lut, nan=0.0, posinf=0.0, neginf=0.0)
            self._fp8_deq_lut = lut.to(f"cuda:{self.device_index}")
        return self._fp8_deq_lut


def ensure_f32_accum_preallocated(device_index: int, max_B: int, max_M: int):
    CudaDriverRuntime.get(device_index).get_f32_accum(max_B, max_M)


# ===================== BF16 Custom Ops =====================
@torch.library.custom_op("lossless_mdl::bf16_rans_decompress", mutates_args=())
def bf16_rans_decompress(
    sm_packed: torch.Tensor,
    init_states: torch.Tensor,
    tile_bases: torch.Tensor,
    lane_rel_off: torch.Tensor,
    stream: torch.Tensor,
    lut: torch.Tensor,
    M_rows: int,
    K_cols: int,
    k_tile: int,
    max_tile_u16: int,
) -> torch.Tensor:
    rt = CudaDriverRuntime.get(sm_packed.device.index)
    out = torch.empty((M_rows, K_cols), dtype=torch.bfloat16, device=sm_packed.device)
    n_kt = K_cols // k_tile
    n_rb = M_rows // 32
    smem = 4 * max_tile_u16 * 2
    rt.launch(
        "gpu_bf16_v4_decompress_fast",
        (n_kt, (n_rb + 3) // 4, 1), (128, 1, 1), smem,
        [sm_packed, init_states, tile_bases, lane_rel_off, stream, lut, out, M_rows, K_cols, k_tile, max_tile_u16],
    )
    return out


@bf16_rans_decompress.register_fake
def _bf16_rans_decompress_fake(
    sm_packed, init_states, tile_bases, lane_rel_off, stream, lut, M_rows, K_cols, k_tile, max_tile_u16
):
    return torch.empty((M_rows, K_cols), dtype=torch.bfloat16, device=sm_packed.device)


@torch.library.custom_op("lossless_mdl::bf16_rans_linear", mutates_args=())
def bf16_rans_linear(
    x: torch.Tensor,
    sm_packed: torch.Tensor,
    init_states: torch.Tensor,
    tile_bases: torch.Tensor,
    lane_rel_off: torch.Tensor,
    stream: torch.Tensor,
    lut: torch.Tensor,
    bias: Optional[torch.Tensor],
    M_rows: int,
    K_cols: int,
    k_tile: int,
    max_tile_u16: int,
    b_switch: int,
) -> torch.Tensor:
    orig_shape = x.shape
    x_2d = x.reshape(-1, K_cols)
    if not x_2d.is_contiguous():
        x_2d = x_2d.contiguous()
    if x_2d.dtype != torch.bfloat16:
        x_2d = x_2d.to(torch.bfloat16)

    B = x_2d.shape[0]
    rt = CudaDriverRuntime.get(sm_packed.device.index)
    n_kt = K_cols // k_tile
    n_rb = M_rows // 32
    stream_smem = 4 * max_tile_u16 * 2

    if B in (1, 2, 3, 4, 8) and B <= b_switch:
        y_f32 = rt.get_f32_accum(B, M_rows)
        y_out = torch.empty((B, M_rows), dtype=torch.bfloat16, device=x.device)
        # B >= 3 uses SMEM-preconverted float4 s_x4[K_TILE/4 * B] ahead of stream buffer!
        x_smem = ((k_tile >> 2) * B * 16) if B >= 3 else 0
        rt.launch(
            f"fused_bf16_io_v4_b{B}",
            (n_kt, (n_rb + 3) // 4, 1), (128, 1, 1), x_smem + stream_smem,
            [
                sm_packed, init_states, tile_bases, lane_rel_off, stream, lut,
                x_2d, y_f32, M_rows, K_cols, k_tile, max_tile_u16,
            ],
        )
        total = B * M_rows
        rt.launch(
            "epilogue_f32_to_bf16_bias_zero",
            ((total + 255) // 256, 1, 1), (256, 1, 1), 0,
            [y_f32, y_out, bias, B, M_rows],
        )
        return y_out.reshape(*orig_shape[:-1], M_rows)

    w_scratch = rt.get_bf16_scratch(M_rows, K_cols)
    rt.launch(
        "gpu_bf16_v4_decompress_fast",
        (n_kt, (n_rb + 3) // 4, 1), (128, 1, 1), stream_smem,
        [sm_packed, init_states, tile_bases, lane_rel_off, stream, lut, w_scratch, M_rows, K_cols, k_tile, max_tile_u16],
    )
    out = F.linear(x_2d, w_scratch, bias)
    return out.reshape(*orig_shape[:-1], M_rows)


@bf16_rans_linear.register_fake
def _bf16_rans_linear_fake(
    x, sm_packed, init_states, tile_bases, lane_rel_off, stream, lut, bias,
    M_rows, K_cols, k_tile, max_tile_u16, b_switch,
):
    return torch.empty((*x.shape[:-1], M_rows), dtype=torch.bfloat16, device=x.device)


# ===================== FP8-E4M3 Custom Ops =====================
@torch.library.custom_op("lossless_mdl::fp8_rans_decompress", mutates_args=())
def fp8_rans_decompress(
    init_states: torch.Tensor,
    tile_bases: torch.Tensor,
    lane_rel_off: torch.Tensor,
    stream: torch.Tensor,
    lut: torch.Tensor,
    M_rows: int,
    K_cols: int,
    k_tile: int,
    max_tile_u16: int,
) -> torch.Tensor:
    rt = CudaDriverRuntime.get(init_states.device.index)
    out_u8 = torch.empty((M_rows, K_cols), dtype=torch.uint8, device=init_states.device)
    n_kt = K_cols // k_tile
    n_rb = M_rows // 32
    rt.launch(
        "gpu_u8_v4_decompress_fast",
        (n_kt, (n_rb + 3) // 4, 1), (128, 1, 1), 4 * max_tile_u16 * 2,
        [init_states, tile_bases, lane_rel_off, stream, lut, out_u8, M_rows, K_cols, k_tile, max_tile_u16],
    )
    return out_u8.view(torch.float8_e4m3fn)


@fp8_rans_decompress.register_fake
def _fp8_rans_decompress_fake(
    init_states, tile_bases, lane_rel_off, stream, lut, M_rows, K_cols, k_tile, max_tile_u16
):
    return torch.empty((M_rows, K_cols), dtype=torch.float8_e4m3fn, device=init_states.device)


@torch.library.custom_op("lossless_mdl::fp8_rans_linear", mutates_args=())
def fp8_rans_linear(
    x: torch.Tensor,
    init_states: torch.Tensor,
    tile_bases: torch.Tensor,
    lane_rel_off: torch.Tensor,
    stream: torch.Tensor,
    lut: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: Optional[torch.Tensor],
    M_rows: int,
    K_cols: int,
    k_tile: int,
    max_tile_u16: int,
    b_switch: int,
) -> torch.Tensor:
    orig_shape = x.shape
    x_2d = x.reshape(-1, K_cols)
    if not x_2d.is_contiguous():
        x_2d = x_2d.contiguous()
    if x_2d.dtype != torch.bfloat16:
        x_2d = x_2d.to(torch.bfloat16)

    B = x_2d.shape[0]
    rt = CudaDriverRuntime.get(init_states.device.index)
    n_kt = K_cols // k_tile
    n_rb = M_rows // 32
    stream_smem = 4 * max_tile_u16 * 2
    per_tensor = 1 if weight_scale.numel() == 1 else 0
    ws_f32 = weight_scale if weight_scale.dtype == torch.float32 else weight_scale.float()

    if B in (1, 2, 4, 8) and B <= b_switch:
        y_f32 = rt.get_f32_accum(B, M_rows)
        y_out = torch.empty((B, M_rows), dtype=torch.bfloat16, device=x.device)
        x_smem = (k_tile >> 2) * B * 16
        rt.launch(
            f"fused_u8_io_v4_b{B}",
            (n_kt, (n_rb + 3) // 4, 1), (128, 1, 1), x_smem + stream_smem,
            [
                init_states, tile_bases, lane_rel_off, stream, lut,
                rt.get_fp8_deq_lut(), ws_f32, x_2d, y_f32,
                M_rows, K_cols, k_tile, max_tile_u16, per_tensor,
            ],
        )
        total = B * M_rows
        rt.launch(
            "epilogue_f32_to_bf16_bias_zero",
            ((total + 255) // 256, 1, 1), (256, 1, 1), 0,
            [y_f32, y_out, bias, B, M_rows],
        )
        return y_out.reshape(*orig_shape[:-1], M_rows)

    # Prefill / Large Batch: Decompress FP8 -> dequantize to BF16 scratch -> cuBLAS Tensor Core GEMM!
    w_u8 = rt.get_u8_scratch(M_rows, K_cols)
    rt.launch(
        "gpu_u8_v4_decompress_fast",
        (n_kt, (n_rb + 3) // 4, 1), (128, 1, 1), stream_smem,
        [init_states, tile_bases, lane_rel_off, stream, lut, w_u8, M_rows, K_cols, k_tile, max_tile_u16],
    )
    w_bf16 = w_u8.view(torch.float8_e4m3fn).to(torch.bfloat16)
    if per_tensor:
        w_bf16 = w_bf16 * ws_f32.to(torch.bfloat16)
    else:
        w_bf16 = w_bf16 * ws_f32.view(-1, 1).to(torch.bfloat16)
    out = F.linear(x_2d, w_bf16, bias)
    return out.reshape(*orig_shape[:-1], M_rows)


@fp8_rans_linear.register_fake
def _fp8_rans_linear_fake(
    x, init_states, tile_bases, lane_rel_off, stream, lut, weight_scale, bias,
    M_rows, K_cols, k_tile, max_tile_u16, b_switch,
):
    return torch.empty((*x.shape[:-1], M_rows), dtype=torch.bfloat16, device=x.device)


# ===================== NVFP4 16-Ctx Vertical-Nibble Custom Op =====================
@torch.library.custom_op("lossless_mdl::nvfp4_vert16_decompress", mutates_args=())
def nvfp4_vert16_decompress(
    init_states: torch.Tensor,
    tile_bases: torch.Tensor,
    lane_rel_off: torch.Tensor,
    stream: torch.Tensor,
    luts16: torch.Tensor,
    M_rows: int,
    K_bytes: int,
    r_tile: int,
    max_tile_u16: int,
) -> torch.Tensor:
    rt = CudaDriverRuntime.get(init_states.device.index)
    out_u8 = torch.empty((M_rows, K_bytes), dtype=torch.uint8, device=init_states.device)
    n_cb = K_bytes // 16
    n_rt = M_rows // r_tile
    rt.launch(
        "gpu_nvfp4_vert16_decompress",
        (n_cb, (n_rt + 3) // 4, 1), (128, 1, 1), 4 * max_tile_u16 * 2,
        [init_states, tile_bases, lane_rel_off, stream, luts16, out_u8, M_rows, K_bytes, r_tile, max_tile_u16],
    )
    return out_u8


@nvfp4_vert16_decompress.register_fake
def _nvfp4_vert16_decompress_fake(
    init_states, tile_bases, lane_rel_off, stream, luts16, M_rows, K_bytes, r_tile, max_tile_u16
):
    return torch.empty((M_rows, K_bytes), dtype=torch.uint8, device=init_states.device)
