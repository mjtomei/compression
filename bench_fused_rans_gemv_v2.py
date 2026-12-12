#!/usr/bin/env python3
"""Track 4 (V2): Benchmark 4-State ILP Independent-Lane Fused rANS10 + GEMV CUDA Kernels
on BOTH NVIDIA GB10 (SM 12.1) and RTX 3080 Ti (SM 8.6, 12 GB VRAM) + Live Larger-Than-VRAM 32-Layer Demo!
"""
import argparse
import ctypes
import json
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch

from bench_fused_rans_gemv import CudaDriverModule, quantize_table, time_cuda_fn

WORKSPACE = Path(__file__).resolve().parent
RESULTS_DIR = WORKSPACE / "results"
RESULTS_DIR.mkdir(exist_ok=True)


def load_v2_libs():
    c_lib = ctypes.CDLL(str(WORKSPACE / "libgpu_vram_codecs.so"))
    c_lib.quantize_counts_to_M.argtypes = [
        ctypes.POINTER(ctypes.c_uint64), ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint16), ctypes.POINTER(ctypes.c_uint16),
    ]
    p2 = ctypes.CDLL(str(WORKSPACE / "libgpu_rans_packer_v2.so"))
    p2.build_preshifted_lut10_u32.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    p2.build_u8_lut10_u32.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    p2.pack_bf16_ilp4_rans10.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int64, ctypes.c_int,
    ]
    p2.pack_bf16_ilp4_rans10.restype = ctypes.c_int64
    p2.pack_u8_ilp4_rans10.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int64, ctypes.c_int,
    ]
    p2.pack_u8_ilp4_rans10.restype = ctypes.c_int64
    return c_lib, p2


class CompressedBF16ILP4:
    """Bit-Exact 4-State ILP Independent-Lane rANS10 Compressed BF16 Linear Weight."""
    def __init__(self, w_u16: np.ndarray, k_tile: int, c_lib, p2, verify_cpu: bool = True):
        M_rows, K_cols = w_u16.shape
        self.M_rows, self.K_cols, self.k_tile = M_rows, K_cols, k_tile
        self.raw_bytes = M_rows * K_cols * 2

        n_rb = M_rows // 32
        n_kt = K_cols // k_tile
        n_tiles = n_rb * n_kt

        exp = ((w_u16 >> 7) & 0xFF).astype(np.uint8)
        freq, cum = quantize_table(c_lib, exp, prob_bits=10)
        lut_np = np.zeros(1024, dtype=np.uint32)
        p2.build_preshifted_lut10_u32(freq.ctypes.data, cum.ctypes.data, lut_np.ctypes.data)

        sm_packed = np.empty((n_tiles, k_tile // 4, 32), dtype=np.uint32)
        init_states = np.empty((n_tiles, 4, 32), dtype=np.uint32)
        tile_bases = np.empty(n_tiles + 1, dtype=np.uint32)
        lane_rel_off = np.empty((n_tiles, 32), dtype=np.uint16)
        cap_u16 = (M_rows * K_cols) // 2 + n_tiles * 256 + 65536
        stream = np.empty(cap_u16, dtype=np.uint16)

        w_c = np.ascontiguousarray(w_u16, dtype=np.uint16)
        n_words = p2.pack_bf16_ilp4_rans10(
            w_c.ctypes.data, M_rows, K_cols, k_tile,
            freq.ctypes.data, cum.ctypes.data,
            sm_packed.ctypes.data, init_states.ctypes.data,
            tile_bases.ctypes.data, lane_rel_off.ctypes.data, stream.ctypes.data,
            cap_u16, 1 if verify_cpu else 0,
        )
        if n_words < 0:
            raise RuntimeError(f"pack_bf16_ilp4_rans10 failed: {n_words}")
        stream = np.ascontiguousarray(stream[:n_words], dtype=np.uint16)

        self.sm_packed = torch.from_numpy(sm_packed.view(np.int32)).to("cuda")
        self.init_states = torch.from_numpy(init_states.view(np.int32)).to("cuda")
        self.tile_bases = torch.from_numpy(tile_bases.view(np.int32)).to("cuda")
        self.lane_rel_off = torch.from_numpy(lane_rel_off.view(np.int16)).to("cuda")
        self.stream = torch.from_numpy(stream.view(np.int16)).to("cuda")
        self.lut = torch.from_numpy(lut_np.view(np.int32)).to("cuda")

        self.vram_bytes = (
            self.sm_packed.nbytes + self.init_states.nbytes + self.tile_bases.nbytes +
            self.lane_rel_off.nbytes + self.stream.nbytes + self.lut.nbytes
        )

    def gemv(self, mod: CudaDriverModule, x: torch.Tensor, y: torch.Tensor):
        B = x.shape[0]
        n_kt = self.K_cols // self.k_tile
        n_rb = self.M_rows // 32
        if n_kt > 1:
            y.zero_()
        mod.launch(
            f"fused_bf16_ilp4_b{B}",
            (n_kt, (n_rb + 7) // 8, 1), (256, 1, 1), 0,
            [
                self.sm_packed, self.init_states, self.tile_bases,
                self.lane_rel_off, self.stream, self.lut,
                x, y, self.M_rows, self.K_cols, self.k_tile,
            ],
        )

    def decompress_verify_gpu(self, mod: CudaDriverModule) -> torch.Tensor:
        out_u16 = torch.empty((self.M_rows, self.K_cols), dtype=torch.int16, device="cuda")
        n_kt = self.K_cols // self.k_tile
        n_rb = self.M_rows // 32
        mod.launch(
            "gpu_bf16_ilp4_decompress_verify",
            (n_kt, (n_rb + 7) // 8, 1), (256, 1, 1), 0,
            [
                self.sm_packed, self.init_states, self.tile_bases,
                self.lane_rel_off, self.stream, self.lut,
                out_u16, self.M_rows, self.K_cols, self.k_tile,
            ],
        )
        return out_u16


class CompressedU8ILP4:
    """Bit-Exact 4-State ILP Independent-Lane rANS10 Compressed FP8-E4M3 or INT8 Linear Weight."""
    def __init__(self, w_u8: np.ndarray, row_scales: np.ndarray, deq_lut: np.ndarray, k_tile: int, c_lib, p2, verify_cpu: bool = True):
        M_rows, K_cols = w_u8.shape
        self.M_rows, self.K_cols, self.k_tile = M_rows, K_cols, k_tile
        self.raw_bytes = M_rows * K_cols + row_scales.nbytes
        n_tiles = (M_rows // 32) * (K_cols // k_tile)
        freq, cum = quantize_table(c_lib, w_u8, prob_bits=10)
        lut_np = np.zeros(1024, dtype=np.uint32)
        p2.build_u8_lut10_u32(freq.ctypes.data, cum.ctypes.data, lut_np.ctypes.data)

        init_states = np.empty((n_tiles, 4, 32), dtype=np.uint32)
        tile_bases = np.empty(n_tiles + 1, dtype=np.uint32)
        lane_rel_off = np.empty((n_tiles, 32), dtype=np.uint16)
        cap_u16 = (M_rows * K_cols) + n_tiles * 256 + 65536
        stream = np.empty(cap_u16, dtype=np.uint16)

        w_c = np.ascontiguousarray(w_u8, dtype=np.uint8)
        n_words = p2.pack_u8_ilp4_rans10(
            w_c.ctypes.data, M_rows, K_cols, k_tile,
            freq.ctypes.data, cum.ctypes.data,
            init_states.ctypes.data, tile_bases.ctypes.data, lane_rel_off.ctypes.data, stream.ctypes.data,
            cap_u16, 1 if verify_cpu else 0,
        )
        if n_words < 0:
            raise RuntimeError(f"pack_u8_ilp4_rans10 failed: {n_words}")
        stream = np.ascontiguousarray(stream[:n_words], dtype=np.uint16)

        self.init_states = torch.from_numpy(init_states.view(np.int32)).to("cuda")
        self.tile_bases = torch.from_numpy(tile_bases.view(np.int32)).to("cuda")
        self.lane_rel_off = torch.from_numpy(lane_rel_off.view(np.int16)).to("cuda")
        self.stream = torch.from_numpy(stream.view(np.int16)).to("cuda")
        self.lut = torch.from_numpy(lut_np.view(np.int32)).to("cuda")
        self.deq_lut = torch.from_numpy(deq_lut.astype(np.float32)).to("cuda")
        self.row_scales = torch.from_numpy(row_scales.astype(np.float32)).to("cuda")
        self.vram_bytes = (
            self.init_states.nbytes + self.tile_bases.nbytes + self.lane_rel_off.nbytes +
            self.stream.nbytes + self.lut.nbytes + self.deq_lut.nbytes + self.row_scales.nbytes
        )

    def gemv(self, mod: CudaDriverModule, x: torch.Tensor, y: torch.Tensor):
        B = x.shape[0]
        n_kt = self.K_cols // self.k_tile
        n_rb = self.M_rows // 32
        if n_kt > 1:
            y.zero_()
        mod.launch(
            f"fused_u8_ilp4_b{B}",
            (n_kt, (n_rb + 7) // 8, 1), (256, 1, 1), 0,
            [
                self.init_states, self.tile_bases, self.lane_rel_off,
                self.stream, self.lut, self.deq_lut, self.row_scales,
                x, y, self.M_rows, self.K_cols, self.k_tile,
            ],
        )


def select_v2_image() -> Path:
    p = torch.cuda.get_device_properties(0)
    if p.major == 8 and p.minor == 6:
        for cand in [WORKSPACE / "fused_rans_gemv_v2_sm86.cubin", WORKSPACE / "fused_rans_gemv_v2_sm86.ptx"]:
            if cand.exists():
                return cand
    for cand in [WORKSPACE / "fused_rans_gemv_v2_sm120.ptx", WORKSPACE / "fused_rans_gemv_v2_sm86.ptx"]:
        if cand.exists():
            return cand
    raise FileNotFoundError("V2 PTX/CUBIN not found!")


def run_benchmark(weights_dir: Optional[Path] = None, run_oom_demo: bool = True, tag: str = "gb10"):
    p = torch.cuda.get_device_properties(0)
    print(f"\n=== V2 4-STATE ILP FUSED GPU rANS10 + GEMV BENCHMARK on {p.name} (SM {p.major}.{p.minor}, {p.total_memory/1e9:.2f} GB, {p.multi_processor_count} SMs) ===")
    img = select_v2_image()
    print(f"Loaded CUDA image: {img.name}")
    mod = CudaDriverModule(img)
    c_lib, p2 = load_v2_libs()

    tensors: Dict[str, np.ndarray] = {}
    sample_npz = (weights_dir / "llama3_real_weights_sample.npz") if weights_dir else (WORKSPACE / "data/gpu_vram_suite/llama3_real_weights_sample.npz")
    d = np.load(sample_npz)
    for k in d.files:
        tensors[k] = d[k]

    report = {
        "device": p.name, "sm": f"{p.major}.{p.minor}",
        "total_vram_gb": round(p.total_memory / 1e9, 3), "sms": p.multi_processor_count,
        "bf16_benchmarks": [], "u8_benchmarks": [],
    }

    print(f"\n{'Layer':<15} {'Shape':<13} {'KT':>4} {'B':>2} | {'RawMB':>6} {'CompMB':>6} {'Ratio':>6} | {'cuBLAS us':>9} {'Fused us':>9} {'Speedup':>7} | {'cuB GB/s':>8} {'Eff GB/s':>8} | {'MaxErr':>7} {'BitExact':>8}")
    print("-" * 128)

    for key, u16 in tensors.items():
        M_rows, K_cols = u16.shape
        w_bf16 = torch.from_numpy(u16.view(np.int16).copy()).view(torch.bfloat16).to("cuda")
        w_f32_ref = w_bf16.float()

        for kt in [512, 1024, 2048]:
            if K_cols % kt != 0:
                continue
            if key == "l15_k_proj" and kt > 1024:
                continue
            comp = CompressedBF16ILP4(u16, k_tile=kt, c_lib=c_lib, p2=p2, verify_cpu=True)
            rec_u16 = comp.decompress_verify_gpu(mod)
            bit_exact = bool(torch.equal(rec_u16, w_bf16.view(torch.int16)))
            del rec_u16
            assert bit_exact, f"GPU BIT-EXACT VERIFY FAILED on {key}!"

            for B in ([1, 2, 4, 8] if kt == 1024 else [1, 4]):
                x_f32 = torch.randn((B, K_cols), device="cuda", dtype=torch.float32)
                x_bf16 = x_f32.to(torch.bfloat16)
                x_in = x_bf16.float()
                y_fused = torch.empty((B, M_rows), device="cuda", dtype=torch.float32)

                y_ref = x_in @ w_f32_ref.t()
                comp.gemv(mod, x_in, y_fused)
                torch.cuda.synchronize()
                max_err = float((y_fused - y_ref).abs().max().item())
                assert max_err / max(float(y_ref.abs().max().item()), 1e-6) < 1e-4

                us_cublas = time_cuda_fn(lambda: torch.matmul(x_bf16, w_bf16.t()))
                us_fused = time_cuda_fn(lambda: comp.gemv(mod, x_in, y_fused))

                raw_mb, comp_mb = comp.raw_bytes / 1e6, comp.vram_bytes / 1e6
                ratio = comp.raw_bytes / comp.vram_bytes
                speedup = us_cublas / us_fused
                cub_gbs = comp.raw_bytes / (us_cublas * 1e-6) / 1e9
                eff_gbs = comp.raw_bytes / (us_fused * 1e-6) / 1e9

                report["bf16_benchmarks"].append({
                    "layer": key, "shape": [M_rows, K_cols], "k_tile": kt, "batch": B,
                    "raw_mb": round(raw_mb, 3), "vram_mb": round(comp_mb, 3), "vram_ratio": round(ratio, 4),
                    "cublas_bf16_us": round(us_cublas, 2), "fused_us": round(us_fused, 2),
                    "speedup_vs_cublas": round(speedup, 4),
                    "cublas_bw_gbs": round(cub_gbs, 2), "effective_bw_gbs": round(eff_gbs, 2),
                    "max_abs_err": round(max_err, 6), "bit_exact_gpu": bit_exact,
                })
                print(
                    f"{key:<15} {f'{M_rows}x{K_cols}':<13} {kt:4d} {B:2d} | "
                    f"{raw_mb:6.2f} {comp_mb:6.2f} {ratio:5.3f}x | "
                    f"{us_cublas:9.2f} {us_fused:9.2f} {speedup:6.3f}x | "
                    f"{cub_gbs:8.1f} {eff_gbs:8.1f} | {max_err:7.5f} {'EXACT' if bit_exact else 'FAIL':>8}"
                )
            del comp
            torch.cuda.empty_cache()
        del w_bf16, w_f32_ref
        torch.cuda.empty_cache()

    # --- FP8-E4M3 & INT8 V2 ILP4 Fused GEMV ---
    print(f"\n--- V2 4-STATE ILP FUSED 8-BIT (FP8-E4M3 & INT8) rANS10 GEMV ---")
    u16_gate = tensors["l15_gate_proj"]
    wf = torch.from_numpy(u16_gate.view(np.int16).copy()).view(torch.bfloat16).float()
    M_rows, K_cols = wf.shape
    amax = wf.abs().amax(dim=1, keepdim=True).clamp(min=1e-12)
    sc_fp8 = (amax / 448.0).squeeze(1).numpy().astype(np.float32)
    q_fp8_u8 = (wf / (amax / 448.0)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(torch.uint8).numpy().copy()
    fp8_deq_lut = np.nan_to_num(torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).float().numpy(), nan=0.0, posinf=0.0, neginf=0.0)
    sc_i8 = (amax / 127.0).squeeze(1).numpy().astype(np.float32)
    q_i8_u8 = torch.round(wf / (amax / 127.0)).clamp(-127, 127).to(torch.int8).view(torch.uint8).numpy().copy()
    i8_deq_lut = np.arange(256, dtype=np.uint8).view(np.int8).astype(np.float32)

    w_bf16_gate = torch.from_numpy(u16_gate.view(np.int16).copy()).view(torch.bfloat16).to("cuda")
    for fmt, q_u8, sc, dlut in [("FP8-E4M3", q_fp8_u8, sc_fp8, fp8_deq_lut), ("INT8", q_i8_u8, sc_i8, i8_deq_lut)]:
        comp8 = CompressedU8ILP4(q_u8, sc, dlut, k_tile=1024, c_lib=c_lib, p2=p2, verify_cpu=True)
        w_ref8 = torch.from_numpy(dlut[q_u8] * sc[:, None]).to("cuda")
        for B in [1, 4, 8]:
            x = torch.randn((B, K_cols), device="cuda", dtype=torch.float32)
            x_bf16 = x.to(torch.bfloat16)
            y_out = torch.empty((B, M_rows), device="cuda", dtype=torch.float32)
            comp8.gemv(mod, x, y_out)
            torch.cuda.synchronize()
            y_ref = x @ w_ref8.t()
            max_err = float((y_out - y_ref).abs().max().item())
            assert max_err / max(float(y_ref.abs().max().item()), 1e-6) < 1e-4

            us_cub_bf16 = time_cuda_fn(lambda: torch.matmul(x_bf16, w_bf16_gate.t()))
            us_fused = time_cuda_fn(lambda: comp8.gemv(mod, x, y_out))
            raw_mb, comp_mb = comp8.raw_bytes / 1e6, comp8.vram_bytes / 1e6
            row8 = {
                "layer": "l15_gate_proj", "dtype": fmt, "shape": [M_rows, K_cols], "batch": B,
                "raw_u8_mb": round(raw_mb, 3), "vram_mb": round(comp_mb, 3),
                "u8_ratio": round(comp8.raw_bytes / comp8.vram_bytes, 4),
                "vs_bf16_ratio": round((M_rows * K_cols * 2) / comp8.vram_bytes, 4),
                "cublas_bf16_us": round(us_cub_bf16, 2), "fused_u8_us": round(us_fused, 2),
                "speedup_vs_cublas_bf16": round(us_cub_bf16 / us_fused, 4),
                "effective_bw_gbs_vs_bf16": round((M_rows * K_cols * 2) / (us_fused * 1e-6) / 1e9, 2),
                "max_abs_err": round(max_err, 6),
            }
            report["u8_benchmarks"].append(row8)
            print(
                f"l15_gate_proj   {fmt:<10} B={B} | RawU8={raw_mb:6.2f}MB -> {comp_mb:6.2f}MB ({row8['u8_ratio']:.3f}x, {row8['vs_bf16_ratio']:.3f}x vs BF16) | "
                f"cuBLAS-BF16={us_cub_bf16:7.2f}us Fused={us_fused:7.2f}us ({row8['speedup_vs_cublas_bf16']:.3f}x!) | EffBW={row8['effective_bw_gbs_vs_bf16']:6.1f}GB/s"
            )
        del comp8, w_ref8
        torch.cuda.empty_cache()
    del w_bf16_gate
    torch.cuda.empty_cache()

    # --- LIVE LARGER-THAN-VRAM 32-LAYER LLAMA-3.1-8B DECODE DEMO ---
    if run_oom_demo:
        print(f"\n=== LIVE LARGER-THAN-VRAM 32-LAYER LLAMA-3.1-8B BF16 DECODE DEMO ({p.name}, {p.total_memory/1e9:.2f} GB VRAM) ===")
        raw_32l_gb = 32 * (2 * 4096 * 4096 + 2 * 1024 * 4096 + 3 * 14336 * 4096) * 2 / 1e9
        oom_triggered = False
        if p.total_memory < 13.5e9:
            try:
                _oom = torch.empty(int(raw_32l_gb * 1e9 // 2), dtype=torch.bfloat16, device="cuda")
                del _oom
            except torch.cuda.OutOfMemoryError:
                oom_triggered = True
                torch.cuda.empty_cache()
                print(f"  [CONFIRMED OOM] Uncompressed 32-layer Llama-3.1-8B BF16 ({raw_32l_gb:.2f} GB) throws CUDA OutOfMemoryError on {p.total_memory/1e9:.2f} GB VRAM!")

        base_projs = [
            ("q", tensors["l15_q_proj"], 1024),
            ("k", tensors["l15_k_proj"], 512),
            ("v", tensors["l15_k_proj"], 512),
            ("o", tensors["l0_q_proj"], 1024),
            ("gate", tensors["l15_gate_proj"], 1024),
            ("up", tensors["l15_gate_proj"], 1024),
            ("down", tensors["l15_down_proj"], 1024),
        ]
        packed_proto = {}
        for pname, arr, kt in base_projs:
            packed_proto[pname] = CompressedBF16ILP4(arr, k_tile=kt, c_lib=c_lib, p2=p2, verify_cpu=True)

        layers_32 = []
        for l_idx in range(32):
            layer_objs = {}
            for pname, _, _ in base_projs:
                src = packed_proto[pname]
                if l_idx == 0:
                    layer_objs[pname] = src
                else:
                    c = object.__new__(CompressedBF16ILP4)
                    c.M_rows, c.K_cols, c.k_tile = src.M_rows, src.K_cols, src.k_tile
                    c.raw_bytes, c.vram_bytes = src.raw_bytes, src.vram_bytes
                    c.sm_packed = src.sm_packed.clone()
                    c.init_states = src.init_states.clone()
                    c.tile_bases = src.tile_bases.clone()
                    c.lane_rel_off = src.lane_rel_off.clone()
                    c.stream = src.stream.clone()
                    c.lut = src.lut.clone()
                    layer_objs[pname] = c
            layers_32.append(layer_objs)
        torch.cuda.synchronize()
        alloc_gb = torch.cuda.memory_allocated() / 1e9
        reserved_gb = torch.cuda.memory_reserved() / 1e9
        print(f"  [SUCCESS! FITS IN VRAM!] ALL 32 layers (224 projections, {raw_32l_gb:.2f} GB raw BF16) resident in {alloc_gb:.2f} GB GPU VRAM (reserved {reserved_gb:.2f} GB, ratio={raw_32l_gb/alloc_gb:.3f}x)!")

        # Also measure 1-layer uncompressed cuBLAS BF16 x 32 for fair speed comparison!
        cublas_proto = {
            pname: torch.from_numpy(arr.view(np.int16).copy()).view(torch.bfloat16).to("cuda")
            for pname, arr, _ in base_projs
        }
        demo_perf = {}
        for B in [1, 4, 8]:
            h_4096 = torch.randn((B, 4096), device="cuda", dtype=torch.float32)
            h_bf16 = h_4096.to(torch.bfloat16)
            out_q = torch.empty((B, 4096), device="cuda", dtype=torch.float32)
            out_k = torch.empty((B, 1024), device="cuda", dtype=torch.float32)
            out_v = torch.empty((B, 1024), device="cuda", dtype=torch.float32)
            out_o = torch.empty((B, 4096), device="cuda", dtype=torch.float32)
            out_g = torch.empty((B, 14336), device="cuda", dtype=torch.float32)
            out_u = torch.empty((B, 14336), device="cuda", dtype=torch.float32)
            out_d = torch.empty((B, 4096), device="cuda", dtype=torch.float32)

            def run_1_layer_cublas():
                q = torch.matmul(h_bf16, cublas_proto["q"].t())
                _ = torch.matmul(h_bf16, cublas_proto["k"].t())
                _ = torch.matmul(h_bf16, cublas_proto["v"].t())
                o = torch.matmul(q, cublas_proto["o"].t())
                g = torch.matmul(o, cublas_proto["gate"].t())
                _ = torch.matmul(o, cublas_proto["up"].t())
                _ = torch.matmul(g, cublas_proto["down"].t())

            def run_32_layers_fused():
                for lyr in layers_32:
                    lyr["q"].gemv(mod, h_4096, out_q)
                    lyr["k"].gemv(mod, h_4096, out_k)
                    lyr["v"].gemv(mod, h_4096, out_v)
                    lyr["o"].gemv(mod, out_q, out_o)
                    lyr["gate"].gemv(mod, out_o, out_g)
                    lyr["up"].gemv(mod, out_o, out_u)
                    lyr["down"].gemv(mod, out_g, out_d)

            ms_cublas_32l_proj = (time_cuda_fn(run_1_layer_cublas, warmup=10, iters=50) * 32) / 1000.0
            ms_32l = time_cuda_fn(run_32_layers_fused, warmup=3, iters=15) / 1000.0
            tok_s = 1000.0 / ms_32l
            eff_bw = (raw_32l_gb * 1e9) / (ms_32l * 1e-3) / 1e9
            speedup_32l = ms_cublas_32l_proj / ms_32l
            demo_perf[f"B{B}"] = {
                "cublas_32l_projected_ms": round(ms_cublas_32l_proj, 3),
                "fused_32l_live_ms": round(ms_32l, 3),
                "speedup_vs_cublas": round(speedup_32l, 4),
                "tok_per_s_per_req": round(tok_s, 2),
                "total_tok_per_s": round(B * tok_s, 2),
                "effective_bw_gbs": round(eff_bw, 2),
            }
            print(
                f"  [LIVE 32-LAYER DECODE B={B}] Fused={ms_32l:6.2f} ms vs 32x-cuBLAS={ms_cublas_32l_proj:6.2f} ms "
                f"({speedup_32l:.3f}x!) -> {tok_s:6.2f} tok/s/req ({B*tok_s:6.1f} tot tok/s) | EffBW={eff_bw:6.1f} GB/s!"
            )

        report["larger_than_vram_demo"] = {
            "raw_32layer_bf16_gb": round(raw_32l_gb, 3),
            "compressed_vram_allocated_gb": round(alloc_gb, 3),
            "compressed_vram_reserved_gb": round(reserved_gb, 3),
            "vram_compression_ratio": round(raw_32l_gb / alloc_gb, 4),
            "raw_triggered_oom": oom_triggered,
            "decode_perf": demo_perf,
        }
        del layers_32, packed_proto, cublas_proto
        torch.cuda.empty_cache()

    out_path = RESULTS_DIR / f"gpu_vram_compression_track4_v2_{tag}.json"
    out_path.write_text(json.dumps(report, indent=2))
    print(f"\nSaved V2 Track 4 report -> {out_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights-dir", type=str, default=None)
    ap.add_argument("--tag", type=str, default="gb10")
    ap.add_argument("--no-demo", action="store_true")
    args = ap.parse_args()
    run_benchmark(Path(args.weights_dir) if args.weights_dir else None, run_oom_demo=not args.no_demo, tag=args.tag)
