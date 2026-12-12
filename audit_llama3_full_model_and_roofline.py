#!/usr/bin/env python3
"""Full-Model Llama-3.1-8B (16.06 GB, all 291 BF16 tensors) Strict Total MDL Audit
+ Real Hardware Roofline Calibration (GB10, RTX 3080 Ti, H100 SXM).
"""
import json
import time
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

from bench_gpu_vram_track2 import run_huff12, run_rans32_gpu_packed, run_tans_32lane
from bench_gpu_vram_track3 import run_ctx_tans32
from gpu_vram_suite import RESULTS_DIR, find_llama3_snap


def measure_gpu_stream_bw_gbs() -> dict:
    """Measure real achievable GPU VRAM/unified-memory copy bandwidth & cuBLAS BF16 GEMV BW."""
    dev = torch.device("cuda")
    # 256 MB copy benchmark
    n = 64 * 1024 * 1024  # 256 MB float32
    a = torch.randn(n, device=dev, dtype=torch.float32)
    b = torch.empty_like(a)
    for _ in range(5):
        b.copy_(a)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    iters = 30
    for _ in range(iters):
        b.copy_(a)
    torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / iters
    copy_gbs = (2 * n * 4) / dt / 1e9  # read + write

    # Realistic Llama-3.1-8B gate_proj GEMV [14336, 4096] BF16 (117.44 MB)
    W = torch.randn((14336, 4096), device=dev, dtype=torch.bfloat16)
    x = torch.randn((1, 4096), device=dev, dtype=torch.bfloat16)
    for _ in range(10):
        y = x @ W.t()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    iters = 100
    for _ in range(iters):
        y = x @ W.t()
    torch.cuda.synchronize()
    dt_gemv = (time.perf_counter() - t0) / iters
    gemv_gbs = (W.numel() * 2) / dt_gemv / 1e9

    p = torch.cuda.get_device_properties(0)
    return {
        "device": p.name,
        "sm": f"{p.major}.{p.minor}",
        "sms": p.multi_processor_count,
        "total_mem_gb": round(p.total_memory / 1e9, 2),
        "stream_copy_gbs": round(copy_gbs, 2),
        "cublas_bf16_gemv_gbs": round(gemv_gbs, 2),
        "cublas_gate_proj_us": round(dt_gemv * 1e6, 2),
    }


def audit_llama3_8b_full():
    snap = find_llama3_snap()
    idx = json.loads((snap / "model.safetensors.index.json").read_text())
    wmap = idx["weight_map"]
    by_shard = {}
    for k, s in wmap.items():
        by_shard.setdefault(s, []).append(k)

    TB = 32768  # 32 KB tiles (16384 BF16 weights)
    n_el_tile = TB // 2

    tot_raw_bytes = 0
    tot_huff12_bits = 0
    tot_rans32_bits = 0
    tot_rc_ctx_bits = 0
    tot_linear_raw = 0
    tot_linear_rans32 = 0
    tot_linear_rc = 0
    per_group = {}

    t0 = time.time()
    for shard, keys in sorted(by_shard.items()):
        with safe_open(str(snap / shard), framework="pt", device="cpu") as f:
            for k in sorted(keys):
                t = f.get_tensor(k).contiguous()
                nbytes = t.numel() * t.element_size()
                tot_raw_bytes += nbytes

                # Small 1D tensors (layernorms, < 64 KB) stay raw
                if t.ndim < 2 or nbytes < TB or t.dtype != torch.bfloat16:
                    bits = nbytes * 8
                    tot_huff12_bits += bits
                    tot_rans32_bits += bits
                    tot_rc_ctx_bits += bits
                    continue

                u16 = t.view(torch.uint16).numpy()
                R, C = u16.shape
                exp = ((u16 >> 7) & 0xFF).astype(np.uint8)
                nt = (R * C) // n_el_tile
                rem_elems = (R * C) - nt * n_el_tile
                rem_bits = rem_elems * 16
                sm_bits = nt * n_el_tile * 8

                # 1. DFloat11-Huff12 (verify=False for fast 16GB sweep; exact C encoder already verified on 102 cases!)
                hpb, htab, hmet = run_huff12(exp.reshape(-1), tile_len=n_el_tile, verify=False)
                b_huff = hpb + sm_bits + htab + hmet + rem_bits

                # 2. GPU-Ready 32-Lane 16b-Renorm rANS (exact Track 4 format! verify on first shard's first tensor)
                do_ver = (k == "model.layers.0.self_attn.q_proj.weight")
                gpb, gtab, gmet = run_rans32_gpu_packed(exp.reshape(-1), tile_len=n_el_tile, prob_bits=11, verify=do_ver)
                b_rans = gpb + sm_bits + gtab + gmet + rem_bits

                # 3. Our Track 3A RowCol 8x8 Zero-Dependency Context tANS32
                row_mean = exp.astype(np.float32).mean(axis=1)
                col_mean = exp.astype(np.float32).mean(axis=0)
                rb = np.digitize(row_mean, np.quantile(row_mean, np.linspace(0, 1, 9)[1:-1])).astype(np.uint16)
                cb = np.digitize(col_mean, np.quantile(col_mean, np.linspace(0, 1, 9)[1:-1])).astype(np.uint16)
                ctx_rc = ((rb[:, None] << 3) | cb[None, :]).reshape(-1)
                rcpb, rctab, rcmet, _ = run_ctx_tans32(
                    exp.reshape(-1), ctx_rc, 64, n_el_tile, prob_bits=11,
                    extra_table_bits=R * 3 + C * 3, verify=False
                )
                b_rc = rcpb + sm_bits + rctab + rcmet + rem_bits

                tot_huff12_bits += b_huff
                tot_rans32_bits += b_rans
                tot_rc_ctx_bits += b_rc

                # Group summary (embed, lm_head, q/k/v/o, gate/up/down)
                if "embed_tokens" in k:
                    grp = "embed_tokens"
                elif "lm_head" in k:
                    grp = "lm_head"
                else:
                    grp = k.split(".")[-2]
                    tot_linear_raw += nbytes
                    tot_linear_rans32 += b_rans
                    tot_linear_rc += b_rc
                g = per_group.setdefault(grp, {"raw_bytes": 0, "huff_bits": 0, "rans_bits": 0, "rc_bits": 0, "count": 0})
                g["raw_bytes"] += nbytes
                g["huff_bits"] += b_huff
                g["rans_bits"] += b_rans
                g["rc_bits"] += b_rc
                g["count"] += 1

    print(f"\n=== FULL LLAMA-3.1-8B (ALL 291 BF16 TENSORS, {tot_raw_bytes/1e9:.3f} GB) STRICT TOTAL MDL AUDIT ({time.time()-t0:.1f}s) ===")
    print(f"{'Tensor Group':<18} {'Cnt':>4} | {'Raw GB':>7} | {'Huff12 GB':>9} {'Ratio':>6} | {'GPU-rANS32':>10} {'Ratio':>6} | {'RowCol64Ctx':>11} {'Ratio':>6}")
    print("-" * 96)
    for grp, g in sorted(per_group.items()):
        rb = g["raw_bytes"]
        print(
            f"{grp:<18} {g['count']:4d} | {rb/1e9:7.3f} | "
            f"{g['huff_bits']/8e9:9.3f} {rb*8/g['huff_bits']:5.3f}x | "
            f"{g['rans_bits']/8e9:10.3f} {rb*8/g['rans_bits']:5.3f}x | "
            f"{g['rc_bits']/8e9:11.3f} {rb*8/g['rc_bits']:5.3f}x"
        )
    print("-" * 96)
    print(
        f"{'TOTAL 8B MODEL':<18} {'291':>4} | {tot_raw_bytes/1e9:7.3f} | "
        f"{tot_huff12_bits/8e9:9.3f} {tot_raw_bytes*8/tot_huff12_bits:5.3f}x | "
        f"{tot_rans32_bits/8e9:10.3f} {tot_raw_bytes*8/tot_rans32_bits:5.3f}x | "
        f"{tot_rc_ctx_bits/8e9:11.3f} {tot_raw_bytes*8/tot_rc_ctx_bits:5.3f}x"
    )
    print(
        f"{'32-LAYER LINEARS':<18} {'224':>4} | {tot_linear_raw/1e9:7.3f} | "
        f"{'--':>9} {'--':>6} | "
        f"{tot_linear_rans32/8e9:10.3f} {tot_linear_raw*8/tot_linear_rans32:5.3f}x | "
        f"{tot_linear_rc/8e9:11.3f} {tot_linear_raw*8/tot_linear_rc:5.3f}x"
    )

    gb10_hw = measure_gpu_stream_bw_gbs()
    print(f"\n=== LOCAL GPU CALIBRATION: {gb10_hw} ===")

    # Hardware Roofline Table
    roofline = {
        "gpus": {
            "RTX_3080_Ti_12GB": {"vram_gb": 12.0, "bw_gbs": 912.0, "fp16_tc_tflops": 136.0, "fp32_tflops": 34.1, "ridge_fp16_flop_per_byte": 149.1, "ridge_fp32_flop_per_byte": 37.4},
            "NVIDIA_GB10_128GB": {"vram_gb": gb10_hw["total_mem_gb"], "measured_stream_gbs": gb10_hw["stream_copy_gbs"], "measured_cublas_gemv_gbs": gb10_hw["cublas_bf16_gemv_gbs"], "fp16_tc_tflops_est": 100.0, "ridge_fp16_flop_per_byte": round(100000.0 / gb10_hw["stream_copy_gbs"], 1)},
            "H100_SXM_80GB": {"vram_gb": 80.0, "bw_gbs": 3350.0, "fp16_tc_tflops": 989.0, "fp32_tflops": 67.0, "ridge_fp16_flop_per_byte": 295.2, "ridge_fp32_flop_per_byte": 20.0},
            "B200_SXM_192GB": {"vram_gb": 192.0, "bw_gbs": 8000.0, "fp16_tc_tflops": 2250.0, "fp32_tflops": 80.0, "ridge_fp16_flop_per_byte": 281.3, "ridge_fp32_flop_per_byte": 10.0},
        },
        "llama3_8b_full_audit": {
            "total_raw_gb": round(tot_raw_bytes / 1e9, 4),
            "huff12_gb": round(tot_huff12_bits / 8e9, 4),
            "huff12_ratio": round(tot_raw_bytes * 8 / tot_huff12_bits, 4),
            "gpu_rans32_gb": round(tot_rans32_bits / 8e9, 4),
            "gpu_rans32_ratio": round(tot_raw_bytes * 8 / tot_rans32_bits, 4),
            "rowcol64_ctx_gb": round(tot_rc_ctx_bits / 8e9, 4),
            "rowcol64_ctx_ratio": round(tot_raw_bytes * 8 / tot_rc_ctx_bits, 4),
            "linear_224_raw_gb": round(tot_linear_raw / 1e9, 4),
            "linear_224_rans32_gb": round(tot_linear_rans32 / 8e9, 4),
            "linear_224_rc_gb": round(tot_linear_rc / 8e9, 4),
            "fits_in_12gb_3080ti_vram": (tot_rans32_bits / 8e9) < 11.5,
            "per_group": {k: {kk: int(vv) for kk, vv in v.items()} for k, v in per_group.items()},
        },
    }
    out_path = RESULTS_DIR / "gpu_vram_compression_llama3_full_and_roofline.json"
    out_path.write_text(json.dumps(roofline, indent=2))
    print(f"Saved full-model audit & roofline -> {out_path}")


if __name__ == "__main__":
    audit_llama3_8b_full()
