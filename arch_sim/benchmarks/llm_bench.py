#!/usr/bin/env python3
"""Real CPU Transformer LLM Inference Benchmark (BF16 & FP32) for Architectural Memory Tracing.
ALWAYS runs CPU-ONLY (never touches GPU!).
Modes:
  --dtype bf16 : 6-layer Llama-style Transformer (d=768, 12H/4KVH GQA, SwiGLU d_ff=2048)
                 prefill (seq=128) + autoregressive KV-cache decode (32 steps, ~75 MB live working set).
  --dtype fp32 : 6-layer ViT/Encoder Transformer (d=512, 8H, GELU d_ff=2048)
                 batched patch sequence forward passes in FP32 (~60 MB live working set).
"""
import argparse
import math
import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(1)


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        var = x.float().pow(2).mean(dim=-1, keepdim=True)
        return (x.float() * torch.rsqrt(var + self.eps)).to(x.dtype) * self.weight


class LlamaBlock(nn.Module):
    def __init__(self, d: int, n_heads: int, n_kv: int, d_ff: int):
        super().__init__()
        self.n_heads = n_heads
        self.n_kv = n_kv
        self.hd = d // n_heads
        self.n1 = RMSNorm(d)
        self.n2 = RMSNorm(d)
        self.wq = nn.Linear(d, n_heads * self.hd, bias=False)
        self.wk = nn.Linear(d, n_kv * self.hd, bias=False)
        self.wv = nn.Linear(d, n_kv * self.hd, bias=False)
        self.wo = nn.Linear(n_heads * self.hd, d, bias=False)
        self.w_gate = nn.Linear(d, d_ff, bias=False)
        self.w_up = nn.Linear(d, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d, bias=False)

    def forward(self, x: torch.Tensor, kv_cache: tuple[torch.Tensor, torch.Tensor] | None, pos: int):
        B, T, D = x.shape
        h = self.n1(x)
        q = self.wq(h).view(B, T, self.n_heads, self.hd).transpose(1, 2)
        k = self.wk(h).view(B, T, self.n_kv, self.hd).transpose(1, 2)
        v = self.wv(h).view(B, T, self.n_kv, self.hd).transpose(1, 2)
        if kv_cache is not None:
            kc, vc = kv_cache
            kc[:, :, pos : pos + T, :] = k
            vc[:, :, pos : pos + T, :] = v
            k_full = kc[:, :, : pos + T, :]
            v_full = vc[:, :, : pos + T, :]
        else:
            k_full, v_full = k, v
        rep = self.n_heads // self.n_kv
        k_exp = k_full.repeat_interleave(rep, dim=1)
        v_exp = v_full.repeat_interleave(rep, dim=1)
        scores = torch.matmul(q, k_exp.transpose(-2, -1)) / math.sqrt(self.hd)
        attn = F.softmax(scores.float(), dim=-1).to(x.dtype)
        out = torch.matmul(attn, v_exp).transpose(1, 2).contiguous().view(B, T, D)
        x = x + self.wo(out)
        h2 = self.n2(x)
        # ReLU^2 / SiLU sparse activations realistic for modern LLMs
        x = x + self.w_down(F.silu(self.w_gate(h2)) * self.w_up(h2))
        return x


def run_bf16():
    torch.manual_seed(42)
    dtype = torch.bfloat16
    n_layers, d, n_heads, n_kv, d_ff = 6, 768, 12, 4, 2048
    max_seq = 512
    B = 4
    blocks = nn.ModuleList([LlamaBlock(d, n_heads, n_kv, d_ff) for _ in range(n_layers)]).to(dtype).eval()
    lm_head = nn.Linear(d, 4096, bias=False).to(dtype).eval()
    kv_caches = [
        (
            torch.zeros(B, n_kv, max_seq, d // n_heads, dtype=dtype),
            torch.zeros(B, n_kv, max_seq, d // n_heads, dtype=dtype),
        )
        for _ in range(n_layers)
    ]
    with torch.no_grad():
        # Prefill 128 tokens
        x = torch.randn(B, 128, d, dtype=dtype) * 0.5
        for i, blk in enumerate(blocks):
            x = blk(x, kv_caches[i], 0)
        # Autoregressive KV-cache decode (memory-bandwidth bound! Streams weights + KV cache!)
        cur = x[:, -1:, :]
        checksum = 0.0
        for step in range(48):
            pos = 128 + step
            h = cur
            for i, blk in enumerate(blocks):
                h = blk(h, kv_caches[i], pos)
            logits = lm_head(h)
            checksum += float(logits[0, 0, 0].float())
            cur = h * 0.9 + 0.1 * cur
        print(f"LLM_BF16_DONE checksum={checksum:.4f}", flush=True)


def run_fp32():
    torch.manual_seed(1337)
    dtype = torch.float32
    n_layers, d, n_heads, n_kv, d_ff = 6, 512, 8, 8, 2048
    B, T = 4, 196
    blocks = nn.ModuleList([LlamaBlock(d, n_heads, n_kv, d_ff) for _ in range(n_layers)]).to(dtype).eval()
    with torch.no_grad():
        x = torch.randn(B, T, d, dtype=dtype) * 0.5
        checksum = 0.0
        for it in range(10):
            h = x
            for blk in blocks:
                h = blk(h, None, 0)
            checksum += float(h[0, 0, 0])
            x = 0.85 * x + 0.15 * h
        print(f"LLM_FP32_DONE checksum={checksum:.4f}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dtype", choices=["bf16", "fp32"], required=True)
    args = ap.parse_args()
    if args.dtype == "bf16":
        run_bf16()
    else:
        run_fp32()
