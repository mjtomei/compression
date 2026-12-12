#!/usr/bin/env python3
"""
High-Recall Wafer-Scale Attention & Productized Subquadratic Baselines Shootout
===============================================================================
100% apples-to-apples with exp_45m_f3_fullctx_4k.py (F3: W1.58 x A4 + ReLU^2 + SubLN,
6L d=512 8H, head_dim=64, d_ff=2048, V=16,384 BPE, Native L=4096, 160M tok/arm +
350-step Phase 2 100%-calibrated Disjoint Paraphrased Needle/MQAR SFT).

Goal: Push Needle (1K..16K) & Multi-Needle MQAR (4/8) from ~60% -> 90-100% while
benchmarking directly against shipped productized subquadratic / hybrid architectures
under BOTH Dense AND zero-stall wafer hardware modes:
  - bubble_prefetch : Hard 1-token-ahead q_prefetch(h_{t-1}) -> W=32 + Top-64 L0 (0 decode stall!)
  - chunk64_prefill : 64 prompt tokens share ONE Stage-1 (k_min, k_max) scan -> Top-32 (0 prefill stall!)
  - chrono_pagebound: Exact per-query (k_min, k_max) Page-Bound -> Top-32 + W=32

5 Arms:
  1. Llama4_iRoPE_SWA512_FullKV_SSMax :
       Productized Llama-4 iRoPE / Gemma-3 style: 4x O(1) Sliding-Window RoPE (W=512, 0.002% wafer)
       + 2x Global Full-Width INT4 KV (8H x 64d) NoPE + SSMax + BubblePrefetch(Top-64)/Chunk64!
  2. DeepSeek_MLA_All6L_cKV256_DSA :
       Productized DeepSeek-V3/V3.2 MLA + DSA style: ALL 6 layers global lossless retrieval via
       shared low-rank INT4 latent c_KV=256 (up-proj K_nope 48d + V 64d) + decoupled 16d RoPE key
       + SSMax + decoupled BubblePrefetch(Top-64)/Chunk64!
  3. Qwen3Next_GDN_FullKV_PartRoPE25_AddTCAM :
       Un-starved wafer champion upgrade: 4x ZeroMultGDN (e<=14, g=1) + 2x Full-Width INT4 KV
       (8H x 64d) with 25% Partial-RoPE (16d RoPE 500k) + 75% NoPE+SSMax + Matt's Additive
       Shifted-KV/GDN-Surprise TCAM256 + BubblePrefetch(Top-64)/Chunk64!
  4. Mamba2_Hybrid3to1_FullKV_PartRoPE25 :
       Productized NVIDIA Nemotron-H / Jamba Mamba-2 Hybrid: 4x Mamba-2 SSD (d_state=64, C=128)
       + 2x Global Full-Width INT4 KV (Partial-RoPE 25% + 75% NoPE+SSMax) + BubblePrefetch/Chunk64!
  5. Titans_TTTMLP_Hybrid3to1_FullKV_PartRoPE25 :
       Bubble-time Nonlinear O(1) Memory (Google Titans / TTT-MLP): 4x online 2-layer ReLU^2 MLP
       memory (chunked C=128 surprise-momentum SGD update inside idle wafer bubbles!)
       + 2x Global Full-Width INT4 KV (Partial-RoPE 25% + 75% NoPE+SSMax) + BubblePrefetch/Chunk64!
"""

import gc
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import exp_45m_f3_fullctx_4k as base
import exp_45m_f3_131k_v2 as v2

DEVICE = base.DEVICE
AMP_DTYPE = base.AMP_DTYPE
USE_SCALER = base.USE_SCALER
VOCAB_SIZE = base.VOCAB_SIZE
SEQ_LEN = base.SEQ_LEN
N_LAYERS = base.N_LAYERS
D_MODEL = base.D_MODEL
N_HEADS = base.N_HEADS
HEAD_DIM = base.HEAD_DIM
D_FF_RELU2 = base.D_FF_RELU2
TOTAL_TOKENS = base.TOTAL_TOKENS
EVAL_EVERY_TOKENS = base.EVAL_EVERY_TOKENS
MICRO_BATCH = base.MICRO_BATCH
GRAD_ACCUM = base.GRAD_ACCUM
TOK_PER_STEP = base.TOK_PER_STEP
LR = base.LR
WEIGHT_DECAY = base.WEIGHT_DECAY
SEED = base.SEED

RESULTS_PATH = Path(os.environ.get("HIGHRECALL_RESULTS_PATH", "/content/exp_45m_f3_highrecall_results.json"))
ARMS = [
    "Llama4_iRoPE_SWA512_FullKV_SSMax",
    "DeepSeek_MLA_All6L_cKV256_DSA",
    "Qwen3Next_GDN_FullKV_PartRoPE25_AddTCAM",
    "Mamba2_Hybrid3to1_FullKV_PartRoPE25",
    "Titans_TTTMLP_Hybrid3to1_FullKV_PartRoPE25",
]
if os.environ.get("HIGHRECALL_ARMS"):
    ARMS = [a.strip() for a in os.environ["HIGHRECALL_ARMS"].split(",") if a.strip()]


# ---------------------------------------------------------------------------
# Partial-RoPE Helper (applies RoPE to first `rope_dim` dims, leaves rest NoPE!)
# ---------------------------------------------------------------------------
def apply_partial_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, rope_dim: int) -> torch.Tensor:
    if rope_dim <= 0:
        return x
    if rope_dim == x.shape[-1]:
        return base.apply_rope(x, cos, sin)
    xr, xn = x[..., :rope_dim], x[..., rope_dim:]
    xr = base.apply_rope(xr, cos[..., : rope_dim // 2], sin[..., : rope_dim // 2])
    return torch.cat([xr, xn], dim=-1)


# ---------------------------------------------------------------------------
# O(1) Local Backbone #1: Sliding-Window RoPE Attention (W=512, Llama-4 / Gemma-3)
# ---------------------------------------------------------------------------
class SlidingWindowRoPEAttnA4(nn.Module):
    """Exact O(L * W) chunked Sliding-Window INT4 KV Attention (W=512, RoPE base=10k).
    Hardware: simple circular SRAM ring-buffer (~0.002% of a 3nm wafer!), 0 decode/prefill stall!
    """
    def __init__(self, d_model: int, n_heads: int = 8, head_dim: int = 64, window: int = 512):
        super().__init__()
        self.n_heads, self.head_dim, self.window = n_heads, head_dim, window
        self.qkv = base.TernaryA4Linear(d_model, 3 * d_model, a_bits=4)
        self.subln = base.RMSNorm(d_model)
        self.o_proj = base.TernaryA4Linear(d_model, d_model, a_bits=4)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        q = base.apply_rope(q, cos[:L], sin[:L])
        k = base.ste_quant_vec(base.apply_rope(k, cos[:L], sin[:L]), bits=4)
        v = base.ste_quant_vec(v, bits=4)

        W = self.window
        if L <= W:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            # Block-banded O(L * W) SDPA so L=16384 uses <2MB mask VRAM!
            outs = []
            for qs in range(0, L, W):
                qe = min(L, qs + W)
                ks = max(0, qs - W)
                q_sub = q[:, :, qs:qe, :]
                k_sub = k[:, :, ks:qe, :]
                v_sub = v[:, :, ks:qe, :]
                q_pos = torch.arange(qs, qe, device=x.device)[:, None]
                k_pos = torch.arange(ks, qe, device=x.device)[None, :]
                dist = q_pos - k_pos
                mask = (dist >= 0) & (dist < W)
                outs.append(F.scaled_dot_product_attention(q_sub, k_sub, v_sub, attn_mask=mask))
            y = torch.cat(outs, dim=2)

        y = y.transpose(1, 2).contiguous().view(B, L, D)
        return self.o_proj(self.subln(y))


# ---------------------------------------------------------------------------
# O(1) Local Backbone #2: Mamba-2 SSD (Dao & Gu 2024, Nemotron-H / Jamba style)
# ---------------------------------------------------------------------------
def mamba2_ssd_chunkwise(X: torch.Tensor, dt: torch.Tensor, A: torch.Tensor,
                         B_mat: torch.Tensor, C_mat: torch.Tensor, chunk_size: int = 128) -> torch.Tensor:
    """Exact parallel chunkwise Mamba-2 State Space Duality (SSD) recurrence.
      X: [B, H, L, hd], dt: [B, H, L], A: [H] (negative), B_mat/C_mat: [B, H, L, N_state]
    """
    B, H, L, hd = X.shape
    N_st = B_mat.shape[-1]
    pad = (chunk_size - (L % chunk_size)) % chunk_size
    if pad:
        X = F.pad(X, (0, 0, 0, pad))
        dt = F.pad(dt, (0, pad))
        B_mat = F.pad(B_mat, (0, 0, 0, pad))
        C_mat = F.pad(C_mat, (0, 0, 0, pad))
    Lp = X.shape[2]
    n_chk = Lp // chunk_size
    C = chunk_size

    # Discretize: dA = dt * A <= 0, dX = dt * X
    dA = (dt.float() * A.float().view(1, H, 1)).clamp(min=-20.0, max=0.0).view(B, H, n_chk, C)
    dX = (X.float() * dt.float().unsqueeze(-1)).view(B, H, n_chk, C, hd)
    Bf = B_mat.float().view(B, H, n_chk, C, N_st)
    Cf = C_mat.float().view(B, H, n_chk, C, N_st)

    cum_a = dA.cumsum(dim=-1)  # [B, H, n_chk, C]
    tril_inc = torch.tril(torch.ones(C, C, device=X.device, dtype=torch.bool), diagonal=0)
    diff_a = (cum_a.unsqueeze(-1) - cum_a.unsqueeze(-2)).clamp(min=-30.0, max=0.0)
    L_mat = torch.where(tril_inc, torch.exp(diff_a), torch.zeros_like(diff_a))

    # 1. Intra-chunk quadratic SSD: (L * (C B^T)) dX
    cb = torch.matmul(Cf, Bf.transpose(-1, -2)) * L_mat  # [B, H, n_chk, C, C]
    y_intra = torch.matmul(cb, dX)                       # [B, H, n_chk, C, hd]

    # 2. Inter-chunk recurrent state H: [B, H, hd, N_st]
    decay_to_end = torch.exp((cum_a[..., -1:] - cum_a).clamp(min=-30.0, max=0.0))
    decay_from_start = torch.exp(cum_a.clamp(min=-30.0, max=0.0))
    decay_chunk = torch.exp(cum_a[..., -1].clamp(min=-30.0, max=0.0))

    dX_end = dX * decay_to_end.unsqueeze(-1)             # [B, H, n_chk, C, hd]
    C_start = Cf * decay_from_start.unsqueeze(-1)        # [B, H, n_chk, C, N_st]

    state = torch.zeros(B, H, hd, N_st, device=X.device, dtype=torch.float32)
    outs = []
    for i in range(n_chk):
        y_inter = torch.matmul(C_start[:, :, i], state.transpose(-1, -2))  # [B, H, C, hd]
        outs.append(y_intra[:, :, i] + y_inter)
        state = state * decay_chunk[:, :, i].unsqueeze(-1).unsqueeze(-1) + \
                torch.matmul(dX_end[:, :, i].transpose(-1, -2), Bf[:, :, i])

    return torch.cat(outs, dim=2)[:, :, :L, :]


class Mamba2SSDA4(nn.Module):
    """F3-unified Mamba-2 SSD layer (W1.58 x A4 projections, d_state=64, 8 heads x 64 dim)."""
    def __init__(self, d_model: int, n_heads: int = 8, head_dim: int = 64, d_state: int = 64, conv_k: int = 4):
        super().__init__()
        self.n_heads, self.head_dim, self.d_state = n_heads, head_dim, d_state
        # Project x -> [z, x_ssm, B, C] (each D=512 when d_state==head_dim==64!)
        self.in_proj = base.TernaryA4Linear(d_model, 4 * d_model, a_bits=4)
        self.dw_conv = nn.Conv1d(3 * d_model, 3 * d_model, conv_k, padding=conv_k - 1, groups=3 * d_model)
        self.dt_proj = base.TernaryA4Linear(d_model, n_heads, a_bits=4, bias=True)
        # Multi-scale decay log(-A) spanning fast local -> long range
        self.A_log = nn.Parameter(torch.linspace(math.log(0.05), math.log(4.0), n_heads))
        self.D_skip = nn.Parameter(torch.ones(n_heads, head_dim))
        self.head_norm = base.RMSNorm(head_dim)
        self.subln = base.RMSNorm(d_model)
        self.o_proj = base.TernaryA4Linear(d_model, d_model, a_bits=4)
        with torch.no_grad():
            self.dt_proj.bias.copy_(torch.linspace(-3.5, -1.0, n_heads))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        z, xbc = self.in_proj(x).split([D, 3 * D], dim=-1)
        xbc = F.silu(self.dw_conv(xbc.transpose(1, 2))[..., :L]).transpose(1, 2)
        x_s, b_s, c_s = xbc.chunk(3, dim=-1)

        X = x_s.view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        Bm = F.normalize(b_s.float().view(B, L, self.n_heads, self.d_state).transpose(1, 2), dim=-1)
        Cm = F.normalize(c_s.float().view(B, L, self.n_heads, self.d_state).transpose(1, 2), dim=-1)
        dt = F.softplus(self.dt_proj(x).permute(0, 2, 1).float()).clamp(max=2.0)  # [B, H, L]
        A = -torch.exp(self.A_log.float().clamp(-4.0, 3.0))

        y = mamba2_ssd_chunkwise(X, dt, A, Bm, Cm, chunk_size=128)
        y = y + X.float() * self.D_skip.float().view(1, self.n_heads, 1, self.head_dim)
        y = self.head_norm(y.to(x.dtype)).transpose(1, 2).contiguous().view(B, L, D)
        y = y * F.silu(z)
        return self.o_proj(self.subln(y))


class ZeroMultMamba2SSDA4(nn.Module):
    """100% F3 Silicon-Native Zero-Multiplier Mamba-2 SSD:
      - Zero SiLU (uses ReLU + shift-only po2 o_gate, identical to ZeroMultGDN!)
      - Zero exp(dA) (uses exact hardware shift-only decay g in {1 - 2^-e, 1.0}, e in {1..14}!)
      - Zero multipliers inside recurrence (sparse fixed-M=32 ternary B & C, INT4 X, INT8 state H!)
    Directly tests whether Mamba-2's massive win over GDN survives 100% multiplier-free F3 silicon!
    """
    def __init__(self, d_model: int, n_heads: int = 8, head_dim: int = 64, d_state: int = 64,
                 m_active: int = 32, conv_k: int = 4):
        super().__init__()
        self.n_heads, self.head_dim, self.d_state, self.m_active = n_heads, head_dim, d_state, m_active
        self.in_proj = base.TernaryA4Linear(d_model, 3 * d_model, a_bits=4)
        self.dw_conv = nn.Conv1d(3 * d_model, 3 * d_model, conv_k, padding=conv_k - 1, groups=3 * d_model)
        self.g_proj = base.TernaryA4Linear(d_model, n_heads, a_bits=4, bias=True)
        self.dt_proj = base.TernaryA4Linear(d_model, n_heads, a_bits=4, bias=True)
        self.o_gate = base.TernaryA4Linear(d_model, d_model, a_bits=4, bias=True)
        self.D_skip = nn.Parameter(torch.ones(n_heads, head_dim))
        self.head_norm = base.RMSNorm(head_dim)
        self.subln = base.RMSNorm(d_model)
        self.o_proj = base.TernaryA4Linear(d_model, d_model, a_bits=4)
        with torch.no_grad():
            exps = torch.linspace(3.0, 13.5, n_heads)
            self.g_proj.bias.copy_(exps * math.log(2.0))
            self.dt_proj.bias.fill_(-0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        xbc = F.relu(self.dw_conv(self.in_proj(x).transpose(1, 2))[..., :L]).transpose(1, 2)
        x_s, b_s, c_s = xbc.chunk(3, dim=-1)

        X = base.ste_quant_vec(x_s.view(B, L, self.n_heads, self.head_dim).transpose(1, 2), bits=4)
        Bm = base.ste_sparse_ternary_fixed_m(b_s.view(B, L, self.n_heads, self.d_state).transpose(1, 2), m_active=self.m_active)
        Cm = base.ste_sparse_ternary_fixed_m(c_s.view(B, L, self.n_heads, self.d_state).transpose(1, 2), m_active=self.m_active)
        # Shift-only po2 decay g in {1 - 2^-e, 1.0} and shift-only po2 input scale beta in {2^-3..2^0}!
        _, log_g = base.ste_po2_decay_long(self.g_proj(x).permute(0, 2, 1))
        beta = base.ste_po2_beta_householder(self.dt_proj(x).permute(0, 2, 1))  # shift-only input weight

        # Exact chunkwise SSD with shift-only log_g, shift-only beta, and INT8 state H!
        chunk_size = 128
        pad = (chunk_size - (L % chunk_size)) % chunk_size
        if pad:
            X = F.pad(X, (0, 0, 0, pad))
            Bm = F.pad(Bm, (0, 0, 0, pad))
            Cm = F.pad(Cm, (0, 0, 0, pad))
            log_g = F.pad(log_g, (0, pad))
            beta = F.pad(beta, (0, pad))
        n_chk = X.shape[2] // chunk_size
        C = chunk_size
        H, hd, N_st = self.n_heads, self.head_dim, self.d_state

        lg = log_g.float().view(B, H, n_chk, C)
        dX = (X.float() * beta.float().unsqueeze(-1)).view(B, H, n_chk, C, hd)
        Bf = Bm.float().view(B, H, n_chk, C, N_st)
        Cf = Cm.float().view(B, H, n_chk, C, N_st)

        cum_a = lg.cumsum(dim=-1)
        tril_inc = torch.tril(torch.ones(C, C, device=x.device, dtype=torch.bool), diagonal=0)
        diff_a = (cum_a.unsqueeze(-1) - cum_a.unsqueeze(-2)).clamp(min=-30.0, max=0.0)
        L_mat = torch.where(tril_inc, torch.exp(diff_a), torch.zeros_like(diff_a))

        y_intra = torch.matmul(torch.matmul(Cf, Bf.transpose(-1, -2)) * L_mat, dX)
        dX_end = dX * torch.exp((cum_a[..., -1:] - cum_a).clamp(min=-30.0, max=0.0)).unsqueeze(-1)
        C_start = Cf * torch.exp(cum_a.clamp(min=-30.0, max=0.0)).unsqueeze(-1)
        decay_chunk = torch.exp(cum_a[..., -1].clamp(min=-30.0, max=0.0))

        state = torch.zeros(B, H, hd, N_st, device=x.device, dtype=torch.float32)
        outs = []
        for i in range(n_chk):
            outs.append(y_intra[:, :, i] + torch.matmul(C_start[:, :, i], state.transpose(-1, -2)))
            state = state * decay_chunk[:, :, i].unsqueeze(-1).unsqueeze(-1) + \
                    torch.matmul(dX_end[:, :, i].transpose(-1, -2), Bf[:, :, i])
            sc = state.abs().amax(dim=(-1, -2), keepdim=True).clamp_min(1e-5) / 127.0
            state = state + (torch.clamp(torch.round(state / sc), -127.0, 127.0) * sc - state).detach()

        y = torch.cat(outs, dim=2)[:, :, :L, :] + X[:, :, :L, :].float() * self.D_skip.float().view(1, H, 1, hd)
        y = self.head_norm(y.to(x.dtype)).transpose(1, 2).contiguous().view(B, L, D)
        y = y * base.ste_po2_ogate(self.o_gate(x)).to(x.dtype)
        return self.o_proj(self.subln(y))


# ---------------------------------------------------------------------------
# O(1) Local Backbone #3: Bubble-Time Titans / TTT-MLP (Nonlinear ReLU^2 Memory!)
# ---------------------------------------------------------------------------
class TitansTTTMLPA4(nn.Module):
    """Bubble-Time Nonlinear O(1) Memory (Google Titans / TTT-MLP, chunked C=128).
    Memory state per head = 2-layer ReLU^2 MLP: M(k) = W2 @ ReLU^2(W1 @ k) (hd -> hd -> hd),
    with online surprise-weighted momentum SGD updated strictly per chunk (on wafer:
    2-cycle tiny FFN forward = 0 decode stall; SGD + momentum update runs in idle bubble cycles!).
    """
    def __init__(self, d_model: int, n_heads: int = 8, head_dim: int = 64, conv_k: int = 4, chunk_size: int = 128):
        super().__init__()
        self.n_heads, self.head_dim, self.chunk_size = n_heads, head_dim, chunk_size
        self.qkv_proj = base.TernaryA4Linear(d_model, 3 * d_model, a_bits=4)
        self.dw_conv = nn.Conv1d(3 * d_model, 3 * d_model, conv_k, padding=conv_k - 1, groups=3 * d_model)
        # Per-head adaptive decay (alpha), learning rate (theta), and momentum (eta)
        self.gate_proj = base.TernaryA4Linear(d_model, 3 * n_heads, a_bits=4, bias=True)
        # Learned meta-initial memory weights W1_0, W2_0 per head!
        self.W1_init = nn.Parameter(torch.randn(n_heads, head_dim, head_dim) * (0.5 / math.sqrt(head_dim)))
        self.W2_init = nn.Parameter(torch.randn(n_heads, head_dim, head_dim) * (0.5 / math.sqrt(head_dim)))
        self.o_gate = base.TernaryA4Linear(d_model, d_model, a_bits=4, bias=True)
        self.head_norm = base.RMSNorm(head_dim)
        self.subln = base.RMSNorm(d_model)
        self.o_proj = base.TernaryA4Linear(d_model, d_model, a_bits=4)
        with torch.no_grad():
            # Multi-scale chunk decay: alpha in [0.7, 0.99], theta ~ 0.15, eta ~ 0.6
            self.gate_proj.bias[:n_heads].copy_(torch.linspace(1.0, 4.5, n_heads))
            self.gate_proj.bias[n_heads : 2 * n_heads].fill_(-1.5)
            self.gate_proj.bias[2 * n_heads :].fill_(0.4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        qkv = F.relu(self.dw_conv(self.qkv_proj(x).transpose(1, 2))[..., :L]).transpose(1, 2)
        q, k, v = qkv.chunk(3, dim=-1)
        q = F.normalize(q.float().view(B, L, self.n_heads, self.head_dim).transpose(1, 2), dim=-1)
        k = F.normalize(k.float().view(B, L, self.n_heads, self.head_dim).transpose(1, 2), dim=-1)
        v = base.ste_quant_vec(v.view(B, L, self.n_heads, self.head_dim).transpose(1, 2), bits=4).float()

        gates = self.gate_proj(x).permute(0, 2, 1).float()  # [B, 3H, L]
        alpha_tok = torch.sigmoid(gates[:, : self.n_heads, :])            # retain gate in (0, 1)
        theta_tok = 0.5 * torch.sigmoid(gates[:, self.n_heads : 2 * self.n_heads, :])  # lr in (0, 0.5)
        eta_tok = 0.9 * torch.sigmoid(gates[:, 2 * self.n_heads :, :])    # momentum in (0, 0.9)

        C = self.chunk_size
        pad = (C - (L % C)) % C
        if pad:
            q = F.pad(q, (0, 0, 0, pad))
            k = F.pad(k, (0, 0, 0, pad))
            v = F.pad(v, (0, 0, 0, pad))
            alpha_tok = F.pad(alpha_tok, (0, pad), value=1.0)
            theta_tok = F.pad(theta_tok, (0, pad), value=0.0)
            eta_tok = F.pad(eta_tok, (0, pad), value=0.0)
        n_chk = q.shape[2] // C
        H, hd = self.n_heads, self.head_dim

        q_c = q.view(B, H, n_chk, C, hd)
        k_c = k.view(B, H, n_chk, C, hd)
        v_c = v.view(B, H, n_chk, C, hd)
        # Per-chunk mean decay / lr / momentum
        a_c = alpha_tok.view(B, H, n_chk, C).mean(dim=-1, keepdim=True).unsqueeze(-1)  # [B, H, n_chk, 1, 1]
        th_c = theta_tok.view(B, H, n_chk, C).mean(dim=-1, keepdim=True).unsqueeze(-1)
        et_c = eta_tok.view(B, H, n_chk, C).mean(dim=-1, keepdim=True).unsqueeze(-1)

        # Initialize fast MLP memory weights + Titans surprise momentum buffers
        W1 = self.W1_init.float().unsqueeze(0).expand(B, H, hd, hd).clone()
        W2 = self.W2_init.float().unsqueeze(0).expand(B, H, hd, hd).clone()
        M1 = torch.zeros_like(W1)
        M2 = torch.zeros_like(W2)

        # Causal local intra-chunk attention (tiny C=128) + nonlinear Titans long-term MLP read!
        scale = 1.0 / math.sqrt(hd)
        tril = torch.tril(torch.ones(C, C, device=x.device, dtype=torch.bool))
        outs = []
        for i in range(n_chk):
            qn, kn, vn = q_c[:, :, i], k_c[:, :, i], v_c[:, :, i]  # [B, H, C, hd]

            # 1. Read from nonlinear 2-layer ReLU^2 MLP memory: M(q) = q + W2 @ ReLU^2(W1 @ q)
            hq_pre = torch.matmul(qn, W1.transpose(-1, -2))
            hq = F.relu(hq_pre).pow(2)
            y_mem = torch.matmul(hq, W2.transpose(-1, -2))

            # Intra-chunk causal linear/softmax residual so tokens within the current chunk also communicate
            loc_s = (torch.matmul(qn, kn.transpose(-1, -2)) * scale).masked_fill(~tril[None, None], float("-inf"))
            y_loc = torch.matmul(F.softmax(loc_s, dim=-1), vn)
            outs.append(y_mem + y_loc)

            # 2. Bubble-Time Online Titans Momentum SGD Update on L = 0.5 * ||M(k) - v||^2 (manual analytic grad!)
            hk_pre = torch.matmul(kn, W1.transpose(-1, -2))             # [B, H, C, hd]
            hk_relu = F.relu(hk_pre)
            hk = hk_relu.pow(2)                                         # ReLU^2 activation
            pred = torch.matmul(hk, W2.transpose(-1, -2))               # [B, H, C, hd]
            err = (pred - vn) / float(C)                                # [B, H, C, hd]
            # Exact analytic gradients dL/dW2 and dL/dW1:
            gW2 = torch.matmul(err.transpose(-1, -2), hk)               # [B, H, hd, hd]
            d_hk = torch.matmul(err, W2) * (2.0 * hk_relu)              # d(ReLU^2)/dz = 2 * ReLU(z)
            gW1 = torch.matmul(d_hk.transpose(-1, -2), kn)              # [B, H, hd, hd]
            # Smooth norm bound so online MLP weights stay 100% stable out to L=16384+
            gW2 = gW2 / (gW2.norm(dim=(-1, -2), keepdim=True).clamp_min(1.0))
            gW1 = gW1 / (gW1.norm(dim=(-1, -2), keepdim=True).clamp_min(1.0))

            ai, thi, eti = a_c[:, :, i], th_c[:, :, i], et_c[:, :, i]
            M1 = eti * M1 - thi * gW1
            M2 = eti * M2 - thi * gW2
            W1 = (ai * W1 + M1).clamp(-4.0, 4.0)
            W2 = (ai * W2 + M2).clamp(-4.0, 4.0)

        y = torch.cat(outs, dim=2)[:, :, :L, :]
        y = self.head_norm(y.to(x.dtype)).transpose(1, 2).contiguous().view(B, L, D)
        y = y * base.ste_po2_ogate(self.o_gate(x)).to(x.dtype)
        return self.o_proj(self.subln(y))


# ---------------------------------------------------------------------------
# Full-Width & MLA Retrieval Modules with Decoupled BubblePrefetch(Top-64) + Chunk64
# ---------------------------------------------------------------------------
def run_sparse_eval_modes(qf: torch.Tensor, kf: torch.Tensor, vf: torch.Tensor,
                          qpf: torch.Tensor, temp: torch.Tensor, eval_mode: str,
                          local_w: int = 32, top_k_pref: int = 64, top_k_pb: int = 32,
                          page_size: int = 32, top_pages: int = 16) -> torch.Tensor:
    """Shared exact hardware-mode evaluator for BOTH Full-Width KV and DeepSeek MLA!
      qf, kf, qpf: [B, H, L, hd_qk], vf: [B, H, L, hd_v], temp: [1, H, L, 1]
    """
    B, H, L, hd_qk = qf.shape
    hd_v = vf.shape[-1]
    scale = 1.0 / math.sqrt(hd_qk)
    out = torch.empty((B, H, L, hd_v), device=qf.device, dtype=torch.float32)

    if eval_mode == "bubble_prefetch":
        # HARD 1-TOKEN-AHEAD BUBBLE PREFETCH (ZERO DECODE STALL!):
        # Token t attends ONLY to W=32 local + Top-64 far tokens chosen strictly by q_prefetch(h_{t-1})!
        q_blk = 128
        for qs in range(0, L, q_blk):
            qe = min(L, qs + q_blk)
            q_len = qe - qs
            q_sub = qf[:, :, qs:qe, :]
            t_sub = temp[:, :, qs:qe, :]
            prev_pos = torch.arange(qs, qe, device=qf.device).sub(1).clamp(min=0)
            qp_sub = qpf[:, :, prev_pos, :]

            loc_start = max(0, qs - local_w)
            k_loc = kf[:, :, loc_start:qe, :]
            v_loc = vf[:, :, loc_start:qe, :]
            sim_loc = torch.matmul(q_sub, k_loc.transpose(-1, -2)) * scale * t_sub
            q_pos = torch.arange(qs, qe, device=qf.device)
            l_pos = torch.arange(loc_start, qe, device=qf.device)
            dist = q_pos[:, None] - l_pos[None, :]
            sim_loc = sim_loc.masked_fill(~((dist >= 0) & (dist < local_w))[None, None], float("-inf"))

            if loc_start > 0:
                k_far_all = kf[:, :, :loc_start, :]
                pref_scores = torch.matmul(qp_sub, k_far_all.transpose(-1, -2)) * scale * t_sub
                k_eff = min(top_k_pref, loc_start)
                _, pref_idx = torch.topk(pref_scores, k=k_eff, dim=-1, sorted=False)
                k_l0 = torch.gather(
                    k_far_all, 2,
                    pref_idx.reshape(B, H, q_len * k_eff).unsqueeze(-1).expand(-1, -1, -1, hd_qk),
                ).view(B, H, q_len, k_eff, hd_qk)
                v_l0 = torch.gather(
                    vf[:, :, :loc_start, :], 2,
                    pref_idx.reshape(B, H, q_len * k_eff).unsqueeze(-1).expand(-1, -1, -1, hd_v),
                ).view(B, H, q_len, k_eff, hd_v)
                sim_l0 = torch.einsum("bhqd,bhqkd->bhqk", q_sub, k_l0) * scale * t_sub
                att = F.softmax(torch.cat([sim_l0, sim_loc], dim=-1), dim=-1)
                out[:, :, qs:qe, :] = torch.einsum("bhqk,bhqkd->bhqd", att[..., :k_eff], v_l0) + \
                                      torch.matmul(att[..., k_eff:], v_loc)
            else:
                out[:, :, qs:qe, :] = torch.matmul(F.softmax(sim_loc, dim=-1), v_loc)
        return out

    # chrono_pagebound OR chunk64_prefill
    P = page_size
    q_blk = 64
    n_full_pages = L // P
    if n_full_pages > 0:
        Lp = n_full_pages * P
        k_pages = kf[:, :, :Lp, :].view(B, H, n_full_pages, P, hd_qk)
        k_min_all = k_pages.amin(dim=3)
        k_max_all = k_pages.amax(dim=3)

    for qs in range(0, L, q_blk):
        qe = min(L, qs + q_blk)
        q_len = qe - qs
        q_sub = qf[:, :, qs:qe, :]
        t_sub = temp[:, :, qs:qe, :]

        loc_start = max(0, qs - local_w)
        n_past_pages = loc_start // P
        loc_aligned = n_past_pages * P

        k_loc = kf[:, :, loc_aligned:qe, :]
        v_loc = vf[:, :, loc_aligned:qe, :]
        sim_loc = torch.matmul(q_sub, k_loc.transpose(-1, -2)) * scale * t_sub
        q_pos = torch.arange(qs, qe, device=qf.device)
        l_pos = torch.arange(loc_aligned, qe, device=qf.device)
        sim_loc = sim_loc.masked_fill(~((q_pos[:, None] - l_pos[None, :]) >= 0)[None, None], float("-inf"))

        if n_past_pages > 0:
            L_past = n_past_pages * P
            k_min, k_max = k_min_all[:, :, :n_past_pages, :], k_max_all[:, :, :n_past_pages, :]
            k_p = min(top_pages, n_past_pages)
            offs = torch.arange(P, device=qf.device).view(1, 1, 1, 1, P)
            if eval_mode == "chunk64_prefill":
                qp_c = F.relu(q_sub).amax(dim=2, keepdim=True)
                qn_c = F.relu(-q_sub).amax(dim=2, keepdim=True)
                page_ub = torch.matmul(qp_c, k_max.transpose(-1, -2)) - torch.matmul(qn_c, k_min.transpose(-1, -2))
                _, top_p = torch.topk(page_ub, k=k_p, dim=-1, sorted=False)
                tok_idx = (top_p.unsqueeze(-1) * P + offs).view(B, H, 1, k_p * P).expand(B, H, q_len, k_p * P)
            else:
                qp, qn = F.relu(q_sub), F.relu(-q_sub)
                page_ub = torch.matmul(qp, k_max.transpose(-1, -2)) - torch.matmul(qn, k_min.transpose(-1, -2))
                _, top_p = torch.topk(page_ub, k=k_p, dim=-1, sorted=False)
                tok_idx = (top_p.unsqueeze(-1) * P + offs).view(B, H, q_len, k_p * P)

            n_cand = k_p * P
            k_cand = torch.gather(
                kf[:, :, :L_past, :], 2,
                tok_idx.reshape(B, H, q_len * n_cand).unsqueeze(-1).expand(-1, -1, -1, hd_qk),
            ).view(B, H, q_len, n_cand, hd_qk)
            sim_far = torch.einsum("bhqd,bhqkd->bhqk", q_sub, k_cand) * scale * t_sub
            k_eff = min(top_k_pb, n_cand)
            top_s, top_ti = torch.topk(sim_far, k=k_eff, dim=-1, sorted=False)
            real_tok = torch.gather(tok_idx, -1, top_ti)
            v_far = torch.gather(
                vf[:, :, :L_past, :], 2,
                real_tok.reshape(B, H, q_len * k_eff).unsqueeze(-1).expand(-1, -1, -1, hd_v),
            ).view(B, H, q_len, k_eff, hd_v)
            att = F.softmax(torch.cat([top_s, sim_loc], dim=-1), dim=-1)
            out[:, :, qs:qe, :] = torch.einsum("bhqk,bhqkd->bhqd", att[..., :k_eff], v_far) + \
                                  torch.matmul(att[..., k_eff:], v_loc)
        else:
            out[:, :, qs:qe, :] = torch.matmul(F.softmax(sim_loc, dim=-1), v_loc)
    return out


def compute_decoupled_prefetch_loss(q_exact: torch.Tensor, q_pref: torch.Tensor, k: torch.Tensor,
                                    temp: torch.Tensor, focus_pos: torch.Tensor | None = None) -> torch.Tensor:
    """Strictly zero-leak 1-token-ahead distillation: ONLY q_pref receives gradient!"""
    B, H, L, hd = q_exact.shape
    if L <= 64:
        return q_pref.new_zeros(())
    n_samp = min(128, L - 33)
    pos = torch.randint(33, L, (n_samp,), device=q_exact.device)
    if focus_pos is not None and focus_pos.numel() > 0:
        fp = focus_pos[(focus_pos >= 33) & (focus_pos < L)]
        if fp.numel() > 0:
            if fp.numel() > 128:
                fp = fp[torch.randperm(fp.numel(), device=q_exact.device)[:128]]
            pos = torch.cat([fp, pos[: max(32, 128 - fp.numel())]], dim=0)
    scale = 1.0 / math.sqrt(hd)
    qe_s = q_exact[:, :, pos, :].detach().float()
    qp_s = q_pref[:, :, pos - 1, :].float()
    t_s = temp[:, :, pos, :].detach().float()
    kf = k.detach().float()
    k_idx = torch.arange(L, device=q_exact.device)[None, :]
    far_mask = k_idx <= (pos[:, None] - 33)
    tgt_logits = (torch.matmul(qe_s, kf.transpose(-1, -2)) * scale * t_s).masked_fill(~far_mask[None, None], float("-inf"))
    pred_logits = (torch.matmul(qp_s, kf.transpose(-1, -2)) * scale * t_s).masked_fill(~far_mask[None, None], float("-inf"))
    tgt_p = F.softmax(tgt_logits, dim=-1).detach()
    log_pred_p = F.log_softmax(pred_logits, dim=-1)
    return -(tgt_p * log_pred_p.clamp(min=-30.0)).sum(dim=-1).mean()


class GlobalFullKVPartRoPEBubbleA4(nn.Module):
    """Full-Width INT4 KV (8H x 64d) Global Retrieval Layer with configurable Partial-RoPE
    (0 = pure NoPE+SSMax; 16 = 25% Partial-RoPE + 75% NoPE+SSMax!) + strictly decoupled
    q_prefetch(h_{t-1}) for zero-stall BubblePrefetch (Top-64) & Chunked-64 Prefill!
    Supports own_kv=True (normal/YOCO writer) OR own_kv=False (YOCO shared reader).
    """
    def __init__(self, d_model: int, n_heads: int = 8, head_dim: int = 64, rope_dim: int = 16, own_kv: bool = True):
        super().__init__()
        self.n_heads, self.head_dim, self.rope_dim, self.own_kv = n_heads, head_dim, rope_dim, own_kv
        self.q_proj = base.TernaryA4Linear(d_model, d_model, a_bits=4)
        self.q_prefetch_proj = base.TernaryA4Linear(d_model, d_model, a_bits=4)
        if own_kv:
            self.k_proj = base.TernaryA4Linear(d_model, d_model, a_bits=4)
            self.v_proj = base.TernaryA4Linear(d_model, d_model, a_bits=4)
        self.ssmax_alpha = nn.Parameter(torch.full((n_heads,), -1.0))
        self.subln = base.RMSNorm(d_model)
        self.o_proj = base.TernaryA4Linear(d_model, d_model, a_bits=4)
        self.last_aux_loss = None

    def make_kv(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> dict:
        B, L, _ = x.shape
        k = self.k_proj(x).view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        v = base.ste_quant_vec(self.v_proj(x).view(B, L, self.n_heads, self.head_dim).transpose(1, 2), bits=4)
        if self.rope_dim > 0:
            k = apply_partial_rope(k, cos[:L], sin[:L], self.rope_dim)
        k = base.ste_quant_vec(k, bits=4)
        return {"k": k, "v": v}

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
                eval_mode: str = "dense", focus_pos=None, shared_kv: dict | None = None) -> torch.Tensor:
        B, L, D = x.shape
        q = self.q_proj(x).view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        q_pref = self.q_prefetch_proj(x.detach()).view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        kv = shared_kv if shared_kv is not None else self.make_kv(x, cos, sin)
        k, v = kv["k"], kv["v"]

        if self.rope_dim > 0:
            q = apply_partial_rope(q, cos[:L], sin[:L], self.rope_dim)
            pos_next = torch.arange(L, device=x.device).add(1).clamp(max=cos.shape[0] - 1)
            q_pref = apply_partial_rope(q_pref, cos[pos_next], sin[pos_next], self.rope_dim)
        temp = v2.ssmax_scale(L, self.ssmax_alpha, x.device)

        if self.training:
            self.last_aux_loss = compute_decoupled_prefetch_loss(q, q_pref, k, temp, focus_pos=focus_pos)
        else:
            self.last_aux_loss = None

        if self.training or eval_mode == "dense":
            q_sc = (q.float() * temp).to(x.dtype)
            y = F.scaled_dot_product_attention(q_sc, k, v, is_causal=True)
        else:
            y = run_sparse_eval_modes(q.float(), k.float(), v.float(), q_pref.float(), temp, eval_mode).to(x.dtype)

        y = y.transpose(1, 2).contiguous().view(B, L, D)
        return self.o_proj(self.subln(y))


class DeepSeekMLADSAA4(nn.Module):
    """Productized DeepSeek-V3/V3.2 MLA + DSA Lightning/Bubble Indexer!
    Compresses BOTH K_nope and V into ONE shared INT4 latent c_KV (d_c=256) per layer,
    plus a single decoupled 16-dim RoPE key head k_R shared across all 8 heads (MQA RoPE)!
    Total KV stored = 256 + 16 = 272 INT4 vals/tok (~4x smaller than BF16 full KV!).
    """
    def __init__(self, d_model: int, n_heads: int = 8, d_nope: int = 48, d_rope: int = 16,
                 head_dim_v: int = 64, d_c: int = 256):
        super().__init__()
        self.n_heads, self.d_nope, self.d_rope, self.head_dim_v = n_heads, d_nope, d_rope, head_dim_v
        self.hd_qk = d_nope + d_rope  # 64
        self.q_proj = base.TernaryA4Linear(d_model, n_heads * self.hd_qk, a_bits=4)
        self.q_prefetch_proj = base.TernaryA4Linear(d_model, n_heads * self.hd_qk, a_bits=4)
        # Joint KV compression latent c_KV + shared MQA decoupled RoPE key k_R!
        self.kv_down = base.TernaryA4Linear(d_model, d_c, a_bits=4)
        self.k_rope_proj = base.TernaryA4Linear(d_model, d_rope, a_bits=4)
        self.k_up = base.TernaryA4Linear(d_c, n_heads * d_nope, a_bits=4)
        self.v_up = base.TernaryA4Linear(d_c, n_heads * head_dim_v, a_bits=4)
        self.ssmax_alpha = nn.Parameter(torch.full((n_heads,), -1.0))
        self.subln = base.RMSNorm(d_model)
        self.o_proj = base.TernaryA4Linear(n_heads * head_dim_v, d_model, a_bits=4)
        self.last_aux_loss = None

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
                eval_mode: str = "dense", focus_pos=None) -> torch.Tensor:
        B, L, D = x.shape
        q = self.q_proj(x).view(B, L, self.n_heads, self.hd_qk).transpose(1, 2)
        q_pref = self.q_prefetch_proj(x.detach()).view(B, L, self.n_heads, self.hd_qk).transpose(1, 2)

        # Stored compressed KV cache = (c_kv [INT4, 256d], k_r [INT4, 16d])!
        c_kv = base.ste_quant_vec(self.kv_down(x), bits=4)
        k_nope = self.k_up(c_kv).view(B, L, self.n_heads, self.d_nope).transpose(1, 2)
        v = self.v_up(c_kv).view(B, L, self.n_heads, self.head_dim_v).transpose(1, 2)

        k_r = self.k_rope_proj(x).view(B, L, 1, self.d_rope).transpose(1, 2)
        k_r = base.ste_quant_vec(base.apply_rope(k_r, cos[:L, : self.d_rope // 2], sin[:L, : self.d_rope // 2]), bits=4)
        k_r = k_r.expand(B, self.n_heads, L, self.d_rope)
        k = torch.cat([k_nope, k_r], dim=-1)

        # Apply decoupled RoPE to last d_rope dims of q and 1-step-ahead q_pref
        q_n, q_r = q[..., : self.d_nope], q[..., self.d_nope :]
        q_r = base.apply_rope(q_r, cos[:L, : self.d_rope // 2], sin[:L, : self.d_rope // 2])
        q = torch.cat([q_n, q_r], dim=-1)

        pos_next = torch.arange(L, device=x.device).add(1).clamp(max=cos.shape[0] - 1)
        qp_n, qp_r = q_pref[..., : self.d_nope], q_pref[..., self.d_nope :]
        qp_r = base.apply_rope(qp_r, cos[pos_next, : self.d_rope // 2], sin[pos_next, : self.d_rope // 2])
        q_pref = torch.cat([qp_n, qp_r], dim=-1)

        temp = v2.ssmax_scale(L, self.ssmax_alpha, x.device)
        if self.training:
            self.last_aux_loss = compute_decoupled_prefetch_loss(q, q_pref, k, temp, focus_pos=focus_pos)
        else:
            self.last_aux_loss = None

        if self.training or eval_mode == "dense":
            q_sc = (q.float() * temp).to(x.dtype)
            y = F.scaled_dot_product_attention(q_sc, k, v, is_causal=True)
        else:
            y = run_sparse_eval_modes(q.float(), k.float(), v.float(), q_pref.float(), temp, eval_mode).to(x.dtype)

        y = y.transpose(1, 2).contiguous().view(B, L, D)
        return self.o_proj(self.subln(y))


# ---------------------------------------------------------------------------
# Unified High-Recall F3 Language Model
# ---------------------------------------------------------------------------
class HighRecallBlock(nn.Module):
    def __init__(self, attn: nn.Module, kind: str, additive_tcam: nn.Module | None = None):
        super().__init__()
        self.norm1 = base.RMSNorm(D_MODEL)
        self.attn = attn
        self.kind = kind  # "retrieval", "swa", "gdn", "mamba2", "titans"
        self.additive_tcam = additive_tcam
        self.norm2 = base.RMSNorm(D_MODEL)
        self.ffn = base.ReLU2SubLNFFN(D_MODEL, D_FF_RELU2)

    def forward(self, x, cos_global, sin_global, cos_local, sin_local, input_ids=None,
                gdn_surprise=None, eval_mode: str = "dense", focus_pos=None, shared_kv=None):
        h = self.norm1(x)
        if self.kind == "retrieval":
            if shared_kv is not None and isinstance(self.attn, GlobalFullKVPartRoPEBubbleA4):
                y = self.attn(h, cos_global, sin_global, eval_mode=eval_mode, focus_pos=focus_pos, shared_kv=shared_kv)
            else:
                y = self.attn(h, cos_global, sin_global, eval_mode=eval_mode, focus_pos=focus_pos)
            if self.additive_tcam is not None:
                y = y + self.additive_tcam(h, input_ids=input_ids, gdn_surprise=gdn_surprise)
            x = x + y
        elif self.kind == "swa":
            x = x + self.attn(h, cos_local, sin_local)
        elif self.kind == "gdn":
            x = x + self.attn(h, input_ids=input_ids)
        else:  # mamba2, titans
            x = x + self.attn(h)
        x = x + self.ffn(self.norm2(x))
        return x


class HighRecallLM(nn.Module):
    def __init__(self, arm: str):
        super().__init__()
        self.arm = arm
        self.tok_emb = nn.Embedding(VOCAB_SIZE, D_MODEL)
        self.yoco_writer = None
        if arm == "Mamba2_YOCO_1Bank_FullWidth_PartRoPE25":
            self.yoco_writer = GlobalFullKVPartRoPEBubbleA4(D_MODEL, N_HEADS, HEAD_DIM, rope_dim=16, own_kv=True)
        blocks = []
        for li in range(N_LAYERS):
            if arm == "DeepSeek_MLA_All6L_cKV256_DSA":
                a = DeepSeekMLADSAA4(D_MODEL, N_HEADS, d_nope=48, d_rope=16, head_dim_v=64, d_c=256)
                blocks.append(HighRecallBlock(a, kind="retrieval"))
            elif li in (2, 5):
                if arm == "Llama4_iRoPE_SWA512_FullKV_SSMax":
                    a = GlobalFullKVPartRoPEBubbleA4(D_MODEL, N_HEADS, HEAD_DIM, rope_dim=0)
                    blocks.append(HighRecallBlock(a, kind="retrieval"))
                elif arm == "Qwen3Next_GDN_FullKV_PartRoPE25_AddTCAM":
                    a = GlobalFullKVPartRoPEBubbleA4(D_MODEL, N_HEADS, HEAD_DIM, rope_dim=16)
                    tcam = v2.AdditiveShiftKVGDNSurpriseTCAM(D_MODEL, N_HEADS, HEAD_DIM, n_slots=256, top_k=8, n_bos=2)
                    blocks.append(HighRecallBlock(a, kind="retrieval", additive_tcam=tcam))
                elif arm == "Mamba2_YOCO_1Bank_FullWidth_PartRoPE25":
                    a = self.yoco_writer if li == 2 else GlobalFullKVPartRoPEBubbleA4(D_MODEL, N_HEADS, HEAD_DIM, rope_dim=16, own_kv=False)
                    blocks.append(HighRecallBlock(a, kind="retrieval"))
                elif arm in ("Mamba2_Hybrid3to1_FullKV_PartRoPE25", "ZeroMultMamba2_Hybrid3to1_FullKV_PartRoPE25", "Titans_TTTMLP_Hybrid3to1_FullKV_PartRoPE25"):
                    a = GlobalFullKVPartRoPEBubbleA4(D_MODEL, N_HEADS, HEAD_DIM, rope_dim=16)
                    blocks.append(HighRecallBlock(a, kind="retrieval"))
                else:
                    raise ValueError(f"Unknown arm: {arm}")
            else:
                if arm == "Llama4_iRoPE_SWA512_FullKV_SSMax":
                    blocks.append(HighRecallBlock(SlidingWindowRoPEAttnA4(D_MODEL, N_HEADS, HEAD_DIM, window=512), kind="swa"))
                elif arm == "Qwen3Next_GDN_FullKV_PartRoPE25_AddTCAM":
                    blocks.append(HighRecallBlock(v2.ZeroMultGDNSurpriseA4(D_MODEL, N_HEADS, HEAD_DIM, m_active=32), kind="gdn"))
                elif arm in ("Mamba2_Hybrid3to1_FullKV_PartRoPE25", "Mamba2_YOCO_1Bank_FullWidth_PartRoPE25"):
                    blocks.append(HighRecallBlock(Mamba2SSDA4(D_MODEL, N_HEADS, HEAD_DIM, d_state=64), kind="mamba2"))
                elif arm == "ZeroMultMamba2_Hybrid3to1_FullKV_PartRoPE25":
                    blocks.append(HighRecallBlock(ZeroMultMamba2SSDA4(D_MODEL, N_HEADS, HEAD_DIM, d_state=64, m_active=32), kind="mamba2"))
                elif arm == "Titans_TTTMLP_Hybrid3to1_FullKV_PartRoPE25":
                    blocks.append(HighRecallBlock(TitansTTTMLPA4(D_MODEL, N_HEADS, HEAD_DIM, chunk_size=128), kind="titans"))
                else:
                    raise ValueError(f"Unknown arm: {arm}")

        self.blocks = nn.ModuleList(blocks)
        self.norm_f = base.RMSNorm(D_MODEL)
        self.lm_head = nn.Linear(D_MODEL, VOCAB_SIZE, bias=False)
        self.lm_head.weight = self.tok_emb.weight
        self.direct_copy = base.DirectLogitCopyBoost2Way4K(D_MODEL, n_slots=4096)
        self.eval_mode = "dense"

        # Precompute Global RoPE (base=500k) and Local SWA RoPE (base=10k) up to 16384+4
        cos_g, sin_g = base.precompute_rope(base.ROPE_MAX_LEN + 4, HEAD_DIM, device="cpu", base=base.ROPE_BASE)
        cos_l, sin_l = base.precompute_rope(base.ROPE_MAX_LEN + 4, HEAD_DIM, device="cpu", base=10000.0)
        self.register_buffer("cos_g", cos_g, persistent=False)
        self.register_buffer("sin_g", sin_g, persistent=False)
        self.register_buffer("cos_l", cos_l, persistent=False)
        self.register_buffer("sin_l", sin_l, persistent=False)
        nn.init.normal_(self.tok_emb.weight, std=0.02)

    def forward(self, input_ids: torch.Tensor, exact_int8_step: bool = False, focus_pos=None) -> torch.Tensor:
        x = self.tok_emb(input_ids)
        last_surp = None
        shared_kv = None
        for li, blk in enumerate(self.blocks):
            if self.yoco_writer is not None and li == 2:
                shared_kv = self.yoco_writer.make_kv(blk.norm1(x), self.cos_g, self.sin_g)
            x = blk(
                x, self.cos_g, self.sin_g, self.cos_l, self.sin_l,
                input_ids=input_ids, gdn_surprise=last_surp,
                eval_mode=self.eval_mode, focus_pos=focus_pos, shared_kv=shared_kv,
            )
            if blk.kind == "gdn" and hasattr(blk.attn, "last_surprise"):
                last_surp = blk.attn.last_surprise
        h = self.norm_f(x)
        logits = self.lm_head(h)
        logits = self.direct_copy(logits, h, input_ids)
        return logits

    def prefetch_aux_loss(self) -> torch.Tensor | None:
        losses = [blk.attn.last_aux_loss for blk in self.blocks if blk.kind == "retrieval" and blk.attn.last_aux_loss is not None]
        if not losses:
            return None
        return sum(losses) / len(losses)

    def split_main_and_prefetch_params(self):
        main_p, pref_p, seen = [], [], set()
        for name, p in self.named_parameters():
            if id(p) in seen:
                continue
            seen.add(id(p))
            if "q_prefetch_proj" in name:
                pref_p.append(p)
            else:
                main_p.append(p)
        return main_p, pref_p

    @torch.no_grad()
    def sparsity_stats(self) -> dict:
        w0 = [m.weight_zero_frac() for m in self.modules() if isinstance(m, base.TernaryA4Linear)]
        ffn0 = [blk.ffn.last_zero_frac for blk in self.blocks]
        return {
            "w_zero_pct": round(100.0 * sum(w0) / max(1, len(w0)), 1),
            "ffn_a4_zero_pct": round(100.0 * sum(ffn0) / max(1, len(ffn0)), 1),
        }


def run_phase2_sft(arm: str, model: HighRecallLM, tok, train_mm: np.memmap, fw_val: np.ndarray,
                   sft_steps: int = 350) -> dict:
    base.log(f"  [{arm}] Phase 2: Running {sft_steps}-step dense-supervised L=4096 Needle/MQAR SFT (isolated q_prefetch opt!)...")
    main_p, pref_p = model.split_main_and_prefetch_params()
    opt = torch.optim.AdamW(main_p, lr=LR * 0.4, betas=(0.9, 0.95), weight_decay=0.01)
    opt_pref = torch.optim.AdamW(pref_p, lr=LR * 0.8, betas=(0.9, 0.95), weight_decay=0.01) if pref_p else None
    scaler = torch.amp.GradScaler("cuda", enabled=USE_SCALER)
    hay_flat = train_mm.reshape(-1)
    rng = random.Random(SEED + 999)
    t0 = time.time()

    for step in range(1, sft_steps + 1):
        prog = step / float(sft_steps)
        lr_now = (LR * 0.4) * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = lr_now
        if opt_pref is not None:
            for pg in opt_pref.param_groups:
                pg["lr"] = lr_now * 2.0

        model.train()
        model.eval_mode = "dense"
        opt.zero_grad(set_to_none=True)
        if opt_pref is not None:
            opt_pref.zero_grad(set_to_none=True)
        tot_ans = 0.0
        for _ in range(GRAD_ACCUM):
            xs_np, ys_np = base.make_sft_kv_batch(tok, hay_flat, rng, MICRO_BATCH, SEQ_LEN)
            bx = torch.from_numpy(xs_np).to(DEVICE, non_blocking=True)
            by = torch.from_numpy(ys_np).to(DEVICE, non_blocking=True)
            ans_pos = torch.nonzero((by[:, :-1] != -100).any(dim=0), as_tuple=False).squeeze(-1)
            with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=(DEVICE.type == "cuda")):
                logits = model(bx[:, :-1], focus_pos=ans_pos)
                ans_loss = F.cross_entropy(logits.float().reshape(-1, VOCAB_SIZE), by[:, :-1].reshape(-1), ignore_index=-100)
                lm_loss = F.cross_entropy(logits.float().reshape(-1, VOCAB_SIZE), bx[:, 1:].reshape(-1))
                main_loss = (ans_loss + 0.05 * lm_loss) / GRAD_ACCUM
                aux_loss = model.prefetch_aux_loss()
            tot_ans += ans_loss.item() / GRAD_ACCUM
            if USE_SCALER:
                scaler.scale(main_loss).backward()
                if opt_pref is not None and aux_loss is not None and aux_loss.requires_grad:
                    scaler.scale(aux_loss / GRAD_ACCUM).backward()
            else:
                main_loss.backward()
                if opt_pref is not None and aux_loss is not None and aux_loss.requires_grad:
                    (aux_loss / GRAD_ACCUM).backward()
        if USE_SCALER:
            scaler.unscale_(opt)
            if opt_pref is not None:
                scaler.unscale_(opt_pref)
        torch.nn.utils.clip_grad_norm_(main_p, 1.0)
        if opt_pref is not None:
            torch.nn.utils.clip_grad_norm_(pref_p, 1.0)
        if USE_SCALER:
            scaler.step(opt)
            if opt_pref is not None:
                scaler.step(opt_pref)
            scaler.update()
        else:
            opt.step()
            if opt_pref is not None:
                opt_pref.step()

        if step % 70 == 0 or step == sft_steps:
            model.eval_mode = "dense"
            pk = base.eval_paraphrased_needles(model, tok, fw_val, lengths=(1024, 4096), n_trials=10)
            base.log(
                f"  [{arm} P2-SFT] step={step}/{sft_steps} | ans_loss={tot_ans:.3f} | "
                f"Dense Needle(1K/4K)={pk['single_needle']['1024']['exact_acc_pct']}%/"
                f"{pk['single_needle']['4096']['exact_acc_pct']}% | MQAR4={pk['multi_needle_4096']['4_needles']}% ({time.time()-t0:.0f}s)"
            )

    del opt
    if opt_pref is not None:
        del opt_pref

    all_needles = {}
    for md in ("dense", "bubble_prefetch", "chunk64_prefill", "chrono_pagebound"):
        model.eval_mode = md
        pk = base.eval_paraphrased_needles(model, tok, fw_val, lengths=(1024, 2048, 4096, 8192, 16384), n_trials=20)
        sn, mn = pk["single_needle"], pk["multi_needle_4096"]
        base.log(
            f"  [{arm} P2-NEEDLE ({md:16s})] 1K/2K/4K/8K/16K="
            f"{sn['1024']['exact_acc_pct']}/{sn['2048']['exact_acc_pct']}/{sn['4096']['exact_acc_pct']}/"
            f"{sn['8192']['exact_acc_pct']}/{sn['16384']['exact_acc_pct']}% | MQAR(4/8)={mn['4_needles']}/{mn['8_needles']}%"
        )
        all_needles[md] = pk
    model.eval_mode = "dense"
    return all_needles


def train_arm(arm: str, tok, train_mm: np.memmap, fw_val: np.ndarray, code_val: np.ndarray) -> dict:
    base.log(f"\n==================== ARM: {arm} ====================")
    base.set_seed(SEED)
    model = HighRecallLM(arm).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    base.log(f"  [{arm}] params={n_params/1e6:.2f}M | L={SEQ_LEN} | MB={MICRO_BATCH}xGA={GRAD_ACCUM} ({TOK_PER_STEP:,} tok/step)")

    main_p, pref_p = model.split_main_and_prefetch_params()
    opt = torch.optim.AdamW(main_p, lr=LR, betas=(0.9, 0.95), weight_decay=WEIGHT_DECAY)
    opt_pref = torch.optim.AdamW(pref_p, lr=LR * 1.5, betas=(0.9, 0.95), weight_decay=WEIGHT_DECAY) if pref_p else None
    scaler = torch.amp.GradScaler("cuda", enabled=USE_SCALER)

    total_steps = TOTAL_TOKENS // TOK_PER_STEP
    eval_every_steps = max(1, EVAL_EVERY_TOKENS // TOK_PER_STEP)
    warmup_steps = max(100, int(0.05 * total_steps))
    n_tr_blks = train_mm.shape[0]
    rng = np.random.default_rng(SEED)

    traj = []
    t_start = time.time()
    t_last = t_start
    toks_since = 0

    for step in range(1, total_steps + 1):
        if step <= warmup_steps:
            lr_now = LR * step / warmup_steps
        else:
            prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
            lr_now = LR * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = lr_now
        if opt_pref is not None:
            for pg in opt_pref.param_groups:
                pg["lr"] = lr_now * 1.5

        model.train()
        model.eval_mode = "dense"
        opt.zero_grad(set_to_none=True)
        if opt_pref is not None:
            opt_pref.zero_grad(set_to_none=True)
        for _ in range(GRAD_ACCUM):
            idxs = rng.integers(0, n_tr_blks, size=MICRO_BATCH)
            bx = torch.from_numpy(np.array(train_mm[idxs], dtype=np.int64)).to(DEVICE, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=(DEVICE.type == "cuda")):
                logits = model(bx[:, :-1])
                ce = F.cross_entropy(logits.float().reshape(-1, VOCAB_SIZE), bx[:, 1:].reshape(-1))
                main_loss = ce / GRAD_ACCUM
                aux = model.prefetch_aux_loss()
            if USE_SCALER:
                scaler.scale(main_loss).backward()
                if opt_pref is not None and aux is not None and aux.requires_grad:
                    scaler.scale(aux / GRAD_ACCUM).backward()
            else:
                main_loss.backward()
                if opt_pref is not None and aux is not None and aux.requires_grad:
                    (aux / GRAD_ACCUM).backward()

        if USE_SCALER:
            scaler.unscale_(opt)
            if opt_pref is not None:
                scaler.unscale_(opt_pref)
        torch.nn.utils.clip_grad_norm_(main_p, 1.0)
        if opt_pref is not None:
            torch.nn.utils.clip_grad_norm_(pref_p, 1.0)
        if USE_SCALER:
            scaler.step(opt)
            if opt_pref is not None:
                scaler.step(opt_pref)
            scaler.update()
        else:
            opt.step()
            if opt_pref is not None:
                opt_pref.step()
        toks_since += TOK_PER_STEP

        if step % 100 == 0 and step % eval_every_steps != 0 and step != total_steps:
            dt_hb = time.time() - t_last
            tok_s_hb = toks_since / max(dt_hb, 1e-6)
            base.log(f"  [{arm}] heartbeat step={step}/{total_steps} ({step*TOK_PER_STEP/1e6:.1f}M tok) | loss={ce.item():.3f} | {tok_s_hb/1000:.1f}k tok/s")

        if step % eval_every_steps == 0 or step == total_steps:
            dt = time.time() - t_last
            tok_s = toks_since / max(dt, 1e-6)
            toks_m = (step * TOK_PER_STEP) / 1e6
            ev_4k = base.eval_ppl_and_farcopy(model, fw_val, code_val, seq_len=4096, max_blks=24)
            sp = model.sparsity_stats()
            base.log(
                f"  [{arm}] @{toks_m:5.1f}M | L4096 FW={ev_4k['fw']['ppl']:6.2f} "
                f"({ev_4k['fw']['ppl_0_512']:.1f}->{ev_4k['fw']['ppl_2048_4096']:.1f}) | "
                f"Code={ev_4k['code']['ppl']:5.2f} | Far(>512)={ev_4k['code']['far_copy_gt512_acc_pct']}% | {tok_s/1000:.1f}k tok/s"
            )
            traj.append({"tokens_m": round(toks_m, 2), "l4096": ev_4k, "sp": sp})
            t_last = time.time()
            toks_since = 0

    base.log(f"  [{arm}] Running FINAL Full-Context PPL Eval across hardware modes...")
    model.eval_mode = "dense"
    ev_4k = base.eval_ppl_and_farcopy(model, fw_val, code_val, seq_len=4096, max_blks=64)
    ev_4k_24 = base.eval_ppl_and_farcopy(model, fw_val, code_val, seq_len=4096, max_blks=24)
    ev_8k = base.eval_ppl_and_farcopy(model, fw_val, code_val, seq_len=8192, max_blks=24)
    ev_16k = base.eval_ppl_and_farcopy(model, fw_val, code_val, seq_len=16384, max_blks=10)
    ev_16k_6 = base.eval_ppl_and_farcopy(model, fw_val, code_val, seq_len=16384, max_blks=6)

    mode_ppls = {"dense": {"l4k": ev_4k, "l4k_24": ev_4k_24, "l8k": ev_8k, "l16k": ev_16k, "l16k_6": ev_16k_6}}
    for md in ("bubble_prefetch", "chunk64_prefill", "chrono_pagebound"):
        model.eval_mode = md
        p4 = base.eval_ppl_and_farcopy(model, fw_val, code_val, seq_len=4096, max_blks=24)
        p16 = base.eval_ppl_and_farcopy(model, fw_val, code_val, seq_len=16384, max_blks=6)
        mode_ppls[md] = {"l4k": p4, "l16k": p16}
        base.log(f"  [{arm} PPL ({md:16s})] L4K FW={p4['fw']['ppl']} Code={p4['code']['ppl']} | L16K FW={p16['fw']['ppl']}")
    model.eval_mode = "dense"

    sp = model.sparsity_stats()
    dc_hits = model.direct_copy.last_hits
    all_needles = run_phase2_sft(arm, model, tok, train_mm, fw_val, sft_steps=350)
    wall_sec = round(time.time() - t_start, 1)

    out = {
        "arm": arm,
        "params": n_params,
        "train_seq_len": SEQ_LEN,
        "wall_sec": wall_sec,
        "mode_ppls": mode_ppls,
        "paraphrased_needles_by_mode": all_needles,
        "sparsity": sp,
        "direct_copy_hits": dc_hits,
        "trajectory": traj,
    }
    del model, opt
    if opt_pref is not None:
        del opt_pref
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out


def self_test():
    base.log(f"Running High-Recall 5-Arm self-test on {DEVICE} (L=512, B=2)...")
    for arm in ARMS:
        m = HighRecallLM(arm).to(DEVICE)
        x = torch.randint(0, VOCAB_SIZE, (2, 512), device=DEVICE)
        m.train()
        y = m(x, focus_pos=torch.tensor([100, 250, 400], device=DEVICE))
        aux = m.prefetch_aux_loss()
        assert aux is not None and aux.requires_grad
        aux.backward()
        main_p, pref_p = m.split_main_and_prefetch_params()
        for p in main_p:
            assert p.grad is None, f"LEAK: aux_loss touched main param in {arm}!"
        assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in pref_p), f"No pref grad in {arm}!"
        m.zero_grad(set_to_none=True)
        y = m(x)
        y.float().pow(2).mean().backward()
        assert all(p.grad is None for p in pref_p), f"LEAK: main loss touched pref_p in {arm}!"
        assert torch.isfinite(y).all()
        m.eval()
        with torch.no_grad():
            for md in ("dense", "bubble_prefetch", "chunk64_prefill", "chrono_pagebound"):
                m.eval_mode = md
                ym = m(x[:1])
                assert torch.isfinite(ym).all(), f"NaN in {arm} mode={md}"
        base.log(f"  [self-test] {arm}: ALL 4 modes + ZERO-LEAK aux OK! params={sum(p.numel() for p in m.parameters())/1e6:.2f}M")
        del m
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    base.log("High-Recall 5-Arm self-test PASSED!")


def main():
    if os.environ.get("HIGHRECALL_SELFTEST") == "1":
        self_test()
        return

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    base.log(f"GPU: {gpu_name} | dtype={AMP_DTYPE} | HIGH-RECALL & PRODUCTIZED BASELINES | L={SEQ_LEN}")
    tok, train_bin, fw_val_bin, code_val_bin = base.build_or_load_dataset()
    train_mm = np.memmap(train_bin, dtype=np.uint16, mode="r").reshape(-1, SEQ_LEN)
    fw_val = np.fromfile(fw_val_bin, dtype=np.uint16)
    code_val = np.fromfile(code_val_bin, dtype=np.uint16)

    results = {}
    if RESULTS_PATH.exists():
        try:
            results = json.loads(RESULTS_PATH.read_text())
            base.log(f"Resuming from {RESULTS_PATH}: already done = {list(results.get('arms', {}).keys())}")
        except Exception:
            results = {}
    results.setdefault("env", {"gpu": gpu_name, "dtype": str(AMP_DTYPE), "train_seq_len": SEQ_LEN, "total_tokens": TOTAL_TOKENS})
    results.setdefault("arms", {})

    t_all = time.time()
    for arm in ARMS:
        if arm in results["arms"]:
            base.log(f"Skipping already completed arm: {arm}")
            continue
        results["arms"][arm] = train_arm(arm, tok, train_mm, fw_val, code_val)
        RESULTS_PATH.write_text(json.dumps(results, indent=2))
        base.log(f"Saved checkpoint JSON -> {RESULTS_PATH}")

    base.log(f"\n=== ALL {len(ARMS)} HIGH-RECALL ARMS DONE in {time.time()-t_all:.1f}s! ===")


if __name__ == "__main__":
    main()
