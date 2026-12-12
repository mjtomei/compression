#!/usr/bin/env python3
"""150M-Scale Long-Context Wafer-Scale Attention Validation (5 Arms, L=4K->16K, Eval 4K..131K).

5 Arms (~150M params, 16L, d=768, 12H, head_dim=64, V=32,768 BPE):
  1. Full_BF16_Transformer                : Standard full-precision BF16 Transformer (SwiGLU, RoPE base=5M)
  2. Mamba2_Hybrid3to1_FullKV_PartRoPE25  : F3 (W1.58 x A4 + ReLU^2 + SubLN), 12x smooth Mamba-2 SSD
                                            + 4x unshared Full-Width INT4 KV (25% Partial-RoPE + 75% NoPE+SSMax)
                                            + decoupled BubblePrefetch & Chunked-64 Prefill (~25% wafer @ 1M)
  3. Mamba2_YOCO_2Bank_MultiStage_PartRoPE25: Same F3 + 12x Mamba-2 SSD + 2 shared full-width INT4 KV banks
                                            (L3->L3,L7; L11->L11,L15; generalizes to 4 banks = ~5% wafer @ 1M)
  4. Mamba2_YOCO_1Bank_FullWidth_PartRoPE25 : Same F3 + 12x Mamba-2 SSD + 1 shared full-width INT4 KV bank
                                            (L3->L3,L7,L11,L15; ~2.5% wafer @ 1M, 10x less SRAM!)
  5. Qwen3Next_SmoothGDN_FullKV_PartRoPE25: F3 + 12x smooth chunkwise parallel WY Gated DeltaNet
                                            + 4x unshared Full-Width INT4 KV (25% Partial-RoPE + 75% NoPE+SSMax)

3-Tier Evaluation across 4 Hardware Modes (dense, bubble_prefetch, chunk64_prefill, chrono_pagebound):
  - Tier 1: Native L=4K + continuous streaming 8K / 16K / 32K / 64K / 131K PPL (FineWeb-Edu & Code)
  - Tier 2: Disjoint Paraphrased Single-Needle (1K..131K) & Multi-Needle MQAR (4/8 needles @ 4K & 16K)
  - Tier 3: Natural Code Far-Copy (>512 / >2048 / >8192) & F3 W1.58 / A4 ReLU^2 sparsity
"""
from __future__ import annotations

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
from torch.utils.checkpoint import checkpoint as grad_ckpt

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
AMP_DTYPE = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
USE_SCALER = (DEVICE.type == "cuda" and AMP_DTYPE == torch.float16)

DATA_DIR = Path(os.environ.get("SCALE150M_DATA_DIR", "/home/matt/compression/data_150m_1b"))
RESULTS_PATH = Path(os.environ.get("SCALE150M_RESULTS_PATH", "/home/matt/compression/results/exp_150m_scaleup_results.json"))
CKPT_DIR = Path(os.environ.get("SCALE150M_CKPT_DIR", "/home/matt/compression/checkpoints_150m"))

VOCAB_SIZE = 32768
N_LAYERS = 16
D_MODEL = 768
N_HEADS = 12
HEAD_DIM = 64
D_FF_RELU2 = 3072       # 2-matrix F3 ReLU^2 FFN -> 4.72M / layer
D_FF_SWIGLU = 2432      # 3-matrix BF16 SwiGLU FFN -> param-matched (~151M total)
ROPE_BASE = 5_000_000.0 # Supports 131K -> 1M+ without RoPE frequency wrap!
ROPE_MAX_LEN = 131072 + 256
GLOBAL_LAYERS = (3, 7, 11, 15)  # Strict 3:1 cadence across 16 layers

# Training schedule (overridable via env!)
STAGE1_TOKENS = int(os.environ.get("SCALE150M_STAGE1_TOKENS", str(540_000_000)))  # 90% @ L=4096
STAGE2_TOKENS = int(os.environ.get("SCALE150M_STAGE2_TOKENS", str(60_000_000)))   # 10% @ L=16384
SEQ_LEN_S1 = 4096
SEQ_LEN_S2 = 16384
MB_S1 = int(os.environ.get("SCALE150M_MB_S1", "2"))
GA_S1 = int(os.environ.get("SCALE150M_GA_S1", "8"))   # 2*8*4096 = 65,536 tok/step
MB_S2 = int(os.environ.get("SCALE150M_MB_S2", "1"))
GA_S2 = int(os.environ.get("SCALE150M_GA_S2", "4"))   # 1*4*16384 = 65,536 tok/step
GRAD_CKPT_S1 = os.environ.get("SCALE150M_CKPT_S1", "0") == "1"
GRAD_CKPT_S2 = os.environ.get("SCALE150M_CKPT_S2", "1") == "1"
LR = float(os.environ.get("SCALE150M_LR", "8e-4"))
WEIGHT_DECAY = 0.05
EVAL_EVERY_TOKENS = int(os.environ.get("SCALE150M_EVAL_EVERY", "60000000"))
SFT_STEPS = int(os.environ.get("SCALE150M_SFT_STEPS", "350"))
SEED = 42

ALL_ARMS = [
    "Full_BF16_Transformer",
    "Mamba2_Hybrid3to1_FullKV_PartRoPE25",
    "Mamba2_YOCO_2Bank_MultiStage_PartRoPE25",
    "Mamba2_YOCO_1Bank_FullWidth_PartRoPE25",
    "Qwen3Next_SmoothGDN_FullKV_PartRoPE25",
]
_env_arms = os.environ.get("SCALE150M_ARMS", "").strip()
ARMS = [a.strip() for a in _env_arms.split(",") if a.strip()] if _env_arms else ALL_ARMS

# Strictly disjoint TRAIN vs EVAL keys/templates (zero n-gram overlap before value!)
TRAIN_KEYS = [f"key{i:03d}" for i in range(400)] + [f"item{i:03d}" for i in range(400)]
EVAL_KEYS = [f"omega{i:03d}" for i in range(400)] + [f"cipher{i:03d}" for i in range(400)]

INSERT_TEMPLATES_TR = [
    "\n[LOG] Record {k} stores code={v}.\n",
    "\n[MEM] Entry {k} holds badge={v}.\n",
    "\n[DB] Tag {k} maps to pin={v}.\n",
]
QUERY_TEMPLATES_TR = [
    "\nLookup {k}=>{v}\n",
    "\nAnswer for {k}:{v}\n",
    "\nFetch {k}->{v}\n",
]
INSERT_TEMPLATE_EV = "\n[ARCHIVE] Identifier {k} is assigned secret={v}.\n"
QUERY_TEMPLATE_EV = "\nRetrieve {k}=={v}\n"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Unified F3 Silicon Primitives (W1.58 Ternary x A4 INT4 [-7,+7] + ReLU^2 + SubLN)
# ---------------------------------------------------------------------------
class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (y * self.weight.float()).to(x.dtype)


def ste_quant_vec(x: torch.Tensor, bits: int = 4) -> torch.Tensor:
    qmax = (1 << (bits - 1)) - 1  # 7 for INT4
    scale = x.detach().abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / float(qmax)
    q = torch.clamp(torch.round(x / scale), -qmax, qmax) * scale
    return x + (q - x).detach()


class TernaryA4Linear(nn.Module):
    """F3 BitNet W1.58 Ternary weights x A4 INT4 [-7,+7] activations (STE)."""
    def __init__(self, in_features: int, out_features: int, a_bits: int = 4, bias: bool = False):
        super().__init__()
        self.a_bits = a_bits
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        nn.init.normal_(self.weight, mean=0.0, std=1.0 / math.sqrt(in_features))
        self.bias = nn.Parameter(torch.zeros(out_features)) if bias else None

    def _quant_w(self) -> torch.Tensor:
        w = self.weight
        alpha = w.detach().abs().mean().clamp(min=1e-6)
        w_q = torch.clamp(torch.round(w / alpha), -1.0, 1.0) * alpha
        return w + (w_q - w).detach()

    @torch.no_grad()
    def weight_zero_frac(self) -> float:
        alpha = self.weight.abs().mean().clamp(min=1e-6)
        wq = torch.clamp(torch.round(self.weight / alpha), -1.0, 1.0)
        return float((wq == 0).float().mean().item())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xq = ste_quant_vec(x, bits=self.a_bits) if self.a_bits > 0 else x
        wq = self._quant_w()
        return F.linear(xq, wq, self.bias)


class ReLU2FFNA4(nn.Module):
    """F3 Sparse ReLU^2 FFN (2 ternary matrices + SubLN, ~96-97% A4 exact zeros)."""
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.up = TernaryA4Linear(d_model, d_ff, a_bits=4)
        self.subln = RMSNorm(d_ff)
        self.down = TernaryA4Linear(d_ff, d_model, a_bits=4)
        self.last_zero_frac = 0.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.up(x)).pow(2)
        if not self.training:
            # Measure exact A4==0 sparsity after quantization
            qmax = 7.0
            sc = h.detach().abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / qmax
            self.last_zero_frac = float((torch.round(h / sc).clamp(-7, 7) == 0).float().mean().item())
        return self.down(self.subln(h))


class SwiGLUFFNBF16(nn.Module):
    """Standard Full-Precision BF16 Llama-3 SwiGLU FFN."""
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)
        self.last_zero_frac = 0.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


# ---------------------------------------------------------------------------
# RoPE (Full & Partial-RoPE 25%) + SSMax Scaling
# ---------------------------------------------------------------------------
def precompute_rope(max_len: int, head_dim: int, device: torch.device | str = "cpu",
                    base: float = ROPE_BASE) -> tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim))
    t = torch.arange(max_len, dtype=torch.float32, device=device)
    freqs = torch.outer(t, inv_freq)
    return torch.cos(freqs), torch.sin(freqs)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B, H, L, d], cos/sin: [L, d//2]
    x1, x2 = x[..., 0::2].float(), x[..., 1::2].float()
    c = cos[None, None, :, :]
    s = sin[None, None, :, :]
    y1 = x1 * c - x2 * s
    y2 = x1 * s + x2 * c
    return torch.stack([y1, y2], dim=-1).flatten(-2).to(x.dtype)


def apply_partial_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, rope_dim: int) -> torch.Tensor:
    if rope_dim <= 0:
        return x
    xr = apply_rope(x[..., :rope_dim], cos[:, : rope_dim // 2], sin[:, : rope_dim // 2])
    return torch.cat([xr, x[..., rope_dim:]], dim=-1)


def ssmax_scale(pos_offset: int, L: int, alpha: torch.Tensor, device: torch.device) -> torch.Tensor:
    # s(t) = 1 + softplus(alpha) * log(t + 2) for absolute position t = pos_offset .. pos_offset + L - 1
    pos = torch.arange(pos_offset, pos_offset + L, device=device, dtype=torch.float32)
    log_n = torch.log(pos + 2.0)[None, None, :, None]  # [1, 1, L, 1]
    a = F.softplus(alpha.float())[None, :, None, None]  # [1, H, 1, 1]
    return 1.0 + a * log_n


# ---------------------------------------------------------------------------
# Smooth Mamba-2 SSD (Chunkwise Parallel + Exact Stateful Streaming!)
# ---------------------------------------------------------------------------
def mamba2_ssd_chunkwise(
    X: torch.Tensor,        # [B, L, H, P]
    dt: torch.Tensor,       # [B, L, H]
    A: torch.Tensor,        # [H] (negative)
    B_mat: torch.Tensor,    # [B, L, N]
    C_mat: torch.Tensor,    # [B, L, N]
    chunk_size: int = 128,
    init_state: torch.Tensor | None = None,  # [B, H, P, N]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact Dao & Gu Mamba-2 Structured State Space Duality (chunkwise parallel, exact init/final state)."""
    B_sz, L, H, P = X.shape
    N = B_mat.shape[-1]
    orig_dtype = X.dtype
    pad = (chunk_size - (L % chunk_size)) % chunk_size
    if pad > 0:
        X = F.pad(X, (0, 0, 0, 0, 0, pad))
        dt = F.pad(dt, (0, 0, 0, pad))
        B_mat = F.pad(B_mat, (0, 0, 0, pad))
        C_mat = F.pad(C_mat, (0, 0, 0, pad))
    Lp = X.shape[1]
    C = Lp // chunk_size

    Xf = X.float().view(B_sz, C, chunk_size, H, P)
    dtf = dt.float().view(B_sz, C, chunk_size, H)
    Bf = B_mat.float().view(B_sz, C, chunk_size, N)
    Cf = C_mat.float().view(B_sz, C, chunk_size, N)
    Af = A.float()

    dA = dtf * Af[None, None, None, :]                    # [B, C, Q, H]
    dA_cs = torch.cumsum(dA, dim=2)                       # [B, C, Q, H]
    X_dt = Xf * dtf.unsqueeze(-1)                         # [B, C, Q, H, P]

    # 1. Intra-chunk quadratic block (Tensor-Core matmul in orig_dtype -> 3x faster!)
    tril = torch.tril(torch.ones(chunk_size, chunk_size, device=X.device, dtype=torch.bool))
    diff = (dA_cs.unsqueeze(3) - dA_cs.unsqueeze(2)).masked_fill(~tril[None, None, :, :, None], -1e9)
    L_mat = torch.exp(diff.clamp(max=0.0))                                  # [B, C, Q, S, H]
    CB = torch.matmul(Cf, Bf.transpose(-1, -2))                             # [B, C, Q, S]
    M_intra = (CB.unsqueeze(-1) * L_mat).permute(0, 1, 4, 2, 3).to(orig_dtype)  # [B, C, H, Q, S]
    X_dt_h = X_dt.permute(0, 1, 3, 2, 4).to(orig_dtype)                     # [B, C, H, Q, P]
    Y_diag = torch.matmul(M_intra, X_dt_h).permute(0, 1, 3, 2, 4).float()   # [B, C, Q, H, P]

    # 2. Chunk end-states (Tensor-Core matmul across all chunks!)
    decay_to_end = torch.exp((dA_cs[:, :, -1:, :] - dA_cs).clamp(max=0.0))  # [B, C, Q, H]
    X_dec = (X_dt * decay_to_end.unsqueeze(-1)).permute(0, 1, 3, 4, 2).to(orig_dtype)  # [B, C, H, P, Q]
    B_h = Bf.unsqueeze(2).expand(-1, -1, H, -1, -1).to(orig_dtype)          # [B, C, H, Q, N]
    chunk_states = torch.matmul(X_dec, B_h).float()                         # [B, C, H, P, N]

    # 3. Inter-chunk state scan (only C = L/128 steps!)
    chunk_decay = torch.exp(dA_cs[:, :, -1, :].clamp(max=0.0))              # [B, C, H]
    state = torch.zeros(B_sz, H, P, N, device=X.device, dtype=torch.float32) if init_state is None else init_state.float()
    prev_states = []
    for ci in range(C):
        prev_states.append(state)
        state = state * chunk_decay[:, ci, :, None, None] + chunk_states[:, ci]
    prev_states_t = torch.stack(prev_states, dim=1)                         # [B, C, H, P, N]

    # 4. Off-diagonal contribution from incoming chunk states (Tensor-Core matmul!)
    decay_from_start = torch.exp(dA_cs.clamp(max=0.0))                      # [B, C, Q, H]
    C_dec = (Cf.unsqueeze(3) * decay_from_start.unsqueeze(-1)).permute(0, 1, 3, 2, 4).to(orig_dtype)  # [B, C, H, Q, N]
    Y_off = torch.matmul(C_dec, prev_states_t.to(orig_dtype).transpose(-1, -2)).permute(0, 1, 3, 2, 4).float()  # [B, C, Q, H, P]

    Y = (Y_diag + Y_off).reshape(B_sz, Lp, H, P)[:, :L]
    # Note: if pad > 0, final state must be evaluated at L-1 (in streaming, L is always a multiple of chunk_size!)
    return Y.to(orig_dtype), state


class Mamba2SSDA4(nn.Module):
    """F3 Hybrid Mamba-2 SSD: 99.5% GEMMs in W1.58 x A4, <0.5% inner SSD recurrence smooth in BF16/FP32."""
    def __init__(self, d_model: int, d_state: int = 64, expand: int = 2, headdim: int = 64):
        super().__init__()
        self.d_model = d_model
        self.d_inner = d_model * expand
        self.headdim = headdim
        self.n_heads = self.d_inner // headdim
        self.d_state = d_state
        self.conv_dim = self.d_inner + 2 * d_state

        self.in_proj = TernaryA4Linear(d_model, 2 * self.d_inner + 2 * d_state + self.n_heads, a_bits=4)
        self.conv1d = nn.Conv1d(self.conv_dim, self.conv_dim, kernel_size=4, groups=self.conv_dim, padding=0)
        self.dt_bias = nn.Parameter(torch.empty(self.n_heads).uniform_(-3.0, -1.0))
        self.A_log = nn.Parameter(torch.log(torch.arange(1, self.n_heads + 1, dtype=torch.float32) * 0.5))
        self.D_skip = nn.Parameter(torch.ones(self.n_heads))
        self.norm = RMSNorm(self.d_inner)
        self.out_proj = TernaryA4Linear(self.d_inner, d_model, a_bits=4)

    def forward(self, x: torch.Tensor, state: dict | None = None) -> tuple[torch.Tensor, dict | None]:
        B, L, _ = x.shape
        proj = self.in_proj(x)
        z, xbc, dt = torch.split(proj, [self.d_inner, self.conv_dim, self.n_heads], dim=-1)

        # Causal depthwise 4-tap conv (supports exact streaming conv_state!)
        xbc_t = xbc.transpose(1, 2)  # [B, conv_dim, L]
        if state is None:
            xbc_pad = F.pad(xbc_t, (3, 0))
            next_conv = None
        else:
            prev_c = state.get("conv", torch.zeros(B, self.conv_dim, 3, device=x.device, dtype=x.dtype))
            xbc_pad = torch.cat([prev_c, xbc_t], dim=-1)
            next_conv = xbc_pad[:, :, -3:].detach()
        xbc_c = F.silu(self.conv1d(xbc_pad)).transpose(1, 2)
        x_in, B_mat, C_mat = torch.split(xbc_c, [self.d_inner, self.d_state, self.d_state], dim=-1)

        dt_pos = F.softplus(dt.float() + self.dt_bias.float()).clamp(min=1e-4, max=1.0)
        A = -torch.exp(self.A_log.float()).clamp(max=16.0)
        X_h = x_in.view(B, L, self.n_heads, self.headdim)

        prev_ssm = None if state is None else state.get("ssm", None)
        y_h, next_ssm = mamba2_ssd_chunkwise(X_h, dt_pos, A, B_mat, C_mat, chunk_size=128, init_state=prev_ssm)
        y_h = y_h + X_h * self.D_skip[None, None, :, None].to(y_h.dtype)
        y = y_h.reshape(B, L, self.d_inner)
        y = self.norm(y) * F.silu(z)
        out = self.out_proj(y)
        next_state = None if state is None else {"conv": next_conv, "ssm": next_ssm.detach()}
        return out, next_state


# ---------------------------------------------------------------------------
# Smooth Chunkwise Parallel WY Gated DeltaNet (Qwen3-Next! Exact & Fast!)
# ---------------------------------------------------------------------------
def gated_deltanet_chunkwise(
    q: torch.Tensor,         # [B, H, L, K] (L2-normalized)
    k: torch.Tensor,         # [B, H, L, K] (L2-normalized)
    v: torch.Tensor,         # [B, H, L, V]
    log_g: torch.Tensor,     # [B, H, L] (<= 0, log decay)
    beta: torch.Tensor,      # [B, H, L] (in (0, 1))
    chunk_size: int = 64,
    init_state: torch.Tensor | None = None,  # [B, H, K, V]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact Yang et al. / Qwen3-Next Gated DeltaNet via chunkwise parallel WY representation.
    Recurrence: S_t = g_t * S_{t-1} + k_t * beta_t * (v_t - g_t * k_t^T S_{t-1}), y_t = q_t^T S_t.
    Uses 6-step exact doubling to invert (I + A) for strictly lower-triangular C=64 A!
    """
    B, H, L, K = q.shape
    V = v.shape[-1]
    orig_dtype = q.dtype
    pad = (chunk_size - (L % chunk_size)) % chunk_size
    if pad > 0:
        q = F.pad(q, (0, 0, 0, pad))
        k = F.pad(k, (0, 0, 0, pad))
        v = F.pad(v, (0, 0, 0, pad))
        log_g = F.pad(log_g, (0, pad))
        beta = F.pad(beta, (0, pad))
    Lp = q.shape[2]
    C = Lp // chunk_size

    qf = q.float().view(B, H, C, chunk_size, K)
    kf = k.float().view(B, H, C, chunk_size, K)
    vf = v.float().view(B, H, C, chunk_size, V)
    lg = log_g.float().view(B, H, C, chunk_size)
    bf = beta.float().view(B, H, C, chunk_size)

    gamma = torch.cumsum(lg, dim=-1)                           # [B, H, C, Q]
    exp_g = torch.exp(gamma.clamp(max=0.0))                    # [B, H, C, Q]

    tril_strict = torch.tril(torch.ones(chunk_size, chunk_size, device=q.device, dtype=torch.bool), diagonal=-1)
    tril_incl = torch.tril(torch.ones(chunk_size, chunk_size, device=q.device, dtype=torch.bool), diagonal=0)

    # Decay matrix L_dec[t, j] = exp(gamma_t - gamma_j) for j <= t
    g_diff = (gamma.unsqueeze(-1) - gamma.unsqueeze(-2)).clamp(min=-30.0, max=0.0)
    L_strict = torch.exp(g_diff) * tril_strict
    L_incl = torch.exp(g_diff) * tril_incl

    # Strictly lower-triangular A_{t,j} = beta_t * exp(gamma_t - gamma_j) * (k_t^T k_j) for j < t
    kk = torch.matmul(kf, kf.transpose(-1, -2))                # [B, H, C, Q, Q]
    A = kk * L_strict * bf.unsqueeze(-1)                       # [B, H, C, Q, Q]

    # Exact numerically stable (I + A)^{-1} [diag(b) V, diag(b*exp_g) K] via unit lower-triangular TRSM!
    eye = torch.eye(chunk_size, device=q.device, dtype=torch.float32)
    L_sys = eye + A                                            # [B, H, C, Q, Q], unit lower-triangular
    rhs = torch.cat([vf * bf.unsqueeze(-1), kf * (bf * exp_g).unsqueeze(-1)], dim=-1)  # [B, H, C, Q, V+K]
    sol = torch.linalg.solve_triangular(L_sys, rhs, upper=False, unitriangular=True)
    U, W = sol[..., :V], sol[..., V:]                          # [B, H, C, Q, V], [B, H, C, Q, K]

    # Prepare intra-chunk decay to end of chunk & QK attention matrix
    decay_to_end = torch.exp((gamma[..., -1:] - gamma).clamp(min=-30.0, max=0.0))  # [B, H, C, Q]
    k_dec = kf * decay_to_end.unsqueeze(-1)                    # [B, H, C, Q, K]
    chunk_decay = torch.exp(gamma[..., -1].clamp(min=-30.0, max=0.0))              # [B, H, C]

    # Sequential chunk recurrence (only C = L/64 steps!)
    S = torch.zeros(B, H, K, V, device=q.device, dtype=torch.float32) if init_state is None else init_state.float()
    prev_S_list, delta_list = [], []
    for ci in range(C):
        prev_S_list.append(S)
        delta_c = U[:, :, ci] - torch.matmul(W[:, :, ci], S)   # [B, H, Q, V]
        delta_list.append(delta_c)
        S = S * chunk_decay[:, :, ci, None, None] + torch.matmul(k_dec[:, :, ci].transpose(-1, -2), delta_c)

    prev_S = torch.stack(prev_S_list, dim=2)                   # [B, H, C, K, V]
    delta = torch.stack(delta_list, dim=2)                     # [B, H, C, Q, V]

    # Parallel output computation across all chunks
    qk = torch.matmul(qf, kf.transpose(-1, -2)) * L_incl       # [B, H, C, Q, Q]
    O_inter = torch.matmul(qf * exp_g.unsqueeze(-1), prev_S)   # [B, H, C, Q, V]
    O_intra = torch.matmul(qk, delta)                          # [B, H, C, Q, V]
    O = (O_inter + O_intra).reshape(B, H, Lp, V)[:, :, :L]
    return O.to(orig_dtype), S


class SmoothGDNA4(nn.Module):
    """Qwen3-Next Style Smooth Gated DeltaNet on F3 backbone:
    99.5% GEMMs in W1.58 x A4, <0.5% chunkwise WY delta-rule recurrence in BF16/FP32!
    """
    def __init__(self, d_model: int, n_heads: int = 12, head_dim: int = 64):
        super().__init__()
        self.d_model, self.n_heads, self.head_dim = d_model, n_heads, head_dim
        self.qkv_proj = TernaryA4Linear(d_model, 3 * d_model, a_bits=4)
        self.conv1d = nn.Conv1d(3 * d_model, 3 * d_model, kernel_size=4, groups=3 * d_model, padding=0)
        self.gb_proj = TernaryA4Linear(d_model, 2 * n_heads, a_bits=4)
        self.o_gate = TernaryA4Linear(d_model, d_model, a_bits=4)
        self.A_log = nn.Parameter(torch.log(torch.arange(1, n_heads + 1, dtype=torch.float32) * 0.25))
        self.dt_bias = nn.Parameter(torch.full((n_heads,), -2.0))
        self.subln = RMSNorm(head_dim)
        self.o_proj = TernaryA4Linear(d_model, d_model, a_bits=4)

    def forward(self, x: torch.Tensor, state: dict | None = None) -> tuple[torch.Tensor, dict | None]:
        B, L, D = x.shape
        qkv = self.qkv_proj(x).transpose(1, 2)  # [B, 3D, L]
        if state is None:
            qkv_pad = F.pad(qkv, (3, 0))
            next_conv = None
        else:
            prev_c = state.get("conv", torch.zeros(B, 3 * D, 3, device=x.device, dtype=x.dtype))
            qkv_pad = torch.cat([prev_c, qkv], dim=-1)
            next_conv = qkv_pad[:, :, -3:].detach()
        qkv_c = F.silu(self.conv1d(qkv_pad)).transpose(1, 2)
        q, k, v = qkv_c.chunk(3, dim=-1)

        q = F.normalize(q.view(B, L, self.n_heads, self.head_dim).transpose(1, 2).float(), p=2, dim=-1).to(x.dtype)
        k = F.normalize(k.view(B, L, self.n_heads, self.head_dim).transpose(1, 2).float(), p=2, dim=-1).to(x.dtype)
        v = v.view(B, L, self.n_heads, self.head_dim).transpose(1, 2)

        gb = self.gb_proj(x).float()  # [B, L, 2H]
        g_raw, b_raw = gb[..., : self.n_heads], gb[..., self.n_heads :]
        log_g = -(torch.exp(self.A_log.float())[None, None, :] * F.softplus(g_raw + self.dt_bias.float())).clamp(max=8.0)
        log_g = log_g.transpose(1, 2)                  # [B, H, L]
        beta = torch.sigmoid(b_raw).transpose(1, 2)    # [B, H, L]

        prev_S = None if state is None else state.get("S", None)
        y, next_S = gated_deltanet_chunkwise(q, k, v, log_g, beta, chunk_size=64, init_state=prev_S)
        y = self.subln(y).transpose(1, 2).contiguous().view(B, L, D)
        y = y * F.silu(self.o_gate(x))
        out = self.o_proj(y)
        next_state = None if state is None else {"conv": next_conv, "S": next_S.detach()}
        return out, next_state


# ---------------------------------------------------------------------------
# Sparse Hardware Eval Modes (Supports Streaming KV Cache up to 131K+!)
# ---------------------------------------------------------------------------
@torch.no_grad()
def run_sparse_eval_chunk(
    qf: torch.Tensor,          # [B, H, Lq, hd] (float32)
    kf_all: torch.Tensor,      # [B, H, Lk, hd] (float32, cached 0..pos_end-1)
    vf_all: torch.Tensor,      # [B, H, Lk, hd] (float32, cached 0..pos_end-1)
    qpf_shifted: torch.Tensor, # [B, H, Lq, hd] (float32, aligned so [:,:,i] = q_pref(h_{pos_offset+i-1}))
    temp: torch.Tensor,        # [1, H, Lq, 1]  (float32)
    pos_offset: int,
    eval_mode: str,
    local_w: int = 32,
    top_k_pref: int = 64,
    top_k_pb: int = 32,
    page_size: int = 32,
    top_pages: int = 16,
    sdpa_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Exact hardware-mode simulation on query chunk [pos_offset .. pos_offset+Lq-1] attending to [0 .. Lk-1]."""
    B, H, Lq, hd = qf.shape
    Lk = kf_all.shape[2]
    scale = 1.0 / math.sqrt(hd)

    if eval_mode == "dense":
        dt = sdpa_dtype if sdpa_dtype is not None else qf.dtype
        q_sc = (qf * temp).to(dt)
        k_b = kf_all.to(dt)
        v_b = vf_all.to(dt)
        if pos_offset == 0 and Lq == Lk:
            return F.scaled_dot_product_attention(q_sc, k_b, v_b, is_causal=True).float()
        # Causal chunk mask: query i (abs pos pos_offset+i) attends to key j <= pos_offset+i
        q_abs = torch.arange(pos_offset, pos_offset + Lq, device=qf.device)[:, None]
        k_abs = torch.arange(Lk, device=qf.device)[None, :]
        mask = k_abs <= q_abs
        return F.scaled_dot_product_attention(q_sc, k_b, v_b, attn_mask=mask).float()

    out = torch.empty_like(qf)

    if eval_mode == "bubble_prefetch":
        # 0-STALL DECODE: Stage-1 scans far keys using q_pref(h_{t-1}) -> Top-64 + W=32 local window
        blk = 128
        k_idx = torch.arange(Lk, device=qf.device)[None, :]
        for qs in range(0, Lq, blk):
            qe = min(Lq, qs + blk)
            q_abs = torch.arange(pos_offset + qs, pos_offset + qe, device=qf.device)[:, None]
            t_b = temp[:, :, qs:qe, :]
            far_m = k_idx <= (q_abs - local_w - 1)
            loc_m = (k_idx > (q_abs - local_w - 1)) & (k_idx <= q_abs)

            # Stage 1: prefetch scan (runs during inter-token bubble cycles!)
            sc_p = (torch.matmul(qpf_shifted[:, :, qs:qe], kf_all.transpose(-1, -2)) * scale * t_b).masked_fill(~far_m[None, None], -1e9)
            k_eff = min(top_k_pref, Lk)
            top_v, top_i = torch.topk(sc_p, k=k_eff, dim=-1)

            # Stage 2: exact dot product on ONLY L0 cache (Top-64 prefetched + W=32 local; flat gather = 0 expand!)
            qc_len = qe - qs
            flat_i = top_i.reshape(B, H, qc_len * k_eff).unsqueeze(-1).expand(-1, -1, -1, hd)
            k_far = torch.gather(kf_all, 2, flat_i).view(B, H, qc_len, k_eff, hd)
            v_far = torch.gather(vf_all, 2, flat_i).view(B, H, qc_len, k_eff, hd)
            sc_far = (torch.einsum("bhqd,bhqkd->bhqk", qf[:, :, qs:qe], k_far) * scale * t_b).masked_fill(top_v < -1e8, -1e9)

            # Exact local slice: only keys in [max(0, pos_offset+qs-local_w) .. pos_offset+qe-1]
            ls = max(0, pos_offset + qs - local_w)
            le = pos_offset + qe
            loc_sub = loc_m[:, ls:le]
            sc_loc = (torch.matmul(qf[:, :, qs:qe], kf_all[:, :, ls:le].transpose(-1, -2)) * scale * t_b).masked_fill(~loc_sub[None, None], -1e9)

            att = F.softmax(torch.cat([sc_far, sc_loc], dim=-1), dim=-1)
            out[:, :, qs:qe] = torch.einsum("bhqk,bhqkd->bhqd", att[..., :k_eff], v_far) + torch.matmul(att[..., k_eff:], vf_all[:, :, ls:le])
        return out

    # Precompute chronological page bounding boxes (k_min, k_max) for all complete 32-token pages
    n_pages = Lk // page_size
    if n_pages > 0:
        kp = kf_all[:, :, : n_pages * page_size].view(B, H, n_pages, page_size, hd)
        k_min, k_max = kp.amin(dim=3), kp.amax(dim=3)
    else:
        k_min = k_max = None

    if eval_mode == "chunk64_prefill":
        # 0-STALL PREFILL: 64 prompt tokens share ONE page-bound Stage-1 scan!
        chunk = 64
        for qs in range(0, Lq, chunk):
            qe = min(Lq, qs + chunk)
            abs_s, abs_e = pos_offset + qs, pos_offset + qe
            q_c = qf[:, :, qs:qe]
            t_c = temp[:, :, qs:qe]
            ls = max(0, abs_s - local_w)
            le = abs_e
            q_abs = torch.arange(abs_s, abs_e, device=qf.device)[:, None]
            k_loc_idx = torch.arange(ls, le, device=qf.device)[None, :]
            # Local window covers the full chunk + preceding local_w tokens
            loc_m = k_loc_idx <= q_abs
            sc_loc = (torch.matmul(q_c, kf_all[:, :, ls:le].transpose(-1, -2)) * scale * t_c).masked_fill(~loc_m[None, None], -1e9)

            n_far_p = ls // page_size
            if n_far_p > 0 and k_min is not None:
                q_mean = q_c.mean(dim=2, keepdim=True)  # [B, H, 1, hd]
                k_min_f, k_max_f = k_min[:, :, :n_far_p], k_max[:, :, :n_far_p]
                ub = (torch.maximum(q_mean.unsqueeze(3) * k_min_f.unsqueeze(2),
                                    q_mean.unsqueeze(3) * k_max_f.unsqueeze(2)).sum(dim=-1)).squeeze(2)  # [B, H, n_far_p]
                tp = min(top_pages, n_far_p)
                _, p_idx = torch.topk(ub, k=tp, dim=-1)  # [B, H, tp]
                offs = torch.arange(page_size, device=qf.device)[None, None, None, :]
                tok_idx = (p_idx.unsqueeze(-1) * page_size + offs).reshape(B, H, tp * page_size)
                k_cand = torch.gather(kf_all, 2, tok_idx.unsqueeze(-1).expand(-1, -1, -1, hd))
                v_cand = torch.gather(vf_all, 2, tok_idx.unsqueeze(-1).expand(-1, -1, -1, hd))
                sc_cand = torch.matmul(q_c, k_cand.transpose(-1, -2)) * scale * t_c
                k_eff = min(top_k_pref, sc_cand.shape[-1])
                top_s, top_i = torch.topk(sc_cand, k=k_eff, dim=-1)
                qc_len = qe - qs
                flat_vi = top_i.reshape(B, H, qc_len * k_eff).unsqueeze(-1).expand(-1, -1, -1, hd)
                v_far = torch.gather(v_cand, 2, flat_vi).view(B, H, qc_len, k_eff, hd)
                att = F.softmax(torch.cat([top_s, sc_loc], dim=-1), dim=-1)
                out[:, :, qs:qe] = torch.einsum("bhqk,bhqkd->bhqd", att[..., :k_eff], v_far) + torch.matmul(att[..., k_eff:], vf_all[:, :, ls:le])
            else:
                out[:, :, qs:qe] = torch.matmul(F.softmax(sc_loc, dim=-1), vf_all[:, :, ls:le])
        return out

    # eval_mode == "chrono_pagebound"
    chunk = 16
    for qs in range(0, Lq, chunk):
        qe = min(Lq, qs + chunk)
        qc_len = qe - qs
        abs_s, abs_e = pos_offset + qs, pos_offset + qe
        q_c = qf[:, :, qs:qe]
        t_c = temp[:, :, qs:qe]
        ls = max(0, abs_s - local_w)
        le = abs_e
        q_abs = torch.arange(abs_s, abs_e, device=qf.device)[:, None]
        k_loc_idx = torch.arange(ls, le, device=qf.device)[None, :]
        loc_m = k_loc_idx <= q_abs
        sc_loc = (torch.matmul(q_c, kf_all[:, :, ls:le].transpose(-1, -2)) * scale * t_c).masked_fill(~loc_m[None, None], -1e9)

        n_far_p = ls // page_size
        if n_far_p > 0 and k_min is not None:
            k_min_f, k_max_f = k_min[:, :, :n_far_p], k_max[:, :, :n_far_p]
            # Per-query exact page-bound upper score! (chunk=16 keeps temp <200MB even at L=131K)
            ub = torch.maximum(q_c.unsqueeze(3) * k_min_f.unsqueeze(2),
                               q_c.unsqueeze(3) * k_max_f.unsqueeze(2)).sum(dim=-1)  # [B, H, qc, n_far_p]
            tp = min(top_pages, n_far_p)
            _, p_idx = torch.topk(ub, k=tp, dim=-1)  # [B, H, qc, tp]
            offs = torch.arange(page_size, device=qf.device)[None, None, None, None, :]
            n_cand = tp * page_size
            flat_tok = (p_idx.unsqueeze(-1) * page_size + offs).reshape(B, H, qc_len * n_cand).unsqueeze(-1).expand(-1, -1, -1, hd)
            k_cand = torch.gather(kf_all, 2, flat_tok).view(B, H, qc_len, n_cand, hd)
            v_cand = torch.gather(vf_all, 2, flat_tok).view(B, H, qc_len, n_cand, hd)
            sc_cand = torch.einsum("bhqd,bhqcd->bhqc", q_c, k_cand) * scale * t_c
            k_eff = min(top_k_pb, n_cand)
            top_s, top_i = torch.topk(sc_cand, k=k_eff, dim=-1)
            v_far = torch.gather(v_cand, 3, top_i.unsqueeze(-1).expand(-1, -1, -1, -1, hd))
            att = F.softmax(torch.cat([top_s, sc_loc], dim=-1), dim=-1)
            out[:, :, qs:qe] = torch.einsum("bhqk,bhqkd->bhqd", att[..., :k_eff], v_far) + torch.matmul(att[..., k_eff:], vf_all[:, :, ls:le])
        else:
            out[:, :, qs:qe] = torch.matmul(F.softmax(sc_loc, dim=-1), vf_all[:, :, ls:le])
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


# ---------------------------------------------------------------------------
# Global Attention Modules (F3 PartRoPE25 + BubblePrefetch, and Full BF16)
# ---------------------------------------------------------------------------
class GlobalFullKVPartRoPEBubbleA4(nn.Module):
    """Full-Width INT4 KV Global Retrieval Layer (25% Partial-RoPE + 75% NoPE+SSMax)
    with strictly decoupled q_prefetch(h_{t-1}), YOCO bank sharing, and 131K streaming cache!
    """
    def __init__(self, d_model: int, n_heads: int = 12, head_dim: int = 64, rope_dim: int = 16, own_kv: bool = True):
        super().__init__()
        self.n_heads, self.head_dim, self.rope_dim, self.own_kv = n_heads, head_dim, rope_dim, own_kv
        self.q_proj = TernaryA4Linear(d_model, d_model, a_bits=4)
        self.q_prefetch_proj = TernaryA4Linear(d_model, d_model, a_bits=4)
        if own_kv:
            self.k_proj = TernaryA4Linear(d_model, d_model, a_bits=4)
            self.v_proj = TernaryA4Linear(d_model, d_model, a_bits=4)
        self.ssmax_alpha = nn.Parameter(torch.full((n_heads,), -1.0))
        self.subln = RMSNorm(d_model)
        self.o_proj = TernaryA4Linear(d_model, d_model, a_bits=4)
        self.last_aux_loss = None

    def make_kv(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, pos_offset: int = 0) -> dict:
        B, L, _ = x.shape
        k = self.k_proj(x).view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        v = ste_quant_vec(self.v_proj(x).view(B, L, self.n_heads, self.head_dim).transpose(1, 2), bits=4)
        if self.rope_dim > 0:
            k = apply_partial_rope(k, cos[pos_offset : pos_offset + L], sin[pos_offset : pos_offset + L], self.rope_dim)
        k = ste_quant_vec(k, bits=4)
        return {"k": k, "v": v}

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        eval_mode: str = "dense",
        focus_pos: torch.Tensor | None = None,
        shared_kv: dict | None = None,
        kv_cache: dict | None = None,
        pos_offset: int = 0,
    ) -> torch.Tensor:
        B, L, D = x.shape
        q = self.q_proj(x).view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        q_pref = self.q_prefetch_proj(x.detach()).view(B, L, self.n_heads, self.head_dim).transpose(1, 2)

        if self.rope_dim > 0:
            q = apply_partial_rope(q, cos[pos_offset : pos_offset + L], sin[pos_offset : pos_offset + L], self.rope_dim)
            pos_next = torch.arange(pos_offset + 1, pos_offset + L + 1, device=x.device).clamp(max=cos.shape[0] - 1)
            q_pref = apply_partial_rope(q_pref, cos[pos_next], sin[pos_next], self.rope_dim)

        temp = ssmax_scale(pos_offset, L, self.ssmax_alpha, x.device)

        # Obtain current-chunk or full K, V (with optional streaming kv_cache)
        if kv_cache is not None:
            if shared_kv is not None:
                k_all, v_all = shared_kv["k"], shared_kv["v"]
            else:
                kv_cur = self.make_kv(x, cos, sin, pos_offset=pos_offset)
                if "k" in kv_cache:
                    k_all = torch.cat([kv_cache["k"], kv_cur["k"]], dim=2)
                    v_all = torch.cat([kv_cache["v"], kv_cur["v"]], dim=2)
                else:
                    k_all, v_all = kv_cur["k"], kv_cur["v"]
                kv_cache["k"], kv_cache["v"] = k_all, v_all

            # Align q_pref(h_{t-1}) cleanly across streaming chunk boundaries!
            prev_qp = kv_cache.get("last_qp", torch.zeros(B, self.n_heads, 1, self.head_dim, device=x.device, dtype=q_pref.dtype))
            qpf_shifted = torch.cat([prev_qp, q_pref[:, :, :-1]], dim=2)
            kv_cache["last_qp"] = q_pref[:, :, -1:].detach()

            self.last_aux_loss = None
            y = run_sparse_eval_chunk(q.float(), k_all.float(), v_all.float(), qpf_shifted.float(), temp, pos_offset, eval_mode, sdpa_dtype=x.dtype).to(x.dtype)
        else:
            kv = shared_kv if shared_kv is not None else self.make_kv(x, cos, sin, pos_offset=pos_offset)
            k, v = kv["k"], kv["v"]
            if self.training:
                self.last_aux_loss = compute_decoupled_prefetch_loss(q, q_pref, k, temp, focus_pos=focus_pos)
            else:
                self.last_aux_loss = None
            if self.training or eval_mode == "dense":
                q_sc = (q.float() * temp).to(x.dtype)
                y = F.scaled_dot_product_attention(q_sc, k, v, is_causal=True)
            else:
                qpf_shifted = torch.cat([torch.zeros_like(q_pref[:, :, :1]), q_pref[:, :, :-1]], dim=2)
                y = run_sparse_eval_chunk(q.float(), k.float(), v.float(), qpf_shifted.float(), temp, 0, eval_mode).to(x.dtype)

        y = y.transpose(1, 2).contiguous().view(B, L, D)
        return self.o_proj(self.subln(y))


class FullBF16SelfAttn(nn.Module):
    """Gold-standard Full-Precision BF16 Multi-Head Self-Attention with RoPE base=5M."""
    def __init__(self, d_model: int, n_heads: int = 12, head_dim: int = 64):
        super().__init__()
        self.n_heads, self.head_dim = n_heads, head_dim
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.last_aux_loss = None

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: dict | None = None,
        pos_offset: int = 0,
    ) -> torch.Tensor:
        B, L, D = x.shape
        q = self.q_proj(x).view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, L, self.n_heads, self.head_dim).transpose(1, 2)

        q = apply_rope(q, cos[pos_offset : pos_offset + L], sin[pos_offset : pos_offset + L])
        k = apply_rope(k, cos[pos_offset : pos_offset + L], sin[pos_offset : pos_offset + L])

        if kv_cache is not None:
            if "k" in kv_cache:
                k_all = torch.cat([kv_cache["k"], k], dim=2)
                v_all = torch.cat([kv_cache["v"], v], dim=2)
            else:
                k_all, v_all = k, v
            kv_cache["k"], kv_cache["v"] = k_all, v_all
            Lk = k_all.shape[2]
            if pos_offset == 0 and L == Lk:
                y = F.scaled_dot_product_attention(q, k_all, v_all, is_causal=True)
            else:
                q_abs = torch.arange(pos_offset, pos_offset + L, device=x.device)[:, None]
                k_abs = torch.arange(Lk, device=x.device)[None, :]
                y = F.scaled_dot_product_attention(q, k_all, v_all, attn_mask=(k_abs <= q_abs))
        else:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)

        return self.o_proj(y.transpose(1, 2).contiguous().view(B, L, D))


# ---------------------------------------------------------------------------
# Unified 150M Block & Language Model (5 Arms, Gradient Ckpt & 131K Streaming!)
# ---------------------------------------------------------------------------
class ScaleBlock(nn.Module):
    def __init__(self, attn: nn.Module, kind: str, is_bf16_baseline: bool = False):
        super().__init__()
        self.kind = kind
        self.norm1 = RMSNorm(D_MODEL)
        self.attn = attn
        self.norm2 = RMSNorm(D_MODEL)
        self.ffn = SwiGLUFFNBF16(D_MODEL, D_FF_SWIGLU) if is_bf16_baseline else ReLU2FFNA4(D_MODEL, D_FF_RELU2)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        eval_mode: str = "dense",
        focus_pos: torch.Tensor | None = None,
        shared_kv: dict | None = None,
        state: dict | None = None,
        pos_offset: int = 0,
    ) -> tuple[torch.Tensor, dict | None]:
        h = self.norm1(x)
        if self.kind == "bf16_attn":
            a_out = self.attn(h, cos, sin, kv_cache=state, pos_offset=pos_offset)
            next_state = state
        elif self.kind == "retrieval":
            a_out = self.attn(h, cos, sin, eval_mode=eval_mode, focus_pos=focus_pos,
                              shared_kv=shared_kv, kv_cache=state, pos_offset=pos_offset)
            next_state = state
        else:
            a_out, next_state = self.attn(h, state=state)
        x = x + a_out
        x = x + self.ffn(self.norm2(x))
        return x, next_state


class Scale150MLM(nn.Module):
    def __init__(self, arm: str):
        super().__init__()
        self.arm = arm
        self.is_bf16_baseline = (arm == "Full_BF16_Transformer")
        self.tok_emb = nn.Embedding(VOCAB_SIZE, D_MODEL)
        self.eval_mode = "dense"
        self.use_grad_ckpt = False

        # YOCO bank-sharing map: writer_layer_idx -> list of reader_layer_idxs (including writer)
        self.yoco_map: dict[int, int] = {}  # reader_li -> writer_li
        if arm == "Mamba2_YOCO_1Bank_FullWidth_PartRoPE25":
            self.yoco_map = {3: 3, 7: 3, 11: 3, 15: 3}
        elif arm == "Mamba2_YOCO_2Bank_MultiStage_PartRoPE25":
            self.yoco_map = {3: 3, 7: 3, 11: 11, 15: 11}

        blocks = []
        for li in range(N_LAYERS):
            if self.is_bf16_baseline:
                blocks.append(ScaleBlock(FullBF16SelfAttn(D_MODEL, N_HEADS, HEAD_DIM), kind="bf16_attn", is_bf16_baseline=True))
            elif li in GLOBAL_LAYERS:
                own_kv = (li not in self.yoco_map) or (self.yoco_map[li] == li)
                a = GlobalFullKVPartRoPEBubbleA4(D_MODEL, N_HEADS, HEAD_DIM, rope_dim=16, own_kv=own_kv)
                blocks.append(ScaleBlock(a, kind="retrieval"))
            else:
                if arm.startswith("Mamba2_"):
                    blocks.append(ScaleBlock(Mamba2SSDA4(D_MODEL, d_state=64, expand=2, headdim=64), kind="mamba2"))
                elif arm == "Qwen3Next_SmoothGDN_FullKV_PartRoPE25":
                    blocks.append(ScaleBlock(SmoothGDNA4(D_MODEL, N_HEADS, HEAD_DIM), kind="gdn"))
                else:
                    raise ValueError(f"Unknown arm: {arm}")

        self.blocks = nn.ModuleList(blocks)
        self.norm_f = RMSNorm(D_MODEL)
        self.lm_head = nn.Linear(D_MODEL, VOCAB_SIZE, bias=False)
        self.lm_head.weight = self.tok_emb.weight  # Weight tying

        cos, sin = precompute_rope(ROPE_MAX_LEN, HEAD_DIM, device="cpu", base=ROPE_BASE)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        nn.init.normal_(self.tok_emb.weight, std=0.02)

    def forward(self, input_ids: torch.Tensor, focus_pos: torch.Tensor | None = None) -> torch.Tensor:
        x = self.tok_emb(input_ids)
        banks: dict[int, dict] = {}
        for li, blk in enumerate(self.blocks):
            if li in self.yoco_map and self.yoco_map[li] == li:
                # Writer writes bank BEFORE block execution so both writer & readers share the exact same tensor graph!
                banks[li] = blk.attn.make_kv(blk.norm1(x), self.cos, self.sin, pos_offset=0)
            shared_kv = banks[self.yoco_map[li]] if li in self.yoco_map else None

            if self.training and self.use_grad_ckpt:
                if shared_kv is not None:
                    # Pass (k, v) tensors explicitly into checkpoint for exact autograd
                    def _fn(x_in, k_in, v_in, _blk=blk):
                        out_x, _ = _blk(x_in, self.cos, self.sin, eval_mode=self.eval_mode,
                                        focus_pos=focus_pos, shared_kv={"k": k_in, "v": v_in})
                        return out_x
                    x = grad_ckpt(_fn, x, shared_kv["k"], shared_kv["v"], use_reentrant=False)
                else:
                    def _fn0(x_in, _blk=blk):
                        out_x, _ = _blk(x_in, self.cos, self.sin, eval_mode=self.eval_mode, focus_pos=focus_pos)
                        return out_x
                    x = grad_ckpt(_fn0, x, use_reentrant=False)
            else:
                x, _ = blk(x, self.cos, self.sin, eval_mode=self.eval_mode, focus_pos=focus_pos, shared_kv=shared_kv)
        return self.lm_head(self.norm_f(x))

    @torch.no_grad()
    def forward_streaming_chunk(
        self,
        input_ids: torch.Tensor,  # [B, T_chunk]
        states: list[dict],
        bank_caches: dict[int, dict],
        pos_offset: int,
    ) -> torch.Tensor:
        """Exact stateful causal streaming forward for L=4K..131K with tiny peak VRAM!"""
        x = self.tok_emb(input_ids)
        for li, blk in enumerate(self.blocks):
            if li in self.yoco_map and self.yoco_map[li] == li:
                kv_cur = blk.attn.make_kv(blk.norm1(x), self.cos, self.sin, pos_offset=pos_offset)
                bc = bank_caches[li]
                if "k" in bc:
                    bc["k"] = torch.cat([bc["k"], kv_cur["k"]], dim=2)
                    bc["v"] = torch.cat([bc["v"], kv_cur["v"]], dim=2)
                else:
                    bc["k"], bc["v"] = kv_cur["k"], kv_cur["v"]
            shared_kv = bank_caches[self.yoco_map[li]] if li in self.yoco_map else None
            x, next_st = blk(
                x, self.cos, self.sin, eval_mode=self.eval_mode,
                shared_kv=shared_kv, state=states[li], pos_offset=pos_offset,
            )
            states[li] = next_st
        return self.lm_head(self.norm_f(x))

    def init_streaming_state(self) -> tuple[list[dict], dict[int, dict]]:
        states = [{} for _ in range(N_LAYERS)]
        bank_caches = {w: {} for w in set(self.yoco_map.values())}
        return states, bank_caches

    def prefetch_aux_loss(self) -> torch.Tensor | None:
        losses = [blk.attn.last_aux_loss for blk in self.blocks if blk.kind == "retrieval" and blk.attn.last_aux_loss is not None]
        return (sum(losses) / len(losses)) if losses else None

    def split_main_and_prefetch_params(self):
        main_p, pref_p, seen = [], [], set()
        for name, p in self.named_parameters():
            if id(p) in seen:
                continue
            seen.add(id(p))
            (pref_p if "q_prefetch_proj" in name else main_p).append(p)
        return main_p, pref_p

    @torch.no_grad()
    def sparsity_stats(self) -> dict:
        if self.is_bf16_baseline:
            return {"w_zero_pct": 0.0, "ffn_a4_zero_pct": 0.0}
        w0 = [m.weight_zero_frac() for m in self.modules() if isinstance(m, TernaryA4Linear)]
        ffn0 = [blk.ffn.last_zero_frac for blk in self.blocks]
        return {
            "w_zero_pct": round(100.0 * sum(w0) / max(1, len(w0)), 1),
            "ffn_a4_zero_pct": round(100.0 * sum(ffn0) / max(1, len(ffn0)), 1),
        }


# ---------------------------------------------------------------------------
# 3-Tier Streaming Evaluation Suite (4K -> 131K PPL, Far-Copy, Needle/MQAR!)
# ---------------------------------------------------------------------------
@torch.no_grad()
def eval_streaming_ppl_and_farcopy(
    model: Scale150MLM,
    val_arr: np.ndarray,
    seq_len: int,
    n_blks: int,
    chunk_size: int = 2048,
) -> dict:
    """Zero-OOM exact streaming evaluation of PPL + Natural Far-Copy (>512 / >2048 / >8192) up to L=131K!"""
    model.eval()
    max_avail = len(val_arr) // seq_len
    n_use = min(n_blks, max_avail)
    assert n_use >= 1, f"Not enough val tokens ({len(val_arr)}) for seq_len={seq_len}"

    tot_loss = 0.0
    tot_toks = 0
    loss_head = 0.0
    tok_head = 0
    loss_tail = 0.0
    tok_tail = 0

    fc_hits = {512: 0, 2048: 0, 8192: 0}
    fc_tot = {512: 0, 2048: 0, 8192: 0}

    for bi in range(n_use):
        seq = val_arr[bi * seq_len : (bi + 1) * seq_len]
        states, bank_caches = model.init_streaming_state()

        # Track last-seen positions for rare-ish tokens (id >= 256) to measure natural Far-Copy!
        last_seen: dict[int, int] = {}

        for pos in range(0, seq_len - 1, chunk_size):
            end = min(seq_len - 1, pos + chunk_size)
            inp = torch.from_numpy(seq[pos:end].astype(np.int64)).unsqueeze(0).to(DEVICE)
            tgt = torch.from_numpy(seq[pos + 1 : end + 1].astype(np.int64)).unsqueeze(0).to(DEVICE)

            with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=(DEVICE.type == "cuda")):
                logits = model.forward_streaming_chunk(inp, states, bank_caches, pos_offset=pos)

            # Per-token NLL
            nll = F.cross_entropy(logits.float().reshape(-1, VOCAB_SIZE), tgt.reshape(-1), reduction="none")
            t_len = nll.numel()
            tot_loss += float(nll.sum().item())
            tot_toks += t_len

            # Head (0..512) vs Tail (last 25% of seq)
            idxs = torch.arange(pos, end, device=DEVICE)
            m_head = idxs < 512
            m_tail = idxs >= int(seq_len * 0.75)
            if m_head.any():
                loss_head += float(nll[m_head].sum().item())
                tok_head += int(m_head.sum().item())
            if m_tail.any():
                loss_tail += float(nll[m_tail].sum().item())
                tok_tail += int(m_tail.sum().item())

            # Natural Far-Copy accuracy (top-1 greedy prediction on repeated tokens at distance > D)
            preds = logits[0].argmax(dim=-1).cpu().numpy()
            tgts_np = seq[pos + 1 : end + 1]
            inps_np = seq[pos:end]
            for i_local in range(t_len):
                g_pos = pos + i_local
                tok_cur = int(inps_np[i_local])
                tok_nxt = int(tgts_np[i_local])
                if tok_nxt >= 256 and tok_nxt in last_seen:
                    dist = (g_pos + 1) - last_seen[tok_nxt]
                    pred_ok = int(preds[i_local] == tok_nxt)
                    for d_thr in (512, 2048, 8192):
                        if dist > d_thr:
                            fc_tot[d_thr] += 1
                            fc_hits[d_thr] += pred_ok
                last_seen[tok_cur] = g_pos

        del states, bank_caches

    out = {
        "seq_len": seq_len,
        "n_blks": n_use,
        "ppl": round(math.exp(min(20.0, tot_loss / max(1, tot_toks))), 3),
        "ppl_head": round(math.exp(min(20.0, loss_head / max(1, tok_head))), 3) if tok_head else None,
        "ppl_tail": round(math.exp(min(20.0, loss_tail / max(1, tok_tail))), 3) if tok_tail else None,
    }
    for d_thr in (512, 2048, 8192):
        out[f"far_copy_gt{d_thr}_acc_pct"] = round(100.0 * fc_hits[d_thr] / max(1, fc_tot[d_thr]), 2) if fc_tot[d_thr] > 0 else None
        out[f"far_copy_gt{d_thr}_n"] = fc_tot[d_thr]
    return out


def encode_kv_phrase(tok, template: str, k: str, v: str) -> tuple[list[int], list[int], list[int]]:
    pre, suf = template.split("{v}")
    pre_s = pre.format(k=k)
    full_ids = tok.encode(pre_s + v + suf).ids
    pre_ids = tok.encode(pre_s).ids
    pv_ids = tok.encode(pre_s + v).ids
    val_ids = pv_ids[len(pre_ids):]
    suf_ids = full_ids[len(pv_ids):]
    if not val_ids:
        val_ids = tok.encode(v).ids
    return pre_ids, val_ids, suf_ids


def make_sft_kv_batch(tok, hay_flat: np.ndarray, rng: random.Random,
                      batch_size: int, seq_len: int) -> tuple[np.ndarray, np.ndarray]:
    """Dense-supervised paraphrased Needle & MQAR SFT batch (100% TRAIN_KEYS, disjoint from EVAL_KEYS!)."""
    xs = np.zeros((batch_size, seq_len), dtype=np.int64)
    ys = np.full((batch_size, seq_len), -100, dtype=np.int64)
    for b in range(batch_size):
        n_needles = rng.choice([1, 2, 4, 8])
        keys = rng.sample(TRAIN_KEYS, n_needles)
        vals = [str(rng.randint(10000, 79999)) for _ in range(n_needles)]
        # Build all query prompts at the end (dense multi-needle supervision!)
        q_order = list(range(n_needles))
        rng.shuffle(q_order)
        q_tokens, q_labels = [], []
        for idx in q_order:
            qp, qv, qs = encode_kv_phrase(tok, rng.choice(QUERY_TEMPLATES_TR), keys[idx], vals[idx])
            q_tokens.extend(qp)
            q_labels.extend([-100] * len(qp))
            q_tokens.extend(qv)
            q_labels.extend(qv)
            q_tokens.extend(qs)
            q_labels.extend([-100] * len(qs))

        need_body = seq_len - len(q_tokens)
        start = rng.randint(0, max(1, len(hay_flat) - need_body - 16))
        hay = hay_flat[start : start + need_body].tolist()
        stores = []
        for k, v in zip(keys, vals):
            sp, sv, ss = encode_kv_phrase(tok, rng.choice(INSERT_TEMPLATES_TR), k, v)
            stores.append(sp + sv + ss)
        tot_st = sum(len(s) for s in stores)
        hay = hay[: max(0, need_body - tot_st)]
        positions = sorted(rng.sample(range(max(1, min(len(hay), max(64, int(len(hay) * 0.90))))), n_needles))
        body, prev = [], 0
        for p, st in zip(positions, stores):
            body.extend(hay[prev:p])
            body.extend(st)
            prev = p
        body.extend(hay[prev:])
        body = body[:need_body]
        full_x = body + q_tokens
        full_y = ([-100] * len(body)) + q_labels
        xs[b, : len(full_x)] = full_x[:seq_len]
        # Shift labels by -1 for next-token CE (target at position t is full_y[t+1])
        ys[b, : len(full_y) - 1] = full_y[1:seq_len]
    return xs, ys


@torch.no_grad()
def greedy_check_value_streaming(model: Scale150MLM, prompt_ids: list[int], val_ids: list[int],
                                 chunk_size: int = 2048) -> bool:
    """Exact greedy multi-token verification of answer `val_ids` via streaming KV cache (works to 131K!)."""
    model.eval()
    states, bank_caches = model.init_streaming_state()
    L_p = len(prompt_ids)
    # Prefill prompt in chunks
    last_logits = None
    for pos in range(0, L_p, chunk_size):
        end = min(L_p, pos + chunk_size)
        inp = torch.tensor(prompt_ids[pos:end], dtype=torch.long, device=DEVICE).unsqueeze(0)
        with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=(DEVICE.type == "cuda")):
            logits = model.forward_streaming_chunk(inp, states, bank_caches, pos_offset=pos)
        last_logits = logits[:, -1, :]

    # Decode len(val_ids) tokens greedily
    cur_pos = L_p
    for expected in val_ids:
        pred = int(last_logits[0].argmax(dim=-1).item())
        if pred != expected:
            del states, bank_caches
            return False
        inp = torch.tensor([[pred]], dtype=torch.long, device=DEVICE)
        with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=(DEVICE.type == "cuda")):
            logits = model.forward_streaming_chunk(inp, states, bank_caches, pos_offset=cur_pos)
        last_logits = logits[:, -1, :]
        cur_pos += 1
    del states, bank_caches
    return True


@torch.no_grad()
def eval_paraphrased_needles_131k(
    model: Scale150MLM,
    tok,
    fw_val: np.ndarray,
    lengths: tuple[int, ...] = (1024, 4096, 16384, 32768, 65536, 131072),
    n_trials_map: dict[int, int] | None = None,
    mqar_lengths: tuple[int, ...] = (4096, 16384),
) -> dict:
    """Zero-OOM Disjoint Paraphrased Single-Needle (1K..131K) & Multi-Needle MQAR (4/8 @ 4K & 16K)."""
    if n_trials_map is None:
        n_trials_map = {1024: 20, 4096: 20, 16384: 20, 32768: 10, 65536: 10, 131072: 5}
    rng = random.Random(SEED + 777)
    single_res = {}
    depths = [10, 30, 50, 70, 90]

    for L in lengths:
        nt = n_trials_map.get(L, 10)
        ok_tot = 0
        by_depth = {str(d): [0, 0] for d in depths}
        for ti in range(nt):
            d_pct = depths[ti % len(depths)]
            k = EVAL_KEYS[(ti * 7 + L) % len(EVAL_KEYS)]
            v = str(rng.randint(80000, 99999))
            sp, sv, ss = encode_kv_phrase(tok, INSERT_TEMPLATE_EV, k, v)
            ins_ids = sp + sv + ss
            qp, qv, _ = encode_kv_phrase(tok, QUERY_TEMPLATE_EV, k, v)

            need_body = L - len(qp) - len(qv)
            start = (ti * 13107 + L * 3) % max(1, len(fw_val) - need_body - 16)
            hay = fw_val[start : start + max(0, need_body - len(ins_ids))].tolist()
            ins_pos = int(len(hay) * (d_pct / 100.0))
            prompt = hay[:ins_pos] + ins_ids + hay[ins_pos:] + qp
            ok = greedy_check_value_streaming(model, prompt, qv)
            ok_tot += int(ok)
            by_depth[str(d_pct)][0] += int(ok)
            by_depth[str(d_pct)][1] += 1
        single_res[str(L)] = {
            "exact_acc_pct": round(100.0 * ok_tot / max(1, nt), 1),
            "n_trials": nt,
            "by_depth_pct": {d: round(100.0 * c[0] / max(1, c[1]), 1) for d, c in by_depth.items()},
        }

    # Multi-Needle MQAR (4 & 8 needles) at 4K & 16K
    mqar_res = {}
    for L_m in mqar_lengths:
        mqar_res[str(L_m)] = {}
        for n_n in (4, 8):
            ok_tot, tot_q = 0, 0
            n_seq = 3  # 3 sequences x n_n queries = 12 or 24 exact queries
            for si in range(n_seq):
                keys = [EVAL_KEYS[(si * 17 + n_n * 31 + j + L_m) % len(EVAL_KEYS)] for j in range(n_n)]
                vals = [str(rng.randint(80000, 99999)) for _ in range(n_n)]
                stores = []
                for k, v in zip(keys, vals):
                    sp, sv, ss = encode_kv_phrase(tok, INSERT_TEMPLATE_EV, k, v)
                    stores.append(sp + sv + ss)
                tot_st = sum(len(s) for s in stores)
                need_hay = max(64, L_m - tot_st - 64)
                start = (si * 9973 + n_n * 4096) % max(1, len(fw_val) - need_hay - 16)
                hay = fw_val[start : start + need_hay].tolist()
                step_p = max(1, int(len(hay) * 0.85) // n_n)
                body, prev = [], 0
                for j, st in enumerate(stores):
                    p = min(len(hay), (j + 1) * step_p)
                    body.extend(hay[prev:p])
                    body.extend(st)
                    prev = p
                body.extend(hay[prev:])
                # Query each needle independently against the same multi-needle haystack!
                for k, v in zip(keys, vals):
                    qp, qv, _ = encode_kv_phrase(tok, QUERY_TEMPLATE_EV, k, v)
                    ok = greedy_check_value_streaming(model, body + qp, qv)
                    ok_tot += int(ok)
                    tot_q += 1
            mqar_res[str(L_m)][f"{n_n}_needles"] = round(100.0 * ok_tot / max(1, tot_q), 1)

    return {"single_needle": single_res, "mqar": mqar_res}


# ---------------------------------------------------------------------------
# 2-Stage Training + Phase 2 SFT Loop (with Auto-Resume Checkpoints!)
# ---------------------------------------------------------------------------
def run_stage(
    arm: str,
    stage_name: str,
    model: Scale150MLM,
    opt: torch.optim.Optimizer,
    opt_pref: torch.optim.Optimizer | None,
    scaler: torch.amp.GradScaler,
    train_mm: np.memmap,
    fw_val: np.ndarray,
    code_val: np.ndarray,
    seq_len: int,
    mb: int,
    ga: int,
    total_tokens: int,
    lr_start: float,
    lr_end: float,
    warmup_steps: int,
    use_ckpt: bool,
    ckpt_path: Path,
    traj: list[dict],
    start_step: int = 0,
    tokens_seen_offset: int = 0,
) -> int:
    model.use_grad_ckpt = use_ckpt
    tok_per_step = mb * ga * seq_len
    n_steps = max(1, total_tokens // tok_per_step)
    n_blks = train_mm.shape[0]
    rng = np.random.default_rng(SEED + (0 if stage_name == "S1_4K" else 1000))
    order = rng.permutation(n_blks)
    cursor = (start_step * mb * ga) % n_blks

    log(f"  [{arm} {stage_name}] steps={start_step}->{n_steps} | L={seq_len} | MB={mb}xGA={ga} ({tok_per_step:,} tok/step) | grad_ckpt={use_ckpt} | lr={lr_start:.1e}->{lr_end:.1e}")
    t0 = time.time()
    tok_since_t0 = 0
    next_eval_tok = ((tokens_seen_offset + start_step * tok_per_step) // EVAL_EVERY_TOKENS + 1) * EVAL_EVERY_TOKENS

    for step in range(start_step + 1, n_steps + 1):
        # Cosine schedule with linear warmup
        if step <= warmup_steps and warmup_steps > 0:
            lr_now = lr_start * (step / float(warmup_steps))
        else:
            prog = (step - warmup_steps) / float(max(1, n_steps - warmup_steps))
            lr_now = lr_end + (lr_start - lr_end) * 0.5 * (1.0 + math.cos(math.pi * prog))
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

        tot_loss = 0.0
        for _ in range(ga):
            if cursor + mb > n_blks:
                order = rng.permutation(n_blks)
                cursor = 0
            idxs = order[cursor : cursor + mb]
            cursor += mb
            batch_np = np.array(train_mm[idxs], dtype=np.int64)
            bx = torch.from_numpy(batch_np).to(DEVICE, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=(DEVICE.type == "cuda")):
                logits = model(bx[:, :-1])
                loss = F.cross_entropy(logits.float().reshape(-1, VOCAB_SIZE), bx[:, 1:].reshape(-1)) / ga
                aux = model.prefetch_aux_loss()
            tot_loss += float(loss.item())
            if USE_SCALER:
                scaler.scale(loss).backward()
                if opt_pref is not None and aux is not None and aux.requires_grad:
                    scaler.scale(aux / ga).backward()
            else:
                loss.backward()
                if opt_pref is not None and aux is not None and aux.requires_grad:
                    (aux / ga).backward()

        if USE_SCALER:
            scaler.unscale_(opt)
            if opt_pref is not None:
                scaler.unscale_(opt_pref)
        main_p, pref_p = model.split_main_and_prefetch_params()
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

        tok_since_t0 += tok_per_step
        tok_total = tokens_seen_offset + step * tok_per_step

        if step % 100 == 0 or step == n_steps:
            tps = tok_since_t0 / max(1e-3, time.time() - t0)
            log(f"  [{arm} {stage_name}] step={step}/{n_steps} ({tok_total/1e6:.1f}M tok) | loss={tot_loss:.3f} | lr={lr_now:.2e} | {tps/1e3:.1f}k tok/s")

        if tok_total >= next_eval_tok or step == n_steps:
            next_eval_tok += EVAL_EVERY_TOKENS
            model.eval_mode = "dense"
            fw_e = eval_streaming_ppl_and_farcopy(model, fw_val, seq_len=4096, n_blks=16)
            cd_e = eval_streaming_ppl_and_farcopy(model, code_val, seq_len=4096, n_blks=16)
            sp = model.sparsity_stats()
            tps = tok_since_t0 / max(1e-3, time.time() - t0)
            log(
                f"  [{arm} {stage_name}] @{tok_total/1e6:5.1f}M | L4K FW={fw_e['ppl']:6.2f} ({fw_e['ppl_head']:.1f}->{fw_e['ppl_tail']:.1f}) "
                f"| Code={cd_e['ppl']:5.2f} | Far(>512)={cd_e['far_copy_gt512_acc_pct']}% | A4_0={sp['ffn_a4_zero_pct']}% | {tps/1e3:.1f}k tok/s"
            )
            traj.append({"stage": stage_name, "tokens_m": round(tok_total / 1e6, 2), "fw_4k": fw_e, "code_4k": cd_e, "sp": sp})

            # Save resumable checkpoint
            CKPT_DIR.mkdir(parents=True, exist_ok=True)
            torch.save({
                "arm": arm,
                "stage": stage_name,
                "step": step,
                "tokens_total": tok_total,
                "model": model.state_dict(),
                "opt": opt.state_dict(),
                "opt_pref": opt_pref.state_dict() if opt_pref is not None else None,
                "traj": traj,
            }, ckpt_path)

    return tokens_seen_offset + n_steps * tok_per_step


def run_phase2_sft(arm: str, model: Scale150MLM, tok, train4k_mm: np.memmap,
                   fw_val: np.ndarray, sft_steps: int = SFT_STEPS) -> dict:
    log(f"  [{arm}] Phase 2 SFT: {sft_steps} steps mixed L=4096 & L=16384 Needle/MQAR (isolated q_prefetch opt)...")
    model.use_grad_ckpt = True
    main_p, pref_p = model.split_main_and_prefetch_params()
    opt = torch.optim.AdamW(main_p, lr=LR * 0.25, betas=(0.9, 0.95), weight_decay=0.01)
    opt_pref = torch.optim.AdamW(pref_p, lr=LR * 0.5, betas=(0.9, 0.95), weight_decay=0.01) if pref_p else None
    scaler = torch.amp.GradScaler("cuda", enabled=USE_SCALER)
    hay_flat = train4k_mm.reshape(-1)
    rng = random.Random(SEED + 999)
    t0 = time.time()

    for step in range(1, sft_steps + 1):
        prog = step / float(sft_steps)
        lr_now = (LR * 0.25) * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = lr_now
        if opt_pref is not None:
            for pg in opt_pref.param_groups:
                pg["lr"] = lr_now * 2.0

        # Alternate 75% L=4096 (GA=4) and 25% L=16384 (GA=2) so induction generalizes cleanly to 16K..131K!
        use_16k = (step % 4 == 0)
        s_len = 16384 if use_16k else 4096
        s_ga = 2 if use_16k else 4

        model.train()
        model.eval_mode = "dense"
        opt.zero_grad(set_to_none=True)
        if opt_pref is not None:
            opt_pref.zero_grad(set_to_none=True)

        tot_ans = 0.0
        for _ in range(s_ga):
            xs_np, ys_np = make_sft_kv_batch(tok, hay_flat, rng, batch_size=1, seq_len=s_len)
            bx = torch.from_numpy(xs_np).to(DEVICE, non_blocking=True)
            by = torch.from_numpy(ys_np).to(DEVICE, non_blocking=True)
            ans_pos = torch.nonzero((by[:, :-1] != -100).any(dim=0), as_tuple=False).squeeze(-1)
            with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=(DEVICE.type == "cuda")):
                logits = model(bx[:, :-1], focus_pos=ans_pos)
                logits_f = logits.float().reshape(-1, VOCAB_SIZE)
                ans_loss = F.cross_entropy(logits_f, by[:, :-1].reshape(-1), ignore_index=-100)
                lm_loss = F.cross_entropy(logits_f, bx[:, 1:].reshape(-1))
                main_loss = (ans_loss + 0.05 * lm_loss) / s_ga
                aux = model.prefetch_aux_loss()
            tot_ans += float(ans_loss.item()) / s_ga
            if USE_SCALER:
                scaler.scale(main_loss).backward()
                if opt_pref is not None and aux is not None and aux.requires_grad:
                    scaler.scale(aux / s_ga).backward()
            else:
                main_loss.backward()
                if opt_pref is not None and aux is not None and aux.requires_grad:
                    (aux / s_ga).backward()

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
            pk = eval_paraphrased_needles_131k(model, tok, fw_val, lengths=(1024, 4096, 16384),
                                               n_trials_map={1024: 10, 4096: 10, 16384: 10}, mqar_lengths=(4096,))
            sn = pk["single_needle"]
            log(
                f"  [{arm} P2-SFT] step={step}/{sft_steps} | ans_loss={tot_ans:.3f} | "
                f"Dense Needle(1K/4K/16K)={sn['1024']['exact_acc_pct']}/{sn['4096']['exact_acc_pct']}/{sn['16384']['exact_acc_pct']}% | "
                f"MQAR4@4K={pk['mqar']['4096']['4_needles']}% ({time.time()-t0:.0f}s)"
            )

    del opt
    if opt_pref is not None:
        del opt_pref

    # Full 1K -> 131K Needle & 4K/16K MQAR eval across all hardware modes!
    modes = ("dense",) if model.is_bf16_baseline else ("dense", "bubble_prefetch", "chunk64_prefill", "chrono_pagebound")
    all_needles = {}
    for md in modes:
        model.eval_mode = md
        pk = eval_paraphrased_needles_131k(model, tok, fw_val)
        sn = pk["single_needle"]
        s_str = "/".join(str(sn[str(L)]["exact_acc_pct"]) for L in (1024, 4096, 16384, 32768, 65536, 131072))
        m4, m16 = pk["mqar"]["4096"], pk["mqar"]["16384"]
        log(
            f"  [{arm} NEEDLE ({md:16s})] 1K/4K/16K/32K/64K/131K={s_str}% | "
            f"MQAR@4K(4/8)={m4['4_needles']}/{m4['8_needles']}% | MQAR@16K(4/8)={m16['4_needles']}/{m16['8_needles']}%"
        )
        all_needles[md] = pk
    model.eval_mode = "dense"
    return all_needles


def train_arm(arm: str, tok, tr4k_mm: np.memmap, tr16k_mm: np.memmap,
              fw_val: np.ndarray, code_val: np.ndarray) -> dict:
    log(f"\n==================== 150M ARM: {arm} ====================")
    set_seed(SEED)
    t_start = time.time()
    model = Scale150MLM(arm).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    main_p, pref_p = model.split_main_and_prefetch_params()
    n_main = sum(p.numel() for p in main_p)
    log(f"  [{arm}] total_params={n_params/1e6:.2f}M (main={n_main/1e6:.2f}M, aux_pref={(n_params-n_main)/1e6:.2f}M)")

    opt = torch.optim.AdamW(main_p, lr=LR, betas=(0.9, 0.95), weight_decay=WEIGHT_DECAY)
    opt_pref = torch.optim.AdamW(pref_p, lr=LR * 1.5, betas=(0.9, 0.95), weight_decay=WEIGHT_DECAY) if pref_p else None
    scaler = torch.amp.GradScaler("cuda", enabled=USE_SCALER)

    ckpt_path = CKPT_DIR / f"ckpt_150m_{arm}.pt"
    traj = []
    s1_start_step = 0
    s2_start_step = 0
    s1_done = False
    tok_offset = 0

    if ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        if opt_pref is not None and ck.get("opt_pref") is not None:
            opt_pref.load_state_dict(ck["opt_pref"])
        traj = ck.get("traj", [])
        if ck["stage"] == "S1_4K":
            s1_start_step = ck["step"]
            s1_n_steps = max(1, STAGE1_TOKENS // (MB_S1 * GA_S1 * SEQ_LEN_S1))
            if s1_start_step >= s1_n_steps:
                s1_done = True
                tok_offset = ck["tokens_total"]
        elif ck["stage"] == "S2_16K":
            s1_done = True
            s2_start_step = ck["step"]
            tok_offset = STAGE1_TOKENS
        log(f"  [{arm}] Resumed from {ckpt_path} (stage={ck['stage']}, step={ck['step']}, tokens={ck['tokens_total']/1e6:.1f}M)")

    # Stage 1: Native L=4096 pretraining (90% of tokens)
    if not s1_done and STAGE1_TOKENS > 0:
        tok_offset = run_stage(
            arm, "S1_4K", model, opt, opt_pref, scaler, tr4k_mm, fw_val, code_val,
            seq_len=SEQ_LEN_S1, mb=MB_S1, ga=GA_S1, total_tokens=STAGE1_TOKENS,
            lr_start=LR, lr_end=LR * 0.2, warmup_steps=200, use_ckpt=GRAD_CKPT_S1,
            ckpt_path=ckpt_path, traj=traj, start_step=s1_start_step, tokens_seen_offset=0,
        )

    # Stage 2: Native L=16,384 long-context extension (10% of tokens, cosine cooldown)
    if STAGE2_TOKENS > 0:
        run_stage(
            arm, "S2_16K", model, opt, opt_pref, scaler, tr16k_mm, fw_val, code_val,
            seq_len=SEQ_LEN_S2, mb=MB_S2, ga=GA_S2, total_tokens=STAGE2_TOKENS,
            lr_start=LR * 0.2, lr_end=LR * 0.025, warmup_steps=20, use_ckpt=GRAD_CKPT_S2,
            ckpt_path=ckpt_path, traj=traj, start_step=s2_start_step, tokens_seen_offset=tok_offset,
        )

    del opt
    if opt_pref is not None:
        del opt_pref
    gc.collect()
    torch.cuda.empty_cache()

    # Final Full-Context PPL & Natural Far-Copy Eval (4K -> 131K across all hardware modes!)
    log(f"  [{arm}] Running FINAL Full-Context Streaming Eval (4K / 8K / 16K / 32K / 64K / 131K)...")
    mode_ppls = {}
    modes = ("dense",) if model.is_bf16_baseline else ("dense", "chrono_pagebound", "chunk64_prefill", "bubble_prefetch")

    for md in modes:
        model.eval_mode = md
        mode_ppls[md] = {}
        if md == "dense":
            eval_grid = [(4096, 32), (8192, 16), (16384, 8), (32768, 4), (65536, 2), (131072, 2)]
        else:
            # Hardware sparse modes: fast matched subset spanning 4K -> 131K!
            eval_grid = [(4096, 16), (16384, 6), (65536, 2), (131072, 1)]
        for L_ev, nb in eval_grid:
            fw_r = eval_streaming_ppl_and_farcopy(model, fw_val, seq_len=L_ev, n_blks=nb)
            cd_r = eval_streaming_ppl_and_farcopy(model, code_val, seq_len=L_ev, n_blks=nb)
            mode_ppls[md][f"l{L_ev//1024}k"] = {"fw": fw_r, "code": cd_r}
            log(
                f"  [{arm} PPL ({md:16s}) L={L_ev:6d}] FW={fw_r['ppl']:6.2f} ({fw_r['ppl_head']}->{fw_r['ppl_tail']}) "
                f"| Code={cd_r['ppl']:5.2f} | Far(>512/>2K/>8K)={cd_r['far_copy_gt512_acc_pct']}/{cd_r['far_copy_gt2048_acc_pct']}/{cd_r['far_copy_gt8192_acc_pct']}%"
            )

    sp = model.sparsity_stats()
    all_needles = run_phase2_sft(arm, model, tok, tr4k_mm, fw_val, sft_steps=SFT_STEPS)
    wall_sec = round(time.time() - t_start, 1)

    out = {
        "arm": arm,
        "params_total": n_params,
        "params_main": n_main,
        "stage1_tokens": STAGE1_TOKENS,
        "stage2_tokens": STAGE2_TOKENS,
        "wall_sec": wall_sec,
        "mode_ppls": mode_ppls,
        "paraphrased_needles_by_mode": all_needles,
        "sparsity": sp,
        "trajectory": traj,
    }
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return out


# ---------------------------------------------------------------------------
# Strict Self-Test & Throughput Benchmark
# ---------------------------------------------------------------------------
def verify_gdn_math() -> None:
    """Prove exact mathematical equivalence of chunkwise parallel WY Gated DeltaNet vs token-by-token recurrence."""
    torch.manual_seed(0)
    B, H, L, K, V = 2, 3, 192, 16, 16
    q = F.normalize(torch.randn(B, H, L, K, device=DEVICE), p=2, dim=-1)
    k = F.normalize(torch.randn(B, H, L, K, device=DEVICE), p=2, dim=-1)
    v = torch.randn(B, H, L, V, device=DEVICE)
    log_g = -F.softplus(torch.randn(B, H, L, device=DEVICE) - 2.0)
    beta = torch.sigmoid(torch.randn(B, H, L, device=DEVICE))
    S0 = torch.randn(B, H, K, V, device=DEVICE) * 0.1

    # Naive exact token-by-token reference
    S = S0.clone()
    outs = []
    for t in range(L):
        g_t = torch.exp(log_g[:, :, t])[:, :, None, None]
        b_t = beta[:, :, t][:, :, None]
        k_t = k[:, :, t]  # [B, H, K]
        v_t = v[:, :, t]  # [B, H, V]
        q_t = q[:, :, t]
        S_dec = g_t * S
        pred = torch.einsum("bhk,bhkv->bhv", k_t, S_dec)
        delta = b_t * (v_t - pred)
        S = S_dec + torch.einsum("bhk,bhv->bhkv", k_t, delta)
        outs.append(torch.einsum("bhk,bhkv->bhv", q_t, S))
    ref_O = torch.stack(outs, dim=2)
    ref_S = S

    # Chunkwise WY parallel (chunk_size=64)
    wy_O, wy_S = gated_deltanet_chunkwise(q, k, v, log_g, beta, chunk_size=64, init_state=S0)
    err_O = (ref_O - wy_O).abs().max().item()
    err_S = (ref_S - wy_S).abs().max().item()
    assert err_O < 1e-4 and err_S < 1e-4, f"GDN WY mismatch: err_O={err_O}, err_S={err_S}"
    log(f"  [math-test] SmoothGDN chunkwise WY vs token-by-token: EXACT! max_err_O={err_O:.2e}, max_err_S={err_S:.2e}")


def self_test() -> None:
    log(f"Running 150M 5-Arm self-test on {DEVICE} (L=512, chunk=256 streaming parity + zero-leak aux + grad_ckpt)...")
    verify_gdn_math()
    for arm in ARMS:
        set_seed(42)
        m = Scale150MLM(arm).to(DEVICE)
        x = torch.randint(0, VOCAB_SIZE, (1, 512), device=DEVICE)

        # 1. Verify forward + grad_ckpt + zero-leak prefetch aux
        m.train()
        m.use_grad_ckpt = True
        y = m(x, focus_pos=torch.tensor([100, 250, 400], device=DEVICE))
        assert torch.isfinite(y).all(), f"Non-finite train output in {arm}"
        main_p, pref_p = m.split_main_and_prefetch_params()
        if pref_p:
            aux = m.prefetch_aux_loss()
            assert aux is not None and aux.requires_grad
            aux.backward()
            for p in main_p:
                assert p.grad is None, f"LEAK: aux_loss touched main param in {arm}!"
            assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in pref_p), f"No pref grad in {arm}!"
            m.zero_grad(set_to_none=True)
        y2 = m(x)
        y2.float().pow(2).mean().backward()
        if pref_p:
            assert all(p.grad is None for p in pref_p), f"LEAK: main loss touched pref_p in {arm}!"
        m.zero_grad(set_to_none=True)

        # 2. Verify exact streaming parity (chunk=256 vs full L=512) & all 4 hardware modes!
        # Check exact math parity with smooth activations (disabling discontinuous INT4 round() boundary flips)
        # AND check finite + close outputs with full INT4 quantization enabled!
        m.eval()
        m.use_grad_ckpt = False
        with torch.no_grad():
            m.eval_mode = "dense"
            global ste_quant_vec
            _orig_ste = ste_quant_vec
            ste_quant_vec = lambda t, bits=4: t
            y_full = m(x).float()
            st, bc = m.init_streaming_state()
            y_c1 = m.forward_streaming_chunk(x[:, :256], st, bc, pos_offset=0).float()
            y_c2 = m.forward_streaming_chunk(x[:, 256:], st, bc, pos_offset=256).float()
            y_stream = torch.cat([y_c1, y_c2], dim=1)
            stream_err = (y_full - y_stream).abs().max().item()
            ste_quant_vec = _orig_ste
            assert stream_err < 1e-3, f"Streaming math mismatch in {arm}: {stream_err}"

            modes = ("dense",) if m.is_bf16_baseline else ("dense", "bubble_prefetch", "chunk64_prefill", "chrono_pagebound")
            for md in modes:
                m.eval_mode = md
                st_m, bc_m = m.init_streaming_state()
                ym1 = m.forward_streaming_chunk(x[:, :256], st_m, bc_m, pos_offset=0)
                ym2 = m.forward_streaming_chunk(x[:, 256:], st_m, bc_m, pos_offset=256)
                assert torch.isfinite(ym1).all() and torch.isfinite(ym2).all(), f"NaN in {arm} mode={md}"

        n_p = sum(p.numel() for p in m.parameters())
        n_m = sum(p.numel() for p in main_p)
        log(f"  [self-test] {arm:40s} | params={n_p/1e6:6.2f}M (main={n_m/1e6:6.2f}M) | stream_err={stream_err:.2e} | ALL OK!")
        del m
        gc.collect()
        torch.cuda.empty_cache()
    log("150M 5-Arm self-test PASSED 100%!")


def benchmark_throughput() -> None:
    log(f"Benchmarking 150M throughput on {torch.cuda.get_device_name(0)} (dtype={AMP_DTYPE})...")
    for arm in ARMS:
        for seq_len, mb, ckpt in [(4096, MB_S1, GRAD_CKPT_S1), (16384, MB_S2, True)]:
            m = Scale150MLM(arm).to(DEVICE)
            m.train()
            m.use_grad_ckpt = ckpt
            x = torch.randint(0, VOCAB_SIZE, (mb, seq_len), device=DEVICE)
            torch.cuda.reset_peak_memory_stats()
            # Warmup 2 steps
            for _ in range(2):
                with torch.amp.autocast("cuda", dtype=AMP_DTYPE):
                    logits = m(x[:, :-1])
                    loss = F.cross_entropy(logits.float().reshape(-1, VOCAB_SIZE), x[:, 1:].reshape(-1))
                loss.backward()
                m.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            t0 = time.time()
            n_it = 4
            for _ in range(n_it):
                with torch.amp.autocast("cuda", dtype=AMP_DTYPE):
                    logits = m(x[:, :-1])
                    loss = F.cross_entropy(logits.float().reshape(-1, VOCAB_SIZE), x[:, 1:].reshape(-1))
                loss.backward()
                m.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            dt = time.time() - t0
            tps = (n_it * mb * seq_len) / dt
            vram_gb = torch.cuda.max_memory_allocated() / 1e9
            log(f"  [bench] {arm:40s} | L={seq_len:5d} MB={mb} ckpt={int(ckpt)} | {tps/1e3:6.1f}k tok/s | peak_vram={vram_gb:5.2f} GB")
            del m
            gc.collect()
            torch.cuda.empty_cache()


def main() -> None:
    if DEVICE.type == "cuda":
        _ = torch.empty(1, device=DEVICE)  # Warm CUDA caching allocator on GB10 unified memory
    if os.environ.get("SCALE150M_SELFTEST") == "1":
        self_test()
        return
    if os.environ.get("SCALE150M_BENCH") == "1":
        benchmark_throughput()
        return

    from tokenizers import Tokenizer
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    log(f"GPU: {gpu_name} | dtype={AMP_DTYPE} | 150M 5-ARM SCALE-UP | S1={STAGE1_TOKENS/1e6:.0f}M@4K + S2={STAGE2_TOKENS/1e6:.0f}M@16K")

    tok = Tokenizer.from_file(str(DATA_DIR / "bpe32k.json"))
    tr4k_mm = np.memmap(DATA_DIR / "train_l4096.bin", dtype=np.uint16, mode="r").reshape(-1, 4096)
    tr16k_mm = np.memmap(DATA_DIR / "train_l16384.bin", dtype=np.uint16, mode="r").reshape(-1, 16384)
    fw_val = np.fromfile(DATA_DIR / "fw_val.bin", dtype=np.uint16)
    code_val = np.fromfile(DATA_DIR / "code_val.bin", dtype=np.uint16)
    log(f"Loaded dataset from {DATA_DIR}: tr4k={tr4k_mm.shape}, tr16k={tr16k_mm.shape}, fw_val={len(fw_val)/1e6:.2f}M, code_val={len(code_val)/1e6:.2f}M")

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    results = {}
    if RESULTS_PATH.exists():
        try:
            results = json.loads(RESULTS_PATH.read_text())
            log(f"Resuming results from {RESULTS_PATH}: already done = {list(results.get('arms', {}).keys())}")
        except Exception:
            results = {}
    results.setdefault("env", {
        "gpu": gpu_name,
        "dtype": str(AMP_DTYPE),
        "stage1_tokens": STAGE1_TOKENS,
        "stage2_tokens": STAGE2_TOKENS,
        "vocab_size": VOCAB_SIZE,
        "n_layers": N_LAYERS,
        "d_model": D_MODEL,
    })
    results.setdefault("arms", {})

    t_all = time.time()
    for arm in ARMS:
        if arm in results["arms"]:
            log(f"Skipping already completed arm: {arm}")
            continue
        results["arms"][arm] = train_arm(arm, tok, tr4k_mm, tr16k_mm, fw_val, code_val)
        RESULTS_PATH.write_text(json.dumps(results, indent=2))
        log(f"Saved results JSON -> {RESULTS_PATH}")

    log(f"\n=== ALL {len(ARMS)} 150M SCALE-UP ARMS DONE in {time.time()-t_all:.1f}s! ===")


if __name__ == "__main__":
    main()
