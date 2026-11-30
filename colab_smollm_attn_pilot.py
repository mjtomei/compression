#!/usr/bin/env python3
"""SmolLM2-135M Attention-Swap Distillation Pilot (Teacher vs Hash1Slot_1R1W vs GatedDeltaNet).

Isolates pure attention quality on a real pretrained 135M LLM (HuggingFaceTB/SmolLM2-135M)
before running the full 6-arm unrollable attention shootout (SetAssoc, SharedBank+CL+Gate, LocalXNOR).

Design:
  - Stage 1 (Layerwise Alignment, ~4M tok): Feed exact Teacher hidden states into all 30 student
    attention layers in parallel; minimize variance-normalized MSE against Teacher attention outputs.
  - Stage 2 (End-to-End KL + CE Distillation, ~12M tok): Unfreeze attention (lr=1e-3) + backbone
    (lr=1e-4) under 0.7 * KL(student || teacher) + 0.3 * CE on FineWeb-Edu (75%) + Python Code (25%).
  - Eval Suite:
      1. FineWeb-Edu held-out PPL + Long-Context NLL breakdown (pos 0-128 / 128-512 / 512-1024)
      2. Python Code held-out PPL
      3. LAMBADA (500 examples): exact last-word accuracy & PPL
      4. HellaSwag (500 examples): length-normalized MC accuracy
      5. Passkey / Needle-in-a-Haystack (L=256, 512, 1024; 30 trials each): exact 5-digit retrieval
      6. Exact discrete 1R1W SRAM parity check for Hash1Slot (bit-exact GPU simulation)

Hardware resilience:
  - Supports native bf16 (A100/L4/G4, compute cap >= 8) AND fp16 + GradScaler (T4 fallback).
  - Auto-sizes microbatch from GPU VRAM.
"""
import copy
import gc
import json
import math
import os
import random
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")


def _ensure_pkg(mod: str, pkg: str | None = None):
    try:
        __import__(mod)
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg or mod])


_ensure_pkg("transformers")
_ensure_pkg("datasets")
_ensure_pkg("accelerate")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as ckpt
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.set_float32_matmul_precision("high")
if torch.cuda.is_available():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CAP = torch.cuda.get_device_capability(0) if torch.cuda.is_available() else (0, 0)
GPU_NAME = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
VRAM_GB = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3) if torch.cuda.is_available() else 0.0
USE_BF16 = CAP[0] >= 8
AMP_DTYPE = torch.bfloat16 if USE_BF16 else torch.float16
USE_SCALER = (not USE_BF16) and torch.cuda.is_available()

MODEL_ID = "HuggingFaceTB/SmolLM2-135M"
DEFAULT_OUT = "/content/smollm_attn_pilot_results.json" if Path("/content").exists() else str(Path.cwd() / "smollm_attn_pilot_results.json")
RESULTS_PATH = Path(os.environ.get("RESULTS_PATH", DEFAULT_OUT))

# Pilot budgets (fast ~15-25 min total on T4, ~8-12 min on L4, ~5 min on A100)
SEQ_LEN = 1024
TOKENS_PER_STEP = 16384  # 16 x 1024
STAGE1_STEPS = 200       # 3.3M tokens
STAGE2_STEPS = 500       # 8.2M tokens
if VRAM_GB >= 35:
    MB_S1, MB_S2 = 16, 8
elif VRAM_GB >= 20:
    MB_S1, MB_S2 = 8, 4
else:
    MB_S1, MB_S2 = 4, 2
    if torch.cuda.is_available():
        # Prevent silent Windows/WSL2 WDDM shared-RAM spilling on 10-16 GB GPUs!
        torch.cuda.set_per_process_memory_fraction(0.88)


def log(msg: str):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def ste_pm1(x: torch.Tensor) -> torch.Tensor:
    y_hard = torch.where(x >= 0, torch.ones_like(x), -torch.ones_like(x))
    return y_hard + (torch.tanh(x) - torch.tanh(x).detach())


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)).to(x.dtype) * self.weight


# =============================================================================
# Arm 1: Dense 1-Slot 1R1W Binary-Key Hash SRAM Attention (0 Dynamic Multipliers)
# =============================================================================
class Hash1SlotAttn(nn.Module):
    """Exact O(1) 1-Slot Direct-Mapped 1R1W Inline Binary-Key Hash SRAM + short causal conv.

    Hardware timing per cycle t:
      - Read port : val_past = SRAM[q_addr[t]]   (strictly past s < t; zero RAW hazard!)
      - Write port: SRAM[k_addr[t]] <= v[t]      (committed on clock edge for future tokens)
      - Self term : alpha_self * v[t]            (handles s == t without self-collision on tied keys)
    SRAM cost: n_heads * (2^key_bits) * val_bits bits / layer.
      For SmolLM2-135M (d=576, 9H, key_bits=9, val_bits=32): 9 * 512 * 32b = 18 KB/layer (540 KB total).
    Dynamic multipliers in attention: ZERO (q, k, v in {-1, +1}; exact XNOR address match!).
    """
    def __init__(self, d_model: int, n_heads: int = 9, key_bits: int = 9, val_bits: int = 32, conv_k: int = 4):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.key_bits = key_bits
        self.val_bits = val_bits
        self.n_tied = n_heads // 2  # half tied (exact repeat recall), half untied (associative lookup)

        # Short depthwise causal conv (4-tap shift register, matches Qwen3.5 short conv)
        self.short_conv = nn.Conv1d(d_model, d_model, kernel_size=conv_k, padding=conv_k - 1, groups=d_model)
        self.conv_mix = nn.Parameter(torch.full((1, 1, d_model), 0.25))

        self.q_proj = nn.Linear(d_model, n_heads * key_bits, bias=True)
        self.k_untied_proj = nn.Linear(d_model, (n_heads - self.n_tied) * key_bits, bias=True)
        self.v_proj = nn.Linear(d_model, n_heads * val_bits, bias=False)
        self.v_scale = nn.Parameter(torch.full((1, 1, n_heads, 1), 0.25))
        self.self_scale = nn.Parameter(torch.full((1, 1, n_heads, 1), 0.15))
        self.out_proj = nn.Linear(n_heads * val_bits, d_model, bias=False)

        # Mutable schedule controls updated by training loop
        self.tau = 0.5
        self.null_thresh = 8.6
        self.hard_keys = True
        self.hard_select = False
        self.exact_sram = False
        self.last_bal = None
        self.last_stats = None
        self.return_tuple_len = 2

    def _encode(self, x: torch.Tensor):
        B, L, D = x.shape
        xc = self.short_conv(x.transpose(1, 2))[..., :L].transpose(1, 2)
        h = x + self.conv_mix * F.silu(xc)
        qr = self.q_proj(h).reshape(B, L, self.n_heads, self.key_bits)
        ku = self.k_untied_proj(h).reshape(B, L, self.n_heads - self.n_tied, self.key_bits)
        kr = torch.cat([qr[:, :, :self.n_tied, :], ku], dim=2)
        vr = self.v_proj(h).reshape(B, L, self.n_heads, self.val_bits)

        bal = torch.tanh(kr.float()).mean(dim=(0, 1)).pow(2).mean() + torch.tanh(qr.float()).mean(dim=(0, 1)).pow(2).mean()
        q = ste_pm1(qr) if self.hard_keys else torch.tanh(qr)
        k = ste_pm1(kr) if self.hard_keys else torch.tanh(kr)
        v = ste_pm1(vr)
        return q, k, v, bal

    def _forward_train(self, x: torch.Tensor):
        B, L, _ = x.shape
        q, k, v, bal = self._encode(x)
        self.last_bal = bal

        q_h = q.permute(0, 2, 1, 3)  # [B, H, L, kb]
        k_h = k.permute(0, 2, 1, 3)
        v_h = v.permute(0, 2, 1, 3)

        # Exact integer dot product in [-key_bits, +key_bits]
        sim = torch.matmul(q_h.to(AMP_DTYPE), k_h.to(AMP_DTYPE).transpose(-2, -1)).float()
        pos = torch.arange(L, device=x.device, dtype=torch.float32)
        recency = 1.20 * (pos / max(1, L - 1))
        scores = (sim + recency[None, None, None, :]) / self.tau

        # Strictly causal s < t (matches 1-cycle simultaneous 1R1W hardware!)
        s_idx = torch.arange(L, device=x.device)[None, :]
        t_idx = torch.arange(L, device=x.device)[:, None]
        scores = scores.masked_fill((s_idx >= t_idx)[None, None, :, :], float("-inf"))

        null_logit = torch.full((B, self.n_heads, L, 1), self.null_thresh / self.tau, device=x.device, dtype=torch.float32)
        cat_scores = torch.cat([scores, null_logit], dim=-1)
        attn_soft = torch.softmax(cat_scores, dim=-1)

        if self.hard_select:
            idx_max = cat_scores.argmax(dim=-1, keepdim=True)
            attn_hard = torch.zeros_like(attn_soft).scatter_(-1, idx_max, 1.0)
            attn = attn_hard + (attn_soft - attn_soft.detach())
        else:
            attn = attn_soft

        y_past = torch.matmul(attn[..., :L].to(v_h.dtype), v_h)
        y = y_past * self.v_scale.permute(0, 2, 1, 3).to(v_h.dtype) + v_h * self.self_scale.permute(0, 2, 1, 3).to(v_h.dtype)
        return self.out_proj(y.transpose(1, 2).reshape(B, L, self.n_heads * self.val_bits).to(x.dtype))

    @torch.inference_mode()
    def _forward_exact_sram(self, x: torch.Tensor):
        """100% bit-exact GPU simulation of 1-Slot 1R1W Direct-Mapped SRAM (read s<t, write s=t)."""
        B, L, _ = x.shape
        q, k, v, _ = self._encode(x)
        powers = (1 << torch.arange(self.key_bits, device=x.device, dtype=torch.int32))
        q_addr = ((q > 0).to(torch.int32) * powers).sum(-1).permute(0, 2, 1)  # [B, H, L]
        k_addr = ((k > 0).to(torch.int32) * powers).sum(-1).permute(0, 2, 1)  # [B, H, L]

        # Bit-exact equivalence: most recent s < t where k_addr[s] == q_addr[t]
        s_idx = torch.arange(L, device=x.device, dtype=torch.int32)
        causal = s_idx[None, :] < s_idx[:, None]  # [L, L]
        match = (q_addr.unsqueeze(-1) == k_addr.unsqueeze(-2)) & causal[None, None, :, :]
        # Weight each matching s by (s + 1); argmax picks the LATEST write s < t!
        weighted = match.to(torch.int32) * (s_idx[None, None, None, :] + 1)
        max_w, hit_pos = weighted.max(dim=-1)  # [B, H, L]
        valid = max_w > 0

        v_h = v.permute(0, 2, 1, 3)  # [B, H, L, vb]
        gather_idx = hit_pos.long().unsqueeze(-1).expand(-1, -1, -1, self.val_bits)
        gathered = torch.gather(v_h, dim=2, index=gather_idx)
        y_past = torch.where(valid.unsqueeze(-1), gathered, torch.zeros_like(gathered))
        y = y_past * self.v_scale.permute(0, 2, 1, 3).to(v_h.dtype) + v_h * self.self_scale.permute(0, 2, 1, 3).to(v_h.dtype)

        hit_pct = float(valid[:, :, 1:].float().mean().item() * 100.0) if L > 1 else 0.0
        self.last_stats = {"hit_pct": hit_pct}
        return self.out_proj(y.transpose(1, 2).reshape(B, L, self.n_heads * self.val_bits).to(x.dtype))

    def forward(self, hidden_states: torch.Tensor, *args, **kwargs):
        out = self._forward_exact_sram(hidden_states) if self.exact_sram else self._forward_train(hidden_states)
        if self.return_tuple_len == 2:
            return out, None
        return out, None, None


# =============================================================================
# Arm 2: Gated DeltaNet (Qwen3.5-style O(1) Matrix-State Recurrent Ceiling)
# =============================================================================
def gated_deltanet_recurrent_ref(q, k, v, g, beta):
    """Exact step-by-step reference recurrence for unit-testing chunkwise implementation."""
    # q, k: [B, H, L, dk], v: [B, H, L, dv], g, beta: [B, H, L]
    B, H, L, dk = q.shape
    dv = v.shape[-1]
    S = torch.zeros(B, H, dv, dk, device=q.device, dtype=torch.float32)
    outs = []
    for t in range(L):
        gt = g[:, :, t].float()[..., None, None]
        bt = beta[:, :, t].float()[..., None]
        kt = k[:, :, t].float()
        vt = v[:, :, t].float()
        qt = q[:, :, t].float()
        S_dec = S * gt
        pred = torch.einsum("bhvk,bhk->bhv", S_dec, kt)
        u = bt * (vt - pred)
        S = S_dec + torch.einsum("bhv,bhk->bhvk", u, kt)
        y = torch.einsum("bhvk,bhk->bhv", S, qt)
        outs.append(y)
    return torch.stack(outs, dim=2).to(q.dtype)


def gated_deltanet_chunkwise(q, k, v, log_g, beta, chunk_size: int = 64):
    """Exact chunkwise WY-representation Gated DeltaNet in pure PyTorch (100% Tensor-Core friendly!).

    q, k: [B, H, L, dk] (L2-normalized), v: [B, H, L, dv],
    log_g: [B, H, L] (<= 0, log decay), beta: [B, H, L] in (0, 1).
    """
    B, H, L, dk = q.shape
    dv = v.shape[-1]
    orig_dtype = q.dtype

    pad = (chunk_size - (L % chunk_size)) % chunk_size
    if pad > 0:
        q = F.pad(q, (0, 0, 0, pad))
        k = F.pad(k, (0, 0, 0, pad))
        v = F.pad(v, (0, 0, 0, pad))
        log_g = F.pad(log_g, (0, pad), value=0.0)
        beta = F.pad(beta, (0, pad), value=0.0)

    Lp = q.shape[2]
    N = Lp // chunk_size
    C = chunk_size

    q_c = q.float().reshape(B, H, N, C, dk)
    k_c = k.float().reshape(B, H, N, C, dk)
    v_c = v.float().reshape(B, H, N, C, dv)
    lg_c = log_g.float().reshape(B, H, N, C)
    beta_c = beta.float().reshape(B, H, N, C)

    # Cumulative log decay within each chunk: cum_lg[t] = sum_{r=0}^t log_g[r]
    cum_lg = torch.cumsum(lg_c, dim=-1)  # [B, H, N, C]
    gamma = torch.exp(cum_lg)            # [B, H, N, C]

    # Intra-chunk causal decay matrix D[t, j] = exp(cum_lg[t] - cum_lg[j]) for j <= t else 0
    idx = torch.arange(C, device=q.device)
    tril_inc = idx[:, None] >= idx[None, :]
    tril_strict = idx[:, None] > idx[None, :]
    diff_lg = (cum_lg.unsqueeze(-1) - cum_lg.unsqueeze(-2)).clamp(min=-30.0, max=0.0)
    D_inc = torch.where(tril_inc, torch.exp(diff_lg), torch.zeros_like(diff_lg))
    D_strict = torch.where(tril_strict, torch.exp(diff_lg), torch.zeros_like(diff_lg))

    # Build (I + M) where M[t, j] = beta[t] * D_strict[t, j] * (k[t] . k[j])
    kk = torch.matmul(k_c, k_c.transpose(-1, -2))  # [B, H, N, C, C]
    M = kk * D_strict * beta_c.unsqueeze(-1)
    eye = torch.eye(C, device=q.device, dtype=torch.float32)
    A = eye + M  # unit lower-triangular [B, H, N, C, C]

    # Precompute W = A^{-1} (diag(beta * gamma) K) and U_tilde = A^{-1} (diag(beta) V) in parallel!
    rhs_w = k_c * (beta_c * gamma).unsqueeze(-1)
    rhs_u = v_c * beta_c.unsqueeze(-1)
    # Solve both together in one batched triangular solve!
    rhs_both = torch.cat([rhs_w, rhs_u], dim=-1)
    sol_both = torch.linalg.solve_triangular(A, rhs_both, upper=False, unitriangular=True)
    W = sol_both[..., :dk]       # [B, H, N, C, dk]
    U_tilde = sol_both[..., dk:] # [B, H, N, C, dv]

    # Intra-chunk QK^T * D_inc
    qk_d = torch.matmul(q_c, k_c.transpose(-1, -2)) * D_inc  # [B, H, N, C, C]

    # Pre-scale for inter-chunk recurrence
    q_gamma = q_c * gamma.unsqueeze(-1)
    gamma_last = gamma[..., -1]  # [B, H, N]
    k_to_end = k_c * torch.exp((cum_lg[..., -1:] - cum_lg).clamp(min=-30.0, max=0.0)).unsqueeze(-1)

    # Inter-chunk loop: only N = L / 64 iterations (16 for L=1024)!
    S = torch.zeros(B, H, dv, dk, device=q.device, dtype=torch.float32)
    ys = []
    for ci in range(N):
        ST = S.transpose(-1, -2)  # [B, H, dk, dv]
        U_c = U_tilde[:, :, ci] - torch.matmul(W[:, :, ci], ST)  # [B, H, C, dv]
        Y_c = torch.matmul(q_gamma[:, :, ci], ST) + torch.matmul(qk_d[:, :, ci], U_c)
        ys.append(Y_c)
        S = S * gamma_last[:, :, ci, None, None] + torch.matmul(U_c.transpose(-1, -2), k_to_end[:, :, ci])

    y = torch.cat(ys, dim=2)  # [B, H, Lp, dv]
    return y[:, :, :L, :].to(orig_dtype)


class GatedDeltaNetAttn(nn.Module):
    """Qwen3.5-style Gated DeltaNet O(1) linear matrix-state attention."""
    def __init__(self, d_model: int, n_heads: int = 9, head_dim: int = 64, conv_k: int = 4, chunk_size: int = 64):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.inner = n_heads * head_dim
        self.chunk_size = chunk_size
        self.return_tuple_len = 2

        self.qkv_proj = nn.Linear(d_model, 3 * self.inner, bias=False)
        self.short_conv = nn.Conv1d(3 * self.inner, 3 * self.inner, kernel_size=conv_k, padding=conv_k - 1, groups=3 * self.inner)
        self.g_proj = nn.Linear(d_model, n_heads, bias=True)
        self.beta_proj = nn.Linear(d_model, n_heads, bias=True)
        self.o_gate_proj = nn.Linear(d_model, self.inner, bias=False)
        self.o_norm = RMSNorm(head_dim)
        self.out_proj = nn.Linear(self.inner, d_model, bias=False)

        # Initialize decay gate near ~0.95 (multi-scale horizons across heads) & beta near ~0.3
        with torch.no_grad():
            horizons = torch.exp(torch.linspace(math.log(4.0), math.log(256.0), n_heads))
            g_init = 1.0 - 1.0 / horizons
            self.g_proj.bias.copy_(torch.log(g_init / (1.0 - g_init)))
            self.beta_proj.bias.fill_(-0.8)

    def forward(self, hidden_states: torch.Tensor, *args, **kwargs):
        B, L, _ = hidden_states.shape
        qkv = self.qkv_proj(hidden_states)
        qkv = F.silu(self.short_conv(qkv.transpose(1, 2))[..., :L].transpose(1, 2))
        q, k, v = qkv.chunk(3, dim=-1)

        q = F.normalize(q.reshape(B, L, self.n_heads, self.head_dim).permute(0, 2, 1, 3).float(), dim=-1, eps=1e-6)
        k = F.normalize(k.reshape(B, L, self.n_heads, self.head_dim).permute(0, 2, 1, 3).float(), dim=-1, eps=1e-6)
        v = v.reshape(B, L, self.n_heads, self.head_dim).permute(0, 2, 1, 3)

        log_g = F.logsigmoid(self.g_proj(hidden_states).float()).permute(0, 2, 1)  # [B, H, L]
        beta = torch.sigmoid(self.beta_proj(hidden_states).float()).permute(0, 2, 1)

        y = gated_deltanet_chunkwise(q, k, v, log_g, beta, chunk_size=self.chunk_size)  # [B, H, L, hd]
        y = self.o_norm(y).permute(0, 2, 1, 3).reshape(B, L, self.inner).to(hidden_states.dtype)
        y = y * F.silu(self.o_gate_proj(hidden_states))
        out = self.out_proj(y)
        if self.return_tuple_len == 2:
            return out, None
        return out, None, None


def verify_deltanet_math():
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        torch.manual_seed(0)
        B, H, L, dk, dv = 2, 3, 135, 16, 16
        q = F.normalize(torch.randn(B, H, L, dk, device=DEVICE), dim=-1)
        k = F.normalize(torch.randn(B, H, L, dk, device=DEVICE), dim=-1)
        v = torch.randn(B, H, L, dv, device=DEVICE)
        log_g = F.logsigmoid(torch.randn(B, H, L, device=DEVICE) + 2.0)
        beta = torch.sigmoid(torch.randn(B, H, L, device=DEVICE))
        y_ref = gated_deltanet_recurrent_ref(q, k, v, torch.exp(log_g), beta)
        y_chk = gated_deltanet_chunkwise(q, k, v, log_g, beta, chunk_size=32)
        err = (y_ref - y_chk).abs().max().item()
        assert err < 1e-4, f"DeltaNet chunkwise mismatch: {err}"
        log(f"Verified GatedDeltaNet chunkwise == recurrent exact FP32 (max_err={err:.2e})")
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32


# =============================================================================
# Data Preparation (FineWeb-Edu + Python Code, Pre-Tokenized into RAM Tensors)
# =============================================================================
def collect_token_blocks(tokenizer, n_train_blocks: int, n_val_fw: int = 96, n_val_code: int = 48):
    """Stream FineWeb-Edu (75%) + Python Code (25%) into clean packed [N, SEQ_LEN] uint16/int32 arrays."""
    log("Streaming FineWeb-Edu & Python Code for train + held-out eval...")
    eos = tokenizer.eos_token_id

    def pack_stream(ds_iter, text_fn, target_blocks: int):
        buf = []
        blocks = []
        for ex in ds_iter:
            txt = text_fn(ex)
            if not txt or len(txt) < 200:
                continue
            ids = tokenizer.encode(txt, add_special_tokens=False)
            ids.append(eos)
            buf.extend(ids)
            while len(buf) >= SEQ_LEN:
                blocks.append(buf[:SEQ_LEN])
                buf = buf[SEQ_LEN:]
                if len(blocks) >= target_blocks:
                    return np.asarray(blocks, dtype=np.int32)
        return np.asarray(blocks, dtype=np.int32)

    n_fw_train = int(n_train_blocks * 0.75)
    n_code_train = n_train_blocks - n_fw_train

    fw_ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
    fw_all = pack_stream(fw_ds, lambda ex: ex.get("text", ""), n_fw_train + n_val_fw)
    fw_val = fw_all[:n_val_fw]
    fw_train = fw_all[n_val_fw:]

    # Ungated clean code stream with fallback
    code_all = None
    for ds_name, ds_cfg, col in [
        ("codeparrot/codeparrot-clean-valid", None, "content"),
        ("iamtarun/python_code_instructions_18k_alpaca", None, "output"),
    ]:
        try:
            kwargs = {"split": "train", "streaming": True}
            if ds_cfg:
                ds = load_dataset(ds_name, data_dir=ds_cfg, **kwargs)
            else:
                ds = load_dataset(ds_name, **kwargs)
            code_all = pack_stream(ds, lambda ex, c=col: ex.get(c, ""), n_code_train + n_val_code)
            if len(code_all) >= n_val_code + 100:
                log(f"Loaded code stream from {ds_name} ({len(code_all)} blocks)")
                break
        except Exception as e:
            log(f"Code dataset {ds_name} unavailable ({e}), trying fallback...")

    if code_all is None or len(code_all) < n_val_code + 50:
        log("Falling back to FineWeb-Edu for remaining blocks.")
        code_val = fw_val[:n_val_code]
        train_blocks = fw_train
    else:
        code_val = code_all[:n_val_code]
        code_train = code_all[n_val_code:]
        train_blocks = np.concatenate([fw_train, code_train], axis=0)

    rng = np.random.default_rng(42)
    rng.shuffle(train_blocks)
    log(f"Data ready: train={len(train_blocks)} blocks ({len(train_blocks)*SEQ_LEN/1e6:.1f}M tok), "
        f"val_fw={len(fw_val)}, val_code={len(code_val)}")
    return train_blocks, fw_val, code_val


# =============================================================================
# Evaluation Suite: PPL + Long-Context NLL + LAMBADA + HellaSwag + Passkey
# =============================================================================
@torch.inference_mode()
def eval_ppl_and_positions(model, blocks: np.ndarray, batch_size: int = 8):
    model.eval()
    tot_loss = 0.0
    tot_tok = 0
    pos_sum = torch.zeros(SEQ_LEN - 1, dtype=torch.float64)
    pos_cnt = 0
    for i in range(0, len(blocks), batch_size):
        batch = torch.from_numpy(blocks[i : i + batch_size]).long().to(DEVICE)
        with torch.amp.autocast("cuda", dtype=AMP_DTYPE):
            logits = model(input_ids=batch, use_cache=False).logits
        loss_tok = F.cross_entropy(
            logits[:, :-1, :].float().reshape(-1, logits.size(-1)),
            batch[:, 1:].reshape(-1),
            reduction="none",
        ).reshape(batch.size(0), -1)
        tot_loss += loss_tok.sum().item()
        tot_tok += loss_tok.numel()
        pos_sum += loss_tok.sum(dim=0).cpu().double()
        pos_cnt += batch.size(0)
    mean_nll = tot_loss / max(1, tot_tok)
    pos_nll = pos_sum / max(1, pos_cnt)
    return {
        "ppl": round(math.exp(min(20.0, mean_nll)), 3),
        "nll": round(mean_nll, 4),
        "ppl_pos_0_128": round(math.exp(min(20.0, pos_nll[:128].mean().item())), 3),
        "ppl_pos_128_512": round(math.exp(min(20.0, pos_nll[128:512].mean().item())), 3),
        "ppl_pos_512_1024": round(math.exp(min(20.0, pos_nll[512:].mean().item())), 3),
    }


def load_eval_benchmarks():
    log("Loading LAMBADA (500) & HellaSwag (500) eval subsets...")
    lambada_texts = []
    try:
        ds = load_dataset("EleutherAI/lambada_openai", "en", split="test")
        lambada_texts = [ds[i]["text"] for i in range(min(500, len(ds)))]
    except Exception as e:
        log(f"LAMBADA load failed: {e}")

    hellaswag_items = []
    try:
        ds = load_dataset("Rowan/hellaswag", split="validation")
        for i in range(min(500, len(ds))):
            ex = ds[i]
            hellaswag_items.append({
                "ctx": ex["ctx"],
                "endings": ex["endings"],
                "label": int(ex["label"]),
            })
    except Exception as e:
        log(f"HellaSwag load failed: {e}")

    return lambada_texts, hellaswag_items


@torch.inference_mode()
def eval_lambada(model, tokenizer, texts: list[str], batch_size: int = 16):
    if not texts:
        return None
    model.eval()
    pad_id = tokenizer.eos_token_id or 0
    items = []
    for txt in texts:
        parts = txt.rstrip().rsplit(" ", 1)
        if len(parts) != 2:
            continue
        ctx, last_word = parts[0], " " + parts[1]
        ctx_ids = tokenizer.encode(ctx, add_special_tokens=False)
        tgt_ids = tokenizer.encode(last_word, add_special_tokens=False)
        if not ctx_ids or not tgt_ids or len(ctx_ids) + len(tgt_ids) > SEQ_LEN:
            continue
        items.append((ctx_ids, tgt_ids))

    correct = 0
    tot_nll = 0.0
    for i in range(0, len(items), batch_size):
        chunk = items[i : i + batch_size]
        max_len = max(len(c) + len(t) for c, t in chunk)
        inp = torch.full((len(chunk), max_len), pad_id, dtype=torch.long, device=DEVICE)
        for bi, (c, t) in enumerate(chunk):
            seq = c + t
            inp[bi, : len(seq)] = torch.tensor(seq, dtype=torch.long)
        with torch.amp.autocast("cuda", dtype=AMP_DTYPE):
            logits = model(input_ids=inp, use_cache=False).logits.float()
        for bi, (c, t) in enumerate(chunk):
            start = len(c) - 1
            end = len(c) + len(t) - 1
            pred_logits = logits[bi, start:end]
            tgt_t = torch.tensor(t, dtype=torch.long, device=DEVICE)
            if torch.equal(pred_logits.argmax(dim=-1), tgt_t):
                correct += 1
            tot_nll += F.cross_entropy(pred_logits, tgt_t, reduction="sum").item()
    n_eval = len(items)
    return {
        "acc_pct": round(100.0 * correct / max(1, n_eval), 2),
        "word_ppl": round(math.exp(min(20.0, tot_nll / max(1, n_eval))), 2),
        "n": n_eval,
    }


@torch.inference_mode()
def eval_hellaswag(model, tokenizer, items: list[dict], batch_size: int = 16):
    if not items:
        return None
    model.eval()
    pad_id = tokenizer.eos_token_id or 0
    # Flatten all 4 endings per example into batches for 16x speedup
    flat = []
    for ei, ex in enumerate(items):
        ctx_ids = tokenizer.encode(ex["ctx"], add_special_tokens=False)
        for oi, ending in enumerate(ex["endings"]):
            end_ids = tokenizer.encode(" " + ending, add_special_tokens=False)
            full = (ctx_ids + end_ids)[-SEQ_LEN:]
            n_end = min(len(end_ids), len(full) - 1)
            flat.append((ei, oi, full, n_end, max(1, len(ending))))

    scores_mat = np.full((len(items), 4), -1e9, dtype=np.float64)
    for i in range(0, len(flat), batch_size):
        chunk = flat[i : i + batch_size]
        max_len = max(len(x[2]) for x in chunk)
        inp = torch.full((len(chunk), max_len), pad_id, dtype=torch.long, device=DEVICE)
        for bi, x in enumerate(chunk):
            inp[bi, : len(x[2])] = torch.tensor(x[2], dtype=torch.long)
        with torch.amp.autocast("cuda", dtype=AMP_DTYPE):
            logits = model(input_ids=inp, use_cache=False).logits.float()
        for bi, (ei, oi, full, n_end, char_len) in enumerate(chunk):
            if n_end <= 0:
                continue
            L_ex = len(full)
            lp = F.log_softmax(logits[bi, L_ex - n_end - 1 : L_ex - 1], dim=-1)
            tgt = inp[bi, L_ex - n_end : L_ex]
            tok_lp = lp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
            scores_mat[ei, oi] = tok_lp.sum().item() / char_len

    correct = sum(1 for ei, ex in enumerate(items) if int(np.argmax(scores_mat[ei])) == ex["label"])
    return {"acc_norm_pct": round(100.0 * correct / max(1, len(items)), 2), "n": len(items)}


@torch.inference_mode()
def eval_passkey(model, tokenizer, fw_val: np.ndarray, lengths=(256, 512, 1024), n_trials: int = 25):
    """Exact 5-digit passkey retrieval hidden at varied depths in real FineWeb-Edu haystack."""
    model.eval()
    rng = random.Random(12345)
    haystack_tokens = fw_val.reshape(-1).tolist()
    res = {}
    for L in lengths:
        hits = 0
        depths = [0.1, 0.3, 0.5, 0.7, 0.9]
        for ti in range(n_trials):
            code = f"{rng.randint(10000, 99999)}"
            needle = tokenizer.encode(f"\nThe secret passkey is {code}. Remember the passkey {code}.\n", add_special_tokens=False)
            query = tokenizer.encode("\nWhat is the secret passkey? The secret passkey is ", add_special_tokens=False)
            ans_ids = tokenizer.encode(code, add_special_tokens=False)
            hay_len = L - len(needle) - len(query) - len(ans_ids) - 2
            if hay_len < 20:
                continue
            off = rng.randint(0, max(1, len(haystack_tokens) - hay_len - 1))
            hay = haystack_tokens[off : off + hay_len]
            d_pos = int(hay_len * depths[ti % len(depths)])
            prompt_ids = hay[:d_pos] + needle + hay[d_pos:] + query
            # Greedy generate len(ans_ids) tokens
            cur = list(prompt_ids)
            gen = []
            for _ in range(len(ans_ids)):
                inp = torch.tensor([cur[-SEQ_LEN:]], dtype=torch.long, device=DEVICE)
                with torch.amp.autocast("cuda", dtype=AMP_DTYPE):
                    nxt = int(model(input_ids=inp, use_cache=False).logits[0, -1].argmax().item())
                gen.append(nxt)
                cur.append(nxt)
            if tokenizer.decode(gen).strip().startswith(code):
                hits += 1
        res[f"L{L}_pct"] = round(100.0 * hits / max(1, n_trials), 1)
    return res


def run_full_eval(name: str, model, tokenizer, fw_val, code_val, lambada_texts, hellaswag_items):
    t0 = time.perf_counter()
    log(f"--- Evaluating [{name}] ---")
    fw_res = eval_ppl_and_positions(model, fw_val, batch_size=MB_S1)
    code_res = eval_ppl_and_positions(model, code_val, batch_size=MB_S1)
    lam_res = eval_lambada(model, tokenizer, lambada_texts)
    hs_res = eval_hellaswag(model, tokenizer, hellaswag_items)
    pk_res = eval_passkey(model, tokenizer, fw_val)
    dt = round(time.perf_counter() - t0, 1)
    out = {
        "fineweb": fw_res,
        "code": code_res,
        "lambada": lam_res,
        "hellaswag": hs_res,
        "passkey": pk_res,
        "eval_sec": dt,
    }
    log(f"[{name}] FW_PPL={fw_res['ppl']} (pos:{fw_res['ppl_pos_0_128']}->{fw_res['ppl_pos_512_1024']}) | "
        f"Code_PPL={code_res['ppl']} | LAMBADA={lam_res['acc_pct']}% | HellaSwag={hs_res['acc_norm_pct']}% | "
        f"Passkey={pk_res} ({dt}s)")
    return out


# =============================================================================
# Two-Stage Attention-Swap Distillation Engine
# =============================================================================
def set_hash_schedule(student, tau=0.25, null_thresh=8.6, hard_keys=True, hard_select=False, exact_sram=False):
    for layer in student.model.layers:
        if isinstance(layer.self_attn, Hash1SlotAttn):
            a = layer.self_attn
            a.tau = tau
            a.null_thresh = null_thresh
            a.hard_keys = hard_keys
            a.hard_select = hard_select
            a.exact_sram = exact_sram


def build_student(teacher, arm: str, ret_len: int):
    # Master weights MUST be fp32 for GradScaler (T4 fp16) & clean AdamW updates (A100/L4 bf16)!
    student = copy.deepcopy(teacher).float()
    for p in student.parameters():
        p.requires_grad_(True)
    cfg = teacher.config
    d_model = cfg.hidden_size
    n_heads = cfg.num_attention_heads
    head_dim = d_model // n_heads
    for layer in student.model.layers:
        if arm == "Hash1Slot_1R1W":
            mod = Hash1SlotAttn(d_model=d_model, n_heads=n_heads, key_bits=9, val_bits=32, conv_k=4)
        elif arm == "GatedDeltaNet":
            mod = GatedDeltaNetAttn(d_model=d_model, n_heads=n_heads, head_dim=head_dim, conv_k=4, chunk_size=64)
        else:
            raise ValueError(arm)
        mod.return_tuple_len = ret_len
        layer.self_attn = mod.to(DEVICE, dtype=torch.float32)
    return student


def distill_arm(arm: str, teacher, ret_len: int, train_blocks: np.ndarray):
    log(f"\n==================== TRAINING ARM: {arm} ====================")
    student = build_student(teacher, arm, ret_len)
    n_layers = len(student.model.layers)

    # Capture Teacher pre-attn normalized inputs & exact post-attn outputs via hooks for Stage 1!
    t_in_cache = [None] * n_layers
    t_out_cache = [None] * n_layers
    hooks = []
    pre_hooks = []
    for li, layer in enumerate(teacher.model.layers):
        def _pre(mod, args, kwargs, idx=li):
            if len(args) > 0:
                t_in_cache[idx] = args[0].detach()
            elif "hidden_states" in kwargs:
                t_in_cache[idx] = kwargs["hidden_states"].detach()
        def _post(mod, inp, out, idx=li):
            t_out_cache[idx] = (out[0] if isinstance(out, tuple) else out).detach()
        pre_hooks.append(layer.self_attn.register_forward_pre_hook(_pre, with_kwargs=True))
        hooks.append(layer.self_attn.register_forward_hook(_post))

    # --- STAGE 1: Parallel Layerwise Attention Output Matching (Per-Layer Backward -> 30x Lower VRAM!) ---
    attn_params = [p for layer in student.model.layers for p in layer.self_attn.parameters()]
    opt1 = torch.optim.AdamW(attn_params, lr=2.5e-3, weight_decay=0.01, fused=torch.cuda.is_available())
    sched1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=STAGE1_STEPS, eta_min=3e-4)
    scaler1 = torch.amp.GradScaler("cuda", enabled=USE_SCALER)
    grad_accum1 = max(1, TOKENS_PER_STEP // (MB_S1 * SEQ_LEN))

    rng = np.random.default_rng(1001)
    t_s1 = time.perf_counter()
    s1_losses = []
    student.train()
    for step in range(1, STAGE1_STEPS + 1):
        frac = (step - 1) / max(1, STAGE1_STEPS - 1)
        if arm == "Hash1Slot_1R1W":
            set_hash_schedule(
                student,
                tau=0.90 * ((0.25 / 0.90) ** frac),
                null_thresh=-1.0 + 9.6 * min(1.0, frac / 0.6),
                hard_keys=(step > 30),
                hard_select=False,
                exact_sram=False,
            )
        opt1.zero_grad(set_to_none=True)
        step_mse = 0.0
        for _ in range(grad_accum1):
            idx = rng.integers(0, len(train_blocks), size=MB_S1)
            batch = torch.from_numpy(train_blocks[idx]).long().to(DEVICE, non_blocking=True)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=AMP_DTYPE):
                teacher(input_ids=batch, use_cache=False)

            # Backward one layer at a time: all 30 attention layers are independent in Stage 1,
            # so freeing each layer's graph immediately cuts peak VRAM by 30x (no WDDM spill)!
            for li in range(n_layers):
                hin = t_in_cache[li]
                tout = t_out_cache[li].float()
                t_in_cache[li] = None
                t_out_cache[li] = None
                with torch.amp.autocast("cuda", dtype=AMP_DTYPE):
                    sout = student.model.layers[li].self_attn(hin)[0].float()
                    var = tout.pow(2).mean().clamp_min(1e-4)
                    lmse = F.mse_loss(sout, tout) / var
                    lbal = (
                        student.model.layers[li].self_attn.last_bal
                        if (arm == "Hash1Slot_1R1W" and student.model.layers[li].self_attn.last_bal is not None)
                        else 0.0
                    )
                    lloss = (lmse + 0.03 * lbal) / (n_layers * grad_accum1)
                scaler1.scale(lloss).backward()
                step_mse += lmse.item() / (n_layers * grad_accum1)

        scaler1.unscale_(opt1)
        torch.nn.utils.clip_grad_norm_(attn_params, 1.0)
        scaler1.step(opt1)
        scaler1.update()
        sched1.step()
        s1_losses.append(step_mse)
        if step in (1, 50, 100, 150, STAGE1_STEPS):
            tok_s = (step * TOKENS_PER_STEP) / max(1e-3, time.perf_counter() - t_s1)
            log(f"  [{arm} S1] step {step:3d}/{STAGE1_STEPS} | norm_mse={step_mse:.4f} | {tok_s/1000:.1f}k tok/s")

    for h in hooks + pre_hooks:
        h.remove()
    t_in_cache.clear(); t_out_cache.clear()
    del opt1, sched1, scaler1
    gc.collect(); torch.cuda.empty_cache()
    s1_sec = round(time.perf_counter() - t_s1, 1)

    # --- STAGE 2: End-to-End KL + CE Distillation ---
    student.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    attn_ids = {id(p) for p in attn_params}
    other_params = [p for p in student.parameters() if id(p) not in attn_ids]
    opt2 = torch.optim.AdamW([
        {"params": attn_params, "lr": 1.0e-3},
        {"params": other_params, "lr": 1.0e-4},
    ], weight_decay=0.01, fused=torch.cuda.is_available())
    sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=STAGE2_STEPS, eta_min=5e-5)
    scaler2 = torch.amp.GradScaler("cuda", enabled=USE_SCALER)
    grad_accum2 = max(1, TOKENS_PER_STEP // (MB_S2 * SEQ_LEN))

    t_s2 = time.perf_counter()
    s2_kl, s2_ce = [], []
    for step in range(1, STAGE2_STEPS + 1):
        frac = (step - 1) / max(1, STAGE2_STEPS - 1)
        if arm == "Hash1Slot_1R1W":
            set_hash_schedule(
                student,
                tau=0.35 * ((0.10 / 0.35) ** frac),
                null_thresh=8.6,
                hard_keys=True,
                hard_select=(frac > 0.45),
                exact_sram=False,
            )
        opt2.zero_grad(set_to_none=True)
        kl_v = ce_v = 0.0
        for _ in range(grad_accum2):
            idx = rng.integers(0, len(train_blocks), size=MB_S2)
            batch = torch.from_numpy(train_blocks[idx]).long().to(DEVICE, non_blocking=True)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=AMP_DTYPE):
                t_logits = teacher(input_ids=batch, use_cache=False).logits[:, :-1, :]

            with torch.amp.autocast("cuda", dtype=AMP_DTYPE):
                s_logits = student(input_ids=batch, use_cache=False).logits[:, :-1, :]
                V = s_logits.size(-1)
                s_flat = s_logits.reshape(-1, V)
                t_flat = t_logits.reshape(-1, V)
                y_flat = batch[:, 1:].reshape(-1)
                # Chunked float32 KL + CE to avoid allocating giant [B*L, 49152] fp32 tensors!
                n_tok = s_flat.size(0)
                c_sz = 1024
                ce_acc = 0.0
                kl_acc = 0.0
                for c0 in range(0, n_tok, c_sz):
                    c1 = min(n_tok, c0 + c_sz)
                    w = (c1 - c0) / n_tok
                    sf = s_flat[c0:c1].float()
                    tf = t_flat[c0:c1].float()
                    ce_acc = ce_acc + w * F.cross_entropy(sf, y_flat[c0:c1])
                    kl_acc = kl_acc + w * F.kl_div(F.log_softmax(sf, dim=-1), F.softmax(tf, dim=-1), reduction="batchmean")
                ce = ce_acc
                kl = kl_acc
                loss = (0.7 * kl + 0.3 * ce) / grad_accum2
            scaler2.scale(loss).backward()
            kl_v += kl.item() / grad_accum2
            ce_v += ce.item() / grad_accum2

        scaler2.unscale_(opt2)
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        scaler2.step(opt2)
        scaler2.update()
        sched2.step()
        s2_kl.append(kl_v); s2_ce.append(ce_v)
        if step in (1, 50, 100, 200, 300, 400, STAGE2_STEPS):
            tok_s = (step * TOKENS_PER_STEP) / max(1e-3, time.perf_counter() - t_s2)
            log(f"  [{arm} S2] step {step:3d}/{STAGE2_STEPS} | kl={kl_v:.4f} ce={ce_v:.4f} (ppl={math.exp(min(15, ce_v)):.2f}) | {tok_s/1000:.1f}k tok/s")

    student.gradient_checkpointing_disable()
    s2_sec = round(time.perf_counter() - t_s2, 1)
    train_meta = {
        "stage1_tokens": STAGE1_STEPS * TOKENS_PER_STEP,
        "stage2_tokens": STAGE2_STEPS * TOKENS_PER_STEP,
        "stage1_sec": s1_sec,
        "stage2_sec": s2_sec,
        "s1_mse_start": round(s1_losses[0], 4),
        "s1_mse_end": round(s1_losses[-1], 4),
        "s2_kl_end": round(float(np.mean(s2_kl[-20:])), 4),
        "s2_ce_end": round(float(np.mean(s2_ce[-20:])), 4),
        "s2_tok_per_sec": round((STAGE2_STEPS * TOKENS_PER_STEP) / max(1e-3, s2_sec), 1),
    }
    return student, train_meta


def main():
    t_all = time.perf_counter()
    log(f"GPU: {GPU_NAME} ({VRAM_GB:.1f} GB) | cap={CAP} | dtype={AMP_DTYPE} | MB_S1={MB_S1}, MB_S2={MB_S2}")
    verify_deltanet_math()

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    teacher = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=AMP_DTYPE).to(DEVICE)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    # Dynamically probe exact self_attn return tuple length for this transformers version
    with torch.no_grad():
        dummy = torch.zeros((1, 8), dtype=torch.long, device=DEVICE)
        probe_out = {}
        def _probe(mod, inp, out):
            probe_out["len"] = len(out) if isinstance(out, tuple) else 1
        h = teacher.model.layers[0].self_attn.register_forward_hook(_probe)
        teacher(input_ids=dummy, use_cache=False)
        h.remove()
        ret_len = probe_out.get("len", 2)
    log(f"Loaded {MODEL_ID} ({sum(p.numel() for p in teacher.parameters())/1e6:.1f}M params, self_attn tuple_len={ret_len})")

    # Stream enough unique blocks for both stages (~16.5M tokens -> 16,500 blocks of 1024; cap at 6,000 blocks = 6.1M unique tokens to stream in <30s!)
    train_blocks, fw_val, code_val = collect_token_blocks(tokenizer, n_train_blocks=6000, n_val_fw=96, n_val_code=48)
    lambada_texts, hellaswag_items = load_eval_benchmarks()

    results = {
        "env": {"gpu": GPU_NAME, "vram_gb": round(VRAM_GB, 1), "dtype": str(AMP_DTYPE), "model": MODEL_ID},
        "arms": {},
    }

    # 1. Teacher Upper-Bound Eval
    results["arms"]["Teacher_SmolLM2_135M"] = {
        "eval": run_full_eval("Teacher_SmolLM2_135M", teacher, tokenizer, fw_val, code_val, lambada_texts, hellaswag_items),
        "hw": {"sram_kb": "KV_cache_O(L)", "dyn_mults": "O(L)"},
    }
    RESULTS_PATH.write_text(json.dumps(results, indent=2))

    # 2. Arm 1: Hash1Slot_1R1W (Current 0-Dyn-Mult Baseline)
    s_hash, meta_hash = distill_arm("Hash1Slot_1R1W", teacher, ret_len, train_blocks)
    set_hash_schedule(s_hash, tau=0.10, null_thresh=8.6, hard_keys=True, hard_select=True, exact_sram=False)
    eval_hash_soft = run_full_eval("Hash1Slot_1R1W_STE", s_hash, tokenizer, fw_val, code_val, lambada_texts, hellaswag_items)
    set_hash_schedule(s_hash, tau=0.10, null_thresh=8.6, hard_keys=True, hard_select=True, exact_sram=True)
    eval_hash_sram = run_full_eval("Hash1Slot_1R1W_EXACT_SRAM", s_hash, tokenizer, fw_val, code_val, lambada_texts, hellaswag_items)
    avg_hit = round(float(np.mean([l.self_attn.last_stats["hit_pct"] for l in s_hash.model.layers if l.self_attn.last_stats])), 1)
    results["arms"]["Hash1Slot_1R1W"] = {
        "train": meta_hash,
        "eval_ste": eval_hash_soft,
        "eval_exact_sram": eval_hash_sram,
        "hw": {"sram_kb": 540.0, "dyn_mults": 0, "avg_hit_pct": avg_hit},
    }
    RESULTS_PATH.write_text(json.dumps(results, indent=2))
    del s_hash
    gc.collect(); torch.cuda.empty_cache()

    # 3. Arm 2: GatedDeltaNet (Qwen3.5-style O(1) Matrix-State Ceiling)
    s_dn, meta_dn = distill_arm("GatedDeltaNet", teacher, ret_len, train_blocks)
    eval_dn = run_full_eval("GatedDeltaNet", s_dn, tokenizer, fw_val, code_val, lambada_texts, hellaswag_items)
    results["arms"]["GatedDeltaNet"] = {
        "train": meta_dn,
        "eval": eval_dn,
        "hw": {"sram_kb": round(30 * 9 * 64 * 64 * 2 / 1024, 1), "dyn_mults": "O(d_k*d_v)/tok"},
    }
    results["total_wall_sec"] = round(time.perf_counter() - t_all, 1)
    RESULTS_PATH.write_text(json.dumps(results, indent=2))
    log(f"\n=== ALL DONE in {results['total_wall_sec']}s! Saved to {RESULTS_PATH} ===")


if __name__ == "__main__":
    main()
