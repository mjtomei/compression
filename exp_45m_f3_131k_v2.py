#!/usr/bin/env python3
"""
131K On-Die Lossless + Two-Level Page-Bound + Additive Shifted-KV TCAM Shootout (v2)
====================================================================================
100% apples-to-apples with our 7-arm full-context L=4096 / 8K / 16K + 100%-calibrated
Paraphrased Needle & Multi-Needle MQAR benchmark (exp_45m_f3_fullctx_4k.py).

Unified Backbone: F3 = W1.58 Ternary x A4 (INT4 [-7,+7]) + ReLU^2 + SubLN
Model Scale     : ~28M params (6L, d=512, 8H, head_dim=64, d_ff=2048, V=16,384 BPE)
Native Train L  : 4096 tokens (160M tok/arm) + Phase 2 Dense-Supervised Paraphrased Needle/MQAR SFT

3 Arms Designed to Close the Loop on 131K On-Die Quality + Speed:
  1. Unshared_GQA4_Lat128_NoPE_SSMax_Pow2 :
       - 4x ZeroMultGDN (e<=14, g=1.0) + 2x UNSHARED L2/L5 4:1 GQA INT4 Keys + Shared d_lat=128 INT4 V
       - NoPE + SSMax log-length scaling + Shift-Only pow2 Attention (zero exp LUTs!)
       - Dense-trained (ZERO dead-router gradient trap!), evaluated BOTH:
           (a) Dense pow2 scan, AND
           (b) Exact Two-Level (k_min, k_max) Page-Bound (P=32 pages -> Top-16 pages [512 tok] -> Top-16 tok + W=32)
  2. Unshared_TernaryK_Lat128_NoPE_SSMax_Pow2 :
       - Identical to Arm 1 EXCEPT Keys & Queries are TRUE TERNARY {-1, 0, +1}^64 (0 multipliers in Q*K^T!)
       - For ternary keys, (k_min, k_max) IS LITERALLY 1-cycle bitwise-OR page signature (OR(k==+1), OR(k==-1))!
       - Dense-trained, evaluated BOTH Dense AND Exact Two-Level Bitwise-OR Page-Bound (Top-16 pages -> Top-16 tok)!
  3. Additive_ShiftKV_GDNSurprise_TCAM256_Plus_GQA4 :
       - Matt's Additive TCAM architecture: NEVER eliminates the rest of the context!
       - Keeps the FULL Arm 1 lossless compressed INT4 KV backbone intact, PLUS adds a parallel 256-slot
         Shifted-KV (conv_k(t-2..t-1), v_t) + GDN-Surprise (||v_t - S_{t-1} k_t||_1) TCAM attention-focus
         fast lane at L2 & L5!
       - Evaluated BOTH Dense AND under Two-Level Page-Bound (where the additive TCAM directly focuses
         attention on pinned cue->value facts & rescues any page missed by coarse Page-Bound filtering!).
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

RESULTS_PATH = Path(os.environ.get("ARCH131KV2_RESULTS_PATH", "/content/exp_45m_f3_131k_v2_results.json"))
ARMS = [
    "Unshared_GQA4_Lat128_NoPE_SSMax_Pow2",
    "Unshared_TernaryK_Lat128_NoPE_SSMax_Pow2",
    "Additive_ShiftKV_GDNSurprise_TCAM256_Plus_GQA4",
]
if os.environ.get("ARCH131KV2_ARMS"):
    ARMS = [a.strip() for a in os.environ["ARCH131KV2_ARMS"].split(",") if a.strip()]


# ---------------------------------------------------------------------------
# Shift-Only Power-of-2 Attention & SSMax Log-Length Scaling
# ---------------------------------------------------------------------------
def ste_pow2_attention(scores: torch.Tensor) -> torch.Tensor:
    """Hardware-exact shift-only pow2 forward:
      - If (s - max)/ln2 >= -7.5: w = 2^{clamp(round((s - max)/ln2), -7, 0)} (3-bit barrel right-shift!)
      - If (s - max)/ln2 <  -7.5: w = 0.0 (shift >= 8 on INT4/INT8 underflows to EXACT ZERO in hardware!)
    Without zeroing < -7.5, 4095 background tokens x 2^-7 = 32.0 floor noise caps any needle at 3% weight!
    Backward uses smooth softmax STE for clean gradients.
    """
    sf = scores.float()
    p_soft = F.softmax(sf, dim=-1)
    valid = torch.isfinite(sf)
    s_max = sf.masked_fill(~valid, -1e9).amax(dim=-1, keepdim=True)
    diff_log2 = (sf - s_max) * 1.4426950408889634
    active = valid & (diff_log2 >= -7.5)
    exp_int = torch.clamp(torch.round(diff_log2), min=-7.0, max=0.0)
    w_pow2 = torch.where(active, torch.pow(2.0, exp_int), torch.zeros_like(sf))
    p_hard = w_pow2 / w_pow2.sum(dim=-1, keepdim=True).clamp_min(1e-6)
    return p_hard + (p_soft - p_soft.detach())


def ssmax_scale(L: int, alpha_param: torch.Tensor, device) -> torch.Tensor:
    pos = torch.arange(1, L + 1, device=device, dtype=torch.float32)
    log_term = torch.log2(pos.clamp(min=64.0) / 64.0).view(1, 1, L, 1)
    alpha = F.softplus(alpha_param.float()).view(1, -1, 1, 1)
    return 1.0 + alpha * log_term


# ---------------------------------------------------------------------------
# GDN with Zero-Cost Prediction-Error ("Surprise") Export for Additive TCAM
# ---------------------------------------------------------------------------
def gated_deltanet_chunkwise_with_surprise(q, k, v, log_g, beta, chunk_size: int = 128, quant_state_bits: int = 8):
    """Exact same ZeroMultGDN chunkwise recurrence, ALSO returning per-token delta prediction-error
    L1 norm ||v_t - S_{t-1} k_t||_1 (already computed inside u_eff = beta * (v - S k) -> ZERO extra compute!).
    """
    B, H, L, dk = q.shape
    dv = v.shape[-1]
    pad = (chunk_size - (L % chunk_size)) % chunk_size
    if pad:
        q = F.pad(q, (0, 0, 0, pad))
        k = F.pad(k, (0, 0, 0, pad))
        v = F.pad(v, (0, 0, 0, pad))
        log_g = F.pad(log_g, (0, pad))
        beta = F.pad(beta, (0, pad))
    Lp = q.shape[2]
    N = Lp // chunk_size
    C = chunk_size

    q = q.float().view(B, H, N, C, dk)
    k = k.float().view(B, H, N, C, dk)
    v = v.float().view(B, H, N, C, dv)
    lg = log_g.float().view(B, H, N, C)
    bt = beta.float().view(B, H, N, C)

    cum_lg = lg.cumsum(dim=-1)
    tril_strict = torch.tril(torch.ones(C, C, device=q.device, dtype=torch.bool), diagonal=-1)
    tril_inc = torch.tril(torch.ones(C, C, device=q.device, dtype=torch.bool), diagonal=0)
    eye_C = torch.eye(C, device=q.device, dtype=torch.float32)

    diff_lg = (cum_lg.unsqueeze(-1) - cum_lg.unsqueeze(-2)).clamp(min=-30.0, max=0.0)
    decay_mat = torch.exp(diff_lg)
    kk = torch.matmul(k, k.transpose(-1, -2))
    A = eye_C + torch.where(tril_strict, bt.unsqueeze(-1) * decay_mat * kk, torch.zeros_like(kk))
    A_inv = torch.linalg.solve_triangular(A, eye_C.expand_as(A), upper=False, unitriangular=True)

    g_from_start = torch.exp(cum_lg)
    W = torch.matmul(A_inv, (bt * g_from_start).unsqueeze(-1) * k)
    U = torch.matmul(A_inv, bt.unsqueeze(-1) * v)

    k_to_end = k * torch.exp((cum_lg[..., -1:] - cum_lg).clamp(min=-30.0, max=0.0)).unsqueeze(-1)
    q_decay = torch.where(tril_inc, decay_mat, torch.zeros_like(decay_mat))
    qk_local = torch.matmul(q, k.transpose(-1, -2)) * q_decay
    decay_end = torch.exp(cum_lg[..., -1])

    S = torch.zeros(B, H, dv, dk, device=q.device, dtype=torch.float32)
    qmax = float((1 << (quant_state_bits - 1)) - 1) if quant_state_bits > 0 else 0.0
    outs = []
    surprises = []
    for n in range(N):
        w_n, u_n, q_n = W[:, :, n], U[:, :, n], q[:, :, n]
        u_eff = u_n - torch.matmul(w_n, S.transpose(-1, -2))  # beta_t * (v_t - S_{t-1} k_t)
        y_n = torch.matmul(q_n * g_from_start[:, :, n].unsqueeze(-1), S.transpose(-1, -2)) + torch.matmul(qk_local[:, :, n], u_eff)
        outs.append(y_n)
        # Surprise = normalized L1 residual of delta update (detached hardware sideband signal!)
        with torch.no_grad():
            res_l1 = (u_eff.detach().abs().mean(dim=-1) / bt[:, :, n].clamp_min(0.125))  # [B, H, C]
            surprises.append(res_l1)
        S = S * decay_end[:, :, n].unsqueeze(-1).unsqueeze(-1) + torch.matmul(u_eff.transpose(-1, -2), k_to_end[:, :, n])
        if quant_state_bits > 0:
            sc = S.abs().amax(dim=(-1, -2), keepdim=True).clamp_min(1e-5) / qmax
            S_q = torch.clamp(torch.round(S / sc), -qmax, qmax) * sc
            S = S + (S_q - S).detach()

    out = torch.cat(outs, dim=2)[:, :, :L, :]
    surp = torch.cat(surprises, dim=2)[:, :, :L]  # [B, H, L]
    return out, surp


class ZeroMultGDNSurpriseA4(base.ZeroMultGDNLongA4):
    """ZeroMultGDNLongA4 that also caches its per-token delta prediction-error L1 norm (`last_surprise`)."""
    def __init__(self, d_model: int, n_heads: int = 8, head_dim: int = 64, m_active: int = 32, conv_k: int = 4):
        super().__init__(d_model, n_heads, head_dim, m_active, conv_k)
        self.last_surprise = None

    def forward(self, x: torch.Tensor, cos=None, sin=None, input_ids=None, exact_int8_step: bool = False) -> torch.Tensor:
        B, L, D = x.shape
        qkv = F.relu(self.dw_conv(self.qkv_proj(x).transpose(1, 2))[..., :L]).transpose(1, 2)
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, L, self.n_heads, self.head_dim).transpose(1, 2)

        q = base.ste_sparse_ternary_fixed_m(q, m_active=self.m_active)
        k = base.ste_sparse_ternary_fixed_m(k, m_active=self.m_active)
        v = base.ste_quant_vec(v, bits=4)

        g_lin, log_g = base.ste_po2_decay_long(self.g_proj(x).permute(0, 2, 1))
        beta = base.ste_po2_beta_householder(self.beta_proj(x).permute(0, 2, 1))

        if exact_int8_step and not self.training:
            y = base.gated_deltanet_exact_step_int8(q, k, v, g_lin, beta, quant_state_bits=8)
            with torch.no_grad():
                self.last_surprise = (v.float() - y.float()).abs().mean(dim=-1)
        else:
            y, surp = gated_deltanet_chunkwise_with_surprise(q, k, v, log_g, beta, chunk_size=128, quant_state_bits=8)
            self.last_surprise = surp

        y = self.head_norm(y.to(x.dtype)).transpose(1, 2).contiguous().view(B, L, D)
        y = y * base.ste_po2_ogate(self.o_gate(x)).to(x.dtype)
        return self.o_proj(self.subln(y))


# ---------------------------------------------------------------------------
# Unshared 4:1 GQA + d_lat=128 INT4 V + NoPE + SSMax + Shift-Only Pow2 Attention
# Supports BOTH Dense Training/Eval AND Exact Two-Level (k_min, k_max) Page-Bound!
# ---------------------------------------------------------------------------
class UnsharedGQA4NoPESSMaxPow2(nn.Module):
    """Lossless compressed retrieval layer (L2 or L5):
      - 4:1 GQA (2 KV heads x 64 dim) with INT4 OR True Ternary {-1,0,+1} Keys/Queries
      - Shared Low-Rank INT4 Latent V (d_lat = 128 across all 8 heads, up-projected ONCE after pooling!)
      - NoPE + SSMax log-length scaling
      - Shift-Only pow2 Attention (Q-blocked for low VRAM at L=4K..16K, ZERO exp LUTs!)
      - Supports exact inference-time Two-Level (k_min, k_max) Page-Bound filtering (P=32 pages ->
        Top-16 pages [512 tok] -> Top-16 tokens + W=32 local) directly on the SAME trained keys!
    """
    def __init__(self, d_model: int, n_heads: int = 8, n_kv_heads: int = 2, head_dim: int = 64,
                 d_latent: int = 128, ternary_qk: bool = False):
        super().__init__()
        self.n_heads, self.n_kv_heads, self.head_dim, self.d_latent = n_heads, n_kv_heads, head_dim, d_latent
        self.group = n_heads // n_kv_heads
        self.ternary_qk = ternary_qk

        self.q_proj = base.TernaryA4Linear(d_model, n_heads * head_dim, a_bits=4)
        self.k_proj = base.TernaryA4Linear(d_model, n_kv_heads * head_dim, a_bits=4)
        self.v_lat_proj = base.TernaryA4Linear(d_model, d_latent, a_bits=4)
        self.ssmax_alpha = nn.Parameter(torch.full((n_heads,), -1.0))
        self.v_up = base.TernaryA4Linear(d_latent, n_heads * head_dim, a_bits=4)
        self.subln = base.RMSNorm(d_model)
        self.o_proj = base.TernaryA4Linear(d_model, d_model, a_bits=4)

    def _up_project_latent(self, out_lat: torch.Tensor, dtype) -> torch.Tensor:
        B, H, L, _ = out_lat.shape
        w = self.v_up.weight  # [H*hd, d_lat]
        gamma = w.abs().mean(dim=-1, keepdim=True).clamp_min(1e-4)
        w_q = torch.clamp(torch.round(w / gamma), -1.0, 1.0)
        w_ste = (w + (w_q * gamma - w).detach()).view(self.n_heads, self.head_dim, self.d_latent).to(dtype)
        yl = out_lat.to(dtype)
        sc = yl.abs().amax(dim=-1, keepdim=True).clamp_min(1e-4) / 7.0
        yl_ste = yl + (torch.clamp(torch.round(yl / sc), -7.0, 7.0) * sc - yl).detach()
        return torch.einsum("bhld,hkd->blhk", yl_ste, w_ste).contiguous().view(B, L, H * self.head_dim)

    def forward(self, x: torch.Tensor, page_bound_cfg: dict | None = None) -> torch.Tensor:
        B, L, D = x.shape
        q_raw = self.q_proj(x).view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        k_raw = self.k_proj(x).view(B, L, self.n_kv_heads, self.head_dim).transpose(1, 2)

        if self.ternary_qk:
            q = base.ste_ternary_trit(q_raw).float()
            k_kv = base.ste_ternary_trit(k_raw).float()
        else:
            q = q_raw.float()
            k_kv = base.ste_quant_vec(k_raw, bits=4).float()

        v_lat = base.ste_quant_vec(self.v_lat_proj(x), bits=4).float()  # [B, L, d_lat]
        k = k_kv.repeat_interleave(self.group, dim=1)                   # [B, H, L, hd]
        temp = ssmax_scale(L, self.ssmax_alpha, x.device)               # [1, H, L, 1]
        scale = 1.0 / math.sqrt(self.head_dim)

        # --- MODE A: Exact Two-Level (k_min, k_max) Page-Bound Inference! ---
        if page_bound_cfg is not None and not self.training:
            P = page_bound_cfg.get("page_size", 32)
            top_pages = page_bound_cfg.get("top_pages", 16)
            top_k = page_bound_cfg.get("top_k", 16)
            local_w = page_bound_cfg.get("local_w", 32)
            n_full_pages = L // P
            if n_full_pages > 0:
                Lp = n_full_pages * P
                # Exact per-page bounding box [k_min, k_max] (1-cycle min/max comparator; for ternary = exact bitwise OR!)
                k_pages = k[:, :, :Lp, :].view(B, self.n_heads, n_full_pages, P, self.head_dim)
                k_min = k_pages.amin(dim=3)  # [B, H, n_pages, hd]
                k_max = k_pages.amax(dim=3)  # [B, H, n_pages, hd]
            else:
                k_min = k_max = None

            q_blk = 128
            out_lat = torch.empty((B, self.n_heads, L, self.d_latent), device=x.device, dtype=torch.float32)
            for qs in range(0, L, q_blk):
                qe = min(L, qs + q_blk)
                q_len = qe - qs
                q_sub = q[:, :, qs:qe, :]      # [B, H, q_len, hd]
                t_sub = temp[:, :, qs:qe, :]   # [1, H, q_len, 1]

                loc_start = max(0, qs - local_w)
                n_past_pages = loc_start // P
                loc_aligned = n_past_pages * P

                k_loc = k[:, :, loc_aligned:qe, :]
                v_loc = v_lat[:, loc_aligned:qe, :].unsqueeze(1).expand(B, self.n_heads, -1, self.d_latent)
                sim_loc = torch.matmul(q_sub, k_loc.transpose(-1, -2)) * scale * t_sub
                q_pos = torch.arange(qs, qe, device=x.device)
                l_pos = torch.arange(loc_aligned, qe, device=x.device)
                causal_loc = (q_pos[:, None] - l_pos[None, :]) >= 0
                sim_loc = sim_loc.masked_fill(~causal_loc[None, None], float("-inf"))

                if n_past_pages > 0:
                    # Stage 1: Exact mathematical upper bound UB(q, page) = sum_d max(q_d * k_min, q_d * k_max)
                    # Note: max(q*k_min, q*k_max) = relu(q)*k_max + relu(-q)*(-k_min) -> pure matmul!
                    qp = F.relu(q_sub)
                    qn = F.relu(-q_sub)
                    page_ub = torch.matmul(qp, k_max[:, :, :n_past_pages, :].transpose(-1, -2)) - \
                              torch.matmul(qn, k_min[:, :, :n_past_pages, :].transpose(-1, -2))

                    k_p = min(top_pages, n_past_pages)
                    if n_past_pages > k_p:
                        _, top_p_idx = torch.topk(page_ub, k=k_p, dim=-1, sorted=False)  # [B, H, q_len, k_p]
                        offs = torch.arange(P, device=x.device).view(1, 1, 1, 1, P)
                        tok_idx = (top_p_idx.unsqueeze(-1) * P + offs).view(B, self.n_heads, q_len, k_p * P)
                        k_cand = torch.gather(
                            k[:, :, : n_past_pages * P, :], 2,
                            tok_idx.reshape(B, self.n_heads, q_len * k_p * P).unsqueeze(-1).expand(-1, -1, -1, self.head_dim),
                        ).view(B, self.n_heads, q_len, k_p * P, self.head_dim)
                        sim_far = torch.einsum("bhqd,bhqkd->bhqk", q_sub, k_cand) * scale * t_sub
                        n_cand = k_p * P
                        use_gather = True
                    else:
                        L_past = n_past_pages * P
                        sim_far = torch.matmul(q_sub, k[:, :, :L_past, :].transpose(-1, -2)) * scale * t_sub
                        n_cand = L_past
                        use_gather = False

                    if n_cand > top_k:
                        top_s, top_ti = torch.topk(sim_far, k=top_k, dim=-1, sorted=False)
                        real_tok = torch.gather(tok_idx, -1, top_ti) if use_gather else top_ti
                        v_exp = v_lat.unsqueeze(1).expand(B, self.n_heads, L, self.d_latent)
                        v_far = torch.gather(
                            v_exp, 2,
                            real_tok.reshape(B, self.n_heads, q_len * top_k).unsqueeze(-1).expand(-1, -1, -1, self.d_latent),
                        ).view(B, self.n_heads, q_len, top_k, self.d_latent)
                        att = ste_pow2_attention(torch.cat([top_s, sim_loc], dim=-1))
                        out_lat[:, :, qs:qe, :] = torch.einsum("bhqk,bhqkd->bhqd", att[..., :top_k], v_far) + \
                                                  torch.matmul(att[..., top_k:], v_loc)
                    else:
                        v_past = v_lat[:, :n_cand, :].unsqueeze(1).expand(B, self.n_heads, n_cand, self.d_latent)
                        att = ste_pow2_attention(torch.cat([sim_far, sim_loc], dim=-1))
                        out_lat[:, :, qs:qe, :] = torch.matmul(att, torch.cat([v_past, v_loc], dim=2))
                else:
                    att = ste_pow2_attention(sim_loc)
                    out_lat[:, :, qs:qe, :] = torch.matmul(att, v_loc)

            y = self._up_project_latent(out_lat, x.dtype)
            return self.o_proj(self.subln(y))

        # --- MODE B: Dense Q-Blocked Shift-Only Pow2 Attention (Training + Dense Ceiling Eval) ---
        q_blk = 256 if L <= 4096 else 128
        out_lat = torch.empty((B, self.n_heads, L, self.d_latent), device=x.device, dtype=torch.float32)
        for qs in range(0, L, q_blk):
            qe = min(L, qs + q_blk)
            q_sub = q[:, :, qs:qe, :]
            t_sub = temp[:, :, qs:qe, :]
            k_sub = k[:, :, :qe, :]
            v_sub = v_lat[:, :qe, :].unsqueeze(1).expand(B, self.n_heads, qe, self.d_latent)

            sim = torch.matmul(q_sub, k_sub.transpose(-1, -2)) * scale * t_sub
            q_pos = torch.arange(qs, qe, device=x.device)
            k_pos = torch.arange(0, qe, device=x.device)
            causal = (q_pos[:, None] - k_pos[None, :]) >= 0
            att = ste_pow2_attention(sim.masked_fill(~causal[None, None], float("-inf")))
            out_lat[:, :, qs:qe, :] = torch.matmul(att, v_sub)

        y = self._up_project_latent(out_lat, x.dtype)
        return self.o_proj(self.subln(y))


# ---------------------------------------------------------------------------
# Arm 3: Matt's Additive Shifted-KV + GDN-Surprise TCAM_256 Attention-Focus Lane
# (Runs ALONGSIDE Unshared GQA4 Lossless KV — NEVER eliminates the rest of context!)
# ---------------------------------------------------------------------------
class AdditiveShiftKVGDNSurpriseTCAM(nn.Module):
    """Additive 256-slot XNOR-TCAM Fast Lane (Idea #3 + Matt's Additive Focus Concept):
      1. Shifted K-V Binding (Induction Alignment):
         Slot t stores key = 2-tap shifted causal conv over preceding cue tokens (t-2, t-1)
         paired with current value v_t -> binds "omega042 ->" directly to "84921" in ONE slot!
      2. GDN Surprise Write Gate:
         Slot eviction priority combines learned salience + BPE token rarity + upstream GDN
         delta residual ||v_t - S_{t-1} k_t||_1 -> pins ONLY GDN-unmemorizable facts!
      3. Additive Attention Focus (ZERO context elimination):
         Outputs a gated residual added directly onto the lossless compressed KV output
         (so both dense AND Page-Bound modes keep 100% of context AND get pinned fast-lane focus!).
    """
    def __init__(self, d_model: int, n_heads: int = 8, head_dim: int = 64,
                 n_slots: int = 256, top_k: int = 8, n_bos: int = 2):
        super().__init__()
        self.n_heads, self.head_dim = n_heads, head_dim
        self.n_slots, self.top_k, self.n_bos = n_slots, top_k, n_bos

        self.q_proj = base.TernaryA4Linear(d_model, d_model, a_bits=4)
        self.k_proj = base.TernaryA4Linear(d_model, d_model, a_bits=4)
        self.v_proj = base.TernaryA4Linear(d_model, d_model, a_bits=4)
        # Shifted 2-tap causal conv over (t-2, t-1) for Induction-Aligned K-V Binding!
        self.k_shift_conv = nn.Conv1d(d_model, d_model, kernel_size=2, padding=0, groups=d_model)
        self.salience_proj = base.TernaryA4Linear(d_model, n_heads, a_bits=4, bias=True)
        self.rarity_weight = nn.Parameter(torch.full((1, n_heads, 1), 1.0))
        self.surprise_weight = nn.Parameter(torch.full((1, n_heads, 1), 1.5))
        self.focus_gate = nn.Parameter(torch.full((1, 1, d_model), 0.25))
        self.subln = base.RMSNorm(d_model)
        self.o_proj = base.TernaryA4Linear(d_model, d_model, a_bits=4)

    def forward(self, x: torch.Tensor, input_ids=None, gdn_surprise=None) -> torch.Tensor:
        B, L, D = x.shape
        q_t = base.ste_ternary_trit(self.q_proj(x).view(B, L, self.n_heads, self.head_dim).transpose(1, 2)).float()

        # Shifted K-V Binding: k_bound[t] = conv(k_raw[t-2], k_raw[t-1]) paired with v[t]!
        k_raw = self.k_proj(x).transpose(1, 2)                    # [B, D, L]
        k_padded = F.pad(k_raw, (2, 0))[..., : L + 1]             # [B, D, L+1]: positions [t-2, t-1] align to t!
        k_shifted = self.k_shift_conv(k_padded).transpose(1, 2)   # [B, L, D]
        k_t = base.ste_ternary_trit(k_shifted.view(B, L, self.n_heads, self.head_dim).transpose(1, 2)).float()
        v_q = base.ste_quant_vec(self.v_proj(x).view(B, L, self.n_heads, self.head_dim).transpose(1, 2), bits=4).float()

        # Priority = learned salience + BPE rarity + GDN Surprise residual!
        sal = self.salience_proj(x).permute(0, 2, 1).float()  # [B, H, L]
        prio = sal
        if input_ids is not None:
            rarity = torch.log1p(input_ids.float()).unsqueeze(1) / math.log(VOCAB_SIZE + 1.0)
            prio = prio + self.rarity_weight.float() * rarity
        if gdn_surprise is not None:
            # Normalize per-sequence surprise to unit scale for stable routing
            s_norm = gdn_surprise.float() / (gdn_surprise.float().mean(dim=-1, keepdim=True).clamp_min(1e-4))
            prio = prio + self.surprise_weight.float() * s_norm
        if self.n_bos > 0:
            bos_add = torch.zeros_like(prio)
            bos_add[..., : self.n_bos] = 50.0
            prio = prio + bos_add

        scale = 1.0 / math.sqrt(self.head_dim)
        q_blk = 64
        out = torch.zeros((B, self.n_heads, L, self.head_dim), device=x.device, dtype=torch.float32)

        for qs in range(0, L, q_blk):
            qe = min(L, qs + q_blk)
            q_sub = q_t[:, :, qs:qe, :]
            prefix_len = qs
            if prefix_len == 0:
                continue
            with torch.no_grad():
                if prefix_len > self.n_slots:
                    _, cam_idx = torch.topk(prio[:, :, :prefix_len], k=self.n_slots, dim=-1, sorted=False)
                else:
                    cam_idx = None
            if cam_idx is not None:
                idx_exp = cam_idx.unsqueeze(-1).expand(-1, -1, -1, self.head_dim)
                k_cam = k_t[:, :, :prefix_len, :].gather(2, idx_exp)
                v_cam = v_q[:, :, :prefix_len, :].gather(2, idx_exp)
                p_cam = prio[:, :, :prefix_len].gather(2, cam_idx)
            else:
                k_cam = k_t[:, :, :prefix_len, :]
                v_cam = v_q[:, :, :prefix_len, :]
                p_cam = prio[:, :, :prefix_len]

            n_cam = k_cam.shape[2]
            sim_cam = torch.matmul(q_sub, k_cam.transpose(-1, -2)) * scale + 0.1 * p_cam.unsqueeze(2)
            if n_cam > self.top_k:
                with torch.no_grad():
                    _, top_idx = torch.topk(sim_cam.detach(), k=self.top_k, dim=-1, sorted=False)
                    sel = torch.zeros_like(sim_cam, dtype=torch.bool).scatter_(-1, top_idx, True)
                sim_cam = sim_cam.masked_fill(~sel, float("-inf"))
            att = ste_pow2_attention(sim_cam)
            out[:, :, qs:qe, :] = torch.matmul(att, v_cam)

        y = out.to(x.dtype).transpose(1, 2).contiguous().view(B, L, D)
        return self.o_proj(self.subln(y)) * torch.tanh(self.focus_gate).to(x.dtype)


class HybridRetrievalBlock(nn.Module):
    def __init__(self, attn: nn.Module, is_retrieval: bool = False, additive_tcam: nn.Module | None = None):
        super().__init__()
        self.norm1 = base.RMSNorm(D_MODEL)
        self.attn = attn
        self.is_retrieval = is_retrieval
        self.additive_tcam = additive_tcam
        self.norm2 = base.RMSNorm(D_MODEL)
        self.ffn = base.ReLU2SubLNFFN(D_MODEL, D_FF_RELU2)

    def forward(self, x, input_ids=None, gdn_surprise=None, exact_int8_step: bool = False, page_bound_cfg=None):
        h = self.norm1(x)
        if self.is_retrieval:
            y = self.attn(h, page_bound_cfg=page_bound_cfg)
            if self.additive_tcam is not None:
                y = y + self.additive_tcam(h, input_ids=input_ids, gdn_surprise=gdn_surprise)
            x = x + y
        else:
            x = x + self.attn(h, input_ids=input_ids, exact_int8_step=exact_int8_step)
        x = x + self.ffn(self.norm2(x))
        return x


class Arch131KV2LM(nn.Module):
    def __init__(self, arm: str):
        super().__init__()
        self.arm = arm
        self.tok_emb = nn.Embedding(VOCAB_SIZE, D_MODEL)
        blocks = []
        for li in range(N_LAYERS):
            if li in (2, 5):
                if arm == "Unshared_GQA4_Lat128_NoPE_SSMax_Pow2":
                    a = UnsharedGQA4NoPESSMaxPow2(D_MODEL, N_HEADS, n_kv_heads=2, head_dim=HEAD_DIM, d_latent=128, ternary_qk=False)
                    blocks.append(HybridRetrievalBlock(a, is_retrieval=True, additive_tcam=None))
                elif arm == "Unshared_TernaryK_Lat128_NoPE_SSMax_Pow2":
                    a = UnsharedGQA4NoPESSMaxPow2(D_MODEL, N_HEADS, n_kv_heads=2, head_dim=HEAD_DIM, d_latent=128, ternary_qk=True)
                    blocks.append(HybridRetrievalBlock(a, is_retrieval=True, additive_tcam=None))
                elif arm == "Additive_ShiftKV_GDNSurprise_TCAM256_Plus_GQA4":
                    a = UnsharedGQA4NoPESSMaxPow2(D_MODEL, N_HEADS, n_kv_heads=2, head_dim=HEAD_DIM, d_latent=128, ternary_qk=False)
                    tcam = AdditiveShiftKVGDNSurpriseTCAM(D_MODEL, N_HEADS, HEAD_DIM, n_slots=256, top_k=8, n_bos=2)
                    blocks.append(HybridRetrievalBlock(a, is_retrieval=True, additive_tcam=tcam))
                else:
                    raise ValueError(f"Unknown arm: {arm}")
            else:
                a = ZeroMultGDNSurpriseA4(D_MODEL, N_HEADS, HEAD_DIM, m_active=32)
                blocks.append(HybridRetrievalBlock(a, is_retrieval=False))
        self.blocks = nn.ModuleList(blocks)
        self.norm_f = base.RMSNorm(D_MODEL)
        self.lm_head = nn.Linear(D_MODEL, VOCAB_SIZE, bias=False)
        self.lm_head.weight = self.tok_emb.weight
        self.direct_copy = base.DirectLogitCopyBoost2Way4K(D_MODEL, n_slots=4096)
        self.eval_page_bound_cfg = None
        nn.init.normal_(self.tok_emb.weight, std=0.02)

    def forward(self, input_ids: torch.Tensor, exact_int8_step: bool = False) -> torch.Tensor:
        x = self.tok_emb(input_ids)
        last_surp = None
        for blk in self.blocks:
            x = blk(
                x, input_ids=input_ids, gdn_surprise=last_surp,
                exact_int8_step=exact_int8_step, page_bound_cfg=self.eval_page_bound_cfg,
            )
            if not blk.is_retrieval:
                last_surp = blk.attn.last_surprise
        h = self.norm_f(x)
        logits = self.lm_head(h)
        logits = self.direct_copy(logits, h, input_ids)
        return logits

    @torch.no_grad()
    def sparsity_stats(self) -> dict:
        w0 = [m.weight_zero_frac() for m in self.modules() if isinstance(m, base.TernaryA4Linear)]
        ffn0 = [blk.ffn.last_zero_frac for blk in self.blocks]
        return {
            "w_zero_pct": round(100.0 * sum(w0) / max(1, len(w0)), 1),
            "ffn_a4_zero_pct": round(100.0 * sum(ffn0) / max(1, len(ffn0)), 1),
        }


def train_arm(arm: str, tok, train_mm: np.memmap, fw_val: np.ndarray, code_val: np.ndarray) -> dict:
    base.log(f"\n==================== ARM: {arm} ====================")
    base.set_seed(SEED)
    model = Arch131KV2LM(arm).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    base.log(f"  [{arm}] params={n_params/1e6:.2f}M | L={SEQ_LEN} | MB={MICRO_BATCH}xGA={GRAD_ACCUM} ({TOK_PER_STEP:,} tok/step)")

    opt = torch.optim.AdamW(model.parameters(), lr=LR, betas=(0.9, 0.95), weight_decay=WEIGHT_DECAY)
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

        model.train()
        model.eval_page_bound_cfg = None
        opt.zero_grad(set_to_none=True)
        for _ in range(GRAD_ACCUM):
            idxs = rng.integers(0, n_tr_blks, size=MICRO_BATCH)
            bx = torch.from_numpy(np.array(train_mm[idxs], dtype=np.int64)).to(DEVICE, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=(DEVICE.type == "cuda")):
                logits = model(bx[:, :-1])
                loss = F.cross_entropy(logits.float().reshape(-1, VOCAB_SIZE), bx[:, 1:].reshape(-1)) / GRAD_ACCUM
            if USE_SCALER:
                scaler.scale(loss).backward()
            else:
                loss.backward()

        if USE_SCALER:
            scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if USE_SCALER:
            scaler.step(opt)
            scaler.update()
        else:
            opt.step()
        toks_since += TOK_PER_STEP

        if step % 100 == 0 and step % eval_every_steps != 0 and step != total_steps:
            dt_hb = time.time() - t_last
            tok_s_hb = toks_since / max(dt_hb, 1e-6)
            base.log(f"  [{arm}] heartbeat step={step}/{total_steps} ({step*TOK_PER_STEP/1e6:.1f}M tok) | loss={loss.item()*GRAD_ACCUM:.3f} | {tok_s_hb/1000:.1f}k tok/s")

        if step % eval_every_steps == 0 or step == total_steps:
            dt = time.time() - t_last
            tok_s = toks_since / max(dt, 1e-6)
            toks_m = (step * TOK_PER_STEP) / 1e6
            ev_4k = base.eval_ppl_and_farcopy(model, fw_val, code_val, seq_len=4096, max_blks=24)
            pk_quick = base.eval_paraphrased_needles(model, tok, fw_val, lengths=(1024, 4096), n_trials=10)
            sp = model.sparsity_stats()
            base.log(
                f"  [{arm}] @{toks_m:5.1f}M | L4096 FW={ev_4k['fw']['ppl']:6.2f} "
                f"({ev_4k['fw']['ppl_0_512']:.1f}->{ev_4k['fw']['ppl_2048_4096']:.1f}) | "
                f"Code={ev_4k['code']['ppl']:5.2f} | Far(>512)={ev_4k['code']['far_copy_gt512_acc_pct']}% | "
                f"Needle(1K/4K)={pk_quick['single_needle']['1024']['exact_acc_pct']}%/"
                f"{pk_quick['single_needle']['4096']['exact_acc_pct']}% | "
                f"MQAR4={pk_quick['multi_needle_4096']['4_needles']}% | {tok_s/1000:.1f}k tok/s"
            )
            traj.append({"tokens_m": round(toks_m, 2), "l4096": ev_4k, "needle_quick": pk_quick, "sp": sp})
            t_last = time.time()
            toks_since = 0

    # --- Phase 1 Final PPL Eval: BOTH Dense AND Exact Two-Level (k_min, k_max) Page-Bound! ---
    base.log(f"  [{arm}] Running FINAL Full-Context Eval (Dense + Exact Two-Level Page-Bound @ 4K/8K/16K)...")
    model.eval_page_bound_cfg = None
    ev_4k = base.eval_ppl_and_farcopy(model, fw_val, code_val, seq_len=4096, max_blks=64)
    ev_8k = base.eval_ppl_and_farcopy(model, fw_val, code_val, seq_len=8192, max_blks=24)
    ev_16k = base.eval_ppl_and_farcopy(model, fw_val, code_val, seq_len=16384, max_blks=10)
    ev_step_int8 = base.eval_ppl_and_farcopy(model, fw_val, code_val, seq_len=4096, max_blks=4, exact_int8_step=True)

    pb_cfg = {"page_size": 32, "top_pages": 16, "top_k": 16, "local_w": 32}
    model.eval_page_bound_cfg = pb_cfg
    ev_4k_pb = base.eval_ppl_and_farcopy(model, fw_val, code_val, seq_len=4096, max_blks=32)
    ev_16k_pb = base.eval_ppl_and_farcopy(model, fw_val, code_val, seq_len=16384, max_blks=8)
    model.eval_page_bound_cfg = None
    base.log(
        f"  [{arm} PAGE-BOUND PPL (P=32, Top16p->Top16t)] L4K FW={ev_4k_pb['fw']['ppl']} (vs Dense {ev_4k['fw']['ppl']}) | "
        f"L16K FW={ev_16k_pb['fw']['ppl']} (vs Dense {ev_16k['fw']['ppl']})"
    )

    sp = model.sparsity_stats()
    dc_hits = model.direct_copy.last_hits

    # --- Phase 2: Dense-Supervised Paraphrased Needle/MQAR SFT, then Eval BOTH Dense AND Page-Bound! ---
    needles_dense = base.run_phase2_needle_sft(arm, model, tok, train_mm, fw_val, sft_steps=350)
    model.eval_page_bound_cfg = pb_cfg
    needles_pb = base.eval_paraphrased_needles(model, tok, fw_val, lengths=(1024, 2048, 4096, 8192, 16384), n_trials=20)
    model.eval_page_bound_cfg = None

    wall_sec = round(time.time() - t_start, 1)
    sn_d, mn_d = needles_dense["single_needle"], needles_dense["multi_needle_4096"]
    sn_p, mn_p = needles_pb["single_needle"], needles_pb["multi_needle_4096"]

    base.log(
        f"  [{arm} FINAL]\n"
        f"    DENSE     : L4K FW={ev_4k['fw']['ppl']} Code={ev_4k['code']['ppl']} | L8K={ev_8k['fw']['ppl']} L16K={ev_16k['fw']['ppl']} | "
        f"Needle 1K/2K/4K/8K/16K={sn_d['1024']['exact_acc_pct']}/{sn_d['2048']['exact_acc_pct']}/{sn_d['4096']['exact_acc_pct']}/{sn_d['8192']['exact_acc_pct']}/{sn_d['16384']['exact_acc_pct']}% | "
        f"MQAR(4/8)={mn_d['4_needles']}/{mn_d['8_needles']}%\n"
        f"    PAGE-BOUND: L4K FW={ev_4k_pb['fw']['ppl']} L16K={ev_16k_pb['fw']['ppl']} | "
        f"Needle 1K/2K/4K/8K/16K={sn_p['1024']['exact_acc_pct']}/{sn_p['2048']['exact_acc_pct']}/{sn_p['4096']['exact_acc_pct']}/{sn_p['8192']['exact_acc_pct']}/{sn_p['16384']['exact_acc_pct']}% | "
        f"MQAR(4/8)={mn_p['4_needles']}/{mn_p['8_needles']}% ({wall_sec}s)"
    )

    out = {
        "arm": arm,
        "params": n_params,
        "train_seq_len": SEQ_LEN,
        "wall_sec": wall_sec,
        "final_4096": ev_4k,
        "final_8192_streaming": ev_8k,
        "final_16384_streaming": ev_16k,
        "final_4096_pagebound": ev_4k_pb,
        "final_16384_pagebound": ev_16k_pb,
        "paraphrased_needles_dense": needles_dense,
        "paraphrased_needles_pagebound": needles_pb,
        "exact_int8_step_4096": ev_step_int8,
        "sparsity": sp,
        "direct_copy_hits": dc_hits,
        "trajectory": traj,
    }
    del model, opt
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out


def self_test():
    base.log(f"Running self-test on {DEVICE} across all 3 v2 arms (L=768, B=2)...")
    for arm in ARMS:
        m = Arch131KV2LM(arm).to(DEVICE)
        x = torch.randint(0, VOCAB_SIZE, (2, 768), device=DEVICE)
        # 1. Dense fwd+bwd
        m.train()
        m.eval_page_bound_cfg = None
        y = m(x)
        assert y.shape == (2, 768, VOCAB_SIZE) and torch.isfinite(y).all()
        y.float().pow(2).mean().backward()
        # 2. Exact Two-Level (k_min, k_max) Page-Bound eval fwd
        m.eval()
        m.eval_page_bound_cfg = {"page_size": 32, "top_pages": 8, "top_k": 16, "local_w": 32}
        with torch.no_grad():
            y_pb = m(x[:1])
            assert torch.isfinite(y_pb).all()
        base.log(f"  [self-test] {arm}: Dense + Page-Bound OK! params={sum(p.numel() for p in m.parameters())/1e6:.2f}M")
    base.log("All 3 v2 arms self-test PASSED!")


def main():
    if os.environ.get("ARCH131KV2_SELFTEST") == "1":
        self_test()
        return

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    base.log(f"GPU: {gpu_name} | dtype={AMP_DTYPE} | 131K V2 (UNSHARED + PAGE-BOUND + ADDITIVE TCAM) | L={SEQ_LEN}")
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

    base.log(f"\n=== ALL {len(ARMS)} V2 ARMS DONE in {time.time()-t_all:.1f}s! ===")


if __name__ == "__main__":
    main()
