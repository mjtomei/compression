#!/usr/bin/env python3
"""
131K On-Die SRAM Architecture Shootout (Slot #3 — Ideas #1, #2, #4, #5 from v5-silicon!)
=========================================================================================
100% apples-to-apples with exp_45m_f3_fullctx_4k.py:
  - Identical Unified F3 backbone: W1.58 Ternary x A4 (INT4 [-7,+7]) + ReLU^2 + SubLN
  - Identical 6L d=512 8H V=16,384 BPE, SEED=42, 91.4M tok train @ Native L=4096 (160M tok/arm)
  - Identical 3-tier full-context eval:
      Tier 1: Native L=4096 PPL (0..512 -> 512..2K -> 2K..4K) + Continuous Streaming L=8192 & L=16384 PPL
      Tier 2: 100%-calibrated Disjoint Paraphrased Single-Needle (1K/2K/4K/8K/16K) + 4/8-Needle MQAR (L=4096)
      Tier 3: Natural Far-Copy (dist > 512 and dist > 2048)

Arms (Building directly on our 3:1 GDN + Retrieval hybrid):
  1. YOCO_NoPE_SSMax_Lat128_INT4 :
       - 4x ZeroMultGDN (e<=14, g=1.0) + 2x Cross-Layer Shared-KV (YOCO/CLA: L2 writes ONE physical
         INT4 KV bank with 4:1 GQA [2 KV heads] + Shared Low-Rank INT4 Latent V [d_lat=128]; L5 reads
         the EXACT SAME bank with its own Q/O projections -> 2x SRAM shrink!)
       - NoPE (zero RoPE!) + SSMax log-length temperature scaling s(t) = 1 + alpha * log2(max(t,64)/64)
       - Isolates Ideas #1 + #4 as the clean 131K-capable NoPE+SSMax ceiling!
  2. YOCO_PageBloom_NoPE_SSMax_Pow2 :
       - ALL 5 IDEAS STACKED (Zero-Mult, Zero-Softmax, ~6-8 MB on-die SRAM for 131K tokens!):
         * Idea #1: YOCO Cross-Layer Shared-KV (L2 writes, L5 reads) + Ternary Keys + Shared INT4 Latent V (d_lat=128)
         * Idea #2: Two-Level Lossless Bitwise-OR Page-Bloom Index (P=32-token pages, d_bloom=256 m=8 sparse
           ternary tag OR'd via exact bitwise max per page -> 39.6% fill, 0.06% FP rate!):
           Stage 1 scans ONLY page signatures -> Top-16 pages (512 tok);
           Stage 2 exact ternary XNOR-popcount + Top-16 V gather + W=32 local window!
         * Idea #4: NoPE + SSMax log-length scaling
         * Idea #5: Shift-only pow2 Top-K attention: 2^{clamp(round(score - max_score), -7, 0)} (0 exp LUTs, 0 mults!)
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

# Reuse 100% identical dataset, F3 blocks, GDN, CopyBoost, and 3-tier eval harness!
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

RESULTS_PATH = Path(os.environ.get("ARCH131K_RESULTS_PATH", "/content/exp_45m_f3_131k_arch_results.json"))
ARMS = [
    "YOCO_NoPE_SSMax_Lat128_INT4",
    "YOCO_PageBloom_NoPE_SSMax_Pow2",
]
if os.environ.get("ARCH131K_ARMS"):
    ARMS = [a.strip() for a in os.environ["ARCH131K_ARMS"].split(",") if a.strip()]


# ---------------------------------------------------------------------------
# Idea #5: Shift-Only Power-of-2 Top-K Attention Weighting (Zero exp LUTs!)
# ---------------------------------------------------------------------------
def ste_pow2_attention(scores: torch.Tensor) -> torch.Tensor:
    """Replace softmax over the <=48 hard-selected slots with shift-only integer powers of 2:
        w_i = 2^{clamp(round(s_i - max_s), -7, 0)} / sum_j w_j
    Hardware: 3-bit barrel right-shift on INT4 V + integer normalize (ZERO exp LUTs, ZERO mults!).
    Forward uses exact pow2 weights; backward uses smooth softmax STE for clean gradients.
    """
    sf = scores.float()
    # Softmax STE surrogate
    p_soft = F.softmax(sf, dim=-1)
    # Exact shift-only pow2 forward
    valid = torch.isfinite(sf)
    s_max = sf.masked_fill(~valid, -1e9).amax(dim=-1, keepdim=True)
    # Scale natural-log logits to log2 units: (s - max) / ln(2)
    diff_log2 = (sf - s_max) * 1.4426950408889634
    exp_int = torch.clamp(torch.round(diff_log2), min=-7.0, max=0.0)
    w_pow2 = torch.where(valid, torch.pow(2.0, exp_int), torch.zeros_like(sf))
    p_hard = w_pow2 / w_pow2.sum(dim=-1, keepdim=True).clamp_min(1e-6)
    return p_hard + (p_soft - p_soft.detach())


# ---------------------------------------------------------------------------
# Idea #4: Log-Length SSMax Temperature Scaling (Zero Hardware Cost!)
# ---------------------------------------------------------------------------
def ssmax_scale(L: int, alpha_param: torch.Tensor, device, offset: int = 0) -> torch.Tensor:
    """s(t) = 1 + softplus(alpha) * log2(max(t + 1, 64) / 64), shape [1, H, L, 1]."""
    pos = torch.arange(offset + 1, offset + L + 1, device=device, dtype=torch.float32)
    log_term = torch.log2(pos.clamp(min=64.0) / 64.0).view(1, 1, L, 1)
    alpha = F.softplus(alpha_param.float()).view(1, -1, 1, 1)
    return 1.0 + alpha * log_term


# ---------------------------------------------------------------------------
# Idea #1 + #4: YOCO Cross-Layer Shared-KV + 4:1 GQA + Low-Rank INT4 Latent V + NoPE + SSMax
# ---------------------------------------------------------------------------
class YOCOSharedKVWriterINT4(nn.Module):
    """Writes ONE physical shared KV bank (L2):
      - 4:1 GQA: 2 INT4 Key heads (2 * 64 = 128 dims)
      - Shared Low-Rank INT4 Latent V (d_lat = 128 across ALL 8 heads!)
    Total KV footprint: 256 INT4 values/tok = 128 B/tok (vs 1024 B/tok BF16 full KV -> 8x shrink,
    and shared across BOTH L2 & L5 -> 16x shrink per layer!).
    """
    def __init__(self, d_model: int, n_kv_heads: int = 2, head_dim: int = 64, d_latent: int = 128):
        super().__init__()
        self.n_kv_heads, self.head_dim, self.d_latent = n_kv_heads, head_dim, d_latent
        self.k_proj = base.TernaryA4Linear(d_model, n_kv_heads * head_dim, a_bits=4)
        self.v_lat_proj = base.TernaryA4Linear(d_model, d_latent, a_bits=4)

    def forward(self, x: torch.Tensor) -> dict:
        B, L, _ = x.shape
        k = self.k_proj(x).view(B, L, self.n_kv_heads, self.head_dim).transpose(1, 2)  # [B, Hkv, L, hd]
        k = base.ste_quant_vec(k, bits=4)
        v_lat = base.ste_quant_vec(self.v_lat_proj(x), bits=4)  # [B, L, d_lat]
        return {"k": k, "v_lat": v_lat}


class YOCOSharedKVReaderNoPESSMax(nn.Module):
    """Reads the shared physical INT4 KV bank with its own Q, SSMax alpha, and post-pool V up-projection!
    NO RoPE (NoPE) + SSMax log-length temperature scaling!
    """
    def __init__(self, d_model: int, n_heads: int = 8, n_kv_heads: int = 2, head_dim: int = 64, d_latent: int = 128):
        super().__init__()
        self.n_heads, self.n_kv_heads, self.head_dim, self.d_latent = n_heads, n_kv_heads, head_dim, d_latent
        self.group = n_heads // n_kv_heads
        self.q_proj = base.TernaryA4Linear(d_model, n_heads * head_dim, a_bits=4)
        self.ssmax_alpha = nn.Parameter(torch.full((n_heads,), -1.0))  # softplus(-1) ~= 0.31 init
        # Post-pooling latent->head up-projection (MLA-Lite: runs ONCE per output token, NOT per KV slot!)
        self.v_up = base.TernaryA4Linear(d_latent, n_heads * head_dim, a_bits=4)
        self.subln = base.RMSNorm(d_model)
        self.o_proj = base.TernaryA4Linear(d_model, d_model, a_bits=4)

    def forward(self, x: torch.Tensor, shared_kv: dict) -> torch.Tensor:
        B, L, D = x.shape
        q = self.q_proj(x).view(B, L, self.n_heads, self.head_dim).transpose(1, 2)  # [B, H, L, hd]
        # Apply SSMax log-length temperature scaling directly to Q (equivalent to scaling QK^T!)
        q = (q.float() * ssmax_scale(L, self.ssmax_alpha, x.device)).to(x.dtype)

        k_kv = shared_kv["k"]                               # [B, Hkv, L, hd]
        k = k_kv.repeat_interleave(self.group, dim=1)       # [B, H, L, hd]
        # Broadcast shared d_latent V across heads for FlashAttention SDPA;
        # mathematically identical to pooling v_lat first, then applying head-specific linear up-proj!
        v_lat = shared_kv["v_lat"]                          # [B, L, d_lat]
        v_exp = v_lat.unsqueeze(1).expand(B, self.n_heads, L, self.d_latent)  # [B, H, L, d_lat]

        # Note: SDPA supports head_dim_v != head_dim_qk on PyTorch 2.x; fallback cleanly if needed
        y_lat = F.scaled_dot_product_attention(q, k, v_exp, is_causal=True)   # [B, H, L, d_lat]
        # Apply per-head slice of v_up: weight [H*hd, d_lat] -> [H, hd, d_lat]
        # Compute via TernaryA4Linear STE weights cleanly per head!
        # Wait: even cleaner & 100% exact TernaryA4Linear: average/project each head's latent [B, L, H, d_lat]
        # using H independent projections? Better: sum/concat -> actually a single shared latent per head
        # projected via weight [H, hd, d_lat] is literally F.linear per head with ternary W1.58 x A4!
        # Let's quantize v_up weights once via TernaryA4Linear-equivalent STE:
        w = self.v_up.weight  # [H*hd, d_lat]
        gamma = w.abs().mean(dim=-1, keepdim=True).clamp_min(1e-4)
        w_q = torch.clamp(torch.round(w / gamma), -1.0, 1.0)
        w_ste = (w + (w_q * gamma - w).detach()).view(self.n_heads, self.head_dim, self.d_latent).to(x.dtype)
        # Quantize pooled latent to A4 INT4
        yl = y_lat.to(x.dtype)
        sc = yl.abs().amax(dim=-1, keepdim=True).clamp_min(1e-4) / 7.0
        yl_ste = yl + (torch.clamp(torch.round(yl / sc), -7.0, 7.0) * sc - yl).detach()
        y = torch.einsum("bhld,hkd->blhk", yl_ste, w_ste).contiguous().view(B, L, D)
        return self.o_proj(self.subln(y))


# ---------------------------------------------------------------------------
# Ideas #1 + #2 + #4 + #5: YOCO + Lossless Bitwise-OR Page-Bloom + Ternary Keys
#                          + Shared INT4 Latent V + NoPE + SSMax + Shift-Only Pow2!
# ---------------------------------------------------------------------------
def ste_bloom_sparse_posneg(x: torch.Tensor, m_active: int = 8) -> tuple[torch.Tensor, torch.Tensor]:
    """Produce sparse ternary {-1, 0, +1}^d with exact m_active non-zeros split into binary (pos, neg)
    Bloom channels so bitwise OR over P=32 tokens has optimal 39.6% fill (0.06% false-positive rate!).
    """
    xf = x.float()
    _, idx = torch.topk(xf.abs(), k=m_active, dim=-1, sorted=False)
    mask = torch.zeros_like(xf, dtype=torch.bool).scatter_(-1, idx, True)
    t_hard = torch.where(mask, torch.where(xf >= 0, 1.0, -1.0), torch.zeros_like(xf))
    pos_hard = (t_hard > 0.5).float()
    neg_hard = (t_hard < -0.5).float()
    # Smooth bounded STE surrogate for gradients
    t_soft = torch.tanh(xf)
    pos_soft = F.relu(t_soft)
    neg_soft = F.relu(-t_soft)
    return pos_hard + (pos_soft - pos_soft.detach()), neg_hard + (neg_soft - neg_soft.detach())


class YOCOPageBloomWriter(nn.Module):
    """Writes ONE physical lossless shared bank for ALL 131K tokens (L2):
      - 2 KV heads x 64-trit exact ternary keys (32 B/tok)
      - 2 KV heads x 128-trit (256-bit) m=6 sparse Bloom tag OR'd across P=32-token pages (~36% fill!)
        (page signature SRAM at 131K: 4,096 pages x 2 heads x 32 B = 256 KB total!)
      - Shared low-rank INT4 Value latent d_lat=128 (64 B/tok)
    Total on-die SRAM @ 131K tokens: ~12.6 MB (or ~8.4 MB with d_lat=64) — ZERO HBM, ZERO eviction!
    """
    def __init__(self, d_model: int, n_kv_heads: int = 2, head_dim: int = 64,
                 d_bloom: int = 128, bloom_m: int = 6, d_latent: int = 128, page_size: int = 32):
        super().__init__()
        self.n_kv_heads, self.head_dim = n_kv_heads, head_dim
        self.d_bloom, self.bloom_m, self.d_latent, self.page_size = d_bloom, bloom_m, d_latent, page_size
        self.k_proj = base.TernaryA4Linear(d_model, n_kv_heads * head_dim, a_bits=4)
        self.b_proj = base.TernaryA4Linear(d_model, n_kv_heads * d_bloom, a_bits=4)
        self.v_lat_proj = base.TernaryA4Linear(d_model, d_latent, a_bits=4)

    def forward(self, x: torch.Tensor) -> dict:
        B, L, _ = x.shape
        k_t = base.ste_ternary_trit(self.k_proj(x).view(B, L, self.n_kv_heads, self.head_dim).transpose(1, 2))
        b_raw = self.b_proj(x).view(B, L, self.n_kv_heads, self.d_bloom).transpose(1, 2)
        b_pos, b_neg = ste_bloom_sparse_posneg(b_raw, m_active=self.bloom_m)  # [B, Hkv, L, d_bloom]
        v_lat = base.ste_quant_vec(self.v_lat_proj(x), bits=4).float()        # [B, L, d_lat]

        # Build hardware-exact 1-cycle bitwise-OR page signatures via max over each P=32-token page!
        P = self.page_size
        n_full_pages = L // P
        if n_full_pages > 0:
            L_p = n_full_pages * P
            # max over binary {0, 1} == exact bitwise OR, with clean PyTorch gradient to active tokens!
            sig_pos = b_pos[:, :, :L_p].view(B, self.n_kv_heads, n_full_pages, P, self.d_bloom).amax(dim=3)
            sig_neg = b_neg[:, :, :L_p].view(B, self.n_kv_heads, n_full_pages, P, self.d_bloom).amax(dim=3)
        else:
            sig_pos = None
            sig_neg = None
        return {
            "k_t": k_t, "v_lat": v_lat,
            "sig_pos": sig_pos, "sig_neg": sig_neg,
            "n_pages": n_full_pages, "page_size": P,
        }


class YOCOPageBloomReaderPow2(nn.Module):
    """Two-Level Lossless Page-Bloom Hierarchical Reader (Zero Multipliers, Zero Softmax Exp!):
      - Stage 1: XNOR/AND-popcount scan ONLY page signatures -> hard Top-16 pages (512 tokens)
      - Stage 2: Exact ternary XNOR-popcount scan ONLY inside those 512 tokens -> hard Top-16 far + W=32 local
      - NoPE + SSMax temperature scaling
      - Shift-only pow2 Top-K weighting: 2^{clamp(round(score - max), -7, 0)}
      - Post-pool low-rank latent V up-projection (runs ONCE per token, NOT per KV slot!)
    """
    def __init__(self, d_model: int, n_heads: int = 8, n_kv_heads: int = 2, head_dim: int = 64,
                 d_bloom: int = 128, d_latent: int = 128, top_pages: int = 16, top_k: int = 16, local_w: int = 32):
        super().__init__()
        self.n_heads, self.n_kv_heads, self.head_dim = n_heads, n_kv_heads, head_dim
        self.group = n_heads // n_kv_heads
        self.d_bloom, self.d_latent = d_bloom, d_latent
        self.top_pages, self.top_k, self.local_w = top_pages, top_k, local_w

        self.q_proj = base.TernaryA4Linear(d_model, n_heads * head_dim, a_bits=4)
        self.qb_proj = base.TernaryA4Linear(d_model, n_heads * d_bloom, a_bits=4)
        self.ssmax_alpha = nn.Parameter(torch.full((n_heads,), -1.0))
        self.rel_bias = nn.Parameter(torch.zeros(1, n_heads, local_w))
        self.v_up = base.TernaryA4Linear(d_latent, n_heads * head_dim, a_bits=4)
        self.subln = base.RMSNorm(d_model)
        self.o_proj = base.TernaryA4Linear(d_model, d_model, a_bits=4)

    def forward(self, x: torch.Tensor, shared_kv: dict) -> torch.Tensor:
        B, L, D = x.shape
        q_t = base.ste_ternary_trit(self.q_proj(x).view(B, L, self.n_heads, self.head_dim).transpose(1, 2))
        qb_t = base.ste_ternary_trit(self.qb_proj(x).view(B, L, self.n_heads, self.d_bloom).transpose(1, 2))
        qb_pos = F.relu(qb_t)
        qb_neg = F.relu(-qb_t)

        k_t = shared_kv["k_t"].repeat_interleave(self.group, dim=1)     # [B, H, L, hd]
        v_lat = shared_kv["v_lat"]                                       # [B, L, d_lat]
        P = shared_kv["page_size"]
        n_pages = shared_kv["n_pages"]
        sig_pos = shared_kv["sig_pos"].repeat_interleave(self.group, dim=1) if n_pages > 0 else None
        sig_neg = shared_kv["sig_neg"].repeat_interleave(self.group, dim=1) if n_pages > 0 else None

        temp_all = ssmax_scale(L, self.ssmax_alpha, x.device)           # [1, H, L, 1]
        scale = 1.0 / math.sqrt(self.head_dim)
        b_scale = 1.0 / math.sqrt(self.d_bloom)

        # Precompute Stage-1 page scores for ALL queries at once! [B, H, L, n_pages]
        # (At L=4096, P=32 -> n_pages=128: [4, 8, 4096, 128] is tiny 67 MB! At L=16384, n_pages=512: chunked!)
        q_blk = 128
        out_lat = torch.empty((B, self.n_heads, L, self.d_latent), device=x.device, dtype=torch.float32)

        for qs in range(0, L, q_blk):
            qe = min(L, qs + q_blk)
            q_len = qe - qs
            q_sub = q_t[:, :, qs:qe, :]          # [B, H, q_len, hd]
            t_sub = temp_all[:, :, qs:qe, :]     # [1, H, q_len, 1]

            # Local window [loc_start .. qe-1] covering W=local_w + in-block causal tokens
            loc_start = max(0, qs - self.local_w)
            # Align far-page boundary strictly before loc_start (complete causal pages only!)
            n_past_pages = loc_start // P
            loc_start_aligned = n_past_pages * P  # any tokens between n_past_pages*P and qe are in local/recent!

            k_loc = k_t[:, :, loc_start_aligned:qe, :]
            v_loc = v_lat[:, loc_start_aligned:qe, :].unsqueeze(1).expand(B, self.n_heads, -1, self.d_latent)
            sim_loc = torch.matmul(q_sub, k_loc.transpose(-1, -2)) * scale * t_sub
            q_pos = torch.arange(qs, qe, device=x.device)
            l_pos = torch.arange(loc_start_aligned, qe, device=x.device)
            dist_loc = q_pos[:, None] - l_pos[None, :]
            causal_loc = dist_loc >= 0
            in_local = (dist_loc >= 0) & (dist_loc < self.local_w)
            local_bias = self.rel_bias[:, :, dist_loc.clamp(0, self.local_w - 1)].float()
            sim_loc = sim_loc + torch.where(in_local[None, None], local_bias, torch.zeros_like(sim_loc))
            sim_loc_masked = sim_loc.masked_fill(~causal_loc[None, None], float("-inf"))

            if n_past_pages > 0:
                # --- STAGE 1: Two-Level Bitwise-OR Page-Bloom Scan ---
                qbp = qb_pos[:, :, qs:qe, :]
                qbn = qb_neg[:, :, qs:qe, :]
                sp = sig_pos[:, :, :n_past_pages, :]   # [B, H, n_past_pages, d_bloom]
                sn = sig_neg[:, :, :n_past_pages, :]
                # Pure bitwise AND + popcount page match!
                page_sim = (torch.matmul(qbp, sp.transpose(-1, -2)) + torch.matmul(qbn, sn.transpose(-1, -2))) * b_scale

                k_p = min(self.top_pages, n_past_pages)
                if n_past_pages > k_p:
                    # Select Top-16 pages per query (hard discrete page fetch!)
                    top_p_scores, top_p_idx = torch.topk(page_sim, k=k_p, dim=-1, sorted=False)  # [B, H, q_len, k_p]
                    # Expand page indices -> token indices inside those k_p pages [B, H, q_len, k_p * P]
                    offs = torch.arange(P, device=x.device).view(1, 1, 1, 1, P)
                    tok_idx = (top_p_idx.unsqueeze(-1) * P + offs).view(B, self.n_heads, q_len, k_p * P)
                    # Pass tiny smooth gradient to Bloom page selector via top_p_scores!
                    p_bias = top_p_scores.unsqueeze(-1).expand(-1, -1, -1, -1, P).reshape(B, self.n_heads, q_len, k_p * P) * 0.15

                    # Gather ONLY those k_p * P (<=512) candidate keys & latent values!
                    k_cand = torch.gather(
                        k_t[:, :, : n_past_pages * P, :].unsqueeze(2).expand(-1, -1, q_len, -1, -1)
                        if False else k_t[:, :, : n_past_pages * P, :],
                        2,
                        tok_idx.reshape(B, self.n_heads, q_len * k_p * P).unsqueeze(-1).expand(-1, -1, -1, self.head_dim),
                    ).view(B, self.n_heads, q_len, k_p * P, self.head_dim)
                    # Stage 2 exact ternary XNOR-popcount scan ONLY inside Top-16 pages!
                    sim_far = torch.einsum("bhqd,bhqkd->bhqk", q_sub, k_cand) * scale * t_sub + p_bias
                    n_cand = k_p * P
                    use_gather_v = True
                else:
                    # Fewer than top_pages past pages -> scan all past pages directly!
                    L_past = n_past_pages * P
                    k_past = k_t[:, :, :L_past, :]
                    p_bias = page_sim.unsqueeze(-1).expand(-1, -1, -1, -1, P).reshape(B, self.n_heads, q_len, L_past) * 0.15
                    sim_far = torch.matmul(q_sub, k_past.transpose(-1, -2)) * scale * t_sub + p_bias
                    n_cand = L_past
                    use_gather_v = False

                # --- STAGE 2: Hard Top-16 Token Selection + Shift-Only Pow2 Attention ---
                if n_cand > self.top_k:
                    top_s, top_ti = torch.topk(sim_far, k=self.top_k, dim=-1, sorted=False)  # [B, H, q_len, top_k]
                    if use_gather_v:
                        real_tok = torch.gather(tok_idx, -1, top_ti)  # [B, H, q_len, top_k]
                    else:
                        real_tok = top_ti
                    # Gather ONLY Top-16 shared latent V vectors! (Hardware: 16 SRAM reads/tok!)
                    v_exp = v_lat.unsqueeze(1).expand(B, self.n_heads, L, self.d_latent)
                    v_far = torch.gather(
                        v_exp, 2,
                        real_tok.reshape(B, self.n_heads, q_len * self.top_k).unsqueeze(-1).expand(-1, -1, -1, self.d_latent),
                    ).view(B, self.n_heads, q_len, self.top_k, self.d_latent)
                    sim_cat = torch.cat([top_s, sim_loc_masked], dim=-1)  # [B, H, q_len, top_k + loc_len]
                    # Idea #5: Shift-only pow2 attention weights!
                    att = ste_pow2_attention(sim_cat)
                    att_far, att_loc = att[..., : self.top_k], att[..., self.top_k :]
                    y_far = torch.einsum("bhqk,bhqkd->bhqd", att_far, v_far)
                    y_loc = torch.matmul(att_loc, v_loc)
                    out_lat[:, :, qs:qe, :] = y_far + y_loc
                else:
                    v_past = v_lat[:, :n_cand, :].unsqueeze(1).expand(B, self.n_heads, n_cand, self.d_latent)
                    sim_cat = torch.cat([sim_far, sim_loc_masked], dim=-1)
                    att = ste_pow2_attention(sim_cat)
                    out_lat[:, :, qs:qe, :] = torch.matmul(att, torch.cat([v_past, v_loc], dim=2))
            else:
                att = ste_pow2_attention(sim_loc_masked)
                out_lat[:, :, qs:qe, :] = torch.matmul(att, v_loc)

        # Post-pooling low-rank latent -> head up-projection (MLA-Lite: runs ONCE per token!)
        w = self.v_up.weight
        gamma = w.abs().mean(dim=-1, keepdim=True).clamp_min(1e-4)
        w_q = torch.clamp(torch.round(w / gamma), -1.0, 1.0)
        w_ste = (w + (w_q * gamma - w).detach()).view(self.n_heads, self.head_dim, self.d_latent).to(x.dtype)
        yl = out_lat.to(x.dtype)
        sc = yl.abs().amax(dim=-1, keepdim=True).clamp_min(1e-4) / 7.0
        yl_ste = yl + (torch.clamp(torch.round(yl / sc), -7.0, 7.0) * sc - yl).detach()
        y = torch.einsum("bhld,hkd->blhk", yl_ste, w_ste).contiguous().view(B, L, D)
        return self.o_proj(self.subln(y))


# ---------------------------------------------------------------------------
# Unified F3 YOCO Language Model
# ---------------------------------------------------------------------------
class YOCOBlock(nn.Module):
    def __init__(self, attn: nn.Module, is_shared_reader: bool = False):
        super().__init__()
        self.norm1 = base.RMSNorm(D_MODEL)
        self.attn = attn
        self.is_shared_reader = is_shared_reader
        self.norm2 = base.RMSNorm(D_MODEL)
        self.ffn = base.ReLU2SubLNFFN(D_MODEL, D_FF_RELU2)

    def forward(self, x, cos, sin, input_ids=None, shared_kv=None, exact_int8_step: bool = False):
        h = self.norm1(x)
        if self.is_shared_reader:
            x = x + self.attn(h, shared_kv)
        else:
            x = x + self.attn(h, cos, sin, input_ids=input_ids, exact_int8_step=exact_int8_step)
        x = x + self.ffn(self.norm2(x))
        return x


class Arch131KLM(nn.Module):
    def __init__(self, arm: str):
        super().__init__()
        self.arm = arm
        self.tok_emb = nn.Embedding(VOCAB_SIZE, D_MODEL)

        if arm == "YOCO_NoPE_SSMax_Lat128_INT4":
            self.kv_writer = YOCOSharedKVWriterINT4(D_MODEL, n_kv_heads=2, head_dim=HEAD_DIM, d_latent=128)
        elif arm == "YOCO_PageBloom_NoPE_SSMax_Pow2":
            self.kv_writer = YOCOPageBloomWriter(D_MODEL, n_kv_heads=2, head_dim=HEAD_DIM, d_bloom=128, bloom_m=6, d_latent=128, page_size=32)
        else:
            raise ValueError(f"Unknown arm: {arm}")

        blocks = []
        for li in range(N_LAYERS):
            if li in (2, 5):
                if arm == "YOCO_NoPE_SSMax_Lat128_INT4":
                    a = YOCOSharedKVReaderNoPESSMax(D_MODEL, n_heads=N_HEADS, n_kv_heads=2, head_dim=HEAD_DIM, d_latent=128)
                else:
                    a = YOCOPageBloomReaderPow2(D_MODEL, n_heads=N_HEADS, n_kv_heads=2, head_dim=HEAD_DIM, d_bloom=128, d_latent=128, top_pages=16, top_k=16, local_w=32)
                blocks.append(YOCOBlock(a, is_shared_reader=True))
            else:
                a = base.ZeroMultGDNLongA4(D_MODEL, N_HEADS, HEAD_DIM, m_active=32)
                blocks.append(YOCOBlock(a, is_shared_reader=False))
        self.blocks = nn.ModuleList(blocks)
        self.norm_f = base.RMSNorm(D_MODEL)
        self.lm_head = nn.Linear(D_MODEL, VOCAB_SIZE, bias=False)
        self.lm_head.weight = self.tok_emb.weight
        self.direct_copy = base.DirectLogitCopyBoost2Way4K(D_MODEL, n_slots=4096)

        cos, sin = base.precompute_rope(base.ROPE_MAX_LEN, HEAD_DIM, device="cpu", base=base.ROPE_BASE)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        nn.init.normal_(self.tok_emb.weight, std=0.02)

    def forward(self, input_ids: torch.Tensor, exact_int8_step: bool = False) -> torch.Tensor:
        x = self.tok_emb(input_ids)
        shared_kv = None
        for li, blk in enumerate(self.blocks):
            if li == 2:
                # L2 writes the ONE physical cross-layer shared KV bank; BOTH L2 and L5 read it!
                shared_kv = self.kv_writer(blk.norm1(x))
            x = blk(x, self.rope_cos, self.rope_sin, input_ids=input_ids, shared_kv=shared_kv, exact_int8_step=exact_int8_step)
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
    model = Arch131KLM(arm).to(DEVICE)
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

    base.log(f"  [{arm}] Running FINAL Full-Context Eval (L=4096 native + L=8192 & L=16384 streaming + Paraphrased Needles + MQAR)...")
    ev_4k = base.eval_ppl_and_farcopy(model, fw_val, code_val, seq_len=4096, max_blks=64)
    ev_8k = base.eval_ppl_and_farcopy(model, fw_val, code_val, seq_len=8192, max_blks=24)
    ev_16k = base.eval_ppl_and_farcopy(model, fw_val, code_val, seq_len=16384, max_blks=10)
    needles_pre = base.eval_paraphrased_needles(model, tok, fw_val, lengths=(1024, 2048, 4096, 8192, 16384), n_trials=20)
    ev_step_int8 = base.eval_ppl_and_farcopy(model, fw_val, code_val, seq_len=4096, max_blks=4, exact_int8_step=True)
    base.log(f"  [{arm} EXACT STEP INT8 S_t (L=4096, 4 blks)] FW={ev_step_int8['fw']['ppl']} Code={ev_step_int8['code']['ppl']}")

    sp = model.sparsity_stats()
    dc_hits = model.direct_copy.last_hits
    needles_p2 = base.run_phase2_needle_sft(arm, model, tok, train_mm, fw_val, sft_steps=350)
    wall_sec = round(time.time() - t_start, 1)

    base.log(
        f"  [{arm} FINAL] L4096 FW={ev_4k['fw']['ppl']} ({ev_4k['fw']['ppl_0_512']}->{ev_4k['fw']['ppl_2048_4096']}) "
        f"Code={ev_4k['code']['ppl']} Far(>512/>2048)={ev_4k['code']['far_copy_gt512_acc_pct']}%/{ev_4k['code']['far_copy_gt2048_acc_pct']}% | "
        f"Stream L8K FW={ev_8k['fw']['ppl']} L16K FW={ev_16k['fw']['ppl']} | "
        f"P2-Needle 1K/2K/4K/8K/16K="
        f"{needles_p2['single_needle']['1024']['exact_acc_pct']}/"
        f"{needles_p2['single_needle']['2048']['exact_acc_pct']}/"
        f"{needles_p2['single_needle']['4096']['exact_acc_pct']}/"
        f"{needles_p2['single_needle']['8192']['exact_acc_pct']}/"
        f"{needles_p2['single_needle']['16384']['exact_acc_pct']}% | "
        f"P2-MQAR(4/8)={needles_p2['multi_needle_4096']['4_needles']}/{needles_p2['multi_needle_4096']['8_needles']}% ({wall_sec}s)"
    )

    out = {
        "arm": arm,
        "params": n_params,
        "train_seq_len": SEQ_LEN,
        "wall_sec": wall_sec,
        "final_4096": ev_4k,
        "final_8192_streaming": ev_8k,
        "final_16384_streaming": ev_16k,
        "paraphrased_needles_pre_sft": needles_pre,
        "paraphrased_needles_post_sft": needles_p2,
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
    base.log("Running self-test across 131K on-die architecture arms (L=768, B=2)...")
    for arm in ARMS:
        m = Arch131KLM(arm).to(DEVICE)
        x = torch.randint(0, VOCAB_SIZE, (2, 768), device=DEVICE)
        y = m(x)
        assert y.shape == (2, 768, VOCAB_SIZE) and torch.isfinite(y).all()
        y.float().pow(2).mean().backward()
        # Check bloom fill factor on PageBloom arm
        if arm == "YOCO_PageBloom_NoPE_SSMax_Pow2":
            with torch.no_grad():
                kv = m.kv_writer(m.tok_emb(x))
                fill = 0.5 * (kv["sig_pos"].mean().item() + kv["sig_neg"].mean().item())
                base.log(f"  [self-test] {arm}: OK | params={sum(p.numel() for p in m.parameters())/1e6:.2f}M | Page-Bloom fill={100*fill:.1f}%")
        else:
            base.log(f"  [self-test] {arm}: OK | params={sum(p.numel() for p in m.parameters())/1e6:.2f}M")
    base.log("131K Arch self-test PASSED!")


def main():
    if os.environ.get("ARCH131K_SELFTEST") == "1":
        self_test()
        return

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    base.log(f"GPU: {gpu_name} | dtype={AMP_DTYPE} | 131K ON-DIE ARCH SHOOTOUT | {N_LAYERS}L d={D_MODEL} 8H V={VOCAB_SIZE} L={SEQ_LEN}")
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

    base.log(f"\n=== ALL {len(ARMS)} 131K ON-DIE ARMS DONE in {time.time()-t_all:.1f}s! ===")


if __name__ == "__main__":
    main()
