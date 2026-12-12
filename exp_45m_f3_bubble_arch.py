#!/usr/bin/env python3
"""
Bubble-Time Wafer-Scale Attention & 1%-Wafer YOCO-1Bank Shootout
================================================================
Exploits the ~300-600 idle inter-token bubble cycles on an unrolled 80-layer wafer at B=1..4
while ALSO testing prefill-safe Chunked-64 Page-Bound!

100% apples-to-apples with exp_45m_f3_fullctx_4k.py (F3: W1.58 x A4 + ReLU^2 + SubLN,
6L d=512 8H, V=16,384 BPE, Native L=4096, 160M tok/arm + Phase 2 100%-calibrated Needle/MQAR).

3 Arms:
  1. BubblePrefetch_1TokAhead_GQA4_NoPE_SSMax :
       - 4x ZeroMultGDN (e<=14, g=1) + 2x Unshared L2/L5 4:1 GQA INT4 K + d_lat=128 INT4 V + NoPE+SSMax
       - Dedicated q_prefetch(h_{t-1}) trained with auxiliary KL distillation to match q_t's far attention!
       - Evaluates 4 exact hardware modes on the SAME trained weights across L=4K/8K/16K + Needle/MQAR:
           (a) Dense exact (ceiling)
           (b) Hard 1-Token-Ahead Bubble Prefetch (W=32 local + Top-32 far chosen strictly by h_{t-1}!)
           (c) Chunked-64 Prefill Page-Bound (64 consecutive prompt tokens share ONE Stage-1 scan!)
           (d) Online Semantic-Clustered Page-Bound vs Chronological Page-Bound (bubble-time clustering!)
  2. YOCO_1Bank_Additive_TCAM256_NoPE_SSMax :
       - 1%-wafer 1M-context YOCO 1-Bank (L2 writes ONE shared KV bank, L5 reads same bank!)
       - PLUS Matt's Additive 256-slot Shifted-KV + GDN-Surprise TCAM focus lane + q_prefetch(h_{t-1})!
       - Evaluates Dense, Hard 1-Token-Ahead Bubble Prefetch, Chunked-64 Prefill, and Semantic Page-Bound!
  3. GDN_MultiStep4_BubbleConsolidate_A4 :
       - Pure O(1) (ZERO KV cache!) GDN (e<=14, g=1) running 4 iterative delta-rule consolidation passes
         over each chunk's tokens during the idle bubble cycles (zero added decode latency!).
       - Tests whether bubble-time multi-step memory consolidation lifts pure O(1) recall above 0%!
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

RESULTS_PATH = Path(os.environ.get("BUBBLE_RESULTS_PATH", "/content/exp_45m_f3_bubble_arch_results.json"))
ARMS = [
    "BubblePrefetch_1TokAhead_GQA4_NoPE_SSMax",
    "YOCO_1Bank_Additive_TCAM256_NoPE_SSMax",
    "GDN_MultiStep4_BubbleConsolidate_A4",
]
if os.environ.get("BUBBLE_ARMS"):
    ARMS = [a.strip() for a in os.environ["BUBBLE_ARMS"].split(",") if a.strip()]


# ---------------------------------------------------------------------------
# Bubble Idea #3: Pure O(1) Multi-Step Delta-Rule Consolidation Inside the Bubble
# ---------------------------------------------------------------------------
def gated_deltanet_multistep_consolidate(q, k, v, log_g, beta, chunk_size: int = 128,
                                         n_consolidate: int = 4, quant_state_bits: int = 8):
    """Exact ZeroMultGDN chunkwise recurrence + K=4 iterative delta-rule consolidation passes
    over each chunk's high-surprise (k, v) buffer during the ~300-600 idle bubble cycles!
    Each extra pass sharpens associative storage S <- S + beta_c * (v - S k) k^T with ZERO
    extra decode latency (runs strictly in background bubble cycles!).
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
    # Keep a small 16-slot high-surprise replay buffer per chunk for bubble-time orthogonalization!
    for n in range(N):
        w_n, u_n, q_n = W[:, :, n], U[:, :, n], q[:, :, n]
        u_eff = u_n - torch.matmul(w_n, S.transpose(-1, -2))
        y_n = torch.matmul(q_n * g_from_start[:, :, n].unsqueeze(-1), S.transpose(-1, -2)) + torch.matmul(qk_local[:, :, n], u_eff)
        outs.append(y_n)
        S = S * decay_end[:, :, n].unsqueeze(-1).unsqueeze(-1) + torch.matmul(u_eff.transpose(-1, -2), k_to_end[:, :, n])

        # --- BUBBLE-TIME MULTI-STEP CONSOLIDATION (K-1 extra delta orthogonalization passes!) ---
        # Select top-16 highest-residual (most surprising) tokens in this chunk and run iterative
        # delta-rule replay S <- S + 0.5 * (v_r - S k_r) k_r^T (exact orthogonal projection!)
        if n_consolidate > 1:
            k_n, v_n = k[:, :, n], v[:, :, n]  # [B, H, C, dk/dv]
            with torch.no_grad():
                err = u_eff.detach().abs().mean(dim=-1)  # [B, H, C]
                _, top_r = torch.topk(err, k=min(16, C), dim=-1, sorted=False)  # [B, H, 16]
            kr = k_n.gather(2, top_r.unsqueeze(-1).expand(-1, -1, -1, dk))      # [B, H, 16, dk]
            vr = v_n.gather(2, top_r.unsqueeze(-1).expand(-1, -1, -1, dv))      # [B, H, 16, dv]
            # Iterative parallel batch delta-rule consolidation (step size 0.25/16 stable & shift-only!)
            for _ in range(n_consolidate - 1):
                pred_r = torch.matmul(kr, S.transpose(-1, -2))                  # [B, H, 16, dv]
                S = S + 0.25 * torch.matmul((vr - pred_r).transpose(-1, -2), kr)

        if quant_state_bits > 0:
            sc = S.abs().amax(dim=(-1, -2), keepdim=True).clamp_min(1e-5) / qmax
            S_q = torch.clamp(torch.round(S / sc), -qmax, qmax) * sc
            S = S + (S_q - S).detach()

    return torch.cat(outs, dim=2)[:, :, :L, :]


class ZeroMultGDNMultiStepA4(base.ZeroMultGDNLongA4):
    def __init__(self, d_model: int, n_heads: int = 8, head_dim: int = 64, m_active: int = 32, n_consolidate: int = 4):
        super().__init__(d_model, n_heads, head_dim, m_active=m_active)
        self.n_consolidate = n_consolidate

    def forward(self, x: torch.Tensor, cos=None, sin=None, input_ids=None, exact_int8_step: bool = False) -> torch.Tensor:
        B, L, D = x.shape
        qkv = F.relu(self.dw_conv(self.qkv_proj(x).transpose(1, 2))[..., :L]).transpose(1, 2)
        q, k, v = qkv.chunk(3, dim=-1)
        q = base.ste_sparse_ternary_fixed_m(q.view(B, L, self.n_heads, self.head_dim).transpose(1, 2), m_active=self.m_active)
        k = base.ste_sparse_ternary_fixed_m(k.view(B, L, self.n_heads, self.head_dim).transpose(1, 2), m_active=self.m_active)
        v = base.ste_quant_vec(v.view(B, L, self.n_heads, self.head_dim).transpose(1, 2), bits=4)
        _, log_g = base.ste_po2_decay_long(self.g_proj(x).permute(0, 2, 1))
        beta = base.ste_po2_beta_householder(self.beta_proj(x).permute(0, 2, 1))
        y = gated_deltanet_multistep_consolidate(q, k, v, log_g, beta, chunk_size=128, n_consolidate=self.n_consolidate, quant_state_bits=8)
        y = self.head_norm(y.to(x.dtype)).transpose(1, 2).contiguous().view(B, L, D)
        y = y * base.ste_po2_ogate(self.o_gate(x)).to(x.dtype)
        return self.o_proj(self.subln(y))


# ---------------------------------------------------------------------------
# Bubble Idea #1 + #2 + Prefill-Safe Chunked-64 Page-Bound Retrieval Module
# ---------------------------------------------------------------------------
class BubblePrefetchRetrievalA4(nn.Module):
    """Fast SDPA-trained 4:1 GQA INT4 KV + d_lat=128 INT4 V + NoPE + SSMax retrieval layer
    with an auxiliary-distilled 1-Token-Ahead Bubble Prefetch head `q_prefetch(h_{t-1})`!

    Supports 4 exact inference modes on the SAME trained weights:
      - mode="dense"            : Exact full FlashAttention SDPA ceiling
      - mode="bubble_prefetch"  : Hard 1-Token-Ahead Bubble Prefetch (W=32 local + Top-32 far
                                  selected STRICTLY by q_prefetch(h_{t-1}) — ZERO decode stall!)
      - mode="chunk64_prefill"  : Prefill-Safe Chunked-64 Page-Bound (64 consecutive prompt tokens
                                  share ONE Stage-1 (k_min, k_max) scan -> Top-16 pages -> Top-16 tok!)
      - mode="semantic_cluster" : Bubble-Time Online Semantic Page Clustering (clusters keys by
                                  LSH sign-hash into tighter semantic pages before (k_min, k_max) scan!)
    """
    def __init__(self, d_model: int, n_heads: int = 8, n_kv_heads: int = 2, head_dim: int = 64,
                 d_latent: int = 128, own_kv: bool = True):
        super().__init__()
        self.n_heads, self.n_kv_heads, self.head_dim, self.d_latent = n_heads, n_kv_heads, head_dim, d_latent
        self.group = n_heads // n_kv_heads
        self.own_kv = own_kv

        self.q_proj = base.TernaryA4Linear(d_model, n_heads * head_dim, a_bits=4)
        # Dedicated 1-token-ahead Bubble Prefetch query projector (predicts next token's far attention!)
        self.q_prefetch_proj = base.TernaryA4Linear(d_model, n_heads * head_dim, a_bits=4)
        if own_kv:
            self.k_proj = base.TernaryA4Linear(d_model, n_kv_heads * head_dim, a_bits=4)
            self.v_lat_proj = base.TernaryA4Linear(d_model, d_latent, a_bits=4)
        self.ssmax_alpha = nn.Parameter(torch.full((n_heads,), -1.0))
        self.v_up = base.TernaryA4Linear(d_latent, n_heads * head_dim, a_bits=4)
        self.subln = base.RMSNorm(d_model)
        self.o_proj = base.TernaryA4Linear(d_model, d_model, a_bits=4)
        self.last_aux_loss = None

    def make_kv(self, x: torch.Tensor) -> dict:
        B, L, _ = x.shape
        k = base.ste_quant_vec(self.k_proj(x).view(B, L, self.n_kv_heads, self.head_dim).transpose(1, 2), bits=4)
        v_lat = base.ste_quant_vec(self.v_lat_proj(x), bits=4)
        return {"k": k, "v_lat": v_lat}

    def _up_project(self, y_lat: torch.Tensor, dtype) -> torch.Tensor:
        B, H, L, _ = y_lat.shape
        w = self.v_up.weight
        gamma = w.abs().mean(dim=-1, keepdim=True).clamp_min(1e-4)
        w_q = torch.clamp(torch.round(w / gamma), -1.0, 1.0)
        w_ste = (w + (w_q * gamma - w).detach()).view(self.n_heads, self.head_dim, self.d_latent).to(dtype)
        yl = y_lat.to(dtype)
        sc = yl.abs().amax(dim=-1, keepdim=True).clamp_min(1e-4) / 7.0
        yl_ste = yl + (torch.clamp(torch.round(yl / sc), -7.0, 7.0) * sc - yl).detach()
        return torch.einsum("bhld,hkd->blhk", yl_ste, w_ste).contiguous().view(B, L, H * self.head_dim)

    def _compute_prefetch_aux_loss(self, q_exact: torch.Tensor, q_pref: torch.Tensor, k: torch.Tensor,
                                   temp: torch.Tensor, focus_pos: torch.Tensor | None = None) -> torch.Tensor:
        """Train q_prefetch(h_{t-1}) to predict q_exact(h_t)'s far attention distribution (dist >= 32)!
        CRITICAL: q_exact, k, and temp (ssmax_alpha) are ALL strictly detached, and q_pref was computed
        from x.detach() -> ZERO gradient ever leaks into the main backbone, keys, queries, or SSMax!
        """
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

        # Target = true attention distribution of q_exact[t] over keys [0 .. t-33] (100% detached!)
        # Pred   = prefetch logits of q_pref[t-1] over the SAME keys [0 .. t-33]!
        qe_s = q_exact[:, :, pos, :].detach().float()         # [B, H, S, hd]
        qp_s = q_pref[:, :, pos - 1, :].float()               # [B, H, S, hd] (strictly 1 token earlier!)
        t_s = temp[:, :, pos, :].detach().float()             # [1, H, S, 1] (DETACHED!)
        kf = k.detach().float()                               # [B, H, L, hd]

        # Causal far mask: key_idx <= pos - 33
        k_idx = torch.arange(L, device=q_exact.device)[None, :]
        far_mask = k_idx <= (pos[:, None] - 33)               # [S, L]

        tgt_logits = (torch.matmul(qe_s, kf.transpose(-1, -2)) * scale * t_s).masked_fill(~far_mask[None, None], float("-inf"))
        pred_logits = (torch.matmul(qp_s, kf.transpose(-1, -2)) * scale * t_s).masked_fill(~far_mask[None, None], float("-inf"))

        tgt_p = F.softmax(tgt_logits, dim=-1).detach()
        log_pred_p = F.log_softmax(pred_logits, dim=-1)
        # Soft cross-entropy H(tgt_p, pred_p) — trains ONLY q_prefetch_proj!
        loss = -(tgt_p * log_pred_p.clamp(min=-30.0)).sum(dim=-1).mean()
        return loss

    def forward(self, x: torch.Tensor, shared_kv: dict | None = None, eval_mode: str = "dense",
                focus_pos: torch.Tensor | None = None) -> torch.Tensor:
        B, L, D = x.shape
        kv = self.make_kv(x) if self.own_kv else shared_kv
        q = self.q_proj(x).view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        # CRITICAL: detach x so prefetch aux loss NEVER corrupts backbone hidden states L0..L4 or tok_emb!
        q_pref = self.q_prefetch_proj(x.detach()).view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        temp = v2.ssmax_scale(L, self.ssmax_alpha, x.device)  # [1, H, L, 1]
        k = kv["k"].repeat_interleave(self.group, dim=1)      # [B, H, L, hd]
        v_lat = kv["v_lat"]                                   # [B, L, d_lat]

        # Auxiliary 1-token-ahead prefetch distillation during training (updates ONLY q_prefetch_proj!)
        if self.training:
            self.last_aux_loss = self._compute_prefetch_aux_loss(q, q_pref, k, temp, focus_pos=focus_pos)
        else:
            self.last_aux_loss = None

        # --- MODE 1: Dense FlashAttention SDPA (fast training + dense ceiling eval) ---
        if self.training or eval_mode == "dense":
            q_scaled = (q.float() * temp).to(x.dtype)
            v_exp = v_lat.unsqueeze(1).expand(B, self.n_heads, L, self.d_latent)
            y_lat = F.scaled_dot_product_attention(q_scaled, k, v_exp, is_causal=True)
            return self.o_proj(self.subln(self._up_project(y_lat, x.dtype)))

        # --- Inference Hardware Modes (eval_mode in {"bubble_prefetch", "chunk64_prefill", "semantic_cluster"}) ---
        qf, kf, qpf, vf = q.float(), k.float(), q_pref.float(), v_lat.float()
        scale = 1.0 / math.sqrt(self.head_dim)
        local_w = 32
        top_k = 32 if eval_mode == "bubble_prefetch" else 16
        out_lat = torch.empty((B, self.n_heads, L, self.d_latent), device=x.device, dtype=torch.float32)

        if eval_mode == "bubble_prefetch":
            # HARD 1-TOKEN-AHEAD BUBBLE PREFETCH:
            # Token t sees ONLY W=32 local tokens + Top-32 far tokens selected STRICTLY by q_prefetch(h_{t-1})!
            q_blk = 128
            for qs in range(0, L, q_blk):
                qe = min(L, qs + q_blk)
                q_len = qe - qs
                q_sub = qf[:, :, qs:qe, :]
                t_sub = temp[:, :, qs:qe, :]
                # Shift prefetch query by 1 token: position t uses q_prefetch[max(0, t-1)]!
                prev_pos = torch.arange(qs, qe, device=x.device).sub(1).clamp(min=0)
                qp_sub = qpf[:, :, prev_pos, :]

                loc_start = max(0, qs - local_w)
                k_loc = kf[:, :, loc_start:qe, :]
                v_loc = vf[:, loc_start:qe, :].unsqueeze(1).expand(B, self.n_heads, -1, self.d_latent)
                sim_loc = torch.matmul(q_sub, k_loc.transpose(-1, -2)) * scale * t_sub
                q_pos = torch.arange(qs, qe, device=x.device)
                l_pos = torch.arange(loc_start, qe, device=x.device)
                dist = q_pos[:, None] - l_pos[None, :]
                in_loc = (dist >= 0) & (dist < local_w)
                sim_loc = sim_loc.masked_fill(~in_loc[None, None], float("-inf"))

                if loc_start > 0:
                    # Background Bubble Scan using strictly q_prefetch(h_{t-1}) over far keys [0 .. loc_start-1]!
                    k_far_all = kf[:, :, :loc_start, :]
                    pref_scores = torch.matmul(qp_sub, k_far_all.transpose(-1, -2)) * scale * t_sub
                    k_eff = min(top_k, loc_start)
                    _, pref_idx = torch.topk(pref_scores, k=k_eff, dim=-1, sorted=False)  # [B, H, q_len, k_eff]
                    # Critical path: score ONLY those prefetched Top-32 L0 slots with exact q_t!
                    k_l0 = torch.gather(
                        k_far_all, 2,
                        pref_idx.reshape(B, self.n_heads, q_len * k_eff).unsqueeze(-1).expand(-1, -1, -1, self.head_dim),
                    ).view(B, self.n_heads, q_len, k_eff, self.head_dim)
                    v_l0 = torch.gather(
                        vf.unsqueeze(1).expand(B, self.n_heads, L, self.d_latent), 2,
                        pref_idx.reshape(B, self.n_heads, q_len * k_eff).unsqueeze(-1).expand(-1, -1, -1, self.d_latent),
                    ).view(B, self.n_heads, q_len, k_eff, self.d_latent)
                    sim_l0 = torch.einsum("bhqd,bhqkd->bhqk", q_sub, k_l0) * scale * t_sub
                    att = F.softmax(torch.cat([sim_l0, sim_loc], dim=-1), dim=-1)
                    out_lat[:, :, qs:qe, :] = torch.einsum("bhqk,bhqkd->bhqd", att[..., :k_eff], v_l0) + \
                                              torch.matmul(att[..., k_eff:], v_loc)
                else:
                    att = F.softmax(sim_loc, dim=-1)
                    out_lat[:, :, qs:qe, :] = torch.matmul(att, v_loc)

        elif eval_mode in ("chrono_pagebound", "chunk64_prefill", "semantic_cluster"):
            # (a) chrono_pagebound : standard per-query chronological (k_min, k_max) Page-Bound
            # (b) chunk64_prefill  : prefill-safe Chunked-64 Page-Bound (64 prompt tokens share ONE Stage-1 scan!)
            # (c) semantic_cluster : bubble-time online semantic page clustering (6-bit sign-LSH buckets)
            P = 32
            top_pages = 16
            q_blk = 64

            n_full_pages = L // P
            if n_full_pages > 0:
                Lp = n_full_pages * P
                k_pages_chr = kf[:, :, :Lp, :].view(B, self.n_heads, n_full_pages, P, self.head_dim)
                k_min_chr = k_pages_chr.amin(dim=3)
                k_max_chr = k_pages_chr.amax(dim=3)

            for qs in range(0, L, q_blk):
                qe = min(L, qs + q_blk)
                q_len = qe - qs
                q_sub = qf[:, :, qs:qe, :]
                t_sub = temp[:, :, qs:qe, :]

                loc_start = max(0, qs - local_w)
                n_past_pages = loc_start // P
                loc_aligned = n_past_pages * P

                k_loc = kf[:, :, loc_aligned:qe, :]
                v_loc = vf[:, loc_aligned:qe, :].unsqueeze(1).expand(B, self.n_heads, -1, self.d_latent)
                sim_loc = torch.matmul(q_sub, k_loc.transpose(-1, -2)) * scale * t_sub
                q_pos = torch.arange(qs, qe, device=x.device)
                l_pos = torch.arange(loc_aligned, qe, device=x.device)
                causal_loc = (q_pos[:, None] - l_pos[None, :]) >= 0
                sim_loc = sim_loc.masked_fill(~causal_loc[None, None], float("-inf"))

                if n_past_pages > 0:
                    L_past = n_past_pages * P
                    if eval_mode == "semantic_cluster":
                        # Online semantic clustering of prefix [0 .. L_past-1] via 6-bit sign-LSH sort -> tighter (k_min, k_max)!
                        kp_sub = kf[:, :, :L_past, :]
                        bits = (kp_sub[..., :6] > 0).long()
                        weights = torch.tensor([32, 16, 8, 4, 2, 1], device=x.device, dtype=torch.long)
                        code = (bits * weights).sum(dim=-1)  # [B, H, L_past]
                        order = torch.argsort(code, dim=-1, stable=True)  # [B, H, L_past]
                        k_sorted = kp_sub.gather(2, order.unsqueeze(-1).expand(-1, -1, -1, self.head_dim))
                        k_pg = k_sorted.view(B, self.n_heads, n_past_pages, P, self.head_dim)
                        k_min, k_max = k_pg.amin(dim=3), k_pg.amax(dim=3)
                        qp, qn = F.relu(q_sub), F.relu(-q_sub)
                        page_ub = torch.matmul(qp, k_max.transpose(-1, -2)) - torch.matmul(qn, k_min.transpose(-1, -2))
                        k_p = min(top_pages, n_past_pages)
                        _, top_p_idx = torch.topk(page_ub, k=k_p, dim=-1, sorted=False)
                        offs = torch.arange(P, device=x.device).view(1, 1, 1, 1, P)
                        sorted_pos = (top_p_idx.unsqueeze(-1) * P + offs).view(B, self.n_heads, q_len, k_p * P)
                        tok_idx = torch.gather(order, 2, sorted_pos.reshape(B, self.n_heads, q_len * k_p * P)).view(B, self.n_heads, q_len, k_p * P)
                    elif eval_mode == "chrono_pagebound":
                        # Standard per-query chronological (k_min, k_max) Page-Bound
                        k_min, k_max = k_min_chr[:, :, :n_past_pages, :], k_max_chr[:, :, :n_past_pages, :]
                        qp, qn = F.relu(q_sub), F.relu(-q_sub)
                        page_ub = torch.matmul(qp, k_max.transpose(-1, -2)) - torch.matmul(qn, k_min.transpose(-1, -2))
                        k_p = min(top_pages, n_past_pages)
                        _, top_p_idx = torch.topk(page_ub, k=k_p, dim=-1, sorted=False)
                        offs = torch.arange(P, device=x.device).view(1, 1, 1, 1, P)
                        tok_idx = (top_p_idx.unsqueeze(-1) * P + offs).view(B, self.n_heads, q_len, k_p * P)
                    else:
                        # CHUNKED-64 PREFILL: all q_len=64 prompt tokens share ONE Stage-1 page scan!
                        k_min, k_max = k_min_chr[:, :, :n_past_pages, :], k_max_chr[:, :, :n_past_pages, :]
                        qp_chunk = F.relu(q_sub).amax(dim=2, keepdim=True)
                        qn_chunk = F.relu(-q_sub).amax(dim=2, keepdim=True)
                        page_ub = torch.matmul(qp_chunk, k_max.transpose(-1, -2)) - torch.matmul(qn_chunk, k_min.transpose(-1, -2))
                        k_p = min(top_pages, n_past_pages)
                        _, top_p_1 = torch.topk(page_ub, k=k_p, dim=-1, sorted=False)
                        offs = torch.arange(P, device=x.device).view(1, 1, 1, 1, P)
                        tok_idx = (top_p_1.unsqueeze(-1) * P + offs).view(B, self.n_heads, 1, k_p * P).expand(B, self.n_heads, q_len, k_p * P)

                    n_cand = k_p * P
                    k_cand = torch.gather(
                        kf[:, :, :L_past, :], 2,
                        tok_idx.reshape(B, self.n_heads, q_len * n_cand).unsqueeze(-1).expand(-1, -1, -1, self.head_dim),
                    ).view(B, self.n_heads, q_len, n_cand, self.head_dim)
                    sim_far = torch.einsum("bhqd,bhqkd->bhqk", q_sub, k_cand) * scale * t_sub
                    k_eff = min(top_k, n_cand)
                    top_s, top_ti = torch.topk(sim_far, k=k_eff, dim=-1, sorted=False)
                    real_tok = torch.gather(tok_idx, -1, top_ti)
                    v_far = torch.gather(
                        vf.unsqueeze(1).expand(B, self.n_heads, L, self.d_latent), 2,
                        real_tok.reshape(B, self.n_heads, q_len * k_eff).unsqueeze(-1).expand(-1, -1, -1, self.d_latent),
                    ).view(B, self.n_heads, q_len, k_eff, self.d_latent)
                    att = F.softmax(torch.cat([top_s, sim_loc], dim=-1), dim=-1)
                    out_lat[:, :, qs:qe, :] = torch.einsum("bhqk,bhqkd->bhqd", att[..., :k_eff], v_far) + \
                                              torch.matmul(att[..., k_eff:], v_loc)
                else:
                    att = F.softmax(sim_loc, dim=-1)
                    out_lat[:, :, qs:qe, :] = torch.matmul(att, v_loc)

        return self.o_proj(self.subln(self._up_project(out_lat, x.dtype)))


class BubbleBlock(nn.Module):
    def __init__(self, attn: nn.Module, is_retrieval: bool = False, additive_tcam: nn.Module | None = None):
        super().__init__()
        self.norm1 = base.RMSNorm(D_MODEL)
        self.attn = attn
        self.is_retrieval = is_retrieval
        self.additive_tcam = additive_tcam
        self.norm2 = base.RMSNorm(D_MODEL)
        self.ffn = base.ReLU2SubLNFFN(D_MODEL, D_FF_RELU2)

    def forward(self, x, input_ids=None, shared_kv=None, gdn_surprise=None, eval_mode: str = "dense", focus_pos=None):
        h = self.norm1(x)
        if self.is_retrieval:
            y = self.attn(h, shared_kv=shared_kv, eval_mode=eval_mode, focus_pos=focus_pos)
            if self.additive_tcam is not None:
                y = y + self.additive_tcam(h, input_ids=input_ids, gdn_surprise=gdn_surprise)
            x = x + y
        else:
            x = x + self.attn(h, input_ids=input_ids)
        x = x + self.ffn(self.norm2(x))
        return x


class BubbleArchLM(nn.Module):
    def __init__(self, arm: str):
        super().__init__()
        self.arm = arm
        self.tok_emb = nn.Embedding(VOCAB_SIZE, D_MODEL)
        self.yoco_writer = None
        if arm == "YOCO_1Bank_Additive_TCAM256_NoPE_SSMax":
            self.yoco_writer = BubblePrefetchRetrievalA4(D_MODEL, N_HEADS, 2, HEAD_DIM, 128, own_kv=True)
        elif arm == "YOCO_1Bank_Wide2x_Additive_TCAM256_NoPE_SSMax":
            # 2%-wafer @ 1M ctx: 2:1 GQA (4 KV heads) + d_lat=256 INT4 V shared across L2 & L5!
            self.yoco_writer = BubblePrefetchRetrievalA4(D_MODEL, N_HEADS, 4, HEAD_DIM, 256, own_kv=True)

        blocks = []
        for li in range(N_LAYERS):
            if arm == "GDN_MultiStep4_BubbleConsolidate_A4":
                a = ZeroMultGDNMultiStepA4(D_MODEL, N_HEADS, HEAD_DIM, m_active=32, n_consolidate=4)
                blocks.append(BubbleBlock(a, is_retrieval=False))
            elif li in (2, 5):
                if arm == "BubblePrefetch_1TokAhead_GQA4_NoPE_SSMax":
                    a = BubblePrefetchRetrievalA4(D_MODEL, N_HEADS, 2, HEAD_DIM, 128, own_kv=True)
                    blocks.append(BubbleBlock(a, is_retrieval=True, additive_tcam=None))
                elif arm == "YOCO_1Bank_Additive_TCAM256_NoPE_SSMax":
                    a = self.yoco_writer if li == 2 else BubblePrefetchRetrievalA4(D_MODEL, N_HEADS, 2, HEAD_DIM, 128, own_kv=False)
                    tcam = v2.AdditiveShiftKVGDNSurpriseTCAM(D_MODEL, N_HEADS, HEAD_DIM, n_slots=256, top_k=8, n_bos=2)
                    blocks.append(BubbleBlock(a, is_retrieval=True, additive_tcam=tcam))
                elif arm == "YOCO_1Bank_Wide2x_Additive_TCAM256_NoPE_SSMax":
                    a = self.yoco_writer if li == 2 else BubblePrefetchRetrievalA4(D_MODEL, N_HEADS, 4, HEAD_DIM, 256, own_kv=False)
                    tcam = v2.AdditiveShiftKVGDNSurpriseTCAM(D_MODEL, N_HEADS, HEAD_DIM, n_slots=256, top_k=8, n_bos=2)
                    blocks.append(BubbleBlock(a, is_retrieval=True, additive_tcam=tcam))
                else:
                    raise ValueError(f"Unknown arm: {arm}")
            else:
                a = v2.ZeroMultGDNSurpriseA4(D_MODEL, N_HEADS, HEAD_DIM, m_active=32)
                blocks.append(BubbleBlock(a, is_retrieval=False))
        self.blocks = nn.ModuleList(blocks)
        self.norm_f = base.RMSNorm(D_MODEL)
        self.lm_head = nn.Linear(D_MODEL, VOCAB_SIZE, bias=False)
        self.lm_head.weight = self.tok_emb.weight
        self.direct_copy = base.DirectLogitCopyBoost2Way4K(D_MODEL, n_slots=4096)
        self.eval_mode = "dense"
        nn.init.normal_(self.tok_emb.weight, std=0.02)

    def forward(self, input_ids: torch.Tensor, exact_int8_step: bool = False, focus_pos=None) -> torch.Tensor:
        x = self.tok_emb(input_ids)
        shared_kv = None
        last_surp = None
        for li, blk in enumerate(self.blocks):
            if self.yoco_writer is not None and li == 2:
                shared_kv = self.yoco_writer.make_kv(blk.norm1(x))
            x = blk(x, input_ids=input_ids, shared_kv=shared_kv, gdn_surprise=last_surp,
                    eval_mode=self.eval_mode, focus_pos=focus_pos)
            if not blk.is_retrieval and hasattr(blk.attn, "last_surprise"):
                last_surp = blk.attn.last_surprise
        h = self.norm_f(x)
        logits = self.lm_head(h)
        logits = self.direct_copy(logits, h, input_ids)
        return logits

    def prefetch_aux_loss(self) -> torch.Tensor | None:
        losses = [blk.attn.last_aux_loss for blk in self.blocks if blk.is_retrieval and blk.attn.last_aux_loss is not None]
        if not losses:
            return None
        return sum(losses) / len(losses)

    def split_main_and_prefetch_params(self):
        main_p, pref_p = [], []
        seen = set()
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


def run_phase2_sft_with_aux(arm: str, model: BubbleArchLM, tok, train_mm: np.memmap, fw_val: np.ndarray,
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
            # Focus q_prefetch distillation directly on answer positions (h_{t-1} right at '->' before value)!
            ans_pos = torch.nonzero((by[:, :-1] != -100).any(dim=0), as_tuple=False).squeeze(-1)
            with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=(DEVICE.type == "cuda")):
                logits = model(bx[:, :-1], focus_pos=ans_pos)
                ans_loss = F.cross_entropy(logits.float().reshape(-1, VOCAB_SIZE), by[:, :-1].reshape(-1), ignore_index=-100)
                lm_loss = F.cross_entropy(logits.float().reshape(-1, VOCAB_SIZE), bx[:, 1:].reshape(-1))
                main_loss = (ans_loss + 0.05 * lm_loss) / GRAD_ACCUM
                aux_loss = model.prefetch_aux_loss()
            tot_ans += ans_loss.item() / GRAD_ACCUM
            # Completely decoupled backward graphs: aux_loss ONLY touches pref_p, main_loss ONLY touches main_p!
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
    # Evaluate ALL 5 hardware modes after SFT!
    modes = ["dense"] if arm == "GDN_MultiStep4_BubbleConsolidate_A4" else [
        "dense", "bubble_prefetch", "chrono_pagebound", "semantic_cluster", "chunk64_prefill"
    ]
    all_needles = {}
    for md in modes:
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
    model = BubbleArchLM(arm).to(DEVICE)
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

    # --- Phase 1 Final PPL Eval across ALL 5 hardware modes (matched n=24 + full n=64 dense)! ---
    base.log(f"  [{arm}] Running FINAL Full-Context PPL Eval across hardware modes...")
    model.eval_mode = "dense"
    ev_4k = base.eval_ppl_and_farcopy(model, fw_val, code_val, seq_len=4096, max_blks=64)
    ev_4k_24 = base.eval_ppl_and_farcopy(model, fw_val, code_val, seq_len=4096, max_blks=24)
    ev_8k = base.eval_ppl_and_farcopy(model, fw_val, code_val, seq_len=8192, max_blks=24)
    ev_16k = base.eval_ppl_and_farcopy(model, fw_val, code_val, seq_len=16384, max_blks=10)
    ev_16k_6 = base.eval_ppl_and_farcopy(model, fw_val, code_val, seq_len=16384, max_blks=6)

    mode_ppls = {"dense": {"l4k": ev_4k, "l4k_24": ev_4k_24, "l8k": ev_8k, "l16k": ev_16k, "l16k_6": ev_16k_6}}
    if arm != "GDN_MultiStep4_BubbleConsolidate_A4":
        for md in ("bubble_prefetch", "chrono_pagebound", "semantic_cluster", "chunk64_prefill"):
            model.eval_mode = md
            p4 = base.eval_ppl_and_farcopy(model, fw_val, code_val, seq_len=4096, max_blks=24)
            p16 = base.eval_ppl_and_farcopy(model, fw_val, code_val, seq_len=16384, max_blks=6)
            mode_ppls[md] = {"l4k": p4, "l16k": p16}
            base.log(f"  [{arm} PPL ({md:16s})] L4K FW={p4['fw']['ppl']} Code={p4['code']['ppl']} | L16K FW={p16['fw']['ppl']}")
        model.eval_mode = "dense"

    sp = model.sparsity_stats()
    dc_hits = model.direct_copy.last_hits
    all_needles = run_phase2_sft_with_aux(arm, model, tok, train_mm, fw_val, sft_steps=350)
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
    base.log(f"Running Bubble-Arch self-test on {DEVICE} (L=512, B=2)...")
    for arm in ARMS:
        m = BubbleArchLM(arm).to(DEVICE)
        x = torch.randint(0, VOCAB_SIZE, (2, 512), device=DEVICE)
        m.train()
        y = m(x)
        aux = m.prefetch_aux_loss()
        # Verify aux_loss puts ZERO gradient on every main parameter!
        if aux is not None and aux.requires_grad:
            aux.backward()
            main_p, pref_p = m.split_main_and_prefetch_params()
            for p in main_p:
                assert p.grad is None, f"LEAK: aux_loss put gradient on main param in {arm}!"
            assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in pref_p), f"No pref grad in {arm}!"
            m.zero_grad(set_to_none=True)
        y = m(x)
        y.float().pow(2).mean().backward()
        assert torch.isfinite(y).all()
        m.eval()
        modes = ["dense"] if arm == "GDN_MultiStep4_BubbleConsolidate_A4" else [
            "dense", "bubble_prefetch", "chrono_pagebound", "semantic_cluster", "chunk64_prefill"
        ]
        with torch.no_grad():
            for md in modes:
                m.eval_mode = md
                ym = m(x[:1])
                assert torch.isfinite(ym).all(), f"Non-finite in {arm} mode={md}"
        base.log(f"  [self-test] {arm}: ALL {len(modes)} modes + ZERO-LEAK aux grad OK! params={sum(p.numel() for p in m.parameters())/1e6:.2f}M")
    base.log("Bubble-Arch self-test PASSED!")


def main():
    if os.environ.get("BUBBLE_SELFTEST") == "1":
        self_test()
        return

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    base.log(f"GPU: {gpu_name} | dtype={AMP_DTYPE} | BUBBLE-TIME WAFER ATTENTION | L={SEQ_LEN}")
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

    base.log(f"\n=== ALL {len(ARMS)} BUBBLE ARMS DONE in {time.time()-t_all:.1f}s! ===")


if __name__ == "__main__":
    main()
