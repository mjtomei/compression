#!/usr/bin/env python3
"""Track 2 & 3: Ultra-Low-Latency Parallel Multi-Pass (1/2/4/8-Pass) W1.58 x A4 (ReLU^2 + SubLN)
Neural Cache-Line Compressor (64 B & 128 B) — Training + Bit-Exact Lossless Verification!

Zero Hash SRAM, zero multipliers, 100% BitLinearA (W1.58 ternary x INT4 [-7,+7]) + ReLU^2 + SubLN.
Supports:
  - 1P-Latent32 / 1P-Latent64 : 1 parallel neural decode pass from 32b/64b binary STE latent
  - 2P-Anchor8                : 8 spatial anchors (Kogge-Stone delta) -> 1 parallel pass (56 B)
  - 2P-EvenOdd                : 32 odd bytes (BF16 MSB / checkerboard) -> 1 parallel pass (32 B)
  - 2P-MSB16                  : 16 MSB bytes of 32b words -> 1 parallel pass (48 B)
  - 4P-Tree                   : Binary-tree bidirectional refinement (8 -> 8 -> 16 -> 32 B)
  - 4P-WordLane               : 32-bit word lanes MSB->LSB (lane 3 -> 2 -> 1 -> 0)
  - 8P-Stride8                : 8-way parallel 8-byte lanes (8 B/pass, causal + cross-word)
  - 8P-BiStride               : 8-pass bidirectional refinement (4->4->4->4->8->8->16->16 B)

Every trained model is evaluated across ALL 35 benchmark files (Silesia-12, Modern-7, Orig-10, MemTrace-6)
with 100% BIT-EXACT lossless encode->decode verification across:
  - Parallel Golomb-Rice (GR-Sub, GR-Xor)
  - Parallel 16-Table Canonical Huffman (Huff16-Res, Huff16-Top4)
  - Parallel K-Lane Bit-Renorm tANS (tANS-1L, tANS-4L, tANS-8L)
  - Hybrid 2-bit BDI-Fast + Neural selector
"""
import argparse
import ctypes
import gc
import heapq
import json
import math
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

WORK_DIR = Path.home() / "compression"
CORPUS_PATH = WORK_DIR / "data" / "_cache_univ_14dom_224mb.bin"
EVAL_NPZ = WORK_DIR / "data" / "eval_cache_35files.npz"
RESULTS_DIR = WORK_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

HAS_BF16 = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8
AMP_DTYPE = torch.bfloat16 if HAS_BF16 else torch.float16


# ==============================================================================
# Core Hardware Primitives: W1.58 Ternary x A4 (INT4 [-7,+7]) + ReLU^2 + SubLN
# ==============================================================================
class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)).to(x.dtype) * self.w


class BitLinearA(nn.Linear):
    """Exact BitNet b1.58 Ternary {-1, 0, +1} x Symmetric Per-Token INT4 (A4: [-7,+7]) Linear."""
    def __init__(self, in_features: int, out_features: int, bias: bool = False, act_bits: int = 4):
        super().__init__(in_features, out_features, bias=bias)
        self.act_bits = act_bits
        self.qmax = float((1 << (act_bits - 1)) - 1)

    def quant_weight(self):
        gamma = self.weight.abs().mean(dim=-1, keepdim=True).clamp_min(1e-5)
        w_q = torch.clamp(torch.round(self.weight / gamma), -1.0, 1.0)
        return w_q, gamma

    def quant_act(self, x: torch.Tensor) -> torch.Tensor:
        scale = x.abs().amax(dim=-1, keepdim=True).clamp_min(1e-5) / self.qmax
        x_q = torch.clamp(torch.round(x / scale), -self.qmax, self.qmax) * scale
        return x + (x_q - x).detach()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_q = self.quant_act(x)
        w_q, gamma = self.quant_weight()
        w_eff = self.weight + (w_q * gamma - self.weight).detach()
        return F.linear(x_q, w_eff, self.bias)


class GroupedTernaryTokenMix(nn.Module):
    """1-Hop Global Spatial & Cross-Word Mixer: G independent L x L W1.58 x A4 matrices!
    Covers local (+/-1, +/-2), 32-bit word-aligned (+/-4), 64-bit word-aligned (+/-8),
    and line-wide copy/broadcast in ONE multiplier-free ternary matmul hop (0 Hash SRAM!)."""
    def __init__(self, L: int, d_model: int, n_groups: int = 4, act_bits: int = 4):
        super().__init__()
        assert d_model % n_groups == 0
        self.L = L
        self.d_model = d_model
        self.n_groups = n_groups
        self.gdim = d_model // n_groups
        self.qmax = float((1 << (act_bits - 1)) - 1)
        # Parameter shape: [G, L, L] — only G*L*L ternary weights (e.g., 4*64*64 = 16,384!)
        self.weight = nn.Parameter(torch.empty(n_groups, L, L))
        nn.init.normal_(self.weight, mean=0.0, std=1.0 / math.sqrt(L))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, L, d] -> [B, G, gdim, L]
        B, L, D = x.shape
        xg = x.view(B, L, self.n_groups, self.gdim).permute(0, 2, 3, 1)  # [B, G, gdim, L]
        # Per-vector symmetric A4 quantization along L
        scale = xg.abs().amax(dim=-1, keepdim=True).clamp_min(1e-5) / self.qmax
        xq = torch.clamp(torch.round(xg / scale), -self.qmax, self.qmax) * scale
        x_eff = xg + (xq - xg).detach()
        # Per-row ternary weight quantization
        gamma = self.weight.abs().mean(dim=-1, keepdim=True).clamp_min(1e-5)
        wq = torch.clamp(torch.round(self.weight / gamma), -1.0, 1.0)
        w_eff = self.weight + (wq * gamma - self.weight).detach()  # [G, L_out, L_in]
        # Batched matmul: [B, G, gdim, L_in] @ [1, G, L_in, L_out] -> [B, G, gdim, L_out]
        y = torch.matmul(x_eff, w_eff.transpose(-2, -1).unsqueeze(0))
        return y.permute(0, 3, 1, 2).reshape(B, L, D)


class CacheMixerBlock(nn.Module):
    """3-Hop W1.58 x A4 (ReLU^2 + SubLN) Cache-Line Mixer Block (0 Hash SRAM, 0 multipliers):
      Hop 1: GroupedTernaryTokenMix(L, L) (global + local + word-strided spatial mix)
      Hop 2: BitLinearA(d, d_ff) -> ReLU^2 -> SubLN
      Hop 3: BitLinearA(d_ff, d)
    """
    def __init__(self, L: int, d_model: int, d_ff: int, n_groups: int = 4, act_bits: int = 4):
        super().__init__()
        self.n_tok = RMSNorm(d_model)
        self.tok_mix = GroupedTernaryTokenMix(L, d_model, n_groups=n_groups, act_bits=act_bits)

        self.n_ff = RMSNorm(d_model)
        self.w1 = BitLinearA(d_model, d_ff, bias=False, act_bits=act_bits)
        self.n_ff_mid = RMSNorm(d_ff)
        self.w2 = BitLinearA(d_ff, d_model, bias=False, act_bits=act_bits)
        self.qmax = float((1 << (act_bits - 1)) - 1)

    def forward(self, x: torch.Tensor, measure_sparsity: bool = False):
        x = x + self.tok_mix(self.n_tok(x))
        act = F.relu(self.w1(self.n_ff(x))).square()
        sp = None
        if measure_sparsity:
            sc = act.abs().amax(dim=-1, keepdim=True).clamp_min(1e-5) / self.qmax
            aq = torch.clamp(torch.round(act / sc), -self.qmax, self.qmax)
            sp = float((aq == 0).float().mean().item() * 100.0)
        x = x + self.w2(self.n_ff_mid(act))
        return x, sp


class UltraShallowCacheBlock(nn.Module):
    """3-Hop Total Ultra-Low-Latency Block (for 50K L1/L2 2-4 ns tier):
      Hop 1: GroupedTernaryTokenMix(L, L)
      Hop 2: BitLinearA(d, d_ff) -> ReLU^2 -> SubLN
      Hop 3: Directly into Head (or BitLinearA(d_ff, d))!
    """
    def __init__(self, L: int, d_model: int, d_ff: int, n_groups: int = 4, act_bits: int = 4):
        super().__init__()
        self.n_tok = RMSNorm(d_model)
        self.tok_mix = GroupedTernaryTokenMix(L, d_model, n_groups=n_groups, act_bits=act_bits)
        self.n_ff = RMSNorm(d_model)
        self.w1 = BitLinearA(d_model, d_ff, bias=False, act_bits=act_bits)
        self.n_ff_mid = RMSNorm(d_ff)
        self.qmax = float((1 << (act_bits - 1)) - 1)

    def forward(self, x: torch.Tensor, measure_sparsity: bool = False):
        x = x + self.tok_mix(self.n_tok(x))
        act = F.relu(self.w1(self.n_ff(x))).square()
        sp = None
        if measure_sparsity:
            sc = act.abs().amax(dim=-1, keepdim=True).clamp_min(1e-5) / self.qmax
            aq = torch.clamp(torch.round(act / sc), -self.qmax, self.qmax)
            sp = float((aq == 0).float().mean().item() * 100.0)
        return self.n_ff_mid(act), sp


# ==============================================================================
# Pass Schedules (Exact Disjoint Partitions of 0..L-1)
# ==============================================================================
def build_pass_schedule(name: str, L: int) -> list[list[int]]:
    """Returns list of K index lists covering 0..L-1 exactly once."""
    if name in ("1P-Latent32", "1P-Latent64"):
        return [list(range(L))]
    if name == "2P-Anchor8":
        g0 = [i for i in range(L) if i % 8 == 0]
        g1 = [i for i in range(L) if i % 8 != 0]
        return [g0, g1]
    if name == "2P-MSB16":
        g0 = [i for i in range(L) if i % 4 == 3]
        g1 = [i for i in range(L) if i % 4 != 3]
        return [g0, g1]
    if name == "2P-EvenOdd":
        g0 = [i for i in range(L) if i % 2 == 1]  # odd bytes = BF16 MSB + checkerboard!
        g1 = [i for i in range(L) if i % 2 == 0]
        return [g0, g1]
    if name == "4P-Tree":
        g0 = [i for i in range(L) if i % 8 == 0]
        g1 = [i for i in range(L) if i % 8 == 4]
        g2 = [i for i in range(L) if i % 4 == 2]
        g3 = [i for i in range(L) if i % 2 == 1]
        return [g0, g1, g2, g3]
    if name == "4P-WordLane":
        return [[i for i in range(L) if i % 4 == r] for r in (3, 2, 1, 0)]
    if name == "4P-WordLaneLE":
        return [[i for i in range(L) if i % 4 == r] for r in (0, 1, 2, 3)]
    if name == "8P-Stride8":
        return [[i for i in range(L) if i % 8 == r] for r in range(8)]
    if name == "8P-BiStride":
        g0 = [i for i in range(L) if i % 16 == 0]
        g1 = [i for i in range(L) if i % 16 == 8]
        g2 = [i for i in range(L) if i % 16 == 4]
        g3 = [i for i in range(L) if i % 16 == 12]
        g4 = [i for i in range(L) if i % 8 == 2]
        g5 = [i for i in range(L) if i % 8 == 6]
        g6 = [i for i in range(L) if i % 4 == 1]
        g7 = [i for i in range(L) if i % 4 == 3]
        return [g0, g1, g2, g3, g4, g5, g6, g7]
    raise ValueError(f"Unknown schedule: {name}")


# ==============================================================================
# Multi-Pass Parallel CacheNet-W1.58-A4 Model
# ==============================================================================
class ParallelCacheNet(nn.Module):
    def __init__(
        self,
        schedule_name: str,
        L: int = 64,
        d_model: int = 96,
        d_ff: int = 256,
        n_blocks: int = 2,
        n_groups: int = 4,
        act_bits: int = 4,
        ultra_shallow: bool = False,
        latent_bits: int = 0,
        use_copy_shortcut: bool = True,
        use_lz_copy: bool = False,
    ):
        super().__init__()
        self.schedule_name = schedule_name
        self.L = L
        self.d_model = d_model
        self.d_ff = d_ff
        self.n_blocks = n_blocks
        self.n_groups = n_groups
        self.act_bits = act_bits
        self.ultra_shallow = ultra_shallow
        self.latent_bits = latent_bits
        self.use_copy_shortcut = use_copy_shortcut and (latent_bits == 0)
        self.use_lz_copy = use_lz_copy and self.use_copy_shortcut
        self.copy_dim = 16 if self.use_lz_copy else 14

        self.groups = build_pass_schedule(schedule_name, L)
        self.K = len(self.groups)

        # Precompute binary known_mask [K, L] and target_mask [K, L]
        known = torch.zeros(self.K, L, dtype=torch.bool)
        target = torch.zeros(self.K, L, dtype=torch.bool)
        seen = torch.zeros(L, dtype=torch.bool)
        for p, g in enumerate(self.groups):
            known[p] = seen.clone()
            for idx in g:
                target[p, idx] = True
                seen[idx] = True
        assert seen.all()
        self.register_buffer("known_masks", known)
        self.register_buffer("target_masks", target)

        # Zero-MAC Input Embedding LUTs (256 = MASK token)
        self.byte_emb = nn.Embedding(257, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, L, d_model) * 0.02)
        self.pass_emb = nn.Embedding(max(self.K, 1), d_model)
        # 0-MAC Bigram & Bidirectional-Bracket & Word-Stride-4/8 Delta LUTs!
        self.bigram_emb = nn.Embedding(513, d_model)   # 512 = not available
        self.bracket_emb = nn.Embedding(513, d_model)  # (x[i-1], x[i+1]) XOR hash!
        self.wdelta4_emb = nn.Embedding(257, d_model)  # (x[i-4] - x[i-8]) & 255!
        nn.init.normal_(self.byte_emb.weight, std=0.05)
        nn.init.normal_(self.bigram_emb.weight, std=0.02)
        nn.init.normal_(self.bracket_emb.weight, std=0.02)
        nn.init.normal_(self.wdelta4_emb.weight, std=0.02)

        # Optional 1-Pass Binary STE Latent Encoder/Decoder (for 1P-Latent32 / 1P-Latent64)
        if latent_bits > 0:
            self.enc_tok = GroupedTernaryTokenMix(L, d_model, n_groups=n_groups, act_bits=act_bits)
            self.enc_norm = RMSNorm(d_model)
            self.enc_fc1 = BitLinearA(d_model, d_model, bias=False, act_bits=act_bits)
            self.enc_n2 = RMSNorm(d_model)
            self.enc_to_z = BitLinearA(d_model, latent_bits, bias=True, act_bits=act_bits)
            # Decoder expands latent_bits -> L x d_model via BitLinearA(latent_bits, d_model) + pos_emb!
            self.z_proj_pos = BitLinearA(latent_bits, L * (d_model // 4), bias=False, act_bits=act_bits)
            self.z_up = BitLinearA(d_model // 4, d_model, bias=False, act_bits=act_bits)

        if ultra_shallow:
            self.shallow_block = UltraShallowCacheBlock(L, d_model, d_ff, n_groups=n_groups, act_bits=act_bits)
            self.head = BitLinearA(d_ff, 256, bias=True, act_bits=act_bits)
            self.copy_gate = BitLinearA(d_ff, self.copy_dim, bias=True, act_bits=act_bits) if self.use_copy_shortcut else None
            self.blocks = nn.ModuleList()
            self.out_norm = None
        else:
            self.shallow_block = None
            self.blocks = nn.ModuleList([
                CacheMixerBlock(L, d_model, d_ff, n_groups=n_groups, act_bits=act_bits)
                for _ in range(n_blocks)
            ])
            self.out_norm = RMSNorm(d_model)
            self.head = BitLinearA(d_model, 256, bias=True, act_bits=act_bits)
            self.copy_gate = BitLinearA(d_model, self.copy_dim, bias=True, act_bits=act_bits) if self.use_copy_shortcut else None

    def count_params(self) -> dict:
        tot = sum(p.numel() for p in self.parameters())
        tern = 0
        for m in self.modules():
            if isinstance(m, (BitLinearA, GroupedTernaryTokenMix)):
                tern += m.weight.numel()
        emb = sum(m.weight.numel() for m in [self.byte_emb, self.bigram_emb, self.bracket_emb, self.wdelta4_emb, self.pass_emb])
        return {"total": tot, "ternary_weights": tern, "emb_lut_params": emb}

    def _build_input_features(self, x_u8: torch.Tensor, p: int) -> torch.Tensor:
        """Strictly causal zero-MAC embedding lookup using ONLY bytes in known_masks[p]."""
        B, L = x_u8.shape
        km = self.known_masks[p]  # [L] bool
        km_b = km.unsqueeze(0)    # [1, L]
        x_in = torch.where(km_b, x_u8, torch.full_like(x_u8, 256))
        h = self.byte_emb(x_in) + self.pos_emb + self.pass_emb.weight[p].view(1, 1, -1)

        # Zero-MAC causal left-bigram (x[i-1], x[i-2]) where BOTH are known
        x_m1 = F.pad(x_u8[:, :-1], (1, 0), value=0)
        x_m2 = F.pad(x_u8[:, :-2], (2, 0), value=0)
        km_m1 = F.pad(km[:-1], (1, 0), value=False)
        km_m2 = F.pad(km[:-2], (2, 0), value=False)
        bi_vld = (km_m1 & km_m2).unsqueeze(0)
        bi_idx = torch.where(bi_vld, ((x_m1 * 31) ^ (x_m2 * 7)) & 511, torch.full_like(x_u8, 512))
        h = h + self.bigram_emb(bi_idx)

        # Zero-MAC bidirectional bracket (x[i-1], x[i+1]) where BOTH are known
        x_p1 = F.pad(x_u8[:, 1:], (0, 1), value=0)
        km_p1 = F.pad(km[1:], (0, 1), value=False)
        br_vld = (km_m1 & km_p1).unsqueeze(0)
        br_idx = torch.where(br_vld, ((x_m1 * 37) ^ (x_p1 * 13)) & 511, torch.full_like(x_u8, 512))
        h = h + self.bracket_emb(br_idx)

        # Zero-MAC word-stride-4 delta (x[i-4] - x[i-8]) & 255 where BOTH are known
        x_m4 = F.pad(x_u8[:, :-4], (4, 0), value=0)
        x_m8 = F.pad(x_u8[:, :-8], (8, 0), value=0)
        km_m4 = F.pad(km[:-4], (4, 0), value=False)
        km_m8 = F.pad(km[:-8], (8, 0), value=False)
        wd_vld = (km_m4 & km_m8).unsqueeze(0)
        wd_idx = torch.where(wd_vld, (x_m4 - x_m8) & 255, torch.full_like(x_u8, 256))
        h = h + self.wdelta4_emb(wd_idx)
        return h

    def _compute_copy_candidates(self, x_u8: torch.Tensor, p: int):
        """Zero-SRAM, 0-extra-hop 14-candidate causal register-file copy/linear predictors!
        Returns cand_idx [B, L, 14] (int64 in 0..255) and cand_vld [1, L, 14] (float32 0/1)."""
        km = self.known_masks[p]  # [L] bool
        L = self.L

        def _shift(t, d):
            if d > 0:  # look left (i - d)
                return F.pad(t[..., :-d], (d, 0), value=0)
            else:      # look right (i + |d|)
                k = -d
                return F.pad(t[..., k:], (0, k), value=0)

        def _shift_m(m, d):
            if d > 0:
                return F.pad(m[:-d], (d, 0), value=False)
            else:
                k = -d
                return F.pad(m[k:], (0, k), value=False)

        offs = [1, -1, 2, -2, 4, -4, 8, -8, 16, -16]
        cands = []
        vlds = []
        for d in offs:
            cands.append(_shift(x_u8, d))
            vlds.append(_shift_m(km, d))

        # 4 exact arithmetic predictors: midpoint(i-1,i+1), linear(i-1,i-2), linear4(i-4,i-8), linear8(i-8,i-16)
        xm1, xp1 = _shift(x_u8, 1), _shift(x_u8, -1)
        mm1, mp1 = _shift_m(km, 1), _shift_m(km, -1)
        cands.append(((xm1 + xp1) >> 1) & 255)
        vlds.append(mm1 & mp1)

        xm2, mm2 = _shift(x_u8, 2), _shift_m(km, 2)
        cands.append((2 * xm1 - xm2) & 255)
        vlds.append(mm1 & mm2)

        xm4, xm8 = _shift(x_u8, 4), _shift(x_u8, 8)
        mm4, mm8 = _shift_m(km, 4), _shift_m(km, 8)
        cands.append((2 * xm4 - xm8) & 255)
        vlds.append(mm4 & mm8)

        xm16, mm16 = _shift(x_u8, 16), _shift_m(km, 16)
        cands.append((2 * xm8 - xm16) & 255)
        vlds.append(mm8 & mm16)

        if self.use_lz_copy:
            # Zero-SRAM Intra-Line Exact 2-Byte & 3-Byte Match Copy (strictly causal: only known positions!)
            B = x_u8.shape[0]
            dev = x_u8.device
            xm3, mm3 = _shift(x_u8, 3), _shift_m(km, 3)
            # Key2[i] = (x[i-1] << 8) | x[i-2], valid when mm1 & mm2
            k2 = (xm1 << 8) | xm2  # [B, L]
            k2_q_vld = (mm1 & mm2)  # [L]
            k2_src_vld = (km & mm1 & mm2)  # [L] (source j must have x[j], x[j-1], x[j-2] all known!)
            idx_l = torch.arange(L, device=dev)
            not_self = (idx_l[:, None] != idx_l[None, :])  # [L, L]
            # Prefer closest distance |i - j| (slight preference for j < i)
            dist = (idx_l[:, None] - idx_l[None, :]).abs().float() + (idx_l[None, :] > idx_l[:, None]).float() * 0.25
            base_score = float(L + 2) - dist  # higher = closer, always > 0

            # Exact 2-byte match [B, L, L]
            m2 = (k2.unsqueeze(2) == k2.unsqueeze(1)) & not_self.unsqueeze(0) & k2_q_vld.view(1, L, 1) & k2_src_vld.view(1, 1, L)
            any_m2 = m2.any(dim=-1)  # [B, L]
            s2 = torch.where(m2, base_score.unsqueeze(0), torch.full((1, 1, 1), -1.0, device=dev))
            best_j2 = s2.argmax(dim=-1)  # [B, L]
            cand_lz2 = torch.gather(x_u8, 1, best_j2)

            # Exact 3-byte match [B, L, L]
            m3 = m2 & (xm3.unsqueeze(2) == xm3.unsqueeze(1)) & mm3.view(1, L, 1) & mm3.view(1, 1, L)
            any_m3 = m3.any(dim=-1)
            s3 = torch.where(m3, base_score.unsqueeze(0), torch.full((1, 1, 1), -1.0, device=dev))
            best_j3 = s3.argmax(dim=-1)
            cand_lz3 = torch.gather(x_u8, 1, best_j3)

            cands.append(cand_lz2)
            cands.append(cand_lz3)
            # Stack fixed vlds [B, L, 14] + dynamic vlds [B, L, 2]
            cand_idx = torch.stack(cands, dim=-1)  # [B, L, 16]
            fixed_vld = torch.stack(vlds, dim=-1).unsqueeze(0).expand(B, -1, -1).float()
            dyn_vld = torch.stack([any_m2, any_m3], dim=-1).float()
            cand_vld = torch.cat([fixed_vld, dyn_vld], dim=-1)
            return cand_idx, cand_vld

        cand_idx = torch.stack(cands, dim=-1)                   # [B, L, 14]
        cand_vld = torch.stack(vlds, dim=-1).unsqueeze(0).float()  # [1, L, 14]
        return cand_idx, cand_vld

    def forward_pass(self, x_u8: torch.Tensor, p: int, measure_sparsity: bool = False):
        if self.latent_bits > 0:
            # 1-Pass Binary STE Latent Autoencoder Predictor
            B, L = x_u8.shape
            he = self.byte_emb(x_u8) + self.pos_emb
            he = he + self.enc_tok(self.enc_norm(he))
            he = F.relu(self.enc_fc1(self.enc_n2(he))).square()
            z_raw = self.enc_to_z(he.mean(dim=1))  # [B, latent_bits]
            z_hard = torch.where(z_raw >= 0.0, torch.ones_like(z_raw), -torch.ones_like(z_raw))
            z = z_hard + (torch.tanh(z_raw) - torch.tanh(z_raw).detach())
            h = self.z_up(self.z_proj_pos(z).view(B, L, self.d_model // 4)) + self.pos_emb
        else:
            h = self._build_input_features(x_u8, p)

        sps = []
        if self.ultra_shallow:
            h_head, sp = self.shallow_block(h, measure_sparsity=measure_sparsity)
            if sp is not None:
                sps.append(sp)
        else:
            for blk in self.blocks:
                h, sp = blk(h, measure_sparsity=measure_sparsity)
                if sp is not None:
                    sps.append(sp)
            h_head = self.out_norm(h)

        logits = self.head(h_head)
        if self.copy_gate is not None:
            cand_idx, cand_vld = self._compute_copy_candidates(x_u8, p)
            g = F.softplus(self.copy_gate(h_head).float()) * cand_vld
            logits = logits.float().scatter_add(-1, cand_idx, g)
        return logits, sps

    def forward_loss(self, x_u8: torch.Tensor):
        """Compute exact summed cross-entropy loss across all neural passes (p >= 1 for multi-pass, p=0 for 1P-Latent)."""
        start_p = 0 if self.latent_bits > 0 else 1
        tot_loss = 0.0
        tot_toks = 0
        for p in range(start_p, self.K):
            logits, _ = self.forward_pass(x_u8, p, measure_sparsity=False)
            t_idx = self.groups[p]
            l_sel = logits[:, t_idx, :]   # [B, |G_p|, 256]
            y_sel = x_u8[:, t_idx]        # [B, |G_p|]
            loss_p = F.cross_entropy(l_sel.reshape(-1, 256), y_sel.reshape(-1), reduction="sum")
            tot_loss = tot_loss + loss_p
            tot_toks += y_sel.numel()
        return tot_loss / float(tot_toks)


# ==============================================================================
# 0-Hop Kogge-Stone Pass-0 Static Prior (Marginal + Anchor-Delta)
# ==============================================================================
def fit_pass0_priors(corpus_u8: np.ndarray, g0: list[int], L: int, n_samples: int = 200000):
    """Fit exact static unigram P(x[g0[0]]) and Kogge-Stone delta P((x[g0[k]] - x[g0[k-1]]) & 255)
    from training corpus! Decodes in ~0.3 ns (3-level Kogge-Stone prefix adder, 0 neural hops!)."""
    rng = np.random.default_rng(7)
    max_start = len(corpus_u8) - L
    starts = rng.integers(0, max_start, size=n_samples)
    g0_arr = np.array(g0, dtype=np.int64)
    # Gather [n_samples, len(g0)]
    vals = corpus_u8[starts[:, None] + g0_arr[None, :]]
    c_first = np.bincount(vals[:, 0], minlength=256).astype(np.float64) + 1.0
    p_first = (c_first / c_first.sum()).astype(np.float32)

    if len(g0) > 1:
        deltas = (vals[:, 1:].astype(np.int32) - vals[:, :-1].astype(np.int32)) & 255
        c_delta = np.bincount(deltas.ravel(), minlength=256).astype(np.float64) + 1.0
        p_delta = (c_delta / c_delta.sum()).astype(np.float32)
    else:
        p_delta = p_first.copy()
    return p_first, p_delta


def apply_pass0_probs(lines_u8: np.ndarray, g0: list[int], p_first: np.ndarray, p_delta: np.ndarray, probs_out: np.ndarray):
    """Fill probs_out[:, g0, :] with strictly causal Pass-0 Kogge-Stone delta probabilities:
      - byte g0[0] uses p_first
      - byte g0[k] (k >= 1) uses p_delta shifted by x[g0[k-1]]!
    Wait: for strictly parallel decoding of Pass 0 without serial dependency inside Pass 0,
    we simply encode d[k] = (x[g0[k]] - x[g0[k-1]]) & 255 in parallel, then reconstruct x[g0]
    via a 3-level Kogge-Stone prefix sum (~0.3 ns, 0 neural hops)!
    Equivalently, P(x[g0[k]] = v | x[g0[k-1]]) = p_delta[(v - x[g0[k-1]]) & 255].
    """
    N = lines_u8.shape[0]
    probs_out[:, g0[0], :] = p_first[None, :]
    if len(g0) > 1:
        # Vectorized cyclic shift of p_delta by prev = lines_u8[:, g0[k-1]]
        idx_base = np.arange(256, dtype=np.int32)[None, :]  # [1, 256]
        for k in range(1, len(g0)):
            prev = lines_u8[:, g0[k - 1]].astype(np.int32)[:, None]  # [N, 1]
            # p(y | prev) = p_delta[(y - prev) & 255]
            probs_out[:, g0[k], :] = p_delta[(idx_base - prev) & 255]


# ==============================================================================
# Length-Limited (<=12b) Canonical Huffman Table Builder (Offline Pre-Baked 16 Tables)
# ==============================================================================
def build_length_limited_huff12(counts: np.ndarray) -> np.ndarray:
    """Build exact Kraft-valid canonical Huffman lengths in [1..12] for 256 symbols."""
    # Start with standard Huffman tree, then clamp lengths > 12 via Kraft redistribution
    w = np.maximum(counts.astype(np.float64), 1e-6)
    heap = [[w[i], [i]] for i in range(256)]
    heapq.heapify(heap)
    while len(heap) > 1:
        a = heapq.heappop(heap)
        b = heapq.heappop(heap)
        heapq.heappush(heap, [a[0] + b[0], a[1] + b[1]])
    # Actually compute exact depths cleanly
    parent = [-1] * 511
    h2 = [(float(w[i]), i) for i in range(256)]
    heapq.heapify(h2)
    nxt = 256
    while len(h2) > 1:
        w1, n1 = heapq.heappop(h2)
        w2, n2 = heapq.heappop(h2)
        parent[n1] = nxt
        parent[n2] = nxt
        heapq.heappush(h2, (w1 + w2, nxt))
        nxt += 1
    lens = np.zeros(256, dtype=np.int32)
    for i in range(256):
        d = 0
        cur = i
        while parent[cur] != -1:
            d += 1
            cur = parent[cur]
        lens[i] = max(1, d)

    # Clamp to max_len = 12 and adjust Kraft sum to exactly 4096
    max_l = 12
    lens = np.minimum(lens, max_l)
    kraft = int(np.sum(1 << (max_l - lens)))
    order_asc = np.argsort(w)  # least frequent first
    while kraft > (1 << max_l):
        # Increase length of least-frequent symbol with len < max_l
        for s in order_asc:
            if lens[s] < max_l:
                kraft -= (1 << (max_l - lens[s] - 1))
                lens[s] += 1
                if kraft <= (1 << max_l):
                    break
    order_desc = order_asc[::-1]  # most frequent first
    while kraft < (1 << max_l):
        rem = (1 << max_l) - kraft
        for s in order_desc:
            if lens[s] > 1:
                gain = 1 << (max_l - lens[s])
                if gain <= rem:
                    lens[s] -= 1
                    kraft += gain
                    break
    assert int(np.sum(1 << (max_l - lens))) == (1 << max_l)
    return lens.astype(np.uint8)


def fit_16_huff_tables(probs_cal: np.ndarray, raw_cal: np.ndarray, top_k: int = 4):
    """Fit 16 pre-baked length-limited (<=12b) canonical Huffman tables stratified by
    predicted entropy/peakedness (max_p quantiles -> 16 modes, 4-bit causal mode ID!)."""
    M = len(raw_cal)
    max_p = probs_cal.max(axis=-1)
    edges = np.array([0.02, 0.04, 0.07, 0.11, 0.16, 0.22, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.88, 0.94, 0.98], dtype=np.float32)
    mids = np.searchsorted(edges, max_p)

    topk = np.argsort(-probs_cal, axis=-1)[:, :max(top_k, 1)].astype(np.uint8)
    c0 = topk[:, 0]
    d = (raw_cal.astype(np.int16) - c0.astype(np.int16))
    d = ((d + 128) & 255) - 128
    zz = np.where(d >= 0, d * 2, -d * 2 - 1).astype(np.uint8)
    if top_k <= 1:
        syms = zz
    else:
        # Vectorized Top-K MTF symbol computation!
        matches = (topk == raw_cal[:, None])  # [M, K]
        any_hit = matches.any(axis=-1)
        hit_rank = np.argmax(matches, axis=-1)
        # For misses, count how many c[1..K-1] have zigzag(c[k], c[0]) < zz[i]
        d_c = (topk[:, 1:].astype(np.int16) - c0[:, None].astype(np.int16))
        d_c = ((d_c + 128) & 255) - 128
        zz_c = np.where(d_c >= 0, d_c * 2, -d_c * 2 - 1)
        cnt = (zz_c < zz[:, None]).sum(axis=-1)
        miss_sym = (top_k - 1) + zz.astype(np.int32) - cnt
        syms = np.where(any_hit, hit_rank, miss_sym).astype(np.uint8)

    tables = np.zeros((16, 256), dtype=np.uint8)
    for m in range(16):
        mask = (mids == m)
        cnts = np.bincount(syms[mask], minlength=256).astype(np.float64) + 0.5
        tables[m] = build_length_limited_huff12(cnts)
    return tables, edges


def zz_scalar(y: int, yh: int) -> int:
    d = ((int(y) - int(yh) + 128) & 255) - 128
    return (d * 2) if d >= 0 else (-d * 2 - 1)


# ==============================================================================
# C Library Loader for Bit-Exact Track 3 Entropy Coders
# ==============================================================================
_ENT_LIB = None
def get_ent_lib():
    global _ENT_LIB
    if _ENT_LIB is None:
        so = WORK_DIR / "libcache_entropy.so"
        c_src = WORK_DIR / "cache_entropy_coders.c"
        if not so.exists() or c_src.stat().st_mtime > so.stat().st_mtime:
            subprocess.check_call(["gcc", "-O3", "-march=native", "-shared", "-fPIC", str(c_src), "-o", str(so), "-lm"])
        lib = ctypes.CDLL(str(so))
        lib.gr_bench_batch.argtypes = [ctypes.c_void_p]*3 + [ctypes.c_int]*3 + [ctypes.POINTER(ctypes.c_int64)]
        lib.gr_bench_batch.restype = ctypes.c_int64
        lib.huff16_bench_batch.argtypes = [ctypes.c_void_p]*4 + [ctypes.c_int]*4 + [ctypes.POINTER(ctypes.c_int64)]
        lib.huff16_bench_batch.restype = ctypes.c_int64
        lib.huff16_topk_bench_batch.argtypes = [ctypes.c_void_p]*4 + [ctypes.c_int]*4 + [ctypes.POINTER(ctypes.c_int64)]
        lib.huff16_topk_bench_batch.restype = ctypes.c_int64
        lib.tans_klane_bench_batch.argtypes = [ctypes.c_void_p]*2 + [ctypes.c_int]*4 + [ctypes.POINTER(ctypes.c_int64)]
        lib.tans_klane_bench_batch.restype = ctypes.c_int64
        _ENT_LIB = lib
    return _ENT_LIB


def pick_optimal_gr_k(probs: np.ndarray, yhat: np.ndarray, use_xor: bool = False) -> np.ndarray:
    """Strictly causal choice of Golomb-Rice parameter k in {0..7} minimizing E_{y~p}[GR_len(r(y, yhat), k)]."""
    # probs: [N, L, 256], yhat: [N, L]
    N, L, _ = probs.shape
    # Precompute GR bitlength table [8, 256] for residual r in 0..255
    gr_len = np.zeros((8, 256), dtype=np.float32)
    r_vals = np.arange(256, dtype=np.int32)
    for k in range(7):
        q = r_vals >> k
        gr_len[k] = np.where(q < 8, q + 1 + k, 16).astype(np.float32)
    gr_len[7] = 8.0

    # Map probs(y) -> probs(r) for each (n, i)
    y_vals = np.arange(256, dtype=np.int32)[None, None, :]  # [1, 1, 256]
    yh = yhat.astype(np.int32)[..., None]                   # [N, L, 1]
    if use_xor:
        r_of_y = y_vals ^ yh
    else:
        d = ((y_vals - yh + 128) & 255) - 128
        r_of_y = np.where(d >= 0, d * 2, -d * 2 - 1)
    # Expected bitlength for each k: sum_y p(y) * gr_len[k, r(y)]
    best_k = np.full((N, L), 7, dtype=np.uint8)
    best_e = np.full((N, L), 8.001, dtype=np.float32)
    for k in range(7):
        e_k = (probs * gr_len[k][r_of_y]).sum(axis=-1)
        better = e_k < best_e
        best_e = np.where(better, e_k, best_e)
        best_k = np.where(better, k, best_k)
    return best_k


# ==============================================================================
# Full 35-File Bit-Exact Lossless Evaluation
# ==============================================================================
@torch.inference_mode()
def evaluate_full_35(
    model: ParallelCacheNet,
    eval_data: dict,
    p_first: np.ndarray,
    p_delta: np.ndarray,
    corpus_u8: np.ndarray,
    device: torch.device,
):
    model.eval()
    L = model.L
    lib = get_ent_lib()

    # 1. Calibrate 16 pre-baked canonical Huffman tables (Res & Top4) on 8000 random training-corpus lines
    rng = np.random.default_rng(999)
    cal_starts = rng.integers(0, len(corpus_u8) - L, size=4096)
    cal_lines = np.stack([corpus_u8[s : s + L] for s in cal_starts], axis=0)
    cal_probs, _ = infer_probs_batch(model, cal_lines, p_first, p_delta, device, measure_sparsity=False)
    # Subsample 80k byte positions for fast table fitting
    flat_p = cal_probs.reshape(-1, 256)[::3]
    flat_y = cal_lines.reshape(-1)[::3]
    huff_res_tbl, huff_edges = fit_16_huff_tables(flat_p, flat_y, top_k=1)
    huff_t4_tbl, _ = fit_16_huff_tables(flat_p, flat_y, top_k=4)
    huff_t16_tbl, _ = fit_16_huff_tables(flat_p, flat_y, top_k=16)

    # 2. Evaluate all 35 files across all metrics
    metrics = ["ce", "gr_sub", "gr_xor", "huff16_res", "huff16_top4", "huff16_top16", "tans_1L", "tans_2L", "tans_4L", "tans_8L"]
    res = {m: {"silesia12": {}, "modern7": {}, "orig10": {}, "memtrace6": {}} for m in metrics}
    res_sec8 = {m: {"silesia12": {}, "modern7": {}, "orig10": {}, "memtrace6": {}} for m in ["gr_sub", "huff16_top4", "huff16_top16", "tans_2L", "tans_4L"]}
    all_sparsities = []

    lat_bpb = model.latent_bits / float(L)  # exact latent header overhead in bpb (0 for multi-pass!)

    for key, arr in eval_data.items():
        sname, fname = key.split("__", 1)
        nlines = len(arr) // L
        lines = np.ascontiguousarray(arr[: nlines * L].reshape(nlines, L), dtype=np.uint8)
        probs, sp_list = infer_probs_batch(model, lines, p_first, p_delta, device, measure_sparsity=True)
        all_sparsities.extend(sp_list)

        # Exact Shannon CE (+ latent header bits if 1P-Latent!)
        py = np.take_along_axis(probs, lines[..., None], axis=-1).squeeze(-1).clip(1e-9)
        ce = float(-np.log2(py).mean()) + lat_bpb
        res["ce"][sname][fname] = round(ce, 4)

        # Top-16 candidates & causal 16-mode ID
        top16 = np.ascontiguousarray(np.argsort(-probs, axis=-1)[..., :16].astype(np.uint8))
        top4 = np.ascontiguousarray(top16[..., :4])
        yhat = np.ascontiguousarray(top4[..., 0])
        mids = np.ascontiguousarray(np.searchsorted(huff_edges, probs.max(axis=-1)).astype(np.uint8))

        k_sub = np.ascontiguousarray(pick_optimal_gr_k(probs, yhat, use_xor=False))
        k_xor = np.ascontiguousarray(pick_optimal_gr_k(probs, yhat, use_xor=True))

        denom = float(nlines * L)
        sec8 = ctypes.c_int64(0)

        def _adj(tot_bits_c: int, s8_bits_c: int):
            if tot_bits_c < 0:
                raise RuntimeError(f"BIT-EXACT VERIFY FAILED on {key}!")
            if model.latent_bits == 0:
                return round(tot_bits_c / denom, 4), round(s8_bits_c / denom, 4)
            bpb = min(tot_bits_c / denom + lat_bpb, 8.0 + 1.0 / L)
            s8_bpb = min(s8_bits_c / denom + lat_bpb, 8.0 + 4.0 / L)
            return round(bpb, 4), round(s8_bpb, 4)

        b = lib.gr_bench_batch(lines.ctypes.data, yhat.ctypes.data, k_sub.ctypes.data, nlines, L, 0, ctypes.byref(sec8))
        res["gr_sub"][sname][fname], res_sec8["gr_sub"][sname][fname] = _adj(b, sec8.value)

        b = lib.gr_bench_batch(lines.ctypes.data, yhat.ctypes.data, k_xor.ctypes.data, nlines, L, 1, ctypes.byref(sec8))
        res["gr_xor"][sname][fname], _ = _adj(b, sec8.value)

        b = lib.huff16_bench_batch(lines.ctypes.data, top4.ctypes.data, mids.ctypes.data, huff_res_tbl.ctypes.data, 16, nlines, L, 0, ctypes.byref(sec8))
        res["huff16_res"][sname][fname], _ = _adj(b, sec8.value)

        b = lib.huff16_bench_batch(lines.ctypes.data, top4.ctypes.data, mids.ctypes.data, huff_t4_tbl.ctypes.data, 16, nlines, L, 1, ctypes.byref(sec8))
        res["huff16_top4"][sname][fname], res_sec8["huff16_top4"][sname][fname] = _adj(b, sec8.value)

        b = lib.huff16_topk_bench_batch(lines.ctypes.data, top16.ctypes.data, mids.ctypes.data, huff_t16_tbl.ctypes.data, 16, nlines, L, 16, ctypes.byref(sec8))
        res["huff16_top16"][sname][fname], res_sec8["huff16_top16"][sname][fname] = _adj(b, sec8.value)

        probs_c = np.ascontiguousarray(probs, dtype=np.float32)
        b = lib.tans_klane_bench_batch(lines.ctypes.data, probs_c.ctypes.data, nlines, L, 1, 11, ctypes.byref(sec8))
        res["tans_1L"][sname][fname], _ = _adj(b, sec8.value)

        b = lib.tans_klane_bench_batch(lines.ctypes.data, probs_c.ctypes.data, nlines, L, 2, 9, ctypes.byref(sec8))
        res["tans_2L"][sname][fname], res_sec8["tans_2L"][sname][fname] = _adj(b, sec8.value)

        b = lib.tans_klane_bench_batch(lines.ctypes.data, probs_c.ctypes.data, nlines, L, 4, 10, ctypes.byref(sec8))
        res["tans_4L"][sname][fname], res_sec8["tans_4L"][sname][fname] = _adj(b, sec8.value)

        b = lib.tans_klane_bench_batch(lines.ctypes.data, probs_c.ctypes.data, nlines, L, 8, 9, ctypes.byref(sec8))
        res["tans_8L"][sname][fname], _ = _adj(b, sec8.value)

    summary = {"a4_zero_sparsity_pct": round(float(np.mean(all_sparsities)) if all_sparsities else 0.0, 2)}
    for m in metrics:
        s12 = float(np.mean(list(res[m]["silesia12"].values())))
        m7  = float(np.mean(list(res[m]["modern7"].values())))
        o10 = float(np.mean(list(res[m]["orig10"].values())))
        mt6 = float(np.mean(list(res[m]["memtrace6"].values())))
        avg29 = float(np.mean(
            list(res[m]["silesia12"].values()) +
            list(res[m]["modern7"].values()) +
            list(res[m]["orig10"].values())
        ))
        summary[m] = {
            "silesia12": round(s12, 4),
            "modern7": round(m7, 4),
            "orig10": round(o10, 4),
            "avg29": round(avg29, 4),
            "avg29_ratio": round(8.0 / avg29, 3),
            "memtrace6": round(mt6, 4),
            "memtrace6_ratio": round(8.0 / mt6, 3),
            "per_suite": res[m],
        }
    summary["sec8"] = {}
    for m in ["gr_sub", "huff16_top4", "huff16_top16", "tans_2L", "tans_4L"]:
        avg29_s8 = float(np.mean(
            list(res_sec8[m]["silesia12"].values()) +
            list(res_sec8[m]["modern7"].values()) +
            list(res_sec8[m]["orig10"].values())
        ))
        summary["sec8"][m] = round(avg29_s8, 4)
    return summary


@torch.inference_mode()
def infer_probs_batch(
    model: ParallelCacheNet,
    lines_u8: np.ndarray,
    p_first: np.ndarray,
    p_delta: np.ndarray,
    device: torch.device,
    measure_sparsity: bool = False,
    bs: int = 256,
):
    N, L = lines_u8.shape
    probs_out = np.empty((N, L, 256), dtype=np.float32)
    sp_all = []
    if model.latent_bits == 0:
        apply_pass0_probs(lines_u8, model.groups[0], p_first, p_delta, probs_out)
        start_p = 1
    else:
        start_p = 0

    for i in range(0, N, bs):
        xb = torch.from_numpy(lines_u8[i : i + bs].astype(np.int64)).to(device)
        for p in range(start_p, model.K):
            with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=(device.type == "cuda")):
                logits, sps = model.forward_pass(xb, p, measure_sparsity=measure_sparsity)
            if measure_sparsity:
                sp_all.extend(sps)
            t_idx = model.groups[p]
            pr = F.softmax(logits[:, t_idx, :].float(), dim=-1).cpu().numpy()
            probs_out[i : i + bs, t_idx, :] = pr
    return probs_out, sp_all


# ==============================================================================
# Training Driver
# ==============================================================================
def train_arm(arm_cfg: dict, corpus_u8: np.ndarray, eval_data: dict, device: torch.device, save_ckpt: bool = False):
    name = arm_cfg["name"]
    L = arm_cfg.get("L", 64)
    steps = arm_cfg.get("steps", 6000)
    bs = arm_cfg.get("batch_size", 512)
    lr = arm_cfg.get("lr", 3e-3)

    torch.manual_seed(42)
    np.random.seed(42)
    t0 = time.perf_counter()

    model = ParallelCacheNet(
        schedule_name=arm_cfg["schedule"],
        L=L,
        d_model=arm_cfg["d_model"],
        d_ff=arm_cfg["d_ff"],
        n_blocks=arm_cfg["n_blocks"],
        n_groups=arm_cfg.get("n_groups", 4),
        act_bits=arm_cfg.get("act_bits", 4),
        ultra_shallow=arm_cfg.get("ultra_shallow", False),
        latent_bits=arm_cfg.get("latent_bits", 0),
        use_copy_shortcut=arm_cfg.get("use_copy_shortcut", True),
        use_lz_copy=arm_cfg.get("use_lz_copy", False),
    ).to(device)

    pinfo = model.count_params()
    p_first, p_delta = fit_pass0_priors(corpus_u8, model.groups[0], L)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4, betas=(0.9, 0.95), fused=(device.type == "cuda"))
    max_start = len(corpus_u8) - L - 1
    rng = np.random.default_rng(42)
    # Pre-load corpus on CPU for super-fast random 64B/128B line slicing
    offsets = np.arange(L, dtype=np.int64)[None, :]

    model.train()
    ema_loss = None
    for step in range(1, steps + 1):
        # Cosine LR schedule with 200-step warmup
        if step <= 200:
            cur_lr = lr * (step / 200.0)
        else:
            prog = (step - 200) / max(1, steps - 200)
            cur_lr = lr * (0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        starts = rng.integers(0, max_start, size=bs)
        # Mix 50% 64B-aligned and 50% arbitrary-offset cache lines for robustness!
        starts[: bs // 2] = (starts[: bs // 2] // L) * L
        batch_np = corpus_u8[starts[:, None] + offsets]
        xb = torch.from_numpy(batch_np.astype(np.int64)).to(device, non_blocking=True)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=(device.type == "cuda")):
            loss = model.forward_loss(xb)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        bpb_val = float(loss.item() / math.log(2.0))
        ema_loss = bpb_val if ema_loss is None else 0.97 * ema_loss + 0.03 * bpb_val
        if step % max(1, steps // 4) == 0 or step == steps:
            print(
                f"  [{name:22s}] step {step:5d}/{steps} | neural_ema={ema_loss:.4f} bpb | "
                f"lr={cur_lr:.2e} | {time.perf_counter()-t0:.1f}s",
                flush=True,
            )

    train_s = time.perf_counter() - t0
    ev = evaluate_full_35(model, eval_data, p_first, p_delta, corpus_u8, device)
    ev["arm"] = arm_cfg
    ev["params"] = pinfo
    ev["train_sec"] = round(train_s, 1)

    if save_ckpt:
        ckpt_p = RESULTS_DIR / f"cache_net_{name}.pt"
        torch.save({
            "model": model.state_dict(),
            "arm": arm_cfg,
            "p_first": p_first,
            "p_delta": p_delta,
        }, ckpt_p)

    print(
        f"==> [{name:22s}] Tern={pinfo['ternary_weights']/1e3:5.1f}K (Tot={pinfo['total']/1e3:5.1f}K) | "
        f"A4==0={ev['a4_zero_sparsity_pct']:5.1f}% | "
        f"CE={ev['ce']['avg29']:.3f} | GR={ev['gr_sub']['avg29']:.3f} | "
        f"Huff4={ev['huff16_top4']['avg29']:.3f} | Huff16={ev['huff16_top16']['avg29']:.3f} ({ev['huff16_top16']['avg29_ratio']:.2f}x) | "
        f"tANS2L={ev['tans_2L']['avg29']:.3f} | tANS1L={ev['tans_1L']['avg29']:.3f} ({ev['tans_1L']['avg29_ratio']:.2f}x) | "
        f"MemT6(H16)={ev['huff16_top16']['memtrace6']:.3f} ({ev['huff16_top16']['memtrace6_ratio']:.2f}x) [{time.perf_counter()-t0:.1f}s]",
        flush=True,
    )
    del model, opt
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return ev


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", choices=["phase1", "scale", "b128", "all"], default="phase1")
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--save-ckpts", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | AMP: {AMP_DTYPE} | Corpus: {CORPUS_PATH}", flush=True)

    corpus_u8 = np.fromfile(CORPUS_PATH, dtype=np.uint8)
    eval_npz = np.load(EVAL_NPZ)
    eval_data = {k: eval_npz[k] for k in eval_npz.files}
    print(f"Loaded corpus: {len(corpus_u8)/1e6:.1f} MB | Eval files: {len(eval_data)}", flush=True)

    # Phase 1: 9-Arm Pass-Schedule Showdown at ~150K ternary params, 1-Block 4-Hop (64 B cache lines)
    phase1_arms = [
        dict(name="01_1P_Latent32_150K",   schedule="1P-Latent32", L=64, d_model=128, d_ff=320, n_blocks=1, n_groups=4, latent_bits=32, steps=args.steps),
        dict(name="02_1P_Latent64_150K",   schedule="1P-Latent64", L=64, d_model=128, d_ff=256, n_blocks=1, n_groups=4, latent_bits=64, steps=args.steps),
        dict(name="03_2P_Anchor8_150K",    schedule="2P-Anchor8",  L=64, d_model=128, d_ff=384, n_blocks=1, n_groups=4, steps=args.steps),
        dict(name="04_2P_MSB16_150K",      schedule="2P-MSB16",    L=64, d_model=128, d_ff=384, n_blocks=1, n_groups=4, steps=args.steps),
        dict(name="05_2P_EvenOdd_150K",    schedule="2P-EvenOdd",  L=64, d_model=128, d_ff=384, n_blocks=1, n_groups=4, steps=args.steps),
        dict(name="06_4P_Tree_150K",       schedule="4P-Tree",     L=64, d_model=128, d_ff=384, n_blocks=1, n_groups=4, steps=args.steps),
        dict(name="07_4P_WordLane_150K",   schedule="4P-WordLane", L=64, d_model=128, d_ff=384, n_blocks=1, n_groups=4, steps=args.steps),
        dict(name="08_8P_Stride8_150K",    schedule="8P-Stride8",  L=64, d_model=128, d_ff=384, n_blocks=1, n_groups=4, steps=args.steps),
        dict(name="09_8P_BiStride_150K",   schedule="8P-BiStride", L=64, d_model=128, d_ff=384, n_blocks=1, n_groups=4, steps=args.steps),
    ]

    # Phase 2: Model-Size & Depth Pareto Scaling (50K 3-Hop vs 150K 2-Block 7-Hop vs 500K 1-Block 4-Hop vs 500K 2-Block 7-Hop)
    scale_arms = [
        dict(name="10_2P_EvenOdd_50K_3Hop",   schedule="2P-EvenOdd",  L=64, d_model=64,  d_ff=128, n_blocks=1, n_groups=4, ultra_shallow=True,  steps=args.steps),
        dict(name="11_4P_Tree_50K_3Hop",      schedule="4P-Tree",     L=64, d_model=64,  d_ff=128, n_blocks=1, n_groups=4, ultra_shallow=True,  steps=args.steps),
        dict(name="12_8P_BiStride_50K_3Hop",  schedule="8P-BiStride", L=64, d_model=64,  d_ff=128, n_blocks=1, n_groups=4, ultra_shallow=True,  steps=args.steps),
        dict(name="13_4P_Tree_150K_2Blk",     schedule="4P-Tree",     L=64, d_model=96,  d_ff=256, n_blocks=2, n_groups=4, steps=args.steps),
        dict(name="14_4P_Tree_500K_1Blk",     schedule="4P-Tree",     L=64, d_model=224, d_ff=768, n_blocks=1, n_groups=8, steps=int(args.steps * 1.5)),
        dict(name="15_4P_Tree_500K_2Blk",     schedule="4P-Tree",     L=64, d_model=176, d_ff=512, n_blocks=2, n_groups=8, steps=int(args.steps * 1.5)),
        dict(name="16_8P_BiStride_500K_2Blk", schedule="8P-BiStride", L=64, d_model=176, d_ff=512, n_blocks=2, n_groups=8, steps=int(args.steps * 1.5)),
        dict(name="17_8P_Stride8_500K_2Blk",  schedule="8P-Stride8",  L=64, d_model=176, d_ff=512, n_blocks=2, n_groups=8, steps=int(args.steps * 1.5)),
    ]

    # Phase 3: 128 B Memory-Block Models (2/4/8-Pass)
    b128_arms = [
        dict(name="18_128B_2P_EvenOdd_250K",  schedule="2P-EvenOdd",  L=128, d_model=128, d_ff=384, n_blocks=1, n_groups=4, batch_size=256, steps=args.steps),
        dict(name="19_128B_4P_Tree_250K",     schedule="4P-Tree",     L=128, d_model=128, d_ff=384, n_blocks=1, n_groups=4, batch_size=256, steps=args.steps),
        dict(name="20_128B_4P_Tree_500K_2Blk",schedule="4P-Tree",     L=128, d_model=160, d_ff=448, n_blocks=2, n_groups=4, batch_size=256, steps=int(args.steps * 1.5)),
        dict(name="21_128B_8P_BiStride_500K", schedule="8P-BiStride", L=128, d_model=160, d_ff=448, n_blocks=2, n_groups=4, batch_size=256, steps=int(args.steps * 1.5)),
    ]

    if args.sweep == "phase1":
        arms = phase1_arms
        out_name = "cache_neural_phase1_results.json"
    elif args.sweep == "scale":
        arms = scale_arms
        out_name = "cache_neural_scale_results.json"
    elif args.sweep == "b128":
        arms = b128_arms
        out_name = "cache_neural_b128_results.json"
    else:
        arms = phase1_arms + scale_arms + b128_arms
        out_name = "cache_neural_all_results.json"

    out_path = RESULTS_DIR / out_name
    results = json.loads(out_path.read_text()) if out_path.exists() else {}

    for arm in arms:
        ev = train_arm(arm, corpus_u8, eval_data, device, save_ckpt=args.save_ckpts)
        results[arm["name"]] = ev
        out_path.write_text(json.dumps(results, indent=2))
        print(f"  [saved -> {out_path}]", flush=True)


if __name__ == "__main__":
    main()
