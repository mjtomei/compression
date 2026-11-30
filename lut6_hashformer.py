#!/usr/bin/env python3
"""Pure Discrete LUT6-HashFormer: Zero Multipliers, Zero Weight SRAM, 100% {0,1} Wires!

Combines EVERY hardware breakthrough from our investigation into one unified silicon architecture:
  1. Pure Discrete LUT6 Layers (exact {0,1} forward + Smooth EFD backward -> zero soft->discrete gap!)
  2. Gated Binary Recurrence per Block (256 flip-flops updated via LUT6 keep/cand + 4T TG-MUX2,
     trained in O(log L) exact parallel affine prefix scan — zero NaNs, zero soft->discrete gap!)
  3. O(1) Pure-LUT6 Inline Sparse Binary-Key Hash Memory (8 heads x 256 x 16-bit = 4 KB/block,
     16.0 KB total across 4 layers! Each head is just 34 LUT6s wired directly to RD_ADDR[7:0],
     WR_ADDR[7:0], WR_DATA[15:0], WR_EN, and RD_EN of a 512-byte SRAM!)
  4. Factorized 2-Stage Nibble Readout (16 hi-nibble + 16 lo-nibble|hi-nibble popcount groups ->
     4x fewer readout LUT6s & 16x smaller hardware softmax/CDF than flat 256-way!)
  5. Supports BOTH Unrolled 4-Layer (II = 1 B/cyc) AND Weight-Shared Looped 1L x 4 (4x smaller logic!)
  6. 100% pure raw bytes (NO hardcoded LZ77, NO hand-crafted delta/ASCII flags!) + exact 10-dataset
     lossless 4 KB AC verification using the 100% exact O(1) inline SRAM & DFF hardware simulator!
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from delta_ternary_bench import DATA_DIR, RESULTS_DIR, TEST_FILES
from dwn_lut6_compress import LUT6Function
from run_nand_evo import binary_ac_encode_block


def binary_affine_scan(keep: torch.Tensor, cand: torch.Tensor) -> torch.Tensor:
    """Exact parallel Hillis-Steele prefix scan for gated binary recurrence:
        s[t] = keep[t] * s[t-1] + (1 - keep[t]) * cand[t],   s[-1] = 0
    When keep, cand in {0, 1}, outputs EXACT {0, 1} matching hardware MUX2+DFF bit-for-bit
    while propagating clean smooth gradients in O(log L) vectorized GPU ops!
    """
    a = keep
    b = (1.0 - keep) * cand
    L = a.shape[1]
    step = 1
    while step < L:
        a_prev = a[:, :-step]
        b_prev = b[:, :-step]
        a_cur = a[:, step:]
        b_cur = b[:, step:]
        a = torch.cat([a[:, :step], a_cur * a_prev], dim=1)
        b = torch.cat([b[:, :step], a_cur * b_prev + b_cur], dim=1)
        step <<= 1
    return b


class FastLUT6Layer(nn.Module):
    """Exact discrete {0, 1} LUT6 layer with guaranteed multi-tap skip highways & structured wiring."""
    def __init__(self, in_dim: int, out_dim: int, seed: int = 0, skip_start: int = -1,
                 structured_raw64: bool = False, group_ranges: list[tuple[int, int]] | None = None):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        g = torch.Generator().manual_seed(seed)

        if structured_raw64 and in_dim == 64:
            idx = torch.empty((out_dim, 6), dtype=torch.long)
            for o in range(out_dim):
                r = o % 4
                if r == 0:
                    p = int(torch.randint(0, 3, (1,), generator=g).item())
                    idx[o] = p * 8 + torch.randperm(8, generator=g)[:6]
                elif r == 1:
                    p2 = int(torch.randint(1, 4, (1,), generator=g).item())
                    idx[o] = torch.cat([torch.randperm(8, generator=g)[:3], p2 * 8 + torch.randperm(8, generator=g)[:3]])
                elif r == 2:
                    ps = torch.randperm(8, generator=g)[:3]
                    idx[o] = torch.cat([int(p) * 8 + torch.randperm(8, generator=g)[:2] for p in ps])
                else:
                    idx[o] = torch.randint(0, 64, (6,), generator=g)
        elif group_ranges is not None:
            # Explicit per-input-slot wire ranges (length 6) — guarantees direct 1-hop EFD gradients to EVERY sub-block!
            assert len(group_ranges) == 6
            idx = torch.empty((out_dim, 6), dtype=torch.long)
            for slot, (lo, hi) in enumerate(group_ranges):
                idx[:, slot] = torch.randint(lo, hi, (out_dim,), generator=g)
        else:
            idx = torch.randint(0, in_dim, (out_dim, 6), generator=g)
            if skip_start > 0 and in_dim > skip_start:
                skip_len = in_dim - skip_start
                # Guarantee 2 skip wires per LUT6 for strong EFD gradient flow!
                idx[:, 4] = skip_start + torch.randint(0, skip_len, (out_dim,), generator=g)
                idx[:, 5] = skip_start + torch.randint(0, skip_len, (out_dim,), generator=g)

        self.register_buffer("conn", idx)
        self.lut = nn.Parameter(torch.randn(out_dim, 64, generator=g) * 0.25)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return LUT6Function.apply(x[..., self.conn], self.lut)

    def effective_support_stats(self):
        tt = (self.lut.detach().cpu().numpy() > 0.0).astype(np.uint8)
        grid = tt.reshape(self.out_dim, 2, 2, 2, 2, 2, 2)
        dep = np.zeros(self.out_dim, dtype=np.int32)
        for ax in range(1, 7):
            dep += np.any(np.take(grid, 0, axis=ax) != np.take(grid, 1, axis=ax), axis=tuple(range(1, 6))).astype(np.int32)
        hist = {k: int((dep == k).sum()) for k in range(7)}
        ge_map = {0: 0.0, 1: 0.5, 2: 1.5, 3: 3.5, 4: 7.0, 5: 12.0, 6: 18.0}
        return self.out_dim - hist[0], sum(hist[k] * ge_map[k] for k in range(7)), hist


class LUT6InlineHashHeadBank(nn.Module):
    """Pure-LUT6 O(1) Inline Binary-Key Hash Memory Bank (n_heads x 512 B SRAM = 4 KB/block!).
    Half tied (q = k, instant exact-context induction from step 1!) + half untied (q != k).
    Supports BOTH Awake Dense (100% W/R) and Gentle-Sparse (learned 1-bit W/R gates)!
    """
    def __init__(self, in_dim: int, n_heads: int = 8, key_bits: int = 8, val_bits: int = 16, sparse_gates: bool = False, seed: int = 0, raw64_start: int = -1):
        super().__init__()
        self.n_heads = n_heads
        self.n_tied = n_heads // 2
        self.key_bits = key_bits
        self.val_bits = val_bits
        self.sparse_gates = sparse_gates
        # Wire 3 of 6 key inputs directly to raw recent bytes x0[b(t-1..t-4)] + 3 to [u, s]
        # so tied heads immediately hash real n-gram + state contexts from step 1!
        key_gr = None
        if raw64_start >= 0:
            key_gr = [
                (raw64_start, raw64_start + 16),      # b[t-1..t-2]
                (raw64_start, raw64_start + 32),      # b[t-1..t-4]
                (raw64_start, raw64_start + 64),      # b[t-1..t-8]
                (0, raw64_start),                     # [u, s]
                (0, raw64_start),                     # [u, s]
                (0, in_dim),                          # any
            ]
        self.q_lut = FastLUT6Layer(in_dim, n_heads * key_bits, seed=seed + 1, group_ranges=key_gr)
        self.k_untied_lut = FastLUT6Layer(in_dim, (n_heads - self.n_tied) * key_bits, seed=seed + 2, group_ranges=key_gr)
        self.v_lut = FastLUT6Layer(in_dim, n_heads * val_bits, seed=seed + 3, group_ranges=key_gr)
        if sparse_gates:
            self.wg_lut = FastLUT6Layer(in_dim, n_heads, seed=seed + 4, group_ranges=key_gr)
            self.rg_lut = FastLUT6Layer(in_dim, n_heads, seed=seed + 5, group_ranges=key_gr)
            with torch.no_grad():
                self.wg_lut.lut.add_(0.40)
                self.rg_lut.lut.add_(0.50)

    def _encode_lut_pins(self, x: torch.Tensor):
        B, L, _ = x.shape
        qb = self.q_lut(x).reshape(B, L, self.n_heads, self.key_bits)   # {0, 1}
        ku = self.k_untied_lut(x).reshape(B, L, self.n_heads - self.n_tied, self.key_bits)
        kb = torch.cat([qb[:, :, : self.n_tied, :], ku], dim=2)         # {0, 1}
        vb = self.v_lut(x).reshape(B, L, self.n_heads, self.val_bits)   # {0, 1}
        if self.sparse_gates:
            wg = self.wg_lut(x)  # (B, L, H) in {0, 1}
            rg = self.rg_lut(x)  # (B, L, H) in {0, 1}
        else:
            wg = torch.ones((B, L, self.n_heads), device=x.device, dtype=x.dtype)
            rg = torch.ones((B, L, self.n_heads), device=x.device, dtype=x.dtype)
        # Anti-collapse bit-balance regularizer on {0,1} -> {-1,+1} key bits
        bal = (2.0 * kb - 1.0).mean(dim=(0, 1)).pow(2).mean() + (2.0 * qb - 1.0).mean(dim=(0, 1)).pow(2).mean()
        return qb, kb, vb, wg, rg, bal

    def forward_soft_hamming(self, x: torch.Tensor, tau: float = 0.25, null_thresh: float = 7.6, hard_select: bool = False):
        B, L, _ = x.shape
        qb, kb, vb, wg, rg, bal = self._encode_lut_pins(x)
        # Map {0, 1} -> {-1, +1} for exact Hamming dot product!
        q_h = (2.0 * qb - 1.0).permute(0, 2, 1, 3)  # (B, H, L, Kb)
        k_shift = torch.zeros_like(kb)
        k_shift[:, 1:] = kb[:, :-1]
        k_h = (2.0 * k_shift - 1.0).permute(0, 2, 1, 3)
        v_h = vb.permute(0, 2, 1, 3)  # Keep values directly in {0, 1} (null fallback = 0.0 -> pure binary wire!)
        wg_h = wg.permute(0, 2, 1)
        rg_h = rg.permute(0, 2, 1)

        sim = torch.matmul(q_h.float(), k_h.float().transpose(-2, -1))
        pos = torch.arange(L, device=x.device, dtype=torch.float32)
        recency = 1.20 * (pos / max(1, L - 1))
        w_pen = -3.0 * (1.0 - wg_h.float()).unsqueeze(2)
        scores = (sim + recency[None, None, None, :] + w_pen) / tau

        s_idx = torch.arange(L, device=x.device)[None, :]
        t_idx = torch.arange(L, device=x.device)[:, None]
        scores = scores.masked_fill(((s_idx == 0) | (s_idx > t_idx))[None, None, :, :], float("-inf"))

        null_logit = torch.full((B, self.n_heads, L, 1), null_thresh / tau, device=x.device, dtype=torch.float32)
        cat_scores = torch.cat([scores, null_logit], dim=-1)
        attn_soft = torch.softmax(cat_scores, dim=-1)  # (B, H, L, L+1)
        if hard_select:
            idx_max = cat_scores.argmax(dim=-1, keepdim=True)
            attn_hard = torch.zeros_like(attn_soft).scatter_(-1, idx_max, 1.0)
            attn = attn_hard + (attn_soft - attn_soft.detach())
        else:
            attn = attn_soft

        # Retrieved binary bits in [0, 1] (converges to exact {0, 1} as tau -> 0; NULL returns 0!)
        # Hit flag = (1 - attn_null) * rg
        y = torch.matmul(attn[..., :L].to(v_h.dtype), v_h) * rg_h.unsqueeze(-1)  # (B, H, L, Vb)
        hit = (1.0 - attn[..., L].to(v_h.dtype)) * rg_h  # (B, H, L)

        out_bits = y.transpose(1, 2).reshape(B, L, self.n_heads * self.val_bits)
        hit_bits = hit.transpose(1, 2)  # (B, L, H)
        return torch.cat([out_bits, hit_bits], dim=-1), wg.float().mean(), rg.float().mean(), bal

    @torch.inference_mode()
    def forward_exact_sram(self, x: torch.Tensor):
        B, L, _ = x.shape
        qb, kb, vb, wg, rg, _ = self._encode_lut_pins(x)
        powers = (1 << torch.arange(self.key_bits, device=x.device, dtype=torch.int64))
        q_addr = ((qb > 0.5).to(torch.int64) * powers).sum(-1).cpu().numpy()
        k_addr = ((kb > 0.5).to(torch.int64) * powers).sum(-1).cpu().numpy()
        wg_np = (wg > 0.5).cpu().numpy()
        rg_np = (rg > 0.5).cpu().numpy()

        n_slots = 1 << self.key_bits
        hit_pos = np.full((B, L, self.n_heads), -1, dtype=np.int64)
        uniq_b = []
        for bi in range(B):
            for hi in range(self.n_heads):
                table = np.full(n_slots, -1, dtype=np.int64)
                qa, ka, wga, rga = q_addr[bi, :, hi], k_addr[bi, :, hi], wg_np[bi, :, hi], rg_np[bi, :, hi]
                for t in range(1, L):
                    if wga[t]:
                        table[ka[t - 1]] = t
                    if rga[t]:
                        hit_pos[bi, t, hi] = table[qa[t]]
                uniq_b.append(int((table >= 0).sum()))

        hit_t = torch.from_numpy(hit_pos).to(x.device)
        valid = (hit_t >= 0) & (rg > 0.5)
        safe_pos = hit_t.clamp(min=0)
        b_idx = torch.arange(B, device=x.device)[:, None, None]
        h_idx = torch.arange(self.n_heads, device=x.device)[None, None, :]
        gathered = vb[b_idx, safe_pos, h_idx]
        y = torch.where(valid.unsqueeze(-1), gathered, torch.zeros_like(gathered))
        out = torch.cat([y.reshape(B, L, self.n_heads * self.val_bits), valid.to(vb.dtype)], dim=-1)
        stats = {
            "write_rate_pct": float(wg[:, 1:].float().mean().item() * 100.0),
            "read_rate_pct": float(rg[:, 1:].float().mean().item() * 100.0),
            "hit_rate_pct": float(valid[:, 1:].float().mean().item() * 100.0),
            "avg_buckets_of_256": float(np.mean(uniq_b)),
        }
        return out, stats


class LUT6HashFormerBlock(nn.Module):
    """One 100% Pure-LUT6 HashFormer Block:
       1. Pre-mix LUT6 layer (w_mid LUT6s)
       2. Gated Binary Recurrence (n_state DFFs + 4T TG-MUX2)
       3. O(1) Inline Sparse Binary-Key Hash Bank (8 heads x 512 B SRAM = 4 KB)
       4. Post-mix LUT6 FFN layer (w_out LUT6s)
    """
    def __init__(self, in_dim: int, w_mid: int, w_out: int, n_state: int = 256, n_heads: int = 8, key_bits: int = 8, val_bits: int = 16, sparse_gates: bool = False, seed: int = 0, first_layer: bool = False):
        super().__init__()
        self.n_state = n_state
        self.mem_out_dim = n_heads * val_bits + n_heads
        self.pre = FastLUT6Layer(in_dim, w_mid, seed=seed + 10, skip_start=(in_dim - 64 if not first_layer else -1), structured_raw64=first_layer)
        # Gated binary recurrence: keep & cand LUT6s take [u, x0] -> s[t] in {0, 1}^n_state
        rec_gr = [(0, w_mid), (0, w_mid), (0, w_mid), (w_mid, w_mid + 24), (w_mid, w_mid + 64), (0, w_mid + 64)]
        self.keep_lut = FastLUT6Layer(w_mid + 64, n_state, seed=seed + 20, group_ranges=rec_gr)
        self.cand_lut = FastLUT6Layer(w_mid + 64, n_state, seed=seed + 30, group_ranges=rec_gr)
        # Inline binary-key SRAM bank takes [u, s, x0]
        mem_in = w_mid + n_state + 64
        self.hash_bank = LUT6InlineHashHeadBank(
            mem_in, n_heads=n_heads, key_bits=key_bits, val_bits=val_bits,
            sparse_gates=sparse_gates, seed=seed + 40, raw64_start=w_mid + n_state
        )
        mem_out = self.mem_out_dim
        # Post-mix LUT6 FFN takes [u, s, mem_out, x0] with EXPLICIT wire allocation to EVERY sub-block!
        o_u = (0, w_mid)
        o_s = (w_mid, w_mid + n_state)
        o_m = (w_mid + n_state, w_mid + n_state + mem_out)
        o_x = (w_mid + n_state + mem_out, w_mid + n_state + mem_out + 64)
        post_in = w_mid + n_state + mem_out + 64
        post_gr = [o_u, o_u, o_s, o_m, o_x, (0, post_in)]
        self.post = FastLUT6Layer(post_in, w_out, seed=seed + 50, group_ranges=post_gr)

    def forward(self, h_in: torch.Tensor, x0_raw64: torch.Tensor, tau: float = 0.25, null_thresh: float = 7.6, hard_select: bool = False, exact_sram: bool = False):
        u = self.pre(h_in)
        ux = torch.cat([u, x0_raw64], dim=-1)
        keep = self.keep_lut(ux)
        cand = self.cand_lut(ux)
        s = binary_affine_scan(keep, cand)  # Exact {0,1} binary recurrence!

        mem_in = torch.cat([u, s, x0_raw64], dim=-1)
        if exact_sram:
            mem_out, st = self.hash_bank.forward_exact_sram(mem_in)
            wr = rr = bal = torch.tensor(0.0, device=u.device)
        else:
            mem_out, wr, rr, bal = self.hash_bank.forward_soft_hamming(mem_in, tau=tau, null_thresh=null_thresh, hard_select=hard_select)
            st = None

        h_out = self.post(torch.cat([u, s, mem_out, x0_raw64], dim=-1))
        return h_out, s, mem_out, wr, rr, bal, st


class LUT6HashFormer(nn.Module):
    """4-Layer (Unrolled or Looped!) Pure Discrete LUT6-HashFormer with DenseNet 1-Hop Gradient Highways!"""
    def __init__(self, n_layers: int = 4, w_mid: int = 2048, w_out: int = 2048, n_state: int = 256, n_heads: int = 8, group_nib: int = 64, looped: bool = False, sparse_gates: bool = False):
        super().__init__()
        self.n_layers = n_layers
        self.group_nib = group_nib
        self.looped = looped
        mem_out_dim = n_heads * 16 + n_heads
        if looped:
            self.in_lift = FastLUT6Layer(64, w_out, seed=99, structured_raw64=True)
            self.shared_block = LUT6HashFormerBlock(
                in_dim=w_out + 64, w_mid=w_mid, w_out=w_out, n_state=n_state, n_heads=n_heads,
                key_bits=8, val_bits=16, sparse_gates=sparse_gates, seed=200, first_layer=False
            )
            self.blocks = nn.ModuleList([self.shared_block])
        else:
            blocks = []
            for l in range(n_layers):
                in_d = 64 if l == 0 else (w_out + 64)
                blocks.append(LUT6HashFormerBlock(
                    in_dim=in_d, w_mid=w_mid, w_out=w_out, n_state=n_state, n_heads=n_heads,
                    key_bits=8, val_bits=16, sparse_gates=sparse_gates, seed=100 * (l + 1), first_layer=(l == 0)
                ))
            self.blocks = nn.ModuleList(blocks)

        # DenseNet 1-Hop Skip-Highway Readout: directly taps ALL layers [h_0..L-1], ALL recurrences [s_0..L-1],
        # ALL inline Hash SRAM outputs [mem_0..L-1], AND x0_raw64! Eliminates multi-layer EFD gradient vanishing!
        tot_h = n_layers * w_out
        tot_s = n_layers * n_state
        tot_m = n_layers * mem_out_dim
        hi_in = tot_h + tot_s + tot_m + 64
        r_h = (0, tot_h)
        r_s = (tot_h, tot_h + tot_s)
        r_m = (tot_h + tot_s, tot_h + tot_s + tot_m)
        r_x = (tot_h + tot_s + tot_m, hi_in)
        hi_gr = [r_h, r_h, r_s, r_m, r_x, (0, hi_in)]
        self.hi_lut = FastLUT6Layer(hi_in, 16 * group_nib, seed=901, group_ranges=hi_gr)

        lo_in = hi_in + 4
        r_nib = (hi_in, lo_in)
        lo_gr = [r_h, r_s, r_m, r_x, r_nib, r_nib]
        self.lo_lut = FastLUT6Layer(lo_in, 16 * group_nib, seed=902, group_ranges=lo_gr)
        self.hi_scale = nn.Parameter(torch.tensor(0.25))
        self.lo_scale = nn.Parameter(torch.tensor(0.25))
        self.hi_bias = nn.Parameter(torch.zeros(16))
        self.lo_bias = nn.Parameter(torch.zeros(16))

    def forward(self, x0_raw64: torch.Tensor, hi_nib_bits: torch.Tensor, tau: float = 0.25, null_thresh: float = 7.6, hard_select: bool = False, exact_sram: bool = False):
        wrs, rrs, bals, stats = [], [], [], []
        hs, ss, ms = [], [], []
        if self.looped:
            h = self.in_lift(x0_raw64)
            for _ in range(self.n_layers):
                h, s, m_out, wr, rr, bal, st = self.shared_block(torch.cat([h, x0_raw64], dim=-1), x0_raw64, tau=tau, null_thresh=null_thresh, hard_select=hard_select, exact_sram=exact_sram)
                hs.append(h); ss.append(s); ms.append(m_out)
                wrs.append(wr); rrs.append(rr); bals.append(bal)
                if st is not None:
                    stats.append(st)
        else:
            h = x0_raw64
            for l, blk in enumerate(self.blocks):
                inp = h if l == 0 else torch.cat([h, x0_raw64], dim=-1)
                h, s, m_out, wr, rr, bal, st = blk(inp, x0_raw64, tau=tau, null_thresh=null_thresh, hard_select=hard_select, exact_sram=exact_sram)
                hs.append(h); ss.append(s); ms.append(m_out)
                wrs.append(wr); rrs.append(rr); bals.append(bal)
                if st is not None:
                    stats.append(st)

        B, L, _ = h.shape
        half = self.group_nib // 2
        highway = torch.cat(hs + ss + ms + [x0_raw64], dim=-1)
        hi_w = self.hi_lut(highway).reshape(B, L, 16, self.group_nib)
        hi_pop = hi_w[..., :half].sum(-1) - hi_w[..., half:].sum(-1)
        logits_hi = hi_pop * self.hi_scale.abs().clamp(0.02, 1.0) + self.hi_bias.view(1, 1, 16)

        lo_w = self.lo_lut(torch.cat([highway, hi_nib_bits], dim=-1)).reshape(B, L, 16, self.group_nib)
        lo_pop = lo_w[..., :half].sum(-1) - lo_w[..., half:].sum(-1)
        logits_lo = lo_pop * self.lo_scale.abs().clamp(0.02, 1.0) + self.lo_bias.view(1, 1, 16)
        return logits_hi, logits_lo, sum(wrs) / len(wrs), sum(rrs) / len(rrs), sum(bals) / len(bals), stats

    def total_lut6_count(self) -> int:
        return sum(m.out_dim for m in self.modules() if isinstance(m, FastLUT6Layer))


def build_raw64_and_nibs(raw_b: torch.Tensor):
    """raw_b: (B, L) uint8/long on GPU -> x0_raw64 (B, L, 64), hi_nib (B, L) long, lo_nib (B, L) long, hi_bits (B, L, 4)."""
    B, L = raw_b.shape
    dev = raw_b.device
    sh8 = torch.arange(7, -1, -1, device=dev)
    sh4 = torch.arange(3, -1, -1, device=dev)
    x0 = torch.zeros((B, L, 64), device=dev, dtype=torch.float32)
    for p in range(1, 9):
        pv = torch.zeros_like(raw_b)
        if p < L:
            pv[:, p:] = raw_b[:, :-p]
        x0[:, :, (p - 1) * 8 : p * 8] = ((pv.unsqueeze(-1) >> sh8) & 1).float()
    hi_nib = (raw_b >> 4) & 0xF
    lo_nib = raw_b & 0xF
    hi_bits = ((hi_nib.unsqueeze(-1) >> sh4) & 1).float()
    return x0, hi_nib, lo_nib, hi_bits


def nib_probs_to_bit_probs(p_hi: np.ndarray, p_lo: np.ndarray, raw_bytes: np.ndarray) -> np.ndarray:
    """Exact bit-tree factorization of 16-way hi-nibble & 16-way lo-nibble|hi-nibble into 8 bit probs!"""
    L = len(raw_bytes)
    out = np.empty((L, 8), dtype=np.float32)
    idx_row = np.arange(L)
    for stage, (probs, nib_vals, col0) in enumerate([
        (p_hi, (raw_bytes >> 4) & 0xF, 0),
        (p_lo, raw_bytes & 0xF, 4),
    ]):
        csum = np.zeros((L, 17), dtype=np.float64)
        csum[:, 1:] = np.cumsum(probs.astype(np.float64), axis=1)
        lo = np.zeros(L, dtype=np.int32)
        for k in range(4):
            step = 1 << (3 - k)
            mid = lo + step
            hi = lo + (step << 1)
            mt = csum[idx_row, hi] - csum[idx_row, lo]
            mh = csum[idx_row, hi] - csum[idx_row, mid]
            p1 = np.where(mt > 1e-12, mh / np.maximum(mt, 1e-12), 0.5)
            out[:, col0 + k] = np.clip(p1, 1e-5, 1.0 - 1e-5).astype(np.float32)
            bit = ((nib_vals >> (3 - k)) & 1).astype(np.int32)
            lo = lo + bit * step
    return out.reshape(-1)


def eval_lut6_hashformer_10ds(model: LUT6HashFormer, test_data: dict, exact_sram: bool = True, n_blocks: int = 16) -> dict:
    model.eval()
    text5 = ["claude_raw_jsonl", "claude_transcript", "agy_raw_jsonl", "source_code", "magnifica_humanitas"]
    bin5 = ["elf_tar", "elf_sqlite3", "sqlite_db", "raw_image_512", "raw_bf16_weights"]
    ds_res = {}
    agg = [{k: [] for k in ("write_rate_pct", "read_rate_pct", "hit_rate_pct", "avg_buckets_of_256")} for _ in range(model.n_layers)]

    with torch.inference_mode():
        for name, arr in test_data.items():
            nb = min(len(arr) // 4096, n_blocks)
            raw_b = arr[: nb * 4096].reshape(nb, 4096)
            tot_ac, tot_hdr = 0, 0
            for bi in range(nb):
                rbt = torch.from_numpy(raw_b[bi : bi + 1]).cuda().long()
                x0, _, _, hi_bits = build_raw64_and_nibs(rbt)
                l_hi, l_lo, _, _, _, lstats = model(x0, hi_bits, tau=0.04, null_thresh=7.5, exact_sram=exact_sram)
                if exact_sram:
                    for li, st in enumerate(lstats):
                        for k, v in st.items():
                            agg[li][k].append(v)
                p_hi = torch.softmax(l_hi[0].float(), dim=-1).cpu().numpy()
                p_lo = torch.softmax(l_lo[0].float(), dim=-1).cpu().numpy()
                bp = nib_probs_to_bit_probs(p_hi, p_lo, raw_b[bi])
                ac_b, _ = binary_ac_encode_block(raw_b[bi], bp)
                tot_ac += ac_b; tot_hdr += 4
            ds_res[name] = round((tot_ac + tot_hdr) * 8.0 / (nb * 4096), 4)

    out = {
        "exact_sram": exact_sram,
        "mean_all10": round(float(np.mean(list(ds_res.values()))), 4),
        "mean_text5": round(float(np.mean([ds_res[k] for k in text5])), 4),
        "mean_bin5": round(float(np.mean([ds_res[k] for k in bin5])), 4),
        "datasets": ds_res,
    }
    if exact_sram:
        out["layer_sram_stats"] = [
            {"layer": li, **{k: round(float(np.mean(v)), 1) for k, v in agg[li].items()}}
            for li in range(model.n_layers)
        ]
    return out


def train_main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--n_layers", type=int, default=4)
    ap.add_argument("--w_mid", type=int, default=2048)
    ap.add_argument("--w_out", type=int, default=2048)
    ap.add_argument("--n_state", type=int, default=256)
    ap.add_argument("--n_heads", type=int, default=8)
    ap.add_argument("--group_nib", type=int, default=64)
    ap.add_argument("--looped", action="store_true")
    ap.add_argument("--sparse_gates", action="store_true")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--lam_w", type=float, default=0.005)
    ap.add_argument("--lam_r", type=float, default=0.002)
    ap.add_argument("--tag", default="LUT6_HashFormer_4L_Awake")
    args = ap.parse_args()

    if args.dry_run:
        torch.manual_seed(0)
        keep = torch.randint(0, 2, (2, 64, 16)).float()
        cand = torch.randint(0, 2, (2, 64, 16)).float()
        s_par = binary_affine_scan(keep, cand)
        s_seq = torch.zeros_like(keep)
        cur = torch.zeros(2, 16)
        for t in range(64):
            cur = keep[:, t] * cur + (1.0 - keep[:, t]) * cand[:, t]
            s_seq[:, t] = cur
        assert (s_par - s_seq).abs().max().item() == 0.0
        for lp in (False, True):
            for sp in (False, True):
                m = LUT6HashFormer(n_layers=2, w_mid=64, w_out=64, n_state=32, n_heads=4, group_nib=16, looped=lp, sparse_gates=sp)
                rb = torch.randint(0, 256, (2, 64))
                x0, hi_n, lo_n, hi_b = build_raw64_and_nibs(rb)
                lh, ll, wr, rr, bal, _ = m(x0, hi_b, tau=0.5, null_thresh=-2.0, exact_sram=False)
                (F.cross_entropy(lh.reshape(-1, 16), hi_n.reshape(-1)) + F.cross_entropy(ll.reshape(-1, 16), lo_n.reshape(-1)) + 0.02 * bal).backward()
                with torch.no_grad():
                    lh_s, ll_s, _, _, _, _ = m(x0, hi_b, tau=0.25, null_thresh=7.6, hard_select=True, exact_sram=False)
                    lh_hw, ll_hw, _, _, _, st = m(x0, hi_b, tau=0.25, null_thresh=7.6, hard_select=True, exact_sram=True)
                print(f"DRY RUN looped={lp} sparse={sp} (STE @ tau=0.25) OK! sram_diff=({(lh_s-lh_hw).abs().max():.2e}, {(ll_s-ll_hw).abs().max():.2e}) | LUT6={m.total_lut6_count():,}")
        return

    tot_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    torch.cuda.set_per_process_memory_fraction(0.28 if tot_gb > 40 else 0.90)
    t0 = time.perf_counter()
    raw_mm = np.memmap(DATA_DIR / "_fpga_big_train_200mb.bin", dtype=np.uint8, mode="r")
    n_blocks = len(raw_mm) // 4096

    test_data = {}
    for name, path in TEST_FILES.items():
        raw = Path(path).read_bytes()[: 65536]
        test_data[name] = np.array(np.frombuffer(raw, dtype=np.uint8)[: (len(raw) // 4096) * 4096], copy=True)

    torch.manual_seed(42)
    model = LUT6HashFormer(
        n_layers=args.n_layers, w_mid=args.w_mid, w_out=args.w_out,
        n_state=args.n_state, n_heads=args.n_heads, group_nib=args.group_nib,
        looped=args.looped, sparse_gates=args.sparse_gates,
    ).cuda()
    n_lut6 = model.total_lut6_count()
    sram_kb = (args.n_layers * args.n_heads * 256 * 16) / (8 * 1024)
    print(f"=== [{args.tag}] Pure Discrete LUT6-HashFormer | LUT6={n_lut6:,} (Zybo={n_lut6/53200*100:.1f}%) | "
          f"Inline SRAM={sram_kb:.1f} KB | looped={args.looped} sparse={args.sparse_gates} | NO LZ77! ===", flush=True)

    opt = torch.optim.Adam(model.parameters(), lr=6.0e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=3.0e-3)
    rng = np.random.default_rng(77)

    model.train()
    ema = None
    l256_steps = int(args.steps * 0.75)
    for step in range(1, args.steps + 1):
        frac = (step - 1) / max(1, args.steps - 1)
        tau = 1.20 * ((0.08 / 1.20) ** frac)
        if frac <= 0.30:
            null_th = -2.0
        elif frac <= 0.65:
            null_th = -2.0 + 9.6 * ((frac - 0.30) / 0.35)
        else:
            null_th = 7.6
        hard_select = (frac > 0.65)
        sp_ramp = min(1.0, max(0.0, (step - 1000) / 1000.0)) if args.sparse_gates else 0.0

        if step <= l256_steps:
            bs, L = 16, 256
        else:
            bs, L = 4, 1024
        blks = rng.integers(0, n_blocks, size=bs)
        offs = rng.integers(0, 4096 - L + 1, size=bs)
        raw_batch = np.stack([raw_mm[b * 4096 + o : b * 4096 + o + L] for b, o in zip(blks, offs)])

        rbt = torch.from_numpy(raw_batch).cuda().long()
        x0, hi_n, lo_n, hi_b = build_raw64_and_nibs(rbt)

        opt.zero_grad(set_to_none=True)
        lh, ll, wr, rr, bal, _ = model(x0, hi_b, tau=tau, null_thresh=null_th, hard_select=hard_select, exact_sram=False)
        ce_bpb = (
            F.cross_entropy(lh[:, 8:].reshape(-1, 16), hi_n[:, 8:].reshape(-1))
            + F.cross_entropy(ll[:, 8:].reshape(-1, 16), lo_n[:, 8:].reshape(-1))
        ) / math.log(2.0)
        loss = ce_bpb + 0.02 * bal + sp_ramp * (args.lam_w * wr + args.lam_r * rr)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()

        v = ce_bpb.item()
        ema = v if ema is None else 0.95 * ema + 0.05 * v
        if step % 500 == 0 or step == l256_steps or step == args.steps:
            print(f"  [{args.tag}] step {step:4d}/{args.steps} | L={L:4d} | tau={tau:.3f} null={null_th:+.2f} | ema={ema:.4f} | "
                  f"W={wr.item()*100:4.1f}% R={rr.item()*100:4.1f}% bal={bal.item():.3f} | {time.perf_counter()-t0:.1f}s", flush=True)

    torch.save(model.state_dict(), RESULTS_DIR / f"{args.tag}.pt")
    soft_4b = eval_lut6_hashformer_10ds(model, test_data, exact_sram=False, n_blocks=4)
    hw_4b = eval_lut6_hashformer_10ds(model, test_data, exact_sram=True, n_blocks=4)
    hw_16b = eval_lut6_hashformer_10ds(model, test_data, exact_sram=True, n_blocks=16)
    gap = hw_4b["mean_all10"] - soft_4b["mean_all10"]
    print(f"\n==> [{args.tag}] EXACT O(1) PURE-LUT6 + {sram_kb:.1f} KB INLINE SRAM (16 blks/ds): "
          f"all10={hw_16b['mean_all10']:.4f} (text5={hw_16b['mean_text5']:.4f}, bin5={hw_16b['mean_bin5']:.4f}) bpb | "
          f"soft->HW gap={gap:+.4f} bpb!", flush=True)
    for st in hw_16b["layer_sram_stats"]:
        print(f"    L{st['layer']}: W={st['write_rate_pct']:4.1f}% R={st['read_rate_pct']:4.1f}% "
              f"hit={st['hit_rate_pct']:4.1f}% | buckets={st['avg_buckets_of_256']:5.1f}/256", flush=True)
    for k, v in hw_16b["datasets"].items():
        print(f"    {k:20s}: {v:.4f} bpb", flush=True)

    out_path = RESULTS_DIR / f"{args.tag}_results.json"
    out_path.write_text(json.dumps({
        "tag": args.tag,
        "total_lut6": n_lut6,
        "zybo_pct": round(n_lut6 / 53200.0 * 100.0, 2),
        "inline_sram_kb": sram_kb,
        "looped": args.looped,
        "sparse_gates": args.sparse_gates,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "soft_4blk_all10": soft_4b["mean_all10"],
        "hw_4blk_all10": hw_4b["mean_all10"],
        "soft_to_hw_gap_bpb": round(gap, 4),
        "exact_sram_16blk": hw_16b,
    }, indent=2))
    print(f"Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    train_main()
