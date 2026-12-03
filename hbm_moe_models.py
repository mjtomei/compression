#!/usr/bin/env python3
"""Unified Hardware-Accurate HBM Streaming MoE Models (<=10% and <=100% HBM3E Tiers).

Implements two clean, vectorized, O(1)-in-N_experts block-routed MoE families:
  1. `WireGatherMoE`: 100% byte-parallel (ZERO serial recurrence -> multi-TB/s HBM line rate!)
     - Causal multi-tap wire-gather + 5 zero-MAC delta/n-gram LUTs
     - 1, 2, or 3 ternary W1.58 x A4 layers with ReLU^2 + SubLN (~92-97% exact A4==0!)
     - Supports BOTH 2-Nibble 16-sym head (1.15 pJ/B fixed) AND Full-256 sparse byte head (1.80 pJ/B fixed)
     - 16 zero-SRAM Local + Stride-Extrap copy candidates + 16-way 4-Way LRU DirectByteCopy SRAM (17 KB)
  2. `HashFormerV3MiniMoE`: 1-layer RecThenPar (MinGRU + 100%-tied Hash SRAM + ReLU^2 FFN)
     with 8-Expert Block-Routed MoE inside the <=100% HBM3E energy envelope!

All energy/area numbers are anchored directly to our OpenROAD ASAP7 7nm -> 3nm N3E (0.45 V)
measurements (`results/hbm_wg_silicon_pr_results.json` & README Section 3).
"""
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from delta_ternary_bench import DATA_DIR, RESULTS_DIR, TEST_FILES, parallel_mingru_scan
from dwn_byte_lut6 import byte_probs_to_bit_probs
from ema_hashformer_test import RMSNorm, ste_pm1
from frontend_ablation_ema import MultiScaleCausalConv
from run_nand_evo import binary_ac_encode_block
from train_v3_canonical import BENCH_V2_DIR, SILESIA_DIR, compute_copy_lru


def collect_29_files():
    return {
        "Silesia-12": [(p.name, p) for p in sorted(SILESIA_DIR.iterdir()) if p.is_file()],
        "Modern-7": [(p.stem.replace("heldout_", ""), p) for p in sorted(BENCH_V2_DIR.glob("heldout_*.bin"))],
        "Orig-10": [(k, Path(v)) for k, v in TEST_FILES.items() if Path(v).exists()],
    }


def nibble_probs_to_bit_probs(p_hi: np.ndarray, p_lo: np.ndarray, raw_bytes: np.ndarray) -> np.ndarray:
    """Exact chain rule P(b) = P(hi) * P(lo|hi) -> 8 conditional bit probs for bit-exact Binary AC."""
    L = len(raw_bytes)
    bit_p = np.empty((L, 8), dtype=np.float64)
    idx = np.arange(L)
    for half, probs in ((0, p_hi.astype(np.float64)), (1, p_lo.astype(np.float64))):
        nib = ((raw_bytes >> 4) & 0xF) if half == 0 else (raw_bytes & 0xF)
        bit_p[:, half * 4 + 0] = np.clip(probs[:, 8:16].sum(axis=1), 1e-6, 1.0 - 1e-6)
        b3 = (nib >> 3) & 1
        base = b3 * 8
        tot = np.array([probs[i, base[i] : base[i] + 8].sum() for i in range(L)])
        one = np.array([probs[i, base[i] + 4 : base[i] + 8].sum() for i in range(L)])
        bit_p[:, half * 4 + 1] = np.clip(one / np.maximum(tot, 1e-12), 1e-6, 1.0 - 1e-6)
        base = (nib >> 2) * 4
        tot = np.array([probs[i, base[i] : base[i] + 4].sum() for i in range(L)])
        one = np.array([probs[i, base[i] + 2 : base[i] + 4].sum() for i in range(L)])
        bit_p[:, half * 4 + 2] = np.clip(one / np.maximum(tot, 1e-12), 1e-6, 1.0 - 1e-6)
        base = (nib >> 1) * 2
        tot = probs[idx, base] + probs[idx, base + 1]
        bit_p[:, half * 4 + 3] = np.clip(probs[idx, base + 1] / np.maximum(tot, 1e-12), 1e-6, 1.0 - 1e-6)
    return bit_p.reshape(-1)


class StackedBitLinearMoE(nn.Module):
    """Vectorized E-Expert W1.58 Ternary x A4 (INT4 [-7,+7]) linear layer.

    Runs in O(1) time w.r.t. n_experts via single fused `torch.bmm` on selected expert weights!
    """

    def __init__(self, n_experts: int, in_f: int, out_f: int, act_bits: int = 4, bias: bool = False):
        super().__init__()
        self.n_experts = n_experts
        self.in_f = in_f
        self.out_f = out_f
        self.act_bits = act_bits
        self.qmax = float((1 << (act_bits - 1)) - 1)
        self.weight = nn.Parameter(torch.empty(n_experts, out_f, in_f))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        self.bias = nn.Parameter(torch.zeros(n_experts, out_f)) if bias else None

    def quant_weight_all(self):
        gamma = self.weight.abs().mean(dim=-1, keepdim=True).clamp_min(1e-4)
        wq = torch.clamp(torch.round(self.weight / gamma), -1.0, 1.0)
        return wq, gamma

    def weight_zero_pct(self) -> float:
        with torch.no_grad():
            wq, _ = self.quant_weight_all()
            return float((wq == 0).float().mean().item() * 100.0)

    def forward(self, x: torch.Tensor, exp_idx: torch.Tensor) -> torch.Tensor:
        # x: [B, L, in_f], exp_idx: [B] (int64)
        sc = x.abs().amax(dim=-1, keepdim=True).clamp_min(1e-4) / self.qmax
        xq = torch.clamp(torch.round(x / sc), -self.qmax, self.qmax) * sc
        x_ste = x + (xq - x).detach()

        w_sel = self.weight[exp_idx]  # [B, out_f, in_f]
        gamma = w_sel.abs().mean(dim=-1, keepdim=True).clamp_min(1e-4)
        wq = torch.clamp(torch.round(w_sel / gamma), -1.0, 1.0)
        w_ste = w_sel + (wq * gamma - w_sel).detach()

        y = torch.bmm(x_ste, w_ste.transpose(1, 2))  # [B, L, out_f]
        if self.bias is not None:
            y = y + self.bias[exp_idx].unsqueeze(1)
        return y


class BlockHistogramRouterV2(nn.Module):
    """Zero-MAC 28-dim block-prefix histogram router with DeepSeek-V3 auxiliary-loss-free bias balancing.

    Runs ONCE per block on the first 64 bytes -> 0 per-byte router MACs; transmits `ceil(log2(E))`
    bits in block header so encoder and decoder share exact `expert_id` from byte 0.
    """

    def __init__(self, n_experts: int = 16):
        super().__init__()
        self.n_experts = n_experts
        self.net = nn.Sequential(
            nn.Linear(28, 64),
            nn.SiLU(),
            nn.Linear(64, n_experts),
        )
        self.register_buffer("exp_bias", torch.zeros(n_experts))

    @torch.no_grad()
    def extract_features(self, x_in: torch.Tensor) -> torch.Tensor:
        B, L = x_in.shape
        seg = x_in[:, 1 : min(L, 65)].clamp(0, 255)  # [B, S]
        S = seg.shape[1]
        hist = F.one_hot(seg >> 4, 16).float().mean(dim=1)  # 16
        is_zero = (seg == 0).float().mean(dim=1, keepdim=True)
        is_ff = (seg == 255).float().mean(dim=1, keepdim=True)
        is_ascii = ((seg >= 32) & (seg < 127)).float().mean(dim=1, keepdim=True)
        is_hi = (seg >= 128).float().mean(dim=1, keepdim=True)
        feats = [hist, is_zero, is_ff, is_ascii, is_hi]
        for s in (1, 2, 4, 8):
            if S > s:
                eq_s = (seg[:, s:] == seg[:, :-s]).float().mean(dim=1, keepdim=True)
                sm_s = ((seg[:, s:] - seg[:, :-s]).abs() <= 4).float().mean(dim=1, keepdim=True)
            else:
                eq_s = torch.zeros_like(is_zero)
                sm_s = torch.zeros_like(is_zero)
            feats.extend([eq_s, sm_s])
        return torch.cat(feats, dim=-1)  # 16 + 4 + 8 = 28

    def update_balance_bias(self, idx: torch.Tensor):
        if self.n_experts <= 1:
            return
        with torch.no_grad():
            counts = torch.bincount(idx.detach(), minlength=self.n_experts).float()
            frac = counts / max(1.0, float(idx.numel()))
            target = 1.0 / self.n_experts
            self.exp_bias.add_(0.005 * torch.sign(target - frac)).clamp_(-0.25, 0.25)

    def forward(self, x_in: torch.Tensor, temp: float = 1.0, update_bias: bool = False):
        if self.n_experts == 1:
            idx = torch.zeros(x_in.shape[0], dtype=torch.long, device=x_in.device)
            g = torch.ones(x_in.shape[0], device=x_in.device, dtype=torch.float32)
            return idx, g, torch.zeros((), device=x_in.device)

        logits = self.net(self.extract_features(x_in))
        probs = F.softmax(logits / temp, dim=-1)
        idx = (probs + self.exp_bias.unsqueeze(0)).argmax(dim=-1)
        p_sel = probs.gather(1, idx.unsqueeze(1)).squeeze(1)
        g_ste = 1.0 + (p_sel - p_sel.detach())
        if update_bias and self.training:
            self.update_balance_bias(idx)
        load = probs.mean(dim=0)
        lb_loss = self.n_experts * (load * load).sum()
        return idx, g_ste, lb_loss


class WireGatherMoE(nn.Module):
    """100% Byte-Parallel Block-Routed WireGather MoE (Zero Recurrence -> Multi-TB/s HBM Line Rate!).

    Supports:
      - Configurable wire-gather taps (8, 12, or 16 taps) + 5 zero-MAC delta/n-gram LUTs
      - `hidden_dims`: tuple of 1, 2, or 3 hidden layer widths (e.g. `(128,)`, `(144, 144)`, `(768, 512, 512)`)
        with `ReLU^2 + SubLN` after each layer -> ~92-97% exact A4==0 sparsity on w2/w3/head!
      - `head_type`: `"nibble"` (16+16+32=64 outputs, 1.15 pJ/B fixed) or `"full256"` (256+32=288 outputs, 1.80 pJ/B fixed)
    """

    TAPS_8 = (1, 2, 3, 4, 6, 8, 12, 16)
    TAPS_12 = (1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 24, 32)
    TAPS_16 = (1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 16, 20, 24, 32, 48, 64)
    LOCAL_OFFS = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32)

    def __init__(
        self,
        n_taps: int = 8,
        d_nb: int = 8,
        hidden_dims: tuple[int, ...] = (128,),
        n_experts: int = 32,
        head_type: str = "nibble",
        copy_key_bits: int = 9,
        copy_ways: int = 4,
    ):
        super().__init__()
        self.taps = self.TAPS_8 if n_taps == 8 else (self.TAPS_12 if n_taps == 12 else self.TAPS_16)
        self.n_taps = len(self.taps)
        self.d_nb = d_nb
        self.d_in = self.n_taps * d_nb
        self.hidden_dims = tuple(hidden_dims)
        self.n_experts = n_experts
        self.head_type = head_type
        self.copy_key_bits = copy_key_bits
        self.copy_ways = copy_ways

        self.nb_emb = nn.Embedding(257, d_nb)
        # 5 Zero-MAC hardware lookup tables (pure index -> add, 0 ternary MACs!)
        self.bi_emb = nn.Embedding(513, self.d_in)
        self.tri_emb = nn.Embedding(513, self.d_in)
        self.wd2_emb = nn.Embedding(257, self.d_in)
        self.wd4_emb = nn.Embedding(257, self.d_in)
        self.wd8_emb = nn.Embedding(257, self.d_in)
        for e in (self.nb_emb, self.bi_emb, self.tri_emb, self.wd2_emb, self.wd4_emb, self.wd8_emb):
            nn.init.normal_(e.weight, std=0.02)

        self.router = BlockHistogramRouterV2(n_experts=n_experts)
        self.n_in = RMSNorm(self.d_in)

        # Stacked W1.58 x A4 expert MLP layers with ReLU^2 + SubLN!
        self.layers = nn.ModuleList()
        self.norms = nn.ModuleList()
        prev_d = self.d_in
        for hd in self.hidden_dims:
            self.layers.append(StackedBitLinearMoE(n_experts, prev_d, hd, act_bits=4))
            self.norms.append(RMSNorm(hd))
            prev_d = hd

        out_dim = 64 if head_type == "nibble" else 288  # 256 byte logits + 16 loc + 16 lru
        self.head = StackedBitLinearMoE(n_experts, prev_d, out_dim, act_bits=4)

        if head_type == "nibble":
            self.hi_to_lo_lut = nn.Embedding(256 * 16, 16)
            nn.init.zeros_(self.hi_to_lo_lut.weight)
            self.hi_lo_scale = nn.Parameter(torch.zeros(n_experts, 16, 16))
        else:
            self.hi_to_lo_lut = None
            self.hi_lo_scale = None

    @staticmethod
    def _shift(x: torch.Tensor, d: int, fill: int = 256):
        if d <= 0:
            return x
        if d >= x.shape[1]:
            return torch.full_like(x, fill)
        pad = torch.full((x.shape[0], d), fill, dtype=x.dtype, device=x.device)
        return torch.cat([pad, x[:, :-d]], dim=1)

    def forward(
        self,
        x_in: torch.Tensor,
        y_true: torch.Tensor | None = None,
        copy_precomp: tuple[torch.Tensor, torch.Tensor] | None = None,
        temp: float = 1.0,
        update_bias: bool = False,
        collect_stats: bool = False,
    ):
        B, L = x_in.shape
        exp_idx, g_ste, lb_loss = self.router(x_in, temp=temp, update_bias=update_bias)

        # Zero-MAC multi-tap causal wire-gather
        h = torch.cat([self.nb_emb(self._shift(x_in, d - 1, 256)) for d in self.taps], dim=-1)

        # 5 Zero-MAC hardware delta/n-gram LUTs
        x1 = x_in.clamp(0, 255)
        x2 = self._shift(x_in, 1, 256)
        x3 = self._shift(x_in, 2, 256)
        x4 = self._shift(x_in, 3, 256)
        x8 = self._shift(x_in, 7, 256)
        x16 = self._shift(x_in, 15, 256)
        v1, v2, v3, v4, v8, v16 = (x_in < 256), (x2 < 256), (x3 < 256), (x4 < 256), (x8 < 256), (x16 < 256)

        bi_idx = torch.where(v1 & v2, ((x1 * 31) ^ (x2.clamp(0, 255) * 7)) & 511, torch.full_like(x1, 512))
        tri_idx = torch.where(v1 & v2 & v3, ((x1 * 37) ^ (x2.clamp(0, 255) * 13) ^ (x3.clamp(0, 255) * 3)) & 511, torch.full_like(x1, 512))
        wd2_idx = torch.where(v2 & v4, (x2.clamp(0, 255) - x4.clamp(0, 255)) & 255, torch.full_like(x1, 256))
        wd4_idx = torch.where(v4 & v8, (x4.clamp(0, 255) - x8.clamp(0, 255)) & 255, torch.full_like(x1, 256))
        wd8_idx = torch.where(v8 & v16, (x8.clamp(0, 255) - x16.clamp(0, 255)) & 255, torch.full_like(x1, 256))

        h = self.n_in(h + self.bi_emb(bi_idx) + self.tri_emb(tri_idx) + self.wd2_emb(wd2_idx) + self.wd4_emb(wd4_idx) + self.wd8_emb(wd8_idx))

        act_zeros = []
        u = h
        for li, (layer, norm) in enumerate(zip(self.layers, self.norms)):
            u_next = norm(F.relu(layer(u, exp_idx)).square())
            # Residual skip only when widths match & li > 0? Keep pure ReLU^2 output to preserve 95% exact zeros into next layer!
            u = u_next
            if collect_stats:
                with torch.no_grad():
                    sc = u.detach().abs().amax(dim=-1, keepdim=True).clamp(min=1e-5) / 7.0
                    act_zeros.append(float((torch.round(u / sc).clamp(-7, 7) == 0).float().mean().item() * 100.0))

        out = self.head(u, exp_idx) * g_ste[:, None, None].to(u.dtype)

        # 16 Zero-SRAM Local + Linear-Stride-Extrapolation Copy Candidates
        loc_cands = [self._shift(x_in, d - 1, 0).clamp(0, 255) for d in self.LOCAL_OFFS]
        loc_valids = [(self._shift(x_in, d - 1, 256) < 256).float() for d in self.LOCAL_OFFS]
        loc_cands.extend([torch.zeros_like(x1), torch.full_like(x1, 255)])
        loc_valids.extend([torch.ones_like(x1, dtype=torch.float32), torch.ones_like(x1, dtype=torch.float32)])
        for s in (1, 2, 4, 8):
            xs = self._shift(x_in, s - 1, 256)
            x2s = self._shift(x_in, 2 * s - 1, 256)
            loc_cands.append((2 * xs.clamp(0, 255) - x2s.clamp(0, 255)) & 255)
            loc_valids.append(((xs < 256) & (x2s < 256)).float())
        lc_byte = torch.stack(loc_cands, dim=-1)
        lc_val = torch.stack(loc_valids, dim=-1)

        if copy_precomp is None:
            c_byte, c_hit = compute_copy_lru(x_in, ngrams=(2, 3, 4, 6), copy_key_bits=self.copy_key_bits, copy_ways=self.copy_ways)
        else:
            c_byte, c_hit = copy_precomp

        if self.head_type == "nibble":
            assert y_true is not None
            l_hi = out[..., :16].float()
            l_lo = out[..., 16:32].float()
            g_loc = F.softplus(out[..., 32:48].float())
            g_lru = F.softplus(out[..., 48:64].float())

            y_hi = (y_true >> 4).clamp(0, 15)
            l_lo = l_lo + self.hi_to_lo_lut((x1 << 4) | y_hi).float()
            exp_hl = self.hi_lo_scale[exp_idx]  # [B, 16, 16]
            l_lo = l_lo + exp_hl.gather(1, y_hi.unsqueeze(-1).expand(-1, -1, 16)).float()

            lc_hi, lc_lo = (lc_byte >> 4).clamp(0, 15), (lc_byte & 0xF).clamp(0, 15)
            l_hi = l_hi.scatter_add(-1, lc_hi, g_loc * lc_val)
            l_lo = l_lo.scatter_add(-1, lc_lo, g_loc * lc_val * (lc_hi == y_hi.unsqueeze(-1)).float())

            c_hi, c_lo = (c_byte >> 4).clamp(0, 15), (c_byte & 0xF).clamp(0, 15)
            l_hi = l_hi.scatter_add(-1, c_hi, g_lru * c_hit)
            l_lo = l_lo.scatter_add(-1, c_lo, g_lru * c_hit * (c_hi == y_hi.unsqueeze(-1)).float())
            preds = (l_hi, l_lo)
        else:
            logits = out[..., :256].float()
            g_loc = F.softplus(out[..., 256:272].float())
            g_lru = F.softplus(out[..., 272:288].float())
            logits = logits.scatter_add(-1, lc_byte, g_loc * lc_val)
            logits = logits.scatter_add(-1, c_byte, g_lru * c_hit)
            preds = logits

        stats = {
            "act_zeros_pct": act_zeros,
            "copy_hit_pct": float((c_hit.sum(dim=-1) > 0).float().mean().item() * 100.0) if collect_stats else 0.0,
            "expert_ids": exp_idx.detach().cpu().tolist() if collect_stats else [],
        }
        return preds, lb_loss, stats

    def hw_report(self, act_zeros_pct: list[float]) -> dict:
        """Exact 3nm N3E 0.45 V energy & area estimate anchored to OpenROAD ASAP7 P&R."""
        dims = [self.d_in, *self.hidden_dims, 64 if self.head_type == "nibble" else 288]
        all_layers = [*self.layers, self.head]
        w_zeros = [ly.weight_zero_pct() for ly in all_layers]
        tot_nom_active = 0
        eff_macs = 0.0
        e_3nm_w158 = 0.0
        e_3nm_dense = 0.0
        for i, ly in enumerate(all_layers):
            nom = dims[i] * dims[i + 1]
            tot_nom_active += nom
            act_active_frac = 1.0 if i == 0 else max(0.02, 1.0 - (act_zeros_pct[i - 1] / 100.0))
            eff_m = nom * act_active_frac
            eff_macs += eff_m
            # Real W1.58 (38% zero -> 0.130 fJ/MAC @ 3nm) vs conservative 100%-dense (0.175 fJ/MAC @ 3nm)
            w_scale = 0.130 * ((1.0 - w_zeros[i] / 100.0) / 0.62)
            e_3nm_w158 += eff_m * w_scale * 1e-3  # pJ/byte
            e_3nm_dense += eff_m * 0.175 * 1e-3   # pJ/byte

        fixed_pj_b = 1.15 if self.head_type == "nibble" else 1.80
        tot_w158_pjb = e_3nm_w158 + fixed_pj_b
        tot_dense_pjb = e_3nm_dense + fixed_pj_b
        tot_params = tot_nom_active * self.n_experts
        # Track A 3nm area: 0.038 um^2/MAC + 0.004 mm^2 fixed SRAM/AC/LUT
        area_3nm_mm2 = tot_params * 0.038e-6 + 0.004
        return {
            "family": "WireGatherMoE",
            "n_experts": self.n_experts,
            "dims": dims,
            "head_type": self.head_type,
            "active_ternary_params": int(tot_nom_active),
            "total_ternary_params": int(tot_params),
            "eff_macs_per_byte": int(round(eff_macs)),
            "w_zero_pct": [round(z, 1) for z in w_zeros],
            "act_zero_pct": [round(z, 1) for z in act_zeros_pct],
            "neural_3nm_w158_pj_byte": round(e_3nm_w158, 3),
            "fixed_3nm_pj_byte": fixed_pj_b,
            "total_3nm_w158_pj_bit": round(tot_w158_pjb / 8.0, 4),
            "pct_hbm3e_w158": round(100.0 * (tot_w158_pjb / 8.0) / 4.0, 2),
            "pct_hbm3e_dense_bound": round(100.0 * (tot_dense_pjb / 8.0) / 4.0, 2),
            "engine_3nm_mm2": round(area_3nm_mm2, 4),
        }

    def export_expert0_w158_npz(self, path: Path):
        """Export REAL W1.58 ternary {-1, 0, +1} weights of Expert 0 for OpenROAD P&R."""
        arrays = {}
        with torch.no_grad():
            for i, ly in enumerate(self.layers):
                wq, _ = ly.quant_weight_all()
                arrays[f"w{i+1}"] = wq[0].cpu().numpy().astype(np.int8)
            wq_h, _ = self.head.quant_weight_all()
            arrays["head"] = wq_h[0].cpu().numpy().astype(np.int8)
        np.savez(path, **arrays)


class HashFormerV3MiniMoE(nn.Module):
    """1-Layer RecThenPar + 100%-Tied Hash SRAM + 4-Way LRU Copy + Block-Routed MoE inside <=100% HBM3E!

    Directly tests how much 1 tiny recurrent MinGRU + Hash SRAM layer beats pure-parallel WireGather
    at exact iso-100% HBM3E energy (~225K active MACs/byte -> ~3.9 pJ/bit @ 3nm 0.45 V).
    """

    def __init__(
        self,
        d_model: int = 144,
        n_heads: int = 8,
        d_ff: int = 576,
        n_experts: int = 8,
        key_bits: int = 9,
        val_bits: int = 16,
        copy_key_bits: int = 9,
        copy_ways: int = 4,
        use_stride_lut: bool = False,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_ff = d_ff
        self.n_experts = n_experts
        self.key_bits = key_bits
        self.val_bits = val_bits
        self.copy_key_bits = copy_key_bits
        self.copy_ways = copy_ways
        self.use_stride_lut = use_stride_lut
        self.head_type = "full256"

        self.emb = nn.Embedding(257, d_model)
        self.bi_emb = nn.Embedding(513, d_model)
        nn.init.normal_(self.bi_emb.weight, std=0.02)
        if use_stride_lut:
            self.tri_emb = nn.Embedding(513, d_model)
            self.wd2_emb = nn.Embedding(257, d_model)
            self.wd4_emb = nn.Embedding(257, d_model)
            self.wd8_emb = nn.Embedding(257, d_model)
            for e in (self.tri_emb, self.wd2_emb, self.wd4_emb, self.wd8_emb):
                nn.init.normal_(e.weight, std=0.02)
        else:
            self.tri_emb = self.wd2_emb = self.wd4_emb = self.wd8_emb = None
        self.router = BlockHistogramRouterV2(n_experts=n_experts)

        # Stage 1: MultiScaleCausalConv + Block-Routed MinGRU (SubLN)
        self.n_rec = RMSNorm(d_model)
        self.dw_conv = MultiScaleCausalConv(d_model)
        self.rec_k = StackedBitLinearMoE(n_experts, d_model, d_model, act_bits=4, bias=True)
        self.rec_v = StackedBitLinearMoE(n_experts, d_model, d_model, act_bits=4)
        hor = torch.exp(torch.linspace(math.log(1.5), math.log(512.0), d_model))
        z = 1.0 / hor
        with torch.no_grad():
            self.rec_k.bias.copy_(torch.log(z / (1.0 - z)).unsqueeze(0).expand(n_experts, -1))
        self.n_rec_sub = RMSNorm(d_model)
        self.rec_out = StackedBitLinearMoE(n_experts, d_model, d_model, act_bits=4)

        # Stage 2: 100%-Tied Hash SRAM || ReLU^2 FFN (SubLN)
        self.n_par = RMSNorm(d_model)
        self.q_proj = StackedBitLinearMoE(n_experts, d_model, n_heads * key_bits, act_bits=4, bias=True)
        self.v_proj = StackedBitLinearMoE(n_experts, d_model, n_heads * val_bits, act_bits=4)
        self.v_scale = nn.Parameter(torch.full((1, 1, n_heads, 1), 0.35))
        self.h_out = StackedBitLinearMoE(n_experts, n_heads * val_bits, d_model, act_bits=4)

        self.w1 = StackedBitLinearMoE(n_experts, d_model, d_ff, act_bits=4)
        self.n_ff_sub = RMSNorm(d_ff)
        self.w2 = StackedBitLinearMoE(n_experts, d_ff, d_model, act_bits=4)

        self.norm = RMSNorm(d_model)
        head_out = 256 + 32 if use_stride_lut else 256 + 16
        self.head = StackedBitLinearMoE(n_experts, d_model, head_out, act_bits=4)

    def _hash_train(self, ha, exp_idx, tau, null_thresh, hard_select: bool):
        B, L, _ = ha.shape
        qr = self.q_proj(ha, exp_idx).reshape(B, L, self.n_heads, self.key_bits)
        vr = self.v_proj(ha, exp_idx).reshape(B, L, self.n_heads, self.val_bits)
        bal = torch.tanh(qr.float()).mean(dim=(0, 1)).pow(2).mean()
        q = ste_pm1(qr)
        v = ste_pm1(vr)
        qh = q.permute(0, 2, 1, 3)
        ks = torch.zeros_like(q); ks[:, 1:] = q[:, :-1]
        kh = ks.permute(0, 2, 1, 3)
        vh = v.permute(0, 2, 1, 3)
        sim = torch.matmul(qh.to(torch.bfloat16), kh.to(torch.bfloat16).transpose(-2, -1)).float()
        pos = torch.arange(L, device=ha.device, dtype=torch.float32)
        scores = (sim + 1.20 * (pos / max(1, L - 1))[None, None, None, :]) / tau
        s_idx = torch.arange(L, device=ha.device)[None, :]
        t_idx = torch.arange(L, device=ha.device)[:, None]
        scores = scores.masked_fill(((s_idx == 0) | (s_idx > t_idx))[None, None, :, :], float("-inf"))
        nl = torch.as_tensor(null_thresh / tau, device=ha.device, dtype=torch.float32).reshape(1, 1, 1, 1)
        cat = torch.cat([scores, nl.expand(B, self.n_heads, L, 1)], dim=-1)
        a_soft = torch.softmax(cat, dim=-1)
        if hard_select:
            a_hard = torch.zeros_like(a_soft).scatter_(-1, cat.argmax(-1, keepdim=True), 1.0)
            a = a_hard + (a_soft - a_soft.detach())
        else:
            a = a_soft
        y = torch.matmul(a[..., :L].to(v.dtype), vh) * self.v_scale.permute(0, 2, 1, 3).to(v.dtype)
        return self.h_out(y.transpose(1, 2).reshape(B, L, self.n_heads * self.val_bits), exp_idx), bal

    @torch.inference_mode()
    def _hash_exact_sram(self, ha, exp_idx):
        B, L, _ = ha.shape
        qr = self.q_proj(ha, exp_idx).reshape(B, L, self.n_heads, self.key_bits)
        vr = self.v_proj(ha, exp_idx).reshape(B, L, self.n_heads, self.val_bits)
        q = ste_pm1(qr); v = ste_pm1(vr)
        pw = 1 << torch.arange(self.key_bits, device=ha.device, dtype=torch.int64)
        qa = ((q > 0).to(torch.int64) * pw).sum(-1).cpu().numpy()
        ns = 1 << self.key_bits
        hp = np.full((B, L, self.n_heads), -1, dtype=np.int64)
        uniq = []
        for bi in range(B):
            for hi in range(self.n_heads):
                tab = np.full(ns, -1, dtype=np.int64)
                for t in range(1, L):
                    tab[qa[bi, t - 1, hi]] = t
                    hp[bi, t, hi] = tab[qa[bi, t, hi]]
                uniq.append(int((tab >= 0).sum()))
        ht = torch.from_numpy(hp).to(ha.device)
        valid = ht >= 0
        b_i = torch.arange(B, device=ha.device)[:, None, None]
        h_i = torch.arange(self.n_heads, device=ha.device)[None, None, :]
        g = v[b_i, ht.clamp(min=0), h_i]
        y = torch.where(valid.unsqueeze(-1), g, torch.zeros_like(g)) * self.v_scale.to(v.dtype)
        return self.h_out(y.reshape(B, L, self.n_heads * self.val_bits), exp_idx), float(np.mean(uniq))

    def forward(
        self,
        x_in: torch.Tensor,
        y_true: torch.Tensor | None = None,
        copy_precomp: tuple[torch.Tensor, torch.Tensor] | None = None,
        tau=0.45,
        null_thresh=8.6,
        hard_select: bool = False,
        exact_sram: bool = False,
        temp: float = 1.0,
        update_bias: bool = False,
        collect_stats: bool = False,
    ):
        exp_idx, g_ste, lb_loss = self.router(x_in, temp=temp, update_bias=update_bias)
        x_prev = torch.cat([torch.full_like(x_in[:, :1], 256), x_in[:, :-1]], dim=1)
        valid_bi = (x_in < 256) & (x_prev < 256)
        bi_idx = torch.where(valid_bi, (x_in.clamp(0, 255) * 131 + x_prev.clamp(0, 255) * 17) & 511, torch.full_like(x_in, 512))
        x = self.emb(x_in) + self.bi_emb(bi_idx)
        if self.use_stride_lut:
            x1 = x_in.clamp(0, 255)
            x2 = WireGatherMoE._shift(x_in, 1, 256)
            x3 = WireGatherMoE._shift(x_in, 2, 256)
            x4 = WireGatherMoE._shift(x_in, 3, 256)
            x8 = WireGatherMoE._shift(x_in, 7, 256)
            x16 = WireGatherMoE._shift(x_in, 15, 256)
            v1, v2, v3, v4, v8, v16 = (x_in < 256), (x2 < 256), (x3 < 256), (x4 < 256), (x8 < 256), (x16 < 256)
            tri_idx = torch.where(v1 & v2 & v3, ((x1 * 37) ^ (x2.clamp(0, 255) * 13) ^ (x3.clamp(0, 255) * 3)) & 511, torch.full_like(x1, 512))
            wd2_idx = torch.where(v2 & v4, (x2.clamp(0, 255) - x4.clamp(0, 255)) & 255, torch.full_like(x1, 256))
            wd4_idx = torch.where(v4 & v8, (x4.clamp(0, 255) - x8.clamp(0, 255)) & 255, torch.full_like(x1, 256))
            wd8_idx = torch.where(v8 & v16, (x8.clamp(0, 255) - x16.clamp(0, 255)) & 255, torch.full_like(x1, 256))
            x = x + self.tri_emb(tri_idx) + self.wd2_emb(wd2_idx) + self.wd4_emb(wd4_idx) + self.wd8_emb(wd8_idx)

        hc = F.silu(self.dw_conv(self.n_rec(x)))
        rec_s = parallel_mingru_scan(self.rec_k(hc, exp_idx), self.rec_v(hc, exp_idx)).to(x.dtype)
        x = x + self.rec_out(self.n_rec_sub(rec_s), exp_idx)

        hp = self.n_par(x)
        if exact_sram:
            ao, buks = self._hash_exact_sram(hp, exp_idx)
            bal = torch.zeros((), device=x.device)
        else:
            ao, bal = self._hash_train(hp, exp_idx, tau, null_thresh, hard_select)
            buks = 0.0

        u = self.n_ff_sub(F.relu(self.w1(hp, exp_idx)).square())
        fz = 0.0
        if collect_stats:
            with torch.no_grad():
                sc = u.detach().abs().amax(dim=-1, keepdim=True).clamp(min=1e-5) / 7.0
                fz = float((torch.round(u / sc).clamp(-7, 7) == 0).float().mean().item() * 100.0)
        x = x + ao + self.w2(u, exp_idx)

        out = self.head(self.norm(x), exp_idx) * g_ste[:, None, None].to(x.dtype)
        logits = out[..., :256].float()
        if copy_precomp is None:
            c_byte, c_hit = compute_copy_lru(x_in, ngrams=(2, 3, 4, 6), copy_key_bits=self.copy_key_bits, copy_ways=self.copy_ways)
        else:
            c_byte, c_hit = copy_precomp
        if self.use_stride_lut:
            g_loc = F.softplus(out[..., 256:272].float())
            g_lru = F.softplus(out[..., 272:288].float())
            x1 = x_in.clamp(0, 255)
            loc_cands = [WireGatherMoE._shift(x_in, d - 1, 0).clamp(0, 255) for d in WireGatherMoE.LOCAL_OFFS]
            loc_valids = [(WireGatherMoE._shift(x_in, d - 1, 256) < 256).float() for d in WireGatherMoE.LOCAL_OFFS]
            loc_cands.extend([torch.zeros_like(x1), torch.full_like(x1, 255)])
            loc_valids.extend([torch.ones_like(x1, dtype=torch.float32), torch.ones_like(x1, dtype=torch.float32)])
            for s in (1, 2, 4, 8):
                xs = WireGatherMoE._shift(x_in, s - 1, 256)
                x2s = WireGatherMoE._shift(x_in, 2 * s - 1, 256)
                loc_cands.append((2 * xs.clamp(0, 255) - x2s.clamp(0, 255)) & 255)
                loc_valids.append(((xs < 256) & (x2s < 256)).float())
            logits = logits.scatter_add(-1, torch.stack(loc_cands, dim=-1), g_loc * torch.stack(loc_valids, dim=-1))
            logits = logits.scatter_add(-1, c_byte, g_lru * c_hit)
        else:
            g_lru = F.softplus(out[..., 256:272].float())
            logits = logits.scatter_add(-1, c_byte, g_lru * c_hit)

        stats = {
            "act_zeros_pct": [fz],
            "buckets": buks,
            "copy_hit_pct": float((c_hit.sum(dim=-1) > 0).float().mean().item() * 100.0) if collect_stats else 0.0,
            "expert_ids": exp_idx.detach().cpu().tolist() if collect_stats else [],
        }
        return logits, lb_loss + 5.0 * bal, stats

    def hw_report(self, act_zeros_pct: list[float]) -> dict:
        d, h, kb, vb, df = self.d_model, self.n_heads, self.key_bits, self.val_bits, self.d_ff
        fz = act_zeros_pct[0] if act_zeros_pct else 96.0
        head_out = 288 if self.use_stride_lut else 272
        dense_m = 3 * d * d + d * (h * kb + h * vb) + (h * vb) * d + d * df + d * head_out
        w2_nom = df * d
        w2_eff = w2_nom * max(0.02, 1.0 - fz / 100.0)
        tot_nom = dense_m + w2_nom
        eff_m = dense_m + w2_eff
        layers = [self.rec_k, self.rec_v, self.rec_out, self.q_proj, self.v_proj, self.h_out, self.w1, self.w2, self.head]
        wz = float(np.mean([ly.weight_zero_pct() for ly in layers]))
        e_w158 = eff_m * 0.130 * ((1.0 - wz / 100.0) / 0.62) * 1e-3
        e_dense = eff_m * 0.175 * 1e-3
        fixed_pj_b = 2.15  # 1.80 (256-sym AC + 17 KB Copy SRAM) + 0.35 (8 KB Hash SRAM + MinGRU)
        tot_w158 = e_w158 + fixed_pj_b
        tot_dense = e_dense + fixed_pj_b
        tot_params = tot_nom * self.n_experts
        area_3nm_mm2 = tot_params * 0.038e-6 + 0.008
        return {
            "family": "HashFormerV3MiniMoE",
            "n_experts": self.n_experts,
            "d_model": d, "d_ff": df, "n_heads": h,
            "active_ternary_params": int(tot_nom),
            "total_ternary_params": int(tot_params),
            "eff_macs_per_byte": int(round(eff_m)),
            "w_zero_pct": [round(wz, 1)],
            "act_zero_pct": [round(fz, 1)],
            "neural_3nm_w158_pj_byte": round(e_w158, 3),
            "fixed_3nm_pj_byte": fixed_pj_b,
            "total_3nm_w158_pj_bit": round(tot_w158 / 8.0, 4),
            "pct_hbm3e_w158": round(100.0 * (tot_w158 / 8.0) / 4.0, 2),
            "pct_hbm3e_dense_bound": round(100.0 * (tot_dense / 8.0) / 4.0, 2),
            "engine_3nm_mm2": round(area_3nm_mm2, 4),
        }


@torch.inference_mode()
def eval_model_on_files(model: nn.Module, files_dict: dict[str, Path], n_blocks_4k: int = 16, eval_subblocks: bool = True) -> dict:
    """100% Bit-Exact 4 KB Binary AC (+4B hdr + exact router bits) + aligned 512B/128B evaluation."""
    model.eval()
    is_hf = isinstance(model, HashFormerV3MiniMoE)
    is_nib = (getattr(model, "head_type", "full256") == "nibble")
    n_exp = model.n_experts
    router_bits = math.ceil(math.log2(max(1, n_exp)))

    ac_4k = {}
    sub_512 = {}
    sub_128 = {}
    z_lists = None
    h_all = []
    exp_cnt = np.zeros(n_exp, dtype=np.int64)

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for fname, path in files_dict.items():
            if not path.exists():
                continue
            raw = np.frombuffer(path.read_bytes()[: n_blocks_4k * 4096], dtype=np.uint8)
            nb4 = min(len(raw) // 4096, n_blocks_4k)
            if nb4 == 0:
                continue
            data = raw[: nb4 * 4096]
            raw4 = data.reshape(nb4, 4096)
            xin4 = np.empty((nb4, 4096), dtype=np.int64)
            xin4[:, 0] = 256
            xin4[:, 1:] = raw4[:, :-1]
            tot_ac = tot_hdr_bits = 0
            for bi in range(nb4):
                xt = torch.from_numpy(xin4[bi : bi + 1]).cuda()
                yt = torch.from_numpy(raw4[bi : bi + 1].astype(np.int64)).cuda()
                if is_hf:
                    preds, _, st = model(xt, yt, exact_sram=True, collect_stats=True)
                else:
                    preds, _, st = model(xt, yt, collect_stats=True)
                az = st["act_zeros_pct"]
                if z_lists is None:
                    z_lists = [[] for _ in range(len(az))]
                for i, v in enumerate(az):
                    z_lists[i].append(v)
                h_all.append(st["copy_hit_pct"])
                for eid in st["expert_ids"]:
                    exp_cnt[eid] += 1

                if is_nib:
                    p_hi = torch.softmax(preds[0][0].float(), dim=-1).cpu().numpy()
                    p_lo = torch.softmax(preds[1][0].float(), dim=-1).cpu().numpy()
                    bp = nibble_probs_to_bit_probs(p_hi, p_lo, raw4[bi])
                else:
                    probs = torch.softmax(preds[0].float(), dim=-1).cpu().numpy()
                    bp = byte_probs_to_bit_probs(probs, raw4[bi])
                ac_b, _ = binary_ac_encode_block(raw4[bi], bp)
                tot_ac += ac_b
                tot_hdr_bits += 32 + router_bits  # 4-byte framing header + exact router expert_id bits
            ac_4k[fname] = round((tot_ac * 8.0 + tot_hdr_bits) / (nb4 * 4096), 4)

            if eval_subblocks:
                nb_s = min(nb4, 8)
                data_s = data[: nb_s * 4096]
                for bsz, out_d in ((512, sub_512), (128, sub_128)):
                    P = 4096 // bsz
                    chunks = data_s.reshape(nb_s * P, bsz)
                    xin_s = np.empty((len(chunks), bsz), dtype=np.int64)
                    xin_s[:, 0] = 256
                    xin_s[:, 1:] = chunks[:, :-1]
                    ce_acc = 0.0
                    for i in range(0, len(chunks), 64):
                        xt = torch.from_numpy(xin_s[i : i + 64]).cuda()
                        yt = torch.from_numpy(chunks[i : i + 64].astype(np.int64)).cuda()
                        if is_hf:
                            preds, _, _ = model(xt, yt, exact_sram=True)
                        else:
                            preds, _, _ = model(xt, yt)
                        if is_nib:
                            ce = (
                                F.cross_entropy(preds[0].float().reshape(-1, 16), (yt >> 4).reshape(-1))
                                + F.cross_entropy(preds[1].float().reshape(-1, 16), (yt & 0xF).reshape(-1))
                            ).item()
                        else:
                            ce = F.cross_entropy(preds.float().reshape(-1, 256), yt.reshape(-1)).item()
                        ce_acc += ce * len(xt)
                    hdr_bits_per_chunk = (8 if bsz <= 128 else 16) + router_bits
                    out_d[fname] = round((ce_acc / len(chunks)) / math.log(2.0) + hdr_bits_per_chunk / bsz, 4)

    mean_z = [round(float(np.mean(zl)), 1) for zl in (z_lists or [])]
    return {
        "ac_4kb": ac_4k,
        "sub_512b": sub_512,
        "sub_128b": sub_128,
        "act_zeros_pct": mean_z,
        "copy_hit_pct": round(float(np.mean(h_all)), 1) if h_all else 0.0,
        "expert_usage": exp_cnt.tolist(),
        "active_experts": int((exp_cnt > 0).sum()),
    }
