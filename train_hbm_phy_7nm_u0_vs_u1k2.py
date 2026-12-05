#!/usr/bin/env python3
"""Real-7nm ASAP7 HBM3E PHY Pure In-Order Dense (E=1, ZERO MoE!) 4-Arm Shootout.

Matt's HBM3E PHY decision via `%408`: Pure In-Order Dense (E=1, zero queues/crossbar/reordering) hits
BOTH <=50% HBM PHY area (6.4-8.0 mm^2/TB) AND <=1.75 pJ/bit break-even at real 7nm (2.3-2.9 GHz @ 0.50-0.55V)!

4 Clean Pure-Dense (E=1, sp65, ShiftOnly, Nibble Head) Arms on 2.5GB corpus + 29-file 4KB AC & 256B sub-block:
  (a) `U0_Dense_K1_ShiftOnly`:         E=1, 48x96 -> 96x64 (10.8K params/B, 1B/pass)
  (b) `U1_Dense_K1_ShiftOnly`:         E=1, 64x128 -> 128x64 (16.4K params/B, 1B/pass baseline)
  (c) `U1_Dense_K2_Indep_ShiftOnly`:   E=1, 64x128 -> 128x128 (2 parallel nibble heads, 2B/pass = 12.3K/B)
  (d) `U1_Dense_K2_CondBias_ShiftOnly`: same K=2 + tiny hardware b_{2t}->b_{2t+1} conditional nibble bias LUT
                                        (16x16 hi0->hi1 + 256->16 b0->hi1 + (b0,hi1)->lo1 + 1-bit repeat gate, 0 MACs)

Saves merged results to `/home/matt/compression/results/hbm_phy_7nm_dense_shootout_results.json`.
"""
import argparse
import ctypes
import gc
import json
import math
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from delta_ternary_bench import DATA_DIR, RESULTS_DIR
from hbm_moe_models import (
    BlockHistogramRouterV2,
    StackedBitLinearMoE,
    WireGatherMoE,
    _chunk32_stats_and_l1,
    _signoff_7nm_energy_and_area,
    collect_29_files,
    make_norm,
    nibble_probs_to_bit_probs,
    set_weight_sparsity,
)
from run_nand_evo import binary_ac_encode_block
from train_v3_canonical import compute_copy_lru


_COPYK2_C_SRC = r"""
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static inline uint32_t mix32(uint32_t h, uint32_t x) {
    h ^= x + 0x9e3779b9u + (h << 6) + (h >> 2);
    return h;
}

/* Strictly causal 2-byte-wide 4-Way LRU DirectByteCopy SRAM for K=2 parallel prediction.
 * Given raw byte sequence `raw` [B, L] (even L, T = L/2 pairs):
 * At pair step `t` (pos = 2*t, predicting raw[2t] and raw[2t+1]):
 *   - Updates table with completed 2-byte pairs `(raw[p], raw[p+1])` whose `p+1 < 2*t`
 *     (specifically `p = 2*t - 2` and `p = 2*t - 3` — 100% strictly < 2*t!).
 *   - Queries n-gram ending at `2*t - 1` (`raw[2t-1 .. 2t-ng]`) -> returns BOTH `(tb0, tb1)`
 *     from ONE single 16-bit-wide SRAM read!
 */
void exact_byte_copy_nway_k2(
    const int64_t* raw, int32_t B, int32_t L,
    const int32_t* ngrams, int32_t H, int32_t key_bits, int32_t W,
    int64_t* out_b0, uint8_t* out_h0, int64_t* out_b1, uint8_t* out_h1
) {
    const int32_t T = L / 2;
    const int32_t n_slots = 1 << key_bits;
    const uint32_t addr_mask = (uint32_t)(n_slots - 1);
    const int32_t H_out = H * W;

    uint8_t* tb0 = (uint8_t*)malloc((size_t)n_slots * (size_t)W);
    uint8_t* tb1 = (uint8_t*)malloc((size_t)n_slots * (size_t)W);
    uint8_t* tt  = (uint8_t*)malloc((size_t)n_slots * (size_t)W);
    uint8_t* tv  = (uint8_t*)malloc((size_t)n_slots * (size_t)W);

    for (int32_t b = 0; b < B; ++b) {
        const int64_t* rb = raw + (int64_t)b * L;
        for (int32_t hi = 0; hi < H; ++hi) {
            const int32_t ng = ngrams[hi];
            const uint32_t seed = 0x243f6a88u ^ ((uint32_t)hi * 0x85ebca6bu);
            memset(tv, 0, (size_t)n_slots * (size_t)W);

            for (int32_t t = 0; t < T; ++t) {
                const int32_t pos = 2 * t;
                /* Insert up to 2 newly-completed causal pairs whose second byte is < pos:
                 * p = pos - 3 (bytes pos-3, pos-2) and p = pos - 2 (bytes pos-2, pos-1). */
                for (int32_t p = pos - 3; p <= pos - 2; ++p) {
                    if (p >= ng && p + 1 < pos) {
                        uint32_t h1 = seed, h2 = seed ^ 0x9e3779b9u;
                        for (int32_t k = 0; k < ng; ++k) {
                            uint32_t v = (uint32_t)(rb[p - 1 - k] & 0xFF);
                            h1 = mix32(h1, v);
                            h2 = mix32(h2, v ^ (uint32_t)(k * 37 + 13));
                        }
                        int32_t addr = (int32_t)(h1 & addr_mask);
                        uint8_t tag = (uint8_t)((h2 >> 8) & 0xFFu);
                        uint8_t c0 = (uint8_t)(rb[p] & 0xFF);
                        uint8_t c1 = (uint8_t)(rb[p + 1] & 0xFF);
                        int32_t base_s = addr * W;
                        int32_t found = W - 1;
                        for (int32_t w = 0; w < W; ++w) {
                            if (tv[base_s + w] && tt[base_s + w] == tag && tb0[base_s + w] == c0 && tb1[base_s + w] == c1) {
                                found = w;
                                break;
                            }
                        }
                        for (int32_t w = found; w > 0; --w) {
                            tb0[base_s + w] = tb0[base_s + w - 1];
                            tb1[base_s + w] = tb1[base_s + w - 1];
                            tt[base_s + w]  = tt[base_s + w - 1];
                            tv[base_s + w]  = tv[base_s + w - 1];
                        }
                        tb0[base_s] = c0;
                        tb1[base_s] = c1;
                        tt[base_s]  = tag;
                        tv[base_s]  = 1;
                    }
                }

                /* Query single 2-byte-wide SRAM entry using n-gram strictly ending at pos - 1! */
                int64_t base_o = ((int64_t)b * T + t) * H_out + hi * W;
                if (pos >= ng) {
                    uint32_t h1 = seed, h2 = seed ^ 0x9e3779b9u;
                    for (int32_t k = 0; k < ng; ++k) {
                        uint32_t v = (uint32_t)(rb[pos - 1 - k] & 0xFF);
                        h1 = mix32(h1, v);
                        h2 = mix32(h2, v ^ (uint32_t)(k * 37 + 13));
                    }
                    int32_t addr = (int32_t)(h1 & addr_mask);
                    uint8_t tag = (uint8_t)((h2 >> 8) & 0xFFu);
                    int32_t base_s = addr * W;
                    for (int32_t w = 0; w < W; ++w) {
                        if (tv[base_s + w] && tt[base_s + w] == tag) {
                            out_b0[base_o + w] = (int64_t)tb0[base_s + w];
                            out_b1[base_o + w] = (int64_t)tb1[base_s + w];
                            out_h0[base_o + w] = 1;
                            out_h1[base_o + w] = 1;
                        } else {
                            out_b0[base_o + w] = 0; out_h0[base_o + w] = 0;
                            out_b1[base_o + w] = 0; out_h1[base_o + w] = 0;
                        }
                    }
                } else {
                    for (int32_t w = 0; w < W; ++w) {
                        out_b0[base_o + w] = 0; out_h0[base_o + w] = 0;
                        out_b1[base_o + w] = 0; out_h1[base_o + w] = 0;
                    }
                }
            }
        }
    }
    free(tb0); free(tb1); free(tt); free(tv);
}
"""

_LIBK2 = None


def _get_copy_k2_lib():
    global _LIBK2
    if _LIBK2 is None:
        so = Path(tempfile.gettempdir()) / "libexact_byte_copy_k2_v1.so"
        if not so.exists():
            c = Path(tempfile.gettempdir()) / "exact_byte_copy_k2_v1.c"
            c.write_text(_COPYK2_C_SRC)
            subprocess.run(["gcc", "-O3", "-shared", "-fPIC", str(c), "-o", str(so)], check=True)
        lib = ctypes.CDLL(str(so))
        lib.exact_byte_copy_nway_k2.argtypes = [
            ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32,
            ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        _LIBK2 = lib
    return _LIBK2


@torch.no_grad()
def compute_copy_lru_k2(raw_bytes: torch.Tensor, ngrams=(2, 3, 4, 6), copy_key_bits: int = 9, copy_ways: int = 4):
    """Exact 2-byte-wide 4-Way LRU DirectByteCopy SRAM (1 SRAM lookup returns BOTH (b_{2t}, b_{2t+1})!)."""
    lib = _get_copy_k2_lib()
    B, L = raw_bytes.shape
    T = L // 2
    H = len(ngrams)
    raw_np = np.ascontiguousarray(raw_bytes.detach().cpu().numpy(), dtype=np.int64)
    ng_np = np.ascontiguousarray(ngrams, dtype=np.int32)
    b0 = np.empty((B, T, H * copy_ways), dtype=np.int64)
    h0 = np.empty((B, T, H * copy_ways), dtype=np.uint8)
    b1 = np.empty((B, T, H * copy_ways), dtype=np.int64)
    h1 = np.empty((B, T, H * copy_ways), dtype=np.uint8)
    lib.exact_byte_copy_nway_k2(
        raw_np.ctypes.data, B, L, ng_np.ctypes.data, H, copy_key_bits, copy_ways,
        b0.ctypes.data, h0.ctypes.data, b1.ctypes.data, h1.ctypes.data,
    )
    dev = raw_bytes.device
    return (
        torch.from_numpy(b0).to(dev, non_blocking=True),
        torch.from_numpy(h0).to(dev, dtype=torch.float32, non_blocking=True),
        torch.from_numpy(b1).to(dev, non_blocking=True),
        torch.from_numpy(h1).to(dev, dtype=torch.float32, non_blocking=True),
    )


class WireGatherK2Dense(nn.Module):
    """Pure In-Order Dense (E=1) 2-Byte Parallel WireGather (Stride=2 bytes/step, sp65, ShiftOnly)."""

    TAPS_8 = (1, 2, 3, 4, 6, 8, 12, 16)
    LOCAL_OFFS_0 = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32)  # relative to 2t -> all <= 2t-1
    LOCAL_OFFS_1 = (2, 3, 4, 5, 7, 9, 13, 17, 25, 33)  # relative to 2t+1 -> all <= 2t-1!

    def __init__(
        self,
        n_taps: int = 8,
        d_nb: int = 8,
        hidden_dims: tuple[int, ...] = (128,),
        n_experts: int = 1,
        copy_key_bits: int = 9,
        copy_ways: int = 4,
        shift_only: bool = True,
        cond_bias: bool = False,
    ):
        super().__init__()
        assert n_experts == 1, "Pure In-Order Dense HBM PHY requires E=1!"
        self.taps = self.TAPS_8
        self.n_taps = len(self.taps)
        self.d_nb = d_nb
        self.d_in = self.n_taps * d_nb
        self.hidden_dims = tuple(hidden_dims)
        self.n_experts = 1
        self.head_type = "nibble_k2"
        self.copy_key_bits = copy_key_bits
        self.copy_ways = copy_ways
        self.shift_only = shift_only
        self.shift_norm = shift_only
        self.shift_rescale = shift_only
        self.cond_bias = cond_bias

        self.nb_emb = nn.Embedding(257, d_nb)
        self.bi_emb = nn.Embedding(513, self.d_in)
        self.tri_emb = nn.Embedding(513, self.d_in)
        self.wd2_emb = nn.Embedding(257, self.d_in)
        self.wd4_emb = nn.Embedding(257, self.d_in)
        self.wd8_emb = nn.Embedding(257, self.d_in)
        for e in (self.nb_emb, self.bi_emb, self.tri_emb, self.wd2_emb, self.wd4_emb, self.wd8_emb):
            nn.init.normal_(e.weight, std=0.02)

        self.router = BlockHistogramRouterV2(n_experts=1)
        self.n_in = make_norm(self.d_in, shift_only=shift_only)

        self.layers = nn.ModuleList()
        self.norms = nn.ModuleList()
        prev_d = self.d_in
        for hd in self.hidden_dims:
            self.layers.append(StackedBitLinearMoE(1, prev_d, hd, act_bits=4, shift_only=shift_only))
            self.norms.append(make_norm(hd, shift_only=shift_only))
            prev_d = hd

        self.out_dim = 128 + (1 if cond_bias else 0)
        self.head = StackedBitLinearMoE(1, prev_d, self.out_dim, act_bits=4, shift_only=shift_only)

        self.hi_to_lo_lut0 = nn.Embedding(256 * 16, 16)
        self.hi_to_lo_lut1 = nn.Embedding(256 * 16, 16)
        nn.init.zeros_(self.hi_to_lo_lut0.weight)
        nn.init.zeros_(self.hi_to_lo_lut1.weight)
        self.hi_lo_scale0 = nn.Parameter(torch.zeros(1, 16, 16))
        self.hi_lo_scale1 = nn.Parameter(torch.zeros(1, 16, 16))

        if cond_bias:
            # Tiny hardware conditional nibble bias LUT: 16x16 hi0->hi1 + 256->16 b0->hi1 + (b0, hi1)->lo1 + 1-bit repeat gate
            self.b0_to_hi1_lut = nn.Embedding(256, 16)
            nn.init.zeros_(self.b0_to_hi1_lut.weight)
            self.hi0_to_hi1_lut = nn.Parameter(torch.zeros(16, 16))
        else:
            self.b0_to_hi1_lut = None
            self.hi0_to_hi1_lut = None

    @staticmethod
    def _gather_before_2t(raw_bytes: torch.Tensor, offset: int, fill: int = 256) -> torch.Tensor:
        B, L = raw_bytes.shape
        T = L // 2
        idx = torch.arange(0, L, 2, device=raw_bytes.device) - offset
        valid = idx >= 0
        gathered = raw_bytes[:, idx.clamp(min=0)]
        return torch.where(valid.unsqueeze(0), gathered, torch.full((B, T), fill, dtype=raw_bytes.dtype, device=raw_bytes.device))

    def forward(
        self,
        raw_bytes: torch.Tensor,
        copy_precomp: tuple | None = None,
        collect_stats: bool = False,
    ):
        B, L = raw_bytes.shape
        assert L % 2 == 0
        exp_idx = torch.zeros(B, dtype=torch.long, device=raw_bytes.device)

        h = torch.cat([self.nb_emb(self._gather_before_2t(raw_bytes, d, 256)) for d in self.taps], dim=-1)
        x1 = self._gather_before_2t(raw_bytes, 1, 256)
        x2 = self._gather_before_2t(raw_bytes, 2, 256)
        x3 = self._gather_before_2t(raw_bytes, 3, 256)
        x4 = self._gather_before_2t(raw_bytes, 4, 256)
        x8 = self._gather_before_2t(raw_bytes, 8, 256)
        x16 = self._gather_before_2t(raw_bytes, 16, 256)
        v1, v2, v3, v4, v8, v16 = (x1 < 256), (x2 < 256), (x3 < 256), (x4 < 256), (x8 < 256), (x16 < 256)
        x1c = x1.clamp(0, 255)

        bi_idx = torch.where(v1 & v2, ((x1c * 31) ^ (x2.clamp(0, 255) * 7)) & 511, torch.full_like(x1, 512))
        tri_idx = torch.where(v1 & v2 & v3, ((x1c * 37) ^ (x2.clamp(0, 255) * 13) ^ (x3.clamp(0, 255) * 3)) & 511, torch.full_like(x1, 512))
        wd2_idx = torch.where(v2 & v4, (x2.clamp(0, 255) - x4.clamp(0, 255)) & 255, torch.full_like(x1, 256))
        wd4_idx = torch.where(v4 & v8, (x4.clamp(0, 255) - x8.clamp(0, 255)) & 255, torch.full_like(x1, 256))
        wd8_idx = torch.where(v8 & v16, (x8.clamp(0, 255) - x16.clamp(0, 255)) & 255, torch.full_like(x1, 256))

        h = self.n_in(h + self.bi_emb(bi_idx) + self.tri_emb(tri_idx) + self.wd2_emb(wd2_idx) + self.wd4_emb(wd4_idx) + self.wd8_emb(wd8_idx))

        act_zeros, c32_zeros = [], []
        c32_l1_sum = torch.zeros((), device=h.device, dtype=torch.float32)
        u = h
        for layer, norm in zip(self.layers, self.norms):
            u = norm(F.relu(layer(u, exp_idx)).square())
            if self.training or collect_stats:
                c32_l1, az, c32z = _chunk32_stats_and_l1(u, compute_pct=collect_stats)
                c32_l1_sum = c32_l1_sum + c32_l1
                if collect_stats:
                    act_zeros.append(az)
                    c32_zeros.append(c32z)
        c32_l1_mean = c32_l1_sum / max(1, len(self.layers))

        out = self.head(u, exp_idx)
        out0 = out[..., :64]
        out1 = out[..., 64:128]

        if copy_precomp is None:
            c_b0, c_h0, c_b1, c_h1 = compute_copy_lru_k2(raw_bytes, copy_key_bits=self.copy_key_bits, copy_ways=self.copy_ways)
        else:
            c_b0, c_h0, c_b1, c_h1 = copy_precomp

        y0 = raw_bytes[:, 0::2]
        y1 = raw_bytes[:, 1::2]
        y0_hi = (y0 >> 4).clamp(0, 15)
        y1_hi = (y1 >> 4).clamp(0, 15)

        # Byte 0 (`b_{2t}`)
        lc0_b = [self._gather_before_2t(raw_bytes, d, 0).clamp(0, 255) for d in self.LOCAL_OFFS_0]
        lc0_v = [(self._gather_before_2t(raw_bytes, d, 256) < 256).float() for d in self.LOCAL_OFFS_0]
        lc0_b.extend([torch.zeros_like(x1c), torch.full_like(x1c, 255)])
        lc0_v.extend([torch.ones_like(x1c, dtype=torch.float32), torch.ones_like(x1c, dtype=torch.float32)])
        for s in (1, 2, 4, 8):
            xs = self._gather_before_2t(raw_bytes, s, 256)
            x2s = self._gather_before_2t(raw_bytes, 2 * s, 256)
            lc0_b.append((2 * xs.clamp(0, 255) - x2s.clamp(0, 255)) & 255)
            lc0_v.append(((xs < 256) & (x2s < 256)).float())
        lc0_byte, lc0_val = torch.stack(lc0_b, dim=-1), torch.stack(lc0_v, dim=-1)

        l0_hi = out0[..., :16].float()
        l0_lo = out0[..., 16:32].float() + self.hi_to_lo_lut0((x1c << 4) | y0_hi).float() + self.hi_lo_scale0[0][y0_hi].float()
        g0_loc = F.softplus(out0[..., 32:48].float())
        g0_lru = F.softplus(out0[..., 48:64].float())
        lc0_hi, lc0_lo = (lc0_byte >> 4).clamp(0, 15), (lc0_byte & 0xF).clamp(0, 15)
        l0_hi = l0_hi.scatter_add(-1, lc0_hi, g0_loc * lc0_val)
        l0_lo = l0_lo.scatter_add(-1, lc0_lo, g0_loc * lc0_val * (lc0_hi == y0_hi.unsqueeze(-1)).float())
        c0_hi, c0_lo = (c_b0 >> 4).clamp(0, 15), (c_b0 & 0xF).clamp(0, 15)
        l0_hi = l0_hi.scatter_add(-1, c0_hi, g0_lru * c_h0)
        l0_lo = l0_lo.scatter_add(-1, c0_lo, g0_lru * c_h0 * (c0_hi == y0_hi.unsqueeze(-1)).float())

        # Byte 1 (`b_{2t+1}`)
        lc1_b = [self._gather_before_2t(raw_bytes, d - 1, 0).clamp(0, 255) for d in self.LOCAL_OFFS_1]
        lc1_v = [(self._gather_before_2t(raw_bytes, d - 1, 256) < 256).float() for d in self.LOCAL_OFFS_1]
        lc1_b.extend([torch.zeros_like(x1c), torch.full_like(x1c, 255)])
        lc1_v.extend([torch.ones_like(x1c, dtype=torch.float32), torch.ones_like(x1c, dtype=torch.float32)])
        for s in (2, 4, 8, 16):
            xs = self._gather_before_2t(raw_bytes, s - 1, 256)
            x2s = self._gather_before_2t(raw_bytes, 2 * s - 1, 256)
            lc1_b.append((2 * xs.clamp(0, 255) - x2s.clamp(0, 255)) & 255)
            lc1_v.append(((xs < 256) & (x2s < 256)).float())
        lc1_byte, lc1_val = torch.stack(lc1_b, dim=-1), torch.stack(lc1_v, dim=-1)

        l1_hi = out1[..., :16].float()
        l1_lo = out1[..., 16:32].float()
        g1_loc = F.softplus(out1[..., 32:48].float())
        g1_lru = F.softplus(out1[..., 48:64].float())

        if self.cond_bias:
            l1_hi = l1_hi + self.b0_to_hi1_lut(y0).float() + self.hi0_to_hi1_lut[y0_hi].float()
            l1_lo = l1_lo + self.hi_to_lo_lut1((y0 << 4) | y1_hi).float()
            g_rep = F.softplus(out[..., 128:129].float())
            y0_lo = (y0 & 0xF).clamp(0, 15)
            l1_hi = l1_hi.scatter_add(-1, y0_hi.unsqueeze(-1), g_rep)
            l1_lo = l1_lo.scatter_add(-1, y0_lo.unsqueeze(-1), g_rep * (y0_hi == y1_hi).unsqueeze(-1).float())
        else:
            l1_lo = l1_lo + self.hi_to_lo_lut1((x1c << 4) | y1_hi).float()
        l1_lo = l1_lo + self.hi_lo_scale1[0][y1_hi].float()

        lc1_hi, lc1_lo = (lc1_byte >> 4).clamp(0, 15), (lc1_byte & 0xF).clamp(0, 15)
        l1_hi = l1_hi.scatter_add(-1, lc1_hi, g1_loc * lc1_val)
        l1_lo = l1_lo.scatter_add(-1, lc1_lo, g1_loc * lc1_val * (lc1_hi == y1_hi.unsqueeze(-1)).float())
        c1_hi, c1_lo = (c_b1 >> 4).clamp(0, 15), (c_b1 & 0xF).clamp(0, 15)
        l1_hi = l1_hi.scatter_add(-1, c1_hi, g1_lru * c_h1)
        l1_lo = l1_lo.scatter_add(-1, c1_lo, g1_lru * c_h1 * (c1_hi == y1_hi.unsqueeze(-1)).float())

        stats = {
            "act_zeros_pct": act_zeros,
            "chunk32_zeros_pct": c32_zeros,
            "chunk32_l1": c32_l1_mean,
            "copy_hit_pct": float((((c_h0.sum(dim=-1) > 0).float().mean() + (c_h1.sum(dim=-1) > 0).float().mean()) * 50.0).item()) if collect_stats else 0.0,
        }
        return (l0_hi, l0_lo, l1_hi, l1_lo), torch.zeros((), device=h.device), stats

    def hw_report(self, act_zeros_pct: list[float], chunk32_zeros_pct: list[float] | None = None) -> dict:
        dims = [self.d_in, *self.hidden_dims, self.out_dim]
        all_layers = [*self.layers, self.head]
        w_zeros = [ly.weight_zero_pct() for ly in all_layers]
        c32_list = chunk32_zeros_pct if chunk32_zeros_pct else [max(0.0, z - 15.0) for z in act_zeros_pct]

        dense_macs_2b = dims[0] * dims[1]
        sparse_layers_2b = []
        tot_nom_2b = dense_macs_2b
        eff_macs_2b = float(dense_macs_2b)
        for i in range(1, len(all_layers)):
            nom = dims[i] * dims[i + 1]
            tot_nom_2b += nom
            az = act_zeros_pct[i - 1] if (i - 1) < len(act_zeros_pct) else 85.0
            c32z = c32_list[i - 1] if (i - 1) < len(c32_list) else 10.0
            eff_macs_2b += nom * max(0.02, 1.0 - az / 100.0)
            sparse_layers_2b.append((nom, w_zeros[i], c32z))

        sparse_layers_1b = [(nom // 2, wz, c32z) for nom, wz, c32z in sparse_layers_2b]
        sig = _signoff_7nm_energy_and_area(
            dense_macs=dense_macs_2b // 2,
            sparse_mac_layers=sparse_layers_1b,
            dense_w_zero_pct=w_zeros[0],
            n_experts=1,
            n_rescale_rows=sum(dims[1:]) // 2,
            n_norm_lanes=sum(dims[:-1]) // 2,
            n_relu2_ch=sum(self.hidden_dims) // 2,
            n_mingru_ch=0,
            is_nibble=True,
            shift_only=self.shift_only,
            shift_norm=self.shift_norm,
            shift_rescale=self.shift_rescale,
            is_hfv3=False,
        )
        return {
            "family": "WireGatherK2Dense",
            "k_bytes_per_step": 2,
            "cond_bias": self.cond_bias,
            "n_experts": 1,
            "dims": dims,
            "active_params_per_step": int(tot_nom_2b),
            "active_params_per_byte": int(tot_nom_2b // 2),
            "total_ternary_params": int(tot_nom_2b),
            "eff_macs_per_byte": int(round(eff_macs_2b / 2.0)),
            "w_zero_pct": [round(z, 1) for z in w_zeros],
            "act_zero_pct": [round(z, 1) for z in act_zeros_pct],
            "chunk32_zero_pct": [round(z, 1) for z in c32_list],
            **sig,
        }

    def export_w158_npz(self, path: Path):
        arrays = {}
        with torch.no_grad():
            for i, ly in enumerate(self.layers):
                wq, _ = ly.quant_weight_all()
                arrays[f"w{i+1}"] = wq[0].cpu().numpy().astype(np.int8)
            wq_h, _ = self.head.quant_weight_all()
            arrays["head"] = wq_h[0].cpu().numpy().astype(np.int8)
        np.savez(path, **arrays)


@torch.inference_mode()
def eval_dense_29_suites(model, kind: str, suites: dict, n_blocks_4k: int = 16) -> dict:
    """100% Bit-Exact 4 KB Binary AC (+4B hdr, 0 router bits) + 512B, 256B, 128B sub-blocks across all 29 files!"""
    model.eval()
    ac_out, sub512_out, sub256_out, sub128_out = {}, {}, {}, {}
    ac_byp_out = {}
    z_all, c32_all, h_all = [], [], []
    bypass_4k = 8.0 + 32.0 / 4096.0

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for sname, flist in suites.items():
            ac_4k, ac_4k_byp, s512, s256, s128 = {}, {}, {}, {}, {}
            for fname, path in flist:
                if not path.exists():
                    continue
                raw = np.frombuffer(path.read_bytes()[: n_blocks_4k * 4096], dtype=np.uint8)
                nb4 = min(len(raw) // 4096, n_blocks_4k)
                if nb4 == 0:
                    continue
                data = raw[: nb4 * 4096]
                raw4 = data.reshape(nb4, 4096)
                tot_ac = tot_ac_byp = tot_hdr_bits = 0

                for bi in range(nb4):
                    yt = torch.from_numpy(raw4[bi : bi + 1].astype(np.int64)).cuda()
                    if kind == "k1":
                        xin = np.empty((1, 4096), dtype=np.int64)
                        xin[0, 0] = 256
                        xin[0, 1:] = raw4[bi, :-1]
                        xt = torch.from_numpy(xin).cuda()
                        (lhi, llo), _, st = model(xt, yt, collect_stats=True)
                        p_hi = torch.softmax(lhi[0].float(), dim=-1).cpu().numpy()
                        p_lo = torch.softmax(llo[0].float(), dim=-1).cpu().numpy()
                    else:
                        (l0_hi, l0_lo, l1_hi, l1_lo), _, st = model(yt, collect_stats=True)
                        p_hi = np.empty((4096, 16), dtype=np.float32)
                        p_lo = np.empty((4096, 16), dtype=np.float32)
                        p_hi[0::2] = torch.softmax(l0_hi[0].float(), dim=-1).cpu().numpy()
                        p_hi[1::2] = torch.softmax(l1_hi[0].float(), dim=-1).cpu().numpy()
                        p_lo[0::2] = torch.softmax(l0_lo[0].float(), dim=-1).cpu().numpy()
                        p_lo[1::2] = torch.softmax(l1_lo[0].float(), dim=-1).cpu().numpy()

                    z_all.append(st["act_zeros_pct"])
                    c32_all.append(st["chunk32_zeros_pct"])
                    h_all.append(st["copy_hit_pct"])
                    bp = nibble_probs_to_bit_probs(p_hi, p_lo, raw4[bi])
                    ac_b, _ = binary_ac_encode_block(raw4[bi], bp)
                    tot_ac += ac_b
                    tot_ac_byp += min(ac_b, 4096)
                    tot_hdr_bits += 32

                ac_4k[fname] = round((tot_ac * 8.0 + tot_hdr_bits) / (nb4 * 4096), 4)
                ac_4k_byp[fname] = round((tot_ac_byp * 8.0 + tot_hdr_bits) / (nb4 * 4096), 4)

                # Sub-block eval: 512B, 256B (HBM3E burst granularity!), and 128B
                nb_s = min(nb4, 8)
                data_s = data[: nb_s * 4096]
                for bsz, out_d in ((512, s512), (256, s256), (128, s128)):
                    P = 4096 // bsz
                    chunks = data_s.reshape(nb_s * P, bsz)
                    ce_acc = 0.0
                    for i in range(0, len(chunks), 64):
                        yt = torch.from_numpy(chunks[i : i + 64].astype(np.int64)).cuda()
                        if kind == "k1":
                            xin_s = np.empty((len(yt), bsz), dtype=np.int64)
                            xin_s[:, 0] = 256
                            xin_s[:, 1:] = chunks[i : i + 64, :-1]
                            xt = torch.from_numpy(xin_s).cuda()
                            (lhi, llo), _, _ = model(xt, yt)
                            ce_b = (
                                F.cross_entropy(lhi.float().transpose(1, 2), (yt >> 4), reduction="none").mean(dim=1)
                                + F.cross_entropy(llo.float().transpose(1, 2), (yt & 0xF), reduction="none").mean(dim=1)
                            )
                        else:
                            (l0_hi, l0_lo, l1_hi, l1_lo), _, _ = model(yt)
                            y0, y1 = yt[:, 0::2], yt[:, 1::2]
                            ce0 = (
                                F.cross_entropy(l0_hi.float().transpose(1, 2), (y0 >> 4), reduction="none").mean(dim=1)
                                + F.cross_entropy(l0_lo.float().transpose(1, 2), (y0 & 0xF), reduction="none").mean(dim=1)
                            )
                            ce1 = (
                                F.cross_entropy(l1_hi.float().transpose(1, 2), (y1 >> 4), reduction="none").mean(dim=1)
                                + F.cross_entropy(l1_lo.float().transpose(1, 2), (y1 & 0xF), reduction="none").mean(dim=1)
                            )
                            ce_b = 0.5 * (ce0 + ce1)
                        # Zero-expansion bypass per sub-block (16-bit header for 512B/256B, 8-bit for 128B)
                        hdr_bits = 8.0 if bsz <= 128 else 16.0
                        bpb_b = torch.clamp(ce_b / math.log(2.0), max=8.0) + hdr_bits / bsz
                        ce_acc += float(bpb_b.sum().item())
                    out_d[fname] = round(ce_acc / len(chunks), 4)

            ac_out[sname] = {"mean_bpb": round(float(np.mean(list(ac_4k.values()))), 4), "datasets": ac_4k}
            ac_byp_out[sname] = round(float(np.mean(list(ac_4k_byp.values()))), 4)
            sub512_out[sname] = round(float(np.mean(list(s512.values()))), 4)
            sub256_out[sname] = round(float(np.mean(list(s256.values()))), 4)
            sub128_out[sname] = round(float(np.mean(list(s128.values()))), 4)

    ac_out["avg3"] = round(float(np.mean([ac_out[s]["mean_bpb"] for s in suites])), 4)
    ac_byp_out["avg3"] = round(float(np.mean([ac_byp_out[s] for s in suites])), 4)
    sub512_out["avg3"] = round(float(np.mean([sub512_out[s] for s in suites])), 4)
    sub256_out["avg3"] = round(float(np.mean([sub256_out[s] for s in suites])), 4)
    sub128_out["avg3"] = round(float(np.mean([sub128_out[s] for s in suites])), 4)
    mean_z = [round(float(np.mean([zs[i] for zs in z_all])), 1) for i in range(len(z_all[0]))]
    mean_c32 = [round(float(np.mean([cs[i] for cs in c32_all])), 1) for i in range(len(c32_all[0]))]
    return {
        "ac_4kb_16blk": ac_out,
        "ac_4kb_16blk_bypass": ac_byp_out,
        "sub_512b": sub512_out,
        "sub_256b": sub256_out,
        "sub_128b": sub128_out,
        "act_zeros_pct": mean_z,
        "chunk32_zeros_pct": mean_c32,
        "copy_hit_pct": round(float(np.mean(h_all)), 1) if h_all else 0.0,
    }


DENSE_PHY_ARMS = [
    {
        "tag": "U0_Dense_K1_ShiftOnly",
        "kind": "k1",
        "cfg": dict(
            n_taps=8, d_nb=6, hidden_dims=(96,), n_experts=1,
            head_type="nibble", shift_only=True,
        ),
        "target_sp": 0.65,
        "c32_lambda": 0.0,
        "train_mb": 1000.0,
        "lr": 3.5e-3,
        "bs": 64,
        "ga": 1,
    },
    {
        "tag": "U1_Dense_K1_ShiftOnly",
        "kind": "k1",
        "cfg": dict(
            n_taps=8, d_nb=8, hidden_dims=(128,), n_experts=1,
            head_type="nibble", shift_only=True,
        ),
        "target_sp": 0.65,
        "c32_lambda": 0.0,
        "train_mb": 1000.0,
        "lr": 3.5e-3,
        "bs": 64,
        "ga": 1,
    },
    {
        "tag": "U1_Dense_K2_Indep_ShiftOnly",
        "kind": "k2",
        "cfg": dict(
            n_taps=8, d_nb=8, hidden_dims=(128,), n_experts=1,
            shift_only=True, cond_bias=False,
        ),
        "target_sp": 0.65,
        "c32_lambda": 0.0,
        "train_mb": 1000.0,
        "lr": 3.5e-3,
        "bs": 64,
        "ga": 1,
    },
    {
        "tag": "U1_Dense_K2_CondBias_ShiftOnly",
        "kind": "k2",
        "cfg": dict(
            n_taps=8, d_nb=8, hidden_dims=(128,), n_experts=1,
            shift_only=True, cond_bias=True,
        ),
        "target_sp": 0.65,
        "c32_lambda": 0.0,
        "train_mb": 1000.0,
        "lr": 3.5e-3,
        "bs": 64,
        "ga": 1,
    },
]


def train_dense_phy_arm(arm: dict, corp_mm: np.memmap, suites: dict, use_compile: bool, ckpt_dir: Path, npz_dir: Path, steps_override: int | None = None) -> dict:
    t0 = time.perf_counter()
    tag = arm["tag"]
    kind = arm["kind"]
    cfg = arm["cfg"]
    bs, ga = arm["bs"], arm["ga"]
    L = 512
    bytes_per_step = bs * ga * L
    steps = steps_override if steps_override else int(round(arm["train_mb"] * 1e6 / bytes_per_step))
    lr_max = arm["lr"]
    target_sp = arm["target_sp"]
    c32_lam = arm["c32_lambda"]

    torch.manual_seed(42)
    np.random.seed(42)
    model = (WireGatherMoE(**cfg) if kind == "k1" else WireGatherK2Dense(**cfg)).cuda()
    set_weight_sparsity(model, target_sp)

    fn = None
    if use_compile:
        if kind == "k1":
            class _W1(torch.nn.Module):
                def __init__(self, m): super().__init__(); self.m = m
                def forward(self, x, y, cp):
                    preds, _, st = self.m(x, y, copy_precomp=cp, update_bias=False, collect_stats=False)
                    return preds[0], preds[1], st["chunk32_l1"]
            fn = torch.compile(_W1(model))
        else:
            class _W2(torch.nn.Module):
                def __init__(self, m): super().__init__(); self.m = m
                def forward(self, y, cp):
                    preds, _, st = self.m(y, copy_precomp=cp, collect_stats=False)
                    return preds[0], preds[1], preds[2], preds[3], st["chunk32_l1"]
            fn = torch.compile(_W2(model))

    opt = torch.optim.AdamW(model.parameters(), lr=lr_max, betas=(0.9, 0.95), weight_decay=0.01, fused=True)
    n_blks = len(corp_mm) // 4096
    rng = np.random.default_rng(20261222 + abs(hash(tag)) % 10000)
    warmup = min(500, max(50, steps // 15))
    log_every = max(1, steps // 10)

    print(
        f"\n=== [HBM-PHY-7nm-DENSE:{tag}] E=1 kind={kind} sp={target_sp:.2f} ShiftOnly | "
        f"{steps} steps ({steps*bytes_per_step/1e6:.0f} MB, bs={bs}, ga={ga}) ===",
        flush=True,
    )

    model.train()
    ema = None
    t_tr = time.perf_counter()

    for step in range(1, steps + 1):
        cur_lr = (
            lr_max * step / warmup
            if step <= warmup
            else lr_max * (0.06 + 0.94 * 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / max(1, steps - warmup))))
        )
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        cur_c32_lam = c32_lam * min(1.0, max(0.0, (step - warmup) / max(1, steps * 0.35)))

        opt.zero_grad(set_to_none=True)
        step_ce = 0.0
        for _ in range(ga):
            b_sel = rng.integers(0, n_blks, size=bs)
            offs = rng.integers(0, (4096 - L) // 2 + 1, size=bs) * 2
            offs[: bs // 2] = 0
            raw = np.stack([corp_mm[b * 4096 + o : b * 4096 + o + L] for b, o in zip(b_sel, offs)], axis=0)
            yt = torch.from_numpy(raw.astype(np.int64)).cuda(non_blocking=True)

            if kind == "k1":
                xin = np.empty((bs, L), dtype=np.int64)
                xin[:, 0] = 256
                xin[:, 1:] = raw[:, :-1]
                xt = torch.from_numpy(xin).cuda(non_blocking=True)
                c_pre = compute_copy_lru(xt, ngrams=(2, 3, 4, 6), copy_key_bits=9, copy_ways=4)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    if use_compile:
                        lhi, llo, c32_l1 = fn(xt, yt, c_pre)
                    else:
                        (lhi, llo), _, st = model(xt, yt, copy_precomp=c_pre, update_bias=False, collect_stats=False)
                        c32_l1 = st["chunk32_l1"]
                    ce = (
                        F.cross_entropy(lhi.float().reshape(-1, 16), (yt >> 4).reshape(-1))
                        + F.cross_entropy(llo.float().reshape(-1, 16), (yt & 0xF).reshape(-1))
                    )
                    loss = (ce + cur_c32_lam * c32_l1) / ga
            else:
                c_pre = compute_copy_lru_k2(yt, copy_key_bits=9, copy_ways=4)
                y0, y1 = yt[:, 0::2], yt[:, 1::2]
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    if use_compile:
                        l0_hi, l0_lo, l1_hi, l1_lo, c32_l1 = fn(yt, c_pre)
                    else:
                        (l0_hi, l0_lo, l1_hi, l1_lo), _, st = model(yt, copy_precomp=c_pre, collect_stats=False)
                        c32_l1 = st["chunk32_l1"]
                    ce0 = (
                        F.cross_entropy(l0_hi.float().reshape(-1, 16), (y0 >> 4).reshape(-1))
                        + F.cross_entropy(l0_lo.float().reshape(-1, 16), (y0 & 0xF).reshape(-1))
                    )
                    ce1 = (
                        F.cross_entropy(l1_hi.float().reshape(-1, 16), (y1 >> 4).reshape(-1))
                        + F.cross_entropy(l1_lo.float().reshape(-1, 16), (y1 & 0xF).reshape(-1))
                    )
                    ce = 0.5 * (ce0 + ce1)
                    loss = (ce + cur_c32_lam * c32_l1) / ga

            loss.backward()
            step_ce += ce.item() / ga

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        bpb = step_ce / math.log(2.0)
        ema = bpb if ema is None else (0.98 * ema + 0.02 * bpb)
        if step % log_every == 0 or step == steps:
            dt = time.perf_counter() - t_tr
            sps = step / max(dt, 1e-6)
            eta = (steps - step) / max(sps, 1e-6) / 60.0
            print(f"  [{tag:34s}] {step:6d}/{steps} | ema={ema:.4f} | {sps:.1f} step/s | ETA {eta:.1f}m", flush=True)

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    npz_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"tag": tag, "kind": kind, "cfg": cfg, "target_sp": target_sp, "state_dict": model.state_dict()}, ckpt_dir / f"{tag}.pt")
    if kind == "k1":
        model.export_expert0_w158_npz(npz_dir / f"{tag}_sp65.npz")
    else:
        model.export_w158_npz(npz_dir / f"{tag}_sp65.npz")

    ev = eval_dense_29_suites(model, kind, suites, n_blocks_4k=16)
    hw = model.hw_report(ev["act_zeros_pct"], ev["chunk32_zeros_pct"])

    el = round(time.perf_counter() - t0, 1)
    a4 = ev["ac_4kb_16blk"]
    a4b = ev["ac_4kb_16blk_bypass"]
    s256 = ev["sub_256b"]
    print(
        f"==> [{tag}] 4KB AC={a4['avg3']:.4f} (byp={a4b['avg3']:.4f}, {8.0/a4b['avg3']:.2f}x | "
        f"Sil={a4['Silesia-12']['mean_bpb']:.3f} Mod={a4['Modern-7']['mean_bpb']:.3f} Orig={a4['Orig-10']['mean_bpb']:.3f}) | "
        f"512B={ev['sub_512b']['avg3']:.4f} 256B={s256['avg3']:.4f} ({8.0/s256['avg3']:.2f}x) 128B={ev['sub_128b']['avg3']:.4f} | "
        f"act_z={ev['act_zeros_pct']} c32_z={ev['chunk32_zeros_pct']} | {el}s",
        flush=True,
    )

    del model, fn, opt
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "tag": tag,
        "kind": kind,
        "cfg": cfg,
        "target_sp": target_sp,
        "steps": steps,
        "train_mb": round(steps * bytes_per_step / 1e6, 1),
        "hw_v6_eco": hw,
        "eval": ev,
        "elapsed_s": el,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", type=str, default="")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--out", type=str, default="")
    ap.add_argument("--merge", type=str, default="")
    args = ap.parse_args()

    final_out = RESULTS_DIR / "hbm_phy_7nm_dense_shootout_results.json"
    if args.merge:
        merged = {}
        gpus = []
        for p_str in [s.strip() for s in args.merge.split(",") if s.strip()]:
            d = json.loads(Path(p_str).read_text())
            if d.get("gpu") and d["gpu"] not in gpus:
                gpus.append(d["gpu"])
            for r in d.get("results", []):
                merged[r["tag"]] = r
        final_out.write_text(json.dumps({
            "schema_version": "hbm_phy_7nm_dense_shootout_1.0",
            "gpus": gpus,
            "results": [merged[a["tag"]] for a in DENSE_PHY_ARMS if a["tag"] in merged],
        }, indent=2))
        print(f"MERGED {len(merged)}/4 Dense PHY arms -> {final_out}", flush=True)
        return

    out_path = Path(args.out) if args.out else final_out
    ckpt_dir = RESULTS_DIR / "hbm_phy_7nm_dense_ckpts"
    npz_dir = RESULTS_DIR / "hbm_phy_7nm_dense_npz"
    corp_path = DATA_DIR / "_corpus_v2_real_2.5gb.bin"
    if not corp_path.exists():
        corp_path = DATA_DIR / "_corpus_v2_real_22gb.bin"
    corp_mm = np.memmap(corp_path, dtype=np.uint8, mode="r")
    suites = collect_29_files()

    print(f"GPU: {torch.cuda.get_device_name(0)} | corpus={corp_path.name} | compile={args.compile} | out={out_path.name}", flush=True)
    existing = {}
    if out_path.exists() and not args.steps:
        try:
            for r in json.loads(out_path.read_text()).get("results", []):
                existing[r["tag"]] = r
        except Exception:
            pass

    sel = [s.strip() for s in args.only.split(",") if s.strip()]
    for arm in DENSE_PHY_ARMS:
        if sel and not any(f in arm["tag"] for f in sel):
            continue
        if arm["tag"] in existing and not args.steps:
            print(f"[SKIP] {arm['tag']} already done", flush=True)
            continue
        res = train_dense_phy_arm(arm, corp_mm, suites, args.compile, ckpt_dir, npz_dir, args.steps)
        existing[arm["tag"]] = res
        out_path.write_text(json.dumps({
            "schema_version": "hbm_phy_7nm_dense_shootout_1.0",
            "gpu": torch.cuda.get_device_name(0),
            "results": [existing[a["tag"]] for a in DENSE_PHY_ARMS if a["tag"] in existing],
        }, indent=2))
        print(f"Saved incremental ({len(existing)} arms) -> {out_path}", flush=True)

    print("\n=== PURE-DENSE HBM3E PHY 7nm SHARD COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
