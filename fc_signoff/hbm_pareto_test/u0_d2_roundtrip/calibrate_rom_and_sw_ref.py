#!/usr/bin/env python3
"""Monograph D2: Calibrate rom_lean_4p75kb for REAL baked U0 silicon (U0_K2_1L_gpu_sp65.npz)
and compute exact PyTorch CPU software vs bit-exact hardware reference metrics on 6 real 512 B test pages.

ZERO GPU USAGE (CPU-only PyTorch).
ZERO test-set leakage (calibration uses strictly *_train_4kb.bin; evaluation uses strictly *_test_4kb.bin).
w1 (96x48) and head (104x96) are 100% FROZEN to U0_K2_1L_gpu_sp65.npz (physically baked in u0_gpu_{w1_0,head_0,head_1}_routed.v).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, "/home/matt/compression")
from hbm_moe_models import nibble_probs_to_bit_probs
from run_nand_evo import binary_ac_encode_block
from train_hbm_phy_7nm_u0_vs_u1k2 import compute_copy_lru_k2

OUT_DIR = Path("/home/matt/compression/fc_signoff/hbm_pareto_test/u0_d2_roundtrip")
OUT_DIR.mkdir(parents=True, exist_ok=True)
GPU_PAGES_DIR = Path("/home/matt/compression/data/hbm_real_gpu_pages")
NPZ_PATH = Path("/home/matt/compression/results/hbm_phy_7nm_gpu_npz/U0_K2_1L_gpu_sp65.npz")
STAGE1_JSON = Path("/home/matt/compression/results/hbm_phy_7nm_gpu_stage1.json")

TAPS_8 = (1, 2, 3, 4, 6, 8, 12, 16)
LOCAL_OFFS_0 = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32)
LOCAL_OFFS_1 = (2, 3, 4, 5, 7, 9, 13, 17, 25, 33)

TEST_WORKLOADS = [
    "gpu_hpc_spmv_csr",
    "gpu_gfx_gbuffer_rgba_z",
    "gpu_gfx_bvh_raytrace",
    "gpu_llm_bf16_weights",
    "gpu_llm_bf16_kvcache",
    "gpu_adversarial_rng_curand",
]

# Exact hardware LUTs copied 1:1 from signed-off RTL goldens
R2_LUT = np.array([0, 0, 1, 2, 4, 6, 9, 12], dtype=np.int32)
EN_GM_LUT = np.array([
    31, 31, 30, 29, 29, 28, 27, 27, 26, 26, 25, 25, 24, 24, 23, 23,
    23, 22, 21, 21, 20, 20, 19, 19, 18, 18, 18, 17, 17, 17, 17, 16,
], dtype=np.int32)
SM_EW_LUT = np.array([
    63, 53, 45, 37, 32, 26, 22, 19, 16, 13, 11, 9, 8, 7, 6, 5,
    4, 3, 3, 2, 2, 2, 1, 1, 1, 1, 1, 1,
], dtype=np.int32)
SM_INVM_LUT = np.array([
    96, 90, 85, 81, 77, 73, 70, 67, 64, 61, 59, 57, 55, 53, 51, 50,
], dtype=np.int32)


def hw_u0_gpu_w1(x_i4: np.ndarray, W1: np.ndarray) -> np.ndarray:
    """Bit-exact model of u0_gpu_w1_0_routed.v (96x48, in_bits=4 signed [-8,7], shift=3, relu2 -> [0..12])."""
    # x_i4: [..., 48] int32 in [-8, 7], W1: [96, 48] int32 in {-1, 0, 1}
    acc = x_i4 @ W1.T
    sh = acc >> 3  # arithmetic right shift matches Verilog >>> 3
    relu = np.clip(sh, 0, 7)
    return R2_LUT[relu]  # [..., 96] in {0,1,2,4,6,9,12}


def hw_blk_exactnorm(x_u4: np.ndarray) -> np.ndarray:
    """Bit-exact vectorized model of blk_exactnorm_96_p6_u60 (treats 4-bit x_in as signed 4-bit [-8,+7])."""
    xi = ((x_u4.astype(np.int32) + 8) & 15) - 8
    ssq = np.sum(xi * xi, axis=-1)  # [0..6144], 13-bit
    e = np.zeros_like(ssq, dtype=np.int32)
    m = np.zeros_like(ssq, dtype=np.int32)
    for bit, ev in ((4, 0), (5, 1), (6, 2), (7, 3), (8, 4), (9, 5), (10, 6), (11, 7), (12, 8)):
        mask = (ssq & (1 << bit)) != 0
        e = np.where(mask, ev, e)
        m = np.where(mask, (ssq >> ev) & 15, m)
    gm = EN_GM_LUT[((e & 1) << 4) | m]
    gsh = 3 + (e >> 1)
    pr = xi * gm[..., None]
    sh = pr >> gsh[..., None]
    return np.clip(sh, -8, 7)  # [..., 96] signed int4 [-8, 7]


def hw_u0_gpu_head(x_u3: np.ndarray, Whead: np.ndarray) -> np.ndarray:
    """Bit-exact model of u0_gpu_head_0 + u0_gpu_head_1 (104x96, in_bits=3 unsigned [0..7], shift=2, clamp [-32,31])."""
    acc = x_u3.astype(np.int32) @ Whead.T
    sh = acc >> 2
    return np.clip(sh, -32, 31)


def hw_blk_nibble_softmax(logits_i6: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Bit-exact model of blk_nibble_softmax_p10_u60 (16 x signed 6b [-32,31] -> 16 x 6b freq sum=64, 16 x 6b cdf)."""
    lg = np.clip(logits_i6.astype(np.int32), -32, 31)
    # Match exact tree tie-breaking (strict > picks right)
    m1_v = np.empty(8, dtype=np.int32); m1_i = np.empty(8, dtype=np.int32)
    for k in range(8):
        if lg[2*k + 1] > lg[2*k]: m1_v[k], m1_i[k] = lg[2*k + 1], 2*k + 1
        else:                     m1_v[k], m1_i[k] = lg[2*k], 2*k
    m2_v = np.empty(4, dtype=np.int32); m2_i = np.empty(4, dtype=np.int32)
    for k in range(4):
        if m1_v[2*k + 1] > m1_v[2*k]: m2_v[k], m2_i[k] = m1_v[2*k + 1], m1_i[2*k + 1]
        else:                         m2_v[k], m2_i[k] = m1_v[2*k], m1_i[2*k]
    m3_v = np.empty(2, dtype=np.int32); m3_i = np.empty(2, dtype=np.int32)
    for k in range(2):
        if m2_v[2*k + 1] > m2_v[2*k]: m3_v[k], m3_i[k] = m2_v[2*k + 1], m2_i[2*k + 1]
        else:                         m3_v[k], m3_i[k] = m2_v[2*k], m2_i[2*k]
    if m3_v[1] > m3_v[0]: mx, amx = int(m3_v[1]), int(m3_i[1])
    else:                 mx, amx = int(m3_v[0]), int(m3_i[0])

    ew = np.zeros(16, dtype=np.int32)
    for k in range(16):
        d = mx - int(lg[k])
        ew[k] = 0 if d >= 28 else int(SM_EW_LUT[d])
    sum_exp = int(np.sum(ew))
    if sum_exp & (1 << 9):   sh, mant = 5, (sum_exp >> 5) & 15
    elif sum_exp & (1 << 8): sh, mant = 4, (sum_exp >> 4) & 15
    elif sum_exp & (1 << 7): sh, mant = 3, (sum_exp >> 3) & 15
    elif sum_exp & (1 << 6): sh, mant = 2, (sum_exp >> 2) & 15
    else:                    sh, mant = 1, (sum_exp >> 1) & 15
    invm = int(SM_INVM_LUT[mant])
    rf = np.zeros(16, dtype=np.int32)
    for k in range(16):
        pr = int(ew[k]) * invm
        rf[k] = (pr >> (5 + sh)) & 63
    sum_rf = int(np.sum(rf))
    delta = (48 - (sum_rf & 63)) & 63
    freq = rf + 1
    freq[amx] = (freq[amx] + delta) & 63
    assert int(np.sum(freq)) == 64 and int(np.min(freq)) >= 1, f"Bad freq {freq} sum={np.sum(freq)}"
    cdf = np.zeros(16, dtype=np.int32)
    acc = 0
    for k in range(16):
        cdf[k] = acc
        acc += int(freq[k])
    return freq, cdf


def hw_tans_encode_step(state: int, sym: int, freq: np.ndarray, cdf: np.ndarray) -> tuple[int, bool, int]:
    """Bit-exact model of blk_tans4b_p7_u60 encode (mode_dec=0)."""
    f = int(freq[sym])
    c = int(cdf[sym])
    eren = state >= (f << 6)
    sren = (state >> 6) if eren else state
    out_bits = state & 63
    q = sren // f
    r = sren % f
    s_nxt = (q << 6) + r + c
    assert 64 <= s_nxt <= 4095, f"state OOB: {s_nxt}"
    return s_nxt, eren, out_bits


def hw_tans_decode_step(state: int, in_bits: int, freq: np.ndarray, cdf: np.ndarray) -> tuple[int, int, bool]:
    """Bit-exact model of blk_tans4b_p7_u60 decode (mode_dec=1)."""
    slot = state & 63
    sym = 0
    for k in range(15, -1, -1):
        if slot >= int(cdf[k]):
            sym = k
            break
    f = int(freq[sym])
    c = int(cdf[sym])
    sdec = (state >> 6) * f + (slot - c)
    need = sdec < 64
    s_nxt = ((sdec & 63) << 6) | (in_bits & 63) if need else sdec
    assert 64 <= s_nxt <= 4095, f"dec state OOB: {s_nxt}"
    return s_nxt, sym, need


def mix32(h: int, x: int) -> int:
    return (h ^ ((x + 0x9E3779B9 + ((h << 6) & 0xFFFFFFFF) + (h >> 2)) & 0xFFFFFFFF)) & 0xFFFFFFFF


def hw_copy_sram_k2_step(raw_prefix: list[int], t: int, sram_mem: np.ndarray) -> tuple[list[int], list[int], list[int], list[int]]:
    """Bit-exact model of 2-way LRU TinyCopy stored inside sram_copy_24kb_8t (ngrams=(2,4), key_bits=7, ways=2).
    sram_mem: shape [2, 128] uint64:
      way0 = bits [24:0]  = {valid(1b), tag(8b), b0(8b), b1(8b)}
      way1 = bits [56:32] = {valid(1b), tag(8b), b0(8b), b1(8b)}
    """
    pos = 2 * t
    ngrams = (2, 4)
    cp0_b, cp0_h, cp1_b, cp1_h = [], [], [], []
    for hi, ng in enumerate(ngrams):
        seed = (0x243F6A88 ^ ((hi * 0x85EBCA6B) & 0xFFFFFFFF)) & 0xFFFFFFFF
        # Insert up to 2 newly-completed causal pairs p = pos-3, pos-2
        for p in (pos - 3, pos - 2):
            if p >= ng and p + 1 < pos:
                h1 = seed
                h2 = seed ^ 0x9E3779B9
                for k in range(ng):
                    v = raw_prefix[p - 1 - k] & 0xFF
                    h1 = mix32(h1, v)
                    h2 = mix32(h2, v ^ (k * 37 + 13))
                addr = h1 & 0x7F
                tag = (h2 >> 8) & 0xFF
                c0 = raw_prefix[p] & 0xFF
                c1 = raw_prefix[p + 1] & 0xFF
                word = int(sram_mem[hi, addr])
                w0 = word & 0x1FFFFFF
                v0 = (w0 >> 24) & 1; t0 = (w0 >> 16) & 0xFF; b0_0 = (w0 >> 8) & 0xFF; b1_0 = w0 & 0xFF
                new_w0 = (1 << 24) | (tag << 16) | (c0 << 8) | c1
                if v0 and t0 == tag and b0_0 == c0 and b1_0 == c1:
                    # Already MRU
                    pass
                else:
                    # Shift way0 -> way1, write new_w0 to way0
                    sram_mem[hi, addr] = np.uint64((w0 << 32) | new_w0)
        # Query n-gram ending at pos - 1
        if pos >= ng:
            h1 = seed
            h2 = seed ^ 0x9E3779B9
            for k in range(ng):
                v = raw_prefix[pos - 1 - k] & 0xFF
                h1 = mix32(h1, v)
                h2 = mix32(h2, v ^ (k * 37 + 13))
            addr = h1 & 0x7F
            tag = (h2 >> 8) & 0xFF
            word = int(sram_mem[hi, addr])
            for w in range(2):
                entry = (word >> (32 * w)) & 0x1FFFFFF
                ev = (entry >> 24) & 1; et = (entry >> 16) & 0xFF
                eb0 = (entry >> 8) & 0xFF; eb1 = entry & 0xFF
                if ev and et == tag:
                    cp0_b.append(eb0); cp0_h.append(1)
                    cp1_b.append(eb1); cp1_h.append(1)
                else:
                    cp0_b.append(0); cp0_h.append(0)
                    cp1_b.append(0); cp1_h.append(0)
        else:
            cp0_b.extend([0, 0]); cp0_h.extend([0, 0])
            cp1_b.extend([0, 0]); cp1_h.extend([0, 0])
    return cp0_b, cp0_h, cp1_b, cp1_h


def gather_local_preds(raw_prefix: list[int], t: int):
    pos = 2 * t
    def getb(off):
        idx = pos - off
        return (raw_prefix[idx], 1) if idx >= 0 else (0, 0)

    lc0_b, lc0_v = [], []
    for d in LOCAL_OFFS_0:
        b, v = getb(d)
        lc0_b.append(b); lc0_v.append(v)
    lc0_b.extend([0, 255]); lc0_v.extend([1, 1])
    for st in (1, 2, 4, 8):
        b1, v1 = getb(st); b2, v2 = getb(2 * st)
        lc0_b.append((2 * b1 - b2) & 0xFF); lc0_v.append(1 if (v1 and v2) else 0)

    lc1_b, lc1_v = [], []
    for d in LOCAL_OFFS_1:
        b, v = getb(d - 1)
        lc1_b.append(b); lc1_v.append(v)
    lc1_b.extend([0, 255]); lc1_v.extend([1, 1])
    for st in (2, 4, 8, 16):
        b1, v1 = getb(st - 1); b2, v2 = getb(2 * st - 1)
        lc1_b.append((2 * b1 - b2) & 0xFF); lc1_v.append(1 if (v1 and v2) else 0)

    return lc0_b, lc0_v, lc1_b, lc1_v


class FrozenSiliconU0Calibrator(nn.Module):
    """Calibrates ONLY the 4.75 KB rom_lean_4p75kb tables (nb_emb + hi_to_lo_lut0/1) on CPU
    while keeping w1 (96x48) and head (104x96) 100% FROZEN to the real baked silicon U0_K2_1L_gpu_sp65.npz!"""

    def __init__(self, W1_np: np.ndarray, Whead_np: np.ndarray):
        super().__init__()
        self.register_buffer("W1", torch.from_numpy(W1_np.astype(np.float32)))        # [96, 48]
        self.register_buffer("Whead", torch.from_numpy(Whead_np.astype(np.float32)))  # [104, 96]
        self.nb_emb = nn.Embedding(257, 6)
        nn.init.uniform_(self.nb_emb.weight, -3.0, 3.0)
        self.hi_to_lo_lut0 = nn.Embedding(256, 16)
        self.hi_to_lo_lut1 = nn.Embedding(256, 16)
        nn.init.zeros_(self.hi_to_lo_lut0.weight)
        nn.init.zeros_(self.hi_to_lo_lut1.weight)

    @staticmethod
    def _ste_round_clamp(x: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
        xq = torch.clamp(torch.round(x), lo, hi)
        return x + (xq - x).detach()

    @staticmethod
    def _gather_causal(raw: torch.Tensor, offset: int, fill: int = 256) -> torch.Tensor:
        B, L = raw.shape
        T = L // 2
        idx = torch.arange(0, L, 2) - offset
        valid = idx >= 0
        g = raw[:, idx.clamp(min=0)]
        return torch.where(valid.unsqueeze(0), g, torch.full((B, T), fill, dtype=raw.dtype))

    def _hw_head_combine(self, h_raw, y_byte, prev_hi, lc_b, lc_v, cp_b, cp_h, lut, hw_integer=False):
        y_hi = (y_byte >> 4).clamp(0, 15)
        # h_raw is in int6 logit scale (~[-32, 31]); in hardware 1 logit unit ~ 1/4 nat (since SM_EW_LUT[4] = 32 ~= 63/2 => 2^(-diff/4), i.e., step = ln(2)/4 = 0.1733 nat!)
        # So in PyTorch float CE (natural log), hardware int6 logit L corresponds to float logit L * (ln(2)/4) = L * 0.1732868!
        scale = math.log(2.0) / 4.0
        lut_q = self._ste_round_clamp(lut((prev_hi << 4) | y_hi), -4.0, 3.0) * 2.0  # signed 3-bit [-4,+3] * 2 = [-8,+6] in int6 units!

        l_hi = h_raw[..., :16]
        l_lo = h_raw[..., 16:32] + lut_q
        # Hardware gate: non-negative ReLU of int6 gate (`g_raw > 0 ? g_raw : 0`, exact 0-MAC hardware!)
        g_loc = F.relu(h_raw[..., 32:48])
        g_cp  = F.relu(h_raw[..., 48:52])

        lc_hi, lc_lo = (lc_b >> 4).clamp(0, 15), (lc_b & 0xF).clamp(0, 15)
        l_hi = l_hi.scatter_add(-1, lc_hi, g_loc * lc_v)
        l_lo = l_lo.scatter_add(-1, lc_lo, g_loc * lc_v * (lc_hi == y_hi.unsqueeze(-1)).float())

        cp_hi, cp_lo = (cp_b >> 4).clamp(0, 15), (cp_b & 0xF).clamp(0, 15)
        l_hi = l_hi.scatter_add(-1, cp_hi, g_cp * cp_h)
        l_lo = l_lo.scatter_add(-1, cp_lo, g_cp * cp_h * (cp_hi == y_hi.unsqueeze(-1)).float())

        l_hi = torch.clamp(l_hi, -32.0, 31.0)
        l_lo = torch.clamp(l_lo, -32.0, 31.0)
        return l_hi * scale, l_lo * scale

    def forward(self, raw: torch.Tensor, cp_precomp=None):
        B, L = raw.shape
        x_in = torch.cat([self.nb_emb(self._gather_causal(raw, d, 256)) for d in TAPS_8], dim=-1)
        x_q = self._ste_round_clamp(x_in, -7.0, 7.0)  # 4-bit signed [-7,+7] from rom_lean_4p75kb

        # Smooth surrogate for STE gradients + EXACT real-silicon forward pass (u0_gpu_w1_0 -> >>1 -> blk_exactnorm -> u0_gpu_head_{0,1})!
        acc1 = F.linear(x_q, self.W1) / 8.0
        r1 = torch.clamp(F.relu(acc1), 0.0, 7.0)
        h1_smooth = (r1 * r1) / 8.0
        rms = torch.sqrt(h1_smooth.pow(2).sum(dim=-1, keepdim=True) + 16.0)
        u_smooth = torch.clamp(h1_smooth / rms * 16.0, 0.0, 7.0)
        head_smooth = torch.clamp(F.linear(u_smooth, self.Whead) / 4.0, -32.0, 31.0)

        # Bit-exact hardware silicon forward pass (zero gradients needed; STE attaches to head_smooth!)
        with torch.no_grad():
            x_np = x_q.detach().numpy().astype(np.int32)
            w1_np = self.W1.numpy().astype(np.int32)
            wh_np = self.Whead.numpy().astype(np.int32)
            w1_y = hw_u0_gpu_w1(x_np, w1_np)
            en_y = hw_blk_exactnorm(w1_y >> 1)  # 0-gate wire shift >>1 avoids signed 4b wrap on relu2={9,12}!
            en_u3 = np.where(en_y < 0, 0, en_y & 7)
            head_hw = torch.from_numpy(hw_u0_gpu_head(en_u3, wh_np).astype(np.float32))

        head_out = head_smooth + (head_hw - head_smooth).detach()

        x1 = self._gather_causal(raw, 1, 256)
        x1c = x1.clamp(0, 255)
        prev_hi = torch.where(x1 < 256, (x1c >> 4).clamp(0, 15), torch.zeros_like(x1c))

        lc0_b = [self._gather_causal(raw, d, 0).clamp(0, 255) for d in LOCAL_OFFS_0]
        lc0_v = [(self._gather_causal(raw, d, 256) < 256).float() for d in LOCAL_OFFS_0]
        lc0_b.extend([torch.zeros_like(x1c), torch.full_like(x1c, 255)])
        lc0_v.extend([torch.ones_like(x1c, dtype=torch.float32), torch.ones_like(x1c, dtype=torch.float32)])
        for st in (1, 2, 4, 8):
            xs = self._gather_causal(raw, st, 256); x2s = self._gather_causal(raw, 2 * st, 256)
            lc0_b.append((2 * xs.clamp(0, 255) - x2s.clamp(0, 255)) & 255)
            lc0_v.append(((xs < 256) & (x2s < 256)).float())
        lc0_b, lc0_v = torch.stack(lc0_b, dim=-1), torch.stack(lc0_v, dim=-1)

        lc1_b = [self._gather_causal(raw, d - 1, 0).clamp(0, 255) for d in LOCAL_OFFS_1]
        lc1_v = [(self._gather_causal(raw, d - 1, 256) < 256).float() for d in LOCAL_OFFS_1]
        lc1_b.extend([torch.zeros_like(x1c), torch.full_like(x1c, 255)])
        lc1_v.extend([torch.ones_like(x1c, dtype=torch.float32), torch.ones_like(x1c, dtype=torch.float32)])
        for st in (2, 4, 8, 16):
            xs = self._gather_causal(raw, st - 1, 256); x2s = self._gather_causal(raw, 2 * st - 1, 256)
            lc1_b.append((2 * xs.clamp(0, 255) - x2s.clamp(0, 255)) & 255)
            lc1_v.append(((xs < 256) & (x2s < 256)).float())
        lc1_b, lc1_v = torch.stack(lc1_b, dim=-1), torch.stack(lc1_v, dim=-1)

        if cp_precomp is None:
            cp0_b, cp0_h, cp1_b, cp1_h = compute_copy_lru_k2(raw, ngrams=(2, 4), copy_key_bits=7, copy_ways=2)
        else:
            cp0_b, cp0_h, cp1_b, cp1_h = cp_precomp

        y0 = raw[:, 0::2]; y1 = raw[:, 1::2]
        l0_hi, l0_lo = self._hw_head_combine(head_out[..., :52], y0, prev_hi, lc0_b, lc0_v, cp0_b, cp0_h, self.hi_to_lo_lut0)
        l1_hi, l1_lo = self._hw_head_combine(head_out[..., 52:], y1, prev_hi, lc1_b, lc1_v, cp1_b, cp1_h, self.hi_to_lo_lut1)
        return (l0_hi, l0_lo, l1_hi, l1_lo)


def run_hw_bitmodel_encode_decode(
    raw_512: np.ndarray,
    W1: np.ndarray,
    Whead: np.ndarray,
    nb_emb_i4: np.ndarray,
    lut0_i3: np.ndarray,
    lut1_i3: np.ndarray,
) -> dict:
    """100% bit-exact hardware model of U0 encode -> decode round-trip matching our post-route silicon testbench!"""
    assert len(raw_512) == 512

    def eval_neural_step(prefix: list[int], t: int, sram_mem: np.ndarray):
        pos = 2 * t
        # 1. Gather 8 causal taps -> rom_lean_4p75kb nb_emb -> 48 x 4b signed
        x_in = np.empty(48, dtype=np.int32)
        for ti, d in enumerate(TAPS_8):
            b = prefix[pos - d] if pos - d >= 0 else 256
            x_in[ti * 6 : (ti + 1) * 6] = nb_emb_i4[b]
        # 2. Real u0_gpu_w1_0 -> >>1 (0-gate wire shift) -> blk_exactnorm_96_p6_u60 -> u0_gpu_head_0/1
        w1_y = hw_u0_gpu_w1(x_in, W1)
        en_y = hw_blk_exactnorm(w1_y >> 1)
        # Positive 3-bit unsigned [0..7] into u0_gpu_head_{0,1}
        en_u3 = np.where(en_y < 0, 0, en_y & 7)
        h_all = hw_u0_gpu_head(en_u3, Whead)
        h0, h1 = h_all[:52], h_all[52:]
        # 3. Local predictors + TinyCopy SRAM
        lc0_b, lc0_v, lc1_b, lc1_v = gather_local_preds(prefix, t)
        cp0_b, cp0_h, cp1_b, cp1_h = hw_copy_sram_k2_step(prefix, t, sram_mem)
        prev_hi = (prefix[pos - 1] >> 4) if pos >= 1 else 0
        return h0, h1, prev_hi, lc0_b, lc0_v, lc1_b, lc1_v, cp0_b, cp0_h, cp1_b, cp1_h

    def combine_hi(h, lc_b, lc_v, cp_b, cp_h):
        lg = h[:16].copy()
        for j in range(16):
            g = int(h[32 + j])
            if g > 0 and lc_v[j]:
                lg[lc_b[j] >> 4] += g
        for j in range(4):
            g = int(h[48 + j])
            if g > 0 and cp_h[j]:
                lg[cp_b[j] >> 4] += g
        return np.clip(lg, -32, 31)

    def combine_lo(h, prev_hi, y_hi, lc_b, lc_v, cp_b, cp_h, lut_i3):
        lg = h[16:32].copy() + (lut_i3[(prev_hi << 4) | y_hi] * 2)
        for j in range(16):
            g = int(h[32 + j])
            if g > 0 and lc_v[j] and ((lc_b[j] >> 4) == y_hi):
                lg[lc_b[j] & 0xF] += g
        for j in range(4):
            g = int(h[48 + j])
            if g > 0 and cp_h[j] and ((cp_b[j] >> 4) == y_hi):
                lg[cp_b[j] & 0xF] += g
        return np.clip(lg, -32, 31)

    # ===== ENCODE PASS 1: Causal forward neural + softmax (256 steps) =====
    sram_enc = np.zeros((2, 128), dtype=np.uint64)
    enc_prefix = [int(b) for b in raw_512]
    step_probs = []  # list of (f0, c0, f1, c1, f2, c2, f3, c3, y0h, y0l, y1h, y1l)
    q64_ce_bits = 0.0
    for t in range(256):
        h0, h1, prev_hi, lc0_b, lc0_v, lc1_b, lc1_v, cp0_b, cp0_h, cp1_b, cp1_h = eval_neural_step(enc_prefix, t, sram_enc)
        y0 = int(raw_512[2 * t]); y1 = int(raw_512[2 * t + 1])
        y0h, y0l = y0 >> 4, y0 & 0xF
        y1h, y1l = y1 >> 4, y1 & 0xF

        f0, c0 = hw_blk_nibble_softmax(combine_hi(h0, lc0_b, lc0_v, cp0_b, cp0_h))
        f1, c1 = hw_blk_nibble_softmax(combine_lo(h0, prev_hi, y0h, lc0_b, lc0_v, cp0_b, cp0_h, lut0_i3))
        f2, c2 = hw_blk_nibble_softmax(combine_hi(h1, lc1_b, lc1_v, cp1_b, cp1_h))
        f3, c3 = hw_blk_nibble_softmax(combine_lo(h1, prev_hi, y1h, lc1_b, lc1_v, cp1_b, cp1_h, lut1_i3))

        q64_ce_bits += -(
            math.log2(f0[y0h] / 64.0) + math.log2(f1[y0l] / 64.0) +
            math.log2(f2[y1h] / 64.0) + math.log2(f3[y1l] / 64.0)
        )
        step_probs.append((f0, c0, f1, c1, f2, c2, f3, c3, y0h, y0l, y1h, y1l))

    # ===== ENCODE PASS 2: Reverse 4-stream rANS encode (blk_tans4b_p7_u60) =====
    states = [64, 64, 64, 64]
    stacks = [[], [], [], []]
    for t in range(255, -1, -1):
        f0, c0, f1, c1, f2, c2, f3, c3, y0h, y0l, y1h, y1l = step_probs[t]
        for s_idx, (sym, fr, cd) in enumerate(((y0h, f0, c0), (y0l, f1, c1), (y1h, f2, c2), (y1l, f3, c3))):
            st, ov, ob = hw_tans_encode_step(states[s_idx], sym, fr, cd)
            states[s_idx] = st
            if ov:
                stacks[s_idx].append(ob)

    final_states = list(states)
    word_counts = [len(s) for s in stacks]
    payload_6b_words = sum(word_counts)
    payload_bits = payload_6b_words * 6
    total_bits_no_hdr = payload_bits + 4 * 12  # 4 x 12-bit final states
    total_bits_with_16b_hdr = total_bits_no_hdr + 16
    coded_bytes_raw = math.ceil(total_bits_no_hdr / 8)
    coded_bytes_framed = math.ceil(total_bits_with_16b_hdr / 8)

    # ===== DECODE: 100% AUTOREGRESSIVE (zero access to raw_512!) =====
    sram_dec = np.zeros((2, 128), dtype=np.uint64)
    dec_states = list(final_states)
    dec_stacks = [list(s) for s in stacks]
    dec_bytes = []
    for t in range(256):
        h0, h1, prev_hi, lc0_b, lc0_v, lc1_b, lc1_v, cp0_b, cp0_h, cp1_b, cp1_h = eval_neural_step(dec_bytes, t, sram_dec)
        # Decode hi nibbles first
        f0, c0 = hw_blk_nibble_softmax(combine_hi(h0, lc0_b, lc0_v, cp0_b, cp0_h))
        f2, c2 = hw_blk_nibble_softmax(combine_hi(h1, lc1_b, lc1_v, cp1_b, cp1_h))
        ib0 = dec_stacks[0][-1] if dec_stacks[0] else 0
        ib2 = dec_stacks[2][-1] if dec_stacks[2] else 0
        dec_states[0], dy0h, ni0 = hw_tans_decode_step(dec_states[0], ib0, f0, c0)
        dec_states[2], dy1h, ni2 = hw_tans_decode_step(dec_states[2], ib2, f2, c2)
        if ni0: dec_stacks[0].pop()
        if ni2: dec_stacks[2].pop()

        # Decode lo nibbles using ONLY just-decoded dy0h, dy1h
        f1, c1 = hw_blk_nibble_softmax(combine_lo(h0, prev_hi, dy0h, lc0_b, lc0_v, cp0_b, cp0_h, lut0_i3))
        f3, c3 = hw_blk_nibble_softmax(combine_lo(h1, prev_hi, dy1h, lc1_b, lc1_v, cp1_b, cp1_h, lut1_i3))
        ib1 = dec_stacks[1][-1] if dec_stacks[1] else 0
        ib3 = dec_stacks[3][-1] if dec_stacks[3] else 0
        dec_states[1], dy0l, ni1 = hw_tans_decode_step(dec_states[1], ib1, f1, c1)
        dec_states[3], dy1l, ni3 = hw_tans_decode_step(dec_states[3], ib3, f3, c3)
        if ni1: dec_stacks[1].pop()
        if ni3: dec_stacks[3].pop()

        dec_bytes.append((dy0h << 4) | dy0l)
        dec_bytes.append((dy1h << 4) | dy1l)

    dec_arr = np.array(dec_bytes, dtype=np.uint8)
    bit_mism = int(np.unpackbits(dec_arr ^ raw_512).sum())
    assert bit_mism == 0, f"Bit-model roundtrip mismatch: {bit_mism}"
    assert dec_states == [64, 64, 64, 64], f"Decode did not return to initial states: {dec_states}"
    assert all(len(s) == 0 for s in dec_stacks), f"Stacks not empty: {[len(s) for s in dec_stacks]}"

    return {
        "bit_mismatches": bit_mism,
        "q64_ce_bpb": round(q64_ce_bits / 512.0, 4),
        "payload_6b_words": payload_6b_words,
        "stream_word_counts": word_counts,
        "final_states": final_states,
        "payload_bits": payload_bits,
        "total_bits_payload_plus_4x12state": total_bits_no_hdr,
        "total_bits_with_16b_hdr": total_bits_with_16b_hdr,
        "hw_coded_bytes_raw": coded_bytes_raw,
        "hw_coded_bytes_framed": coded_bytes_framed,
        "hw_coded_bytes_capped_512": min(coded_bytes_raw, 512),
        "hw_bpb_raw": round(total_bits_no_hdr / 512.0, 4),
        "hw_bpb_framed": round(total_bits_with_16b_hdr / 512.0, 4),
        "hw_bpb_with_raw_bypass_cap": round((min(coded_bytes_raw, 512) * 8.0 + 16.0) / 512.0, 4),
    }


def main():
    t0 = time.time()
    torch.manual_seed(42)
    np.random.seed(42)
    torch.set_num_threads(4)

    z = np.load(NPZ_PATH)
    W1_np = z["w1"].astype(np.int32)      # (96, 48)
    Whead_np = z["head"].astype(np.int32) # (104, 96)
    print(f"Loaded REAL baked silicon weights from {NPZ_PATH.name}: w1={W1_np.shape} (nz={np.count_nonzero(W1_np)}), head={Whead_np.shape} (nz={np.count_nonzero(Whead_np)})")

    # 1. Load strictly TRAIN split pages for calibrating ONLY the 4.75 KB rom_lean_4p75kb tables
    train_wls = [w for w in TEST_WORKLOADS if w != "gpu_adversarial_rng_curand"]
    train_slices = []
    for w in train_wls:
        tr = np.fromfile(GPU_PAGES_DIR / f"{w}_train_4kb.bin", dtype=np.uint8)
        n_pages = min(64, len(tr) // 4096)
        # Take 64 x 512B slices from train split
        arr = tr[: n_pages * 4096].reshape(n_pages, 8, 512)[:, 0, :]
        train_slices.append(arr)
    train_arr = np.concatenate(train_slices, axis=0)  # [320, 512]
    train_t = torch.from_numpy(train_arr.astype(np.int64))
    print(f"Precomputing causal TinyCopy (2,4)-gram 2-way LRU on {len(train_t)} strictly-train 512B slices...")
    train_cp = compute_copy_lru_k2(train_t, ngrams=(2, 4), copy_key_bits=7, copy_ways=2)

    cal = FrozenSiliconU0Calibrator(W1_np, Whead_np)
    opt = torch.optim.Adam(cal.parameters(), lr=0.12)
    n_steps = 180
    bs = 32
    print(f"Calibrating ONLY rom_lean_4p75kb (nb_emb + hi_to_lo_lut0/1) on CPU ({n_steps} steps, w1 & head 100% FROZEN)...")
    for step in range(n_steps):
        idx = torch.randint(0, len(train_t), (bs,))
        xb = train_t[idx]
        cpb = tuple(t[idx] for t in train_cp)
        l0h, l0l, l1h, l1l = cal(xb, cp_precomp=cpb)
        y0 = xb[:, 0::2]; y1 = xb[:, 1::2]
        loss = (
            F.cross_entropy(l0h.reshape(-1, 16), (y0 >> 4).reshape(-1))
            + F.cross_entropy(l0l.reshape(-1, 16), (y0 & 0xF).reshape(-1))
            + F.cross_entropy(l1h.reshape(-1, 16), (y1 >> 4).reshape(-1))
            + F.cross_entropy(l1l.reshape(-1, 16), (y1 & 0xF).reshape(-1))
        ) / (2.0 * math.log(2.0))  # bpb
        opt.zero_grad()
        loss.backward()
        opt.step()
        if (step + 1) % 60 == 0 or step == 0:
            print(f"  step {step+1:3d}/{n_steps}: train_bpb={loss.item():.4f} ({time.time()-t0:.1f}s)", flush=True)

    cal.eval()
    with torch.no_grad():
        nb_emb_i4 = torch.clamp(torch.round(cal.nb_emb.weight), -7, 7).to(torch.int32).numpy()
        lut0_i3 = torch.clamp(torch.round(cal.hi_to_lo_lut0.weight), -4, 3).to(torch.int32).numpy()
        lut1_i3 = torch.clamp(torch.round(cal.hi_to_lo_lut1.weight), -4, 3).to(torch.int32).numpy()

    # 2. Write exact rom_lean_4p75kb hex file (1024 x 48-bit words!)
    #    addr 0..256:    nb_emb[b]  (6 x 4b two's comp in bits [23:0], upper 24b = 0)
    #    addr 512..767:  lut0[idx]  (16 x 3b two's comp in bits [47:0])
    #    addr 768..1023: lut1[idx]  (16 x 3b two's comp in bits [47:0])
    rom_words = [0] * 1024
    for b in range(257):
        w = 0
        for d in range(6):
            w |= (int(nb_emb_i4[b, d]) & 0xF) << (4 * d)
        rom_words[b] = w
    for idx in range(256):
        w0 = 0; w1 = 0
        for k in range(16):
            w0 |= (int(lut0_i3[idx, k]) & 0x7) << (3 * k)
            w1 |= (int(lut1_i3[idx, k]) & 0x7) << (3 * k)
        rom_words[512 + idx] = w0
        rom_words[768 + idx] = w1

    rom_hex_path = OUT_DIR / "rom_lean_u0_d2.hex"
    rom_hex_path.write_text("\n".join(f"{w:012x}" for w in rom_words) + "\n")
    print(f"Wrote calibrated 4.75KB ROM image -> {rom_hex_path} (769/1024 entries used, 100% fits rom_lean_4p75kb!)")

    # 3. Evaluate 6 real held-out 512 B test pages (strictly from *_test_4kb.bin!)
    stage1 = json.loads(STAGE1_JSON.read_text())["models"]["U0_K2_1L"]["intra_eval_512b"]["per_workload_bpb"]
    pages_hex_lines = []
    results = []

    print("\n=== HELD-OUT 512B REAL GPU CORPUS EVALUATION (PyTorch CPU SW vs Bit-Exact HW Silicon Model) ===")
    for p_idx, wname in enumerate(TEST_WORKLOADS):
        te = np.fromfile(GPU_PAGES_DIR / f"{wname}_test_4kb.bin", dtype=np.uint8)
        raw_512 = te[:512].copy()
        sha = hashlib.sha256(raw_512.tobytes()).hexdigest()
        for b in raw_512:
            pages_hex_lines.append(f"{int(b):02x}")

        # PyTorch CPU Software evaluation (exact same frozen silicon w1/head + quantized ROM, float softmax + float Binary AC!)
        yt = torch.from_numpy(raw_512.astype(np.int64)).unsqueeze(0)
        with torch.no_grad():
            l0h, l0l, l1h, l1l = cal(yt)
            p0h = torch.softmax(l0h, dim=-1)[0].numpy()
            p0l = torch.softmax(l0l, dim=-1)[0].numpy()
            p1h = torch.softmax(l1h, dim=-1)[0].numpy()
            p1l = torch.softmax(l1l, dim=-1)[0].numpy()
        ph = np.empty((512, 16), np.float32); pl = np.empty((512, 16), np.float32)
        ph[0::2], ph[1::2] = p0h, p1h
        pl[0::2], pl[1::2] = p0l, p1l
        yh = raw_512 >> 4; yl = raw_512 & 0xF
        sw_ce_bpb = float(-np.mean(
            np.log2(np.clip(ph[np.arange(512), yh], 1e-9, 1.0))
            + np.log2(np.clip(pl[np.arange(512), yl], 1e-9, 1.0))
        ))
        bp = nibble_probs_to_bit_probs(ph, pl, raw_512)
        sw_ac_bytes, _ = binary_ac_encode_block(raw_512, bp)
        sw_ac_bpb_raw = (sw_ac_bytes * 8.0) / 512.0
        sw_ac_bpb_framed = (min(sw_ac_bytes, 512) * 8.0 + 16.0) / 512.0

        # Exact hardware bit-model (matches post-route silicon netlists 1:1!)
        hw = run_hw_bitmodel_encode_decode(raw_512, W1_np, Whead_np, nb_emb_i4, lut0_i3, lut1_i3)

        delta_hw_vs_sw_ac_raw = round(hw["hw_bpb_raw"] - sw_ac_bpb_raw, 4)
        delta_hw_vs_sw_ac_capped = round(hw["hw_bpb_with_raw_bypass_cap"] - sw_ac_bpb_framed, 4)
        delta_q64_quant = round(hw["q64_ce_bpb"] - sw_ce_bpb, 4)
        delta_rans_framing = round(hw["hw_bpb_raw"] - hw["q64_ce_bpb"], 4)

        rec = {
            "page_index": p_idx,
            "workload": wname,
            "source_file": f"data/hbm_real_gpu_pages/{wname}_test_4kb.bin[0:512]",
            "orig_bytes": 512,
            "orig_sha256": sha,
            "sw_pytorch_matched_frozen_silicon": {
                "ce_bpb": round(sw_ce_bpb, 4),
                "ac_bytes_raw": int(sw_ac_bytes),
                "ac_bytes_capped_512": int(min(sw_ac_bytes, 512)),
                "ac_bpb_raw": round(sw_ac_bpb_raw, 4),
                "ac_bpb_with_16b_hdr_and_cap": round(sw_ac_bpb_framed, 4),
            },
            "sw_pytorch_published_gpu_stage1_wl_avg_512b_bpb": round(float(stage1[wname]), 4),
            "hw_bitmodel_exact": hw,
            "delta_analysis_bpb": {
                "hw_raw_minus_sw_ac_raw": delta_hw_vs_sw_ac_raw,
                "hw_capped_minus_sw_ac_capped": delta_hw_vs_sw_ac_capped,
                "component_int_datapath_and_64ths_softmax_vs_float_ce": delta_q64_quant,
                "component_12b_rans_plus_4x12b_state_vs_64ths_ce": delta_rans_framing,
            },
        }
        results.append(rec)
        print(
            f"  [{p_idx}] {wname:26s} | SW_CE={sw_ce_bpb:.3f} SW_AC={sw_ac_bytes:3d}B ({sw_ac_bpb_raw:.3f}) | "
            f"HW_q64CE={hw['q64_ce_bpb']:.3f} HW_tANS={hw['hw_coded_bytes_raw']:3d}B ({hw['hw_bpb_raw']:.3f}) | "
            f"dHW-SW={delta_hw_vs_sw_ac_raw:+.3f} (q64={delta_q64_quant:+.3f}, rANS+48b={delta_rans_framing:+.3f}) | "
            f"pub_S1={stage1[wname]:.3f} | roundtrip_mism={hw['bit_mismatches']}"
        )

    pages_hex_path = OUT_DIR / "pages_512b.hex"
    pages_hex_path.write_text("\n".join(pages_hex_lines) + "\n")

    non_adv = [r for r in results if r["workload"] != "gpu_adversarial_rng_curand"]
    summary = {
        "n_pages": len(results),
        "n_non_adversarial": len(non_adv),
        "non_adv_mean_sw_ac_bpb_raw": round(float(np.mean([r["sw_pytorch_matched_frozen_silicon"]["ac_bpb_raw"] for r in non_adv])), 4),
        "non_adv_mean_hw_bpb_raw": round(float(np.mean([r["hw_bitmodel_exact"]["hw_bpb_raw"] for r in non_adv])), 4),
        "non_adv_mean_delta_hw_minus_sw_raw": round(float(np.mean([r["delta_analysis_bpb"]["hw_raw_minus_sw_ac_raw"] for r in non_adv])), 4),
        "non_adv_mean_delta_q64_quant": round(float(np.mean([r["delta_analysis_bpb"]["component_int_datapath_and_64ths_softmax_vs_float_ce"] for r in non_adv])), 4),
        "non_adv_mean_delta_rans_48b_state": round(float(np.mean([r["delta_analysis_bpb"]["component_12b_rans_plus_4x12b_state_vs_64ths_ce"] for r in non_adv])), 4),
        "pages": results,
    }
    ref_path = OUT_DIR / "sw_and_bitmodel_ref.json"
    ref_path.write_text(json.dumps(summary, indent=2))
    print(f"\nSaved {pages_hex_path} & {ref_path} (total {time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
