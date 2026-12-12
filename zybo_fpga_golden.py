#!/usr/bin/env python3
"""Hardware-Faithful Fixed-Point Golden Simulator, FPGA Binary AC, & Zybo Z7-20 Architecture Auditor.

Implements and verifies the `2.1M_Zybo` (`XC7Z020-1CLG400C`) 100%-on-chip-BRAM HashFormerV2 design
(and supports arbitrary HashFormerV2 presets such as `6.7M` so quantization drift can be measured
on real trained checkpoints).

Key hardware modules modeled bit-accurately in integer/fixed-point arithmetic:
  1. 5-trit/byte Base-3 Packer & 256x10b LUT Unpacker (exact match to BitLinearA.quant_weight).
  2. Zero-multiplier W1.58 x A5 (INT5, [-15, +15]) BitLinearA with scalar Q1.15 / Q1.11 gamma rescale.
  3. Range-normalized 256-entry PWL rsqrt LUT RMSNorm.
  4. MultiScaleCausalConv (k=4, 8, 16) with quantized weights & causal shift buffers.
  5. SiLU, Sigmoid (UQ0.16), Softplus (UQ8.16) 256-entry PWL LUTs + 24-bit UQ8.16 MinGRU recurrence.
  6. Exact 1-Slot 1R1W Inline Binary-Key Hash SRAM (writes {valid=1, v_bits[t]} at k_addr[t-1]!).
  7. Fixed-point 256-way exp-LUT Softmax + 8-level integer bit-tree + zero-divider FPGA Binary AC.
"""
from __future__ import annotations

import argparse
import json
import math
import struct
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from delta_ternary_bench import parallel_mingru_scan
from ema_hashformer_test import RMSNorm
from frontend_ablation_ema import MultiScaleCausalConv
from train_v2_canonical import BitLinearA, Dense1SlotHashAttn, HashFormerV2, PRESETS


class RecThenParBlock(nn.Module):
    """Canonical 1L_RecThenPar_SubLN 2-stage hardware block (matches pane 0.0 / colab_full_recpar_showdown.py):
      Stage 1: RMSNorm -> MultiScaleCausalConv -> SiLU -> rec_k/v -> MinGRU -> SubLN -> rec_out -> x_mid
      Stage 2: RMSNorm -> [Dense1SlotHashAttn || SwiGLU -> SubLN -> w3] -> x_out
    """
    def __init__(self, d_model: int, n_heads: int, d_ff: int, key_bits: int = 9, val_bits: int = 16, act_bits: int = 5):
        super().__init__()
        self.parallel_sub = False
        self.rec_then_par = True
        self.subln = True
        self.n_rec = RMSNorm(d_model)
        self.dw_conv = MultiScaleCausalConv(d_model)
        self.rec_k = BitLinearA(d_model, d_model, bias=True, act_bits=act_bits)
        self.rec_v = BitLinearA(d_model, d_model, bias=False, act_bits=act_bits)
        horizons = torch.exp(torch.linspace(math.log(1.5), math.log(512.0), d_model))
        z = 1.0 / horizons
        with torch.no_grad():
            self.rec_k.bias.copy_(torch.log(z / (1.0 - z)))
        self.n_rec_mid = RMSNorm(d_model)
        self.rec_out = BitLinearA(d_model, d_model, bias=False, act_bits=act_bits)
        self.n_par = RMSNorm(d_model)
        self.hash_attn = Dense1SlotHashAttn(d_model, n_heads=n_heads, key_bits=key_bits, val_bits=val_bits, act_bits=act_bits)
        self.w12 = BitLinearA(d_model, 2 * d_ff, bias=False, act_bits=act_bits)
        self.n_ff_mid = RMSNorm(d_ff)
        self.w3 = BitLinearA(d_ff, d_model, bias=False, act_bits=act_bits)

    def forward(self, x: torch.Tensor, exact_sram: bool = True):
        xn = self.n_rec(x)
        hc = F.silu(self.dw_conv(xn))
        hr = parallel_mingru_scan(self.rec_k(hc), self.rec_v(hc)).to(x.dtype)
        x_mid = x + self.rec_out(self.n_rec_mid(hr))
        xp = self.n_par(x_mid)
        ao, st = self.hash_attn.forward_exact_sram(xp)
        u, g = self.w12(xp).chunk(2, dim=-1)
        ff = self.w3(self.n_ff_mid(F.silu(u) * g))
        return x_mid + ao + ff, st


class HashFormerRecThenPar(nn.Module):
    """Modular parameterized 1L_RecThenPar_SubLN model (default: 2.1M_Zybo_1L_RecThenPar_SubLN)."""
    def __init__(self, d_model: int = 408, n_layers: int = 1, n_heads: int = 16, d_ff: int = 912,
                 key_bits: int = 9, val_bits: int = 16, act_bits: int = 5):
        super().__init__()
        self.key_bits, self.n_heads, self.val_bits, self.act_bits = key_bits, n_heads, val_bits, act_bits
        self.emb = nn.Embedding(257, d_model)
        self.blocks = nn.ModuleList([
            RecThenParBlock(d_model, n_heads=n_heads, d_ff=d_ff, key_bits=key_bits, val_bits=val_bits, act_bits=act_bits)
            for _ in range(n_layers)
        ])
        self.norm = RMSNorm(d_model)
        self.head = BitLinearA(d_model, 256, bias=False, act_bits=act_bits)

    def forward(self, x_in: torch.Tensor, exact_sram: bool = True):
        h = self.emb(x_in)
        stats = []
        for blk in self.blocks:
            h, st = blk(h, exact_sram=exact_sram)
            stats.append(st)
        return self.head(self.norm(h)), torch.zeros(()), torch.zeros(()), stats


# =============================================================================
# 1. 5-Trit/Byte Base-3 Packer & 256x5 LUT Unpacker
# =============================================================================

def build_trit5_unpack_lut() -> np.ndarray:
    """Build exact 256 x 5 int8 LUT mapping byte [0..242] -> 5 trits in {-1, 0, +1}."""
    lut = np.zeros((256, 5), dtype=np.int8)
    for b in range(243):
        v = b
        for i in range(5):
            lut[b, i] = (v % 3) - 1
            v //= 3
    return lut


TRIT5_LUT = build_trit5_unpack_lut()


def pack_trits_5_per_byte(trits: np.ndarray) -> Tuple[np.ndarray, int]:
    """Pack 1D/ND array of trits in {-1, 0, +1} into uint8 bytes (5 trits/byte)."""
    flat = np.asarray(trits, dtype=np.int8).reshape(-1)
    n = len(flat)
    pad = (-n) % 5
    if pad:
        flat = np.concatenate([flat, np.zeros(pad, dtype=np.int8)])
    g = (flat.reshape(-1, 5) + 1).astype(np.uint16)
    packed = (g[:, 0] + 3 * g[:, 1] + 9 * g[:, 2] + 27 * g[:, 3] + 81 * g[:, 4]).astype(np.uint8)
    return packed, n


def unpack_trits_5_per_byte(packed: np.ndarray, n_trits: int) -> np.ndarray:
    """Unpack uint8 bytes via the exact hardware 256x5 LUT back to int8 {-1, 0, +1}."""
    return TRIT5_LUT[packed].reshape(-1)[:n_trits]


# =============================================================================
# 2. Hardware PWL LUT Primitives (Pure Integer Fixed-Point!)
# =============================================================================

@dataclass
class PWLLut:
    """Uniform-grid 256-entry piecewise-linear LUT operating on integer fixed-point inputs.

    Maps fixed-point integer x (representing x / 2^in_frac) over [x_min, x_max) into
    fixed-point integer y (representing y / 2^out_frac).
    """
    in_frac: int
    out_frac: int
    x_min_int: int
    step_shift: int       # grid spacing = 2^step_shift in input LSBs
    n_entries: int        # power of 2 (e.g., 256)
    table: np.ndarray     # int32 of length n_entries + 1
    clamp_lo_mode: str    # "table0" | "zero"
    clamp_hi_mode: str    # "tableN" | "identity"

    def eval_int(self, x_int: np.ndarray) -> np.ndarray:
        x = np.asarray(x_int, dtype=np.int64)
        span = self.n_entries << self.step_shift
        dx = x - self.x_min_int
        below = dx < 0
        above = dx >= span

        dx_c = np.clip(dx, 0, span - 1)
        idx = dx_c >> self.step_shift
        if self.step_shift > 0:
            frac = dx_c & ((1 << self.step_shift) - 1)
            y0 = self.table[idx].astype(np.int64)
            y1 = self.table[idx + 1].astype(np.int64)
            y = y0 + (((y1 - y0) * frac + (1 << (self.step_shift - 1))) >> self.step_shift)
        else:
            y = self.table[idx].astype(np.int64)

        if self.clamp_lo_mode == "zero":
            y = np.where(below, 0, y)
        else:
            y = np.where(below, int(self.table[0]), y)

        if self.clamp_hi_mode == "identity":
            # Convert x from in_frac to out_frac
            shift = self.out_frac - self.in_frac
            x_out = (x << shift) if shift >= 0 else (x >> (-shift))
            y = np.where(above, x_out, y)
        else:
            y = np.where(above, int(self.table[self.n_entries]), y)
        return y


def make_pwl_lut(
    fn,
    x_min: float,
    x_max: float,
    in_frac: int,
    out_frac: int,
    n_entries: int = 256,
    clamp_lo_mode: str = "table0",
    clamp_hi_mode: str = "tableN",
) -> PWLLut:
    span_float = x_max - x_min
    span_int = int(round(span_float * (1 << in_frac)))
    assert span_int % n_entries == 0, f"span_int={span_int} not divisible by {n_entries}"
    step_int = span_int // n_entries
    assert (step_int & (step_int - 1)) == 0, f"step_int={step_int} must be power of 2"
    step_shift = int(round(math.log2(step_int)))
    x_min_int = int(round(x_min * (1 << in_frac)))
    xs = (x_min_int + np.arange(n_entries + 1) * step_int) / float(1 << in_frac)
    ys = np.rint(fn(xs) * (1 << out_frac)).astype(np.int32)
    return PWLLut(
        in_frac=in_frac,
        out_frac=out_frac,
        x_min_int=x_min_int,
        step_shift=step_shift,
        n_entries=n_entries,
        table=ys,
        clamp_lo_mode=clamp_lo_mode,
        clamp_hi_mode=clamp_hi_mode,
    )


def build_rsqrt_lut(n_entries: int = 256, out_frac: int = 15) -> np.ndarray:
    """256-entry LUT for 1/sqrt(m) where m in [0.25, 1.0), returning UQ2.15 in [1.0, 2.0]."""
    ms = 0.25 + (0.75 / n_entries) * np.arange(n_entries + 1, dtype=np.float64)
    return np.rint((1.0 / np.sqrt(ms)) * (1 << out_frac)).astype(np.int64)


# =============================================================================
# 3. Fixed-Point Config & Hardware-Faithful HashFormerV2 Simulator
# =============================================================================

@dataclass
class FixedPointConfig:
    act_frac: int = 8            # General activations & residual: Q16.8 (INT24, [-32768, +32768))
    norm_frac: int = 7           # Post-RMSNorm / Post-SubLN activations: Q9.7 (INT16, [-256, +256))
    ff_act_frac: int = 6         # Pre-SubLN ReLU^2/SwiGLU act: Q18.6 (INT24, [-131072, +131072))
    mingru_frac: int = 16        # MinGRU state h: UQ8.16 (24-bit unsigned, [0, 256))
    gamma_bits: int = 12         # BitLinearA gamma precision: 16 (UQ1.15) or 12 (UQ1.11)
    emb_bits: int = 6            # Byte embedding weight bits: 8 (INT8), 6 (INT6), 4 (INT4), or 16
    emb_per_row: bool = True     # Per-row scale vs single global scale for embedding
    bi_emb_bits: int = 4         # BigramEmb weight bits: 8 (INT8), 6 (INT6), 4 (INT4), or 16
    bi_emb_per_row: bool = True  # Per-row scale for BigramEmb (recommended for INT4/INT6!)
    conv_bits: int = 8           # MultiScaleCausalConv weight bits: 16 (Q4.12) or 8 (Q2.6)
    conv_state_bits: int = 8     # Conv shift buffer bits: 8 (Q4.4) or 16 (Q9.7)
    copy_gate_bits: int = 8      # copy_gate weight precision: 16 (Q4.12) or 8 (Q0.7)
    softmax_exp_frac: int = 18   # Exp LUT output fraction bits (UQ0.18 -> 18-bit integer)
    ac_state_bits: int = 23      # FPGA Binary AC state bits (23 -> range <= 2^23 fits 1 DSP48E1!)
    ac_freq_bits: int = 14       # FPGA Binary AC freq bits (14 -> TOTAL_FREQ = 16384; or 16)
    lut_entries: int = 256       # PWL LUT entries for SiLU, Sigmoid, Softplus, Exp, Rsqrt


def q_round_shift(val: np.ndarray, shift: int) -> np.ndarray:
    """Round-to-nearest (half-up) right shift on int64 arrays."""
    if shift == 0:
        return val
    if shift < 0:
        return val << (-shift)
    return (val + (1 << (shift - 1))) >> shift


def q_clip_int16(val: np.ndarray) -> np.ndarray:
    return np.clip(val, -32768, 32767).astype(np.int64)


def q_clip_int24(val: np.ndarray) -> np.ndarray:
    return np.clip(val, -(1 << 23), (1 << 23) - 1).astype(np.int64)


def _mix32_u32(h: int, x: int) -> int:
    """Exact 32-bit unsigned mix32 (shift+add+XOR, 0 multipliers!) matching DirectByteCopy."""
    return (h ^ ((x + 0x9E3779B9 + ((h << 6) & 0xFFFFFFFF) + (h >> 2)) & 0xFFFFFFFF)) & 0xFFFFFFFF


class DirectByteCopySRAM:
    """Exact hardware-faithful N-Way LRU tagged n-gram DirectByteCopy SRAM.

    - W=1 (1-way): 4 x 512 x 17b = 4.25 KB = 2 RAMB36E1 (4 x RAMB18E1 1024x18b -> holds B<=2 streams!)
    - W=2 (2-way LRU, HashFormerV3 Zybo): 4 x 512 x 34b = 8.5 KB = 4 RAMB36E1 (1024x36b -> holds B<=2 streams!)
    Matches train_v3_canonical.py `exact_byte_copy_nway` 100% bit-for-bit!
    """
    def __init__(self, ngrams: Tuple[int, ...] = (2, 3, 4, 6), key_bits: int = 9, ways: int = 1):
        self.ngrams = tuple(int(g) for g in ngrams)
        self.n_heads = len(self.ngrams)
        self.ways = int(ways)
        self.n_out = self.n_heads * self.ways
        self.max_ng = max(self.ngrams)
        self.key_bits = key_bits
        self.n_slots = 1 << key_bits
        self.addr_mask = self.n_slots - 1
        self.seeds = [
            (0x243F6A88 ^ ((hi * 0x85EBCA6B) & 0xFFFFFFFF)) & 0xFFFFFFFF
            for hi in range(self.n_heads)
        ]

    def init_state(self) -> dict:
        return {
            "t": 0,
            "hist": [0] * self.max_ng,  # last max_ng tokens (index -1 = cur)
            "tbl_byte": np.zeros((self.n_heads, self.n_slots, self.ways), dtype=np.uint8),
            "tbl_tag": np.zeros((self.n_heads, self.n_slots, self.ways), dtype=np.uint8),
            "tbl_vld": np.zeros((self.n_heads, self.n_slots, self.ways), dtype=np.bool_),
            "prev_addr": [-1] * self.n_heads,
            "prev_tag": [0] * self.n_heads,
        }

    def step(self, token_id: int, st: dict) -> Tuple[np.ndarray, np.ndarray]:
        """Single-byte causal step: returns (pred_bytes[H*W], hit_mask[H*W])."""
        t = st["t"]
        hist = st["hist"]
        hist[:-1] = hist[1:]
        hist[-1] = token_id

        W = self.ways
        pred_b = np.zeros(self.n_out, dtype=np.int64)
        hit_m = np.zeros(self.n_out, dtype=np.int64)
        tbl_b, tbl_t, tbl_v = st["tbl_byte"], st["tbl_tag"], st["tbl_vld"]
        p_addr, p_tag = st["prev_addr"], st["prev_tag"]
        mask = self.addr_mask
        cur_valid_byte = (t >= 1) and (0 <= token_id < 256)

        for hi, ng in enumerate(self.ngrams):
            pa = p_addr[hi]
            if cur_valid_byte and pa >= 0:
                pt = p_tag[hi]
                # Exact N-way LRU promotion/insertion (matches exact_byte_copy_nway C loop!)
                found = W - 1
                for w in range(W):
                    if tbl_v[hi, pa, w] and int(tbl_t[hi, pa, w]) == pt and int(tbl_b[hi, pa, w]) == token_id:
                        found = w
                        break
                for w in range(found, 0, -1):
                    tbl_b[hi, pa, w] = tbl_b[hi, pa, w - 1]
                    tbl_t[hi, pa, w] = tbl_t[hi, pa, w - 1]
                    tbl_v[hi, pa, w] = tbl_v[hi, pa, w - 1]
                tbl_b[hi, pa, 0] = token_id
                tbl_t[hi, pa, 0] = pt
                tbl_v[hi, pa, 0] = True

            if t >= ng:
                h1 = self.seeds[hi]
                h2 = (h1 ^ 0x9E3779B9) & 0xFFFFFFFF
                for k in range(ng):
                    v = hist[-1 - k] & 0x1FF
                    h1 = _mix32_u32(h1, v)
                    h2 = _mix32_u32(h2, v ^ ((k * 37 + 13) & 0xFFFFFFFF))
                addr = h1 & mask
                tag = (h2 >> 8) & 0xFF
                base_o = hi * W
                for w in range(W):
                    if tbl_v[hi, addr, w] and int(tbl_t[hi, addr, w]) == tag:
                        pred_b[base_o + w] = int(tbl_b[hi, addr, w])
                        hit_m[base_o + w] = 1
                p_addr[hi] = addr
                p_tag[hi] = tag
            else:
                p_addr[hi] = -1
        st["t"] = t + 1
        return pred_b, hit_m

    def run_block(self, x_in: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Run exact causal lookup over a sequence x_in (L,) -> (pred_b[L, H*W], hit_m[L, H*W])."""
        L = len(x_in)
        pred_b = np.zeros((L, self.n_out), dtype=np.int64)
        hit_m = np.zeros((L, self.n_out), dtype=np.int64)
        st = self.init_state()
        for t in range(L):
            pred_b[t], hit_m[t] = self.step(int(x_in[t]), st)
        return pred_b, hit_m


class ZyboFixedPointModel:
    """Bit-exact integer/fixed-point model supporting HashFormer V2 & V3 topologies:
      - `HashFormerV3` (W1.58 x A4 INT4 + ReLU^2 + SubLN + 100% Tied + N-Way LRU Copy4H + BigramEmb!)
      - `rec_then_par` (2L or 1L RecThenPar + SubLN + SwiGLU/ReLU^2)
      - `parallel` / `sequential` (legacy V2)
    """

    def __init__(self, torch_model: nn.Module, cfg: FixedPointConfig):
        self.cfg = cfg
        self.d_model = torch_model.emb.weight.shape[1]
        self.n_layers = len(torch_model.blocks)
        self.n_heads = getattr(torch_model, "n_heads", None) or getattr(torch_model, "nh")
        self.key_bits = getattr(torch_model, "key_bits", None) or getattr(torch_model, "kb")
        self.val_bits = getattr(torch_model, "val_bits", None) or getattr(torch_model, "vb")
        self.act_bits = int(getattr(torch_model, "act_bits", 5))
        self.qmax = (1 << (self.act_bits - 1)) - 1  # 7 for A4 (INT4), 15 for A5 (INT5)
        blk0 = torch_model.blocks[0]
        ha0 = blk0.hash_attn
        self.tied_all = bool(getattr(ha0, "tied_all", False) or (getattr(ha0, "k_untied_proj", None) is None))
        self.n_tied = self.n_heads if self.tied_all else (self.n_heads // 2)
        self.ffn_type = getattr(blk0, "ffn_type", "relu2" if hasattr(blk0, "w1") else "swiglu")
        if getattr(blk0, "rec_then_par", False) or hasattr(blk0, "n_par"):
            self.arch_mode = "rec_then_par"
        elif getattr(blk0, "parallel_sub", False):
            self.arch_mode = "parallel"
        else:
            self.arch_mode = "sequential"
        self.subln = hasattr(blk0, "n_rec_mid") and hasattr(blk0, "n_ff_mid")
        dc_ng = getattr(torch_model, "copy_ngrams", None) or getattr(torch_model, "direct_copy_ngrams", None)
        copy_kb = int(getattr(torch_model, "copy_key_bits", self.key_bits))
        copy_ways = int(getattr(torch_model, "copy_ways", 1))
        self.direct_copy = DirectByteCopySRAM(dc_ng, key_bits=copy_kb, ways=copy_ways) if dc_ng else None
        self.bigram_slots = int(getattr(torch_model, "bigram_slots", 0)) if getattr(torch_model, "bi_emb", None) is not None else 0
        self.n_slots = 1 << self.key_bits
        self.gamma_frac = cfg.gamma_bits - 1  # UQ1.(B-1), range [0, 2.0)

        # Build hardware PWL LUTs
        # SiLU on [-8, +8] (span = 16)
        self.silu_lut = make_pwl_lut(
            lambda x: x / (1.0 + np.exp(-x)),
            x_min=-8.0, x_max=8.0,
            in_frac=cfg.act_frac, out_frac=cfg.act_frac,
            n_entries=cfg.lut_entries,
            clamp_lo_mode="zero", clamp_hi_mode="identity",
        )
        # Sigmoid on [-16, +16] (span = 32, preserves 512-byte horizons down to k=-6.2 and beyond)
        self.sig_lut = make_pwl_lut(
            lambda x: 1.0 / (1.0 + np.exp(-x)),
            x_min=-16.0, x_max=16.0,
            in_frac=cfg.act_frac, out_frac=16,
            n_entries=cfg.lut_entries,
            clamp_lo_mode="zero", clamp_hi_mode="tableN",
        )
        # Softplus + 1e-4 on [-8, +8] (span = 16) -> UQ8.16
        self.sp_lut = make_pwl_lut(
            lambda x: np.log1p(np.exp(x)) + 1e-4,
            x_min=-8.0, x_max=8.0,
            in_frac=cfg.act_frac, out_frac=cfg.mingru_frac,
            n_entries=cfg.lut_entries,
            clamp_lo_mode="table0", clamp_hi_mode="identity",
        )
        # Exp(d) on [-16, 0] (span = 16) -> UQ0.softmax_exp_frac
        self.exp_lut = make_pwl_lut(
            lambda x: np.exp(x),
            x_min=-16.0, x_max=0.0,
            in_frac=cfg.act_frac, out_frac=cfg.softmax_exp_frac,
            n_entries=cfg.lut_entries,
            clamp_lo_mode="zero", clamp_hi_mode="tableN",
        )
        self.rsqrt_lut = build_rsqrt_lut(n_entries=cfg.lut_entries, out_frac=15)

        # Quantize and pack all parameters
        self._quantize_from_torch(torch_model)

    def _quant_bitlinear(self, mod: BitLinearA) -> dict:
        with torch.no_grad():
            wq, gamma = mod.quant_weight()
            wq_np = wq.detach().cpu().numpy().astype(np.int8)
            g_np = gamma.detach().cpu().numpy().reshape(-1).astype(np.float64)
            b_np = mod.bias.detach().cpu().numpy().astype(np.float64) if mod.bias is not None else None

        # Pack to 5 trits/byte and unpack back through the exact LUT to verify 0 packing error!
        packed, n_trits = pack_trits_5_per_byte(wq_np)
        unpacked = unpack_trits_5_per_byte(packed, n_trits).reshape(wq_np.shape)
        assert np.array_equal(wq_np, unpacked), "5-trit pack/unpack mismatch!"

        g_max = (1 << self.cfg.gamma_bits) - 1
        gamma_q = np.clip(np.rint(g_np * (1 << self.gamma_frac)), 1, g_max).astype(np.int64)
        bias_q = (
            np.clip(np.rint(b_np * (1 << self.cfg.act_frac)), -32768, 32767).astype(np.int64)
            if b_np is not None else None
        )
        return {
            "packed": packed,
            "shape": wq_np.shape,
            "w_trit": unpacked,  # int8 {-1, 0, +1} cached from exact LUT unpack
            "w_trit_f64T": np.ascontiguousarray(unpacked.T, dtype=np.float64),  # bit-exact BLAS accel (|acc| << 2^53)
            "gamma_q": gamma_q,  # UQ1.(gamma_bits-1)
            "bias_q": bias_q,    # Q8.8 or None
        }

    def _quant_rmsnorm(self, norm_mod) -> np.ndarray:
        w = norm_mod.w.detach().cpu().numpy().astype(np.float64)
        # Q5.11 signed INT16 (range [-16, +16) — safely holds SubLN weights up to ~8+!)
        return np.clip(np.rint(w * (1 << 11)), -32768, 32767).astype(np.int64)

    def _quant_embedding(self, emb_f: np.ndarray, bits: int, per_row: bool):
        if bits in (4, 6, 8):
            qmax = float((1 << (bits - 1)) - 1)
            if per_row:
                sc = np.maximum(np.max(np.abs(emb_f), axis=1, keepdims=True), 1e-5) / qmax
                emb_iq = np.clip(np.rint(emb_f / sc), -qmax, qmax).astype(np.int64)
                sc_q = np.clip(np.rint(sc.reshape(-1) * (1 << 15)), 1, 65535).astype(np.int64)  # UQ1.15
                emb_q = q_clip_int16(q_round_shift(emb_iq * sc_q[:, None], 15 - self.cfg.act_frac))
                return emb_q, emb_iq.astype(np.int8), sc_q
            else:
                sc = max(float(np.max(np.abs(emb_f))), 1e-5) / qmax
                emb_iq = np.clip(np.rint(emb_f / sc), -qmax, qmax).astype(np.int64)
                sc_q = int(np.clip(round(sc * (1 << 15)), 1, 65535))
                emb_q = q_clip_int16(q_round_shift(emb_iq * sc_q, 15 - self.cfg.act_frac))
                return emb_q, emb_iq.astype(np.int8), sc_q
        return q_clip_int16(np.rint(emb_f * (1 << self.cfg.act_frac)).astype(np.int64)), None, None

    def _quantize_from_torch(self, m: HashFormerV2):
        # 1. Byte Embedding (257 x D) + optional BigramEmb (bigram_slots x D)
        emb_f = m.emb.weight.detach().cpu().numpy().astype(np.float64)
        self.emb_q, self.emb_raw_i8, self.emb_scale_q = self._quant_embedding(emb_f, self.cfg.emb_bits, self.cfg.emb_per_row)
        if self.bigram_slots > 0:
            bi_f = m.bi_emb.weight.detach().cpu().numpy().astype(np.float64)
            self.bi_emb_q, self.bi_emb_raw_i8, self.bi_emb_scale_q = self._quant_embedding(
                bi_f, self.cfg.bi_emb_bits, self.cfg.bi_emb_per_row
            )
        else:
            self.bi_emb_q = self.bi_emb_raw_i8 = self.bi_emb_scale_q = None

        # 2. Layers
        self.layers = []
        for blk in m.blocks:
            dw = blk.dw_conv
            c = dw.c
            convs = []
            c4 = getattr(dw, "conv4", None) or dw.c4
            c8 = getattr(dw, "conv8", None) or dw.c8
            c16 = getattr(dw, "conv16", None) or dw.c16
            for conv_mod, ksz in [(c4, 4), (c8, 8), (c16, 16)]:
                wf = conv_mod.weight.detach().cpu().numpy().reshape(c, ksz).astype(np.float64)
                bf = conv_mod.bias.detach().cpu().numpy().astype(np.float64)
                if self.cfg.conv_bits == 8:
                    # Q2.6 signed INT8 in [-2.0, +2.0)
                    w_frac = 6
                    wq = np.clip(np.rint(wf * (1 << w_frac)), -128, 127).astype(np.int64)
                else:
                    # Q4.12 signed INT16
                    w_frac = 12
                    wq = np.clip(np.rint(wf * (1 << w_frac)), -32768, 32767).astype(np.int64)
                bq = np.clip(np.rint(bf * (1 << self.cfg.act_frac)), -32768, 32767).astype(np.int64)
                convs.append((wq, bq, ksz, w_frac))

            vs_f = blk.hash_attn.v_scale.detach().cpu().numpy().reshape(self.n_heads).astype(np.float64)
            vs_q = np.clip(np.rint(vs_f * (1 << 12)), -32768, 32767).astype(np.int64)  # Q4.12

            ld = {
                "n_rec": self._quant_rmsnorm(blk.n_rec),
                "convs": convs,
                "c_split": c,
                "rec_k": self._quant_bitlinear(blk.rec_k),
                "rec_v": self._quant_bitlinear(blk.rec_v),
                "rec_out": self._quant_bitlinear(blk.rec_out),
                "q_proj": self._quant_bitlinear(blk.hash_attn.q_proj),
                "k_untied_proj": (
                    None if self.tied_all else self._quant_bitlinear(blk.hash_attn.k_untied_proj)
                ),
                "v_proj": self._quant_bitlinear(blk.hash_attn.v_proj),
                "v_scale_q": vs_q,
                "out_proj": self._quant_bitlinear(blk.hash_attn.out_proj),
                "w1": self._quant_bitlinear(blk.w1) if self.ffn_type == "relu2" else None,
                "w2": self._quant_bitlinear(blk.w2) if self.ffn_type == "relu2" else None,
                "w12": None if self.ffn_type == "relu2" else self._quant_bitlinear(blk.w12),
                "w3": None if self.ffn_type == "relu2" else self._quant_bitlinear(blk.w3),
            }
            if self.arch_mode == "rec_then_par":
                ld["n_par"] = self._quant_rmsnorm(blk.n_par)
            elif self.arch_mode == "sequential":
                ld["n_attn"] = self._quant_rmsnorm(blk.n_attn)
                ld["n_ff"] = self._quant_rmsnorm(blk.n_ff)
            if self.subln:
                ld["n_rec_mid"] = self._quant_rmsnorm(blk.n_rec_mid)
                ld["n_ff_mid"] = self._quant_rmsnorm(blk.n_ff_mid)
            self.layers.append(ld)

        # 3. Final norm + Output head (+ optional DirectByteCopy copy_gate!)
        self.final_norm = self._quant_rmsnorm(m.norm)
        self.head = self._quant_bitlinear(m.head)
        if self.direct_copy is not None:
            cg_w = m.copy_gate.weight.detach().cpu().numpy().astype(np.float64)  # (H_copy*W, D)
            cg_b = m.copy_gate.bias.detach().cpu().numpy().astype(np.float64)    # (H_copy*W,)
            if self.cfg.copy_gate_bits == 8:
                # INT8 with global power-of-2 scale (Q0.8 or Q1.7 -> amax=0.18 fits Q0.9 = [-0.25, +0.25)!)
                amax_cg = max(float(np.max(np.abs(cg_w))), 1e-4)
                cg_frac = max(6, min(12, int(math.floor(math.log2(127.0 / amax_cg)))))
                self.copy_gate_w_frac = cg_frac
                self.copy_gate_w = np.clip(np.rint(cg_w * (1 << cg_frac)), -128, 127).astype(np.int64)
            else:
                self.copy_gate_w_frac = 12
                self.copy_gate_w = np.clip(np.rint(cg_w * (1 << 12)), -32768, 32767).astype(np.int64)  # Q4.12
            self.copy_gate_b = np.clip(np.rint(cg_b * (1 << self.cfg.act_frac)), -32768, 32767).astype(np.int64)
        else:
            self.copy_gate_w = None
            self.copy_gate_b = None
            self.copy_gate_w_frac = 12

    # -------------------------------------------------------------------------
    # Hardware Fixed-Point Ops (100% Integer Arithmetic!)
    # -------------------------------------------------------------------------

    def hw_rmsnorm(self, x_q: np.ndarray, w_q: np.ndarray, in_frac: int) -> np.ndarray:
        """Range-normalized fixed-point RMSNorm -> Q5.11 (INT16).

        Hardware implementation:
          1. mean_sq = sum(x_q^2) / D  (in fixed-point frac = 2*in_frac)
          2. Normalize mean_sq into [0.25, 1.0) via leading-zero count (even shift 2*k!)
          3. 256-entry PWL LUT lookup for 1/sqrt(m) in UQ2.15, then shift by k -> inv_rms
          4. y = x_q * inv_rms * w_q -> Q5.11
        """
        x = x_q.astype(np.int64)
        D = x.shape[-1]
        # Exact integer mean square (with eps floor = 1 LSB)
        sq_sum = np.sum(x * x, axis=-1)
        # Integer divide by D (constant reciprocal multiply in hardware)
        mean_sq = np.maximum((sq_sum + (D >> 1)) // D, 1)

        # Vectorized bit-length normalization: shift by even 2*k so m in [2^14, 2^16) = [0.25, 1.0) in Q0.16
        # Hardware: priority encoder (CLZ) on 32-bit mean_sq!
        # Note: np.frexp(v.astype(float64))[1] equals int(v).bit_length() identically for all 1 <= v < 2^53.
        _, bl = np.frexp(mean_sq.astype(np.float64))
        bl = bl.astype(np.int64)
        half_e = (bl + 1) >> 1
        e = half_e << 1
        sh = 16 - e
        m_q16 = np.where(sh >= 0, mean_sq << np.maximum(sh, 0), mean_sq >> np.maximum(-sh, 0))
        off = np.clip(m_q16 - 16384, 0, 49151)
        idx = off // 192
        rem = off - idx * 192
        y0 = self.rsqrt_lut[idx]
        y1 = self.rsqrt_lut[idx + 1]
        inv_rms_q15 = (y0 + ((y1 - y0) * rem + 96) // 192)[..., None]
        inv_shifts = (in_frac - half_e)[..., None]

        # x (frac=in_frac) * inv_rms_q15 (real = inv_rms_q15 * 2^(inv_shifts - 15))
        # Real value of x_norm = x * inv_rms_q15 * 2^(inv_shifts - 15 - in_frac)
        # Multiply by w_q (Q4.12): total power = inv_shifts - 15 - in_frac - 12
        # Want out_frac = norm_frac -> right shift = (15 + in_frac + 12 - norm_frac) - inv_shifts
        # Do in two stages to keep intermediate within int32/DSP48!
        # Stage 1: x_norm in Q4.12 (shift1 = 15 + in_frac - 12 - inv_shifts)
        prod1 = x * inv_rms_q15
        sh1 = (15 + in_frac - 12) - inv_shifts
        # Handle per-token shift cleanly
        pos_sh = np.maximum(sh1, 0)
        neg_sh = np.maximum(-sh1, 0)
        x_norm_q12 = np.where(sh1 >= 0, (prod1 + (1 << np.maximum(pos_sh - 1, 0))) >> pos_sh, prod1 << neg_sh)
        x_norm_q12 = np.where(sh1 == 0, prod1, x_norm_q12)
        # Stage 2: multiply by w_q (Q5.11) -> norm_frac (Q8.8: shift = 23 - norm_frac)
        out = q_round_shift(x_norm_q12 * w_q, 23 - self.cfg.norm_frac)
        return q_clip_int16(out)

    def hw_bitlinear(self, x_q: np.ndarray, layer: dict, in_frac: int, out_frac: int) -> np.ndarray:
        """Exact W1.58 x A{4|5} (INT4 [-7,+7] or INT5 [-15,+15]) BitLinearA in pure integer arithmetic!

        Hardware datapath:
          1. amax = max_j |x_q[j]| (integer)
          2. xq_j = clamp(round(x_q[j] * qmax / amax), -qmax, +qmax) -> 4b or 5b signed integer!
          3. acc_i = sum_j (w_trit[i, j] * xq_j) -> pure add/sub/skip, ZERO multipliers!
          4. scale = amax / qmax (kept in fixed-point: scale_q = round(amax * 2^12 / qmax))
          5. y_i = acc_i * (gamma_q[i] * scale_q) + bias_q[i]  (1 scalar DSP48 per output row!)
        """
        qmax = self.qmax
        x = x_q.astype(np.int64)
        amax = np.max(np.abs(x), axis=-1, keepdims=True)  # integer in units of 2^-in_frac
        amax_safe = np.maximum(amax, 1)

        # Quantize x -> INT{act_bits} [-qmax, +qmax]: exact integer round(x * qmax / amax)
        num = np.abs(x) * qmax + (amax_safe >> 1)
        xq_abs = np.minimum(num // amax_safe, qmax)
        xq = np.where(x >= 0, xq_abs, -xq_abs)
        xq = np.where(amax == 0, 0, xq).astype(np.int32)

        # Zero-multiplier ternary matmul: exact integer accumulation!
        acc = np.rint(xq.astype(np.float64) @ layer["w_trit_f64T"]).astype(np.int64)

        # Scalar row rescaling: scale_q = round(amax * 4096 / qmax)
        scale_q = (amax * 4096 + (qmax >> 1)) // qmax
        sh_rs = self.gamma_frac + in_frac + 12 - 16
        row_scale_q16 = q_round_shift(scale_q * layer["gamma_q"], sh_rs)
        y = q_round_shift(acc * row_scale_q16, 16 - out_frac)

        if layer["bias_q"] is not None:
            bias = layer["bias_q"]
            if out_frac != self.cfg.act_frac:
                bias = q_round_shift(bias, self.cfg.act_frac - out_frac)
            y = y + bias
        # Return INT24 (Q16.8, +-32768) straight from DSP48 rescale — prevents clipping on L1.ff (~1418) & L1.ao (~281)!
        return q_clip_int24(y)

    def hw_conv_block(self, xn_q: np.ndarray, layer: dict) -> np.ndarray:
        """Exact causal MultiScaleCausalConv (k=4, 8, 16) over sequence (L, D) in integer arithmetic."""
        L, D = xn_q.shape
        c = layer["c_split"]
        out = np.empty((L, D), dtype=np.int64)
        # Optional conv state quantization (if conv_state_bits == 8, quantize xn to Q4.4)
        if self.cfg.conv_state_bits == 8:
            st_frac = 4
            xn_st = np.clip(q_round_shift(xn_q, self.cfg.norm_frac - st_frac), -128, 127)
        else:
            st_frac = self.cfg.norm_frac
            xn_st = xn_q

        for gi, (wq, bq, ksz, w_frac) in enumerate(layer["convs"]):
            xg = xn_st[:, gi * c : (gi + 1) * c]  # (L, c)
            acc = np.zeros((L, c), dtype=np.int64)
            # PyTorch Conv1d(padding=ksz-1)[..., :L]: tap j=0 is oldest (t-(ksz-1)), tap j=ksz-1 is current (t)
            for tap in range(ksz):
                delay = (ksz - 1) - tap
                if delay == 0:
                    acc += xg * wq[:, tap]
                else:
                    acc[delay:] += xg[:-delay] * wq[:, tap]
            y = q_round_shift(acc, st_frac + w_frac - self.cfg.act_frac) + bq
            out[:, gi * c : (gi + 1) * c] = q_clip_int16(y)
        return out

    def hw_mingru_block(self, rk_q: np.ndarray, rv_q: np.ndarray) -> np.ndarray:
        """Exact causal 1-cycle/step scalar MinGRU recurrence in 24-bit UQ8.16."""
        L, D = rk_q.shape
        z_q16 = self.sig_lut.eval_int(rk_q)      # [0, 65536]
        v_pos = self.sp_lut.eval_int(rv_q)       # UQ8.16 (>= 0)
        h_seq = np.empty((L, D), dtype=np.int64)
        h = np.zeros(D, dtype=np.int64)
        for t in range(L):
            zt = z_q16[t]
            h = ((65536 - zt) * h + zt * v_pos[t] + 32768) >> 16
            h_seq[t] = h
        # Convert UQ8.16 -> Q8.8 (INT16) for rec_out BitLinearA
        return q_clip_int16(q_round_shift(h_seq, self.cfg.mingru_frac - self.cfg.act_frac))

    def hw_hash_sram_block(self, xn_q: np.ndarray, layer: dict) -> Tuple[np.ndarray, dict]:
        """Exact 1-Slot 1R1W Inline Binary-Key Hash SRAM over (L, D).

        Matches train_v2_canonical.py forward_exact_sram 100%:
          - Sign boundary: >= 0 -> +1 (bit 1), < 0 -> -1 (bit 0)  (exact ste_pm1!)
          - At t == 0: save k_addr_prev = k_addr[0], read returns 0 (valid=0).
          - At t >= 1: WRITE SRAM[h][k_addr_prev[h]] = {valid=1, v_bits[t][h]}
                       READ  SRAM[h][q_addr[t][h]] (with write-before-read forwarding!)
                       update k_addr_prev = k_addr[t]
        """
        L, _ = xn_q.shape
        H, KB, VB = self.n_heads, self.key_bits, self.val_bits
        qr = self.hw_bitlinear(xn_q, layer["q_proj"], self.cfg.norm_frac, self.cfg.act_frac).reshape(L, H, KB)
        vr = self.hw_bitlinear(xn_q, layer["v_proj"], self.cfg.norm_frac, self.cfg.act_frac).reshape(L, H, VB)

        powers = (1 << np.arange(KB, dtype=np.int64))
        q_addr = ((qr >= 0).astype(np.int64) * powers).sum(axis=-1)  # (L, H)
        if self.tied_all:
            k_addr = q_addr
        else:
            ku = self.hw_bitlinear(xn_q, layer["k_untied_proj"], self.cfg.norm_frac, self.cfg.act_frac).reshape(L, H - self.n_tied, KB)
            kr = np.concatenate([qr[:, : self.n_tied, :], ku], axis=1)
            k_addr = ((kr >= 0).astype(np.int64) * powers).sum(axis=-1)  # (L, H)
        v_bits = np.where(vr >= 0, 1, -1).astype(np.int8)            # (L, H, VB)

        # Simulate exact 1R1W SRAM banks: valid bitmask + 16-bit value bank
        sram_val = np.zeros((H, self.n_slots, VB), dtype=np.int8)
        sram_vld = np.zeros((H, self.n_slots), dtype=np.bool_)
        y_bits = np.zeros((L, H, VB), dtype=np.int8)
        hits = 0
        h_idx = np.arange(H)

        for t in range(1, L):
            # 1. Write {valid=1, v_bits[t]} to k_addr[t - 1]
            ka = k_addr[t - 1]
            sram_val[h_idx, ka] = v_bits[t]
            sram_vld[h_idx, ka] = True
            # 2. Read q_addr[t] (naturally sees the write above if q_addr[t] == k_addr[t-1]!)
            qa = q_addr[t]
            vld = sram_vld[h_idx, qa]
            hits += int(vld.sum())
            y_bits[t] = np.where(vld[:, None], sram_val[h_idx, qa], 0)

        # Multiply {-1, 0, +1} by v_scale_q (Q4.12) -> Q4.12 (exact, no multiplier: +/-v_scale or 0!)
        y_scaled = (y_bits.astype(np.int64) * layer["v_scale_q"][None, :, None]).reshape(L, H * VB)
        ao = self.hw_bitlinear(y_scaled, layer["out_proj"], 12, self.cfg.act_frac)
        stats = {
            "hit_pct": 100.0 * hits / max(1, (L - 1) * H),
            "buckets": float(sram_vld.sum(axis=1).mean()),
        }
        return ao, stats

    def forward_block_logits(self, x_in: np.ndarray) -> Tuple[np.ndarray, List[dict]]:
        """Run full fixed-point forward pass over a block x_in (L,) -> logits_q (L, 256) in Q8.8."""
        h = self.emb_q[x_in].copy()  # (L, D) Q8.8
        if self.bigram_slots > 0:
            p1 = np.zeros_like(x_in)
            p1[1:] = x_in[:-1]
            bi_idx = (x_in * 131 + p1 * 17) & (self.bigram_slots - 1)
            h = q_clip_int24(h + self.bi_emb_q[bi_idx])
        all_stats = []
        last_xn = h
        for ld in self.layers:
            def _rec_branch(xn_in: np.ndarray) -> np.ndarray:
                cv = self.hw_conv_block(xn_in, ld)
                hc = q_clip_int16(self.silu_lut.eval_int(cv))
                rk = self.hw_bitlinear(hc, ld["rec_k"], self.cfg.act_frac, self.cfg.act_frac)
                rv = self.hw_bitlinear(hc, ld["rec_v"], self.cfg.act_frac, self.cfg.act_frac)
                h_rec = self.hw_mingru_block(rk, rv)
                if self.subln:
                    h_rec_in = self.hw_rmsnorm(h_rec, ld["n_rec_mid"], self.cfg.act_frac)
                    return self.hw_bitlinear(h_rec_in, ld["rec_out"], self.cfg.norm_frac, self.cfg.act_frac)
                return self.hw_bitlinear(h_rec, ld["rec_out"], self.cfg.act_frac, self.cfg.act_frac)

            def _ffn_branch(xf_in: np.ndarray) -> np.ndarray:
                if self.ffn_type == "relu2":
                    # ReLU^2 FFN (HashFormerV3): ZERO SiLU LUTs, ZERO FFN gate multiply!
                    u = self.hw_bitlinear(xf_in, ld["w1"], self.cfg.norm_frac, self.cfg.act_frac)
                    r = np.maximum(u, 0)
                    act = q_clip_int24(q_round_shift(r * r, 2 * self.cfg.act_frac - self.cfg.ff_act_frac))
                    if self.subln:
                        act_in = self.hw_rmsnorm(act, ld["n_ff_mid"], self.cfg.ff_act_frac)
                        return self.hw_bitlinear(act_in, ld["w2"], self.cfg.norm_frac, self.cfg.act_frac)
                    return self.hw_bitlinear(act, ld["w2"], self.cfg.ff_act_frac, self.cfg.act_frac)
                ug = self.hw_bitlinear(xf_in, ld["w12"], self.cfg.norm_frac, self.cfg.act_frac)
                d_ff = ug.shape[-1] // 2
                u, g = ug[:, :d_ff], ug[:, d_ff:]
                su = self.silu_lut.eval_int(u)
                act = q_clip_int24(q_round_shift(su * g, 2 * self.cfg.act_frac - self.cfg.ff_act_frac))
                if self.subln:
                    act_in = self.hw_rmsnorm(act, ld["n_ff_mid"], self.cfg.ff_act_frac)
                    return self.hw_bitlinear(act_in, ld["w3"], self.cfg.norm_frac, self.cfg.act_frac)
                return self.hw_bitlinear(act, ld["w3"], self.cfg.ff_act_frac, self.cfg.act_frac)

            if self.arch_mode == "rec_then_par":
                # Stage 1: Conv + MinGRU (+ SubLN) -> INT24 Q16.8 residual
                xn = self.hw_rmsnorm(h, ld["n_rec"], self.cfg.act_frac)
                h_mid = q_clip_int24(h + _rec_branch(xn))
                # Stage 2: HashAttn || SwiGLU-FFN (+ SubLN) in parallel from shared n_par
                xp = self.hw_rmsnorm(h_mid, ld["n_par"], self.cfg.act_frac)
                last_xn = xp
                ao, st = self.hw_hash_sram_block(xp, ld)
                ff_o = _ffn_branch(xp)
                h = q_clip_int24(h_mid + ao + ff_o)
            elif self.arch_mode == "parallel":
                xn = self.hw_rmsnorm(h, ld["n_rec"], self.cfg.act_frac)
                last_xn = xn
                rec_o = _rec_branch(xn)
                ao, st = self.hw_hash_sram_block(xn, ld)
                ff_o = _ffn_branch(xn)
                h = q_clip_int24(h + rec_o + ao + ff_o)
            else:
                xn = self.hw_rmsnorm(h, ld["n_rec"], self.cfg.act_frac)
                h = q_clip_int24(h + _rec_branch(xn))
                ha = self.hw_rmsnorm(h, ld["n_attn"], self.cfg.act_frac)
                ao, st = self.hw_hash_sram_block(ha, ld)
                h = q_clip_int24(h + ao)
                hf = self.hw_rmsnorm(h, ld["n_ff"], self.cfg.act_frac)
                last_xn = hf
                h = q_clip_int24(h + _ffn_branch(hf))
            all_stats.append(st)

        hn = self.hw_rmsnorm(h, self.final_norm, self.cfg.act_frac)
        logits_q = self.hw_bitlinear(hn, self.head, self.cfg.norm_frac, self.cfg.act_frac)
        if self.direct_copy is not None:
            pred_b, hit_m = self.direct_copy.run_block(x_in)
            # copy_gate(last_xn): norm_frac * copy_gate_w_frac -> act_frac (+ bias), then Softplus LUT -> act_frac
            raw_g = q_round_shift(last_xn @ self.copy_gate_w.T, self.cfg.norm_frac + self.copy_gate_w_frac - self.cfg.act_frac) + self.copy_gate_b
            alpha_q16 = self.sp_lut.eval_int(q_clip_int16(raw_g))
            alpha_q = q_round_shift(alpha_q16, self.cfg.mingru_frac - self.cfg.act_frac) * hit_m
            logits_q = logits_q.copy()
            for hi in range(self.direct_copy.n_out):
                np.add.at(logits_q, (np.arange(len(x_in)), pred_b[:, hi]), alpha_q[:, hi])
            logits_q = q_clip_int16(logits_q)
            if all_stats:
                all_stats[-1]["copy_hit_pct"] = float(hit_m[1:].mean() * 100.0)
        return logits_q, all_stats

    # -------------------------------------------------------------------------
    # Strict 1-Byte-at-a-Time Causal Streaming Engine (Used by Hardware & Decoder!)
    # -------------------------------------------------------------------------

    def init_stream_state(self) -> dict:
        """Reset all on-chip SRAM valid bits, conv shift buffers, and MinGRU state to 0 (t=0)."""
        layer_states = []
        for ld in self.layers:
            c = ld["c_split"]
            layer_states.append({
                "conv4_buf": np.zeros((4, c), dtype=np.int64),
                "conv8_buf": np.zeros((8, c), dtype=np.int64),
                "conv16_buf": np.zeros((16, c), dtype=np.int64),
                "h_mingru": np.zeros(self.d_model, dtype=np.int64),
                "sram_val": np.zeros((self.n_heads, self.n_slots, self.val_bits), dtype=np.int8),
                "sram_vld": np.zeros((self.n_heads, self.n_slots), dtype=np.bool_),
                "k_addr_prev": np.zeros(self.n_heads, dtype=np.int64),
            })
        st = {"t": 0, "prev_tok_bi": 0, "layers": layer_states}
        if self.direct_copy is not None:
            st["copy_sram"] = self.direct_copy.init_state()
        return st

    def step_stream(self, token_id: int, state: dict) -> np.ndarray:
        """Execute ONE byte step (token_id in 0..256) -> returns logits_q (256,) in Q8.8."""
        t = state["t"]
        h = self.emb_q[token_id].copy()  # (D,)
        if self.bigram_slots > 0:
            p1 = state["prev_tok_bi"]
            bi_idx = (token_id * 131 + p1 * 17) & (self.bigram_slots - 1)
            h = q_clip_int24(h + self.bi_emb_q[bi_idx])
            state["prev_tok_bi"] = token_id
        H, KB, VB = self.n_heads, self.key_bits, self.val_bits
        powers = (1 << np.arange(KB, dtype=np.int64))
        h_idx = np.arange(H)
        last_xn = h

        for li, ld in enumerate(self.layers):
            ls = state["layers"][li]
            c = ld["c_split"]

            def run_conv_mingru(xn_vec: np.ndarray) -> np.ndarray:
                if self.cfg.conv_state_bits == 8:
                    st_frac = 4
                    xn_st = np.clip(q_round_shift(xn_vec, self.cfg.norm_frac - st_frac), -128, 127)
                else:
                    st_frac = self.cfg.norm_frac
                    xn_st = xn_vec
                cv = np.empty(self.d_model, dtype=np.int64)
                for gi, (buf_key, (wq, bq, ksz, w_frac)) in enumerate(
                    zip(["conv4_buf", "conv8_buf", "conv16_buf"], ld["convs"])
                ):
                    buf = ls[buf_key]
                    buf[:-1] = buf[1:]
                    buf[-1] = xn_st[gi * c : (gi + 1) * c]
                    # wq is (c, ksz), buf is (ksz, c)
                    acc = np.sum(buf * wq.T, axis=0)
                    cv[gi * c : (gi + 1) * c] = q_clip_int16(
                        q_round_shift(acc, st_frac + w_frac - self.cfg.act_frac) + bq
                    )
                hc = q_clip_int16(self.silu_lut.eval_int(cv))
                rk = self.hw_bitlinear(hc, ld["rec_k"], self.cfg.act_frac, self.cfg.act_frac)
                rv = self.hw_bitlinear(hc, ld["rec_v"], self.cfg.act_frac, self.cfg.act_frac)
                zt = self.sig_lut.eval_int(rk)
                vt = self.sp_lut.eval_int(rv)
                ls["h_mingru"] = ((65536 - zt) * ls["h_mingru"] + zt * vt + 32768) >> 16
                h_rec = q_clip_int16(q_round_shift(ls["h_mingru"], self.cfg.mingru_frac - self.cfg.act_frac))
                if self.subln:
                    h_rec_in = self.hw_rmsnorm(h_rec, ld["n_rec_mid"], self.cfg.act_frac)
                    return self.hw_bitlinear(h_rec_in, ld["rec_out"], self.cfg.norm_frac, self.cfg.act_frac)
                return self.hw_bitlinear(h_rec, ld["rec_out"], self.cfg.act_frac, self.cfg.act_frac)

            def run_hash_sram(x_vec: np.ndarray) -> np.ndarray:
                qr = self.hw_bitlinear(x_vec, ld["q_proj"], self.cfg.norm_frac, self.cfg.act_frac).reshape(H, KB)
                vr = self.hw_bitlinear(x_vec, ld["v_proj"], self.cfg.norm_frac, self.cfg.act_frac).reshape(H, VB)
                qa = ((qr >= 0).astype(np.int64) * powers).sum(axis=-1)
                if self.tied_all:
                    ka = qa
                else:
                    ku = self.hw_bitlinear(x_vec, ld["k_untied_proj"], self.cfg.norm_frac, self.cfg.act_frac).reshape(H - self.n_tied, KB)
                    kr = np.concatenate([qr[: self.n_tied], ku], axis=0)
                    ka = ((kr >= 0).astype(np.int64) * powers).sum(axis=-1)
                vb = np.where(vr >= 0, 1, -1).astype(np.int8)
                if t >= 1:
                    kp = ls["k_addr_prev"]
                    ls["sram_val"][h_idx, kp] = vb
                    ls["sram_vld"][h_idx, kp] = True
                    vld = ls["sram_vld"][h_idx, qa]
                    yb = np.where(vld[:, None], ls["sram_val"][h_idx, qa], 0)
                else:
                    yb = np.zeros((H, VB), dtype=np.int8)
                ls["k_addr_prev"] = ka
                y_scaled = (yb.astype(np.int64) * ld["v_scale_q"][:, None]).reshape(H * VB)
                return self.hw_bitlinear(y_scaled, ld["out_proj"], 12, self.cfg.act_frac)

            def run_ffn(x_vec: np.ndarray) -> np.ndarray:
                if self.ffn_type == "relu2":
                    u = self.hw_bitlinear(x_vec, ld["w1"], self.cfg.norm_frac, self.cfg.act_frac)
                    r = np.maximum(u, 0)
                    act = q_clip_int24(q_round_shift(r * r, 2 * self.cfg.act_frac - self.cfg.ff_act_frac))
                    if self.subln:
                        act_in = self.hw_rmsnorm(act, ld["n_ff_mid"], self.cfg.ff_act_frac)
                        return self.hw_bitlinear(act_in, ld["w2"], self.cfg.norm_frac, self.cfg.act_frac)
                    return self.hw_bitlinear(act, ld["w2"], self.cfg.ff_act_frac, self.cfg.act_frac)
                ug = self.hw_bitlinear(x_vec, ld["w12"], self.cfg.norm_frac, self.cfg.act_frac)
                d_ff = len(ug) // 2
                su = self.silu_lut.eval_int(ug[:d_ff])
                act = q_clip_int24(q_round_shift(su * ug[d_ff:], 2 * self.cfg.act_frac - self.cfg.ff_act_frac))
                if self.subln:
                    act_in = self.hw_rmsnorm(act, ld["n_ff_mid"], self.cfg.ff_act_frac)
                    return self.hw_bitlinear(act_in, ld["w3"], self.cfg.norm_frac, self.cfg.act_frac)
                return self.hw_bitlinear(act, ld["w3"], self.cfg.ff_act_frac, self.cfg.act_frac)

            if self.arch_mode == "rec_then_par":
                xn = self.hw_rmsnorm(h, ld["n_rec"], self.cfg.act_frac)
                h_mid = q_clip_int24(h + run_conv_mingru(xn))
                xp = self.hw_rmsnorm(h_mid, ld["n_par"], self.cfg.act_frac)
                last_xn = xp
                ao = run_hash_sram(xp)
                ff_o = run_ffn(xp)
                h = q_clip_int24(h_mid + ao + ff_o)
            elif self.arch_mode == "parallel":
                xn = self.hw_rmsnorm(h, ld["n_rec"], self.cfg.act_frac)
                last_xn = xn
                rec_o = run_conv_mingru(xn)
                ao = run_hash_sram(xn)
                ff_o = run_ffn(xn)
                h = q_clip_int24(h + rec_o + ao + ff_o)
            else:
                xn = self.hw_rmsnorm(h, ld["n_rec"], self.cfg.act_frac)
                h = q_clip_int24(h + run_conv_mingru(xn))
                ha = self.hw_rmsnorm(h, ld["n_attn"], self.cfg.act_frac)
                h = q_clip_int24(h + run_hash_sram(ha))
                hf = self.hw_rmsnorm(h, ld["n_ff"], self.cfg.act_frac)
                last_xn = hf
                h = q_clip_int24(h + run_ffn(hf))

        state["t"] = t + 1
        hn = self.hw_rmsnorm(h, self.final_norm, self.cfg.act_frac)
        logits_q = self.hw_bitlinear(hn, self.head, self.cfg.norm_frac, self.cfg.act_frac)
        if self.direct_copy is not None:
            pred_b, hit_m = self.direct_copy.step(token_id, state["copy_sram"])
            raw_g = q_round_shift(last_xn @ self.copy_gate_w.T, self.cfg.norm_frac + self.copy_gate_w_frac - self.cfg.act_frac) + self.copy_gate_b
            alpha_q16 = self.sp_lut.eval_int(q_clip_int16(raw_g))
            alpha_q = q_round_shift(alpha_q16, self.cfg.mingru_frac - self.cfg.act_frac) * hit_m
            logits_q = logits_q.copy()
            for hi in range(self.direct_copy.n_out):
                if hit_m[hi]:
                    logits_q[pred_b[hi]] += alpha_q[hi]
            logits_q = q_clip_int16(logits_q)
        return logits_q

    # -------------------------------------------------------------------------
    # Fixed-Point Softmax Exp Weights (for 8-Level Integer Bit-Tree!)
    # -------------------------------------------------------------------------

    def logits_to_exp_weights(self, logits_q: np.ndarray) -> np.ndarray:
        """Convert Q8.8 logits (..., 256) -> positive integer exp weights (..., 256) via PWL exp LUT."""
        d = logits_q.astype(np.int64) - np.max(logits_q, axis=-1, keepdims=True)
        w = self.exp_lut.eval_int(d)
        return np.maximum(w, 1)  # floor >= 1 ensures strictly positive mass in every subtree!


# =============================================================================
# 4. Zero-Divider FPGA Binary Arithmetic Codec (Encoder + Bit-Exact Decoder!)
# =============================================================================

class FPGABinaryAC:
    """Zero-divider hardware Binary Arithmetic Coder (Witten-Neal-Cleary).

    With state_bits=23, freq_bits=14 (TOTAL_FREQ=16384):
      - range = high - low + 1 <= 2^23 (fits 24 unsigned bits = 25 signed bits)
      - p0_freq in [1, 2^14 - 1] (fits 14 unsigned bits)
      - range * p0_freq fits in ONE single Xilinx DSP48E1 (25x18 signed)!
      - Division by TOTAL_FREQ is just `>> freq_bits` (0 logic!).
      - Decoder needs ZERO dividers: just computes `mid = low + ((range * p0_freq) >> freq_bits) - 1`
        and compares `value <= mid`!
    """

    def __init__(self, state_bits: int = 23, freq_bits: int = 14):
        assert state_bits >= freq_bits + 4, "Need >=4 bits headroom above freq_bits to avoid interval collapse!"
        self.state_bits = state_bits
        self.freq_bits = freq_bits
        self.full = 1 << state_bits
        self.half = 1 << (state_bits - 1)
        self.quarter = 1 << (state_bits - 2)
        self.mask = self.full - 1
        self.total_freq = 1 << freq_bits

    def bit_p0_freq(self, exp_w: np.ndarray, lo: int, step: int) -> int:
        """Exact integer conditional probability P(bit=0 | prefix) in [1, TOTAL_FREQ - 1]."""
        mass_0 = int(np.sum(exp_w[lo : lo + step]))
        mass_1 = int(np.sum(exp_w[lo + step : lo + (step << 1)]))
        mass_tot = mass_0 + mass_1
        p0 = (mass_0 * self.total_freq + (mass_tot >> 1)) // mass_tot
        if p0 < 1:
            return 1
        if p0 >= self.total_freq:
            return self.total_freq - 1
        return int(p0)

    def encode_bits_from_exp_weights(self, raw_bytes: np.ndarray, exp_weights: np.ndarray) -> bytes:
        """Encode L raw bytes given (L, 256) integer exp weights -> compressed payload bytes."""
        low = 0
        high = self.mask
        pending = 0
        out_bytes = bytearray()
        cur_byte = 0
        bit_pos = 0

        half = self.half
        quarter = self.quarter
        three_q = 3 * quarter
        mask = self.mask
        fshift = self.freq_bits
        tf = self.total_freq

        # Precompute cumulative sums for O(1) subtree mass lookup
        L = len(raw_bytes)
        csum = np.zeros((L, 257), dtype=np.int64)
        csum[:, 1:] = np.cumsum(exp_weights, axis=1)

        def emit_bit(b: int):
            nonlocal cur_byte, bit_pos
            cur_byte = (cur_byte << 1) | b
            bit_pos += 1
            if bit_pos == 8:
                out_bytes.append(cur_byte)
                cur_byte = 0
                bit_pos = 0

        for t in range(L):
            byte_val = int(raw_bytes[t])
            row_c = csum[t]
            lo_sym = 0
            for k in range(8):
                step = 1 << (7 - k)
                mid_sym = lo_sym + step
                hi_sym = lo_sym + (step << 1)
                m0 = int(row_c[mid_sym] - row_c[lo_sym])
                mt = int(row_c[hi_sym] - row_c[lo_sym])
                p0 = (m0 * tf + (mt >> 1)) // mt
                if p0 < 1:
                    p0 = 1
                elif p0 >= tf:
                    p0 = tf - 1

                bit = (byte_val >> (7 - k)) & 1
                rng = high - low + 1
                split = low + ((rng * p0) >> fshift) - 1
                if bit == 0:
                    high = split
                else:
                    low = split + 1
                    lo_sym = mid_sym

                while True:
                    if high < half:
                        emit_bit(0)
                        while pending > 0:
                            emit_bit(1)
                            pending -= 1
                    elif low >= half:
                        emit_bit(1)
                        while pending > 0:
                            emit_bit(0)
                            pending -= 1
                        low -= half
                        high -= half
                    elif low >= quarter and high < three_q:
                        pending += 1
                        low -= quarter
                        high -= quarter
                    else:
                        break
                    low = (low << 1) & mask
                    high = ((high << 1) | 1) & mask

        # Flush final state
        pending += 1
        if low < quarter:
            emit_bit(0)
            while pending > 0:
                emit_bit(1)
                pending -= 1
        else:
            emit_bit(1)
            while pending > 0:
                emit_bit(0)
                pending -= 1
        if bit_pos > 0:
            out_bytes.append(cur_byte << (8 - bit_pos))
        return bytes(out_bytes)

    def encode_block_framed(self, raw_bytes: np.ndarray, exp_weights: np.ndarray) -> bytes:
        """Exact on-disk 4-byte header + payload with raw-bailout bit (MSB of header)."""
        n = len(raw_bytes)
        payload = self.encode_bits_from_exp_weights(raw_bytes, exp_weights)
        if len(payload) >= n:
            hdr = struct.pack("<I", (1 << 31) | n)
            return hdr + bytes(raw_bytes)
        hdr = struct.pack("<I", n)
        return hdr + payload

    def decode_block_streaming(self, framed: bytes, model: ZyboFixedPointModel) -> np.ndarray:
        """True autoregressive streaming decode using ONLY the compressed bitstream + fixed-point model!"""
        (hdr,) = struct.unpack("<I", framed[:4])
        is_raw = bool(hdr >> 31)
        n = hdr & 0x7FFFFFFF
        payload = framed[4:]
        if is_raw:
            return np.frombuffer(payload[:n], dtype=np.uint8).copy()

        # Bit reader
        byte_pos = 0
        bit_pos = 0
        plen = len(payload)

        def get_bit() -> int:
            nonlocal byte_pos, bit_pos
            if byte_pos >= plen:
                return 0
            b = (payload[byte_pos] >> (7 - bit_pos)) & 1
            bit_pos += 1
            if bit_pos == 8:
                bit_pos = 0
                byte_pos += 1
            return b

        low = 0
        high = self.mask
        value = 0
        for _ in range(self.state_bits):
            value = (value << 1) | get_bit()

        half = self.half
        quarter = self.quarter
        three_q = 3 * quarter
        mask = self.mask
        fshift = self.freq_bits

        state = model.init_stream_state()
        out = np.empty(n, dtype=np.uint8)
        prev_tok = 256  # BOS

        for t in range(n):
            logits_q = model.step_stream(prev_tok, state)
            exp_w = model.logits_to_exp_weights(logits_q)
            lo_sym = 0
            byte_val = 0
            for k in range(8):
                step = 1 << (7 - k)
                p0 = self.bit_p0_freq(exp_w, lo_sym, step)
                rng = high - low + 1
                split = low + ((rng * p0) >> fshift) - 1
                if value <= split:
                    bit = 0
                    high = split
                else:
                    bit = 1
                    low = split + 1
                    lo_sym += step
                byte_val = (byte_val << 1) | bit

                while True:
                    if high < half:
                        pass
                    elif low >= half:
                        value -= half
                        low -= half
                        high -= half
                    elif low >= quarter and high < three_q:
                        value -= quarter
                        low -= quarter
                        high -= quarter
                    else:
                        break
                    low = (low << 1) & mask
                    high = ((high << 1) | 1) & mask
                    value = ((value << 1) | get_bit()) & mask

            out[t] = byte_val
            prev_tok = byte_val
        return out


# =============================================================================
# 5. Exact Zybo Z7-20 (XC7Z020) Hardware Architecture Auditor
# =============================================================================

def audit_zybo_architecture(arch: str = "2.1M_Zybo_V3_A4") -> dict:
    """Stress-test every BRAM36, LUT6, DSP48, cycle count, and batching claim on Zybo Z7-20 (XC7Z020).

    Supports:
      - `2.1M_Zybo_V3_A4`        (LOCKED V3: d=288, 2L, 8H, d_ff=1104 ReLU^2, A4 INT4, Tied, 2-Way LRU Copy4H, BigramEmb256)
      - `W9_Zybo_2L_Tied_Copy4H` (V2 SwiGLU: d=288, 2L, 8H, d_ff=744 SwiGLU, A5, Tied, 1-Way Copy4H)
      - `W8_Zybo_1L_Tied_Copy4H` (1L alt:    d=408, 1L, 16H, d_ff=936, A5, Tied, 1-Way Copy4H)
      - `2L_Parallel`            (legacy 2L: d=288, 2L, 8H, d_ff=720, A5)
    """
    copy_heads = 0
    copy_ways = 1
    tied_all = False
    bigram_slots = 0
    act_bits = 5
    ffn_type = "swiglu"
    if arch == "2.1M_Zybo_V3_A4":
        d, nl, nh, dff, kb, vb = 288, 2, 8, 1104, 9, 16
        subln, tied_all, copy_heads, copy_ways, bigram_slots = True, True, 4, 2, 256
        act_bits, ffn_type = 4, "relu2"
        bitlinear_ops = []
        for li in range(nl):
            bitlinear_ops += [
                (f"L{li}.rec_k", d, d),
                (f"L{li}.rec_v", d, d),
                (f"L{li}.rec_out", d, d),
                (f"L{li}.qv_fused", nh * kb + nh * vb, d),  # 72+128 = 200 x 288 (100% Tied!)
                (f"L{li}.out_proj", d, nh * vb),            # 288 x 128
                (f"L{li}.w1", dff, d),                      # 1104 x 288 (ReLU^2: single matrix, 46x24 exact!)
                (f"L{li}.w2", d, dff),                      # 288 x 1104 (97.5% exact A4==0 sparsity!)
            ]
        bitlinear_ops.append(("head", 256, d))
        n_norm = nl * (3 * d + dff) + d
        conv_taps = nl * (d // 3) * (3 + 7 + 15)  # 4,800 taps
        mingru_bytes = nl * d * 3                 # 1,728 B
        # Hash SRAM: 8H x 2L x 512 x 16b -> 8 x RAMB18E1 (1024x18b) = 4 RAMB36E1/stream (1-cyc 8H!)
        # 2-Way LRU Copy4H: 4H x 512 x (2x17b=34b) -> 4 x RAMB36E1 (1024x36b -> holds B<=2 streams in SAME 4 tiles!)
        hash_bram_per_stream = 4.0
        copy_bram_b1 = 4
        copy_bram_b2 = 4  # 1024x36b holds 2 streams x 512 slots x 2 ways in 1 cycle!
        copy_bram_per_stream_batched = 2.0
        non_matvec_cyc = 440  # ReLU^2 removes FFN SiLU + gate mult!
    elif arch == "W9_Zybo_2L_Tied_Copy4H":
        d, nl, nh, dff, kb, vb = 288, 2, 8, 744, 9, 16
        subln, tied_all, copy_heads, copy_ways = True, True, 4, 1
        bitlinear_ops = []
        for li in range(nl):
            bitlinear_ops += [
                (f"L{li}.rec_k", d, d),
                (f"L{li}.rec_v", d, d),
                (f"L{li}.rec_out", d, d),
                (f"L{li}.qv_fused", nh * kb + nh * vb, d),
                (f"L{li}.out_proj", d, nh * vb),
                (f"L{li}.w12", 2 * dff, d),
                (f"L{li}.w3", d, dff),
            ]
        bitlinear_ops.append(("head", 256, d))
        n_norm = nl * (3 * d + dff) + d
        conv_taps = nl * (d // 3) * (3 + 7 + 15)
        mingru_bytes = nl * d * 3
        hash_bram_per_stream = 4.0
        copy_bram_b1 = 2
        copy_bram_b2 = 2
        copy_bram_per_stream_batched = 1.0
        non_matvec_cyc = 470
    elif arch == "W8_Zybo_1L_Tied_Copy4H":
        d, nl, nh, dff, kb, vb = 408, 1, 16, 936, 9, 16
        subln, tied_all, copy_heads, copy_ways = True, True, 4, 1
        bitlinear_ops = [
            ("L0.rec_k", d, d),
            ("L0.rec_v", d, d),
            ("L0.rec_out", d, d),
            ("L0.qv_fused", nh * kb + nh * vb, d),
            ("L0.out_proj", d, nh * vb),
            ("L0.w12", 2 * dff, d),
            ("L0.w3", d, dff),
            ("head", 256, d),
        ]
        n_norm = 4 * d + dff
        conv_taps = (d // 3) * (3 + 7 + 15)
        mingru_bytes = d * 3
        hash_bram_per_stream = 4.0
        copy_bram_b1 = 2
        copy_bram_b2 = 2
        copy_bram_per_stream_batched = 1.0
        non_matvec_cyc = 390
    else:
        cfg = PRESETS["2.1M_Zybo"]
        d, nl, nh, dff, kb, vb = cfg["d_model"], cfg["n_layers"], cfg["n_heads"], cfg["d_ff"], cfg["key_bits"], cfg["val_bits"]
        subln = False
        bitlinear_ops = []
        for li in range(nl):
            bitlinear_ops += [
                (f"L{li}.rec_k", d, d),
                (f"L{li}.rec_v", d, d),
                (f"L{li}.rec_out", d, d),
                (f"L{li}.qkv_fused", nh * kb + (nh // 2) * kb + nh * vb, d),
                (f"L{li}.out_proj", d, nh * vb),
                (f"L{li}.w12", 2 * dff, d),
                (f"L{li}.w3", d, dff),
            ]
        bitlinear_ops.append(("head", 256, d))
        n_norm = (nl + 1) * d
        conv_taps = nl * (d // 3) * (3 + 7 + 15)
        mingru_bytes = nl * d * 3
        hash_bram_per_stream = 4.0
        copy_bram_b1 = 0
        copy_bram_b2 = 0
        copy_bram_per_stream_batched = 0.0
        non_matvec_cyc = 450

    total_trits = sum(m * k for _, m, k in bitlinear_ops)
    n_gamma = sum(m for _, m, _ in bitlinear_ops)
    n_bias = nl * (d + nh * kb + (0 if tied_all else (nh // 2) * kb))
    n_conv_w = nl * (d // 3) * (4 + 8 + 16)
    n_conv_b = nl * d
    n_vscale = nl * nh
    n_copy_gate = copy_heads * copy_ways * (d + 1)
    # Row scales for INT6/INT4 embeddings (256 + bigram_slots) * 2B
    n_emb_scales = (256 + bigram_slots)

    scalar_bytes_16b = (n_gamma + n_bias + n_norm + n_conv_w + n_conv_b + n_vscale + n_copy_gate + n_emb_scales) * 2 + d
    scalar_bytes_compact = (
        math.ceil(n_gamma * 12 / 8)
        + (n_bias + n_norm + n_conv_b + n_vscale + n_emb_scales) * 2
        + (n_conv_w + n_copy_gate) * 1  # INT8 conv_w + INT8 copy_gate
        + d * 1
    )

    def _emb_tiles(rows_e: int, bits_e: int) -> int:
        if rows_e == 0:
            return 0
        return math.ceil((rows_e * d * bits_e) / 36864)

    emb_modes = {
        "emb8_bi8": _emb_tiles(256, 8) + _emb_tiles(bigram_slots, 8),
        "emb6_bi6": _emb_tiles(256, 6) + _emb_tiles(bigram_slots, 6),
        "emb6_bi4": _emb_tiles(256, 6) + _emb_tiles(bigram_slots, 4),
        "emb4_bi4": _emb_tiles(256, 4) + _emb_tiles(bigram_slots, 4),
    }
    stream_state_kb_int8 = (conv_taps * 1 + mingru_bytes + d * 4) / 1024.0

    configs = {}
    for label, n_banks, rows, c_bytes in [
        ("360-lane (8x72b)", 8, 24, 3),
        ("720-lane (16x72b)", 16, 24, 6),
    ]:
        c_trits = 5 * c_bytes
        matvec_cyc = sum(math.ceil(m / rows) * math.ceil(k / c_trits) for _, m, k in bitlinear_ops)
        bram_depth = math.ceil(matvec_cyc / 512)
        weight_bram36 = bram_depth * n_banks
        tail_bytes = (bram_depth * 512 - matvec_cyc) * n_banks * 9
        scalar_extra_16b = 0 if tail_bytes >= scalar_bytes_16b else math.ceil((scalar_bytes_16b - tail_bytes) / 4608)
        scalar_extra_compact = 0 if tail_bytes >= scalar_bytes_compact else math.ceil((scalar_bytes_compact - tail_bytes) / 4608)

        lut_bram36 = 1
        io_fifo_bram36 = 2
        b1_state = math.ceil(stream_state_kb_int8 / 4.5)
        b2_state = math.ceil((2 * stream_state_kb_int8) / 4.5)

        bram_summary = {}
        for mname, e_tiles in emb_modes.items():
            b1 = weight_bram36 + scalar_extra_compact + e_tiles + int(hash_bram_per_stream) + copy_bram_b1 + b1_state + lut_bram36 + 1
            b2 = weight_bram36 + scalar_extra_compact + e_tiles + int(2 * hash_bram_per_stream) + copy_bram_b2 + b2_state + lut_bram36 + io_fifo_bram36
            bram_summary[mname] = {"B1": b1, "B2_2x2048B": b2, "fits_B1": b1 <= 140, "fits_B2": b2 <= 140}

        total_cyc_b1 = matvec_cyc + non_matvec_cyc
        kbps_b1 = 150e6 / total_cyc_b1 / 1024.0
        kbps_b2 = 150e6 * 2 / (matvec_cyc + 2 * non_matvec_cyc) / 1024.0

        # A4 (INT4) add/sub lanes are ~20% narrower (~9.5 LUT6/lane vs 12 LUT6/lane for A5 INT5!)
        lut_per_lane = 9.5 if act_bits == 4 else 12.0
        bytes_per_cyc = rows * c_bytes
        lut_unpack = bytes_per_cyc * 32
        lut_mac = int(round(rows * c_trits * lut_per_lane))
        lut_ctrl = (2400 if ffn_type == "relu2" else 3100) + (450 if copy_heads else 0)
        total_lut6 = lut_unpack + lut_mac + lut_ctrl

        configs[label] = {
            "lanes": rows * c_trits,
            "rows_x_trits": f"{rows}x{c_trits}",
            "matvec_cycles": matvec_cyc,
            "total_cycles_b1": total_cyc_b1,
            "pad_pct": round(100.0 * (matvec_cyc * rows * c_trits - total_trits) / total_trits, 2),
            "weight_bram36": weight_bram36,
            "tail_spare_kb": round(tail_bytes / 1024.0, 2),
            "scalar_extra_bram36_compact": scalar_extra_compact,
            "scalar_extra_bram36_16b": scalar_extra_16b,
            "bram36_by_emb_mode": bram_summary,
            "est_lut6": total_lut6,
            "est_lut6_pct": round(100.0 * total_lut6 / 53200.0, 1),
            "kbps_b1_150mhz": round(kbps_b1, 1),
            "kbps_b2_2x2048B_150mhz": round(kbps_b2, 1),
        }

    return {
        "arch": arch,
        "dims": dict(d=d, nl=nl, nh=nh, d_ff=dff, kb=kb, vb=vb, act_bits=act_bits, ffn_type=ffn_type,
                     subln=subln, tied_all=tied_all, copy_heads=copy_heads, copy_ways=copy_ways, bigram_slots=bigram_slots),
        "total_trits": total_trits,
        "emb_plus_bi_bram36": emb_modes,
        "scalar_counts": {
            "gamma": n_gamma, "bias": n_bias, "norm_plus_subln": n_norm,
            "conv_w": n_conv_w, "conv_b": n_conv_b, "v_scale": n_vscale,
            "copy_gate": n_copy_gate, "emb_scales": n_emb_scales,
            "scalar_kb_16b": round(scalar_bytes_16b / 1024.0, 2),
            "scalar_kb_compact": round(scalar_bytes_compact / 1024.0, 2),
        },
        "configs": configs,
    }


# =============================================================================
# 6. Verification Suite: Drift vs FP32, Stream==Block Identity, Lossless Round-Trip
# =============================================================================

def eval_fp32_reference(model: HashFormerV2, raw_blocks: np.ndarray, freq_bits_ref: int = 28):
    """Exact PyTorch FP32 reference: pure CE (bpb), 28-bit C Binary AC, and 14-bit FPGA AC."""
    import torch.nn.functional as F
    from dwn_byte_lut6 import byte_probs_to_bit_probs
    from run_nand_evo import binary_ac_encode_block

    model.eval()
    nb, L = raw_blocks.shape
    x_in = np.empty((nb, L), dtype=np.int64)
    x_in[:, 0] = 256
    x_in[:, 1:] = raw_blocks[:, :-1]

    exp_lut = make_pwl_lut(lambda x: np.exp(x), -16.0, 0.0, 8, 18, 256, "zero", "tableN")
    ac14 = FPGABinaryAC(23, 14)

    tot_bytes_c28 = 0
    tot_bytes_ac14 = 0
    ce_list = []
    hits = []
    with torch.inference_mode():
        for bi in range(nb):
            xt = torch.from_numpy(x_in[bi : bi + 1])
            logits, _, _, lstats = model(xt, exact_sram=True)
            l32 = logits[0].float()
            ce = F.cross_entropy(l32, torch.from_numpy(raw_blocks[bi].astype(np.int64))).item() / math.log(2.0)
            ce_list.append(ce)
            hits.append(np.mean([s["hit_pct"] for s in lstats]))
            probs = torch.softmax(l32, dim=-1).numpy()
            ac_b, _ = binary_ac_encode_block(raw_blocks[bi], byte_probs_to_bit_probs(probs, raw_blocks[bi]))
            tot_bytes_c28 += min(ac_b, L) + 4
            # Also measure same FP32 logits through FPGA 14b AC for apples-to-apples codec isolation
            lq = np.clip(np.rint(l32.numpy() * 256.0), -32768, 32767).astype(np.int64)
            ew = np.maximum(exp_lut.eval_int(lq - np.max(lq, axis=-1, keepdims=True)), 1)
            tot_bytes_ac14 += len(ac14.encode_block_framed(raw_blocks[bi], ew))
    return {
        "ce_bpb": float(np.mean(ce_list)),
        "bpb_c28": tot_bytes_c28 * 8.0 / (nb * L),
        "bpb_fpga14": tot_bytes_ac14 * 8.0 / (nb * L),
        "avg_hit_pct": float(np.mean(hits)),
    }


def eval_fixed_point(fp_model: ZyboFixedPointModel, raw_blocks: np.ndarray) -> dict:
    """Evaluate fixed-point model + FPGA Binary AC over raw_blocks (nb, L)."""
    import torch.nn.functional as F

    ac = FPGABinaryAC(state_bits=fp_model.cfg.ac_state_bits, freq_bits=fp_model.cfg.ac_freq_bits)
    nb, L = raw_blocks.shape
    x_in = np.empty((nb, L), dtype=np.int64)
    x_in[:, 0] = 256
    x_in[:, 1:] = raw_blocks[:, :-1]

    tot_bytes = 0
    ce_list = []
    hits = []
    framed_blocks = []
    for bi in range(nb):
        logits_q, lstats = fp_model.forward_block_logits(x_in[bi])
        l_f = torch.from_numpy(logits_q.astype(np.float32) / float(1 << fp_model.cfg.act_frac))
        ce = F.cross_entropy(l_f, torch.from_numpy(raw_blocks[bi].astype(np.int64))).item() / math.log(2.0)
        ce_list.append(ce)
        hits.append(np.mean([s["hit_pct"] for s in lstats]))
        exp_w = fp_model.logits_to_exp_weights(logits_q)
        framed = ac.encode_block_framed(raw_blocks[bi], exp_w)
        framed_blocks.append(framed)
        tot_bytes += len(framed)
    return {
        "ce_bpb": float(np.mean(ce_list)),
        "bpb": tot_bytes * 8.0 / (nb * L),
        "avg_hit_pct": float(np.mean(hits)),
        "framed_blocks": framed_blocks,
    }


def verify_streaming_and_roundtrip(fp_model: ZyboFixedPointModel, raw_block: np.ndarray, label: str, force_ac: bool = False):
    """Verify:
      1) Strict 1-byte/step streaming logits == vectorized block logits (bit-exact!)
      2) Full autoregressive FPGA Binary AC encode -> decode == original bytes (100% lossless!)
    """
    L = len(raw_block)
    x_in = np.empty(L, dtype=np.int64)
    x_in[0] = 256
    x_in[1:] = raw_block[:-1]

    t0 = time.perf_counter()
    logits_vec, _ = fp_model.forward_block_logits(x_in)
    exp_w = fp_model.logits_to_exp_weights(logits_vec)
    ac = FPGABinaryAC(state_bits=fp_model.cfg.ac_state_bits, freq_bits=fp_model.cfg.ac_freq_bits)
    if force_ac:
        payload = ac.encode_bits_from_exp_weights(raw_block, exp_w)
        framed = struct.pack("<I", L) + payload
    else:
        framed = ac.encode_block_framed(raw_block, exp_w)

    # Check streaming logits match vectorized logits bit-for-bit on first 128 bytes
    st = fp_model.init_stream_state()
    for t in range(min(128, L)):
        l_step = fp_model.step_stream(int(x_in[t]), st)
        if not np.array_equal(l_step, logits_vec[t]):
            diff = int(np.max(np.abs(l_step - logits_vec[t])))
            raise AssertionError(f"[{label}] Stream vs Vectorized mismatch at t={t}, max_diff={diff}!")

    # Full autoregressive decode from compressed bitstream ONLY!
    decoded = ac.decode_block_streaming(framed, fp_model)
    dt = time.perf_counter() - t0
    if not np.array_equal(raw_block, decoded):
        bad = int(np.argmax(raw_block != decoded))
        raise AssertionError(
            f"[{label}] LOSSLESS DECODE FAILED at byte {bad}: orig={raw_block[bad]} dec={decoded[bad]}"
        )
    bpb = len(framed) * 8.0 / L
    is_raw = bool(struct.unpack("<I", framed[:4])[0] >> 31)
    mode = "RAW-BAILOUT" if is_raw else "AC-STREAM"
    print(f"  [PASS] {label} [{mode}]: {L}B -> {len(framed)}B ({bpb:.4f} bpb) | stream==vec bit-exact | 100% lossless ({dt:.2f}s)")
    return {"bytes_in": L, "bytes_out": len(framed), "bpb": round(bpb, 4), "mode": mode}


def verify_2x2048_subblock_roundtrip(fp_model: ZyboFixedPointModel, raw_4k: np.ndarray, label: str, force_ac: bool = False):
    """Verify intra-4KB 2x2048B parallel sub-block framing & 100% lossless autoregressive decode."""
    assert len(raw_4k) == 4096
    ac = FPGABinaryAC(state_bits=fp_model.cfg.ac_state_bits, freq_bits=fp_model.cfg.ac_freq_bits)
    t0 = time.perf_counter()
    framed_halves = []
    for half in (raw_4k[:2048], raw_4k[2048:]):
        x_in = np.empty(2048, dtype=np.int64)
        x_in[0] = 256
        x_in[1:] = half[:-1]
        lq, _ = fp_model.forward_block_logits(x_in)
        ew = fp_model.logits_to_exp_weights(lq)
        if force_ac:
            framed_halves.append(struct.pack("<I", 2048) + ac.encode_bits_from_exp_weights(half, ew))
        else:
            framed_halves.append(ac.encode_block_framed(half, ew))
    dec_halves = [ac.decode_block_streaming(fr, fp_model) for fr in framed_halves]
    decoded = np.concatenate(dec_halves)
    dt = time.perf_counter() - t0
    if not np.array_equal(raw_4k, decoded):
        bad = int(np.argmax(raw_4k != decoded))
        raise AssertionError(f"[{label}] 2x2048B LOSSLESS DECODE FAILED at byte {bad}!")
    tot_out = sum(len(fr) for fr in framed_halves)
    bpb = tot_out * 8.0 / 4096.0
    print(f"  [PASS] {label} [2x2048B]: 4096B -> {tot_out}B ({bpb:.4f} bpb) | 100% lossless ({dt:.2f}s)")
    return {"bytes_in": 4096, "bytes_out": tot_out, "bpb": round(bpb, 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--blocks", type=int, default=4, help="Number of 4 KB blocks per dataset for drift eval")
    ap.add_argument("--roundtrip_len", type=int, default=4096, help="Block length for full streaming round-trip")
    args = ap.parse_args()

    torch.set_num_threads(4)
    print("=" * 80)
    print("1. ZYBO Z7-20 (XC7Z020) ARCHITECTURE & BRAM36 AUDIT: 1L_RecThenPar_SubLN vs Legacy 2L")
    print("=" * 80)
    audits = {}
    for arch_name in ["1L_RecThenPar_SubLN", "2L_Parallel"]:
        au = audit_zybo_architecture(arch_name)
        audits[arch_name] = au
        print(f"\n--- {arch_name} ({au['dims']}) ---")
        print(f"Total trits: {au['total_trits']:,} | conv_taps/stream={au['conv_taps_per_stream']} | minGRU={au['mingru_bytes_per_stream']}B | emb_BRAM36={au['emb_bram36']}")
        print(f"Scalars: {au['scalar_counts']}")
        for cname, info in au["configs"].items():
            print(f"  {cname}: lanes={info['lanes']} ({info['rows_x_trits']}), cyc={info['matvec_cycles']} (pad={info['pad_pct']}%), "
                  f"wBRAM={info['weight_bram36']} (tail={info['tail_spare_kb']}KB, 16b_fit={info['scalars_16b_fit_in_tail']})")
            print(f"    INT8 emb: B1={info['bram36_b1_int8emb']}/140, B2(2x2048B)={info['bram36_b2_2x2048B_int8emb']}/140, Bmax={info['max_batch_int8emb']} | "
                  f"INT6 emb: B1={info['bram36_b1_int6emb']}/140, B2={info['bram36_b2_2x2048B_int6emb']}/140, Bmax={info['max_batch_int6emb']}")
            print(f"    LUT6~{info['est_lut6']:,} ({info['est_lut6_pct']}%) | @150MHz: B1={info['kbps_b1_150mhz']} KB/s, B2(2x2048B)={info['kbps_b2_2x2048B_150mhz']} KB/s, Bmax(INT6)={info['kbps_bmax_int6emb_150mhz']} KB/s")

    print("\n" + "=" * 80)
    print("2. QUANTIZATION DRIFT ON REAL TRAINED SubLN CHECKPOINT (6.7M_2L_SubLN Universal Hard1)")
    print("=" * 80)
    subln_ckpt = "/home/matt/compression/results/HashFormerV2_6.7M_2L_SubLN_A5_Universal_Hard1.pt"
    fp_variants = [
        ("FP_16b_Tail (emb8, conv16, g16, st8, AC14)", FixedPointConfig(emb_bits=8, conv_bits=16, conv_state_bits=8, gamma_bits=16, ac_freq_bits=14)),
        ("FP_Compact_INT8 (emb8, conv8, g12, st8, AC14)", FixedPointConfig(emb_bits=8, conv_bits=8, conv_state_bits=8, gamma_bits=12, ac_freq_bits=14)),
        ("FP_Compact_INT6 (emb6, conv16, g16, st8, AC14)", FixedPointConfig(emb_bits=6, conv_bits=16, conv_state_bits=8, gamma_bits=16, ac_freq_bits=14)),
        ("FP_Compact_INT6_Row (emb6_row, conv16, g16, st8, AC14)", FixedPointConfig(emb_bits=6, emb_per_row=True, conv_bits=16, conv_state_bits=8, gamma_bits=16, ac_freq_bits=14)),
    ]

    drift_results = {}
    if Path(subln_ckpt).exists():
        sd = torch.load(subln_ckpt, map_location="cpu", weights_only=False)
        sd = sd["model"] if isinstance(sd, dict) and "model" in sd else sd
        m_subln = HashFormerV2(**PRESETS["6.7M_2L_SubLN"], act_bits=5)
        m_subln.load_state_dict(sd, strict=True)
        for dname, dpath in [
            ("6.7M_2L_SubLN / dickens", "/home/matt/compression/data/bench_v2/silesia/dickens"),
            ("6.7M_2L_SubLN / samba", "/home/matt/compression/data/bench_v2/silesia/samba"),
        ]:
            if not Path(dpath).exists():
                continue
            raw = np.frombuffer(Path(dpath).read_bytes()[: args.blocks * 4096], dtype=np.uint8).reshape(args.blocks, 4096)
            ref = eval_fp32_reference(m_subln, raw)
            print(
                f"\n[{dname}] ({args.blocks}x4KB) FP32 Baseline: "
                f"CE={ref['ce_bpb']:.4f} | C_AC28={ref['bpb_c28']:.4f} | FPGA_AC14(fp32)={ref['bpb_fpga14']:.4f} bpb "
                f"(hit={ref['avg_hit_pct']:.1f}%)"
            )
            drift_results[dname] = {
                "fp32_ce": round(ref["ce_bpb"], 4),
                "fp32_c28": round(ref["bpb_c28"], 4),
                "fp32_fpga14": round(ref["bpb_fpga14"], 4),
                "variants": {},
            }
            for vname, fcfg in fp_variants:
                fpm = ZyboFixedPointModel(m_subln, fcfg)
                res = eval_fixed_point(fpm, raw)
                d_ce = res["ce_bpb"] - ref["ce_bpb"]
                d_ac = res["bpb"] - ref["bpb_fpga14"]
                d_c28 = res["bpb"] - ref["bpb_c28"]
                print(
                    f"  {vname:54s}: CE={res['ce_bpb']:.4f} ({d_ce:+.4f}) | "
                    f"AC={res['bpb']:.4f} ({d_ac:+.4f} vs fp32+AC14, {d_c28:+.4f} vs C_AC28, hit={res['avg_hit_pct']:.1f}%)"
                )
                drift_results[dname]["variants"][vname] = {
                    "ce_bpb": round(res["ce_bpb"], 4),
                    "ce_drift": round(d_ce, 4),
                    "ac_bpb": round(res["bpb"], 4),
                    "ac_drift_same_codec": round(d_ac, 4),
                    "ac_drift_vs_c28": round(d_c28, 4),
                }

    print("\n" + "=" * 80)
    print("3. BIT-EXACT STREAMING & 100% LOSSLESS ROUND-TRIP (1L_RecThenPar_SubLN + 2x2048B + Trained SubLN)")
    print("=" * 80)
    raw_dickens = np.frombuffer(Path("/home/matt/compression/data/bench_v2/silesia/dickens").read_bytes()[: args.roundtrip_len], dtype=np.uint8)

    # 3a. NEW BASE: 2.1M_Zybo_1L_RecThenPar_SubLN (d=408, 1L, 16H, d_ff=912)
    torch.manual_seed(2026)
    m_recpar = HashFormerRecThenPar(d_model=408, n_layers=1, n_heads=16, d_ff=912, key_bits=9, val_bits=16, act_bits=5)
    zybo_cfg = FixedPointConfig(emb_bits=8, conv_bits=16, conv_state_bits=8, gamma_bits=16, ac_freq_bits=14)
    fpm_recpar = ZyboFixedPointModel(m_recpar, zybo_cfg)
    # Verify PyTorch FP32 vs FixedPoint CE correlation on 2.1M_Zybo_1L_RecThenPar_SubLN!
    x_in_t = np.empty(len(raw_dickens), dtype=np.int64); x_in_t[0] = 256; x_in_t[1:] = raw_dickens[:-1]
    with torch.inference_mode():
        l_ref, _, _, _ = m_recpar(torch.from_numpy(x_in_t[None, :]), exact_sram=True)
    l_hw, _ = fpm_recpar.forward_block_logits(x_in_t)
    corr = float(np.corrcoef(l_ref[0].numpy().ravel(), (l_hw / 256.0).ravel())[0, 1])
    print(f"  [CHECK] 2.1M_Zybo_1L_RecThenPar_SubLN FP32 vs FixedPoint logits corr = {corr:.6f}")
    assert corr > 0.98, f"Unexpectedly low corr={corr}!"

    rt_recpar_4k = verify_streaming_and_roundtrip(fpm_recpar, raw_dickens, "2.1M_Zybo_1L_RecThenPar_SubLN (4096B)", force_ac=True)
    rt_recpar_2x2k = verify_2x2048_subblock_roundtrip(fpm_recpar, raw_dickens, "2.1M_Zybo_1L_RecThenPar_SubLN", force_ac=True)

    # 3b. Real trained 6.7M_2L_SubLN lossless round-trip (both 4KB and 2x2048B!)
    rt_subln_4k = rt_subln_2x2k = None
    if Path(subln_ckpt).exists():
        fpm_subln = ZyboFixedPointModel(m_subln, zybo_cfg)
        rt_subln_4k = verify_streaming_and_roundtrip(fpm_subln, raw_dickens, "Trained 6.7M_2L_SubLN on dickens (4096B)", force_ac=False)
        rt_subln_2x2k = verify_2x2048_subblock_roundtrip(fpm_subln, raw_dickens, "Trained 6.7M_2L_SubLN on dickens", force_ac=False)

    out_path = Path("/home/matt/compression/results/zybo_fpga_golden_results.json")
    out_path.write_text(json.dumps({
        "audits": audits,
        "drift_subln": drift_results,
        "roundtrip": {
            "zybo_1L_RecThenPar_4k": rt_recpar_4k,
            "zybo_1L_RecThenPar_2x2048B": rt_recpar_2x2k,
            "trained_6.7M_2L_SubLN_4k": rt_subln_4k,
            "trained_6.7M_2L_SubLN_2x2048B": rt_subln_2x2k,
        },
    }, indent=2))
    print(f"\nSaved full audit & sim report -> {out_path}")


if __name__ == "__main__":
    main()
