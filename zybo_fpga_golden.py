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

from train_v2_canonical import BitLinearA, HashFormerV2, PRESETS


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
    act_frac: int = 8            # Residual / general activations: Q8.8 (INT16, [-128, +128))
    norm_frac: int = 11          # Post-RMSNorm activations: Q5.11 (INT16, [-16, +16))
    ff_act_frac: int = 7         # SwiGLU act = SiLU(u)*g: Q9.7 (INT16, [-256, +256))
    mingru_frac: int = 16        # MinGRU state h: UQ8.16 (24-bit unsigned, [0, 256))
    gamma_bits: int = 16         # BitLinearA gamma precision: 16 (UQ1.15) or 12 (UQ1.11)
    emb_bits: int = 8            # Byte embedding weight bits: 8 (INT8 + global scale) or 16
    emb_per_row: bool = False    # Per-row INT8 scale vs single global scale for embedding
    conv_bits: int = 8           # MultiScaleCausalConv weight bits: 8 (Q2.6) or 16 (Q4.12)
    conv_state_bits: int = 16    # Conv shift buffer bits: 16 (Q5.11) or 8 (Q4.4)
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


class ZyboFixedPointModel:
    """Bit-exact integer/fixed-point model of HashFormerV2 (supports 2.1M_Zybo and 6.7M)."""

    def __init__(self, torch_model: HashFormerV2, cfg: FixedPointConfig):
        self.cfg = cfg
        self.d_model = torch_model.emb.weight.shape[1]
        self.n_layers = len(torch_model.blocks)
        self.n_heads = torch_model.n_heads
        self.key_bits = torch_model.key_bits
        self.val_bits = torch_model.val_bits
        self.n_tied = self.n_heads // 2
        self.parallel_sub = torch_model.blocks[0].parallel_sub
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
        # Q4.12 signed/unsigned (norm weights in [0.8, 1.9])
        return np.clip(np.rint(w * (1 << 12)), -32768, 32767).astype(np.int64)

    def _quantize_from_torch(self, m: HashFormerV2):
        # 1. Byte Embedding (257 x D)
        emb_f = m.emb.weight.detach().cpu().numpy().astype(np.float64)
        if self.cfg.emb_bits == 8:
            if self.cfg.emb_per_row:
                sc = np.maximum(np.max(np.abs(emb_f), axis=1, keepdims=True), 1e-5) / 127.0
                emb_i8 = np.clip(np.rint(emb_f / sc), -127, 127).astype(np.int64)
                sc_q = np.clip(np.rint(sc.reshape(-1) * (1 << 15)), 1, 65535).astype(np.int64)  # UQ1.15
                # Pre-dequantize into Q8.8 using exact integer shift (matches hardware read + 1 DSP multiply)
                self.emb_q = q_clip_int16(q_round_shift(emb_i8 * sc_q[:, None], 15 - self.cfg.act_frac))
                self.emb_raw_i8 = emb_i8.astype(np.int8)
                self.emb_scale_q = sc_q
            else:
                sc = max(float(np.max(np.abs(emb_f))), 1e-5) / 127.0
                emb_i8 = np.clip(np.rint(emb_f / sc), -127, 127).astype(np.int64)
                sc_q = int(np.clip(round(sc * (1 << 15)), 1, 65535))
                self.emb_q = q_clip_int16(q_round_shift(emb_i8 * sc_q, 15 - self.cfg.act_frac))
                self.emb_raw_i8 = emb_i8.astype(np.int8)
                self.emb_scale_q = sc_q
        else:
            self.emb_q = q_clip_int16(np.rint(emb_f * (1 << self.cfg.act_frac)).astype(np.int64))
            self.emb_raw_i8 = None
            self.emb_scale_q = None

        # 2. Layers
        self.layers = []
        for blk in m.blocks:
            c = blk.dw_conv.c
            convs = []
            for conv_mod, ksz in [(blk.dw_conv.conv4, 4), (blk.dw_conv.conv8, 8), (blk.dw_conv.conv16, 16)]:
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
                "k_untied_proj": self._quant_bitlinear(blk.hash_attn.k_untied_proj),
                "v_proj": self._quant_bitlinear(blk.hash_attn.v_proj),
                "v_scale_q": vs_q,
                "out_proj": self._quant_bitlinear(blk.hash_attn.out_proj),
                "w12": self._quant_bitlinear(blk.w12),
                "w3": self._quant_bitlinear(blk.w3),
            }
            if not self.parallel_sub:
                ld["n_attn"] = self._quant_rmsnorm(blk.n_attn)
                ld["n_ff"] = self._quant_rmsnorm(blk.n_ff)
            self.layers.append(ld)

        # 3. Final norm + Output head
        self.final_norm = self._quant_rmsnorm(m.norm)
        self.head = self._quant_bitlinear(m.head)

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
        # Stage 2: multiply by w_q (Q4.12) -> Q5.11 (shift = 24 - norm_frac)
        out = q_round_shift(x_norm_q12 * w_q, 24 - self.cfg.norm_frac)
        return q_clip_int16(out)

    def hw_bitlinear(self, x_q: np.ndarray, layer: dict, in_frac: int, out_frac: int) -> np.ndarray:
        """Exact W1.58 x A5 (INT5, [-15, +15]) BitLinearA in pure integer arithmetic!

        Hardware datapath:
          1. amax = max_j |x_q[j]| (integer)
          2. xq_j = clamp(round(x_q[j] * 15 / amax), -15, +15) -> 5-bit signed integer!
          3. acc_i = sum_j (w_trit[i, j] * xq_j) -> pure add/sub/skip, ZERO multipliers!
          4. scale = amax / 15 (kept in fixed-point: scale_q = round(amax * 2^12 / 15) in Q?.(in_frac+12))
          5. y_i = acc_i * (gamma_q[i] * scale_q) + bias_q[i]  (1 scalar DSP48 per output row!)
        """
        x = x_q.astype(np.int64)
        amax = np.max(np.abs(x), axis=-1, keepdims=True)  # integer in units of 2^-in_frac
        amax_safe = np.maximum(amax, 1)

        # Quantize x -> INT5 [-15, +15]: exact integer round(x * 15 / amax)
        # Hardware: 1 reciprocal lookup/divider per token (1/amax in Q0.16), then 1 multiply per channel!
        # Using exact integer round-half-away-from-zero:
        num = np.abs(x) * 15 + (amax_safe >> 1)
        xq_abs = np.minimum(num // amax_safe, 15)
        xq = np.where(x >= 0, xq_abs, -xq_abs)
        xq = np.where(amax == 0, 0, xq).astype(np.int32)

        # Zero-multiplier ternary matmul: exact integer accumulation!
        # Using float64 BLAS for speed on CPU: exact for all integer sums < 2^53 (max |acc| <= 15*K <= 21,600!)
        acc = np.rint(xq.astype(np.float64) @ layer["w_trit_f64T"]).astype(np.int64)

        # Scalar row rescaling:
        # Real value = acc * (amax / (15 * 2^in_frac)) * (gamma_q / 2^gamma_frac)
        # Hardware: compute scale_15 = (amax * 43691) >> 16  (since 43691 / 65536 = 1/15 to 16 bits, or <<16 / 15)
        # Keep scale_q in frac = (in_frac + 12): scale_q = round(amax * 4096 / 15)
        scale_q = (amax * 4096 + 7) // 15  # exact fixed-point amax/15 with frac = in_frac + 12
        # Row scale factor: rs = round((gamma_q * scale_q) >> shift_rs) -> 1 DSP48 per row!
        # Combined product: acc * gamma_q * scale_q has frac = gamma_frac + in_frac + 12
        # Want out_frac -> total right shift = gamma_frac + in_frac + 12 - out_frac
        # Do row_scale in Q?.16 first (fits 24-bit DSP48 cleanly):
        # row_scale_q16 has frac = 16 -> shift_rs = gamma_frac + in_frac + 12 - 16
        sh_rs = self.gamma_frac + in_frac + 12 - 16
        row_scale_q16 = q_round_shift(scale_q * layer["gamma_q"], sh_rs)
        y = q_round_shift(acc * row_scale_q16, 16 - out_frac)

        if layer["bias_q"] is not None:
            bias = layer["bias_q"]
            if out_frac != self.cfg.act_frac:
                bias = q_round_shift(bias, self.cfg.act_frac - out_frac)
            y = y + bias
        return q_clip_int16(y)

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
        ku = self.hw_bitlinear(xn_q, layer["k_untied_proj"], self.cfg.norm_frac, self.cfg.act_frac).reshape(L, H - self.n_tied, KB)
        kr = np.concatenate([qr[:, : self.n_tied, :], ku], axis=1)
        vr = self.hw_bitlinear(xn_q, layer["v_proj"], self.cfg.norm_frac, self.cfg.act_frac).reshape(L, H, VB)

        powers = (1 << np.arange(KB, dtype=np.int64))
        q_addr = ((qr >= 0).astype(np.int64) * powers).sum(axis=-1)  # (L, H)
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
        all_stats = []
        for ld in self.layers:
            if self.parallel_sub:
                xn = self.hw_rmsnorm(h, ld["n_rec"], self.cfg.act_frac)
                # Branch 1: MultiScaleCausalConv + SiLU + MinGRU
                cv = self.hw_conv_block(xn, ld)
                hc = q_clip_int16(self.silu_lut.eval_int(cv))
                rk = self.hw_bitlinear(hc, ld["rec_k"], self.cfg.act_frac, self.cfg.act_frac)
                rv = self.hw_bitlinear(hc, ld["rec_v"], self.cfg.act_frac, self.cfg.act_frac)
                h_rec = self.hw_mingru_block(rk, rv)
                rec_o = self.hw_bitlinear(h_rec, ld["rec_out"], self.cfg.act_frac, self.cfg.act_frac)
                # Branch 2: 1R1W Hash SRAM
                ao, st = self.hw_hash_sram_block(xn, ld)
                # Branch 3: SwiGLU FFN
                ug = self.hw_bitlinear(xn, ld["w12"], self.cfg.norm_frac, self.cfg.act_frac)
                d_ff = ug.shape[-1] // 2
                u, g = ug[:, :d_ff], ug[:, d_ff:]
                su = self.silu_lut.eval_int(u)
                act = q_clip_int16(q_round_shift(su * g, 2 * self.cfg.act_frac - self.cfg.ff_act_frac))
                ff_o = self.hw_bitlinear(act, ld["w3"], self.cfg.ff_act_frac, self.cfg.act_frac)
                h = q_clip_int16(h + rec_o + ao + ff_o)
            else:
                xn = self.hw_rmsnorm(h, ld["n_rec"], self.cfg.act_frac)
                cv = self.hw_conv_block(xn, ld)
                hc = q_clip_int16(self.silu_lut.eval_int(cv))
                rk = self.hw_bitlinear(hc, ld["rec_k"], self.cfg.act_frac, self.cfg.act_frac)
                rv = self.hw_bitlinear(hc, ld["rec_v"], self.cfg.act_frac, self.cfg.act_frac)
                h_rec = self.hw_mingru_block(rk, rv)
                h = q_clip_int16(h + self.hw_bitlinear(h_rec, ld["rec_out"], self.cfg.act_frac, self.cfg.act_frac))

                ha = self.hw_rmsnorm(h, ld["n_attn"], self.cfg.act_frac)
                ao, st = self.hw_hash_sram_block(ha, ld)
                h = q_clip_int16(h + ao)

                hf = self.hw_rmsnorm(h, ld["n_ff"], self.cfg.act_frac)
                ug = self.hw_bitlinear(hf, ld["w12"], self.cfg.norm_frac, self.cfg.act_frac)
                d_ff = ug.shape[-1] // 2
                u, g = ug[:, :d_ff], ug[:, d_ff:]
                su = self.silu_lut.eval_int(u)
                act = q_clip_int16(q_round_shift(su * g, 2 * self.cfg.act_frac - self.cfg.ff_act_frac))
                h = q_clip_int16(h + self.hw_bitlinear(act, ld["w3"], self.cfg.ff_act_frac, self.cfg.act_frac))
            all_stats.append(st)

        hn = self.hw_rmsnorm(h, self.final_norm, self.cfg.act_frac)
        logits_q = self.hw_bitlinear(hn, self.head, self.cfg.norm_frac, self.cfg.act_frac)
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
        return {"t": 0, "layers": layer_states}

    def step_stream(self, token_id: int, state: dict) -> np.ndarray:
        """Execute ONE byte step (token_id in 0..256) -> returns logits_q (256,) in Q8.8."""
        t = state["t"]
        h = self.emb_q[token_id].copy()  # (D,)
        H, KB, VB = self.n_heads, self.key_bits, self.val_bits
        powers = (1 << np.arange(KB, dtype=np.int64))
        h_idx = np.arange(H)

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
                return self.hw_bitlinear(h_rec, ld["rec_out"], self.cfg.act_frac, self.cfg.act_frac)

            def run_hash_sram(x_vec: np.ndarray) -> np.ndarray:
                qr = self.hw_bitlinear(x_vec, ld["q_proj"], self.cfg.norm_frac, self.cfg.act_frac).reshape(H, KB)
                ku = self.hw_bitlinear(x_vec, ld["k_untied_proj"], self.cfg.norm_frac, self.cfg.act_frac).reshape(H - self.n_tied, KB)
                kr = np.concatenate([qr[: self.n_tied], ku], axis=0)
                vr = self.hw_bitlinear(x_vec, ld["v_proj"], self.cfg.norm_frac, self.cfg.act_frac).reshape(H, VB)
                qa = ((qr >= 0).astype(np.int64) * powers).sum(axis=-1)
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
                ug = self.hw_bitlinear(x_vec, ld["w12"], self.cfg.norm_frac, self.cfg.act_frac)
                d_ff = len(ug) // 2
                su = self.silu_lut.eval_int(ug[:d_ff])
                act = q_clip_int16(q_round_shift(su * ug[d_ff:], 2 * self.cfg.act_frac - self.cfg.ff_act_frac))
                return self.hw_bitlinear(act, ld["w3"], self.cfg.ff_act_frac, self.cfg.act_frac)

            if self.parallel_sub:
                xn = self.hw_rmsnorm(h, ld["n_rec"], self.cfg.act_frac)
                rec_o = run_conv_mingru(xn)
                ao = run_hash_sram(xn)
                ff_o = run_ffn(xn)
                h = q_clip_int16(h + rec_o + ao + ff_o)
            else:
                xn = self.hw_rmsnorm(h, ld["n_rec"], self.cfg.act_frac)
                h = q_clip_int16(h + run_conv_mingru(xn))
                ha = self.hw_rmsnorm(h, ld["n_attn"], self.cfg.act_frac)
                h = q_clip_int16(h + run_hash_sram(ha))
                hf = self.hw_rmsnorm(h, ld["n_ff"], self.cfg.act_frac)
                h = q_clip_int16(h + run_ffn(hf))

        state["t"] = t + 1
        hn = self.hw_rmsnorm(h, self.final_norm, self.cfg.act_frac)
        return self.hw_bitlinear(hn, self.head, self.cfg.norm_frac, self.cfg.act_frac)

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

def audit_zybo_architecture() -> dict:
    """Stress-test every BRAM36, LUT6, DSP48, cycle count, and batching claim for 2.1M_Zybo."""
    cfg = PRESETS["2.1M_Zybo"]
    d, nl, nh, dff = cfg["d_model"], cfg["n_layers"], cfg["n_heads"], cfg["d_ff"]
    kb, vb = cfg["key_bits"], cfg["val_bits"]

    # Fused BitLinearA matrices per byte step
    bitlinear_ops = []
    for li in range(nl):
        bitlinear_ops += [
            (f"L{li}.rec_k", d, d),
            (f"L{li}.rec_v", d, d),
            (f"L{li}.rec_out", d, d),
            (f"L{li}.qkv_fused", nh * kb + (nh // 2) * kb + nh * vb, d),  # 236 x 288
            (f"L{li}.out_proj", d, nh * vb),                              # 288 x 128
            (f"L{li}.w12", 2 * dff, d),                                   # 1440 x 288
            (f"L{li}.w3", d, dff),                                        # 288 x 720
        ]
    bitlinear_ops.append(("head", 256, d))

    total_trits = sum(m * k for _, m, k in bitlinear_ops)

    # Exact scalar parameter counts
    n_gamma = sum(m for _, m, _ in bitlinear_ops)  # 6,488
    n_bias = nl * (d + nh * kb + (nh // 2) * kb)   # 792
    n_norm = (nl + 1) * d                          # 864
    n_conv_w = nl * (d // 3) * (4 + 8 + 16)        # 5,376
    n_conv_b = nl * d                              # 576
    n_vscale = nl * nh                             # 16
    scalar_bytes_16b = (n_gamma + n_bias + n_norm + n_conv_w + n_conv_b + n_vscale) * 2
    scalar_bytes_compact = (
        math.ceil(n_gamma * 12 / 8)   # gamma UQ1.11 (12b)
        + (n_bias + n_norm + n_conv_b + n_vscale) * 2
        + n_conv_w * 1                # dw_conv weights INT8 (Q2.6)
        + d * 1                       # BOS embedding row (INT8)
    )

    # Evaluate two concrete rolled configurations using full 72-bit (9B) RAMB36E1 words
    configs = {}
    for label, n_banks, rows, c_bytes in [
        ("360-lane (8x72b)", 8, 24, 3),
        ("720-lane (16x72b)", 16, 24, 6),
    ]:
        c_trits = 5 * c_bytes
        matvec_cyc = sum(math.ceil(m / rows) * math.ceil(k / c_trits) for _, m, k in bitlinear_ops)
        bram_depth = math.ceil(matvec_cyc / 512)
        weight_bram36 = bram_depth * n_banks
        tail_words = (bram_depth * 512 - matvec_cyc) * n_banks
        tail_bytes = tail_words * 9  # 9 bytes per 72-bit word
        scalars_in_tail = tail_bytes >= scalar_bytes_compact

        # Non-weight BRAM36 for B=1:
        # - Byte embedding 256 x 288 INT8 = 73,728 B = EXACTLY 16.00 RAMB36E1 (BOS row in scalar tail!)
        # - Hash SRAM: 16 heads x 512 x 16b = 16 KB -> 8 RAMB36E1 (1 RAMB18E1/head for 1-cycle parallel 8H)
        #   OR 4 RAMB36E1 if 2 heads share a 1024x36b bank (1-cycle 8H across L0/L1 since L0 and L1 never run simultaneously!)
        #   WAIT: L0 and L1 NEVER execute simultaneously in a rolled 2-layer engine!
        #   So Layer 0 and Layer 1 Hash SRAMs can SHARE the SAME 8 RAMB36E1 (2048x18b -> 4 banks of 512x17b per RAMB36E1 = 2 layers x 2 streams)!
        # - Conv shift buffers + MinGRU 24b state + working activations (B=1):
        #   Conv shift: 2 * 96 * (3+7+15) = 4,800 vals (9.6 KB @ INT16 or 4.8 KB @ INT8)
        #   MinGRU 24b: 2 * 288 * 3 = 1,728 B; Working buffers (x, xn, hc, u/g, logits): ~6 KB -> 4 RAMB36E1 @ INT16 (3 @ INT8)
        emb_bram36 = 16
        scalar_extra_bram36 = 0 if scalars_in_tail else math.ceil(scalar_bytes_compact / 4608)
        # Per-stream state BRAM36 (sharing L0/L1 banks in 2048x18b RAMB36E1):
        # 1 stream needs 8 heads x 2 layers x 512 x 17b -> 8 RAMB18E1 = 4 RAMB36E1!
        # Wait: for 8 heads in parallel in 1 cycle, you need 8 independent ports -> 8 RAMB18E1 = 4 RAMB36E1 (each RAMB36E1 = 2x RAMB18E1, each RAMB18E1 = 1024x18b holds BOTH L0 and L1 for 1 head!)
        hash_bram36_b1 = 4   # 8 x RAMB18E1 (1024x18b = L0 + L1 per head, 1-cycle 8-head parallel!)
        state_bram36_b1 = 4  # Conv shift + MinGRU 24b + working buffers + 4KB I/O FIFO
        lut_bram36 = 1       # PWL LUTs (SiLU, Sigmoid, Softplus, Exp, Rsqrt)
        total_b1 = weight_bram36 + scalar_extra_bram36 + emb_bram36 + hash_bram36_b1 + state_bram36_b1 + lut_bram36

        # Max on-chip batch size B_max (strictly <= 140 RAMB36E1, zero DDR3!):
        # Fixed BRAM = weight + scalar_extra + emb + lut + 2 (shared FIFOs/AC)
        fixed_bram = weight_bram36 + scalar_extra_bram36 + emb_bram36 + lut_bram36 + 2
        avail_for_streams = 140 - fixed_bram
        # Each stream needs:
        # - Hash SRAM: 4 RAMB36E1 (8x 1024x18b holds L0+L1 for 1 stream; 8x 2048x18b = 8 RAMB36E1 holds 2 streams -> 4.0 RAMB36E1/stream!)
        # - Conv shift (INT8 = 4.8 KB) + MinGRU 24b (1.7 KB) + residual/working (2.3 KB) = 8.8 KB = 2.0 RAMB36E1/stream!
        # Total = 6.0 RAMB36E1/stream (or 7.0 @ INT16 conv shift)
        b_max_int8_conv = avail_for_streams // 6
        b_max_int16_conv = avail_for_streams // 7

        # Non-matvec overhead per byte (~450 cycles for RMSNorm, Conv, MinGRU, Softmax, Bit-Tree AC)
        total_cyc_b1 = matvec_cyc + 450
        kbps_b1_150 = 150e6 / total_cyc_b1 / 1024.0
        # Batched throughput (weight reads shared across B streams; non-matvec scales with B, partially overlapped)
        kbps_bmax_150 = 150e6 * b_max_int8_conv / (matvec_cyc + 450 * b_max_int8_conv) / 1024.0

        # Realistic LUT6 estimate on XC7Z020 (53,200 LUT6s)
        bytes_per_cyc = rows * c_bytes
        lut_unpack = bytes_per_cyc * 32          # ~32 LUT6s per 256x10b base-3 byte ROM
        lut_mac = rows * c_trits * 12            # ~12 LUT6s per INT5 ternary add/sub lane
        lut_ctrl_misc = 3200                     # FSM, RMSNorm, Conv, MinGRU, Softmax, Binary AC, AXI
        total_lut6 = lut_unpack + lut_mac + lut_ctrl_misc

        configs[label] = {
            "lanes": rows * c_trits,
            "rows_x_trits": f"{rows}x{c_trits}",
            "matvec_cycles": matvec_cyc,
            "total_cycles_b1": total_cyc_b1,
            "pad_pct": round(100.0 * (matvec_cyc * rows * c_trits - total_trits) / total_trits, 2),
            "weight_bram36": weight_bram36,
            "tail_spare_kb": round(tail_bytes / 1024.0, 2),
            "scalars_fit_in_tail": scalars_in_tail,
            "total_bram36_b1": total_b1,
            "free_bram36_b1": 140 - total_b1,
            "max_onchip_batch_int8conv": b_max_int8_conv,
            "max_onchip_batch_int16conv": b_max_int16_conv,
            "est_lut6": total_lut6,
            "est_lut6_pct": round(100.0 * total_lut6 / 53200.0, 1),
            "kbps_b1_150mhz": round(kbps_b1_150, 1),
            "kbps_bmax_150mhz": round(kbps_bmax_150, 1),
        }

    return {
        "total_trits": total_trits,
        "scalar_counts": {
            "gamma": n_gamma, "bias": n_bias, "norm": n_norm,
            "conv_w": n_conv_w, "conv_b": n_conv_b, "v_scale": n_vscale,
            "scalar_kb_int16": round(scalar_bytes_16b / 1024.0, 2),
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--blocks", type=int, default=4, help="Number of 4 KB blocks per dataset for drift eval")
    ap.add_argument("--roundtrip_len", type=int, default=4096, help="Block length for full streaming round-trip")
    args = ap.parse_args()

    torch.set_num_threads(4)
    print("=" * 80)
    print("1. ZYBO Z7-20 (XC7Z020) ARCHITECTURE & BRAM36 AUDIT (2.1M_Zybo)")
    print("=" * 80)
    audit = audit_zybo_architecture()
    print(f"Total BitLinearA trits: {audit['total_trits']:,}")
    print(f"Scalar params: {audit['scalar_counts']}")
    for name, info in audit["configs"].items():
        print(f"  {name}:")
        for k, v in info.items():
            print(f"    {k:28s}: {v}")

    print("\n" + "=" * 80)
    print("2. QUANTIZATION DRIFT SWEEP ON REAL TRAINED HashFormerV2 CHECKPOINTS")
    print("=" * 80)
    tests = [
        ("6.7M_prose / dickens", "/home/matt/compression/results/specialists/specialist_6.7M_prose.pt",
         "/home/matt/compression/data/bench_v2/silesia/dickens"),
        ("6.7M_code / samba", "/home/matt/compression/results/specialists/specialist_6.7M_code.pt",
         "/home/matt/compression/data/bench_v2/silesia/samba"),
    ]
    fp_variants = [
        ("FP_High (emb8, conv16, g16, AC14)", FixedPointConfig(emb_bits=8, conv_bits=16, conv_state_bits=16, gamma_bits=16, ac_freq_bits=14)),
        ("FP_Compact (emb8, conv8, g12, AC14)", FixedPointConfig(emb_bits=8, conv_bits=8, conv_state_bits=8, gamma_bits=12, ac_freq_bits=14)),
        ("FP_Compact_AC16 (emb8, conv8, g12, AC16)", FixedPointConfig(emb_bits=8, conv_bits=8, conv_state_bits=8, gamma_bits=12, ac_freq_bits=16)),
        ("FP_Conv16_g12 (emb8, conv16, st8, g12, AC14)", FixedPointConfig(emb_bits=8, conv_bits=16, conv_state_bits=8, gamma_bits=12, ac_freq_bits=14)),
    ]

    drift_results = {}
    for tname, ckpt_path, data_path in tests:
        if not Path(ckpt_path).exists() or not Path(data_path).exists():
            continue
        sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        m = HashFormerV2(**PRESETS["6.7M"], act_bits=5)
        m.load_state_dict(sd, strict=True)
        raw = np.frombuffer(Path(data_path).read_bytes()[: args.blocks * 4096], dtype=np.uint8).reshape(args.blocks, 4096)

        ref = eval_fp32_reference(m, raw)
        print(
            f"\n[{tname}] ({args.blocks}x4KB) FP32 Baseline: "
            f"CE={ref['ce_bpb']:.4f} | C_AC28={ref['bpb_c28']:.4f} | FPGA_AC14(fp32)={ref['bpb_fpga14']:.4f} bpb "
            f"(hit={ref['avg_hit_pct']:.1f}%)"
        )
        drift_results[tname] = {
            "fp32_ce": round(ref["ce_bpb"], 4),
            "fp32_c28": round(ref["bpb_c28"], 4),
            "fp32_fpga14": round(ref["bpb_fpga14"], 4),
            "variants": {},
        }
        for vname, fcfg in fp_variants:
            fpm = ZyboFixedPointModel(m, fcfg)
            res = eval_fixed_point(fpm, raw)
            d_ce = res["ce_bpb"] - ref["ce_bpb"]
            d_ac = res["bpb"] - ref["bpb_fpga14"]
            d_c28 = res["bpb"] - ref["bpb_c28"]
            print(
                f"  {vname:46s}: CE={res['ce_bpb']:.4f} ({d_ce:+.4f}) | "
                f"AC={res['bpb']:.4f} ({d_ac:+.4f} vs fp32+AC14, {d_c28:+.4f} vs C_AC28, hit={res['avg_hit_pct']:.1f}%)"
            )
            drift_results[tname]["variants"][vname] = {
                "ce_bpb": round(res["ce_bpb"], 4),
                "ce_drift": round(d_ce, 4),
                "ac_bpb": round(res["bpb"], 4),
                "ac_drift_same_codec": round(d_ac, 4),
                "ac_drift_vs_c28": round(d_c28, 4),
            }

    print("\n" + "=" * 80)
    print("3. BIT-EXACT STREAMING & 100% LOSSLESS ROUND-TRIP VERIFICATION")
    print("=" * 80)
    # 3a. 2.1M_Zybo (parallel_sub=True!) full 4 KB block round-trip on real Silesia dickens bytes
    torch.manual_seed(123)
    m_zybo = HashFormerV2(**PRESETS["2.1M_Zybo"], act_bits=5)
    zybo_cfg = FixedPointConfig(emb_bits=8, conv_bits=8, conv_state_bits=8, gamma_bits=12, ac_freq_bits=14)
    fpm_zybo = ZyboFixedPointModel(m_zybo, zybo_cfg)
    raw_dickens = np.frombuffer(Path("/home/matt/compression/data/bench_v2/silesia/dickens").read_bytes()[: args.roundtrip_len], dtype=np.uint8)
    # Test BOTH raw-bailout framing AND forced-AC full 4KB autoregressive decode on 2.1M_Zybo!
    rt_zybo_bail = verify_streaming_and_roundtrip(fpm_zybo, raw_dickens, "2.1M_Zybo (parallel_sub=True) bailout check", force_ac=False)
    rt_zybo_ac = verify_streaming_and_roundtrip(fpm_zybo, raw_dickens, "2.1M_Zybo (parallel_sub=True) forced AC stream", force_ac=True)

    # 3b. Real trained 6.7M_prose full 4 KB lossless encode -> decode (real AC compression ~2.84 bpb!)
    sd_prose = torch.load("/home/matt/compression/results/specialists/specialist_6.7M_prose.pt", map_location="cpu", weights_only=False)
    m_prose = HashFormerV2(**PRESETS["6.7M"], act_bits=5)
    m_prose.load_state_dict(sd_prose, strict=True)
    fpm_prose = ZyboFixedPointModel(m_prose, zybo_cfg)
    rt_prose = verify_streaming_and_roundtrip(fpm_prose, raw_dickens, "Trained 6.7M_prose on dickens (real AC)", force_ac=False)

    out_path = Path("/home/matt/compression/results/zybo_fpga_golden_results.json")
    out_path.write_text(json.dumps({
        "audit": audit,
        "drift": drift_results,
        "roundtrip": {"zybo_bailout": rt_zybo_bail, "zybo_forced_ac": rt_zybo_ac, "trained_prose": rt_prose},
    }, indent=2))
    print(f"\nSaved full audit & sim report -> {out_path}")


if __name__ == "__main__":
    main()
