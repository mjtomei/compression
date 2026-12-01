#!/usr/bin/env python3
"""Hardware-Native Architecture Upgrades Sweep on top of 1L_RecThenPar_SubLN (L=512, HardFromStep1).

Tests 9 iso-param (~6.7M) arms head-to-head with bit-exact O(1) 1-Slot evaluation across
5 block sizes (4096 B, 2048 B, 1024 B, 512 B, 256 B):
  01_Base_1L_RecPar_L512      : Canonical 1L_RecThenPar_SubLN (d=744, 32H, d_ff=1632, SwiGLU, 32 KB)
  02_FullSubLN_OutProj        : + SubLN (RMSNorm) right before hash_attn.out_proj (0 extra hops)
  03_DirectByteCopy_4H_4KB    : + 4 exact n-gram (2/3/4/6B) tagged direct byte-copy tables (4.25 KB SRAM, 0 extra hops, 0 STE gap)
  04_ReLU2_FFN_1.5xWide       : SwiGLU -> ReLU^2 + SubLN (1.5x wider d_ff=2448, 0 SiLU LUT, ~85% A5==0 sparsity)
  05_Conv4Scale_Gated_Skip    : 4-scale gated depthwise conv k={2,4,8,16} + direct byte-embed skip to Stage 2
  06_100PctTiedKeys_IsoParam  : 100% tied k==q (removes k_untied_proj, reinvests ROM into d_ff=1680)
  07_2Way_RecencySRAM_32KB    : Iso-SRAM 16H x 2-Way recency SRAM (last-2 writes/bucket in 1 cycle)
  08_2L_RecThenPar_4Stage     : Iso-param 2L RecThenPar (d=528, 2L, 16H, d_ff=1152, 4 stages)
  09_Combo_1L_Upgraded_MultiL : FullSubLN + DirectByteCopy_4H + Conv4Scale + Multi-L {256, 512, 1024}
"""
import ctypes
import gc
import json
import math
import os
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)).to(x.dtype) * self.w


def ste_pm1(x: torch.Tensor) -> torch.Tensor:
    y = torch.where(x >= 0.0, torch.ones_like(x), -torch.ones_like(x))
    return y + (torch.tanh(x) - torch.tanh(x).detach())


def parallel_mingru_scan(k_raw: torch.Tensor, v_raw: torch.Tensor) -> torch.Tensor:
    """Exact log-space parallel MinGRU recurrence: h_t = (1 - z_t) h_{t-1} + z_t * softplus(v_t)."""
    log_a = F.logsigmoid(-k_raw.float())
    log_z = F.logsigmoid(k_raw.float())
    log_v = torch.log(F.softplus(v_raw.float()) + 1e-4)
    a_star = torch.cumsum(log_a, dim=1)
    log_h0_plus = log_z + log_v - a_star
    m = torch.cummax(log_h0_plus, dim=1).values
    log_h = a_star + m + torch.log(torch.cumsum(torch.exp(log_h0_plus - m), dim=1).clamp_min(1e-30))
    return torch.exp(log_h).to(k_raw.dtype)


class MultiScaleCausalConv(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        assert d_model % 3 == 0
        self.c = d_model // 3
        self.c4  = nn.Conv1d(self.c, self.c, kernel_size=4,  padding=3,  groups=self.c)
        self.c8  = nn.Conv1d(self.c, self.c, kernel_size=8,  padding=7,  groups=self.c)
        self.c16 = nn.Conv1d(self.c, self.c, kernel_size=16, padding=15, groups=self.c)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        L = x.shape[1]
        xt = x.transpose(1, 2)
        c = self.c
        return torch.cat([
            self.c4(xt[:, 0:c])[..., :L],
            self.c8(xt[:, c:2*c])[..., :L],
            self.c16(xt[:, 2*c:3*c])[..., :L],
        ], dim=1).transpose(1, 2)


class BitLinearA(nn.Linear):
    """Exact BitNet b1.58 Ternary {-1, 0, +1} x Symmetric Per-Token `act_bits` Linear Layer."""
    def __init__(self, in_features: int, out_features: int, bias: bool = False, act_bits: int = 5):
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

WORK_DIR = Path("/home/matt/compression")
DATA_DIR = WORK_DIR / "data" / "_arch_tmp"
RESULTS_PATH = WORK_DIR / "results" / "legion_arch_upgrades_sweep_results.json"

HAS_BF16 = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8
AMP_DTYPE = torch.bfloat16 if HAS_BF16 else torch.float16
USE_COMPILE = HAS_BF16

# ---------------------------------------------------------------------------
# Fast C helper for exact tagged 4-head Direct-Byte-Copy SRAM (0 STE gap!)
# ---------------------------------------------------------------------------
_COPY_C_SRC = r"""
#include <stdint.h>
#include <string.h>

static inline uint32_t mix32(uint32_t h, uint32_t x) {
    h ^= x + 0x9e3779b9u + (h << 6) + (h >> 2);
    return h;
}

void exact_byte_copy_lookup(
    const int64_t *x_in,     // [B, L], values in 0..256 (256=BOS)
    int32_t B, int32_t L,
    const int32_t *ngrams,   // [H], e.g. {2, 3, 4, 6}
    int32_t H,
    int32_t key_bits,        // e.g. 9 -> 512 slots
    int64_t *out_byte,       // [B, L, H], 0..255
    uint8_t *out_hit         // [B, L, H], 0 or 1
) {
    const int32_t n_slots = 1 << key_bits;
    const uint32_t addr_mask = (uint32_t)(n_slots - 1);
    uint8_t tbl_byte[4096];
    uint8_t tbl_tag[4096];
    uint8_t tbl_vld[4096];

    for (int32_t b = 0; b < B; ++b) {
        const int64_t *xb = x_in + (int64_t)b * L;
        for (int32_t hi = 0; hi < H; ++hi) {
            const int32_t ng = ngrams[hi];
            const uint32_t seed = 0x243f6a88u ^ ((uint32_t)hi * 0x85ebca6bu);
            memset(tbl_vld, 0, (size_t)n_slots);
            int32_t prev_addr = -1;
            uint8_t prev_tag = 0;

            for (int32_t t = 0; t < L; ++t) {
                const int64_t cur = xb[t];
                // 1. Causal write: record byte `cur` (= raw_byte[t-1]) under context hash from t-1!
                if (t >= 1 && prev_addr >= 0 && cur >= 0 && cur < 256) {
                    tbl_byte[prev_addr] = (uint8_t)cur;
                    tbl_tag[prev_addr] = prev_tag;
                    tbl_vld[prev_addr] = 1;
                }

                // 2. Compute current n-gram hash + 8-bit verification tag over x_in[t-ng+1 .. t]
                int64_t out_idx = ((int64_t)b * L + t) * H + hi;
                if (t >= ng) {
                    uint32_t h1 = seed;
                    uint32_t h2 = seed ^ 0x9e3779b9u;
                    for (int32_t k = 0; k < ng; ++k) {
                        uint32_t v = (uint32_t)(xb[t - k] & 0x1FF);
                        h1 = mix32(h1, v);
                        h2 = mix32(h2, v ^ (uint32_t)(k * 37 + 13));
                    }
                    int32_t addr = (int32_t)(h1 & addr_mask);
                    uint8_t tag = (uint8_t)((h2 >> 8) & 0xFFu);

                    // 3. Read table (write-before-read already happened above!)
                    if (tbl_vld[addr] && tbl_tag[addr] == tag) {
                        out_byte[out_idx] = (int64_t)tbl_byte[addr];
                        out_hit[out_idx] = 1;
                    } else {
                        out_byte[out_idx] = 0;
                        out_hit[out_idx] = 0;
                    }
                    prev_addr = addr;
                    prev_tag = tag;
                } else {
                    out_byte[out_idx] = 0;
                    out_hit[out_idx] = 0;
                    prev_addr = -1;
                }
            }
        }
    }
}
"""

_COPY_LIB = None

def get_copy_lib():
    global _COPY_LIB
    if _COPY_LIB is not None:
        return _COPY_LIB
    so_path = Path(tempfile.gettempdir()) / "libexact_byte_copy.so"
    if not so_path.exists():
        c_path = Path(tempfile.gettempdir()) / "exact_byte_copy.c"
        c_path.write_text(_COPY_C_SRC)
        subprocess.run(["gcc", "-O3", "-shared", "-fPIC", str(c_path), "-o", str(so_path)], check=True)
    lib = ctypes.CDLL(str(so_path))
    lib.exact_byte_copy_lookup.argtypes = [
        ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_void_p, ctypes.c_void_p,
    ]
    _COPY_LIB = lib
    return lib


def compute_exact_byte_copy(x_in: torch.Tensor, ngrams=(2, 3, 4, 6), key_bits: int = 9):
    """Exact O(1) causal tagged byte-copy lookup — 100% identical in train & inference!"""
    lib = get_copy_lib()
    B, L = x_in.shape
    H = len(ngrams)
    x_np = np.ascontiguousarray(x_in.detach().cpu().numpy(), dtype=np.int64)
    ng_np = np.ascontiguousarray(ngrams, dtype=np.int32)
    out_b = np.empty((B, L, H), dtype=np.int64)
    out_h = np.empty((B, L, H), dtype=np.uint8)
    lib.exact_byte_copy_lookup(
        x_np.ctypes.data, B, L, ng_np.ctypes.data, H, key_bits,
        out_b.ctypes.data, out_h.ctypes.data,
    )
    return (
        torch.from_numpy(out_b).to(x_in.device, non_blocking=True),
        torch.from_numpy(out_h).to(x_in.device, dtype=torch.float32, non_blocking=True),
    )


# ---------------------------------------------------------------------------
# Upgraded Hardware-Native Building Blocks
# ---------------------------------------------------------------------------
class Conv4ScaleGated(nn.Module):
    """4-scale depthwise causal Conv (k=2,4,8,16) with SiLU gating — 0 extra serial hops."""
    def __init__(self, d_model: int):
        super().__init__()
        assert d_model % 4 == 0
        self.c = d_model // 4
        self.c2  = nn.Conv1d(self.c, self.c, kernel_size=2,  padding=1,  groups=self.c)
        self.c4  = nn.Conv1d(self.c, self.c, kernel_size=4,  padding=3,  groups=self.c)
        self.c8  = nn.Conv1d(self.c, self.c, kernel_size=8,  padding=7,  groups=self.c)
        self.c16 = nn.Conv1d(self.c, self.c, kernel_size=16, padding=15, groups=self.c)
        self.gate = BitLinearA(d_model, d_model, bias=True, act_bits=5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        L = x.shape[1]
        xt = x.transpose(1, 2)
        c = self.c
        y = torch.cat([
            self.c2(xt[:, 0:c])[..., :L],
            self.c4(xt[:, c:2*c])[..., :L],
            self.c8(xt[:, 2*c:3*c])[..., :L],
            self.c16(xt[:, 3*c:4*c])[..., :L],
        ], dim=1).transpose(1, 2)
        return F.silu(y) * torch.sigmoid(self.gate(x))


class HashAttnUpgraded(nn.Module):
    """Supports:
      - subln_out: RMSNorm right before out_proj
      - tied_all: 100% tied k == q (removes k_untied_proj completely!)
      - n_ways: 1 (standard 1-slot) or 2 (2-way recency SRAM: reads last-2 writes per bucket!)
    """
    def __init__(self, d_model: int, n_heads: int, key_bits: int = 9, val_bits: int = 16,
                 act_bits: int = 5, subln_out: bool = False, tied_all: bool = False, n_ways: int = 1):
        super().__init__()
        self.d_model, self.n_heads, self.key_bits, self.val_bits = d_model, n_heads, key_bits, val_bits
        self.subln_out, self.tied_all, self.n_ways = subln_out, tied_all, n_ways
        self.n_tied = n_heads if tied_all else (n_heads // 2)
        self.q_proj = BitLinearA(d_model, n_heads * key_bits, bias=True, act_bits=act_bits)
        if not tied_all:
            self.k_untied_proj = BitLinearA(d_model, (n_heads - self.n_tied) * key_bits, bias=True, act_bits=act_bits)
        self.v_proj = BitLinearA(d_model, n_heads * val_bits, bias=False, act_bits=act_bits)
        self.v_scale = nn.Parameter(torch.full((1, 1, n_heads, 1), 0.35))
        if n_ways == 2:
            self.v_scale2 = nn.Parameter(torch.full((1, 1, n_heads, 1), 0.20))
        out_in = n_heads * val_bits * n_ways
        if subln_out:
            self.n_out_mid = RMSNorm(out_in)
        self.out_proj = BitLinearA(out_in, d_model, bias=False, act_bits=act_bits)

    def _encode(self, x: torch.Tensor, hard_keys: bool = True):
        B, L, _ = x.shape
        qr = self.q_proj(x).reshape(B, L, self.n_heads, self.key_bits)
        if self.tied_all:
            kr = qr
            bal = 2.0 * torch.tanh(qr.float()).mean(dim=(0, 1)).pow(2).mean()
        else:
            ku = self.k_untied_proj(x).reshape(B, L, self.n_heads - self.n_tied, self.key_bits)
            kr = torch.cat([qr[:, :, : self.n_tied, :], ku], dim=2)
            bal = torch.tanh(kr.float()).mean(dim=(0, 1)).pow(2).mean() + torch.tanh(qr.float()).mean(dim=(0, 1)).pow(2).mean()
        vr = self.v_proj(x).reshape(B, L, self.n_heads, self.val_bits)
        q = ste_pm1(qr) if hard_keys else torch.tanh(qr)
        k = ste_pm1(kr) if hard_keys else torch.tanh(kr)
        v = ste_pm1(vr)
        return q, k, v, bal

    def _out(self, y_cat: torch.Tensor) -> torch.Tensor:
        if self.subln_out:
            y_cat = self.n_out_mid(y_cat)
        return self.out_proj(y_cat)

    def forward_train(self, x: torch.Tensor, tau, null_thresh, hard_keys: bool = True, hard_select: bool = True):
        B, L, _ = x.shape
        q, k, v, bal = self._encode(x, hard_keys=hard_keys)
        q_h = q.permute(0, 2, 1, 3)
        k_shift = torch.zeros_like(k); k_shift[:, 1:] = k[:, :-1]
        k_h = k_shift.permute(0, 2, 1, 3)
        v_h = v.permute(0, 2, 1, 3)

        sim = torch.matmul(q_h.to(AMP_DTYPE), k_h.to(AMP_DTYPE).transpose(-2, -1)).float()
        pos = torch.arange(L, device=x.device, dtype=torch.float32)
        recency = 1.20 * (pos / max(1, L - 1))
        scores = (sim + recency[None, None, None, :]) / tau

        s_idx = torch.arange(L, device=x.device)[None, :]
        t_idx = torch.arange(L, device=x.device)[:, None]
        scores = scores.masked_fill(((s_idx == 0) | (s_idx > t_idx))[None, None, :, :], float("-inf"))
        nl_val = null_thresh / tau
        if not isinstance(nl_val, torch.Tensor):
            nl_val = torch.tensor(nl_val, device=x.device, dtype=torch.float32)
        null_logit = nl_val.to(torch.float32).reshape(1, 1, 1, 1).expand(B, self.n_heads, L, 1)

        cat1 = torch.cat([scores, null_logit], dim=-1)
        a1_soft = torch.softmax(cat1, dim=-1)
        if hard_select:
            idx1 = cat1.argmax(dim=-1, keepdim=True)
            a1_hard = torch.zeros_like(a1_soft).scatter_(-1, idx1, 1.0)
            a1 = a1_hard + (a1_soft - a1_soft.detach())
        else:
            a1 = a1_soft
            idx1 = cat1.argmax(dim=-1, keepdim=True)
        y1 = torch.matmul(a1[..., :L].to(v.dtype), v_h) * self.v_scale.permute(0, 2, 1, 3).to(v.dtype)

        if self.n_ways == 1:
            return self._out(y1.transpose(1, 2).reshape(B, L, self.n_heads * self.val_bits)), bal

        # Way 2: mask out Way-1 winning key position (if not null) to retrieve 2nd-most-recent match!
        mask1 = torch.zeros_like(cat1, dtype=torch.bool).scatter_(-1, idx1, True)[..., :L]
        scores2 = scores.masked_fill(mask1, float("-inf"))
        cat2 = torch.cat([scores2, null_logit], dim=-1)
        a2_soft = torch.softmax(cat2, dim=-1)
        if hard_select:
            idx2 = cat2.argmax(dim=-1, keepdim=True)
            a2_hard = torch.zeros_like(a2_soft).scatter_(-1, idx2, 1.0)
            a2 = a2_hard + (a2_soft - a2_soft.detach())
        else:
            a2 = a2_soft
        y2 = torch.matmul(a2[..., :L].to(v.dtype), v_h) * self.v_scale2.permute(0, 2, 1, 3).to(v.dtype)
        y_both = torch.cat([y1.transpose(1, 2), y2.transpose(1, 2)], dim=-1)
        return self._out(y_both.reshape(B, L, self.n_heads * self.val_bits * 2)), bal

    @torch.inference_mode()
    def forward_exact_sram(self, x: torch.Tensor):
        B, L, _ = x.shape
        q, k, v, _ = self._encode(x, hard_keys=True)
        powers = 1 << torch.arange(self.key_bits, device=x.device, dtype=torch.int64)
        q_addr = ((q > 0).to(torch.int64) * powers).sum(-1).cpu().numpy()
        k_addr = ((k > 0).to(torch.int64) * powers).sum(-1).cpu().numpy()
        n_slots = 1 << self.key_bits
        hit1 = np.full((B, L, self.n_heads), -1, dtype=np.int64)
        hit2 = np.full((B, L, self.n_heads), -1, dtype=np.int64) if self.n_ways == 2 else None
        uniq_b = []
        for bi in range(B):
            for hi in range(self.n_heads):
                t0 = np.full(n_slots, -1, dtype=np.int64)
                t1 = np.full(n_slots, -1, dtype=np.int64) if self.n_ways == 2 else None
                qa, ka = q_addr[bi, :, hi], k_addr[bi, :, hi]
                for t in range(1, L):
                    kw = ka[t - 1]
                    if self.n_ways == 2:
                        t1[kw] = t0[kw]
                    t0[kw] = t
                    qr_i = qa[t]
                    hit1[bi, t, hi] = t0[qr_i]
                    if self.n_ways == 2:
                        hit2[bi, t, hi] = t1[qr_i]
                uniq_b.append(int((t0 >= 0).sum()))
        b_idx = torch.arange(B, device=x.device)[:, None, None]
        h_idx = torch.arange(self.n_heads, device=x.device)[None, None, :]
        h1_t = torch.from_numpy(hit1).to(x.device)
        v1 = h1_t >= 0
        g1 = v[b_idx, h1_t.clamp(min=0), h_idx]
        y1 = torch.where(v1.unsqueeze(-1), g1, torch.zeros_like(g1)) * self.v_scale.to(v.dtype)
        stats = {"hit_pct": float(v1[:, 1:].float().mean().item() * 100.0), "buckets": float(np.mean(uniq_b))}
        if self.n_ways == 1:
            return self._out(y1.reshape(B, L, self.n_heads * self.val_bits)), stats
        h2_t = torch.from_numpy(hit2).to(x.device)
        v2 = h2_t >= 0
        g2 = v[b_idx, h2_t.clamp(min=0), h_idx]
        y2 = torch.where(v2.unsqueeze(-1), g2, torch.zeros_like(g2)) * self.v_scale2.to(v.dtype)
        stats["hit2_pct"] = float(v2[:, 1:].float().mean().item() * 100.0)
        y_both = torch.cat([y1, y2], dim=-1)
        return self._out(y_both.reshape(B, L, self.n_heads * self.val_bits * 2)), stats


class RecThenParUpgradedBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, key_bits: int = 9, val_bits: int = 16,
                 act_bits: int = 5, subln_out: bool = False, ffn_type: str = "swiglu",
                 conv_4scale: bool = False, tied_all: bool = False, n_ways: int = 1):
        super().__init__()
        self.ffn_type = ffn_type
        self.conv_4scale = conv_4scale
        self.n_rec = RMSNorm(d_model)
        if conv_4scale:
            self.conv = Conv4ScaleGated(d_model)
        else:
            self.dw_conv = MultiScaleCausalConv(d_model)
        self.rec_k = BitLinearA(d_model, d_model, bias=True, act_bits=act_bits)
        self.rec_v = BitLinearA(d_model, d_model, bias=False, act_bits=act_bits)
        horizons = torch.exp(torch.linspace(math.log(1.5), math.log(512.0), d_model))
        z_init = 1.0 / horizons
        with torch.no_grad():
            self.rec_k.bias.copy_(torch.log(z_init / (1.0 - z_init)))
        self.n_rec_mid = RMSNorm(d_model)
        self.rec_out = BitLinearA(d_model, d_model, bias=False, act_bits=act_bits)

        self.n_par = RMSNorm(d_model)
        self.hash_attn = HashAttnUpgraded(
            d_model, n_heads=n_heads, key_bits=key_bits, val_bits=val_bits,
            act_bits=act_bits, subln_out=subln_out, tied_all=tied_all, n_ways=n_ways,
        )
        if ffn_type == "relu2":
            self.w1 = BitLinearA(d_model, d_ff, bias=False, act_bits=act_bits)
            self.n_ff_mid = RMSNorm(d_ff)
            self.w2 = BitLinearA(d_ff, d_model, bias=False, act_bits=act_bits)
        else:
            self.w12 = BitLinearA(d_model, 2 * d_ff, bias=False, act_bits=act_bits)
            self.n_ff_mid = RMSNorm(d_ff)
            self.w3 = BitLinearA(d_ff, d_model, bias=False, act_bits=act_bits)

    def forward(self, x: torch.Tensor, tau, null_thresh, exact_sram: bool = False, byte_skip=None):
        if self.conv_4scale:
            hc = self.conv(self.n_rec(x))
        else:
            hc = F.silu(self.dw_conv(self.n_rec(x)))
        h_rec = parallel_mingru_scan(self.rec_k(hc), self.rec_v(hc)).to(x.dtype)
        x = x + self.rec_out(self.n_rec_mid(h_rec))
        if byte_skip is not None:
            x = x + byte_skip
        xn = self.n_par(x)
        if exact_sram:
            ao, st = self.hash_attn.forward_exact_sram(xn)
            bal = torch.zeros((), device=x.device)
        else:
            ao, bal = self.hash_attn.forward_train(xn, tau=tau, null_thresh=null_thresh, hard_keys=True, hard_select=True)
            st = None
        if self.ffn_type == "relu2":
            act = F.relu(self.w1(xn)).square()
            ff_out = self.w2(self.n_ff_mid(act))
        else:
            u, g = self.w12(xn).chunk(2, dim=-1)
            act = F.silu(u) * g
            ff_out = self.w3(self.n_ff_mid(act))
        x = x + ao + ff_out
        if exact_sram and st is not None:
            # Measure exact A5==0 activation sparsity in FFN mid!
            sc = act.abs().amax(dim=-1, keepdim=True).clamp_min(1e-5) / 15.0
            aq = torch.clamp(torch.round(act / sc), -15.0, 15.0)
            st["ffn_zero_pct"] = float((aq == 0).float().mean().item() * 100.0)
        return x, bal, st, xn


class HashFormerUpgraded(nn.Module):
    def __init__(self, d_model=744, n_layers=1, n_heads=32, d_ff=1632, key_bits=9, val_bits=16,
                 subln_out: bool = False, ffn_type: str = "swiglu", conv_4scale: bool = False,
                 byte_skip: bool = False, tied_all: bool = False, n_ways: int = 1,
                 direct_copy_ngrams=None):
        super().__init__()
        self.d_model, self.n_layers, self.n_heads = d_model, n_layers, n_heads
        self.key_bits, self.val_bits, self.n_ways = key_bits, val_bits, n_ways
        self.direct_copy_ngrams = tuple(direct_copy_ngrams) if direct_copy_ngrams else None
        self.emb = nn.Embedding(257, d_model)
        self.byte_skip_emb = nn.Embedding(257, d_model) if byte_skip else None
        if self.byte_skip_emb is not None:
            nn.init.normal_(self.byte_skip_emb.weight, std=0.02)
        self.blocks = nn.ModuleList([
            RecThenParUpgradedBlock(
                d_model, n_heads=n_heads, d_ff=d_ff, key_bits=key_bits, val_bits=val_bits,
                act_bits=5, subln_out=subln_out, ffn_type=ffn_type, conv_4scale=conv_4scale,
                tied_all=tied_all, n_ways=n_ways,
            )
            for _ in range(n_layers)
        ])
        self.norm = RMSNorm(d_model)
        self.head = BitLinearA(d_model, 256, bias=False, act_bits=5)
        if self.direct_copy_ngrams:
            # Tiny context-gated boost (4 scalars per token) added straight into logits[stored_byte]!
            self.copy_gate = nn.Linear(d_model, len(self.direct_copy_ngrams), bias=True)
            nn.init.zeros_(self.copy_gate.weight)
            nn.init.constant_(self.copy_gate.bias, 0.5)

    def forward(self, x_in: torch.Tensor, tau=0.25, null_thresh=8.6, exact_sram: bool = False,
                copy_precomp=None):
        h = self.emb(x_in)
        bskip = self.byte_skip_emb(x_in) if self.byte_skip_emb is not None else None
        bals, stats = [], []
        last_xn = h
        for i, blk in enumerate(self.blocks):
            h, bal, st, last_xn = blk(h, tau=tau, null_thresh=null_thresh, exact_sram=exact_sram,
                                      byte_skip=(bskip if i == 0 else None))
            bals.append(bal)
            if st is not None:
                stats.append(st)
        logits = self.head(self.norm(h))
        if self.direct_copy_ngrams is not None:
            if copy_precomp is None:
                pred_b, hit_m = compute_exact_byte_copy(x_in, self.direct_copy_ngrams, key_bits=self.key_bits)
            else:
                pred_b, hit_m = copy_precomp
            alpha = F.softplus(self.copy_gate(last_xn.float())) * hit_m  # [B, L, H]
            logits = logits.float().scatter_add(-1, pred_b, alpha).to(logits.dtype)
            if exact_sram and stats:
                stats[-1]["copy_hit_pct"] = float(hit_m[:, 1:].mean().item() * 100.0)
                stats[-1]["copy_alpha"] = float((F.softplus(self.copy_gate(last_xn.float()))).mean().item())
        return logits, sum(bals) / len(self.blocks), stats

    def hw_stats(self):
        tot_w = zero_w = 0
        for m in self.modules():
            if isinstance(m, BitLinearA):
                wq, _ = m.quant_weight()
                tot_w += wq.numel(); zero_w += int((wq == 0).sum().item())
        sram_kb = self.n_layers * self.n_heads * (1 << self.key_bits) * self.val_bits * self.n_ways / (8 * 1024)
        if self.direct_copy_ngrams:
            # 17 bits/entry (8b byte + 8b tag + 1b valid) x 512 slots per exact-copy head
            sram_kb += len(self.direct_copy_ngrams) * (1 << self.key_bits) * 17.0 / (8 * 1024)
        return dict(
            params_m=round(sum(p.numel() for p in self.parameters()) / 1e6, 2),
            packed_mb=round(tot_w * 1.585 / (8 * 1024 * 1024), 2),
            zero_pct=round(100.0 * zero_w / max(1, tot_w), 1),
            sram_kb=round(sram_kb, 2),
        )


def load_corpus_and_eval():
    corp_path = DATA_DIR / "_arch_corpus.bin"
    assert corp_path.exists(), f"Missing {corp_path}! Run colab_arch_and_ctx_sweep.py first."
    corp = np.fromfile(corp_path, dtype=np.uint8)
    eval_dir = DATA_DIR / "_arch_eval"
    eval_files = {}
    for p in sorted(eval_dir.glob("*.bin")):
        eval_files[p.stem] = np.fromfile(p, dtype=np.uint8)
    assert len(eval_files) > 0, f"No eval *.bin files found in {eval_dir}"
    print(f"Loaded corpus: {len(corp)/1e6:.1f} MB | eval domains: {list(eval_files.keys())}", flush=True)
    return corp, eval_files


@torch.inference_mode()
def eval_multi_blocksize(model: HashFormerUpgraded, eval_files: dict, block_sizes=(4096, 2048, 1024, 512, 256)):
    model.eval()
    out = {}
    for B_sz in block_sizes:
        n_blks = max(4, min(16, 16384 // B_sz))
        dom_bpb, hits, buks, ffn_z, copy_h = {}, [], [], [], []
        with torch.amp.autocast("cuda", dtype=AMP_DTYPE):
            for name, arr in eval_files.items():
                stride = max(B_sz, (len(arr) - B_sz) // n_blks)
                xb = np.stack([arr[i * stride : i * stride + B_sz] for i in range(n_blks)], axis=0)
                x_in = np.empty((n_blks, B_sz), dtype=np.int64)
                x_in[:, 0] = 256
                x_in[:, 1:] = xb[:, :-1]
                xt = torch.from_numpy(x_in).cuda()
                yt = torch.from_numpy(xb.astype(np.int64)).cuda()
                logits, _, sts = model(xt, exact_sram=True)
                ce = F.cross_entropy(logits.float().reshape(-1, 256), yt.reshape(-1)).item()
                bpb = ce / math.log(2.0) + (32.0 / B_sz)  # +4-byte header overhead
                dom_bpb[name] = round(bpb, 4)
                for st in sts:
                    hits.append(st["hit_pct"])
                    buks.append(st["buckets"])
                    if "ffn_zero_pct" in st:
                        ffn_z.append(st["ffn_zero_pct"])
                    if "copy_hit_pct" in st:
                        copy_h.append(st["copy_hit_pct"])
        out[str(B_sz)] = {
            "avg_bpb": round(float(np.mean(list(dom_bpb.values()))), 4),
            "by_domain": dom_bpb,
            "hit_pct": round(float(np.mean(hits)), 1),
            "buks": round(float(np.mean(buks)), 1),
            "ffn_zero_pct": round(float(np.mean(ffn_z)), 1) if ffn_z else 0.0,
            "copy_hit_pct": round(float(np.mean(copy_h)), 1) if copy_h else 0.0,
        }
    return out


def run_arm(name: str, cfg: dict, corp: np.ndarray, eval_files: dict, steps: int = 1500):
    torch.manual_seed(42)
    np.random.seed(42)
    m_cfg = {k: v for k, v in cfg.items() if k not in ("L_list", "lr")}
    model = HashFormerUpgraded(**m_cfg).cuda()
    hw = model.hw_stats()
    L_list = cfg.get("L_list", [512])
    lr_max = cfg.get("lr", 2.5e-3)
    print(f"\n=== [{name}] HW={hw} | L={L_list} | steps={steps} ===", flush=True)

    train_fn = torch.compile(model) if USE_COMPILE else model
    opt = torch.optim.AdamW(model.parameters(), lr=lr_max, betas=(0.9, 0.95), weight_decay=0.01, fused=True)

    # 32 KB/step = ga * bs * L
    n_corp = len(corp)
    t0 = time.time()
    ema = None
    model.train()
    tau_t = torch.tensor(0.80, device="cuda", dtype=torch.float32)
    nl_t = torch.tensor(8.6, device="cuda", dtype=torch.float32)
    rng = np.random.default_rng(1337)

    for step in range(1, steps + 1):
        # Warmup 100 steps -> cosine decay
        if step <= 100:
            lr = lr_max * step / 100.0
        else:
            prog = (step - 100) / max(1, steps - 100)
            lr = lr_max * (0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = lr

        prog_all = step / steps
        tau_t.fill_(0.80 - 0.55 * prog_all)  # 0.80 -> 0.25

        L = int(L_list[(step - 1) % len(L_list)])
        bs = max(1, 4096 // L)  # 4096 tokens/microbatch
        ga = 8                   # 8 * 4096 = 32,768 bytes/step!

        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        step_bal = 0.0
        for _ in range(ga):
            # Sample aligned 4 KB blocks, take a fresh sub-window of length L
            starts = rng.integers(0, (n_corp - L) // 256, size=bs) * 256
            raw = np.stack([corp[s : s + L] for s in starts], axis=0)
            x_in_np = np.empty((bs, L), dtype=np.int64)
            x_in_np[:, 0] = 256
            x_in_np[:, 1:] = raw[:, :-1]
            xt = torch.from_numpy(x_in_np).cuda(non_blocking=True)
            yt = torch.from_numpy(raw.astype(np.int64)).cuda(non_blocking=True)

            c_pre = compute_exact_byte_copy(xt, model.direct_copy_ngrams, model.key_bits) if model.direct_copy_ngrams else None
            with torch.amp.autocast("cuda", dtype=AMP_DTYPE):
                logits, bal, _ = train_fn(xt, tau=tau_t, null_thresh=nl_t, exact_sram=False, copy_precomp=c_pre)
                ce = F.cross_entropy(logits.float().reshape(-1, 256), yt.reshape(-1))
                loss = (ce + 0.10 * bal) / ga
            loss.backward()
            step_loss += ce.item() / ga
            step_bal += bal.item() / ga

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        bpb_s = step_loss / math.log(2.0)
        ema = bpb_s if ema is None else 0.96 * ema + 0.04 * bpb_s
        if step % 300 == 0 or step == steps:
            el = time.time() - t0
            print(f"  [{name:28s}] {step:4d}/{steps} | ema={ema:.4f} bal={step_bal:.3f} | {step/el:.2f} step/s | {el:.0f}s", flush=True)

    el_train = time.time() - t0
    ev = eval_multi_blocksize(model, eval_files)
    el_tot = time.time() - t0
    e4 = ev["4096"]
    print(
        f"==> [{name:28s}] 4KB={e4['avg_bpb']:.4f} | 2KB={ev['2048']['avg_bpb']:.4f} | "
        f"1KB={ev['1024']['avg_bpb']:.4f} | 512B={ev['512']['avg_bpb']:.4f} | 256B={ev['256']['avg_bpb']:.4f} "
        f"(buks={e4['buks']:.1f}, ffn0={e4['ffn_zero_pct']:.1f}%, cpHit={e4['copy_hit_pct']:.1f}%) | {el_tot:.1f}s",
        flush=True,
    )
    res = {
        "name": name,
        "config": cfg,
        "hw": hw,
        "train_sec": round(el_train, 1),
        "elapsed_sec": round(el_tot, 1),
        "steps_per_sec": round(steps / el_train, 2),
        "eval_by_size": ev,
    }
    del train_fn, model, opt
    gc.collect()
    torch.cuda.empty_cache()
    return res


def main():
    print(f"GPU: {torch.cuda.get_device_name(0)} ({torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB) | AMP={AMP_DTYPE} | compile={USE_COMPILE}", flush=True)
    corp, eval_files = load_corpus_and_eval()

    arms = [
        ("01_Base_1L_RecPar_L512", dict(
            d_model=744, n_layers=1, n_heads=32, d_ff=1632, key_bits=9, val_bits=16, L_list=[512],
        )),
        ("02_FullSubLN_OutProj", dict(
            d_model=744, n_layers=1, n_heads=32, d_ff=1632, key_bits=9, val_bits=16, subln_out=True, L_list=[512],
        )),
        ("03_DirectByteCopy_4H_4KB", dict(
            d_model=744, n_layers=1, n_heads=32, d_ff=1632, key_bits=9, val_bits=16,
            direct_copy_ngrams=(2, 3, 4, 6), L_list=[512],
        )),
        ("04_ReLU2_FFN_1.5xWide", dict(
            d_model=744, n_layers=1, n_heads=32, d_ff=2448, key_bits=9, val_bits=16,
            ffn_type="relu2", L_list=[512],
        )),
        ("05_Conv4Scale_Gated_Skip", dict(
            d_model=744, n_layers=1, n_heads=32, d_ff=1440, key_bits=9, val_bits=16,
            conv_4scale=True, byte_skip=True, L_list=[512],
        )),
        ("06_100PctTiedKeys_IsoParam", dict(
            d_model=744, n_layers=1, n_heads=32, d_ff=1680, key_bits=9, val_bits=16,
            tied_all=True, L_list=[512],
        )),
        ("07_2Way_RecencySRAM_32KB", dict(
            d_model=744, n_layers=1, n_heads=16, d_ff=1680, key_bits=9, val_bits=16,
            n_ways=2, L_list=[512],
        )),
        ("08_2L_RecThenPar_4Stage", dict(
            d_model=528, n_layers=2, n_heads=16, d_ff=1152, key_bits=9, val_bits=16, L_list=[512],
        )),
        ("09_Combo_1L_Upgraded_MultiL", dict(
            d_model=744, n_layers=1, n_heads=32, d_ff=1440, key_bits=9, val_bits=16,
            subln_out=True, direct_copy_ngrams=(2, 3, 4, 6), conv_4scale=True, byte_skip=True,
            L_list=[256, 512, 1024],
        )),
    ]

    results = []
    for name, cfg in arms:
        r = run_arm(name, cfg, corp, eval_files, steps=1500)
        results.append(r)
        RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(RESULTS_PATH, "w") as f:
            json.dump({"gpu": torch.cuda.get_device_name(0), "steps": 1500, "results": results}, f, indent=2)

    print("\n=== ALL 9 MODEL-UPGRADE ARMS COMPLETE! ===", flush=True)
    for r in results:
        e = r["eval_by_size"]
        print(f"  {r['name']:28s} | 4KB={e['4096']['avg_bpb']:.4f} | 2KB={e['2048']['avg_bpb']:.4f} | 1KB={e['1024']['avg_bpb']:.4f} | 512B={e['512']['avg_bpb']:.4f} | 256B={e['256']['avg_bpb']:.4f} | SRAM={r['hw']['sram_kb']:5.1f}KB", flush=True)


if __name__ == "__main__":
    main()
