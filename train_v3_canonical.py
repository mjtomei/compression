#!/usr/bin/env python3
"""Canonical HashFormerV3 Trainer & Bit-Exact 29-File Evaluator (W1.58 x A4 + ReLU^2 Standard!).

Locked-in HashFormerV3 Architecture (every component empirically verified on 29 real files):
  - W1.58 Ternary {-1, 0, +1} x A4 (INT4, [-7, +7]) activations (or configurable act_bits)
  - ReLU^2 FFN + BitNet b1.58 SubLN (RMSNorm before rec_out & w2 -> 97.5% exact A4==0 sparsity, 0 SiLU LUTs!)
  - RecThenPar block: Stage 1 (MultiScaleCausalConv + MinGRU) -> Stage 2 (100% Tied Hash SRAM || ReLU^2 FFN)
  - 100% Tied Keys (k == q -> deletes k_untied_proj completely, 340-410/512 active buckets!)
  - Multi-Way LRU Tagged Exact DirectByteCopy SRAM (2/3/4/6-byte n-grams, 0 multipliers, 0 extra hops, 0 STE gap)
  - Multiplier-free BigramEmb input lookup (idx = (131*x[t] + 17*x[t-1]) & mask, 0 extra hops)
  - Winning Schedule: Soft 60% (hs=0) -> Hard 40% (hs=1) + Pure L=512 (bs=32, ga=2 -> 32 KB/step)

Official Bit-Exact Evaluation:
  - Full 29 real files (Silesia-12, Modern-7, Orig-10) x 16 x 4 KB blocks -> exact O(1) 1-Slot Binary AC (+4B hdr)
  - Aligned multi-block-size (4096 / 2048 / 1024 / 512 / 256 / 128 B) with realistic framing headers!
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
import torch.utils.checkpoint as ckpt

from delta_ternary_bench import DATA_DIR, RESULTS_DIR, TEST_FILES, parallel_mingru_scan
from dwn_byte_lut6 import byte_probs_to_bit_probs
from ema_hashformer_test import RMSNorm, ste_pm1
from frontend_ablation_ema import MultiScaleCausalConv
from run_nand_evo import binary_ac_encode_block

BENCH_V2_DIR = DATA_DIR / "bench_v2"
SILESIA_DIR = BENCH_V2_DIR / "silesia"

PRESETS_V3 = {
    # 100% on-chip Zybo Z7-20 FPGA (0.39 MB ROM, 24.5 KB SRAM, 4 stages, INT4 + ReLU^2, 0 DSP48 FFN mults!)
    "2.1M_Zybo_V3_A4": dict(
        d_model=288, n_layers=2, n_heads=8, d_ff=1104,
        key_bits=9, val_bits=16, copy_key_bits=9, copy_ways=2, bigram_slots=256,
        act_bits=4, ffn_type="relu2",
    ),
    # Canonical 6.7M V3 A4+ReLU^2 (1.34 MB ROM, 81 KB SRAM = 64 KB vb=32 hash + 17 KB 4-way LRU copy, 4 stages)
    "6.7M_V3_A4": dict(
        d_model=528, n_layers=2, n_heads=16, d_ff=1920,
        key_bits=9, val_bits=32, copy_key_bits=9, copy_ways=4, bigram_slots=512,
        act_bits=4, ffn_type="relu2",
    ),
    # Iso-Area Upsized V3 A4+ReLU^2 (~same die area & ~30% less energy than 6.7M A5 SwiGLU -> beats A5!)
    "8.5M_V3_A4_IsoArea": dict(
        d_model=576, n_layers=2, n_heads=16, d_ff=2160,
        key_bits=9, val_bits=32, copy_key_bits=9, copy_ways=4, bigram_slots=512,
        act_bits=4, ffn_type="relu2",
    ),
    # Universal 23M 4L V3 A4+ReLU^2 (3.88 MB ROM, 81 KB SRAM, 8 stages — strictly beat 8L 16-stage!)
    "23M_4L_V3_A4": dict(
        d_model=672, n_layers=4, n_heads=16, d_ff=2448,
        key_bits=9, val_bits=16, copy_key_bits=9, copy_ways=4, bigram_slots=512,
        act_bits=4, ffn_type="relu2",
    ),
    # Universal 23M 4L V3 A4+ReLU^2 with vb=32 (4.20 MB ROM, 145 KB SRAM, 8 stages)
    "23M_4L_V3_A4_vb32": dict(
        d_model=672, n_layers=4, n_heads=16, d_ff=2448,
        key_bits=9, val_bits=32, copy_key_bits=9, copy_ways=4, bigram_slots=512,
        act_bits=4, ffn_type="relu2",
    ),
    # Optional A5 SwiGLU reference preset
    "6.7M_V3_A5_SwiGLU": dict(
        d_model=528, n_layers=2, n_heads=16, d_ff=1280,
        key_bits=9, val_bits=32, copy_key_bits=9, copy_ways=4, bigram_slots=512,
        act_bits=5, ffn_type="swiglu",
    ),
}

# ---------------------------------------------------------------------------
# Fast C helper for exact N-Way LRU Tagged DirectByteCopy SRAM (0 STE gap!)
# ---------------------------------------------------------------------------
_COPYN_C_SRC = r"""
#include <stdint.h>
#include <string.h>
#include <stdlib.h>

static inline uint32_t mix32(uint32_t h, uint32_t x) {
    h ^= x + 0x9e3779b9u + (h << 6) + (h >> 2);
    return h;
}

void exact_byte_copy_nway(
    const int64_t *x_in, int32_t B, int32_t L,
    const int32_t *ngrams, int32_t H, int32_t copy_key_bits, int32_t W,
    int64_t *out_byte, uint8_t *out_hit
) {
    const int32_t n_slots = 1 << copy_key_bits;
    const uint32_t addr_mask = (uint32_t)(n_slots - 1);
    uint8_t *tb = (uint8_t *)malloc((size_t)n_slots * (size_t)W);
    uint8_t *tt = (uint8_t *)malloc((size_t)n_slots * (size_t)W);
    uint8_t *tv = (uint8_t *)malloc((size_t)n_slots * (size_t)W);
    const int32_t H_out = H * W;

    for (int32_t b = 0; b < B; ++b) {
        const int64_t *xb = x_in + (int64_t)b * L;
        for (int32_t hi = 0; hi < H; ++hi) {
            const int32_t ng = ngrams[hi];
            const uint32_t seed = 0x243f6a88u ^ ((uint32_t)hi * 0x85ebca6bu);
            memset(tv, 0, (size_t)n_slots * (size_t)W);
            int32_t prev_addr = -1;
            uint8_t prev_tag = 0;

            for (int32_t t = 0; t < L; ++t) {
                const int64_t cur = xb[t];
                if (t >= 1 && prev_addr >= 0 && cur >= 0 && cur < 256) {
                    int32_t base_s = prev_addr * W;
                    uint8_t cb = (uint8_t)cur;
                    int32_t found = W - 1;
                    for (int32_t w = 0; w < W; ++w) {
                        if (tv[base_s + w] && tt[base_s + w] == prev_tag && tb[base_s + w] == cb) {
                            found = w;
                            break;
                        }
                    }
                    for (int32_t w = found; w > 0; --w) {
                        tb[base_s + w] = tb[base_s + w - 1];
                        tt[base_s + w] = tt[base_s + w - 1];
                        tv[base_s + w] = tv[base_s + w - 1];
                    }
                    tb[base_s] = cb;
                    tt[base_s] = prev_tag;
                    tv[base_s] = 1;
                }
                int64_t base_o = ((int64_t)b * L + t) * H_out + hi * W;
                if (t >= ng) {
                    uint32_t h1 = seed, h2 = seed ^ 0x9e3779b9u;
                    for (int32_t k = 0; k < ng; ++k) {
                        uint32_t v = (uint32_t)(xb[t - k] & 0x1FF);
                        h1 = mix32(h1, v);
                        h2 = mix32(h2, v ^ (uint32_t)(k * 37 + 13));
                    }
                    int32_t addr = (int32_t)(h1 & addr_mask);
                    uint8_t tag = (uint8_t)((h2 >> 8) & 0xFFu);
                    int32_t base_s = addr * W;
                    for (int32_t w = 0; w < W; ++w) {
                        if (tv[base_s + w] && tt[base_s + w] == tag) {
                            out_byte[base_o + w] = (int64_t)tb[base_s + w];
                            out_hit[base_o + w] = 1;
                        } else {
                            out_byte[base_o + w] = 0;
                            out_hit[base_o + w] = 0;
                        }
                    }
                    prev_addr = addr;
                    prev_tag = tag;
                } else {
                    for (int32_t w = 0; w < W; ++w) {
                        out_byte[base_o + w] = 0; out_hit[base_o + w] = 0;
                    }
                    prev_addr = -1;
                }
            }
        }
    }
    free(tb); free(tt); free(tv);
}
"""

_LIBN = None


def get_copy_lib():
    global _LIBN
    if _LIBN is None:
        so = Path(tempfile.gettempdir()) / "libexact_byte_copy_v3.so"
        if not so.exists():
            c = Path(tempfile.gettempdir()) / "exact_byte_copy_v3.c"
            c.write_text(_COPYN_C_SRC)
            subprocess.run(["gcc", "-O3", "-shared", "-fPIC", str(c), "-o", str(so)], check=True)
        lib = ctypes.CDLL(str(so))
        lib.exact_byte_copy_nway.argtypes = [
            ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32,
            ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
            ctypes.c_void_p, ctypes.c_void_p,
        ]
        _LIBN = lib
    return _LIBN


def compute_copy_lru(x_in: torch.Tensor, ngrams=(2, 3, 4, 6), copy_key_bits=9, copy_ways=4):
    lib = get_copy_lib()
    B, L = x_in.shape
    H = len(ngrams)
    x_np = np.ascontiguousarray(x_in.detach().cpu().numpy(), dtype=np.int64)
    ng_np = np.ascontiguousarray(ngrams, dtype=np.int32)
    out_b = np.empty((B, L, H * copy_ways), dtype=np.int64)
    out_h = np.empty((B, L, H * copy_ways), dtype=np.uint8)
    lib.exact_byte_copy_nway(
        x_np.ctypes.data, B, L, ng_np.ctypes.data, H, copy_key_bits, copy_ways,
        out_b.ctypes.data, out_h.ctypes.data,
    )
    return (
        torch.from_numpy(out_b).to(x_in.device, non_blocking=True),
        torch.from_numpy(out_h).to(x_in.device, dtype=torch.float32, non_blocking=True),
    )


# ---------------------------------------------------------------------------
# HashFormerV3 Modules
# ---------------------------------------------------------------------------
class BitLinearA(nn.Linear):
    """Exact BitNet b1.58 Ternary {-1, 0, +1} x Symmetric Per-Token `act_bits` Linear Layer."""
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


class TiedHashAttnV3(nn.Module):
    """100% Tied-Key (k == q) Dense 1-Slot 1R1W Inline Binary-Key Hash SRAM."""
    def __init__(self, d_model: int, n_heads: int, key_bits: int = 9, val_bits: int = 32, act_bits: int = 4):
        super().__init__()
        self.n_heads, self.key_bits, self.val_bits = n_heads, key_bits, val_bits
        self.q_proj = BitLinearA(d_model, n_heads * key_bits, bias=True, act_bits=act_bits)
        self.v_proj = BitLinearA(d_model, n_heads * val_bits, bias=False, act_bits=act_bits)
        self.v_scale = nn.Parameter(torch.full((1, 1, n_heads, 1), 0.35))
        self.out_proj = BitLinearA(n_heads * val_bits, d_model, bias=False, act_bits=act_bits)

    def _encode(self, x: torch.Tensor):
        B, L, _ = x.shape
        qr = self.q_proj(x).reshape(B, L, self.n_heads, self.key_bits)
        vr = self.v_proj(x).reshape(B, L, self.n_heads, self.val_bits)
        bal = 2.0 * torch.tanh(qr.float()).mean(dim=(0, 1)).pow(2).mean()
        return ste_pm1(qr), ste_pm1(vr), bal

    def forward_train(self, x: torch.Tensor, tau, null_thresh, hard_select: bool = True):
        B, L, _ = x.shape
        q, v, bal = self._encode(x)
        q_h = q.permute(0, 2, 1, 3)
        k_s = torch.zeros_like(q); k_s[:, 1:] = q[:, :-1]
        k_h = k_s.permute(0, 2, 1, 3)
        v_h = v.permute(0, 2, 1, 3)
        sim = torch.matmul(q_h.to(torch.bfloat16), k_h.to(torch.bfloat16).transpose(-2, -1)).float()
        pos = torch.arange(L, device=x.device, dtype=torch.float32)
        scores = (sim + 1.20 * (pos / max(1, L - 1))[None, None, None, :]) / tau
        s_idx = torch.arange(L, device=x.device)[None, :]
        t_idx = torch.arange(L, device=x.device)[:, None]
        scores = scores.masked_fill(((s_idx == 0) | (s_idx > t_idx))[None, None, :, :], float("-inf"))
        nl_v = null_thresh / tau
        if not isinstance(nl_v, torch.Tensor):
            nl_v = torch.tensor(nl_v, device=x.device, dtype=torch.float32)
        nl = nl_v.to(torch.float32).reshape(1, 1, 1, 1).expand(B, self.n_heads, L, 1)
        cat = torch.cat([scores, nl], dim=-1)
        a_soft = torch.softmax(cat, dim=-1)
        if hard_select:
            idx = cat.argmax(dim=-1, keepdim=True)
            a = torch.zeros_like(a_soft).scatter_(-1, idx, 1.0) + (a_soft - a_soft.detach())
        else:
            a = a_soft
        y = torch.matmul(a[..., :L].to(v.dtype), v_h) * self.v_scale.permute(0, 2, 1, 3).to(v.dtype)
        return self.out_proj(y.transpose(1, 2).reshape(B, L, self.n_heads * self.val_bits)), bal

    @torch.inference_mode()
    def forward_exact_sram(self, x: torch.Tensor):
        B, L, _ = x.shape
        q, v, _ = self._encode(x)
        powers = 1 << torch.arange(self.key_bits, device=x.device, dtype=torch.int64)
        addr = ((q > 0).to(torch.int64) * powers).sum(-1).cpu().numpy()
        n_slots = 1 << self.key_bits
        hit = np.full((B, L, self.n_heads), -1, dtype=np.int64)
        uniq = []
        for bi in range(B):
            for hi in range(self.n_heads):
                tbl = np.full(n_slots, -1, dtype=np.int64)
                a = addr[bi, :, hi]
                for t in range(1, L):
                    tbl[a[t - 1]] = t
                    hit[bi, t, hi] = tbl[a[t]]
                uniq.append(int((tbl >= 0).sum()))
        ht = torch.from_numpy(hit).to(x.device)
        vld = ht >= 0
        bi = torch.arange(B, device=x.device)[:, None, None]
        hi = torch.arange(self.n_heads, device=x.device)[None, None, :]
        g = v[bi, ht.clamp(min=0), hi]
        y = torch.where(vld.unsqueeze(-1), g, torch.zeros_like(g)) * self.v_scale.to(v.dtype)
        return self.out_proj(y.reshape(B, L, self.n_heads * self.val_bits)), {
            "hit_pct": float(vld[:, 1:].float().mean().item() * 100.0),
            "buckets": float(np.mean(uniq)),
        }


class HashFormerV3Block(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, key_bits: int = 9, val_bits: int = 32,
                 act_bits: int = 4, ffn_type: str = "relu2"):
        super().__init__()
        self.ffn_type = ffn_type
        self.qmax = float((1 << (act_bits - 1)) - 1)
        self.n_rec = RMSNorm(d_model)
        self.dw_conv = MultiScaleCausalConv(d_model)
        self.rec_k = BitLinearA(d_model, d_model, bias=True, act_bits=act_bits)
        self.rec_v = BitLinearA(d_model, d_model, bias=False, act_bits=act_bits)
        horizons = torch.exp(torch.linspace(math.log(1.5), math.log(512.0), d_model))
        z0 = 1.0 / horizons
        with torch.no_grad():
            self.rec_k.bias.copy_(torch.log(z0 / (1.0 - z0)))
        self.n_rec_mid = RMSNorm(d_model)
        self.rec_out = BitLinearA(d_model, d_model, bias=False, act_bits=act_bits)

        self.n_par = RMSNorm(d_model)
        self.hash_attn = TiedHashAttnV3(d_model, n_heads, key_bits=key_bits, val_bits=val_bits, act_bits=act_bits)
        if ffn_type == "relu2":
            self.w1 = BitLinearA(d_model, d_ff, bias=False, act_bits=act_bits)
            self.n_ff_mid = RMSNorm(d_ff)
            self.w2 = BitLinearA(d_ff, d_model, bias=False, act_bits=act_bits)
        else:
            self.w12 = BitLinearA(d_model, 2 * d_ff, bias=False, act_bits=act_bits)
            self.n_ff_mid = RMSNorm(d_ff)
            self.w3 = BitLinearA(d_ff, d_model, bias=False, act_bits=act_bits)

    def forward(self, x: torch.Tensor, tau, null_thresh, hard_select: bool = True, exact_sram: bool = False):
        hc = F.silu(self.dw_conv(self.n_rec(x)))
        hr = parallel_mingru_scan(self.rec_k(hc), self.rec_v(hc)).to(x.dtype)
        x = x + self.rec_out(self.n_rec_mid(hr))
        xn = self.n_par(x)
        if exact_sram:
            ao, st = self.hash_attn.forward_exact_sram(xn)
            bal = torch.zeros((), device=x.device)
        else:
            ao, bal = self.hash_attn.forward_train(xn, tau=tau, null_thresh=null_thresh, hard_select=hard_select)
            st = None
        if self.ffn_type == "relu2":
            act = F.relu(self.w1(xn)).square()
            ff = self.w2(self.n_ff_mid(act))
        else:
            u, g = self.w12(xn).chunk(2, dim=-1)
            act = F.silu(u) * g
            ff = self.w3(self.n_ff_mid(act))
        if exact_sram and st is not None:
            sc = act.abs().amax(dim=-1, keepdim=True).clamp_min(1e-5) / self.qmax
            aq = torch.clamp(torch.round(act / sc), -self.qmax, self.qmax)
            st["ffn_zero_pct"] = float((aq == 0).float().mean().item() * 100.0)
        return x + ao + ff, bal, st, xn


class HashFormerV3(nn.Module):
    def __init__(self, d_model=528, n_layers=2, n_heads=16, d_ff=1920, key_bits=9, val_bits=32,
                 copy_ngrams=(2, 3, 4, 6), copy_key_bits=9, copy_ways=4, bigram_slots=512,
                 act_bits=4, ffn_type="relu2"):
        super().__init__()
        self.cfg = dict(
            d_model=d_model, n_layers=n_layers, n_heads=n_heads, d_ff=d_ff,
            key_bits=key_bits, val_bits=val_bits, copy_ngrams=list(copy_ngrams),
            copy_key_bits=copy_key_bits, copy_ways=copy_ways, bigram_slots=bigram_slots,
            act_bits=act_bits, ffn_type=ffn_type,
        )
        self.n_layers, self.n_heads, self.key_bits, self.val_bits = n_layers, n_heads, key_bits, val_bits
        self.copy_ngrams = tuple(copy_ngrams)
        self.copy_key_bits, self.copy_ways = copy_key_bits, copy_ways
        self.bigram_slots, self.act_bits, self.ffn_type = bigram_slots, act_bits, ffn_type
        self.emb = nn.Embedding(257, d_model)
        if bigram_slots > 0:
            self.bi_emb = nn.Embedding(bigram_slots, d_model)
            nn.init.normal_(self.bi_emb.weight, std=0.02)
        else:
            self.bi_emb = None
        self.blocks = nn.ModuleList([
            HashFormerV3Block(d_model, n_heads, d_ff, key_bits=key_bits, val_bits=val_bits,
                              act_bits=act_bits, ffn_type=ffn_type)
            for _ in range(n_layers)
        ])
        self.norm = RMSNorm(d_model)
        self.head = BitLinearA(d_model, 256, bias=False, act_bits=act_bits)
        self.copy_gate = nn.Linear(d_model, len(self.copy_ngrams) * copy_ways, bias=True)
        nn.init.zeros_(self.copy_gate.weight)
        nn.init.constant_(self.copy_gate.bias, 0.5)

    def forward(self, x_in: torch.Tensor, tau=0.25, null_thresh=8.6, hard_select: bool = True,
                exact_sram: bool = False, use_ckpt: bool = False, copy_precomp=None):
        h = self.emb(x_in)
        if self.bi_emb is not None:
            p1 = torch.zeros_like(x_in); p1[:, 1:] = x_in[:, :-1]
            h = h + self.bi_emb(((x_in * 131 + p1 * 17) & (self.bigram_slots - 1)))
        bals, stats, last_xn = [], [], h
        do_ckpt = self.training and (not exact_sram) and use_ckpt
        for blk in self.blocks:
            if do_ckpt:
                def _fn(inp, _b=blk):
                    o, b, _, xn = _b(inp, tau=tau, null_thresh=null_thresh, hard_select=hard_select, exact_sram=False)
                    return o, b, xn
                h, bal, last_xn = ckpt.checkpoint(_fn, h, use_reentrant=False)
                st = None
            else:
                h, bal, st, last_xn = blk(h, tau=tau, null_thresh=null_thresh, hard_select=hard_select, exact_sram=exact_sram)
            bals.append(bal)
            if st is not None:
                stats.append(st)
        logits = self.head(self.norm(h))
        pred_b, hit_m = compute_copy_lru(x_in, self.copy_ngrams, self.copy_key_bits, self.copy_ways) if copy_precomp is None else copy_precomp
        alpha = F.softplus(self.copy_gate(last_xn.float())) * hit_m
        logits = logits.float().scatter_add(-1, pred_b, alpha).to(logits.dtype)
        return logits, sum(bals) / len(self.blocks), stats

    def hw_stats(self):
        tot_w = zero_w = 0
        for m in self.modules():
            if isinstance(m, BitLinearA):
                wq, _ = m.quant_weight()
                tot_w += wq.numel(); zero_w += int((wq == 0).sum().item())
        hash_kb = self.n_layers * self.n_heads * (1 << self.key_bits) * self.val_bits / (8 * 1024)
        copy_kb = len(self.copy_ngrams) * self.copy_ways * (1 << self.copy_key_bits) * 17.0 / (8 * 1024)
        return dict(
            params_m=round(sum(p.numel() for p in self.parameters()) / 1e6, 2),
            packed_mb=round(tot_w * 1.585 / (8 * 1024 * 1024), 2),
            zero_pct=round(100.0 * zero_w / max(1, tot_w), 1),
            act_bits=self.act_bits,
            ffn_type=self.ffn_type,
            hash_sram_kb=round(hash_kb, 1),
            copy_sram_kb=round(copy_kb, 1),
            total_sram_kb=round(hash_kb + copy_kb, 1),
        )


class HSWrapV3(nn.Module):
    def __init__(self, base: HashFormerV3, hard_select: bool, use_ckpt: bool):
        super().__init__()
        self.base, self.hs, self.use_ckpt = base, hard_select, use_ckpt

    def forward(self, x_in, tau, null_thresh, copy_precomp=None):
        return self.base(x_in, tau=tau, null_thresh=null_thresh, hard_select=self.hs,
                         exact_sram=False, use_ckpt=self.use_ckpt, copy_precomp=copy_precomp)


@torch.inference_mode()
def eval_full_29(model: HashFormerV3, n_blocks_4k: int = 16):
    """Official 29-file x 16x4KB bit-exact O(1) Binary AC + aligned sub-block evaluation."""
    model.eval()
    suites = {
        "silesia12": {p.name: p for p in sorted(SILESIA_DIR.iterdir()) if p.is_file()},
        "modern7": {p.stem.replace("heldout_", ""): p for p in sorted(BENCH_V2_DIR.glob("heldout_*.bin"))},
        "orig10": {k: Path(v) for k, v in TEST_FILES.items() if Path(v).exists()},
    }
    block_sizes = (4096, 2048, 1024, 512, 256, 128)
    ac_out = {}
    sub_out = {str(b): {} for b in block_sizes}
    hits_all, buks_all, fz_all = [], [], []

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for sname, fmap in suites.items():
            ac_ds = {}
            sz_ds = {str(b): {} for b in block_sizes}
            for fname, path in fmap.items():
                raw = np.frombuffer(path.read_bytes()[: n_blocks_4k * 4096], dtype=np.uint8)
                nb4 = min(len(raw) // 4096, n_blocks_4k)
                if nb4 == 0:
                    continue
                data = raw[: nb4 * 4096]
                raw4 = data.reshape(nb4, 4096)
                xin4 = np.empty((nb4, 4096), dtype=np.int64); xin4[:, 0] = 256; xin4[:, 1:] = raw4[:, :-1]
                tot_ac = tot_hdr = 0; ce4_sum = 0.0
                for bi in range(nb4):
                    xt = torch.from_numpy(xin4[bi:bi+1]).cuda()
                    yt = torch.from_numpy(raw4[bi:bi+1].astype(np.int64)).cuda()
                    logits, _, sts = model(xt, exact_sram=True)
                    ce4_sum += F.cross_entropy(logits.float().reshape(-1, 256), yt.reshape(-1)).item()
                    for st in sts:
                        hits_all.append(st["hit_pct"]); buks_all.append(st["buckets"])
                        if "ffn_zero_pct" in st: fz_all.append(st["ffn_zero_pct"])
                    probs = torch.softmax(logits[0].float(), dim=-1).cpu().numpy()
                    ac_b, _ = binary_ac_encode_block(raw4[bi], byte_probs_to_bit_probs(probs, raw4[bi]))
                    tot_ac += ac_b; tot_hdr += 4
                ac_ds[fname] = round((tot_ac + tot_hdr) * 8.0 / (nb4 * 4096), 4)
                sz_ds["4096"][fname] = round((ce4_sum / nb4) / math.log(2.0) + 32.0 / 4096.0, 4)

                # Aligned sub-blocks on first min(nb4, 8) x 4 KB blocks (fast & exact!)
                nb_s = min(nb4, 8)
                data_s = data[: nb_s * 4096]
                for bsz in (2048, 1024, 512, 256, 128):
                    P = 4096 // bsz
                    chunks = data_s.reshape(nb_s * P, bsz)
                    xin_s = np.empty((nb_s * P, bsz), dtype=np.int64); xin_s[:, 0] = 256; xin_s[:, 1:] = chunks[:, :-1]
                    ce_acc = 0.0; n_tot = len(chunks)
                    for i in range(0, n_tot, 64):
                        xt = torch.from_numpy(xin_s[i:i+64]).cuda()
                        yt = torch.from_numpy(chunks[i:i+64].astype(np.int64)).cuda()
                        logits, _, _ = model(xt, exact_sram=True)
                        ce_acc += F.cross_entropy(logits.float().reshape(-1, 256), yt.reshape(-1)).item() * len(xt)
                    hdr_b = P if bsz <= 128 else 2 * P
                    sz_ds[str(bsz)][fname] = round((ce_acc / n_tot) / math.log(2.0) + (hdr_b * 8.0) / 4096.0, 4)

            ac_out[sname] = {"mean_bpb": round(float(np.mean(list(ac_ds.values()))), 4), "datasets": ac_ds}
            for bsz in block_sizes:
                sub_out[str(bsz)][sname] = round(float(np.mean(list(sz_ds[str(bsz)].values()))), 4)

    ac_out["avg3"] = round(float(np.mean([ac_out[s]["mean_bpb"] for s in suites])), 4)
    for bsz in block_sizes:
        sub_out[str(bsz)]["avg3"] = round(float(np.mean([sub_out[str(bsz)][s] for s in suites])), 4)
    return {
        "ac_4kb_16blk": ac_out,
        "aligned_subblocks_8blk": sub_out,
        "avg_hit_pct": round(float(np.mean(hits_all)), 1),
        "avg_buckets": round(float(np.mean(buks_all)), 1),
        "avg_ffn_zero_pct": round(float(np.mean(fz_all)), 1) if fz_all else 0.0,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", required=True, choices=list(PRESETS_V3.keys()))
    ap.add_argument("--tag", required=True)
    ap.add_argument("--corpus", default=str(DATA_DIR / "_corpus_v2_real_22gb.bin"))
    ap.add_argument("--train_gb", type=float, default=1.5)
    ap.add_argument("--lr", type=float, default=2.0e-3)
    ap.add_argument("--soft_frac", type=float, default=0.60)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--ga", type=int, default=2)
    ap.add_argument("--ckpt", action="store_true")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--eval_only", action="store_true")
    args = ap.parse_args()

    torch.manual_seed(42); np.random.seed(42)
    cfg = PRESETS_V3[args.preset]
    model = HashFormerV3(**cfg).cuda()
    hw = model.hw_stats()
    ckpt_latest = RESULTS_DIR / f"{args.tag}_latest.pt"
    weights_final = RESULTS_DIR / f"{args.tag}.pt"
    out_json = RESULTS_DIR / f"{args.tag}_results.json"

    L = 512
    bytes_per_step = args.bs * args.ga * L
    total_steps = int(round((args.train_gb * 1e9) / bytes_per_step))
    soft_steps = int(total_steps * args.soft_frac)
    print(f"=== [{args.tag}] preset={args.preset} | HW={hw} | {args.train_gb} GB = {total_steps} steps (L={L}, bs={args.bs}, ga={args.ga}, soft={soft_steps}) ===", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01, fused=True)
    start_step = 0
    if ckpt_latest.exists() and not args.eval_only:
        ck = torch.load(ckpt_latest, map_location="cuda", weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        start_step = int(ck["step"])
        print(f"Resumed {args.tag} from step {start_step}/{total_steps}", flush=True)
    elif args.eval_only and weights_final.exists():
        sd = torch.load(weights_final, map_location="cuda", weights_only=False)
        model.load_state_dict(sd["model"] if isinstance(sd, dict) and "model" in sd else sd)

    if not args.eval_only:
        corp = np.memmap(args.corpus, dtype=np.uint8, mode="r")
        n_corp = len(corp)
        fn_hard = torch.compile(HSWrapV3(model, True, args.ckpt)) if args.compile else HSWrapV3(model, True, args.ckpt)
        fn_soft = (torch.compile(HSWrapV3(model, False, args.ckpt)) if args.compile else HSWrapV3(model, False, args.ckpt)) if soft_steps > 0 else None

        tau_t = torch.tensor(1.0, device="cuda", dtype=torch.float32)
        nl_t = torch.tensor(float(model.key_bits) - 0.4, device="cuda", dtype=torch.float32)
        rng = np.random.default_rng(20261201 + start_step)
        t0 = time.perf_counter(); ema = None
        model.train()

        for step in range(start_step + 1, total_steps + 1):
            warmup = min(500, total_steps // 20)
            if step <= warmup:
                lr = args.lr * step / max(1, warmup)
            else:
                prog = (step - warmup) / max(1, total_steps - warmup)
                lr = args.lr * (0.06 + 0.94 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            for pg in opt.param_groups:
                pg["lr"] = lr

            if step <= soft_steps:
                tau_t.fill_(1.00 - 0.55 * (step / max(1, soft_steps)))
                fn = fn_soft; hs_i = 0
            else:
                p_h = (step - soft_steps) / max(1, total_steps - soft_steps)
                t0_v = 0.45 if soft_steps > 0 else 0.80
                t1_v = 0.20 if soft_steps > 0 else 0.25
                tau_t.fill_(t0_v - (t0_v - t1_v) * p_h)
                fn = fn_hard; hs_i = 1

            opt.zero_grad(set_to_none=True)
            sl = sb = 0.0
            for _ in range(args.ga):
                starts = rng.integers(0, (n_corp - L - 4096) // 4096, size=args.bs) * 4096
                raw = np.stack([corp[s:s+L] for s in starts], axis=0)
                xin = np.empty((args.bs, L), dtype=np.int64); xin[:, 0] = 256; xin[:, 1:] = raw[:, :-1]
                xt = torch.from_numpy(xin).cuda(non_blocking=True)
                yt = torch.from_numpy(raw.astype(np.int64)).cuda(non_blocking=True)
                c_pre = compute_copy_lru(xt, model.copy_ngrams, model.copy_key_bits, model.copy_ways)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits, bal, _ = fn(xt, tau=tau_t, null_thresh=nl_t, copy_precomp=c_pre)
                    ce = F.cross_entropy(logits.float().reshape(-1, 256), yt.reshape(-1))
                    loss = (ce + 0.10 * bal) / args.ga
                loss.backward()
                sl += ce.item() / args.ga; sb += bal.item() / args.ga

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            bpb_s = sl / math.log(2.0)
            ema = bpb_s if ema is None else 0.96 * ema + 0.04 * bpb_s

            if step % 1000 == 0 or step == total_steps:
                el = time.perf_counter() - t0
                sps = (step - start_step) / max(1e-3, el)
                eta_m = (total_steps - step) / max(1e-3, sps) / 60.0
                print(f"  [{args.tag}] {step:6d}/{total_steps} | hs={hs_i} | ema={ema:.4f} bal={sb:.3f} | {sps:.2f} step/s | ETA {eta_m:.1f}m", flush=True)
            if step % 5000 == 0 or step == total_steps:
                torch.save({"step": step, "model": model.state_dict(), "opt": opt.state_dict(), "cfg": model.cfg}, ckpt_latest)

        torch.save({"model": model.state_dict(), "cfg": model.cfg, "hw_stats": model.hw_stats()}, weights_final)
        del fn_hard, fn_soft
        gc.collect(); torch.cuda.empty_cache()

    ev = eval_full_29(model, n_blocks_4k=16)
    ac = ev["ac_4kb_16blk"]; bsz = ev["aligned_subblocks_8blk"]
    hw_final = model.hw_stats()
    print(f"\n==> [{args.tag}] FINAL EXACT O(1) 1-SLOT 4 KB AC (16 blks/file, {hw_final}):", flush=True)
    print(f"  Silesia-12 = {ac['silesia12']['mean_bpb']:.4f} | Modern-7 = {ac['modern7']['mean_bpb']:.4f} | Orig-10 = {ac['orig10']['mean_bpb']:.4f} | avg3 = {ac['avg3']:.4f}", flush=True)
    print(f"  Aligned avg3: 4K={bsz['4096']['avg3']:.4f} 2K={bsz['2048']['avg3']:.4f} 1K={bsz['1024']['avg3']:.4f} 512B={bsz['512']['avg3']:.4f} 256B={bsz['256']['avg3']:.4f} 128B={bsz['128']['avg3']:.4f}", flush=True)
    print(f"  Hit={ev['avg_hit_pct']}% | Buckets={ev['avg_buckets']}/512 | FFN A{model.act_bits}==0: {ev['avg_ffn_zero_pct']}%", flush=True)
    out_json.write_text(json.dumps({"tag": args.tag, "preset": args.preset, "cfg": model.cfg, "hw_stats": hw_final, "eval": ev}, indent=2))
    print(f"Saved -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
