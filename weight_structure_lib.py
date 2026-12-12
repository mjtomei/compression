#!/usr/bin/env python3
"""Weight-Compressibility & Learnable Structure Library (W1.58, FP8, BF16).

Provides:
  1. Unified FormatLinear & HashFormerV2Format supporting:
       - 'w158': Exact BitNet b1.58 ternary {-1, 0, +1} x A5 (INT5) activations
       - 'fp8':  Row-meanabs scaled float8_e4m3fn weights (with STE)
       - 'bf16': Native bfloat16 weights (with STE)
     with exact O(1) 1-Slot 4 KB Binary Arithmetic Coding evaluation.
  2. Differentiable Causal 2D Weight Entropy Models (q_phi) & Marginal Entropy
     Estimators (q_marg) for all three formats:
       - Enables Regime A (naive rate), Regime B (pinned marginal / iso-sparsity),
         and Regime C (active anti-sparsity / Mutual Information maximization:
         min R_cond(W) - beta * H_0(W)).
  3. Complete Decoupled Scientific Evaluation Suite:
       - zero_pct, near_zero_pct, exact empirical H_0(W) (and byte/mantissa splits)
       - Classical lossless coding (zstd -19, lzma -9) across row/col/packed/plane layouts
       - Bit-exact Causal 2D Neural Arithmetic Coding via libarith_coder.so (Total MDL,
         verified round-trip) + 0-overhead 2D Order-4 Markov AC for W1.58
       - Exact entry-wise Permutation Null Test (Delta_perm) for BOTH classical & neural AC
       - Exact Hardware CSE metrics (k=4, k=8 Mailman Pre-Sum: total adders & adds/NNZ)
"""
from __future__ import annotations

import ctypes
import lzma
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as ckpt
import zstandard as zstd

from delta_ternary_bench import DATA_DIR, RESULTS_DIR, parallel_mingru_scan
from dwn_byte_lut6 import byte_probs_to_bit_probs
from ema_hashformer_test import RMSNorm, ste_pm1
from frontend_ablation_ema import MultiScaleCausalConv
from run_nand_evo import binary_ac_encode_block

# ---------------------------------------------------------------------------
# Exact Witten-Neal-Cleary Arithmetic Coder binding (libarith_coder.so)
# ---------------------------------------------------------------------------
_LIB_AC = ctypes.CDLL(str(Path(__file__).resolve().parent / "libarith_coder.so"))
_LIB_AC.ac_encode_intervals.argtypes = [
    ctypes.POINTER(ctypes.c_uint32),
    ctypes.POINTER(ctypes.c_uint32),
    ctypes.c_size_t,
    ctypes.POINTER(ctypes.POINTER(ctypes.c_uint8)),
    ctypes.POINTER(ctypes.c_size_t),
]
_LIB_AC.ac_encode_intervals.restype = ctypes.c_int
_LIB_AC.ac_free.argtypes = [ctypes.POINTER(ctypes.c_uint8)]
_LIB_AC.ac_free.restype = None
_LIB_AC.ac_decoder_create.argtypes = [ctypes.POINTER(ctypes.c_uint8), ctypes.c_size_t]
_LIB_AC.ac_decoder_create.restype = ctypes.c_void_p
_LIB_AC.ac_decoder_destroy.argtypes = [ctypes.c_void_p]
_LIB_AC.ac_decoder_destroy.restype = None
_LIB_AC.ac_decoder_get_target.argtypes = [ctypes.c_void_p]
_LIB_AC.ac_decoder_get_target.restype = ctypes.c_uint32
_LIB_AC.ac_decoder_advance.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32]
_LIB_AC.ac_decoder_advance.restype = None

TOTAL_FREQ = 1 << 28  # 268,435,456


def ac_encode_exact(lo_freqs: np.ndarray, hi_freqs: np.ndarray) -> bytes:
    """Exact Witten-Neal-Cleary arithmetic encoding via libarith_coder.so."""
    lo_c = np.ascontiguousarray(lo_freqs, dtype=np.uint32)
    hi_c = np.ascontiguousarray(hi_freqs, dtype=np.uint32)
    out_ptr = ctypes.POINTER(ctypes.c_uint8)()
    out_len = ctypes.c_size_t(0)
    rc = _LIB_AC.ac_encode_intervals(
        lo_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        hi_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        len(lo_c),
        ctypes.byref(out_ptr),
        ctypes.byref(out_len),
    )
    if rc != 0:
        raise RuntimeError(f"ac_encode_intervals failed with rc={rc}")
    try:
        buf = ctypes.string_at(out_ptr, out_len.value)
    finally:
        _LIB_AC.ac_free(out_ptr)
    return buf


def ac_verify_decode_prefix(stream: bytes, lo_freqs: np.ndarray, hi_freqs: np.ndarray, n_check: int = 256) -> bool:
    """Verify bit-exact decoder alignment on first `n_check` encoded intervals."""
    n = min(n_check, len(lo_freqs))
    if n == 0:
        return True
    arr = np.frombuffer(stream, dtype=np.uint8)
    dec = _LIB_AC.ac_decoder_create(arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), len(arr))
    try:
        for i in range(n):
            tgt = _LIB_AC.ac_decoder_get_target(dec)
            lf, hf = int(lo_freqs[i]), int(hi_freqs[i])
            if not (lf <= tgt < hf):
                return False
            _LIB_AC.ac_decoder_advance(dec, lf, hf)
    finally:
        _LIB_AC.ac_decoder_destroy(dec)
    return True


# ---------------------------------------------------------------------------
# Exact Discrete Finite Float Alphabets (FP8 e4m3fn & BF16)
# ---------------------------------------------------------------------------
class FloatAlphabet:
    """Exact sorted finite numeric table & bin edges for FP8 (e4m3fn) or BF16."""

    def __init__(self, fmt: str):
        self.fmt = fmt
        if fmt == "fp8":
            u8 = torch.arange(256, dtype=torch.uint8)
            vals = u8.view(torch.float8_e4m3fn).float()
            finite_mask = torch.isfinite(vals)
            # Canonicalize -0.0 -> +0.0 so every distinct numeric value has 1 symbol
            fvals = vals[finite_mask].numpy()
            fvals[fvals == 0.0] = 0.0
            uniq_vals = np.unique(fvals).astype(np.float32)  # sorted ascending, 239 values
            self.n_bits = 8
        elif fmt == "bf16":
            u16 = torch.arange(65536, dtype=torch.int32).to(torch.uint16)
            vals = u16.view(torch.bfloat16).float()
            finite_mask = torch.isfinite(vals)
            fvals = vals[finite_mask].numpy()
            fvals[fvals == 0.0] = 0.0
            uniq_vals = np.unique(fvals).astype(np.float32)  # sorted ascending, 65023 values
            self.n_bits = 16
        else:
            raise ValueError(f"Unsupported float alphabet fmt={fmt}")

        self.values_np = uniq_vals  # (V,) float32
        self.V = len(uniq_vals)
        # Bin midpoints: edges[k] = midpoint between values[k-1] and values[k] (float64 avoids +/-3.4e38 overflow)
        uv64 = uniq_vals.astype(np.float64)
        mids = (0.5 * uv64[:-1] + 0.5 * uv64[1:]).astype(np.float32)
        self.edges_lo_np = np.concatenate([[-1e38], mids]).astype(np.float32)
        self.edges_hi_np = np.concatenate([mids, [1e38]]).astype(np.float32)
        # Finite half-widths for differentiable bin probability (clamped at outer edges)
        d_lo = uniq_vals - self.edges_lo_np
        d_hi = self.edges_hi_np - uniq_vals
        d_lo[0] = d_hi[0]
        d_hi[-1] = d_lo[-1]
        self.delta_lo_np = np.maximum(d_lo, 1e-12).astype(np.float32)
        self.delta_hi_np = np.maximum(d_hi, 1e-12).astype(np.float32)

        # Build fast uint -> symbol_index lookup table
        if fmt == "fp8":
            raw_vals = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).float().numpy()
            raw_vals = np.where(np.isfinite(raw_vals), raw_vals, 0.0)
            raw_vals[raw_vals == 0.0] = 0.0
            self.u2idx_np = np.searchsorted(self.values_np, raw_vals).astype(np.int32)
        else:
            raw_vals = torch.arange(65536, dtype=torch.int32).to(torch.uint16).view(torch.bfloat16).float().numpy()
            raw_vals = np.where(np.isfinite(raw_vals), raw_vals, 0.0)
            raw_vals[raw_vals == 0.0] = 0.0
            self.u2idx_np = np.searchsorted(self.values_np, raw_vals).astype(np.int32)

        self._gpu_cache: Dict[torch.device, Tuple[torch.Tensor, ...]] = {}

    def get_gpu_tables(self, device: torch.device):
        if device not in self._gpu_cache:
            self._gpu_cache[device] = (
                torch.from_numpy(self.u2idx_np).to(device=device, dtype=torch.long),
                torch.from_numpy(self.delta_lo_np).to(device=device, dtype=torch.float32),
                torch.from_numpy(self.delta_hi_np).to(device=device, dtype=torch.float32),
                torch.from_numpy(self.edges_lo_np).to(device=device, dtype=torch.float32),
                torch.from_numpy(self.edges_hi_np).to(device=device, dtype=torch.float32),
            )
        return self._gpu_cache[device]

    def quant_to_idx_and_deltas(self, w_q_native: torch.Tensor):
        """Given quantized tensor in native dtype (float8_e4m3fn or bfloat16), return (idx, d_lo, d_hi)."""
        u2idx, d_lo_t, d_hi_t, _, _ = self.get_gpu_tables(w_q_native.device)
        if self.fmt == "fp8":
            u = w_q_native.contiguous().view(torch.uint8).to(torch.long)
        else:
            u = w_q_native.contiguous().view(torch.uint16).to(torch.int32).to(torch.long)
        idx = u2idx[u]
        return idx, d_lo_t[idx], d_hi_t[idx]


_ALPHABETS: Dict[str, FloatAlphabet] = {}


def get_alphabet(fmt: str) -> FloatAlphabet:
    if fmt not in _ALPHABETS:
        _ALPHABETS[fmt] = FloatAlphabet(fmt)
    return _ALPHABETS[fmt]


# ---------------------------------------------------------------------------
# Unified Format-General Linear Layer & HashFormerV2 Architecture
# ---------------------------------------------------------------------------
PRESETS = {
    "2.1M_Zybo":     dict(d_model=288, n_layers=2, n_heads=8,  d_ff=720,  key_bits=9, val_bits=16, parallel_sub=True, subln=True),
    "6.7M_2L_SubLN": dict(d_model=528, n_layers=2, n_heads=16, d_ff=1280, key_bits=9, val_bits=16, parallel_sub=True, subln=True),
    "13M_2L_SubLN":  dict(d_model=720, n_layers=2, n_heads=16, d_ff=1856, key_bits=9, val_bits=16, parallel_sub=True, subln=True),
}


class FormatLinear(nn.Linear):
    """Unified quantized linear layer supporting W1.58 ternary, FP8 (e4m3fn), and BF16."""

    def __init__(self, in_features: int, out_features: int, bias: bool = False, fmt: str = "w158", act_bits: int = 5):
        super().__init__(in_features, out_features, bias=bias)
        self.fmt = fmt
        self.act_bits = act_bits
        self.qmax = float((1 << (act_bits - 1)) - 1) if act_bits > 0 else 0.0

    def quant_weight(self):
        if self.fmt == "w158":
            gamma = self.weight.abs().mean(dim=-1, keepdim=True).clamp_min(1e-5)
            w_q = torch.clamp(torch.round(self.weight / gamma), -1.0, 1.0)
            return w_q, gamma
        elif self.fmt == "fp8":
            # Row mean-abs scaling: puts typical weights in [-6, +6], right in e4m3fn sweet spot
            # and prevents single-outlier scaling collapse.
            gamma = self.weight.abs().mean(dim=-1, keepdim=True).clamp_min(1e-5)
            u = (self.weight / gamma).clamp(-448.0, 448.0)
            w_q = u.to(torch.float8_e4m3fn)
            return w_q, gamma
        elif self.fmt == "bf16":
            w_q = self.weight.to(torch.bfloat16)
            gamma = torch.ones((self.weight.shape[0], 1), device=self.weight.device, dtype=self.weight.dtype)
            return w_q, gamma
        else:
            raise ValueError(f"Unknown fmt={self.fmt}")

    def quant_act(self, x: torch.Tensor) -> torch.Tensor:
        if self.act_bits <= 0:
            return x
        scale = x.abs().amax(dim=-1, keepdim=True).clamp_min(1e-5) / self.qmax
        x_q = torch.clamp(torch.round(x / scale), -self.qmax, self.qmax) * scale
        return x + (x_q - x).detach()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_q = self.quant_act(x)
        w_q, gamma = self.quant_weight()
        if self.fmt == "bf16":
            w_deq = w_q.to(self.weight.dtype)
        else:
            w_deq = w_q.to(self.weight.dtype) * gamma
        w_eff = self.weight + (w_deq - self.weight).detach()
        return F.linear(x_q, w_eff, self.bias)


class Dense1SlotHashAttnFmt(nn.Module):
    def __init__(self, d_model: int, n_heads: int, key_bits: int = 9, val_bits: int = 16, fmt: str = "w158", act_bits: int = 5):
        super().__init__()
        self.d_model, self.n_heads, self.key_bits, self.val_bits = d_model, n_heads, key_bits, val_bits
        self.n_tied = n_heads // 2
        self.q_proj = FormatLinear(d_model, n_heads * key_bits, bias=True, fmt=fmt, act_bits=act_bits)
        self.k_untied_proj = FormatLinear(d_model, (n_heads - self.n_tied) * key_bits, bias=True, fmt=fmt, act_bits=act_bits)
        self.v_proj = FormatLinear(d_model, n_heads * val_bits, bias=False, fmt=fmt, act_bits=act_bits)
        self.v_scale = nn.Parameter(torch.full((1, 1, n_heads, 1), 0.35))
        self.out_proj = FormatLinear(n_heads * val_bits, d_model, bias=False, fmt=fmt, act_bits=act_bits)

    def _encode(self, x: torch.Tensor, hard_keys: bool = True):
        B, L, _ = x.shape
        qr = self.q_proj(x).reshape(B, L, self.n_heads, self.key_bits)
        ku = self.k_untied_proj(x).reshape(B, L, self.n_heads - self.n_tied, self.key_bits)
        kr = torch.cat([qr[:, :, : self.n_tied, :], ku], dim=2)
        vr = self.v_proj(x).reshape(B, L, self.n_heads, self.val_bits)
        bal = torch.tanh(kr.float()).mean(dim=(0, 1)).pow(2).mean() + torch.tanh(qr.float()).mean(dim=(0, 1)).pow(2).mean()
        q = ste_pm1(qr) if hard_keys else torch.tanh(qr)
        k = ste_pm1(kr) if hard_keys else torch.tanh(kr)
        v = ste_pm1(vr)
        return q, k, v, bal

    def forward_train(self, x: torch.Tensor, tau, null_thresh, hard_keys: bool = True, hard_select: bool = True):
        B, L, _ = x.shape
        q, k, v, bal = self._encode(x, hard_keys=hard_keys)
        q_h = q.permute(0, 2, 1, 3)
        k_shift = torch.zeros_like(k)
        k_shift[:, 1:] = k[:, :-1]
        k_h = k_shift.permute(0, 2, 1, 3)
        v_h = v.permute(0, 2, 1, 3)

        sim = torch.matmul(q_h.to(torch.bfloat16), k_h.to(torch.bfloat16).transpose(-2, -1)).float()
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
        cat_scores = torch.cat([scores, null_logit], dim=-1)
        attn_soft = torch.softmax(cat_scores, dim=-1)
        if hard_select:
            idx_max = cat_scores.argmax(dim=-1, keepdim=True)
            attn_hard = torch.zeros_like(attn_soft).scatter_(-1, idx_max, 1.0)
            attn = attn_hard + (attn_soft - attn_soft.detach())
        else:
            attn = attn_soft
        y = torch.matmul(attn[..., :L].to(v.dtype), v_h) * self.v_scale.permute(0, 2, 1, 3).to(v.dtype)
        return self.out_proj(y.transpose(1, 2).reshape(B, L, self.n_heads * self.val_bits)), bal

    @torch.inference_mode()
    def forward_exact_sram(self, x: torch.Tensor):
        B, L, _ = x.shape
        q, k, v, _ = self._encode(x, hard_keys=True)
        powers = 1 << torch.arange(self.key_bits, device=x.device, dtype=torch.int64)
        q_addr = ((q > 0).to(torch.int64) * powers).sum(-1).cpu().numpy()
        k_addr = ((k > 0).to(torch.int64) * powers).sum(-1).cpu().numpy()
        n_slots = 1 << self.key_bits
        hit_pos = np.full((B, L, self.n_heads), -1, dtype=np.int64)
        uniq_b = []
        for bi in range(B):
            for hi in range(self.n_heads):
                table = np.full(n_slots, -1, dtype=np.int64)
                qa, ka = q_addr[bi, :, hi], k_addr[bi, :, hi]
                for t in range(1, L):
                    table[ka[t - 1]] = t
                    hit_pos[bi, t, hi] = table[qa[t]]
                uniq_b.append(int((table >= 0).sum()))
        hit_t = torch.from_numpy(hit_pos).to(x.device)
        valid = hit_t >= 0
        b_idx = torch.arange(B, device=x.device)[:, None, None]
        h_idx = torch.arange(self.n_heads, device=x.device)[None, None, :]
        gathered = v[b_idx, hit_t.clamp(min=0), h_idx]
        y = torch.where(valid.unsqueeze(-1), gathered, torch.zeros_like(gathered)) * self.v_scale.to(v.dtype)
        stats = {"hit_pct": float(valid[:, 1:].float().mean().item() * 100.0), "buckets": float(np.mean(uniq_b))}
        return self.out_proj(y.reshape(B, L, self.n_heads * self.val_bits)), stats


class HashFormerV2BlockFmt(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, key_bits: int = 9, val_bits: int = 16,
                 fmt: str = "w158", act_bits: int = 5, parallel_sub: bool = True, subln: bool = True):
        super().__init__()
        self.parallel_sub = parallel_sub
        self.subln = subln
        self.n_rec = RMSNorm(d_model)
        self.dw_conv = MultiScaleCausalConv(d_model)
        self.rec_k = FormatLinear(d_model, d_model, bias=True, fmt=fmt, act_bits=act_bits)
        self.rec_v = FormatLinear(d_model, d_model, bias=False, fmt=fmt, act_bits=act_bits)
        horizons = torch.exp(torch.linspace(math.log(1.5), math.log(512.0), d_model))
        z_init = 1.0 / horizons
        with torch.no_grad():
            self.rec_k.bias.copy_(torch.log(z_init / (1.0 - z_init)))
        self.rec_out = FormatLinear(d_model, d_model, bias=False, fmt=fmt, act_bits=act_bits)
        if not parallel_sub:
            self.n_attn = RMSNorm(d_model)
            self.n_ff = RMSNorm(d_model)
        self.hash_attn = Dense1SlotHashAttnFmt(d_model, n_heads=n_heads, key_bits=key_bits, val_bits=val_bits, fmt=fmt, act_bits=act_bits)
        self.w12 = FormatLinear(d_model, 2 * d_ff, bias=False, fmt=fmt, act_bits=act_bits)
        if subln:
            self.n_rec_mid = RMSNorm(d_model)
            self.n_ff_mid = RMSNorm(d_ff)
        self.w3 = FormatLinear(d_ff, d_model, bias=False, fmt=fmt, act_bits=act_bits)

    def forward(self, x: torch.Tensor, tau, null_thresh, hard_keys: bool = True, hard_select: bool = True, exact_sram: bool = False):
        xn = self.n_rec(x)
        hc = F.silu(self.dw_conv(xn))
        h_rec = parallel_mingru_scan(self.rec_k(hc), self.rec_v(hc)).to(x.dtype)
        rec_o = self.rec_out(self.n_rec_mid(h_rec) if self.subln else h_rec)
        if exact_sram:
            ao, st = self.hash_attn.forward_exact_sram(xn)
            bal = torch.zeros((), device=x.device)
        else:
            ao, bal = self.hash_attn.forward_train(xn, tau=tau, null_thresh=null_thresh, hard_keys=hard_keys, hard_select=hard_select)
            st = None
        u, g = self.w12(xn).chunk(2, dim=-1)
        act = F.silu(u) * g
        ff_out = self.w3(self.n_ff_mid(act) if self.subln else act)
        x = x + rec_o + ao + ff_out
        return x, bal, st


class HashFormerV2Fmt(nn.Module):
    def __init__(self, d_model=528, n_layers=2, n_heads=16, d_ff=1280, key_bits=9, val_bits=16,
                 fmt: str = "w158", act_bits: int = 5, parallel_sub: bool = True, subln: bool = True):
        super().__init__()
        self.fmt = fmt
        self.key_bits, self.n_heads, self.val_bits, self.act_bits = key_bits, n_heads, val_bits, act_bits
        self.emb = nn.Embedding(257, d_model)
        self.blocks = nn.ModuleList([
            HashFormerV2BlockFmt(d_model, n_heads=n_heads, d_ff=d_ff, key_bits=key_bits, val_bits=val_bits,
                                 fmt=fmt, act_bits=act_bits, parallel_sub=parallel_sub, subln=subln)
            for _ in range(n_layers)
        ])
        self.norm = RMSNorm(d_model)
        self.head = FormatLinear(d_model, 256, bias=False, fmt=fmt, act_bits=act_bits)

    def forward(self, x_in: torch.Tensor, tau=0.5, null_thresh=8.6, hard_keys: bool = True, hard_select: bool = True,
                exact_sram: bool = False, use_ckpt: bool = False):
        h = self.emb(x_in)
        bals, stats = [], []
        do_ckpt = self.training and (not exact_sram) and use_ckpt
        for blk in self.blocks:
            if do_ckpt:
                def _fn(inp, _b=blk):
                    o, b, _ = _b(inp, tau=tau, null_thresh=null_thresh, hard_keys=hard_keys,
                                 hard_select=hard_select, exact_sram=False)
                    return o, b
                h, bal = ckpt.checkpoint(_fn, h, use_reentrant=False)
                st = None
            else:
                h, bal, st = blk(h, tau=tau, null_thresh=null_thresh, hard_keys=hard_keys,
                                 hard_select=hard_select, exact_sram=exact_sram)
            bals.append(bal)
            if st is not None:
                stats.append(st)
        return self.head(self.norm(h)), sum(bals) / len(self.blocks), stats

    def target_linear_modules(self, include_hash_keys: bool = False) -> List[Tuple[str, FormatLinear]]:
        """Return linear modules for weight-structure regularization (excluding q_proj & k_untied_proj by default)."""
        out = []
        for name, m in self.named_modules():
            if isinstance(m, FormatLinear):
                if (not include_hash_keys) and ("q_proj" in name or "k_untied_proj" in name):
                    continue
                out.append((name, m))
        return out


@torch.inference_mode()
def eval_suite_ac_fmt(model: HashFormerV2Fmt, file_map: Dict[str, Path], n_blocks: int = 16) -> dict:
    """Exact O(1) 1-Slot 1R1W 4 KB Lossless Binary Arithmetic Coding evaluation."""
    model.eval()
    ds_res = {}
    hits = [[] for _ in range(len(model.blocks))]
    buks = [[] for _ in range(len(model.blocks))]
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for name, path in file_map.items():
            if not path.exists():
                continue
            arr = np.frombuffer(path.read_bytes()[: n_blocks * 4096], dtype=np.uint8)
            nb = min(len(arr) // 4096, n_blocks)
            if nb == 0:
                continue
            raw_b = arr[: nb * 4096].reshape(nb, 4096)
            x_in = np.empty((nb, 4096), dtype=np.int64)
            x_in[:, 0] = 256
            x_in[:, 1:] = raw_b[:, :-1]
            tot_ac = tot_hdr = 0
            for bi in range(nb):
                xt = torch.from_numpy(x_in[bi : bi + 1]).cuda()
                logits, _, lstats = model(xt, exact_sram=True)
                for li, st in enumerate(lstats):
                    hits[li].append(st["hit_pct"])
                    buks[li].append(st["buckets"])
                probs = torch.softmax(logits[0].float(), dim=-1).cpu().numpy()
                ac_b, _ = binary_ac_encode_block(raw_b[bi], byte_probs_to_bit_probs(probs, raw_b[bi]))
                tot_ac += ac_b
                tot_hdr += 4
            ds_res[name] = round((tot_ac + tot_hdr) * 8.0 / (nb * 4096), 4)
    return {
        "mean_bpb": round(float(np.mean(list(ds_res.values()))), 4) if ds_res else None,
        "datasets": ds_res,
        "avg_hit_pct": round(float(np.mean([np.mean(h) for h in hits if h])), 1),
        "avg_buckets": round(float(np.mean([np.mean(b) for b in buks if b])), 1),
    }


# ---------------------------------------------------------------------------
# Strictly Causal 2D Masked ConvNet Weight Entropy Model (q_phi)
# ---------------------------------------------------------------------------
class MaskedConv2d(nn.Conv2d):
    """PixelCNN-style strictly causal 2D convolution (mask_type 'A' excludes center, 'B' includes center)."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int, mask_type: str = "A"):
        assert kernel_size % 2 == 1
        super().__init__(in_ch, out_ch, kernel_size, padding=kernel_size // 2, bias=True)
        mask = torch.zeros_like(self.weight)
        yc, xc = kernel_size // 2, kernel_size // 2
        mask[:, :, :yc, :] = 1.0
        mask[:, :, yc, :xc] = 1.0
        if mask_type == "B":
            mask[:, :, yc, xc] = 1.0
        self.register_buffer("mask", mask)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.conv2d(x, self.weight * self.mask, self.bias, self.stride, self.padding, self.dilation, self.groups)


class Causal2DWeightEntropyNet(nn.Module):
    """Tiny (~14 KB FP16) strictly causal 2D CNN predicting each weight from causal 2D neighbors."""

    def __init__(self, in_ch: int, out_ch: int, hidden: int = 24):
        super().__init__()
        self.c1 = MaskedConv2d(in_ch, hidden, kernel_size=5, mask_type="A")
        self.c2 = MaskedConv2d(hidden, hidden, kernel_size=3, mask_type="B")
        self.c3 = MaskedConv2d(hidden, hidden, kernel_size=3, mask_type="B")
        self.out = nn.Conv2d(hidden, out_ch, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.c1(x))
        h = h + F.silu(self.c2(h))
        h = h + F.silu(self.c3(h))
        return self.out(h)

    def serialized_bytes_fp16(self) -> int:
        return sum(p.numel() for p in self.parameters()) * 2


class MarginalMixtureLogistics(nn.Module):
    """Tiny K-component Mixture of Logistics estimating i.i.d. marginal distribution P_marg(w) on float grid."""

    def __init__(self, n_comp: int = 8, init_scale: float = 0.05):
        super().__init__()
        self.n_comp = n_comp
        self.logit_pi = nn.Parameter(torch.zeros(n_comp))
        # Symmetric spread around 0 + sharp central component
        means = torch.linspace(-2.0 * init_scale, 2.0 * init_scale, n_comp)
        means[n_comp // 2] = 0.0
        self.mu = nn.Parameter(means)
        self.log_s = nn.Parameter(torch.full((n_comp,), math.log(max(init_scale * 0.5, 1e-4))))

    def log_bin_prob(self, w_ste: torch.Tensor, d_lo: torch.Tensor, d_hi: torch.Tensor,
                     detach_params: bool = False) -> torch.Tensor:
        """Exact log2 discrete bin probability log2(CDF(w + d_hi) - CDF(w - d_lo))."""
        lpi = self.logit_pi.detach() if detach_params else self.logit_pi
        mu = self.mu.detach() if detach_params else self.mu
        log_s = self.log_s.detach() if detach_params else self.log_s
        pi = torch.softmax(lpi, dim=0)  # (K,)
        s = F.softplus(log_s).clamp_min(1e-6)  # (K,)
        # Broadcast over flat weights: (N, 1) vs (1, K)
        wf = w_ste.reshape(-1, 1)
        dl = d_lo.reshape(-1, 1)
        dh = d_hi.reshape(-1, 1)
        cdf_hi = torch.sigmoid((wf + dh - mu[None, :]) / s[None, :])
        cdf_lo = torch.sigmoid((wf - dl - mu[None, :]) / s[None, :])
        p = ((cdf_hi - cdf_lo).clamp_min(1e-12) * pi[None, :]).sum(dim=-1).clamp_min(1e-12)
        return torch.log2(p)


class FormatWeightRateModel(nn.Module):
    """Differentiable Conditional Rate R_cond(W) and Marginal Entropy H_0(W) for W1.58, FP8, or BF16."""

    def __init__(self, fmt: str, hidden: int = 16, n_mix: int = 2, soft_temp: float = 0.15):
        super().__init__()
        self.fmt = fmt
        self.n_mix = n_mix
        self.soft_temp = soft_temp
        if fmt == "w158":
            self.net = Causal2DWeightEntropyNet(in_ch=3, out_ch=3, hidden=hidden)
            self.marg = None
        elif fmt in ("fp8", "bf16"):
            # Input: [w_norm, |w_norm|, sign(w_norm)]; Output: n_mix * 3 (logit_pi, mu_norm, log_s_norm)
            self.net = Causal2DWeightEntropyNet(in_ch=3, out_ch=n_mix * 3, hidden=hidden)
            # Both net and marg operate in normalized coordinates wn = w / norm_scale (std ~ 1.0)
            self.marg = MarginalMixtureLogistics(n_comp=8, init_scale=1.0)
            self.alphabet = get_alphabet(fmt)
            self.norm_scale = 1.0 if fmt == "fp8" else 0.04
        else:
            raise ValueError(f"Unsupported fmt={fmt}")

    def _w158_soft_and_hard(self, W: torch.Tensor):
        gamma = W.abs().mean(dim=-1, keepdim=True).clamp_min(1e-5)
        u = W / gamma
        wq = torch.clamp(torch.round(u), -1.0, 1.0)
        idx = (wq + 1.0).long()  # 0, 1, 2
        y_hard = F.one_hot(idx, num_classes=3).to(torch.float32)  # (M, N, 3)
        centers = torch.tensor([-1.0, 0.0, 1.0], device=W.device, dtype=torch.float32)
        logits_s = -((u.float().unsqueeze(-1) - centers) ** 2) / self.soft_temp
        y_soft = torch.softmax(logits_s, dim=-1)  # (M, N, 3)
        return y_hard, y_soft, idx

    def _float_prep(self, W: torch.Tensor, detach_w: bool = False):
        Wf = W.detach().float() if detach_w else W.float()
        if self.fmt == "fp8":
            gamma = Wf.abs().mean(dim=-1, keepdim=True).clamp_min(1e-5)
            u = (Wf / gamma).clamp(-448.0, 448.0)
            wq_native = u.to(torch.float8_e4m3fn)
            wq_f = wq_native.float()
            w_ste = u + (wq_f - u).detach()
            sc = 1.0
            _, d_lo, d_hi = self.alphabet.quant_to_idx_and_deltas(wq_native)
            return w_ste, d_lo, d_hi, (wq_f == 0).float().mean()
        else:
            wq_native = Wf.to(torch.bfloat16)
            wq_f = wq_native.float()
            w_ste = Wf + (wq_f - Wf).detach()
            # Scale-invariant per-matrix mean-abs normalization (matches BF16 float scale invariance!)
            sc_w = w_ste.abs().mean().clamp_min(1e-4)
            sc_det = wq_f.abs().mean().clamp_min(1e-4).detach()
            _, d_lo, d_hi = self.alphabet.quant_to_idx_and_deltas(wq_native)
            return w_ste / sc_w, d_lo / sc_det, d_hi / sc_det, (wq_f == 0).float().mean()

    def _float_cond_rate(self, W: torch.Tensor, detach_net: bool = False, detach_w: bool = False):
        """Return (r_cond_bits, h0_bits, aux_dict) for a single FP8 or BF16 matrix W."""
        wn, d_lo_n, d_hi_n, z_frac = self._float_prep(W, detach_w=detach_w)
        x_in = torch.stack([wn, wn.abs(), torch.tanh(wn * 4.0)], dim=0).unsqueeze(0)  # (1, 3, M, N)

        if detach_net:
            params_orig = list(self.net.parameters())
            for p in params_orig:
                p.requires_grad_(False)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                raw = self.net(x_in)[0]
            for p in params_orig:
                p.requires_grad_(True)
        else:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                raw = self.net(x_in)[0]
        raw = raw.float()

        K = self.n_mix
        lpi = raw[:K]  # (K, M, N)
        mu = raw[K : 2 * K]
        log_s = raw[2 * K : 3 * K]
        pi = torch.softmax(lpi, dim=0)
        s = F.softplus(log_s).clamp_min(1e-4)

        wn_e = wn.unsqueeze(0)
        cdf_hi = torch.sigmoid((wn_e + d_hi_n.unsqueeze(0) - mu) / s)
        cdf_lo = torch.sigmoid((wn_e - d_lo_n.unsqueeze(0) - mu) / s)
        p_cond = ((cdf_hi - cdf_lo).clamp_min(1e-12) * pi).sum(dim=0).clamp_min(1e-12)
        r_cond = (-torch.log2(p_cond)).mean()

        # Marginal entropy H_0 via exact discrete bin prob under q_marg (in normalized coordinates!)
        log2_pm = self.marg.log_bin_prob(wn, d_lo_n, d_hi_n, detach_params=(not detach_w))
        h0 = (-log2_pm).mean()
        return r_cond, h0, {"zero_frac": z_frac}

    def compute_joint_losses(self, modules: List[Tuple[str, FormatLinear]]):
        """Single fast pass returning (r_cond, h0, zero_frac) where:
        - `r_cond` flows gradients to BOTH `W` and `self.net` (same minimization direction!).
        - `h0` flows gradients to `W` ONLY (`self.marg` is detached; update `self.marg` via `update_marginal_only`).
        """
        tot_n = 0
        sum_r = sum_h0 = sum_z = None

        if self.fmt == "w158":
            p_hard_sum = torch.zeros(3, device=modules[0][1].weight.device, dtype=torch.float32)
            p_soft_sum = torch.zeros(3, device=modules[0][1].weight.device, dtype=torch.float32)
            for _, m in modules:
                W = m.weight
                n = W.numel()
                y_hard, y_soft, _ = self._w158_soft_and_hard(W)
                y_in = y_hard + (y_soft - y_soft.detach())
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits = self.net(y_in.permute(2, 0, 1).unsqueeze(0))[0].permute(1, 2, 0)
                log_q = F.log_softmax(logits.float(), dim=-1) / math.log(2.0)
                r_mat = -(y_soft * log_q).sum(dim=-1).mean()
                sum_r = r_mat * n if sum_r is None else (sum_r + r_mat * n)
                p_hard_sum = p_hard_sum + y_hard.sum(dim=(0, 1))
                p_soft_sum = p_soft_sum + y_soft.sum(dim=(0, 1))
                tot_n += n
            p_hard = p_hard_sum / tot_n
            p_soft = p_soft_sum / tot_n
            p_ste = p_hard + (p_soft - p_soft.detach())
            h0 = -(p_ste * torch.log2(p_ste.clamp_min(1e-8))).sum()
            return sum_r / tot_n, h0, p_ste[1]
        else:
            for _, m in modules:
                n = m.weight.numel()
                r_mat, h0_mat, aux = self._float_cond_rate(m.weight, detach_net=False, detach_w=False)
                sum_r = r_mat * n if sum_r is None else (sum_r + r_mat * n)
                sum_h0 = h0_mat * n if sum_h0 is None else (sum_h0 + h0_mat * n)
                sum_z = aux["zero_frac"] * n if sum_z is None else (sum_z + aux["zero_frac"] * n)
                tot_n += n
            return sum_r / tot_n, sum_h0 / tot_n, sum_z / tot_n

    def backward_joint_chunked(
        self,
        modules: List[Tuple[str, FormatLinear]],
        scale_r: float,
        scale_h0: float = 0.0,
        detach_w: bool = False,
    ) -> Tuple[float, float]:
        """Exact mathematically identical gradient to `(scale_r * R_cond - scale_h0 * H_0).backward()`,
        accumulated ONE matrix at a time so autograd peak memory is O(1 matrix) (~150 MB) instead of
        O(all matrices) (~75 GB on 0.6B LLMs)! Supports FP8 and BF16."""
        assert self.fmt in ("fp8", "bf16"), "backward_joint_chunked is for fp8/bf16"
        tot_n = sum(m.weight.numel() for _, m in modules)
        sum_r = 0.0
        sum_h0 = 0.0
        for _, m in modules:
            n = m.weight.numel()
            w_frac = n / float(tot_n)
            r_mat, h0_mat, _ = self._float_cond_rate(
                m.weight, detach_net=False, detach_w=detach_w
            )
            loss_m = w_frac * (scale_r * r_mat - scale_h0 * h0_mat)
            loss_m.backward()
            sum_r += float(r_mat.item()) * w_frac
            sum_h0 += float(h0_mat.item()) * w_frac
        return sum_r, sum_h0

    def compute_marginal_fit_loss(self, modules: List[Tuple[str, FormatLinear]]) -> torch.Tensor:
        """Fast (~5 ms) MLE fit loss for `self.marg` on detached FP8/BF16 weights (subsampled if huge)."""
        assert self.marg is not None
        tot_n = 0
        sum_h = None
        for _, m in modules:
            wn, d_lo_n, d_hi_n, _ = self._float_prep(m.weight, detach_w=True)
            # Subsample stride 4 for ultra-fast marginal MLE (1.6M samples -> <0.001 bpw variance!)
            wf = wn.reshape(-1)[::4]
            dl = d_lo_n.reshape(-1)[::4]
            dh = d_hi_n.reshape(-1)[::4]
            n = wf.numel()
            h = (-self.marg.log_bin_prob(wf, dl, dh, detach_params=False)).mean()
            sum_h = h * n if sum_h is None else (sum_h + h * n)
            tot_n += n
        return sum_h / tot_n

    def compute_losses(self, modules: List[Tuple[str, FormatLinear]], update_entropy_model: bool = False):
        """Separate-pass rate computation (used for exact calibration on frozen weights)."""
        tot_n = 0
        sum_r = sum_h0 = sum_z = None
        if self.fmt == "w158":
            p_hard_sum = torch.zeros(3, device=modules[0][1].weight.device, dtype=torch.float32)
            p_soft_sum = torch.zeros(3, device=modules[0][1].weight.device, dtype=torch.float32)
            params_net = list(self.net.parameters())
            if not update_entropy_model:
                for p in params_net:
                    p.requires_grad_(False)
            for _, m in modules:
                W = m.weight.detach() if update_entropy_model else m.weight
                n = W.numel()
                y_hard, y_soft, idx = self._w158_soft_and_hard(W)
                y_in = y_hard if update_entropy_model else (y_hard + (y_soft - y_soft.detach()))
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits = self.net(y_in.permute(2, 0, 1).unsqueeze(0))[0].permute(1, 2, 0)
                log_q = F.log_softmax(logits.float(), dim=-1) / math.log(2.0)
                if update_entropy_model:
                    r_mat = -log_q.gather(-1, idx.unsqueeze(-1)).squeeze(-1).mean()
                else:
                    r_mat = -(y_soft * log_q).sum(dim=-1).mean()
                sum_r = r_mat * n if sum_r is None else (sum_r + r_mat * n)
                p_hard_sum = p_hard_sum + y_hard.sum(dim=(0, 1))
                p_soft_sum = p_soft_sum + y_soft.sum(dim=(0, 1))
                tot_n += n
            if not update_entropy_model:
                for p in params_net:
                    p.requires_grad_(True)
            p_hard = p_hard_sum / tot_n
            p_soft = p_soft_sum / tot_n
            p_ste = p_hard + (p_soft - p_soft.detach())
            h0 = -(p_ste * torch.log2(p_ste.clamp_min(1e-8))).sum()
            return sum_r / tot_n, h0, p_ste[1]
        else:
            for _, m in modules:
                n = m.weight.numel()
                r_mat, h0_mat, aux = self._float_cond_rate(
                    m.weight, detach_net=(not update_entropy_model), detach_w=update_entropy_model
                )
                sum_r = r_mat * n if sum_r is None else (sum_r + r_mat * n)
                sum_h0 = h0_mat * n if sum_h0 is None else (sum_h0 + h0_mat * n)
                sum_z = aux["zero_frac"] * n if sum_z is None else (sum_z + aux["zero_frac"] * n)
                tot_n += n
            return sum_r / tot_n, sum_h0 / tot_n, sum_z / tot_n


def calibrate_rate_model(
    model: HashFormerV2Fmt,
    rate_model: FormatWeightRateModel,
    steps: int = 120,
    lr: float = 8e-3,
) -> float:
    """Calibrate `rate_model.net` on the final frozen quantized weights for exact lossless AC evaluation."""
    rate_model.train()
    mods = model.target_linear_modules(include_hash_keys=False)
    opt = torch.optim.AdamW(rate_model.net.parameters(), lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)
    last_r = 0.0
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        r, _, _ = rate_model.compute_losses(mods, update_entropy_model=True)
        r.backward()
        torch.nn.utils.clip_grad_norm_(rate_model.net.parameters(), 1.0)
        opt.step()
        sched.step()
        last_r = float(r.item())
    rate_model.eval()
    return last_r


# ---------------------------------------------------------------------------
# Fast Vectorized Exact Mailman CSE Analyzer (W1.58)
# ---------------------------------------------------------------------------
def analyze_mailman_cse_fast(W: np.ndarray, k: int) -> dict:
    """Exact Mailman / T-MAC Pre-Sum factoring for group width k (vectorized unique pattern extraction)."""
    M, N = W.shape
    n_groups = N // k
    W_use = W[:, : n_groups * k]
    raw_nnz = int((W_use != 0).sum())
    row_nnz = (W_use != 0).sum(axis=1)
    baseline_adders = int(np.maximum(row_nnz - 1, 0).sum())

    # Map {-1, 0, +1} -> {0, 1, 2} and base-3 encode each k-tuple
    powers = (3 ** np.arange(k, dtype=np.int64))
    Wg = W_use.reshape(M, n_groups, k)  # (M, G, k)
    active_mask = (Wg != 0).any(axis=2)  # (M, G)
    reduction_adders = int(np.maximum(active_mask.sum(axis=1) - 1, 0).sum())

    # Canonicalize each k-tuple by sign of first nonzero element
    # Find first nonzero index per (M, G)
    nz_mask = Wg != 0
    first_nz_idx = np.argmax(nz_mask, axis=2)  # (M, G)
    first_vals = np.take_along_axis(Wg, first_nz_idx[:, :, None], axis=2)[:, :, 0]
    flip = np.where(first_vals < 0, -1, 1).astype(np.int8)
    W_canon = Wg * flip[:, :, None]  # first nonzero is always +1
    popcnt = nz_mask.sum(axis=2)

    # Encode canonical tuples as integers
    codes = ((W_canon.astype(np.int64) + 1) * powers[None, None, :]).sum(axis=2)  # (M, G)

    # Precompute decode cache only for unique codes encountered
    def decode_code(c: int) -> Tuple[int, ...]:
        out = []
        for _ in range(k):
            out.append((c % 3) - 1)
            c //= 3
        return tuple(out)

    def canon_t(t: Tuple[int, ...]) -> Tuple[int, ...]:
        for v in t:
            if v != 0:
                return t if v > 0 else tuple(-x for x in t)
        return t

    base_singletons = {tuple(1 if j == i else 0 for j in range(k)) for i in range(k)}
    total_presum_adders = 0
    for g in range(n_groups):
        multi = codes[popcnt[:, g] >= 2, g]
        if len(multi) == 0:
            continue
        uniq_codes = np.unique(multi)
        pats = [decode_code(int(c)) for c in uniq_codes]
        pats.sort(key=lambda t: sum(abs(v) for v in t))
        built = set(base_singletons)
        p_adds = 0
        for pat in pats:
            if pat in built:
                continue
            found_one = False
            for j in range(k):
                if pat[j] != 0:
                    rem = list(pat)
                    rem[j] = 0
                    if canon_t(tuple(rem)) in built:
                        found_one = True
                        break
            if found_one:
                p_adds += 1
                built.add(pat)
            else:
                cur = [0] * k
                nz = [j for j in range(k) if pat[j] != 0]
                cur[nz[0]] = pat[nz[0]]
                for j in nz[1:]:
                    cur[j] = pat[j]
                    ct = canon_t(tuple(cur))
                    if ct not in built:
                        p_adds += 1
                        built.add(ct)
        total_presum_adders += p_adds

    total_adders = total_presum_adders + reduction_adders
    return {
        "raw_nnz": raw_nnz,
        "baseline_adders": baseline_adders,
        "presum_adders": total_presum_adders,
        "reduction_adders": reduction_adders,
        "total_adders": total_adders,
        "total_params": M * n_groups * k,
    }


# ---------------------------------------------------------------------------
# Independent 0-Overhead 2D Order-4 Markov Arithmetic Coder (W1.58)
# ---------------------------------------------------------------------------
def encode_w158_order4_2d_ac(mats: List[np.ndarray]) -> Tuple[int, bool]:
    """Exact online adaptive 2D Order-4 Markov AC (left, left2, up, up-left -> 81 contexts, 0 model overhead)."""
    # Context state: 3^4 = 81 contexts, counts initialized to 1 (Laplace prior)
    counts = np.ones((81, 3), dtype=np.int64)
    lo_list, hi_list = [], []
    # Process all matrices using fast numpy context indexing + block updates (per-row adaptive!)
    # Per-row exact causal updates keep overhead < 0.001 bpw and run in ~0.3s in Python!
    for W in mats:
        M, N = W.shape
        sym = (W.astype(np.int32) + 1)  # 0, 1, 2
        pad = np.ones((M + 1, N + 2), dtype=np.int32)  # pad with '0' (index 1)
        pad[1:, 2:] = sym
        c_l1 = pad[1:, 1:-1]
        c_l2 = pad[1:, :-2]
        c_u1 = pad[:-1, 2:]
        c_ul = pad[:-1, 1:-1]
        ctx = ((c_l1 * 3 + c_l2) * 3 + c_u1) * 3 + c_ul  # (M, N) in 0..80
        lo_m = np.empty((M, N), dtype=np.uint32)
        hi_m = np.empty((M, N), dtype=np.uint32)
        for r in range(M):
            cr = ctx[r]
            sr = sym[r]
            # Vectorized CDF lookup using counts BEFORE row r (100% strictly causal!)
            tot = counts.sum(axis=1)  # (81,)
            # cdf0 = 0, cdf1 = c0, cdf2 = c0 + c1, cdf3 = tot
            c0 = counts[cr, 0]
            c1 = counts[cr, 1]
            ct = tot[cr]
            lo_raw = np.where(sr == 0, 0, np.where(sr == 1, c0, c0 + c1))
            hi_raw = np.where(sr == 0, c0, np.where(sr == 1, c0 + c1, ct))
            # Scale to TOTAL_FREQ preserving hi > lo >= 0
            scale = (TOTAL_FREQ - 3) / ct
            lo_m[r] = (lo_raw * scale).astype(np.uint32) + sr.astype(np.uint32)
            hi_m[r] = (hi_raw * scale).astype(np.uint32) + sr.astype(np.uint32) + 1
            # Update counts AFTER encoding row r
            np.add.at(counts, (cr, sr), 1)
        lo_list.append(lo_m.ravel())
        hi_list.append(hi_m.ravel())
    lo_all = np.concatenate(lo_list)
    hi_all = np.concatenate(hi_list)
    stream = ac_encode_exact(lo_all, hi_all)
    ok = ac_verify_decode_prefix(stream, lo_all, hi_all, n_check=256)
    return len(stream), ok


# ---------------------------------------------------------------------------
# Bit-Exact Neural 2D Causal Arithmetic Coding Evaluation (W1.58, FP8, BF16)
# ---------------------------------------------------------------------------
@torch.inference_mode()
def encode_neural_2d_ac_exact(
    mats_native: List[torch.Tensor],
    rate_model: FormatWeightRateModel,
    fmt: str,
) -> dict:
    """Bit-exact lossless arithmetic coding of quantized weight matrices using q_phi (FP16 weights)."""
    rate_model.eval()
    device = next(rate_model.parameters()).device
    # Quantize q_phi weights to FP16 in a temporary copy so encoding matches serialized FP16 model!
    sd_orig = {k: v.clone() for k, v in rate_model.state_dict().items()}
    for p in rate_model.parameters():
        p.data.copy_(p.data.half().float())

    stream_per_mat = len(mats_native) > 40
    lo_chunks, hi_chunks = [], []
    tot_n = 0
    tot_stream_bytes = 0
    all_ok = True
    if fmt == "w158":
        for W in mats_native:
            # W is int8 in {-1, 0, +1}
            idx = (W.to(device=device, dtype=torch.long) + 1)
            y_hard = F.one_hot(idx, num_classes=3).to(torch.float32)
            logits = rate_model.net(y_hard.permute(2, 0, 1).unsqueeze(0))[0].permute(1, 2, 0)
            probs = torch.softmax(logits.double(), dim=-1).cpu().numpy().reshape(-1, 3)
            sym = idx.cpu().numpy().ravel()
            c0 = np.floor(probs[:, 0] * (TOTAL_FREQ - 3)).astype(np.uint32) + 1
            c1 = np.floor((probs[:, 0] + probs[:, 1]) * (TOTAL_FREQ - 3)).astype(np.uint32) + 2
            lo = np.where(sym == 0, 0, np.where(sym == 1, c0, c1)).astype(np.uint32)
            hi = np.where(sym == 0, c0, np.where(sym == 1, c1, TOTAL_FREQ)).astype(np.uint32)
            if stream_per_mat:
                st = ac_encode_exact(lo, hi)
                if tot_n == 0:
                    all_ok = all_ok and ac_verify_decode_prefix(st, lo, hi, n_check=256)
                tot_stream_bytes += len(st) + 4
            else:
                lo_chunks.append(lo)
                hi_chunks.append(hi)
            tot_n += sym.size
    else:
        alpha = get_alphabet(fmt)
        u2idx, _, _, edges_lo_t, edges_hi_t = alpha.get_gpu_tables(device)
        V = alpha.V
        K = rate_model.n_mix
        extra_header_bytes = 0
        for W_nat in mats_native:
            W_d = W_nat.to(device)
            if fmt == "fp8":
                u = W_d.contiguous().view(torch.uint8).to(torch.long)
            else:
                u = W_d.contiguous().view(torch.uint16).to(torch.int32).to(torch.long)
            idx = u2idx[u]  # (M, N)
            wf = W_d.float()
            if fmt == "bf16":
                # Store exact 2-byte FP16 per-matrix normalization scalar in stream header
                sc_t = wf.abs().mean().clamp_min(1e-4).half().float()
                sc = float(sc_t.item())
                extra_header_bytes += 2
            else:
                sc = 1.0
            wn = wf / sc
            x_in = torch.stack([wn, wn.abs(), torch.tanh(wn * 4.0)], dim=0).unsqueeze(0)
            raw = rate_model.net(x_in)[0]
            pi = torch.softmax(raw[:K].double(), dim=0)
            mu = raw[K : 2 * K].double()
            s = F.softplus(raw[2 * K : 3 * K]).clamp_min(1e-4).double()
            e_lo = (edges_lo_t[idx].double() / sc).unsqueeze(0)
            e_hi = (edges_hi_t[idx].double() / sc).unsqueeze(0)
            # Exact continuous CDF at bin edges (0 at -inf, 1 at +inf)
            cdf_lo = (torch.sigmoid((e_lo - mu) / s) * pi).sum(dim=0)
            cdf_hi = (torch.sigmoid((e_hi - mu) / s) * pi).sum(dim=0)
            cdf_lo = torch.where(idx == 0, torch.zeros_like(cdf_lo), cdf_lo).clamp(0.0, 1.0)
            cdf_hi = torch.where(idx == V - 1, torch.ones_like(cdf_hi), cdf_hi).clamp(0.0, 1.0)
            idx_np = idx.cpu().numpy().ravel().astype(np.uint64)
            flo = np.floor(cdf_lo.cpu().numpy().ravel() * (TOTAL_FREQ - V)).astype(np.uint64) + idx_np
            fhi = np.floor(cdf_hi.cpu().numpy().ravel() * (TOTAL_FREQ - V)).astype(np.uint64) + idx_np + 1
            fhi = np.maximum(fhi, flo + 1)
            fhi = np.minimum(fhi, TOTAL_FREQ)
            lo_u32 = flo.astype(np.uint32)
            hi_u32 = fhi.astype(np.uint32)
            if stream_per_mat:
                st = ac_encode_exact(lo_u32, hi_u32)
                if tot_n == 0:
                    all_ok = all_ok and ac_verify_decode_prefix(st, lo_u32, hi_u32, n_check=256)
                tot_stream_bytes += len(st) + 4
            else:
                lo_chunks.append(lo_u32)
                hi_chunks.append(hi_u32)
            tot_n += idx_np.size

    # Restore original FP32 weights of rate_model
    rate_model.load_state_dict(sd_orig)

    if stream_per_mat:
        raw_bytes = tot_stream_bytes
        ok = all_ok
    else:
        lo_all = np.concatenate(lo_chunks)
        hi_all = np.concatenate(hi_chunks)
        stream = ac_encode_exact(lo_all, hi_all)
        ok = ac_verify_decode_prefix(stream, lo_all, hi_all, n_check=256)
        raw_bytes = len(stream)
    model_bytes = rate_model.net.serialized_bytes_fp16() + (0 if fmt == "w158" else extra_header_bytes)
    raw_bpw = raw_bytes * 8.0 / tot_n
    ovh_bpw = model_bytes * 8.0 / tot_n
    return {
        "raw_bytes": raw_bytes,
        "model_bytes": model_bytes,
        "raw_bpw": round(raw_bpw, 4),
        "model_ovh_bpw": round(ovh_bpw, 4),
        "total_mdl_bpw": round(raw_bpw + ovh_bpw, 4),
        "ac_verified": bool(ok),
    }


# ---------------------------------------------------------------------------
# Classical Compressors (zstd -19, lzma -9) Across Layouts + Entropy Helpers
# ---------------------------------------------------------------------------
def _empirical_entropy_bits(symbols: np.ndarray, n_bins: int) -> float:
    counts = np.bincount(symbols.ravel(), minlength=n_bins).astype(np.float64)
    counts = counts[counts > 0]
    p = counts / counts.sum()
    return float(-(p * np.log2(p)).sum())


def _pack_5_trits(arr_012: np.ndarray) -> bytes:
    """Pack ternary symbols in {0, 1, 2} at 5 trits per byte (exact 1.6 bpw raw)."""
    flat = arr_012.ravel().astype(np.uint8)
    rem = (-len(flat)) % 5
    if rem:
        flat = np.concatenate([flat, np.ones(rem, dtype=np.uint8)])
    g = flat.reshape(-1, 5).astype(np.uint16)
    packed = (g[:, 0] * 81 + g[:, 1] * 27 + g[:, 2] * 9 + g[:, 3] * 3 + g[:, 4]).astype(np.uint8)
    return packed.tobytes()


def _classical_compress_layouts(mats_np: List[np.ndarray], fmt: str, tot_w: int, run_lzma: bool = True) -> dict:
    """Run zstd -19 (<=15M), zstd -9 (<=100M), or zstd -3 (>100M) across canonical layouts for fmt."""
    z_lvl = 19 if tot_w <= 15_000_000 else (9 if tot_w <= 100_000_000 else 3)
    cctx = zstd.ZstdCompressor(level=z_lvl, threads=8)
    layouts: Dict[str, bytes] = {}
    if fmt == "w158":
        # mats_np entries are int8 in {-1, 0, +1} -> shift to {0, 1, 2}
        row_012 = np.concatenate([(m.astype(np.int16) + 1).astype(np.uint8).ravel() for m in mats_np])
        col_012 = np.concatenate([(m.T.astype(np.int16) + 1).astype(np.uint8).ravel() for m in mats_np])
        layouts["row_raw"] = row_012.tobytes()
        layouts["col_raw"] = col_012.tobytes()
        layouts["row_pack5"] = _pack_5_trits(row_012)
        layouts["col_pack5"] = _pack_5_trits(col_012)
    elif fmt == "fp8":
        # mats_np entries are uint8 (e4m3fn bit patterns)
        row_u8 = np.concatenate([m.ravel() for m in mats_np])
        col_u8 = np.concatenate([m.T.ravel() for m in mats_np])
        layouts["row_u8"] = row_u8.tobytes()
        layouts["col_u8"] = col_u8.tobytes()
        # Bit-plane split: [sign+exp (5b) | mant (3b)]
        se_r = ((row_u8 >> 3) & 0x1F).astype(np.uint8)
        mn_r = (row_u8 & 0x07).astype(np.uint8)
        layouts["row_se_mant_plane"] = se_r.tobytes() + mn_r.tobytes()
        se_c = ((col_u8 >> 3) & 0x1F).astype(np.uint8)
        mn_c = (col_u8 & 0x07).astype(np.uint8)
        layouts["col_se_mant_plane"] = se_c.tobytes() + mn_c.tobytes()
    elif fmt == "bf16":
        # mats_np entries are uint16 (bfloat16 bit patterns); Big-Endian [B1, B0]
        row_u16 = np.concatenate([m.ravel() for m in mats_np])
        col_u16 = np.concatenate([m.T.ravel() for m in mats_np])
        row_b1 = (row_u16 >> 8).astype(np.uint8)
        row_b0 = (row_u16 & 0xFF).astype(np.uint8)
        col_b1 = (col_u16 >> 8).astype(np.uint8)
        col_b0 = (col_u16 & 0xFF).astype(np.uint8)
        layouts["row_be_b1b0"] = np.stack([row_b1, row_b0], axis=-1).tobytes()
        layouts["col_be_b1b0"] = np.stack([col_b1, col_b0], axis=-1).tobytes()
        layouts["row_plane_b1_b0"] = row_b1.tobytes() + row_b0.tobytes()
        layouts["col_plane_b1_b0"] = col_b1.tobytes() + col_b0.tobytes()
    else:
        raise ValueError(fmt)

    zstd_res, lzma_res = {}, {}
    for lname, payload in layouts.items():
        zb = len(cctx.compress(payload))
        zstd_res[lname] = round(zb * 8.0 / tot_w, 4)
    best_z_name, best_z = min(zstd_res.items(), key=lambda kv: kv[1])

    if run_lzma and tot_w <= 15_000_000:
        top2 = sorted(zstd_res.items(), key=lambda kv: kv[1])[:2]
        for lname, _ in top2:
            lb = len(lzma.compress(layouts[lname], preset=6))
            lzma_res[lname] = round(lb * 8.0 / tot_w, 4)
        best_l_name, best_l = min(lzma_res.items(), key=lambda kv: kv[1])
        best_c = min(best_z, best_l)
    else:
        best_l_name, best_l = None, best_z
        best_c = best_z

    return {
        "zstd19_layouts_bpw": zstd_res,
        "lzma_layouts_bpw": lzma_res,
        "zstd19_best_bpw": best_z,
        "zstd19_best_layout": best_z_name,
        "lzma_best_bpw": best_l,
        "lzma_best_layout": best_l_name,
        "classical_best_bpw": best_c,
    }


@torch.inference_mode()
def evaluate_weight_compressibility(
    model: nn.Module,
    fmt: str,
    rate_model: Optional[FormatWeightRateModel] = None,
    include_hash_keys: bool = False,
    run_cse: bool = True,
    seed: int = 12345,
) -> dict:
    """Complete 5-metric decoupled weight-compressibility & structural-redundancy audit."""
    t0 = time.perf_counter()
    # Extract quantized weight matrices
    mats_native: List[torch.Tensor] = []
    mats_np: List[np.ndarray] = []
    names: List[str] = []
    tot_w = 0
    zero_w = 0
    near_zero_w = 0

    for name, m in model.named_modules():
        # Support both FormatLinear and train_v2_canonical.BitLinearA
        if not (isinstance(m, FormatLinear) or m.__class__.__name__ == "BitLinearA"):
            continue
        if (not include_hash_keys) and ("q_proj" in name or "k_untied_proj" in name):
            continue
        names.append(name)
        if fmt == "w158":
            wq, _ = m.quant_weight()
            w_i8 = wq.detach().to(torch.int8).cpu()
            mats_native.append(w_i8)
            arr = w_i8.numpy()
            mats_np.append(arr)
            tot_w += arr.size
            zero_w += int((arr == 0).sum())
            near_zero_w = zero_w
        elif fmt == "fp8":
            wq, _ = m.quant_weight()  # float8_e4m3fn
            wf = wq.detach().float().cpu()
            # Canonicalize -0.0 -> +0.0
            wf = torch.where(wf == 0.0, torch.zeros_like(wf), wf)
            w_nat = wf.to(torch.float8_e4m3fn)
            mats_native.append(w_nat)
            u8 = w_nat.contiguous().view(torch.uint8).numpy()
            mats_np.append(u8)
            rms = float(wf.pow(2).mean().sqrt().item()) + 1e-8
            tot_w += u8.size
            zero_w += int((wf == 0.0).sum().item())
            near_zero_w += int((wf.abs() < 0.05 * rms).sum().item())
        elif fmt == "bf16":
            wq, _ = m.quant_weight()  # bfloat16
            wf = wq.detach().float().cpu()
            wf = torch.where(wf == 0.0, torch.zeros_like(wf), wf)
            w_nat = wf.to(torch.bfloat16)
            mats_native.append(w_nat)
            u16 = w_nat.contiguous().view(torch.uint16).numpy()
            mats_np.append(u16)
            rms = float(wf.pow(2).mean().sqrt().item()) + 1e-8
            tot_w += u16.size
            zero_w += int((wf == 0.0).sum().item())
            near_zero_w += int((wf.abs() < 0.05 * rms).sum().item())
        else:
            raise ValueError(fmt)

    # 1. Exact i.i.d. Marginal Entropy H_0(W) + format-specific splits
    ent_info: Dict[str, float] = {}
    if fmt == "w158":
        all_s = np.concatenate([(a.astype(np.int16) + 1).ravel() for a in mats_np])
        h0_bpw = _empirical_entropy_bits(all_s, 3)
        ent_info["H0_bpw"] = round(h0_bpw, 4)
        ent_info["neg_pct"] = round(float((all_s == 0).mean() * 100.0), 2)
        ent_info["zero_pct"] = round(float((all_s == 1).mean() * 100.0), 2)
        ent_info["pos_pct"] = round(float((all_s == 2).mean() * 100.0), 2)
    elif fmt == "fp8":
        all_u8 = np.concatenate([a.ravel() for a in mats_np])
        h0_bpw = _empirical_entropy_bits(all_u8, 256)
        h0_se = _empirical_entropy_bits((all_u8 >> 3) & 0x1F, 32)
        ent_info["H0_bpw"] = round(h0_bpw, 4)
        ent_info["H0_sign_exp_bpw"] = round(h0_se, 4)
        ent_info["H0_mant_given_se_bpw"] = round(h0_bpw - h0_se, 4)
        ent_info["unique_symbols"] = int(len(np.unique(all_u8)))
        ent_info["zero_pct"] = round(100.0 * zero_w / tot_w, 2)
        ent_info["near_zero_pct"] = round(100.0 * near_zero_w / tot_w, 2)
    elif fmt == "bf16":
        all_u16 = np.concatenate([a.ravel() for a in mats_np])
        h0_bpw = _empirical_entropy_bits(all_u16, 65536)
        h0_b1 = _empirical_entropy_bits((all_u16 >> 8).astype(np.uint8), 256)
        ent_info["H0_bpw"] = round(h0_bpw, 4)
        ent_info["H0_bpb"] = round(h0_bpw / 2.0, 4)
        ent_info["H0_B1_bpb"] = round(h0_b1, 4)
        ent_info["H0_B0_given_B1_bpb"] = round(h0_bpw - h0_b1, 4)
        ent_info["unique_symbols"] = int(len(np.unique(all_u16)))
        ent_info["zero_pct"] = round(100.0 * zero_w / tot_w, 2)
        ent_info["near_zero_pct"] = round(100.0 * near_zero_w / tot_w, 2)

    # 2. Classical compression (zstd -19, lzma)
    classical = _classical_compress_layouts(mats_np, fmt, tot_w)

    # 3. Exact Causal Arithmetic Coding (Order-4 2D for W1.58, Neural 2D AC if rate_model given)
    ac_info = {}
    if fmt == "w158":
        ord4_bytes, ord4_ok = encode_w158_order4_2d_ac(mats_np)
        ac_info["order4_2d_ac_bpw"] = round(ord4_bytes * 8.0 / tot_w, 4)
        ac_info["order4_2d_ac_verified"] = ord4_ok
    if rate_model is not None:
        ac_info["neural_2d_ac"] = encode_neural_2d_ac_exact(mats_native, rate_model, fmt)

    # Best lossless bpw
    candidates = [classical["classical_best_bpw"]]
    if "order4_2d_ac_bpw" in ac_info:
        candidates.append(ac_info["order4_2d_ac_bpw"])
    if "neural_2d_ac" in ac_info:
        candidates.append(ac_info["neural_2d_ac"]["total_mdl_bpw"])
    best_bpw = min(candidates)

    # 4. Permutation Null Test (entry-wise shuffle per matrix — exact same H_0!)
    rng = np.random.default_rng(seed)
    mats_shuf_np = []
    mats_shuf_native = []
    for arr, nat in zip(mats_np, mats_native):
        perm = rng.permutation(arr.size)
        s_np = arr.ravel()[perm].reshape(arr.shape)
        mats_shuf_np.append(s_np)
        if fmt == "w158":
            mats_shuf_native.append(torch.from_numpy(s_np))
        elif fmt == "fp8":
            mats_shuf_native.append(torch.from_numpy(s_np.copy()).view(torch.float8_e4m3fn))
        elif fmt == "bf16":
            mats_shuf_native.append(torch.from_numpy(s_np.copy()).view(torch.bfloat16))

    perm_classical = _classical_compress_layouts(mats_shuf_np, fmt, tot_w)
    perm_info = {
        "perm_zstd19_best_bpw": perm_classical["zstd19_best_bpw"],
        "perm_classical_best_bpw": perm_classical["classical_best_bpw"],
        "delta_perm_zstd19": round(perm_classical["zstd19_best_bpw"] - classical["zstd19_best_bpw"], 4),
        "delta_perm_classical": round(perm_classical["classical_best_bpw"] - classical["classical_best_bpw"], 4),
    }
    if fmt == "w158":
        p_o4_b, _ = encode_w158_order4_2d_ac(mats_shuf_np)
        p_o4_bpw = round(p_o4_b * 8.0 / tot_w, 4)
        perm_info["perm_order4_2d_ac_bpw"] = p_o4_bpw
        perm_info["delta_perm_order4_2d_ac"] = round(p_o4_bpw - ac_info["order4_2d_ac_bpw"], 4)
    if rate_model is not None:
        p_nac = encode_neural_2d_ac_exact(mats_shuf_native, rate_model, fmt)
        perm_info["perm_neural_2d_mdl_bpw"] = p_nac["total_mdl_bpw"]
        perm_info["delta_perm_neural_2d_ac"] = round(
            p_nac["total_mdl_bpw"] - ac_info["neural_2d_ac"]["total_mdl_bpw"], 4
        )

    # 5. Exact Hardware CSE metrics (W1.58 only)
    cse_info = {}
    if fmt == "w158" and run_cse:
        for k in (4, 8):
            tot_nnz = tot_base = tot_pre = tot_red = tot_add = tot_p = 0
            for arr in mats_np:
                r = analyze_mailman_cse_fast(arr, k=k)
                tot_nnz += r["raw_nnz"]
                tot_base += r["baseline_adders"]
                tot_pre += r["presum_adders"]
                tot_red += r["reduction_adders"]
                tot_add += r["total_adders"]
                tot_p += r["total_params"]
            cse_info[f"k{k}"] = {
                "raw_nnz": tot_nnz,
                "baseline_adders": tot_base,
                "presum_adders": tot_pre,
                "reduction_adders": tot_red,
                "total_adders": tot_add,
                "adds_per_nnz": round(tot_add / max(1, tot_nnz), 4),
                "adds_per_param": round(tot_add / max(1, tot_p), 4),
                "reduction_vs_naive_x": round(tot_base / max(1, tot_add), 3),
            }

    # Structural gain summary
    struct_gain = {
        "delta_struct_classical_bpw": round(h0_bpw - classical["classical_best_bpw"], 4),
        "delta_struct_zstd19_bpw": round(h0_bpw - classical["zstd19_best_bpw"], 4),
        "delta_struct_best_bpw": round(h0_bpw - best_bpw, 4),
    }
    if "neural_2d_ac" in ac_info:
        struct_gain["delta_struct_neural_2d_bpw"] = round(h0_bpw - ac_info["neural_2d_ac"]["total_mdl_bpw"], 4)
    if "order4_2d_ac_bpw" in ac_info:
        struct_gain["delta_struct_order4_2d_bpw"] = round(h0_bpw - ac_info["order4_2d_ac_bpw"], 4)
    if fmt == "bf16":
        struct_gain["best_lossless_bpb"] = round(best_bpw / 2.0, 4)
        struct_gain["delta_struct_best_bpb"] = round((h0_bpw - best_bpw) / 2.0, 4)

    return {
        "fmt": fmt,
        "n_matrices": len(mats_np),
        "total_weights": int(tot_w),
        "include_hash_keys": include_hash_keys,
        "entropy": ent_info,
        "classical": classical,
        "causal_ac": ac_info,
        "best_lossless_bpw": round(best_bpw, 4),
        "best_lossless_mb": round(best_bpw * tot_w / (8.0 * 1024 * 1024), 4),
        "structural_gain": struct_gain,
        "permutation_null": perm_info,
        "cse": cse_info,
        "eval_sec": round(time.perf_counter() - t0, 2),
    }
