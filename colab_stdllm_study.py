#!/usr/bin/env python3
"""Self-Contained Colab A100/L4 Standard BPE Llama-Style LLM Study (BF16 / FP8).

Directly measures:
  1. Standard BPE token Perplexity (FineWeb-Edu held-out + WikiText-103 test) under
     weight-compressibility regularization (NO late ramp!):
       - Regime A (beta=0.0), Intermediate (beta=0.5), Regime C MI (beta=1.0)
       - Exact function-preserving SwiGLU neuron seriation during training
       - MLP-only vs All-Linear targeting
  2. Exact Iso-Compressed-Bytes head-to-head:
       - 55M-linear (~87M total) compressed model vs 35M-linear (~61M total) smaller unconstrained model!
  3. Complete 5-metric decoupled weight audit (H0, B1, B0|B1, zstd-19, bit-exact libarith_coder.so
     Neural 2D AC Total MDL, Delta_struct, and entry-wise Permutation Null Delta_perm).
"""
from __future__ import annotations

import ctypes
import gc
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as ckpt

for pkg in ("zstandard", "datasets", "transformers"):
    try:
        __import__(pkg)
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])

import zstandard as zstd
from datasets import load_dataset
from transformers import AutoTokenizer

# Compile libarith_coder.so from uploaded /content/arith_coder.c
AC_C = Path("/content/arith_coder.c")
AC_SO = Path("/content/libarith_coder.so")
if not AC_SO.exists():
    assert AC_C.exists(), "Expected /content/arith_coder.c uploaded"
    subprocess.check_call(["gcc", "-O3", "-shared", "-fPIC", str(AC_C), "-o", str(AC_SO)])

_LIB_AC = ctypes.CDLL(str(AC_SO))
_LIB_AC.ac_encode_intervals.argtypes = [
    ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
    ctypes.c_size_t, ctypes.POINTER(ctypes.POINTER(ctypes.c_uint8)), ctypes.POINTER(ctypes.c_size_t),
]
_LIB_AC.ac_encode_intervals.restype = ctypes.c_int
_LIB_AC.ac_free.argtypes = [ctypes.POINTER(ctypes.c_uint8)]
_LIB_AC.ac_decoder_create.argtypes = [ctypes.POINTER(ctypes.c_uint8), ctypes.c_size_t]
_LIB_AC.ac_decoder_create.restype = ctypes.c_void_p
_LIB_AC.ac_decoder_destroy.argtypes = [ctypes.c_void_p]
_LIB_AC.ac_decoder_get_target.argtypes = [ctypes.c_void_p]
_LIB_AC.ac_decoder_get_target.restype = ctypes.c_uint32
_LIB_AC.ac_decoder_advance.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32]

TOTAL_FREQ = 1 << 28


def ac_encode_exact(lo_freqs: np.ndarray, hi_freqs: np.ndarray) -> Tuple[bytes, bool]:
    lo_c = np.ascontiguousarray(lo_freqs, dtype=np.uint32)
    hi_c = np.ascontiguousarray(hi_freqs, dtype=np.uint32)
    out_ptr = ctypes.POINTER(ctypes.c_uint8)()
    out_len = ctypes.c_size_t(0)
    rc = _LIB_AC.ac_encode_intervals(
        lo_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        hi_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        len(lo_c), ctypes.byref(out_ptr), ctypes.byref(out_len),
    )
    if rc != 0:
        raise RuntimeError(f"ac_encode_intervals rc={rc}")
    try:
        buf = ctypes.string_at(out_ptr, out_len.value)
    finally:
        _LIB_AC.ac_free(out_ptr)
    # Verify prefix decode bit-exact
    arr = np.frombuffer(buf, dtype=np.uint8)
    dec = _LIB_AC.ac_decoder_create(arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), len(arr))
    ok = True
    try:
        for i in range(min(256, len(lo_c))):
            tgt = _LIB_AC.ac_decoder_get_target(dec)
            lf, hf = int(lo_c[i]), int(hi_c[i])
            if not (lf <= tgt < hf):
                ok = False
                break
            _LIB_AC.ac_decoder_advance(dec, lf, hf)
    finally:
        _LIB_AC.ac_decoder_destroy(dec)
    return buf, ok


# ---------------------------------------------------------------------------
# Discrete BF16/FP8 Alphabet & Causal 2D Rate Model
# ---------------------------------------------------------------------------
class FloatAlphabet:
    def __init__(self, fmt: str):
        self.fmt = fmt
        if fmt == "fp8":
            u = torch.arange(256, dtype=torch.uint8)
            vals = u.view(torch.float8_e4m3fn).float().numpy()
        else:
            u = torch.arange(65536, dtype=torch.int32).to(torch.uint16)
            vals = u.view(torch.bfloat16).float().numpy()
        fvals = vals[np.isfinite(vals)]
        fvals[fvals == 0.0] = 0.0
        uniq = np.unique(fvals).astype(np.float32)
        self.values_np = uniq
        self.V = len(uniq)
        uv64 = uniq.astype(np.float64)
        mids = (0.5 * uv64[:-1] + 0.5 * uv64[1:]).astype(np.float32)
        self.edges_lo_np = np.concatenate([[-1e38], mids]).astype(np.float32)
        self.edges_hi_np = np.concatenate([mids, [1e38]]).astype(np.float32)
        d_lo = uniq - self.edges_lo_np
        d_hi = self.edges_hi_np - uniq
        d_lo[0] = d_hi[0]
        d_hi[-1] = d_lo[-1]
        self.delta_lo_np = np.maximum(d_lo, 1e-12).astype(np.float32)
        self.delta_hi_np = np.maximum(d_hi, 1e-12).astype(np.float32)
        raw = np.where(np.isfinite(vals), vals, 0.0)
        raw[raw == 0.0] = 0.0
        self.u2idx_np = np.searchsorted(uniq, raw).astype(np.int32)
        self._cache = {}

    def tables(self, device):
        if device not in self._cache:
            self._cache[device] = tuple(
                torch.from_numpy(a).to(device=device, dtype=dt)
                for a, dt in [
                    (self.u2idx_np, torch.long), (self.delta_lo_np, torch.float32),
                    (self.delta_hi_np, torch.float32), (self.edges_lo_np, torch.float32),
                    (self.edges_hi_np, torch.float32),
                ]
            )
        return self._cache[device]


_ALPHAS: Dict[str, FloatAlphabet] = {}


def get_alpha(fmt: str) -> FloatAlphabet:
    if fmt not in _ALPHAS:
        _ALPHAS[fmt] = FloatAlphabet(fmt)
    return _ALPHAS[fmt]


class MaskedConv2d(nn.Conv2d):
    def __init__(self, in_ch, out_ch, k, mask_type="A"):
        super().__init__(in_ch, out_ch, k, padding=k // 2, bias=True)
        mask = torch.zeros_like(self.weight)
        c = k // 2
        mask[:, :, :c, :] = 1.0
        mask[:, :, c, :c] = 1.0
        if mask_type == "B":
            mask[:, :, c, c] = 1.0
        self.register_buffer("mask", mask)

    def forward(self, x):
        return F.conv2d(x, self.weight * self.mask, self.bias, self.stride, self.padding)


class Causal2DNet(nn.Module):
    def __init__(self, in_ch=3, out_ch=6, hidden=16):
        super().__init__()
        self.c1 = MaskedConv2d(in_ch, hidden, 5, "A")
        self.c2 = MaskedConv2d(hidden, hidden, 3, "B")
        self.c3 = MaskedConv2d(hidden, hidden, 3, "B")
        self.out = nn.Conv2d(hidden, out_ch, 1)

    def forward(self, x):
        h = F.silu(self.c1(x))
        h = h + F.silu(self.c2(h))
        h = h + F.silu(self.c3(h))
        return self.out(h)

    def fp16_bytes(self):
        return sum(p.numel() for p in self.parameters()) * 2


class MarginalMix(nn.Module):
    def __init__(self, n_comp=8):
        super().__init__()
        self.logit_pi = nn.Parameter(torch.zeros(n_comp))
        means = torch.linspace(-2.0, 2.0, n_comp)
        means[n_comp // 2] = 0.0
        self.mu = nn.Parameter(means)
        self.log_s = nn.Parameter(torch.full((n_comp,), math.log(0.5)))

    def log_bin_prob(self, w, dl, dh, detach_params=False):
        lpi = self.logit_pi.detach() if detach_params else self.logit_pi
        mu = self.mu.detach() if detach_params else self.mu
        ls = self.log_s.detach() if detach_params else self.log_s
        pi = torch.softmax(lpi, dim=0)
        s = F.softplus(ls).clamp_min(1e-6)
        wf, dlf, dhf = w.reshape(-1, 1), dl.reshape(-1, 1), dh.reshape(-1, 1)
        p = ((torch.sigmoid((wf + dhf - mu) / s) - torch.sigmoid((wf - dlf - mu) / s)).clamp_min(1e-12) * pi).sum(-1).clamp_min(1e-12)
        return torch.log2(p)


class FloatRateModel(nn.Module):
    def __init__(self, fmt="bf16", hidden=16, n_mix=2):
        super().__init__()
        self.fmt, self.n_mix = fmt, n_mix
        self.alpha = get_alpha(fmt)
        self.net = Causal2DNet(3, n_mix * 3, hidden=hidden)
        self.marg = MarginalMix(8)

    def _prep(self, W: torch.Tensor, detach_w: bool = False):
        Wf = W.detach().float() if detach_w else W.float()
        if self.fmt == "fp8":
            g = Wf.abs().mean(dim=-1, keepdim=True).clamp_min(1e-5)
            u = (Wf / g).clamp(-448.0, 448.0)
            wq = u.to(torch.float8_e4m3fn)
            w_ste = u + (wq.float() - u).detach()
            u2idx, dl_t, dh_t, _, _ = self.alpha.tables(W.device)
            idx = u2idx[wq.contiguous().view(torch.uint8).long()]
            return w_ste, dl_t[idx], dh_t[idx]
        else:
            wq = Wf.to(torch.bfloat16)
            wqf = wq.float()
            w_ste = Wf + (wqf - Wf).detach()
            sc_w = w_ste.abs().mean().clamp_min(1e-4)
            sc_d = wqf.abs().mean().clamp_min(1e-4).detach()
            u2idx, dl_t, dh_t, _, _ = self.alpha.tables(W.device)
            idx = u2idx[wq.contiguous().view(torch.uint16).to(torch.int32).long()]
            return w_ste / sc_w, dl_t[idx] / sc_d, dh_t[idx] / sc_d

    def compute_joint(self, mods, detach_w: bool = False):
        tot_n = 0
        sr = sh = None
        K = self.n_mix
        for _, m in mods:
            wn, dl, dh = self._prep(m.weight, detach_w=detach_w)
            x_in = torch.stack([wn, wn.abs(), torch.tanh(wn * 4.0)], dim=0).unsqueeze(0)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                raw = self.net(x_in)[0]
            raw = raw.float()
            pi = torch.softmax(raw[:K], dim=0)
            mu = raw[K : 2 * K]
            s = F.softplus(raw[2 * K : 3 * K]).clamp_min(1e-4)
            we = wn.unsqueeze(0)
            p = ((torch.sigmoid((we + dh.unsqueeze(0) - mu) / s) - torch.sigmoid((we - dl.unsqueeze(0) - mu) / s)).clamp_min(1e-12) * pi).sum(0).clamp_min(1e-12)
            r = (-torch.log2(p)).mean()
            h0 = (-self.marg.log_bin_prob(wn, dl, dh, detach_params=(not detach_w))).mean()
            n = m.weight.numel()
            sr = r * n if sr is None else (sr + r * n)
            sh = h0 * n if sh is None else (sh + h0 * n)
            tot_n += n
        return sr / tot_n, sh / tot_n

    def fit_marg_loss(self, mods):
        tot_n = 0
        sh = None
        for _, m in mods:
            wn, dl, dh = self._prep(m.weight, detach_w=True)
            wf, dlf, dhf = wn.reshape(-1)[::8], dl.reshape(-1)[::8], dh.reshape(-1)[::8]
            h = (-self.marg.log_bin_prob(wf, dlf, dhf, detach_params=False)).mean()
            n = wf.numel()
            sh = h * n if sh is None else (sh + h * n)
            tot_n += n
        return sh / tot_n


# ---------------------------------------------------------------------------
# Standard Causal BPE Llama-Style Transformer
# ---------------------------------------------------------------------------
class FormatLinear(nn.Linear):
    def __init__(self, in_f, out_f, fmt="bf16"):
        super().__init__(in_f, out_f, bias=False)
        self.fmt = fmt

    def quant_weight(self):
        if self.fmt == "fp8":
            g = self.weight.abs().mean(dim=-1, keepdim=True).clamp_min(1e-5)
            wq = (self.weight / g).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
            return wq, g
        else:
            return self.weight.to(torch.bfloat16), None

    def forward(self, x):
        wq, g = self.quant_weight()
        wd = wq.to(self.weight.dtype) if g is None else (wq.to(self.weight.dtype) * g)
        we = self.weight + (wd - self.weight).detach()
        return F.linear(x, we, None)


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        return x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps).to(x.dtype) * self.w


def apply_rope(x, cos, sin):
    x1, x2 = x[..., ::2], x[..., 1::2]
    c = cos[None, None, : x.shape[2], :].to(x.dtype)
    s = sin[None, None, : x.shape[2], :].to(x.dtype)
    return torch.stack([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1).flatten(-2)


class LlamaBlock(nn.Module):
    def __init__(self, d, nh, d_ff, fmt="bf16"):
        super().__init__()
        self.nh, self.hd = nh, d // nh
        self.n_attn = RMSNorm(d)
        self.wq = FormatLinear(d, d, fmt)
        self.wk = FormatLinear(d, d, fmt)
        self.wv = FormatLinear(d, d, fmt)
        self.wo = FormatLinear(d, d, fmt)
        self.n_ff = RMSNorm(d)
        self.w_gate = FormatLinear(d, d_ff, fmt)
        self.w_up = FormatLinear(d, d_ff, fmt)
        self.w_down = FormatLinear(d_ff, d, fmt)

    def forward(self, x, cos, sin):
        B, L, D = x.shape
        h = self.n_attn(x)
        q = apply_rope(self.wq(h).view(B, L, self.nh, self.hd).transpose(1, 2), cos, sin)
        k = apply_rope(self.wk(h).view(B, L, self.nh, self.hd).transpose(1, 2), cos, sin)
        v = self.wv(h).view(B, L, self.nh, self.hd).transpose(1, 2)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.wo(a.transpose(1, 2).contiguous().view(B, L, D))
        hf = self.n_ff(x)
        return x + self.w_down(F.silu(self.w_gate(hf)) * self.w_up(hf))


class StandardLlama(nn.Module):
    def __init__(self, n_layers, d_model, n_heads, d_ff, vocab_size=50257, fmt="bf16"):
        super().__init__()
        self.fmt, self.hd = fmt, d_model // n_heads
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList([LlamaBlock(d_model, n_heads, d_ff, fmt) for _ in range(n_layers)])
        self.norm = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight
        for m in self.modules():
            if isinstance(m, (nn.Linear, FormatLinear, nn.Embedding)):
                nn.init.normal_(m.weight, 0.0, 0.02)
        rs = 0.02 / math.sqrt(2.0 * n_layers)
        for b in self.blocks:
            nn.init.normal_(b.wo.weight, 0.0, rs)
            nn.init.normal_(b.w_down.weight, 0.0, rs)
        inv = 1.0 / (10000.0 ** (torch.arange(0, self.hd, 2, dtype=torch.float32) / self.hd))
        t = torch.arange(2048, dtype=torch.float32)
        f = torch.outer(t, inv)
        self.register_buffer("rope_cos", f.cos(), persistent=False)
        self.register_buffer("rope_sin", f.sin(), persistent=False)

    def forward(self, idx):
        h = self.tok_emb(idx)
        for b in self.blocks:
            h = b(h, self.rope_cos, self.rope_sin)
        return self.lm_head(self.norm(h))

    def target_mods(self, mlp_only=False):
        out = []
        for n, m in self.named_modules():
            if isinstance(m, FormatLinear):
                if mlp_only and not any(k in n for k in ("w_gate", "w_up", "w_down")):
                    continue
                out.append((n, m))
        return out


@torch.no_grad()
def seriate_mlp(model: StandardLlama, opt: torch.optim.Optimizer) -> float:
    gains = []
    for b in model.blocks:
        feat = F.normalize(torch.cat([b.w_gate.weight.float(), b.w_up.weight.float(), b.w_down.weight.t().float()], dim=1), dim=1)
        sim = (feat @ feat.t()).cpu().numpy()
        d_ff = sim.shape[0]
        bef = float(np.mean([sim[i, i + 1] for i in range(d_ff - 1)]))
        vis = np.zeros(d_ff, dtype=bool)
        ord_i = np.empty(d_ff, dtype=np.int64)
        cur = 0; ord_i[0] = 0; vis[0] = True
        for s in range(1, d_ff):
            row = sim[cur].copy(); row[vis] = -2.0
            nxt = int(np.argmax(row))
            ord_i[s] = nxt; vis[nxt] = True; cur = nxt
        aft = float(np.mean([sim[ord_i[i], ord_i[i + 1]] for i in range(d_ff - 1)]))
        gains.append(aft - bef)
        perm = torch.from_numpy(ord_i).to(b.w_gate.weight.device)
        for p, dim in [(b.w_gate.weight, 0), (b.w_up.weight, 0), (b.w_down.weight, 1)]:
            p.data.copy_(p.data.index_select(dim, perm))
            if p in opt.state:
                for k in ("exp_avg", "exp_avg_sq"):
                    if k in opt.state[p] and opt.state[p][k].shape == p.shape:
                        opt.state[p][k].copy_(opt.state[p][k].index_select(dim, perm))
    return float(np.mean(gains))


# ---------------------------------------------------------------------------
# Bit-Exact Audit on All Transformer Linear Weights
# ---------------------------------------------------------------------------
def _ent(arr, n_bins):
    c = np.bincount(arr.ravel(), minlength=n_bins).astype(np.float64)
    c = c[c > 0]; p = c / c.sum()
    return float(-(p * np.log2(p)).sum())


@torch.inference_mode()
def audit_llm_weights(model: StandardLlama, rm: FloatRateModel, fmt: str = "bf16") -> dict:
    rm.eval()
    device = next(rm.parameters()).device
    alpha = get_alpha(fmt)
    u2idx, _, _, elo_t, ehi_t = alpha.tables(device)
    V, K = alpha.V, rm.n_mix

    mats_nat, mats_np = [], []
    tot_w = zero_w = 0
    for _, m in model.target_mods(mlp_only=False):
        wq, _ = m.quant_weight()
        wf = wq.detach().float().cpu()
        wf = torch.where(wf == 0.0, torch.zeros_like(wf), wf)
        wnat = wf.to(torch.float8_e4m3fn if fmt == "fp8" else torch.bfloat16)
        mats_nat.append(wnat)
        u_np = wnat.contiguous().view(torch.uint8 if fmt == "fp8" else torch.uint16).numpy()
        mats_np.append(u_np)
        tot_w += u_np.size
        zero_w += int((wf == 0.0).sum().item())

    # Exact H0
    if fmt == "bf16":
        all_u = np.concatenate([a.ravel() for a in mats_np])
        h0_bpw = _ent(all_u, 65536)
        h0_b1 = _ent((all_u >> 8).astype(np.uint8), 256)
        ent = {"H0_bpw": round(h0_bpw, 4), "H0_bpb": round(h0_bpw / 2, 4),
               "H0_B1_bpb": round(h0_b1, 4), "H0_B0_given_B1_bpb": round(h0_bpw - h0_b1, 4),
               "zero_pct": round(100.0 * zero_w / tot_w, 3)}
        b1 = (all_u >> 8).astype(np.uint8); b0 = (all_u & 0xFF).astype(np.uint8)
        payload = b1.tobytes() + b0.tobytes()
    else:
        all_u = np.concatenate([a.ravel() for a in mats_np])
        h0_bpw = _ent(all_u, 256)
        ent = {"H0_bpw": round(h0_bpw, 4), "zero_pct": round(100.0 * zero_w / tot_w, 3)}
        payload = all_u.tobytes()

    cctx = zstd.ZstdCompressor(level=19, threads=4)
    zstd_bpw = round(len(cctx.compress(payload)) * 8.0 / tot_w, 4)

    # FP16 quantized predictor for bit-exact AC
    sd_orig = {k: v.clone() for k, v in rm.state_dict().items()}
    for p in rm.parameters():
        p.data.copy_(p.data.half().float())

    def _run_nac(m_list):
        lo_c, hi_c = [], []
        hdr = 0
        for wn_t in m_list:
            wd = wn_t.to(device)
            u = wd.contiguous().view(torch.uint8).long() if fmt == "fp8" else wd.contiguous().view(torch.uint16).to(torch.int32).long()
            idx = u2idx[u]
            wf = wd.float()
            sc = float(wf.abs().mean().clamp_min(1e-4).half().float().item()) if fmt == "bf16" else 1.0
            if fmt == "bf16":
                hdr += 2
            wn = wf / sc
            x_in = torch.stack([wn, wn.abs(), torch.tanh(wn * 4.0)], dim=0).unsqueeze(0)
            raw = rm.net(x_in)[0]
            pi = torch.softmax(raw[:K].double(), dim=0)
            mu = raw[K : 2 * K].double()
            s = F.softplus(raw[2 * K : 3 * K]).clamp_min(1e-4).double()
            e_lo = (elo_t[idx].double() / sc).unsqueeze(0)
            e_hi = (ehi_t[idx].double() / sc).unsqueeze(0)
            clo = (torch.sigmoid((e_lo - mu) / s) * pi).sum(0)
            chi = (torch.sigmoid((e_hi - mu) / s) * pi).sum(0)
            clo = torch.where(idx == 0, torch.zeros_like(clo), clo).clamp(0.0, 1.0)
            chi = torch.where(idx == V - 1, torch.ones_like(chi), chi).clamp(0.0, 1.0)
            in_np = idx.cpu().numpy().ravel().astype(np.uint64)
            flo = np.floor(clo.cpu().numpy().ravel() * (TOTAL_FREQ - V)).astype(np.uint64) + in_np
            fhi = np.minimum(np.maximum(np.floor(chi.cpu().numpy().ravel() * (TOTAL_FREQ - V)).astype(np.uint64) + in_np + 1, flo + 1), TOTAL_FREQ)
            lo_c.append(flo.astype(np.uint32)); hi_c.append(fhi.astype(np.uint32))
        stream, ok = ac_encode_exact(np.concatenate(lo_c), np.concatenate(hi_c))
        m_bytes = rm.net.fp16_bytes() + hdr
        bpw = (len(stream) + m_bytes) * 8.0 / tot_w
        return round(bpw, 4), ok

    nac_bpw, ac_ok = _run_nac(mats_nat)
    # Permutation null test
    rng = np.random.default_rng(12345)
    shuf_nat = []
    for arr in mats_np:
        s_np = arr.ravel()[rng.permutation(arr.size)].reshape(arr.shape).copy()
        shuf_nat.append(torch.from_numpy(s_np).view(torch.float8_e4m3fn if fmt == "fp8" else torch.bfloat16))
    perm_nac_bpw, _ = _run_nac(shuf_nat)
    rm.load_state_dict(sd_orig)

    best_bpw = min(zstd_bpw, nac_bpw)
    return {
        "total_linear_weights": int(tot_w),
        "entropy": ent,
        "zstd19_bpw": zstd_bpw,
        "neural_2d_ac_mdl_bpw": nac_bpw,
        "ac_verified": ac_ok,
        "best_lossless_bpw": best_bpw,
        "best_lossless_mb": round(best_bpw * tot_w / (8.0 * 1024 * 1024), 3),
        "delta_struct_bpw": round(h0_bpw - best_bpw, 4),
        "perm_neural_bpw": perm_nac_bpw,
        "delta_perm_neural_bpw": round(perm_nac_bpw - nac_bpw, 4),
    }


@torch.inference_mode()
def eval_ppl(model: StandardLlama, toks: np.ndarray, seq_len=1024, n_seqs=128, bs=8) -> dict:
    model.eval()
    tot_nll = 0.0; tot_t = 0
    starts = np.linspace(0, len(toks) - seq_len - 1, n_seqs, dtype=np.int64)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, len(starts), bs):
            bs_s = starts[i : i + bs]
            x = torch.from_numpy(np.stack([toks[s : s + seq_len] for s in bs_s]).astype(np.int64)).cuda()
            y = torch.from_numpy(np.stack([toks[s + 1 : s + seq_len + 1] for s in bs_s]).astype(np.int64)).cuda()
            logits = model(x)
            tot_nll += float(F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), reduction="sum").item())
            tot_t += y.numel()
    avg = tot_nll / max(1, tot_t)
    return {"nll": round(avg, 5), "ppl": round(math.exp(min(avg, 20.0)), 3)}


def build_datasets():
    cache_tr = Path("/content/fw_tr.uint16.bin")
    cache_vf = Path("/content/fw_val.uint16.bin")
    cache_vw = Path("/content/wt103_test.uint16.bin")
    if cache_tr.exists() and cache_vf.exists() and cache_vw.exists():
        return (
            np.fromfile(cache_tr, dtype=np.uint16),
            np.fromfile(cache_vf, dtype=np.uint16),
            np.fromfile(cache_vw, dtype=np.uint16),
        )
    print("Preparing GPT-2 BPE FineWeb-Edu (42M train + 1.5M val) & WikiText-103 test...", flush=True)
    tok = AutoTokenizer.from_pretrained("gpt2")
    # WikiText-103 test split (exact standard benchmark!)
    wt = load_dataset("wikitext", "wikitext-103-raw-v1", split="test")
    wt_ids = []
    for t in wt["text"]:
        if t.strip():
            wt_ids.extend(tok.encode(t, add_special_tokens=False))
    wt_arr = np.asarray(wt_ids, dtype=np.uint16)
    wt_arr.tofile(cache_vw)

    # FineWeb-Edu streaming (43.5M tokens)
    ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
    buf = []
    tot = 0
    target_toks = 43_500_000
    batch_txt = []
    for row in ds:
        batch_txt.append(row["text"])
        if len(batch_txt) >= 128:
            enc = tok(batch_txt, add_special_tokens=False)["input_ids"]
            for ids in enc:
                ids.append(tok.eos_token_id)
                a = np.asarray(ids, dtype=np.uint16)
                buf.append(a); tot += len(a)
            batch_txt = []
            if tot >= target_toks:
                break
    all_fw = np.concatenate(buf)
    tr_arr = all_fw[:42_000_000]
    vf_arr = all_fw[42_000_000 : 43_500_000]
    tr_arr.tofile(cache_tr)
    vf_arr.tofile(cache_vf)
    print(f"Prepared: fw_tr={len(tr_arr):,} fw_val={len(vf_arr):,} wt103_test={len(wt_arr):,}", flush=True)
    return tr_arr, vf_arr, wt_arr


PRESETS = {
    "35M_lin": dict(n_layers=8, d_model=512, n_heads=8,  d_ff=1344),
    "55M_lin": dict(n_layers=8, d_model=640, n_heads=10, d_ff=1664),
}


def main():
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    gpu_name = torch.cuda.get_device_name(0)
    print(f"Running Standard BPE Llama-style LLM BF16 Study on {gpu_name}", flush=True)

    tr_arr, vf_arr, vw_arr = build_datasets()

    # 7-arm clean study (NO late ramp!): 1000 steps x 32,768 tok/step = 32.8M tokens per arm
    steps = 1000
    seq_len = 1024
    toks_per_step = 32768
    micro_bs = 16 if torch.cuda.get_device_properties(0).total_memory > 30e9 else 8
    grad_accum = max(1, toks_per_step // (micro_bs * seq_len))

    arms = [
        dict(name="55M_bf16_baseline",       preset="55M_lin", lam=0.0,  beta=0.0, mlp_only=False, seriate=False),
        dict(name="35M_bf16_smaller_ctrl",   preset="35M_lin", lam=0.0,  beta=0.0, mlp_only=False, seriate=False),
        dict(name="55M_bf16_A_0.20",         preset="55M_lin", lam=0.20, beta=0.0, mlp_only=False, seriate=False),
        dict(name="55M_bf16_C_b0.5_0.30",    preset="55M_lin", lam=0.30, beta=0.5, mlp_only=False, seriate=False),
        dict(name="55M_bf16_C_b1.0_0.50",    preset="55M_lin", lam=0.50, beta=1.0, mlp_only=False, seriate=False),
        dict(name="55M_bf16_C_b0.5_seriate", preset="55M_lin", lam=0.30, beta=0.5, mlp_only=False, seriate=True),
        dict(name="55M_bf16_C_b0.5_mlponly", preset="55M_lin", lam=0.30, beta=0.5, mlp_only=True,  seriate=False),
    ]

    out_path = Path("/content/stdllm_bf16_results.json")
    results = []
    if out_path.exists():
        results = json.loads(out_path.read_text()).get("results", [])
    done = {r["arm"]["name"] for r in results}

    for arm in arms:
        name = arm["name"]
        if name in done:
            print(f"[SKIP] {name}", flush=True)
            continue
        torch.manual_seed(42)
        np.random.seed(42)
        model = StandardLlama(**PRESETS[arm["preset"]], fmt="bf16").cuda()
        tot_p = round(sum(p.numel() for p in model.parameters()) / 1e6, 2)
        lin_p = round(sum(m.weight.numel() for _, m in model.target_mods(False)) / 1e6, 2)
        print(f"\n=== [{name}] total={tot_p}M linear={lin_p}M | {arm} ===", flush=True)

        t_mods = model.target_mods(mlp_only=arm["mlp_only"])
        all_mods = model.target_mods(mlp_only=False)
        rm = FloatRateModel("bf16", hidden=16).cuda()

        t_model = torch.compile(model, dynamic=False)
        rm.net = torch.compile(rm.net, dynamic=True)

        opt_m = torch.optim.AdamW(model.parameters(), lr=6e-4, betas=(0.9, 0.95), weight_decay=0.1, fused=True)
        opt_phi = torch.optim.AdamW(rm.net.parameters(), lr=5e-3, weight_decay=0.0)
        opt_psi = torch.optim.AdamW(rm.marg.parameters(), lr=2e-2, weight_decay=0.0)

        def _lr(s):
            if s < 100:
                return 0.1 + 0.9 * (s / 100.0)
            p = (s - 100) / max(1, steps - 100)
            return 0.10 + 0.45 * (1.0 + math.cos(math.pi * min(1.0, p)))
        sched = torch.optim.lr_scheduler.LambdaLR(opt_m, _lr)

        if arm["lam"] > 0.0:
            for _ in range(25):
                opt_psi.zero_grad(set_to_none=True)
                rm.fit_marg_loss(t_mods).backward()
                opt_psi.step()

        rng = np.random.default_rng(20261201)
        max_s = len(tr_arr) - seq_len - 1
        model.train(); rm.train()
        t0 = time.perf_counter()
        ema = None
        lr_val = lh_val = 0.0

        for step in range(1, steps + 1):
            if arm["seriate"] and step in (250, 550):
                g = seriate_mlp(model, opt_m)
                print(f"  [{name}] step {step} seriation adj_cos_gain={g:+.4f}", flush=True)

            opt_m.zero_grad(set_to_none=True)
            nll_v = 0.0
            for _ in range(grad_accum):
                st = rng.integers(0, max_s, size=micro_bs)
                x = torch.from_numpy(np.stack([tr_arr[s : s + seq_len] for s in st]).astype(np.int64)).cuda(non_blocking=True)
                y = torch.from_numpy(np.stack([tr_arr[s + 1 : s + seq_len + 1] for s in st]).astype(np.int64)).cuda(non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    loss = F.cross_entropy(t_model(x).reshape(-1, 50257), y.reshape(-1)) / grad_accum
                loss.backward()
                nll_v += float(loss.item())

            if arm["lam"] > 0.0:
                if step % 2 == 1 or step <= 50:
                    opt_psi.zero_grad(set_to_none=True)
                    rm.fit_marg_loss(t_mods).backward()
                    torch.nn.utils.clip_grad_norm_(rm.marg.parameters(), 2.0)
                    opt_psi.step()
                if step <= 50:
                    if step % 2 == 0:
                        opt_phi.zero_grad(set_to_none=True)
                        re, he = rm.compute_joint(t_mods, detach_w=True)
                        re.backward()
                        torch.nn.utils.clip_grad_norm_(rm.net.parameters(), 1.0)
                        opt_phi.step()
                        lr_val, lh_val = float(re.item()), float(he.item())
                else:
                    ramp = min(1.0, (step - 50) / 130.0)
                    opt_phi.zero_grad(set_to_none=True)
                    rc, h0 = rm.compute_joint(t_mods, detach_w=False)
                    ((arm["lam"] * ramp) * (rc - arm["beta"] * h0)).backward()
                    torch.nn.utils.clip_grad_norm_(rm.net.parameters(), 1.0)
                    opt_phi.step()
                    lr_val, lh_val = float(rc.item()), float(h0.item())

            if math.isfinite(nll_v) and nll_v < 20.0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt_m.step()
            sched.step()
            ema = nll_v if ema is None else (0.95 * ema + 0.05 * nll_v)
            if step % 250 == 0 or step == steps:
                el = time.perf_counter() - t0
                print(
                    f"  [{name:22s}] {step:4d}/{steps} | nll={ema:.4f} ppl={math.exp(min(ema,15)):.2f} | "
                    f"R={lr_val:.2f} H0={lh_val:.2f} | {step*toks_per_step/el/1000:.1f}k tok/s ({el/60:.1f}m)",
                    flush=True,
                )

        tr_sec = time.perf_counter() - t0
        ev_fw = eval_ppl(model, vf_arr, seq_len=1024, n_seqs=128, bs=micro_bs)
        ev_wt = eval_ppl(model, vw_arr, seq_len=1024, n_seqs=min(128, len(vw_arr) // 1024 - 1), bs=micro_bs)

        # Calibrate clean FP32 rate model over ALL linear weights for apples-to-apples lossless MB!
        cal_rm = FloatRateModel("bf16", hidden=16).cuda()
        if arm["lam"] > 0.0:
            cal_rm.load_state_dict({k.replace("_orig_mod.", ""): v for k, v in rm.state_dict().items()}, strict=True)
        opt_c = torch.optim.AdamW(cal_rm.net.parameters(), lr=8e-3)
        for _ in range(80):
            opt_c.zero_grad(set_to_none=True)
            rc, _ = cal_rm.compute_joint(all_mods, detach_w=True)
            rc.backward()
            torch.nn.utils.clip_grad_norm_(cal_rm.net.parameters(), 1.0)
            opt_c.step()

        audit = audit_llm_weights(model, cal_rm, fmt="bf16")
        rec = {
            "arm": arm,
            "total_m": tot_p,
            "linear_m": lin_p,
            "tokens_m": round(steps * toks_per_step / 1e6, 2),
            "train_sec": round(tr_sec, 1),
            "val_fineweb": ev_fw,
            "val_wikitext103": ev_wt,
            "weight_audit": audit,
        }
        results.append(rec)
        out_path.write_text(json.dumps({"gpu": gpu_name, "results": results}, indent=2))
        print(
            f"==> [{name}] FW_PPL={ev_fw['ppl']:.2f} WT103_PPL={ev_wt['ppl']:.2f} | "
            f"H0={audit['entropy']['H0_bpb']:.3f} bpb | nAC={audit['neural_2d_ac_mdl_bpw']/2:.3f} bpb "
            f"({audit['best_lossless_mb']:.2f} MB) | dStruct={audit['delta_struct_bpw']/2:+.3f} bpb | "
            f"dPerm={audit['delta_perm_neural_bpw']/2:+.3f} bpb | ac_ok={audit['ac_verified']}",
            flush=True,
        )

        del model, t_model, rm, cal_rm, opt_m, opt_phi, opt_psi
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
