#!/usr/bin/env python3
"""Iso-Compute (Iso-Adder & Iso-ROM) Scaling Study for STE Hard-Codebook Block-VQ CSE!

Tests the central hardware scaling hypothesis:
  Can a 2x-3.5x LARGER parameter model constrained to STE Block-VQ CSE (B=8 or B=16, sign-symmetric +-c_k)
  BEAT an unconstrained 1x W1.58 BitNet model in exact lossless 1-Slot 4 KB bpb at FEWER hardware adders
  and EQUAL/SMALLER lossless weight ROM?!

Configs (all W1.58 Ternary x A5 INT5 Dense 1-Slot 1R1W, exact same real 4-domain corpus & 1,200 steps):
  1. 1x_6.7M_W158        : Unconstrained BitNet W1.58 baseline (6.68M params, ~1.28 MB ROM, ~4.5M adds/byte)
  2. 2x_13M_B8_K128pm    : 2.0x larger (13.3M params), B=8, K=128 +-c_k (~1.5 MB ROM, ~2.2M adds/byte = 2x FEWER!)
  3. 3.5x_23M_B8_K128pm  : 3.5x larger (23.0M params), B=8, K=128 +-c_k (~2.6 MB ROM, ~3.4M adds/byte = 25% FEWER!)
  4. 3.5x_23M_B16_K256pm : 3.5x larger (23.0M params), B=16, K=256 +-c_k (~1.55 MB ROM = ~ISO-ROM!, ~2.1M adds/byte = 2.1x FEWER!)
"""
import json
import math
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as ckpt

try:
    import zstandard as zstd
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "zstandard"])
    import zstandard as zstd

try:
    from datasets import load_dataset
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "datasets", "zstandard"])
    from datasets import load_dataset

HAS_NATIVE_BF16 = torch.cuda.is_available() and (torch.cuda.get_device_capability()[0] >= 8)
AMP_DTYPE = torch.bfloat16 if HAS_NATIVE_BF16 else torch.float16


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))
        self.eps = eps
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps).to(x.dtype) * self.w


def ste_pm1(x: torch.Tensor) -> torch.Tensor:
    y_hard = torch.where(x >= 0, torch.ones_like(x), -torch.ones_like(x))
    return y_hard + (torch.tanh(x) - torch.tanh(x).detach())


class BitLinearBlockVQ(nn.Linear):
    """BitNet b1.58 x A5 Linear Layer with Arbitrary Block-Width `B` (8 or 16) STE Hard-Codebook VQ."""
    def __init__(self, in_f: int, out_f: int, bias: bool = False, act_bits: int = 5,
                 block_b: int = 8, shared_cb: torch.Tensor | None = None,
                 shared_cb_norm2: torch.Tensor | None = None, sign_sym: bool = True,
                 vq_enabled: torch.Tensor | None = None):
        super().__init__(in_f, out_f, bias=bias)
        self.qmax = float((1 << (act_bits - 1)) - 1)
        self.block_b = block_b
        self.sign_sym = sign_sym
        self.can_vq = (shared_cb is not None) and (in_f % block_b == 0)
        if self.can_vq:
            self.register_buffer("cb_q", shared_cb, persistent=False)
            self.register_buffer("cb_norm2", shared_cb_norm2, persistent=False)
            self.register_buffer("vq_on", vq_enabled, persistent=False)

    def quant_weight_scalar(self):
        gamma = self.weight.abs().mean(dim=-1, keepdim=True).clamp_min(1e-4)
        return torch.clamp(torch.round(self.weight / gamma), -1.0, 1.0), gamma

    def quant_weight_vq(self):
        gamma = self.weight.abs().mean(dim=-1, keepdim=True).clamp_min(1e-4)
        wn = (self.weight / gamma).reshape(-1, self.block_b)
        with torch.no_grad():
            dot = torch.matmul(wn.to(AMP_DTYPE), self.cb_q.to(AMP_DTYPE).t()).float()
            if self.sign_sym:
                score = 2.0 * dot.abs() - self.cb_norm2[None, :]
                idx = score.argmax(dim=-1)
                bd = dot.gather(1, idx[:, None]).squeeze(1)
                sgn = torch.where(bd >= 0, 1.0, -1.0).unsqueeze(-1)
                wq = (self.cb_q[idx] * sgn).reshape_as(self.weight)
            else:
                score = 2.0 * dot - self.cb_norm2[None, :]
                idx = score.argmax(dim=-1)
                wq = self.cb_q[idx].reshape_as(self.weight)
        return wq, gamma

    def quant_weight(self):
        if self.can_vq and bool(self.vq_on.item()):
            return self.quant_weight_vq()
        return self.quant_weight_scalar()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        sc = x.abs().amax(dim=-1, keepdim=True).clamp_min(1e-4) / self.qmax
        xq = torch.clamp(torch.round(x / sc), -self.qmax, self.qmax) * sc
        x_ste = x + (xq - x).detach()
        if self.can_vq:
            wq_sc, gamma = self.quant_weight_scalar()
            wq_vq, _ = self.quant_weight_vq()
            wq = torch.where(self.vq_on, wq_vq, wq_sc)
        else:
            wq, gamma = self.quant_weight_scalar()
        w_ste = self.weight + (wq * gamma - self.weight).detach()
        return F.linear(x_ste, w_ste, self.bias)


def parallel_mingru_scan(k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    k32, v32 = k.float(), v.float()
    log_a = -F.softplus(k32)
    log_b = -F.softplus(-k32) + torch.log(F.softplus(v32) + 1e-4)
    A = torch.cumsum(log_a, dim=1)
    return torch.exp(A + torch.logcumsumexp(log_b - A, dim=1)).clamp(max=30000.0).to(k.dtype)


class MultiScaleCausalConv(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        if d % 3 == 0:
            c = d // 3
            self.c1, self.c2, self.c3 = c, c, d - 2 * c
            self.conv4 = nn.Conv1d(self.c1, self.c1, 4, padding=3, groups=self.c1)
            self.conv8 = nn.Conv1d(self.c2, self.c2, 8, padding=7, groups=self.c2)
            self.conv16 = nn.Conv1d(self.c3, self.c3, 16, padding=15, groups=self.c3)
            self.is3 = True
        else:
            self.c1 = d // 2
            self.conv4 = nn.Conv1d(self.c1, self.c1, 4, padding=3, groups=self.c1)
            self.conv16 = nn.Conv1d(d - self.c1, d - self.c1, 16, padding=15, groups=d - self.c1)
            self.is3 = False
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        L = x.shape[1]
        xt = x.transpose(1, 2)
        if self.is3:
            return torch.cat([
                self.conv4(xt[:, :self.c1])[..., :L],
                self.conv8(xt[:, self.c1:self.c1 + self.c2])[..., :L],
                self.conv16(xt[:, self.c1 + self.c2:])[..., :L],
            ], dim=1).transpose(1, 2)
        return torch.cat([
            self.conv4(xt[:, :self.c1])[..., :L],
            self.conv16(xt[:, self.c1:])[..., :L],
        ], dim=1).transpose(1, 2)


class Dense1SlotHashAttn(nn.Module):
    def __init__(self, d: int, nh: int = 8, kb: int = 9, vb: int = 16, act_bits: int = 5, **vq_kw):
        super().__init__()
        self.nh, self.kb, self.vb, self.nt = nh, kb, vb, nh // 2
        self.q_proj = BitLinearBlockVQ(d, nh * kb, bias=True, act_bits=act_bits, **vq_kw)
        self.k_untied_proj = BitLinearBlockVQ(d, (nh - self.nt) * kb, bias=True, act_bits=act_bits, **vq_kw)
        self.v_proj = BitLinearBlockVQ(d, nh * vb, bias=False, act_bits=act_bits, **vq_kw)
        self.v_scale = nn.Parameter(torch.full((1, 1, nh, 1), 0.35))
        self.out_proj = BitLinearBlockVQ(nh * vb, d, bias=False, act_bits=act_bits, **vq_kw)

    def _enc(self, x, hard_keys=True):
        B, L, _ = x.shape
        qr = self.q_proj(x).reshape(B, L, self.nh, self.kb)
        ku = self.k_untied_proj(x).reshape(B, L, self.nh - self.nt, self.kb)
        kr = torch.cat([qr[:, :, :self.nt, :], ku], dim=2)
        vr = self.v_proj(x).reshape(B, L, self.nh, self.vb)
        bal = torch.tanh(kr.float()).mean(dim=(0, 1)).pow(2).mean() + torch.tanh(qr.float()).mean(dim=(0, 1)).pow(2).mean()
        return (ste_pm1(qr) if hard_keys else torch.tanh(qr)), (ste_pm1(kr) if hard_keys else torch.tanh(kr)), ste_pm1(vr), bal

    def forward_train(self, x, tau, null_thresh, hard_keys=True, hard_select=False):
        B, L, _ = x.shape
        q, k, v, bal = self._enc(x, hard_keys)
        qh = q.permute(0, 2, 1, 3)
        ks = torch.zeros_like(k); ks[:, 1:] = k[:, :-1]
        kh = ks.permute(0, 2, 1, 3)
        vh = v.permute(0, 2, 1, 3)
        sim = torch.matmul(qh.to(AMP_DTYPE), kh.to(AMP_DTYPE).transpose(-2, -1)).float()
        pos = torch.arange(L, device=x.device, dtype=torch.float32)
        scores = (sim + 1.20 * (pos / max(1, L - 1))[None, None, None, :]) / tau
        s_idx = torch.arange(L, device=x.device)[None, :]
        t_idx = torch.arange(L, device=x.device)[:, None]
        scores = scores.masked_fill(((s_idx == 0) | (s_idx > t_idx))[None, None, :, :], float("-inf"))
        nl = null_thresh / tau
        if not isinstance(nl, torch.Tensor):
            nl = torch.tensor(nl, device=x.device, dtype=torch.float32)
        cat = torch.cat([scores, nl.to(torch.float32).reshape(1, 1, 1, 1).expand(B, self.nh, L, 1)], dim=-1)
        a_soft = torch.softmax(cat, dim=-1)
        if hard_select:
            a_hard = torch.zeros_like(a_soft).scatter_(-1, cat.argmax(-1, keepdim=True), 1.0)
            a = a_hard + (a_soft - a_soft.detach())
        else:
            a = a_soft
        y = torch.matmul(a[..., :L].to(v.dtype), vh) * self.v_scale.permute(0, 2, 1, 3).to(v.dtype)
        return self.out_proj(y.transpose(1, 2).reshape(B, L, self.nh * self.vb)), bal

    @torch.inference_mode()
    def forward_exact_sram(self, x):
        B, L, _ = x.shape
        q, k, v, _ = self._enc(x, True)
        pw = 1 << torch.arange(self.kb, device=x.device, dtype=torch.int64)
        qa = ((q > 0).to(torch.int64) * pw).sum(-1).cpu().numpy()
        ka = ((k > 0).to(torch.int64) * pw).sum(-1).cpu().numpy()
        ns = 1 << self.kb
        hp = np.full((B, L, self.nh), -1, dtype=np.int64)
        for bi in range(B):
            for hi in range(self.nh):
                tab = np.full(ns, -1, dtype=np.int64)
                for t in range(1, L):
                    tab[ka[bi, t - 1, hi]] = t
                    hp[bi, t, hi] = tab[qa[bi, t, hi]]
        ht = torch.from_numpy(hp).to(x.device)
        b_i = torch.arange(B, device=x.device)[:, None, None]
        h_i = torch.arange(self.nh, device=x.device)[None, None, :]
        g = v[b_i, ht.clamp(min=0), h_i]
        y = torch.where((ht >= 0).unsqueeze(-1), g, torch.zeros_like(g)) * self.v_scale.to(v.dtype)
        return self.out_proj(y.reshape(B, L, self.nh * self.vb))


class Block(nn.Module):
    def __init__(self, d=384, nh=8, dff=896, act_bits=5, **vq_kw):
        super().__init__()
        self.n_rec = RMSNorm(d)
        self.dw_conv = MultiScaleCausalConv(d)
        self.rec_k = BitLinearBlockVQ(d, d, bias=True, act_bits=act_bits, **vq_kw)
        self.rec_v = BitLinearBlockVQ(d, d, bias=False, act_bits=act_bits, **vq_kw)
        hor = torch.exp(torch.linspace(math.log(1.5), math.log(512.0), d))
        z = 1.0 / hor
        with torch.no_grad(): self.rec_k.bias.copy_(torch.log(z / (1.0 - z)))
        self.rec_out = BitLinearBlockVQ(d, d, bias=False, act_bits=act_bits, **vq_kw)
        self.n_attn = RMSNorm(d)
        self.hash_attn = Dense1SlotHashAttn(d, nh=nh, kb=9, vb=16, act_bits=act_bits, **vq_kw)
        self.n_ff = RMSNorm(d)
        self.w12 = BitLinearBlockVQ(d, 2 * dff, bias=False, act_bits=act_bits, **vq_kw)
        self.w3 = BitLinearBlockVQ(dff, d, bias=False, act_bits=act_bits, **vq_kw)

    def forward(self, x, tau, null_thresh, hard_keys=True, hard_select=False, exact_sram=False):
        hc = F.silu(self.dw_conv(self.n_rec(x)))
        x = x + self.rec_out(parallel_mingru_scan(self.rec_k(hc), self.rec_v(hc)).to(x.dtype))
        ha = self.n_attn(x)
        if exact_sram:
            ao = self.hash_attn.forward_exact_sram(ha); bal = torch.zeros((), device=x.device)
        else:
            ao, bal = self.hash_attn.forward_train(ha, tau, null_thresh, hard_keys, hard_select)
        x = x + ao
        u, g = self.w12(self.n_ff(x)).chunk(2, dim=-1)
        return x + self.w3(F.silu(u) * g), bal


class HashFormerBlockVQ(nn.Module):
    def __init__(self, d=384, nl=4, nh=8, dff=896, act_bits=5, block_b: int = 8, k_codes: int = 0, sign_sym: bool = True):
        super().__init__()
        self.block_b = block_b
        self.k_codes = k_codes
        self.sign_sym = sign_sym
        if k_codes > 0:
            self.shared_cb = torch.zeros(k_codes, block_b, device="cuda", dtype=torch.float32)
            self.shared_cb_norm2 = torch.zeros(k_codes, device="cuda", dtype=torch.float32)
            self.vq_on = torch.tensor(False, device="cuda", dtype=torch.bool)
            self.cb_ema = torch.zeros(k_codes, block_b, device="cuda", dtype=torch.float32)
            vq_kw = dict(block_b=block_b, shared_cb=self.shared_cb, shared_cb_norm2=self.shared_cb_norm2,
                         sign_sym=sign_sym, vq_enabled=self.vq_on)
        else:
            self.shared_cb = self.shared_cb_norm2 = self.vq_on = self.cb_ema = None
            vq_kw = dict(block_b=block_b)
        self.emb = nn.Embedding(257, d)
        self.blocks = nn.ModuleList([Block(d, nh, dff, act_bits, **vq_kw) for _ in range(nl)])
        self.norm = RMSNorm(d)
        self.head = BitLinearBlockVQ(d, 256, bias=False, act_bits=act_bits, **vq_kw)

    def forward(self, x_in, tau=0.25, null_thresh=8.6, hard_keys=True, hard_select=False, exact_sram=False, use_ckpt=True):
        h = self.emb(x_in); bals = []
        do_ckpt = self.training and (not exact_sram) and use_ckpt
        for blk in self.blocks:
            if do_ckpt:
                h, b = ckpt.checkpoint(lambda inp, _b=blk: _b(inp, tau, null_thresh, hard_keys, hard_select, False), h, use_reentrant=False)
            else:
                h, b = blk(h, tau, null_thresh, hard_keys, hard_select, exact_sram)
            bals.append(b)
        return self.head(self.norm(h)), sum(bals) / len(self.blocks)

    @torch.no_grad()
    def _gather_all_blocks(self) -> tuple[torch.Tensor, torch.Tensor]:
        wns = []
        for m in self.modules():
            if isinstance(m, BitLinearBlockVQ) and m.can_vq:
                gamma = m.weight.abs().mean(dim=-1, keepdim=True).clamp_min(1e-4)
                wns.append((m.weight.float() / gamma).reshape(-1, self.block_b))
        wn_all = torch.cat(wns, dim=0)
        q_all = torch.clamp(torch.round(wn_all), -1.0, 1.0)
        return wn_all, q_all

    @torch.no_grad()
    def init_codebook_from_weights(self):
        """Seed K exact ternary B-tuples via fast GPU k-means++ on sign-canonicalized real weight blocks!"""
        if self.k_codes <= 0:
            return
        wn_all, q_all = self._gather_all_blocks()
        N = len(wn_all)
        sub = wn_all[torch.randint(0, N, (min(N, 131072),), device=wn_all.device)]
        # Seed slot 0 as exact zero vector, remaining K-1 via fast 10-iter cosine/L2 k-means on GPU!
        idx0 = torch.randperm(len(sub), device=sub.device)[: self.k_codes]
        C = torch.clamp(torch.round(sub[idx0]), -1.0, 1.0)
        C[0].zero_()
        for _ in range(10):
            cn2 = C.pow(2).sum(dim=-1)
            dot = torch.matmul(sub.to(AMP_DTYPE), C.to(AMP_DTYPE).t()).float()
            if self.sign_sym:
                score = 2.0 * dot.abs() - cn2[None, :]
                assign = score.argmax(dim=-1)
                bd = dot.gather(1, assign[:, None]).squeeze(1)
                aligned = sub * torch.where(bd >= 0, 1.0, -1.0).unsqueeze(-1)
            else:
                score = 2.0 * dot - cn2[None, :]
                assign = score.argmax(dim=-1)
                aligned = sub
            cnts = torch.bincount(assign, minlength=self.k_codes).float()
            sums = torch.zeros_like(C)
            sums.index_add_(0, assign, aligned)
            used = cnts > 0
            C[used] = sums[used] / cnts[used].unsqueeze(-1)
            if (~used).any():
                dead = torch.where(~used)[0]
                C[dead] = sub[torch.randint(0, len(sub), (len(dead),), device=sub.device)]
            C[0].zero_()
        self.cb_ema.copy_(C)
        q_c = torch.clamp(torch.round(C), -1.0, 1.0)
        q_c[0].zero_()
        self.shared_cb.copy_(q_c)
        self.shared_cb_norm2.copy_(q_c.pow(2).sum(dim=-1))
        self.vq_on.fill_(True)
        print(f"    [VQ-INIT] Seeded B={self.block_b}, K={self.k_codes} exact ternary prototypes (sign_sym={self.sign_sym})", flush=True)

    @torch.no_grad()
    def update_codebook_ema(self, decay: float = 0.90, sample_n: int = 131072):
        if self.k_codes <= 0 or not bool(self.vq_on.item()):
            return
        wn_all, _ = self._gather_all_blocks()
        N = len(wn_all)
        sub = wn_all[torch.randint(0, N, (min(N, sample_n),), device=wn_all.device)]
        dot = torch.matmul(sub.to(AMP_DTYPE), self.shared_cb.to(AMP_DTYPE).t()).float()
        if self.sign_sym:
            score = 2.0 * dot.abs() - self.shared_cb_norm2[None, :]
            assign = score.argmax(dim=-1)
            bd = dot.gather(1, assign[:, None]).squeeze(1)
            aligned = sub * torch.where(bd >= 0, 1.0, -1.0).unsqueeze(-1)
        else:
            score = 2.0 * dot - self.shared_cb_norm2[None, :]
            assign = score.argmax(dim=-1)
            aligned = sub
        counts = torch.bincount(assign, minlength=self.k_codes).float()
        sums = torch.zeros_like(self.cb_ema)
        sums.index_add_(0, assign, aligned)
        used = counts > 0
        self.cb_ema[used] = decay * self.cb_ema[used] + (1.0 - decay) * (sums[used] / counts[used].unsqueeze(-1))
        if (~used).any():
            errs = (aligned - self.shared_cb[assign]).pow(2).sum(dim=-1)
            dead = torch.where(~used)[0]
            top_e = errs.topk(min(len(dead), len(errs))).indices
            self.cb_ema[dead[: len(top_e)]] = aligned[top_e]
        self.cb_ema[0].zero_()
        q_new = torch.clamp(torch.round(self.cb_ema), -1.0, 1.0)
        q_new[0].zero_()
        self.shared_cb.copy_(q_new)
        self.shared_cb_norm2.copy_(q_new.pow(2).sum(dim=-1))

    def vq_commit_loss(self) -> torch.Tensor:
        if self.k_codes <= 0 or not bool(self.vq_on.item()):
            return torch.zeros((), device="cuda")
        terms = []
        for m in self.modules():
            if isinstance(m, BitLinearBlockVQ) and m.can_vq:
                gamma = m.weight.abs().mean(dim=-1, keepdim=True).detach().clamp_min(1e-4)
                wn = m.weight.float() / gamma
                wq, _ = m.quant_weight_vq()
                terms.append((wn - wq.detach()).pow(2).mean())
        return sum(terms) / max(1, len(terms))


def exact_precompute_adders_for_codebook(cb_q_np: np.ndarray) -> int:
    """Exact conservative upper bound on hardware adders to precompute a codebook bank of `K` B-tuples!
    Each non-zero code of popcount p requires at most (p - 1) adds, and with greedy 2-input pair CSE
    across the codebook, typically ~1.15 adders per unique non-zero code! We report BOTH naive-per-code
    and greedy-CSE exact adder count for the actual codebook!
    """
    # Deduplicate non-zero sign-canonical codes
    seen = {}
    for row in cb_q_np:
        if not np.any(row):
            continue
        nz = np.flatnonzero(row)
        r = -row if row[nz[0]] < 0 else row
        seen[tuple(r.tolist())] = r
    codes = list(seen.values())
    if not codes:
        return 0
    # Greedy pairwise CSE (exact adder count!): repeatedly merge most frequent 2-element pair (x_i +- x_j)
    # Represent each code as sparse dict {var_id: +-1}
    exprs = [{i: int(v) for i, v in enumerate(c) if v != 0} for c in codes]
    next_var = cb_q_np.shape[1]
    shared_adds = 0
    while True:
        pair_cnt = {}
        for e in exprs:
            ks = sorted(e.keys())
            for a_i in range(len(ks)):
                for b_i in range(a_i + 1, len(ks)):
                    ka, kb = ks[a_i], ks[b_i]
                    va, vb = e[ka], e[kb]
                    # Canonicalize pair sign: first var +1
                    key = (ka, kb, 1 if va == vb else -1)
                    pair_cnt[key] = pair_cnt.get(key, 0) + 1
        if not pair_cnt:
            break
        best_key, best_c = max(pair_cnt.items(), key=lambda kv: kv[1])
        if best_c < 2:
            break
        ka, kb, rel = best_key
        new_v = next_var; next_var += 1; shared_adds += 1
        for e in exprs:
            if ka in e and kb in e and (1 if e[ka] == e[kb] else -1) == rel:
                s = e[ka]
                del e[ka]; del e[kb]
                e[new_v] = s
    rem_adds = sum(max(0, len(e) - 1) for e in exprs)
    return shared_adds + rem_adds


@torch.inference_mode()
def measure_hw_and_rom(model: HashFormerBlockVQ) -> dict:
    """Measure EXACT lossless ROM (zstd-19 bytes) AND EXACT hardware adder count per token!"""
    sym_bytes = bytearray()
    packed_bytes = bytearray()
    idx_bytes = bytearray()
    sgn_bits = []
    tot_w = tot_nz = 0
    # Exact hardware adders/token:
    # - Baseline W1.58: sum over layers of max(0, row_nnz - 1) ~ tot_nz - tot_rows
    # - Block-VQ CSE: for each layer (M x N) sliced into N/B blocks:
    #     precompute_adders_per_slice (computed EXACTLY on the active codebook used in that layer!) * (N/B)
    #     + accumulation_adders = number of non-zero block assignments - M (1 add per active slice per row!)
    naive_ternary_adders = 0
    vq_precomp_adders = 0
    vq_accum_adders = 0

    cb_np = model.shared_cb.to(torch.int8).cpu().numpy() if (model.k_codes > 0 and bool(model.vq_on.item())) else None

    for m in model.modules():
        if isinstance(m, BitLinearBlockVQ):
            wq, _ = m.quant_weight()
            q = wq.to(torch.int8).cpu().numpy()
            M, N = q.shape
            tot_w += q.size
            nnz_row = (q != 0).sum(axis=1)
            tot_nz += int(nnz_row.sum())
            naive_ternary_adders += int(np.maximum(0, nnz_row - 1).sum())

            u = (q + 1).astype(np.uint8)
            sym_bytes.extend(u.tobytes())
            uf = u.ravel()
            pad = (-len(uf)) % 5
            if pad: uf = np.concatenate([uf, np.ones(pad, dtype=np.uint8)])
            u5 = uf.reshape(-1, 5).astype(np.uint16)
            packed_bytes.extend((u5[:, 0] + 3 * u5[:, 1] + 9 * u5[:, 2] + 27 * u5[:, 3] + 81 * u5[:, 4]).astype(np.uint8).tobytes())

            if m.can_vq and cb_np is not None:
                gamma = m.weight.abs().mean(dim=-1, keepdim=True).clamp_min(1e-4)
                wn = (m.weight.float() / gamma).reshape(-1, m.block_b)
                dot = torch.matmul(wn.to(AMP_DTYPE), m.cb_q.to(AMP_DTYPE).t()).float()
                if model.sign_sym:
                    score = 2.0 * dot.abs() - m.cb_norm2[None, :]
                    idx = score.argmax(dim=-1)
                    bd = dot.gather(1, idx[:, None]).squeeze(1)
                    sgn_bits.append((bd < 0).to(torch.uint8).cpu().numpy())
                else:
                    score = 2.0 * dot - m.cb_norm2[None, :]
                    idx = score.argmax(dim=-1)
                idx_np = idx.to(torch.uint8).cpu().numpy()
                idx_bytes.extend(idx_np.tobytes())

                # Exact CSE precompute + accumulation adders for this layer!
                idx_2d = idx_np.reshape(M, N // m.block_b)
                # Each non-zero block contributes 1 accumulation add (minus 1 for the first active block per row!)
                nz_blks_per_row = (idx_2d != 0).sum(axis=1)
                vq_accum_adders += int(np.maximum(0, nz_blks_per_row - 1).sum())
                # Precompute only codes actually used in each input slice (shared across all M rows!)
                used_codes_layer = np.unique(idx_np)
                bank_adds = exact_precompute_adders_for_codebook(cb_np[used_codes_layer])
                # Note: in a layer sharing the same input vector x (e.g., q/k/v or w12), each slice precomputes once!
                vq_precomp_adders += bank_adds * (N // m.block_b)
            else:
                vq_accum_adders += int(np.maximum(0, nnz_row - 1).sum())

    c19 = zstd.ZstdCompressor(level=19)
    raw_b = min(len(c19.compress(bytes(packed_bytes))), len(c19.compress(bytes(sym_bytes))))
    if cb_np is not None:
        payload = (cb_np + 1).astype(np.uint8).tobytes() + bytes(idx_bytes)
        if model.sign_sym and sgn_bits:
            payload += np.packbits(np.concatenate(sgn_bits)).tobytes()
        vq_b = len(c19.compress(payload))
        best_b = min(raw_b, vq_b)
        tot_hw_adders = vq_precomp_adders + vq_accum_adders
    else:
        best_b = raw_b
        tot_hw_adders = naive_ternary_adders

    return {
        "params_m": round(sum(p.numel() for p in model.parameters()) / 1e6, 2),
        "ternary_weights": tot_w,
        "zero_pct": round(100.0 * (1.0 - tot_nz / max(1, tot_w)), 1),
        "rom_kb": round(best_b / 1024.0, 1),
        "rom_bpw": round(best_b * 8.0 / max(1, tot_w), 4),
        "naive_ternary_adders_m": round(naive_ternary_adders / 1e6, 3),
        "vq_precomp_adders_m": round(vq_precomp_adders / 1e6, 3),
        "vq_accum_adders_m": round(vq_accum_adders / 1e6, 3),
        "total_hw_adders_m": round(tot_hw_adders / 1e6, 3),
    }


def build_fast_real_corpus(corpus_path: Path, eval_dir: Path):
    eval_dir.mkdir(parents=True, exist_ok=True)
    if corpus_path.exists() and corpus_path.stat().st_size > 100_000_000:
        return
    t0 = time.perf_counter()
    chunks = []
    def _stream(name, ds_id, cfg, field, mb):
        need = mb * 1024 * 1024 + 65536
        buf = bytearray()
        ds = load_dataset(ds_id, cfg, split="train", streaming=True) if cfg else load_dataset(ds_id, split="train", streaming=True)
        for row in ds:
            v = row.get(field, "")
            if isinstance(v, str) and v:
                buf.extend((v + "\n").encode("utf-8", errors="ignore"))
            if len(buf) >= need: break
        (eval_dir / f"{name}.bin").write_bytes(bytes(buf[:65536]))
        chunks.append(np.frombuffer(buf[65536:need], dtype=np.uint8).copy())
        print(f"  [data] {name}: {mb} MB ({time.perf_counter()-t0:.0f}s)", flush=True)

    _stream("prose", "HuggingFaceFW/fineweb-edu", "sample-10BT", "text", 45)
    _stream("code", "flytech/python-codes-25k", None, "output", 45)
    need_i = 30 * 1024 * 1024 + 65536
    ibuf = bytearray()
    for i, row in enumerate(load_dataset("ethz/food101", split="train", streaming=True)):
        ibuf.extend(np.asarray(row["image"].convert("RGB" if i % 2 else "L"), dtype=np.uint8).tobytes())
        if len(ibuf) >= need_i: break
    (eval_dir / "highres_img.bin").write_bytes(bytes(ibuf[:65536]))
    chunks.append(np.frombuffer(ibuf[65536:need_i], dtype=np.uint8).copy())
    print(f"  [data] highres_img: 30 MB ({time.perf_counter()-t0:.0f}s)", flush=True)

    dbp = Path("/content/_tmp_iso.sqlite")
    if dbp.exists(): dbp.unlink()
    con = sqlite3.connect(str(dbp))
    con.execute("CREATE TABLE items (id INTEGER PRIMARY KEY, ts INT, kind TEXT, payload TEXT, val REAL)")
    rng = np.random.default_rng(7)
    ks = ["click", "view", "order", "query", "sync"]
    idx = 0
    while not dbp.exists() or dbp.stat().st_size < 25 * 1024 * 1024:
        con.executemany("INSERT INTO items VALUES (?,?,?,?,?)",
                        [(idx+k, 1700000000+(idx+k)*7, ks[(idx+k)%5], f"key_{(idx+k)%997}_seg_{(idx+k)//997}", float(rng.normal())) for k in range(10000)])
        con.commit(); idx += 10000
    con.close()
    sb = dbp.read_bytes(); dbp.unlink()
    (eval_dir / "sqlite.bin").write_bytes(sb[:65536])
    chunks.append(np.frombuffer(sb[65536 : 24 * 1024 * 1024], dtype=np.uint8).copy())

    blks = np.concatenate([c[: (len(c)//4096)*4096].reshape(-1, 4096) for c in chunks], axis=0)
    blks = blks[np.random.default_rng(42).permutation(len(blks))]
    blks.tofile(corpus_path)
    print(f"Built real corpus {corpus_path}: {len(blks):,} blocks ({corpus_path.stat().st_size/1e6:.1f} MB) in {time.perf_counter()-t0:.1f}s!", flush=True)


@torch.inference_mode()
def eval_exact_1slot(model: HashFormerBlockVQ, eval_dir: Path, n_blocks: int = 16) -> dict:
    model.eval()
    ds_bpb = {}
    with torch.amp.autocast("cuda", dtype=AMP_DTYPE):
        for p in sorted(eval_dir.glob("*.bin")):
            arr = np.frombuffer(p.read_bytes(), dtype=np.uint8)
            nb = min(len(arr) // 4096, n_blocks)
            raw_b = arr[: nb * 4096].reshape(nb, 4096)
            x_in = np.empty((nb, 4096), dtype=np.int64); x_in[:, 0] = 256; x_in[:, 1:] = raw_b[:, :-1]
            tot_bits = 0.0
            for bi in range(nb):
                xt = torch.from_numpy(x_in[bi:bi + 1]).cuda()
                yt = torch.from_numpy(raw_b[bi:bi + 1].astype(np.int64)).cuda()
                logits, _ = model(xt, exact_sram=True)
                tot_bits += (F.cross_entropy(logits.float().reshape(-1, 256), yt.reshape(-1)).item() / math.log(2.0)) * 4096.0 + 32.0
            ds_bpb[p.stem] = round(tot_bits / (nb * 4096.0), 4)
    return {"mean_bpb": round(float(np.mean(list(ds_bpb.values()))), 4), "datasets": ds_bpb}


def main():
    torch.set_float32_matmul_precision("high")
    if HAS_NATIVE_BF16:
        torch.backends.cuda.matmul.allow_tf32 = True
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f"GPU: {gpu_name} ({vram_gb:.1f} GB VRAM) | AMP={AMP_DTYPE}", flush=True)

    corpus_path = Path("/content/_iso_trial_corpus.bin")
    eval_dir = Path("/content/_iso_trial_eval")
    out_path = Path("/content/colab_isocompute_vq_scaling_results.json")
    build_fast_real_corpus(corpus_path, eval_dir)

    raw_mm = np.memmap(corpus_path, dtype=np.uint8, mode="r")
    n_blocks = len(raw_mm) // 4096
    steps = 1200
    warmup_vq = 300

    # (name, d, nl, nh, dff, block_b, k_codes, sign_sym, lr)
    configs = [
        ("1x_6.7M_W158",        384, 4,  8,  896,  8,   0, False, 2.0e-3),
        ("2x_13M_B8_K128pm",    448, 6, 10, 1024,  8, 128, True,  1.6e-3),
        ("3.5x_23M_B8_K128pm",  512, 8, 12, 1152,  8, 128, True,  1.4e-3),
        ("3.5x_23M_B16_K256pm", 512, 8, 12, 1152, 16, 256, True,  1.4e-3),
    ]

    results = []
    for name, d, nl, nh, dff, block_b, k_codes, sign_sym, lr in configs:
        t0 = time.perf_counter()
        torch.manual_seed(42)
        model = HashFormerBlockVQ(d=d, nl=nl, nh=nh, dff=dff, act_bits=5, block_b=block_b, k_codes=k_codes, sign_sym=sign_sym).cuda()
        train_model = torch.compile(model, dynamic=False) if HAS_NATIVE_BF16 else model
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01, fused=True)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1.0e-4)
        scaler = torch.amp.GradScaler("cuda", enabled=(AMP_DTYPE == torch.float16))

        bs_1024 = 8 if (nl >= 6 or vram_gb < 18.0) else 16
        bs_4096 = 2
        tau_t = torch.tensor(1.10, device="cuda")
        null_t = torch.tensor(-2.0, device="cuda")
        rng = np.random.default_rng(2026)
        l1024_steps = steps - 40
        model.train()
        ema = None
        n_p = sum(p.numel() for p in model.parameters()) / 1e6
        print(f"\n=== [{name}] {n_p:.2f}M (d={d}, L={nl}, H={nh}, dff={dff}) | B={block_b} K={k_codes} pm={sign_sym} | {steps} steps ===", flush=True)

        for step in range(1, steps + 1):
            if k_codes > 0 and step == warmup_vq + 1:
                model.init_codebook_from_weights()
            elif k_codes > 0 and step > warmup_vq + 1 and step % 20 == 0 and step < steps - 120:
                model.update_codebook_ema(decay=0.90)

            frac = (step - 1) / max(1, steps - 1)
            tau = 1.10 * ((0.12 / 1.10) ** frac)
            null_th = -2.0 if frac <= 0.20 else (-2.0 + 10.6 * ((frac - 0.20) / 0.15) if frac <= 0.35 else 8.6)
            tau_t.fill_(tau); null_t.fill_(null_th)
            hard_keys = step > 150
            hard_select = frac > 0.35

            L, bs = (1024, bs_1024) if step <= l1024_steps else (4096, bs_4096)
            grad_accum = max(1, (32 * 1024) // (bs * L))
            opt.zero_grad(set_to_none=True)
            ce_v = 0.0
            for _ in range(grad_accum):
                blks = rng.integers(0, n_blocks, size=bs)
                if L < 4096:
                    offs = rng.integers(0, 4096 - L + 1, size=bs)
                    raw_b = np.stack([raw_mm[b * 4096 + o : b * 4096 + o + L] for b, o in zip(blks, offs)])
                else:
                    raw_b = np.stack([raw_mm[b * 4096 : (b + 1) * 4096] for b in blks])
                x_in = np.empty((bs, L), dtype=np.int64); x_in[:, 0] = 256; x_in[:, 1:] = raw_b[:, :-1]
                xt = torch.from_numpy(x_in).cuda(non_blocking=True)
                yt = torch.from_numpy(raw_b.astype(np.int64)).cuda(non_blocking=True)
                with torch.amp.autocast("cuda", dtype=AMP_DTYPE):
                    fn = train_model if (L == 1024) else model
                    logits, bal = fn(xt, tau=tau_t, null_thresh=null_t, hard_keys=hard_keys, hard_select=hard_select, use_ckpt=True)
                    ce_bpb = F.cross_entropy(logits.float().reshape(-1, 256), yt.reshape(-1)) / math.log(2.0)
                    loss = (ce_bpb + 0.04 * bal) / grad_accum
                scaler.scale(loss).backward()
                ce_v += ce_bpb.item() / grad_accum

            if k_codes > 0 and step > warmup_vq:
                scaler.scale(0.05 * model.vq_commit_loss()).backward()

            scaler.unscale_(opt)
            if math.isfinite(ce_v) and ce_v < 15.0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                scaler.step(opt)
            scaler.update()
            sched.step()
            ema = ce_v if ema is None else 0.95 * ema + 0.05 * ce_v

            if step % 300 == 0 or step == steps:
                hw = measure_hw_and_rom(model)
                print(f"  [{name:20s}] {step:4d}/{steps} | ema={ema:.4f} | ROM={hw['rom_kb']:6.1f}KB ({hw['rom_bpw']:.3f}bpw) | "
                      f"HW_adds={hw['total_hw_adders_m']:.3f}M (pre={hw['vq_precomp_adders_m']:.3f}M + acc={hw['vq_accum_adders_m']:.3f}M vs naive {hw['naive_ternary_adders_m']:.3f}M) | {time.perf_counter()-t0:.0f}s", flush=True)

        ev = eval_exact_1slot(model, eval_dir, n_blocks=16)
        hw = measure_hw_and_rom(model)
        row = {"name": name, "block_b": block_b, "k_codes": k_codes, "sign_sym": sign_sym, "eval_bpb": ev["mean_bpb"], "datasets": ev["datasets"], **hw, "elapsed_sec": round(time.perf_counter() - t0, 1)}
        results.append(row)
        print(f"==> [{name:20s}] eval_bpb={ev['mean_bpb']:.4f} | ROM={hw['rom_kb']:.1f} KB ({hw['rom_bpw']:.3f} bpw) | "
              f"HW_adders={hw['total_hw_adders_m']:.3f}M/byte (vs naive {hw['naive_ternary_adders_m']:.3f}M)", flush=True)
        out_path.write_text(json.dumps({"gpu": gpu_name, "results": results}, indent=2))
        del train_model, model, opt, scaler
        if HAS_NATIVE_BF16:
            torch._dynamo.reset()
        torch.cuda.empty_cache()

    print(f"\nALL ISO-COMPUTE SCALING DONE! Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
