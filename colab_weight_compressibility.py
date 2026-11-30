#!/usr/bin/env python3
"""Whole-Model Weight-Compressibility Trial on Google Colab L4!

Compares THREE regimes on 6.7M W1.58 Ternary A5 (INT5) Dense 1-Slot HashFormer:
  1. Baseline (`lam=0.0`): standard training
  2. Local-Only (`Hoyer sparsity + 2D TV`): encourages zeros + adjacent runs only
  3. Whole-Model Global Merging (`Hoyer + 2D TV + Whole-Model 8-Weight Block VQ Codebook`):
     Slices EVERY weight matrix across the ENTIRE model into 8-weight blocks (1 macro slice / LZ77 atom)
     and pulls every block anywhere in the network toward its nearest prototype in a SINGLE shared
     whole-model EMA codebook (`K=256` prototypes out of `3^8 = 6,561` possible ternary 8-tuples!),
     enabling far-away rows, projections, and layers to merge into identical reusable ternary patterns!

Measures for EVERY point:
  - Held-out exact O(1) 1-Slot 4 KB bpb across 5 diverse real domains (prose, code, JSONL, SQLite, images)
  - Exact REAL lossless `zstd -19` compressed size of the ENTIRE quantized ternary model (KB, bpw, ratio vs W1.58)
  - Exact Shannon entropy (bpw), zero-sparsity %, adjacent-match %, AND unique ternary 8-tuples used (out of 6,561)!
"""
import argparse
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

# Hardware-exact AMP dtype: native bf16 on SM 8.0+ (Ampere/Ada/Hopper), fp16 + GradScaler on T4 (SM 7.5)!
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


class BitLinearA(nn.Linear):
    def __init__(self, in_f: int, out_f: int, bias: bool = False, act_bits: int = 5):
        super().__init__(in_f, out_f, bias=bias)
        self.qmax = float((1 << (act_bits - 1)) - 1)
    def quant_weight(self):
        gamma = self.weight.abs().mean(dim=-1, keepdim=True).clamp_min(1e-4)
        return torch.clamp(torch.round(self.weight / gamma), -1.0, 1.0), gamma
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        sc = x.abs().amax(dim=-1, keepdim=True).clamp_min(1e-4) / self.qmax
        xq = torch.clamp(torch.round(x / sc), -self.qmax, self.qmax) * sc
        x_ste = x + (xq - x).detach()
        wq, gamma = self.quant_weight()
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
        c = d // 3
        self.c1, self.c2, self.c3 = c, c, d - 2 * c
        self.conv4 = nn.Conv1d(self.c1, self.c1, 4, padding=3, groups=self.c1)
        self.conv8 = nn.Conv1d(self.c2, self.c2, 8, padding=7, groups=self.c2)
        self.conv16 = nn.Conv1d(self.c3, self.c3, 16, padding=15, groups=self.c3)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        L = x.shape[1]
        xt = x.transpose(1, 2)
        return torch.cat([
            self.conv4(xt[:, :self.c1])[..., :L],
            self.conv8(xt[:, self.c1:self.c1+self.c2])[..., :L],
            self.conv16(xt[:, self.c1+self.c2:])[..., :L],
        ], dim=1).transpose(1, 2)


class Dense1SlotHashAttn(nn.Module):
    def __init__(self, d: int, nh: int = 8, kb: int = 9, vb: int = 16, act_bits: int = 5):
        super().__init__()
        self.nh, self.kb, self.vb, self.nt = nh, kb, vb, nh // 2
        self.q_proj = BitLinearA(d, nh * kb, bias=True, act_bits=act_bits)
        self.k_untied_proj = BitLinearA(d, (nh - self.nt) * kb, bias=True, act_bits=act_bits)
        self.v_proj = BitLinearA(d, nh * vb, bias=False, act_bits=act_bits)
        self.v_scale = nn.Parameter(torch.full((1, 1, nh, 1), 0.35))
        self.out_proj = BitLinearA(nh * vb, d, bias=False, act_bits=act_bits)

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
        nl = (null_thresh / tau)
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
    def __init__(self, d=384, nh=8, dff=896, act_bits=5):
        super().__init__()
        self.n_rec = RMSNorm(d)
        self.dw_conv = MultiScaleCausalConv(d)
        self.rec_k = BitLinearA(d, d, bias=True, act_bits=act_bits)
        self.rec_v = BitLinearA(d, d, bias=False, act_bits=act_bits)
        hor = torch.exp(torch.linspace(math.log(1.5), math.log(512.0), d))
        z = 1.0 / hor
        with torch.no_grad(): self.rec_k.bias.copy_(torch.log(z / (1.0 - z)))
        self.rec_out = BitLinearA(d, d, bias=False, act_bits=act_bits)
        self.n_attn = RMSNorm(d)
        self.hash_attn = Dense1SlotHashAttn(d, nh=nh, kb=9, vb=16, act_bits=act_bits)
        self.n_ff = RMSNorm(d)
        self.w12 = BitLinearA(d, 2 * dff, bias=False, act_bits=act_bits)
        self.w3 = BitLinearA(dff, d, bias=False, act_bits=act_bits)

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


class Model67M(nn.Module):
    def __init__(self, d=384, nl=4, nh=8, dff=896, act_bits=5):
        super().__init__()
        self.emb = nn.Embedding(257, d)
        self.blocks = nn.ModuleList([Block(d, nh, dff, act_bits) for _ in range(nl)])
        self.norm = RMSNorm(d)
        self.head = BitLinearA(d, 256, bias=False, act_bits=act_bits)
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


class WholeModelCodebook:
    """Shared Whole-Model VQ Codebook over 8-weight blocks across ALL layers & projections!

    Pulls distant 8-weight ternary slices (anywhere in the entire model!) toward a shared
    codebook of `K` ternary-scale prototypes updated via fast EMA. This exposes global
    long-range merging opportunities that local TV & marginal sparsity completely miss!
    """
    def __init__(self, n_codes: int = 256, block_len: int = 8, ema_decay: float = 0.92, device: str = "cuda"):
        self.K = n_codes
        self.B = block_len
        self.decay = ema_decay
        self.device = device
        self.codes = None  # (K, B) initialized from real model blocks on first call!

    def loss_and_update(self, model: nn.Module, sample_blocks: int = 32768) -> tuple[torch.Tensor, float]:
        # Gather unit-RMS normalized 8-weight blocks across EVERY BitLinearA layer in the whole model!
        all_blocks = []
        for m in model.modules():
            if isinstance(m, BitLinearA):
                w = m.weight.float()
                rms = torch.sqrt(w.pow(2).mean(dim=-1, keepdim=True) + 1e-8)
                wn = w / rms
                in_f = wn.shape[1]
                n_full = (in_f // self.B) * self.B
                if n_full > 0:
                    all_blocks.append(wn[:, :n_full].reshape(-1, self.B))
        blocks = torch.cat(all_blocks, dim=0)  # (~780,000, 8)
        N = blocks.shape[0]

        if self.codes is None:
            idx = torch.randperm(N, device=blocks.device)[: self.K]
            # Snap initial prototypes close to ternary grid {-1, 0, +1} + zero block!
            c0 = blocks[idx].detach().clone()
            c0[0].zero_()
            self.codes = c0

        # Subsample blocks each step for fast O(1) GPU matmul while still touching every layer every step!
        if N > sample_blocks:
            sub_idx = torch.randint(0, N, (sample_blocks,), device=blocks.device)
            b_sub = blocks[sub_idx]
        else:
            b_sub = blocks

        # Nearest prototype in whole-model codebook (also allow sign-flipped prototype? Keep exact for raw zstd/CSE!)
        with torch.no_grad():
            # ||b - c||^2 = ||b||^2 + ||c||^2 - 2 b @ c.T
            dist2 = (
                b_sub.pow(2).sum(-1, keepdim=True)
                + self.codes.pow(2).sum(-1)[None, :]
                - 2.0 * torch.matmul(b_sub, self.codes.t())
            )
            assign = dist2.argmin(dim=-1)  # (M,)

            # EMA update of whole-model prototypes (keep prototype 0 pinned to all-zeros!)
            counts = torch.bincount(assign, minlength=self.K).float()
            sums = torch.zeros_like(self.codes)
            sums.index_add_(0, assign, b_sub.detach())
            used = counts > 0
            # Re-seed dead prototypes from highest-error blocks!
            if (~used).any():
                errs = dist2.gather(1, assign[:, None]).squeeze(1)
                dead_ids = torch.where(~used)[0]
                top_err = errs.topk(min(len(dead_ids), len(errs))).indices
                self.codes[dead_ids[: len(top_err)]] = b_sub[top_err].detach()
            self.codes[used] = self.decay * self.codes[used] + (1.0 - self.decay) * (sums[used] / counts[used].unsqueeze(-1))
            self.codes[0].zero_()
            # Gently nudge prototypes toward exact ternary grid {-1, 0, +1} so merged blocks quantize identically!
            q_codes = torch.clamp(torch.round(self.codes), -1.0, 1.0)
            self.codes = 0.90 * self.codes + 0.10 * q_codes
            active_codes = int(used.sum().item())

        target = self.codes[assign].detach()
        # Smooth L1/MSE commitment pull toward nearest whole-model prototype!
        vq_loss = F.smooth_l1_loss(b_sub, target, beta=0.25)
        return vq_loss, float(active_codes)


def compressibility_loss(model: nn.Module, mode: str, codebook: WholeModelCodebook | None) -> tuple[torch.Tensor, dict]:
    hoyer_terms, tv_terms = [], []
    for m in model.modules():
        if isinstance(m, BitLinearA):
            w = m.weight.float()
            rms = torch.sqrt(w.pow(2).mean(dim=-1, keepdim=True) + 1e-8)
            wn = w / rms
            hoyer_terms.append(wn.abs().mean())
            tv_h = (wn[:, 1:] - wn[:, :-1]).abs().mean() if wn.shape[1] > 1 else torch.zeros((), device=w.device)
            tv_v = (wn[1:, :] - wn[:-1, :]).abs().mean() if wn.shape[0] > 1 else torch.zeros((), device=w.device)
            tv_terms.append(0.5 * tv_h + 0.5 * tv_v)
    l_hoyer = sum(hoyer_terms) / max(1, len(hoyer_terms))
    l_tv = sum(tv_terms) / max(1, len(tv_terms))

    if mode == "local":
        return 0.55 * l_hoyer + 0.45 * l_tv, {"hoyer": l_hoyer.item(), "tv": l_tv.item(), "vq": 0.0, "active_codes": 0}
    elif mode == "global_only":
        l_vq, ac = codebook.loss_and_update(model)
        return l_vq, {"hoyer": l_hoyer.item(), "tv": l_tv.item(), "vq": l_vq.item(), "active_codes": ac}
    else:  # "whole_model": local + whole-model global VQ merging!
        l_vq, ac = codebook.loss_and_update(model)
        return 0.30 * l_hoyer + 0.25 * l_tv + 0.45 * l_vq, {"hoyer": l_hoyer.item(), "tv": l_tv.item(), "vq": l_vq.item(), "active_codes": ac}


@torch.inference_mode()
def measure_whole_model_compression(model: Model67M) -> dict:
    """Measure exact real lossless `zstd -19` size, Shannon entropy, sparsity, 2D adj-match,
    AND unique 8-weight ternary tuples (out of 3^8 = 6,561) across the ENTIRE model!
    """
    packed_bytes = bytearray()
    sym_bytes = bytearray()
    tot_w = n_neg = n_zero = n_pos = adj_same = adj_tot = 0
    tuples8_set = set()
    tot_tuples8 = 0
    pow3_8 = (3 ** np.arange(8, dtype=np.int32))

    for m in model.modules():
        if isinstance(m, BitLinearA):
            wq, _ = m.quant_weight()
            q = wq.to(torch.int8).cpu().numpy()
            tot_w += q.size
            n_neg += int((q == -1).sum()); n_zero += int((q == 0).sum()); n_pos += int((q == 1).sum())
            if q.shape[1] > 1:
                adj_same += int((q[:, 1:] == q[:, :-1]).sum()); adj_tot += q[:, 1:].size
            u = (q + 1).astype(np.uint8)
            sym_bytes.extend(u.tobytes())
            # Count unique 8-weight ternary blocks across ENTIRE model (exact CSE/dictionary diversity!)
            n8 = (u.shape[1] // 8) * 8
            if n8 > 0:
                b8 = u[:, :n8].reshape(-1, 8).astype(np.int32)
                ids = (b8 * pow3_8[None, :]).sum(axis=1)
                tot_tuples8 += len(ids)
                tuples8_set.update(np.unique(ids).tolist())
            # Exact base-3 packing (5 trits/byte)
            uf = u.ravel()
            pad = (-len(uf)) % 5
            if pad: uf = np.concatenate([uf, np.ones(pad, dtype=np.uint8)])
            u5 = uf.reshape(-1, 5).astype(np.uint16)
            packed_bytes.extend((u5[:,0] + 3*u5[:,1] + 9*u5[:,2] + 27*u5[:,3] + 81*u5[:,4]).astype(np.uint8).tobytes())

    c19 = zstd.ZstdCompressor(level=19)
    c19_long = zstd.ZstdCompressor(compression_params=zstd.ZstdCompressionParameters.from_level(19, enable_ldm=True, window_log=27))
    z_pack = c19.compress(bytes(packed_bytes))
    z_sym = c19.compress(bytes(sym_bytes))
    # Also test zstd -19 --long=27 on sym_bytes (explicit whole-model long-range LZ77 matching!)
    z_long = c19_long.compress(bytes(sym_bytes))
    best_b = min(len(z_pack), len(z_sym), len(z_long))

    p = np.array([n_neg, n_zero, n_pos], dtype=np.float64) / max(1, tot_w)
    p = p[p > 0]
    H = float(-(p * np.log2(p)).sum())
    return {
        "ternary_weights": tot_w,
        "zero_pct": round(100.0 * n_zero / max(1, tot_w), 2),
        "adj_match_pct": round(100.0 * adj_same / max(1, adj_tot), 2),
        "unique_8tuples": len(tuples8_set),
        "unique_8tuples_pct_of_6561": round(100.0 * len(tuples8_set) / 6561.0, 1),
        "shannon_bpw": round(H, 4),
        "zstd19_best_kb": round(best_b / 1024.0, 1),
        "zstd19_best_bpw": round(best_b * 8.0 / max(1, tot_w), 4),
        "ratio_vs_w158": round((tot_w * 1.585 / 8.0) / max(1, best_b), 3),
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
        kw = dict(split="train", streaming=True)
        if ds_id == "code-search-net/code_search_net": kw["trust_remote_code"] = True
        ds = load_dataset(ds_id, cfg, **kw) if cfg else load_dataset(ds_id, **kw)
        for row in ds:
            v = row.get(field, "")
            if isinstance(v, str) and v:
                buf.extend((v + "\n").encode("utf-8", errors="ignore"))
            if len(buf) >= need: break
        (eval_dir / f"{name}.bin").write_bytes(bytes(buf[:65536]))
        chunks.append(np.frombuffer(buf[65536:need], dtype=np.uint8).copy())
        print(f"  [data] {name}: {mb} MB ({time.perf_counter()-t0:.0f}s)", flush=True)

    _stream("prose", "HuggingFaceFW/fineweb-edu", "sample-10BT", "text", 45)
    # Real multi-language GitHub source code (pure parquet, automatic fallback)
    for ds_id, cfg, field in [
        ("bigcode/the-stack-smol", None, "content"),
        ("flytech/python-codes-25k", None, "output"),
        ("iamtarun/python_code_instructions_18k_alpaca", None, "output"),
    ]:
        try:
            _stream("code", ds_id, cfg, field, 45)
            break
        except Exception as e:
            print(f"  [data] fallback from {ds_id}: {e}", flush=True)
    # High-res real natural photos (ethz/food101)
    need_i = 30 * 1024 * 1024 + 65536
    ibuf = bytearray()
    for i, row in enumerate(load_dataset("ethz/food101", split="train", streaming=True)):
        ibuf.extend(np.asarray(row["image"].convert("RGB" if i % 2 else "L"), dtype=np.uint8).tobytes())
        if len(ibuf) >= need_i: break
    (eval_dir / "highres_img.bin").write_bytes(bytes(ibuf[:65536]))
    chunks.append(np.frombuffer(ibuf[65536:need_i], dtype=np.uint8).copy())
    print(f"  [data] highres_img: 30 MB ({time.perf_counter()-t0:.0f}s)", flush=True)

    # Real SQLite DB
    dbp = Path("/content/_tmp_comp.sqlite")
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
    print(f"Built fast real corpus {corpus_path}: {len(blks):,} blocks ({corpus_path.stat().st_size/1e6:.1f} MB) in {time.perf_counter()-t0:.1f}s!", flush=True)


@torch.inference_mode()
def eval_exact_1slot(model: Model67M, eval_dir: Path, n_blocks: int = 16) -> dict:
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
                xt = torch.from_numpy(x_in[bi:bi+1]).cuda()
                yt = torch.from_numpy(raw_b[bi:bi+1].astype(np.int64)).cuda()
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
    print(f"GPU: {gpu_name} ({vram_gb:.1f} GB VRAM) | AMP_DTYPE={AMP_DTYPE} | native_bf16={HAS_NATIVE_BF16}", flush=True)

    corpus_path = Path("/content/_comp_trial_corpus.bin")
    eval_dir = Path("/content/_comp_trial_eval")
    out_path = Path("/content/colab_whole_model_compressibility_results.json")
    build_fast_real_corpus(corpus_path, eval_dir)

    raw_mm = np.memmap(corpus_path, dtype=np.uint8, mode="r")
    n_blocks = len(raw_mm) // 4096
    steps = 1000  # 32.0 MB per run -> fast & decisive on T4/L4!
    bs_1024 = 8 if vram_gb < 18.0 else 16

    # Direct head-to-head comparison: Baseline vs Local-Only vs Global-Only vs Whole-Model (Local + Global VQ)!
    configs = [
        ("baseline",        "local",       0.00, 256),
        ("local_only_0.75", "local",       0.75, 256),
        ("global_vq_0.75",  "global_only", 0.75, 256),
        ("whole_mod_0.75",  "whole_model", 0.75, 256),
        ("whole_mod_2.00",  "whole_model", 2.00, 256),
        ("whole_mod_4.00",  "whole_model", 4.00, 128),
    ]

    results = []
    for name, mode, lam_c, k_codes in configs:
        t0 = time.perf_counter()
        torch.manual_seed(42)
        model = Model67M(d=384, nl=4, nh=8, dff=896, act_bits=5).cuda()
        # Use eager on T4 (SM 7.5 Inductor recompilation overhead on 6 runs isn't worth it) and compile on SM 8.0+
        train_model = torch.compile(model, dynamic=False) if HAS_NATIVE_BF16 else model
        opt = torch.optim.AdamW(model.parameters(), lr=2.0e-3, weight_decay=0.01, fused=True)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1.0e-4)
        scaler = torch.amp.GradScaler("cuda", enabled=(AMP_DTYPE == torch.float16))
        cb = WholeModelCodebook(n_codes=k_codes, block_len=8, ema_decay=0.92) if mode != "local" else None

        tau_t = torch.tensor(1.10, device="cuda")
        null_t = torch.tensor(-2.0, device="cuda")
        rng = np.random.default_rng(2026)
        l1024_steps = steps - 40
        model.train()
        ema = None
        print(f"\n=== [{name}] mode={mode} lam={lam_c} K={k_codes} | {steps} steps (bs={bs_1024}) ===", flush=True)

        for step in range(1, steps + 1):
            frac = (step - 1) / max(1, steps - 1)
            tau = 1.10 * ((0.12 / 1.10) ** frac)
            null_th = -2.0 if frac <= 0.20 else (-2.0 + 10.6 * ((frac - 0.20) / 0.15) if frac <= 0.35 else 8.6)
            tau_t.fill_(tau); null_t.fill_(null_th)
            hard_keys = step > 150
            hard_select = frac > 0.35
            c_ramp = min(1.0, max(0.0, (step - 200) / 300.0))

            L, bs = (1024, bs_1024) if step <= l1024_steps else (4096, 2)
            grad_accum = max(1, (32 * 1024) // (bs * L))
            opt.zero_grad(set_to_none=True)
            ce_v = 0.0
            for _ in range(grad_accum):
                blks = rng.integers(0, n_blocks, size=bs)
                if L < 4096:
                    offs = rng.integers(0, 4096 - L + 1, size=bs)
                    raw_b = np.stack([raw_mm[b*4096 + o : b*4096 + o + L] for b, o in zip(blks, offs)])
                else:
                    raw_b = np.stack([raw_mm[b*4096 : (b+1)*4096] for b in blks])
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

            cinfo = {"vq": 0.0, "active_codes": 0}
            if lam_c > 0.0 and c_ramp > 0.0:
                wc, cinfo = compressibility_loss(model, mode, cb)
                scaler.scale(c_ramp * lam_c * wc).backward()

            scaler.unscale_(opt)
            if math.isfinite(ce_v) and ce_v < 15.0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                scaler.step(opt)
            scaler.update()
            sched.step()
            ema = ce_v if ema is None else 0.95 * ema + 0.05 * ce_v
            if step % 250 == 0 or step == steps:
                wm = measure_whole_model_compression(model)
                print(f"  [{name:15s}] {step:4d}/{steps} | ema={ema:.4f} | zW={wm['zero_pct']:4.1f}% adj={wm['adj_match_pct']:4.1f}% "
                      f"uniq8={wm['unique_8tuples']:4d}/6561 | zstd19={wm['zstd19_best_kb']:6.1f}KB ({wm['zstd19_best_bpw']:.3f}bpw, {wm['ratio_vs_w158']:.2f}x) | {time.perf_counter()-t0:.0f}s", flush=True)

        ev = eval_exact_1slot(model, eval_dir, n_blocks=16)
        wm = measure_whole_model_compression(model)
        row = {"name": name, "mode": mode, "lam": lam_c, "k_codes": k_codes, "eval_bpb": ev["mean_bpb"], "datasets": ev["datasets"], **wm, "elapsed_sec": round(time.perf_counter() - t0, 1)}
        results.append(row)
        print(f"==> [{name:15s}] eval_bpb={ev['mean_bpb']:.4f} | zstd19={wm['zstd19_best_kb']:.1f} KB ({wm['zstd19_best_bpw']:.3f} bpw, {wm['ratio_vs_w158']:.2f}x vs W1.58!) | "
              f"uniq8={wm['unique_8tuples']}/6561 ({wm['unique_8tuples_pct_of_6561']}%) | zW={wm['zero_pct']}% adj={wm['adj_match_pct']}%", flush=True)
        out_path.write_text(json.dumps({"results": results}, indent=2))
        del train_model, model, opt, scaler
        if HAS_NATIVE_BF16:
            torch._dynamo.reset()
        torch.cuda.empty_cache()

    print(f"\nALL DONE! Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
