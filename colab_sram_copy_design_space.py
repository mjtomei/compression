#!/usr/bin/env python3
"""Colab Sweep [1/2]: S_hash x val_bits x S_copy SRAM Design-Space Map on 2L_RecPar + Tied + Copy4H.

100% self-contained (works on Colab A100/H100/L4/G4 bf16 or T4 fp16).
Evaluates bit-exact O(1) 1-Slot across 5 block sizes (4096 / 2048 / 1024 / 512 / 256 B).
"""
import ctypes
import gc
import io
import json
import math
import os
import sqlite3
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HAS_BF16 = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8
AMP_DTYPE = torch.bfloat16 if HAS_BF16 else torch.float16
USE_COMPILE = HAS_BF16
WORK = Path("/content/hf_sram2")
DATA_DIR = WORK / "data"
RESULTS_PATH = WORK / "colab_sram_copy_design_space_results.json"

_COPY_C_SRC = r"""
#include <stdint.h>
#include <string.h>
#include <stdlib.h>

static inline uint32_t mix32(uint32_t h, uint32_t x) {
    h ^= x + 0x9e3779b9u + (h << 6) + (h >> 2);
    return h;
}

void exact_byte_copy_lookup(
    const int64_t *x_in, int32_t B, int32_t L,
    const int32_t *ngrams, int32_t H, int32_t copy_key_bits,
    int64_t *out_byte, uint8_t *out_hit
) {
    const int32_t n_slots = 1 << copy_key_bits;
    const uint32_t addr_mask = (uint32_t)(n_slots - 1);
    uint8_t *tbl_byte = (uint8_t *)malloc((size_t)n_slots);
    uint8_t *tbl_tag  = (uint8_t *)malloc((size_t)n_slots);
    uint8_t *tbl_vld  = (uint8_t *)malloc((size_t)n_slots);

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
                if (t >= 1 && prev_addr >= 0 && cur >= 0 && cur < 256) {
                    tbl_byte[prev_addr] = (uint8_t)cur;
                    tbl_tag[prev_addr] = prev_tag;
                    tbl_vld[prev_addr] = 1;
                }
                int64_t out_idx = ((int64_t)b * L + t) * H + hi;
                if (t >= ng) {
                    uint32_t h1 = seed, h2 = seed ^ 0x9e3779b9u;
                    for (int32_t k = 0; k < ng; ++k) {
                        uint32_t v = (uint32_t)(xb[t - k] & 0x1FF);
                        h1 = mix32(h1, v);
                        h2 = mix32(h2, v ^ (uint32_t)(k * 37 + 13));
                    }
                    int32_t addr = (int32_t)(h1 & addr_mask);
                    uint8_t tag = (uint8_t)((h2 >> 8) & 0xFFu);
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
    free(tbl_byte); free(tbl_tag); free(tbl_vld);
}
"""

_COPY_LIB = None
def get_copy_lib():
    global _COPY_LIB
    if _COPY_LIB is None:
        so = Path(tempfile.gettempdir()) / "libexact_byte_copy_v2.so"
        if not so.exists():
            c = Path(tempfile.gettempdir()) / "exact_byte_copy_v2.c"
            c.write_text(_COPY_C_SRC)
            subprocess.run(["gcc", "-O3", "-shared", "-fPIC", str(c), "-o", str(so)], check=True)
        lib = ctypes.CDLL(str(so))
        lib.exact_byte_copy_lookup.argtypes = [
            ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32,
            ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32,
            ctypes.c_void_p, ctypes.c_void_p,
        ]
        _COPY_LIB = lib
    return _COPY_LIB

def compute_exact_byte_copy(x_in: torch.Tensor, ngrams=(2, 3, 4, 6), copy_key_bits: int = 9):
    lib = get_copy_lib()
    B, L = x_in.shape
    H = len(ngrams)
    x_np = np.ascontiguousarray(x_in.detach().cpu().numpy(), dtype=np.int64)
    ng_np = np.ascontiguousarray(ngrams, dtype=np.int32)
    out_b = np.empty((B, L, H), dtype=np.int64)
    out_h = np.empty((B, L, H), dtype=np.uint8)
    lib.exact_byte_copy_lookup(
        x_np.ctypes.data, B, L, ng_np.ctypes.data, H, copy_key_bits,
        out_b.ctypes.data, out_h.ctypes.data,
    )
    return (
        torch.from_numpy(out_b).to(x_in.device, non_blocking=True),
        torch.from_numpy(out_h).to(x_in.device, dtype=torch.float32, non_blocking=True),
    )


def build_corpus():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    eval_dir = DATA_DIR / "eval"
    eval_dir.mkdir(exist_ok=True)
    corp_path = DATA_DIR / "corpus.bin"
    if corp_path.exists() and len(list(eval_dir.glob("*.bin"))) == 4:
        return np.fromfile(corp_path, dtype=np.uint8), {p.stem: np.fromfile(p, dtype=np.uint8) for p in sorted(eval_dir.glob("*.bin"))}

    from datasets import load_dataset
    t0 = time.time()
    chunks = []
    # 1. Prose (FineWeb-Edu)
    buf = bytearray()
    for ex in load_dataset("HuggingFaceFW/fineweb-edu", "sample-10BT", split="train", streaming=True):
        buf.extend(ex["text"].encode("utf-8", errors="ignore") + b"\n\n")
        if len(buf) >= 42_000_000: break
    (eval_dir / "prose.bin").write_bytes(buf[:1_000_000])
    chunks.append(bytes(buf[1_000_000:41_000_000]))
    print(f"  [data] prose ready ({time.time()-t0:.1f}s)", flush=True)

    # 2. Code (Python/C/JS via codeparrot-clean)
    buf = bytearray()
    for ex in load_dataset("codeparrot/codeparrot-clean", split="train", streaming=True):
        buf.extend(ex["content"].encode("utf-8", errors="ignore") + b"\n")
        if len(buf) >= 42_000_000: break
    (eval_dir / "code.bin").write_bytes(buf[:1_000_000])
    chunks.append(bytes(buf[1_000_000:41_000_000]))
    print(f"  [data] code ready ({time.time()-t0:.1f}s)", flush=True)

    # 3. High-Res Raw RGB Images (CIFAR-100 / Food101 raw RGB bytes)
    buf = bytearray()
    for ex in load_dataset("uoft-cs/cifar100", split="train", streaming=True):
        buf.extend(np.asarray(ex["img"], dtype=np.uint8).tobytes())
        if len(buf) >= 26_000_000: break
    (eval_dir / "highres_img.bin").write_bytes(buf[:1_000_000])
    chunks.append(bytes(buf[1_000_000:26_000_000]))
    print(f"  [data] img ready ({time.time()-t0:.1f}s)", flush=True)

    # 4. Real 4 KB Page-Aligned SQLite DB
    db_path = DATA_DIR / "synth.sqlite"
    if db_path.exists(): db_path.unlink()
    con = sqlite3.connect(str(db_path))
    con.execute("PRAGMA page_size=4096;")
    con.execute("CREATE TABLE items (id INTEGER PRIMARY KEY, cat TEXT, val REAL, ts INTEGER, payload TEXT);")
    rng = np.random.default_rng(7)
    cats = ["alpha", "beta", "gamma", "delta", "epsilon", "zeta"]
    rows = [(i, cats[i % 6], float(rng.normal(100, 15)), 1700000000 + i * 7, f"record_{i:06d}_hash_{(i*2654435761)%999999:06d}") for i in range(180_000)]
    con.executemany("INSERT INTO items VALUES (?,?,?,?,?)", rows)
    con.commit(); con.close()
    sq = db_path.read_bytes()
    (eval_dir / "sqlite.bin").write_bytes(sq[:1_000_000])
    chunks.append(sq[1_000_000:])
    print(f"  [data] sqlite {len(sq)/1e6:.1f} MB ready ({time.time()-t0:.1f}s)", flush=True)

    # Interleave 4 KB blocks across all 4 domains
    blks = []
    for ch in chunks:
        n = len(ch) // 4096
        for i in range(n):
            blks.append(ch[i*4096:(i+1)*4096])
    rng = np.random.default_rng(123)
    perm = rng.permutation(len(blks))
    with open(corp_path, "wb") as f:
        for idx in perm:
            f.write(blks[idx])
    print(f"Built corpus: {len(blks)*4096/1e6:.1f} MB in {time.time()-t0:.1f}s", flush=True)
    return np.fromfile(corp_path, dtype=np.uint8), {p.stem: np.fromfile(p, dtype=np.uint8) for p in sorted(eval_dir.glob("*.bin"))}


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))
        self.eps = eps
    def forward(self, x):
        return (x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)).to(x.dtype) * self.w

def ste_pm1(x):
    y = torch.where(x >= 0.0, torch.ones_like(x), -torch.ones_like(x))
    return y + (torch.tanh(x) - torch.tanh(x).detach())

def parallel_mingru_scan(k_raw, v_raw):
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
        self.c = d_model // 3
        self.c4  = nn.Conv1d(self.c, self.c, 4, padding=3, groups=self.c)
        self.c8  = nn.Conv1d(self.c, self.c, 8, padding=7, groups=self.c)
        self.c16 = nn.Conv1d(self.c, self.c, 16, padding=15, groups=self.c)
    def forward(self, x):
        L = x.shape[1]; xt = x.transpose(1, 2); c = self.c
        return torch.cat([self.c4(xt[:, :c])[..., :L], self.c8(xt[:, c:2*c])[..., :L], self.c16(xt[:, 2*c:3*c])[..., :L]], dim=1).transpose(1, 2)

class BitLinearA(nn.Linear):
    def __init__(self, in_f, out_f, bias=False, act_bits=5):
        super().__init__(in_f, out_f, bias=bias)
        self.qmax = float((1 << (act_bits - 1)) - 1)
    def quant_weight(self):
        gamma = self.weight.abs().mean(dim=-1, keepdim=True).clamp_min(1e-5)
        return torch.clamp(torch.round(self.weight / gamma), -1.0, 1.0), gamma
    def forward(self, x):
        sc = x.abs().amax(dim=-1, keepdim=True).clamp_min(1e-5) / self.qmax
        xq = x + (torch.clamp(torch.round(x / sc), -self.qmax, self.qmax) * sc - x).detach()
        wq, g = self.quant_weight()
        we = self.weight + (wq * g - self.weight).detach()
        return F.linear(xq, we, self.bias)

class TiedHashAttn(nn.Module):
    def __init__(self, d_model, n_heads, key_bits=9, val_bits=16):
        super().__init__()
        self.n_heads, self.key_bits, self.val_bits = n_heads, key_bits, val_bits
        self.q_proj = BitLinearA(d_model, n_heads * key_bits, bias=True)
        self.v_proj = BitLinearA(d_model, n_heads * val_bits, bias=False)
        self.v_scale = nn.Parameter(torch.full((1, 1, n_heads, 1), 0.35))
        self.out_proj = BitLinearA(n_heads * val_bits, d_model, bias=False)

    def _encode(self, x):
        B, L, _ = x.shape
        qr = self.q_proj(x).reshape(B, L, self.n_heads, self.key_bits)
        vr = self.v_proj(x).reshape(B, L, self.n_heads, self.val_bits)
        bal = 2.0 * torch.tanh(qr.float()).mean(dim=(0, 1)).pow(2).mean()
        q = ste_pm1(qr); v = ste_pm1(vr)
        return q, v, bal

    def forward_train(self, x, tau, null_thresh):
        B, L, _ = x.shape
        q, v, bal = self._encode(x)
        q_h = q.permute(0, 2, 1, 3)
        k_s = torch.zeros_like(q); k_s[:, 1:] = q[:, :-1]
        k_h = k_s.permute(0, 2, 1, 3)
        v_h = v.permute(0, 2, 1, 3)
        sim = torch.matmul(q_h.to(AMP_DTYPE), k_h.to(AMP_DTYPE).transpose(-2, -1)).float()
        pos = torch.arange(L, device=x.device, dtype=torch.float32)
        scores = (sim + 1.20 * (pos / max(1, L - 1))[None, None, None, :]) / tau
        s_idx = torch.arange(L, device=x.device)[None, :]
        t_idx = torch.arange(L, device=x.device)[:, None]
        scores = scores.masked_fill(((s_idx == 0) | (s_idx > t_idx))[None, None, :, :], float("-inf"))
        nl = (null_thresh / tau).to(torch.float32).reshape(1, 1, 1, 1).expand(B, self.n_heads, L, 1)
        cat = torch.cat([scores, nl], dim=-1)
        a_soft = torch.softmax(cat, dim=-1)
        idx = cat.argmax(dim=-1, keepdim=True)
        a = torch.zeros_like(a_soft).scatter_(-1, idx, 1.0) + (a_soft - a_soft.detach())
        y = torch.matmul(a[..., :L].to(v.dtype), v_h) * self.v_scale.permute(0, 2, 1, 3).to(v.dtype)
        return self.out_proj(y.transpose(1, 2).reshape(B, L, self.n_heads * self.val_bits)), bal

    @torch.inference_mode()
    def forward_exact_sram(self, x):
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
            "n_slots": n_slots,
        }

class RecParBlock(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, key_bits=9, val_bits=16):
        super().__init__()
        self.n_rec = RMSNorm(d_model)
        self.dw_conv = MultiScaleCausalConv(d_model)
        self.rec_k = BitLinearA(d_model, d_model, bias=True)
        self.rec_v = BitLinearA(d_model, d_model, bias=False)
        horizons = torch.exp(torch.linspace(math.log(1.5), math.log(512.0), d_model))
        z0 = 1.0 / horizons
        with torch.no_grad(): self.rec_k.bias.copy_(torch.log(z0 / (1.0 - z0)))
        self.n_rec_mid = RMSNorm(d_model)
        self.rec_out = BitLinearA(d_model, d_model, bias=False)
        self.n_par = RMSNorm(d_model)
        self.hash_attn = TiedHashAttn(d_model, n_heads, key_bits=key_bits, val_bits=val_bits)
        self.w12 = BitLinearA(d_model, 2 * d_ff, bias=False)
        self.n_ff_mid = RMSNorm(d_ff)
        self.w3 = BitLinearA(d_ff, d_model, bias=False)

    def forward(self, x, tau, null_thresh, exact_sram=False):
        hc = F.silu(self.dw_conv(self.n_rec(x)))
        hr = parallel_mingru_scan(self.rec_k(hc), self.rec_v(hc)).to(x.dtype)
        x = x + self.rec_out(self.n_rec_mid(hr))
        xn = self.n_par(x)
        if exact_sram:
            ao, st = self.hash_attn.forward_exact_sram(xn)
            bal = torch.zeros((), device=x.device)
        else:
            ao, bal = self.hash_attn.forward_train(xn, tau=tau, null_thresh=null_thresh)
            st = None
        u, g = self.w12(xn).chunk(2, dim=-1)
        ff = self.w3(self.n_ff_mid(F.silu(u) * g))
        return x + ao + ff, bal, st, xn

class HashFormerRecParCopy(nn.Module):
    def __init__(self, d_model=528, n_layers=2, n_heads=16, d_ff=1280, key_bits=9, val_bits=16,
                 copy_ngrams=(2, 3, 4, 6), copy_key_bits=9):
        super().__init__()
        self.n_layers, self.n_heads, self.key_bits, self.val_bits = n_layers, n_heads, key_bits, val_bits
        self.copy_ngrams = tuple(copy_ngrams) if copy_ngrams else None
        self.copy_key_bits = copy_key_bits
        self.emb = nn.Embedding(257, d_model)
        self.blocks = nn.ModuleList([RecParBlock(d_model, n_heads, d_ff, key_bits, val_bits) for _ in range(n_layers)])
        self.norm = RMSNorm(d_model)
        self.head = BitLinearA(d_model, 256, bias=False)
        if self.copy_ngrams:
            self.copy_gate = nn.Linear(d_model, len(self.copy_ngrams), bias=True)
            nn.init.zeros_(self.copy_gate.weight)
            nn.init.constant_(self.copy_gate.bias, 0.5)

    def forward(self, x_in, tau=0.25, null_thresh=None, exact_sram=False, copy_precomp=None):
        if null_thresh is None:
            null_thresh = torch.tensor(float(self.key_bits) - 0.4, device=x_in.device, dtype=torch.float32)
        h = self.emb(x_in)
        bals, stats, last_xn = [], [], h
        for blk in self.blocks:
            h, bal, st, last_xn = blk(h, tau=tau, null_thresh=null_thresh, exact_sram=exact_sram)
            bals.append(bal)
            if st is not None: stats.append(st)
        logits = self.head(self.norm(h))
        if self.copy_ngrams is not None:
            pred_b, hit_m = compute_exact_byte_copy(x_in, self.copy_ngrams, self.copy_key_bits) if copy_precomp is None else copy_precomp
            alpha = F.softplus(self.copy_gate(last_xn.float())) * hit_m
            logits = logits.float().scatter_add(-1, pred_b, alpha).to(logits.dtype)
            if exact_sram and stats:
                stats[-1]["copy_hit_pct"] = float(hit_m[:, 1:].mean().item() * 100.0)
        return logits, sum(bals) / len(self.blocks), stats

    def hw_stats(self):
        tot_w = sum(m.weight.numel() for m in self.modules() if isinstance(m, BitLinearA))
        hash_kb = self.n_layers * self.n_heads * (1 << self.key_bits) * self.val_bits / (8 * 1024)
        copy_kb = (len(self.copy_ngrams) * (1 << self.copy_key_bits) * 17.0 / (8 * 1024)) if self.copy_ngrams else 0.0
        return dict(
            params_m=round(sum(p.numel() for p in self.parameters()) / 1e6, 2),
            packed_mb=round(tot_w * 1.585 / (8 * 1024 * 1024), 2),
            hash_sram_kb=round(hash_kb, 1),
            copy_sram_kb=round(copy_kb, 2),
            total_sram_kb=round(hash_kb + copy_kb, 2),
        )


@torch.inference_mode()
def eval_multi_size(model, eval_files, block_sizes=(4096, 2048, 1024, 512, 256)):
    model.eval()
    out = {}
    for B_sz in block_sizes:
        n_blks = max(4, min(16, 16384 // B_sz))
        dom_bpb, hits, buks, cp_h = {}, [], [], []
        with torch.amp.autocast("cuda", dtype=AMP_DTYPE):
            for name, arr in eval_files.items():
                stride = max(B_sz, (len(arr) - B_sz) // n_blks)
                xb = np.stack([arr[i*stride:i*stride+B_sz] for i in range(n_blks)], axis=0)
                xin = np.empty((n_blks, B_sz), dtype=np.int64); xin[:, 0] = 256; xin[:, 1:] = xb[:, :-1]
                xt = torch.from_numpy(xin).cuda(); yt = torch.from_numpy(xb.astype(np.int64)).cuda()
                logits, _, sts = model(xt, exact_sram=True)
                ce = F.cross_entropy(logits.float().reshape(-1, 256), yt.reshape(-1)).item()
                dom_bpb[name] = round(ce / math.log(2.0) + 32.0 / B_sz, 4)
                for st in sts:
                    hits.append(st["hit_pct"]); buks.append(st["buckets"])
                    if "copy_hit_pct" in st: cp_h.append(st["copy_hit_pct"])
        out[str(B_sz)] = {
            "avg_bpb": round(float(np.mean(list(dom_bpb.values()))), 4),
            "by_domain": dom_bpb,
            "hit_pct": round(float(np.mean(hits)), 1),
            "buks": round(float(np.mean(buks)), 1),
            "copy_hit_pct": round(float(np.mean(cp_h)), 1) if cp_h else 0.0,
        }
    return out


def run_arm(name, cfg, corp, eval_files, steps=2000):
    torch._dynamo.reset()
    torch.manual_seed(42); np.random.seed(42)
    m_cfg = {k: v for k, v in cfg.items() if k not in ("L_list", "lr")}
    model = HashFormerRecParCopy(**m_cfg).cuda()
    hw = model.hw_stats()
    L_list = cfg.get("L_list", [256, 512, 1024])
    lr_max = cfg.get("lr", 2.2e-3)
    print(f"\n=== [{name}] HW={hw} | L={L_list} | steps={steps} ===", flush=True)

    fns = {int(L): (torch.compile(model) if USE_COMPILE else model) for L in set(L_list)}
    opt = torch.optim.AdamW(model.parameters(), lr=lr_max, betas=(0.9, 0.95), weight_decay=0.01, fused=HAS_BF16)
    scaler = torch.amp.GradScaler("cuda", enabled=not HAS_BF16)
    tau_t = torch.tensor(0.80, device="cuda", dtype=torch.float32)
    nl_t = torch.tensor(float(model.key_bits) - 0.4, device="cuda", dtype=torch.float32)
    rng = np.random.default_rng(1337)
    n_corp = len(corp)
    t0 = time.time(); ema = None
    model.train()

    for step in range(1, steps + 1):
        lr = lr_max * (step / 150.0) if step <= 150 else lr_max * (0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * (step - 150) / max(1, steps - 150))))
        for pg in opt.param_groups: pg["lr"] = lr
        tau_t.fill_(0.80 - 0.55 * (step / steps))
        L = int(L_list[(step - 1) % len(L_list)])
        bs = max(1, 4096 // L); ga = 8
        fn = fns[L]
        opt.zero_grad(set_to_none=True)
        sl = sb = 0.0
        for _ in range(ga):
            starts = rng.integers(0, (n_corp - L) // 256, size=bs) * 256
            raw = np.stack([corp[s:s+L] for s in starts], axis=0)
            xin = np.empty((bs, L), dtype=np.int64); xin[:, 0] = 256; xin[:, 1:] = raw[:, :-1]
            xt = torch.from_numpy(xin).cuda(non_blocking=True)
            yt = torch.from_numpy(raw.astype(np.int64)).cuda(non_blocking=True)
            c_pre = compute_exact_byte_copy(xt, model.copy_ngrams, model.copy_key_bits) if model.copy_ngrams else None
            with torch.amp.autocast("cuda", dtype=AMP_DTYPE):
                logits, bal, _ = fn(xt, tau=tau_t, null_thresh=nl_t, exact_sram=False, copy_precomp=c_pre)
                ce = F.cross_entropy(logits.float().reshape(-1, 256), yt.reshape(-1))
                loss = (ce + 0.10 * bal) / ga
            scaler.scale(loss).backward()
            sl += ce.item() / ga; sb += bal.item() / ga
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt); scaler.update()
        bpb_s = sl / math.log(2.0)
        ema = bpb_s if ema is None else 0.96 * ema + 0.04 * bpb_s
        if step % 500 == 0 or step == steps:
            el = time.time() - t0
            print(f"  [{name:26s}] {step:4d}/{steps} | ema={ema:.4f} bal={sb:.3f} | {step/el:.2f} step/s | {el:.0f}s", flush=True)

    el_tr = time.time() - t0
    ev = eval_multi_size(model, eval_files)
    e4 = ev["4096"]
    print(f"==> [{name:26s}] 4KB={e4['avg_bpb']:.4f} | 2KB={ev['2048']['avg_bpb']:.4f} | 1KB={ev['1024']['avg_bpb']:.4f} | 512B={ev['512']['avg_bpb']:.4f} | 256B={ev['256']['avg_bpb']:.4f} (buks={e4['buks']:.1f}, cpHit={e4['copy_hit_pct']:.1f}%) | {time.time()-t0:.1f}s", flush=True)
    del fns, model, opt
    gc.collect(); torch.cuda.empty_cache(); torch._dynamo.reset()
    return {"name": name, "config": cfg, "hw": hw, "train_sec": round(el_tr, 1), "eval_by_size": ev}


def main():
    gpu = torch.cuda.get_device_name(0)
    steps = 2000 if HAS_BF16 else 800
    print(f"GPU: {gpu} | AMP={AMP_DTYPE} | compile={USE_COMPILE} | steps={steps}", flush=True)
    corp, eval_files = build_corpus()

    arms = [
        ("C1_S512_vb16_Sc512",   dict(d_model=528, n_layers=2, n_heads=16, d_ff=1280, key_bits=9,  val_bits=16, copy_key_bits=9)),
        ("C2_S512_vb16_Sc2048",  dict(d_model=528, n_layers=2, n_heads=16, d_ff=1280, key_bits=9,  val_bits=16, copy_key_bits=11)),
        ("C3_S512_vb16_Sc4096",  dict(d_model=528, n_layers=2, n_heads=16, d_ff=1280, key_bits=9,  val_bits=16, copy_key_bits=12)),
        ("C4_S256_vb16_Sc2048",  dict(d_model=528, n_layers=2, n_heads=16, d_ff=1280, key_bits=8,  val_bits=16, copy_key_bits=11)),
        ("C5_S512_vb32_Sc2048",  dict(d_model=528, n_layers=2, n_heads=16, d_ff=1280, key_bits=9,  val_bits=32, copy_key_bits=11)),
        ("C6_S1024_vb16_Sc2048", dict(d_model=528, n_layers=2, n_heads=16, d_ff=1280, key_bits=10, val_bits=16, copy_key_bits=11)),
        ("C7_S2048_vb16_Sc2048", dict(d_model=528, n_layers=2, n_heads=16, d_ff=1280, key_bits=11, val_bits=16, copy_key_bits=11)),
        ("C8_S4096_vb16_Sc4096", dict(d_model=528, n_layers=2, n_heads=16, d_ff=1280, key_bits=12, val_bits=16, copy_key_bits=12)),
    ]

    results = []
    for name, cfg in arms:
        r = run_arm(name, cfg, corp, eval_files, steps=steps)
        results.append(r)
        with open(RESULTS_PATH, "w") as f:
            json.dump({"gpu": gpu, "steps": steps, "results": results}, f, indent=2)

    print("\n=== SRAM x VAL_BITS x COPY-DEPTH DESIGN SPACE COMPLETE! ===", flush=True)
    for r in results:
        e = r["eval_by_size"]
        print(f"  {r['name']:24s} | SRAM={r['hw']['total_sram_kb']:5.1f}KB ({r['hw']['hash_sram_kb']:.0f}+{r['hw']['copy_sram_kb']:.1f}) | 4KB={e['4096']['avg_bpb']:.4f} 2KB={e['2048']['avg_bpb']:.4f} 1KB={e['1024']['avg_bpb']:.4f} 512B={e['512']['avg_bpb']:.4f} 256B={e['256']['avg_bpb']:.4f} | cpHit={e['4096']['copy_hit_pct']:.1f}%", flush=True)


if __name__ == "__main__":
    main()
