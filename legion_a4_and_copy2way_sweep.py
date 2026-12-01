#!/usr/bin/env python3
"""Fast 6-Arm Sweep on legion-wsl RTX 3080 (~18 min):
  1. A5 baseline: 2L_RecPar + 100% Tied + Copy4H (Sc=2048), Multi-L {256,512,1024}
  2. A4 (INT4 [-7,+7]) with SubLN + Tied + Copy4H — does SubLN + Copy4H unlock INT4?!
  3. A6 (INT6 [-31,+31]) reference ceiling
  4. 2-Way DirectByteCopy (stores last-2 next-bytes per n-gram bucket, 0 extra hops!)
  5. Bigram-Hash Input Embed (512-entry 2-byte XOR embed added to emb(x_in), 0 extra hops!)
  6. Ultra-Low-Power Silicon Combo: A4 (INT4) + ReLU^2 (~96% zero sparsity) + Tied + Copy4H (Sc=2048)
"""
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

from legion_arch_upgrades_sweep import (
    AMP_DTYPE,
    USE_COMPILE,
    BitLinearA,
    MultiScaleCausalConv,
    RMSNorm,
    load_corpus_and_eval,
    parallel_mingru_scan,
    ste_pm1,
)

RESULTS_PATH = Path("/home/matt/compression/results/legion_a4_and_copy2way_results.json")

_COPY2_C_SRC = r"""
#include <stdint.h>
#include <string.h>
#include <stdlib.h>

static inline uint32_t mix32(uint32_t h, uint32_t x) {
    h ^= x + 0x9e3779b9u + (h << 6) + (h >> 2);
    return h;
}

void exact_byte_copy_2way(
    const int64_t *x_in, int32_t B, int32_t L,
    const int32_t *ngrams, int32_t H, int32_t copy_key_bits, int32_t n_ways,
    int64_t *out_byte, uint8_t *out_hit
) {
    const int32_t n_slots = 1 << copy_key_bits;
    const uint32_t addr_mask = (uint32_t)(n_slots - 1);
    uint8_t *b0 = (uint8_t *)malloc((size_t)n_slots);
    uint8_t *t0 = (uint8_t *)malloc((size_t)n_slots);
    uint8_t *v0 = (uint8_t *)malloc((size_t)n_slots);
    uint8_t *b1 = (uint8_t *)malloc((size_t)n_slots);
    uint8_t *t1 = (uint8_t *)malloc((size_t)n_slots);
    uint8_t *v1 = (uint8_t *)malloc((size_t)n_slots);
    const int32_t H_out = H * n_ways;

    for (int32_t b = 0; b < B; ++b) {
        const int64_t *xb = x_in + (int64_t)b * L;
        for (int32_t hi = 0; hi < H; ++hi) {
            const int32_t ng = ngrams[hi];
            const uint32_t seed = 0x243f6a88u ^ ((uint32_t)hi * 0x85ebca6bu);
            memset(v0, 0, (size_t)n_slots);
            memset(v1, 0, (size_t)n_slots);
            int32_t prev_addr = -1;
            uint8_t prev_tag = 0;

            for (int32_t t = 0; t < L; ++t) {
                const int64_t cur = xb[t];
                if (t >= 1 && prev_addr >= 0 && cur >= 0 && cur < 256) {
                    if (n_ways == 2) {
                        // Only shift to way-1 if it's a different byte or different tag
                        if (!(v0[prev_addr] && t0[prev_addr] == prev_tag && b0[prev_addr] == (uint8_t)cur)) {
                            b1[prev_addr] = b0[prev_addr];
                            t1[prev_addr] = t0[prev_addr];
                            v1[prev_addr] = v0[prev_addr];
                        }
                    }
                    b0[prev_addr] = (uint8_t)cur;
                    t0[prev_addr] = prev_tag;
                    v0[prev_addr] = 1;
                }
                int64_t base = ((int64_t)b * L + t) * H_out + hi * n_ways;
                if (t >= ng) {
                    uint32_t h1 = seed, h2 = seed ^ 0x9e3779b9u;
                    for (int32_t k = 0; k < ng; ++k) {
                        uint32_t v = (uint32_t)(xb[t - k] & 0x1FF);
                        h1 = mix32(h1, v);
                        h2 = mix32(h2, v ^ (uint32_t)(k * 37 + 13));
                    }
                    int32_t addr = (int32_t)(h1 & addr_mask);
                    uint8_t tag = (uint8_t)((h2 >> 8) & 0xFFu);
                    if (v0[addr] && t0[addr] == tag) {
                        out_byte[base] = (int64_t)b0[addr];
                        out_hit[base] = 1;
                    } else {
                        out_byte[base] = 0; out_hit[base] = 0;
                    }
                    if (n_ways == 2) {
                        if (v1[addr] && t1[addr] == tag) {
                            out_byte[base + 1] = (int64_t)b1[addr];
                            out_hit[base + 1] = 1;
                        } else {
                            out_byte[base + 1] = 0; out_hit[base + 1] = 0;
                        }
                    }
                    prev_addr = addr;
                    prev_tag = tag;
                } else {
                    for (int32_t w = 0; w < n_ways; ++w) {
                        out_byte[base + w] = 0; out_hit[base + w] = 0;
                    }
                    prev_addr = -1;
                }
            }
        }
    }
    free(b0); free(t0); free(v0); free(b1); free(t1); free(v1);
}
"""

_LIB2 = None
def get_lib2():
    global _LIB2
    if _LIB2 is None:
        so = Path(tempfile.gettempdir()) / "libexact_byte_copy_2way.so"
        if not so.exists():
            c = Path(tempfile.gettempdir()) / "exact_byte_copy_2way.c"
            c.write_text(_COPY2_C_SRC)
            subprocess.run(["gcc", "-O3", "-shared", "-fPIC", str(c), "-o", str(so)], check=True)
        lib = ctypes.CDLL(str(so))
        lib.exact_byte_copy_2way.argtypes = [
            ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32,
            ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
            ctypes.c_void_p, ctypes.c_void_p,
        ]
        _LIB2 = lib
    return _LIB2

def compute_copy_nway(x_in: torch.Tensor, ngrams=(2, 3, 4, 6), copy_key_bits=11, copy_ways=1):
    lib = get_lib2()
    B, L = x_in.shape
    H = len(ngrams)
    x_np = np.ascontiguousarray(x_in.detach().cpu().numpy(), dtype=np.int64)
    ng_np = np.ascontiguousarray(ngrams, dtype=np.int32)
    out_b = np.empty((B, L, H * copy_ways), dtype=np.int64)
    out_h = np.empty((B, L, H * copy_ways), dtype=np.uint8)
    lib.exact_byte_copy_2way(
        x_np.ctypes.data, B, L, ng_np.ctypes.data, H, copy_key_bits, copy_ways,
        out_b.ctypes.data, out_h.ctypes.data,
    )
    return (
        torch.from_numpy(out_b).to(x_in.device, non_blocking=True),
        torch.from_numpy(out_h).to(x_in.device, dtype=torch.float32, non_blocking=True),
    )


class TiedHashAttnA(nn.Module):
    def __init__(self, d_model, n_heads, key_bits=9, val_bits=16, act_bits=5):
        super().__init__()
        self.n_heads, self.key_bits, self.val_bits = n_heads, key_bits, val_bits
        self.q_proj = BitLinearA(d_model, n_heads * key_bits, bias=True, act_bits=act_bits)
        self.v_proj = BitLinearA(d_model, n_heads * val_bits, bias=False, act_bits=act_bits)
        self.v_scale = nn.Parameter(torch.full((1, 1, n_heads, 1), 0.35))
        self.out_proj = BitLinearA(n_heads * val_bits, d_model, bias=False, act_bits=act_bits)

    def _encode(self, x):
        B, L, _ = x.shape
        qr = self.q_proj(x).reshape(B, L, self.n_heads, self.key_bits)
        vr = self.v_proj(x).reshape(B, L, self.n_heads, self.val_bits)
        bal = 2.0 * torch.tanh(qr.float()).mean(dim=(0, 1)).pow(2).mean()
        return ste_pm1(qr), ste_pm1(vr), bal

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
        return self.out_proj(y.reshape(B, L, self.n_heads * self.val_bits)), {"buckets": float(np.mean(uniq))}


class RecParBlockA(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, key_bits=9, val_bits=16, act_bits=5, ffn_type="swiglu"):
        super().__init__()
        self.ffn_type = ffn_type
        self.qmax = float((1 << (act_bits - 1)) - 1)
        self.n_rec = RMSNorm(d_model)
        self.dw_conv = MultiScaleCausalConv(d_model)
        self.rec_k = BitLinearA(d_model, d_model, bias=True, act_bits=act_bits)
        self.rec_v = BitLinearA(d_model, d_model, bias=False, act_bits=act_bits)
        horizons = torch.exp(torch.linspace(math.log(1.5), math.log(512.0), d_model))
        z0 = 1.0 / horizons
        with torch.no_grad(): self.rec_k.bias.copy_(torch.log(z0 / (1.0 - z0)))
        self.n_rec_mid = RMSNorm(d_model)
        self.rec_out = BitLinearA(d_model, d_model, bias=False, act_bits=act_bits)
        self.n_par = RMSNorm(d_model)
        self.hash_attn = TiedHashAttnA(d_model, n_heads, key_bits=key_bits, val_bits=val_bits, act_bits=act_bits)
        if ffn_type == "relu2":
            self.w1 = BitLinearA(d_model, d_ff, bias=False, act_bits=act_bits)
            self.n_ff_mid = RMSNorm(d_ff)
            self.w2 = BitLinearA(d_ff, d_model, bias=False, act_bits=act_bits)
        else:
            self.w12 = BitLinearA(d_model, 2 * d_ff, bias=False, act_bits=act_bits)
            self.n_ff_mid = RMSNorm(d_ff)
            self.w3 = BitLinearA(d_ff, d_model, bias=False, act_bits=act_bits)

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


class ModelA(nn.Module):
    def __init__(self, d_model=528, n_layers=2, n_heads=16, d_ff=1280, key_bits=9, val_bits=16,
                 act_bits=5, ffn_type="swiglu", copy_key_bits=11, copy_ways=1, bigram_emb=False):
        super().__init__()
        self.act_bits, self.n_layers, self.n_heads = act_bits, n_layers, n_heads
        self.key_bits, self.val_bits = key_bits, val_bits
        self.copy_ngrams = (2, 3, 4, 6)
        self.copy_key_bits, self.copy_ways = copy_key_bits, copy_ways
        self.bigram_emb = bigram_emb
        self.emb = nn.Embedding(257, d_model)
        if bigram_emb:
            self.bi_emb = nn.Embedding(512, d_model)
            nn.init.normal_(self.bi_emb.weight, std=0.02)
        self.blocks = nn.ModuleList([
            RecParBlockA(d_model, n_heads, d_ff, key_bits, val_bits, act_bits=act_bits, ffn_type=ffn_type)
            for _ in range(n_layers)
        ])
        self.norm = RMSNorm(d_model)
        self.head = BitLinearA(d_model, 256, bias=False, act_bits=act_bits)
        self.copy_gate = nn.Linear(d_model, len(self.copy_ngrams) * copy_ways, bias=True)
        nn.init.zeros_(self.copy_gate.weight)
        nn.init.constant_(self.copy_gate.bias, 0.5)

    def forward(self, x_in, tau=0.25, null_thresh=8.6, exact_sram=False, copy_precomp=None):
        h = self.emb(x_in)
        if self.bigram_emb:
            prev = torch.zeros_like(x_in); prev[:, 1:] = x_in[:, :-1]
            bi_idx = ((x_in * 131 + prev * 17) & 511)
            h = h + self.bi_emb(bi_idx)
        bals, stats, last_xn = [], [], h
        for blk in self.blocks:
            h, bal, st, last_xn = blk(h, tau=tau, null_thresh=null_thresh, exact_sram=exact_sram)
            bals.append(bal)
            if st is not None: stats.append(st)
        logits = self.head(self.norm(h))
        pred_b, hit_m = compute_copy_nway(x_in, self.copy_ngrams, self.copy_key_bits, self.copy_ways) if copy_precomp is None else copy_precomp
        alpha = F.softplus(self.copy_gate(last_xn.float())) * hit_m
        logits = logits.float().scatter_add(-1, pred_b, alpha).to(logits.dtype)
        if exact_sram and stats:
            stats[-1]["copy_hit_pct"] = float(hit_m[:, 1:].mean().item() * 100.0)
        return logits, sum(bals) / len(self.blocks), stats

    def hw_stats(self):
        tot_w = sum(m.weight.numel() for m in self.modules() if isinstance(m, BitLinearA))
        hash_kb = self.n_layers * self.n_heads * (1 << self.key_bits) * self.val_bits / (8 * 1024)
        copy_kb = len(self.copy_ngrams) * self.copy_ways * (1 << self.copy_key_bits) * 17.0 / (8 * 1024)
        return dict(
            params_m=round(sum(p.numel() for p in self.parameters()) / 1e6, 2),
            packed_mb=round(tot_w * 1.585 / (8 * 1024 * 1024), 2),
            act_bits=self.act_bits,
            total_sram_kb=round(hash_kb + copy_kb, 1),
        )


@torch.inference_mode()
def eval_multi(model, eval_files, block_sizes=(4096, 2048, 1024, 512, 256)):
    model.eval(); out = {}
    for B_sz in block_sizes:
        n_blks = max(4, min(16, 16384 // B_sz))
        dom_bpb, buks, ffn_z, cp_h = {}, [], [], []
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
                    buks.append(st["buckets"])
                    if "ffn_zero_pct" in st: ffn_z.append(st["ffn_zero_pct"])
                    if "copy_hit_pct" in st: cp_h.append(st["copy_hit_pct"])
        out[str(B_sz)] = {
            "avg_bpb": round(float(np.mean(list(dom_bpb.values()))), 4),
            "buks": round(float(np.mean(buks)), 1),
            "ffn_zero_pct": round(float(np.mean(ffn_z)), 1) if ffn_z else 0.0,
            "copy_hit_pct": round(float(np.mean(cp_h)), 1) if cp_h else 0.0,
        }
    return out


def run_arm(name, cfg, corp, eval_files, steps=1500):
    torch._dynamo.reset()
    torch.manual_seed(42); np.random.seed(42)
    L_list = [256, 512, 1024]
    model = ModelA(**cfg).cuda()
    hw = model.hw_stats()
    print(f"\n=== [{name}] HW={hw} | L={L_list} | steps={steps} ===", flush=True)
    fns = {int(L): (torch.compile(model) if USE_COMPILE else model) for L in set(L_list)}
    opt = torch.optim.AdamW(model.parameters(), lr=2.2e-3, betas=(0.9, 0.95), weight_decay=0.01, fused=True)
    tau_t = torch.tensor(0.80, device="cuda", dtype=torch.float32)
    nl_t = torch.tensor(8.6, device="cuda", dtype=torch.float32)
    rng = np.random.default_rng(1337); n_corp = len(corp)
    t0 = time.time(); ema = None; model.train()

    for step in range(1, steps + 1):
        lr = 2.2e-3 * (step / 120.0) if step <= 120 else 2.2e-3 * (0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * (step - 120) / max(1, steps - 120))))
        for pg in opt.param_groups: pg["lr"] = lr
        tau_t.fill_(0.80 - 0.55 * (step / steps))
        L = int(L_list[(step - 1) % len(L_list)])
        bs = max(1, 4096 // L); ga = 8
        opt.zero_grad(set_to_none=True)
        sl = sb = 0.0
        for _ in range(ga):
            starts = rng.integers(0, (n_corp - L) // 256, size=bs) * 256
            raw = np.stack([corp[s:s+L] for s in starts], axis=0)
            xin = np.empty((bs, L), dtype=np.int64); xin[:, 0] = 256; xin[:, 1:] = raw[:, :-1]
            xt = torch.from_numpy(xin).cuda(non_blocking=True)
            yt = torch.from_numpy(raw.astype(np.int64)).cuda(non_blocking=True)
            c_pre = compute_copy_nway(xt, model.copy_ngrams, model.copy_key_bits, model.copy_ways)
            with torch.amp.autocast("cuda", dtype=AMP_DTYPE):
                logits, bal, _ = fns[L](xt, tau=tau_t, null_thresh=nl_t, exact_sram=False, copy_precomp=c_pre)
                ce = F.cross_entropy(logits.float().reshape(-1, 256), yt.reshape(-1))
                loss = (ce + 0.10 * bal) / ga
            loss.backward()
            sl += ce.item() / ga; sb += bal.item() / ga
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        bpb_s = sl / math.log(2.0)
        ema = bpb_s if ema is None else 0.96 * ema + 0.04 * bpb_s
        if step % 300 == 0 or step == steps:
            el = time.time() - t0
            print(f"  [{name:28s}] {step:4d}/{steps} | ema={ema:.4f} bal={sb:.3f} | {step/el:.2f} step/s | {el:.0f}s", flush=True)

    ev = eval_multi(model, eval_files)
    e4 = ev["4096"]
    print(f"==> [{name:28s}] 4KB={e4['avg_bpb']:.4f} | 2KB={ev['2048']['avg_bpb']:.4f} | 1KB={ev['1024']['avg_bpb']:.4f} | 512B={ev['512']['avg_bpb']:.4f} | 256B={ev['256']['avg_bpb']:.4f} (buks={e4['buks']:.1f}, ffn0={e4['ffn_zero_pct']:.1f}%, cpHit={e4['copy_hit_pct']:.1f}%) | {time.time()-t0:.1f}s", flush=True)
    del fns, model, opt
    gc.collect(); torch.cuda.empty_cache(); torch._dynamo.reset()
    return {"name": name, "config": cfg, "hw": hw, "eval_by_size": ev}


def main():
    corp, eval_files = load_corpus_and_eval()
    arms = [
        ("A1_2L_A5_Base_Sc2048",     dict(d_model=528, n_layers=2, n_heads=16, d_ff=1280, act_bits=5, copy_key_bits=11, copy_ways=1)),
        ("A2_2L_A4_INT4_SubLN_Copy", dict(d_model=528, n_layers=2, n_heads=16, d_ff=1280, act_bits=4, copy_key_bits=11, copy_ways=1)),
        ("A3_2L_A6_INT6_Ceiling",    dict(d_model=528, n_layers=2, n_heads=16, d_ff=1280, act_bits=6, copy_key_bits=11, copy_ways=1)),
        ("A4_2L_A5_Copy2Way_Sc1024", dict(d_model=528, n_layers=2, n_heads=16, d_ff=1280, act_bits=5, copy_key_bits=10, copy_ways=2)),
        ("A5_2L_A5_BigramEmb_Skip",  dict(d_model=528, n_layers=2, n_heads=16, d_ff=1280, act_bits=5, copy_key_bits=11, copy_ways=1, bigram_emb=True)),
        ("A6_2L_A4_ReLU2_UltraLowP", dict(d_model=528, n_layers=2, n_heads=16, d_ff=1920, act_bits=4, ffn_type="relu2", copy_key_bits=11, copy_ways=1)),
    ]
    results = []
    for name, cfg in arms:
        r = run_arm(name, cfg, corp, eval_files, steps=1500)
        results.append(r)
        with open(RESULTS_PATH, "w") as f:
            json.dump({"gpu": torch.cuda.get_device_name(0), "steps": 1500, "results": results}, f, indent=2)
    print("\n=== ALL 6 A4/COPY2WAY/BIGRAM ARMS COMPLETE! ===", flush=True)
    for r in results:
        e = r["eval_by_size"]
        print(f"  {r['name']:28s} | A{r['hw']['act_bits']} SRAM={r['hw']['total_sram_kb']:4.1f}KB | 4KB={e['4096']['avg_bpb']:.4f} 2KB={e['2048']['avg_bpb']:.4f} 1KB={e['1024']['avg_bpb']:.4f} 512B={e['512']['avg_bpb']:.4f} 256B={e['256']['avg_bpb']:.4f}", flush=True)


if __name__ == "__main__":
    main()
