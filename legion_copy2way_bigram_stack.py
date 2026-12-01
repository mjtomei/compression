#!/usr/bin/env python3
"""5-Arm Stacking Sweep on legion-wsl RTX 3080 (~20 min):
  B1_2Way_Plus_BigramEmb   : Stack A4 (2-Way Copy4H Sc1024) + A5 (BigramEmb_Skip) — 49 KB SRAM, 0 extra hops!
  B2_4Way_Copy4H_Sc512     : Iso-SRAM 4-Way DirectByteCopy (Sc=512 x 4 ways = 17 KB!) + BigramEmb!
  B3_2Way_BiTri_Emb        : 2-Way Copy4H + Bigram (512) + Trigram (512) XOR input embeddings (0 extra hops!)
  B4_2Way_Bigram_Order1to6 : 2-Way Copy with (1, 2, 3, 4, 6)B + BigramEmb
  B5_Zybo_2L_2Way_Bigram   : Full winning stack on 2.1M_Zybo (0.39 MB ROM, 24.5 KB SRAM -> fits 100% on Zybo BRAM!)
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
    RMSNorm,
    load_corpus_and_eval,
)
from legion_a4_and_copy2way_sweep import RecParBlockA

RESULTS_PATH = Path("/home/matt/compression/results/legion_copy2way_bigram_stack_results.json")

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
                    // Move-to-front LRU across W ways (dedup matching (tag, byte))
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
def get_libn():
    global _LIBN
    if _LIBN is None:
        so = Path(tempfile.gettempdir()) / "libexact_byte_copy_nway.so"
        if not so.exists():
            c = Path(tempfile.gettempdir()) / "exact_byte_copy_nway.c"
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

def compute_copy_lru(x_in, ngrams=(2, 3, 4, 6), copy_key_bits=10, copy_ways=2):
    lib = get_libn()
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


class ModelStack(nn.Module):
    def __init__(self, d_model=528, n_layers=2, n_heads=16, d_ff=1280, key_bits=9, val_bits=16,
                 copy_ngrams=(2, 3, 4, 6), copy_key_bits=10, copy_ways=2,
                 bigram_emb=True, trigram_emb=False):
        super().__init__()
        self.n_layers, self.n_heads, self.key_bits, self.val_bits = n_layers, n_heads, key_bits, val_bits
        self.copy_ngrams = tuple(copy_ngrams)
        self.copy_key_bits, self.copy_ways = copy_key_bits, copy_ways
        self.bigram_emb, self.trigram_emb = bigram_emb, trigram_emb
        self.emb = nn.Embedding(257, d_model)
        if bigram_emb:
            self.bi_emb = nn.Embedding(512, d_model)
            nn.init.normal_(self.bi_emb.weight, std=0.02)
        if trigram_emb:
            self.tri_emb = nn.Embedding(512, d_model)
            nn.init.normal_(self.tri_emb.weight, std=0.02)
        self.blocks = nn.ModuleList([
            RecParBlockA(d_model, n_heads, d_ff, key_bits, val_bits, act_bits=5) for _ in range(n_layers)
        ])
        self.norm = RMSNorm(d_model)
        self.head = BitLinearA(d_model, 256, bias=False, act_bits=5)
        self.copy_gate = nn.Linear(d_model, len(self.copy_ngrams) * copy_ways, bias=True)
        nn.init.zeros_(self.copy_gate.weight)
        nn.init.constant_(self.copy_gate.bias, 0.5)

    def forward(self, x_in, tau=0.25, null_thresh=8.6, exact_sram=False, copy_precomp=None):
        h = self.emb(x_in)
        if self.bigram_emb or self.trigram_emb:
            p1 = torch.zeros_like(x_in); p1[:, 1:] = x_in[:, :-1]
            if self.bigram_emb:
                h = h + self.bi_emb(((x_in * 131 + p1 * 17) & 511))
            if self.trigram_emb:
                p2 = torch.zeros_like(x_in); p2[:, 2:] = x_in[:, :-2]
                h = h + self.tri_emb(((x_in * 131 + p1 * 37 + p2 * 7) & 511))
        bals, stats, last_xn = [], [], h
        for blk in self.blocks:
            h, bal, st, last_xn = blk(h, tau=tau, null_thresh=null_thresh, exact_sram=exact_sram)
            bals.append(bal)
            if st is not None: stats.append(st)
        logits = self.head(self.norm(h))
        pred_b, hit_m = compute_copy_lru(x_in, self.copy_ngrams, self.copy_key_bits, self.copy_ways) if copy_precomp is None else copy_precomp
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
            hash_sram_kb=round(hash_kb, 1),
            copy_sram_kb=round(copy_kb, 1),
            total_sram_kb=round(hash_kb + copy_kb, 1),
        )


@torch.inference_mode()
def eval_multi(model, eval_files, block_sizes=(4096, 2048, 1024, 512, 256)):
    model.eval(); out = {}
    for B_sz in block_sizes:
        n_blks = max(4, min(16, 16384 // B_sz))
        dom_bpb, buks, cp_h = {}, [], []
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
                    if "copy_hit_pct" in st: cp_h.append(st["copy_hit_pct"])
        out[str(B_sz)] = {
            "avg_bpb": round(float(np.mean(list(dom_bpb.values()))), 4),
            "buks": round(float(np.mean(buks)), 1),
            "copy_hit_pct": round(float(np.mean(cp_h)), 1) if cp_h else 0.0,
        }
    return out


def run_arm(name, cfg, corp, eval_files, steps=1500):
    torch._dynamo.reset()
    torch.manual_seed(42); np.random.seed(42)
    L_list = [256, 512, 1024]
    model = ModelStack(**cfg).cuda()
    hw = model.hw_stats()
    print(f"\n=== [{name}] HW={hw} | steps={steps} ===", flush=True)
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
            c_pre = compute_copy_lru(xt, model.copy_ngrams, model.copy_key_bits, model.copy_ways)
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
            print(f"  [{name:26s}] {step:4d}/{steps} | ema={ema:.4f} bal={sb:.3f} | {step/el:.2f} step/s | {el:.0f}s", flush=True)

    ev = eval_multi(model, eval_files)
    e4 = ev["4096"]
    print(f"==> [{name:26s}] 4KB={e4['avg_bpb']:.4f} | 2KB={ev['2048']['avg_bpb']:.4f} | 1KB={ev['1024']['avg_bpb']:.4f} | 512B={ev['512']['avg_bpb']:.4f} | 256B={ev['256']['avg_bpb']:.4f} (buks={e4['buks']:.1f}) | {time.time()-t0:.1f}s", flush=True)
    del fns, model, opt
    gc.collect(); torch.cuda.empty_cache(); torch._dynamo.reset()
    return {"name": name, "config": cfg, "hw": hw, "eval_by_size": ev}


def main():
    corp, eval_files = load_corpus_and_eval()
    arms = [
        ("B1_2Way_Plus_BigramEmb",   dict(d_model=528, n_layers=2, n_heads=16, d_ff=1280, copy_ngrams=(2,3,4,6), copy_key_bits=10, copy_ways=2, bigram_emb=True)),
        ("B2_4Way_Copy4H_Sc512",     dict(d_model=528, n_layers=2, n_heads=16, d_ff=1280, copy_ngrams=(2,3,4,6), copy_key_bits=9,  copy_ways=4, bigram_emb=True)),
        ("B3_2Way_BiTri_Emb",        dict(d_model=528, n_layers=2, n_heads=16, d_ff=1280, copy_ngrams=(2,3,4,6), copy_key_bits=10, copy_ways=2, bigram_emb=True, trigram_emb=True)),
        ("B4_2Way_Bigram_Order1to6", dict(d_model=528, n_layers=2, n_heads=16, d_ff=1280, copy_ngrams=(1,2,3,4,6), copy_key_bits=10, copy_ways=2, bigram_emb=True)),
        ("B5_Zybo_2L_2Way_Bigram",   dict(d_model=288, n_layers=2, n_heads=8,  d_ff=744,  copy_ngrams=(2,3,4,6), copy_key_bits=9,  copy_ways=2, bigram_emb=True)),
    ]
    results = []
    for name, cfg in arms:
        r = run_arm(name, cfg, corp, eval_files, steps=1500)
        results.append(r)
        with open(RESULTS_PATH, "w") as f:
            json.dump({"gpu": torch.cuda.get_device_name(0), "steps": 1500, "results": results}, f, indent=2)
    print("\n=== ALL 5 STACKING ARMS COMPLETE! ===", flush=True)
    for r in results:
        e = r["eval_by_size"]
        print(f"  {r['name']:26s} | SRAM={r['hw']['total_sram_kb']:4.1f}KB | 4KB={e['4096']['avg_bpb']:.4f} 2KB={e['2048']['avg_bpb']:.4f} 1KB={e['1024']['avg_bpb']:.4f} 512B={e['512']['avg_bpb']:.4f} 256B={e['256']['avg_bpb']:.4f}", flush=True)


if __name__ == "__main__":
    main()
