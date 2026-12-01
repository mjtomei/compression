#!/usr/bin/env python3
"""Complete Depth/Stage Knee (6.7M 1L..4L) + 23M Architecture Scout (2L/4L/8L) + Multi-L Targeting
on legion-wsl RTX 3080 (bf16 + compile, 100% reliable, zero Colab websocket drops!).

Uses our NEW champion base: RecThenPar_SubLN + 100% Tied Keys + 4-Way LRU DirectByteCopy (Sc=512, 17 KB) + BigramEmb!
Evaluates bit-exact O(1) 1-Slot across all 5 block sizes (4096 / 2048 / 1024 / 512 / 256 B).
"""
import gc
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as ckpt

from legion_arch_upgrades_sweep import AMP_DTYPE, USE_COMPILE, BitLinearA, RMSNorm, load_corpus_and_eval
from legion_a4_and_copy2way_sweep import RecParBlockA
from legion_copy2way_bigram_stack import compute_copy_lru, eval_multi

RESULTS_PATH = Path("/home/matt/compression/results/legion_depth_23m_and_multil_results.json")


class ModelCkpt(nn.Module):
    def __init__(self, d_model=528, n_layers=2, n_heads=16, d_ff=1280, key_bits=9, val_bits=16,
                 copy_ngrams=(2, 3, 4, 6), copy_key_bits=9, copy_ways=4, bigram_emb=True, use_ckpt=False):
        super().__init__()
        self.n_layers, self.n_heads, self.key_bits, self.val_bits = n_layers, n_heads, key_bits, val_bits
        self.copy_ngrams = tuple(copy_ngrams)
        self.copy_key_bits, self.copy_ways = copy_key_bits, copy_ways
        self.bigram_emb, self.use_ckpt = bigram_emb, use_ckpt
        self.emb = nn.Embedding(257, d_model)
        if bigram_emb:
            self.bi_emb = nn.Embedding(512, d_model)
            nn.init.normal_(self.bi_emb.weight, std=0.02)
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
        if self.bigram_emb:
            p1 = torch.zeros_like(x_in); p1[:, 1:] = x_in[:, :-1]
            h = h + self.bi_emb(((x_in * 131 + p1 * 17) & 511))
        bals, stats, last_xn = [], [], h
        do_ckpt = self.training and (not exact_sram) and self.use_ckpt
        for blk in self.blocks:
            if do_ckpt:
                def _fn(inp, _b=blk):
                    o, b, _, xn = _b(inp, tau=tau, null_thresh=null_thresh, exact_sram=False)
                    return o, b, xn
                h, bal, last_xn = ckpt.checkpoint(_fn, h, use_reentrant=False)
                st = None
            else:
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


def run_arm(name, cfg, corp, eval_files, steps=1500):
    torch._dynamo.reset()
    torch.manual_seed(42); np.random.seed(42)
    m_cfg = {k: v for k, v in cfg.items() if k not in ("L_list", "lr", "mb_bytes")}
    L_list = cfg.get("L_list", [256, 512, 1024])
    lr_max = cfg.get("lr", 2.2e-3)
    mb_bytes = cfg.get("mb_bytes", 4096)  # reduce to 2048 for 23M so VRAM stays tiny!
    model = ModelCkpt(**m_cfg).cuda()
    hw = model.hw_stats()
    print(f"\n=== [{name}] HW={hw} | L={L_list} | steps={steps} ===", flush=True)

    fns = {int(L): (torch.compile(model) if USE_COMPILE else model) for L in set(L_list)}
    opt = torch.optim.AdamW(model.parameters(), lr=lr_max, betas=(0.9, 0.95), weight_decay=0.01, fused=True)
    tau_t = torch.tensor(0.80, device="cuda", dtype=torch.float32)
    nl_t = torch.tensor(8.6, device="cuda", dtype=torch.float32)
    rng = np.random.default_rng(1337); n_corp = len(corp)
    t0 = time.time(); ema = None; model.train()

    for step in range(1, steps + 1):
        lr = lr_max * (step / 120.0) if step <= 120 else lr_max * (0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * (step - 120) / max(1, steps - 120))))
        for pg in opt.param_groups: pg["lr"] = lr
        tau_t.fill_(0.80 - 0.55 * (step / steps))
        L = int(L_list[(step - 1) % len(L_list)])
        bs = max(1, mb_bytes // L)
        ga = max(1, 32768 // (bs * L))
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
            print(f"  [{name:24s}] {step:4d}/{steps} | ema={ema:.4f} bal={sb:.3f} | {step/el:.2f} step/s | {el:.0f}s", flush=True)

    ev = eval_multi(model, eval_files)
    e4 = ev["4096"]
    print(f"==> [{name:24s}] 4KB={e4['avg_bpb']:.4f} | 2KB={ev['2048']['avg_bpb']:.4f} | 1KB={ev['1024']['avg_bpb']:.4f} | 512B={ev['512']['avg_bpb']:.4f} | 256B={ev['256']['avg_bpb']:.4f} (buks={e4['buks']:.1f}) | {time.time()-t0:.1f}s", flush=True)
    del fns, model, opt
    gc.collect(); torch.cuda.empty_cache(); torch._dynamo.reset()
    return {"name": name, "config": cfg, "hw": hw, "eval_by_size": ev}


def main():
    corp, eval_files = load_corpus_and_eval()
    arms = [
        # Part A: 6.7M Depth / Stage Knee (Tied + 4-Way Copy + BigramEmb)
        ("D1_6.7M_1L_2Stage",     dict(d_model=744, n_layers=1, n_heads=32, d_ff=1680, L_list=[256, 512, 1024])),
        ("D2_6.7M_2L_4Stage",     dict(d_model=528, n_layers=2, n_heads=16, d_ff=1280, L_list=[256, 512, 1024])),
        ("D3_6.7M_3L_6Stage",     dict(d_model=432, n_layers=3, n_heads=12, d_ff=1008, L_list=[256, 512, 1024], use_ckpt=True)),
        ("D4_6.7M_4L_8Stage",     dict(d_model=384, n_layers=4, n_heads=8,  d_ff=864,  L_list=[256, 512, 1024], use_ckpt=True)),

        # Part B: 23M Architecture Scout (2L 4-stage vs 4L 8-stage vs 8L 16-stage)
        ("M1_23M_2L_4Stage",      dict(d_model=960, n_layers=2, n_heads=32, d_ff=2256, L_list=[256, 512, 1024], lr=1.6e-3, use_ckpt=True, mb_bytes=2048)),
        ("M2_23M_4L_8Stage",      dict(d_model=672, n_layers=4, n_heads=16, d_ff=1632, L_list=[256, 512, 1024], lr=1.6e-3, use_ckpt=True, mb_bytes=2048)),
        ("M3_23M_8L_16Stage",     dict(d_model=504, n_layers=8, n_heads=12, d_ff=1152, L_list=[256, 512, 1024], lr=1.4e-3, use_ckpt=True, mb_bytes=2048)),

        # Part C: Block-Size Targeting Mixes on D2_6.7M_2L_4Stage
        ("L1_Pure_L256",          dict(d_model=528, n_layers=2, n_heads=16, d_ff=1280, L_list=[256])),
        ("L2_Pure_L1024",         dict(d_model=528, n_layers=2, n_heads=16, d_ff=1280, L_list=[1024])),
        ("L3_FullRange_256_2048", dict(d_model=528, n_layers=2, n_heads=16, d_ff=1280, L_list=[256, 512, 1024, 2048], mb_bytes=2048)),
        ("L4_ShortBiased_Mix",    dict(d_model=528, n_layers=2, n_heads=16, d_ff=1280, L_list=[256, 256, 512, 1024])),
    ]
    results = []
    for name, cfg in arms:
        r = run_arm(name, cfg, corp, eval_files, steps=1500)
        results.append(r)
        with open(RESULTS_PATH, "w") as f:
            json.dump({"gpu": torch.cuda.get_device_name(0), "steps": 1500, "results": results}, f, indent=2)
    print("\n=== ALL 11 DEPTH / 23M / MULTI-L ARMS COMPLETE! ===", flush=True)
    for r in results:
        e = r["eval_by_size"]
        print(f"  {r['name']:24s} | ROM={r['hw']['packed_mb']:.2f}MB SRAM={r['hw']['total_sram_kb']:5.1f}KB | 4KB={e['4096']['avg_bpb']:.4f} 2KB={e['2048']['avg_bpb']:.4f} 1KB={e['1024']['avg_bpb']:.4f} 512B={e['512']['avg_bpb']:.4f} 256B={e['256']['avg_bpb']:.4f}", flush=True)


if __name__ == "__main__":
    main()
