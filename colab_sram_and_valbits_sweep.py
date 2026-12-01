#!/usr/bin/env python3
"""Controlled Hardware Hash-SRAM Size (S = 2^key_bits) & Value-Width (val_bits) Sweep:
Keeps O(1) hardware attention compute identical while sweeping on-chip SRAM:
  1. Hash SRAM Slots per Head S (on 6.7M_2L_SubLN, val_bits=16, L=1024, HardFromStep1):
       - S = 4096 (kb=12, 256 KB SRAM)
       - S = 1024 (kb=10,  64 KB SRAM)
       - S =  512 (kb= 9,  32 KB SRAM — current default)
       - S =  256 (kb= 8,  16 KB SRAM)
       - S =  128 (kb= 7,   8 KB SRAM)
  2. Binary Value Width val_bits (on 6.7M_2L_SubLN, S=512 / kb=9, L=1024, HardFromStep1):
       - val_bits =  8 (16 KB SRAM, 0.5x v_proj/out_proj MACs)
       - val_bits = 16 (32 KB SRAM — default, shared with S=512 arm)
       - val_bits = 32 (64 KB SRAM, 2.0x v_proj/out_proj MACs)

Evaluates EVERY arm with exact O(1) 1-Slot SRAM at test block sizes:
  4096 B (1x), 1024 B (4x intra-4KB par), 512 B (8x), and 256 B (16x)!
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
    from datasets import load_dataset
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "datasets"])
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
            self.conv8(xt[:, self.c1:self.c1 + self.c2])[..., :L],
            self.conv16(xt[:, self.c1 + self.c2:])[..., :L],
        ], dim=1).transpose(1, 2)


class Dense1SlotHashAttn(nn.Module):
    def __init__(self, d: int, nh: int = 16, kb: int = 9, vb: int = 16, act_bits: int = 5):
        super().__init__()
        self.nh, self.kb, self.vb, self.nt = nh, kb, vb, nh // 2
        self.q_proj = BitLinearA(d, nh * kb, bias=True, act_bits=act_bits)
        self.k_untied_proj = BitLinearA(d, (nh - self.nt) * kb, bias=True, act_bits=act_bits)
        self.v_proj = BitLinearA(d, nh * vb, bias=False, act_bits=act_bits)
        self.v_scale = nn.Parameter(torch.full((1, 1, nh, 1), 0.35))
        self.out_proj = BitLinearA(nh * vb, d, bias=False, act_bits=act_bits)

    def _enc(self, x, hard_keys=True):
        B, L, _ = x.shape
        qr = self.q_proj(x).view(B, L, self.nh, self.kb)
        ku = self.k_untied_proj(x).view(B, L, self.nh - self.nt, self.kb)
        kr = torch.cat([qr[:, :, :self.nt], ku], dim=2)
        vr = self.v_proj(x).view(B, L, self.nh, self.vb)
        bal = (torch.tanh(qr).mean(dim=(0, 1)).pow(2).mean() + torch.tanh(ku).mean(dim=(0, 1)).pow(2).mean())
        q = ste_pm1(qr) if hard_keys else torch.tanh(qr)
        k = ste_pm1(kr) if hard_keys else torch.tanh(kr)
        return q, k, ste_pm1(vr), bal

    def forward_train(self, x, tau, null_thresh, hard_keys=True, hard_select=True):
        B, L, _ = x.shape
        q, k, v, bal = self._enc(x, hard_keys=hard_keys)
        q_h = q.permute(0, 2, 1, 3)
        k_s = torch.zeros_like(k); k_s[:, 1:] = k[:, :-1]
        k_h = k_s.permute(0, 2, 1, 3)
        v_h = v.permute(0, 2, 1, 3)
        dot = torch.matmul(q_h.float(), k_h.float().transpose(-2, -1))
        idx = torch.arange(L, device=x.device)
        j = idx.view(1, L); i = idx.view(L, 1)
        scores = (dot + (1e-4 / float(L)) * j) / tau
        scores = scores.masked_fill((j >= i) | (j == 0), -1e4)
        nl = (null_thresh / tau).to(torch.float32).reshape(1, 1, 1, 1).expand(B, self.nh, L, 1)
        cat = torch.cat([scores, nl], dim=-1)
        a_soft = torch.softmax(cat, dim=-1)
        if hard_select:
            idx_max = cat.argmax(dim=-1, keepdim=True)
            a_hard = torch.zeros_like(a_soft).scatter_(-1, idx_max, 1.0)
            a = a_hard + (a_soft - a_soft.detach())
        else:
            a = a_soft
        out = torch.matmul(a[..., :-1], v_h.float()).to(x.dtype)
        out = (out.permute(0, 2, 1, 3) * self.v_scale).reshape(B, L, self.nh * self.vb)
        return self.out_proj(out), bal

    @torch.inference_mode()
    def forward_exact_sram(self, x):
        B, L, _ = x.shape
        q, k, v, _ = self._enc(x, hard_keys=True)
        q_b = (q > 0).to(torch.int64); k_b = (k > 0).to(torch.int64)
        pows = (1 << torch.arange(self.kb, device=x.device, dtype=torch.int64)).view(1, 1, 1, self.kb)
        qa = (q_b * pows).sum(-1).cpu().numpy()
        ka = (k_b * pows).sum(-1).cpu().numpy()
        vn = v.float().cpu().numpy()
        ns = 1 << self.kb
        out = np.zeros((B, L, self.nh, self.vb), dtype=np.float32)
        tot_r = tot_h = 0; ub = []
        for b in range(B):
            for h in range(self.nh):
                sram = np.zeros((ns, self.vb), dtype=np.float32)
                valid = np.zeros(ns, dtype=np.bool_)
                for t in range(L):
                    if t >= 1:
                        sram[ka[b, t - 1, h]] = vn[b, t, h]; valid[ka[b, t - 1, h]] = True
                    tot_r += 1
                    a = qa[b, t, h]
                    if valid[a]:
                        out[b, t, h] = sram[a]; tot_h += 1
                ub.append(int(valid.sum()))
        ot = torch.from_numpy(out).to(device=x.device, dtype=x.dtype)
        ot = (ot * self.v_scale).reshape(B, L, self.nh * self.vb)
        return self.out_proj(ot), {"hit_pct": 100.0 * tot_h / max(1, tot_r), "buckets": float(np.mean(ub)), "slots": ns}


class Block2LSubLN(nn.Module):
    def __init__(self, d=528, nh=16, d_ff=1280, kb=9, vb=16, act_bits=5):
        super().__init__()
        self.n_rec = RMSNorm(d)
        self.dw_conv = MultiScaleCausalConv(d)
        self.rec_k = BitLinearA(d, d, bias=True, act_bits=act_bits)
        self.rec_v = BitLinearA(d, d, bias=False, act_bits=act_bits)
        horizons = torch.exp(torch.linspace(math.log(1.5), math.log(512.0), d))
        z = 1.0 / horizons
        with torch.no_grad():
            self.rec_k.bias.copy_(torch.log(z / (1.0 - z)))
        self.n_rec_mid = RMSNorm(d)
        self.rec_out = BitLinearA(d, d, bias=False, act_bits=act_bits)
        self.hash_attn = Dense1SlotHashAttn(d, nh=nh, kb=kb, vb=vb, act_bits=act_bits)
        self.w12 = BitLinearA(d, 2 * d_ff, bias=False, act_bits=act_bits)
        self.n_ff_mid = RMSNorm(d_ff)
        self.w3 = BitLinearA(d_ff, d, bias=False, act_bits=act_bits)

    def forward(self, x, tau, null_thresh, hard_keys=True, hard_select=True, exact_sram=False):
        xn = self.n_rec(x)
        hc = F.silu(self.dw_conv(xn))
        hr = parallel_mingru_scan(self.rec_k(hc), self.rec_v(hc)).to(x.dtype)
        rec_o = self.rec_out(self.n_rec_mid(hr))
        if exact_sram:
            ao, st = self.hash_attn.forward_exact_sram(xn); bal = torch.zeros((), device=x.device)
        else:
            ao, bal = self.hash_attn.forward_train(xn, tau, null_thresh, hard_keys, hard_select); st = None
        u, g = self.w12(xn).chunk(2, dim=-1)
        ff = self.w3(self.n_ff_mid(F.silu(u) * g))
        return x + rec_o + ao + ff, bal, st


class Model2LSubLN(nn.Module):
    def __init__(self, kb=9, vb=16, d=528, nl=2, nh=16, d_ff=1280):
        super().__init__()
        self.kb, self.vb, self.nh = kb, vb, nh
        self.emb = nn.Embedding(257, d)
        self.blocks = nn.ModuleList([Block2LSubLN(d, nh, d_ff, kb=kb, vb=vb) for _ in range(nl)])
        self.norm = RMSNorm(d)
        self.head = BitLinearA(d, 256, bias=False, act_bits=5)

    def forward(self, x_in, tau=0.25, null_thresh=8.6, hard_keys=True, hard_select=True, exact_sram=False, use_ckpt=True):
        h = self.emb(x_in)
        bals, sts = [], []
        do_ckpt = self.training and (not exact_sram) and use_ckpt
        for blk in self.blocks:
            if do_ckpt:
                def _fn(inp, _b=blk):
                    o, b, _ = _b(inp, tau, null_thresh, hard_keys, hard_select, False)
                    return o, b
                h, b = ckpt.checkpoint(_fn, h, use_reentrant=False); st = None
            else:
                h, b, st = blk(h, tau, null_thresh, hard_keys, hard_select, exact_sram)
            bals.append(b)
            if st is not None: sts.append(st)
        return self.head(self.norm(h)), sum(bals) / len(self.blocks), sts

    def hw_stats(self):
        tot_w = zero_w = 0
        for m in self.modules():
            if isinstance(m, BitLinearA):
                wq, _ = m.quant_weight()
                tot_w += wq.numel(); zero_w += int((wq == 0).sum().item())
        sram_kb = len(self.blocks) * self.nh * (1 << self.kb) * self.vb / (8 * 1024)
        return dict(
            params_m=round(sum(p.numel() for p in self.parameters()) / 1e6, 2),
            packed_mb=round(tot_w * 1.585 / (8 * 1024 * 1024), 2),
            zero_pct=round(100.0 * zero_w / max(1, tot_w), 1),
            slots=1 << self.kb,
            val_bits=self.vb,
            sram_kb=round(sram_kb, 1),
        )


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

    dbp = eval_dir.parent / "_tmp_sram.sqlite"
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
    print(f"Built corpus {corpus_path}: {len(blks):,} blocks in {time.perf_counter()-t0:.1f}s", flush=True)


@torch.inference_mode()
def eval_multiblock_1slot(model: Model2LSubLN, eval_dir: Path, n_blocks_4k: int = 16) -> dict:
    model.eval()
    out_by_sz = {}
    with torch.amp.autocast("cuda", dtype=AMP_DTYPE):
        for sub_sz in [4096, 1024, 512, 256]:
            P = 4096 // sub_sz
            hdr_bits = (4 if P == 1 else 2 * P) * 8.0
            ds_bpb = {}
            hits, buks = [], []
            for p in sorted(eval_dir.glob("*.bin")):
                arr = np.frombuffer(p.read_bytes(), dtype=np.uint8)
                nb4 = min(len(arr) // 4096, n_blocks_4k)
                chunks = arr[: nb4 * 4096].reshape(nb4 * P, sub_sz)
                x_in = np.empty((nb4 * P, sub_sz), dtype=np.int64)
                x_in[:, 0] = 256; x_in[:, 1:] = chunks[:, :-1]
                tot_bits = 0.0
                for bi in range(0, nb4 * P, max(1, 4096 // sub_sz)):
                    xt = torch.from_numpy(x_in[bi:bi + P]).cuda()
                    yt = torch.from_numpy(chunks[bi:bi + P].astype(np.int64)).cuda()
                    logits, _, sts = model(xt, exact_sram=True)
                    for s in sts:
                        hits.append(s["hit_pct"]); buks.append(s["buckets"])
                    tot_bits += (F.cross_entropy(logits.float().reshape(-1, 256), yt.reshape(-1)).item() / math.log(2.0)) * 4096.0 + hdr_bits
                ds_bpb[p.stem] = round(tot_bits / (nb4 * 4096.0), 4)
            out_by_sz[str(sub_sz)] = {
                "mean_bpb": round(float(np.mean(list(ds_bpb.values()))), 4),
                "datasets": ds_bpb,
                "hit_pct": round(float(np.mean(hits)), 1),
                "buckets": round(float(np.mean(buks)), 1),
            }
    return out_by_sz


def main():
    torch.set_float32_matmul_precision("high")
    if HAS_NATIVE_BF16:
        torch.backends.cuda.matmul.allow_tf32 = True
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f"GPU: {gpu_name} ({vram_gb:.1f} GB VRAM) | AMP={AMP_DTYPE}", flush=True)

    corpus_path = Path("/content/_sram_corpus.bin") if Path("/content").exists() else Path("/home/matt/compression/data/_arch_tmp/_arch_corpus.bin")
    eval_dir = Path("/content/_sram_eval") if Path("/content").exists() else Path("/home/matt/compression/data/_arch_tmp/_arch_eval")
    out_path = Path("/content/colab_sram_and_valbits_sweep_results.json") if Path("/content").exists() else Path("/home/matt/compression/results/colab_sram_and_valbits_sweep_results.json")
    build_fast_real_corpus(corpus_path, eval_dir)

    raw_mm = np.memmap(corpus_path, dtype=np.uint8, mode="r")
    n_blocks = len(raw_mm) // 4096

    ARMS = [
        dict(name="S4096_kb12_vb16_256KB", kb=12, vb=16),
        dict(name="S1024_kb10_vb16_64KB",  kb=10, vb=16),
        dict(name="S512_kb9_vb16_32KB",    kb=9,  vb=16),
        dict(name="S256_kb8_vb16_16KB",    kb=8,  vb=16),
        dict(name="S128_kb7_vb16_8KB",     kb=7,  vb=16),
        dict(name="S512_kb9_vb8_16KB",     kb=9,  vb=8),
        dict(name="S512_kb9_vb32_64KB",    kb=9,  vb=32),
    ]

    import os
    steps = int(os.environ.get("STEPS", "1200" if HAS_NATIVE_BF16 else "600"))
    warmup = max(60, steps // 10)
    L = 1024
    max_kb = 8 if vram_gb < 18.0 else (16 if vram_gb < 35.0 else 32)
    bs = max(1, (max_kb * 1024) // L)
    grad_accum = max(1, (32 * 1024) // (bs * L))
    results = []
    done_names = set()
    if out_path.exists():
        try:
            prev = json.loads(out_path.read_text())
            results = prev.get("results", [])
            done_names = {r["name"] for r in results}
        except Exception:
            pass

    for arm in ARMS:
        if arm["name"] in done_names:
            print(f"Skipping already completed arm {arm['name']}", flush=True)
            continue
        t0 = time.perf_counter()
        torch.manual_seed(42)
        model = Model2LSubLN(kb=arm["kb"], vb=arm["vb"]).cuda()
        train_fn = torch.compile(model, dynamic=False) if HAS_NATIVE_BF16 else model
        lr = 1.4e-3
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01, fused=True)
        def _lr_fn(s):
            if s < warmup: return 0.1 + 0.9 * (s / max(1, warmup))
            p = (s - warmup) / max(1, steps - warmup)
            eta = 1.0e-4 / lr
            return eta + 0.5 * (1.0 - eta) * (1.0 + math.cos(math.pi * min(1.0, p)))
        sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_fn)
        scaler = torch.amp.GradScaler("cuda", enabled=(AMP_DTYPE == torch.float16))
        tau_t = torch.tensor(0.80, device="cuda")
        null_t = torch.tensor(arm["kb"] - 0.4, device="cuda")
        rng = np.random.default_rng(20261201)
        hw = model.hw_stats()
        print(f"\n=== [{arm['name']}] HW={hw} | null={arm['kb']-0.4:.1f} ===", flush=True)

        model.train()
        ema = None
        for step in range(1, steps + 1):
            frac = (step - 1) / max(1, steps - 1)
            tau_t.fill_(0.80 * ((0.25 / 0.80) ** frac))
            opt.zero_grad(set_to_none=True)
            ce_v = bal_v = 0.0
            for _ in range(grad_accum):
                blks = rng.integers(0, n_blocks, size=bs)
                offs = rng.integers(0, 4096 - L + 1, size=bs)
                raw_b = np.stack([raw_mm[b * 4096 + o : b * 4096 + o + L] for b, o in zip(blks, offs)])
                x_in = np.empty((bs, L), dtype=np.int64); x_in[:, 0] = 256; x_in[:, 1:] = raw_b[:, :-1]
                xt = torch.from_numpy(x_in).cuda(non_blocking=True)
                yt = torch.from_numpy(raw_b.astype(np.int64)).cuda(non_blocking=True)
                with torch.amp.autocast("cuda", dtype=AMP_DTYPE):
                    logits, bal, _ = train_fn(xt, tau=tau_t, null_thresh=null_t, hard_keys=True, hard_select=True, use_ckpt=True)
                    ce_bpb = F.cross_entropy(logits.float().reshape(-1, 256), yt.reshape(-1)) / math.log(2.0)
                    loss = (ce_bpb + 0.10 * bal) / grad_accum
                scaler.scale(loss).backward()
                ce_v += ce_bpb.item() / grad_accum
                bal_v += bal.item() / grad_accum
            scaler.unscale_(opt)
            if math.isfinite(ce_v) and ce_v < 15.0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                scaler.step(opt)
            scaler.update()
            sched.step()
            ema = ce_v if ema is None else 0.95 * ema + 0.05 * ce_v
            if step % 200 == 0 or step == steps:
                print(f"  [{arm['name']:22s}] {step:4d}/{steps} | ema={ema:.4f} bal={bal_v:.3f} | {time.perf_counter()-t0:.0f}s", flush=True)

        ev = eval_multiblock_1slot(model, eval_dir, n_blocks_4k=16)
        elapsed = round(time.perf_counter() - t0, 1)
        print(f"==> [{arm['name']:22s}] 4KB={ev['4096']['mean_bpb']:.4f} | 1KB={ev['1024']['mean_bpb']:.4f} | 512B={ev['512']['mean_bpb']:.4f} | 256B={ev['256']['mean_bpb']:.4f} (hit4k={ev['4096']['hit_pct']}%, buks4k={ev['4096']['buckets']}/{1<<arm['kb']}) | {elapsed}s", flush=True)
        results.append({"name": arm["name"], "hw": model.hw_stats(), "eval_by_subblock": ev, "elapsed_sec": elapsed})
        out_path.write_text(json.dumps({"gpu": gpu_name, "steps": steps, "results": results}, indent=2))
        del train_fn, model, opt, scaler
        if HAS_NATIVE_BF16:
            torch._dynamo.reset()
        torch.cuda.empty_cache()

    print(f"\nALL 7 SRAM & VAL_BITS ARMS DONE! Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
