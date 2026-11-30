#!/usr/bin/env python3
"""Clean Controlled Ablation on 6.7M_2L Parallel (d=528, L=2, H=16, dff=1280, A5):
  Question 1: Soft->Hard (65% soft -> 35% exact hs=1) vs. Hard-from-Step-1 (100% exact hs=1, null=8.6 from step 1!)
  Question 2: From the EXACT SAME step-1200 checkpoint, branch +100 steps at L=1024 vs. +100 steps at L=4096 (hs=1)!

Eliminates all seed noise and answers BOTH training-schedule questions decisively on exact 1-Slot 4 KB eval!
"""
import copy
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
        uniq_b = []
        for bi in range(B):
            for hi in range(self.nh):
                tab = np.full(ns, -1, dtype=np.int64)
                for t in range(1, L):
                    tab[ka[bi, t - 1, hi]] = t
                    hp[bi, t, hi] = tab[qa[bi, t, hi]]
                uniq_b.append(int((tab >= 0).sum()))
        ht = torch.from_numpy(hp).to(x.device)
        valid = ht >= 0
        b_i = torch.arange(B, device=x.device)[:, None, None]
        h_i = torch.arange(self.nh, device=x.device)[None, None, :]
        g = v[b_i, ht.clamp(min=0), h_i]
        y = torch.where(valid.unsqueeze(-1), g, torch.zeros_like(g)) * self.v_scale.to(v.dtype)
        st = {"hit_pct": float(valid[:, 1:].float().mean().item() * 100.0), "buckets": float(np.mean(uniq_b))}
        return self.out_proj(y.reshape(B, L, self.nh * self.vb)), st


class ParallelBlock(nn.Module):
    def __init__(self, d=528, nh=16, dff=1280, act_bits=5):
        super().__init__()
        self.n_rec = RMSNorm(d)
        self.dw_conv = MultiScaleCausalConv(d)
        self.rec_k = BitLinearA(d, d, bias=True, act_bits=act_bits)
        self.rec_v = BitLinearA(d, d, bias=False, act_bits=act_bits)
        hor = torch.exp(torch.linspace(math.log(1.5), math.log(512.0), d))
        z = 1.0 / hor
        with torch.no_grad(): self.rec_k.bias.copy_(torch.log(z / (1.0 - z)))
        self.rec_out = BitLinearA(d, d, bias=False, act_bits=act_bits)
        self.hash_attn = Dense1SlotHashAttn(d, nh=nh, kb=9, vb=16, act_bits=act_bits)
        self.w12 = BitLinearA(d, 2 * dff, bias=False, act_bits=act_bits)
        self.w3 = BitLinearA(dff, d, bias=False, act_bits=act_bits)

    def forward(self, x, tau, null_thresh, hard_keys=True, hard_select=False, exact_sram=False):
        xn = self.n_rec(x)
        hc = F.silu(self.dw_conv(xn))
        rec_o = self.rec_out(parallel_mingru_scan(self.rec_k(hc), self.rec_v(hc)).to(x.dtype))
        if exact_sram:
            ao, st = self.hash_attn.forward_exact_sram(xn); bal = torch.zeros((), device=x.device)
        else:
            ao, bal = self.hash_attn.forward_train(xn, tau, null_thresh, hard_keys, hard_select); st = None
        u, g = self.w12(xn).chunk(2, dim=-1)
        ff_o = self.w3(F.silu(u) * g)
        return x + rec_o + ao + ff_o, bal, st


class Model2LPar(nn.Module):
    def __init__(self, d=528, nl=2, nh=16, dff=1280, act_bits=5):
        super().__init__()
        self.emb = nn.Embedding(257, d)
        self.blocks = nn.ModuleList([ParallelBlock(d, nh, dff, act_bits) for _ in range(nl)])
        self.norm = RMSNorm(d)
        self.head = BitLinearA(d, 256, bias=False, act_bits=act_bits)

    def forward(self, x_in, tau=0.25, null_thresh=8.6, hard_keys=True, hard_select=False, exact_sram=False, use_ckpt=True):
        h = self.emb(x_in); bals, sts = [], []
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

    dbp = eval_dir.parent / "_tmp_sched.sqlite"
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
    print(f"Built corpus {corpus_path}: {len(blks):,} blocks ({corpus_path.stat().st_size/1e6:.1f} MB) in {time.perf_counter()-t0:.1f}s", flush=True)


@torch.inference_mode()
def eval_exact_1slot(model: Model2LPar, eval_dir: Path, n_blocks: int = 16) -> dict:
    model.eval()
    ds_bpb = {}
    hits, buks = [], []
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
                logits, _, sts = model(xt, exact_sram=True)
                for s in sts:
                    hits.append(s["hit_pct"]); buks.append(s["buckets"])
                tot_bits += (F.cross_entropy(logits.float().reshape(-1, 256), yt.reshape(-1)).item() / math.log(2.0)) * 4096.0 + 32.0
            ds_bpb[p.stem] = round(tot_bits / (nb * 4096.0), 4)
    return {
        "mean_bpb": round(float(np.mean(list(ds_bpb.values()))), 4),
        "datasets": ds_bpb,
        "hit_pct": round(float(np.mean(hits)), 1),
        "buckets": round(float(np.mean(buks)), 1),
    }


def run_tail_branch(base_sd: dict, raw_mm, n_blocks: int, eval_dir: Path, tail_L: int, tail_steps: int, bs_1024: int, label: str) -> dict:
    t0 = time.perf_counter()
    model = Model2LPar().cuda()
    model.load_state_dict(base_sd)
    train_fn = (torch.compile(model, dynamic=False) if (HAS_NATIVE_BF16 and tail_L == 1024) else model)
    opt = torch.optim.AdamW(model.parameters(), lr=3.0e-4, weight_decay=0.01, fused=True)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=tail_steps, eta_min=5.0e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=(AMP_DTYPE == torch.float16))
    tau_t = torch.tensor(0.14, device="cuda")
    null_t = torch.tensor(8.6, device="cuda")
    rng = np.random.default_rng(99999)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    bs = bs_1024 if tail_L == 1024 else (4 if vram_gb > 40.0 else 1)
    grad_accum = max(1, (32 * 1024) // (bs * tail_L))
    model.train()
    for step in range(1, tail_steps + 1):
        opt.zero_grad(set_to_none=True)
        ce_v = 0.0
        for _ in range(grad_accum):
            blks = rng.integers(0, n_blocks, size=bs)
            if tail_L < 4096:
                offs = rng.integers(0, 4096 - tail_L + 1, size=bs)
                raw_b = np.stack([raw_mm[b * 4096 + o : b * 4096 + o + tail_L] for b, o in zip(blks, offs)])
            else:
                raw_b = np.stack([raw_mm[b * 4096 : (b + 1) * 4096] for b in blks])
            x_in = np.empty((bs, tail_L), dtype=np.int64); x_in[:, 0] = 256; x_in[:, 1:] = raw_b[:, :-1]
            xt = torch.from_numpy(x_in).cuda(non_blocking=True)
            yt = torch.from_numpy(raw_b.astype(np.int64)).cuda(non_blocking=True)
            with torch.amp.autocast("cuda", dtype=AMP_DTYPE):
                logits, bal, _ = train_fn(xt, tau=tau_t, null_thresh=null_t, hard_keys=True, hard_select=True, use_ckpt=True)
                ce_bpb = F.cross_entropy(logits.float().reshape(-1, 256), yt.reshape(-1)) / math.log(2.0)
                loss = (ce_bpb + 0.06 * bal) / grad_accum
            scaler.scale(loss).backward()
            ce_v += ce_bpb.item() / grad_accum
        scaler.unscale_(opt)
        if math.isfinite(ce_v) and ce_v < 15.0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            scaler.step(opt)
        scaler.update()
        sched.step()
        if step % 50 == 0 or step == tail_steps:
            print(f"    [branch:{label}] {step:3d}/{tail_steps} L={tail_L} | ce={ce_v:.4f} | {time.perf_counter()-t0:.0f}s", flush=True)
    ev = eval_exact_1slot(model, eval_dir, n_blocks=16)
    print(f"  ==> [branch:{label}] EXACT 1-Slot 4KB = {ev['mean_bpb']:.4f} bpb (hit={ev['hit_pct']}%, buks={ev['buckets']}/512) | ds={ev['datasets']}", flush=True)
    del train_fn, model, opt, scaler
    if HAS_NATIVE_BF16:
        torch._dynamo.reset()
    torch.cuda.empty_cache()
    return {"label": label, "tail_L": tail_L, "tail_steps": tail_steps, **ev, "elapsed_sec": round(time.perf_counter() - t0, 1)}


def main():
    torch.set_float32_matmul_precision("high")
    if HAS_NATIVE_BF16:
        torch.backends.cuda.matmul.allow_tf32 = True
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f"GPU: {gpu_name} ({vram_gb:.1f} GB VRAM) | AMP={AMP_DTYPE}", flush=True)

    if Path("/content").exists():
        corpus_path = Path("/content/_sched_corpus.bin")
        eval_dir = Path("/content/_sched_eval")
        out_path = Path("/content/colab_hard_vs_soft_and_L4096_results.json")
    else:
        work_dir = Path("/home/matt/compression/data/_sched_tmp")
        work_dir.mkdir(parents=True, exist_ok=True)
        corpus_path = work_dir / "_sched_corpus.bin"
        eval_dir = work_dir / "_sched_eval"
        out_path = Path("/home/matt/compression/results/colab_hard_vs_soft_and_L4096_results.json")
    build_fast_real_corpus(corpus_path, eval_dir)

    raw_mm = np.memmap(corpus_path, dtype=np.uint8, mode="r")
    n_blocks = len(raw_mm) // 4096
    base_steps = 1200
    tail_steps = 100
    bs_1024 = 8 if vram_gb < 18.0 else (32 if vram_gb > 40.0 else 16)

    results = []
    for mode in ["SoftToHard", "HardFromStep1"]:
        t0 = time.perf_counter()
        torch.manual_seed(42)
        model = Model2LPar().cuda()
        train_model = torch.compile(model, dynamic=False) if HAS_NATIVE_BF16 else model
        opt = torch.optim.AdamW(model.parameters(), lr=2.0e-3, weight_decay=0.01, fused=True)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=base_steps, eta_min=2.0e-4)
        scaler = torch.amp.GradScaler("cuda", enabled=(AMP_DTYPE == torch.float16))
        tau_t = torch.tensor(1.10, device="cuda")
        null_t = torch.tensor(8.6 if mode == "HardFromStep1" else -2.0, device="cuda")
        rng = np.random.default_rng(2026)
        grad_accum = max(1, (32 * 1024) // (bs_1024 * 1024))
        model.train()
        ema = None
        print(f"\n=== [{mode}] {base_steps} steps @ L=1024 (6.78M 2L_wide_parallel) ===", flush=True)

        for step in range(1, base_steps + 1):
            frac = (step - 1) / max(1, base_steps - 1)
            tau = 1.10 * ((0.14 / 1.10) ** frac)
            if mode == "HardFromStep1":
                null_th = 8.6
                hard_keys = True
                hard_select = True
            else:
                if frac <= 0.25: null_th = -2.0
                elif frac <= 0.45: null_th = -2.0 + 10.6 * ((frac - 0.25) / 0.20)
                else: null_th = 8.6
                hard_keys = step > 150
                hard_select = frac > 0.65
            tau_t.fill_(tau); null_t.fill_(null_th)

            opt.zero_grad(set_to_none=True)
            ce_v = bal_v = 0.0
            for _ in range(grad_accum):
                blks = rng.integers(0, n_blocks, size=bs_1024)
                offs = rng.integers(0, 4096 - 1024 + 1, size=bs_1024)
                raw_b = np.stack([raw_mm[b * 4096 + o : b * 4096 + o + 1024] for b, o in zip(blks, offs)])
                x_in = np.empty((bs_1024, 1024), dtype=np.int64); x_in[:, 0] = 256; x_in[:, 1:] = raw_b[:, :-1]
                xt = torch.from_numpy(x_in).cuda(non_blocking=True)
                yt = torch.from_numpy(raw_b.astype(np.int64)).cuda(non_blocking=True)
                with torch.amp.autocast("cuda", dtype=AMP_DTYPE):
                    logits, bal, _ = train_model(xt, tau=tau_t, null_thresh=null_t, hard_keys=hard_keys, hard_select=hard_select, use_ckpt=True)
                    ce_bpb = F.cross_entropy(logits.float().reshape(-1, 256), yt.reshape(-1)) / math.log(2.0)
                    loss = (ce_bpb + 0.06 * bal) / grad_accum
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
            if step % 300 == 0 or step == base_steps:
                print(f"  [{mode:14s}] {step:4d}/{base_steps} hs={int(hard_select)} | ema={ema:.4f} bal={bal_v:.3f} | {time.perf_counter()-t0:.0f}s", flush=True)

        ev_base = eval_exact_1slot(model, eval_dir, n_blocks=16)
        print(f"==> [{mode:14s} @ step {base_steps} (L=1024 only)] EXACT 1-Slot 4KB = {ev_base['mean_bpb']:.4f} bpb (hit={ev_base['hit_pct']}%, buks={ev_base['buckets']}/512) | ds={ev_base['datasets']}", flush=True)
        base_sd = copy.deepcopy({k: v.cpu() for k, v in model.state_dict().items()})
        del train_model, model, opt, scaler
        if HAS_NATIVE_BF16:
            torch._dynamo.reset()
        torch.cuda.empty_cache()

        # Branched zero-noise test from EXACT SAME checkpoint: +100 steps L=1024 vs +100 steps L=4096!
        br_1024 = run_tail_branch(base_sd, raw_mm, n_blocks, eval_dir, 1024, tail_steps, bs_1024, f"{mode}_plus100_L1024")
        br_4096 = run_tail_branch(base_sd, raw_mm, n_blocks, eval_dir, 4096, tail_steps, bs_1024, f"{mode}_plus100_L4096")

        results.append({
            "mode": mode, "base_steps": base_steps,
            "base_L1024_only": ev_base,
            "branch_plus100_L1024": br_1024,
            "branch_plus100_L4096": br_4096,
            "delta_L4096_vs_L1024": round(br_4096["mean_bpb"] - br_1024["mean_bpb"], 4),
        })
        out_path.write_text(json.dumps({"gpu": gpu_name, "results": results}, indent=2))

    print(f"\nALL SCHEDULE ABLATIONS DONE! Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
