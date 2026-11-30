#!/usr/bin/env python3
"""Decode Pipeline Depth & Latency Ablation (2x2 Factorial at Exact Iso-Params ~6.7M & Iso-SRAM 32 KB)!

Compares 4 hardware-native architectures on the exact same 4-domain real corpus (1,000 steps, W1.58 x A5):
  1. 4L_serial        : 4 layers, d=384, nh=8,  dff=896  | 12 serial sub-blocks (~28 cyc decode latency)
  2. 4L_parallel      : 4 layers, d=384, nh=8,  dff=896  |  4 serial sub-blocks (~11 cyc, 2.5x shallower!)
  3. 2L_wide_serial   : 2 layers, d=528, nh=16, dff=1280 |  6 serial sub-blocks (~15 cyc, 1.9x shallower!)
  4. 2L_wide_parallel : 2 layers, d=528, nh=16, dff=1280 |  2 serial sub-blocks (~7 cyc,  4.0x shallower!)

All 4 have ~6.7M params (1.25 MB ROM), EXACTLY 32 KB total Hash SRAM (32 heads x 512 x 16b), zero multipliers!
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


class FlexBlock(nn.Module):
    """Supports BOTH Serial (MinGRU -> HashSRAM -> FFN) and Parallel (MinGRU || HashSRAM || FFN) sub-blocks!"""
    def __init__(self, d=384, nh=8, dff=896, act_bits=5, parallel_sub: bool = False):
        super().__init__()
        self.parallel_sub = parallel_sub
        self.n_rec = RMSNorm(d)
        self.dw_conv = MultiScaleCausalConv(d)
        self.rec_k = BitLinearA(d, d, bias=True, act_bits=act_bits)
        self.rec_v = BitLinearA(d, d, bias=False, act_bits=act_bits)
        hor = torch.exp(torch.linspace(math.log(1.5), math.log(512.0), d))
        z = 1.0 / hor
        with torch.no_grad(): self.rec_k.bias.copy_(torch.log(z / (1.0 - z)))
        self.rec_out = BitLinearA(d, d, bias=False, act_bits=act_bits)
        if not parallel_sub:
            self.n_attn = RMSNorm(d)
            self.n_ff = RMSNorm(d)
        self.hash_attn = Dense1SlotHashAttn(d, nh=nh, kb=9, vb=16, act_bits=act_bits)
        self.w12 = BitLinearA(d, 2 * dff, bias=False, act_bits=act_bits)
        self.w3 = BitLinearA(dff, d, bias=False, act_bits=act_bits)

    def forward(self, x, tau, null_thresh, hard_keys=True, hard_select=False, exact_sram=False):
        if self.parallel_sub:
            # SINGLE RMSNorm -> ALL 3 branches execute in parallel (3x shallower critical path!)
            xn = self.n_rec(x)
            hc = F.silu(self.dw_conv(xn))
            rec_o = self.rec_out(parallel_mingru_scan(self.rec_k(hc), self.rec_v(hc)).to(x.dtype))
            if exact_sram:
                ao = self.hash_attn.forward_exact_sram(xn); bal = torch.zeros((), device=x.device)
            else:
                ao, bal = self.hash_attn.forward_train(xn, tau, null_thresh, hard_keys, hard_select)
            u, g = self.w12(xn).chunk(2, dim=-1)
            ff_o = self.w3(F.silu(u) * g)
            return x + rec_o + ao + ff_o, bal
        else:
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


class FlexHashFormer(nn.Module):
    def __init__(self, d=384, nl=4, nh=8, dff=896, act_bits=5, parallel_sub: bool = False):
        super().__init__()
        self.nl, self.nh = nl, nh
        self.emb = nn.Embedding(257, d)
        self.blocks = nn.ModuleList([FlexBlock(d, nh, dff, act_bits, parallel_sub=parallel_sub) for _ in range(nl)])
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

    dbp = Path("/content/_tmp_depth.sqlite")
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
def eval_exact_1slot(model: FlexHashFormer, eval_dir: Path, n_blocks: int = 16) -> dict:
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

    corpus_path = Path("/content/_depth_corpus.bin")
    eval_dir = Path("/content/_depth_eval")
    out_path = Path("/content/colab_depth_latency_results.json")
    build_fast_real_corpus(corpus_path, eval_dir)

    raw_mm = np.memmap(corpus_path, dtype=np.uint8, mode="r")
    n_blocks = len(raw_mm) // 4096
    steps = 1000
    bs_1024 = 8 if vram_gb < 18.0 else 16

    # (name, d, nl, nh, dff, parallel_sub, serial_subblocks)
    import os
    only_2l = os.environ.get("ONLY_2L", "0") == "1"
    all_configs = [
        ("4L_serial",        384, 4,  8,  896, False, 12),
        ("4L_parallel",      384, 4,  8,  896, True,   4),
        ("2L_wide_serial",   528, 2, 16, 1280, False,  6),
        ("2L_wide_parallel", 528, 2, 16, 1280, True,   2),
    ]
    configs = [c for c in all_configs if c[0].startswith("2L_")] if only_2l else all_configs

    results = []
    for name, d, nl, nh, dff, par_sub, n_stages in configs:
        t0 = time.perf_counter()
        torch.manual_seed(42)
        model = FlexHashFormer(d=d, nl=nl, nh=nh, dff=dff, act_bits=5, parallel_sub=par_sub).cuda()
        train_model = torch.compile(model, dynamic=False) if HAS_NATIVE_BF16 else model
        opt = torch.optim.AdamW(model.parameters(), lr=2.0e-3, weight_decay=0.01, fused=True)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1.0e-4)
        scaler = torch.amp.GradScaler("cuda", enabled=(AMP_DTYPE == torch.float16))

        n_params = round(sum(p.numel() for p in model.parameters()) / 1e6, 2)
        sram_kb = round(nl * nh * 512 * 16 / (8 * 1024), 1)
        tau_t = torch.tensor(1.10, device="cuda")
        null_t = torch.tensor(-2.0, device="cuda")
        rng = np.random.default_rng(2026)
        l1024_steps = steps - 40
        model.train()
        ema = None
        print(f"\n=== [{name}] {n_params}M params | {sram_kb} KB SRAM | {n_stages} serial stages | d={d} L={nl} H={nh} dff={dff} par={par_sub} ===", flush=True)

        for step in range(1, steps + 1):
            frac = (step - 1) / max(1, steps - 1)
            tau = 1.10 * ((0.12 / 1.10) ** frac)
            null_th = -2.0 if frac <= 0.20 else (-2.0 + 10.6 * ((frac - 0.20) / 0.15) if frac <= 0.35 else 8.6)
            tau_t.fill_(tau); null_t.fill_(null_th)
            hard_keys = step > 150
            hard_select = frac > 0.35

            L, bs = (1024, bs_1024) if step <= l1024_steps else (4096, 1)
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

            scaler.unscale_(opt)
            if math.isfinite(ce_v) and ce_v < 15.0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                scaler.step(opt)
            scaler.update()
            sched.step()
            ema = ce_v if ema is None else 0.95 * ema + 0.05 * ce_v

            if step % 250 == 0 or step == steps:
                print(f"  [{name:16s}] {step:4d}/{steps} | ema={ema:.4f} | {time.perf_counter()-t0:.0f}s", flush=True)

        ev = eval_exact_1slot(model, eval_dir, n_blocks=16)
        row = {
            "name": name, "params_m": n_params, "sram_kb": sram_kb, "serial_subblocks": n_stages,
            "eval_bpb": ev["mean_bpb"], "datasets": ev["datasets"],
            "elapsed_sec": round(time.perf_counter() - t0, 1),
        }
        results.append(row)
        print(f"==> [{name:16s}] EXACT 1-Slot 4KB = {ev['mean_bpb']:.4f} bpb | stages={n_stages:2d} | ds={ev['datasets']} | {time.perf_counter()-t0:.0f}s", flush=True)
        out_path.write_text(json.dumps({"gpu": gpu_name, "results": results}, indent=2))
        del train_model, model, opt, scaler
        if HAS_NATIVE_BF16:
            torch._dynamo.reset()
        torch.cuda.empty_cache()

    print(f"\nALL DEPTH/LATENCY ABLATION DONE! Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
