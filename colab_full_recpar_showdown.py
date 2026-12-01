#!/usr/bin/env python3
"""Full-Scale (10,000 steps = 320 MB/arm, 8.3x pilot scale) 1L_RecThenPar_SubLN Showdown on Colab (A100/H100/G4/L4):
Tests 5 critical questions on a larger 250 MB 4-domain real corpus with exact O(1) 1-Slot eval at 4KB/1KB/512B/256B:
  1. 1L_6.7M_RecThenPar_SubLN_Hard1_L512   : Full-scale HardFromStep1 @ L=512 (32 KB SRAM, vb=16)
  2. 1L_6.7M_RecThenPar_SubLN_SoftHard_L512: Exact iso-token Soft->Hard (65% soft -> 35% hard) — does HardFromStep1 hold at scale?
  3. 1L_6.7M_RecThenPar_SubLN_MultiL       : Multi-L training (L in {256, 512, 1024} per step) vs fixed L=512!
  4. 1L_6.7M_RecThenPar_SubLN_vb32_64KB    : Combines our two biggest HW wins (1L_RecThenPar + val_bits=32, 64 KB SRAM)!
  5. 2.1M_Zybo_1L_RecThenPar_SubLN_L512    : 1L_RecThenPar + SubLN at exact Zybo Z7-20 FPGA budget (2.13M, 0.39 MB ROM, 16 KB SRAM)!
"""
import json
import math
import os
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
    def __init__(self, d: int, nh: int = 32, kb: int = 9, vb: int = 16, act_bits: int = 5):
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
        return self.out_proj(ot), {"hit_pct": 100.0 * tot_h / max(1, tot_r), "buckets": float(np.mean(ub))}


class RecThenParBlock(nn.Module):
    """2-stage optimal hardware block:
      Stage 1: RMSNorm -> MultiScaleConv -> rec_k/v -> MinGRU -> SubLN -> rec_out -> x_mid
      Stage 2: RMSNorm -> [Dense1SlotHashAttn || SwiGLU-SubLN-FFN] -> x_out
    Same 5-hop critical path as 2L_parallel, 100% contextual hash keys, ~30% less recurrent state!"""
    def __init__(self, d: int, nh: int, d_ff: int, kb: int = 9, vb: int = 16, act_bits: int = 5):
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
        self.n_par = RMSNorm(d)
        self.hash_attn = Dense1SlotHashAttn(d, nh=nh, kb=kb, vb=vb, act_bits=act_bits)
        self.w12 = BitLinearA(d, 2 * d_ff, bias=False, act_bits=act_bits)
        self.n_ff_mid = RMSNorm(d_ff)
        self.w3 = BitLinearA(d_ff, d, bias=False, act_bits=act_bits)

    def forward(self, x, tau, null_thresh, hard_keys=True, hard_select=True, exact_sram=False):
        xn = self.n_rec(x)
        hc = F.silu(self.dw_conv(xn))
        hr = parallel_mingru_scan(self.rec_k(hc), self.rec_v(hc)).to(x.dtype)
        x_mid = x + self.rec_out(self.n_rec_mid(hr))
        xp = self.n_par(x_mid)
        if exact_sram:
            ao, st = self.hash_attn.forward_exact_sram(xp); bal = torch.zeros((), device=x.device)
        else:
            ao, bal = self.hash_attn.forward_train(xp, tau, null_thresh, hard_keys, hard_select); st = None
        u, g = self.w12(xp).chunk(2, dim=-1)
        ff = self.w3(self.n_ff_mid(F.silu(u) * g))
        return x_mid + ao + ff, bal, st


class ModelRecThenPar(nn.Module):
    def __init__(self, d=744, nl=1, nh=32, d_ff=1632, kb=9, vb=16):
        super().__init__()
        self.nh, self.kb, self.vb = nh, kb, vb
        self.emb = nn.Embedding(257, d)
        self.blocks = nn.ModuleList([RecThenParBlock(d, nh, d_ff, kb=kb, vb=vb) for _ in range(nl)])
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
            sram_kb=round(sram_kb, 1),
        )


def build_large_real_corpus(corpus_path: Path, eval_dir: Path):
    eval_dir.mkdir(parents=True, exist_ok=True)
    if corpus_path.exists() and corpus_path.stat().st_size > 220_000_000:
        return
    t0 = time.perf_counter()
    chunks = []
    def _stream(name, ds_id, cfg, field, mb):
        need = mb * 1024 * 1024 + 131072
        buf = bytearray()
        ds = load_dataset(ds_id, cfg, split="train", streaming=True) if cfg else load_dataset(ds_id, split="train", streaming=True)
        for row in ds:
            v = row.get(field, "")
            if isinstance(v, str) and v:
                buf.extend((v + "\n").encode("utf-8", errors="ignore"))
            if len(buf) >= need: break
        (eval_dir / f"{name}.bin").write_bytes(bytes(buf[:131072]))
        chunks.append(np.frombuffer(buf[131072:need], dtype=np.uint8).copy())
        print(f"  [data] {name}: {mb} MB ({time.perf_counter()-t0:.0f}s)", flush=True)

    _stream("prose", "HuggingFaceFW/fineweb-edu", "sample-10BT", "text", 90)
    _stream("code", "flytech/python-codes-25k", None, "output", 75)
    need_i = 55 * 1024 * 1024 + 131072
    ibuf = bytearray()
    for i, row in enumerate(load_dataset("ethz/food101", split="train", streaming=True)):
        ibuf.extend(np.asarray(row["image"].convert("RGB" if i % 2 else "L"), dtype=np.uint8).tobytes())
        if len(ibuf) >= need_i: break
    (eval_dir / "highres_img.bin").write_bytes(bytes(ibuf[:131072]))
    chunks.append(np.frombuffer(ibuf[131072:need_i], dtype=np.uint8).copy())
    print(f"  [data] highres_img: 55 MB ({time.perf_counter()-t0:.0f}s)", flush=True)

    dbp = eval_dir.parent / "_tmp_full.sqlite"
    if dbp.exists(): dbp.unlink()
    con = sqlite3.connect(str(dbp))
    con.execute("CREATE TABLE items (id INTEGER PRIMARY KEY, ts INT, kind TEXT, payload TEXT, val REAL)")
    rng = np.random.default_rng(7)
    ks = ["click", "view", "order", "query", "sync"]
    idx = 0
    while not dbp.exists() or dbp.stat().st_size < 45 * 1024 * 1024:
        con.executemany("INSERT INTO items VALUES (?,?,?,?,?)",
                        [(idx+k, 1700000000+(idx+k)*7, ks[(idx+k)%5], f"key_{(idx+k)%997}_seg_{(idx+k)//997}", float(rng.normal())) for k in range(10000)])
        con.commit(); idx += 10000
    con.close()
    sb = dbp.read_bytes(); dbp.unlink()
    (eval_dir / "sqlite.bin").write_bytes(sb[:131072])
    chunks.append(np.frombuffer(sb[131072 : 44 * 1024 * 1024], dtype=np.uint8).copy())

    blks = np.concatenate([c[: (len(c)//4096)*4096].reshape(-1, 4096) for c in chunks], axis=0)
    blks = blks[np.random.default_rng(42).permutation(len(blks))]
    blks.tofile(corpus_path)
    print(f"Built large corpus {corpus_path}: {len(blks):,} blocks ({corpus_path.stat().st_size/1e6:.1f} MB) in {time.perf_counter()-t0:.1f}s", flush=True)


@torch.inference_mode()
def eval_multiblock(model: ModelRecThenPar, eval_dir: Path, n_blocks_4k: int = 24) -> dict:
    model.eval()
    by_sz = {}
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
                for bi in range(0, nb4 * P, P):
                    xt = torch.from_numpy(x_in[bi:bi + P]).cuda()
                    yt = torch.from_numpy(chunks[bi:bi + P].astype(np.int64)).cuda()
                    logits, _, sts = model(xt, exact_sram=True)
                    for s in sts:
                        hits.append(s["hit_pct"]); buks.append(s["buckets"])
                    tot_bits += (F.cross_entropy(logits.float().reshape(-1, 256), yt.reshape(-1)).item() / math.log(2.0)) * 4096.0 + hdr_bits
                ds_bpb[p.stem] = round(tot_bits / (nb4 * 4096.0), 4)
            by_sz[str(sub_sz)] = {
                "mean_bpb": round(float(np.mean(list(ds_bpb.values()))), 4),
                "datasets": ds_bpb,
                "hit_pct": round(float(np.mean(hits)), 1),
                "buckets": round(float(np.mean(buks)), 1),
            }
    return by_sz


def main():
    torch.set_float32_matmul_precision("high")
    if HAS_NATIVE_BF16:
        torch.backends.cuda.matmul.allow_tf32 = True
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f"GPU: {gpu_name} ({vram_gb:.1f} GB VRAM) | AMP={AMP_DTYPE}", flush=True)

    if Path("/content").exists():
        corpus_path = Path("/content/_full_recpar_corpus.bin")
        eval_dir = Path("/content/_full_recpar_eval")
        out_path = Path("/content/colab_full_recpar_showdown_results.json")
    else:
        wdir = Path("/home/matt/compression/data/_full_recpar_tmp")
        wdir.mkdir(parents=True, exist_ok=True)
        corpus_path = wdir / "_full_recpar_corpus.bin"
        eval_dir = wdir / "_full_recpar_eval"
        out_path = Path("/home/matt/compression/results/colab_full_recpar_showdown_results.json")
    build_large_real_corpus(corpus_path, eval_dir)

    raw_mm = np.memmap(corpus_path, dtype=np.uint8, mode="r")
    n_blocks = len(raw_mm) // 4096

    steps = int(os.environ.get("STEPS", "10000" if HAS_NATIVE_BF16 else "3000"))
    warmup = min(400, steps // 15)

    ARMS = [
        dict(name="1L_6.7M_RecPar_Hard1_L512",    d=744, nl=1, nh=32, dff=1632, vb=16, sched="hard1",    Ls=[512],            lr=1.0e-3),
        dict(name="1L_6.7M_RecPar_SoftHard_L512", d=744, nl=1, nh=32, dff=1632, vb=16, sched="softhard", Ls=[512],            lr=1.0e-3),
        dict(name="1L_6.7M_RecPar_Hard1_MultiL",  d=744, nl=1, nh=32, dff=1632, vb=16, sched="hard1",    Ls=[256, 512, 1024], lr=1.0e-3),
        dict(name="1L_6.7M_RecPar_vb32_64KB_L512",d=744, nl=1, nh=32, dff=1632, vb=32, sched="hard1",    Ls=[512],            lr=1.0e-3),
        dict(name="2.1M_Zybo_1L_RecPar_L512",     d=408, nl=1, nh=16, dff=912,  vb=16, sched="hard1",    Ls=[512],            lr=1.2e-3),
    ]

    results = []
    done_names = set()
    if out_path.exists():
        try:
            results = json.loads(out_path.read_text()).get("results", [])
            done_names = {r["name"] for r in results}
        except Exception:
            pass

    for arm in ARMS:
        if arm["name"] in done_names:
            continue
        t0 = time.perf_counter()
        torch.manual_seed(42)
        model = ModelRecThenPar(d=arm["d"], nl=arm["nl"], nh=arm["nh"], d_ff=arm["dff"], kb=9, vb=arm["vb"]).cuda()
        # Compile per-L graph cleanly (if Multi-L, use eager or dynamic=True; single L uses static compile!)
        if HAS_NATIVE_BF16 and len(arm["Ls"]) == 1:
            train_fn = torch.compile(model, dynamic=False)
        elif HAS_NATIVE_BF16:
            train_fn = torch.compile(model, dynamic=True)
        else:
            train_fn = model

        opt = torch.optim.AdamW(model.parameters(), lr=arm["lr"], weight_decay=0.01, fused=True)
        def _lr_fn(s, _lr=arm["lr"]):
            if s < warmup: return 0.1 + 0.9 * (s / max(1, warmup))
            p = (s - warmup) / max(1, steps - warmup)
            eta = min(0.15, 8.0e-5 / _lr)
            return eta + 0.5 * (1.0 - eta) * (1.0 + math.cos(math.pi * min(1.0, p)))
        sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_fn)
        scaler = torch.amp.GradScaler("cuda", enabled=(AMP_DTYPE == torch.float16))
        tau_t = torch.tensor(0.80, device="cuda")
        null_t = torch.tensor(8.6 if arm["sched"] == "hard1" else -2.0, device="cuda")
        rng = np.random.default_rng(20261201)
        max_kb = 4 if vram_gb < 12.0 else (8 if vram_gb < 18.0 else (16 if vram_gb < 35.0 else 32))
        print(f"\n=== [{arm['name']}] HW={model.hw_stats()} | steps={steps} ({steps*32/1024:.0f} MB) | sched={arm['sched']} Ls={arm['Ls']} ===", flush=True)

        model.train()
        ema = None
        for step in range(1, steps + 1):
            frac = (step - 1) / max(1, steps - 1)
            if arm["sched"] == "hard1":
                tau = 0.80 * ((0.25 / 0.80) ** frac)
                null_th = 8.6; hk = True; hs = True
            else:
                tau = 1.10 * ((0.20 / 1.10) ** frac)
                if frac <= 0.20: null_th = -2.0
                elif frac <= 0.40: null_th = -2.0 + 10.6 * ((frac - 0.20) / 0.20)
                else: null_th = 8.6
                hk = step > 300
                hs = frac > 0.65
            tau_t.fill_(tau); null_t.fill_(null_th)

            L = arm["Ls"][int(rng.integers(0, len(arm["Ls"])))]
            bs = max(1, (max_kb * 1024) // L)
            grad_accum = max(1, (32 * 1024) // (bs * L))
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
                    logits, bal, _ = train_fn(xt, tau=tau_t, null_thresh=null_t, hard_keys=hk, hard_select=hs, use_ckpt=True)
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
            ema = ce_v if ema is None else 0.96 * ema + 0.04 * ce_v
            if step % 1000 == 0 or step == steps:
                sps = step / max(1e-3, time.perf_counter() - t0)
                print(f"  [{arm['name']:28s}] {step:5d}/{steps} hs={int(hs)} | ema={ema:.4f} bal={bal_v:.3f} | {sps:.2f} step/s | {time.perf_counter()-t0:.0f}s", flush=True)

        ev = eval_multiblock(model, eval_dir, n_blocks_4k=24)
        elapsed = round(time.perf_counter() - t0, 1)
        print(f"==> [{arm['name']:28s}] 4KB={ev['4096']['mean_bpb']:.4f} | 1KB={ev['1024']['mean_bpb']:.4f} | 512B={ev['512']['mean_bpb']:.4f} | 256B={ev['256']['mean_bpb']:.4f} (hit4k={ev['4096']['hit_pct']}%, buks4k={ev['4096']['buckets']}/512) | {elapsed}s", flush=True)
        results.append({
            "name": arm["name"], "hw": model.hw_stats(), "steps": steps,
            "sched": arm["sched"], "Ls": arm["Ls"], "eval_by_subblock": ev, "elapsed_sec": elapsed,
        })
        out_path.write_text(json.dumps({"gpu": gpu_name, "steps": steps, "results": results}, indent=2))
        del train_fn, model, opt, scaler
        if HAS_NATIVE_BF16:
            torch._dynamo.reset()
        torch.cuda.empty_cache()

    print(f"\nALL 5 FULL-SCALE RECPAR ARMS DONE! Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
