#!/usr/bin/env python3
"""Standalone Full-Epoch Trainer for W1.58 Ternary Dense 1-Slot HashFormer (for Google Colab CLI / A100 / H100 / L4!).

Zero external local repo dependencies! Streams the 1.93 GB 8-domain public byte corpus onto Colab NVMe
(or loads a pre-uploaded corpus), trains `ScaledTernary1SlotHashFormer` with Dense 1-Slot 1R1W SRAM
(`W=100%, R=100%`) and configurable `ACT_BITS` (default `5` = INT5 [-15,+15] verified sweet spot!),
auto-saves checkpoints periodically, and runs exact O(1) 1-Slot hardware SRAM evaluation!
"""
import argparse
import json
import math
import os
import shutil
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

PRESETS = {
    "23M": dict(d_model=512, n_layers=8, n_heads=12, d_ff=1152, key_bits=9, val_bits=16),
    "60M": dict(d_model=768, n_layers=12, n_heads=16, d_ff=1792, key_bits=9, val_bits=16),
}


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
    """Exact BitNet b1.58 Ternary {-1, 0, +1} x Symmetric Per-Token `act_bits` Linear Layer (ZERO multipliers!)."""
    def __init__(self, in_features: int, out_features: int, bias: bool = False, act_bits: int = 5):
        super().__init__(in_features, out_features, bias=bias)
        self.act_bits = act_bits
        self.qmax = float((1 << (act_bits - 1)) - 1)

    def quant_weight(self):
        gamma = self.weight.abs().mean(dim=-1, keepdim=True).clamp_min(1e-5)
        w_q = torch.clamp(torch.round(self.weight / gamma), -1.0, 1.0)
        return w_q, gamma

    def quant_act(self, x: torch.Tensor) -> torch.Tensor:
        scale = x.abs().amax(dim=-1, keepdim=True).clamp_min(1e-5) / self.qmax
        x_q = torch.clamp(torch.round(x / scale), -self.qmax, self.qmax) * scale
        return x + (x_q - x).detach()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_q = self.quant_act(x)
        w_q, gamma = self.quant_weight()
        w_eff = self.weight + (w_q * gamma - self.weight).detach()
        return F.linear(x_q, w_eff, self.bias)


def parallel_mingru_scan(k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    k32, v32 = k.float(), v.float()
    log_a = -F.softplus(k32)
    log_z = -F.softplus(-k32)
    log_b = log_z + torch.log(F.softplus(v32) + 1e-4)
    A = torch.cumsum(log_a, dim=1)
    return torch.exp(A + torch.logcumsumexp(log_b - A, dim=1)).to(k.dtype)


class MultiScaleCausalConv(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        c = d_model // 3
        self.c1, self.c2, self.c3 = c, c, d_model - 2 * c
        self.conv4 = nn.Conv1d(self.c1, self.c1, kernel_size=4, padding=3, groups=self.c1)
        self.conv8 = nn.Conv1d(self.c2, self.c2, kernel_size=8, padding=7, groups=self.c2)
        self.conv16 = nn.Conv1d(self.c3, self.c3, kernel_size=16, padding=15, groups=self.c3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        L = x.shape[1]
        xt = x.transpose(1, 2)
        h1 = self.conv4(xt[:, : self.c1])[..., :L]
        h2 = self.conv8(xt[:, self.c1 : self.c1 + self.c2])[..., :L]
        h3 = self.conv16(xt[:, self.c1 + self.c2 :])[..., :L]
        return torch.cat([h1, h2, h3], dim=1).transpose(1, 2)


class Ternary1SlotHashAttn(nn.Module):
    """Dense 1-Slot Direct-Mapped 1R1W Inline Binary-Key Hash SRAM (W=100%, R=100%, zero dead-gate ratchet!)."""
    def __init__(self, d_model: int, n_heads: int, key_bits: int = 9, val_bits: int = 16, act_bits: int = 5):
        super().__init__()
        self.d_model, self.n_heads, self.key_bits, self.val_bits = d_model, n_heads, key_bits, val_bits
        self.n_tied = n_heads // 2
        self.q_proj = BitLinearA(d_model, n_heads * key_bits, bias=True, act_bits=act_bits)
        self.k_untied_proj = BitLinearA(d_model, (n_heads - self.n_tied) * key_bits, bias=True, act_bits=act_bits)
        self.v_proj = BitLinearA(d_model, n_heads * val_bits, bias=False, act_bits=act_bits)
        self.v_scale = nn.Parameter(torch.full((1, 1, n_heads, 1), 0.35))
        self.out_proj = BitLinearA(n_heads * val_bits, d_model, bias=False, act_bits=act_bits)

    def _encode(self, x: torch.Tensor, hard_keys: bool = True):
        B, L, _ = x.shape
        qr = self.q_proj(x).reshape(B, L, self.n_heads, self.key_bits)
        ku = self.k_untied_proj(x).reshape(B, L, self.n_heads - self.n_tied, self.key_bits)
        kr = torch.cat([qr[:, :, : self.n_tied, :], ku], dim=2)
        vr = self.v_proj(x).reshape(B, L, self.n_heads, self.val_bits)
        bal = torch.tanh(kr.float()).mean(dim=(0, 1)).pow(2).mean() + torch.tanh(qr.float()).mean(dim=(0, 1)).pow(2).mean()
        q = ste_pm1(qr) if hard_keys else torch.tanh(qr)
        k = ste_pm1(kr) if hard_keys else torch.tanh(kr)
        v = ste_pm1(vr)
        return q, k, v, bal

    def forward_train(self, x: torch.Tensor, tau: float = 0.25, null_thresh: float = 8.6,
                      hard_keys: bool = True, hard_select: bool = False):
        B, L, _ = x.shape
        q, k, v, bal = self._encode(x, hard_keys=hard_keys)
        q_h = q.permute(0, 2, 1, 3)
        k_shift = torch.zeros_like(k); k_shift[:, 1:] = k[:, :-1]
        k_h = k_shift.permute(0, 2, 1, 3)
        v_h = v.permute(0, 2, 1, 3)

        # q_h, k_h are in {-1,+1} (key_bits=9 -> exact integers in [-9,+9], 100% exact in bf16 Tensor Cores!)
        sim = torch.matmul(q_h.to(torch.bfloat16), k_h.to(torch.bfloat16).transpose(-2, -1)).float()
        pos = torch.arange(L, device=x.device, dtype=torch.float32)
        recency = 1.20 * (pos / max(1, L - 1))
        scores = (sim + recency[None, None, None, :]) / tau

        s_idx = torch.arange(L, device=x.device)[None, :]
        t_idx = torch.arange(L, device=x.device)[:, None]
        scores = scores.masked_fill(((s_idx == 0) | (s_idx > t_idx))[None, None, :, :], float("-inf"))
        # Support 0-D CUDA tensor tau/null_thresh so torch.compile NEVER recompiles when schedules ramp!
        nl_val = (null_thresh / tau)
        if not isinstance(nl_val, torch.Tensor):
            nl_val = torch.tensor(nl_val, device=x.device, dtype=torch.float32)
        null_logit = nl_val.to(torch.float32).reshape(1, 1, 1, 1).expand(B, self.n_heads, L, 1)
        cat_scores = torch.cat([scores, null_logit], dim=-1)
        attn_soft = torch.softmax(cat_scores, dim=-1)
        if hard_select:
            idx_max = cat_scores.argmax(dim=-1, keepdim=True)
            attn_hard = torch.zeros_like(attn_soft).scatter_(-1, idx_max, 1.0)
            attn = attn_hard + (attn_soft - attn_soft.detach())
        else:
            attn = attn_soft
        y = torch.matmul(attn[..., :L].to(v.dtype), v_h) * self.v_scale.permute(0, 2, 1, 3).to(v.dtype)
        return self.out_proj(y.transpose(1, 2).reshape(B, L, self.n_heads * self.val_bits)), bal

    @torch.inference_mode()
    def forward_exact_sram(self, x: torch.Tensor):
        B, L, _ = x.shape
        q, k, v, _ = self._encode(x, hard_keys=True)
        powers = 1 << torch.arange(self.key_bits, device=x.device, dtype=torch.int64)
        q_addr = ((q > 0).to(torch.int64) * powers).sum(-1).cpu().numpy()
        k_addr = ((k > 0).to(torch.int64) * powers).sum(-1).cpu().numpy()
        n_slots = 1 << self.key_bits
        hit_pos = np.full((B, L, self.n_heads), -1, dtype=np.int64)
        uniq_b = []
        for bi in range(B):
            for hi in range(self.n_heads):
                table = np.full(n_slots, -1, dtype=np.int64)
                qa, ka = q_addr[bi, :, hi], k_addr[bi, :, hi]
                for t in range(1, L):
                    table[ka[t - 1]] = t
                    hit_pos[bi, t, hi] = table[qa[t]]
                uniq_b.append(int((table >= 0).sum()))
        hit_t = torch.from_numpy(hit_pos).to(x.device)
        valid = hit_t >= 0
        b_idx = torch.arange(B, device=x.device)[:, None, None]
        h_idx = torch.arange(self.n_heads, device=x.device)[None, None, :]
        gathered = v[b_idx, hit_t.clamp(min=0), h_idx]
        y = torch.where(valid.unsqueeze(-1), gathered, torch.zeros_like(gathered)) * self.v_scale.to(v.dtype)
        stats = {"hit_pct": float(valid[:, 1:].float().mean().item() * 100.0), "buckets": float(np.mean(uniq_b))}
        return self.out_proj(y.reshape(B, L, self.n_heads * self.val_bits)), stats


class ScaledTernaryBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, key_bits: int = 9, val_bits: int = 16, act_bits: int = 5):
        super().__init__()
        self.n_rec = RMSNorm(d_model)
        if d_model % 3 == 0:
            self.dw_conv = MultiScaleCausalConv(d_model)
            self.is_multi = True
        else:
            self.c2 = d_model // 2
            self.conv4 = nn.Conv1d(self.c2, self.c2, kernel_size=4, padding=3, groups=self.c2)
            self.conv16 = nn.Conv1d(d_model - self.c2, d_model - self.c2, kernel_size=16, padding=15, groups=d_model - self.c2)
            self.is_multi = False
        self.rec_k = BitLinearA(d_model, d_model, bias=True, act_bits=act_bits)
        self.rec_v = BitLinearA(d_model, d_model, bias=False, act_bits=act_bits)
        horizons = torch.exp(torch.linspace(math.log(1.5), math.log(512.0), d_model))
        z_init = 1.0 / horizons
        with torch.no_grad():
            self.rec_k.bias.copy_(torch.log(z_init / (1.0 - z_init)))
        self.rec_out = BitLinearA(d_model, d_model, bias=False, act_bits=act_bits)
        self.n_attn = RMSNorm(d_model)
        self.hash_attn = Ternary1SlotHashAttn(d_model, n_heads=n_heads, key_bits=key_bits, val_bits=val_bits, act_bits=act_bits)
        self.n_ff = RMSNorm(d_model)
        self.w12 = BitLinearA(d_model, 2 * d_ff, bias=False, act_bits=act_bits)
        self.w3 = BitLinearA(d_ff, d_model, bias=False, act_bits=act_bits)

    def _conv(self, h: torch.Tensor) -> torch.Tensor:
        if self.is_multi:
            return self.dw_conv(h)
        L = h.shape[1]
        ht = h.transpose(1, 2)
        return torch.cat([self.conv4(ht[:, : self.c2])[..., :L], self.conv16(ht[:, self.c2 :])[..., :L]], dim=1).transpose(1, 2)

    def forward(self, x: torch.Tensor, tau: float = 0.25, null_thresh: float = 8.6,
                hard_keys: bool = True, hard_select: bool = False, exact_sram: bool = False):
        hc = F.silu(self._conv(self.n_rec(x)))
        h_rec = parallel_mingru_scan(self.rec_k(hc), self.rec_v(hc)).to(x.dtype)
        x = x + self.rec_out(h_rec)
        ha = self.n_attn(x)
        if exact_sram:
            ao, st = self.hash_attn.forward_exact_sram(ha)
            bal = torch.zeros((), device=x.device)
        else:
            ao, bal = self.hash_attn.forward_train(ha, tau=tau, null_thresh=null_thresh, hard_keys=hard_keys, hard_select=hard_select)
            st = None
        x = x + ao
        hf = self.n_ff(x)
        u, g = self.w12(hf).chunk(2, dim=-1)
        x = x + self.w3(F.silu(u) * g)
        return x, bal, st


class ScaledTernary1SlotHashFormer(nn.Module):
    def __init__(self, d_model=512, n_layers=8, n_heads=12, d_ff=1152, key_bits=9, val_bits=16, act_bits=5):
        super().__init__()
        self.key_bits, self.n_heads, self.val_bits, self.act_bits = key_bits, n_heads, val_bits, act_bits
        self.emb = nn.Embedding(257, d_model)
        self.blocks = nn.ModuleList([
            ScaledTernaryBlock(d_model, n_heads=n_heads, d_ff=d_ff, key_bits=key_bits, val_bits=val_bits, act_bits=act_bits)
            for _ in range(n_layers)
        ])
        self.norm = RMSNorm(d_model)
        self.head = BitLinearA(d_model, 256, bias=False, act_bits=act_bits)

    def forward(self, x_in: torch.Tensor, tau: float = 0.25, null_thresh: float = 8.6,
                hard_keys: bool = True, hard_select: bool = False, exact_sram: bool = False, use_ckpt: bool = True):
        h = self.emb(x_in)
        bals, stats = [], []
        do_ckpt = self.training and (not exact_sram) and use_ckpt
        for blk in self.blocks:
            if do_ckpt:
                def _fn(inp, _b=blk):
                    o, b, _ = _b(inp, tau=tau, null_thresh=null_thresh, hard_keys=hard_keys, hard_select=hard_select, exact_sram=False)
                    return o, b
                h, bal = ckpt.checkpoint(_fn, h, use_reentrant=False)
                st = None
            else:
                h, bal, st = blk(h, tau=tau, null_thresh=null_thresh, hard_keys=hard_keys, hard_select=hard_select, exact_sram=exact_sram)
            bals.append(bal)
            if st is not None:
                stats.append(st)
        return self.head(self.norm(h)), sum(bals) / len(self.blocks), stats

    def hw_stats(self):
        tot_w = zero_w = 0
        for m in self.modules():
            if isinstance(m, BitLinearA):
                wq, _ = m.quant_weight()
                tot_w += wq.numel(); zero_w += int((wq == 0).sum().item())
        sram_kb = len(self.blocks) * self.n_heads * (1 << self.key_bits) * self.val_bits / (8 * 1024)
        return dict(
            params_m=round(sum(p.numel() for p in self.parameters()) / 1e6, 2),
            packed_mb=round(tot_w * 1.585 / (8 * 1024 * 1024), 2),
            zero_pct=round(100 * zero_w / max(1, tot_w), 1),
            sram_kb=round(sram_kb, 1),
            act_bits=self.act_bits,
        )


def build_corpus(corpus_path: Path, eval_dir: Path, target_mb: int = 1930):
    eval_dir.mkdir(parents=True, exist_ok=True)
    if corpus_path.exists() and corpus_path.stat().st_size > 100_000_000 and len(list(eval_dir.glob("*.bin"))) >= 5:
        print(f"Using cached corpus: {corpus_path} ({corpus_path.stat().st_size / 1e9:.3f} GB)", flush=True)
        return
    try:
        from datasets import load_dataset
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "datasets<4.0"])
        from datasets import load_dataset

    t0 = time.perf_counter()
    scale = target_mb / 1930.0
    quotas = {
        "fineweb": int(450 * scale), "wiki": int(250 * scale), "code": int(400 * scale),
        "json": int(150 * scale), "elf": int(300 * scale), "sqlite": int(80 * scale),
        "image": int(150 * scale), "bf16": int(150 * scale),
    }
    raw_chunks = []

    def _stream(name, ds_id, cfg, field, mb, eval_name):
        need = mb * 1024 * 1024 + 65536
        buf = bytearray()
        print(f"  Streaming {name} ({mb} MB)...", flush=True)
        try:
            kw = dict(split="train", streaming=True, trust_remote_code=True)
            ds = load_dataset(ds_id, cfg, **kw) if cfg else load_dataset(ds_id, **kw)
            for row in ds:
                v = row.get(field, "")
                if isinstance(v, str) and v:
                    buf.extend(v.encode("utf-8", errors="ignore")); buf.append(10)
                if len(buf) >= need:
                    break
        except Exception as e:
            print(f"    [WARN] {name} stream hit {e}; falling back to local/synthetic clean text", flush=True)
            # Clean fallback for code: collect real Python/C/C++ source files from /usr/lib & /usr/local/lib!
            for root in ("/usr/local/lib", "/usr/lib/python3.10", "/usr/lib/python3.11", "/usr/lib/python3.12", "/usr/include"):
                if not os.path.isdir(root): continue
                for p in Path(root).rglob("*"):
                    if len(buf) >= need: break
                    if p.is_file() and p.suffix in (".py", ".h", ".c", ".hpp", ".cpp", ".json", ".md"):
                        try:
                            buf.extend(p.read_bytes()); buf.append(10)
                        except Exception:
                            pass
            while len(buf) < need and len(buf) > 0:
                buf.extend(buf[: min(len(buf), need - len(buf))])
        (eval_dir / f"{eval_name}.bin").write_bytes(bytes(buf[:65536]))
        raw_chunks.append(np.frombuffer(buf[65536 : min(len(buf), need)], dtype=np.uint8).copy())
        print(f"    -> {name}: {(min(len(buf), need)-65536)/1e6:.1f} MB ({time.perf_counter()-t0:.0f}s)", flush=True)

    _stream("FineWeb-Edu", "HuggingFaceFW/fineweb-edu", "sample-10BT", "text", quotas["fineweb"], "prose_fineweb")
    _stream("Wikipedia", "wikimedia/wikipedia", "20231101.en", "text", quotas["wiki"], "prose_wiki")
    _stream("Code", "code-search-net/code_search_net", "python", "whole_func_string", quotas["code"], "source_code")

    print(f"  Building JSONL ({quotas['json']} MB)...", flush=True)
    need_j = quotas["json"] * 1024 * 1024 + 65536
    jbuf = bytearray()
    for i, row in enumerate(load_dataset("HuggingFaceFW/fineweb-edu", "sample-10BT", split="train", streaming=True)):
        rec = json.dumps({"id": i, "url": row.get("url", ""), "score": round(float(row.get("score", 0.0)), 3),
                          "text": row.get("text", "")[:1200]}, ensure_ascii=False)
        jbuf.extend((rec + "\n").encode("utf-8", errors="ignore"))
        if len(jbuf) >= need_j:
            break
    (eval_dir / "jsonl_records.bin").write_bytes(bytes(jbuf[:65536]))
    raw_chunks.append(np.frombuffer(jbuf[65536:need_j], dtype=np.uint8).copy())

    print(f"  Collecting ELF binaries ({quotas['elf']} MB)...", flush=True)
    need_e = quotas["elf"] * 1024 * 1024 + 65536
    ebuf = bytearray()
    for root in ("/usr/bin", "/usr/lib/x86_64-linux-gnu", "/usr/lib"):
        if not os.path.isdir(root):
            continue
        for p in Path(root).glob("*"):
            if len(ebuf) >= need_e:
                break
            try:
                if p.is_file() and not p.is_symlink() and p.stat().st_size > 8192 and p.read_bytes()[:4] == b"\x7fELF":
                    ebuf.extend(p.read_bytes())
            except Exception:
                pass
    (eval_dir / "elf_binary.bin").write_bytes(bytes(ebuf[:65536]))
    raw_chunks.append(np.frombuffer(ebuf[65536 : min(len(ebuf), need_e)], dtype=np.uint8).copy())

    print(f"  Generating SQLite DB ({quotas['sqlite']} MB)...", flush=True)
    db_path = Path("/content/_tmp_gen.sqlite")
    if db_path.exists():
        db_path.unlink()
    con = sqlite3.connect(str(db_path))
    con.execute("CREATE TABLE events (id INTEGER PRIMARY KEY, ts INTEGER, user_id INT, kind TEXT, payload TEXT, val REAL)")
    rng_s = np.random.default_rng(101)
    kinds = ["click", "view", "commit", "query", "sync", "checkpoint"]
    target_b = quotas["sqlite"] * 1024 * 1024 + 65536
    idx = 0
    while not db_path.exists() or db_path.stat().st_size < target_b:
        batch = [(idx + k, 1700000000 + (idx + k) * 3, int(rng_s.integers(1, 50000)),
                  kinds[(idx + k) % 6], f"key_{(idx+k)%997}:seg_{(idx+k)//997}:ok", float(rng_s.normal()))
                 for k in range(10000)]
        con.executemany("INSERT INTO events VALUES (?,?,?,?,?,?)", batch)
        con.commit()
        idx += 10000
    con.close()
    sbytes = db_path.read_bytes()
    (eval_dir / "sqlite_db.bin").write_bytes(sbytes[:65536])
    raw_chunks.append(np.frombuffer(sbytes[65536 : min(len(sbytes), target_b)], dtype=np.uint8).copy())
    db_path.unlink()

    print(f"  Streaming Images ({quotas['image']} MB)...", flush=True)
    need_i = quotas["image"] * 1024 * 1024 + 65536
    ibuf = bytearray()
    try:
        for row in load_dataset("zh-plus/tiny-imagenet", split="train", streaming=True):
            ibuf.extend(np.asarray(row["image"].convert("RGB"), dtype=np.uint8).tobytes())
            if len(ibuf) >= need_i:
                break
    except Exception:
        rng_i = np.random.default_rng(7)
        while len(ibuf) < need_i:
            y = np.linspace(0, 1, 64)[:, None]; x = np.linspace(0, 1, 64)[None, :]
            img = np.clip(128 + 80 * np.sin(rng_i.uniform(2, 12) * x + rng_i.uniform(2, 12) * y) + rng_i.normal(0, 6, (64, 64)), 0, 255).astype(np.uint8)
            ibuf.extend(img.tobytes())
    (eval_dir / "raw_image.bin").write_bytes(bytes(ibuf[:65536]))
    raw_chunks.append(np.frombuffer(ibuf[65536:need_i], dtype=np.uint8).copy())

    print(f"  Generating BF16 weights ({quotas['bf16']} MB)...", flush=True)
    need_w = quotas["bf16"] * 1024 * 1024 + 65536
    g = torch.Generator().manual_seed(99)
    w_t = (torch.randn(need_w // 2, generator=g) * 0.025).to(torch.bfloat16).view(torch.uint8).numpy()
    (eval_dir / "raw_bf16.bin").write_bytes(w_t[:65536].tobytes())
    raw_chunks.append(w_t[65536:need_w].copy())

    all_blocks = [arr[: (len(arr) // 4096) * 4096].reshape(-1, 4096) for arr in raw_chunks if len(arr) >= 4096]
    cat = np.concatenate(all_blocks, axis=0)
    cat = cat[np.random.default_rng(42).permutation(len(cat))]
    cat.tofile(corpus_path)
    print(f"Built {corpus_path}: {len(cat):,} x 4KB blocks = {corpus_path.stat().st_size / 1e9:.3f} GB in {time.perf_counter()-t0:.1f}s!", flush=True)


@torch.inference_mode()
def evaluate_exact_1slot(model: ScaledTernary1SlotHashFormer, eval_dir: Path, n_blocks: int = 16):
    model.eval()
    ds_bpb = {}
    layer_stats = [{"hit_pct": [], "buckets": []} for _ in range(len(model.blocks))]
    for p in sorted(eval_dir.glob("*.bin")):
        arr = np.frombuffer(p.read_bytes(), dtype=np.uint8)
        nb = min(len(arr) // 4096, n_blocks)
        if nb == 0:
            continue
        raw_b = arr[: nb * 4096].reshape(nb, 4096)
        x_in = np.empty((nb, 4096), dtype=np.int64); x_in[:, 0] = 256; x_in[:, 1:] = raw_b[:, :-1]
        tot_bits = 0.0
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for bi in range(nb):
                xt = torch.from_numpy(x_in[bi : bi + 1]).cuda()
                yt = torch.from_numpy(raw_b[bi : bi + 1].astype(np.int64)).cuda()
                logits, _, lstats = model(xt, exact_sram=True)
                for li, st in enumerate(lstats):
                    layer_stats[li]["hit_pct"].append(st["hit_pct"])
                    layer_stats[li]["buckets"].append(st["buckets"])
                tot_bits += (F.cross_entropy(logits.reshape(-1, 256), yt.reshape(-1)).item() / math.log(2.0)) * 4096.0 + 32.0
        ds_bpb[p.stem] = round(tot_bits / (nb * 4096.0), 4)
    return dict(
        mean_bpb=round(float(np.mean(list(ds_bpb.values()))), 4),
        datasets=ds_bpb,
        layers=[{"L": li, "hit_pct": round(float(np.mean(layer_stats[li]["hit_pct"])), 1),
                 "buckets": round(float(np.mean(layer_stats[li]["buckets"])), 1)} for li in range(len(model.blocks))],
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="23M", choices=["23M", "60M"])
    ap.add_argument("--act_bits", type=int, default=5)
    ap.add_argument("--target_mb", type=int, default=1930)
    ap.add_argument("--kb_per_step", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1.2e-3)
    ap.add_argument("--reset_opt", action="store_true", help="Reset AdamW/LR schedule on resume for clean stabilization")
    ap.add_argument("--max_steps", type=int, default=0, help="Optional cap on total steps (0 = full 1.0 epoch)")
    ap.add_argument("--compile", action="store_true", help="Enable torch.compile for 3-4x speedup!")
    ap.add_argument("--out_dir", default="/content/hashformer_out")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    corpus_path = Path("/content/_corpus_2gb_standard.bin")
    eval_dir = Path("/content/eval_slices")
    tag = args.tag or f"HashFormer_W158_{args.preset}_A{args.act_bits}_Dense1Slot_FullEp1"

    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    print(f"=== [{tag}] GPU={gpu_name} ({vram_gb:.1f} GiB) | PyTorch {torch.__version__} ===", flush=True)
    build_corpus(corpus_path, eval_dir, target_mb=args.target_mb)

    raw_mm = np.memmap(corpus_path, dtype=np.uint8, mode="r")
    n_blocks = len(raw_mm) // 4096
    full_ep_steps = max(2000, (n_blocks * 4096) // (args.kb_per_step * 1024))
    total_steps = args.max_steps if args.max_steps > 0 else full_ep_steps
    cfg = PRESETS[args.preset]

    torch.manual_seed(42)
    model = ScaledTernary1SlotHashFormer(**cfg, act_bits=args.act_bits).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, fused=True)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=1.0e-4)

    ckpt_path = out_dir / f"{tag}_latest.pt"
    start_step = 1
    if ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location="cuda", weights_only=False)
        model.load_state_dict(ck["model"])
        start_step = ck["step"] + 1
        if args.reset_opt:
            rem = max(1, total_steps - start_step + 1)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=rem, eta_min=8.0e-5)
            print(f"RESUMED weights from {ckpt_path} at step {start_step}/{total_steps} (fresh AdamW lr={args.lr})!", flush=True)
        else:
            opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
            print(f"RESUMED full state from {ckpt_path} at step {start_step}/{total_steps}!", flush=True)

    train_model = torch.compile(model) if args.compile else model
    print(f"HW={model.hw_stats()} | {n_blocks*4096/1e9:.3f} GB | {args.kb_per_step} KB/step -> {total_steps:,} steps (compile={args.compile})", flush=True)
    mb_1024 = 16 if vram_gb >= 70 else (8 if vram_gb >= 20 else 4)
    mb_4096 = 4 if vram_gb >= 70 else (2 if vram_gb >= 35 else 1)
    null_final = cfg["key_bits"] - 0.4
    l1024_steps = int(total_steps * 0.90)
    rng = np.random.default_rng(77 + start_step)

    tau_t = torch.tensor(1.10, device="cuda", dtype=torch.float32)
    null_t = torch.tensor(-2.0, device="cuda", dtype=torch.float32)
    model.train()
    ema = None
    t0 = time.perf_counter()
    for step in range(start_step, total_steps + 1):
        frac = (step - 1) / max(1, total_steps - 1)
        tau = 1.10 * ((0.12 / 1.10) ** frac)
        if frac <= 0.20: null_th = -2.0
        elif frac <= 0.35: null_th = -2.0 + (null_final + 2.0) * ((frac - 0.20) / 0.15)
        else: null_th = null_final
        tau_t.fill_(tau); null_t.fill_(null_th)
        hard_keys = step > 400
        hard_select = frac > 0.35

        L, bs = (1024, mb_1024) if step <= l1024_steps else (4096, mb_4096)
        grad_accum = max(1, (args.kb_per_step * 1024) // (bs * L))
        opt.zero_grad(set_to_none=True)
        ce_v = bal_v = 0.0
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
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits, bal, _ = train_model(xt, tau=tau_t, null_thresh=null_t, hard_keys=hard_keys, hard_select=hard_select, use_ckpt=(L > 1024 or vram_gb < 20))
                ce_bpb = F.cross_entropy(logits.reshape(-1, 256), yt.reshape(-1)) / math.log(2.0)
                loss = (ce_bpb + 0.04 * bal) / grad_accum
            loss.backward()
            ce_v += ce_bpb.item() / grad_accum
            bal_v += bal.item() / grad_accum

        if math.isfinite(ce_v) and ce_v < 7.5:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            opt.step()
        sched.step()
        ema = ce_v if ema is None else 0.96 * ema + 0.04 * ce_v

        if step % 200 == 0 or step == total_steps:
            el = time.perf_counter() - t0
            sps = (step - start_step + 1) / max(1e-3, el)
            eta_m = (total_steps - step) / max(1e-3, sps) / 60.0
            print(f"  [Ep1] {step:6d}/{total_steps} | L={L:4d} hs={int(hard_select)} | ema={ema:.4f} bal={bal_v:.3f} | {sps:.2f} step/s | ETA {eta_m:.1f}m", flush=True)
        if step % 1500 == 0 or step == total_steps:
            torch.save({"step": step, "model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "cfg": cfg, "act_bits": args.act_bits}, ckpt_path)

    weights_path = out_dir / f"{tag}_weights.pt"
    torch.save(model.state_dict(), weights_path)
    ev = evaluate_exact_1slot(model, eval_dir, n_blocks=16)
    res = {"tag": tag, "hw": model.hw_stats(), "eval": ev, "elapsed_min": round((time.perf_counter() - t0) / 60.0, 1)}
    (out_dir / f"{tag}_eval.json").write_text(json.dumps(res, indent=2))
    print(f"\n==> FULL EPOCH 1 DONE! mean_bpb={ev['mean_bpb']:.4f} | datasets={ev['datasets']}", flush=True)
    print(f"Saved weights -> {weights_path}", flush=True)


if __name__ == "__main__":
    main()
