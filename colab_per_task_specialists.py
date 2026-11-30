#!/usr/bin/env python3
"""Per-Task Specialist HashFormerV2 (W1.58 Ternary x A5 INT5 Dense 1-Slot 1R1W) Suite on Google Colab!

Trains dedicated single-domain specialist models on strictly disjoint real corpora and evaluates
with BIT-EXACT O(1) 1-Slot 1R1W 4 KB Lossless Binary Arithmetic Coding (via `arith_coder.c` + 4-byte header)
against the exact official held-out benchmarks (`bench_v2` + `orig10`) & `zstd -19 -D` per-domain specialist dicts!
"""
import argparse
import ctypes
import json
import math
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

HAS_NATIVE_BF16 = torch.cuda.is_available() and (torch.cuda.get_device_capability()[0] >= 8)
AMP_DTYPE = torch.bfloat16 if HAS_NATIVE_BF16 else torch.float16
TOTAL_FREQ = 1 << 28

PRESETS = {
    "6.7M": dict(d_model=384, n_layers=4, n_heads=8,  d_ff=896,  key_bits=9, val_bits=16),
    "23M":  dict(d_model=512, n_layers=8, n_heads=12, d_ff=1152, key_bits=9, val_bits=16),
}

# Published exact zstd -19 -D (112 KB per-domain specialist dict) baselines from zstd19_dict_v2_baselines.json
ZSTD_SPEC_BASELINES = {
    "sdrbench_fp":  5.4021,
    "audio_pcm16":  6.3275,
    "highres_img":  5.6378,
    "elf_x86_64":   4.1182,
    "real_bf16_w":  6.3871,
    "loghub":       0.3752,
    "prose":        3.1553,  # silesia/dickens
    "code":         2.7388,  # orig10/source_code
}


def load_lib_ac(work_dir: Path):
    so_path = work_dir / "libarith_coder.so"
    c_path = work_dir / "arith_coder.c"
    if not so_path.exists():
        assert c_path.exists(), f"Missing {c_path}"
        subprocess.check_call(["gcc", "-O3", "-shared", "-fPIC", str(c_path), "-o", str(so_path)])
    lib = ctypes.CDLL(str(so_path))
    lib.ac_encode_intervals.argtypes = [
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.POINTER(ctypes.c_uint8)),
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.ac_encode_intervals.restype = ctypes.c_int
    lib.ac_free.argtypes = [ctypes.c_void_p]
    lib.ac_free.restype = None
    return lib


def byte_probs_to_bit_probs(probs256: np.ndarray, raw_bytes: np.ndarray) -> np.ndarray:
    L = len(raw_bytes)
    out = np.empty((L, 8), dtype=np.float32)
    lo = np.zeros(L, dtype=np.int32)
    idx_row = np.arange(L)
    csum = np.zeros((L, 257), dtype=np.float64)
    csum[:, 1:] = np.cumsum(probs256.astype(np.float64), axis=1)
    for k in range(8):
        step = 1 << (7 - k)
        mid = lo + step
        hi = lo + (step << 1)
        mass_tot = csum[idx_row, hi] - csum[idx_row, lo]
        mass_hi = csum[idx_row, hi] - csum[idx_row, mid]
        p1 = np.where(mass_tot > 1e-12, mass_hi / np.maximum(mass_tot, 1e-12), 0.5)
        out[:, k] = np.clip(p1, 1e-5, 1.0 - 1e-5).astype(np.float32)
        bit = ((raw_bytes >> (7 - k)) & 1).astype(np.int32)
        lo = lo + bit * step
    return out.reshape(-1)


def binary_ac_encode_block(lib_ac, raw_bytes: np.ndarray, probs_bit1: np.ndarray) -> int:
    bits = np.unpackbits(raw_bytes, bitorder="big")
    p1 = np.clip(probs_bit1.astype(np.float64), 1e-6, 1.0 - 1e-6)
    p0_int = np.clip(np.rint((1.0 - p1) * TOTAL_FREQ).astype(np.uint32), 1, TOTAL_FREQ - 1)
    lo = np.where(bits == 0, np.uint32(0), p0_int).astype(np.uint32)
    hi = np.where(bits == 0, p0_int, np.uint32(TOTAL_FREQ)).astype(np.uint32)
    out_ptr = ctypes.POINTER(ctypes.c_uint8)()
    out_len = ctypes.c_size_t(0)
    rc = lib_ac.ac_encode_intervals(
        lo.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        hi.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        len(bits),
        ctypes.byref(out_ptr),
        ctypes.byref(out_len),
    )
    assert rc == 0
    n_bytes = int(out_len.value)
    lib_ac.ac_free(out_ptr)
    return n_bytes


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
        self.act_bits = act_bits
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
    def __init__(self, d_model: int, n_heads: int, key_bits: int = 9, val_bits: int = 16, act_bits: int = 5):
        super().__init__()
        self.n_heads, self.key_bits, self.val_bits = n_heads, key_bits, val_bits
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
        kr = torch.cat([qr[:, :, :self.n_tied, :], ku], dim=2)
        vr = self.v_proj(x).reshape(B, L, self.n_heads, self.val_bits)
        bal = torch.tanh(kr.float()).mean(dim=(0, 1)).pow(2).mean() + torch.tanh(qr.float()).mean(dim=(0, 1)).pow(2).mean()
        return (ste_pm1(qr) if hard_keys else torch.tanh(qr)), (ste_pm1(kr) if hard_keys else torch.tanh(kr)), ste_pm1(vr), bal

    def forward_train(self, x: torch.Tensor, tau, null_thresh, hard_keys: bool = True, hard_select: bool = False):
        B, L, _ = x.shape
        q, k, v, bal = self._encode(x, hard_keys)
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
        cat = torch.cat([scores, nl.to(torch.float32).reshape(1, 1, 1, 1).expand(B, self.n_heads, L, 1)], dim=-1)
        a_soft = torch.softmax(cat, dim=-1)
        if hard_select:
            a_hard = torch.zeros_like(a_soft).scatter_(-1, cat.argmax(-1, keepdim=True), 1.0)
            a = a_hard + (a_soft - a_soft.detach())
        else:
            a = a_soft
        y = torch.matmul(a[..., :L].to(v.dtype), vh) * self.v_scale.permute(0, 2, 1, 3).to(v.dtype)
        return self.out_proj(y.transpose(1, 2).reshape(B, L, self.n_heads * self.val_bits)), bal

    @torch.inference_mode()
    def forward_exact_sram(self, x: torch.Tensor):
        B, L, _ = x.shape
        q, k, v, _ = self._encode(x, True)
        pw = 1 << torch.arange(self.key_bits, device=x.device, dtype=torch.int64)
        qa = ((q > 0).to(torch.int64) * pw).sum(-1).cpu().numpy()
        ka = ((k > 0).to(torch.int64) * pw).sum(-1).cpu().numpy()
        ns = 1 << self.key_bits
        hp = np.full((B, L, self.n_heads), -1, dtype=np.int64)
        uniq_b = []
        for bi in range(B):
            for hi in range(self.n_heads):
                tab = np.full(ns, -1, dtype=np.int64)
                for t in range(1, L):
                    tab[ka[bi, t - 1, hi]] = t
                    hp[bi, t, hi] = tab[qa[bi, t, hi]]
                uniq_b.append(int((tab >= 0).sum()))
        ht = torch.from_numpy(hp).to(x.device)
        valid = ht >= 0
        b_i = torch.arange(B, device=x.device)[:, None, None]
        h_i = torch.arange(self.n_heads, device=x.device)[None, None, :]
        g = v[b_i, ht.clamp(min=0), h_i]
        y = torch.where(valid.unsqueeze(-1), g, torch.zeros_like(g)) * self.v_scale.to(v.dtype)
        stats = {"hit_pct": float(valid[:, 1:].float().mean().item() * 100.0), "buckets": float(np.mean(uniq_b))}
        return self.out_proj(y.reshape(B, L, self.n_heads * self.val_bits)), stats


class HashFormerV2Block(nn.Module):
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
        hor = torch.exp(torch.linspace(math.log(1.5), math.log(512.0), d_model))
        z = 1.0 / hor
        with torch.no_grad():
            self.rec_k.bias.copy_(torch.log(z / (1.0 - z)))
        self.rec_out = BitLinearA(d_model, d_model, bias=False, act_bits=act_bits)
        self.n_attn = RMSNorm(d_model)
        self.hash_attn = Dense1SlotHashAttn(d_model, n_heads=n_heads, key_bits=key_bits, val_bits=val_bits, act_bits=act_bits)
        self.n_ff = RMSNorm(d_model)
        self.w12 = BitLinearA(d_model, 2 * d_ff, bias=False, act_bits=act_bits)
        self.w3 = BitLinearA(d_ff, d_model, bias=False, act_bits=act_bits)

    def _conv(self, h: torch.Tensor) -> torch.Tensor:
        if self.is_multi:
            return self.dw_conv(h)
        L = h.shape[1]
        ht = h.transpose(1, 2)
        return torch.cat([self.conv4(ht[:, :self.c2])[..., :L], self.conv16(ht[:, self.c2:])[..., :L]], dim=1).transpose(1, 2)

    def forward(self, x, tau, null_thresh, hard_keys=True, hard_select=False, exact_sram=False):
        hc = F.silu(self._conv(self.n_rec(x)))
        x = x + self.rec_out(parallel_mingru_scan(self.rec_k(hc), self.rec_v(hc)).to(x.dtype))
        ha = self.n_attn(x)
        if exact_sram:
            ao, st = self.hash_attn.forward_exact_sram(ha)
            bal = torch.zeros((), device=x.device)
        else:
            ao, bal = self.hash_attn.forward_train(ha, tau, null_thresh, hard_keys, hard_select)
            st = None
        x = x + ao
        u, g = self.w12(self.n_ff(x)).chunk(2, dim=-1)
        return x + self.w3(F.silu(u) * g), bal, st


class HashFormerV2(nn.Module):
    def __init__(self, d_model=384, n_layers=4, n_heads=8, d_ff=896, key_bits=9, val_bits=16, act_bits=5):
        super().__init__()
        self.key_bits, self.n_heads, self.val_bits, self.act_bits = key_bits, n_heads, val_bits, act_bits
        self.emb = nn.Embedding(257, d_model)
        self.blocks = nn.ModuleList([
            HashFormerV2Block(d_model, n_heads, d_ff, key_bits, val_bits, act_bits)
            for _ in range(n_layers)
        ])
        self.norm = RMSNorm(d_model)
        self.head = BitLinearA(d_model, 256, bias=False, act_bits=act_bits)

    def forward(self, x_in, tau=0.25, null_thresh=8.6, hard_keys=True, hard_select=False, exact_sram=False, use_ckpt=True):
        h = self.emb(x_in)
        bals, stats = [], []
        do_ckpt = self.training and (not exact_sram) and use_ckpt
        for blk in self.blocks:
            if do_ckpt:
                def _fn(inp, _b=blk):
                    o, b, _ = _b(inp, tau, null_thresh, hard_keys, hard_select, False)
                    return o, b
                h, bal = ckpt.checkpoint(_fn, h, use_reentrant=False)
                st = None
            else:
                h, bal, st = blk(h, tau, null_thresh, hard_keys, hard_select, exact_sram)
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
            zero_pct=round(100.0 * zero_w / max(1, tot_w), 1),
            sram_kb=round(sram_kb, 1),
            act_bits=self.act_bits,
        )


@torch.inference_mode()
def eval_exact_ac(model: HashFormerV2, lib_ac, eval_files: dict[str, Path], n_blocks: int = 16) -> dict:
    model.eval()
    ds_res = {}
    hits = [[] for _ in range(len(model.blocks))]
    buks = [[] for _ in range(len(model.blocks))]
    with torch.amp.autocast("cuda", dtype=AMP_DTYPE):
        for name, path in eval_files.items():
            if not path.exists():
                continue
            arr = np.frombuffer(path.read_bytes()[: n_blocks * 4096], dtype=np.uint8)
            nb = min(len(arr) // 4096, n_blocks)
            if nb == 0:
                continue
            raw_b = arr[: nb * 4096].reshape(nb, 4096)
            x_in = np.empty((nb, 4096), dtype=np.int64); x_in[:, 0] = 256; x_in[:, 1:] = raw_b[:, :-1]
            tot_ac = tot_hdr = 0
            for bi in range(nb):
                xt = torch.from_numpy(x_in[bi:bi + 1]).cuda()
                logits, _, lstats = model(xt, exact_sram=True)
                for li, st in enumerate(lstats):
                    hits[li].append(st["hit_pct"]); buks[li].append(st["buckets"])
                probs = torch.softmax(logits[0].float(), dim=-1).cpu().numpy()
                ac_b = binary_ac_encode_block(lib_ac, raw_b[bi], byte_probs_to_bit_probs(probs, raw_b[bi]))
                tot_ac += ac_b; tot_hdr += 4
            ds_res[name] = round((tot_ac + tot_hdr) * 8.0 / (nb * 4096), 4)
    return {
        "datasets": ds_res,
        "avg_hit_pct": round(float(np.mean([np.mean(h) for h in hits if h])), 1) if any(hits) else 0.0,
        "avg_buckets": round(float(np.mean([np.mean(b) for b in buks if b])), 1) if any(buks) else 0.0,
    }


def decompress_if_zst(path: Path) -> Path:
    if path.suffix != ".zst":
        return path
    raw_path = path.with_suffix("")
    if not raw_path.exists():
        dctx = zstd.ZstdDecompressor()
        with open(path, "rb") as fin, open(raw_path, "wb") as fout:
            dctx.copy_stream(fin, fout)
    return raw_path


def train_one_task(task: str, train_path: Path, eval_files: dict[str, Path], preset: str, steps: int, lr: float, lib_ac, out_dir: Path) -> dict:
    t0 = time.perf_counter()
    raw_path = decompress_if_zst(train_path)
    raw_mm = np.memmap(raw_path, dtype=np.uint8, mode="r")
    n_blocks = len(raw_mm) // 4096
    cfg = PRESETS[preset]

    torch.manual_seed(42)
    model = HashFormerV2(**cfg, act_bits=5).cuda()
    train_model = torch.compile(model, dynamic=False) if HAS_NATIVE_BF16 else model
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01, fused=True)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=8.0e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=(AMP_DTYPE == torch.float16))

    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    if preset == "23M":
        mb_1024 = 4 if vram_gb < 20 else (8 if vram_gb < 38 else 16)
        mb_4096 = 1 if vram_gb < 20 else (2 if vram_gb < 38 else 4)
    else:
        mb_1024 = 8 if vram_gb < 18 else 16
        mb_4096 = 2 if vram_gb < 18 else 4

    # 2-Stage Soft -> Exact 1-Slot STE + fast 50-step L=4096 tail (avoids slow 350-step eager L=4096)!
    stage1_end = int(steps * 0.65)
    l1024_end = max(stage1_end + 100, steps - 50)
    null_final = cfg["key_bits"] - 0.4
    tau_t = torch.tensor(1.10, device="cuda")
    null_t = torch.tensor(-2.0, device="cuda")
    rng = np.random.default_rng(20261129 + abs(hash(task)) % 10000)

    print(f"\n=== [SPECIALIST:{task}] preset={preset} HW={model.hw_stats()} | corpus={len(raw_mm)/1e6:.1f} MB ({n_blocks:,} blks) | {steps} steps (Stage1 soft 1..{stage1_end} -> Stage2 exact {stage1_end+1}..{steps}) ===", flush=True)
    model.train()
    ema = None
    for step in range(1, steps + 1):
        if step <= stage1_end:
            frac1 = (step - 1) / max(1, stage1_end - 1)
            tau = 1.10 * ((0.18 / 1.10) ** frac1)
            if frac1 <= 0.25: null_th = -2.0
            elif frac1 <= 0.45: null_th = -2.0 + (null_final + 2.0) * ((frac1 - 0.25) / 0.20)
            else: null_th = null_final
            hard_keys = step > 200
            hard_select = False
        else:
            frac2 = (step - stage1_end - 1) / max(1, steps - stage1_end - 1)
            tau = 0.20 * ((0.10 / 0.20) ** frac2)
            null_th = null_final
            hard_keys = True
            hard_select = True
        tau_t.fill_(tau); null_t.fill_(null_th)

        L, bs = (1024, mb_1024) if step <= l1024_end else (4096, mb_4096)
        grad_accum = max(1, (32 * 1024) // (bs * L))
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
            with torch.amp.autocast("cuda", dtype=AMP_DTYPE):
                fn = train_model if (L == 1024) else model
                logits, bal, _ = fn(xt, tau=tau_t, null_thresh=null_t, hard_keys=hard_keys, hard_select=hard_select, use_ckpt=True)
                ce_bpb = F.cross_entropy(logits.float().reshape(-1, 256), yt.reshape(-1)) / math.log(2.0)
                loss = (ce_bpb + 0.04 * bal) / grad_accum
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

        if (L == 4096 and step % 25 == 0) or step % 250 == 0 or step == stage1_end or step == l1024_end or step == steps:
            el = time.perf_counter() - t0
            sps = step / max(1e-3, el)
            eta_m = (steps - step) / max(1e-3, sps) / 60.0
            print(f"  [{task:12s}] {step:5d}/{steps} | L={L:4d} hs={int(hard_select)} | ema={ema:.4f} bal={bal_v:.3f} | {sps:.2f} step/s | ETA {eta_m:.1f}m", flush=True)

    ev = eval_exact_ac(model, lib_ac, eval_files, n_blocks=16)
    ckpt_path = out_dir / f"specialist_{preset}_{task}.pt"
    torch.save(model.state_dict(), ckpt_path)
    primary_bpb = ev["datasets"].get(task, next(iter(ev["datasets"].values())))
    zstd_b = ZSTD_SPEC_BASELINES.get(task)
    delta_str = f" ({primary_bpb - zstd_b:+.4f} vs zstd19_spec {zstd_b:.4f}!)" if zstd_b else ""
    print(f"==> [SPECIALIST:{task}] EXACT 1-Slot 4KB AC = {primary_bpb:.4f} bpb{delta_str} | all={ev['datasets']} | hit={ev['avg_hit_pct']}% buckets={ev['avg_buckets']}/512 | {time.perf_counter()-t0:.0f}s", flush=True)

    row = {
        "task": task, "preset": preset, "steps": steps, "hw_stats": model.hw_stats(),
        "primary_bpb": primary_bpb, "zstd19_spec_112KB": zstd_b,
        "delta_vs_zstd_spec": round(primary_bpb - zstd_b, 4) if zstd_b else None,
        **ev, "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    del train_model, model, opt, scaler
    if HAS_NATIVE_BF16:
        torch._dynamo.reset()
    torch.cuda.empty_cache()
    return row


def main():
    import os, tarfile
    ap = argparse.ArgumentParser()
    ap.add_argument("--work_dir", default=os.environ.get("WORK_DIR", "/content/spec_run"))
    ap.add_argument("--preset", default=os.environ.get("PRESET", "auto"), choices=["auto", "6.7M", "23M"])
    ap.add_argument("--steps", type=int, default=int(os.environ.get("STEPS", "3500")))
    ap.add_argument("--lr", type=float, default=float(os.environ.get("LR", "1.6e-3")))
    ap.add_argument("--tasks", default=os.environ.get("TASKS", "loghub,elf_x86_64,sdrbench_fp,audio_pcm16,real_bf16_w,highres_img,code,prose"))
    args, _ = ap.parse_known_args()

    torch.set_float32_matmul_precision("high")
    if HAS_NATIVE_BF16:
        torch.backends.cuda.matmul.allow_tf32 = True

    work_dir = Path(args.work_dir)
    (work_dir / "eval").mkdir(parents=True, exist_ok=True)
    (work_dir / "train").mkdir(parents=True, exist_ok=True)
    tar_p = Path("/content/eval_and_ac.tar.gz")
    if tar_p.exists() and not (work_dir / "arith_coder.c").exists():
        with tarfile.open(tar_p, "r:gz") as tf:
            tf.extractall(work_dir)
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    preset = ("23M" if vram_gb >= 35.0 else "6.7M") if args.preset == "auto" else args.preset
    lr = 1.2e-3 if preset == "23M" else args.lr
    print(f"GPU: {gpu_name} ({vram_gb:.1f} GB VRAM) | AMP={AMP_DTYPE} | preset={preset} | steps={args.steps} | lr={lr}", flush=True)

    lib_ac = load_lib_ac(work_dir)
    eval_dir = work_dir / "eval"
    train_dir = work_dir / "train"
    out_path = Path("/content/colab_per_task_specialists_results.json")

    eval_map = {
        "sdrbench_fp":  {"sdrbench_fp": eval_dir / "heldout_sdrbench_fp.bin"},
        "audio_pcm16":  {"audio_pcm16": eval_dir / "heldout_audio_pcm16.bin"},
        "highres_img":  {"highres_img": eval_dir / "heldout_highres_img.bin", "raw_image_512": eval_dir / "raw_image_512x512.bin"},
        "elf_x86_64":   {"elf_x86_64": eval_dir / "heldout_elf_x86_64.bin", "elf_tar": eval_dir / "elf_tar.bin", "elf_sqlite3": eval_dir / "elf_sqlite3.bin"},
        "real_bf16_w":  {"real_bf16_w": eval_dir / "raw_bf16_weights.bin"},
        "loghub":       {"loghub": eval_dir / "heldout_loghub.bin"},
        "prose":        {"prose": eval_dir / "dickens", "webster": eval_dir / "webster", "magnifica": eval_dir / "magnifica_humanitas.txt"},
        "code":         {"code": eval_dir / "source_code.txt", "samba": eval_dir / "samba"},
    }

    results = []
    if out_path.exists():
        try:
            results = json.loads(out_path.read_text()).get("results", [])
        except Exception:
            pass
    done_tasks = {r["task"] for r in results}

    for task in [t.strip() for t in args.tasks.split(",") if t.strip()]:
        if task in done_tasks:
            print(f"Skipping already-done task: {task}", flush=True)
            continue
        tp = train_dir / f"{task}.bin.zst"
        if not tp.exists():
            tp = Path(f"/content/{task}.bin.zst")
        if not tp.exists():
            parts = sorted(Path("/content").glob(f"{task}.part.*"))
            if parts:
                with open(tp, "wb") as fout:
                    for pp in parts:
                        fout.write(pp.read_bytes())
                        pp.unlink()
        if not tp.exists():
            tp = train_dir / f"{task}.bin"
        if not tp.exists():
            print(f"WARNING: missing training file for {task} ({tp}), skipping!", flush=True)
            continue
        row = train_one_task(task, tp, eval_map.get(task, {}), preset, args.steps, lr, lib_ac, work_dir)
        # Free raw decompressed slice on Colab disk after task completes
        raw_p = tp.with_suffix("") if tp.suffix == ".zst" else None
        if raw_p and raw_p.exists():
            raw_p.unlink()
        results.append(row)
        out_path.write_text(json.dumps({"gpu": gpu_name, "preset": preset, "results": results}, indent=2))

    print(f"\nALL PER-TASK SPECIALISTS DONE! Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
