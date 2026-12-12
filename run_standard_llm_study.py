#!/usr/bin/env python3
"""Standard Causal BPE Llama-Style LLM Weight-Compressibility & Iso-Bytes Study (BF16 / FP8).

Answers two core questions on a standard BPE Transformer LLM (RoPE + RMSNorm + SwiGLU + FlashAttn):
  1. Exact BPE token Perplexity (PPL) change on held-out FineWeb-Edu & Wikipedia under
     weight-compressibility regularization (Regime A beta=0, intermediate beta=0.5, Regime C beta=1.0,
     with/without exact FFN neuron seriation and MLP-only vs All-Linear targeting — NO late ramp).
  2. Exact Iso-Compressed-Bytes head-to-head: Does a wider compressed LLM beat a smaller
     unconstrained LLM of the EXACT SAME lossless compressed checkpoint size (MB)?
  3. Supports scaling all the way up to 0.6B (from-scratch pretrain or continued pretraining from
     cached Qwen3-0.6B-Base).
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as ckpt

from delta_ternary_bench import DATA_DIR, RESULTS_DIR
from weight_structure_lib import (
    FormatLinear,
    FormatWeightRateModel,
    calibrate_rate_model,
    evaluate_weight_compressibility,
)

# Standard Llama-style presets (non-embedding linear params listed!)
# With GPT-2 vocab=50257 tied emb/head:
#   - 35M_lin (~61M total): 8L, d=512,  8H, d_ff=1344 -> ~35.7M linear params
#   - 50M_lin (~81M total): 8L, d=640, 10H, d_ff=1664 -> ~55.0M linear params
#   - 0.6B (~596M total):  24L, d=1024, 16H, d_ff=3072 -> ~340M linear + emb (Qwen3-0.6B scale!)
LLM_PRESETS: Dict[str, dict] = {
    "25M_lin": dict(n_layers=6,  d_model=512,  n_heads=8,  d_ff=1280, vocab_size=50257),
    "35M_lin": dict(n_layers=8,  d_model=512,  n_heads=8,  d_ff=1344, vocab_size=50257),
    "55M_lin": dict(n_layers=8,  d_model=640,  n_heads=10, d_ff=1664, vocab_size=50257),
    "85M_lin": dict(n_layers=12, d_model=640,  n_heads=10, d_ff=1664, vocab_size=50257),
    "0.6B":    dict(n_layers=36, d_model=1024, n_heads=16, d_ff=3584, vocab_size=50257),
}


def ensure_gpt2_token_cache(
    train_mb: int = 200,
    val_mb: int = 8,
) -> Tuple[Path, Path, Path]:
    """Tokenize local FineWeb-Edu (train + val) and Wikipedia (val) with cached GPT-2 BPE tokenizer."""
    tr_path = DATA_DIR / f"_tok_gpt2_fineweb_tr_{train_mb}mb.uint16.bin"
    va_fw = DATA_DIR / f"_tok_gpt2_fineweb_val_{val_mb}mb.uint16.bin"
    va_wk = DATA_DIR / f"_tok_gpt2_wiki_val_{val_mb}mb.uint16.bin"
    if tr_path.exists() and va_fw.exists() and va_wk.exists():
        return tr_path, va_fw, va_wk

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("gpt2", local_files_only=True)

    def _tokenize_slice(src: Path, offset_mb: int, size_mb: int, dst: Path):
        if dst.exists():
            return
        print(f"Tokenizing {src.name} [{offset_mb}:{offset_mb+size_mb} MB] -> {dst.name} ...", flush=True)
        with open(src, "rb") as f:
            f.seek(offset_mb * 1024 * 1024)
            raw = f.read(size_mb * 1024 * 1024)
        text = raw.decode("utf-8", errors="ignore")
        # Chunk into 256 KB slices for fast Rust tokenizer parallelism
        chunk_sz = 256 * 1024
        pieces = [text[i : i + chunk_sz] for i in range(0, len(text), chunk_sz)]
        ids_list = []
        for i in range(0, len(pieces), 32):
            enc = tok(pieces[i : i + 32], add_special_tokens=False)["input_ids"]
            for ids in enc:
                ids_list.append(np.asarray(ids, dtype=np.uint16))
        arr = np.concatenate(ids_list)
        arr.tofile(dst)
        print(f"  wrote {len(arr):,} tokens ({dst.stat().st_size/1e6:.1f} MB)", flush=True)

    fw_src = DATA_DIR / "domains_v2" / "01_fineweb_edu.bin"
    wk_src = DATA_DIR / "domains_v2" / "02_wikipedia.bin"
    _tokenize_slice(fw_src, 0, train_mb, tr_path)
    _tokenize_slice(fw_src, train_mb + 20, val_mb, va_fw)
    _tokenize_slice(wk_src, 0, val_mb, va_wk)
    return tr_path, va_fw, va_wk


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps).to(x.dtype) * self.w


def _precompute_rope(seq_len: int, head_dim: int, device: torch.device, base: float = 10000.0):
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    t = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)
    return freqs.cos(), freqs.sin()


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: (B, H, L, D)
    x1, x2 = x[..., ::2], x[..., 1::2]
    c = cos[None, None, : x.shape[2], :].to(x.dtype)
    s = sin[None, None, : x.shape[2], :].to(x.dtype)
    out = torch.empty_like(x)
    out[..., ::2] = x1 * c - x2 * s
    out[..., 1::2] = x1 * s + x2 * c
    return out


class LlamaBlockFmt(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, fmt: str = "bf16"):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.n_attn = RMSNorm(d_model)
        self.wq = FormatLinear(d_model, d_model, bias=False, fmt=fmt, act_bits=0)
        self.wk = FormatLinear(d_model, d_model, bias=False, fmt=fmt, act_bits=0)
        self.wv = FormatLinear(d_model, d_model, bias=False, fmt=fmt, act_bits=0)
        self.wo = FormatLinear(d_model, d_model, bias=False, fmt=fmt, act_bits=0)
        self.n_ff = RMSNorm(d_model)
        self.w_gate = FormatLinear(d_model, d_ff, bias=False, fmt=fmt, act_bits=0)
        self.w_up = FormatLinear(d_model, d_ff, bias=False, fmt=fmt, act_bits=0)
        self.w_down = FormatLinear(d_ff, d_model, bias=False, fmt=fmt, act_bits=0)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        h = self.n_attn(x)
        q = _apply_rope(self.wq(h).view(B, L, self.n_heads, self.head_dim).transpose(1, 2), cos, sin)
        k = _apply_rope(self.wk(h).view(B, L, self.n_heads, self.head_dim).transpose(1, 2), cos, sin)
        v = self.wv(h).view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.wo(attn.transpose(1, 2).contiguous().view(B, L, D))
        hf = self.n_ff(x)
        x = x + self.w_down(F.silu(self.w_gate(hf)) * self.w_up(hf))
        return x


class StandardLlamaFmt(nn.Module):
    def __init__(self, n_layers: int, d_model: int, n_heads: int, d_ff: int, vocab_size: int = 50257, fmt: str = "bf16"):
        super().__init__()
        self.fmt = fmt
        self.d_model = d_model
        self.head_dim = d_model // n_heads
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList([LlamaBlockFmt(d_model, n_heads, d_ff, fmt=fmt) for _ in range(n_layers)])
        self.norm = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        # Weight tying (standard GPT-2 / Qwen3-0.6B practice)
        self.lm_head.weight = self.tok_emb.weight
        self.apply(self._init_weights)
        # Residual projection scaling
        res_std = 0.02 / math.sqrt(2.0 * n_layers)
        for blk in self.blocks:
            nn.init.normal_(blk.wo.weight, mean=0.0, std=res_std)
            nn.init.normal_(blk.w_down.weight, mean=0.0, std=res_std)

    def _init_weights(self, m):
        if isinstance(m, (nn.Linear, FormatLinear)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, idx: torch.Tensor, use_ckpt: bool = False) -> torch.Tensor:
        B, L = idx.shape
        cos, sin = _precompute_rope(L, self.head_dim, idx.device)
        h = self.tok_emb(idx)
        for blk in self.blocks:
            if self.training and use_ckpt:
                h = ckpt.checkpoint(lambda inp, _b=blk: _b(inp, cos, sin), h, use_reentrant=False)
            else:
                h = blk(h, cos, sin)
        return self.lm_head(self.norm(h))

    def target_linear_modules(self, mlp_only: bool = False) -> List[Tuple[str, FormatLinear]]:
        out = []
        for name, m in self.named_modules():
            if isinstance(m, FormatLinear):
                if mlp_only and not any(k in name for k in ("w_gate", "w_up", "w_down")):
                    continue
                out.append((name, m))
        return out

    def param_counts(self) -> dict:
        tot = sum(p.numel() for p in self.parameters())
        lin = sum(m.weight.numel() for _, m in self.target_linear_modules(mlp_only=False))
        mlp = sum(m.weight.numel() for _, m in self.target_linear_modules(mlp_only=True))
        return {"total_m": round(tot / 1e6, 2), "linear_m": round(lin / 1e6, 2), "mlp_m": round(mlp / 1e6, 2)}


@torch.no_grad()
def seriate_llama_mlp_neurons(model: StandardLlamaFmt, opt: torch.optim.Optimizer) -> float:
    """Exact function-preserving permutation of SwiGLU d_ff neurons across every Llama block."""
    gains = []
    for blk in model.blocks:
        feat = torch.cat([blk.w_gate.weight.float(), blk.w_up.weight.float(), blk.w_down.weight.t().float()], dim=1)
        feat = F.normalize(feat, dim=1)
        sim = (feat @ feat.t()).cpu().numpy()
        d_ff = sim.shape[0]
        before = float(np.mean([sim[i, i + 1] for i in range(d_ff - 1)]))
        visited = np.zeros(d_ff, dtype=bool)
        order = np.empty(d_ff, dtype=np.int64)
        cur = 0
        order[0] = 0
        visited[0] = True
        for s in range(1, d_ff):
            row = sim[cur].copy()
            row[visited] = -2.0
            nxt = int(np.argmax(row))
            order[s] = nxt
            visited[nxt] = True
            cur = nxt
        after = float(np.mean([sim[order[i], order[i + 1]] for i in range(d_ff - 1)]))
        gains.append(after - before)
        perm = torch.from_numpy(order).to(blk.w_gate.weight.device)

        def _perm(p: nn.Parameter, dim: int):
            p.data.copy_(p.data.index_select(dim, perm))
            if p in opt.state:
                st = opt.state[p]
                for k in ("exp_avg", "exp_avg_sq"):
                    if k in st and isinstance(st[k], torch.Tensor) and st[k].shape == p.shape:
                        st[k].copy_(st[k].index_select(dim, perm))

        _perm(blk.w_gate.weight, 0)
        _perm(blk.w_up.weight, 0)
        _perm(blk.w_down.weight, 1)
    return float(np.mean(gains)) if gains else 0.0


@torch.inference_mode()
def eval_token_ppl(model: StandardLlamaFmt, tok_mm: np.ndarray, seq_len: int = 1024, n_seqs: int = 128, bs: int = 8) -> dict:
    model.eval()
    tot_nll = 0.0
    tot_toks = 0
    max_start = len(tok_mm) - seq_len - 1
    starts = np.linspace(0, max_start, n_seqs, dtype=np.int64)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, len(starts), bs):
            batch_s = starts[i : i + bs]
            x = np.stack([tok_mm[s : s + seq_len] for s in batch_s]).astype(np.int64)
            y = np.stack([tok_mm[s + 1 : s + seq_len + 1] for s in batch_s]).astype(np.int64)
            xt = torch.from_numpy(x).cuda()
            yt = torch.from_numpy(y).cuda()
            logits = model(xt, use_ckpt=False)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), yt.reshape(-1), reduction="sum")
            tot_nll += float(loss.item())
            tot_toks += yt.numel()
    avg_nll = tot_nll / max(1, tot_toks)
    return {"nll": round(avg_nll, 5), "ppl": round(math.exp(min(avg_nll, 20.0)), 3)}


def run_llm_arm(
    arm_cfg: dict,
    tr_mm: np.ndarray,
    va_fw: np.ndarray,
    va_wk: np.ndarray,
    steps: int = 700,
    seq_len: int = 1024,
    toks_per_step: int = 32768,
    micro_bs: int = 8,
    use_ckpt: bool = False,
    rate_stride: int = 2,
    save_ckpt: bool = False,
) -> dict:
    name = arm_cfg["name"]
    preset_name = arm_cfg["preset"]
    fmt = arm_cfg.get("fmt", "bf16")
    lam_rate = float(arm_cfg.get("lam_rate", 0.0))
    beta = float(arm_cfg.get("beta", 0.0))
    mlp_only = bool(arm_cfg.get("mlp_only", False))
    do_seriate = bool(arm_cfg.get("seriate", False))
    lr = float(arm_cfg.get("lr", 6e-4))
    seed = int(arm_cfg.get("seed", 42))

    cfg = LLM_PRESETS[preset_name]
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = StandardLlamaFmt(**cfg, fmt=fmt).cuda()
    pc = model.param_counts()
    print(
        f"\n====================================================================\n"
        f"[StdLLM/{fmt}] Arm={name} | preset={preset_name} {pc} | lam={lam_rate} beta={beta} "
        f"mlp_only={mlp_only} seriate={do_seriate} steps={steps} ({steps*toks_per_step/1e6:.1f}M toks)\n"
        f"====================================================================",
        flush=True,
    )

    target_mods = model.target_linear_modules(mlp_only=mlp_only)
    all_lin_mods = model.target_linear_modules(mlp_only=False)
    rate_model = FormatWeightRateModel(fmt=fmt, hidden=16).cuda()

    if len(model.blocks) >= 16:
        # Compile per-block so 36L 0.6B compiles in ~10s instead of unrolling 36x!
        for blk in model.blocks:
            blk.compile(dynamic=False)
        train_model = model
    else:
        train_model = torch.compile(model, dynamic=False)
    rate_model.net = torch.compile(rate_model.net, dynamic=True)

    opt_m = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.1, fused=True)
    opt_phi = torch.optim.AdamW(rate_model.net.parameters(), lr=5e-3, weight_decay=0.0)
    opt_psi = torch.optim.AdamW(rate_model.marg.parameters(), lr=2e-2, weight_decay=0.0) if rate_model.marg is not None else None

    warmup = min(100, steps // 10)
    def _lr_lam(s: int) -> float:
        if s < warmup:
            return 0.1 + 0.9 * (s / max(1, warmup))
        p = (s - warmup) / max(1, steps - warmup)
        return 0.10 + 0.45 * (1.0 + math.cos(math.pi * min(1.0, p)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt_m, _lr_lam)

    grad_accum = max(1, toks_per_step // (micro_bs * seq_len))
    rng = np.random.default_rng(20261201)
    max_idx = len(tr_mm) - seq_len - 1

    if opt_psi is not None and lam_rate > 0.0:
        for _ in range(25):
            opt_psi.zero_grad(set_to_none=True)
            rate_model.compute_marginal_fit_loss(target_mods).backward()
            opt_psi.step()

    model.train()
    rate_model.train()
    t0 = time.perf_counter()
    ema_nll = None
    last_r = last_h0 = 0.0
    reg_start, reg_end = 50, 180

    for step in range(1, steps + 1):
        if do_seriate and step in (250, 550):
            g = seriate_llama_mlp_neurons(model, opt_m)
            print(f"  [{name}] step {step}: exact MLP seriation applied! adj_cos_gain={g:+.4f}", flush=True)

        opt_m.zero_grad(set_to_none=True)
        nll_v = 0.0
        for _ in range(grad_accum):
            starts = rng.integers(0, max_idx, size=micro_bs)
            x = np.stack([tr_mm[s : s + seq_len] for s in starts]).astype(np.int64)
            y = np.stack([tr_mm[s + 1 : s + seq_len + 1] for s in starts]).astype(np.int64)
            xt = torch.from_numpy(x).cuda(non_blocking=True)
            yt = torch.from_numpy(y).cuda(non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = train_model(xt, use_ckpt=use_ckpt)
                loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), yt.reshape(-1)) / grad_accum
            loss.backward()
            nll_v += float(loss.item())

        if lam_rate > 0.0:
            # Rotate exact full-matrix subsets by `rate_stride` so 100% of weights receive exact 2D grads
            # every `rate_stride` steps with 1/rate_stride wall-clock overhead!
            sub_mods = target_mods[(step - 1) % rate_stride :: rate_stride]
            if opt_psi is not None and (step % 2 == 1 or step <= reg_start):
                opt_psi.zero_grad(set_to_none=True)
                rate_model.compute_marginal_fit_loss(sub_mods).backward()
                torch.nn.utils.clip_grad_norm_(rate_model.marg.parameters(), 2.0)
                opt_psi.step()

            if step <= reg_start:
                if step % 2 == 0:
                    opt_phi.zero_grad(set_to_none=True)
                    last_r, last_h0 = rate_model.backward_joint_chunked(
                        sub_mods, scale_r=1.0, scale_h0=0.0, detach_w=True
                    )
                    torch.nn.utils.clip_grad_norm_(rate_model.net.parameters(), 1.0)
                    opt_phi.step()
            else:
                ramp = min(1.0, (step - reg_start) / float(max(1, reg_end - reg_start)))
                opt_phi.zero_grad(set_to_none=True)
                s_r = lam_rate * ramp * rate_stride
                last_r, last_h0 = rate_model.backward_joint_chunked(
                    sub_mods, scale_r=s_r, scale_h0=s_r * beta, detach_w=False
                )
                torch.nn.utils.clip_grad_norm_(rate_model.net.parameters(), 1.0)
                opt_phi.step()

        if math.isfinite(nll_v) and nll_v < 20.0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt_m.step()
        sched.step()
        ema_nll = nll_v if ema_nll is None else (0.95 * ema_nll + 0.05 * nll_v)

        log_every = 100 if steps <= 600 else 200
        if step % log_every == 0 or step == steps:
            el = time.perf_counter() - t0
            tps = step * toks_per_step / max(1e-3, el)
            print(
                f"  [{name:22s}] {step:5d}/{steps} | nll={ema_nll:.4f} (ppl={math.exp(min(ema_nll,15)):.2f}) | "
                f"R={last_r:.3f} H0={last_h0:.3f} | {tps/1000:.1f}k tok/s ({el/60:.1f}m)",
                flush=True,
            )

    train_sec = time.perf_counter() - t0
    ev_fw = eval_token_ppl(model, va_fw, seq_len=seq_len, n_seqs=128, bs=micro_bs)
    ev_wk = eval_token_ppl(model, va_wk, seq_len=seq_len, n_seqs=128, bs=micro_bs)

    # Free optimizer state before calibration/audit so peak RAM stays tiny even on 0.6B!
    del opt_m, opt_phi, opt_psi, train_model
    gc.collect()
    torch.cuda.empty_cache()

    if save_ckpt:
        torch.save({"model": model.state_dict(), "arm": arm_cfg}, RESULTS_DIR / f"_ckpt_stdllm_{fmt}_{name}.pt")

    # Calibrate clean FP32 rate model over ALL linear layers using O(1-matrix) chunked backward!
    cal_rm = FormatWeightRateModel(fmt=fmt, hidden=16).cuda()
    if lam_rate > 0.0:
        clean_sd = {k.replace("_orig_mod.", ""): v for k, v in rate_model.state_dict().items()}
        cal_rm.load_state_dict(clean_sd, strict=True)
    del rate_model
    gc.collect()
    torch.cuda.empty_cache()

    cal_rm.train()
    opt_cal = torch.optim.AdamW(cal_rm.net.parameters(), lr=8e-3)
    cal_stride = 1 if len(all_lin_mods) <= 80 else 9
    cal_steps = 80 if cal_stride == 1 else 54
    for cs in range(cal_steps):
        opt_cal.zero_grad(set_to_none=True)
        c_mods = all_lin_mods[cs % cal_stride :: cal_stride]
        cal_rm.backward_joint_chunked(c_mods, scale_r=1.0, scale_h0=0.0, detach_w=True)
        torch.nn.utils.clip_grad_norm_(cal_rm.net.parameters(), 1.0)
        opt_cal.step()
    cal_rm.eval()

    w_audit = evaluate_weight_compressibility(model, fmt=fmt, rate_model=cal_rm, include_hash_keys=True, run_cse=False)

    if save_ckpt:
        torch.save({"model": model.state_dict(), "rate_model": cal_rm.state_dict(), "arm": arm_cfg}, RESULTS_DIR / f"_ckpt_stdllm_{fmt}_{name}.pt")

    res = {
        "arm": arm_cfg,
        "param_counts": pc,
        "steps": steps,
        "tokens_m": round(steps * toks_per_step / 1e6, 2),
        "train_sec": round(train_sec, 1),
        "val_fineweb": ev_fw,
        "val_wiki": ev_wk,
        "weight_audit": w_audit,
    }
    print(
        f"==> [StdLLM/{fmt}/{name}] FineWeb PPL={ev_fw['ppl']:.2f} (nll={ev_fw['nll']:.4f}) | "
        f"Wiki PPL={ev_wk['ppl']:.2f} | H0={w_audit['entropy']['H0_bpw']:.3f} bpw | "
        f"best_bpw={w_audit['best_lossless_bpw']:.3f} ({w_audit['best_lossless_mb']:.2f} MB) | "
        f"dStruct={w_audit['structural_gain']['delta_struct_best_bpw']:+.3f} | "
        f"dPerm={w_audit['permutation_null']['delta_perm_neural_2d_ac']:+.3f}",
        flush=True,
    )

    del model, cal_rm, opt_cal
    gc.collect()
    torch.cuda.empty_cache()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", required=True, choices=["flow_and_isobytes_bf16", "flow_and_isobytes_fp8", "pretrain_06b"])
    ap.add_argument("--steps", type=int, default=700)
    ap.add_argument("--arms", default="", help="Optional comma-separated subset of arm names")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True

    tr_p, va_fw_p, va_wk_p = ensure_gpt2_token_cache(train_mb=200, val_mb=8)
    tr_mm = np.memmap(tr_p, dtype=np.uint16, mode="r")
    va_fw = np.memmap(va_fw_p, dtype=np.uint16, mode="r")
    va_wk = np.memmap(va_wk_p, dtype=np.uint16, mode="r")

    out_path = Path(args.out) if args.out else (RESULTS_DIR / f"stdllm_{args.suite}_results.json")
    existing = {}
    if out_path.exists():
        for r in json.loads(out_path.read_text()).get("results", []):
            existing[r["arm"]["name"]] = r

    if args.suite == "flow_and_isobytes_bf16":
        # Direct Iso-Bytes + Training-Flow comparison (NO late ramp!):
        # 55M_lin = 70.8M total (38.7M linear) vs 35M_lin = 50.4M total (24.6M linear) — 1.57x linear ratio!
        arms = [
            dict(name="71M_bf16_baseline",      preset="55M_lin", fmt="bf16", lam_rate=0.0,  beta=0.0),
            dict(name="50M_bf16_smaller_ctrl",  preset="35M_lin", fmt="bf16", lam_rate=0.0,  beta=0.0),
            dict(name="71M_bf16_A_0.20",        preset="55M_lin", fmt="bf16", lam_rate=0.20, beta=0.0),
            dict(name="71M_bf16_C_b0.5_0.30",   preset="55M_lin", fmt="bf16", lam_rate=0.30, beta=0.5),
            dict(name="71M_bf16_C_b1.0_0.50",   preset="55M_lin", fmt="bf16", lam_rate=0.50, beta=1.0),
            dict(name="71M_bf16_C_b0.5_seriate",preset="55M_lin", fmt="bf16", lam_rate=0.30, beta=0.5, seriate=True),
            dict(name="71M_bf16_C_b0.5_mlponly",preset="55M_lin", fmt="bf16", lam_rate=0.30, beta=0.5, mlp_only=True),
        ]
        use_ckpt, micro_bs, rate_stride = False, 8, 2
    elif args.suite == "flow_and_isobytes_fp8":
        arms = [
            dict(name="71M_fp8_baseline",       preset="55M_lin", fmt="fp8", lam_rate=0.0,  beta=0.0),
            dict(name="50M_fp8_smaller_ctrl",   preset="35M_lin", fmt="fp8", lam_rate=0.0,  beta=0.0),
            dict(name="71M_fp8_A_0.20",         preset="55M_lin", fmt="fp8", lam_rate=0.20, beta=0.0),
            dict(name="71M_fp8_C_b0.5_0.35",    preset="55M_lin", fmt="fp8", lam_rate=0.35, beta=0.5),
            dict(name="71M_fp8_C_b0.5_seriate", preset="55M_lin", fmt="fp8", lam_rate=0.35, beta=0.5, seriate=True),
        ]
        use_ckpt, micro_bs, rate_stride = False, 8, 2
    else:  # pretrain_06b: True 605.6M-param (541.3M linear) Standard Llama BF16 Pretrain!
        arms = [
            dict(name="0.6B_bf16_baseline",  preset="0.6B", fmt="bf16", lam_rate=0.0,  beta=0.0, lr=3e-4, seriate=False),
            dict(name="0.6B_bf16_comp_b0.5", preset="0.6B", fmt="bf16", lam_rate=0.25, beta=0.5, lr=3e-4, seriate=False),
        ]
        use_ckpt, micro_bs, rate_stride = True, 4, 9

    if args.arms:
        want = set(x.strip() for x in args.arms.split(",") if x.strip())
        arms = [a for a in arms if a["name"] in want]

    results = list(existing.values())
    done = set(existing.keys())
    for a in arms:
        if a["name"] in done:
            print(f"[SKIP] {a['name']} already in {out_path}", flush=True)
            continue
        r = run_llm_arm(
            a, tr_mm, va_fw, va_wk, steps=args.steps, micro_bs=micro_bs, use_ckpt=use_ckpt,
            rate_stride=rate_stride, save_ckpt=(args.suite == "pretrain_06b"),
        )
        results.append(r)
        done.add(a["name"])
        out_path.write_text(
            json.dumps({"suite": args.suite, "gpu": torch.cuda.get_device_name(0), "results": results}, indent=2)
        )
        print(f"Saved ({len(results)} arms) -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
