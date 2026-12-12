#!/usr/bin/env python3
"""15M Surgical Long-Range Recall Ablation (5 Arms, Unified F3 W1.58 x A4 + ReLU^2 + SubLN, 120M tok/arm).

Isolates each individual zero-multiplier long-range recall upgrade on our exact locked-in 15M benchmark
(6L d=384 V=8192 L=512 + L=1024 extrap) where:
  - FullSoftAttn_A4_ReLU2           : FW 46.05 | L1024 45.04 | Code 12.81 | FarCopy 29.1% / 56.7%
  - GDN32_CopyBoost_A4_ReLU2        : FW 46.94 | L1024 43.25 | Code 14.85 | FarCopy 27.4% / 51.3%
  - Hybrid3to1_GDN32_TCAM_A4_ReLU2  : FW 45.94 | L1024 42.47 | Code 13.99 | FarCopy 27.7% / 52.3%

5 Surgical Arms (100% zero dynamic multipliers, 0 SiLU LUTs, W1.58 x A4 + ReLU^2 + SubLN):
  1. R1_2xHeads_12H_IsoState   : 12 GDN heads (d_k=64, d_v=32, M=16 75%-sparse) — EXACT ISO-STATE 2x heads!
  2. R2_2xKeyDim128_Householder: 6 GDN heads w/ 2x key rank (d_k=128, d_v=64, M=32 75%-sparse) + Householder beta<=2!
  3. R3_2Way_CopyBoost_SkipBi  : GDN32 + S=2048 2-Way LRU Direct-Logit (n={1,2,3,4} + skip-bigram (x_{t-2}, x_t))!
  4. R4_TernaryTCAM_Rarity_K16 : Hybrid (L2,L5) upgraded to True Ternary {-1,0,+1} TCAM + BPE Rarity Eviction + Top-16!
  5. R5_AllRecall_Combined     : Stacks R1/R2 (12H d_k=64 d_v=32 + beta<=2) + R3 (2-Way + SkipBi) + R4 (Ternary TCAM)!
"""
import gc
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")


def _ensure_pkg(mod: str, pkg: str | None = None):
    try:
        __import__(mod)
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg or mod])


_ensure_pkg("datasets")
_ensure_pkg("tokenizers")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

torch.set_float32_matmul_precision("high")
if torch.cuda.is_available():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    if vram_gb <= 16.0:
        torch.cuda.set_per_process_memory_fraction(0.88)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
HAS_BF16 = torch.cuda.is_available() and (torch.cuda.get_device_capability(0)[0] >= 8)
AMP_DTYPE = torch.bfloat16 if HAS_BF16 else torch.float16
USE_SCALER = (not HAS_BF16) and torch.cuda.is_available()

VOCAB_SIZE = 8192
SEQ_LEN = 512
D_MODEL = 384
N_LAYERS = 6
D_FF_RELU2 = 1536

TOTAL_TOKENS = 120_000_000
EVAL_EVERY_TOKENS = 20_000_000
BATCH_SIZE = 32
TOK_PER_STEP = BATCH_SIZE * SEQ_LEN
TOTAL_STEPS = TOTAL_TOKENS // TOK_PER_STEP
EVAL_EVERY_STEPS = EVAL_EVERY_TOKENS // TOK_PER_STEP

DEFAULT_DATA = "/content/data_15m_v8k" if Path("/content").exists() else "data_15m_v8k"
DEFAULT_OUT = "/content/exp_15m_recall_ablation_results.json" if Path("/content").exists() else "results/exp_15m_recall_ablation_results.json"
DATA_DIR = Path(os.environ.get("DATA_DIR", DEFAULT_DATA))
OUT_PATH = Path(os.environ.get("RESULTS_PATH", DEFAULT_OUT))
DATA_DIR.mkdir(parents=True, exist_ok=True)
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)


def log(msg: str):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def prepare_dataset():
    tok_file = DATA_DIR / "bpe_8k.json"
    train_bin = DATA_DIR / "train_120m.bin"
    val_fw_bin = DATA_DIR / "val_fw_512k.bin"
    val_code_bin = DATA_DIR / "val_code_256k.bin"
    val_fw_1k_bin = DATA_DIR / "val_fw_1024.bin"

    if all(p.exists() for p in (tok_file, train_bin, val_fw_bin, val_code_bin, val_fw_1k_bin)):
        log(f"Reusing cached V=8192 BPE dataset in {DATA_DIR}")
        return Tokenizer.from_file(str(tok_file)), train_bin, val_fw_bin, val_code_bin, val_fw_1k_bin

    log("Building V=8192 ByteLevel BPE tokenizer + 125M-token FineWeb-Edu (75%) + Code (25%) memmap...")
    fw_ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
    code_ds = load_dataset("codeparrot/codeparrot-clean-valid", split="train", streaming=True)

    if not tok_file.exists():
        sample_texts = []
        n_bytes = 0
        fw_it, code_it = iter(fw_ds), iter(code_ds)
        while n_bytes < 25_000_000:
            for _ in range(3):
                ex = next(fw_it)
                t = ex.get("text", "")
                if len(t) > 100:
                    sample_texts.append(t); n_bytes += len(t)
            try:
                ex = next(code_it)
                t = ex.get("content", "")
                if len(t) > 100:
                    sample_texts.append(t); n_bytes += len(t)
            except StopIteration:
                code_it = iter(code_ds)
        tok = Tokenizer(models.BPE(unk_token="<unk>"))
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok.decoder = decoders.ByteLevel()
        tok.train_from_iterator(sample_texts, trainer=trainers.BpeTrainer(vocab_size=VOCAB_SIZE, min_frequency=2, special_tokens=["<eos>", "<unk>"]))
        tok.save(str(tok_file))
    else:
        tok = Tokenizer.from_file(str(tok_file))

    eos_id = tok.token_to_id("<eos>")

    def stream_tokens(ds_iter, col: str, target_toks: int, skip_docs: int = 0) -> np.ndarray:
        out = np.empty(target_toks, dtype=np.uint16)
        pos = 0; batch_txt = []; seen = 0
        for ex in ds_iter:
            seen += 1
            if seen <= skip_docs:
                continue
            t = ex.get(col, "")
            if len(t) < 120:
                continue
            batch_txt.append(t)
            if len(batch_txt) >= 256:
                encs = tok.encode_batch(batch_txt); batch_txt.clear()
                for e in encs:
                    ids = e.ids; n = len(ids) + 1
                    if pos + n >= target_toks:
                        rem = target_toks - pos
                        if rem > 0:
                            arr = np.asarray(ids[:rem], dtype=np.uint16)
                            out[pos : pos + len(arr)] = arr
                            if pos + len(arr) < target_toks:
                                out[pos + len(arr)] = eos_id
                        return out
                    out[pos : pos + len(ids)] = ids
                    out[pos + len(ids)] = eos_id
                    pos += n
        return out[:pos]

    fw_val_toks = stream_tokens(iter(fw_ds), "text", 512 * 1024 + 128 * 1024, skip_docs=0)
    fw_val_toks[: 512 * 1024].tofile(val_fw_bin)
    fw_val_toks[512 * 1024 : 512 * 1024 + 128 * 1024].tofile(val_fw_1k_bin)
    stream_tokens(iter(code_ds), "content", 256 * 1024, skip_docs=0).tofile(val_code_bin)

    fw_tr = stream_tokens(iter(fw_ds), "text", 92_000_000, skip_docs=2500)
    code_tr = stream_tokens(iter(code_ds), "content", 32_000_000, skip_docs=400)
    if len(code_tr) < 32_000_000:
        code_tr = np.tile(code_tr, (32_000_000 // len(code_tr)) + 1)[:32_000_000]
    n_fw_blk, n_cd_blk = len(fw_tr) // SEQ_LEN, len(code_tr) // SEQ_LEN
    blocks = np.concatenate([
        fw_tr[: n_fw_blk * SEQ_LEN].reshape(n_fw_blk, SEQ_LEN),
        code_tr[: n_cd_blk * SEQ_LEN].reshape(n_cd_blk, SEQ_LEN),
    ], axis=0)
    np.random.default_rng(20261130).shuffle(blocks)
    blocks.tofile(train_bin)
    log(f"Saved dataset: train={len(blocks)} blocks ({blocks.size/1e6:.1f}M tok)")
    return tok, train_bin, val_fw_bin, val_code_bin, val_fw_1k_bin


# =============================================================================
# Unified F3 Silicon Primitives
# =============================================================================
class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)).to(x.dtype) * self.weight


class BitLinearA4(nn.Linear):
    def __init__(self, in_features: int, out_features: int, bias: bool = False):
        super().__init__(in_features, out_features, bias=bias)
        self.qmax = 7.0
        self.last_act_zero_pct = None

    def quant_weight(self):
        gamma = self.weight.abs().mean(dim=-1, keepdim=True).clamp_min(1e-4)
        return torch.clamp(torch.round(self.weight / gamma), -1.0, 1.0), gamma

    def quant_act(self, x: torch.Tensor) -> torch.Tensor:
        sc = x.abs().amax(dim=-1, keepdim=True).clamp_min(1e-4) / self.qmax
        qi = torch.clamp(torch.round(x / sc), -self.qmax, self.qmax)
        if not self.training:
            self.last_act_zero_pct = float((qi == 0).float().mean().item() * 100.0)
        return x + (qi * sc - x).detach()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xq = self.quant_act(x)
        wq, gamma = self.quant_weight()
        return F.linear(xq, self.weight + (wq * gamma - self.weight).detach(), self.bias)


def ste_int_quant(x: torch.Tensor, bits: int = 4, dim=-1) -> torch.Tensor:
    qmax = float((1 << (bits - 1)) - 1)
    sc = x.abs().amax(dim=dim, keepdim=True).clamp_min(1e-4) / qmax
    return x + (torch.clamp(torch.round(x / sc), -qmax, qmax) * sc - x).detach()


def ste_sparse_ternary_fixed_m(x: torch.Tensor, m: int = 32) -> torch.Tensor:
    xf = x.float()
    _, top_idx = xf.abs().topk(m, dim=-1, sorted=False)
    mask = torch.zeros_like(xf, dtype=torch.bool).scatter_(-1, top_idx, True)
    t_hard = torch.where(mask, torch.where(xf >= 0, 1.0, -1.0), torch.zeros_like(xf))
    hard_unit = t_hard * (1.0 / math.sqrt(float(m)))
    soft_unit = F.normalize(xf, dim=-1, eps=1e-6)
    return hard_unit + (soft_unit - soft_unit.detach())


def ste_ternary_tcam(x: torch.Tensor) -> torch.Tensor:
    xf = x.float()
    gamma = xf.abs().mean(dim=-1, keepdim=True).clamp_min(1e-4)
    t_hard = torch.clamp(torch.round(xf / gamma), -1.0, 1.0)
    t_soft = torch.tanh(xf / gamma)
    return (t_hard + (t_soft - t_soft.detach())).to(x.dtype)


def ste_po2_decay(g_logits: torch.Tensor):
    g_soft = torch.sigmoid(g_logits.float()).clamp(1e-4, 1.0 - 1e-4)
    e = torch.clamp(torch.round(-torch.log2((1.0 - g_soft).clamp(min=2.0 ** -8, max=0.5))), 1.0, 8.0)
    g = (1.0 - torch.pow(2.0, -e)) + (g_soft - g_soft.detach())
    return g, torch.log(g.clamp_min(1e-5))


def ste_po2_beta(b_logits: torch.Tensor, householder: bool = False) -> torch.Tensor:
    if householder:
        b_soft = 2.0 * torch.sigmoid(b_logits.float()).clamp(1e-4, 1.0 - 1e-4)
        levels = torch.tensor([0.125, 0.25, 0.5, 1.0, 1.5, 2.0], device=b_logits.device, dtype=torch.float32)
        b_hard = levels[(b_soft.unsqueeze(-1) - levels).abs().argmin(dim=-1)]
        return b_hard + (b_soft - b_soft.detach())
    b_soft = torch.sigmoid(b_logits.float()).clamp(1e-4, 1.0)
    e = torch.clamp(torch.round(-torch.log2(b_soft.clamp_min(2.0 ** -4))), 0.0, 4.0)
    return torch.pow(2.0, -e) + (b_soft - b_soft.detach())


def ste_po2_output_gate(x: torch.Tensor) -> torch.Tensor:
    g_soft = torch.sigmoid(x.float())
    g_hard = torch.where(
        g_soft < 0.125, torch.zeros_like(g_soft),
        torch.where(g_soft < 0.375, torch.full_like(g_soft, 0.25),
        torch.where(g_soft < 0.75, torch.full_like(g_soft, 0.5), torch.ones_like(g_soft)))
    )
    return (g_hard + (g_soft - g_soft.detach())).to(x.dtype)


def gated_deltanet_chunkwise_hw(q, k, v, log_g, beta, chunk_size: int = 32, quant_state_bits: int = 8):
    B, H, L, dk = q.shape
    dv = v.shape[-1]
    orig_dtype = q.dtype
    pad = (chunk_size - (L % chunk_size)) % chunk_size
    if pad > 0:
        q = F.pad(q, (0, 0, 0, pad)); k = F.pad(k, (0, 0, 0, pad)); v = F.pad(v, (0, 0, 0, pad))
        log_g = F.pad(log_g, (0, pad), value=0.0); beta = F.pad(beta, (0, pad), value=0.0)
    N = q.shape[2] // chunk_size; C = chunk_size

    q_c = q.float().reshape(B, H, N, C, dk); k_c = k.float().reshape(B, H, N, C, dk); v_c = v.float().reshape(B, H, N, C, dv)
    lg_c = log_g.float().reshape(B, H, N, C); beta_c = beta.float().reshape(B, H, N, C)

    cum_lg = torch.cumsum(lg_c, dim=-1); gamma = torch.exp(cum_lg)
    idx = torch.arange(C, device=q.device)
    diff_lg = (cum_lg.unsqueeze(-1) - cum_lg.unsqueeze(-2)).clamp(min=-30.0, max=0.0)
    D_inc = torch.where(idx[:, None] >= idx[None, :], torch.exp(diff_lg), torch.zeros_like(diff_lg))
    D_strict = torch.where(idx[:, None] > idx[None, :], torch.exp(diff_lg), torch.zeros_like(diff_lg))

    kk = torch.matmul(k_c, k_c.transpose(-1, -2))
    A = torch.eye(C, device=q.device, dtype=torch.float32) + kk * D_strict * beta_c.unsqueeze(-1)
    rhs = torch.cat([k_c * (beta_c * gamma).unsqueeze(-1), v_c * beta_c.unsqueeze(-1)], dim=-1)
    sol = torch.linalg.solve_triangular(A, rhs, upper=False, unitriangular=True)
    W, U_tilde = sol[..., :dk], sol[..., dk:]

    qk_d = torch.matmul(q_c, k_c.transpose(-1, -2)) * D_inc
    q_gamma = q_c * gamma.unsqueeze(-1); gamma_last = gamma[..., -1]
    k_to_end = k_c * torch.exp((cum_lg[..., -1:] - cum_lg).clamp(min=-30.0, max=0.0)).unsqueeze(-1)

    S = torch.zeros(B, H, dv, dk, device=q.device, dtype=torch.float32)
    ys = []
    for ci in range(N):
        ST = S.transpose(-1, -2)
        U_c = U_tilde[:, :, ci] - torch.matmul(W[:, :, ci], ST)
        ys.append(torch.matmul(q_gamma[:, :, ci], ST) + torch.matmul(qk_d[:, :, ci], U_c))
        S = S * gamma_last[:, :, ci, None, None] + torch.matmul(U_c.transpose(-1, -2), k_to_end[:, :, ci])
        if quant_state_bits > 0:
            S = ste_int_quant(S, bits=quant_state_bits, dim=(-2, -1))
    return torch.cat(ys, dim=2)[:, :, :L, :].to(orig_dtype)


# =============================================================================
# CopyCache + Direct-Logit CopyBoost (1-Way S=512 vs 2-Way S=2048 + Skip-Bigram!)
# =============================================================================
class ExactTokenIDCopyCacheA4(nn.Module):
    def __init__(self, d_model: int, d_copy: int = 64, n_slots: int = 512):
        super().__init__()
        self.d_copy = d_copy; self.mask = n_slots - 1
        self.v_proj = BitLinearA4(d_model, d_copy, bias=False)
        self.subln = RMSNorm(2 * d_copy)
        self.o_proj = BitLinearA4(2 * d_copy, d_model, bias=False)

    def _lookup(self, key_hash, key_tag, v, min_s: int):
        B, L = key_hash.shape
        s_idx = torch.arange(L, device=key_hash.device, dtype=torch.int32)
        valid_write = (s_idx[None, :] <= (s_idx[:, None] - 2)) & (s_idx[None, :] >= min_s)
        same_slot = (key_hash.unsqueeze(-1) == key_hash.unsqueeze(-2)) & valid_write.unsqueeze(0)
        max_w, last_s = (same_slot.to(torch.int32) * (s_idx[None, None, :] + 1)).max(dim=-1)
        hit = (max_w > 0) & (key_tag.gather(1, last_s.long()) == key_tag)
        gathered = v.gather(1, (last_s.long() + 1).clamp(max=L - 1).unsqueeze(-1).expand(-1, -1, self.d_copy))
        return torch.where(hit.unsqueeze(-1), gathered, torch.zeros_like(gathered))

    def forward(self, x: torch.Tensor, input_ids: torch.Tensor):
        v = ste_int_quant(self.v_proj(x), bits=4, dim=-1)
        id_cur = input_ids.to(torch.int32)
        id_prev = torch.zeros_like(id_cur); id_prev[:, 1:] = id_cur[:, :-1]
        u_out = self._lookup(id_cur & self.mask, id_cur, v, 0)
        b_out = self._lookup(((id_prev ^ (id_prev >> 5) ^ (id_prev << 3)) ^ id_cur) & self.mask, (id_prev << 13) | id_cur, v, 1)
        return self.o_proj(self.subln(torch.cat([u_out, b_out], dim=-1)))


class DirectLogitCopyBoostFlex(nn.Module):
    """Supports baseline 1-Way S=512 (n=1..4) OR upgraded 2-Way LRU S=2048 + Skip-Bigram (x_{t-2}, x_t)!"""
    def __init__(self, d_model: int, n_slots: int = 512, two_way: bool = False, skip_bigram: bool = False):
        super().__init__()
        self.mask = n_slots - 1
        self.two_way = two_way
        self.skip_bigram = skip_bigram
        self.n_tables = 5 if skip_bigram else 4
        self.n_gates = self.n_tables * (2 if two_way else 1)
        self.gate_proj = BitLinearA4(d_model, self.n_gates, bias=True)
        nn.init.zeros_(self.gate_proj.weight)
        nn.init.constant_(self.gate_proj.bias, -1.0)

    def _lookup(self, key_hash, key_tag, input_ids, min_s: int):
        B, L = key_hash.shape
        s_idx = torch.arange(L, device=key_hash.device, dtype=torch.int32)
        valid_write = (s_idx[None, :] <= (s_idx[:, None] - 2)) & (s_idx[None, :] >= min_s)
        same_slot = (key_hash.unsqueeze(-1) == key_hash.unsqueeze(-2)) & valid_write.unsqueeze(0)
        weighted = same_slot.to(torch.int32) * (s_idx[None, None, :] + 1)
        if self.two_way:
            tw, ts = weighted.topk(k=2, dim=-1)
            s0, s1 = ts[..., 0].long(), ts[..., 1].long()
            h0 = (tw[..., 0] > 0) & (key_tag.gather(1, s0) == key_tag)
            h1 = (tw[..., 1] > 0) & (key_tag.gather(1, s1) == key_tag)
            return input_ids.gather(1, (s0 + 1).clamp(max=L - 1)), h0, input_ids.gather(1, (s1 + 1).clamp(max=L - 1)), h1
        mw, ls = weighted.max(dim=-1)
        h0 = (mw > 0) & (key_tag.gather(1, ls.long()) == key_tag)
        return input_ids.gather(1, (ls.long() + 1).clamp(max=L - 1)), h0, None, None

    def forward(self, h_final: torch.Tensor, input_ids: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
        t0 = input_ids.to(torch.int64)
        t1 = F.pad(t0[:, :-1], (1, 0), value=0)
        t2 = F.pad(t0[:, :-2], (2, 0), value=0)
        t3 = F.pad(t0[:, :-3], (3, 0), value=0)

        specs = [
            ((t0 & self.mask).to(torch.int32), t0, 0),
            ((((t1 ^ (t1 >> 5) ^ (t1 << 3)) ^ t0) & self.mask).to(torch.int32), (t1 << 13) | t0, 1),
            ((((t2 << 5) ^ (t1 << 2) ^ (t1 >> 4) ^ t0) & self.mask).to(torch.int32), (t2 << 26) | (t1 << 13) | t0, 2),
            ((((t3 << 7) ^ (t2 << 4) ^ (t1 << 2) ^ (t2 >> 3) ^ t0) & self.mask).to(torch.int32), (t3 << 39) | (t2 << 26) | (t1 << 13) | t0, 3),
        ]
        if self.skip_bigram:
            # Skip-bigram (x_{t-2}, x_t): catches templated code / variable patterns like `foo(x)` / `self.x`!
            specs.append(((((t2 ^ (t2 >> 4) ^ (t2 << 6)) ^ t0) & self.mask).to(torch.int32), (t2 << 13) | t0, 2))

        gates = F.softplus(self.gate_proj(h_final).float())
        out_logits = logits.float()
        g_idx = 0
        for kh, kt, ms in specs:
            c0, h0, c1, h1 = self._lookup(kh, kt, input_ids, ms)
            out_logits = out_logits.scatter_add(-1, c0.unsqueeze(-1), torch.where(h0, gates[..., g_idx], torch.zeros_like(gates[..., 0])).unsqueeze(-1))
            g_idx += 1
            if self.two_way:
                out_logits = out_logits.scatter_add(-1, c1.unsqueeze(-1), torch.where(h1, gates[..., g_idx], torch.zeros_like(gates[..., 0])).unsqueeze(-1))
                g_idx += 1
        return out_logits.to(logits.dtype)


# =============================================================================
# Parameterized Zero-Mult GDN & True Ternary TCAM Blocks
# =============================================================================
class ZeroMultGDNFlex(nn.Module):
    def __init__(self, d_model: int, n_heads: int = 6, d_k: int = 64, d_v: int = 64, m: int = 32,
                 householder: bool = False, copy_slots: int = 512, conv_k: int = 4):
        super().__init__()
        self.n_heads, self.d_k, self.d_v, self.m = n_heads, d_k, d_v, m
        self.householder = householder
        self.qk_dim = n_heads * d_k
        self.v_dim = n_heads * d_v
        self.qkv_proj = BitLinearA4(d_model, 2 * self.qk_dim + self.v_dim, bias=False)
        self.short_conv = nn.Conv1d(2 * self.qk_dim + self.v_dim, 2 * self.qk_dim + self.v_dim, conv_k, padding=conv_k - 1, groups=2 * self.qk_dim + self.v_dim)
        self.g_proj = BitLinearA4(d_model, n_heads, bias=True)
        self.beta_proj = BitLinearA4(d_model, n_heads, bias=True)
        self.o_gate = BitLinearA4(d_model, self.v_dim, bias=False)
        self.o_norm = RMSNorm(d_v)
        self.o_subln = RMSNorm(self.v_dim)
        self.o_proj = BitLinearA4(self.v_dim, d_model, bias=False)
        self.copy_cache = ExactTokenIDCopyCacheA4(d_model, d_copy=64, n_slots=copy_slots)

        with torch.no_grad():
            horizons = torch.exp(torch.linspace(math.log(4.0), math.log(512.0), n_heads))
            g_init = 1.0 - 1.0 / horizons
            self.g_proj.bias.copy_(torch.log(g_init / (1.0 - g_init)))
            self.beta_proj.bias.fill_(-0.8)

    def forward(self, x: torch.Tensor, input_ids: torch.Tensor):
        B, L, _ = x.shape
        qkv = F.relu(self.short_conv(self.qkv_proj(x).transpose(1, 2))[..., :L].transpose(1, 2))
        q, k, v = torch.split(qkv, [self.qk_dim, self.qk_dim, self.v_dim], dim=-1)
        q = ste_sparse_ternary_fixed_m(q.view(B, L, self.n_heads, self.d_k).permute(0, 2, 1, 3), m=self.m)
        k = ste_sparse_ternary_fixed_m(k.view(B, L, self.n_heads, self.d_k).permute(0, 2, 1, 3), m=self.m)
        v = ste_int_quant(v.view(B, L, self.n_heads, self.d_v).permute(0, 2, 1, 3), bits=4, dim=-1)
        _, log_g = ste_po2_decay(self.g_proj(x).permute(0, 2, 1))
        beta = ste_po2_beta(self.beta_proj(x).permute(0, 2, 1), householder=self.householder)
        y = gated_deltanet_chunkwise_hw(q, k, v, log_g, beta, chunk_size=32, quant_state_bits=8)
        y = self.o_norm(y).permute(0, 2, 1, 3).reshape(B, L, self.v_dim).to(x.dtype)
        y = y * ste_po2_output_gate(self.o_gate(x))
        return self.o_proj(self.o_subln(y)) + self.copy_cache(x, input_ids)


class TrueTernaryTCAMFlex(nn.Module):
    def __init__(self, d_model: int, n_heads: int = 6, head_dim: int = 64, n_slots: int = 256,
                 top_k: int = 16, local_w: int = 32, n_bos: int = 2):
        super().__init__()
        self.n_heads, self.head_dim = n_heads, head_dim
        self.n_slots, self.top_k, self.local_w, self.n_bos = n_slots, top_k, local_w, n_bos
        self.q_proj = BitLinearA4(d_model, n_heads * head_dim, bias=False)
        self.k_proj = BitLinearA4(d_model, n_heads * head_dim, bias=False)
        self.v_proj = BitLinearA4(d_model, n_heads * head_dim, bias=False)
        self.q_norm = RMSNorm(head_dim); self.k_norm = RMSNorm(head_dim)
        self.evict_gate = BitLinearA4(d_model, n_heads, bias=True)
        nn.init.zeros_(self.evict_gate.weight); nn.init.zeros_(self.evict_gate.bias)
        self.tcam_scale = nn.Parameter(torch.full((1, n_heads, 1, 1), 1.0 / math.sqrt(head_dim)))
        self.rel_bias = nn.Parameter(torch.zeros(1, n_heads, local_w))
        self.o_subln = RMSNorm(n_heads * head_dim)
        self.o_proj = BitLinearA4(n_heads * head_dim, d_model, bias=False)

    def forward(self, x: torch.Tensor, input_ids: torch.Tensor):
        B, L, _ = x.shape
        q = ste_ternary_tcam(self.q_norm(self.q_proj(x).view(B, L, self.n_heads, self.head_dim)).transpose(1, 2))
        k = ste_ternary_tcam(self.k_norm(self.k_proj(x).view(B, L, self.n_heads, self.head_dim)).transpose(1, 2))
        v = ste_int_quant(self.v_proj(x).view(B, L, self.n_heads, self.head_dim).transpose(1, 2), bits=4, dim=-1)
        wg = 0.05 + 0.90 * torch.sigmoid(self.evict_gate(x).transpose(1, 2))
        rarity = (input_ids.float() / float(VOCAB_SIZE)).unsqueeze(1)

        sim = torch.matmul(q.to(AMP_DTYPE), k.to(AMP_DTYPE).transpose(-2, -1)).float() * self.tcam_scale.float()
        idx = torch.arange(L, device=x.device)
        dist = idx[:, None] - idx[None, :]
        causal = dist >= 0
        in_local = (dist >= 0) & (dist < self.local_w)
        bos = (idx[None, :] < self.n_bos) & causal
        always_ok = in_local | bos
        sim = sim + torch.where(in_local[None, None], self.rel_bias[:, :, dist.clamp(0, self.local_w - 1)].float(), torch.zeros_like(sim))

        if L > self.n_slots:
            rec = (idx.float() / max(1, L))[None, None, None, :]
            prio = 1.0 + rec + 0.50 * wg.float().unsqueeze(-2) + 0.40 * rarity.unsqueeze(-2)
            strict_past = dist > 0
            _, top_s = torch.topk(torch.where(strict_past[None, None], prio, torch.full_like(prio, -1e9)), k=self.n_slots, dim=-1, sorted=False)
            in_tcam = torch.zeros((B, self.n_heads, L, L), dtype=torch.bool, device=x.device).scatter_(-1, top_s, True)
            allowed = (in_tcam & strict_past[None, None]) | always_ok[None, None]
        else:
            allowed = causal[None, None]

        scores = torch.where(always_ok[None, None], sim, sim + 0.30 * wg.float().unsqueeze(-2)).masked_fill(~allowed, float("-inf"))
        far_scores = scores.masked_fill(always_ok[None, None], float("-inf"))
        top_vals, top_idx = torch.topk(far_scores, k=min(self.top_k, L), dim=-1, sorted=False)
        top_far_mask = torch.zeros_like(allowed).scatter_(-1, top_idx, top_vals > -1e8)
        final_scores = scores.masked_fill(~(always_ok[None, None] | top_far_mask), float("-inf"))
        y = torch.matmul(torch.softmax(final_scores, dim=-1).to(v.dtype), v)
        return self.o_proj(self.o_subln(y.transpose(1, 2).reshape(B, L, self.n_heads * self.head_dim)))


class ReLU2FFN(nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.w_up = BitLinearA4(d_model, d_ff, bias=False)
        self.subln = RMSNorm(d_ff)
        self.w_down = BitLinearA4(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.w_up(x))
        return self.w_down(self.subln(h * h))


class BlockA4(nn.Module):
    def __init__(self, attn_mod: nn.Module):
        super().__init__()
        self.n1 = RMSNorm(D_MODEL); self.attn = attn_mod
        self.n2 = RMSNorm(D_MODEL); self.ff = ReLU2FFN(D_MODEL, D_FF_RELU2)

    def forward(self, x: torch.Tensor, input_ids: torch.Tensor):
        x = x + self.attn(self.n1(x), input_ids)
        return x + self.ff(self.n2(x))


class SubwordLM15M_Recall(nn.Module):
    def __init__(self, arm: str):
        super().__init__()
        self.arm = arm
        self.emb = nn.Embedding(VOCAB_SIZE, D_MODEL)
        blocks = []
        for li in range(N_LAYERS):
            if arm == "R1_2xHeads_12H_IsoState":
                # 12 heads x (d_k=64, d_v=32), M=16 (75%-sparse) -> exact same state size as 6H x 64x64!
                a = ZeroMultGDNFlex(D_MODEL, n_heads=12, d_k=64, d_v=32, m=16, householder=False)
            elif arm == "R2_2xKeyDim128_Householder":
                a = ZeroMultGDNFlex(D_MODEL, n_heads=6, d_k=128, d_v=64, m=32, householder=True)
            elif arm == "R3_2Way_CopyBoost_SkipBi":
                a = ZeroMultGDNFlex(D_MODEL, n_heads=6, d_k=64, d_v=64, m=32, householder=False, copy_slots=1024)
            elif arm == "R4_TernaryTCAM_Rarity_K16":
                a = TrueTernaryTCAMFlex(D_MODEL, n_heads=6, head_dim=64, n_slots=256, top_k=16, local_w=32) if li in (2, 5) else ZeroMultGDNFlex(D_MODEL, n_heads=6, d_k=64, d_v=64, m=32)
            elif arm == "R5_AllRecall_Combined":
                # Combine ALL: 12H (d_k=64, d_v=32, M=16) + Householder beta<=2 + True Ternary Rarity TCAM (L2, L5) + 2-Way SkipBi CopyBoost!
                a = TrueTernaryTCAMFlex(D_MODEL, n_heads=6, head_dim=64, n_slots=256, top_k=16, local_w=32) if li in (2, 5) else ZeroMultGDNFlex(D_MODEL, n_heads=12, d_k=64, d_v=32, m=16, householder=True, copy_slots=1024)
            else:
                raise ValueError(arm)
            blocks.append(BlockA4(a))
        self.blocks = nn.ModuleList(blocks)
        self.norm = RMSNorm(D_MODEL)
        self.head = BitLinearA4(D_MODEL, VOCAB_SIZE, bias=False)
        use_up_dc = arm in ("R3_2Way_CopyBoost_SkipBi", "R5_AllRecall_Combined")
        self.direct_copy = DirectLogitCopyBoostFlex(
            D_MODEL, n_slots=2048 if use_up_dc else 512, two_way=use_up_dc, skip_bigram=use_up_dc
        )
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m):
        if isinstance(m, (nn.Linear, BitLinearA4)):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def forward(self, idx: torch.Tensor):
        h = self.emb(idx)
        for blk in self.blocks:
            h = blk(h, idx)
        hn = self.norm(h)
        return self.direct_copy(hn, idx, self.head(hn))


@torch.inference_mode()
def evaluate_model(model: SubwordLM15M_Recall, fw_val: np.ndarray, code_val: np.ndarray, seq_len: int = SEQ_LEN):
    model.eval()
    far_dist = 64 if seq_len == 512 else 128

    def eval_domain(arr: np.ndarray):
        n_blk = min(len(arr) // seq_len, 256 if seq_len == 512 else 96)
        blks = arr[: n_blk * seq_len].reshape(n_blk, seq_len)
        tot_nll = 0.0; tot_tok = 0; far_nll = 0.0; far_hit = 0; far_cnt = 0
        bs = 16 if seq_len == 512 else 8
        for i in range(0, n_blk, bs):
            x = torch.from_numpy(blks[i : i + bs].astype(np.int64)).to(DEVICE)
            with torch.amp.autocast("cuda", dtype=AMP_DTYPE):
                logits = model(x[:, :-1])
            tgt = x[:, 1:]
            loss_tok = F.cross_entropy(logits.float().reshape(-1, VOCAB_SIZE), tgt.reshape(-1), reduction="none").view_as(tgt)
            tot_nll += loss_tok.sum().item(); tot_tok += loss_tok.numel()
            preds = logits.argmax(dim=-1).cpu().numpy()
            x_np = blks[i : i + bs]; lt_np = loss_tok.cpu().numpy()
            for bi in range(len(x_np)):
                seq = x_np[bi]; seen_far = set()
                for t in range(far_dist + 16, seq_len):
                    tf = int(seq[t - far_dist - 1])
                    if tf >= 512:
                        seen_far.add(tf)
                    y_id = int(seq[t])
                    if y_id >= 512 and (y_id in seen_far) and (y_id not in seq[t - far_dist : t]):
                        far_nll += float(lt_np[bi, t - 1])
                        if int(preds[bi, t - 1]) == y_id:
                            far_hit += 1
                        far_cnt += 1
        return {
            "ppl": round(math.exp(min(20.0, tot_nll / max(1, tot_tok))), 3),
            "far_copy_ppl": round(math.exp(min(20.0, far_nll / max(1, far_cnt))), 3) if far_cnt else None,
            "far_copy_acc_pct": round(100.0 * far_hit / max(1, far_cnt), 2) if far_cnt else None,
        }

    return {"fw": eval_domain(fw_val), "code": eval_domain(code_val)}


def train_arm(arm: str, train_mm: np.ndarray, fw_val: np.ndarray, code_val: np.ndarray, fw_val_1k: np.ndarray):
    log(f"\n==================== ARM: {arm} ====================")
    torch.manual_seed(42)
    model = SubwordLM15M_Recall(arm).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    lr_max, lr_min = 1.5e-3, 1.5e-4
    opt = torch.optim.AdamW(model.parameters(), lr=lr_max, betas=(0.9, 0.95), weight_decay=0.1, fused=torch.cuda.is_available())
    scaler = torch.amp.GradScaler("cuda", enabled=USE_SCALER)

    def lr_at(step: int) -> float:
        warm = 200
        if step < warm:
            return lr_max * (step / warm)
        frac = (step - warm) / max(1, TOTAL_STEPS - warm)
        return lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * frac))

    n_blocks = len(train_mm); curve = []
    vram = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3) if torch.cuda.is_available() else 24.0
    mb = 32 if vram >= 20.0 else 16; ga = BATCH_SIZE // mb
    t0 = time.perf_counter()
    model.train()
    for step in range(1, TOTAL_STEPS + 1):
        lr = lr_at(step)
        for pg in opt.param_groups:
            pg["lr"] = lr
        b0 = ((step - 1) * BATCH_SIZE) % (n_blocks - BATCH_SIZE)
        opt.zero_grad(set_to_none=True)
        for gi in range(ga):
            sl = train_mm[b0 + gi * mb : b0 + (gi + 1) * mb]
            batch = torch.from_numpy(sl.astype(np.int64)).to(DEVICE, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=AMP_DTYPE):
                logits = model(batch[:, :-1])
                loss = F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), batch[:, 1:].reshape(-1)) / ga
            scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt); scaler.update()

        if (step % EVAL_EVERY_STEPS == 0) or (step == TOTAL_STEPS):
            toks_seen = step * TOK_PER_STEP
            tok_s = toks_seen / max(1e-3, time.perf_counter() - t0)
            ev = evaluate_model(model, fw_val, code_val, seq_len=512)
            curve.append({"tokens_m": round(toks_seen / 1e6, 1), "tok_s": round(tok_s, 0), **ev})
            log(f"  [{arm}] @{toks_seen/1e6:5.1f}M | FW={ev['fw']['ppl']:6.2f} | Code={ev['code']['ppl']:5.2f} | "
                f"FarCopy={ev['fw']['far_copy_acc_pct']}%/{ev['code']['far_copy_acc_pct']}% | {tok_s/1000:.1f}k tok/s")
            model.train()

    wall_sec = round(time.perf_counter() - t0, 1)
    ev_512 = evaluate_model(model, fw_val, code_val, seq_len=512)
    ev_1024 = evaluate_model(model, fw_val_1k, code_val, seq_len=1024)
    log(f"  [{arm} FINAL] L512 FW={ev_512['fw']['ppl']} Code={ev_512['code']['ppl']} "
        f"FarCopy={ev_512['fw']['far_copy_acc_pct']}%/{ev_512['code']['far_copy_acc_pct']}% | "
        f"L1024 FW={ev_1024['fw']['ppl']} Code_FarCopy(>128)={ev_1024['code']['far_copy_acc_pct']}% ({wall_sec}s)")
    res = {"params_m": round(n_params / 1e6, 2), "wall_sec": wall_sec, "curve": curve, "final_L512": ev_512, "final_L1024": ev_1024}
    del model, opt, scaler
    gc.collect(); torch.cuda.empty_cache()
    return res


def main():
    t_all = time.perf_counter()
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    log(f"GPU: {gpu_name} | dtype={AMP_DTYPE} | 15M SURGICAL RECALL ABLATION (F3 A4+ReLU2+SubLN)")

    _, train_bin, val_fw_bin, val_code_bin, val_fw_1k_bin = prepare_dataset()
    train_mm = np.memmap(train_bin, dtype=np.uint16, mode="r").reshape(-1, SEQ_LEN)
    fw_val = np.fromfile(val_fw_bin, dtype=np.uint16)
    code_val = np.fromfile(val_code_bin, dtype=np.uint16)
    fw_val_1k = np.fromfile(val_fw_1k_bin, dtype=np.uint16)

    results = json.loads(OUT_PATH.read_text()) if OUT_PATH.exists() else {
        "env": {"gpu": gpu_name, "dtype": str(AMP_DTYPE)},
        "baselines_F3": {
            "FullSoftAttn_A4_ReLU2": {"fw_512": 46.05, "fw_1024": 45.04, "code": 12.81, "far_copy": [29.12, 56.70]},
            "GDN32_CopyBoost_A4_ReLU2": {"fw_512": 46.94, "fw_1024": 43.25, "code": 14.85, "far_copy": [27.44, 51.31]},
            "Hybrid3to1_GDN32_TCAM_A4_ReLU2": {"fw_512": 45.94, "fw_1024": 42.47, "code": 13.99, "far_copy": [27.70, 52.33]},
        },
        "arms": {},
    }

    for arm in [
        "R1_2xHeads_12H_IsoState",
        "R2_2xKeyDim128_Householder",
        "R3_2Way_CopyBoost_SkipBi",
        "R4_TernaryTCAM_Rarity_K16",
        "R5_AllRecall_Combined",
    ]:
        if arm in results["arms"]:
            continue
        results["arms"][arm] = train_arm(arm, train_mm, fw_val, code_val, fw_val_1k)
        OUT_PATH.write_text(json.dumps(results, indent=2))

    results["total_wall_sec"] = round(time.perf_counter() - t_all, 1)
    OUT_PATH.write_text(json.dumps(results, indent=2))
    log(f"\n=== ALL 5 RECALL ABLATION ARMS DONE in {results['total_wall_sec']}s! Saved to {OUT_PATH} ===")


if __name__ == "__main__":
    main()
