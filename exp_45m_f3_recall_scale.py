#!/usr/bin/env python3
"""45M F3 Scaling & Long-Range Recall Shootout (8L d=576 9H V=16384 L=1024, 240M tok/arm).

Scales our locked-in 100% zero-multiplier F3 (W1.58 x A4 INT4 + ReLU^2 + SubLN) architecture
3.3x larger (exact SmolLM2-135M width d=576), 2x longer context (L=1024, L=2048 extrap),
2x larger vocab (V=16,384), and 2x more tokens (240M) with 4 long-range recall upgrades:
  1. 2x Wider GDN Key State (d_k=128, d_v=64, M=32 fixed sparse ternary -> 75% clock-gated sparsity!):
     Doubles associative memory rank (64 -> 128) at IDENTICAL active compute (32 cols/tok), 0 mults!
  2. Householder Negative Eigenvalues (beta in {0.125, 0.25, 0.5, 1.0, 1.5, 2.0} -> shift/add, 0 mults!)
  3. 3:1 True Ternary TCAM_256 (L3 & L7 of 8L): {-1, 0, +1}^64 'don't-care' TCAM tags, Top-K=16,
     W=32 local window, Token-Rarity + Learned Salience Eviction (stop-words evicted first!)
  4. Upgraded S=2048 2-Way LRU Direct-Logit CopyBoost (n={1,2,3,4} x 2 ways -> 8 scalar boosts, 0 mults!)

3 Arms (val logged every 20M tokens to observe full convergence & late-stage slope!):
  1. Hybrid3to1_RecallUp_A4_ReLU2 : Full upgraded 0-mult F3 (W1.58 x A4 + ReLU^2 + SubLN)
  2. FullSoftAttn_A4_ReLU2        : Exact iso-param F3 (W1.58 x A4 + ReLU^2 + SubLN) Full-Attn ceiling
  3. FullSoftAttn_BF16            : Exact BF16 Full-Attn ceiling (measures F3 vs BF16 gap shrinkage!)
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

# =============================================================================
# 45M Scale-Up Hyperparameters (SmolLM2-135M Width d=576, L=1024, V=16384!)
# =============================================================================
VOCAB_SIZE = 16384
SEQ_LEN = 1024
D_MODEL = 576
N_LAYERS = 8
N_HEADS = 9
HEAD_DIM = 64
GDN_DK = 128        # 2x wider key state ("more of the same head" / 2x associative rank!)
GDN_M = 32          # Fixed 32/128 non-zero trits = 75% clock-gated sparsity, ||k||^2 == 32 == 2^5!
D_FF_RELU2 = 2304   # 4 * d_model

TOTAL_TOKENS = 240_000_000
EVAL_EVERY_TOKENS = 20_000_000
BATCH_SIZE = 32     # 32 * 1024 = 32,768 tok/step
TOK_PER_STEP = BATCH_SIZE * SEQ_LEN
TOTAL_STEPS = TOTAL_TOKENS // TOK_PER_STEP       # 7,324 steps
EVAL_EVERY_STEPS = EVAL_EVERY_TOKENS // TOK_PER_STEP  # 610 steps

DEFAULT_DATA = "/content/data_45m_v16k" if Path("/content").exists() else "data_45m_v16k"
DEFAULT_OUT = "/content/exp_45m_f3_recall_scale_results.json" if Path("/content").exists() else "results/exp_45m_f3_recall_scale_results.json"
DATA_DIR = Path(os.environ.get("DATA_DIR", DEFAULT_DATA))
OUT_PATH = Path(os.environ.get("RESULTS_PATH", DEFAULT_OUT))
DATA_DIR.mkdir(parents=True, exist_ok=True)
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)


def log(msg: str):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# =============================================================================
# V=16,384 BPE Tokenizer + Deterministic 245M-Token Memmap (FineWeb 75% + Code 25%)
# =============================================================================
def prepare_dataset():
    tok_file = DATA_DIR / "bpe_16k.json"
    train_bin = DATA_DIR / "train_240m.bin"
    val_fw_bin = DATA_DIR / "val_fw_512k.bin"
    val_code_bin = DATA_DIR / "val_code_256k.bin"
    val_fw_2k_bin = DATA_DIR / "val_fw_2048.bin"

    if all(p.exists() for p in (tok_file, train_bin, val_fw_bin, val_code_bin, val_fw_2k_bin)):
        log(f"Reusing cached V=16384 BPE dataset in {DATA_DIR}")
        return Tokenizer.from_file(str(tok_file)), train_bin, val_fw_bin, val_code_bin, val_fw_2k_bin

    log("Building V=16384 ByteLevel BPE tokenizer + 245M-token FineWeb-Edu (75%) + Code (25%) memmap...")
    fw_ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
    code_ds = load_dataset("codeparrot/codeparrot-clean-valid", split="train", streaming=True)

    if not tok_file.exists():
        sample_texts = []
        n_bytes = 0
        fw_it = iter(fw_ds)
        code_it = iter(code_ds)
        while n_bytes < 35_000_000:
            for _ in range(3):
                ex = next(fw_it)
                t = ex.get("text", "")
                if len(t) > 100:
                    sample_texts.append(t)
                    n_bytes += len(t)
            try:
                ex = next(code_it)
                t = ex.get("content", "")
                if len(t) > 100:
                    sample_texts.append(t)
                    n_bytes += len(t)
            except StopIteration:
                code_it = iter(code_ds)
        tok = Tokenizer(models.BPE(unk_token="<unk>"))
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(vocab_size=VOCAB_SIZE, min_frequency=2, special_tokens=["<eos>", "<unk>"])
        tok.train_from_iterator(sample_texts, trainer=trainer)
        tok.save(str(tok_file))
        log(f"Trained & saved V={tok.get_vocab_size()} BPE tokenizer ({len(sample_texts)} docs)")
    else:
        tok = Tokenizer.from_file(str(tok_file))

    eos_id = tok.token_to_id("<eos>")

    def stream_tokens(ds_iter, col: str, target_toks: int, skip_docs: int = 0) -> np.ndarray:
        out = np.empty(target_toks, dtype=np.uint16)
        pos = 0
        batch_txt = []
        seen = 0
        for ex in ds_iter:
            seen += 1
            if seen <= skip_docs:
                continue
            t = ex.get(col, "")
            if len(t) < 120:
                continue
            batch_txt.append(t)
            if len(batch_txt) >= 256:
                encs = tok.encode_batch(batch_txt)
                batch_txt.clear()
                for e in encs:
                    ids = e.ids
                    n = len(ids) + 1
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

    fw_val_toks = stream_tokens(iter(fw_ds), "text", 512 * 1024 + 256 * 1024, skip_docs=0)
    fw_val_toks[: 512 * 1024].tofile(val_fw_bin)
    fw_val_toks[512 * 1024 : 512 * 1024 + 256 * 1024].tofile(val_fw_2k_bin)

    code_val_toks = stream_tokens(iter(code_ds), "content", 256 * 1024, skip_docs=0)
    code_val_toks.tofile(val_code_bin)

    log("Tokenizing 184M FineWeb-Edu + 62M Code training tokens...")
    fw_tr = stream_tokens(iter(fw_ds), "text", 184_000_000, skip_docs=3000)
    code_tr = stream_tokens(iter(code_ds), "content", 62_000_000, skip_docs=400)
    if len(code_tr) < 62_000_000:
        reps = (62_000_000 // len(code_tr)) + 1
        code_tr = np.tile(code_tr, reps)[:62_000_000]

    n_fw_blk = len(fw_tr) // SEQ_LEN
    n_cd_blk = len(code_tr) // SEQ_LEN
    blocks = np.concatenate([
        fw_tr[: n_fw_blk * SEQ_LEN].reshape(n_fw_blk, SEQ_LEN),
        code_tr[: n_cd_blk * SEQ_LEN].reshape(n_cd_blk, SEQ_LEN),
    ], axis=0)
    rng = np.random.default_rng(20261203)
    rng.shuffle(blocks)
    blocks.tofile(train_bin)
    log(f"Saved dataset: train={len(blocks)} blocks ({blocks.size/1e6:.1f}M tok @ L={SEQ_LEN})")
    return tok, train_bin, val_fw_bin, val_code_bin, val_fw_2k_bin


# =============================================================================
# Core Unified F3 Silicon Primitives: W1.58 x A4 (INT4 [-7,+7]) + ReLU^2 + SubLN
# =============================================================================
class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)).to(x.dtype) * self.weight


class BitLinearA4(nn.Linear):
    """Exact W1.58 Ternary {-1, 0, +1} x Symmetric Per-Token A4 (INT4, [-7, +7])."""
    def __init__(self, in_features: int, out_features: int, bias: bool = False, act_bits: int = 4):
        super().__init__(in_features, out_features, bias=bias)
        self.act_bits = act_bits
        self.qmax = float((1 << (act_bits - 1)) - 1)
        self.last_act_zero_pct = None

    def quant_weight(self):
        gamma = self.weight.abs().mean(dim=-1, keepdim=True).clamp_min(1e-4)
        w_q = torch.clamp(torch.round(self.weight / gamma), -1.0, 1.0)
        return w_q, gamma

    def quant_act(self, x: torch.Tensor) -> torch.Tensor:
        scale = x.abs().amax(dim=-1, keepdim=True).clamp_min(1e-4) / self.qmax
        q_int = torch.clamp(torch.round(x / scale), -self.qmax, self.qmax)
        if not self.training:
            self.last_act_zero_pct = float((q_int == 0).float().mean().item() * 100.0)
        x_q = q_int * scale
        return x + (x_q - x).detach()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_q = self.quant_act(x)
        w_q, gamma = self.quant_weight()
        w_eff = self.weight + (w_q * gamma - self.weight).detach()
        return F.linear(x_q, w_eff, self.bias)


def make_linear(in_f: int, out_f: int, bias: bool = False, use_a4: bool = True):
    return BitLinearA4(in_f, out_f, bias=bias) if use_a4 else nn.Linear(in_f, out_f, bias=bias)


def precompute_rope(max_len: int, head_dim: int, device, base: float = 10000.0):
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    t = torch.arange(max_len, device=device, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos(), emb.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    L = x.shape[2]
    c = cos[:L][None, None, :, :].to(x.dtype)
    s = sin[:L][None, None, :, :].to(x.dtype)
    x1, x2 = x.chunk(2, dim=-1)
    return x * c + torch.cat([-x2, x1], dim=-1) * s


def ste_int_quant(x: torch.Tensor, bits: int = 4, dim=-1) -> torch.Tensor:
    qmax = float((1 << (bits - 1)) - 1)
    sc = x.abs().amax(dim=dim, keepdim=True).clamp_min(1e-4) / qmax
    xq = torch.clamp(torch.round(x / sc), -qmax, qmax) * sc
    return x + (xq - x).detach()


def ste_sparse_ternary_fixed_m(x: torch.Tensor, m: int = 32) -> torch.Tensor:
    """Fixed-M=32 out of d_k=128 (75% zero clock-gated!) Ternary q,k in {-1, 0, +1}, ||k||^2 == 32 == 2^5!"""
    xf = x.float()
    _, top_idx = xf.abs().topk(m, dim=-1, sorted=False)
    mask = torch.zeros_like(xf, dtype=torch.bool).scatter_(-1, top_idx, True)
    signs = torch.where(xf >= 0, 1.0, -1.0)
    t_hard = torch.where(mask, signs, torch.zeros_like(xf))
    hard_unit = t_hard * (1.0 / math.sqrt(float(m)))
    soft_unit = F.normalize(xf, dim=-1, eps=1e-6)
    return hard_unit + (soft_unit - soft_unit.detach())


def ste_ternary_tcam(x: torch.Tensor) -> torch.Tensor:
    """True Ternary TCAM tag in {-1, 0, +1}^64 ('0' = hardware don't-care bit, 0 dyn mults!)."""
    xf = x.float()
    gamma = xf.abs().mean(dim=-1, keepdim=True).clamp_min(1e-4)
    t_hard = torch.clamp(torch.round(xf / gamma), -1.0, 1.0)
    t_soft = torch.tanh(xf / gamma)
    return (t_hard + (t_soft - t_soft.detach())).to(x.dtype)


def ste_po2_decay(g_logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    g_soft = torch.sigmoid(g_logits.float()).clamp(1e-4, 1.0 - 1e-4)
    one_minus_g = (1.0 - g_soft).clamp(min=2.0 ** -8, max=0.5)
    e = torch.clamp(torch.round(-torch.log2(one_minus_g)), 1.0, 8.0)
    g_hard = 1.0 - torch.pow(2.0, -e)
    g = g_hard + (g_soft - g_soft.detach())
    return g, torch.log(g.clamp_min(1e-5))


def ste_householder_beta(b_logits: torch.Tensor) -> torch.Tensor:
    """Householder shift-only write rate beta in {0.125, 0.25, 0.5, 1.0, 1.5, 2.0} (0 dyn mults!).

    Allows negative eigenvalues (I - beta k k^T in [-1, +1]) for state sign-flips & code tracking!
    """
    b_soft = 2.0 * torch.sigmoid(b_logits.float()).clamp(1e-4, 1.0 - 1e-4)
    levels = torch.tensor([0.125, 0.25, 0.5, 1.0, 1.5, 2.0], device=b_logits.device, dtype=torch.float32)
    idx = (b_soft.unsqueeze(-1) - levels).abs().argmin(dim=-1)
    b_hard = levels[idx]
    return b_hard + (b_soft - b_soft.detach())


def ste_po2_output_gate(x: torch.Tensor) -> torch.Tensor:
    g_soft = torch.sigmoid(x.float())
    g_hard = torch.where(
        g_soft < 0.125, torch.zeros_like(g_soft),
        torch.where(g_soft < 0.375, torch.full_like(g_soft, 0.25),
        torch.where(g_soft < 0.75, torch.full_like(g_soft, 0.5), torch.ones_like(g_soft)))
    )
    return (g_hard + (g_soft - g_soft.detach())).to(x.dtype)


# =============================================================================
# Hardware-Native Chunkwise GatedDeltaNet (d_k=128, d_v=64, INT8 S_t!)
# =============================================================================
def gated_deltanet_chunkwise_hw(q, k, v, log_g, beta, chunk_size: int = 32, quant_state_bits: int = 8):
    B, H, L, dk = q.shape
    dv = v.shape[-1]
    orig_dtype = q.dtype
    pad = (chunk_size - (L % chunk_size)) % chunk_size
    if pad > 0:
        q = F.pad(q, (0, 0, 0, pad))
        k = F.pad(k, (0, 0, 0, pad))
        v = F.pad(v, (0, 0, 0, pad))
        log_g = F.pad(log_g, (0, pad), value=0.0)
        beta = F.pad(beta, (0, pad), value=0.0)
    Lp = q.shape[2]
    N = Lp // chunk_size
    C = chunk_size

    q_c = q.float().reshape(B, H, N, C, dk)
    k_c = k.float().reshape(B, H, N, C, dk)
    v_c = v.float().reshape(B, H, N, C, dv)
    lg_c = log_g.float().reshape(B, H, N, C)
    beta_c = beta.float().reshape(B, H, N, C)

    cum_lg = torch.cumsum(lg_c, dim=-1)
    gamma = torch.exp(cum_lg)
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
    q_gamma = q_c * gamma.unsqueeze(-1)
    gamma_last = gamma[..., -1]
    k_to_end = k_c * torch.exp((cum_lg[..., -1:] - cum_lg).clamp(min=-30.0, max=0.0)).unsqueeze(-1)

    S = torch.zeros(B, H, dv, dk, device=q.device, dtype=torch.float32)
    ys = []
    for ci in range(N):
        ST = S.transpose(-1, -2)
        U_c = U_tilde[:, :, ci] - torch.matmul(W[:, :, ci], ST)
        Y_c = torch.matmul(q_gamma[:, :, ci], ST) + torch.matmul(qk_d[:, :, ci], U_c)
        ys.append(Y_c)
        S = S * gamma_last[:, :, ci, None, None] + torch.matmul(U_c.transpose(-1, -2), k_to_end[:, :, ci])
        if quant_state_bits > 0:
            S = ste_int_quant(S, bits=quant_state_bits, dim=(-2, -1))
    return torch.cat(ys, dim=2)[:, :, :L, :].to(orig_dtype)


@torch.inference_mode()
def gated_deltanet_step_exact_int8(q, k, v, g, beta, state_bits: int = 8):
    B, H, L, dk = q.shape
    dv = v.shape[-1]
    qmax = float((1 << (state_bits - 1)) - 1)
    S = torch.zeros(B, H, dv, dk, device=q.device, dtype=torch.float32)
    outs = []
    for t in range(L):
        gt = g[:, :, t].float()[..., None, None]
        bt = beta[:, :, t].float()[..., None]
        kt = k[:, :, t].float()
        vt = v[:, :, t].float()
        qt = q[:, :, t].float()
        S_dec = S * gt
        pred = torch.einsum("bhvk,bhk->bhv", S_dec, kt)
        u = bt * (vt - pred)
        S = S_dec + torch.einsum("bhv,bhk->bhvk", u, kt)
        if state_bits > 0:
            sc = S.abs().amax(dim=(-2, -1), keepdim=True).clamp_min(1e-4) / qmax
            S = torch.clamp(torch.round(S / sc), -qmax, qmax) * sc
        outs.append(torch.einsum("bhvk,bhk->bhv", S, qt))
    return torch.stack(outs, dim=2).to(q.dtype)


# =============================================================================
# Upgraded Exact-ID Layerwise CopyCache (S=1024) + 2-Way Direct-Logit CopyBoost (S=2048!)
# =============================================================================
class ExactTokenIDCopyCacheA4(nn.Module):
    def __init__(self, d_model: int, d_copy: int = 64, n_slots: int = 1024):
        super().__init__()
        self.d_copy = d_copy
        self.mask = n_slots - 1
        self.v_proj = BitLinearA4(d_model, d_copy, bias=False)
        self.subln = RMSNorm(2 * d_copy)
        self.o_proj = BitLinearA4(2 * d_copy, d_model, bias=False)

    def _lookup_1r1w(self, key_hash: torch.Tensor, key_tag: torch.Tensor, v: torch.Tensor, min_s: int):
        B, L = key_hash.shape
        s_idx = torch.arange(L, device=key_hash.device, dtype=torch.int32)
        valid_write = (s_idx[None, :] <= (s_idx[:, None] - 2)) & (s_idx[None, :] >= min_s)
        same_slot = (key_hash.unsqueeze(-1) == key_hash.unsqueeze(-2)) & valid_write.unsqueeze(0)
        weighted = same_slot.to(torch.int32) * (s_idx[None, None, :] + 1)
        max_w, last_s = weighted.max(dim=-1)
        stored_tag = key_tag.gather(1, last_s.long())
        hit = (max_w > 0) & (stored_tag == key_tag)
        val_pos = (last_s.long() + 1).clamp(max=L - 1)
        gathered = v.gather(1, val_pos.unsqueeze(-1).expand(-1, -1, self.d_copy))
        return torch.where(hit.unsqueeze(-1), gathered, torch.zeros_like(gathered))

    def forward(self, x: torch.Tensor, input_ids: torch.Tensor):
        v = ste_int_quant(self.v_proj(x), bits=4, dim=-1)
        id_cur = input_ids.to(torch.int32)
        id_prev = torch.zeros_like(id_cur); id_prev[:, 1:] = id_cur[:, :-1]
        uni_hash = id_cur & self.mask
        bi_tag = (id_prev << 14) | id_cur
        bi_hash = ((id_prev ^ (id_prev >> 5) ^ (id_prev << 3)) ^ id_cur) & self.mask
        u_out = self._lookup_1r1w(uni_hash, id_cur, v, min_s=0)
        b_out = self._lookup_1r1w(bi_hash, bi_tag, v, min_s=1)
        return self.o_proj(self.subln(torch.cat([u_out, b_out], dim=-1)))


class DirectLogitCopyBoost2Way(nn.Module):
    """Upgraded S=2048 2-Way LRU Direct-Logit CopyBoost (n={1,2,3,4} x 2 ways -> 8 scalar boosts!).

    Eliminates L=1024-2048 hash collisions & stores BOTH the most recent AND 2nd most recent
    continuations for every repeated n-gram (e.g., self.x vs self.y). ~80 KB SRAM total, 0 mults!
    """
    def __init__(self, d_model: int, n_slots: int = 2048):
        super().__init__()
        self.mask = n_slots - 1
        self.gate_proj = BitLinearA4(d_model, 8, bias=True)
        nn.init.zeros_(self.gate_proj.weight)
        nn.init.constant_(self.gate_proj.bias, -1.0)
        self.last_stats = None

    def _lookup_2way(self, key_hash: torch.Tensor, key_tag: torch.Tensor, input_ids: torch.Tensor, min_s: int):
        B, L = key_hash.shape
        s_idx = torch.arange(L, device=key_hash.device, dtype=torch.int32)
        valid_write = (s_idx[None, :] <= (s_idx[:, None] - 2)) & (s_idx[None, :] >= min_s)
        same_slot = (key_hash.unsqueeze(-1) == key_hash.unsqueeze(-2)) & valid_write.unsqueeze(0)
        weighted = same_slot.to(torch.int32) * (s_idx[None, None, :] + 1)
        top2_w, top2_s = weighted.topk(k=2, dim=-1)  # [B, L, 2] -> exact 2-way LRU!
        s0, s1 = top2_s[..., 0].long(), top2_s[..., 1].long()
        hit0 = (top2_w[..., 0] > 0) & (key_tag.gather(1, s0) == key_tag)
        hit1 = (top2_w[..., 1] > 0) & (key_tag.gather(1, s1) == key_tag)
        c0 = input_ids.gather(1, (s0 + 1).clamp(max=L - 1))
        c1 = input_ids.gather(1, (s1 + 1).clamp(max=L - 1))
        return c0, hit0, c1, hit1

    def forward(self, h_final: torch.Tensor, input_ids: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
        B, L, _ = h_final.shape
        t0 = input_ids.to(torch.int64)
        t1 = F.pad(t0[:, :-1], (1, 0), value=0)
        t2 = F.pad(t0[:, :-2], (2, 0), value=0)
        t3 = F.pad(t0[:, :-3], (3, 0), value=0)

        tag1 = t0
        tag2 = (t1 << 14) | t0
        tag3 = (t2 << 28) | tag2
        tag4 = (t3 << 42) | tag3

        h1 = (t0 & self.mask).to(torch.int32)
        h2 = (((t1 ^ (t1 >> 5) ^ (t1 << 3)) ^ t0) & self.mask).to(torch.int32)
        h3 = (((t2 << 5) ^ (t1 << 2) ^ (t1 >> 4) ^ t0) & self.mask).to(torch.int32)
        h4 = (((t3 << 7) ^ (t2 << 4) ^ (t1 << 2) ^ (t2 >> 3) ^ t0) & self.mask).to(torch.int32)

        gates = F.softplus(self.gate_proj(h_final).float())  # [B, L, 8]
        out_logits = logits.float()
        hits_pct = {}
        for gi, (kh, kt, ms, name) in enumerate([
            (h1, tag1, 0, "n1"), (h2, tag2, 1, "n2"), (h3, tag3, 2, "n3"), (h4, tag4, 3, "n4")
        ]):
            c0, hit0, c1, hit1 = self._lookup_2way(kh, kt, input_ids, min_s=ms)
            b0 = torch.where(hit0, gates[..., 2 * gi], torch.zeros_like(gates[..., 0]))
            b1 = torch.where(hit1, gates[..., 2 * gi + 1], torch.zeros_like(gates[..., 0]))
            out_logits = out_logits.scatter_add(-1, c0.unsqueeze(-1), b0.unsqueeze(-1))
            out_logits = out_logits.scatter_add(-1, c1.unsqueeze(-1), b1.unsqueeze(-1))
            if not self.training:
                hits_pct[f"{name}_w0"] = round(float(hit0[:, 4:].float().mean().item() * 100.0), 1) if L > 4 else 0.0
                hits_pct[f"{name}_w1"] = round(float(hit1[:, 4:].float().mean().item() * 100.0), 1) if L > 4 else 0.0
        if not self.training:
            self.last_stats = hits_pct
        return out_logits.to(logits.dtype)


# =============================================================================
# Attention Modules (Upgraded 2x-Key GDN128 + True Ternary TCAM_256 + FullAttn)
# =============================================================================
class FullSoftAttention45M(nn.Module):
    def __init__(self, d_model: int, n_heads: int, head_dim: int, use_a4: bool = True):
        super().__init__()
        self.n_heads, self.head_dim = n_heads, head_dim
        self.q_proj = make_linear(d_model, n_heads * head_dim, bias=False, use_a4=use_a4)
        self.k_proj = make_linear(d_model, n_heads * head_dim, bias=False, use_a4=use_a4)
        self.v_proj = make_linear(d_model, n_heads * head_dim, bias=False, use_a4=use_a4)
        self.q_norm = RMSNorm(head_dim)
        self.k_norm = RMSNorm(head_dim)
        self.o_subln = RMSNorm(n_heads * head_dim)
        self.o_proj = make_linear(n_heads * head_dim, d_model, bias=False, use_a4=use_a4)

    def forward(self, x: torch.Tensor, input_ids: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, exact_int8_step: bool = False):
        B, L, _ = x.shape
        q = apply_rope(self.q_norm(self.q_proj(x).view(B, L, self.n_heads, self.head_dim)).transpose(1, 2), cos, sin)
        k = apply_rope(self.k_norm(self.k_proj(x).view(B, L, self.n_heads, self.head_dim)).transpose(1, 2), cos, sin)
        v = self.v_proj(x).view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o_proj(self.o_subln(y.transpose(1, 2).reshape(B, L, self.n_heads * self.head_dim)))


class ZeroMultGDN128M32_A4(nn.Module):
    """Upgraded 2x-Key-State Zero-Mult GDN (d_k=128, d_v=64, M=32 75%-sparse, Householder beta<=2, INT8 S_t)!"""
    def __init__(self, d_model: int, n_heads: int, d_k: int = 128, d_v: int = 64, m: int = 32, conv_k: int = 4):
        super().__init__()
        self.n_heads, self.d_k, self.d_v, self.m = n_heads, d_k, d_v, m
        self.qk_dim = n_heads * d_k
        self.v_dim = n_heads * d_v
        self.state_bits = 8

        self.qkv_proj = BitLinearA4(d_model, 2 * self.qk_dim + self.v_dim, bias=False)
        self.short_conv = nn.Conv1d(
            2 * self.qk_dim + self.v_dim, 2 * self.qk_dim + self.v_dim, conv_k,
            padding=conv_k - 1, groups=2 * self.qk_dim + self.v_dim,
        )
        self.g_proj = BitLinearA4(d_model, n_heads, bias=True)
        self.beta_proj = BitLinearA4(d_model, n_heads, bias=True)
        self.o_gate = BitLinearA4(d_model, self.v_dim, bias=False)
        self.o_norm = RMSNorm(d_v)
        self.o_subln = RMSNorm(self.v_dim)
        self.o_proj = BitLinearA4(self.v_dim, d_model, bias=False)
        self.copy_cache = ExactTokenIDCopyCacheA4(d_model, d_copy=64, n_slots=1024)

        with torch.no_grad():
            horizons = torch.exp(torch.linspace(math.log(4.0), math.log(512.0), n_heads))
            g_init = 1.0 - 1.0 / horizons
            self.g_proj.bias.copy_(torch.log(g_init / (1.0 - g_init)))
            self.beta_proj.bias.fill_(-0.8)

    def forward(self, x: torch.Tensor, input_ids: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, exact_int8_step: bool = False):
        B, L, _ = x.shape
        qkv = F.relu(self.short_conv(self.qkv_proj(x).transpose(1, 2))[..., :L].transpose(1, 2))
        q, k, v = torch.split(qkv, [self.qk_dim, self.qk_dim, self.v_dim], dim=-1)
        q = ste_sparse_ternary_fixed_m(q.view(B, L, self.n_heads, self.d_k).permute(0, 2, 1, 3), m=self.m)
        k = ste_sparse_ternary_fixed_m(k.view(B, L, self.n_heads, self.d_k).permute(0, 2, 1, 3), m=self.m)
        v = ste_int_quant(v.view(B, L, self.n_heads, self.d_v).permute(0, 2, 1, 3), bits=4, dim=-1)

        g_lin, log_g = ste_po2_decay(self.g_proj(x).permute(0, 2, 1))
        beta = ste_householder_beta(self.beta_proj(x).permute(0, 2, 1))

        if exact_int8_step:
            y = gated_deltanet_step_exact_int8(q, k, v, g_lin, beta, state_bits=8)
        else:
            y = gated_deltanet_chunkwise_hw(q, k, v, log_g, beta, chunk_size=32, quant_state_bits=8)

        y = self.o_norm(y).permute(0, 2, 1, 3).reshape(B, L, self.v_dim).to(x.dtype)
        y = y * ste_po2_output_gate(self.o_gate(x))
        return self.o_proj(self.o_subln(y)) + self.copy_cache(x, input_ids)


class TrueTernaryTCAM256_A4(nn.Module):
    """True Ternary TCAM_256 ({-1,0,+1}^64 'don't-care' tags, Top-16, W=32 local, Rarity+Salience Eviction!)."""
    def __init__(self, d_model: int, n_heads: int, head_dim: int, n_slots: int = 256, top_k: int = 16, local_w: int = 32, n_bos: int = 2):
        super().__init__()
        self.n_heads, self.head_dim = n_heads, head_dim
        self.n_slots, self.top_k, self.local_w, self.n_bos = n_slots, top_k, local_w, n_bos
        self.q_proj = BitLinearA4(d_model, n_heads * head_dim, bias=False)
        self.k_proj = BitLinearA4(d_model, n_heads * head_dim, bias=False)
        self.v_proj = BitLinearA4(d_model, n_heads * head_dim, bias=False)
        self.q_norm = RMSNorm(head_dim)
        self.k_norm = RMSNorm(head_dim)
        self.evict_gate = BitLinearA4(d_model, n_heads, bias=True)
        nn.init.zeros_(self.evict_gate.weight); nn.init.zeros_(self.evict_gate.bias)
        self.tcam_scale = nn.Parameter(torch.full((1, n_heads, 1, 1), 1.0 / math.sqrt(head_dim)))
        self.rel_bias = nn.Parameter(torch.zeros(1, n_heads, local_w))
        self.o_subln = RMSNorm(n_heads * head_dim)
        self.o_proj = BitLinearA4(n_heads * head_dim, d_model, bias=False)

    def forward(self, x: torch.Tensor, input_ids: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, exact_int8_step: bool = False):
        B, L, _ = x.shape
        # True Ternary {-1, 0, +1}^64 TCAM tags (0 = hardware don't-care, 0 dynamic mults!)
        q = ste_ternary_tcam(self.q_norm(self.q_proj(x).view(B, L, self.n_heads, self.head_dim)).transpose(1, 2))
        k = ste_ternary_tcam(self.k_norm(self.k_proj(x).view(B, L, self.n_heads, self.head_dim)).transpose(1, 2))
        v = ste_int_quant(self.v_proj(x).view(B, L, self.n_heads, self.head_dim).transpose(1, 2), bits=4, dim=-1)

        wg = 0.05 + 0.90 * torch.sigmoid(self.evict_gate(x).transpose(1, 2))  # [B, H, L]
        # BPE token rarity prior: higher token_id = rarer entity/identifier/passkey -> survives eviction!
        rarity = (input_ids.float() / float(VOCAB_SIZE)).unsqueeze(1)  # [B, 1, L]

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
            masked_prio = torch.where(strict_past[None, None], prio, torch.full_like(prio, -1e9))
            _, top_s = torch.topk(masked_prio, k=self.n_slots, dim=-1, sorted=False)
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


# =============================================================================
# 45M F3 Backbone (8L d=576 9H, ReLU^2 + SubLN)
# =============================================================================
class ReLU2FFN(nn.Module):
    def __init__(self, d_model: int, d_ff: int, use_a4: bool = True):
        super().__init__()
        self.w_up = make_linear(d_model, d_ff, bias=False, use_a4=use_a4)
        self.subln = RMSNorm(d_ff)
        self.w_down = make_linear(d_ff, d_model, bias=False, use_a4=use_a4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.w_up(x))
        return self.w_down(self.subln(h * h))


class Block45M(nn.Module):
    def __init__(self, attn_mod: nn.Module, use_a4: bool = True):
        super().__init__()
        self.n1 = RMSNorm(D_MODEL)
        self.attn = attn_mod
        self.n2 = RMSNorm(D_MODEL)
        self.ff = ReLU2FFN(D_MODEL, D_FF_RELU2, use_a4=use_a4)

    def forward(self, x: torch.Tensor, input_ids: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, exact_int8_step: bool = False):
        x = x + self.attn(self.n1(x), input_ids, cos, sin, exact_int8_step=exact_int8_step)
        x = x + self.ff(self.n2(x))
        return x


class SubwordLM45M(nn.Module):
    def __init__(self, arm: str):
        super().__init__()
        self.arm = arm
        use_a4 = "A4" in arm
        self.emb = nn.Embedding(VOCAB_SIZE, D_MODEL)
        blocks = []
        for li in range(N_LAYERS):
            if arm == "Hybrid3to1_RecallUp_A4_ReLU2":
                # Exact 3:1 cadence across 8 layers: L3 & L7 = True Ternary TCAM_256; L0,1,2,4,5,6 = GDN128_M32!
                a = TrueTernaryTCAM256_A4(D_MODEL, N_HEADS, HEAD_DIM) if li in (3, 7) else ZeroMultGDN128M32_A4(D_MODEL, N_HEADS, d_k=GDN_DK, d_v=HEAD_DIM, m=GDN_M)
            elif arm == "FullSoftAttn_A4_ReLU2":
                a = FullSoftAttention45M(D_MODEL, N_HEADS, HEAD_DIM, use_a4=True)
            elif arm == "FullSoftAttn_BF16":
                a = FullSoftAttention45M(D_MODEL, N_HEADS, HEAD_DIM, use_a4=False)
            else:
                raise ValueError(arm)
            blocks.append(Block45M(a, use_a4=use_a4))
        self.blocks = nn.ModuleList(blocks)
        self.norm = RMSNorm(D_MODEL)
        self.head = make_linear(D_MODEL, VOCAB_SIZE, bias=False, use_a4=use_a4)
        if not use_a4:
            self.head.weight = self.emb.weight
        self.direct_copy = DirectLogitCopyBoost2Way(D_MODEL, n_slots=2048) if (arm == "Hybrid3to1_RecallUp_A4_ReLU2") else None
        cos, sin = precompute_rope(4096, HEAD_DIM, device="cpu")
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m):
        if isinstance(m, (nn.Linear, BitLinearA4)):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def forward(self, idx: torch.Tensor, exact_int8_step: bool = False):
        h = self.emb(idx)
        for blk in self.blocks:
            h = blk(h, idx, self.rope_cos, self.rope_sin, exact_int8_step=exact_int8_step)
        hn = self.norm(h)
        logits = self.head(hn)
        if self.direct_copy is not None:
            logits = self.direct_copy(hn, idx, logits)
        return logits

    def hw_sparsity_stats(self):
        tot = zeros = 0
        for m in self.modules():
            if isinstance(m, BitLinearA4):
                wq, _ = m.quant_weight()
                tot += wq.numel()
                zeros += int((wq == 0).sum().item())
        ffn_z = [b.ff.w_down.last_act_zero_pct for b in self.blocks if isinstance(b.ff.w_down, BitLinearA4) and b.ff.w_down.last_act_zero_pct is not None]
        return {
            "w_zero_pct": round(100.0 * zeros / max(1, tot), 1) if tot else 0.0,
            "ffn_a4_zero_pct": round(float(np.mean(ffn_z)), 1) if ffn_z else None,
        }


# =============================================================================
# Evaluation: L=1024 FineWeb + Code + Far-Copy (dist>128) + L=2048 Extrap
# =============================================================================
@torch.inference_mode()
def evaluate_model(model: SubwordLM45M, fw_val: np.ndarray, code_val: np.ndarray,
                   seq_len: int = SEQ_LEN, exact_int8_step: bool = False, max_blks: int = 128):
    model.eval()
    far_dist = 128 if seq_len <= 1024 else 256

    def eval_domain(arr: np.ndarray):
        n_blk = min(len(arr) // seq_len, max_blks if seq_len == 1024 else 64)
        blks = arr[: n_blk * seq_len].reshape(n_blk, seq_len)
        tot_nll = 0.0; tot_tok = 0
        pos_sum = torch.zeros(seq_len - 1, dtype=torch.float64)
        far_nll = 0.0; far_hit = 0; far_cnt = 0

        bs = 8 if (seq_len == 1024 and not exact_int8_step) else 4
        for i in range(0, n_blk, bs):
            x = torch.from_numpy(blks[i : i + bs].astype(np.int64)).to(DEVICE)
            with torch.amp.autocast("cuda", dtype=AMP_DTYPE):
                logits = model(x[:, :-1], exact_int8_step=exact_int8_step)
            tgt = x[:, 1:]
            loss_tok = F.cross_entropy(logits.float().reshape(-1, VOCAB_SIZE), tgt.reshape(-1), reduction="none").view_as(tgt)
            tot_nll += loss_tok.sum().item()
            tot_tok += loss_tok.numel()
            pos_sum += loss_tok.sum(dim=0).cpu().double()

            preds = logits.argmax(dim=-1)
            x_np = blks[i : i + bs]
            lt_np = loss_tok.cpu().numpy()
            pr_np = preds.cpu().numpy()
            for bi in range(len(x_np)):
                seq = x_np[bi]
                seen_far = set()
                for t in range(far_dist + 16, seq_len):
                    tok_far = int(seq[t - far_dist - 1])
                    if tok_far >= 1024:
                        seen_far.add(tok_far)
                    y_id = int(seq[t])
                    if y_id >= 1024 and (y_id in seen_far):
                        if y_id not in seq[t - far_dist : t]:
                            far_nll += float(lt_np[bi, t - 1])
                            if int(pr_np[bi, t - 1]) == y_id:
                                far_hit += 1
                            far_cnt += 1

        mean_nll = tot_nll / max(1, tot_tok)
        pos_nll = pos_sum / max(1, n_blk)
        return {
            "ppl": round(math.exp(min(20.0, mean_nll)), 3),
            "nll": round(mean_nll, 4),
            "ppl_early": round(math.exp(min(20.0, pos_nll[: seq_len // 8].mean().item())), 3),
            "ppl_late": round(math.exp(min(20.0, pos_nll[seq_len // 2 :].mean().item())), 3),
            "far_copy_ppl": round(math.exp(min(20.0, far_nll / max(1, far_cnt))), 3) if far_cnt else None,
            "far_copy_acc_pct": round(100.0 * far_hit / max(1, far_cnt), 2) if far_cnt else None,
            "far_copy_n": far_cnt,
        }

    fw_r = eval_domain(fw_val)
    cd_r = eval_domain(code_val)
    dc_stats = model.direct_copy.last_stats if (model.direct_copy is not None) else None
    sp_stats = model.hw_sparsity_stats()
    return {"fw": fw_r, "code": cd_r, "direct_copy_stats": dc_stats, "sparsity": sp_stats}


def train_arm(arm: str, train_mm: np.ndarray, fw_val: np.ndarray, code_val: np.ndarray, fw_val_2k: np.ndarray):
    log(f"\n==================== ARM: {arm} ====================")
    torch.manual_seed(42)
    model = SubwordLM45M(arm).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    use_a4 = "A4" in arm
    lr_max = 1.2e-3 if use_a4 else 9.0e-4
    lr_min = lr_max * 0.1

    opt = torch.optim.AdamW(model.parameters(), lr=lr_max, betas=(0.9, 0.95), weight_decay=0.1, fused=torch.cuda.is_available())
    scaler = torch.amp.GradScaler("cuda", enabled=USE_SCALER)

    def lr_at(step: int) -> float:
        warm = 250
        if step < warm:
            return lr_max * (step / warm)
        frac = (step - warm) / max(1, TOTAL_STEPS - warm)
        return lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * frac))

    n_blocks = len(train_mm)
    curve = []
    vram = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3) if torch.cuda.is_available() else 24.0
    mb = 16 if vram >= 35.0 else (8 if vram >= 20.0 else 4)
    ga = BATCH_SIZE // mb
    log(f"  [{arm}] params={n_params/1e6:.2f}M | MB={mb} x GA={ga} = {TOK_PER_STEP:,} tok/step | lr={lr_max}")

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
        scaler.step(opt)
        scaler.update()

        if (step % EVAL_EVERY_STEPS == 0) or (step == TOTAL_STEPS):
            toks_seen = step * TOK_PER_STEP
            tok_s = toks_seen / max(1e-3, time.perf_counter() - t0)
            ev = evaluate_model(model, fw_val, code_val, seq_len=1024)
            curve.append({"tokens_m": round(toks_seen / 1e6, 1), "tok_s": round(tok_s, 0), **ev})
            log(f"  [{arm}] @{toks_seen/1e6:5.1f}M | FW_PPL={ev['fw']['ppl']:6.2f} "
                f"({ev['fw']['ppl_early']:.1f}->{ev['fw']['ppl_late']:.1f}) | Code_PPL={ev['code']['ppl']:5.2f} | "
                f"FarCopy(>128)={ev['fw']['far_copy_acc_pct']}%/{ev['code']['far_copy_acc_pct']}% | "
                f"FFN_A4_0={ev['sparsity']['ffn_a4_zero_pct']} | {tok_s/1000:.1f}k tok/s")
            model.train()

    wall_sec = round(time.perf_counter() - t0, 1)
    ev_1024 = evaluate_model(model, fw_val, code_val, seq_len=1024)
    ev_2048 = evaluate_model(model, fw_val_2k, code_val, seq_len=2048)

    ev_step_int8 = None
    if any(getattr(b.attn, "state_bits", 0) > 0 for b in model.blocks):
        ev_step_int8 = evaluate_model(model, fw_val, code_val, seq_len=1024, exact_int8_step=True, max_blks=16)
        log(f"  [{arm} EXACT PER-TOKEN INT8 S_t CHECK (16 blks)] FW_PPL={ev_step_int8['fw']['ppl']} Code_PPL={ev_step_int8['code']['ppl']}")

    log(f"  [{arm} FINAL] L1024 FW_PPL={ev_1024['fw']['ppl']} Code_PPL={ev_1024['code']['ppl']} "
        f"FarCopy(>128)={ev_1024['fw']['far_copy_acc_pct']}%/{ev_1024['code']['far_copy_acc_pct']}% | "
        f"L2048 FW_PPL={ev_2048['fw']['ppl']} Code_FarCopy(>256)={ev_2048['code']['far_copy_acc_pct']}% | "
        f"sp={ev_1024['sparsity']} | dc={ev_1024['direct_copy_stats']} ({wall_sec}s)")

    res = {
        "params_m": round(n_params / 1e6, 2),
        "wall_sec": wall_sec,
        "curve": curve,
        "final_L1024": ev_1024,
        "final_L2048": ev_2048,
        "exact_per_token_int8_check_16blk": ev_step_int8,
    }
    del model, opt, scaler
    gc.collect(); torch.cuda.empty_cache()
    return res


def main():
    t_all = time.perf_counter()
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    log(f"GPU: {gpu_name} | dtype={AMP_DTYPE} | 45M F3 SCALE-UP | {N_LAYERS}L d={D_MODEL} {N_HEADS}H V={VOCAB_SIZE} L={SEQ_LEN} | {TOTAL_TOKENS/1e6:.0f}M tok/arm")

    _, train_bin, val_fw_bin, val_code_bin, val_fw_2k_bin = prepare_dataset()
    train_mm = np.memmap(train_bin, dtype=np.uint16, mode="r").reshape(-1, SEQ_LEN)
    fw_val = np.fromfile(val_fw_bin, dtype=np.uint16)
    code_val = np.fromfile(val_code_bin, dtype=np.uint16)
    fw_val_2k = np.fromfile(val_fw_2k_bin, dtype=np.uint16)

    if OUT_PATH.exists():
        results = json.loads(OUT_PATH.read_text())
        log(f"Resuming from {OUT_PATH} (completed: {list(results.get('arms', {}).keys())})")
    else:
        results = {
            "env": {"gpu": gpu_name, "dtype": str(AMP_DTYPE), "scale": "45M_8L_d576_V16384_L1024_240Mtok"},
            "arms": {},
        }

    for arm in [
        "Hybrid3to1_RecallUp_A4_ReLU2",
        "FullSoftAttn_A4_ReLU2",
        "FullSoftAttn_BF16",
    ]:
        if arm in results["arms"]:
            continue
        results["arms"][arm] = train_arm(arm, train_mm, fw_val, code_val, fw_val_2k)
        OUT_PATH.write_text(json.dumps(results, indent=2))

    results["total_wall_sec"] = round(time.perf_counter() - t_all, 1)
    OUT_PATH.write_text(json.dumps(results, indent=2))
    log(f"\n=== ALL 3 45M F3 SCALING ARMS DONE in {results['total_wall_sec']}s! Saved to {OUT_PATH} ===")


if __name__ == "__main__":
    main()
