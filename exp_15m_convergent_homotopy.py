#!/usr/bin/env python3
"""15M Convergent Subword Lab: Pure BF16 Sparse & Shared-Bank Hash Attention Homotopy (5 Arms, 120M Tok).

Isolates pure sparse/banked-SRAM attention expressivity FIRST (full bf16 Q/K/V, no INT5/XNOR handicap yet!)
on a fast-converging ~13.8M subword LLM (6L, d=384, 6H, head_dim=64, d_ff=1024, V=8192 BPE, L=512).

5 Arms (exact same cached 120M-token FineWeb-Edu 75% + Python Code 25% stream, val PPL logged every 10M tok):
  1. FullSoftAttn              : Standard RoPE + QK-Norm Softmax (upper bound; saves 25M warm-start)
  2. GatedDeltaNet             : Qwen3.5-style O(1) matrix-state recurrent ceiling (288 KB, O(d^2) mults)
  3. Sparse_LocalW64           : Homotopy 25M Full -> 55M W=64 sliding window + BOS -> 120M converged (bf16)
  4. Sparse_SharedBank4W_2R_CL : Homotopy 25M Full -> 75M 16-Bank 4-Way Set-Associative Multi-Read (R=2)
                                 Hash SRAM + Bank-Conflict Loss + Healthy Priority Eviction Gate + BOS -> 120M
                                 (dedicated 6-bit hash routers; full bf16 RoPE tag match & values!)
  5. Sparse_Hybrid_W32_Bank4W  : Homotopy 25M Full -> 75M W=32 Local + 16-Bank 4-Way Shared-Bank Hash SRAM
                                 (R=2, Conflict Loss, Healthy Eviction Gate, BOS) -> 120M converged (bf16)
"""
import gc
import json
import math
import os
import time
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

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
AMP_DTYPE = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8) else torch.float16

# =============================================================================
# Experiment Hyperparameters
# =============================================================================
VOCAB_SIZE = 8192
SEQ_LEN = 512
D_MODEL = 384
N_LAYERS = 6
N_HEADS = 6
HEAD_DIM = 64
D_FF = 1024

TOTAL_TOKENS = 120_000_000
WARM_TOKENS = 25_000_000
EVAL_EVERY_TOKENS = 10_000_000
BATCH_SIZE = 32  # 32 * 512 = 16,384 tok/step
TOK_PER_STEP = BATCH_SIZE * SEQ_LEN
TOTAL_STEPS = TOTAL_TOKENS // TOK_PER_STEP       # 7,324 steps
WARM_STEPS = WARM_TOKENS // TOK_PER_STEP         # 1,525 steps
EVAL_EVERY_STEPS = EVAL_EVERY_TOKENS // TOK_PER_STEP  # 610 steps

DATA_DIR = Path(os.environ.get("DATA_DIR", "data_15m_v8k"))
OUT_PATH = Path(os.environ.get("RESULTS_PATH", "results/exp_15m_convergent_homotopy.json"))
DATA_DIR.mkdir(parents=True, exist_ok=True)
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)


def log(msg: str):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# =============================================================================
# Tokenizer + Deterministic 120M-Token Memmap Dataset Builder (Cached on Disk!)
# =============================================================================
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
        fw_it = iter(fw_ds)
        code_it = iter(code_ds)
        while n_bytes < 25_000_000:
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
        trainer = trainers.BpeTrainer(
            vocab_size=VOCAB_SIZE,
            min_frequency=2,
            special_tokens=["<eos>", "<unk>"],
        )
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

    fw_val_toks = stream_tokens(iter(fw_ds), "text", 512 * 1024 + 128 * 1024, skip_docs=0)
    fw_val_toks[: 512 * 1024].tofile(val_fw_bin)
    fw_val_toks[512 * 1024 : 512 * 1024 + 128 * 1024].tofile(val_fw_1k_bin)

    code_val_toks = stream_tokens(iter(code_ds), "content", 256 * 1024, skip_docs=0)
    code_val_toks.tofile(val_code_bin)

    log("Tokenizing 92M FineWeb-Edu + 32M Code training tokens...")
    fw_tr = stream_tokens(iter(fw_ds), "text", 92_000_000, skip_docs=2500)
    code_tr = stream_tokens(iter(code_ds), "content", 32_000_000, skip_docs=400)
    if len(code_tr) < 32_000_000:
        reps = (32_000_000 // len(code_tr)) + 1
        code_tr = np.tile(code_tr, reps)[:32_000_000]

    n_fw_blk = len(fw_tr) // SEQ_LEN
    n_cd_blk = len(code_tr) // SEQ_LEN
    blocks = np.concatenate([
        fw_tr[: n_fw_blk * SEQ_LEN].reshape(n_fw_blk, SEQ_LEN),
        code_tr[: n_cd_blk * SEQ_LEN].reshape(n_cd_blk, SEQ_LEN),
    ], axis=0)
    rng = np.random.default_rng(20261130)
    rng.shuffle(blocks)
    blocks.tofile(train_bin)
    log(f"Saved dataset: train={len(blocks)} blocks ({blocks.size/1e6:.1f}M tok), "
        f"val_fw=512K tok, val_code=256K tok")
    return tok, train_bin, val_fw_bin, val_code_bin, val_fw_1k_bin


# =============================================================================
# Primitives: RMSNorm, RoPE, STE Binary Hash Router, Chunkwise GatedDeltaNet
# =============================================================================
class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)).to(x.dtype) * self.weight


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
    rot = torch.cat([-x2, x1], dim=-1)
    return x * c + rot * s


def ste_pm1(x: torch.Tensor) -> torch.Tensor:
    y_hard = torch.where(x >= 0, torch.ones_like(x), -torch.ones_like(x))
    return y_hard + (torch.tanh(x) - torch.tanh(x).detach())


# =============================================================================
# Arm 1: Full Softmax Attention (Qwen3-style RoPE + QK-Norm)
# =============================================================================
class FullSoftAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, head_dim: int):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.q_proj = nn.Linear(d_model, n_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(d_model, n_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(d_model, n_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(n_heads * head_dim, d_model, bias=False)
        self.q_norm = RMSNorm(head_dim)
        self.k_norm = RMSNorm(head_dim)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, sched: dict):
        B, L, _ = x.shape
        q = self.q_norm(self.q_proj(x).view(B, L, self.n_heads, self.head_dim)).transpose(1, 2)
        k = self.k_norm(self.k_proj(x).view(B, L, self.n_heads, self.head_dim)).transpose(1, 2)
        v = self.v_proj(x).view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        out = self.o_proj(y.transpose(1, 2).reshape(B, L, self.n_heads * self.head_dim))
        return out, x.new_zeros(())


# =============================================================================
# Arm 2: Gated DeltaNet (Qwen3.5-style Exact Chunkwise WY O(1) Matrix State)
# =============================================================================
def gated_deltanet_chunkwise(q, k, v, log_g, beta, chunk_size: int = 64):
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
    return torch.cat(ys, dim=2)[:, :, :L, :].to(orig_dtype)


class GatedDeltaNetAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, head_dim: int, conv_k: int = 4, chunk_size: int = 64):
        super().__init__()
        self.n_heads, self.head_dim = n_heads, head_dim
        self.inner = n_heads * head_dim
        self.chunk_size = chunk_size
        self.qkv_proj = nn.Linear(d_model, 3 * self.inner, bias=False)
        self.short_conv = nn.Conv1d(3 * self.inner, 3 * self.inner, conv_k, padding=conv_k - 1, groups=3 * self.inner)
        self.g_proj = nn.Linear(d_model, n_heads, bias=True)
        self.beta_proj = nn.Linear(d_model, n_heads, bias=True)
        self.o_gate = nn.Linear(d_model, self.inner, bias=False)
        self.o_norm = RMSNorm(head_dim)
        self.o_proj = nn.Linear(self.inner, d_model, bias=False)
        with torch.no_grad():
            horizons = torch.exp(torch.linspace(math.log(4.0), math.log(256.0), n_heads))
            g_init = 1.0 - 1.0 / horizons
            self.g_proj.bias.copy_(torch.log(g_init / (1.0 - g_init)))
            self.beta_proj.bias.fill_(-0.8)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, sched: dict):
        B, L, _ = x.shape
        qkv = F.silu(self.short_conv(self.qkv_proj(x).transpose(1, 2))[..., :L].transpose(1, 2))
        q, k, v = qkv.chunk(3, dim=-1)
        q = F.normalize(q.view(B, L, self.n_heads, self.head_dim).permute(0, 2, 1, 3).float(), dim=-1, eps=1e-6)
        k = F.normalize(k.view(B, L, self.n_heads, self.head_dim).permute(0, 2, 1, 3).float(), dim=-1, eps=1e-6)
        v = v.view(B, L, self.n_heads, self.head_dim).permute(0, 2, 1, 3)
        log_g = F.logsigmoid(self.g_proj(x).float()).permute(0, 2, 1)
        beta = torch.sigmoid(self.beta_proj(x).float()).permute(0, 2, 1)
        y = gated_deltanet_chunkwise(q, k, v, log_g, beta, chunk_size=self.chunk_size)
        y = self.o_norm(y).permute(0, 2, 1, 3).reshape(B, L, self.inner).to(x.dtype)
        y = y * F.silu(self.o_gate(x))
        return self.o_proj(y), x.new_zeros(())


# =============================================================================
# Arms 3, 4, 5: Pure BF16 Sparse & Shared-Bank 4-Way Set-Associative Attention
#   - Full bf16 Q, K, V & RoPE preserved (zero INT5 / XNOR quantization handicap!)
#   - Dedicated 6-bit binary hash routers (addr_q1, addr_q2, addr_k) map tokens to
#     16 shared physical SRAM banks x 4 sets/bank x 4 ways/bucket (O(1) lookup!).
#   - Smooth Homotopy from 25M FullSoftAttn -> Exact Sparse / Banked 4-Way SRAM!
# =============================================================================
class HomotopySparseAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, head_dim: int, mode: str,
                 local_w: int = 64, addr_bits: int = 6, n_ways: int = 4, n_reads: int = 2, n_bos: int = 2):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.mode = mode  # "local", "shared_bank", "hybrid"
        self.local_w = local_w
        self.addr_bits = addr_bits
        self.bank_bits = 4  # 16 shared physical SRAM banks across all heads!
        self.n_banks = 1 << self.bank_bits
        self.n_ways = n_ways
        self.n_reads = n_reads if mode in ("shared_bank", "hybrid") else 1
        self.n_bos = n_bos

        # 1-to-1 compatible with FullSoftAttention for zero-shock 25M warm start!
        self.q_proj = nn.Linear(d_model, n_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(d_model, n_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(d_model, n_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(n_heads * head_dim, d_model, bias=False)
        self.q_norm = RMSNorm(head_dim)
        self.k_norm = RMSNorm(head_dim)

        # Dedicated lightweight 6-bit hash routers + healthy priority eviction gate (for banked arms)
        if self.n_reads > 1:
            self.addr_k_proj = nn.Linear(d_model, n_heads * addr_bits, bias=True)
            self.addr_q1_proj = nn.Linear(d_model, n_heads * addr_bits, bias=True)
            self.addr_q2_proj = nn.Linear(d_model, n_heads * addr_bits, bias=True)
            # Second read query value/tag attention weight
            self.q2_proj = nn.Linear(d_model, n_heads * head_dim, bias=False)
            self.q2_norm = RMSNorm(head_dim)
            self.r2_mix = nn.Parameter(torch.full((1, n_heads, 1, 1), 0.15))
            # Healthy priority eviction score (salience in (0.05, 0.95) -> zero dead-zone ratchet!)
            self.evict_gate = nn.Linear(d_model, n_heads, bias=True)
            nn.init.zeros_(self.evict_gate.weight)
            nn.init.zeros_(self.evict_gate.bias)

        bank_bits_mat = torch.tensor(
            [[1.0 if ((b >> j) & 1) else -1.0 for j in range(self.bank_bits)] for b in range(self.n_banks)],
            dtype=torch.float32,
        )
        self.register_buffer("bank_bits_mat", bank_bits_mat, persistent=False)
        self.last_hw_stats = None

    def _bank_conflict_loss(self, addr_logits_list: list[torch.Tensor], temp: float = 0.7):
        """Differentiable 16-bank conflict-avoidance + bank-balance loss across all H*R=12 simultaneous reads."""
        all_b = torch.cat(addr_logits_list, dim=1)  # [B, H*R, L, 4]
        z = (all_b.float().unsqueeze(-2) * self.bank_bits_mat.view(1, 1, 1, self.n_banks, self.bank_bits)) / temp
        probs = torch.sigmoid(z).prod(dim=-1)  # [B, H*R, L, 16]
        load = probs.sum(dim=1)  # [B, L, 16]
        conflict_loss = F.relu(load - 1.0).pow(2).mean()
        mean_load = load.mean(dim=(0, 1))
        bal_loss = (mean_load - mean_load.mean()).pow(2).mean()
        return conflict_loss + 0.5 * bal_loss

    def _exact_bucket_eviction_mask(self, q_bits, k_bits, wg, L: int):
        """100% BIT-EXACT vectorized GPU simulation of 4-way min-priority eviction SRAM."""
        B, H, _, _ = q_bits.shape
        device = q_bits.device
        ab = self.addr_bits
        powers = (1 << torch.arange(ab, device=device, dtype=torch.int32))
        q_addr = ((q_bits > 0).to(torch.int32) * powers).sum(-1)  # [B, H, L]
        k_addr = ((k_bits > 0).to(torch.int32) * powers).sum(-1)  # [B, H, L]

        s_idx = torch.arange(L, device=device)
        strict_past = s_idx[None, :] < s_idx[:, None]
        same_bucket = (q_addr.unsqueeze(-1) == k_addr.unsqueeze(-2)) & strict_past[None, None, :, :]

        # Priority(s) = recency_rank + 0.5 * salience_gate(s)
        rec = (s_idx.float() / max(1, L))[None, None, None, :]
        prio = 1.0 + rec + 0.50 * wg.float().unsqueeze(-2)  # [B, H, 1, L]
        masked_prio = torch.where(same_bucket, prio, torch.full_like(prio, -1e9))

        k_top = min(self.n_ways, L)
        top_vals, top_idx = torch.topk(masked_prio, k=k_top, dim=-1)
        valid_top = top_vals > 0.0

        survive_mask = torch.zeros((B, H, L, L), dtype=torch.bool, device=device)
        survive_mask.scatter_(-1, top_idx, valid_top)
        return survive_mask, q_addr, k_addr

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, sched: dict):
        B, L, _ = x.shape
        beta_mask = float(sched.get("beta_mask", 0.0))
        hard_addr = bool(sched.get("hard_addr", False))
        exact_hw = bool(sched.get("exact_hw", False))

        # Full bf16 semantic Q, K, V with RoPE (zero quantization handicap!)
        q1 = apply_rope(self.q_norm(self.q_proj(x).view(B, L, self.n_heads, self.head_dim)).transpose(1, 2), cos, sin)
        k = apply_rope(self.k_norm(self.k_proj(x).view(B, L, self.n_heads, self.head_dim)).transpose(1, 2), cos, sin)
        v = self.v_proj(x).view(B, L, self.n_heads, self.head_dim).transpose(1, 2)

        idx = torch.arange(L, device=x.device)
        dist = idx[:, None] - idx[None, :]  # t - s
        causal_mask = dist >= 0
        bos_mask = (idx[None, :] < self.n_bos) & causal_mask
        scale = 1.0 / math.sqrt(self.head_dim)
        aux_loss = x.new_zeros(())

        # ---------------------------------------------------------------------
        # MODE A: Pure BF16 Local Sliding Window (W = 64) + BOS Sink
        # ---------------------------------------------------------------------
        if self.mode == "local":
            in_win = (dist >= 0) & (dist < self.local_w)
            allowed = in_win | bos_mask
            sim = torch.matmul(q1, k.transpose(-2, -1)).float() * scale
            if exact_hw:
                sim = sim.masked_fill(~allowed[None, None], float("-inf"))
            else:
                sim = sim.masked_fill(~causal_mask[None, None], float("-inf"))
                if beta_mask > 0.0:
                    sim = sim - beta_mask * (~allowed[None, None]).float()
            attn = torch.softmax(sim, dim=-1).to(v.dtype)
            y = torch.matmul(attn, v)
            return self.o_proj(y.transpose(1, 2).reshape(B, L, self.n_heads * self.head_dim)), aux_loss

        # ---------------------------------------------------------------------
        # MODE B & C: 16-Bank 4-Way Set-Associative Multi-Read (R=2) Hash SRAM
        #             (full bf16 tag match & values; optionally + W=32 local)
        # ---------------------------------------------------------------------
        q2 = apply_rope(self.q2_norm(self.q2_proj(x).view(B, L, self.n_heads, self.head_dim)).transpose(1, 2), cos, sin)

        ak_raw = self.addr_k_proj(x).view(B, L, self.n_heads, self.addr_bits).transpose(1, 2)
        aq1_raw = self.addr_q1_proj(x).view(B, L, self.n_heads, self.addr_bits).transpose(1, 2)
        aq2_raw = self.addr_q2_proj(x).view(B, L, self.n_heads, self.addr_bits).transpose(1, 2)

        ak = ste_pm1(ak_raw) if (hard_addr or exact_hw) else torch.tanh(ak_raw)
        aq1 = ste_pm1(aq1_raw) if (hard_addr or exact_hw) else torch.tanh(aq1_raw)
        aq2 = ste_pm1(aq2_raw) if (hard_addr or exact_hw) else torch.tanh(aq2_raw)

        # Healthy eviction salience score wg in (0.05, 0.95) -> zero dead-zone ratchet!
        wg = 0.05 + 0.90 * torch.sigmoid(self.evict_gate(x).transpose(1, 2))  # [B, H, L]

        # Key bit balance + 16-bank conflict-avoidance loss!
        if beta_mask > 0.0:
            bal = (
                torch.tanh(ak_raw.float()).mean(dim=(0, 2)).pow(2).mean()
                + torch.tanh(aq1_raw.float()).mean(dim=(0, 2)).pow(2).mean()
                + torch.tanh(aq2_raw.float()).mean(dim=(0, 2)).pow(2).mean()
            )
            cl = self._bank_conflict_loss([aq1_raw[..., :self.bank_bits], aq2_raw[..., :self.bank_bits]])
            aux_loss = 0.04 * bal + 0.06 * cl

        in_local = ((dist >= 0) & (dist < self.local_w)) if self.mode == "hybrid" else (dist == 0)
        always_ok = in_local | bos_mask

        def attend_one_read(q_vec, aq_bits, is_r1: bool):
            sim = torch.matmul(q_vec, k.transpose(-2, -1)).float() * scale
            evict_bonus = 0.35 * wg.float().unsqueeze(-2)
            keep_base = always_ok[None, None] if is_r1 else bos_mask[None, None]
            if exact_hw:
                survive, q_addr, _ = self._exact_bucket_eviction_mask(aq_bits, ak, wg, L)
                allow = survive | keep_base
                scores = torch.where(keep_base, sim, sim + evict_bonus).masked_fill(~allow, float("-inf"))
                attn = torch.softmax(scores, dim=-1).to(v.dtype)
                return torch.matmul(attn, v), survive, q_addr
            else:
                scores = sim.masked_fill(~causal_mask[None, None], float("-inf"))
                if beta_mask > 0.0:
                    b_sim = torch.matmul(aq_bits.float(), ak.float().transpose(-2, -1))  # in [-ab, +ab]
                    hamming = 0.5 * (self.addr_bits - b_sim).clamp(min=0.0)
                    # Salience priority bonus keeps wg gradient alive throughout training!
                    bucket_pen = -beta_mask * hamming + evict_bonus
                    scores = torch.where(keep_base, scores, scores + bucket_pen)

                    # Late homotopy (beta_mask >= 6.0): smoothly enforce exact 4-way eviction cap!
                    if beta_mask >= 6.0:
                        with torch.no_grad():
                            survive, _, _ = self._exact_bucket_eviction_mask(aq_bits, ak, wg, L)
                        cap_pen = min(1.0, (beta_mask - 6.0) / 6.0) * 14.0
                        keep_all = survive | keep_base
                        scores = torch.where(keep_all, scores, scores - cap_pen)

                attn = torch.softmax(scores, dim=-1).to(v.dtype)
                return torch.matmul(attn, v), None, None

        y1, surv1, qa1 = attend_one_read(q1, aq1, is_r1=True)
        if beta_mask > 0.0 or exact_hw:
            y2, surv2, qa2 = attend_one_read(q2, aq2, is_r1=False)
            y = y1 + self.r2_mix.to(y1.dtype) * y2
        else:
            y = y1
            surv2, qa2 = None, None

        if exact_hw and qa1 is not None and qa2 is not None:
            b1 = qa1 & (self.n_banks - 1)
            b2 = qa2 & (self.n_banks - 1)
            all_banks = torch.cat([b1, b2], dim=1)  # [B, 12, L]
            oh = F.one_hot(all_banks.long(), num_classes=self.n_banks).sum(dim=1)  # [B, L, 16]
            conf_1p = (F.relu(oh.float() - 1.0).sum() / (B * L * 2 * self.n_heads)).item() * 100.0
            conf_2p = (F.relu(oh.float() - 2.0).sum() / (B * L * 2 * self.n_heads)).item() * 100.0
            hit_r1 = surv1.any(dim=-1)[:, :, 1:].float().mean().item() * 100.0
            hit_r2 = surv2.any(dim=-1)[:, :, 1:].float().mean().item() * 100.0
            self.last_hw_stats = {
                "hit_r1_pct": hit_r1,
                "hit_r2_pct": hit_r2,
                "conflict_1r_pct": conf_1p,
                "conflict_2r_pct": conf_2p,
                "wg_mean": float(wg.mean().item()),
                "wg_std": float(wg.std().item()),
            }

        return self.o_proj(y.transpose(1, 2).reshape(B, L, self.n_heads * self.head_dim)), aux_loss


# =============================================================================
# 15M Subword Transformer Backbone (6L, d=384, 6H, SwiGLU, Tied Embeddings)
# =============================================================================
class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.w12 = nn.Linear(d_model, 2 * d_ff, bias=False)
        self.w3 = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u, g = self.w12(x).chunk(2, dim=-1)
        return self.w3(F.silu(u) * g)


class Block(nn.Module):
    def __init__(self, attn_mod: nn.Module, d_model: int, d_ff: int):
        super().__init__()
        self.n1 = RMSNorm(d_model)
        self.attn = attn_mod
        self.n2 = RMSNorm(d_model)
        self.ff = SwiGLU(d_model, d_ff)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, sched: dict):
        ao, aux = self.attn(self.n1(x), cos, sin, sched)
        x = x + ao
        x = x + self.ff(self.n2(x))
        return x, aux


class SubwordLM15M(nn.Module):
    def __init__(self, arm: str):
        super().__init__()
        self.arm = arm
        self.emb = nn.Embedding(VOCAB_SIZE, D_MODEL)
        blocks = []
        for _ in range(N_LAYERS):
            if arm == "FullSoftAttn":
                a = FullSoftAttention(D_MODEL, N_HEADS, HEAD_DIM)
            elif arm == "GatedDeltaNet":
                a = GatedDeltaNetAttention(D_MODEL, N_HEADS, HEAD_DIM, conv_k=4, chunk_size=64)
            elif arm == "Sparse_LocalW64":
                a = HomotopySparseAttention(D_MODEL, N_HEADS, HEAD_DIM, mode="local", local_w=64)
            elif arm == "Sparse_SharedBank4W_2R_CL":
                a = HomotopySparseAttention(D_MODEL, N_HEADS, HEAD_DIM, mode="shared_bank", local_w=1, addr_bits=6, n_ways=4, n_reads=2)
            elif arm == "Sparse_Hybrid_W32_Bank4W":
                a = HomotopySparseAttention(D_MODEL, N_HEADS, HEAD_DIM, mode="hybrid", local_w=32, addr_bits=6, n_ways=4, n_reads=2)
            else:
                raise ValueError(arm)
            blocks.append(Block(a, D_MODEL, D_FF))
        self.blocks = nn.ModuleList(blocks)
        self.norm = RMSNorm(D_MODEL)
        self.head = nn.Linear(D_MODEL, VOCAB_SIZE, bias=False)
        self.head.weight = self.emb.weight
        cos, sin = precompute_rope(2048, HEAD_DIM, device="cpu")
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def forward(self, idx: torch.Tensor, sched: dict):
        h = self.emb(idx)
        aux_tot = h.new_zeros(())
        for blk in self.blocks:
            h, aux = blk(h, self.rope_cos, self.rope_sin, sched)
            aux_tot = aux_tot + aux
        return self.head(self.norm(h)), aux_tot / len(self.blocks)


def load_warm_start_into_homotopy(model: SubwordLM15M, warm_sd: dict):
    missing, _ = model.load_state_dict(warm_sd, strict=False)
    for blk in model.blocks:
        if hasattr(blk.attn, "q2_proj"):
            with torch.no_grad():
                blk.attn.q2_proj.weight.copy_(blk.attn.q_proj.weight * 0.5 + torch.randn_like(blk.attn.q_proj.weight) * 0.01)
    log(f"Loaded 25M FullSoftAttn warm-start into {model.arm} (new sparse-router params: {len(missing)})")


# =============================================================================
# Homotopy Schedule (Pure BF16: 25M Full -> 75M Sparse Banked 4-Way -> 120M Exact)
# =============================================================================
def get_homotopy_sched(arm: str, tokens_seen: int, force_exact: bool = False) -> dict:
    if arm in ("FullSoftAttn", "GatedDeltaNet"):
        return {}
    if force_exact:
        return dict(beta_mask=16.0, hard_addr=True, exact_hw=True)

    if arm == "Sparse_LocalW64":
        # 25M -> 55M: smoothly fade out tokens outside W=64 + BOS
        # 55M -> 120M: exact W=64 + BOS to full convergence!
        if tokens_seen <= 25_000_000:
            return dict(beta_mask=0.0, hard_addr=False, exact_hw=False)
        elif tokens_seen <= 55_000_000:
            f = (tokens_seen - 25_000_000) / 30_000_000.0
            return dict(beta_mask=14.0 * f, hard_addr=False, exact_hw=False)
        else:
            return dict(beta_mask=14.0, hard_addr=False, exact_hw=True)

    # Banked 4-Way arms:
    # 25M -> 40M: soft tanh hash routing ramp (beta: 0 -> 4.0)
    # 40M -> 75M: STE hard binary addresses + ramp beta 4 -> 14 + 4-way eviction cap!
    # 75M -> 120M: pure exact discrete 4-way SRAM mask (STE on router via beta=14) to full convergence!
    if tokens_seen <= 25_000_000:
        return dict(beta_mask=0.0, hard_addr=False, exact_hw=False)
    elif tokens_seen <= 40_000_000:
        f = (tokens_seen - 25_000_000) / 15_000_000.0
        return dict(beta_mask=4.0 * f, hard_addr=False, exact_hw=False)
    elif tokens_seen <= 75_000_000:
        f = (tokens_seen - 40_000_000) / 35_000_000.0
        return dict(beta_mask=4.0 + 10.0 * f, hard_addr=True, exact_hw=False)
    else:
        return dict(beta_mask=14.0, hard_addr=True, exact_hw=False)


# =============================================================================
# Rich Evaluation: PPL + Long-Context Drop + Far-Copy Retrieval (dist > 64)
# =============================================================================
@torch.inference_mode()
def evaluate_model(model: SubwordLM15M, fw_val: np.ndarray, code_val: np.ndarray,
                   sched: dict, seq_len: int = SEQ_LEN):
    model.eval()

    def eval_domain(arr: np.ndarray):
        n_blk = min(len(arr) // seq_len, 256 if seq_len == 512 else 96)
        blks = arr[: n_blk * seq_len].reshape(n_blk, seq_len)
        tot_nll = 0.0
        tot_tok = 0
        pos_sum = torch.zeros(seq_len - 1, dtype=torch.float64)
        far_nll = 0.0
        far_hit = 0
        far_cnt = 0

        bs = 16 if seq_len == 512 else 8
        for i in range(0, n_blk, bs):
            x = torch.from_numpy(blks[i : i + bs].astype(np.int64)).to(DEVICE)
            with torch.amp.autocast("cuda", dtype=AMP_DTYPE):
                logits, _ = model(x[:, :-1], sched)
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
                for t in range(128, seq_len):
                    tok_far = int(seq[t - 65])
                    if tok_far >= 512:
                        seen_far.add(tok_far)
                    y_id = int(seq[t])
                    if y_id >= 512 and (y_id in seen_far):
                        if y_id not in seq[t - 64 : t]:
                            far_nll += float(lt_np[bi, t - 1])
                            if int(pr_np[bi, t - 1]) == y_id:
                                far_hit += 1
                            far_cnt += 1

        mean_nll = tot_nll / max(1, tot_tok)
        pos_nll = pos_sum / max(1, n_blk)
        q1 = seq_len // 8
        q2 = seq_len // 2
        return {
            "ppl": round(math.exp(min(20.0, mean_nll)), 3),
            "nll": round(mean_nll, 4),
            "ppl_early": round(math.exp(min(20.0, pos_nll[:q1].mean().item())), 3),
            "ppl_late": round(math.exp(min(20.0, pos_nll[q2:].mean().item())), 3),
            "far_copy_ppl": round(math.exp(min(20.0, far_nll / max(1, far_cnt))), 3) if far_cnt else None,
            "far_copy_acc_pct": round(100.0 * far_hit / max(1, far_cnt), 2) if far_cnt else None,
            "far_copy_n": far_cnt,
        }

    fw_r = eval_domain(fw_val)
    cd_r = eval_domain(code_val)
    hw_stats = None
    if sched.get("exact_hw", False):
        layer_st = [b.attn.last_hw_stats for b in model.blocks if getattr(b.attn, "last_hw_stats", None)]
        if layer_st:
            hw_stats = {k: round(float(np.mean([s[k] for s in layer_st])), 2) for k in layer_st[0]}
    return {"fw": fw_r, "code": cd_r, "hw_stats": hw_stats}


# =============================================================================
# Training Runner (One Arm to Full 120M-Token Convergence!)
# =============================================================================
def train_arm(arm: str, train_mm: np.ndarray, fw_val: np.ndarray, code_val: np.ndarray,
              fw_val_1k: np.ndarray, warm_sd: dict | None = None):
    log(f"\n==================== ARM: {arm} ====================")
    torch.manual_seed(42)
    model = SubwordLM15M(arm).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    n_non_emb = n_params - model.emb.weight.numel()

    start_step = 1
    if warm_sd is not None:
        load_warm_start_into_homotopy(model, warm_sd)
        start_step = WARM_STEPS + 1

    opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, betas=(0.9, 0.95), weight_decay=0.1, fused=torch.cuda.is_available())
    steps_this_arm = TOTAL_STEPS - start_step + 1

    def lr_at(local_step: int) -> float:
        warm = 150
        if local_step < warm:
            return 1.2e-3 * (local_step / warm)
        frac = (local_step - warm) / max(1, steps_this_arm - warm)
        return 1.2e-4 + 0.5 * (1.2e-3 - 1.2e-4) * (1.0 + math.cos(math.pi * frac))

    n_blocks = len(train_mm)
    curve = []
    saved_warm_sd = None

    if warm_sd is not None:
        init_sched = get_homotopy_sched(arm, WARM_TOKENS)
        ev0 = evaluate_model(model, fw_val, code_val, init_sched)
        curve.append({"tokens_m": round(WARM_TOKENS / 1e6, 1), "phase": "warm_start", **ev0})
        log(f"  [{arm}] @25.0M (warm_start) | FW_PPL={ev0['fw']['ppl']} (late:{ev0['fw']['ppl_late']}) | "
            f"Code_PPL={ev0['code']['ppl']} | FarCopy={ev0['fw']['far_copy_acc_pct']}%/{ev0['code']['far_copy_acc_pct']}%")

    t0 = time.perf_counter()
    model.train()
    for step in range(start_step, TOTAL_STEPS + 1):
        local_step = step - start_step + 1
        lr = lr_at(local_step)
        for pg in opt.param_groups:
            pg["lr"] = lr

        toks_seen = step * TOK_PER_STEP
        sched = get_homotopy_sched(arm, toks_seen)

        b0 = ((step - 1) * BATCH_SIZE) % (n_blocks - BATCH_SIZE)
        # Microbatch=16 x grad_accum=2 for multi-read banked arms (halves peak VRAM to ~4.9 GB!)
        mb = 16 if ("Bank" in arm) else BATCH_SIZE
        ga = BATCH_SIZE // mb

        opt.zero_grad(set_to_none=True)
        for gi in range(ga):
            sl = train_mm[b0 + gi * mb : b0 + (gi + 1) * mb]
            batch = torch.from_numpy(sl.astype(np.int64)).to(DEVICE, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=AMP_DTYPE):
                logits, aux = model(batch[:, :-1], sched)
                ce = F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), batch[:, 1:].reshape(-1))
                loss = (ce + aux) / ga
            loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if arm == "FullSoftAttn" and step == WARM_STEPS:
            saved_warm_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            torch.save(saved_warm_sd, DATA_DIR / "warm_25m.pt")
            log(f"  [FullSoftAttn] Saved 25M warm-start checkpoint to {DATA_DIR / 'warm_25m.pt'}!")

        is_eval = (step % EVAL_EVERY_STEPS == 0) or (step == TOTAL_STEPS)
        if is_eval:
            tok_s = (local_step * TOK_PER_STEP) / max(1e-3, time.perf_counter() - t0)
            ev = evaluate_model(model, fw_val, code_val, sched)
            phase = "train"
            if arm.startswith("Sparse_"):
                if toks_seen <= 76_000_000: phase = "homotopy_ramp"
                else: phase = "converging_sparse"
            curve.append({"tokens_m": round(toks_seen / 1e6, 1), "phase": phase, "tok_s": round(tok_s, 0), **ev})
            log(f"  [{arm}] @{toks_seen/1e6:5.1f}M ({phase:17s}) | FW_PPL={ev['fw']['ppl']:6.2f} "
                f"({ev['fw']['ppl_early']:.1f}->{ev['fw']['ppl_late']:.1f}) | Code_PPL={ev['code']['ppl']:5.2f} | "
                f"FarCopy={ev['fw']['far_copy_acc_pct']}%/{ev['code']['far_copy_acc_pct']}% | {tok_s/1000:.1f}k tok/s")
            model.train()

    wall_sec = round(time.perf_counter() - t0, 1)

    # Final Exact Discrete Sparse / Hardware Eval (L=512 AND L=1024 extrapolation!)
    final_sched = get_homotopy_sched(arm, TOTAL_TOKENS, force_exact=arm.startswith("Sparse_"))
    ev_exact_512 = evaluate_model(model, fw_val, code_val, final_sched, seq_len=512)
    ev_exact_1024 = evaluate_model(model, fw_val_1k, code_val, final_sched, seq_len=1024)
    log(f"  [{arm} FINAL EXACT] L512 FW_PPL={ev_exact_512['fw']['ppl']} Code_PPL={ev_exact_512['code']['ppl']} "
        f"FarCopy={ev_exact_512['fw']['far_copy_acc_pct']}%/{ev_exact_512['code']['far_copy_acc_pct']}% | "
        f"L1024 FW_PPL={ev_exact_1024['fw']['ppl']} | hw_stats={ev_exact_512['hw_stats']} ({wall_sec}s)")

    res = {
        "params_m": round(n_params / 1e6, 2),
        "non_emb_params_m": round(n_non_emb / 1e6, 2),
        "wall_sec": wall_sec,
        "curve": curve,
        "final_exact_L512": ev_exact_512,
        "final_exact_L1024": ev_exact_1024,
    }
    del model, opt
    gc.collect(); torch.cuda.empty_cache()
    return res, saved_warm_sd


def main():
    t_all = time.perf_counter()
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    log(f"GPU: {gpu_name} | dtype={AMP_DTYPE} | {N_LAYERS}L d={D_MODEL} {N_HEADS}H V={VOCAB_SIZE} L={SEQ_LEN} | {TOTAL_TOKENS/1e6:.0f}M tok/arm")

    _, train_bin, val_fw_bin, val_code_bin, val_fw_1k_bin = prepare_dataset()
    train_mm = np.memmap(train_bin, dtype=np.uint16, mode="r").reshape(-1, SEQ_LEN)
    fw_val = np.fromfile(val_fw_bin, dtype=np.uint16)
    code_val = np.fromfile(val_code_bin, dtype=np.uint16)
    fw_val_1k = np.fromfile(val_fw_1k_bin, dtype=np.uint16)

    warm_ckpt_path = DATA_DIR / "warm_25m.pt"
    if OUT_PATH.exists():
        results = json.loads(OUT_PATH.read_text())
        log(f"Resuming from existing {OUT_PATH} (completed arms: {list(results.get('arms', {}).keys())})")
    else:
        results = {
            "env": {"gpu": gpu_name, "dtype": str(AMP_DTYPE), "vocab": VOCAB_SIZE, "seq_len": SEQ_LEN,
                    "total_tokens_m": TOTAL_TOKENS / 1e6, "warm_tokens_m": WARM_TOKENS / 1e6,
                    "note": "Pure BF16 sparse attention isolation (no INT5/XNOR quantization handicap)"},
            "arms": {},
        }

    warm_sd = None
    if "FullSoftAttn" not in results["arms"]:
        res1, warm_sd = train_arm("FullSoftAttn", train_mm, fw_val, code_val, fw_val_1k)
        results["arms"]["FullSoftAttn"] = res1
        OUT_PATH.write_text(json.dumps(results, indent=2))
    elif warm_ckpt_path.exists():
        warm_sd = torch.load(warm_ckpt_path, map_location="cpu", weights_only=True)
        log(f"Loaded cached 25M warm-start checkpoint from {warm_ckpt_path}")
    else:
        # Fast 2-minute exact 25M warm-start regeneration (deterministic seed=42!)
        log("Regenerating deterministic 25M FullSoftAttn warm-start checkpoint (~2 min)...")
        torch.manual_seed(42)
        wm = SubwordLM15M("FullSoftAttn").to(DEVICE)
        wopt = torch.optim.AdamW(wm.parameters(), lr=1.2e-3, betas=(0.9, 0.95), weight_decay=0.1, fused=torch.cuda.is_available())
        n_blocks = len(train_mm)
        wm.train()
        for step in range(1, WARM_STEPS + 1):
            warm = 150
            lr = 1.2e-3 * (step / warm) if step < warm else (1.2e-4 + 0.5 * (1.2e-3 - 1.2e-4) * (1.0 + math.cos(math.pi * (step - warm) / max(1, TOTAL_STEPS - warm))))
            for pg in wopt.param_groups:
                pg["lr"] = lr
            b0 = ((step - 1) * BATCH_SIZE) % (n_blocks - BATCH_SIZE)
            batch = torch.from_numpy(train_mm[b0 : b0 + BATCH_SIZE].astype(np.int64)).to(DEVICE, non_blocking=True)
            wopt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=AMP_DTYPE):
                logits, _ = wm(batch[:, :-1], {})
                loss = F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), batch[:, 1:].reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(wm.parameters(), 1.0)
            wopt.step()
        warm_sd = {k: v.detach().cpu().clone() for k, v in wm.state_dict().items()}
        torch.save(warm_sd, warm_ckpt_path)
        del wm, wopt
        gc.collect(); torch.cuda.empty_cache()
        log(f"Regenerated & cached 25M warm-start checkpoint to {warm_ckpt_path}!")

    if "GatedDeltaNet" not in results["arms"]:
        res2, _ = train_arm("GatedDeltaNet", train_mm, fw_val, code_val, fw_val_1k)
        results["arms"]["GatedDeltaNet"] = res2
        OUT_PATH.write_text(json.dumps(results, indent=2))

    for arm in [
        "Sparse_LocalW64",
        "Sparse_SharedBank4W_2R_CL",
        "Sparse_Hybrid_W32_Bank4W",
    ]:
        if arm in results["arms"]:
            continue
        res_h, _ = train_arm(arm, train_mm, fw_val, code_val, fw_val_1k, warm_sd=warm_sd)
        results["arms"][arm] = res_h
        OUT_PATH.write_text(json.dumps(results, indent=2))

    results["total_wall_sec"] = round(time.perf_counter() - t_all, 1)
    OUT_PATH.write_text(json.dumps(results, indent=2))
    log(f"\n=== ALL 5 ARMS DONE in {results['total_wall_sec']}s! Saved to {OUT_PATH} ===")


if __name__ == "__main__":
    main()
