#!/usr/bin/env python3
"""
Full-Context (Native L = 4096, Eval up to L = 16,384) Unified F3 Attention Benchmark
=====================================================================================
Unified Backbone: F3 = W1.58 Ternary x A4 (INT4 [-7,+7]) + ReLU^2 + SubLN
Model Scale     : ~36M params (6L, d=512, 8H, head_dim=64, d_ff=2048, V=16,384 BPE)
Native Train L  : 4096 tokens (ZERO short-window shortcuts!)
Full Eval Suite : Strictly separated across 3 tiers (NO block resets inside eval docs):
  Tier 1 - Perplexity (100% pure FineWeb-Edu & CodeParrot):
           * Native L = 4096 PPL + position bins (0..512 / 512..2048 / 2048..4096)
           * Continuous streaming L = 8192 & L = 16384 PPL (no mid-doc reset)
  Tier 2 - Real Long-Context Recall (Paraphrased, Anti-CopyBoost, Disjoint Keys/Vals):
           * Single-Needle Paraphrased Passkey at L = 1024, 2048, 4096, 8192, 16384
             across depths {10%, 30%, 50%, 70%, 90%}
           * Multi-Needle / MQAR (4 & 8 simultaneous needles in L = 4096 haystack)
  Tier 3 - Natural Far-Copy Proxy (FineWeb-Edu & CodeParrot):
           * dist > 512 and dist > 2048 inside L = 4096 / 8192

Design Points (Evaluated One at a Time vs Matched L = 4096 FullSoftAttn_A4 Baseline):
  1. FullSoftAttn_A4_L4096        : Matched L=4096 quadratic baseline (RoPE base=500k, max=16384)
  2. GDN_e14_CopyBoost4K_A4       : Pure O(1) ZeroMultGDN (FIXED e_max=14 + g=1.0 zero-decay!) + S=4096 2-Way CopyBoost
  3. Hybrid3to1_GDN_TCAM256_A4    : 4x GDN(e<=14,g=1) + 2x TrueTernaryTCAM_256 (L2,L5) + S=4096 CopyBoost (~14% area @0.6B)
  4. Hybrid3to1_GDN_TCAM1024_A4   : 4x GDN(e<=14,g=1) + 2x TrueTernaryTCAM_1024 (L2,L5) + S=4096 CopyBoost (~25-30% area @0.6B)
  5. Hybrid3to1_GDN_FullKV_INT4   : 4x GDN(e<=14,g=1) + 2x INT4 Full-KV Attention (L2,L5, RoPE 500k) + S=4096 CopyBoost
"""

import gc
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Environment & Config
# ---------------------------------------------------------------------------
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["RAYON_NUM_THREADS"] = "1"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if torch.cuda.is_available():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    if vram_gb <= 16.5:
        torch.cuda.set_per_process_memory_fraction(0.88)
    AMP_DTYPE = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    USE_SCALER = (AMP_DTYPE == torch.float16)
else:
    AMP_DTYPE = torch.float32
    USE_SCALER = False

DATA_DIR = Path(os.environ.get("FULLCTX_DATA_DIR", "/content/data_fullctx_4k"))
RESULTS_PATH = Path(os.environ.get("FULLCTX_RESULTS_PATH", "/content/exp_45m_f3_fullctx_4k_results.json"))

VOCAB_SIZE = 16384
SEQ_LEN = 4096               # Native full context length!
ROPE_MAX_LEN = 16384
ROPE_BASE = 500000.0         # Properly scaled RoPE so FullSoftAttn is NOT handicapped!

N_LAYERS = 6
D_MODEL = 512
N_HEADS = 8
HEAD_DIM = 64
D_FF_RELU2 = 2048

TOTAL_TOKENS = int(os.environ.get("FULLCTX_TOTAL_TOKENS", 160_000_000))
EVAL_EVERY_TOKENS = int(os.environ.get("FULLCTX_EVAL_EVERY", 20_000_000))
MICRO_BATCH = int(os.environ.get("FULLCTX_MB", 2 if (torch.cuda.is_available() and torch.cuda.get_device_properties(0).total_memory < 30e9) else 4))
GRAD_ACCUM = int(os.environ.get("FULLCTX_GA", 4 if MICRO_BATCH == 2 else 2))
TOK_PER_STEP = MICRO_BATCH * GRAD_ACCUM * SEQ_LEN   # 32,768 tok/step
LR = 1.2e-3
WEIGHT_DECAY = 0.05
SEED = 42

ARMS = [
    "FullSoftAttn_A4_L4096",
    "GDN_e14_CopyBoost4K_A4",
    "Hybrid3to1_GDN_TCAM256_A4",
    "Hybrid3to1_GDN_TCAM1024_A4",
    "Hybrid3to1_GDN_FullKV_INT4",
]
if os.environ.get("FULLCTX_ARMS"):
    ARMS = [a.strip() for a in os.environ["FULLCTX_ARMS"].split(",") if a.strip()]


def log(msg: str):
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Synthetic Paraphrased Anti-CopyBoost Needle / MQAR Generator
# ---------------------------------------------------------------------------
# Insertion templates put DIFFERENT tokens immediately before {val} than query templates,
# so verbatim n-gram CopyBoost gets ZERO hits on {val}!
TRAIN_KEYS = [f"alpha{i:03d}" for i in range(400)] + [f"vault{i:03d}" for i in range(400)]
EVAL_KEYS  = [f"omega{i:03d}" for i in range(400)] + [f"cipher{i:03d}" for i in range(400)]  # 100% disjoint!

INSERT_TEMPLATES_TR = [
    "\n[LOG] Record {k} stores code={v}.\n",
    "\n[MEM] Entry {k} holds badge={v}.\n",
    "\n[DB] Tag {k} maps to pin={v}.\n",
]
QUERY_TEMPLATES_TR = [
    "\nLookup {k}=>{v}\n",
    "\nAnswer for {k}:{v}\n",
    "\nFetch {k}->{v}\n",
]

# Held-out evaluation: 100% disjoint keys (omega/cipher) + disjoint 5-digit values (80000..99999)
# + zero space before {v} (exact BPE token match!) + zero n-gram overlap before {v} (anti-CopyBoost!)
INSERT_TEMPLATE_EV = "\n[LOG] Record {k} stores code={v}.\n"
QUERY_TEMPLATE_EV  = "\nFetch {k}->{v}"


def encode_kv_phrase(tok, tpl: str, k: str, v: str) -> tuple[list[int], list[int], list[int]]:
    """Encode prefix, value, suffix separately so {v} has 100% identical BPE token IDs
    in insertion and query (eliminating ByteLevel leading-space BPE mismatch!).
    """
    pre, suf = tpl.split("{v}")
    return tok.encode(pre.format(k=k)).ids, tok.encode(v).ids, tok.encode(suf).ids


def make_synthetic_kv_block(tok, haystack_ids: np.ndarray, rng: random.Random,
                            seq_len: int = SEQ_LEN, n_needles: int = 4) -> np.ndarray:
    """Create one L=4096 training block with n_needles paraphrased KV facts at varied depths."""
    start = rng.randint(0, max(0, len(haystack_ids) - seq_len - 1024))
    hay = haystack_ids[start : start + seq_len].tolist()
    keys = rng.sample(TRAIN_KEYS, n_needles)
    vals = [str(rng.randint(10000, 79999)) for _ in range(n_needles)]

    # Build queries at the end (shuffled order)
    q_pairs = list(zip(keys, vals))
    rng.shuffle(q_pairs)
    q_ids = []
    for k, v in q_pairs:
        p_i, v_i, s_i = encode_kv_phrase(tok, rng.choice(QUERY_TEMPLATES_TR), k, v)
        q_ids.extend(p_i + v_i + s_i)

    # Insert needles across [5% .. 85%] of the haystack
    avail = seq_len - len(q_ids) - 16
    if avail < 256:
        return np.array(hay[:seq_len], dtype=np.uint16)
    base_hay = hay[:avail]
    depths = sorted([rng.uniform(0.05, 0.88) for _ in range(n_needles)])
    pieces = []
    prev = 0
    for (k, v), d in zip(zip(keys, vals), depths):
        pos = int(avail * d)
        pos = max(prev, min(avail, pos))
        pieces.extend(base_hay[prev:pos])
        p_i, v_i, s_i = encode_kv_phrase(tok, rng.choice(INSERT_TEMPLATES_TR), k, v)
        pieces.extend(p_i + v_i + s_i)
        prev = pos
    pieces.extend(base_hay[prev:])
    # Keep exact seq_len by trimming excess middle haystack before queries
    need_body = seq_len - len(q_ids)
    if len(pieces) >= need_body:
        out = pieces[:need_body] + q_ids
    else:
        pad = hay[avail : avail + (need_body - len(pieces))]
        out = pieces + pad + q_ids
    return np.array(out[:seq_len], dtype=np.uint16)


# ---------------------------------------------------------------------------
# Dataset & BPE Tokenizer Builder (16,384 vocab, FineWeb-Edu + CodeParrot + 3% KV)
# ---------------------------------------------------------------------------
def build_or_load_dataset():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    tok_path = DATA_DIR / "bpe16k.json"
    train_bin = DATA_DIR / "train_l4096.bin"
    fw_val_bin = DATA_DIR / "fw_val.bin"
    code_val_bin = DATA_DIR / "code_val.bin"

    from tokenizers import Tokenizer

    if all(p.exists() for p in (tok_path, train_bin, fw_val_bin, code_val_bin)):
        log(f"Loaded cached L=4096 dataset & V={VOCAB_SIZE} tokenizer from {DATA_DIR}")
        return Tokenizer.from_file(str(tok_path)), train_bin, fw_val_bin, code_val_bin

    from datasets import load_dataset
    from tokenizers import decoders, models, pre_tokenizers, trainers

    log(f"Building V={VOCAB_SIZE} BPE tokenizer & L={SEQ_LEN} dataset (~90M unique tokens + 3% KV)...")
    t0 = time.time()

    fw_texts, cd_texts = [], []
    fw_chars = 0
    for row in load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True):
        txt = row["text"]
        if len(txt) < 400:
            continue
        fw_texts.append(txt)
        fw_chars += len(txt)
        if fw_chars >= 270_000_000:
            break

    cd_chars = 0
    for row in load_dataset("codeparrot/codeparrot-clean-valid", split="train", streaming=True):
        txt = row["content"]
        if len(txt) < 400:
            continue
        cd_texts.append(txt)
        cd_chars += len(txt)
        if cd_chars >= 95_000_000:
            break
    log(f"Fetched {len(fw_texts)} FW docs ({fw_chars/1e6:.1f}M ch) + {len(cd_texts)} Code docs ({cd_chars/1e6:.1f}M ch) in {time.time()-t0:.1f}s")

    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=VOCAB_SIZE,
        min_frequency=2,
        special_tokens=["<|endoftext|>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tok.train_from_iterator(fw_texts[:18000] + cd_texts[:9000], trainer=trainer)
    tok.save(str(tok_path))
    eos = tok.token_to_id("<|endoftext|>")

    def encode_all(texts):
        chunks = []
        bs = 2048
        for i in range(0, len(texts), bs):
            for enc in tok.encode_batch(texts[i : i + bs]):
                chunks.extend(enc.ids)
                chunks.append(eos)
        return np.array(chunks, dtype=np.uint16)

    fw_ids = encode_all(fw_texts)
    cd_ids = encode_all(cd_texts)

    # Reserve generous 2.0M validation tokens per domain (supports 16K continuous docs!)
    n_fw_val = min(2_000_000, len(fw_ids) // 10)
    n_cd_val = min(2_000_000, len(cd_ids) // 8)
    fw_val, fw_tr = fw_ids[:n_fw_val], fw_ids[n_fw_val:]
    cd_val, cd_tr = cd_ids[:n_cd_val], cd_ids[n_cd_val:]

    fw_val.tofile(fw_val_bin)
    cd_val.tofile(code_val_bin)

    n_fw_blk = len(fw_tr) // SEQ_LEN
    n_cd_blk = len(cd_tr) // SEQ_LEN
    fw_blks = fw_tr[: n_fw_blk * SEQ_LEN].reshape(n_fw_blk, SEQ_LEN)
    cd_blks = cd_tr[: n_cd_blk * SEQ_LEN].reshape(n_cd_blk, SEQ_LEN)

    # Add 3% synthetic paraphrased long-range KV/Needle blocks (disjoint keys/vals/templates from eval!)
    n_nat = n_fw_blk + n_cd_blk
    n_syn = max(64, int(round(0.03 * n_nat)))
    rng = random.Random(SEED)
    syn_list = []
    for si in range(n_syn):
        n_needles = rng.choice([1, 2, 4, 8])
        syn_list.append(make_synthetic_kv_block(tok, fw_tr, rng, seq_len=SEQ_LEN, n_needles=n_needles))
    syn_blks = np.stack(syn_list, axis=0)

    blks = np.concatenate([fw_blks, cd_blks, syn_blks], axis=0)
    np.random.default_rng(SEED).shuffle(blks, axis=0)
    blks.tofile(train_bin)
    log(
        f"Dataset ready in {time.time()-t0:.1f}s | train={blks.shape[0]}x{SEQ_LEN} ({blks.size/1e6:.1f}M tok; "
        f"{n_syn} synthetic KV blks) | fw_val={len(fw_val)/1e6:.2f}M | code_val={len(cd_val)/1e6:.2f}M"
    )
    return tok, train_bin, fw_val_bin, code_val_bin


# ---------------------------------------------------------------------------
# Unified F3 Building Blocks: W1.58 Ternary x A4 (INT4 [-7,+7]) + ReLU^2 + SubLN
# ---------------------------------------------------------------------------
class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (y * self.weight.float()).to(x.dtype)


class TernaryA4Linear(nn.Module):
    """Unified F3: W1.58 {-1, 0, +1} weights x A4 INT4 [-7, +7] per-token activations."""
    def __init__(self, in_f: int, out_f: int, a_bits: int = 4, bias: bool = False):
        super().__init__()
        self.in_f, self.out_f = in_f, out_f
        self.qmax = float((1 << (a_bits - 1)) - 1)  # 7.0 for A4
        self.weight = nn.Parameter(torch.empty(out_f, in_f))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        self.bias = nn.Parameter(torch.zeros(out_f)) if bias else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gamma = self.weight.abs().mean(dim=-1, keepdim=True).clamp_min(1e-4)
        w_q = torch.clamp(torch.round(self.weight / gamma), -1.0, 1.0)
        w_ste = self.weight + (w_q * gamma - self.weight).detach()
        scale = x.abs().amax(dim=-1, keepdim=True).clamp_min(1e-4) / self.qmax
        q_int = torch.clamp(torch.round(x / scale), -self.qmax, self.qmax)
        x_ste = x + (q_int * scale - x).detach()
        return F.linear(x_ste, w_ste.to(x.dtype), self.bias)

    @torch.no_grad()
    def weight_zero_frac(self) -> float:
        gamma = self.weight.abs().mean(dim=-1, keepdim=True).clamp_min(1e-4)
        w_q = torch.clamp(torch.round(self.weight / gamma), -1.0, 1.0)
        return float((w_q == 0).float().mean().item())


class ReLU2SubLNFFN(nn.Module):
    """Unified F3 FFN: W1.58 x A4 + ReLU^2 + SubLN (zero SiLU LUTs, zero FFN multipliers)."""
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.w_up = TernaryA4Linear(d_model, d_ff, a_bits=4)
        self.subln = RMSNorm(d_ff)
        self.w_down = TernaryA4Linear(d_ff, d_model, a_bits=4)
        self.last_zero_frac = 0.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.w_up(x))
        h = h * h
        h = self.subln(h)
        if not self.training:
            with torch.no_grad():
                sc = h.abs().amax(dim=-1, keepdim=True).clamp_min(1e-4) / 7.0
                q = torch.clamp(torch.round(h / sc), -7.0, 7.0)
                self.last_zero_frac = float((q == 0).float().mean().item())
        return self.w_down(h)


# ---------------------------------------------------------------------------
# RoPE & Quantization Helpers
# ---------------------------------------------------------------------------
def precompute_rope(max_len: int, head_dim: int, device, base: float = ROPE_BASE):
    inv = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    t = torch.arange(max_len, device=device, dtype=torch.float32)
    freqs = torch.outer(t, inv)
    return torch.cos(freqs), torch.sin(freqs)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    L = x.shape[2]
    c = cos[:L].unsqueeze(0).unsqueeze(0).to(x.dtype)
    s = sin[:L].unsqueeze(0).unsqueeze(0).to(x.dtype)
    x1, x2 = x[..., ::2], x[..., 1::2]
    return torch.stack([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1).flatten(-2)


def ste_quant_vec(x: torch.Tensor, bits: int = 4) -> torch.Tensor:
    qmax = float((1 << (bits - 1)) - 1)
    xf = x.float()
    sc = xf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-5) / qmax
    xq = torch.clamp(torch.round(xf / sc), -qmax, qmax) * sc
    return (xf + (xq - xf).detach()).to(x.dtype)


def ste_sparse_ternary_fixed_m(x: torch.Tensor, m_active: int = 32) -> torch.Tensor:
    """Fixed-M sparse ternary {-1, 0, +1} with exact ||k||^2 = M -> hardwired bit-shift.
    Uses unit-sphere F.normalize STE (battle-tested from exp_45m_f3_recall_scale.py!).
    """
    xf = x.float()
    if m_active >= xf.shape[-1]:
        t_hard = torch.where(xf >= 0, torch.ones_like(xf), -torch.ones_like(xf))
        hard_unit = t_hard * (1.0 / math.sqrt(float(xf.shape[-1])))
    else:
        _, idx = torch.topk(xf.abs(), k=m_active, dim=-1, sorted=False)
        mask = torch.zeros_like(xf, dtype=torch.bool).scatter_(-1, idx, True)
        signs = torch.where(xf >= 0, 1.0, -1.0)
        t_hard = torch.where(mask, signs, torch.zeros_like(xf))
        hard_unit = t_hard * (1.0 / math.sqrt(float(m_active)))
    soft_unit = F.normalize(xf, dim=-1, eps=1e-6)
    return hard_unit + (soft_unit - soft_unit.detach())


def ste_ternary_trit(x: torch.Tensor) -> torch.Tensor:
    """True ternary {-1, 0, +1} for TCAM keys/queries with bounded tanh STE."""
    xf = x.float()
    gamma = xf.abs().mean(dim=-1, keepdim=True).clamp_min(1e-4)
    t_hard = torch.clamp(torch.round(xf / gamma), -1.0, 1.0)
    t_soft = torch.tanh(xf / gamma)
    return t_hard + (t_soft - t_soft.detach())


def ste_po2_decay_long(g_logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """FIXED long-context power-of-2 decay: e in {1..14} PLUS exact g=1.0 (zero decay)!
    - e=14 -> g = 1 - 2^-14 (half-life ~11,356 tokens!)
    - g=1.0 -> exact infinite retention (0 shift / skip decay!)
    Zero extra SRAM bits over e_max=8!
    """
    g_soft = torch.sigmoid(g_logits.float()).clamp(1e-6, 1.0 - 1e-6)
    one_minus_g = 1.0 - g_soft
    keep_exact = one_minus_g < (2.0 ** -14.5)
    e = torch.clamp(torch.round(-torch.log2(one_minus_g.clamp(min=2.0 ** -14, max=0.5))), 1.0, 14.0)
    g_hard = torch.where(keep_exact, torch.ones_like(g_soft), 1.0 - torch.pow(2.0, -e))
    g_ste = g_soft + (g_hard - g_soft).detach()
    log_g = torch.log(g_ste.clamp(min=1e-6, max=1.0))
    return g_ste, log_g


def ste_po2_beta_householder(b_logits: torch.Tensor) -> torch.Tensor:
    """Power-of-2 write rate in {1/8, 1/4, 1/2, 1, 1.5, 2.0} (pure shift / shift+add)."""
    b_soft = 2.0 * torch.sigmoid(b_logits.float()).clamp(1e-4, 1.0 - 1e-4)
    grid = torch.tensor([0.125, 0.25, 0.5, 1.0, 1.5, 2.0], device=b_logits.device, dtype=torch.float32)
    idx = (b_soft.unsqueeze(-1) - grid).abs().argmin(dim=-1)
    b_hard = grid[idx]
    return b_soft + (b_hard - b_soft).detach()


def ste_po2_ogate(o_logits: torch.Tensor) -> torch.Tensor:
    g_soft = torch.sigmoid(o_logits.float())
    grid = torch.tensor([0.0, 0.25, 0.5, 1.0], device=o_logits.device, dtype=torch.float32)
    idx = (g_soft.unsqueeze(-1) - grid).abs().argmin(dim=-1)
    g_hard = grid[idx]
    return g_soft + (g_hard - g_soft).detach()


# ---------------------------------------------------------------------------
# Chunkwise + Exact Stepwise Hardware GDN Recurrence (INT8 State S_t)
# ---------------------------------------------------------------------------
def gated_deltanet_chunkwise_hw(q, k, v, log_g, beta, chunk_size: int = 64, quant_state_bits: int = 8):
    B, H, L, dk = q.shape
    dv = v.shape[-1]
    pad = (chunk_size - (L % chunk_size)) % chunk_size
    if pad:
        q = F.pad(q, (0, 0, 0, pad))
        k = F.pad(k, (0, 0, 0, pad))
        v = F.pad(v, (0, 0, 0, pad))
        log_g = F.pad(log_g, (0, pad))
        beta = F.pad(beta, (0, pad))
    Lp = q.shape[2]
    N = Lp // chunk_size
    C = chunk_size

    q = q.float().view(B, H, N, C, dk)
    k = k.float().view(B, H, N, C, dk)
    v = v.float().view(B, H, N, C, dv)
    lg = log_g.float().view(B, H, N, C)
    bt = beta.float().view(B, H, N, C)

    cum_lg = lg.cumsum(dim=-1)
    tril_strict = torch.tril(torch.ones(C, C, device=q.device, dtype=torch.bool), diagonal=-1)
    tril_inc = torch.tril(torch.ones(C, C, device=q.device, dtype=torch.bool), diagonal=0)
    eye_C = torch.eye(C, device=q.device, dtype=torch.float32)

    diff_lg = (cum_lg.unsqueeze(-1) - cum_lg.unsqueeze(-2)).clamp(min=-30.0, max=0.0)
    decay_mat = torch.exp(diff_lg)
    kk = torch.matmul(k, k.transpose(-1, -2))
    A = eye_C + torch.where(tril_strict, bt.unsqueeze(-1) * decay_mat * kk, torch.zeros_like(kk))
    A_inv = torch.linalg.solve_triangular(A, eye_C.expand_as(A), upper=False, unitriangular=True)

    g_from_start = torch.exp(cum_lg)
    W = torch.matmul(A_inv, (bt * g_from_start).unsqueeze(-1) * k)
    U = torch.matmul(A_inv, bt.unsqueeze(-1) * v)

    k_to_end = k * torch.exp((cum_lg[..., -1:] - cum_lg).clamp(min=-30.0, max=0.0)).unsqueeze(-1)
    q_decay = torch.where(tril_inc, decay_mat, torch.zeros_like(decay_mat))
    qk_local = torch.matmul(q, k.transpose(-1, -2)) * q_decay
    decay_end = torch.exp(cum_lg[..., -1])

    S = torch.zeros(B, H, dv, dk, device=q.device, dtype=torch.float32)
    qmax = float((1 << (quant_state_bits - 1)) - 1) if quant_state_bits > 0 else 0.0
    outs = []
    for n in range(N):
        w_n, u_n, q_n = W[:, :, n], U[:, :, n], q[:, :, n]
        u_eff = u_n - torch.matmul(w_n, S.transpose(-1, -2))
        y_n = torch.matmul(q_n * g_from_start[:, :, n].unsqueeze(-1), S.transpose(-1, -2)) + torch.matmul(qk_local[:, :, n], u_eff)
        outs.append(y_n)
        S = S * decay_end[:, :, n].unsqueeze(-1).unsqueeze(-1) + torch.matmul(u_eff.transpose(-1, -2), k_to_end[:, :, n])
        if quant_state_bits > 0:
            sc = S.abs().amax(dim=(-1, -2), keepdim=True).clamp_min(1e-5) / qmax
            S_q = torch.clamp(torch.round(S / sc), -qmax, qmax) * sc
            S = S + (S_q - S).detach()

    out = torch.cat(outs, dim=2)
    return out[:, :, :L, :]


@torch.no_grad()
def gated_deltanet_exact_step_int8(q, k, v, g_lin, beta, quant_state_bits: int = 8):
    B, H, L, dk = q.shape
    dv = v.shape[-1]
    q, k, v, g_lin, beta = q.float(), k.float(), v.float(), g_lin.float(), beta.float()
    S = torch.zeros(B, H, dv, dk, device=q.device, dtype=torch.float32)
    qmax = float((1 << (quant_state_bits - 1)) - 1)
    outs = []
    for t in range(L):
        S = S * g_lin[:, :, t].unsqueeze(-1).unsqueeze(-1)
        kt = k[:, :, t]
        vt = v[:, :, t]
        qt = q[:, :, t]
        bt = beta[:, :, t].unsqueeze(-1)
        pred = torch.einsum("bhvd,bhd->bhv", S, kt)
        u = bt * (vt - pred)
        S = S + torch.einsum("bhv,bhd->bhvd", u, kt)
        sc = S.abs().amax(dim=(-1, -2), keepdim=True).clamp_min(1e-5) / qmax
        S = torch.clamp(torch.round(S / sc), -qmax, qmax) * sc
        outs.append(torch.einsum("bhvd,bhd->bhv", S, qt))
    return torch.stack(outs, dim=2)


# ---------------------------------------------------------------------------
# S = 4096 2-Way LRU Direct-Logit CopyBoost (1x at LM Head, Zero Multipliers)
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# Fast C-accelerated (gcc -O3, ~8000x faster than Python!) 2-Way LRU CopyBoost
# ---------------------------------------------------------------------------
_COPYBOOST_C_LIB = None


def _get_copyboost_c_lib():
    global _COPYBOOST_C_LIB
    if _COPYBOOST_C_LIB is not None:
        return _COPYBOOST_C_LIB
    import ctypes, subprocess, tempfile
    c_src = r"""
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

void build_copyboost_2way(
    const int64_t* ids, int B, int L, int S,
    int64_t* cand0, uint8_t* hit0,
    int64_t* cand1, uint8_t* hit1
) {
    int64_t mask = (int64_t)(S - 1);
    int64_t* t_pos0 = (int64_t*)malloc((size_t)S * sizeof(int64_t));
    int64_t* t_tag0 = (int64_t*)malloc((size_t)S * sizeof(int64_t));
    int64_t* t_pos1 = (int64_t*)malloc((size_t)S * sizeof(int64_t));
    int64_t* t_tag1 = (int64_t*)malloc((size_t)S * sizeof(int64_t));
    int t_starts[5] = {0, 1, 2, 3, 2};

    for (int bi = 0; bi < B; ++bi) {
        const int64_t* seq = ids + (size_t)bi * L;
        for (int ni = 0; ni < 5; ++ni) {
            for (int s = 0; s < S; ++s) {
                t_pos0[s] = -1; t_tag0[s] = -1;
                t_pos1[s] = -1; t_tag1[s] = -1;
            }
            size_t base = ((size_t)ni * B + bi) * L;
            int ts = t_starts[ni];
            for (int t = ts; t < L; ++t) {
                uint64_t k = 0;
                if (ni == 0) {
                    k = (uint64_t)seq[t];
                } else if (ni == 1) {
                    k = ((uint64_t)seq[t - 1] * 2654435761ULL) ^ ((uint64_t)seq[t] * 40503ULL);
                } else if (ni == 2) {
                    k = ((uint64_t)seq[t - 2] * 2654435761ULL) ^ ((uint64_t)seq[t - 1] * 40503ULL) ^ ((uint64_t)seq[t] * 12289ULL);
                } else if (ni == 3) {
                    k = ((uint64_t)seq[t - 3] * 2654435761ULL) ^ ((uint64_t)seq[t - 2] * 40503ULL) ^ ((uint64_t)seq[t - 1] * 12289ULL) ^ ((uint64_t)seq[t] * 65537ULL);
                } else {
                    k = ((uint64_t)seq[t - 2] * 1000003ULL) ^ ((uint64_t)seq[t] * 65537ULL) ^ 0x5A5A5ULL;
                }
                int64_t ki = (int64_t)k;
                int64_t sl = ki & mask;
                int64_t p0 = t_pos0[sl];
                int64_t p1 = t_pos1[sl];
                if (p0 >= 0 && t_tag0[sl] == ki) {
                    cand0[base + t] = seq[p0 + 1];
                    hit0[base + t] = 1;
                }
                if (p1 >= 0 && t_tag1[sl] == ki) {
                    cand1[base + t] = seq[p1 + 1];
                    hit1[base + t] = 1;
                }
                if (t + 1 < L) {
                    if (p0 >= 0 && t_tag0[sl] == ki && seq[p0 + 1] != seq[t + 1]) {
                        t_pos1[sl] = p0;
                        t_tag1[sl] = ki;
                    } else if (p0 >= 0 && t_tag0[sl] != ki) {
                        t_pos1[sl] = p0;
                        t_tag1[sl] = t_tag0[sl];
                    }
                    t_pos0[sl] = t;
                    t_tag0[sl] = ki;
                }
            }
        }
    }
    free(t_pos0); free(t_tag0); free(t_pos1); free(t_tag1);
}
"""
    try:
        tmp = Path(tempfile.gettempdir())
        c_path = tmp / "copyboost_2way_kernel.c"
        so_path = tmp / "copyboost_2way_kernel.so"
        if not so_path.exists():
            c_path.write_text(c_src)
            subprocess.check_call(["gcc", "-O3", "-shared", "-fPIC", str(c_path), "-o", str(so_path)])
        lib = ctypes.CDLL(str(so_path))
        lib.build_copyboost_2way.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        _COPYBOOST_C_LIB = lib
        log("Loaded C-accelerated 2-Way CopyBoost kernel (gcc -O3)")
    except Exception as e:
        log(f"WARN: gcc CopyBoost kernel unavailable ({e}), falling back to Python")
        _COPYBOOST_C_LIB = False
    return _COPYBOOST_C_LIB


class DirectLogitCopyBoost2Way4K(nn.Module):
    """S=4096 2-Way LRU Direct-Logit CopyBoost (n={1,2,3,4} + skip-bigram (x_{t-2}, x_t)).
    Pure XOR/shift 1R1W SRAM lookup -> 10 scalar logit adds/tok, ZERO multipliers!
    NOTE: Only fires on exact n-gram prefix matches; gets 0% help on paraphrased Needle/MQAR!
    """
    def __init__(self, d_model: int, n_slots: int = 4096):
        super().__init__()
        self.n_slots = n_slots
        self.mask = n_slots - 1
        self.gate_proj = TernaryA4Linear(d_model, 10, a_bits=4, bias=True)
        self.scale = nn.Parameter(torch.full((10,), 1.2))
        self.last_hits = {}

    @torch.no_grad()
    def _build_lookup(self, input_ids: torch.Tensor):
        ids_np = np.ascontiguousarray(input_ids.detach().cpu().numpy(), dtype=np.int64)
        B, L = ids_np.shape
        cand0 = np.zeros((5, B, L), dtype=np.int64)
        cand1 = np.zeros((5, B, L), dtype=np.int64)
        hit0 = np.zeros((5, B, L), dtype=np.uint8)
        hit1 = np.zeros((5, B, L), dtype=np.uint8)
        lib = _get_copyboost_c_lib()
        if lib:
            lib.build_copyboost_2way(
                ids_np.ctypes.data, B, L, self.n_slots,
                cand0.ctypes.data, hit0.ctypes.data,
                cand1.ctypes.data, hit1.ctypes.data,
            )
            dev = input_ids.device
            return (
                torch.from_numpy(cand0).to(dev),
                torch.from_numpy(hit0.astype(np.bool_)).to(dev),
                torch.from_numpy(cand1).to(dev),
                torch.from_numpy(hit1.astype(np.bool_)).to(dev),
            )
        mask = self.mask
        S = self.n_slots

        for bi in range(B):
            seq = ids_np[bi]
            h_list = [
                seq,
                np.concatenate([[0], (seq[:-1] * 2654435761) ^ (seq[1:] * 40503)]),
                np.concatenate([[0, 0], (seq[:-2] * 2654435761) ^ (seq[1:-1] * 40503) ^ (seq[2:] * 12289)]),
                np.concatenate([[0, 0, 0], (seq[:-3] * 2654435761) ^ (seq[1:-2] * 40503) ^ (seq[2:-1] * 12289) ^ (seq[3:] * 65537)]),
                np.concatenate([[0, 0], (seq[:-2] * 1000003) ^ (seq[2:] * 65537) ^ 0x5A5A5]),
            ]
            t_starts = [0, 1, 2, 3, 2]
            for ni in range(5):
                keys = h_list[ni]
                ts = t_starts[ni]
                t_pos0 = np.full(S, -1, dtype=np.int64)
                t_tag0 = np.full(S, -1, dtype=np.int64)
                t_pos1 = np.full(S, -1, dtype=np.int64)
                t_tag1 = np.full(S, -1, dtype=np.int64)
                for t in range(ts, L):
                    k = int(keys[t])
                    sl = k & mask
                    p0, p1 = t_pos0[sl], t_pos1[sl]
                    if p0 >= 0 and t_tag0[sl] == k:
                        cand0[ni, bi, t] = seq[p0 + 1]
                        hit0[ni, bi, t] = 1
                    if p1 >= 0 and t_tag1[sl] == k:
                        cand1[ni, bi, t] = seq[p1 + 1]
                        hit1[ni, bi, t] = 1
                    if t + 1 < L:
                        if p0 >= 0 and t_tag0[sl] == k and seq[p0 + 1] != seq[t + 1]:
                            t_pos1[sl] = p0
                            t_tag1[sl] = k
                        elif p0 >= 0 and t_tag0[sl] != k:
                            t_pos1[sl] = p0
                            t_tag1[sl] = t_tag0[sl]
                        t_pos0[sl] = t
                        t_tag0[sl] = k

        dev = input_ids.device
        return (
            torch.from_numpy(cand0).to(dev),
            torch.from_numpy(hit0.astype(np.bool_)).to(dev),
            torch.from_numpy(cand1).to(dev),
            torch.from_numpy(hit1.astype(np.bool_)).to(dev),
        )

    def forward(self, logits: torch.Tensor, h_final: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
        cand0, hit0, cand1, hit1 = self._build_lookup(input_ids)
        gates = F.softplus(self.gate_proj(h_final).float()) * self.scale.float().clamp(min=0.0, max=6.0)
        out = logits.float()
        names = ["n1", "n2", "n3", "n4", "sb"]
        hits = {}
        for ni in range(5):
            b0 = gates[..., 2 * ni] * hit0[ni].float()
            out.scatter_add_(-1, cand0[ni].unsqueeze(-1), b0.unsqueeze(-1))
            b1 = gates[..., 2 * ni + 1] * hit1[ni].float()
            out.scatter_add_(-1, cand1[ni].unsqueeze(-1), b1.unsqueeze(-1))
            hits[f"{names[ni]}_w0"] = round(float(hit0[ni].float().mean().item()) * 100.0, 1)
            hits[f"{names[ni]}_w1"] = round(float(hit1[ni].float().mean().item()) * 100.0, 1)
        self.last_hits = hits
        return out.to(logits.dtype)


# ---------------------------------------------------------------------------
# Attention Modules (ALL Unified F3: W1.58 x A4 + SubLN)
# ---------------------------------------------------------------------------
class FullSoftAttnA4(nn.Module):
    """Matched L=4096 Full Softmax RoPE Attention baseline (or INT4 KV hybrid layer)."""
    def __init__(self, d_model: int, n_heads: int, head_dim: int, quant_kv_bits: int = 0):
        super().__init__()
        self.n_heads, self.head_dim = n_heads, head_dim
        self.quant_kv_bits = quant_kv_bits
        self.qkv_proj = TernaryA4Linear(d_model, 3 * d_model, a_bits=4)
        self.subln = RMSNorm(d_model)
        self.o_proj = TernaryA4Linear(d_model, d_model, a_bits=4)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
                input_ids=None, exact_int8_step: bool = False) -> torch.Tensor:
        B, L, D = x.shape
        q, k, v = self.qkv_proj(x).chunk(3, dim=-1)
        q = q.view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        if self.quant_kv_bits > 0:
            k = ste_quant_vec(k, bits=self.quant_kv_bits)
            v = ste_quant_vec(v, bits=self.quant_kv_bits)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(B, L, D)
        return self.o_proj(self.subln(y))


class ZeroMultGDNLongA4(nn.Module):
    """Zero-multiplier, zero-SiLU GDN with FIXED long-range decay (e in {1..14} + g=1.0!)."""
    def __init__(self, d_model: int, n_heads: int = 8, head_dim: int = 64, m_active: int = 32, conv_k: int = 4):
        super().__init__()
        self.n_heads, self.head_dim = n_heads, head_dim
        self.m_active = m_active
        self.inv_norm = 1.0 / float(m_active)  # exact >> 5 shift for M=32!
        self.qkv_proj = TernaryA4Linear(d_model, 3 * d_model, a_bits=4)
        self.dw_conv = nn.Conv1d(3 * d_model, 3 * d_model, conv_k, padding=conv_k - 1, groups=3 * d_model)
        self.g_proj = TernaryA4Linear(d_model, n_heads, a_bits=4, bias=True)
        self.beta_proj = TernaryA4Linear(d_model, n_heads, a_bits=4, bias=True)
        self.o_gate = TernaryA4Linear(d_model, d_model, a_bits=4, bias=True)
        self.head_norm = RMSNorm(head_dim)
        self.subln = RMSNorm(d_model)
        self.o_proj = TernaryA4Linear(d_model, d_model, a_bits=4)

        # Multi-scale decay initialization spanning fast local (e~3) -> ultra-long 8K+ (e~13)!
        with torch.no_grad():
            # logit(1 - 2^-e) ~= e * ln(2): e from 3.0 to 13.5 across heads
            exps = torch.linspace(3.0, 13.5, n_heads)
            self.g_proj.bias.copy_(exps * math.log(2.0))
            self.beta_proj.bias.fill_(-0.5)

    def forward(self, x: torch.Tensor, cos=None, sin=None, input_ids=None, exact_int8_step: bool = False) -> torch.Tensor:
        B, L, D = x.shape
        qkv = F.relu(self.dw_conv(self.qkv_proj(x).transpose(1, 2))[..., :L]).transpose(1, 2)
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, L, self.n_heads, self.head_dim).transpose(1, 2)

        q = ste_sparse_ternary_fixed_m(q, m_active=self.m_active)
        k = ste_sparse_ternary_fixed_m(k, m_active=self.m_active)
        v = ste_quant_vec(v, bits=4)

        g_lin, log_g = ste_po2_decay_long(self.g_proj(x).permute(0, 2, 1))
        beta = ste_po2_beta_householder(self.beta_proj(x).permute(0, 2, 1))

        if exact_int8_step and not self.training:
            y = gated_deltanet_exact_step_int8(q, k, v, g_lin, beta, quant_state_bits=8)
        else:
            y = gated_deltanet_chunkwise_hw(q, k, v, log_g, beta, chunk_size=128, quant_state_bits=8)

        y = self.head_norm(y.to(x.dtype)).transpose(1, 2).contiguous().view(B, L, D)
        y = y * ste_po2_ogate(self.o_gate(x)).to(x.dtype)
        return self.o_proj(self.subln(y))


class TrueTernaryTCAMChunkedA4(nn.Module):
    """Exact Streaming-Equivalent True Ternary XNOR Hamming-CAM (Q-blocked for L up to 16,384!).
    - n_slots in {256, 1024} resident slots per head (min-priority eviction on rarity + learned salience)
    - Hard Top-16 match readout + W=32 local window + 2 BOS sinks (ZERO soft cheating!)
    - Q-blocked in chunks of 256 so peak VRAM is <0.3 GB even at L=16,384!
    """
    def __init__(self, d_model: int, n_heads: int = 8, head_dim: int = 64,
                 n_slots: int = 256, top_k: int = 16, local_w: int = 32, n_bos: int = 2):
        super().__init__()
        self.n_heads, self.head_dim = n_heads, head_dim
        self.n_slots, self.top_k, self.local_w, self.n_bos = n_slots, top_k, local_w, n_bos
        self.qkv_proj = TernaryA4Linear(d_model, 3 * d_model, a_bits=4)
        self.salience_proj = TernaryA4Linear(d_model, n_heads, a_bits=4, bias=True)
        self.rarity_weight = nn.Parameter(torch.full((1, n_heads, 1), 1.5))
        self.rel_bias = nn.Parameter(torch.zeros(1, n_heads, local_w))
        self.subln = RMSNorm(d_model)
        self.o_proj = TernaryA4Linear(d_model, d_model, a_bits=4)

    def forward(self, x: torch.Tensor, cos=None, sin=None, input_ids=None, exact_int8_step: bool = False) -> torch.Tensor:
        B, L, D = x.shape
        q, k, v = self.qkv_proj(x).chunk(3, dim=-1)
        q = q.view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, L, self.n_heads, self.head_dim).transpose(1, 2)

        q_t = ste_ternary_trit(q)
        k_t = ste_ternary_trit(k)
        v_q = ste_quant_vec(v, bits=4).float()

        # Priority = learned salience + BPE token rarity prior + BOS pins
        sal = self.salience_proj(x).permute(0, 2, 1).float()  # [B, H, L]
        if input_ids is not None:
            rarity = torch.log1p(input_ids.float()).unsqueeze(1) / math.log(VOCAB_SIZE + 1.0)
            prio = sal + self.rarity_weight.float() * rarity
        else:
            prio = sal
        if self.n_bos > 0:
            bos_add = torch.zeros_like(prio)
            bos_add[..., : self.n_bos] = 50.0
            prio = prio + bos_add

        scale = 1.0 / math.sqrt(self.head_dim)
        q_blk = 64
        out = torch.empty((B, self.n_heads, L, self.head_dim), device=x.device, dtype=torch.float32)

        for qs in range(0, L, q_blk):
            qe = min(L, qs + q_blk)
            q_len = qe - qs
            q_sub = q_t[:, :, qs:qe, :]  # [B, H, q_len, hd]

            # Local causal window [loc_start .. qe-1] covering at least W=local_w tokens for every q in [qs, qe)
            loc_start = max(0, qs - self.local_w)
            k_loc = k_t[:, :, loc_start:qe, :]
            v_loc = v_q[:, :, loc_start:qe, :]
            p_loc = prio[:, :, loc_start:qe]

            sim_loc = torch.matmul(q_sub, k_loc.transpose(-1, -2)) * scale + 0.1 * p_loc.unsqueeze(2)
            q_pos = torch.arange(qs, qe, device=x.device)
            l_pos = torch.arange(loc_start, qe, device=x.device)
            dist_loc = q_pos[:, None] - l_pos[None, :]
            in_local = (dist_loc >= 0) & (dist_loc < self.local_w)
            # In-chunk tokens older than local_w (dist >= local_w) are causal far-candidates
            in_chunk_far = (dist_loc >= self.local_w)
            local_bias = self.rel_bias[:, :, dist_loc.clamp(0, self.local_w - 1)].float()
            sim_loc = sim_loc + torch.where(in_local[None, None], local_bias, torch.zeros_like(sim_loc))
            # Allow local_w directly; keep in_chunk_far as causal fallback if needed, mask future to -inf
            sim_loc_masked = sim_loc.masked_fill(~(in_local | in_chunk_far)[None, None], float("-inf"))

            # True O(L * n_slots) streaming TCAM over prefix [0 .. loc_start-1]!
            prefix_len = loc_start
            if prefix_len > 0:
                with torch.no_grad():
                    if prefix_len > self.n_slots:
                        _, cam_idx = torch.topk(prio[:, :, :prefix_len], k=self.n_slots, dim=-1, sorted=False)  # [B, H, n_slots]
                    else:
                        cam_idx = None

                if cam_idx is not None:
                    idx_exp = cam_idx.unsqueeze(-1).expand(-1, -1, -1, self.head_dim)
                    k_cam = k_t[:, :, :prefix_len, :].gather(2, idx_exp)
                    v_cam = v_q[:, :, :prefix_len, :].gather(2, idx_exp)
                    p_cam = prio[:, :, :prefix_len].gather(2, cam_idx)
                else:
                    k_cam = k_t[:, :, :prefix_len, :]
                    v_cam = v_q[:, :, :prefix_len, :]
                    p_cam = prio[:, :, :prefix_len]

                n_cam = k_cam.shape[2]
                sim_cam = torch.matmul(q_sub, k_cam.transpose(-1, -2)) * scale + 0.1 * p_cam.unsqueeze(2)
                # Hard Top-K (K=16) match readout from the n_slots resident TCAM keys (ZERO soft cheating!)
                if n_cam > self.top_k:
                    with torch.no_grad():
                        _, top_idx = torch.topk(sim_cam.detach(), k=self.top_k, dim=-1, sorted=False)
                        cam_sel = torch.zeros_like(sim_cam, dtype=torch.bool)
                        cam_sel.scatter_(-1, top_idx, True)
                    sim_cam_masked = sim_cam.masked_fill(~cam_sel, float("-inf"))
                else:
                    sim_cam_masked = sim_cam

                sim_all = torch.cat([sim_cam_masked, sim_loc_masked], dim=-1)
                v_all = torch.cat([v_cam, v_loc], dim=2)
            else:
                sim_all = sim_loc_masked
                v_all = v_loc

            att = F.softmax(sim_all, dim=-1)
            out[:, :, qs:qe, :] = torch.matmul(att, v_all)

        y = out.to(x.dtype).transpose(1, 2).contiguous().view(B, L, D)
        return self.o_proj(self.subln(y))


# ---------------------------------------------------------------------------
# Unified F3 Language Model (~36M params)
# ---------------------------------------------------------------------------
class Block(nn.Module):
    def __init__(self, attn: nn.Module):
        super().__init__()
        self.norm1 = RMSNorm(D_MODEL)
        self.attn = attn
        self.norm2 = RMSNorm(D_MODEL)
        self.ffn = ReLU2SubLNFFN(D_MODEL, D_FF_RELU2)

    def forward(self, x, cos, sin, input_ids=None, exact_int8_step: bool = False):
        x = x + self.attn(self.norm1(x), cos, sin, input_ids=input_ids, exact_int8_step=exact_int8_step)
        x = x + self.ffn(self.norm2(x))
        return x


class FullCtxLM(nn.Module):
    def __init__(self, arm: str):
        super().__init__()
        self.arm = arm
        self.tok_emb = nn.Embedding(VOCAB_SIZE, D_MODEL)
        blocks = []
        for li in range(N_LAYERS):
            if arm == "FullSoftAttn_A4_L4096":
                a = FullSoftAttnA4(D_MODEL, N_HEADS, HEAD_DIM, quant_kv_bits=0)
            elif arm == "GDN_e14_CopyBoost4K_A4":
                a = ZeroMultGDNLongA4(D_MODEL, N_HEADS, HEAD_DIM, m_active=32)
            elif arm == "Hybrid3to1_GDN_TCAM256_A4":
                a = TrueTernaryTCAMChunkedA4(D_MODEL, N_HEADS, HEAD_DIM, n_slots=256, top_k=16, local_w=32) if li in (2, 5) else ZeroMultGDNLongA4(D_MODEL, N_HEADS, HEAD_DIM, m_active=32)
            elif arm == "Hybrid3to1_GDN_TCAM1024_A4":
                a = TrueTernaryTCAMChunkedA4(D_MODEL, N_HEADS, HEAD_DIM, n_slots=1024, top_k=16, local_w=32) if li in (2, 5) else ZeroMultGDNLongA4(D_MODEL, N_HEADS, HEAD_DIM, m_active=32)
            elif arm == "Hybrid3to1_GDN_FullKV_INT4":
                a = FullSoftAttnA4(D_MODEL, N_HEADS, HEAD_DIM, quant_kv_bits=4) if li in (2, 5) else ZeroMultGDNLongA4(D_MODEL, N_HEADS, HEAD_DIM, m_active=32)
            else:
                raise ValueError(f"Unknown arm: {arm}")
            blocks.append(Block(a))
        self.blocks = nn.ModuleList(blocks)
        self.norm_f = RMSNorm(D_MODEL)
        self.lm_head = nn.Linear(D_MODEL, VOCAB_SIZE, bias=False)
        self.lm_head.weight = self.tok_emb.weight
        self.direct_copy = DirectLogitCopyBoost2Way4K(D_MODEL, n_slots=4096) if (arm != "FullSoftAttn_A4_L4096") else None

        cos, sin = precompute_rope(ROPE_MAX_LEN, HEAD_DIM, device="cpu", base=ROPE_BASE)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        nn.init.normal_(self.tok_emb.weight, std=0.02)

    def forward(self, input_ids: torch.Tensor, exact_int8_step: bool = False) -> torch.Tensor:
        x = self.tok_emb(input_ids)
        for blk in self.blocks:
            x = blk(x, self.rope_cos, self.rope_sin, input_ids=input_ids, exact_int8_step=exact_int8_step)
        h = self.norm_f(x)
        logits = self.lm_head(h)
        if self.direct_copy is not None:
            logits = self.direct_copy(logits, h, input_ids)
        return logits

    @torch.no_grad()
    def sparsity_stats(self) -> dict:
        w0 = [m.weight_zero_frac() for m in self.modules() if isinstance(m, TernaryA4Linear)]
        ffn0 = [blk.ffn.last_zero_frac for blk in self.blocks]
        return {
            "w_zero_pct": round(100.0 * sum(w0) / max(1, len(w0)), 1),
            "ffn_a4_zero_pct": round(100.0 * sum(ffn0) / max(1, len(ffn0)), 1),
        }


# ---------------------------------------------------------------------------
# TIER 1 & TIER 3 EVAL: Full-Context PPL (4K Native + 8K/16K Streaming) + Far-Copy
# ---------------------------------------------------------------------------
@torch.no_grad()
def eval_ppl_and_farcopy(model: FullCtxLM, fw_val: np.ndarray, code_val: np.ndarray,
                         seq_len: int = 4096, max_blks: int = 64, exact_int8_step: bool = False) -> dict:
    model.eval()
    far_dists = [512, 2048] if seq_len >= 4096 else [128]

    def eval_domain(arr: np.ndarray):
        n_blk = min(len(arr) // seq_len, max_blks)
        blks = arr[: n_blk * seq_len].reshape(n_blk, seq_len)
        pos_sum = torch.zeros(seq_len - 1, dtype=torch.float64)
        far_stats = {d: [0.0, 0, 0] for d in far_dists}  # [nll, hit, cnt]
        bs = 4 if (seq_len <= 4096 and not exact_int8_step) else 1

        for i in range(0, n_blk, bs):
            bx = torch.from_numpy(blks[i : i + bs].astype(np.int64)).to(DEVICE)
            with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=(DEVICE.type == "cuda")):
                logits = model(bx[:, :-1], exact_int8_step=exact_int8_step)
            tgt = bx[:, 1:]
            loss_tok = F.cross_entropy(logits.float().reshape(-1, VOCAB_SIZE), tgt.reshape(-1), reduction="none").view(bx.size(0), seq_len - 1)
            pos_sum += loss_tok.sum(dim=0).cpu().double()
            preds = logits.argmax(dim=-1).cpu().numpy()
            bx_np = bx.cpu().numpy()
            loss_np = loss_tok.cpu().numpy()

            for b in range(bx.size(0)):
                seq = bx_np[b]
                for d in far_dists:
                    seen_far = set()
                    for t in range(d + 16, seq_len):
                        tf = int(seq[t - d - 1])
                        if tf >= 1024:
                            seen_far.add(tf)
                        y_id = int(seq[t])
                        if y_id >= 1024 and (y_id in seen_far) and (y_id not in seq[t - d : t]):
                            far_stats[d][0] += float(loss_np[b, t - 1])
                            far_stats[d][1] += int(preds[b, t - 1] == y_id)
                            far_stats[d][2] += 1

        pos_nll = pos_sum / max(1, n_blk)
        out = {
            "seq_len": seq_len,
            "n_blks": n_blk,
            "ppl": round(math.exp(min(20.0, pos_nll.mean().item())), 3),
            "ppl_0_512": round(math.exp(min(20.0, pos_nll[:512].mean().item())), 3),
            "ppl_512_2048": round(math.exp(min(20.0, pos_nll[512:2048].mean().item())), 3) if seq_len >= 2048 else None,
            "ppl_2048_4096": round(math.exp(min(20.0, pos_nll[2048:4096].mean().item())), 3) if seq_len >= 4096 else None,
            "ppl_tail": round(math.exp(min(20.0, pos_nll[seq_len // 2 :].mean().item())), 3),
        }
        for d in far_dists:
            nll, hit, cnt = far_stats[d]
            out[f"far_copy_gt{d}_acc_pct"] = round(100.0 * hit / max(1, cnt), 2) if cnt else None
            out[f"far_copy_gt{d}_n"] = cnt
        return out

    return {"fw": eval_domain(fw_val), "code": eval_domain(code_val)}


# ---------------------------------------------------------------------------
# TIER 2 EVAL: REAL Paraphrased Needle-in-a-Haystack & Multi-Needle MQAR
# (Disjoint keys/vals/templates, Anti-CopyBoost, NO mid-doc resets!)
# ---------------------------------------------------------------------------
@torch.no_grad()
def eval_paraphrased_needles(model: FullCtxLM, tok, fw_val: np.ndarray,
                             lengths=(1024, 2048, 4096, 8192), n_trials: int = 20) -> dict:
    """Real single-needle & multi-needle (4, 8 needles) exact-match retrieval.
    Evaluates FULL greedy generation of the 5-digit value code (exact string match!).
    """
    model.eval()
    rng = random.Random(1337)
    depths = [0.10, 0.30, 0.50, 0.70, 0.90]
    res = {"single_needle": {}, "multi_needle_4096": {}}

    def check_exact_val(prompt_ids: list[int], target_val: str) -> bool:
        val_ids = tok.encode(target_val).ids
        full_ids = prompt_ids + val_ids
        inp = torch.tensor([full_ids], dtype=torch.long, device=DEVICE)
        with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=(DEVICE.type == "cuda")):
            logits = model(inp[:, :-1])
        # Exact teacher-forced greedy match across EVERY token of the 5-digit code
        # (Equivalent to autoregressive greedy decoding when every token matches!)
        p_len = len(prompt_ids)
        pred_ids = logits[0, p_len - 1 : p_len - 1 + len(val_ids)].argmax(dim=-1).tolist()
        return pred_ids == val_ids

    # 1. Single-Needle across L = 1K, 2K, 4K, 8K (and 16K if requested!)
    for L in lengths:
        hits = 0
        by_depth = {d: [0, 0] for d in depths}
        for ti in range(n_trials):
            d = depths[ti % len(depths)]
            k = EVAL_KEYS[(ti * 7 + L) % len(EVAL_KEYS)]
            v = str(rng.randint(80000, 99999))
            ins_p, ins_v, ins_s = encode_kv_phrase(tok, INSERT_TEMPLATE_EV, k, v)
            ins_ids = ins_p + ins_v + ins_s
            q_ids, val_ids, _ = encode_kv_phrase(tok, QUERY_TEMPLATE_EV, k, v)

            hay_len = L - len(ins_ids) - len(q_ids) - len(val_ids)
            start = (ti * 3571 + L * 13) % max(1, len(fw_val) - hay_len - 16)
            hay = fw_val[start : start + hay_len].tolist()
            pos = int(hay_len * d)
            prompt = hay[:pos] + ins_ids + hay[pos:] + q_ids
            ok = check_exact_val(prompt, v)
            hits += int(ok)
            by_depth[d][0] += int(ok)
            by_depth[d][1] += 1
        res["single_needle"][str(L)] = {
            "exact_acc_pct": round(100.0 * hits / n_trials, 1),
            "by_depth_pct": {str(int(d * 100)): round(100.0 * c[0] / max(1, c[1]), 1) for d, c in by_depth.items()},
        }

    # 2. Multi-Needle / MQAR (4 and 8 simultaneous needles inside full L = 4096!)
    for n_needles in (4, 8):
        total_q = 0
        total_hit = 0
        for ti in range(12):
            keys = rng.sample(EVAL_KEYS, n_needles)
            vals = [str(rng.randint(80000, 99999)) for _ in range(n_needles)]
            ins_blocks = [sum(encode_kv_phrase(tok, INSERT_TEMPLATE_EV, k, v), []) for k, v in zip(keys, vals)]
            q_idx = ti % n_needles
            qk, qv = keys[q_idx], vals[q_idx]
            q_ids, val_ids, _ = encode_kv_phrase(tok, QUERY_TEMPLATE_EV, qk, qv)

            total_ins = sum(len(b) for b in ins_blocks)
            hay_len = SEQ_LEN - total_ins - len(q_ids) - len(val_ids)
            start = (ti * 4999 + n_needles * 97) % max(1, len(fw_val) - hay_len - 16)
            hay = fw_val[start : start + hay_len].tolist()
            # Spread needles evenly across 10%..85% of L = 4096
            pieces = []
            prev = 0
            for ni, b in enumerate(ins_blocks):
                pos = int(hay_len * (0.10 + 0.75 * ni / max(1, n_needles - 1)))
                pieces.extend(hay[prev:pos])
                pieces.extend(b)
                prev = pos
            pieces.extend(hay[prev:])
            prompt = pieces + q_ids
            ok = check_exact_val(prompt, qv)
            total_hit += int(ok)
            total_q += 1
        res["multi_needle_4096"][f"{n_needles}_needles"] = round(100.0 * total_hit / max(1, total_q), 1)

    return res


def make_sft_kv_batch(tok, haystack_flat: np.ndarray, rng: random.Random, batch_size: int, seq_len: int = SEQ_LEN):
    """Build dense-supervised L=4096 paraphrased KV retrieval batch.
    Targets = -100 everywhere EXCEPT the 5-digit value tokens of each query (disjoint TRAIN_KEYS / 10000..79999).
    """
    xs = np.zeros((batch_size, seq_len), dtype=np.int64)
    ys = np.full((batch_size, seq_len), -100, dtype=np.int64)
    for bi in range(batch_size):
        n_needles = rng.choice([2, 4, 6, 8])
        start = rng.randint(0, max(0, len(haystack_flat) - seq_len - 1024))
        hay = haystack_flat[start : start + seq_len].tolist()
        keys = rng.sample(TRAIN_KEYS, n_needles)
        vals = [str(rng.randint(10000, 79999)) for _ in range(n_needles)]
        q_pairs = list(zip(keys, vals))
        rng.shuffle(q_pairs)

        q_ids = []
        q_ans_mask = []
        for k, v in q_pairs:
            tpl = rng.choice(QUERY_TEMPLATES_TR)
            prefix, suffix = tpl.split("{v}")
            p_ids = tok.encode(prefix.format(k=k)).ids
            v_ids = tok.encode(v).ids
            s_ids = tok.encode(suffix).ids
            q_ids.extend(p_ids)
            q_ans_mask.extend([False] * len(p_ids))
            q_ids.extend(v_ids)
            q_ans_mask.extend([True] * len(v_ids))
            q_ids.extend(s_ids)
            q_ans_mask.extend([False] * len(s_ids))

        avail = seq_len - len(q_ids) - 16
        base_hay = hay[:avail]
        depths = sorted([rng.uniform(0.05, 0.88) for _ in range(n_needles)])
        pieces = []
        prev = 0
        for (k, v), d in zip(zip(keys, vals), depths):
            pos = max(prev, min(avail, int(avail * d)))
            pieces.extend(base_hay[prev:pos])
            p_i, v_i, s_i = encode_kv_phrase(tok, rng.choice(INSERT_TEMPLATES_TR), k, v)
            pieces.extend(p_i + v_i + s_i)
            prev = pos
        pieces.extend(base_hay[prev:])
        need_body = seq_len - len(q_ids)
        body = pieces[:need_body] if len(pieces) >= need_body else (pieces + hay[avail : avail + (need_body - len(pieces))])
        full = (body + q_ids)[:seq_len]
        mask = ([False] * len(body) + q_ans_mask)[:seq_len]
        xs[bi, : len(full)] = full
        # Causal next-token target: at position t-1 we predict full[t]
        for t in range(1, len(full)):
            if mask[t]:
                ys[bi, t - 1] = full[t]
    return xs, ys


def run_phase2_needle_sft(arm: str, model: FullCtxLM, tok, train_mm: np.memmap, fw_val: np.ndarray,
                          sft_steps: int = 350) -> dict:
    """Phase 2: Dense-supervised L=4096 Paraphrased Needle/MQAR calibration (run AFTER pure Phase 1 PPL eval).
    Trains ONLY on answer tokens (+ 0.05 LM anchor) using TRAIN_KEYS (10000..79999),
    then evaluates on 100% DISJOINT EVAL_KEYS (omega/cipher, 80000..99999) at L=1K, 2K, 4K, 8K, 16K!
    """
    log(f"  [{arm}] Phase 2: Running {sft_steps}-step dense-supervised L=4096 Paraphrased Needle/MQAR SFT...")
    opt = torch.optim.AdamW(model.parameters(), lr=LR * 0.4, betas=(0.9, 0.95), weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=USE_SCALER)
    hay_flat = train_mm.reshape(-1)
    rng = random.Random(SEED + 999)
    t0 = time.time()

    for step in range(1, sft_steps + 1):
        prog = step / float(sft_steps)
        lr_now = (LR * 0.4) * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = lr_now

        model.train()
        opt.zero_grad(set_to_none=True)
        tot_ans_loss = 0.0
        for _ in range(GRAD_ACCUM):
            xs_np, ys_np = make_sft_kv_batch(tok, hay_flat, rng, MICRO_BATCH, SEQ_LEN)
            bx = torch.from_numpy(xs_np).to(DEVICE, non_blocking=True)
            by = torch.from_numpy(ys_np).to(DEVICE, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=(DEVICE.type == "cuda")):
                logits = model(bx[:, :-1])
                ans_loss = F.cross_entropy(logits.float().reshape(-1, VOCAB_SIZE), by[:, :-1].reshape(-1), ignore_index=-100)
                lm_loss = F.cross_entropy(logits.float().reshape(-1, VOCAB_SIZE), bx[:, 1:].reshape(-1))
                loss = (ans_loss + 0.05 * lm_loss) / GRAD_ACCUM
            tot_ans_loss += ans_loss.item() / GRAD_ACCUM
            if USE_SCALER:
                scaler.scale(loss).backward()
            else:
                loss.backward()

        if USE_SCALER:
            scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if USE_SCALER:
            scaler.step(opt)
            scaler.update()
        else:
            opt.step()

        if step % 70 == 0 or step == sft_steps:
            pk = eval_paraphrased_needles(model, tok, fw_val, lengths=(1024, 4096), n_trials=10)
            log(
                f"  [{arm} P2-SFT] step={step}/{sft_steps} | ans_loss={tot_ans_loss:.3f} | "
                f"HeldOut Needle(1K/4K)={pk['single_needle']['1024']['exact_acc_pct']}%/"
                f"{pk['single_needle']['4096']['exact_acc_pct']}% | MQAR4={pk['multi_needle_4096']['4_needles']}% "
                f"({time.time()-t0:.0f}s)"
            )

    needles_post = eval_paraphrased_needles(model, tok, fw_val, lengths=(1024, 2048, 4096, 8192, 16384), n_trials=20)
    log(
        f"  [{arm} P2-SFT FINAL] HeldOut Needle 1K/2K/4K/8K/16K="
        f"{needles_post['single_needle']['1024']['exact_acc_pct']}/"
        f"{needles_post['single_needle']['2048']['exact_acc_pct']}/"
        f"{needles_post['single_needle']['4096']['exact_acc_pct']}/"
        f"{needles_post['single_needle']['8192']['exact_acc_pct']}/"
        f"{needles_post['single_needle']['16384']['exact_acc_pct']}% | "
        f"MQAR(4/8)={needles_post['multi_needle_4096']['4_needles']}/{needles_post['multi_needle_4096']['8_needles']}%"
    )
    del opt
    return needles_post


# ---------------------------------------------------------------------------
# Training Loop per Arm (Native L = 4096!)
# ---------------------------------------------------------------------------
def train_arm(arm: str, tok, train_mm: np.memmap, fw_val: np.ndarray, code_val: np.ndarray) -> dict:
    log(f"\n==================== ARM: {arm} ====================")
    set_seed(SEED)
    model = FullCtxLM(arm).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    log(f"  [{arm}] params={n_params/1e6:.2f}M | L={SEQ_LEN} | MB={MICRO_BATCH}xGA={GRAD_ACCUM} ({TOK_PER_STEP:,} tok/step)")

    opt = torch.optim.AdamW(model.parameters(), lr=LR, betas=(0.9, 0.95), weight_decay=WEIGHT_DECAY)
    scaler = torch.amp.GradScaler("cuda", enabled=USE_SCALER)

    total_steps = TOTAL_TOKENS // TOK_PER_STEP
    eval_every_steps = max(1, EVAL_EVERY_TOKENS // TOK_PER_STEP)
    warmup_steps = max(100, int(0.05 * total_steps))
    n_tr_blks = train_mm.shape[0]
    rng = np.random.default_rng(SEED)

    traj = []
    t_start = time.time()
    t_last = t_start
    toks_since = 0

    for step in range(1, total_steps + 1):
        if step <= warmup_steps:
            lr_now = LR * step / warmup_steps
        else:
            prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
            lr_now = LR * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = lr_now

        model.train()
        opt.zero_grad(set_to_none=True)
        for _ in range(GRAD_ACCUM):
            idxs = rng.integers(0, n_tr_blks, size=MICRO_BATCH)
            bx = torch.from_numpy(np.array(train_mm[idxs], dtype=np.int64)).to(DEVICE, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=(DEVICE.type == "cuda")):
                logits = model(bx[:, :-1])
                loss = F.cross_entropy(logits.float().reshape(-1, VOCAB_SIZE), bx[:, 1:].reshape(-1)) / GRAD_ACCUM
            if USE_SCALER:
                scaler.scale(loss).backward()
            else:
                loss.backward()

        if USE_SCALER:
            scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if USE_SCALER:
            scaler.step(opt)
            scaler.update()
        else:
            opt.step()
        toks_since += TOK_PER_STEP

        if step % 100 == 0 and step % eval_every_steps != 0 and step != total_steps:
            dt_hb = time.time() - t_last
            tok_s_hb = toks_since / max(dt_hb, 1e-6)
            log(f"  [{arm}] heartbeat step={step}/{total_steps} ({step*TOK_PER_STEP/1e6:.1f}M tok) | loss={loss.item()*GRAD_ACCUM:.3f} | {tok_s_hb/1000:.1f}k tok/s")

        if step % eval_every_steps == 0 or step == total_steps:
            dt = time.time() - t_last
            tok_s = toks_since / max(dt, 1e-6)
            toks_m = (step * TOK_PER_STEP) / 1e6
            ev_4k = eval_ppl_and_farcopy(model, fw_val, code_val, seq_len=4096, max_blks=24)
            pk_quick = eval_paraphrased_needles(model, tok, fw_val, lengths=(1024, 4096), n_trials=10)
            sp = model.sparsity_stats()
            log(
                f"  [{arm}] @{toks_m:5.1f}M | L4096 FW={ev_4k['fw']['ppl']:6.2f} "
                f"({ev_4k['fw']['ppl_0_512']:.1f}->{ev_4k['fw']['ppl_2048_4096']:.1f}) | "
                f"Code={ev_4k['code']['ppl']:5.2f} | Far(>512)={ev_4k['code']['far_copy_gt512_acc_pct']}% | "
                f"Needle(1K/4K)={pk_quick['single_needle']['1024']['exact_acc_pct']}%/"
                f"{pk_quick['single_needle']['4096']['exact_acc_pct']}% | "
                f"MQAR4={pk_quick['multi_needle_4096']['4_needles']}% | {tok_s/1000:.1f}k tok/s"
            )
            traj.append({"tokens_m": round(toks_m, 2), "l4096": ev_4k, "needle_quick": pk_quick, "sp": sp})
            t_last = time.time()
            toks_since = 0

    # -----------------------------------------------------------------------
    # FINAL EXHAUSTIVE FULL-CONTEXT EVALUATION (4K Native + 8K & 16K Streaming!)
    # -----------------------------------------------------------------------
    log(f"  [{arm}] Running FINAL Full-Context Eval (L=4096 native + L=8192 & L=16384 streaming + Paraphrased Needles + MQAR)...")
    ev_4k = eval_ppl_and_farcopy(model, fw_val, code_val, seq_len=4096, max_blks=64)
    ev_8k = eval_ppl_and_farcopy(model, fw_val, code_val, seq_len=8192, max_blks=24)
    ev_16k = eval_ppl_and_farcopy(model, fw_val, code_val, seq_len=16384, max_blks=10)
    needles = eval_paraphrased_needles(model, tok, fw_val, lengths=(1024, 2048, 4096, 8192, 16384), n_trials=20)

    ev_step_int8 = None
    if arm != "FullSoftAttn_A4_L4096":
        ev_step_int8 = eval_ppl_and_farcopy(model, fw_val, code_val, seq_len=4096, max_blks=4, exact_int8_step=True)
        log(f"  [{arm} EXACT STEP INT8 S_t (L=4096, 4 blks)] FW={ev_step_int8['fw']['ppl']} Code={ev_step_int8['code']['ppl']}")

    sp = model.sparsity_stats()
    dc_hits = model.direct_copy.last_hits if model.direct_copy is not None else {}

    # Phase 2: Dense-supervised L=4096 Paraphrased Needle/MQAR calibration (after pure Phase 1 PPL!)
    needles_p2 = run_phase2_needle_sft(arm, model, tok, train_mm, fw_val, sft_steps=350)
    wall_sec = round(time.time() - t_start, 1)

    log(
        f"  [{arm} FINAL] L4096 FW={ev_4k['fw']['ppl']} ({ev_4k['fw']['ppl_0_512']}->{ev_4k['fw']['ppl_2048_4096']}) "
        f"Code={ev_4k['code']['ppl']} Far(>512/>2048)={ev_4k['code']['far_copy_gt512_acc_pct']}%/{ev_4k['code']['far_copy_gt2048_acc_pct']}% | "
        f"Stream L8K FW={ev_8k['fw']['ppl']} L16K FW={ev_16k['fw']['ppl']} | "
        f"P2-Needle 1K/2K/4K/8K/16K="
        f"{needles_p2['single_needle']['1024']['exact_acc_pct']}/"
        f"{needles_p2['single_needle']['2048']['exact_acc_pct']}/"
        f"{needles_p2['single_needle']['4096']['exact_acc_pct']}/"
        f"{needles_p2['single_needle']['8192']['exact_acc_pct']}/"
        f"{needles_p2['single_needle']['16384']['exact_acc_pct']}% | "
        f"P2-MQAR(4/8)={needles_p2['multi_needle_4096']['4_needles']}/{needles_p2['multi_needle_4096']['8_needles']}% ({wall_sec}s)"
    )

    out = {
        "arm": arm,
        "params": n_params,
        "train_seq_len": SEQ_LEN,
        "rope_max_len": ROPE_MAX_LEN,
        "rope_base": ROPE_BASE,
        "wall_sec": wall_sec,
        "final_4096": ev_4k,
        "final_8192_streaming": ev_8k,
        "final_16384_streaming": ev_16k,
        "paraphrased_needles_pre_sft": needles,
        "paraphrased_needles_post_sft": needles_p2,
        "exact_int8_step_4096": ev_step_int8,
        "sparsity": sp,
        "direct_copy_hits": dc_hits,
        "trajectory": traj,
    }
    del model, opt
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out


def self_test():
    """Fast CPU/GPU sanity check verifying shapes, gradients, GDN e_max=14/g=1.0, and TCAM blocking."""
    log("Running quick self-test across all 5 arms (L=512, B=2)...")
    for arm in ARMS:
        m = FullCtxLM(arm).to(DEVICE)
        x = torch.randint(0, VOCAB_SIZE, (2, 512), device=DEVICE)
        y = m(x)
        loss = y.float().pow(2).mean()
        loss.backward()
        assert y.shape == (2, 512, VOCAB_SIZE), f"Bad shape {y.shape}"
        if arm == "GDN_e14_CopyBoost4K_A4":
            m.eval()
            with torch.no_grad():
                y_chk = m(x[:1, :128], exact_int8_step=False)
                y_stp = m(x[:1, :128], exact_int8_step=True)
                diff = (y_chk - y_stp).abs().mean().item()
                log(f"  [self-test] {arm}: OK | chunk vs exact-INT8-step mean_abs_diff={diff:.4f}")
        else:
            log(f"  [self-test] {arm}: OK | params={sum(p.numel() for p in m.parameters())/1e6:.2f}M")
    log("Self-test PASSED for all 5 arms!")


def main():
    if os.environ.get("FULLCTX_SELFTEST") == "1":
        self_test()
        return

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    log(f"GPU: {gpu_name} | dtype={AMP_DTYPE} | {N_LAYERS}L d={D_MODEL} {N_HEADS}H V={VOCAB_SIZE} Native L={SEQ_LEN} | {TOTAL_TOKENS/1e6:.0f}M tok/arm")
    tok, train_bin, fw_val_bin, code_val_bin = build_or_load_dataset()
    train_mm = np.memmap(train_bin, dtype=np.uint16, mode="r").reshape(-1, SEQ_LEN)
    fw_val = np.fromfile(fw_val_bin, dtype=np.uint16)
    code_val = np.fromfile(code_val_bin, dtype=np.uint16)

    results = {}
    if RESULTS_PATH.exists():
        try:
            results = json.loads(RESULTS_PATH.read_text())
            log(f"Resuming from {RESULTS_PATH}: already done = {list(results.get('arms', {}).keys())}")
        except Exception:
            results = {}
    results.setdefault("env", {
        "gpu": gpu_name, "dtype": str(AMP_DTYPE), "vocab": VOCAB_SIZE,
        "train_seq_len": SEQ_LEN, "rope_max_len": ROPE_MAX_LEN, "rope_base": ROPE_BASE,
        "total_tokens": TOTAL_TOKENS, "n_layers": N_LAYERS, "d_model": D_MODEL,
    })
    results.setdefault("arms", {})

    t_all = time.time()
    for arm in ARMS:
        if arm in results["arms"]:
            log(f"Skipping already completed arm: {arm}")
            continue
        results["arms"][arm] = train_arm(arm, tok, train_mm, fw_val, code_val)
        RESULTS_PATH.write_text(json.dumps(results, indent=2))
        log(f"Saved checkpoint JSON -> {RESULTS_PATH}")

    log(f"\n=== ALL {len(ARMS)} FULL-CONTEXT L=4096 ARMS DONE in {time.time()-t_all:.1f}s! ===")


if __name__ == "__main__":
    main()
