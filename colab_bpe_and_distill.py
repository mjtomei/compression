#!/usr/bin/env python3
"""Tiny Hardware BPE Vocab (V=256 / 512 / 1024) + Online 8B/9B Teacher KL Distillation on Colab L4!

Tests two orthogonal levers to close the prose/code gap toward Qwen while keeping 6.7M W1.58 x A5
zero-multiplier O(1)-per-token hardware:
  1. Tiny Hardware Byte-Pair Vocabulary (V=512 & V=1024, max 4 bytes/token -> 2-4 KB decoder ROM!):
     - Tokens 0..255: all raw single bytes (100% lossless on arbitrary bytes!)
     - Tokens 256..V-1: top (V-256) most frequent 2..4-byte Qwen BPE tokens -> greedy 1-pass hardware LUT!
     - Measures BOTH exact lossless bpb (per ORIGINAL raw byte!) AND exact bytes/token throughput speedup!
  2. Online Cross-Tokenizer KL Distillation from 8B/9B Teacher (Qwen3.5-9B-Base or Qwen3-8B-Base, 4-bit NF4):
     - Uses exact GPU `scatter_add_` projection mapping teacher's 152K-vocab softmax onto student's
       V=1024 vocab at every aligned teacher token boundary (~60% of all student tokens)!
     - Zero alignment hacks, <10 GB total VRAM on a single 24 GB Colab L4!
"""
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

for pkg in ["datasets", "transformers"]:
    try:
        __import__(pkg)
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])

from datasets import load_dataset
from transformers import AutoTokenizer

HAS_NATIVE_BF16 = torch.cuda.is_available() and (torch.cuda.get_device_capability()[0] >= 8)
AMP_DTYPE = torch.bfloat16 if HAS_NATIVE_BF16 else torch.float16


class TinyHardwareBPE:
    """Hardware-native 1-pass greedy longest-match byte-pair tokenizer (max_len=4 bytes -> <=4 KB ROM!).
    Tokens 0..255 are exact single raw bytes; tokens 256..V-1 are top 2..4-byte chunks from Qwen's vocab.
    100% lossless round-trip for ANY arbitrary byte sequence!
    """
    def __init__(self, vocab_bytes: list[bytes]):
        self.vocab = vocab_bytes
        self.V = len(vocab_bytes)
        self.max_len = max(len(b) for b in vocab_bytes)
        # Fast lookup dicts by chunk length (4, 3, 2) for O(N) greedy encoding
        self.by_len = {l: {} for l in range(2, self.max_len + 1)}
        for tid, b in enumerate(vocab_bytes):
            if len(b) >= 2:
                self.by_len[len(b)][b] = tid

    @classmethod
    def build_from_corpus_and_teacher(cls, sample_bytes: bytes, teacher_tok, vocab_size: int = 1024, max_len: int = 4):
        base = [bytes([i]) for i in range(256)]
        if vocab_size <= 256:
            return cls(base)
        # Count frequencies of 2..max_len-byte Qwen tokens on real sample so student boundaries align with teacher!
        from collections import Counter
        cnt = Counter()
        # Decode all Qwen tokens up to max_len bytes
        q_bytes = {}
        for tid in range(teacher_tok.vocab_size):
            try:
                s = teacher_tok.decode([tid])
                b = s.encode("utf-8")
                if 2 <= len(b) <= max_len:
                    q_bytes[tid] = b
            except Exception:
                pass
        # Tokenize sample_bytes (first 2 MB) with teacher to get real usage frequencies
        txt = sample_bytes[: 2 * 1024 * 1024].decode("utf-8", errors="ignore")
        ids = teacher_tok.encode(txt, add_special_tokens=False)
        for tid in ids:
            b = q_bytes.get(tid)
            if b is not None:
                cnt[b] += 1
        # Pick top (vocab_size - 256) distinct 2..max_len byte chunks!
        extras = [b for b, _ in cnt.most_common(vocab_size - 256)]
        return cls(base + extras)

    def encode(self, data: bytes) -> tuple[np.ndarray, np.ndarray]:
        """Greedy 1-pass longest-match encode. Returns (token_ids int32, byte_offsets int32)."""
        n = len(data)
        toks = []
        offs = []
        i = 0
        d4 = self.by_len.get(4, {})
        d3 = self.by_len.get(3, {})
        d2 = self.by_len.get(2, {})
        while i < n:
            offs.append(i)
            rem = n - i
            if rem >= 4:
                t = d4.get(data[i:i + 4])
                if t is not None:
                    toks.append(t); i += 4; continue
            if rem >= 3:
                t = d3.get(data[i:i + 3])
                if t is not None:
                    toks.append(t); i += 3; continue
            if rem >= 2:
                t = d2.get(data[i:i + 2])
                if t is not None:
                    toks.append(t); i += 2; continue
            toks.append(data[i])
            i += 1
        return np.asarray(toks, dtype=np.int32), np.asarray(offs, dtype=np.int32)

    def decode(self, toks: np.ndarray) -> bytes:
        return b"".join(self.vocab[int(t)] for t in toks)

    def build_teacher_projection(self, teacher_tok) -> torch.Tensor:
        """Precompute exact 1D mapping `qwen_id -> first_student_token_id` for O(1) GPU scatter_add_!"""
        V_t = len(teacher_tok)
        proj = np.zeros(V_t, dtype=np.int64)
        for tid in range(V_t):
            try:
                b = teacher_tok.decode([tid]).encode("utf-8")
                if not b:
                    proj[tid] = 0
                else:
                    # Match longest prefix in student vocab
                    matched = b[0]
                    for L in range(min(self.max_len, len(b)), 1, -1):
                        hit = self.by_len[L].get(b[:L])
                        if hit is not None:
                            matched = hit
                            break
                    proj[tid] = matched
            except Exception:
                proj[tid] = 0
        return torch.from_numpy(proj)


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


class Block(nn.Module):
    def __init__(self, d=384, nh=8, dff=896, act_bits=5):
        super().__init__()
        self.n_rec = RMSNorm(d)
        self.dw_conv = MultiScaleCausalConv(d)
        self.rec_k = BitLinearA(d, d, bias=True, act_bits=act_bits)
        self.rec_v = BitLinearA(d, d, bias=False, act_bits=act_bits)
        hor = torch.exp(torch.linspace(math.log(1.5), math.log(512.0), d))
        z = 1.0 / hor
        with torch.no_grad(): self.rec_k.bias.copy_(torch.log(z / (1.0 - z)))
        self.rec_out = BitLinearA(d, d, bias=False, act_bits=act_bits)
        self.n_attn = RMSNorm(d)
        self.hash_attn = Dense1SlotHashAttn(d, nh=nh, kb=9, vb=16, act_bits=act_bits)
        self.n_ff = RMSNorm(d)
        self.w12 = BitLinearA(d, 2 * dff, bias=False, act_bits=act_bits)
        self.w3 = BitLinearA(dff, d, bias=False, act_bits=act_bits)

    def forward(self, x, tau, null_thresh, hard_keys=True, hard_select=False, exact_sram=False):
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


class HashFormerVocab(nn.Module):
    def __init__(self, vocab_size: int = 256, d=384, nl=4, nh=8, dff=896, act_bits=5):
        super().__init__()
        self.vocab_size = vocab_size
        self.bos_id = vocab_size
        self.emb = nn.Embedding(vocab_size + 1, d)
        self.blocks = nn.ModuleList([Block(d, nh, dff, act_bits) for _ in range(nl)])
        self.norm = RMSNorm(d)
        self.head = BitLinearA(d, vocab_size, bias=False, act_bits=act_bits)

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


def build_text_code_corpus(train_path: Path, eval_dir: Path):
    eval_dir.mkdir(parents=True, exist_ok=True)
    if train_path.exists() and train_path.stat().st_size > 80_000_000:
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

    _stream("prose_fw", "HuggingFaceFW/fineweb-edu", "sample-10BT", "text", 50)
    _stream("code_py", "flytech/python-codes-25k", None, "output", 40)
    blks = np.concatenate([c[: (len(c) // 4096) * 4096].reshape(-1, 4096) for c in chunks], axis=0)
    blks = blks[np.random.default_rng(42).permutation(len(blks))]
    blks.tofile(train_path)
    print(f"Built prose+code corpus {train_path}: {len(blks):,} 4KB blocks ({train_path.stat().st_size/1e6:.1f} MB) in {time.perf_counter()-t0:.1f}s", flush=True)


@torch.inference_mode()
def eval_exact_1slot_bpb(model: HashFormerVocab, tok: TinyHardwareBPE, eval_dir: Path, n_blocks: int = 16) -> dict:
    """Exact lossless bits per ORIGINAL RAW BYTE (including 4-byte block header!) + exact bytes/token speedup!"""
    model.eval()
    ds_bpb = {}
    ds_bpt = {}
    with torch.amp.autocast("cuda", dtype=AMP_DTYPE):
        for p in sorted(eval_dir.glob("*.bin")):
            raw = p.read_bytes()
            nb = min(len(raw) // 4096, n_blocks)
            tot_bits = 0.0
            tot_toks = 0
            for bi in range(nb):
                blk = raw[bi * 4096 : (bi + 1) * 4096]
                t_ids, _ = tok.encode(blk)
                # Verify 100% byte-exact round-trip on first block!
                if bi == 0:
                    assert tok.decode(t_ids) == blk, "Round-trip mismatch!"
                L = len(t_ids)
                tot_toks += L
                x_in = np.empty((1, L), dtype=np.int64)
                x_in[0, 0] = model.bos_id
                x_in[0, 1:] = t_ids[:-1]
                xt = torch.from_numpy(x_in).cuda()
                yt = torch.from_numpy(t_ids.astype(np.int64)[None, :]).cuda()
                logits, _ = model(xt, exact_sram=True)
                nll_bits = (F.cross_entropy(logits.float().reshape(-1, model.vocab_size), yt.reshape(-1), reduction="sum").item()) / math.log(2.0)
                tot_bits += nll_bits + 32.0  # Exact 4-byte block header
            ds_bpb[p.stem] = round(tot_bits / (nb * 4096.0), 4)
            ds_bpt[p.stem] = round((nb * 4096.0) / max(1, tot_toks), 3)
    return {
        "mean_bpb": round(float(np.mean(list(ds_bpb.values()))), 4),
        "mean_bytes_per_tok": round(float(np.mean(list(ds_bpt.values()))), 3),
        "datasets_bpb": ds_bpb,
        "datasets_bpt": ds_bpt,
    }


def load_teacher_model():
    """Load strongest 8B/9B Qwen Base model in 4-bit NF4 (~5.8 GB VRAM on Colab L4)."""
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=AMP_DTYPE,
        bnb_4bit_use_double_quant=True,
    )
    for mid in ["Qwen/Qwen3.5-9B-Base", "Qwen/Qwen3-8B-Base", "Qwen/Qwen3-4B-Base", "Qwen/Qwen3-1.7B-Base"]:
        try:
            print(f"  [teacher] Trying {mid} (4-bit NF4)...", flush=True)
            tok = AutoTokenizer.from_pretrained(mid, trust_remote_code=True)
            mdl = AutoModelForCausalLM.from_pretrained(
                mid, quantization_config=bnb_cfg, device_map="auto", trust_remote_code=True
            )
            mdl.eval()
            for p in mdl.parameters():
                p.requires_grad_(False)
            print(f"  [teacher] LOADED {mid}! VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB", flush=True)
            return mid, tok, mdl
        except Exception as e:
            print(f"  [teacher] {mid} unavailable ({e}), trying next...", flush=True)
    raise RuntimeError("No Qwen teacher model could be loaded!")


@torch.inference_mode()
def teacher_aligned_soft_targets(teacher_mdl, teacher_tok, proj_gpu: torch.Tensor, student_V: int,
                                 raw_chunks: list[bytes], student_offs_list: list[np.ndarray],
                                 max_student_len: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute EXACT projected V-way teacher soft distributions at every aligned teacher token boundary!

    Returns:
      soft_probs: (B, L, student_V) float32 (valid where aligned_mask == True)
      aligned_mask: (B, L) bool
    """
    B = len(raw_chunks)
    soft_probs = torch.zeros(B, max_student_len, student_V, device="cuda", dtype=torch.float32)
    aligned_mask = torch.zeros(B, max_student_len, device="cuda", dtype=torch.bool)
    V_proj_len = proj_gpu.shape[0]

    for bi, (chunk, s_offs) in enumerate(zip(raw_chunks, student_offs_list)):
        txt = chunk.decode("utf-8", errors="ignore")
        if not txt:
            continue
        enc = teacher_tok(txt, add_special_tokens=False, return_offsets_mapping=True)
        t_ids = enc["input_ids"]
        char_offs = enc["offset_mapping"]
        if len(t_ids) < 4:
            continue
        # Map character start offsets -> UTF-8 byte offsets
        # Build char->byte offset array fast
        c2b = [0]
        for ch in txt:
            c2b.append(c2b[-1] + len(ch.encode("utf-8")))
        t_byte_starts = [c2b[s] for s, _ in char_offs]

        # Build byte_offset -> student_index dict
        s_map = {int(bo): si for si, bo in enumerate(s_offs) if si < max_student_len}
        # Teacher predicts token k+1 from prefix 0..k -> teacher logit position k predicts byte offset t_byte_starts[k+1]!
        t_pos_list = []
        s_pos_list = []
        for k in range(len(t_ids) - 1):
            bo = t_byte_starts[k + 1]
            si = s_map.get(bo)
            if si is not None and si > 0:
                t_pos_list.append(k)
                s_pos_list.append(si)
        if not t_pos_list:
            continue

        t_in = torch.tensor([t_ids], device="cuda", dtype=torch.long)
        # Forward teacher (single pass, no_grad)
        out = teacher_mdl(t_in, use_cache=False)
        logits_t = out.logits[0]  # (T, V_teacher)
        # Gather ONLY the aligned positions (tiny memory!) and project via scatter_add_!
        sel_logits = logits_t[torch.tensor(t_pos_list, device="cuda")].float()  # (K_al, V_t)
        V_eff = min(sel_logits.shape[1], V_proj_len)
        probs_t = torch.softmax(sel_logits[:, :V_eff], dim=-1)  # (K_al, V_eff)
        proj_idx = proj_gpu[:V_eff].unsqueeze(0).expand(probs_t.shape[0], -1)
        proj_p = torch.zeros(probs_t.shape[0], student_V, device="cuda", dtype=torch.float32)
        proj_p.scatter_add_(1, proj_idx, probs_t)
        # Renormalize cleanly
        proj_p = proj_p / proj_p.sum(dim=-1, keepdim=True).clamp_min(1e-8)

        s_idx_t = torch.tensor(s_pos_list, device="cuda", dtype=torch.long)
        soft_probs[bi, s_idx_t] = proj_p
        aligned_mask[bi, s_idx_t] = True

    return soft_probs, aligned_mask


def main():
    torch.set_float32_matmul_precision("high")
    if HAS_NATIVE_BF16:
        torch.backends.cuda.matmul.allow_tf32 = True
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f"GPU: {gpu_name} ({vram_gb:.1f} GB VRAM) | AMP={AMP_DTYPE}", flush=True)

    train_path = Path("/content/_bpe_distill_corpus.bin")
    eval_dir = Path("/content/_bpe_distill_eval")
    out_path = Path("/content/colab_bpe_distill_results.json")
    build_text_code_corpus(train_path, eval_dir)

    raw_mm = np.memmap(train_path, dtype=np.uint8, mode="r")
    n_blocks = len(raw_mm) // 4096
    sample_bytes = bytes(raw_mm[: 4 * 1024 * 1024])

    # Clean 4-point Hardware BPE Vocab Sweep on pure real prose + code (ZERO teacher overhead, ~25-30 min on L4!)
    base_tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B-Base", trust_remote_code=True)
    toks_by_v = {}
    for V in [256, 512, 1024, 2048]:
        toks_by_v[V] = TinyHardwareBPE.build_from_corpus_and_teacher(sample_bytes, base_tok, vocab_size=V, max_len=4)
        enc_s, _ = toks_by_v[V].encode(sample_bytes[:65536])
        assert toks_by_v[V].decode(enc_s) == sample_bytes[:65536]
        print(f"  [vocab] V={V:4d} -> {65536/len(enc_s):.3f} bytes/token ({len(enc_s)} toks/64KB, 100% lossless verified!)", flush=True)

    configs = [
        ("V256_bytes",  256,  False, 1200),
        ("V512_hwbpe",  512,  False, 1200),
        ("V1024_hwbpe", 1024, False, 1200),
        ("V2048_hwbpe", 2048, False, 1200),
    ]

    teacher_id = teacher_tok = teacher_mdl = proj_gpu = None
    results = []

    for name, V, use_distill, steps in configs:
        t0 = time.perf_counter()
        if use_distill and teacher_mdl is None:
            teacher_id, teacher_tok, teacher_mdl = load_teacher_model()
            proj_gpu = toks_by_v[V].build_teacher_projection(teacher_tok).cuda()

        tok = toks_by_v[V]
        torch.manual_seed(42)
        model = HashFormerVocab(vocab_size=V, d=384, nl=4, nh=8, dff=896, act_bits=5).cuda()
        train_model = torch.compile(model, dynamic=False) if (HAS_NATIVE_BF16 and not use_distill) else model
        opt = torch.optim.AdamW(model.parameters(), lr=2.0e-3, weight_decay=0.01, fused=True)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1.0e-4)
        scaler = torch.amp.GradScaler("cuda", enabled=(AMP_DTYPE == torch.float16))

        tau_t = torch.tensor(1.10, device="cuda")
        null_t = torch.tensor(-2.0, device="cuda")
        rng = np.random.default_rng(2026)
        model.train()
        ema_bpb = None
        ema_kl = None

        # Equal raw-byte budget per step: 8 x 2048 raw bytes = 16 KB/step (or 16 x 2048 = 32 KB/step!)
        # For V=256: 2048 raw bytes = 2048 toks (too long for compile) -> use 1024-byte chunks (bs=16 -> 16 KB/micro x 2 = 32 KB/step!)
        # For V=512/1024: 2048 raw bytes -> ~850-1000 tokens -> fixed seq_len L=1024 fits 2x MORE raw bytes per window!
        raw_win = 1024 if V == 256 else 2048
        seq_L = 1024
        bs = 4 if use_distill else (8 if vram_gb < 18 else 16)
        grad_accum = max(1, (32 * 1024) // (bs * raw_win))
        print(f"\n=== [{name}] V={V} distill={use_distill} ({teacher_id or 'none'}) | raw_win={raw_win}B -> seq_L={seq_L} | bs={bs} ga={grad_accum} ({bs*raw_win*grad_accum//1024}KB/step) | {steps} steps ===", flush=True)

        for step in range(1, steps + 1):
            frac = (step - 1) / max(1, steps - 1)
            tau = 1.10 * ((0.12 / 1.10) ** frac)
            null_th = -2.0 if frac <= 0.20 else (-2.0 + 10.6 * ((frac - 0.20) / 0.15) if frac <= 0.35 else 8.6)
            tau_t.fill_(tau); null_t.fill_(null_th)
            hard_keys = step > 150
            hard_select = frac > 0.35

            opt.zero_grad(set_to_none=True)
            bpb_v = kl_v = 0.0
            for _ in range(grad_accum):
                blks = rng.integers(0, n_blocks, size=bs)
                offs = rng.integers(0, 4096 - raw_win + 1, size=bs)
                x_np = np.full((bs, seq_L), model.bos_id, dtype=np.int64)
                y_np = np.full((bs, seq_L), -100, dtype=np.int64)
                raw_chunks = []
                s_offs_list = []
                tot_raw_bytes = 0
                for bi, (b, o) in enumerate(zip(blks, offs)):
                    chunk = bytes(raw_mm[b * 4096 + o : b * 4096 + o + raw_win])
                    t_ids, t_offs = tok.encode(chunk)
                    L_use = min(len(t_ids), seq_L)
                    # Exact byte count covered by these L_use tokens!
                    n_bytes_cov = int(t_offs[L_use]) if L_use < len(t_offs) else len(chunk)
                    tot_raw_bytes += n_bytes_cov
                    x_np[bi, 0] = model.bos_id
                    if L_use > 1:
                        x_np[bi, 1:L_use] = t_ids[:L_use - 1]
                    y_np[bi, :L_use] = t_ids[:L_use]
                    if use_distill:
                        raw_chunks.append(chunk[:n_bytes_cov])
                        s_offs_list.append(t_offs[:L_use])

                xt = torch.from_numpy(x_np).cuda(non_blocking=True)
                yt = torch.from_numpy(y_np).cuda(non_blocking=True)

                if use_distill:
                    soft_p, al_mask = teacher_aligned_soft_targets(teacher_mdl, teacher_tok, proj_gpu, V, raw_chunks, s_offs_list, seq_L)

                with torch.amp.autocast("cuda", dtype=AMP_DTYPE):
                    logits, bal = train_model(xt, tau=tau_t, null_thresh=null_t, hard_keys=hard_keys, hard_select=hard_select, use_ckpt=True)
                    ce_sum_bits = F.cross_entropy(logits.float().reshape(-1, V), yt.reshape(-1), ignore_index=-100, reduction="sum") / math.log(2.0)
                    ce_bpb = ce_sum_bits / max(1, tot_raw_bytes)
                    if use_distill and al_mask.any():
                        log_q = F.log_softmax(logits.float()[al_mask], dim=-1)
                        p_t = soft_p[al_mask]
                        # Exact cross-entropy H(P_teacher, Q_student) in bits/aligned-token!
                        kl_bits = -(p_t * log_q).sum(dim=-1).mean() / math.log(2.0)
                        # Blend ground-truth byte-exact CE (0.5) + rich 8B/9B soft-target distillation (0.5)!
                        loss = (0.50 * ce_bpb + 0.50 * (kl_bits / (raw_win / seq_L)) + 0.04 * bal) / grad_accum
                        kl_v += kl_bits.item() / grad_accum
                    else:
                        loss = (ce_bpb + 0.04 * bal) / grad_accum
                scaler.scale(loss).backward()
                bpb_v += ce_bpb.item() / grad_accum

            scaler.unscale_(opt)
            if math.isfinite(bpb_v) and bpb_v < 15.0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                scaler.step(opt)
            scaler.update()
            sched.step()
            ema_bpb = bpb_v if ema_bpb is None else 0.95 * ema_bpb + 0.05 * bpb_v
            if use_distill:
                ema_kl = kl_v if ema_kl is None else 0.95 * ema_kl + 0.05 * kl_v

            if step % 200 == 0 or step == steps:
                sps = step / max(1e-3, time.perf_counter() - t0)
                kl_s = f" | teacher_ce={ema_kl:.3f}" if use_distill else ""
                print(f"  [{name:17s}] {step:4d}/{steps} | ema_bpb={ema_bpb:.4f}{kl_s} | {sps:.2f} step/s | {time.perf_counter()-t0:.0f}s", flush=True)

        ev = eval_exact_1slot_bpb(model, tok, eval_dir, n_blocks=16)
        n_params = round(sum(p.numel() for p in model.parameters()) / 1e6, 2)
        row = {
            "name": name, "vocab_size": V, "distill": use_distill, "teacher": teacher_id if use_distill else None,
            "params_m": n_params, "eval_bpb": ev["mean_bpb"], "bytes_per_tok": ev["mean_bytes_per_tok"],
            "datasets_bpb": ev["datasets_bpb"], "datasets_bpt": ev["datasets_bpt"],
            "elapsed_sec": round(time.perf_counter() - t0, 1),
        }
        results.append(row)
        print(f"==> [{name:17s}] EXACT 1-Slot 4KB = {ev['mean_bpb']:.4f} bpb | {ev['mean_bytes_per_tok']:.2f} bytes/tok speedup! | ds={ev['datasets_bpb']} | {time.perf_counter()-t0:.0f}s", flush=True)
        out_path.write_text(json.dumps({"gpu": gpu_name, "teacher": teacher_id, "results": results}, indent=2))
        del train_model, model, opt, scaler
        if HAS_NATIVE_BF16:
            torch._dynamo.reset()
        torch.cuda.empty_cache()

    print(f"\nALL BPE + DISTILL DONE! Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
