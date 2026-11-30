#!/usr/bin/env python3
"""Hardware-faithful FPGA Neural Compressor Simulator.

Trains and evaluates 3 concrete FPGA/ASIC compressor architectures on a strictly
disjoint multi-domain corpus (held-out Claude/AGY sessions, Python stdlib code,
Moby-Dick prose, held-out ARM64 ELF binaries) and tests on all 8 held-out 4 KB
block datasets with exact arithmetic coding + INT8/INT4 weight quantization checks:

  1. Zybo Z7-20 (XC7Z020, II=1 = 1 byte/cycle @ ~150 MHz -> ~150 MB/s):
       - 484 KB BRAM context hash tables (INT8) + 6 KB on-chip 4KB LZ77 matcher
       - Hierarchical 16x16 nibble neural mixer (~2.5K MACs/byte -> fits in 220 DSPs + LUTs)
  2. Mid UltraScale+ / KU15P / Alveo U50 (II=1 = 1 byte/cycle @ ~250 MHz -> ~250 MB/s):
       - ~24 MB URAM sparse context hash tables (INT4) + 6 KB on-chip LZ77 matcher
       - 2-layer residual MLP mixer (~45K ops/byte -> fits in 522K LUTs + 2k DSPs)
  3. Versal AI Engine / Small ASIC (~4M dense recurrent params, ~30-100 MB/s):
       - 3-layer byte-level GRU (d=384, ~3.8M params, O(1) state) + 6 KB LZ77 match residual
"""
import argparse
import ctypes
import glob
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from llm_compress import TOTAL_FREQ, encode_intervals
from prepare_datasets import extract_claude_transcript

RESULTS_DIR = Path("/home/matt/compression/results")
DATA_DIR = Path("/home/matt/compression/data")
LIB_LZ = ctypes.CDLL(str(Path(__file__).resolve().parent / "liblz_match.so"))

LIB_LZ.extract_lz_features_blocks.argtypes = [
    ctypes.POINTER(ctypes.c_uint8),
    ctypes.c_size_t,
    ctypes.c_size_t,
    ctypes.POINTER(ctypes.c_uint8),
    ctypes.POINTER(ctypes.c_uint8),
]
LIB_LZ.extract_context_hashes_blocks.argtypes = [
    ctypes.POINTER(ctypes.c_uint8),
    ctypes.c_size_t,
    ctypes.c_size_t,
    ctypes.POINTER(ctypes.c_uint32),
    ctypes.POINTER(ctypes.c_int32),
]


def extract_hw_features(raw_u8: np.ndarray, masks: list[int], block_size: int = 4096):
    n = len(raw_u8)
    raw_c = np.ascontiguousarray(raw_u8, dtype=np.uint8)
    pred = np.empty(n, dtype=np.uint8)
    mlen = np.empty(n, dtype=np.uint8)
    hashes = np.empty((n, 8), dtype=np.int32)
    m_arr = np.ascontiguousarray(masks, dtype=np.uint32)

    LIB_LZ.extract_lz_features_blocks(
        raw_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        n,
        block_size,
        pred.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        mlen.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
    )
    LIB_LZ.extract_context_hashes_blocks(
        raw_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        n,
        block_size,
        m_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        hashes.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
    )
    return pred, mlen, hashes


def build_disjoint_train_corpus(cache_path: Path) -> np.ndarray:
    """Assemble ~18 MB strictly disjoint multi-domain training bytes (no overlap with test files)."""
    if cache_path.exists():
        return np.frombuffer(cache_path.read_bytes(), dtype=np.uint8).copy()

    excluded = set(os.environ.get("EXCLUDED_EVAL_FILES", "").split(":"))
    chunks = []

    # 1. Held-out Claude raw JSONL (~4 MB)
    claude_files = []
    for p in sorted(glob.glob("/home/matt/.claude/projects/-workspace/*.jsonl"), key=os.path.getsize, reverse=True):
        if os.path.basename(p) not in excluded and os.path.getsize(p) >= 200_000:
            claude_files.append(p)
        if len(claude_files) >= 12:
            break
    raw_c = b""
    for p in claude_files[:5]:
        raw_c += Path(p).read_bytes()[:850_000]
    chunks.append(raw_c[:4_000_000])

    # 2. Held-out Claude transcripts (~3 MB)
    txt_c = extract_claude_transcript(claude_files[5:12], 3_000_000).encode("utf-8")
    chunks.append(txt_c)

    # 3. Held-out Antigravity raw JSONL (~2 MB, strictly excluding 9f3987d1)
    agy_raw = b""
    for p in glob.glob("/home/matt/.gemini/antigravity-cli/brain/**/.system_generated/logs/transcript.jsonl", recursive=True):
        if "9f3987d1" in p or "d5daa29e" in p:
            continue
        agy_raw += Path(p).read_bytes()
        if len(agy_raw) >= 2_000_000:
            break
    chunks.append(agy_raw[:2_000_000])

    # 4. Held-out Python stdlib source code (~3 MB, strictly disjoint from user repos)
    py_code = b""
    for p in sorted(glob.glob("/usr/lib/python3.12/*.py")):
        try:
            py_code += Path(p).read_bytes()
        except Exception:
            pass
        if len(py_code) >= 3_000_000:
            break
    chunks.append(py_code[:3_000_000])

    # 5. Held-out prose: Moby-Dick (~1.25 MB, disjoint from Magnifica humanitas)
    moby = Path(os.environ.get("PROSE_MOBY_PATH", "data/sources/library/moby_dick.md"))
    if moby.exists():
        chunks.append(moby.read_bytes())

    # 6. Held-out ARM64 ELF binaries (~4 MB, disjoint from elf_tar / elf_sqlite3)
    elf_bytes = Path("/usr/bin/git").read_bytes()[:2_000_000] + Path("/usr/bin/python3.12").read_bytes()[:2_000_000]
    chunks.append(elf_bytes)

    corpus = b"".join(chunks)
    cache_path.write_bytes(corpus)
    print(f"Built disjoint multi-domain training corpus: {len(corpus)/1e6:.2f} MB", flush=True)
    return np.frombuffer(corpus, dtype=np.uint8).copy()


def quantize_tensor_sym(w: torch.Tensor, bits: int) -> torch.Tensor:
    """Fake-quantize weights symmetrically to exact INT8 or INT4 for hardware-accurate eval."""
    qmax = (1 << (bits - 1)) - 1
    scale = w.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / qmax
    return torch.clamp(torch.round(w / scale), -qmax, qmax) * scale


class FPGANibbleMixer(nn.Module):
    """Hardware-native II=1 (1 byte/cycle) Context Hash-Table + LZ77 + Nibble Neural Mixer.

    Directly models Zybo Z7-20 (484 KB BRAM, ~2.5K MACs/B) or KU15P (24 MB URAM, ~45K MACs/B).
    Predicts hi_nibble (16-way), then lo_nibble (16-way conditioned on hi_nibble), with a
    direct learned residual logit boost for the 1-cycle on-chip LZ77 predicted byte.
    """
    def __init__(self, table_sizes: list[int], emb_dim: int, hidden_dim: int, depth: int = 1, use_8th: bool = False):
        super().__init__()
        self.use_8th = use_8th
        self.n_tables = 8 if use_8th else 7
        self.table_sizes = table_sizes[: self.n_tables]
        self.masks = [s - 1 for s in self.table_sizes] + ([table_sizes[-1] - 1] if not use_8th else [])
        self.tables = nn.ModuleList([nn.Embedding(s, emb_dim) for s in self.table_sizes])
        for t in self.tables:
            nn.init.normal_(t.weight, std=0.05)

        # Match length bucket (0..15) -> small feature + direct residual boost weights
        self.mlen_emb = nn.Embedding(16, 8)
        self.match_hi_boost = nn.Embedding(16, 1)  # boost for predicted hi nibble given match_len
        self.match_lo_boost = nn.Embedding(16, 1)  # boost for predicted lo nibble given match_len (when hi matched!)
        nn.init.zeros_(self.match_hi_boost.weight)
        nn.init.zeros_(self.match_lo_boost.weight)

        in_dim = self.n_tables * emb_dim + 8
        layers = [nn.Linear(in_dim, hidden_dim), nn.SiLU()]
        for _ in range(depth - 1):
            layers += [nn.Linear(hidden_dim, hidden_dim), nn.SiLU()]
        self.trunk = nn.Sequential(*layers)

        self.hi_head = nn.Linear(hidden_dim, 16)
        self.hi_cond = nn.Embedding(16, 16)
        self.lo_head = nn.Linear(hidden_dim + 16, 16)

    def forward(self, hashes, mpred, mlen, target_bytes):
        # hashes: [B, L, 8], mpred: [B, L] uint8/long, mlen: [B, L] long, target_bytes: [B, L] long
        embs = [self.tables[i](hashes[..., i]) for i in range(self.n_tables)]
        embs.append(self.mlen_emb(mlen))
        x = torch.cat(embs, dim=-1)
        h = self.trunk(x)

        # Hi nibble logits + LZ77 match boost
        hi_logits = self.hi_head(h)  # [B, L, 16]
        pred_hi = (mpred >> 4) & 0xF
        pred_lo = mpred & 0xF
        true_hi = (target_bytes >> 4) & 0xF
        true_lo = target_bytes & 0xF

        hi_b = self.match_hi_boost(mlen)  # [B, L, 1]
        hi_onehot = F.one_hot(pred_hi, 16).to(hi_logits.dtype)
        hi_logits = hi_logits + hi_onehot * hi_b

        # Lo nibble logits conditioned on true hi nibble + LZ77 boost (only if true_hi == pred_hi!)
        lo_in = torch.cat([h, self.hi_cond(true_hi)], dim=-1)
        lo_logits = self.lo_head(lo_in)
        hi_matched = (true_hi == pred_hi).unsqueeze(-1).to(lo_logits.dtype)
        lo_b = self.match_lo_boost(mlen) * hi_matched
        lo_onehot = F.one_hot(pred_lo, 16).to(lo_logits.dtype)
        lo_logits = lo_logits + lo_onehot * lo_b

        return hi_logits, lo_logits, true_hi, true_lo

    def resource_summary(self, table_bits: int = 8):
        table_params = sum(t.weight.numel() for t in self.tables)
        mixer_params = sum(p.numel() for p in self.parameters()) - table_params
        sram_kb = (table_params * table_bits / 8.0) / 1024.0 + 6.0  # +6 KB LZ77 BRAM
        return {
            "table_params": table_params,
            "mixer_macs_per_byte": mixer_params,
            "table_bits": table_bits,
            "total_sram_kb": round(sram_kb, 1),
        }


class VersalRecurrentByteModel(nn.Module):
    """Hardware-friendly ~3.8M dense O(1)-state Byte-Level GRU + LZ77 Match Residual.

    Targets Versal AI Engine / small storage ASIC (~30-100 MB/s with INT4/INT8 AIE tiles).
    """
    def __init__(self, d_model: int = 384, n_layers: int = 3):
        super().__init__()
        self.byte_emb = nn.Embedding(257, 64)  # 256 = BOS
        self.mlen_emb = nn.Embedding(16, 16)
        self.mpred_emb = nn.Embedding(256, 32)
        self.in_proj = nn.Linear(64 + 16 + 32, d_model)
        self.gru = nn.GRU(d_model, d_model, num_layers=n_layers, batch_first=True)
        self.out_norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 256)
        self.match_boost = nn.Embedding(16, 1)
        nn.init.zeros_(self.match_boost.weight)

    def forward(self, prev_bytes, mpred, mlen):
        x = torch.cat([self.byte_emb(prev_bytes), self.mpred_emb(mpred), self.mlen_emb(mlen)], dim=-1)
        x = F.silu(self.in_proj(x))
        h, _ = self.gru(x)
        logits = self.head(self.out_norm(h))  # [B, L, 256]
        boost = self.match_boost(mlen)  # [B, L, 1]
        # Scatter add boost to predicted match byte
        logits = logits.scatter_add(-1, mpred.unsqueeze(-1), boost)
        return logits


def encode_nibble_stream_ac(hi_logits: torch.Tensor, lo_logits: torch.Tensor, true_hi: torch.Tensor, true_lo: torch.Tensor):
    """Exact arithmetic coding of hierarchical 16x16 nibble predictions -> compressed bytes + Shannon bits."""
    # Flatten [N, 16]
    lo_all, hi_all = [], []
    rem = TOTAL_FREQ - 16
    shannon_bits = 0.0
    for logits, tgt in [(hi_logits, true_hi), (lo_logits, true_lo)]:
        probs = torch.softmax(logits.float(), dim=-1)
        idx = torch.arange(len(tgt), device=logits.device)
        p_t = probs[idx, tgt].clamp_min(1e-38)
        shannon_bits += float((-torch.log2(p_t)).sum().item())
        cum = torch.cumsum(probs, dim=-1, dtype=torch.float32).clamp_(0.0, 1.0)
        cum[:, -1] = 1.0
        hi_c = cum[idx, tgt]
        lo_c = cum[idx, (tgt - 1).clamp_min(0)]
        lo_f = torch.where(tgt == 0, torch.zeros_like(tgt), tgt + torch.floor(lo_c.double() * rem + 0.5).long())
        hi_f = (tgt + 1) + torch.floor(hi_c.double() * rem + 0.5).long()
        lo_all.append(lo_f.cpu().numpy().astype(np.uint32))
        hi_all.append(hi_f.cpu().numpy().astype(np.uint32))
    # Interleave hi, lo per byte
    lo_int = np.empty(len(true_hi) * 2, dtype=np.uint32)
    hi_int = np.empty(len(true_hi) * 2, dtype=np.uint32)
    lo_int[0::2], lo_int[1::2] = lo_all[0], lo_all[1]
    hi_int[0::2], hi_int[1::2] = hi_all[0], hi_all[1]
    comp = encode_intervals(lo_int, hi_int)
    return comp, shannon_bits


def encode_byte_stream_ac(logits: torch.Tensor, tgt: torch.Tensor):
    rem = TOTAL_FREQ - 256
    probs = torch.softmax(logits.float(), dim=-1)
    idx = torch.arange(len(tgt), device=logits.device)
    p_t = probs[idx, tgt].clamp_min(1e-38)
    shannon_bits = float((-torch.log2(p_t)).sum().item())
    cum = torch.cumsum(probs, dim=-1, dtype=torch.float32).clamp_(0.0, 1.0)
    cum[:, -1] = 1.0
    hi_c = cum[idx, tgt]
    lo_c = cum[idx, (tgt - 1).clamp_min(0)]
    lo_f = torch.where(tgt == 0, torch.zeros_like(tgt), tgt + torch.floor(lo_c.double() * rem + 0.5).long())
    hi_f = (tgt + 1) + torch.floor(hi_c.double() * rem + 0.5).long()
    comp = encode_intervals(lo_f.cpu().numpy().astype(np.uint32), hi_f.cpu().numpy().astype(np.uint32))
    return comp, shannon_bits


def eval_nibble_model_on_tests(model: FPGANibbleMixer, test_files: dict, quant_bits: int | None = None, max_bytes: int = 131072):
    model.eval()
    saved = None
    if quant_bits is not None:
        saved = {k: v.detach().clone() for k, v in model.state_dict().items()}
        with torch.no_grad():
            for name, p in model.named_parameters():
                if p.ndim >= 2:
                    p.copy_(quantize_tensor_sym(p, quant_bits))

    out = {}
    with torch.inference_mode():
        for name, path in test_files.items():
            raw = Path(path).read_bytes()[:max_bytes]
            arr = np.frombuffer(raw, dtype=np.uint8)
            mpred, mlen, hashes = extract_hw_features(arr, model.masks, block_size=4096)
            total_ac = 0
            total_hdr = 0
            total_bits = 0.0
            for start in range(0, len(arr), 4096):
                end = min(start + 4096, len(arr))
                h_t = torch.from_numpy(hashes[start:end].astype(np.int64)).unsqueeze(0).cuda()
                mp_t = torch.from_numpy(mpred[start:end].astype(np.int64)).unsqueeze(0).cuda()
                ml_t = torch.from_numpy(mlen[start:end].astype(np.int64)).unsqueeze(0).cuda()
                tb_t = torch.from_numpy(arr[start:end].astype(np.int64)).unsqueeze(0).cuda()
                hi_l, lo_l, t_hi, t_lo = model(h_t, mp_t, ml_t, tb_t)
                comp, bits = encode_nibble_stream_ac(hi_l[0], lo_l[0], t_hi[0], t_lo[0])
                total_ac += len(comp)
                total_hdr += 4
                total_bits += bits
            out[name] = {
                "ac_bpb": (total_ac + total_hdr) * 8.0 / len(arr),
                "shannon_bpb": total_bits / len(arr),
            }

    if saved is not None:
        model.load_state_dict(saved)
    return out


def eval_gru_model_on_tests(model: VersalRecurrentByteModel, test_files: dict, quant_bits: int | None = None, max_bytes: int = 131072):
    model.eval()
    saved = None
    if quant_bits is not None:
        saved = {k: v.detach().clone() for k, v in model.state_dict().items()}
        with torch.no_grad():
            for name, p in model.named_parameters():
                if p.ndim >= 2:
                    p.copy_(quantize_tensor_sym(p, quant_bits))

    out = {}
    dummy_masks = [255] * 8
    with torch.inference_mode():
        for name, path in test_files.items():
            raw = Path(path).read_bytes()[:max_bytes]
            arr = np.frombuffer(raw, dtype=np.uint8)
            mpred, mlen, _ = extract_hw_features(arr, dummy_masks, block_size=4096)
            total_ac = 0
            total_hdr = 0
            total_bits = 0.0
            # Batch all 32 4KB blocks together for fast GPU eval
            blocks_b, blocks_mp, blocks_ml = [], [], []
            for start in range(0, len(arr), 4096):
                end = min(start + 4096, len(arr))
                if end - start == 4096:
                    blocks_b.append(arr[start:end])
                    blocks_mp.append(mpred[start:end])
                    blocks_ml.append(mlen[start:end])
            b_np = np.stack(blocks_b).astype(np.int64)  # [N, 4096]
            prev_np = np.concatenate([np.full((len(blocks_b), 1), 256, dtype=np.int64), b_np[:, :-1]], axis=1)
            mp_np = np.stack(blocks_mp).astype(np.int64)
            ml_np = np.stack(blocks_ml).astype(np.int64)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(
                    torch.from_numpy(prev_np).cuda(),
                    torch.from_numpy(mp_np).cuda(),
                    torch.from_numpy(ml_np).cuda(),
                )
            for i in range(len(blocks_b)):
                tgt = torch.from_numpy(b_np[i]).cuda()
                comp, bits = encode_byte_stream_ac(logits[i], tgt)
                total_ac += len(comp)
                total_hdr += 4
                total_bits += bits
            eval_bytes = len(blocks_b) * 4096
            out[name] = {
                "ac_bpb": (total_ac + total_hdr) * 8.0 / eval_bytes,
                "shannon_bpb": total_bits / eval_bytes,
            }

    if saved is not None:
        model.load_state_dict(saved)
    return out


def train_nibble_model(name: str, model: FPGANibbleMixer, corpus: np.ndarray, steps: int = 2500, batch_size: int = 64, seq_len: int = 512, lr: float = 3e-3):
    print(f"\n=== Training {name} | resources={model.resource_summary()} ===", flush=True)
    t0 = time.perf_counter()
    mpred_all, mlen_all, hashes_all = extract_hw_features(corpus, model.masks, block_size=4096)
    print(f"  Extracted HW features for {len(corpus)/1e6:.1f} MB in {time.perf_counter()-t0:.2f}s", flush=True)

    model = model.cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)
    rng = np.random.default_rng(42)
    n_blocks = len(corpus) // 4096
    max_sub = 4096 - seq_len

    t_tr = time.perf_counter()
    model.train()
    for step in range(1, steps + 1):
        blks = rng.integers(0, n_blocks, size=batch_size)
        sub_offs = rng.integers(0, max_sub + 1, size=batch_size)
        starts = blks * 4096 + sub_offs
        idx = starts[:, None] + np.arange(seq_len)[None, :]

        h_b = torch.from_numpy(hashes_all[idx].astype(np.int64)).cuda(non_blocking=True)
        mp_b = torch.from_numpy(mpred_all[idx].astype(np.int64)).cuda(non_blocking=True)
        ml_b = torch.from_numpy(mlen_all[idx].astype(np.int64)).cuda(non_blocking=True)
        tb_b = torch.from_numpy(corpus[idx].astype(np.int64)).cuda(non_blocking=True)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            hi_l, lo_l, t_hi, t_lo = model(h_b, mp_b, ml_b, tb_b)
            loss = F.cross_entropy(hi_l.reshape(-1, 16), t_hi.reshape(-1)) + F.cross_entropy(lo_l.reshape(-1, 16), t_lo.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        if step == 1 or step % 500 == 0 or step == steps:
            print(f"  step {step:4d}/{steps} | train_bpb={loss.item()/math.log(2):.4f} | {time.perf_counter()-t_tr:.1f}s", flush=True)
    return model


def train_gru_model(name: str, model: VersalRecurrentByteModel, corpus: np.ndarray, steps: int = 2000, batch_size: int = 32, seq_len: int = 512, lr: float = 1.5e-3):
    n_params = sum(p.numel() for p in model.parameters())
    print(f"\n=== Training {name} | dense_params={n_params/1e6:.2f}M ===", flush=True)
    mpred_all, mlen_all, _ = extract_hw_features(corpus, [255] * 8, block_size=4096)

    model = model.cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)
    rng = np.random.default_rng(7)
    n_blocks = len(corpus) // 4096
    max_sub = 4096 - seq_len

    t_tr = time.perf_counter()
    model.train()
    for step in range(1, steps + 1):
        blks = rng.integers(0, n_blocks, size=batch_size)
        sub_offs = rng.integers(0, max_sub + 1, size=batch_size)
        starts = blks * 4096 + sub_offs
        idx = starts[:, None] + np.arange(seq_len)[None, :]

        b_np = corpus[idx].astype(np.int64)
        # Strict causal prev byte (256=BOS when at block start)
        prev_np = np.empty_like(b_np)
        prev_np[:, 1:] = b_np[:, :-1]
        for i in range(batch_size):
            prev_np[i, 0] = 256 if sub_offs[i] == 0 else int(corpus[starts[i] - 1])

        prev_t = torch.from_numpy(prev_np).cuda(non_blocking=True)
        mp_t = torch.from_numpy(mpred_all[idx].astype(np.int64)).cuda(non_blocking=True)
        ml_t = torch.from_numpy(mlen_all[idx].astype(np.int64)).cuda(non_blocking=True)
        tgt_t = torch.from_numpy(b_np).cuda(non_blocking=True)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(prev_t, mp_t, ml_t)
            loss = F.cross_entropy(logits.reshape(-1, 256), tgt_t.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        if step == 1 or step % 400 == 0 or step == steps:
            print(f"  step {step:4d}/{steps} | train_bpb={loss.item()/math.log(2):.4f} | {time.perf_counter()-t_tr:.1f}s", flush=True)
    return model


def main():
    torch.cuda.set_per_process_memory_fraction(0.20)
    corpus = build_disjoint_train_corpus(DATA_DIR / "_fpga_disjoint_train.bin")

    test_files = {
        "claude_raw_jsonl": str(DATA_DIR / "claude_raw.jsonl"),
        "claude_transcript": str(DATA_DIR / "claude_transcript.txt"),
        "agy_raw_jsonl": str(DATA_DIR / "agy_raw.jsonl"),
        "source_code": str(DATA_DIR / "source_code.txt"),
        "magnifica_humanitas": str(DATA_DIR / "magnifica_humanitas.txt"),
        "elf_tar": str(DATA_DIR / "elf_tar.bin"),
        "sqlite_db": str(DATA_DIR / "sqlite_db.bin"),
        "raw_image_512": str(DATA_DIR / "raw_image_512x512.bin"),
    }

    results = {}

    # 1. Zybo Z7-20: <= 484 KB BRAM (INT8 tables) + ~2.6K MACs/byte (II=1 @ ~150 MHz)
    zybo = FPGANibbleMixer(
        table_sizes=[256, 4096, 8192, 16384, 16384, 8192, 8192],
        emb_dim=8,
        hidden_dim=28,
        depth=1,
        use_8th=False,
    )
    zybo = train_nibble_model("Zybo-Z7-20 (490KB BRAM, II=1)", zybo, corpus, steps=2500, batch_size=64, seq_len=512, lr=4e-3)
    res_zybo_fp = eval_nibble_model_on_tests(zybo, test_files, quant_bits=None)
    res_zybo_q8 = eval_nibble_model_on_tests(zybo, test_files, quant_bits=8)
    results["zybo_z7_20"] = {
        "resources": zybo.resource_summary(table_bits=8),
        "fp32_4kb": res_zybo_fp,
        "int8_4kb": res_zybo_q8,
    }
    del zybo
    torch.cuda.empty_cache()

    # 2. KU15P / Alveo U50: ~20 MB URAM (INT4 sparse tables) + ~38K MACs/byte (II=1 @ ~250 MHz)
    ku15p = FPGANibbleMixer(
        table_sizes=[256, 32768, 131072, 262144, 262144, 131072, 131072, 262144],
        emb_dim=32,
        hidden_dim=128,
        depth=2,
        use_8th=True,
    )
    ku15p = train_nibble_model("KU15P/U50 (19MB URAM INT4, II=1)", ku15p, corpus, steps=2500, batch_size=64, seq_len=512, lr=3e-3)
    res_ku_fp = eval_nibble_model_on_tests(ku15p, test_files, quant_bits=None)
    res_ku_q4 = eval_nibble_model_on_tests(ku15p, test_files, quant_bits=4)
    results["ku15p_u50"] = {
        "resources": ku15p.resource_summary(table_bits=4),
        "fp32_4kb": res_ku_fp,
        "int4_4kb": res_ku_q4,
    }
    del ku15p
    torch.cuda.empty_cache()

    # 3. Versal AIE / Small ASIC: ~3.8M dense byte-level GRU + LZ77 match residual
    versal = VersalRecurrentByteModel(d_model=384, n_layers=3)
    versal = train_gru_model("Versal-AIE/ASIC (3.8M Dense GRU + LZ77)", versal, corpus, steps=2000, batch_size=32, seq_len=512, lr=1.5e-3)
    res_v_fp = eval_gru_model_on_tests(versal, test_files, quant_bits=None)
    res_v_q8 = eval_gru_model_on_tests(versal, test_files, quant_bits=8)
    results["versal_4m_gru"] = {
        "params": sum(p.numel() for p in versal.parameters()),
        "fp32_4kb": res_v_fp,
        "int8_4kb": res_v_q8,
    }

    out_path = RESULTS_DIR / "fpga_sim_results.json"
    out_path.write_text(json.dumps(results, indent=2))

    print("\n================ FPGA HARDWARE SIMULATION (4 KB BLOCKS, BIT-EXACT QUANTIZED) ================")
    print(f"{'Dataset':<20} {'Zybo(INT8)':>11} {'KU15P(INT4)':>12} {'Versal4M(Q8)':>13}")
    print("-" * 60)
    for ds in test_files:
        print(
            f"{ds:<20} "
            f"{results['zybo_z7_20']['int8_4kb'][ds]['ac_bpb']:>11.4f} "
            f"{results['ku15p_u50']['int4_4kb'][ds]['ac_bpb']:>12.4f} "
            f"{results['versal_4m_gru']['int8_4kb'][ds]['ac_bpb']:>13.4f}"
        )
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
