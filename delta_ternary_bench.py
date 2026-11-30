#!/usr/bin/env python3
"""Delta-MinGRU + Bit-Flip Minimization Pareto Sweep & Area-Matched 1.58-bit Ternary
(BitNet) Hardware Compressor Study on the 173.7 MB Disjoint 10-Domain Corpus.

Compares:
  1. Standard 2.83M INT8 GRU + LZ77 retrained on 173.7 MB (direct 17MB -> 174MB lift)
  2. Hardware-native 2.8M INT8 MinGRU+Conv+FFN+LZ77 across bit-flip regularization
     lambdas (0.0, 0.10, 0.35) & Delta-skip thresholds (exact Two's-Comp vs Gray bit flips,
     active MAC fraction, LZ77 match-gated bypass, and relative CMOS energy pJ/byte)
  3. Area-Matched ~11.1M 1.58-bit Ternary (BitNet {-1, 0, +1}) MinGRU+Conv+FFN+LZ77
     (packed 2.2 MB SRAM vs 2.8 MB INT8, ~5x smaller per-MAC logic area) with and without
     bit-flip / Delta-skip regularization.
"""
import argparse
import ctypes
import gc
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from fpga_sim import (
    LIB_LZ,
    VersalRecurrentByteModel,
    encode_byte_stream_ac,
    eval_gru_model_on_tests,
    quantize_tensor_sym,
)


def extract_lz_only(raw_u8: np.ndarray, block_size: int = 4096):
    """Extract only (mpred, mlen) without allocating the unused 5.5 GB hash tensor."""
    n = len(raw_u8)
    raw_c = np.ascontiguousarray(raw_u8, dtype=np.uint8)
    pred = np.empty(n, dtype=np.uint8)
    mlen = np.empty(n, dtype=np.uint8)
    LIB_LZ.extract_lz_features_blocks(
        raw_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        n,
        block_size,
        pred.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        mlen.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
    )
    return pred, mlen

DATA_DIR = Path("/home/matt/compression/data")
RESULTS_DIR = Path("/home/matt/compression/results")

TEST_FILES = {
    "claude_raw_jsonl": str(DATA_DIR / "claude_raw.jsonl"),
    "claude_transcript": str(DATA_DIR / "claude_transcript.txt"),
    "agy_raw_jsonl": str(DATA_DIR / "agy_raw.jsonl"),
    "source_code": str(DATA_DIR / "source_code.txt"),
    "magnifica_humanitas": str(DATA_DIR / "magnifica_humanitas.txt"),
    "elf_tar": str(DATA_DIR / "elf_tar.bin"),
    "elf_sqlite3": "/usr/bin/sqlite3",
    "sqlite_db": str(DATA_DIR / "sqlite_db.bin"),
    "raw_image_512": str(DATA_DIR / "raw_image_512x512.bin"),
    "raw_bf16_weights": str(DATA_DIR / "raw_bf16_weights.bin"),
}


class BitLinear(nn.Linear):
    """BitNet b1.58 Ternary Linear layer: weights quantized via STE to {-1, 0, +1} * gamma."""
    def __init__(self, in_features: int, out_features: int, bias: bool = False):
        super().__init__(in_features, out_features, bias=bias)

    def get_ternary_weight(self):
        # Per-output-channel (row) mean-abs scaling (matches BitNet b1.58 hardware scale factor)
        gamma = self.weight.abs().mean(dim=-1, keepdim=True).clamp_min(1e-6)
        w_q = torch.clamp(torch.round(self.weight / gamma), -1.0, 1.0)
        return w_q, gamma

    def forward(self, x):
        w_q, gamma = self.get_ternary_weight()
        w_eff = self.weight + (w_q * gamma - self.weight).detach()
        return F.linear(x, w_eff, self.bias)


def make_linear(in_f: int, out_f: int, ternary: bool, bias: bool = False) -> nn.Module:
    return BitLinear(in_f, out_f, bias=bias) if ternary else nn.Linear(in_f, out_f, bias=bias)


def parallel_mingru_scan(k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Exact log-space parallel prefix scan for unipolar MinGRU:
      z_t = sigmoid(k_t),  h_tilde_t = softplus(v_t) > 0
      h_t = (1 - z_t) * h_{t-1} + z_t * h_tilde_t,  h_{-1} = 0
    Runs in O(L) parallel on GPU and matches 1-byte/cycle O(1)-state hardware recurrence identically.
    """
    k32 = k.float()
    v32 = v.float()
    log_a = -F.softplus(k32)           # log(1 - sigmoid(k))
    log_z = -F.softplus(-k32)          # log(sigmoid(k))
    # Strictly positive unipolar candidate h_tilde = softplus(v) + 1e-4
    log_ht = torch.log(F.softplus(v32) + 1e-4)
    log_b = log_z + log_ht

    A = torch.cumsum(log_a, dim=1)
    log_h = A + torch.logcumsumexp(log_b - A, dim=1)
    return torch.exp(log_h).to(k.dtype)


def delta_quantize_state(h: torch.Tensor, threshold_lsb: int = 0) -> tuple[torch.Tensor, dict]:
    """Hardware-faithful 8-bit unipolar state quantization + Delta-skip freeze.

    h: [B, L, d] non-negative state tensor.
    Quantizes per-layer state to 8-bit unsigned integers [0..255] (max scale per layer),
    freezes channel i whenever |q_t - q_{t-1}| <= threshold_lsb, and returns exact
    Two's-Comp/binary & Gray-code bit flip counts + active delta fraction.
    """
    h32 = h.float().clamp_min(0.0)
    # Fixed per-layer scale (calibrated from subsampled 99.9th percentile to avoid PyTorch >2^24 quantile limit)
    flat = h32.reshape(-1)
    stride = max(1, flat.numel() // 500_000)
    scale = torch.quantile(flat[::stride], 0.999).clamp_min(1e-4) / 255.0
    q_raw = torch.clamp(torch.round(h32 / scale), 0, 255).to(torch.int32)  # [B, L, d]

    if threshold_lsb <= 0:
        q = q_raw
    else:
        # Exact causal delta-freeze over sequence length L (vectorized across B and d!)
        B, L, D = q_raw.shape
        q_out = torch.empty_like(q_raw)
        cur = q_raw[:, 0, :]
        q_out[:, 0, :] = cur
        for t in range(1, L):
            nxt = q_raw[:, t, :]
            changed = (nxt - cur).abs() > threshold_lsb
            cur = torch.where(changed, nxt, cur)
            q_out[:, t, :] = cur
        q = q_out

    # Compute exact bit flips between t-1 and t (pure integer XOR popcount!)
    q_prev = q[:, :-1, :]
    q_curr = q[:, 1:, :]
    # Active (changed) channel fraction (determines skipped downstream MAC columns!)
    active_frac = float((q_curr != q_prev).float().mean().item())

    # Standard binary / unsigned 8-bit bit flips per channel per byte
    xor_bin = (q_curr ^ q_prev)
    # Gray code: g = q ^ (q >> 1) -> adjacent values differ by 1 bit!
    g_prev = q_prev ^ (q_prev >> 1)
    g_curr = q_curr ^ (q_curr >> 1)
    xor_gray = (g_curr ^ g_prev)

    # Fast 8-bit popcount via lookup table on GPU
    pop_lut = torch.tensor([bin(i).count("1") for i in range(256)], device=q.device, dtype=torch.float32)
    flips_bin_per_byte = float(pop_lut[xor_bin].sum(dim=-1).mean().item())
    flips_gray_per_byte = float(pop_lut[xor_gray].sum(dim=-1).mean().item())

    h_quant = (q.float() * scale).to(h.dtype)
    stats = {
        "active_channel_frac": active_frac,
        "bit_flips_binary_per_byte": flips_bin_per_byte,
        "bit_flips_gray_per_byte": flips_gray_per_byte,
    }
    return h_quant, stats


class HardwareMinGRUBlock(nn.Module):
    """Hardware-native O(1)-state MinGRU + Causal Conv1D (k=4) + Gated FFN block."""
    def __init__(self, d_model: int, ffn_mult: int = 2, ternary: bool = False):
        super().__init__()
        self.norm1 = nn.RMSNorm(d_model)
        self.conv = nn.Conv1d(d_model, d_model, kernel_size=4, groups=d_model, padding=3, bias=False)
        self.proj_k = make_linear(d_model, d_model, ternary=ternary)
        self.proj_v = make_linear(d_model, d_model, ternary=ternary)
        self.out_proj = make_linear(d_model, d_model, ternary=ternary)

        self.norm2 = nn.RMSNorm(d_model)
        d_ff = d_model * ffn_mult
        self.ff1 = make_linear(d_model, d_ff, ternary=ternary)
        self.ff2 = make_linear(d_ff, d_model, ternary=ternary)

    def forward(self, x: torch.Tensor, delta_threshold_lsb: int = -1, match_bypass_mask: torch.Tensor | None = None):
        # x: [B, L, d]
        B, L, D = x.shape
        u = self.norm1(x)
        # Causal depthwise conv1d (4-byte sliding shift register in FPGA!)
        u_c = self.conv(u.transpose(1, 2))[:, :, :L].transpose(1, 2)
        k = self.proj_k(u_c)
        v = self.proj_v(u_c)
        h = parallel_mingru_scan(k, v)  # [B, L, d], non-negative

        stats = None
        if delta_threshold_lsb >= 0:
            h, stats = delta_quantize_state(h, threshold_lsb=delta_threshold_lsb)

        # Temporal delta penalty computed on h
        delta_pen = (h[:, 1:, :] - h[:, :-1, :]).abs().mean()

        # Optional LZ77 match-gated bypass (skip FFN & residual update when mlen >= bypass_len)
        y = self.out_proj(h)
        if match_bypass_mask is not None:
            keep = (~match_bypass_mask).unsqueeze(-1).to(y.dtype)
            x = x + y * keep
            ff = self.ff2(F.relu(self.ff1(self.norm2(x))))
            x = x + ff * keep
        else:
            x = x + y
            x = x + self.ff2(F.relu(self.ff1(self.norm2(x))))
        return x, delta_pen, stats


class HardwareByteCompressor(nn.Module):
    """Unified INT8 or 1.58-bit Ternary O(1)-state Byte Compressor + 6 KB LZ77 Match Residual."""
    def __init__(self, d_model: int = 320, n_layers: int = 4, ffn_mult: int = 2, ternary: bool = False):
        super().__init__()
        self.d_model = d_model
        self.n_layers = n_layers
        self.ternary = ternary

        self.byte_emb = nn.Embedding(257, 64)
        self.mpred_emb = nn.Embedding(256, 32)
        self.mlen_emb = nn.Embedding(16, 16)
        self.in_proj = make_linear(64 + 32 + 16, d_model, ternary=ternary)
        self.blocks = nn.ModuleList([HardwareMinGRUBlock(d_model, ffn_mult=ffn_mult, ternary=ternary) for _ in range(n_layers)])
        self.out_norm = nn.RMSNorm(d_model)
        self.head = nn.Linear(d_model, 256, bias=True)  # Keep small 256-way output head INT8
        self.match_boost = nn.Embedding(16, 1)
        nn.init.zeros_(self.match_boost.weight)

    def forward(self, prev_bytes, mpred, mlen, delta_threshold_lsb: int = -1, match_bypass_len: int = 99):
        x = torch.cat([self.byte_emb(prev_bytes), self.mpred_emb(mpred), self.mlen_emb(mlen)], dim=-1)
        x = F.relu(self.in_proj(x))

        total_delta_pen = 0.0
        layer_stats = []
        bypass_mask = (mlen >= match_bypass_len) if match_bypass_len < 16 else None

        for idx, blk in enumerate(self.blocks):
            # Keep layer 0 always active, optionally clock-gate deep layers (1..N-1) during long LZ77 runs
            bm = bypass_mask if idx >= 1 else None
            x, dp, st = blk(x, delta_threshold_lsb=delta_threshold_lsb, match_bypass_mask=bm)
            total_delta_pen = total_delta_pen + dp
            if st is not None:
                layer_stats.append(st)

        logits = self.head(self.out_norm(x))
        boost = self.match_boost(mlen)
        logits = logits.scatter_add(-1, mpred.unsqueeze(-1), boost)
        return logits, total_delta_pen / self.n_layers, layer_stats

    def hardware_profile(self):
        bitlinear_params = 0
        bitlinear_zeros = 0
        int8_params = 0
        for m in self.modules():
            if isinstance(m, BitLinear):
                w_q, _ = m.get_ternary_weight()
                bitlinear_params += w_q.numel()
                bitlinear_zeros += int((w_q == 0).sum().item())
            elif isinstance(m, (nn.Linear, nn.Conv1d, nn.Embedding)):
                int8_params += m.weight.numel()
        total_params = bitlinear_params + int8_params
        zero_frac = (bitlinear_zeros / bitlinear_params) if bitlinear_params > 0 else 0.0
        # Packed SRAM: ternary = 1.6 bits/weight (5 trits/byte), INT8 = 8 bits/weight
        sram_mb = (bitlinear_params * 1.6 / 8.0 + int8_params * 1.0) / 1e6
        return {
            "total_params": total_params,
            "bitlinear_params": bitlinear_params,
            "int8_params": int8_params,
            "ternary_zero_frac": round(zero_frac, 4),
            "packed_sram_mb": round(sram_mb, 3),
        }


def estimate_cmos_energy_pj(profile: dict, active_channel_frac: float, bit_flips_gray: float, bypass_frac: float, n_layers: int):
    """Relative 7nm/45nm Horowitz-scaled CMOS energy model (pJ per byte):
      - INT8 MAC:       0.23 pJ (0.20 mult + 0.03 add)
      - Ternary AddSub: 0.03 pJ (zero weights = 0 pJ!)
      - On-chip SRAM:   0.05 pJ per bit read (weight read amortized across batch B=64 -> /64)
      - State/bus flip: 0.15 pJ per bit flip on local SRAM/register bus
    """
    # Deep-layer bypass reduces layers 1..N-1 activity by (1 - bypass_frac)
    layer_duty = (1.0 + (n_layers - 1) * (1.0 - bypass_frac)) / n_layers
    eff_act = active_channel_frac * layer_duty

    # Active compute ops per byte
    if profile["bitlinear_params"] > 0:
        nz_frac = 1.0 - profile["ternary_zero_frac"]
        active_tern_ops = profile["bitlinear_params"] * nz_frac * eff_act
        active_int8_ops = profile["int8_params"] * eff_act
        compute_pj = active_tern_ops * 0.03 + active_int8_ops * 0.23
        weight_bits_read = (profile["bitlinear_params"] * 1.6 + profile["int8_params"] * 8.0) * eff_act
    else:
        active_int8_ops = profile["total_params"] * eff_act
        compute_pj = active_int8_ops * 0.23
        weight_bits_read = (profile["total_params"] * 8.0) * eff_act

    # Batch=64 weight-stationary amortization on SRAM weight reads
    sram_pj = (weight_bits_read / 64.0) * 0.05
    flip_pj = bit_flips_gray * 0.15
    return {
        "total_pj_per_byte": round(compute_pj + sram_pj + flip_pj, 1),
        "compute_pj": round(compute_pj, 1),
        "sram_pj": round(sram_pj, 1),
        "flip_pj": round(flip_pj, 1),
        "effective_mac_ratio": round(eff_act * (1.0 - profile["ternary_zero_frac"]), 4),
    }


def train_hw_compressor(
    label: str,
    model: HardwareByteCompressor,
    corpus: np.ndarray,
    mpred_all: np.ndarray,
    mlen_all: np.ndarray,
    steps: int = 3500,
    batch_size: int = 32,
    seq_len: int = 512,
    lr: float = 2e-3,
    lambda_delta: float = 0.0,
):
    prof = model.hardware_profile()
    print(f"\n=== Training {label} | params={prof['total_params']/1e6:.2f}M SRAM={prof['packed_sram_mb']:.2f}MB lambda_delta={lambda_delta} ===", flush=True)
    model = model.cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)
    rng = np.random.default_rng(101)
    n_blocks = len(corpus) // 4096
    max_sub = 4096 - seq_len

    t0 = time.perf_counter()
    model.train()
    for step in range(1, steps + 1):
        blks = rng.integers(0, n_blocks, size=batch_size)
        sub_offs = rng.integers(0, max_sub + 1, size=batch_size)
        starts = blks * 4096 + sub_offs
        idx = starts[:, None] + np.arange(seq_len)[None, :]

        b_np = corpus[idx].astype(np.int64)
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
            logits, delta_pen, _ = model(prev_t, mp_t, ml_t)
            ce = F.cross_entropy(logits.reshape(-1, 256), tgt_t.reshape(-1))
            loss = ce + lambda_delta * delta_pen
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        if step == 1 or step % 700 == 0 or step == steps:
            print(
                f"  step {step:4d}/{steps} | ce_bpb={ce.item()/math.log(2):.4f} | "
                f"delta={delta_pen.item():.4f} | {time.perf_counter()-t0:.1f}s",
                flush=True,
            )
    return model


def eval_hw_compressor(
    model: HardwareByteCompressor,
    test_files: dict,
    delta_threshold_lsb: int = 0,
    match_bypass_len: int = 99,
    quant_int8_non_ternary: bool = True,
    max_bytes: int = 131072,
):
    model.eval()
    saved = None
    if quant_int8_non_ternary:
        saved = {k: v.detach().clone() for k, v in model.state_dict().items()}
        with torch.no_grad():
            for m in model.modules():
                if isinstance(m, nn.Linear) and not isinstance(m, BitLinear):
                    m.weight.copy_(quantize_tensor_sym(m.weight, 8))

    prof = model.hardware_profile()
    ds_results = {}
    agg_active, agg_bin_flips, agg_gray_flips, agg_bypass = [], [], [], []
    dummy_masks = [255] * 8

    with torch.inference_mode():
        for name, path in test_files.items():
            raw = Path(path).read_bytes()[:max_bytes]
            arr = np.frombuffer(raw, dtype=np.uint8)
            mpred, mlen = extract_lz_only(arr, block_size=4096)

            blocks_b, blocks_mp, blocks_ml = [], [], []
            for start in range(0, len(arr), 4096):
                if start + 4096 <= len(arr):
                    blocks_b.append(arr[start : start + 4096])
                    blocks_mp.append(mpred[start : start + 4096])
                    blocks_ml.append(mlen[start : start + 4096])
            b_np = np.stack(blocks_b).astype(np.int64)
            prev_np = np.concatenate([np.full((len(blocks_b), 1), 256, dtype=np.int64), b_np[:, :-1]], axis=1)
            mp_np = np.stack(blocks_mp).astype(np.int64)
            ml_np = np.stack(blocks_ml).astype(np.int64)

            bypass_frac = float((ml_np >= match_bypass_len).mean()) if match_bypass_len < 16 else 0.0

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits, _, l_stats = model(
                    torch.from_numpy(prev_np).cuda(),
                    torch.from_numpy(mp_np).cuda(),
                    torch.from_numpy(ml_np).cuda(),
                    delta_threshold_lsb=delta_threshold_lsb,
                    match_bypass_len=match_bypass_len,
                )

            total_ac, total_hdr, total_bits = 0, 0, 0.0
            for i in range(len(blocks_b)):
                comp, bits = encode_byte_stream_ac(logits[i], torch.from_numpy(b_np[i]).cuda())
                total_ac += len(comp)
                total_hdr += 4
                total_bits += bits
            eval_bytes = len(blocks_b) * 4096

            act_f = float(np.mean([s["active_channel_frac"] for s in l_stats])) if l_stats else 1.0
            bin_f = float(np.sum([s["bit_flips_binary_per_byte"] for s in l_stats])) if l_stats else 0.0
            gray_f = float(np.sum([s["bit_flips_gray_per_byte"] for s in l_stats])) if l_stats else 0.0
            agg_active.append(act_f)
            agg_bin_flips.append(bin_f)
            agg_gray_flips.append(gray_f)
            agg_bypass.append(bypass_frac)

            ds_results[name] = {
                "ac_bpb": (total_ac + total_hdr) * 8.0 / eval_bytes,
                "shannon_bpb": total_bits / eval_bytes,
                "active_channel_frac": act_f,
                "bit_flips_binary": bin_f,
                "bit_flips_gray": gray_f,
                "bypass_frac": bypass_frac,
            }

    if saved is not None:
        model.load_state_dict(saved)

    mean_act = float(np.mean(agg_active))
    mean_bin = float(np.mean(agg_bin_flips))
    mean_gray = float(np.mean(agg_gray_flips))
    mean_byp = float(np.mean(agg_bypass))
    energy = estimate_cmos_energy_pj(prof, mean_act, mean_gray, mean_byp, model.n_layers)

    return {
        "profile": prof,
        "delta_threshold_lsb": delta_threshold_lsb,
        "match_bypass_len": match_bypass_len,
        "mean_bpb_all10": float(np.mean([v["ac_bpb"] for v in ds_results.values()])),
        "mean_bpb_text5": float(np.mean([ds_results[k]["ac_bpb"] for k in ["claude_raw_jsonl", "claude_transcript", "agy_raw_jsonl", "source_code", "magnifica_humanitas"]])),
        "mean_bpb_bin5": float(np.mean([ds_results[k]["ac_bpb"] for k in ["elf_tar", "elf_sqlite3", "sqlite_db", "raw_image_512", "raw_bf16_weights"]])),
        "mean_active_channel_frac": round(mean_act, 4),
        "mean_bit_flips_binary": round(mean_bin, 1),
        "mean_bit_flips_gray": round(mean_gray, 1),
        "mean_bypass_frac": round(mean_byp, 4),
        "energy_model": energy,
        "datasets": ds_results,
    }


def train_gru_with_lz(name: str, model: VersalRecurrentByteModel, corpus: np.ndarray, mpred_all: np.ndarray, mlen_all: np.ndarray, steps: int = 2500, batch_size: int = 32, seq_len: int = 512, lr: float = 1.5e-3):
    n_params = sum(p.numel() for p in model.parameters())
    print(f"\n=== Training {name} | dense_params={n_params/1e6:.2f}M ===", flush=True)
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

        if step == 1 or step % 500 == 0 or step == steps:
            print(f"  step {step:4d}/{steps} | train_bpb={loss.item()/math.log(2):.4f} | {time.perf_counter()-t_tr:.1f}s", flush=True)
    return model


def main():
    torch.cuda.set_per_process_memory_fraction(0.25)
    corpus_path = DATA_DIR / "_fpga_big_train_200mb.bin"
    corpus = np.frombuffer(corpus_path.read_bytes(), dtype=np.uint8).copy()
    print(f"Loaded {len(corpus)/1e6:.2f} MB disjoint 10-domain training corpus", flush=True)

    t0 = time.perf_counter()
    mpred_all, mlen_all = extract_lz_only(corpus, block_size=4096)
    print(f"Extracted 6KB LZ77 features for {len(corpus)/1e6:.1f} MB in {time.perf_counter()-t0:.2f}s (0.5 GB RAM)", flush=True)

    out_path = RESULTS_DIR / "delta_ternary_results.json"
    results = json.loads(out_path.read_text()) if out_path.exists() else {}

    # --- PART 1: Standard 2.83M INT8 GRU + LZ77 on 173.7 MB corpus (resume if already saved) ---
    if "gru_2.8m_int8_174mb" not in results:
        gru_big = VersalRecurrentByteModel(d_model=384, n_layers=3)
        gru_big = train_gru_with_lz("2.83M Dense GRU + LZ77 (174 MB corpus)", gru_big, corpus, mpred_all, mlen_all, steps=2500, batch_size=32, seq_len=512, lr=1.5e-3)
        res_gru_q8 = eval_gru_model_on_tests(gru_big, TEST_FILES, quant_bits=8)
        results["gru_2.8m_int8_174mb"] = {
            "params": sum(p.numel() for p in gru_big.parameters()),
            "int8_4kb": res_gru_q8,
        }
        out_path.write_text(json.dumps(results, indent=2))
        del gru_big
        gc.collect()
        torch.cuda.empty_cache()
    else:
        print("[Resume] Skipping Part 1 (gru_2.8m_int8_174mb already saved)", flush=True)

    # --- PART 2: 2.8M INT8 Hardware MinGRU + Bit-Flip / Delta-Skip Pareto Sweep ---
    results.setdefault("int8_2.8m_sweep", {})
    for lam, lbl in [(0.0, "lam0.00"), (0.25, "lam0.25")]:
        if lbl in results["int8_2.8m_sweep"]:
            print(f"[Resume] Skipping INT8-2.8M {lbl}", flush=True)
            continue
        m_int8 = HardwareByteCompressor(d_model=320, n_layers=4, ffn_mult=2, ternary=False)
        m_int8 = train_hw_compressor(
            f"INT8-2.8M MinGRU ({lbl})", m_int8, corpus, mpred_all, mlen_all,
            steps=2400, batch_size=32, seq_len=512, lr=2.5e-3, lambda_delta=lam,
        )
        results["int8_2.8m_sweep"][lbl] = {}
        eval_cfgs = [(0, 99, "th0"), (3, 99, "th3"), (8, 99, "th8"), (16, 99, "th16"), (8, 6, "th8_lz6")]
        for th, byp, tag in eval_cfgs:
            ev = eval_hw_compressor(m_int8, TEST_FILES, delta_threshold_lsb=th, match_bypass_len=byp)
            results["int8_2.8m_sweep"][lbl][tag] = ev
            print(
                f"  [INT8-2.8M {lbl} {tag:<7}] text5={ev['mean_bpb_text5']:.3f} bin5={ev['mean_bpb_bin5']:.3f} | "
                f"act={ev['mean_active_channel_frac']*100:5.1f}% | flips(bin/gray)={ev['mean_bit_flips_binary']:.0f}/{ev['mean_bit_flips_gray']:.0f} | "
                f"E={ev['energy_model']['total_pj_per_byte']:.0f} pJ/B",
                flush=True,
            )
        out_path.write_text(json.dumps(results, indent=2))
        del m_int8
        gc.collect()
        torch.cuda.empty_cache()

    # --- PART 3: Area-Matched ~11.5M 1.58-bit Ternary (BitNet) MinGRU + Bit-Flip Sweep ---
    results.setdefault("ternary_11m_sweep", {})
    for lam, lbl in [(0.0, "lam0.00"), (0.25, "lam0.25")]:
        if lbl in results["ternary_11m_sweep"]:
            print(f"[Resume] Skipping Ternary-11M {lbl}", flush=True)
            continue
        m_tern = HardwareByteCompressor(d_model=640, n_layers=4, ffn_mult=2, ternary=True)
        m_tern = train_hw_compressor(
            f"Ternary-11M BitNet MinGRU ({lbl})", m_tern, corpus, mpred_all, mlen_all,
            steps=2800, batch_size=32, seq_len=512, lr=2.5e-3, lambda_delta=lam,
        )
        results["ternary_11m_sweep"][lbl] = {}
        eval_cfgs = [(0, 99, "th0"), (3, 99, "th3"), (8, 99, "th8"), (16, 99, "th16"), (8, 6, "th8_lz6")]
        for th, byp, tag in eval_cfgs:
            ev = eval_hw_compressor(m_tern, TEST_FILES, delta_threshold_lsb=th, match_bypass_len=byp)
            results["ternary_11m_sweep"][lbl][tag] = ev
            print(
                f"  [Tern-11M  {lbl} {tag:<7}] text5={ev['mean_bpb_text5']:.3f} bin5={ev['mean_bpb_bin5']:.3f} | "
                f"zeroW={ev['profile']['ternary_zero_frac']*100:4.1f}% act={ev['mean_active_channel_frac']*100:5.1f}% | "
                f"flips(bin/gray)={ev['mean_bit_flips_binary']:.0f}/{ev['mean_bit_flips_gray']:.0f} | "
                f"E={ev['energy_model']['total_pj_per_byte']:.0f} pJ/B",
                flush=True,
            )
        out_path.write_text(json.dumps(results, indent=2))
        del m_tern
        gc.collect()
        torch.cuda.empty_cache()

    print(f"\nAll results saved to {out_path}")


if __name__ == "__main__":
    main()
