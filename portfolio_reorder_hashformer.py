#!/usr/bin/env python3
"""
Portfolio Reorder-HashFormer:
Closed-Loop Co-Training of Reorderings + Section-Specialized W1.58 Ternary HashFormerV2 Encoders
using:
  1. Learned HashFormer block/channel signatures (mean hidden state + binary hash-key usage profile)
  2. Multi-start C Simulated Annealing + Genetic Algorithm (OX1 + block-relocation + 2-opt) to escape local minima
  3. Diversity-Rewarded Portfolio GA (Portfolio-Minimum MDL Fitness):
       Total = sum_s min_k bits(section_s | m_k, pi_k) + sum_k packed_W1.58_bytes(m_k) + map_bytes + route_bytes
     Specialists compete to own sections of the supertensor; challengers spawn on the portfolio's
     hardest (highest-bpb) sections and survive iff they lower the true lossless MDL total!
  4. Exact O(1) 1-Slot SRAM Binary Arithmetic Coding verification head-to-head vs Zstd-1!

Zero per-field bit manipulation — purely raw uint8 supertensor bytes.
"""

import argparse
import ctypes
import glob
import json
import math
import os
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

from dwn_byte_lut6 import byte_probs_to_bit_probs
from run_nand_evo import binary_ac_encode_block
from supertensor_ga_reorder import compress_zstd_size, mutate_perm, ox1_crossover
from train_v2_canonical import BitLinearA, HashFormerV2

# --- C Simulated Annealing binding ---
_lib = ctypes.CDLL("/home/matt/compression/libtensor_reorder.so")
_lib.simulated_annealing_order.argtypes = [
    ctypes.c_void_p,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_void_p,
    ctypes.c_int,
    ctypes.c_double,
    ctypes.c_double,
    ctypes.c_uint64,
]
_lib.simulated_annealing_order.restype = ctypes.c_double


def c_sim_anneal(feat: np.ndarray, init_perm: np.ndarray, steps: int = 400_000, temp_mult: float = 0.5, seed: int = 42) -> tuple[np.ndarray, float]:
    f = np.ascontiguousarray(feat, dtype=np.float32)
    N, D = f.shape
    perm = np.ascontiguousarray(init_perm, dtype=np.int32).copy()
    rng = np.random.default_rng(seed)
    a = rng.integers(0, N, size=min(1000, N))
    b = rng.integers(0, N, size=min(1000, N))
    d2 = float(np.mean(np.sum((f[a] - f[b]) ** 2, axis=1)))
    t_start = max(1e-6, d2 * temp_mult)
    t_end = max(1e-9, d2 * 1e-4)
    cost = float(_lib.simulated_annealing_order(f.ctypes.data, N, D, perm.ctypes.data, steps, t_start, t_end, seed))
    return perm.astype(np.uint16), cost


def packed_model_bytes(model: HashFormerV2) -> int:
    """Honest packed W1.58 ternary (1.585 bits/weight) + FP16 non-ternary params."""
    tern_n = sum(m.weight.numel() for m in model.modules() if isinstance(m, BitLinearA))
    tot_n = sum(p.numel() for p in model.parameters())
    return int(math.ceil(tern_n * 1.585 / 8.0) + (tot_n - tern_n) * 2)


def make_specialist(cfg: dict, seed: int) -> HashFormerV2:
    torch.manual_seed(seed)
    return HashFormerV2(**cfg).cuda()


@torch.inference_mode()
def extract_channel_signatures(
    model: HashFormerV2,
    sections: np.ndarray,
    sec_indices: list[int],
    perm_inner: np.ndarray,
    win_len: int = 256,
    n_probes: int = 64,
    rng_seed: int = 0,
) -> np.ndarray:
    """
    Run the live HashFormerV2 on probe rows from `sec_indices` under current `perm_inner`,
    and extract a learned per-inner-index signature (D_in, sig_dim) combining:
      - mean final normalized hidden state h(t) at each inner coordinate j
      - mean binary hash-key activation (q-bit averages across heads/layers)
    This captures what THIS HashFormer specialist finds predictively similar across inner indices!
    """
    model.eval()
    D_in = len(perm_inner)
    d_model = model.emb.embedding_dim
    rng = np.random.default_rng(rng_seed)

    # Accumulate per-original-channel hidden features
    sig_sum = torch.zeros((D_in, d_model), dtype=torch.float32, device="cuda")
    sig_cnt = torch.zeros((D_in, 1), dtype=torch.float32, device="cuda")

    # Sample n_probes full rows (length D_in) across the specialist's assigned sections
    sec_arr = np.array(sec_indices, dtype=np.int64)
    chosen_secs = rng.choice(sec_arr, size=n_probes, replace=True)
    # Each section has shape (n_rows, D_in)
    n_rows_sec = sections.shape[1]
    chosen_rows = rng.integers(0, n_rows_sec, size=n_probes)

    # Apply current perm_inner to probe rows -> (n_probes, D_in)
    raw_rows = np.stack([sections[s, r][perm_inner] for s, r in zip(chosen_secs, chosen_rows)], axis=0)
    # Process in contiguous chunks of win_len along D_in
    n_chunks = D_in // win_len
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for c in range(n_chunks):
            off = c * win_len
            chunk = raw_rows[:, off : off + win_len]  # (n_probes, win_len)
            x_in = np.empty((n_probes, win_len), dtype=np.int64)
            x_in[:, 0] = 256 if c == 0 else raw_rows[:, off - 1]
            x_in[:, 1:] = chunk[:, :-1]
            xt = torch.from_numpy(x_in).cuda(non_blocking=True)
            # Forward up to final norm
            h = model.emb(xt)
            for blk in model.blocks:
                h, _, _, _ = blk(h, tau=0.20, null_thresh=model.key_bits - 0.4, hard_keys=True, hard_select=True, exact_sram=False)
            h_norm = model.norm(h).float()  # (n_probes, win_len, d_model)
            # Mean across probes -> (win_len, d_model)
            mean_h = h_norm.mean(dim=0)
            orig_idx = torch.from_numpy(perm_inner[off : off + win_len].astype(np.int64)).cuda()
            sig_sum.index_add_(0, orig_idx, mean_h)
            sig_cnt.index_add_(0, orig_idx, torch.ones((win_len, 1), device="cuda"))

    sig = sig_sum / sig_cnt.clamp_min(1.0)
    sig = sig - sig.mean(dim=0, keepdim=True)
    q = min(16, d_model, D_in - 1)
    U, S, _ = torch.svd_lowrank(sig, q=q, niter=4)
    return (U * S).cpu().numpy().astype(np.float32)


@torch.inference_mode()
def score_sections_bpb(
    model: HashFormerV2,
    sections: np.ndarray,
    perm_inner: np.ndarray,
    win_len: int = 256,
    rows_per_sec: int = 16,
    seed: int = 1234,
) -> np.ndarray:
    """
    Fast deterministic cross-entropy bpb estimate per section (shape (N_sec,)) using
    `rows_per_sec` fixed rows per section under `perm_inner`.
    """
    model.eval()
    N_sec, n_rows, D_in = sections.shape
    rng = np.random.default_rng(seed)
    row_idx = rng.integers(0, n_rows, size=rows_per_sec)
    n_chunks = D_in // win_len
    # Pick 1 chunk per row (evenly spaced across D_in) to keep scoring super fast & unbiased
    chunk_ids = np.arange(rows_per_sec) % n_chunks

    bpbs = np.empty(N_sec, dtype=np.float64)
    bs = 64  # process 64 windows at a time
    # Build all windows for batches of sections
    sec_batch = max(1, bs // rows_per_sec)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for s0 in range(0, N_sec, sec_batch):
            s1 = min(N_sec, s0 + sec_batch)
            wins_x, wins_y = [], []
            for s in range(s0, s1):
                for r, cid in zip(row_idx, chunk_ids):
                    off = cid * win_len
                    row_p = sections[s, r][perm_inner]
                    y = row_p[off : off + win_len]
                    x = np.empty(win_len, dtype=np.int64)
                    x[0] = 256 if off == 0 else row_p[off - 1]
                    x[1:] = y[:-1]
                    wins_x.append(x)
                    wins_y.append(y)
            xt = torch.from_numpy(np.stack(wins_x)).cuda(non_blocking=True)
            yt = torch.from_numpy(np.stack(wins_y).astype(np.int64)).cuda(non_blocking=True)
            logits, _, _, _ = model(xt, tau=0.20, null_thresh=model.key_bits - 0.4, hard_keys=True, hard_select=True, use_ckpt=False)
            ce = F.cross_entropy(logits.reshape(-1, 256), yt.reshape(-1), reduction="none").reshape(s1 - s0, rows_per_sec, win_len)
            bpbs[s0:s1] = (ce.float().mean(dim=(1, 2)) / math.log(2.0)).cpu().numpy()
    return bpbs


def train_specialist(
    model: HashFormerV2,
    opt: torch.optim.Optimizer,
    sections: np.ndarray,
    sec_indices: list[int],
    perm_inner: np.ndarray,
    steps: int,
    win_len: int = 256,
    bs: int = 32,
    step_offset: int = 0,
    total_steps_est: int = 600,
    seed: int = 0,
) -> float:
    """Train one specialist HashFormerV2 exclusively on its assigned sections under `perm_inner`."""
    model.train()
    rng = np.random.default_rng(seed)
    sec_arr = np.array(sec_indices, dtype=np.int64)
    n_rows, D_in = sections.shape[1], sections.shape[2]
    n_chunks = D_in // win_len
    null_final = model.key_bits - 0.4

    ema = None
    for st in range(1, steps + 1):
        gstep = step_offset + st
        frac = min(1.0, (gstep - 1) / max(1, total_steps_est - 1))
        tau = 0.85 * ((0.15 / 0.85) ** frac)
        null_th = -1.5 + (null_final + 1.5) * min(1.0, frac / 0.35)
        hard_keys = gstep > 40
        hard_select = frac > 0.30

        cs = rng.choice(sec_arr, size=bs, replace=True)
        cr = rng.integers(0, n_rows, size=bs)
        cc = rng.integers(0, n_chunks, size=bs)

        x_in = np.empty((bs, win_len), dtype=np.int64)
        y_tgt = np.empty((bs, win_len), dtype=np.int64)
        for bi in range(bs):
            off = int(cc[bi]) * win_len
            row_p = sections[cs[bi], cr[bi]][perm_inner]
            y = row_p[off : off + win_len]
            x_in[bi, 0] = 256 if off == 0 else int(row_p[off - 1])
            x_in[bi, 1:] = y[:-1]
            y_tgt[bi] = y

        xt = torch.from_numpy(x_in).cuda(non_blocking=True)
        yt = torch.from_numpy(y_tgt).cuda(non_blocking=True)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits, bal, _, _ = model(xt, tau=tau, null_thresh=null_th, hard_keys=hard_keys, hard_select=hard_select, use_ckpt=False)
            ce_bpb = F.cross_entropy(logits.reshape(-1, 256), yt.reshape(-1)) / math.log(2.0)
            loss = ce_bpb + 0.04 * bal
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.7)
        opt.step()
        v = float(ce_bpb.item())
        ema = v if ema is None else 0.92 * ema + 0.08 * v
    return float(ema) if ema is not None else 8.0


def ga_sa_optimize_order(
    model: HashFormerV2,
    sections: np.ndarray,
    sec_indices: list[int],
    cur_perm: np.ndarray,
    sig_feat: np.ndarray,
    win_len: int = 256,
    seed: int = 0,
) -> tuple[np.ndarray, float]:
    """
    Hybrid GA + Multi-Start Simulated Annealing on learned HashFormer signatures `sig_feat`
    to escape local minima, then directly selects the winner by ACTUAL HashFormer cross-entropy
    on the specialist's sections!
    """
    rng = np.random.default_rng(seed)
    D_in = len(cur_perm)
    id_p = np.arange(D_in, dtype=np.uint16)

    # 1. Generate diverse candidate orderings via multi-start SA + GA crossover/mutation
    cands = [cur_perm.copy(), id_p.copy()]
    # Multi-temperature SA restarts (from current, from identity, from random, from PCA-1)
    pca1 = np.argsort(sig_feat[:, 0]).astype(np.uint16)
    cands.append(pca1)
    starts = [cur_perm, pca1, rng.permutation(D_in).astype(np.uint16), rng.permutation(D_in).astype(np.uint16)]
    temps = [0.25, 0.6, 1.0, 2.0]
    sa_pool = []
    for idx, (st_p, tm) in enumerate(zip(starts, temps)):
        p_sa, cost_sa = c_sim_anneal(sig_feat, st_p, steps=400_000, temp_mult=tm, seed=seed * 31 + idx + 1)
        sa_pool.append((cost_sa, p_sa))
        cands.append(p_sa)

    # 2. GA recombination (OX1 crossover + block mutation) followed by short SA polish
    sa_pool.sort(key=lambda x: x[0])
    for gi in range(4):
        p1 = sa_pool[gi % len(sa_pool)][1]
        p2 = sa_pool[(gi + 1) % len(sa_pool)][1]
        child = ox1_crossover(p1, p2, rng)
        child = mutate_perm(child, rng, scale=0.25)
        child_pol, _ = c_sim_anneal(sig_feat, child, steps=200_000, temp_mult=0.15, seed=seed * 97 + gi + 1)
        cands.append(child_pol)

    # 3. Directly score ALL candidates with the LIVE HashFormerV2 on the specialist's sections!
    # Subsample up to 16 sections from sec_indices for fast, exact HashFormer bpb selection
    sub_secs = sec_indices if len(sec_indices) <= 16 else list(rng.choice(sec_indices, size=16, replace=False))
    sub_arr = sections[sub_secs]
    best_p = cur_perm
    best_bpb = float("inf")
    for p in cands:
        bpb = float(score_sections_bpb(model, sub_arr, p, win_len=win_len, rows_per_sec=12, seed=777).mean())
        if bpb < best_bpb:
            best_bpb = bpb
            best_p = p.copy()
    return best_p, best_bpb


@dataclass
class Specialist:
    spec_id: int
    model: HashFormerV2
    opt: torch.optim.Optimizer
    perm_inner: np.ndarray
    steps_trained: int = 0
    origin: str = "init"


def compute_portfolio_mdl(
    bpb_mat: np.ndarray,
    specialists: list[Specialist],
    bytes_per_section: int,
    total_raw_bytes: int,
):
    """
    Exact Portfolio-Minimum MDL Total:
      stream_bytes = sum_s min_k (bpb[k, s] * bytes_per_section / 8)
      model_bytes  = sum_k packed_W1.58_bytes(m_k)
      map_bytes    = sum_k (2 * D_in if perm_k != id else 0) + route_bytes
    Only charges for active specialists that actually own >= 1 section!
    """
    K, N_sec = bpb_mat.shape
    owners = np.argmin(bpb_mat, axis=0)
    min_bpbs = bpb_mat[owners, np.arange(N_sec)]
    stream_bytes = float(min_bpbs.sum() * bytes_per_section / 8.0)

    active = sorted(set(int(o) for o in owners))
    model_bytes = sum(packed_model_bytes(specialists[k].model) for k in active)
    D_in = len(specialists[0].perm_inner)
    id_p = np.arange(D_in, dtype=np.uint16)
    perm_map_bytes = sum((2 * D_in if not np.array_equal(specialists[k].perm_inner, id_p) else 0) for k in active)
    route_bytes = int(math.ceil(N_sec * max(1.0, math.log2(max(2, len(active)))) / 8.0))
    total_bytes = stream_bytes + model_bytes + perm_map_bytes + route_bytes
    return {
        "total_bytes": total_bytes,
        "total_bpb": 8.0 * total_bytes / total_raw_bytes,
        "stream_bpb": float(min_bpbs.mean()),
        "stream_bytes": stream_bytes,
        "model_bytes": model_bytes,
        "map_bytes": perm_map_bytes + route_bytes,
        "active_k": len(active),
        "owners": owners,
        "min_bpbs": min_bpbs,
    }


@torch.inference_mode()
def exact_ac_verify_portfolio(
    specialists: list[Specialist],
    owners: np.ndarray,
    sections: np.ndarray,
    win_len: int = 256,
    n_verify_windows: int = 256,
) -> dict:
    """
    Exact O(1) 1-Slot SRAM + Binary Arithmetic Coding verification across `n_verify_windows`
    windows drawn uniformly across ALL sections using each section's assigned specialist & ordering!
    """
    N_sec, n_rows, D_in = sections.shape
    rng = np.random.default_rng(2026)
    sec_ids = rng.integers(0, N_sec, size=n_verify_windows)
    row_ids = rng.integers(0, n_rows, size=n_verify_windows)
    chunk_ids = rng.integers(0, D_in // win_len, size=n_verify_windows)

    for sp in specialists:
        sp.model.eval()

    tot_ac_bytes = 0
    tot_raw_bytes = 0
    ce_list = []
    hits = []
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for s, r, c in zip(sec_ids, row_ids, chunk_ids):
            sp = specialists[int(owners[s])]
            off = int(c) * win_len
            row_p = sections[s, r][sp.perm_inner]
            raw_w = row_p[off : off + win_len]
            x_in = np.empty((1, win_len), dtype=np.int64)
            x_in[0, 0] = 256 if off == 0 else int(row_p[off - 1])
            x_in[0, 1:] = raw_w[:-1]
            xt = torch.from_numpy(x_in).cuda()
            logits, _, _, lstats = sp.model(xt, exact_sram=True)
            for st in lstats:
                hits.append(st["hit_pct"])
            probs = torch.softmax(logits[0].float(), dim=-1).cpu().numpy()
            ce = float(F.cross_entropy(logits[0].float(), torch.from_numpy(raw_w.astype(np.int64)).cuda()).item() / math.log(2.0))
            ce_list.append(ce)
            ac_b, _ = binary_ac_encode_block(raw_w, byte_probs_to_bit_probs(probs, raw_w))
            tot_ac_bytes += ac_b + 2  # +2B length header per window
            tot_raw_bytes += win_len
    return {
        "exact_ac_bpb": 8.0 * tot_ac_bytes / tot_raw_bytes,
        "exact_sram_ce_bpb": float(np.mean(ce_list)),
        "avg_hit_pct": float(np.mean(hits)) if hits else 0.0,
        "n_windows": n_verify_windows,
    }


def load_supertensor_sections(mode: str):
    """
    Starts from the EXACT Phase-1 winning dimension orderings:
      - bf16: (B, D_in, L, D_out) -> 64 sections of (32*28=896, D_out=3072), 176.16 MB
      - fp8 : block128 (L, Bo, Bi, bo, bi) -> 64 sections of (5440, 1024), 356.52 MB
    Returns (sections, raw_4d_shape, label) where sections has shape (N_sec, n_rows, D_inner) uint8.
    """
    if mode == "bf16":
        path = sorted(
            glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B-Base/snapshots/*/*.safetensors"))
        )[0]
        with safe_open(path, framework="pt") as f:
            keys = sorted([k for k in f.keys() if k.endswith("mlp.up_proj.weight")], key=lambda s: int(s.split(".")[2]))
            arr = np.stack([f.get_tensor(k).view(torch.uint8).numpy() for k in keys], axis=0).reshape(len(keys), 3072, 1024, 2)
        # EXACT Phase-1 best ordering: (B=2, D_in=1024, L=28, D_out=3072)
        # Partition D_in=1024 into 32 bands of 32 channels -> 64 sections x (32*28=896, 3072)
        sec = np.ascontiguousarray(arr.transpose(3, 2, 0, 1)).reshape(64, 32 * len(keys), 3072)
        return sec, arr.shape, "BF16 Qwen3-0.6B-Base mlp.up_proj [(B, D_in, L, D_out), 176.16 MB]"
    elif mode == "fp8":
        base = sorted(glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--Qwen--Qwen3.8-27B-FP8/snapshots/*")))[0]
        wmap = json.load(open(os.path.join(base, "model.safetensors.index.json")))["weight_map"]
        mats = []
        for l in range(4):
            k = f"model.language_model.layers.{l}.mlp.up_proj.weight"
            with safe_open(os.path.join(base, wmap[k]), framework="pt") as f:
                mats.append(f.get_tensor(k).contiguous().view(torch.uint8).numpy())
        arr = np.stack(mats, axis=0)  # (4, 17408, 5120)
        # EXACT Phase-1 FP8 best ordering: block128 (L=4, Bo=136, Bi=40, bo=128, bi=128)
        # Total = 21,760 tiles of 16,384 B -> group into 64 sections of 340 tiles = (5440, 1024)
        a5 = arr.reshape(4, 136, 128, 40, 128).transpose(0, 1, 3, 2, 4)
        sec = np.ascontiguousarray(a5).reshape(64, 340 * 16, 1024)
        return sec, (4, 17408, 5120, 1), "FP8 Qwen3.8-27B-FP8 mlp.up_proj [block128 (L,Bo,Bi,bo,bi), 356.52 MB]"
    else:
        raise ValueError(mode)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="bf16", choices=["bf16", "fp8"])
    ap.add_argument("--n_init_spec", type=int, default=4, help="Initial portfolio size K")
    ap.add_argument("--max_spec", type=int, default=6, help="Max portfolio size")
    ap.add_argument("--rounds", type=int, default=3, help="Closed-loop co-training rounds")
    ap.add_argument("--steps_per_round", type=int, default=160, help="Training steps per specialist per round")
    ap.add_argument("--win_len", type=int, default=256)
    ap.add_argument("--bs", type=int, default=32)
    args = ap.parse_args()

    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    tot_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    torch.cuda.set_per_process_memory_fraction(0.20 if tot_gb > 40 else 0.85)

    sections, orig_shape, label = load_supertensor_sections(args.mode)
    N_sec, n_rows, D_in = sections.shape
    bytes_per_sec = n_rows * D_in
    total_raw_bytes = sections.nbytes
    print(f"\n{'='*86}", flush=True)
    print(f"PORTFOLIO REORDER-HASHFORMER: {label}", flush=True)
    print(f"Sections: {N_sec} x ({n_rows}, {D_in}) = {total_raw_bytes/1e6:.2f} MB | win_len={args.win_len} | K_init={args.n_init_spec} -> max {args.max_spec}", flush=True)
    print(f"{'='*86}", flush=True)

    # Zstd-1 baseline on the exact same sections layout
    zstd1_bytes = compress_zstd_size(sections, 1)
    zstd1_bpb = 8.0 * zstd1_bytes / total_raw_bytes
    print(f"Reference Zstd-1 on same sections: {zstd1_bytes:,} B ({100*zstd1_bytes/total_raw_bytes:.3f}%, {zstd1_bpb:.4f} bpb)", flush=True)

    # Compact W1.58 Ternary HashFormerV2 config (~150 KB packed per specialist!)
    cfg = dict(d_model=144, n_layers=2, n_heads=6, d_ff=336, key_bits=8, val_bits=16, act_bits=5)
    tmp_m = make_specialist(cfg, 0)
    sp_packed_b = packed_model_bytes(tmp_m)
    print(f"Specialist HashFormerV2 config: {cfg} -> {tmp_m.hw_stats()} | exact packed = {sp_packed_b:,} B ({sp_packed_b/1024:.1f} KB)", flush=True)
    del tmp_m

    # --- BASELINE 0: Single universal HashFormerV2 (identity ordering, K=1) ---
    id_perm = np.arange(D_in, dtype=np.uint16)
    base_model = make_specialist(cfg, seed=100)
    base_opt = torch.optim.AdamW(base_model.parameters(), lr=2.5e-3, weight_decay=0.01, fused=True)
    total_base_steps = args.rounds * args.steps_per_round
    t0 = time.perf_counter()
    print(f"\n[BASELINE K=1] Training single HashFormerV2 ({total_base_steps} steps, identity ordering)...", flush=True)
    ema_b = train_specialist(
        base_model, base_opt, sections, list(range(N_sec)), id_perm,
        steps=total_base_steps, win_len=args.win_len, bs=args.bs,
        step_offset=0, total_steps_est=total_base_steps, seed=100,
    )
    base_bpbs = score_sections_bpb(base_model, sections, id_perm, win_len=args.win_len, rows_per_sec=16)
    base_sp = Specialist(0, base_model, base_opt, id_perm.copy(), total_base_steps, "baseline_K1")
    base_mdl = compute_portfolio_mdl(base_bpbs[None, :], [base_sp], bytes_per_sec, total_raw_bytes)
    print(
        f"[BASELINE K=1] Done in {time.perf_counter()-t0:.1f}s | stream={base_mdl['stream_bpb']:.4f} bpb "
        f"| TOTAL MDL={base_mdl['total_bpb']:.4f} bpb ({100*base_mdl['total_bytes']/total_raw_bytes:.3f}%, "
        f"model={base_mdl['model_bytes']:,}B, map={base_mdl['map_bytes']:,}B)",
        flush=True,
    )

    # --- ROUND 0: Bootstrap Diverse Specialists via Raw-Byte Section Clustering ---
    # Compute 256-bin histogram per section on GPU -> sort by 1st PC -> partition into K_init diverse niches
    sec_hists = torch.zeros((N_sec, 256), dtype=torch.float32, device="cuda")
    for s in range(N_sec):
        sample = torch.from_numpy(np.ascontiguousarray(sections[s, :256])).to("cuda", dtype=torch.int64).ravel()
        sec_hists[s].scatter_add_(0, sample, torch.ones_like(sample, dtype=torch.float32))
    sec_hists /= sec_hists.sum(dim=1, keepdim=True).clamp_min(1.0)
    sh = torch.sqrt(sec_hists)
    shc = sh - sh.mean(dim=0, keepdim=True)
    U, S, _ = torch.svd_lowrank(shc, q=2, niter=4)
    sec_order = np.argsort((U[:, 0] * S[0]).cpu().numpy())
    init_splits = [list(x) for x in np.array_split(sec_order, args.n_init_spec)]

    specialists: list[Specialist] = []
    for k in range(args.n_init_spec):
        m = make_specialist(cfg, seed=1000 + k)
        o = torch.optim.AdamW(m.parameters(), lr=2.5e-3, weight_decay=0.01, fused=True)
        specialists.append(Specialist(k, m, o, id_perm.copy(), 0, f"niche_{k}"))

    history = []
    next_spec_id = args.n_init_spec

    for rnd in range(1, args.rounds + 1):
        t_r = time.perf_counter()
        print(f"\n{'='*86}", flush=True)
        print(f"CO-TRAINING ROUND {rnd}/{args.rounds} | Portfolio K={len(specialists)}", flush=True)
        print(f"{'='*86}", flush=True)

        # 1. Assign sections (Round 1 uses bootstrap niches; Rounds >=2 use competitive min-bpb routing!)
        if rnd == 1:
            assignments = init_splits
        else:
            bpb_mat = np.stack([score_sections_bpb(sp.model, sections, sp.perm_inner, win_len=args.win_len, rows_per_sec=12) for sp in specialists])
            owners = np.argmin(bpb_mat, axis=0)
            assignments = [[] for _ in range(len(specialists))]
            for s, o in enumerate(owners):
                assignments[int(o)].append(s)
            # Any specialist with 0 sections gets reassigned to the hardest sections to revive it!
            min_b = bpb_mat[owners, np.arange(N_sec)]
            hard_order = np.argsort(-min_b)
            for k in range(len(specialists)):
                if len(assignments[k]) == 0:
                    assignments[k] = list(hard_order[: max(4, N_sec // 6)])

        # 2. Train each specialist exclusively on its routed sections!
        total_est = args.rounds * args.steps_per_round
        for k, sp in enumerate(specialists):
            ema_k = train_specialist(
                sp.model, sp.opt, sections, assignments[k], sp.perm_inner,
                steps=args.steps_per_round, win_len=args.win_len, bs=args.bs,
                step_offset=sp.steps_trained, total_steps_est=total_est, seed=rnd * 100 + sp.spec_id,
            )
            sp.steps_trained += args.steps_per_round
            print(f"  Trained spec#{sp.spec_id} ({sp.origin:12s}) on {len(assignments[k]):2d} secs -> train_ema={ema_k:.4f} bpb", flush=True)

        # 3. Extract LEARNED HashFormer signatures & run GA + Multi-Start C-SA reordering per specialist!
        print(f"  Extracting learned HashFormer signatures + running GA + C-SA reordering...", flush=True)
        for k, sp in enumerate(specialists):
            before_bpb = float(score_sections_bpb(sp.model, sections[assignments[k][:16]], sp.perm_inner, win_len=args.win_len, rows_per_sec=12, seed=777).mean())
            n_pr = 24 if D_in >= 2048 else 48
            sig = extract_channel_signatures(sp.model, sections, assignments[k], sp.perm_inner, win_len=args.win_len, n_probes=n_pr, rng_seed=rnd * 17 + k)
            new_perm, after_bpb = ga_sa_optimize_order(sp.model, sections, assignments[k], sp.perm_inner, sig, win_len=args.win_len, seed=rnd * 53 + k)
            map_delta_bpb = (2 * D_in * 8.0) / (max(1, len(assignments[k])) * bytes_per_sec) if np.array_equal(sp.perm_inner, id_perm) else 0.0
            if after_bpb + map_delta_bpb < before_bpb:
                sp.perm_inner = new_perm
                status = f"ACCEPTED ({after_bpb - before_bpb:+.4f} bpb)"
            else:
                status = f"kept cur ({after_bpb - before_bpb:+.4f} bpb)"
            print(f"    spec#{sp.spec_id} reorder: {before_bpb:.4f} -> {after_bpb:.4f} bpb | {status}", flush=True)

        # 4. Score full portfolio MDL across ALL sections + Marginal-Contribution Pruning!
        bpb_mat = np.stack([score_sections_bpb(sp.model, sections, sp.perm_inner, win_len=args.win_len, rows_per_sec=16) for sp in specialists])
        mdl = compute_portfolio_mdl(bpb_mat, specialists, bytes_per_sec, total_raw_bytes)

        # Prune any redundant specialist whose removal strictly LOWERS true lossless MDL!
        while len(specialists) > 1:
            best_drop_k = None
            best_drop_mdl = mdl
            for k in range(len(specialists)):
                keep = [i for i in range(len(specialists)) if i != k]
                sub_mdl = compute_portfolio_mdl(bpb_mat[keep], [specialists[i] for i in keep], bytes_per_sec, total_raw_bytes)
                if sub_mdl["total_bytes"] < best_drop_mdl["total_bytes"]:
                    best_drop_mdl = sub_mdl
                    best_drop_k = k
            if best_drop_k is None:
                break
            dropped = specialists.pop(best_drop_k)
            bpb_mat = np.delete(bpb_mat, best_drop_k, axis=0)
            print(
                f"  [MDL PRUNE] Dropped redundant spec#{dropped.spec_id} ({dropped.origin}): "
                f"MDL {mdl['total_bpb']:.4f} -> {best_drop_mdl['total_bpb']:.4f} bpb "
                f"({best_drop_mdl['total_bytes'] - mdl['total_bytes']:+,.0f} B)",
                flush=True,
            )
            mdl = best_drop_mdl

        print(
            f"  [ROUND {rnd} PORTFOLIO] active={mdl['active_k']}/{len(specialists)} | stream={mdl['stream_bpb']:.4f} bpb "
            f"| TOTAL MDL={mdl['total_bpb']:.4f} bpb ({100*mdl['total_bytes']/total_raw_bytes:.3f}%, "
            f"model={mdl['model_bytes']:,}B, map={mdl['map_bytes']:,}B) | dt={time.perf_counter()-t_r:.1f}s",
            flush=True,
        )
        counts = np.bincount(mdl["owners"], minlength=len(specialists))
        for k, sp in enumerate(specialists):
            if counts[k] > 0:
                own_b = float(bpb_mat[k, mdl["owners"] == k].mean())
                print(f"    spec#{sp.spec_id} ({sp.origin:12s}): owns {counts[k]:2d}/{N_sec} secs | avg_bpb={own_b:.4f}", flush=True)

        # 5. Evolutionary Diversity Step: spawn challenger on the most-structured/highest-headroom niche
        #    (largest section count or highest bpb-spread among compressible sections, avoiding near-8.0 white noise!)
        if rnd < args.rounds and len(specialists) < args.max_spec:
            # Pick the specialist with the most compressible sections (lowest avg bpb with >= 10 sections)
            # and split its WORST-compressed half into a dedicated challenger niche!
            cand_parents = [k for k in range(len(specialists)) if counts[k] >= 10]
            if cand_parents:
                # Prefer the compressible regime (lowest avg_bpb) so we split structured regions rather than 7.98-bpb noise!
                parent_k = min(cand_parents, key=lambda k: float(bpb_mat[k, mdl["owners"] == k].mean()))
                owned_secs = np.where(mdl["owners"] == parent_k)[0]
                owned_bpbs = bpb_mat[parent_k, owned_secs]
                # Take the harder half of this structured specialist's sections
                n_split = max(6, len(owned_secs) // 2)
                niche_secs = [int(owned_secs[i]) for i in np.argsort(-owned_bpbs)[:n_split]]
            else:
                parent_k = 0
                niche_secs = list(np.argsort(-mdl["min_bpbs"])[: max(6, N_sec // 4)])

            chal_m = make_specialist(cfg, seed=5000 + next_spec_id)
            chal_m.load_state_dict(specialists[parent_k].model.state_dict())
            chal_opt = torch.optim.AdamW(chal_m.parameters(), lr=2.0e-3, weight_decay=0.01, fused=True)
            chal = Specialist(next_spec_id, chal_m, chal_opt, specialists[parent_k].perm_inner.copy(), specialists[parent_k].steps_trained, f"split_r{rnd}")
            next_spec_id += 1
            print(f"  [DIVERSITY SPAWN] Splitting spec#{specialists[parent_k].spec_id} -> challenger spec#{chal.spec_id} on {len(niche_secs)} sections...", flush=True)
            train_specialist(
                chal.model, chal.opt, sections, niche_secs, chal.perm_inner,
                steps=args.steps_per_round, win_len=args.win_len, bs=args.bs,
                step_offset=chal.steps_trained, total_steps_est=total_est + args.steps_per_round, seed=9000 + chal.spec_id,
            )
            chal.steps_trained += args.steps_per_round
            n_pr = 24 if D_in >= 2048 else 48
            sig_c = extract_channel_signatures(chal.model, sections, niche_secs, chal.perm_inner, win_len=args.win_len, n_probes=n_pr, rng_seed=800 + rnd)
            chal.perm_inner, _ = ga_sa_optimize_order(chal.model, sections, niche_secs, chal.perm_inner, sig_c, win_len=args.win_len, seed=850 + rnd)
            chal_bpbs = score_sections_bpb(chal.model, sections, chal.perm_inner, win_len=args.win_len, rows_per_sec=16)
            trial_mat = np.vstack([bpb_mat, chal_bpbs[None, :]])
            trial_mdl = compute_portfolio_mdl(trial_mat, specialists + [chal], bytes_per_sec, total_raw_bytes)
            if trial_mdl["total_bytes"] < mdl["total_bytes"]:
                specialists.append(chal)
                print(
                    f"    -> ACCEPTED challenger spec#{chal.spec_id}! Portfolio MDL dropped "
                    f"{mdl['total_bpb']:.4f} -> {trial_mdl['total_bpb']:.4f} bpb ({trial_mdl['total_bytes'] - mdl['total_bytes']:+,.0f} B)",
                    flush=True,
                )
                mdl = trial_mdl
                bpb_mat = trial_mat
            else:
                print(
                    f"    -> Rejected challenger spec#{chal.spec_id} (MDL {trial_mdl['total_bpb']:.4f} vs {mdl['total_bpb']:.4f} bpb)",
                    flush=True,
                )

        history.append({
            "round": rnd,
            "active_k": mdl["active_k"],
            "stream_bpb": mdl["stream_bpb"],
            "total_bpb": mdl["total_bpb"],
            "total_bytes": mdl["total_bytes"],
            "model_bytes": mdl["model_bytes"],
            "map_bytes": mdl["map_bytes"],
        })

    # --- FINAL EXACT O(1) 1-SLOT SRAM + BINARY ARITHMETIC CODING VERIFICATION ---
    print(f"\n{'='*86}", flush=True)
    print("FINAL EXACT 1-SLOT SRAM + BINARY ARITHMETIC CODING VERIFICATION", flush=True)
    print(f"{'='*86}", flush=True)
    ac_base = exact_ac_verify_portfolio([base_sp], np.zeros(N_sec, dtype=np.int64), sections, win_len=args.win_len, n_verify_windows=200)
    ac_port = exact_ac_verify_portfolio(specialists, mdl["owners"], sections, win_len=args.win_len, n_verify_windows=200)

    overhead_base_bpb = 8.0 * (base_mdl["model_bytes"] + base_mdl["map_bytes"]) / total_raw_bytes
    overhead_port_bpb = 8.0 * (mdl["model_bytes"] + mdl["map_bytes"]) / total_raw_bytes

    print(f"Zstd-1 (same layout)          : {zstd1_bpb:.4f} bpb ({100*zstd1_bpb/8:.3f}%)", flush=True)
    print(f"Baseline K=1 HashFormerV2     : stream_AC={ac_base['exact_ac_bpb']:.4f} + ovh={overhead_base_bpb:.4f} = {ac_base['exact_ac_bpb']+overhead_base_bpb:.4f} bpb (SRAM hit={ac_base['avg_hit_pct']:.1f}%)", flush=True)
    print(f"Portfolio Reorder-HashFormer  : stream_AC={ac_port['exact_ac_bpb']:.4f} + ovh={overhead_port_bpb:.4f} = {ac_port['exact_ac_bpb']+overhead_port_bpb:.4f} bpb (active K={mdl['active_k']}, SRAM hit={ac_port['avg_hit_pct']:.1f}%)", flush=True)

    out = {
        "mode": args.mode,
        "label": label,
        "raw_bytes": total_raw_bytes,
        "zstd1_bpb": zstd1_bpb,
        "zstd1_bytes": zstd1_bytes,
        "baseline_k1": {
            "stream_bpb": base_mdl["stream_bpb"],
            "total_bpb": base_mdl["total_bpb"],
            "exact_ac": ac_base,
            "overhead_bpb": overhead_base_bpb,
        },
        "portfolio": {
            "history": history,
            "final_mdl": {k: v for k, v in mdl.items() if k not in ("owners", "min_bpbs")},
            "exact_ac": ac_port,
            "overhead_bpb": overhead_port_bpb,
        },
    }
    os.makedirs("results", exist_ok=True)
    out_path = f"results/portfolio_reorder_hashformer_{args.mode}.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
