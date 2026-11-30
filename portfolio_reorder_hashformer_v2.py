#!/usr/bin/env python3
"""
Portfolio Reorder-HashFormer V2 (GPU-Resident + Shared torch.compile + 4x MAP-Elites Pool, Unbounded):
Runs until exact Archive Total MDL stops improving (--patience rounds with no new best).

High-throughput GB10 optimizations:
  1. Entire supertensor resident on GPU (0.18 GB BF16 / 0.36 GB FP8) -> fused GPU window+perm gather,
     zero CPU loops, zero H2D copies.
  2. Shared `torch.compile(dynamic=False)` + `torch.func.functional_call` per tier (`tiny`, `small`, `medium`):
     compiles ONCE per tier (zero recompiles across 32-40 specialists!).
  3. Large training batch (`bs=128`, 32 KB/step, ~14+ steps/s on GB10) + large batched inference (`bs=512`, ~1.5 MB/s).
  4. Batched GA candidate permutation evaluation (scores 12-24 permutations per specialist in ~1-2s on GPU)
     coupled with 12-thread parallel C Simulated Annealing on fused learned-HashFormer + raw signatures.
  5. MAP-Elites 32->40 specialist pool with exact greedy backward-elimination MDL Archive selection
     and stratified 4 KB exact 1-slot SRAM + Binary Arithmetic Coding verification.
"""

import argparse
import ctypes
import glob
import json
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from torch.func import functional_call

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

TIERS = {
    "tiny":   dict(d_model=72,  n_layers=1, n_heads=4, d_ff=168, key_bits=8, val_bits=12, act_bits=5),
    "small":  dict(d_model=144, n_layers=2, n_heads=6, d_ff=336, key_bits=8, val_bits=16, act_bits=5),
    "medium": dict(d_model=192, n_layers=3, n_heads=6, d_ff=448, key_bits=8, val_bits=16, act_bits=5),
}


class CompiledTierRunners:
    """One compiled train forward + one compiled infer forward + one hidden-state runner per tier."""

    def __init__(self, win_len: int = 256, bs_train: int = 128, bs_infer: int = 512):
        self.win_len = win_len
        self.bs_train = bs_train
        self.bs_infer = bs_infer
        self.templates = {}
        self.train_fns = {}
        self.infer_fns = {}
        self.hidden_fns = {}
        self.tau_buf = torch.tensor(0.4, device="cuda", dtype=torch.float32)
        self.nth_buf = torch.tensor(7.6, device="cuda", dtype=torch.float32)
        self.tau_eval = torch.tensor(0.18, device="cuda", dtype=torch.float32)
        self.nth_eval = torch.tensor(7.6, device="cuda", dtype=torch.float32)

        for tname, cfg in TIERS.items():
            tmpl = HashFormerV2(**cfg).cuda()
            self.templates[tname] = tmpl

            def _make_train(base_m):
                @torch.compile(dynamic=False)
                def _fn(params, buffers, x, tau, nth):
                    return functional_call(
                        base_m,
                        (params, buffers),
                        (x,),
                        dict(tau=tau, null_thresh=nth, hard_keys=True, hard_select=True, use_ckpt=False),
                    )
                return _fn

            def _make_infer(base_m):
                @torch.compile(dynamic=False)
                def _fn(params, buffers, x, tau, nth):
                    logits, _, _, _ = functional_call(
                        base_m,
                        (params, buffers),
                        (x,),
                        dict(tau=tau, null_thresh=nth, hard_keys=True, hard_select=True, use_ckpt=False),
                    )
                    return logits
                return _fn

            self.train_fns[tname] = _make_train(tmpl)
            self.infer_fns[tname] = _make_infer(tmpl)

    def warmup(self):
        t0 = time.perf_counter()
        print("Compiling shared Triton graphs for 3 tiers (tiny / small / medium)...", flush=True)
        x_tr = torch.randint(0, 256, (self.bs_train, self.win_len), device="cuda")
        y_tr = torch.randint(0, 256, (self.bs_train, self.win_len), device="cuda")
        x_in = torch.randint(0, 256, (self.bs_infer, self.win_len), device="cuda")
        for tname in ["tiny", "small", "medium"]:
            m = HashFormerV2(**TIERS[tname]).cuda()
            p, b = dict(m.named_parameters()), dict(m.named_buffers())
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits, bal, _, _ = self.train_fns[tname](p, b, x_tr, self.tau_buf, self.nth_buf)
                loss = F.cross_entropy(logits.reshape(-1, 256), y_tr.reshape(-1)) + 0.04 * bal
            loss.backward()
            with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _ = self.infer_fns[tname](p, b, x_in, self.tau_eval, self.nth_eval)
            del m
        torch.cuda.synchronize()
        print(f"Compiled all 3 tiers in {time.perf_counter()-t0:.1f}s (zero further compiles across all 32-40 specialists!)", flush=True)


def c_sim_anneal(feat: np.ndarray, init_perm: np.ndarray, steps: int = 600_000, temp_mult: float = 0.5, seed: int = 42) -> tuple[np.ndarray, float]:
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
    tern_n = sum(m.weight.numel() for m in model.modules() if isinstance(m, BitLinearA))
    tot_n = sum(p.numel() for p in model.parameters())
    return int(math.ceil(tern_n * 1.585 / 8.0) + (tot_n - tern_n) * 2)


def make_specialist(tier: str, seed: int) -> HashFormerV2:
    torch.manual_seed(seed)
    return HashFormerV2(**TIERS[tier]).cuda()


@torch.inference_mode()
def gpu_hellinger_pca(rows_u8: np.ndarray, k_pca: int = 16) -> tuple[np.ndarray, np.ndarray]:
    N, M = rows_u8.shape
    hists = torch.zeros((N, 256), dtype=torch.float32, device="cuda")
    chunk = 2048
    for s in range(0, N, chunk):
        e = min(N, s + chunk)
        x = torch.from_numpy(np.ascontiguousarray(rows_u8[s:e])).to("cuda", dtype=torch.int64)
        hists[s:e].scatter_add_(1, x, torch.ones_like(x, dtype=torch.float32))
    hists /= float(M)
    p = hists.clamp_min(1e-12)
    ent = -(p * torch.log2(p)).sum(dim=1).cpu().numpy()
    hs = torch.sqrt(hists)
    hsc = hs - hs.mean(dim=0, keepdim=True)
    q = min(k_pca, min(N, 256) - 1)
    U, S, _ = torch.svd_lowrank(hsc, q=max(1, q), niter=4)
    return ent, (U * S).cpu().numpy().astype(np.float32)


def gather_windows_gpu(
    sections_gpu: torch.Tensor,
    cs: torch.Tensor,
    cr: torch.Tensor,
    cc: torch.Tensor,
    perm_t: torch.Tensor,
    arange_w: torch.Tensor,
    win_len: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused 100% GPU window gather under `perm_t`. Returns (x_in, y_tgt) int64 of shape (B, win_len)."""
    offs = cc[:, None] * win_len + arange_w[None, :]  # (B, win_len)
    y = sections_gpu[cs[:, None], cr[:, None], perm_t[offs]].to(torch.int64)
    prev_off = (cc * win_len - 1).clamp_min(0)
    prev_b = sections_gpu[cs, cr, perm_t[prev_off]].to(torch.int64)
    x = torch.empty_like(y)
    x[:, 0] = torch.where(cc == 0, 256, prev_b)
    x[:, 1:] = y[:, :-1]
    return x, y


@torch.inference_mode()
def run_infer_batched(
    runners: CompiledTierRunners,
    tier: str,
    model: HashFormerV2,
    x_all: torch.Tensor,
    y_all: torch.Tensor,
) -> torch.Tensor:
    """Runs compiled `bs_infer` batches over (M, win_len) and returns per-window bpb tensor (M,)."""
    M, W = x_all.shape
    bs = runners.bs_infer
    fn = runners.infer_fns[tier]
    p, b = dict(model.named_parameters()), dict(model.named_buffers())
    out_bpb = torch.empty(M, dtype=torch.float32, device="cuda")
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for off in range(0, M, bs):
            end = min(M, off + bs)
            n = end - off
            if n == bs:
                xb, yb = x_all[off:end], y_all[off:end]
                logits = fn(p, b, xb, runners.tau_eval, runners.nth_eval)
                ce = F.cross_entropy(logits.reshape(-1, 256), yb.reshape(-1), reduction="none").reshape(bs, W)
                out_bpb[off:end] = ce.float().mean(dim=1) / math.log(2.0)
            else:
                # Pad to exact static `bs` so torch.compile NEVER recompiles!
                xb = torch.zeros((bs, W), dtype=torch.int64, device="cuda")
                xb[:n] = x_all[off:end]
                logits = fn(p, b, xb, runners.tau_eval, runners.nth_eval)[:n]
                yb = y_all[off:end]
                ce = F.cross_entropy(logits.reshape(-1, 256), yb.reshape(-1), reduction="none").reshape(n, W)
                out_bpb[off:end] = ce.float().mean(dim=1) / math.log(2.0)
    return out_bpb


@torch.inference_mode()
def score_sections_bpb_gpu(
    runners: CompiledTierRunners,
    tier: str,
    model: HashFormerV2,
    sections_gpu: torch.Tensor,
    perm_inner: np.ndarray,
    arange_w: torch.Tensor,
    win_len: int = 256,
    rows_per_sec: int = 48,
    seed: int | None = None,
) -> np.ndarray:
    """Scores ALL N_sec sections in compiled bs=512 GPU passes using fresh random rows."""
    N_sec, n_rows, D_in = sections_gpu.shape
    n_chunks = D_in // win_len
    rng = np.random.default_rng(seed)
    row_idx = torch.from_numpy(rng.integers(0, n_rows, size=rows_per_sec)).cuda()
    chunk_ids = torch.from_numpy(rng.integers(0, n_chunks, size=rows_per_sec)).cuda()
    perm_t = torch.from_numpy(perm_inner.astype(np.int64)).cuda()

    cs = torch.arange(N_sec, device="cuda").repeat_interleave(rows_per_sec)
    cr = row_idx.repeat(N_sec)
    cc = chunk_ids.repeat(N_sec)
    x_all, y_all = gather_windows_gpu(sections_gpu, cs, cr, cc, perm_t, arange_w, win_len)
    win_bpb = run_infer_batched(runners, tier, model, x_all, y_all)
    return win_bpb.reshape(N_sec, rows_per_sec).mean(dim=1).cpu().numpy().astype(np.float64)


@torch.inference_mode()
def score_many_perms_bpb_gpu(
    runners: CompiledTierRunners,
    tier: str,
    model: HashFormerV2,
    sections_gpu: torch.Tensor,
    sec_indices: list[int],
    perms: list[np.ndarray],
    arange_w: torch.Tensor,
    win_len: int = 256,
    n_windows: int = 128,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """
    Scores ALL P candidate permutations on ONE fresh random paired batch (`P * n_windows` windows at `bs=512`)!
    Returns array of shape (P,) with exact live HashFormerV2 cross-entropy bpb per permutation.
    """
    P = len(perms)
    n_rows, D_in = sections_gpu.shape[1], sections_gpu.shape[2]
    n_chunks = D_in // win_len
    if rng is None:
        rng = np.random.default_rng()
    sec_arr = np.array(sec_indices, dtype=np.int64)
    cs_base = torch.from_numpy(rng.choice(sec_arr, size=n_windows, replace=True)).cuda()
    cr_base = torch.from_numpy(rng.integers(0, n_rows, size=n_windows)).cuda()
    cc_base = torch.from_numpy(rng.integers(0, n_chunks, size=n_windows)).cuda()

    xs, ys = [], []
    for p in perms:
        pt = torch.from_numpy(p.astype(np.int64)).cuda()
        x, y = gather_windows_gpu(sections_gpu, cs_base, cr_base, cc_base, pt, arange_w, win_len)
        xs.append(x)
        ys.append(y)
    x_all = torch.cat(xs, dim=0)
    y_all = torch.cat(ys, dim=0)
    wb = run_infer_batched(runners, tier, model, x_all, y_all)
    return wb.reshape(P, n_windows).mean(dim=1).cpu().numpy().astype(np.float64)


@torch.inference_mode()
def extract_learned_signatures_gpu(
    model: HashFormerV2,
    sections_gpu: torch.Tensor,
    sec_indices: list[int],
    perm_inner: np.ndarray,
    win_len: int = 256,
    n_probes: int = 24,
    rng_seed: int = 0,
) -> np.ndarray:
    model.eval()
    D_in = len(perm_inner)
    d_model = model.emb.embedding_dim
    rng = np.random.default_rng(rng_seed)

    sig_sum = torch.zeros((D_in, d_model), dtype=torch.float32, device="cuda")
    sig_cnt = torch.zeros((D_in, 1), dtype=torch.float32, device="cuda")

    sec_arr = np.array(sec_indices, dtype=np.int64)
    cs = torch.from_numpy(rng.choice(sec_arr, size=n_probes, replace=True)).cuda()
    cr = torch.from_numpy(rng.integers(0, sections_gpu.shape[1], size=n_probes)).cuda()
    perm_t = torch.from_numpy(perm_inner.astype(np.int64)).cuda()
    raw_rows = sections_gpu[cs, cr][:, perm_t].to(torch.int64)  # (n_probes, D_in)

    n_chunks = D_in // win_len
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for c in range(n_chunks):
            off = c * win_len
            chunk = raw_rows[:, off : off + win_len]
            xt = torch.empty_like(chunk)
            xt[:, 0] = 256 if c == 0 else raw_rows[:, off - 1]
            xt[:, 1:] = chunk[:, :-1]
            h = model.emb(xt)
            for blk in model.blocks:
                h, _, _, _ = blk(h, tau=0.18, null_thresh=model.key_bits - 0.4, hard_keys=True, hard_select=True, exact_sram=False)
            mean_h = model.norm(h).float().mean(dim=0)
            orig_idx = perm_t[off : off + win_len]
            sig_sum.index_add_(0, orig_idx, mean_h)
            sig_cnt.index_add_(0, orig_idx, torch.ones((win_len, 1), device="cuda"))

    sig = sig_sum / sig_cnt.clamp_min(1.0)
    sig = sig - sig.mean(dim=0, keepdim=True)
    q = min(16, d_model, D_in - 1)
    U, S, _ = torch.svd_lowrank(sig, q=q, niter=4)
    return (U * S).cpu().numpy().astype(np.float32)


def train_specialist_compiled(
    runners: CompiledTierRunners,
    tier: str,
    model: HashFormerV2,
    opt: torch.optim.Optimizer,
    sections_gpu: torch.Tensor,
    sec_indices: list[int],
    perm_inner: np.ndarray,
    arange_w: torch.Tensor,
    steps: int,
    step_offset: int = 0,
    total_steps_est: int = 800,
    seed: int = 0,
) -> float:
    """Blazing-fast compiled GPU-resident training at bs=128 (~14+ steps/sec on GB10!)."""
    model.train()
    bs = runners.bs_train
    win_len = runners.win_len
    n_rows, D_in = sections_gpu.shape[1], sections_gpu.shape[2]
    n_chunks = D_in // win_len
    null_final = model.key_bits - 0.4

    sec_t = torch.tensor(sec_indices, dtype=torch.int64, device="cuda")
    perm_t = torch.from_numpy(perm_inner.astype(np.int64)).cuda()
    fn = runners.train_fns[tier]
    params = dict(model.named_parameters())
    buffers = dict(model.named_buffers())
    gen = torch.Generator(device="cuda").manual_seed(seed + 1)

    ema = None
    for st in range(1, steps + 1):
        gstep = step_offset + st
        frac = min(1.0, (gstep - 1) / max(1, total_steps_est - 1))
        tau = 0.85 * ((0.14 / 0.85) ** frac)
        null_th = -1.5 + (null_final + 1.5) * min(1.0, frac / 0.25)
        runners.tau_buf.fill_(tau)
        runners.nth_buf.fill_(null_th)

        cs = sec_t[torch.randint(0, len(sec_t), (bs,), generator=gen, device="cuda")]
        cr = torch.randint(0, n_rows, (bs,), generator=gen, device="cuda")
        cc = torch.randint(0, n_chunks, (bs,), generator=gen, device="cuda")
        xt, yt = gather_windows_gpu(sections_gpu, cs, cr, cc, perm_t, arange_w, win_len)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits, bal, _, _ = fn(params, buffers, xt, runners.tau_buf, runners.nth_buf)
            ce_bpb = F.cross_entropy(logits.reshape(-1, 256), yt.reshape(-1)) / math.log(2.0)
            loss = ce_bpb + 0.04 * bal
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.7)
        opt.step()
        v = float(ce_bpb.item())
        ema = v if ema is None else 0.90 * ema + 0.10 * v
    return float(ema) if ema is not None else 8.0


def perm_adjacency_overlap(p: np.ndarray, q: np.ndarray) -> float:
    """Fast O(N) fraction of undirected adjacent pairs shared by two permutations p and q."""
    n = len(p)
    if n <= 2:
        return 1.0
    nxt_p = np.full(n, -1, dtype=np.int32)
    prv_p = np.full(n, -1, dtype=np.int32)
    nxt_p[p[:-1]] = p[1:]
    prv_p[p[1:]] = p[:-1]
    a, b = q[:-1], q[1:]
    shared = (nxt_p[a] == b) | (prv_p[a] == b)
    return float(shared.mean())


def select_diverse_elites(
    scored: list[tuple[float, np.ndarray]],
    elite_k: int,
    max_overlap: float = 0.85,
) -> list[tuple[float, np.ndarray]]:
    """
    Crowding-aware elite selection: keeps #1 best permutation, then skips near-duplicate
    permutations (>max_overlap shared edges with any chosen elite) so the GA maintains
    multiple distinct ordering basins.
    """
    scored_sorted = sorted(scored, key=lambda x: x[0])
    chosen: list[tuple[float, np.ndarray]] = []
    skipped: list[tuple[float, np.ndarray]] = []
    for item in scored_sorted:
        if len(chosen) >= elite_k:
            break
        _, p = item
        if all(perm_adjacency_overlap(p, cp) <= max_overlap for _, cp in chosen):
            chosen.append(item)
        else:
            skipped.append(item)
    # Top up if strict deduplication left fewer than elite_k
    for item in skipped:
        if len(chosen) >= elite_k:
            break
        chosen.append(item)
    return chosen


def deep_ga_sa_optimize_order_fast(
    runners: CompiledTierRunners,
    tier: str,
    model: HashFormerV2,
    sections_gpu: torch.Tensor,
    sec_indices: list[int],
    cur_perm: np.ndarray,
    sig_learned: np.ndarray,
    sig_raw: np.ndarray,
    arange_w: torch.Tensor,
    ga_pop: int = 24,
    ga_gens: int = 4,
    confirm_windows: int = 1024,
    seed: int | None = None,
) -> tuple[np.ndarray, float, float]:
    """
    Parallel 12-core C-SA + Batched GPU Scoring GA with:
      - Crowding-aware elite deduplication (max_overlap=0.85)
      - Fresh random window sampling EVERY generation (no fixed seed=777!)
      - Two-stage low-variance confirmation: evaluates [cur_perm] + top-4 finalists on a
        fresh large sample (`confirm_windows=1024` = 256 KB) before accepting!
    Returns (best_perm, best_confirm_bpb, cur_confirm_bpb).
    """
    rng = np.random.default_rng(seed)
    D_in = len(cur_perm)
    id_p = np.arange(D_in, dtype=np.uint16)

    sl = sig_learned / (np.linalg.norm(sig_learned, axis=1, keepdims=True) + 1e-6)
    sr = sig_raw / (np.linalg.norm(sig_raw, axis=1, keepdims=True) + 1e-6)
    blends = [
        sl,
        sr,
        np.concatenate([sl, 0.5 * sr], axis=1),
        np.concatenate([0.5 * sl, sr], axis=1),
        np.concatenate([sl, sr], axis=1),
    ]

    sa_jobs = []
    for idx in range(ga_pop - 2):
        feat = blends[idx % len(blends)]
        w_mix = rng.uniform(0.3, 1.8, size=(1, feat.shape[1])).astype(np.float32)
        if idx % 3 == 0:
            st = cur_perm
        elif idx % 3 == 1:
            st = np.argsort((feat * w_mix)[:, 0]).astype(np.uint16)
        else:
            st = rng.permutation(D_in).astype(np.uint16)
        tm = float(rng.uniform(0.2, 2.0))
        sa_jobs.append((feat * w_mix, st, 500_000, tm, int(rng.integers(1, 1 << 30))))

    with ThreadPoolExecutor(max_workers=12) as ex:
        sa_res = list(ex.map(lambda j: c_sim_anneal(*j)[0], sa_jobs))
    pop = [cur_perm.copy(), id_p.copy()] + sa_res

    # Stage 1: Fresh random sample per generation (paired across candidates within the same generation)
    bpbs = score_many_perms_bpb_gpu(runners, tier, model, sections_gpu, sec_indices, pop, arange_w, win_len=runners.win_len, n_windows=128, rng=rng)
    elite_k = max(8, ga_pop // 2)
    scored = select_diverse_elites([(float(bpbs[i]), pop[i]) for i in range(len(pop))], elite_k=elite_k, max_overlap=0.85)

    fused_main = np.concatenate([sl, 0.4 * sr], axis=1)
    for g in range(ga_gens):
        jobs = []
        for ci in range(elite_k):
            a1, a2 = rng.choice(len(scored), size=2, replace=False)
            p1 = scored[min(a1, a2)][1]
            b1, b2 = rng.choice(len(scored), size=2, replace=False)
            p2 = scored[min(b1, b2)][1]
            ch = ox1_crossover(p1, p2, rng) if rng.random() < 0.70 else p1.copy()
            ch = mutate_perm(ch, rng, scale=max(0.06, 0.35 - 0.07 * g))
            w_mix = rng.uniform(0.2, 1.8, size=(1, fused_main.shape[1])).astype(np.float32)
            jobs.append((fused_main * w_mix, ch, 300_000, 0.20, int(rng.integers(1, 1 << 30))))
        with ThreadPoolExecutor(max_workers=12) as ex:
            children = list(ex.map(lambda j: c_sim_anneal(*j)[0], jobs))
        # Re-evaluate BOTH elites and children together on a FRESH random batch so elites can't ride stale luck!
        combined_perms = [p for _, p in scored] + children
        comb_bpbs = score_many_perms_bpb_gpu(runners, tier, model, sections_gpu, sec_indices, combined_perms, arange_w, win_len=runners.win_len, n_windows=128, rng=rng)
        scored = select_diverse_elites([(float(comb_bpbs[i]), combined_perms[i]) for i in range(len(combined_perms))], elite_k=elite_k, max_overlap=0.85)

    # Stage 2: Low-variance confirmation on a fresh large batch (confirm_windows=1024 -> 256 KB!)
    finalists = [cur_perm.copy()] + [p.copy() for _, p in scored[:4]]
    conf_bpbs = score_many_perms_bpb_gpu(
        runners, tier, model, sections_gpu, sec_indices, finalists, arange_w,
        win_len=runners.win_len, n_windows=confirm_windows, rng=rng,
    )
    cur_conf = float(conf_bpbs[0])
    best_idx = int(np.argmin(conf_bpbs))
    return finalists[best_idx].copy(), float(conf_bpbs[best_idx]), cur_conf


@dataclass
class Specialist:
    spec_id: int
    tier: str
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
    outer_map_bytes: int,
):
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
    total_map_bytes = outer_map_bytes + perm_map_bytes + route_bytes
    total_bytes = stream_bytes + model_bytes + total_map_bytes
    return {
        "total_bytes": total_bytes,
        "total_bpb": 8.0 * total_bytes / total_raw_bytes,
        "stream_bpb": float(min_bpbs.mean()),
        "stream_bytes": stream_bytes,
        "model_bytes": model_bytes,
        "map_bytes": total_map_bytes,
        "active_k": len(active),
        "owners": owners,
        "min_bpbs": min_bpbs,
    }


def select_optimal_mdl_archive(
    bpb_mat: np.ndarray,
    pool: list[Specialist],
    bytes_per_section: int,
    total_raw_bytes: int,
    outer_map_bytes: int,
):
    raw_owners = np.argmin(bpb_mat, axis=0)
    keep = sorted(set(int(o) for o in raw_owners))
    cur_mdl = compute_portfolio_mdl(bpb_mat[keep], [pool[i] for i in keep], bytes_per_section, total_raw_bytes, outer_map_bytes)
    while len(keep) > 1:
        best_drop_pos = None
        best_sub_mdl = cur_mdl
        for pos in range(len(keep)):
            sub = keep[:pos] + keep[pos + 1 :]
            sub_mdl = compute_portfolio_mdl(bpb_mat[sub], [pool[i] for i in sub], bytes_per_section, total_raw_bytes, outer_map_bytes)
            if sub_mdl["total_bytes"] < best_sub_mdl["total_bytes"]:
                best_sub_mdl = sub_mdl
                best_drop_pos = pos
        if best_drop_pos is None:
            break
        keep = keep[:best_drop_pos] + keep[best_drop_pos + 1 :]
        cur_mdl = best_sub_mdl
    return keep, cur_mdl


@torch.inference_mode()
def exact_ac_verify_portfolio(
    specialists: list[Specialist],
    owners: np.ndarray,
    sections: np.ndarray,
    win_len: int = 256,
    blocks_per_sec: int = 2,
    ac_block_bytes: int = 4096,
) -> dict:
    N_sec, n_rows, D_in = sections.shape
    rng = np.random.default_rng(2026)
    for sp in specialists:
        sp.model.eval()

    tot_ac_bytes = 0
    tot_raw_bytes = 0
    ce_list = []
    hits = []
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for s in range(N_sec):
            sp = specialists[int(owners[s])]
            rows_needed = max(1, (ac_block_bytes + D_in - 1) // D_in + 1)
            for _ in range(blocks_per_sec):
                r0 = int(rng.integers(0, max(1, n_rows - rows_needed)))
                stream = np.ascontiguousarray(sections[s, r0 : r0 + rows_needed][:, sp.perm_inner]).ravel()[:ac_block_bytes]
                probs_all = np.empty((ac_block_bytes, 256), dtype=np.float32)
                for off in range(0, ac_block_bytes, win_len):
                    raw_w = stream[off : off + win_len]
                    x_in = np.empty((1, win_len), dtype=np.int64)
                    x_in[0, 0] = 256 if off == 0 else int(stream[off - 1])
                    x_in[0, 1:] = raw_w[:-1]
                    xt = torch.from_numpy(x_in).cuda()
                    logits, _, _, lstats = sp.model(xt, exact_sram=True)
                    for st in lstats:
                        hits.append(st["hit_pct"])
                    probs_all[off : off + win_len] = torch.softmax(logits[0].float(), dim=-1).cpu().numpy()
                    ce = float(F.cross_entropy(logits[0].float(), torch.from_numpy(raw_w.astype(np.int64)).cuda()).item() / math.log(2.0))
                    ce_list.append(ce)
                ac_b, _ = binary_ac_encode_block(stream, byte_probs_to_bit_probs(probs_all, stream))
                tot_ac_bytes += ac_b + 4
                tot_raw_bytes += ac_block_bytes
    return {
        "exact_ac_bpb": 8.0 * tot_ac_bytes / tot_raw_bytes,
        "exact_sram_ce_bpb": float(np.mean(ce_list)),
        "avg_hit_pct": float(np.mean(hits)) if hits else 0.0,
        "total_verified_bytes": tot_raw_bytes,
    }


def load_supertensor_homogeneous_sections(mode: str):
    if mode == "bf16":
        path = sorted(
            glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B-Base/snapshots/*/*.safetensors"))
        )[0]
        with safe_open(path, framework="pt") as f:
            keys = sorted([k for k in f.keys() if k.endswith("mlp.up_proj.weight")], key=lambda s: int(s.split(".")[2]))
            arr = np.stack([f.get_tensor(k).view(torch.uint8).numpy() for k in keys], axis=0).reshape(len(keys), 3072, 1024, 2)
        t_best = np.ascontiguousarray(arr.transpose(3, 2, 0, 1))
        e0, hp0 = gpu_hellinger_pca(t_best[0].reshape(1024, -1), k_pca=12)
        e1, hp1 = gpu_hellinger_pca(t_best[1].reshape(1024, -1), k_pca=12)
        feat_in = np.concatenate([hp0, hp1], axis=1)
        perm_in, _ = c_sim_anneal(feat_in, np.argsort(e0 + e1).astype(np.uint16), steps=800_000, temp_mult=0.5, seed=42)
        t_ordered = np.ascontiguousarray(t_best[:, perm_in, :, :])
        sec = t_ordered.reshape(64, 32 * len(keys), 3072)
        outer_map_bytes = 2 * 1024
        _, raw_sig_0 = gpu_hellinger_pca(np.ascontiguousarray(t_ordered[0].transpose(2, 0, 1).reshape(3072, -1))[:, :8192], k_pca=16)
        _, raw_sig_1 = gpu_hellinger_pca(np.ascontiguousarray(t_ordered[1].transpose(2, 0, 1).reshape(3072, -1))[:, :8192], k_pca=16)
        raw_sig_inner = np.concatenate([raw_sig_0, raw_sig_1], axis=1)
        return sec, outer_map_bytes, raw_sig_inner, "BF16 Qwen3-0.6B-Base mlp.up_proj [(B, SA-D_in, L, D_out), 176.16 MB]"

    elif mode == "fp8":
        base = sorted(glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--Qwen--Qwen3.8-27B-FP8/snapshots/*")))[0]
        wmap = json.load(open(os.path.join(base, "model.safetensors.index.json")))["weight_map"]
        mats = []
        for l in range(4):
            k = f"model.language_model.layers.{l}.mlp.up_proj.weight"
            with safe_open(os.path.join(base, wmap[k]), framework="pt") as f:
                mats.append(f.get_tensor(k).contiguous().view(torch.uint8).numpy())
        arr = np.stack(mats, axis=0)
        tiles = np.ascontiguousarray(arr.reshape(4, 136, 128, 40, 128).transpose(0, 1, 3, 2, 4)).reshape(21760, 16384)
        e_t, hp_t = gpu_hellinger_pca(tiles, k_pca=12)
        perm_t, _ = c_sim_anneal(hp_t, np.argsort(e_t).astype(np.uint16), steps=1_500_000, temp_mult=0.5, seed=42)
        tiles_ord = np.ascontiguousarray(tiles[perm_t])
        sec = tiles_ord.reshape(64, 340 * 16, 1024)
        outer_map_bytes = 2 * 21760
        sample_inner = np.ascontiguousarray(tiles_ord[:1024].reshape(-1, 1024).T)
        _, raw_sig_inner = gpu_hellinger_pca(sample_inner, k_pca=16)
        return sec, outer_map_bytes, raw_sig_inner, "FP8 Qwen3.8-27B-FP8 mlp.up_proj [SA-block128, 356.52 MB]"
    else:
        raise ValueError(mode)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="bf16", choices=["bf16", "fp8"])
    ap.add_argument("--max_rounds", type=int, default=0, help="0 = unbounded (run until improvement stops)")
    ap.add_argument("--patience", type=int, default=10, help="Stop after this many consecutive rounds without pool_stream improvement")
    ap.add_argument("--min_improve_bpb", type=float, default=0.0002)
    ap.add_argument("--n_init_spec", type=int, default=32)
    ap.add_argument("--max_spec", type=int, default=40)
    ap.add_argument("--ga_pop", type=int, default=24)
    ap.add_argument("--ga_gens", type=int, default=4)
    ap.add_argument("--steps_per_round", type=int, default=100, help="Steps/specialist/round at bs=128 (3.28 MB/spec/round!)")
    ap.add_argument("--win_len", type=int, default=256)
    ap.add_argument("--bs_train", type=int, default=128)
    ap.add_argument("--bs_infer", type=int, default=512)
    ap.add_argument("--warm_start", default="", help="Optional saved _best.pt archive to seed into the 32-model pool")
    args = ap.parse_args()

    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True

    t_global = time.perf_counter()
    sections, outer_map_bytes, raw_sig_inner, label = load_supertensor_homogeneous_sections(args.mode)
    sections_gpu = torch.from_numpy(sections).cuda()
    arange_w = torch.arange(args.win_len, dtype=torch.int64, device="cuda")

    N_sec, n_rows, D_in = sections.shape
    bytes_per_sec = n_rows * D_in
    total_raw_bytes = sections.nbytes

    print(f"\n{'='*94}", flush=True)
    print(f"FAST COMPILED MAP-ELITES PORTFOLIO REORDER-HASHFORMER V2: {label}", flush=True)
    mr_str = "UNBOUNDED" if args.max_rounds <= 0 else str(args.max_rounds)
    print(
        f"Sections: {N_sec} x ({n_rows}, {D_in}) = {total_raw_bytes/1e6:.2f} MB (GPU-resident!) | outer_map={outer_map_bytes:,}B\n"
        f"max_rounds={mr_str} patience={args.patience} | Pool={args.n_init_spec}->{args.max_spec} | GA={args.ga_pop}x{args.ga_gens} | bs_train={args.bs_train} bs_infer={args.bs_infer}",
        flush=True,
    )
    print(f"{'='*94}", flush=True)

    zstd1_bytes = compress_zstd_size(sections, 1) + outer_map_bytes
    zstd1_bpb = 8.0 * zstd1_bytes / total_raw_bytes
    print(f"Reference Zstd-1 (same layout + outer map): {zstd1_bytes:,} B ({100*zstd1_bytes/total_raw_bytes:.3f}%, {zstd1_bpb:.4f} bpb)", flush=True)
    for tname in ["tiny", "small", "medium"]:
        tm = make_specialist(tname, 0)
        pb = packed_model_bytes(tm)
        print(f"  Tier '{tname:6s}': {tm.hw_stats()} | exact packed = {pb:,} B ({pb/1024:.1f} KB)", flush=True)
        del tm

    runners = CompiledTierRunners(win_len=args.win_len, bs_train=args.bs_train, bs_infer=args.bs_infer)
    runners.warmup()

    id_perm = np.arange(D_in, dtype=np.uint16)

    # Sort sections by entropy so each of the 32 initial specialists owns a dedicated 2-section niche
    sec_ents = np.empty(N_sec, dtype=np.float64)
    for s in range(N_sec):
        e_s, _ = gpu_hellinger_pca(sections[s, :128].reshape(1, -1), k_pca=1)
        sec_ents[s] = e_s[0]
    sec_order = np.argsort(sec_ents)
    init_splits = [list(x) for x in np.array_split(sec_order, args.n_init_spec)]

    init_tiers = []
    for k in range(args.n_init_spec):
        frac = k / max(1, args.n_init_spec)
        if frac < 0.125:
            init_tiers.append("medium")
        elif frac < 0.50:
            init_tiers.append("small")
        else:
            init_tiers.append("tiny")

    pool: list[Specialist] = []
    for k, tier in enumerate(init_tiers):
        m = make_specialist(tier, seed=1000 + k)
        o = torch.optim.AdamW(m.parameters(), lr=3.0e-3, weight_decay=0.01, fused=True)
        pool.append(Specialist(k, tier, m, o, id_perm.copy(), 0, f"niche_{k:02d}"))
    next_spec_id = len(pool)

    # Optional warm-start: seed saved best archive specialists into the pool alongside fresh niches!
    if args.warm_start and os.path.exists(args.warm_start):
        ck = torch.load(args.warm_start, map_location="cuda", weights_only=False)
        for entry in ck["specialists"]:
            wm = make_specialist(entry["tier"], seed=next_spec_id)
            wm.load_state_dict(entry["state_dict"])
            wo = torch.optim.AdamW(wm.parameters(), lr=1.8e-3, weight_decay=0.01, fused=True)
            pool.append(Specialist(next_spec_id, entry["tier"], wm, wo, entry["perm_inner"].copy(), 400, f"warm_{entry['origin'][:8]}"))
            next_spec_id += 1
        print(f"Warm-started pool with {len(ck['specialists'])} archive specialists from {args.warm_start} (prev best={ck['best_mdl_bpb']:.4f} bpb)", flush=True)

    best_mdl_bpb = float("inf")
    best_pool_stream_bpb = float("inf")
    best_snapshot = None
    no_improve_rounds = 0
    history = []
    rng_main = np.random.default_rng(2026)

    rnd = 0
    while args.max_rounds <= 0 or rnd < args.max_rounds:
        rnd += 1
        t_r = time.perf_counter()
        print(f"\n{'='*94}", flush=True)
        print(
            f"ROUND {rnd}/{mr_str} | Pool={len(pool)} | best_pool_stream={best_pool_stream_bpb:.4f} | "
            f"best_Archive_MDL={best_mdl_bpb:.4f} bpb | stale(pool)={no_improve_rounds}/{args.patience}",
            flush=True,
        )
        print(f"{'='*94}", flush=True)

        # 1. Diversity-Protected Niche Assignment (fresh random paired rows per round!)
        if rnd == 1 and not args.warm_start:
            assignments = init_splits
        else:
            pre_seed = int(rng_main.integers(1, 1 << 30))
            bpb_mat_pre = np.stack([
                score_sections_bpb_gpu(runners, sp.tier, sp.model, sections_gpu, sp.perm_inner, arange_w, win_len=args.win_len, rows_per_sec=24, seed=pre_seed)
                for sp in pool
            ])
            raw_owners = np.argmin(bpb_mat_pre, axis=0)
            assignments = [[] for _ in range(len(pool))]
            for s, o in enumerate(raw_owners):
                assignments[int(o)].append(s)
            min_pre = bpb_mat_pre.min(axis=0)
            for k in range(len(pool)):
                if len(assignments[k]) == 0:
                    if rnd == 1 and k < len(init_splits):
                        assignments[k] = init_splits[k]
                    else:
                        regret = bpb_mat_pre[k] - min_pre
                        assignments[k] = [int(x) for x in np.argsort(regret)[:3]]

        # 2. Compiled bs=128 GPU training for ALL pool specialists
        total_est = max(400, rnd * args.steps_per_round + 150)
        t_tr = time.perf_counter()
        emas = []
        for k, sp in enumerate(pool):
            ema_k = train_specialist_compiled(
                runners, sp.tier, sp.model, sp.opt, sections_gpu, assignments[k], sp.perm_inner, arange_w,
                steps=args.steps_per_round, step_offset=sp.steps_trained, total_steps_est=total_est, seed=int(rng_main.integers(1, 1 << 30)),
            )
            sp.steps_trained += args.steps_per_round
            emas.append(ema_k)
        torch.cuda.synchronize()
        print(
            f"  Trained {len(pool)} specialists ({args.steps_per_round} steps @ bs={args.bs_train} each) in {time.perf_counter()-t_tr:.1f}s "
            f"| ema min={min(emas):.4f} med={np.median(emas):.4f} max={max(emas):.4f}",
            flush=True,
        )

        # 3. Fast batched scoring (fresh random paired rows!) -> Parallel C-SA + Two-Stage GA reordering
        t_sc = time.perf_counter()
        sc_seed = int(rng_main.integers(1, 1 << 30))
        bpb_mat = np.stack([
            score_sections_bpb_gpu(runners, sp.tier, sp.model, sections_gpu, sp.perm_inner, arange_w, win_len=args.win_len, rows_per_sec=24, seed=sc_seed)
            for sp in pool
        ])
        raw_owners = np.argmin(bpb_mat, axis=0)
        raw_winners = sorted(set(int(o) for o in raw_owners))
        min_b_all = bpb_mat.min(axis=0)
        best_regret = (bpb_mat - min_b_all[None, :]).min(axis=1)
        runners_up = [k for k in np.argsort(best_regret) if k not in raw_winners][:4]
        to_reorder = raw_winners + runners_up
        print(f"  Scored all {len(pool)}x{N_sec} sections in {time.perf_counter()-t_sc:.1f}s -> reordering {len(to_reorder)} active/top specialists (1024-win confirm)...", flush=True)

        t_ro = time.perf_counter()
        n_accepted = 0
        for k in to_reorder:
            sp = pool[k]
            secs_k = assignments[k] if len(assignments[k]) > 0 else [int(np.argmin(bpb_mat[k] - min_b_all))]
            sig_l = extract_learned_signatures_gpu(sp.model, sections_gpu, secs_k, sp.perm_inner, win_len=args.win_len, n_probes=24, rng_seed=int(rng_main.integers(1, 1 << 30)))
            new_perm, after_bpb, before_bpb = deep_ga_sa_optimize_order_fast(
                runners, sp.tier, sp.model, sections_gpu, secs_k, sp.perm_inner, sig_l, raw_sig_inner, arange_w,
                ga_pop=args.ga_pop, ga_gens=args.ga_gens, confirm_windows=1024, seed=None,
            )
            map_delta_bpb = (2 * D_in * 8.0) / (max(1, len(secs_k)) * bytes_per_sec) if np.array_equal(sp.perm_inner, id_perm) else 0.0
            if (not np.array_equal(new_perm, sp.perm_inner)) and (after_bpb + map_delta_bpb < before_bpb):
                sp.perm_inner = new_perm
                n_accepted += 1
                print(f"    spec#{sp.spec_id:2d} [{sp.tier:6s} {sp.origin:12s}] confirm(1024w): {before_bpb:.4f} -> {after_bpb:.4f} ({after_bpb-before_bpb:+.4f} bpb) ACCEPTED", flush=True)
        print(f"  Reordering done in {time.perf_counter()-t_ro:.1f}s ({n_accepted}/{len(to_reorder)} confirmed & accepted)", flush=True)

        # 4. Full-pool low-variance scoring (48 fresh random rows/sec = 768 KB/specialist!) + MDL Archive Selection
        eval_seed = int(rng_main.integers(1, 1 << 30))
        bpb_mat = np.stack([
            score_sections_bpb_gpu(runners, sp.tier, sp.model, sections_gpu, sp.perm_inner, arange_w, win_len=args.win_len, rows_per_sec=48, seed=eval_seed)
            for sp in pool
        ])
        arch_idx, arch_mdl = select_optimal_mdl_archive(bpb_mat, pool, bytes_per_sec, total_raw_bytes, outer_map_bytes)

        # 5. Evolutionary Diversity Spawning (4 diverse strategies: balanced tiny/small splits,
        #    Archive x Non-Archive pool crossover, AND fresh random-seed immigrant targeting Archive gap!)
        arch_bpb_mat = bpb_mat[arch_idx]
        arch_counts = np.bincount(arch_mdl["owners"], minlength=len(arch_idx))
        arch_set = set(arch_idx)
        challenger_specs = []

        # Strategy A & B: Balanced-tier niche splits (tiny ALSO gets to compete on the hard half!)
        big_arch = [pos for pos in range(len(arch_idx)) if arch_counts[pos] >= 6]
        if big_arch:
            ppos = min(big_arch, key=lambda pos: float(arch_bpb_mat[pos, arch_mdl["owners"] == pos].mean()))
            owned = np.where(arch_mdl["owners"] == ppos)[0]
            ob = arch_bpb_mat[ppos, owned]
            hard_half = [int(owned[i]) for i in np.argsort(-ob)[: max(3, len(owned) // 2)]]
            easy_half = [int(owned[i]) for i in np.argsort(ob)[: max(3, len(owned) // 2)]]
            hard_tier = "tiny" if (rnd % 2 == 0) else "small"
            challenger_specs.append((f"split_h_{hard_tier[0]}", hard_tier, arch_idx[ppos], hard_half))
            challenger_specs.append(("split_e_t", "tiny", arch_idx[ppos], easy_half))

        # Strategy C: Archive x Non-Archive Pool Crossover (injects genetic material from full 40-model pool!)
        non_arch_idx = [k for k in range(len(pool)) if k not in arch_set]
        cross_pairs = [
            (i, j) for i in arch_idx for j in non_arch_idx
            if pool[i].tier == pool[j].tier
        ]
        if not cross_pairs:
            cross_pairs = [(i, j) for i in arch_idx for j in arch_idx if i < j and pool[i].tier == pool[j].tier]
        if cross_pairs:
            # Prefer a non-archive partner with low minimum regret on some section!
            min_b_now = bpb_mat.min(axis=0)
            cross_pairs.sort(key=lambda pair: float((bpb_mat[pair[1]] - min_b_now).min()))
            i, j = cross_pairs[int(rng_main.integers(0, min(6, len(cross_pairs))))]
            # Train on sections where partner j is strongest (pulling j's niche into archive lineage!)
            j_best = [int(x) for x in np.argsort(bpb_mat[j] - min_b_now)[: max(4, N_sec // 8)]]
            challenger_specs.append(("pool_xover", pool[i].tier, (i, j), j_best))

        # Strategy D: Fresh Random-Seed Immigrant targeting the largest Archive-vs-Pool gap!
        pool_min_per_sec = bpb_mat.min(axis=0)
        arch_gap = arch_mdl["min_bpbs"] - pool_min_per_sec  # where the 40-pool beats the Archive most!
        gap_secs = [int(x) for x in np.argsort(-arch_gap)[: max(4, N_sec // 10)]]
        imm_tier = "tiny" if (rnd % 3 != 0) else "small"
        challenger_specs.append((f"imm_{imm_tier[0]}", imm_tier, "immigrant", gap_secs))

        for cname, ctier, parent_ref, niche_secs in challenger_specs:
            cm = make_specialist(ctier, seed=7000 + next_spec_id)
            init_steps = 0
            init_p = id_perm.copy()
            if parent_ref == "immigrant":
                # Fresh random seed + random-restart SA permutation on raw signatures!
                init_p, _ = c_sim_anneal(raw_sig_inner, rng_main.permutation(D_in).astype(np.uint16), steps=400_000, temp_mult=1.2, seed=7000 + next_spec_id)
            elif isinstance(parent_ref, int) and pool[parent_ref].tier == ctier:
                cm.load_state_dict(pool[parent_ref].model.state_dict())
                init_steps = pool[parent_ref].steps_trained
                init_p = pool[parent_ref].perm_inner.copy()
            elif isinstance(parent_ref, tuple):
                i, j = parent_ref
                sdi, sdj = pool[i].model.state_dict(), pool[j].model.state_dict()
                cm.load_state_dict({k: 0.5 * sdi[k] + 0.5 * sdj[k] for k in sdi})
                init_steps = (pool[i].steps_trained + pool[j].steps_trained) // 2
                init_p = ox1_crossover(pool[i].perm_inner, pool[j].perm_inner, rng_main)
            copt = torch.optim.AdamW(cm.parameters(), lr=2.5e-3, weight_decay=0.01, fused=True)
            chal = Specialist(next_spec_id, ctier, cm, copt, init_p, init_steps, f"{cname}_r{rnd}")
            next_spec_id += 1

            train_specialist_compiled(
                runners, chal.tier, chal.model, chal.opt, sections_gpu, niche_secs, chal.perm_inner, arange_w,
                steps=args.steps_per_round, step_offset=chal.steps_trained, total_steps_est=total_est + args.steps_per_round, seed=9000 + chal.spec_id,
            )
            chal.steps_trained += args.steps_per_round
            sig_c = extract_learned_signatures_gpu(chal.model, sections_gpu, niche_secs, chal.perm_inner, win_len=args.win_len, n_probes=20, rng_seed=int(rng_main.integers(1, 1 << 30)))
            chal.perm_inner, _, _ = deep_ga_sa_optimize_order_fast(
                runners, chal.tier, chal.model, sections_gpu, niche_secs, chal.perm_inner, sig_c, raw_sig_inner, arange_w,
                ga_pop=max(12, args.ga_pop // 2), ga_gens=2, confirm_windows=1024, seed=None,
            )
            chal_bpbs = score_sections_bpb_gpu(runners, chal.tier, chal.model, sections_gpu, chal.perm_inner, arange_w, win_len=args.win_len, rows_per_sec=48, seed=eval_seed)
            pool.append(chal)
            bpb_mat = np.vstack([bpb_mat, chal_bpbs[None, :]])

        pool_stream_bpb = float(bpb_mat.min(axis=0).mean())
        arch_idx, arch_mdl = select_optimal_mdl_archive(bpb_mat, pool, bytes_per_sec, total_raw_bytes, outer_map_bytes)

        # Gentle Pool Cap (only drop least-specialized non-archive members)
        if len(pool) > args.max_spec:
            arch_set = set(arch_idx)
            min_b = bpb_mat.min(axis=0)
            non_arch = [k for k in range(len(pool)) if k not in arch_set]
            non_arch.sort(key=lambda k: float((bpb_mat[k] - min_b).min()), reverse=True)
            n_drop = len(pool) - args.max_spec
            drop_set = set(non_arch[:n_drop])
            keep_pool = [k for k in range(len(pool)) if k not in drop_set]
            old_to_new = {old: new for new, old in enumerate(keep_pool)}
            pool = [pool[k] for k in keep_pool]
            bpb_mat = bpb_mat[keep_pool]
            arch_idx = [old_to_new[k] for k in arch_idx]

        # Diversity telemetry across the pool
        final_raw_winners = len(set(int(o) for o in np.argmin(bpb_mat, axis=0)))
        t_cnt = sum(1 for sp in pool if sp.tier == "tiny")
        s_cnt = sum(1 for sp in pool if sp.tier == "small")
        m_cnt = sum(1 for sp in pool if sp.tier == "medium")
        sample_pairs = [(i, j) for i in range(min(12, len(pool))) for j in range(i + 1, min(12, len(pool)))]
        mean_pdist = float(np.mean([1.0 - perm_adjacency_overlap(pool[i].perm_inner, pool[j].perm_inner) for i, j in sample_pairs])) if sample_pairs else 0.0

        arch_counts = np.bincount(arch_mdl["owners"], minlength=len(arch_idx))
        print(
            f"  [ROUND {rnd:2d} SUMMARY] Pool={len(pool)} (pool_stream={pool_stream_bpb:.4f}) | "
            f"ARCHIVE K={len(arch_idx)} stream={arch_mdl['stream_bpb']:.4f} | "
            f"TOTAL MDL={arch_mdl['total_bpb']:.4f} bpb ({100*arch_mdl['total_bytes']/total_raw_bytes:.3f}%, "
            f"model={arch_mdl['model_bytes']:,}B, map={arch_mdl['map_bytes']:,}B) | dt={time.perf_counter()-t_r:.1f}s",
            flush=True,
        )
        print(
            f"  [DIVERSITY] raw_winners={final_raw_winners}/{len(pool)} | tiers(T/S/M)={t_cnt}/{s_cnt}/{m_cnt} | mean_perm_dist={mean_pdist:.3f}",
            flush=True,
        )
        for pos, k in enumerate(arch_idx):
            sp = pool[k]
            own_b = float(bpb_mat[k, arch_mdl["owners"] == pos].mean())
            print(f"    ARCH spec#{sp.spec_id:2d} [{sp.tier:6s} {sp.origin:14s}]: owns {arch_counts[pos]:2d}/{N_sec} secs | avg_bpb={own_b:.4f} | steps={sp.steps_trained}", flush=True)

        history.append({
            "round": rnd,
            "pool_size": len(pool),
            "pool_stream_bpb": pool_stream_bpb,
            "archive_k": len(arch_idx),
            "archive_stream_bpb": arch_mdl["stream_bpb"],
            "archive_total_bpb": arch_mdl["total_bpb"],
            "archive_total_bytes": arch_mdl["total_bytes"],
            "model_bytes": arch_mdl["model_bytes"],
            "map_bytes": arch_mdl["map_bytes"],
            "elapsed_s": round(time.perf_counter() - t_global, 1),
        })

        if arch_mdl["total_bpb"] < best_mdl_bpb:
            best_mdl_bpb = arch_mdl["total_bpb"]
            arch_specs_cur = [pool[k] for k in arch_idx]
            best_snapshot = (
                [
                    Specialist(sp.spec_id, sp.tier, make_specialist(sp.tier, 0), None, sp.perm_inner.copy(), sp.steps_trained, sp.origin)
                    for sp in arch_specs_cur
                ],
                arch_mdl.copy(),
            )
            for dst_sp, src_sp in zip(best_snapshot[0], arch_specs_cur):
                dst_sp.model.load_state_dict({k: v.detach().clone() for k, v in src_sp.model.state_dict().items()})
            os.makedirs("results", exist_ok=True)
            torch.save(
                {
                    "mode": args.mode,
                    "round": rnd,
                    "best_mdl_bpb": best_mdl_bpb,
                    "best_pool_stream_bpb": min(best_pool_stream_bpb, pool_stream_bpb),
                    "owners": arch_mdl["owners"],
                    "specialists": [
                        {
                            "spec_id": sp.spec_id,
                            "tier": sp.tier,
                            "origin": sp.origin,
                            "perm_inner": sp.perm_inner,
                            "state_dict": {k: v.detach().cpu() for k, v in sp.model.state_dict().items()},
                        }
                        for sp in arch_specs_cur
                    ],
                },
                f"results/portfolio_v2_{args.mode}_best.pt",
            )
            print(f"  *** NEW BEST ARCHIVE TOTAL MDL: {best_mdl_bpb:.4f} bpb ({100*best_mdl_bpb/8:.3f}%) [saved checkpoint] ***", flush=True)

        # Convergence criterion strictly on `pool_stream_bpb` (so search keeps going as long as the full 40-model pool keeps finding lower bitstream entropy!)
        if pool_stream_bpb < best_pool_stream_bpb - args.min_improve_bpb:
            best_pool_stream_bpb = pool_stream_bpb
            no_improve_rounds = 0
            print(f"  *** NEW BEST POOL STREAM: {best_pool_stream_bpb:.4f} bpb ({100*best_pool_stream_bpb/8:.3f}%) [reset patience 0/{args.patience}] ***", flush=True)
        else:
            no_improve_rounds += 1
            for sp in pool:
                for pg in sp.opt.param_groups:
                    pg["lr"] = max(2e-4, pg["lr"] * 0.85)
            print(f"  No pool_stream improvement ({no_improve_rounds}/{args.patience}) — decayed pool LR x0.85", flush=True)

        os.makedirs("results", exist_ok=True)
        with open(f"results/portfolio_v2_{args.mode}.json", "w") as f:
            json.dump(
                {
                    "mode": args.mode,
                    "label": label,
                    "raw_bytes": total_raw_bytes,
                    "zstd1_bpb": zstd1_bpb,
                    "zstd1_bytes": zstd1_bytes,
                    "best_pool_stream_bpb": best_pool_stream_bpb,
                    "best_mdl_bpb": best_mdl_bpb,
                    "history": history,
                },
                f,
                indent=2,
            )

        if no_improve_rounds >= args.patience:
            print(f"\nCONVERGED: {args.patience} consecutive rounds without >{args.min_improve_bpb} bpb pool_stream improvement. Stopping search!", flush=True)
            break

    # Final Stratified Exact O(1) 1-Slot SRAM + 4 KB Binary Arithmetic Coding verification
    best_specs, best_mdl = best_snapshot
    print(f"\n{'='*94}", flush=True)
    print("FINAL STRATIFIED EXACT 1-SLOT SRAM + 4 KB BINARY ARITHMETIC CODING VERIFICATION", flush=True)
    print(f"{'='*94}", flush=True)
    ac_res = exact_ac_verify_portfolio(best_specs, best_mdl["owners"], sections, win_len=args.win_len, blocks_per_sec=2, ac_block_bytes=4096)
    ovh_bpb = 8.0 * (best_mdl["model_bytes"] + best_mdl["map_bytes"]) / total_raw_bytes
    final_ac_total = ac_res["exact_ac_bpb"] + ovh_bpb
    print(f"Zstd-1 (same layout + outer map): {zstd1_bpb:.4f} bpb ({100*zstd1_bpb/8:.3f}%)", flush=True)
    print(f"Portfolio V2 Neural Estimate    : stream={best_mdl['stream_bpb']:.4f} + ovh={ovh_bpb:.4f} = {best_mdl['total_bpb']:.4f} bpb ({100*best_mdl['total_bpb']/8:.3f}%)", flush=True)
    print(f"Portfolio V2 EXACT 1-SLOT AC    : stream_AC={ac_res['exact_ac_bpb']:.4f} + ovh={ovh_bpb:.4f} = {final_ac_total:.4f} bpb ({100*final_ac_total/8:.3f}%, hit={ac_res['avg_hit_pct']:.1f}%)", flush=True)
    print(f"Total improvement vs Zstd-1     : {final_ac_total - zstd1_bpb:+.4f} bpb ({100*(final_ac_total - zstd1_bpb)/8:+.3f} percentage points)", flush=True)

    with open(f"results/portfolio_v2_{args.mode}.json", "w") as f:
        json.dump(
            {
                "mode": args.mode,
                "label": label,
                "raw_bytes": total_raw_bytes,
                "zstd1_bpb": zstd1_bpb,
                "zstd1_bytes": zstd1_bytes,
                "best_mdl": {k: v for k, v in best_mdl.items() if k not in ("owners", "min_bpbs")},
                "exact_ac": ac_res,
                "overhead_bpb": ovh_bpb,
                "final_exact_ac_total_bpb": final_ac_total,
                "history": history,
            },
            f,
            indent=2,
        )
    print(f"Saved final results -> results/portfolio_v2_{args.mode}.json", flush=True)


if __name__ == "__main__":
    main()
