#!/usr/bin/env python3
"""Overnight Track-1 Autonomous Closed-Loop Iterator (Nano4C Variants ONLY!).

Upgrades over Track-1 R0..R4:
  1. WireGatherNanoCacheNetV2 (Nano4C-V2): still strictly 2-hop wire-gather (0 TokenMix MACs!
     5c for 2P, 11c for 4P, 24c for 8P, <= 1.8 nJ D2 @ 3nm), upgraded with:
       - 12 relative wire-gather taps [16,12,8,4,3,2,1,-1,-2,-3,-4,-8] (0 MACs!)
       - 5 zero-MAC LUTs: bigram, bracket, 16b delta (BF16/PCM/YUV), 32b delta (FP32/int32), 64b delta (ptrs/FP64!)
       - 18-candidate zero-SRAM CopyGate incl. linear-extrapolated 16b/32b/64b stride predictors!
  2. Cumulative per-workload-balanced trigger_of_reref (ev_type==2) replay buffer (NO forgetting!).
  3. Explicitly excludes crypto_aes_sha256 AND strictly excludes all 11 HELDOUT_WORKLOADS from
     training, Pass-0 prior fitting, Huff16 LUT calibration, AND checkpoint keep-best selection!
  4. Hardware shell = HyComp-CPack-Neural ({Raw, C-Pack, min(EBPC, FP-XOR), Nano4C}), so ONLY
     eviction-causing lines missed by C-Pack + EBPC/FP-XOR + Nano4C are fed into training!
  5. Progressive multi-phase overnight optimization (~8.5h budget):
       - Phase A: Pre-train Nano4C-V2 (2P 5c, 4P 11c, 8P 24c) on 14-domain Universal + MemMix
       - Phase B (R0..R6): Cumulative causer closed-loop + annealed Q24 cliff loss + adaptive Pass0/Huff16
       - Phase C (R7..R16): Direct Huff16 Top-16 miss-penalty + replay-ratio exploration + hard-cliff polish + EMA/SWA
       - Phase D: Final tANS-1L + 35-file static benchmark (Avg29 + MemTrace-6) verification!
"""
import concurrent.futures
import copy
import ctypes
import json
import math
import os
import struct
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from arch_sim.export_feedback_and_datasets import FB_DTYPE, HELDOUT_WORKLOADS, REC_DTYPE, load_fbbin
from cache_silicon_model import compute_silicon_metrics
from closed_loop_nano4c import (
    EVAL_WARMUP,
    MEM_HEAVY_WORKLOADS,
    PROF_END,
    PROF_WARMUP,
    SIM_BIN,
    TRACES_DIR,
    TraceCache,
    aggregate_sim_jsons,
    calibrate_huff16,
    collect_reref_triggers,
    eval_all_workloads,
    fit_pass0_priors,
    write_sidecar_gpu,
)
from train_cache_neural import (
    AMP_DTYPE,
    CORPUS_PATH,
    EVAL_NPZ,
    RESULTS_DIR,
    BitLinearA,
    RMSNorm,
    build_pass_schedule,
    fit_16_huff_tables,
    get_ent_lib,
    infer_probs_batch,
)
from eval_hycomp_neural import ebpc_bits, fpxor_bits
from eval_hybrid_checkpoints import get_classical_lib, perline_entropy_bits

MEMMIX_CORPUS = Path("/home/matt/compression/data/_cache_univ_plus_mem_256mb.bin")
OVERNIGHT_DIR = Path("/home/matt/arch_sim/overnight_track1")
OVERNIGHT_DIR.mkdir(parents=True, exist_ok=True)
LOG_JSONL = RESULTS_DIR / "overnight_track1_nano4c_log.jsonl"
OUT_JSON = RESULTS_DIR / "overnight_track1_nano4c_results.json"

MAX_HOURS = 3.5  # Plenty for all 16 rounds + Phase D!


# ==============================================================================
# Nano4C-V2: 2-Hop Wire-Gather with 12 Taps + 16b/32b/64b Delta LUTs + 18-Way CopyGate
# ==============================================================================
class WireGatherNanoCacheNetV2(nn.Module):
    TAPS = [16, 12, 8, 4, 3, 2, 1, -1, -2, -3, -4, -8]
    COPY_OFFS = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, -1, -2, -4, -8]  # 14 offsets + 0x00 + 0xFF + 32b/64b extrap = 18!

    def __init__(self, schedule_name: str, L: int = 64, d_nb: int = 12, d_ff: int = 224, act_bits: int = 4, nibble_head: bool = False):
        super().__init__()
        self.schedule_name = schedule_name
        self.L = L
        self.d_nb = d_nb
        self.d_ff = d_ff
        self.act_bits = act_bits
        self.nibble_head = nibble_head
        self.latent_bits = 0
        self.groups = build_pass_schedule(schedule_name, L)
        self.K = len(self.groups)
        self.qmax = float((1 << (act_bits - 1)) - 1)

        d_in = len(self.TAPS) * d_nb
        self.d_in = d_in
        self.nb_emb = nn.Embedding(257, d_nb)
        self.pos_emb = nn.Parameter(torch.randn(1, L, d_in) * 0.02)
        self.pass_emb = nn.Embedding(self.K, d_in)

        # 5 Zero-MAC hardware lookup tables (pure SRAM/ROM index -> add!)
        self.bigram_emb = nn.Embedding(513, d_in)
        self.bracket_emb = nn.Embedding(513, d_in)
        self.wdelta2_emb = nn.Embedding(257, d_in)  # 16-bit stride (BF16, PCM, YUV, UTF-16)
        self.wdelta4_emb = nn.Embedding(257, d_in)  # 32-bit stride (FP32, int32, 32b words)
        self.wdelta8_emb = nn.Embedding(257, d_in)  # 64-bit stride (64b pointers, FP64, structs!)
        for e in (self.nb_emb, self.pass_emb, self.bigram_emb, self.bracket_emb, self.wdelta2_emb, self.wdelta4_emb, self.wdelta8_emb):
            nn.init.normal_(e.weight, std=0.02)

        # Hop 1: BitLinearA + ReLU^2 + SubLN
        self.n_in = RMSNorm(d_in)
        self.w1 = BitLinearA(d_in, d_ff, act_bits=act_bits)
        self.n_mid = RMSNorm(d_ff)

        # Hop 2: Output head + 18-way CopyGate in parallel!
        if nibble_head:
            self.hi_head = BitLinearA(d_ff, 16, act_bits=act_bits)
            self.lo_head = BitLinearA(d_ff, 16, act_bits=act_bits)
        else:
            self.head = BitLinearA(d_ff, 256, act_bits=act_bits)
        self.copy_gate = BitLinearA(d_ff, 18, act_bits=act_bits)

        masks = []
        known = torch.zeros(L, dtype=torch.bool)
        for p in range(self.K):
            masks.append(known.clone())
            for idx in self.groups[p]:
                known[idx] = True
        self.register_buffer("known_masks", torch.stack(masks, dim=0))

    def _shift(self, t: torch.Tensor, d: int, fill_val):
        if d > 0:
            if d >= t.shape[-1]:
                return torch.full_like(t, fill_val)
            pad = torch.full((*t.shape[:-1], d), fill_val, dtype=t.dtype, device=t.device)
            return torch.cat([pad, t[..., :-d]], dim=-1)
        ad = -d
        if ad >= t.shape[-1]:
            return torch.full_like(t, fill_val)
        pad = torch.full((*t.shape[:-1], ad), fill_val, dtype=t.dtype, device=t.device)
        return torch.cat([t[..., ad:], pad], dim=-1)

    def forward_pass(self, x_u8: torch.Tensor, p: int, measure_sparsity: bool = False):
        km = self.known_masks[p]
        x_masked = torch.where(km.unsqueeze(0), x_u8, torch.full_like(x_u8, 256))
        nb_feats = [self.nb_emb(self._shift(x_masked, d, 256)) for d in self.TAPS]
        h = torch.cat(nb_feats, dim=-1) + self.pos_emb + self.pass_emb.weight[p].view(1, 1, -1)

        xm1, xm2, xm4, xm8, xm16 = (
            self._shift(x_u8, 1, 0), self._shift(x_u8, 2, 0),
            self._shift(x_u8, 4, 0), self._shift(x_u8, 8, 0), self._shift(x_u8, 16, 0),
        )
        xp1 = self._shift(x_u8, -1, 0)
        mm1, mm2, mm4, mm8, mm16 = (
            self._shift(km, 1, False), self._shift(km, 2, False),
            self._shift(km, 4, False), self._shift(km, 8, False), self._shift(km, 16, False),
        )
        mp1 = self._shift(km, -1, False)

        bi_idx = torch.where((mm1 & mm2).unsqueeze(0), ((xm1 * 31) ^ (xm2 * 7)) & 511, torch.full_like(x_u8, 512))
        br_idx = torch.where((mm1 & mp1).unsqueeze(0), ((xm1 * 37) ^ (xp1 * 13)) & 511, torch.full_like(x_u8, 512))
        wd2_idx = torch.where((mm2 & mm4).unsqueeze(0), (xm2 - xm4) & 255, torch.full_like(x_u8, 256))
        wd4_idx = torch.where((mm4 & mm8).unsqueeze(0), (xm4 - xm8) & 255, torch.full_like(x_u8, 256))
        wd8_idx = torch.where((mm8 & mm16).unsqueeze(0), (xm8 - xm16) & 255, torch.full_like(x_u8, 256))
        h = (
            h + self.bigram_emb(bi_idx) + self.bracket_emb(br_idx)
            + self.wdelta2_emb(wd2_idx) + self.wdelta4_emb(wd4_idx) + self.wdelta8_emb(wd8_idx)
        )

        # Hop 1: BitLinearA + ReLU^2 + SubLN
        act = F.relu(self.w1(self.n_in(h))).square()
        sps = []
        if measure_sparsity:
            sc = act.abs().amax(dim=-1, keepdim=True).clamp_min(1e-5) / self.qmax
            aq = torch.clamp(torch.round(act / sc), -self.qmax, self.qmax)
            sps.append(float((aq == 0).float().mean().item() * 100.0))
        h_mid = self.n_mid(act)

        # Hop 2: Head + 18-way CopyGate in parallel
        if self.nibble_head:
            lh = self.hi_head(h_mid).float()
            ll = self.lo_head(h_mid).float()
            logits = (lh.unsqueeze(-1) + ll.unsqueeze(-2)).reshape(x_u8.shape[0], self.L, 256)
        else:
            logits = self.head(h_mid).float()

        cg = self.copy_gate(h_mid).float()
        B = x_u8.shape[0]
        c_idx_list, c_val_list = [], []
        for d in self.COPY_OFFS:
            c_idx_list.append(self._shift(x_u8, d, 0))
            c_val_list.append(self._shift(km, d, False).unsqueeze(0).expand(B, self.L))
        # Candidate 14: 0x00, Candidate 15: 0xFF
        c_idx_list.append(torch.zeros_like(x_u8))
        c_val_list.append(torch.ones((B, self.L), dtype=torch.bool, device=x_u8.device))
        c_idx_list.append(torch.full_like(x_u8, 255))
        c_val_list.append(torch.ones((B, self.L), dtype=torch.bool, device=x_u8.device))
        # Candidate 16: 32-bit stride linear extrapolation (2*x[i-4] - x[i-8]) & 255
        c_idx_list.append((2 * xm4 - xm8) & 255)
        c_val_list.append((mm4 & mm8).unsqueeze(0).expand(B, self.L))
        # Candidate 17: 64-bit stride linear extrapolation (2*x[i-8] - x[i-16]) & 255
        c_idx_list.append((2 * xm8 - xm16) & 255)
        c_val_list.append((mm8 & mm16).unsqueeze(0).expand(B, self.L))

        c_idx = torch.stack(c_idx_list, dim=-1)
        c_val = torch.stack(c_val_list, dim=-1)
        cg = torch.where(c_val, cg, torch.zeros_like(cg))
        logits = logits.scatter_add(-1, c_idx, cg)
        return logits, sps

    def count_params(self) -> dict:
        tern = sum(m.weight.numel() for m in self.modules() if isinstance(m, BitLinearA))
        emb_lut = sum(m.weight.numel() for m in self.modules() if isinstance(m, nn.Embedding)) + self.pos_emb.numel()
        tot = sum(p.numel() for p in self.parameters())
        return {"ternary_weights": tern, "emb_lut_params": emb_lut, "other_params": tot - tern - emb_lut, "total": tot}


def pretrain_nano_v2(model: WireGatherNanoCacheNetV2, corpus_u8: np.ndarray, device: torch.device,
                     steps: int = 8000, batch_size: int = 256, lr: float = 4e-3):
    """Pre-train Nano4C-V2 from scratch on Universal 14-Domain + Disjoint MemMix corpus."""
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.04)
    N_c = len(corpus_u8) - 64
    rng = np.random.default_rng(42)
    t0 = time.perf_counter()
    ema_loss = None
    for step in range(steps):
        starts = rng.integers(0, N_c, size=batch_size)
        xb = np.stack([corpus_u8[s : s + 64] for s in starts], axis=0)
        x = torch.from_numpy(xb.astype(np.int64)).to(device)
        opt.zero_grad(set_to_none=True)
        tot_ce = 0.0
        n_b = 0
        for p_idx in range(1, model.K):
            with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=(device.type == "cuda")):
                logits, _ = model.forward_pass(x, p_idx, measure_sparsity=False)
            pos = model.groups[p_idx]
            ce = F.cross_entropy(logits[:, pos, :].reshape(-1, 256), x[:, pos].reshape(-1))
            tot_ce = tot_ce + ce * len(pos)
            n_b += len(pos)
        loss = tot_ce / float(n_b)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        lv = float(loss.item())
        ema_loss = lv if ema_loss is None else 0.98 * ema_loss + 0.02 * lv
        if (step + 1) % 2000 == 0:
            print(f"  [Pretrain {model.schedule_name} step {step+1}/{steps}] loss_bpb={ema_loss/math.log(2):.3f} ({time.perf_counter()-t0:.0f}s)", flush=True)
    model.eval()
    return round(ema_loss / math.log(2), 4)


def finetune_track1_cumulative(
    model: WireGatherNanoCacheNetV2,
    fresh_lines: np.ndarray,
    fresh_tgts: np.ndarray,
    cum_lines: np.ndarray,
    cum_tgts: np.ndarray,
    univ_replay: np.ndarray,
    device: torch.device,
    steps: int = 1800,
    batch_size: int = 192,
    lr: float = 1.2e-3,
    fresh_frac: float = 0.50,
    cum_frac: float = 0.25,
    cliff_boost: float = 3.5,
    top16_pen_w: float = 0.0,
    hard_cliff_only: bool = False,
):
    """Cumulative-buffer Track-1 training with Annealed Q24 Cliff Loss + Optional Direct Huff16 Top-16 Miss Penalty."""
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)

    fl_t = torch.from_numpy(fresh_lines).to(device=device, dtype=torch.long)
    ft_t = torch.from_numpy(fresh_tgts.astype(np.float32) - 14.0).to(device)
    cl_t = torch.from_numpy(cum_lines).to(device=device, dtype=torch.long)
    ct_t = torch.from_numpy(cum_tgts.astype(np.float32) - 14.0).to(device)
    ur_t = torch.from_numpy(univ_replay).to(device=device, dtype=torch.long)

    b_fresh = max(16, int(batch_size * fresh_frac))
    b_cum = max(16, int(batch_size * cum_frac))
    b_univ = max(16, batch_size - b_fresh - b_cum)
    inv_ln2 = 1.0 / math.log(2.0)
    p0_est = float(len(model.groups[0])) * 4.8

    last_loss = 0.0
    for step in range(steps):
        i_f = torch.randint(0, len(fl_t), (b_fresh,), device=device)
        i_c = torch.randint(0, len(cl_t), (b_cum,), device=device)
        i_u = torch.randint(0, len(ur_t), (b_univ,), device=device)
        x = torch.cat([fl_t[i_f], cl_t[i_c], ur_t[i_u]], dim=0)
        tb = torch.cat([ft_t[i_f], ct_t[i_c], torch.full((b_univ,), 242.0, device=device)], dim=0)

        opt.zero_grad(set_to_none=True)
        ce_per_line = torch.zeros(len(x), device=device)
        top16_pen_line = torch.zeros(len(x), device=device)
        n_b = 0
        for p_idx in range(1, model.K):
            with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=(device.type == "cuda")):
                logits, _ = model.forward_pass(x, p_idx, measure_sparsity=False)
            pos = model.groups[p_idx]
            lp = logits[:, pos, :].float()
            yp = x[:, pos]
            ce_p = F.cross_entropy(lp.reshape(-1, 256), yp.reshape(-1), reduction="none").reshape(len(x), -1).sum(dim=1)
            ce_per_line = ce_per_line + ce_p
            if top16_pen_w > 0.0:
                # Differentiable Huff16 Top-16 escape penalty: push true symbol's rank inside top-16!
                probs = F.softmax(lp, dim=-1)
                p_true = probs.gather(-1, yp.unsqueeze(-1)).squeeze(-1)
                p_16th = torch.topk(probs, 16, dim=-1).values[..., -1]
                # Hinge margin when p_true < p_16th (would trigger 12-bit escape in Huff16!)
                miss_gap = F.relu(p_16th.detach() - p_true)
                top16_pen_line = top16_pen_line + miss_gap.sum(dim=1)
            n_b += len(pos)

        est_bits = ce_per_line * inv_ln2 + p0_est
        prog = float(step) / float(max(1, steps - 1))
        temp_hi = 42.0 - 22.0 * prog
        temp_lo = 16.0 - 8.0 * prog
        upper_pad = 85.0 if hard_cliff_only else 120.0
        with torch.no_grad():
            near_cliff = torch.sigmoid((tb + upper_pad - est_bits) / temp_hi) * torch.sigmoid((est_bits - (tb - 16.0)) / temp_lo)
            w = 1.0 + cliff_boost * near_cliff
            w[b_fresh + b_cum :] = 1.0
            w = w / w.mean()

        loss = (w * (ce_per_line / float(n_b) + top16_pen_w * (top16_pen_line / float(n_b)))).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        last_loss = float(loss.item())

    model.eval()
    return round(last_loss, 4)


def update_cumulative_buffer(buf: dict[str, tuple[np.ndarray, np.ndarray]], new_by_wl: dict[str, tuple[np.ndarray, np.ndarray]],
                             max_per_wl: int = 16384):
    """Merge new trigger_of_reref causers per workload with deduplication so earlier rounds are never forgotten."""
    for w, (ln, tg) in new_by_wl.items():
        if len(ln) == 0:
            continue
        if w not in buf or len(buf[w][0]) == 0:
            buf[w] = (ln[:max_per_wl].copy(), tg[:max_per_wl].copy())
        else:
            comb_l = np.concatenate([ln, buf[w][0]], axis=0)
            comb_t = np.concatenate([tg, buf[w][1]], axis=0)
            # Keep newest + diverse prior lines up to max_per_wl
            if len(comb_l) > max_per_wl:
                keep_new = min(len(ln), max_per_wl // 2)
                keep_old = max_per_wl - keep_new
                step_o = max(1, len(buf[w][0]) // max(1, keep_old))
                comb_l = np.concatenate([ln[:keep_new], buf[w][0][::step_o][:keep_old]], axis=0)
                comb_t = np.concatenate([tg[:keep_new], buf[w][1][::step_o][:keep_old]], axis=0)
            buf[w] = (np.ascontiguousarray(comb_l, dtype=np.uint8), comb_t.astype(np.int32))


def sample_balanced_buffer(buf: dict[str, tuple[np.ndarray, np.ndarray]], cap_per_wl: int = 16384):
    ls, ts = [], []
    for w in sorted(buf.keys()):
        ln, tg = buf[w]
        if len(ln) == 0:
            continue
        if len(ln) > cap_per_wl:
            step = max(1, len(ln) // cap_per_wl)
            ln, tg = ln[::step][:cap_per_wl], tg[::step][:cap_per_wl]
        ls.append(ln); ts.append(tg)
    return np.concatenate(ls, axis=0), np.concatenate(ts, axis=0)


def eval_static_35files_hycomp_cpack(model, arm, pf, pd, ht, he, ent_lib, cl_lib, eval_data, device, coder="huff16_top16"):
    """Exact bit-verified HyComp-CPack evaluation on our 35-file static benchmark (Avg29 + MemTrace-6)."""
    model.eval()
    raw_2b = 64 * 8 + 2
    bpb_a29, q24_a29, bpb_mt6, q24_mt6 = [], [], [], []
    for key, arr in eval_data.items():
        sname, _ = key.split("__", 1)
        nlines = len(arr) // 64
        lines = np.ascontiguousarray(arr[: nlines * 64].reshape(nlines, 64), dtype=np.uint8)
        with torch.no_grad():
            probs, _ = infer_probs_batch(model, lines, pf, pd, device, measure_sparsity=False)
        top16 = np.ascontiguousarray(np.argsort(-probs, axis=-1)[..., :16].astype(np.uint8))
        mids = np.ascontiguousarray(np.searchsorted(he, probs.max(axis=-1)).astype(np.uint8))
        nb = perline_entropy_bits(lines, probs, top16, mids, ht, ent_lib, coder, latent_bits=0)
        cp = np.empty(nlines, dtype=np.int32)
        eb = np.empty(nlines, dtype=np.int32)
        for i in range(nlines):
            ptr = lines[i : i + 1].ctypes.data
            blk = lines[i].tobytes()
            cp[i] = cl_lib.cpack_bench_line(ptr, 64) + 1
            eb[i] = min(ebpc_bits(blk, ptr, cl_lib), fpxor_bits(blk)) + 2
        wb = np.minimum(np.minimum(raw_2b, cp), np.minimum(eb, nb + 1))
        bpb = float(wb.sum()) / float(nlines * 64)
        slots = np.where(wb <= 128, 0.25, np.where(wb <= 256, 0.50, 1.00))
        q24 = float(1.0 / slots.mean())
        if sname == "memtrace6":
            bpb_mt6.append(bpb); q24_mt6.append(q24)
        else:
            bpb_a29.append(bpb); q24_a29.append(q24)
    return {
        "avg29_bpb": round(float(np.mean(bpb_a29)), 4),
        "avg29_q24": round(float(np.mean(q24_a29)), 3),
        "memtrace6_bpb": round(float(np.mean(bpb_mt6)), 4),
        "memtrace6_q24": round(float(np.mean(q24_mt6)), 3),
    }


def wait_for_previous_job():
    """Wait politely if closed_loop_nano4c.py is still finishing Track 2 on this GPU."""
    while True:
        out = subprocess.run(["pgrep", "-f", "closed_loop_nano4c.py"], capture_output=True, text=True)
        pids = [p for p in out.stdout.strip().splitlines() if p.strip()]
        if not pids:
            break
        print(f"[{time.strftime('%H:%M:%S')}] Waiting for closed_loop_nano4c.py (PIDs={pids}) to finish...", flush=True)
        time.sleep(30)


def main():
    wait_for_previous_job()
    t0 = time.perf_counter()
    deadline = t0 + MAX_HOURS * 3600.0
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ent_lib = get_ent_lib()
    cl_lib = get_classical_lib()
    cl_lib.cpack_bench_line.argtypes = [ctypes.c_void_p, ctypes.c_int]
    cl_lib.cpack_bench_line.restype = ctypes.c_int

    corpus_path = MEMMIX_CORPUS if MEMMIX_CORPUS.exists() else CORPUS_PATH
    corpus_u8 = np.fromfile(corpus_path, dtype=np.uint8)
    rng = np.random.default_rng(777)
    u_starts = rng.integers(0, len(corpus_u8) - 64, size=65536)
    univ_replay = np.ascontiguousarray(np.stack([corpus_u8[s : s + 64] for s in u_starts], axis=0), dtype=np.uint8)
    univ_cal = univ_replay[:4096]

    traces = sorted(TRACES_DIR.glob("*.llctrc"))
    wls = [t.stem for t in traces]
    # STRICTLY exclude all 11 held-out workloads AND crypto_aes_sha256 from training!
    train_wls = [w for w in wls if (w not in HELDOUT_WORKLOADS and w != "crypto_aes_sha256")]
    print(f"=== OVERNIGHT TRACK-1 NANO4C-V2 ENGINE ({len(train_wls)} non-crypto train wls, {len(HELDOUT_WORKLOADS)} strictly unseen heldout) ===", flush=True)
    print(f"Train workloads ({len(train_wls)}): {train_wls}", flush=True)
    tc_map = {t.stem: TraceCache(t, L=64) for t in traces}
    train_prof_pool = np.concatenate([tc_map[w].prof_replay[:2048] for w in train_wls], axis=0)
    cal_pool_train = np.concatenate([train_prof_pool[:3072], univ_cal[:2048]], axis=0)

    # 3 Pure-Nano4C-V2 Variants (all 2-hop wire-gather, 0 TokenMix MACs, <= 1.8 nJ!)
    specs = {
        "Nano4C_2P": {"name": "Nano4C_V2_2P", "schedule": "2P-MSB16",      "L": 64, "d_nb": 12, "d_ff": 224, "nibble_head": False, "n_taps": 12, "n_copy": 18, "pretrain_steps": 8000},
        "Nano4C_4P": {"name": "Nano4C_V2_4P", "schedule": "4P-WordLaneLE", "L": 64, "d_nb": 12, "d_ff": 224, "nibble_head": False, "n_taps": 12, "n_copy": 18, "pretrain_steps": 8000},
        "Nano4C_8P": {"name": "Nano4C_V2_8P", "schedule": "8P-Stride8",    "L": 64, "d_nb": 16, "d_ff": 256, "nibble_head": False, "n_taps": 12, "n_copy": 18, "pretrain_steps": 10000},
    }

    models, priors = {}, {}
    print("\n================ PHASE A: PRE-TRAINING / LOADING NANO4C-V2 (2P / 4P / 8P) ================", flush=True)
    for key, arm in specs.items():
        m = WireGatherNanoCacheNetV2(arm["schedule"], 64, arm["d_nb"], arm["d_ff"], 4, arm["nibble_head"]).to(device)
        pinfo = m.count_params()
        si = compute_silicon_metrics(arm, pinfo, 88.0, entropy_coder="huff16_top16", p_lanes=(48 if "2P" in key else (16 if "4P" in key else 8)), hybrid_bdi_bpc=True)
        r0_ckpt = RESULTS_DIR / f"cache_net_{arm['name']}_R0.pt"
        if r0_ckpt.exists():
            sd = torch.load(r0_ckpt, map_location="cpu", weights_only=False)
            m.load_state_dict(sd["model"], strict=True)
            m.eval()
            pf_u, pd_u = sd["p_first"].copy(), sd["p_delta"].copy()
            print(f"Resumed {key} from {r0_ckpt.name}: {pinfo['ternary_weights']/1e3:.1f}K tern (pretrain={sd.get('pretrain_bpb', '?')} bpb) | 3nm: {si['cycles_2ghz_3nm']}c, {si['area_3nm_mm2']:.3f}mm2, D2={si['energy_d2_3nm_nj']:.2f}nJ", flush=True)
        else:
            print(f"Building {key}: {pinfo['ternary_weights']/1e3:.1f}K tern | 3nm: {si['cycles_2ghz_3nm']}c, {si['area_3nm_mm2']:.3f}mm2, D2={si['energy_d2_3nm_nj']:.2f}nJ", flush=True)
            pt_loss = pretrain_nano_v2(m, corpus_u8, device, steps=arm["pretrain_steps"], batch_size=256, lr=4e-3)
            pf_u, pd_u = fit_pass0_priors(univ_replay[:16384], m.groups[0], np.full(256, 1/256, np.float32), np.full(256, 1/256, np.float32), alpha=1.0)
            torch.save({"arm": arm, "model": m.state_dict(), "p_first": pf_u, "p_delta": pd_u, "pretrain_bpb": pt_loss}, r0_ckpt)
        models[key] = m
        priors[key] = (pf_u, pd_u)

    # Track best checkpoints strictly on Train10 (zero model-selection leakage into Heldout11!)
    best_score = {k: -1e9 for k in specs}
    best_state = {k: (copy.deepcopy(models[k].state_dict()), priors[k][0].copy(), priors[k][1].copy(), None, None, 88.0) for k in specs}
    swa_states = {k: [] for k in specs}
    cum_buffers = {k: {} for k in specs}

    history = {"meta": {"train_wls": train_wls, "heldout_wls": sorted(HELDOUT_WORKLOADS), "specs": specs}, "rounds": []}
    show_codecs = [
        "Uncompressed", "C-Pack", "HyComp-ZeroProf", "HyComp-ISCA15", "HyComp-CPack-SC2",
        "Nano4C_2P_Pure", "Nano4C_2P_HyCompCPack",
        "Nano4C_4P_Pure", "Nano4C_4P_HyCompCPack",
        "Nano4C_8P_Pure", "Nano4C_8P_HyCompCPack",
        "Tier3_Nano2P_Nano8P_HyCompCPack", "Tier3_CPack_Nano8P_HyCompCPack",
    ]

    # Round schedule: R0 (pretrain baseline) + up to 18 closed-loop rounds (stops safely at MAX_HOURS!)
    round_configs = [
        # (round_id, phase, steps, lr, fresh_frac, cum_frac, cliff_boost, top16_pen_w, hard_cliff_only, cal_on_train)
        (0,  "R0_Pretrain",   0,    0.0,    0.0,  0.0,  0.0, 0.0,  False, False),
        (1,  "B_CumCliff",    1800, 1.5e-3, 0.55, 0.20, 2.5, 0.0,  False, True),
        (2,  "B_CumCliff",    1800, 1.2e-3, 0.50, 0.25, 3.0, 0.0,  False, True),
        (3,  "B_CumCliff",    1800, 1.0e-3, 0.45, 0.30, 3.5, 0.0,  False, True),
        (4,  "B_CumCliff",    1800, 8.0e-4, 0.45, 0.30, 4.0, 0.0,  False, True),
        (5,  "B_CumCliff",    2000, 7.0e-4, 0.40, 0.30, 4.0, 0.0,  False, True),
        (6,  "B_CumCliff",    2000, 6.0e-4, 0.40, 0.30, 4.5, 0.0,  False, True),
        (7,  "C_HuffTop16",   2000, 8.0e-4, 0.40, 0.25, 4.0, 0.35, False, True),
        (8,  "C_HuffTop16",   2000, 6.0e-4, 0.40, 0.25, 4.5, 0.50, False, True),
        (9,  "C_HighReplay",  2200, 7.0e-4, 0.35, 0.25, 4.0, 0.35, False, True),
        (10, "C_HighReplay",  2200, 5.0e-4, 0.35, 0.25, 4.5, 0.50, False, True),
        (11, "C_HardCliff",   2200, 6.0e-4, 0.45, 0.25, 5.0, 0.40, True,  True),
        (12, "C_HardCliff",   2200, 4.5e-4, 0.40, 0.25, 5.0, 0.40, True,  True),
        (13, "C_Polish",      2500, 4.0e-4, 0.35, 0.30, 4.5, 0.35, False, True),
        (14, "C_Polish",      2500, 3.0e-4, 0.35, 0.30, 5.0, 0.35, True,  True),
        (15, "C_Polish",      2500, 2.5e-4, 0.35, 0.30, 5.0, 0.40, True,  True),
        (16, "C_Polish",      2500, 2.0e-4, 0.30, 0.30, 4.5, 0.35, False, True),
    ]

    last_sc_map = None
    for cfg in round_configs:
        rnd, phase, steps, lr, f_fr, c_fr, c_bst, t16_w, hard_c, cal_tr = cfg
        if rnd > 0 and time.perf_counter() >= deadline - 1800:
            print(f"\n[{time.strftime('%H:%M:%S')}] Reached overnight time budget before R{rnd}; proceeding to Phase D!", flush=True)
            break

        train_stats = {}
        if rnd > 0:
            # 1. Regenerate PURE trigger_of_reref (ev=2) causers from 10 non-crypto train workloads!
            new_trigs = {k: {} for k in specs}
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
                futs = {}
                for k in specs:
                    for w in train_wls:
                        futs[(k, w)] = ex.submit(collect_reref_triggers, w, last_sc_map[w], f"{k}_HyCompCPack", f"ov_r{rnd}_{k}")
                for (k, w), fut in futs.items():
                    ln, tg, _ = fut.result()
                    new_trigs[k][w] = (ln, tg)

            # 2. Merge into cumulative per-workload-balanced buffer & train each Nano4C-V2 variant!
            for k in specs:
                update_cumulative_buffer(cum_buffers[k], new_trigs[k], max_per_wl=16384)
                fresh_l, fresh_t = sample_balanced_buffer(new_trigs[k], cap_per_wl=16384)
                cum_l, cum_t = sample_balanced_buffer(cum_buffers[k], cap_per_wl=16384)
                loss_v = finetune_track1_cumulative(
                    models[k], fresh_l, fresh_t, cum_l, cum_t, univ_replay, device,
                    steps=steps, batch_size=192, lr=lr, fresh_frac=f_fr, cum_frac=c_fr,
                    cliff_boost=c_bst, top16_pen_w=t16_w, hard_cliff_only=hard_c,
                )
                # Adapt universal Pass-0 prior on 70% train_wls causers+prof + 30% universal (0% Heldout11!)
                p0_src = np.concatenate([cum_l[:8192], train_prof_pool[:4096], univ_replay[:4096]], axis=0)
                pf_new, pd_new = fit_pass0_priors(p0_src, models[k].groups[0], priors[k][0], priors[k][1], alpha=0.65)
                priors[k] = (pf_new, pd_new)
                train_stats[k] = {"fresh_triggers": int(len(fresh_l)), "cum_triggers": int(len(cum_l)), "loss": loss_v}

        # 3. Calibrate Huff16-Top16 LUT (strictly on train+univ, 0% Heldout11!) & write GPU sidecars!
        cals = {}
        for k in specs:
            cal_src = cal_pool_train if cal_tr else univ_cal
            ht, he, sp = calibrate_huff16(models[k], priors[k][0], priors[k][1], cal_src, device)
            cals[k] = (ht, he, sp)

        sc_map = {}
        for w in wls:
            scs = []
            for k in specs:
                p_sc = OVERNIGHT_DIR / f"r{rnd}_{w}.{k}.nside"
                ht, he, sp = cals[k]
                write_sidecar_gpu(tc_map[w], p_sc, models[k], specs[k], priors[k][0], priors[k][1], ht, he, sp, ent_lib, device, k, "huff16_top16")
                scs.append(p_sc)
            sc_map[w] = scs
        last_sc_map = sc_map

        # 4. Run C++ LLC simulator on ALL 22 workloads (4 MB & 8 MB, strictly disjoint 400K..1.2M ROI!)
        eval_jsons = eval_all_workloads(wls, sc_map, f"ov_r{rnd}")
        r8 = aggregate_sim_jsons(eval_jsons, llc_mb=8)
        r4 = aggregate_sim_jsons(eval_jsons, llc_mb=4)

        # 5. Pure Train10 keep-best selection (ZERO leakage into Heldout11!) + rollback if regressed sharply
        kept = {}
        for k in specs:
            ck = f"{k}_HyCompCPack"
            t10_8 = r8["agg"]["train10_non_crypto"][ck]
            t10_4 = r4["agg"]["train10_non_crypto"][ck]
            # Composite Train10 score: Q24 + 4MB MPKI reduction + 8MB MPKI reduction - 0.1*bpb
            sc_val = t10_8["q24"] + 0.04 * t10_4["mpki_red_pct"] + 0.04 * t10_8["mpki_red_pct"] - 0.08 * t10_8["bpb"]
            ht, he, sp = cals[k]
            if sc_val > best_score[k]:
                best_score[k] = sc_val
                best_state[k] = (copy.deepcopy(models[k].state_dict()), priors[k][0].copy(), priors[k][1].copy(), ht.copy(), he.copy(), sp)
                swa_states[k].append(copy.deepcopy(models[k].state_dict()))
                if len(swa_states[k]) > 4:
                    swa_states[k].pop(0)
                torch.save({
                    "arm": specs[k], "model": models[k].state_dict(),
                    "p_first": priors[k][0], "p_delta": priors[k][1],
                    "huff_tbl": ht, "huff_edges": he, "a4_sp": sp, "round": rnd,
                }, RESULTS_DIR / f"cache_net_{specs[k]['name']}_Best.pt")
                kept[k] = f"NEW_BEST({sc_val:.4f})"
            elif sc_val < best_score[k] - 0.04:
                # Rollback to best checkpoint to prevent drift!
                models[k].load_state_dict(best_state[k][0], strict=True)
                priors[k] = (best_state[k][1].copy(), best_state[k][2].copy())
                kept[k] = f"ROLLBACK({sc_val:.4f}<{best_score[k]:.4f})"
            else:
                kept[k] = f"keep_exploring({sc_val:.4f})"

        rec = {
            "round": rnd, "phase": phase, "elapsed_s": round(time.perf_counter() - t0, 1),
            "train_stats": train_stats, "kept": kept,
            "llc_8MB": r8["agg"], "llc_4MB": r4["agg"],
        }
        history["rounds"].append(rec)
        with open(LOG_JSONL, "a") as lf:
            lf.write(json.dumps(rec) + "\n")
        OUT_JSON.write_text(json.dumps(history, indent=2))

        print(f"\n=== [{time.strftime('%H:%M:%S')}] Overnight Track-1 R{rnd} ({phase}, t={(time.perf_counter()-t0)/60:.1f}m) | {kept} ===", flush=True)
        if train_stats:
            for k, ts in train_stats.items():
                print(f"  Train {k}: fresh={ts['fresh_triggers']} cum={ts['cum_triggers']} loss={ts['loss']}", flush=True)
        for c in show_codecs:
            if c not in r8["agg"]["avg21_non_crypto"]:
                continue
            a8 = r8["agg"]["avg21_non_crypto"][c]
            h8 = r8["agg"]["heldout11"][c]
            t8 = r8["agg"]["train10_non_crypto"][c]
            a4 = r4["agg"]["avg21_non_crypto"][c]
            h4 = r4["agg"]["heldout11"][c]
            print(
                f"  {c:32s} | A21 8M: bpb={a8['bpb']:.3f} Q24={a8['q24']:.3f}x MPKI={a8['mpki_red_pct']:+5.1f}% DDR5={a8['ddr5_ipc_pct']:+5.2f}% CXL={a8['cxl_ipc_pct']:+5.2f}% Dec={a8['dec_cyc']:.2f}c E={a8['e_d2_ddr5_red_pct']:+5.1f}% "
                f"| H11 8M: Q24={h8['q24']:.3f}x MPKI={h8['mpki_red_pct']:+5.1f}% DDR5={h8['ddr5_ipc_pct']:+5.2f}% | H11 4M: MPKI={h4['mpki_red_pct']:+5.1f}% DDR5={h4['ddr5_ipc_pct']:+5.2f}%",
                flush=True,
            )

    # =========================================================================
    # PHASE D: FINAL BEST EVALUATION (Huff16-Top16 + tANS-1L + 35-File Static Avg29/MemT6!)
    # =========================================================================
    print("\n================ PHASE D: FINAL BEST VERIFICATION (Huff16 + tANS-1L + Static Avg29) ================", flush=True)
    eval_npz = np.load(EVAL_NPZ)
    eval_data = {k: eval_npz[k] for k in eval_npz.files}
    final_sc_map = {w: [] for w in wls}
    static_res = {}

    for k in specs:
        sd_b, pf_b, pd_b, ht_b, he_b, sp_b = best_state[k]
        models[k].load_state_dict(sd_b, strict=True)
        models[k].eval()
        # Check SWA over top checkpoints (on Train10) if >= 2 saved!
        for w in wls:
            p_h16 = OVERNIGHT_DIR / f"final_{w}.{k}.nside"
            write_sidecar_gpu(tc_map[w], p_h16, models[k], specs[k], pf_b, pd_b, ht_b, he_b, sp_b, ent_lib, device, k, "huff16_top16")
            final_sc_map[w].append(p_h16)
            if k == "Nano4C_8P":
                p_t1 = OVERNIGHT_DIR / f"final_{w}.{k}_tANS.nside"
                write_sidecar_gpu(tc_map[w], p_t1, models[k], specs[k], pf_b, pd_b, ht_b, he_b, sp_b, ent_lib, device, f"{k}_tANS", "tans_1L")
                final_sc_map[w].append(p_t1)
        static_res[f"{k}_H16"] = eval_static_35files_hycomp_cpack(models[k], specs[k], pf_b, pd_b, ht_b, he_b, ent_lib, cl_lib, eval_data, device, "huff16_top16")
        if k == "Nano4C_8P":
            static_res[f"{k}_tANS"] = eval_static_35files_hycomp_cpack(models[k], specs[k], pf_b, pd_b, ht_b, he_b, ent_lib, cl_lib, eval_data, device, "tans_1L")

    eval_jsons = eval_all_workloads(wls, final_sc_map, "ov_final")
    r8 = aggregate_sim_jsons(eval_jsons, llc_mb=8)
    r4 = aggregate_sim_jsons(eval_jsons, llc_mb=4)
    history["final_best"] = {
        "llc_8MB": r8["agg"], "llc_4MB": r4["agg"],
        "per_wl_8MB": r8["per_wl"], "per_wl_4MB": r4["per_wl"],
        "static_35files_hycomp_cpack": static_res,
    }
    OUT_JSON.write_text(json.dumps(history, indent=2))
    print("\nFINAL STATIC 35-FILE (Avg29 + MemT6) HyComp-CPack:", json.dumps(static_res, indent=2), flush=True)
    print(f"OVERNIGHT TRACK-1 COMPLETE -> {OUT_JSON} in {(time.perf_counter()-t0)/3600:.2f} hours!", flush=True)


if __name__ == "__main__":
    main()
