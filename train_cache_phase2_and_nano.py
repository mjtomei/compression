#!/usr/bin/env python3
"""Phase 2 & 3:
  1. NanoCache-4C (4-Cycle End-to-End 2-Pass Wire-Gather W1.58 x A4 + ReLU^2 + SubLN):
     - Eliminates TokenMix hop via 0-MAC wire-gather of 8 known neighbors + bigram/bracket/wdelta LUTs!
     - Strictly 2 BitLinearA hops per pass!
     - Tests BOTH:
         (a) Compact Factorized Nibble+Copy Head (46 outputs: 16 hi + 16 lo + 14 copy gates -> ZERO 256-way matrix!)
         (b) Full 256-Way Head (for Top4-Huff / 4L-tANS comparison)
     - Schedules: 2P-EvenOdd (4 cycles!), 2P-MSB16 (4 cycles!), 4P-Tree (8 cycles!)
  2. Size & Depth Scaling on Best Phase-1 Schedules (50K 3-Hop vs 150K 2-Blk vs 500K 1-Blk/2-Blk)
  3. 128 B Memory-Block Models (2/4/8-Pass)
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

from train_cache_neural import (
    AMP_DTYPE,
    CORPUS_PATH,
    EVAL_NPZ,
    RESULTS_DIR,
    BitLinearA,
    ParallelCacheNet,
    RMSNorm,
    build_pass_schedule,
    evaluate_full_35,
    fit_pass0_priors,
    train_arm,
)


class WireGatherNanoCacheNet(nn.Module):
    """4-Cycle (2-Hop/Pass) Zero-TokenMix Wire-Gather W1.58 x A4 (ReLU^2 + SubLN) Cache Codec!

    Per-byte inputs (0 MACs, pure register-file wiring + LUT lookup):
      - 8 relative neighbor bytes [-8, -4, -2, -1, +1, +2, +4, +8] (masked to 256 if unknown) -> 8 * d_nb
      - + 0-MAC Bigram (x[i-1], x[i-2]), Bracket (x[i-1], x[i+1]), WordDelta4 (x[i-4]-x[i-8]), Pos, Pass -> d_in
    Hop 1: BitLinearA(d_in, d_ff, act_bits=4) -> ReLU^2 -> SubLN  (~92-96% exact A4==0 sparsity!)
    Hop 2:
      - If nibble_head=True:  BitLinearA(d_ff, 32) [16 hi + 16 lo nibbles] + BitLinearA(d_ff, 14) [CopyGate]
                              (ZERO 256-way output matrix! 5.6x smaller head!)
      - If nibble_head=False: BitLinearA(d_ff, 256) + BitLinearA(d_ff, 14) [CopyGate]
    """
    def __init__(
        self,
        schedule_name: str,
        L: int = 64,
        d_nb: int = 12,
        d_ff: int = 128,
        act_bits: int = 4,
        nibble_head: bool = True,
    ):
        super().__init__()
        self.schedule_name = schedule_name
        self.L = L
        self.d_nb = d_nb
        self.d_in = 8 * d_nb
        self.d_model = self.d_in
        self.d_ff = d_ff
        self.act_bits = act_bits
        self.nibble_head = nibble_head
        self.latent_bits = 0
        self.qmax = float((1 << (act_bits - 1)) - 1)

        self.groups = build_pass_schedule(schedule_name, L)
        self.K = len(self.groups)
        known = torch.zeros(self.K, L, dtype=torch.bool)
        seen = torch.zeros(L, dtype=torch.bool)
        for p, g in enumerate(self.groups):
            known[p] = seen.clone()
            for idx in g:
                seen[idx] = True
        self.register_buffer("known_masks", known)

        # Shared tiny byte LUT for all 8 neighbor taps (257 x d_nb)
        self.nb_emb = nn.Embedding(257, d_nb)
        self.pos_emb = nn.Parameter(torch.randn(1, L, self.d_in) * 0.02)
        self.pass_emb = nn.Embedding(self.K, self.d_in)
        self.bigram_emb = nn.Embedding(513, self.d_in)
        self.bracket_emb = nn.Embedding(513, self.d_in)
        self.wdelta4_emb = nn.Embedding(257, self.d_in)
        nn.init.normal_(self.nb_emb.weight, std=0.05)
        nn.init.normal_(self.bigram_emb.weight, std=0.02)
        nn.init.normal_(self.bracket_emb.weight, std=0.02)
        nn.init.normal_(self.wdelta4_emb.weight, std=0.02)

        # Hop 1: d_in -> d_ff -> ReLU^2 -> SubLN
        self.n_in = RMSNorm(self.d_in)
        self.w1 = BitLinearA(self.d_in, d_ff, bias=False, act_bits=act_bits)
        self.n_mid = RMSNorm(d_ff)

        # Hop 2: Output head + 14-candidate CopyGate in parallel
        if nibble_head:
            self.hi_head = BitLinearA(d_ff, 16, bias=True, act_bits=act_bits)
            self.lo_head = BitLinearA(d_ff, 16, bias=True, act_bits=act_bits)
            self.head = None
        else:
            self.head = BitLinearA(d_ff, 256, bias=True, act_bits=act_bits)
            self.hi_head = None
            self.lo_head = None
        self.copy_gate = BitLinearA(d_ff, 14, bias=True, act_bits=act_bits)

    def count_params(self) -> dict:
        tot = sum(p.numel() for p in self.parameters())
        tern = sum(m.weight.numel() for m in self.modules() if isinstance(m, BitLinearA))
        emb = sum(m.weight.numel() for m in [self.nb_emb, self.bigram_emb, self.bracket_emb, self.wdelta4_emb, self.pass_emb])
        return {"total": tot, "ternary_weights": tern, "emb_lut_params": emb}

    def _shift(self, t, d, pad_val=0):
        if d > 0:
            return F.pad(t[..., :-d], (d, 0), value=pad_val)
        k = -d
        return F.pad(t[..., k:], (0, k), value=pad_val)

    def _compute_copy_candidates(self, x_u8: torch.Tensor, p: int):
        km = self.known_masks[p]
        offs = [1, -1, 2, -2, 4, -4, 8, -8, 16, -16]
        cands, vlds = [], []
        for d in offs:
            cands.append(self._shift(x_u8, d, 0))
            vlds.append(self._shift(km, d, False))
        xm1, xp1 = self._shift(x_u8, 1, 0), self._shift(x_u8, -1, 0)
        mm1, mp1 = self._shift(km, 1, False), self._shift(km, -1, False)
        cands.append(((xm1 + xp1) >> 1) & 255); vlds.append(mm1 & mp1)
        xm2, mm2 = self._shift(x_u8, 2, 0), self._shift(km, 2, False)
        cands.append((2 * xm1 - xm2) & 255); vlds.append(mm1 & mm2)
        xm4, xm8 = self._shift(x_u8, 4, 0), self._shift(x_u8, 8, 0)
        mm4, mm8 = self._shift(km, 4, False), self._shift(km, 8, False)
        cands.append((2 * xm4 - xm8) & 255); vlds.append(mm4 & mm8)
        xm16, mm16 = self._shift(x_u8, 16, 0), self._shift(km, 16, False)
        cands.append((2 * xm8 - xm16) & 255); vlds.append(mm8 & mm16)
        return torch.stack(cands, dim=-1), torch.stack(vlds, dim=-1).unsqueeze(0).float()

    def forward_pass(self, x_u8: torch.Tensor, p: int, measure_sparsity: bool = False):
        km = self.known_masks[p]
        x_masked = torch.where(km.unsqueeze(0), x_u8, torch.full_like(x_u8, 256))
        # Wire-gather 8 relative neighbors (0 MACs!)
        taps = [8, 4, 2, 1, -1, -2, -4, -8]
        nb_feats = [self.nb_emb(self._shift(x_masked, d, 256)) for d in taps]
        h = torch.cat(nb_feats, dim=-1) + self.pos_emb + self.pass_emb.weight[p].view(1, 1, -1)

        # Zero-MAC bigram, bracket, word-delta LUTs
        xm1, xm2 = self._shift(x_u8, 1, 0), self._shift(x_u8, 2, 0)
        xp1 = self._shift(x_u8, -1, 0)
        mm1, mm2, mp1 = self._shift(km, 1, False), self._shift(km, 2, False), self._shift(km, -1, False)
        bi_idx = torch.where((mm1 & mm2).unsqueeze(0), ((xm1 * 31) ^ (xm2 * 7)) & 511, torch.full_like(x_u8, 512))
        br_idx = torch.where((mm1 & mp1).unsqueeze(0), ((xm1 * 37) ^ (xp1 * 13)) & 511, torch.full_like(x_u8, 512))
        xm4, xm8 = self._shift(x_u8, 4, 0), self._shift(x_u8, 8, 0)
        mm4, mm8 = self._shift(km, 4, False), self._shift(km, 8, False)
        wd_idx = torch.where((mm4 & mm8).unsqueeze(0), (xm4 - xm8) & 255, torch.full_like(x_u8, 256))
        h = h + self.bigram_emb(bi_idx) + self.bracket_emb(br_idx) + self.wdelta4_emb(wd_idx)

        # Hop 1: BitLinearA + ReLU^2 + SubLN
        act = F.relu(self.w1(self.n_in(h))).square()
        sps = []
        if measure_sparsity:
            sc = act.abs().amax(dim=-1, keepdim=True).clamp_min(1e-5) / self.qmax
            aq = torch.clamp(torch.round(act / sc), -self.qmax, self.qmax)
            sps.append(float((aq == 0).float().mean().item() * 100.0))
        h_mid = self.n_mid(act)

        # Hop 2: Head + CopyGate in parallel
        if self.nibble_head:
            lh = self.hi_head(h_mid).float()  # [B, L, 16]
            ll = self.lo_head(h_mid).float()  # [B, L, 16]
            logits = (lh.unsqueeze(-1) + ll.unsqueeze(-2)).reshape(x_u8.shape[0], self.L, 256)
        else:
            logits = self.head(h_mid).float()

        cand_idx, cand_vld = self._compute_copy_candidates(x_u8, p)
        g = F.softplus(self.copy_gate(h_mid).float()) * cand_vld
        logits = logits.scatter_add(-1, cand_idx, g)
        return logits, sps

    def forward_loss(self, x_u8: torch.Tensor):
        tot_loss = 0.0
        tot_toks = 0
        for p in range(1, self.K):
            logits, _ = self.forward_pass(x_u8, p, measure_sparsity=False)
            t_idx = self.groups[p]
            l_sel = logits[:, t_idx, :]
            y_sel = x_u8[:, t_idx]
            tot_loss = tot_loss + F.cross_entropy(l_sel.reshape(-1, 256), y_sel.reshape(-1), reduction="sum")
            tot_toks += y_sel.numel()
        return tot_loss / float(tot_toks)


def train_nano_arm(arm_cfg: dict, corpus_u8: np.ndarray, eval_data: dict, device: torch.device, save_ckpt: bool = False):
    name = arm_cfg["name"]
    L = arm_cfg.get("L", 64)
    steps = arm_cfg.get("steps", 5000)
    bs = arm_cfg.get("batch_size", 512)
    lr = arm_cfg.get("lr", 3e-3)

    torch.manual_seed(42)
    np.random.seed(42)
    t0 = time.perf_counter()

    model = WireGatherNanoCacheNet(
        schedule_name=arm_cfg["schedule"],
        L=L,
        d_nb=arm_cfg["d_nb"],
        d_ff=arm_cfg["d_ff"],
        act_bits=4,
        nibble_head=arm_cfg["nibble_head"],
    ).to(device)
    pinfo = model.count_params()
    p_first, p_delta = fit_pass0_priors(corpus_u8, model.groups[0], L)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4, betas=(0.9, 0.95), fused=(device.type == "cuda"))
    max_start = len(corpus_u8) - L - 1
    rng = np.random.default_rng(42)
    offsets = np.arange(L, dtype=np.int64)[None, :]

    model.train()
    ema = None
    for step in range(1, steps + 1):
        if step <= 200:
            cur_lr = lr * (step / 200.0)
        else:
            prog = (step - 200) / max(1, steps - 200)
            cur_lr = lr * (0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        starts = rng.integers(0, max_start, size=bs)
        starts[: bs // 2] = (starts[: bs // 2] // L) * L
        xb = torch.from_numpy(corpus_u8[starts[:, None] + offsets].astype(np.int64)).to(device, non_blocking=True)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=(device.type == "cuda")):
            loss = model.forward_loss(xb)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        v = float(loss.item() / math.log(2.0))
        ema = v if ema is None else 0.97 * ema + 0.03 * v
        if step % max(1, steps // 4) == 0 or step == steps:
            print(f"  [{name:26s}] step {step:5d}/{steps} | neural_ema={ema:.4f} bpb | {time.perf_counter()-t0:.1f}s", flush=True)

    train_s = time.perf_counter() - t0
    ev = evaluate_full_35(model, eval_data, p_first, p_delta, corpus_u8, device)
    ev["arm"] = arm_cfg
    ev["params"] = pinfo
    ev["train_sec"] = round(train_s, 1)

    if save_ckpt:
        torch.save({"model": model.state_dict(), "arm": arm_cfg, "p_first": p_first, "p_delta": p_delta},
                   RESULTS_DIR / f"cache_net_{name}.pt")

    print(
        f"==> [{name:26s}] Tern={pinfo['ternary_weights']/1e3:5.1f}K | A4==0={ev['a4_zero_sparsity_pct']:5.1f}% | "
        f"CE={ev['ce']['avg29']:.3f} | GR={ev['gr_sub']['avg29']:.3f} | "
        f"Huff4={ev['huff16_top4']['avg29']:.3f} | Huff16={ev['huff16_top16']['avg29']:.3f} ({ev['huff16_top16']['avg29_ratio']:.2f}x) | "
        f"tANS2L={ev['tans_2L']['avg29']:.3f} | tANS1L={ev['tans_1L']['avg29']:.3f} ({ev['tans_1L']['avg29_ratio']:.2f}x) | "
        f"MemT6(H16)={ev['huff16_top16']['memtrace6']:.3f} ({ev['huff16_top16']['memtrace6_ratio']:.2f}x) [{time.perf_counter()-t0:.1f}s]",
        flush=True,
    )
    del model, opt
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return ev


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", choices=["nano", "scale", "b128", "b256", "all"], default="all")
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--save-ckpts", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    corpus_u8 = np.fromfile(CORPUS_PATH, dtype=np.uint8)
    eval_npz = np.load(EVAL_NPZ)
    eval_data = {k: eval_npz[k] for k in eval_npz.files}
    print(f"Loaded 14-dom corpus: {len(corpus_u8)/1e6:.1f} MB | Eval: {len(eval_data)} files", flush=True)

    # 1. NanoCache-4C (4-5 Cycle 2-Hop Wire-Gather Tier + Fast 4P/8P!)
    nano_arms = [
        dict(name="N1_Nano4C_2PEvenOdd_Nib",  schedule="2P-EvenOdd",    L=64, d_nb=12, d_ff=128, nibble_head=True,  steps=args.steps),
        dict(name="N2_Nano4C_2PMSB16_256",    schedule="2P-MSB16",      L=64, d_nb=12, d_ff=160, nibble_head=False, steps=args.steps),
        dict(name="N3_Nano4C_4PWordLane_Nib", schedule="4P-WordLane",   L=64, d_nb=12, d_ff=128, nibble_head=True,  steps=args.steps),
        dict(name="N4_Nano4C_4PWordLaneLE_256",schedule="4P-WordLaneLE",L=64, d_nb=16, d_ff=192, nibble_head=False, steps=args.steps),
        dict(name="N5_Nano4C_8PStride8_256",  schedule="8P-Stride8",    L=64, d_nb=16, d_ff=192, nibble_head=False, steps=args.steps),
    ]

    # 2. Winning-Schedule Scale + Copy-Ablation + 500K 2-Block + Zero-SRAM Intra-Line LZ Copy (64 B)
    scale_arms = [
        dict(name="S5_4PWordLaneLE_500K_2Blk", schedule="4P-WordLaneLE", L=64, d_model=176, d_ff=512, n_blocks=2, n_groups=8, use_lz_copy=True, steps=int(args.steps * 1.4)),
        dict(name="S6_8PStride8_500K_2Blk",    schedule="8P-Stride8",    L=64, d_model=176, d_ff=512, n_blocks=2, n_groups=8, use_lz_copy=True, steps=int(args.steps * 1.4)),
        dict(name="S2_4PWordLane_150K_NoCopy", schedule="4P-WordLane",   L=64, d_model=128, d_ff=384, n_blocks=1, n_groups=4, use_copy_shortcut=False, steps=args.steps),
        dict(name="S3_4PWordLaneLE_50K_3Hop",  schedule="4P-WordLaneLE", L=64, d_model=64,  d_ff=128, n_blocks=1, n_groups=4, ultra_shallow=True, use_lz_copy=True, steps=args.steps),
        dict(name="S4_8PStride8_50K_3Hop",     schedule="8P-Stride8",    L=64, d_model=64,  d_ff=128, n_blocks=1, n_groups=4, ultra_shallow=True, use_lz_copy=True, steps=args.steps),
    ]

    # 3. 128 B & 256 B LLC / Memory-Block Models (Winning Schedules + Zero-SRAM Intra-Line LZ Copy!)
    b128_arms = [
        dict(name="B1_128B_2PMSB16_Nano256",    schedule="2P-MSB16",      L=128, d_nb=16, d_ff=192, nibble_head=False, is_nano=True, batch_size=256, steps=args.steps),
        dict(name="B3_128B_4PWordLaneLE_500K",  schedule="4P-WordLaneLE", L=128, d_model=160, d_ff=448, n_blocks=2, n_groups=4, use_lz_copy=True, batch_size=256, steps=args.steps),
        dict(name="B4_128B_8PStride8_500K",     schedule="8P-Stride8",    L=128, d_model=160, d_ff=448, n_blocks=2, n_groups=4, use_lz_copy=True, batch_size=256, steps=args.steps),
    ]
    b256_arms = [
        dict(name="C1_256B_2PMSB16_Nano256",    schedule="2P-MSB16",      L=256, d_nb=16, d_ff=192, nibble_head=False, is_nano=True, batch_size=128, steps=args.steps),
        dict(name="C2_256B_4PWordLaneLE_300K",  schedule="4P-WordLaneLE", L=256, d_model=128, d_ff=384, n_blocks=1, n_groups=2, use_lz_copy=True, batch_size=128, steps=args.steps),
        dict(name="C3_256B_8PStride8_500K",     schedule="8P-Stride8",    L=256, d_model=144, d_ff=384, n_blocks=2, n_groups=2, use_lz_copy=True, batch_size=128, steps=args.steps),
    ]

    out_path = RESULTS_DIR / "cache_neural_phase2_results.json"
    results = json.loads(out_path.read_text()) if out_path.exists() else {}

    if args.sweep in ("nano", "all"):
        for arm in nano_arms:
            if arm["name"] in results: continue
            results[arm["name"]] = train_nano_arm(arm, corpus_u8, eval_data, device, save_ckpt=args.save_ckpts)
            out_path.write_text(json.dumps(results, indent=2))
    if args.sweep in ("scale", "all"):
        for arm in scale_arms:
            if arm["name"] in results: continue
            results[arm["name"]] = train_arm(arm, corpus_u8, eval_data, device, save_ckpt=args.save_ckpts)
            out_path.write_text(json.dumps(results, indent=2))
    if args.sweep in ("b128", "all"):
        for arm in b128_arms:
            if arm["name"] in results: continue
            if arm.get("is_nano"):
                results[arm["name"]] = train_nano_arm(arm, corpus_u8, eval_data, device, save_ckpt=args.save_ckpts)
            else:
                results[arm["name"]] = train_arm(arm, corpus_u8, eval_data, device, save_ckpt=args.save_ckpts)
            out_path.write_text(json.dumps(results, indent=2))
    if args.sweep in ("b256", "all"):
        for arm in b256_arms:
            if arm["name"] in results: continue
            if arm.get("is_nano"):
                results[arm["name"]] = train_nano_arm(arm, corpus_u8, eval_data, device, save_ckpt=args.save_ckpts)
            else:
                results[arm["name"]] = train_arm(arm, corpus_u8, eval_data, device, save_ckpt=args.save_ckpts)
            out_path.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
