#!/usr/bin/env python3
"""Clean 3-Way Annealed {1x, 2x, 4x} Quantized-Capacity Showdown (Standalone vs Hybrid-Miss!):

Compares head-to-head on Universal + MemMix corpus (64 B cache lines):
  1. StdCE                 : Plain uniform cross-entropy (all steps, all lines)
  2. Standalone-AnnealedQ24: Stage 1 (0..40%): uniform StdCE on ALL lines
                             Stage 2 (40..100%): gradually anneal {1x,2x,4x} cliff focus
                             (alpha: 0 -> 6.0, sigma: 120b -> 32b) on ALL lines (standalone neural!)
  3. HybridMiss-AnnealedQ24: Stage 1 (0..40%): uniform StdCE ONLY on Classical-Miss lines (BDI & BPC miss 2x)
                             Stage 2 (40..100%): gradually anneal {1x,2x,4x} cliff focus ONLY on Classical-Miss lines!
"""
import argparse
import ctypes
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from train_cache_neural import AMP_DTYPE, EVAL_NPZ, RESULTS_DIR, fit_pass0_priors, get_ent_lib
from train_cache_phase2_and_nano import WireGatherNanoCacheNet
from train_cache_reconfig_threshold import MEMMIX_CORPUS, eval_hardware_capacity_metrics

WORK_DIR = Path.home() / "compression"


def annealed_q24_loss(
    model,
    x_u8: torch.Tensor,
    progress: float,
    classical_miss_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Two-stage annealed {1x, 2x, 4x} hardware-quantization cliff loss!
      - progress in [0.0, 0.4]: broad foundation (uniform weights on active lines)
      - progress in (0.4, 1.0]: smooth cosine ramp of alpha (0 -> 6.0) & tightening sigma (120 -> 32 bits)
    """
    B, L = x_u8.shape
    line_bits = torch.zeros(B, device=x_u8.device, dtype=torch.float32)
    tot_neural_bytes = 0
    for p in range(1, model.K):
        logits, _ = model.forward_pass(x_u8, p, measure_sparsity=False)
        t_idx = model.groups[p]
        l_sel = logits[:, t_idx, :].float()
        y_sel = x_u8[:, t_idx]
        ce_b = F.cross_entropy(l_sel.reshape(-1, 256), y_sel.reshape(-1), reduction="none").view(B, len(t_idx))
        line_bits = line_bits + ce_b.sum(dim=-1) / math.log(2.0)
        tot_neural_bytes += len(t_idx)

    p0_est = float(L - tot_neural_bytes) * 5.5
    est_total = (line_bits + p0_est).detach()

    with torch.no_grad():
        if progress <= 0.4:
            w = torch.ones(B, device=x_u8.device)
        else:
            # Smooth ramp t in [0, 1]
            t = (progress - 0.4) / 0.6
            ramp = 0.5 * (1.0 - math.cos(math.pi * t))
            alpha = 6.0 * ramp
            sigma_2x = 120.0 - 84.0 * ramp  # 120b -> 36b
            sigma_4x = 90.0 - 60.0 * ramp   # 90b  -> 30b
            base_w = 1.0 - 0.88 * ramp      # 1.0  -> 0.12
            floor_w = 1.0 - 0.94 * ramp     # 1.0  -> 0.06

            tau_4x = float(2 * L)
            tau_2x = float(4 * L)
            w = torch.full((B,), base_w, device=x_u8.device)
            w = w + (alpha * 1.6) * torch.exp(-0.5 * ((est_total - (tau_2x + 28.0)) / sigma_2x).pow(2))
            w = w + (alpha * 1.2) * torch.exp(-0.5 * ((est_total - (tau_4x + 20.0)) / sigma_4x).pow(2))
            w = torch.where(est_total < (tau_4x - 16.0), torch.full_like(w, floor_w), w)
            w = torch.where(est_total > (tau_2x + 145.0), torch.full_like(w, floor_w), w)

        if classical_miss_mask is not None:
            # Hybrid-Miss specialization: 0 gradient on lines BDI/BPC already compress <= 2x!
            w = torch.where(classical_miss_mask, w, torch.zeros_like(w))

        w_norm = w / w.mean().clamp_min(1e-4)

    return (line_bits * w_norm).mean() / float(tot_neural_bytes) * math.log(2.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=4500)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    corpus_u8 = np.fromfile(MEMMIX_CORPUS, dtype=np.uint8)
    eval_npz = np.load(EVAL_NPZ)
    eval_data = {k: eval_npz[k] for k in eval_npz.files}
    ent_lib = get_ent_lib()
    cl_lib = ctypes.CDLL(str(WORK_DIR / "libcache_classical.so"))
    cl_lib.bdi_bench_line.argtypes = [ctypes.c_void_p, ctypes.c_int]
    cl_lib.bdi_bench_line.restype = ctypes.c_int
    cl_lib.bpc_bench_line.argtypes = [ctypes.c_void_p, ctypes.c_int]
    cl_lib.bpc_bench_line.restype = ctypes.c_int

    L = 64
    offsets = np.arange(L, dtype=np.int64)[None, :]
    max_start = len(corpus_u8) - L - 1
    out = {}

    arms = [
        ("A1_2PMSB16_StdCE",               "2P-MSB16",      "std"),
        ("A2_2PMSB16_Standalone_AnnealQ24","2P-MSB16",      "standalone"),
        ("A3_2PMSB16_HybridMiss_AnnealQ24","2P-MSB16",      "hybrid_miss"),
        ("A4_4PWL_StdCE",                  "4P-WordLaneLE", "std"),
        ("A5_4PWL_Standalone_AnnealQ24",   "4P-WordLaneLE", "standalone"),
        ("A6_4PWL_HybridMiss_AnnealQ24",   "4P-WordLaneLE", "hybrid_miss"),
    ]

    for name, sched, mode in arms:
        torch.manual_seed(42); np.random.seed(42)
        t0 = time.perf_counter()
        model = WireGatherNanoCacheNet(schedule_name=sched, L=L, d_nb=12, d_ff=160, act_bits=4, nibble_head=False).to(device)
        p_first, p_delta = fit_pass0_priors(corpus_u8, model.groups[0], L)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4, betas=(0.9, 0.95), fused=(device.type == "cuda"))
        rng = np.random.default_rng(42)

        model.train()
        for step in range(1, args.steps + 1):
            prog = step / float(args.steps)
            cur_lr = 3e-3 * (step / 200.0) if step <= 200 else 3e-3 * (0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * (step - 200) / max(1, args.steps - 200))))
            for pg in opt.param_groups: pg["lr"] = cur_lr

            bs = 512
            starts = rng.integers(0, max_start, size=bs)
            starts[: bs // 2] = (starts[: bs // 2] // L) * L
            batch_u8 = np.ascontiguousarray(corpus_u8[starts[:, None] + offsets], dtype=np.uint8)
            xb = torch.from_numpy(batch_u8.astype(np.int64)).to(device)

            miss_mask = None
            if mode == "hybrid_miss":
                miss = np.ones(bs, dtype=np.bool_)
                for bi in range(bs):
                    ptr = batch_u8[bi : bi + 1].ctypes.data
                    if cl_lib.bdi_bench_line(ptr, L) <= L * 4 or cl_lib.bpc_bench_line(ptr, L) <= L * 4:
                        miss[bi] = False
                miss_mask = torch.from_numpy(miss).to(device)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=(device.type == "cuda")):
                if mode == "std":
                    loss = model.forward_loss(xb)
                else:
                    loss = annealed_q24_loss(model, xb, progress=prog, classical_miss_mask=miss_mask)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        cap = eval_hardware_capacity_metrics(model, eval_data, p_first, p_delta, corpus_u8, device, cl_lib, ent_lib)
        out[name] = {"mode": mode, "schedule": sched, "capacity": cap, "train_sec": round(time.perf_counter() - t0, 1)}
        torch.save({"model": model.state_dict(), "arm": dict(name=name, schedule=sched, L=L, d_nb=12, d_ff=160, nibble_head=False),
                    "p_first": p_first, "p_delta": p_delta}, RESULTS_DIR / f"cache_net_{name}.pt")
        print(
            f"==> [{name:30s}] Pure: {cap['pure_bpb']['avg29']:.3f} Q24={cap['pure_q24_cap']['avg29']:.3f}x | "
            f"Hyb: {cap['hyb_bpb']['avg29']:.3f} Q24={cap['hyb_q24_cap']['avg29']:.3f}x "
            f"(4x={cap['hyb_4x_pct']['avg29']:.1f}%, 2x={cap['hyb_2x_pct']['avg29']:.1f}%) | "
            f"MemT6: PureQ24={cap['pure_q24_cap']['memtrace6']:.3f}x HybQ24={cap['hyb_q24_cap']['memtrace6']:.3f}x [{time.perf_counter()-t0:.1f}s]",
            flush=True,
        )

    out_p = RESULTS_DIR / "cache_annealed_q24_results.json"
    out_p.write_text(json.dumps(out, indent=2))
    print(f"Saved -> {out_p}")


if __name__ == "__main__":
    main()
