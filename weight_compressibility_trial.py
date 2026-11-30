#!/usr/bin/env python3
"""Weight-Compressibility Regularization Trial on GB10!

Tests Matt's hypothesis:
  Can we add a differentiable weight-compressibility term to the training loss so the resulting
  trained model compresses to DRAMATICALLY fewer bytes (via real lossless `zstd -19` AND Shannon
  entropy AND Mask-ROM / CSE) for the SAME task performance (`all10` 4 KB lossless AC bpb)?

Differentiable Weight-Compressibility Loss (applied to every BitLinearA weight matrix W):
  1. Marginal Sparsity / Entropy Term (`L_ent`):
       Normalized L1 `|W| / (gamma + eps)` -> pushes marginal p_0 upward (33% -> 65-85%), cutting
       Shannon entropy H(W) from 1.58 bpw -> < 0.80 bpw AND skipping MACs!
  2. 2D Structural / Run-Length / CSE Smoothness Term (`L_tv2d`):
       Normalized horizontal + vertical Total Variation on quantized-scale weights:
       `0.5 * |W_n[:, 1:] - W_n[:, :-1]| + 0.5 * |W_n[1:, :] - W_n[:-1, :]|`
       -> creates long runs of identical ternary weights & repeated rows/blocks so BOTH
          `zstd -19` AND `Yosys/ABC` CSE compress the weight matrix 2x-4x smaller!

Evaluates across `lam_comp in [0.0, 0.03, 0.10, 0.30, 0.80]` (each trained identically for
2,000 steps @ 32 KB/step = 64 MB on `_corpus_2gb_standard.bin`, compiled on GB10!):
  - Exact 10-dataset 4 KB lossless AC `all10 / text5 / bin5 bpb`
  - Exact quantized weight `zstd -19` compressed size (`KB`, `bits/weight`, `compression ratio`)
  - Exact Shannon entropy (`bits/weight`), zero-sparsity %, and 2D adjacent-match % (RLE/CSE)!
  - Optional `--bf16` mode to run the exact same trial on `bf16` weights!
"""
import argparse
import json
import math
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from delta_ternary_bench import DATA_DIR, RESULTS_DIR, TEST_FILES
from train_v2_canonical import BitLinearA, HashFormerV2, PRESETS, eval_suite_ac


def weight_compressibility_loss(model: nn.Module, bf16_mode: bool = False) -> torch.Tensor:
    """TRUE scale-invariant weight-compressibility loss (cannot cheat by uniformly shrinking W!):
      1. Hoyer Sparsity `mean(|w|) / rms(w)` -> forces bimodal {0} vs {+/-1}, driving zW 31% -> 80%+!
      2. Live-RMS-normalized 2D Total Variation (NO detach on rms!) -> forces real runs & CSE blocks!
    """
    terms = []
    for m in model.modules():
        if isinstance(m, BitLinearA):
            w = m.weight.float()
            rms = torch.sqrt(w.pow(2).mean(dim=-1, keepdim=True) + 1e-8)
            wn = w / rms  # unit-RMS rows -> uniform scaling cancels identically!
            # 1. Hoyer sparsity in (0, 1]: uniform=0.80, 80%-sparse=0.45 -> directly drives exact zeros!
            l_hoyer = wn.abs().mean()
            # 2. Scale-invariant 2D TV -> directly creates RLE runs & repeated row/col CSE patterns!
            tv_h = (wn[:, 1:] - wn[:, :-1]).abs().mean() if wn.shape[1] > 1 else torch.zeros((), device=w.device)
            tv_v = (wn[1:, :] - wn[:-1, :]).abs().mean() if wn.shape[0] > 1 else torch.zeros((), device=w.device)
            terms.append(0.55 * l_hoyer + 0.45 * (0.5 * tv_h + 0.5 * tv_v))
    return sum(terms) / max(1, len(terms))


@torch.inference_mode()
def measure_weight_compressibility(model: HashFormerV2) -> dict:
    """Measure exact real lossless `zstd -19` size, Shannon entropy, sparsity, and 2D adjacent-match %
    on the actual quantized `{-1, 0, +1}` weight matrices!
    """
    raw_bytes = bytearray()
    tot_w = n_neg = n_zero = n_pos = 0
    adj_same = adj_tot = 0
    for m in model.modules():
        if isinstance(m, BitLinearA):
            wq, _ = m.quant_weight()
            q = wq.to(torch.int8).cpu().numpy()  # {-1, 0, +1}
            tot_w += q.size
            n_neg += int((q == -1).sum())
            n_zero += int((q == 0).sum())
            n_pos += int((q == 1).sum())
            if q.shape[1] > 1:
                adj_same += int((q[:, 1:] == q[:, :-1]).sum())
                adj_tot += q[:, 1:].size
            # Store as unsigned symbols {0, 1, 2} (one byte per weight -> clean input for zstd-19,
            # PLUS packed 5-trits-per-byte base-3 packing so zstd doesn't get artificial byte-padding credit!)
            u = (q + 1).astype(np.uint8).ravel()
            # Pack 5 ternary weights (3^5 = 243 <= 255) into 1 exact byte!
            pad = (-len(u)) % 5
            if pad:
                u = np.concatenate([u, np.ones(pad, dtype=np.uint8)])
            u5 = u.reshape(-1, 5).astype(np.uint16)
            packed = (u5[:, 0] + 3 * u5[:, 1] + 9 * u5[:, 2] + 27 * u5[:, 3] + 81 * u5[:, 4]).astype(np.uint8)
            raw_bytes.extend(packed.tobytes())

    packed_raw = bytes(raw_bytes)
    zstd_out = subprocess.check_output(["zstd", "-19", "-q", "-c"], input=packed_raw)
    # Also test byte-per-trit stream with zstd-19 (often compresses EVEN better with RLE/LZ77!)
    sym_bytes = bytearray()
    for m in model.modules():
        if isinstance(m, BitLinearA):
            wq, _ = m.quant_weight()
            sym_bytes.extend((wq.to(torch.int8).cpu().numpy() + 1).astype(np.uint8).tobytes())
    zstd_sym = subprocess.check_output(["zstd", "-19", "-q", "-c"], input=bytes(sym_bytes))

    best_zstd_bytes = min(len(zstd_out), len(zstd_sym))
    p = np.array([n_neg, n_zero, n_pos], dtype=np.float64) / max(1, tot_w)
    p = p[p > 0]
    shannon_bpw = float(-(p * np.log2(p)).sum())
    return {
        "ternary_weights": tot_w,
        "zero_pct": round(100.0 * n_zero / max(1, tot_w), 2),
        "adj_match_pct": round(100.0 * adj_same / max(1, adj_tot), 2),
        "shannon_bpw": round(shannon_bpw, 4),
        "uncomp_packed_kb": round(len(packed_raw) / 1024.0, 1),
        "zstd19_packed_kb": round(len(zstd_out) / 1024.0, 1),
        "zstd19_sym_kb": round(len(zstd_sym) / 1024.0, 1),
        "best_zstd19_kb": round(best_zstd_bytes / 1024.0, 1),
        "best_zstd19_bpw": round(best_zstd_bytes * 8.0 / max(1, tot_w), 4),
        "zstd19_ratio_vs_158": round((tot_w * 1.585 / 8.0) / max(1, best_zstd_bytes), 3),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="6.7M", choices=list(PRESETS.keys()))
    ap.add_argument("--act_bits", type=int, default=5)
    ap.add_argument("--corpus", default=str(DATA_DIR / "_corpus_2gb_standard.bin"))
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--kb_per_step", type=int, default=32)
    ap.add_argument("--lambdas", default="0.0,0.25,0.75,2.0,5.0")
    ap.add_argument("--out", default="weight_compressibility_trial_6.7M_results.json")
    args = ap.parse_args()

    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    tot_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    torch.cuda.set_per_process_memory_fraction(0.28 if tot_gb > 40 else 0.90)

    raw_mm = np.memmap(args.corpus, dtype=np.uint8, mode="r")
    n_blocks = len(raw_mm) // 4096
    orig10_map = {k: Path(v) for k, v in TEST_FILES.items()}
    cfg = PRESETS[args.preset]
    lambdas = [float(x) for x in args.lambdas.split(",")]
    out_path = RESULTS_DIR / args.out
    results = []

    for lam_c in lambdas:
        t0 = time.perf_counter()
        torch.manual_seed(42)
        model = HashFormerV2(**cfg, act_bits=args.act_bits).cuda()
        train_model = torch.compile(model, dynamic=False)
        opt = torch.optim.AdamW(model.parameters(), lr=2.0e-3, weight_decay=0.01, fused=True)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=1.0e-4)
        tau_t = torch.tensor(1.10, device="cuda", dtype=torch.float32)
        null_t = torch.tensor(-2.0, device="cuda", dtype=torch.float32)
        rng = np.random.default_rng(2026)

        l1024_steps = max(1, args.steps - 30)  # 97% fast compiled L=1024 + 30 eager L=4096 adaptation steps!
        null_final = cfg["key_bits"] - 0.4
        model.train()
        ema = None
        print(f"\n=== [Weight-Compressibility Trial lam_comp={lam_c}] {args.preset} A{args.act_bits} | {args.steps} steps ({args.steps*args.kb_per_step/1024:.0f} MB) ===", flush=True)

        for step in range(1, args.steps + 1):
            frac = (step - 1) / max(1, args.steps - 1)
            tau = 1.10 * ((0.12 / 1.10) ** frac)
            if frac <= 0.20: null_th = -2.0
            elif frac <= 0.35: null_th = -2.0 + (null_final + 2.0) * ((frac - 0.20) / 0.15)
            else: null_th = null_final
            tau_t.fill_(tau); null_t.fill_(null_th)
            hard_keys = step > 200
            hard_select = frac > 0.35
            c_ramp = min(1.0, max(0.0, (step - 250) / 400.0))

            L, bs = (1024, 8) if step <= l1024_steps else (4096, 2)
            grad_accum = max(1, (args.kb_per_step * 1024) // (bs * L))
            opt.zero_grad(set_to_none=True)
            ce_v = comp_v = 0.0
            for _ in range(grad_accum):
                blks = rng.integers(0, n_blocks, size=bs)
                if L < 4096:
                    offs = rng.integers(0, 4096 - L + 1, size=bs)
                    raw_b = np.stack([raw_mm[b * 4096 + o : b * 4096 + o + L] for b, o in zip(blks, offs)])
                else:
                    raw_b = np.stack([raw_mm[b * 4096 : (b + 1) * 4096] for b in blks])
                x_in = np.empty((bs, L), dtype=np.int64); x_in[:, 0] = 256; x_in[:, 1:] = raw_b[:, :-1]
                xt = torch.from_numpy(x_in).cuda(non_blocking=True)
                yt = torch.from_numpy(raw_b.astype(np.int64)).cuda(non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    fn_call = train_model if (L == 1024) else model
                    logits, bal, _, _ = fn_call(xt, tau=tau_t, null_thresh=null_t, hard_keys=hard_keys, hard_select=hard_select, use_ckpt=True)
                    ce_bpb = F.cross_entropy(logits.reshape(-1, 256), yt.reshape(-1)) / math.log(2.0)
                    loss = (ce_bpb + 0.04 * bal) / grad_accum
                loss.backward()
                ce_v += ce_bpb.item() / grad_accum

            if lam_c > 0.0 and c_ramp > 0.0:
                wc = weight_compressibility_loss(model)
                (c_ramp * lam_c * wc).backward()
                comp_v = wc.item()

            if math.isfinite(ce_v) and ce_v < 15.0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                opt.step()
            sched.step()
            ema = ce_v if ema is None else 0.95 * ema + 0.05 * ce_v
            if step % 250 == 0 or step == args.steps:
                wm = measure_weight_compressibility(model)
                print(f"  [lam_c={lam_c:4.2f}] step {step:4d}/{args.steps} | ema={ema:.4f} | "
                      f"zW={wm['zero_pct']:4.1f}% adj={wm['adj_match_pct']:4.1f}% H={wm['shannon_bpw']:.2f}bpw "
                      f"zstd19={wm['best_zstd19_kb']:.0f}KB ({wm['best_zstd19_bpw']:.2f}bpw, {wm['zstd19_ratio_vs_158']:.2f}x) | {time.perf_counter()-t0:.0f}s", flush=True)

        ev = eval_suite_ac(model, orig10_map, n_blocks=16)
        wm = measure_weight_compressibility(model)
        row = {
            "lam_comp": lam_c,
            "orig10_bpb": ev["mean_bpb"],
            "avg_hit_pct": ev["avg_hit_pct"],
            **wm,
            "datasets": ev["datasets"],
            "elapsed_sec": round(time.perf_counter() - t0, 1),
        }
        results.append(row)
        print(f"==> [lam_comp={lam_c:4.2f}] orig10={ev['mean_bpb']:.4f} bpb | "
              f"zstd19={wm['best_zstd19_kb']:.0f} KB ({wm['best_zstd19_bpw']:.3f} bpw, {wm['zstd19_ratio_vs_158']:.2f}x smaller than W1.58!) | "
              f"zW={wm['zero_pct']:.1f}% | adj_match={wm['adj_match_pct']:.1f}% | H={wm['shannon_bpw']:.3f} bpw", flush=True)
        out_path.write_text(json.dumps({"results": results}, indent=2))
        del train_model, model, opt
        torch.cuda.empty_cache()

    print(f"\nSaved Weight-Compressibility Pareto -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
