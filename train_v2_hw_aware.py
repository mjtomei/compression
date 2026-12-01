#!/usr/bin/env python3
"""Epoch 3 Hardware-Aware & Fault-Tolerant Trainer for HashFormerV2.

Branches cleanly from trained Epoch 1/2 checkpoints (e.g. `HashFormerV2_6.7M_2L_SubLN_A5_Universal_Hard1.pt`)
OR trains upgraded SubLN presets (`23M_SubLN`, `2.1M_Zybo_SubLN`) from scratch with `--hard_from_step1`.

Combines all three hardware-aware components (independently toggleable for clean ablations):
  - Component 1: A5 (INT5) bit-flip minimization (`--lam_flip`) + exact `val==0` spatial sparsity
    push (`--lam_zero`) on `h_rec_in`, `act_in`, `ff_out`, `x` (EXCLUDING `q_proj`, `k_untied_proj`, `ao`!).
  - Component 2: Static chip variance & manufacturing defects (`--gain_sigma`, `--offset_sigma`, `--p_stuck`).
  - Component 3: Dynamic near-threshold (0.45V) & SEU bit-flips (`--a5_ber`, `--a5_encoding`,
    `--sram_ber`, `--mingru_ber`), with curriculum ramp `0 -> target`, clean-anchor microbatches
    (`--fault_prob`), and optional randomized fault severity (`--rand_severity`) for a flat basin!

Checkpoints are 100% state_dict-compatible with `train_v2_canonical.py` and `zybo_fpga_golden.py`.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from delta_ternary_bench import DATA_DIR, RESULTS_DIR, TEST_FILES
from eval_hw_fault_robustness import (
    build_stress_panel,
    eval_blocks_hw,
    get_suite_maps,
    load_blocks,
    measure_switching_energy,
)
from hw_fault_ops import ChipDefectCache, HWFaultConfig, forward_hw_aware
from train_v2_canonical import PRESETS as CANONICAL_PRESETS, HashFormerV2

EXTENDED_PRESETS = {
    **CANONICAL_PRESETS,
    "23M_SubLN": dict(d_model=512, n_layers=8, n_heads=12, d_ff=1152, key_bits=9, val_bits=16, parallel_sub=False, subln=True),
    "2.1M_Zybo_SubLN": dict(d_model=288, n_layers=2, n_heads=8, d_ff=720, key_bits=9, val_bits=16, parallel_sub=True, subln=True),
}


def make_step_fault_cfg(args, ramp: float, rng: np.random.Generator, micro_idx: int = 0, grad_accum: int = 4) -> tuple[HWFaultConfig, bool]:
    """Build per-microbatch (HWFaultConfig, apply_c1_hw_loss).

    When `--factored_schedule` is enabled (recommended for combined Epoch 3!):
      - First half of microbatches (`micro_idx < grad_accum // 2`): Clean 0-fault + Component 1
        (flip + exact val==0 sparsity) -> keeps clean bpb razor-sharp & toggle/val0 gains clean!
      - Next quarter: Component 2 (Static chip variance & stuck-at defects)
      - Final quarter: Component 3 (Dynamic near-threshold 0.45V & radiation SEUs; 25% of these
        also include light Static+Dynamic overlap so cross-fault interactions are covered!)
    """
    any_c2 = (args.gain_sigma > 0.0) or (args.offset_sigma > 0.0) or (args.p_stuck > 0.0)
    any_c3 = (args.a5_ber > 0.0) or (args.sram_ber > 0.0) or (args.mingru_ber > 0.0)
    use_c1 = (args.lam_flip > 0.0) or (args.lam_zero > 0.0)

    if (not any_c2 and not any_c3) or ramp <= 0.0:
        return HWFaultConfig(), use_c1

    sev = float(rng.uniform(0.35, 1.25)) if args.rand_severity else 1.0
    scale = ramp * sev
    enc = args.a5_encoding
    if enc == "mixed":
        enc = "gray5" if rng.random() < 0.65 else "tc5"

    if args.factored_schedule:
        n_clean = max(1, int(round(grad_accum * (1.0 - args.fault_prob))))
        if micro_idx < n_clean:
            return HWFaultConfig(), use_c1
        rem = grad_accum - n_clean
        slot = micro_idx - n_clean
        if any_c2 and any_c3:
            do_c2 = (rng.random() < 0.5) if rem == 1 else (slot < max(1, rem // 2))
            if do_c2:
                # Static chip variance & defects
                return HWFaultConfig(
                    gain_sigma=args.gain_sigma * scale,
                    gain_mode=args.gain_mode,
                    offset_sigma=args.offset_sigma * scale,
                    p_stuck=args.p_stuck * scale,
                    protect_hash_keys=args.protect_hash_keys,
                ), False
            else:
                # Dynamic near-threshold SEUs (+ 25% chance of mild simultaneous static overlap!)
                ov = 0.55 if rng.random() < 0.25 else 0.0
                return HWFaultConfig(
                    gain_sigma=args.gain_sigma * scale * ov,
                    gain_mode=args.gain_mode,
                    offset_sigma=args.offset_sigma * scale * ov,
                    p_stuck=args.p_stuck * scale * ov,
                    a5_ber=args.a5_ber * scale,
                    a5_encoding=enc,
                    sram_ber=args.sram_ber * scale,
                    mingru_ber=args.mingru_ber * scale,
                    mingru_propagate=False,
                    protect_hash_keys=args.protect_hash_keys,
                ), False
        # Only one of C2 or C3 active
        return HWFaultConfig(
            gain_sigma=args.gain_sigma * scale,
            gain_mode=args.gain_mode,
            offset_sigma=args.offset_sigma * scale,
            p_stuck=args.p_stuck * scale,
            a5_ber=args.a5_ber * scale,
            a5_encoding=enc,
            sram_ber=args.sram_ber * scale,
            mingru_ber=args.mingru_ber * scale,
            mingru_propagate=False,
            protect_hash_keys=args.protect_hash_keys,
        ), False

    if args.fault_prob < 1.0 and rng.random() > args.fault_prob:
        return HWFaultConfig(), use_c1

    return HWFaultConfig(
        gain_sigma=args.gain_sigma * scale,
        gain_mode=args.gain_mode,
        offset_sigma=args.offset_sigma * scale,
        p_stuck=args.p_stuck * scale,
        static_seed=None,
        a5_ber=args.a5_ber * scale,
        a5_encoding=enc,
        sram_ber=args.sram_ber * scale,
        mingru_ber=args.mingru_ber * scale,
        mingru_propagate=False,
        protect_hash_keys=args.protect_hash_keys,
    ), use_c1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="6.7M_2L_SubLN", choices=list(EXTENDED_PRESETS.keys()))
    ap.add_argument("--act_bits", type=int, default=5)
    ap.add_argument("--corpus", default=str(DATA_DIR / "_corpus_v2_real_22gb.bin"))
    ap.add_argument("--init_ckpt", default="")
    ap.add_argument("--hard_from_step1", action="store_true", help="Train from scratch with hs=1, L=1024, bal_w=0.10")
    ap.add_argument("--train_gb", type=float, default=0.25, help="GB of data (0.25 GB = 8,192 steps @ 32 KB/step)")
    ap.add_argument("--steps", type=int, default=0, help="Explicit step override (takes precedence over --train_gb if > 0)")
    ap.add_argument("--kb_per_step", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2.0e-4)
    ap.add_argument("--lr_min", type=float, default=4.0e-5)
    ap.add_argument("--bal_w", type=float, default=0.10)
    ap.add_argument("--ramp_frac", type=float, default=0.20, help="Fraction of steps to ramp faults from 0 -> target")
    ap.add_argument("--fault_prob", type=float, default=0.75, help="Fraction of microbatches with faults (rest are clean anchors)")
    ap.add_argument("--factored_schedule", action="store_true", help="Deterministic Clean+C1 / C2 Static / C3 Dynamic split across grad_accum microbatches")
    ap.add_argument("--clean_w", type=float, default=1.0, help="Relative loss weight on clean microbatches vs fault microbatches")
    ap.add_argument("--rand_severity", action="store_true", help="Randomize fault severity in [0.35x, 1.25x] per microbatch")

    # Component 1: A5 flip & exact val==0 sparsity
    ap.add_argument("--lam_flip", type=float, default=0.0)
    ap.add_argument("--lam_zero", type=float, default=0.0)

    # Component 2: Static variance & defects
    ap.add_argument("--gain_sigma", type=float, default=0.0)
    ap.add_argument("--gain_mode", default="row", choices=["row", "macro_k8"])
    ap.add_argument("--offset_sigma", type=float, default=0.0)
    ap.add_argument("--p_stuck", type=float, default=0.0)

    # Component 3: Dynamic near-threshold (0.45V) & radiation SEUs
    ap.add_argument("--a5_ber", type=float, default=0.0)
    ap.add_argument("--a5_encoding", default="gray5", choices=["gray5", "tc5", "sm5", "mixed"])
    ap.add_argument("--sram_ber", type=float, default=0.0)
    ap.add_argument("--mingru_ber", type=float, default=0.0)
    ap.add_argument("--protect_hash_keys", action="store_true")

    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--microbatch", type=int, default=0, help="Override L=1024 microbatch size (0 = auto by VRAM)")
    ap.add_argument("--no_ckpt", action="store_true", help="Disable activation checkpointing (1.7x faster for 2L models on 12 GB VRAM)")
    ap.add_argument("--quick_eval", action="store_true", help="Run 12-file stress panel + energy instead of full 29-file 16-blk")
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()

    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    tot_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    torch.cuda.set_per_process_memory_fraction(0.28 if tot_gb > 40 else 0.92)

    cfg = EXTENDED_PRESETS[args.preset]
    torch.manual_seed(args.seed)
    model = HashFormerV2(**cfg, act_bits=args.act_bits).cuda()

    ckpt_latest = RESULTS_DIR / f"{args.tag}_latest.pt"
    weights_final = RESULTS_DIR / f"{args.tag}.pt"
    total_steps = args.steps if args.steps > 0 else max(200, int((args.train_gb * 1024 * 1024) // args.kb_per_step))

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, fused=True)
    warmup_steps = min(400, max(50, total_steps // 15))
    eta_ratio = min(0.5, args.lr_min / max(args.lr, 1e-8))

    def _lr_lambda(s):
        if s < warmup_steps:
            return 0.1 + 0.9 * (s / max(1, warmup_steps))
        p = (s - warmup_steps) / max(1, total_steps - warmup_steps)
        return eta_ratio + 0.5 * (1.0 - eta_ratio) * (1.0 + math.cos(math.pi * min(1.0, p)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda)
    start_step = 1

    if ckpt_latest.exists():
        ck = torch.load(ckpt_latest, map_location="cuda", weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        start_step = ck["step"] + 1
        print(f"RESUMED from {ckpt_latest} at step {start_step}/{total_steps}", flush=True)
    elif args.init_ckpt:
        sd = torch.load(args.init_ckpt, map_location="cuda", weights_only=False)
        model.load_state_dict(sd["model"] if isinstance(sd, dict) and "model" in sd else sd, strict=True)
        print(f"Loaded init_ckpt={args.init_ckpt}", flush=True)

    raw_mm = np.memmap(args.corpus, dtype=np.uint8, mode="r")
    n_blocks = len(raw_mm) // 4096
    print(f"\n=== [{args.tag}] Preset={args.preset} | steps={total_steps:,} ({total_steps*args.kb_per_step/1024/1024:.3f} GB) ===", flush=True)
    print(
        f"    HW={model.hw_stats()} | lr={args.lr}->{args.lr_min} bal_w={args.bal_w} | "
        f"C1(flip={args.lam_flip}, zero={args.lam_zero}) "
        f"C2(gain={args.gain_sigma}, off={args.offset_sigma}, stuck={args.p_stuck}) "
        f"C3(a5={args.a5_ber}:{args.a5_encoding}, sram={args.sram_ber}, mg={args.mingru_ber}) "
        f"p_fault={args.fault_prob} rand_sev={args.rand_severity}",
        flush=True,
    )

    if args.microbatch > 0:
        bs = args.microbatch
    else:
        bs = 4 if tot_gb < 20 else (8 if tot_gb < 50 else 16)
    L = 1024
    grad_accum = max(1, (args.kb_per_step * 1024) // (bs * L))
    null_final = cfg["key_bits"] - 0.4
    tau_t = torch.tensor(0.25, device="cuda", dtype=torch.float32)
    null_t = torch.tensor(null_final, device="cuda", dtype=torch.float32)
    rng = np.random.default_rng(20261201 + args.seed * 997 + start_step)

    use_hw_loss = (args.lam_flip > 0.0) or (args.lam_zero > 0.0)
    ramp_steps = max(1, int(total_steps * args.ramp_frac))

    model.train()
    ema_ce = None
    t0 = time.perf_counter()

    for step in range(start_step, total_steps + 1):
        frac = (step - 1) / max(1, total_steps - 1)
        if args.init_ckpt:
            tau = 0.25 * ((0.10 / 0.25) ** frac)
            ramp = min(1.0, (step - 1) / ramp_steps)
        else:
            tau = 0.80 * ((0.25 / 0.80) ** frac)
            ramp = min(1.0, max(0.0, (step - 600) / max(1000.0, float(ramp_steps))))
        tau_t.fill_(tau)
        null_t.fill_(null_final)

        opt.zero_grad(set_to_none=True)
        ce_v = bal_v = fl_v = zl_v = 0.0

        for mi in range(grad_accum):
            blks = rng.integers(0, n_blocks, size=bs)
            offs = rng.integers(0, 4096 - L + 1, size=bs)
            raw_b = np.stack([raw_mm[b * 4096 + o : b * 4096 + o + L] for b, o in zip(blks, offs)])
            x_in = np.empty((bs, L), dtype=np.int64)
            x_in[:, 0] = 256
            x_in[:, 1:] = raw_b[:, :-1]
            xt = torch.from_numpy(x_in).cuda(non_blocking=True)
            yt = torch.from_numpy(raw_b.astype(np.int64)).cuda(non_blocking=True)

            fcfg, do_c1 = make_step_fault_cfg(args, ramp, rng, micro_idx=mi, grad_accum=grad_accum)
            mb_w = args.clean_w if (not fcfg.any_fault_active()) else 1.0
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits, bal, fl, zl, _ = forward_hw_aware(
                    model, xt, fcfg, chip=None,
                    tau=tau_t, null_thresh=null_t, hard_keys=True, hard_select=True,
                    exact_sram=False, use_ckpt=(not args.no_ckpt), compute_hw_loss=do_c1,
                )
                ce_bpb = F.cross_entropy(logits.reshape(-1, 256), yt.reshape(-1)) / math.log(2.0)
                c1_term = (ramp * args.lam_flip * fl + ramp * args.lam_zero * zl) if do_c1 else 0.0
                loss = mb_w * (ce_bpb + args.bal_w * bal + c1_term) / grad_accum
            loss.backward()
            ce_v += ce_bpb.item() / grad_accum
            bal_v += bal.item() / grad_accum
            fl_v += fl.item() / grad_accum
            zl_v += zl.item() / grad_accum

        if math.isfinite(ce_v) and ce_v < 15.0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            opt.step()
        sched.step()
        ema_ce = ce_v if ema_ce is None else 0.96 * ema_ce + 0.04 * ce_v

        if step % 250 == 0 or step == total_steps:
            el = time.perf_counter() - t0
            sps = (step - start_step + 1) / max(1e-3, el)
            eta_m = (total_steps - step) / max(1e-3, sps) / 60.0
            print(
                f"  [{args.tag}] {step:6d}/{total_steps} | ramp={ramp:.2f} | ema={ema_ce:.4f} bal={bal_v:.3f} "
                f"fl={fl_v:.3f} zl={zl_v:.3f} | {sps:.2f} step/s | ETA {eta_m:.1f}m",
                flush=True,
            )
        if step % 2500 == 0 or step == total_steps:
            torch.save(
                {
                    "step": step,
                    "model": model.state_dict(),
                    "opt": opt.state_dict(),
                    "sched": sched.state_dict(),
                    "cfg": cfg,
                    "act_bits": args.act_bits,
                    "args": vars(args),
                },
                ckpt_latest,
            )

    torch.save(model.state_dict(), weights_final)
    print(f"Saved final weights -> {weights_final} ({time.perf_counter()-t0:.1f}s)", flush=True)

    # End-of-run verification: Clean AC + Key Stress Probes + Switching Energy
    suites = get_suite_maps()
    stress_blocks = build_stress_panel(suites, n_blocks=4)
    clean_args = {k: (Path(v).name if k in ("corpus", "init_ckpt") and isinstance(v, str) and v else v) for k, v in vars(args).items()}
    summary: dict = {
        "tag": args.tag,
        "preset": args.preset,
        "args": clean_args,
        "hw_stats": model.hw_stats(),
        "train_elapsed_sec": round(time.perf_counter() - t0, 1),
    }

    if not args.quick_eval:
        for sname in ("silesia12", "modern7", "orig10"):
            if suites[sname]:
                blks = load_blocks(suites[sname], n_blocks=16)
                summary[sname] = eval_blocks_hw(model, blks, HWFaultConfig(), batch_size=4)
        print(
            f"==> [{args.tag}] FULL 29-FILE CLEAN: "
            f"Sil={summary['silesia12']['mean_bpb']:.4f} (buk={summary['silesia12']['avg_buckets']}) | "
            f"Mod={summary['modern7']['mean_bpb']:.4f} (buk={summary['modern7']['avg_buckets']}) | "
            f"Orig10={summary['orig10']['mean_bpb']:.4f} (buk={summary['orig10']['avg_buckets']})",
            flush=True,
        )

    # Quick diagnostic stress panel (clean + gain15% + stuck1% + a5_gray3e-3 + a5_tc3e-3 + combined 0.45V)
    probes = {}
    probes["clean_panel"] = eval_blocks_hw(model, stress_blocks, HWFaultConfig(), batch_size=4)
    for pname, fcfg in [
        ("gain_15pct", HWFaultConfig(gain_sigma=0.15, gain_mode="row", static_seed=1000)),
        ("stuck_1pct", HWFaultConfig(p_stuck=0.01, static_seed=3000)),
        ("a5_gray5_3e-3", HWFaultConfig(a5_ber=3e-3, a5_encoding="gray5")),
        ("a5_tc5_3e-3", HWFaultConfig(a5_ber=3e-3, a5_encoding="tc5")),
        ("a5_sm5_3e-3", HWFaultConfig(a5_ber=3e-3, a5_encoding="sm5")),
        ("sram_1e-2", HWFaultConfig(sram_ber=1e-2)),
        ("mingru_1e-3", HWFaultConfig(mingru_ber=1e-3, a5_encoding="gray5", mingru_propagate=True)),
        ("combined_045v", HWFaultConfig(
            gain_sigma=0.10, gain_mode="row", offset_sigma=0.03, p_stuck=0.005, static_seed=7000,
            a5_ber=1e-3, a5_encoding="gray5", sram_ber=5e-3, mingru_ber=1e-3, mingru_propagate=True,
        )),
    ]:
        chip = ChipDefectCache(model, fcfg) if fcfg.static_seed is not None else None
        probes[pname] = eval_blocks_hw(model, stress_blocks, fcfg, chip=chip, batch_size=8, dyn_seed=9000)

    energy = measure_switching_energy(model, suites)
    summary["quick_probes"] = {
        k: {"mean_bpb": v["mean_bpb"], "mean_ce_bpb": v["mean_ce_bpb"], "avg_buckets": v["avg_buckets"]}
        for k, v in probes.items()
    }
    summary["switching_energy"] = energy["summary"]

    print(
        f"==> [{args.tag}] PROBES: clean={probes['clean_panel']['mean_bpb']:.4f} | "
        f"gain15={probes['gain_15pct']['mean_bpb']:.4f} | stuck1%={probes['stuck_1pct']['mean_bpb']:.4f} | "
        f"gray3e-3={probes['a5_gray5_3e-3']['mean_bpb']:.4f} | tc3e-3={probes['a5_tc5_3e-3']['mean_bpb']:.4f} | "
        f"sm3e-3={probes['a5_sm5_3e-3']['mean_bpb']:.4f} | mg1e-3={probes['mingru_1e-3']['mean_bpb']:.4f} | "
        f"comb045v={probes['combined_045v']['mean_bpb']:.4f} | "
        f"TC5={energy['summary']['weighted_reg_tc5']:.3f} Gray5={energy['summary']['weighted_reg_gray5']:.3f} "
        f"val0={energy['summary']['weighted_reg_val0_pct']:.1f}%",
        flush=True,
    )

    out_json = RESULTS_DIR / f"{args.tag}_results.json"
    out_json.write_text(json.dumps(summary, indent=2))
    print(f"Saved summary -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
