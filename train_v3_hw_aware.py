#!/usr/bin/env python3
"""Epoch 3 Hardware-Aware & Fault-Tolerant Trainer for HashFormerV3 (W1.58 x A4 + ReLU^2).

Implements the finalized 2-Stage Factored Schedule verified on HashFormerV2, natively adapted to
HashFormerV3 (`L=512`, `A4 INT4 [-7,+7]`, `ReLU^2 + SubLN`, `2L_RecThenPar`, `100% Tied Keys`,
`4-Way LRU Copy4H`, `BigramEmb`):
  - Stage 3a (Basin Shaping, default 8,192 steps = 0.25 GB @ L=512, bs=16, ga=4 -> 32 KB/step):
      50% Clean+C1 (clean_w=1.6) / 25% C2 Static / 25% C3 Dynamic SEUs (+ 25% simultaneous overlap)
  - Stage 3b (Low-Overhead Polish, --stage3b, default 2,500 steps = 0.076 GB):
      75% Clean+C1 / 25% alternating C2/C3 maintenance -> < +0.02 bpb clean overhead!

Checkpoints are 100% state_dict-compatible with `train_v3_canonical.py` (including embedded `cfg`!).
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

from delta_ternary_bench import DATA_DIR, RESULTS_DIR
from eval_hw_fault_robustness import build_stress_panel, get_suite_maps, load_blocks
from eval_hw_fault_robustness_v3 import (
    eval_blocks_hw_v3,
    load_v3_model,
    measure_switching_energy_v3,
)
from hw_fault_ops_v3 import ChipDefectCacheV3, HWFaultConfigV3, forward_hw_aware_v3
from train_v3_canonical import PRESETS_V3, HashFormerV3, compute_copy_lru


def make_step_fault_cfg_v3(
    args,
    ramp: float,
    rng: np.random.Generator,
    micro_idx: int,
    grad_accum: int,
) -> tuple[HWFaultConfigV3, bool]:
    any_c2 = (args.gain_sigma > 0.0) or (args.offset_sigma > 0.0) or (args.p_stuck > 0.0)
    any_c3 = (args.act_ber > 0.0) or (args.sram_ber > 0.0) or (args.copy_sram_ber > 0.0) or (args.mingru_ber > 0.0)
    use_c1 = (args.lam_flip > 0.0) or (args.lam_zero > 0.0)

    if (not any_c2 and not any_c3) or ramp <= 0.0:
        return HWFaultConfigV3(), use_c1

    sev = float(rng.uniform(0.35, 1.25)) if args.rand_severity else 1.0
    scale = ramp * sev

    enc = args.act_encoding
    if enc == "mixed":
        r = rng.random()
        enc = "sm" if r < 0.40 else ("gray" if r < 0.80 else "tc")

    n_clean = max(1, int(round(grad_accum * (1.0 - args.fault_prob))))
    if micro_idx < n_clean:
        return HWFaultConfigV3(), use_c1

    rem = grad_accum - n_clean
    slot = micro_idx - n_clean
    if any_c2 and any_c3:
        do_c2 = (rng.random() < 0.5) if rem == 1 else (slot < max(1, rem // 2))
        if do_c2:
            return HWFaultConfigV3(
                gain_sigma=args.gain_sigma * scale,
                gain_mode=args.gain_mode,
                offset_sigma=args.offset_sigma * scale,
                p_stuck=args.p_stuck * scale,
                protect_hash_keys=args.protect_hash_keys,
            ), False
        ov = 0.55 if rng.random() < 0.25 else 0.0
        return HWFaultConfigV3(
            gain_sigma=args.gain_sigma * scale * ov,
            gain_mode=args.gain_mode,
            offset_sigma=args.offset_sigma * scale * ov,
            p_stuck=args.p_stuck * scale * ov,
            act_ber=args.act_ber * scale,
            act_encoding=enc,
            sram_ber=args.sram_ber * scale,
            copy_sram_ber=args.copy_sram_ber * scale,
            mingru_ber=args.mingru_ber * scale,
            mingru_propagate=False,
            protect_hash_keys=args.protect_hash_keys,
        ), False

    return HWFaultConfigV3(
        gain_sigma=args.gain_sigma * scale,
        gain_mode=args.gain_mode,
        offset_sigma=args.offset_sigma * scale,
        p_stuck=args.p_stuck * scale,
        act_ber=args.act_ber * scale,
        act_encoding=enc,
        sram_ber=args.sram_ber * scale,
        copy_sram_ber=args.copy_sram_ber * scale,
        mingru_ber=args.mingru_ber * scale,
        mingru_propagate=False,
        protect_hash_keys=args.protect_hash_keys,
    ), False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init_ckpt", required=True, help="Trained HashFormerV3 checkpoint (.pt)")
    ap.add_argument("--preset", default="", help="Fallback preset if ckpt lacks embedded `cfg`")
    ap.add_argument("--corpus", default=str(DATA_DIR / "_corpus_v2_real_22gb.bin"))
    ap.add_argument("--stage3b", action="store_true", help="Apply Stage 3b Low-Overhead Polish defaults")
    ap.add_argument("--steps", type=int, default=0, help="Override steps (default: 8192 for 3a, 2500 for 3b)")
    ap.add_argument("--seq_len", type=int, default=512, help="Winning V3 sequence length (L=512)")
    ap.add_argument("--bs", type=int, default=16, help="Microbatch size (bs=16 x L=512 x ga=4 = 32 KB/step)")
    ap.add_argument("--ga", type=int, default=4, help="Grad accum microbatches (4 -> clean 50/25/25 or 75/25 split)")
    ap.add_argument("--lr", type=float, default=0.0)
    ap.add_argument("--lr_min", type=float, default=0.0)
    ap.add_argument("--bal_w", type=float, default=0.10)
    ap.add_argument("--ramp_frac", type=float, default=-1.0)
    ap.add_argument("--fault_prob", type=float, default=-1.0)
    ap.add_argument("--clean_w", type=float, default=1.6)
    ap.add_argument("--rand_severity", action="store_true", default=True)

    # Component 1
    ap.add_argument("--lam_flip", type=float, default=-1.0)
    ap.add_argument("--lam_zero", type=float, default=-1.0)
    # Component 2
    ap.add_argument("--gain_sigma", type=float, default=-1.0)
    ap.add_argument("--gain_mode", default="row", choices=["row", "macro_k8"])
    ap.add_argument("--offset_sigma", type=float, default=-1.0)
    ap.add_argument("--p_stuck", type=float, default=-1.0)
    # Component 3
    ap.add_argument("--act_ber", type=float, default=-1.0)
    ap.add_argument("--act_encoding", default="mixed", choices=["mixed", "sm", "gray", "tc"])
    ap.add_argument("--sram_ber", type=float, default=0.015)
    ap.add_argument("--copy_sram_ber", type=float, default=0.010)
    ap.add_argument("--mingru_ber", type=float, default=-1.0)
    ap.add_argument("--protect_hash_keys", action="store_true")

    ap.add_argument("--use_ckpt", action="store_true", help="Enable activation checkpointing (needed for 23M_4L on 12 GB)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--quick_eval", action="store_true")
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()

    # Fill verified 2-stage defaults if not explicitly overridden
    if args.stage3b:
        if args.steps <= 0: args.steps = 2500
        if args.lr <= 0: args.lr = 8.0e-5
        if args.lr_min <= 0: args.lr_min = 1.0e-5
        if args.ramp_frac < 0: args.ramp_frac = 0.05
        if args.fault_prob < 0: args.fault_prob = 0.25
        if args.lam_flip < 0: args.lam_flip = 0.16
        if args.lam_zero < 0: args.lam_zero = 0.14
        if args.gain_sigma < 0: args.gain_sigma = 0.10
        if args.offset_sigma < 0: args.offset_sigma = 0.03
        if args.p_stuck < 0: args.p_stuck = 0.006
        if args.act_ber < 0: args.act_ber = 0.0015
        if args.mingru_ber < 0: args.mingru_ber = 0.0003
    else:
        if args.steps <= 0: args.steps = 8192
        if args.lr <= 0: args.lr = 2.0e-4
        if args.lr_min <= 0: args.lr_min = 4.0e-5
        if args.ramp_frac < 0: args.ramp_frac = 0.15
        if args.fault_prob < 0: args.fault_prob = 0.50
        if args.lam_flip < 0: args.lam_flip = 0.30
        if args.lam_zero < 0: args.lam_zero = 0.25
        if args.gain_sigma < 0: args.gain_sigma = 0.13
        if args.offset_sigma < 0: args.offset_sigma = 0.035
        if args.p_stuck < 0: args.p_stuck = 0.008
        if args.act_ber < 0: args.act_ber = 0.0022
        if args.mingru_ber < 0: args.mingru_ber = 0.0005

    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    tot_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    torch.cuda.set_per_process_memory_fraction(0.28 if tot_gb > 40 else 0.92)
    torch.manual_seed(args.seed)

    model = load_v3_model(args.init_ckpt, preset=args.preset, device="cuda")
    ckpt_latest = RESULTS_DIR / f"{args.tag}_latest.pt"
    weights_final = RESULTS_DIR / f"{args.tag}.pt"
    total_steps = args.steps

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01, fused=True)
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

    raw_mm = np.memmap(args.corpus, dtype=np.uint8, mode="r")
    n_corp = len(raw_mm)
    L = args.seq_len
    bytes_per_step = args.bs * args.ga * L
    print(f"\n=== [{args.tag}] V3 A{model.act_bits} {model.ffn_type} | steps={total_steps:,} ({total_steps*bytes_per_step/1e9:.3f} GB, L={L}, bs={args.bs}, ga={args.ga}) ===", flush=True)
    print(
        f"    HW={model.hw_stats()} | stage={'3b' if args.stage3b else '3a'} lr={args.lr}->{args.lr_min} "
        f"C1(flip={args.lam_flip}, zero={args.lam_zero}) C2(gain={args.gain_sigma}, off={args.offset_sigma}, stuck={args.p_stuck}) "
        f"C3(act={args.act_ber}:{args.act_encoding}, sram={args.sram_ber}, copy={args.copy_sram_ber}, mg={args.mingru_ber}) p_fault={args.fault_prob}",
        flush=True,
    )

    null_final = float(model.key_bits) - 0.4
    tau_t = torch.tensor(0.25, device="cuda", dtype=torch.float32)
    null_t = torch.tensor(null_final, device="cuda", dtype=torch.float32)
    rng = np.random.default_rng(20261202 + args.seed * 997 + start_step)
    ramp_steps = max(1, int(total_steps * args.ramp_frac))

    model.train()
    ema_ce = None
    t0 = time.perf_counter()

    for step in range(start_step, total_steps + 1):
        frac = (step - 1) / max(1, total_steps - 1)
        tau = 0.25 * ((0.10 / 0.25) ** frac)
        ramp = min(1.0, (step - 1) / ramp_steps)
        tau_t.fill_(tau)
        null_t.fill_(null_final)

        opt.zero_grad(set_to_none=True)
        ce_v = bal_v = fl_v = zl_v = 0.0

        for mi in range(args.ga):
            starts = rng.integers(0, (n_corp - L - 4096) // 4096, size=args.bs) * 4096
            raw_b = np.stack([raw_mm[s : s + L] for s in starts], axis=0)
            x_in = np.empty((args.bs, L), dtype=np.int64)
            x_in[:, 0] = 256
            x_in[:, 1:] = raw_b[:, :-1]
            xt = torch.from_numpy(x_in).cuda(non_blocking=True)
            yt = torch.from_numpy(raw_b.astype(np.int64)).cuda(non_blocking=True)
            c_pre = compute_copy_lru(xt, model.copy_ngrams, model.copy_key_bits, model.copy_ways)

            fcfg, do_c1 = make_step_fault_cfg_v3(args, ramp, rng, micro_idx=mi, grad_accum=args.ga)
            mb_w = args.clean_w if (not fcfg.any_fault_active()) else 1.0
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits, bal, fl, zl, _ = forward_hw_aware_v3(
                    model, xt, fcfg, chip=None,
                    tau=tau_t, null_thresh=null_t, hard_select=True,
                    exact_sram=False, use_ckpt=args.use_ckpt,
                    compute_hw_loss=do_c1, copy_precomp=c_pre,
                )
                ce_bpb = F.cross_entropy(logits.float().reshape(-1, 256), yt.reshape(-1)) / math.log(2.0)
                c1_term = (ramp * args.lam_flip * fl + ramp * args.lam_zero * zl) if do_c1 else 0.0
                loss = mb_w * (ce_bpb + args.bal_w * bal + c1_term) / args.ga
            loss.backward()
            ce_v += ce_bpb.item() / args.ga
            bal_v += bal.item() / args.ga
            fl_v += fl.item() / args.ga
            zl_v += zl.item() / args.ga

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
                {"step": step, "model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "cfg": model.cfg},
                ckpt_latest,
            )

    torch.save({"model": model.state_dict(), "cfg": model.cfg, "hw_stats": model.hw_stats()}, weights_final)
    print(f"Saved final V3 weights -> {weights_final} ({time.perf_counter()-t0:.1f}s)", flush=True)

    suites = get_suite_maps()
    stress_blocks = build_stress_panel(suites, n_blocks=4)
    clean_args = {k: (Path(v).name if k in ("corpus", "init_ckpt") and isinstance(v, str) and v else v) for k, v in vars(args).items()}
    summary: dict = {
        "tag": args.tag,
        "cfg": model.cfg,
        "args": clean_args,
        "hw_stats": model.hw_stats(),
        "train_elapsed_sec": round(time.perf_counter() - t0, 1),
    }

    if not args.quick_eval:
        for sname in ("silesia12", "modern7", "orig10"):
            if suites[sname]:
                blks = load_blocks(suites[sname], n_blocks=16)
                summary[sname] = eval_blocks_hw_v3(model, blks, HWFaultConfigV3(), batch_size=8)
        print(
            f"==> [{args.tag}] FULL 29-FILE CLEAN: "
            f"Sil={summary['silesia12']['mean_bpb']:.4f} (buk={summary['silesia12']['avg_buckets']}, ffn0={summary['silesia12']['avg_ffn_zero_pct']}%) | "
            f"Mod={summary['modern7']['mean_bpb']:.4f} | Orig10={summary['orig10']['mean_bpb']:.4f}",
            flush=True,
        )

    ab = model.act_bits
    copy_cache: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    probes = {"clean_panel": eval_blocks_hw_v3(model, stress_blocks, HWFaultConfigV3(), batch_size=8, copy_cache=copy_cache)}
    for pname, fcfg in [
        ("gain_15pct", HWFaultConfigV3(gain_sigma=0.15, gain_mode="row", static_seed=1000)),
        ("stuck_1pct", HWFaultConfigV3(p_stuck=0.01, static_seed=3000)),
        (f"a{ab}_gray_3e-3", HWFaultConfigV3(act_ber=3e-3, act_encoding=f"gray{ab}")),
        (f"a{ab}_sm_3e-3", HWFaultConfigV3(act_ber=3e-3, act_encoding=f"sm{ab}")),
        ("sram_1e-2", HWFaultConfigV3(sram_ber=1e-2)),
        ("copy_sram_1e-2", HWFaultConfigV3(copy_sram_ber=1e-2)),
        ("mingru_1e-3", HWFaultConfigV3(mingru_ber=1e-3, act_encoding=f"gray{ab}", mingru_propagate=True)),
        ("combined_045v_sm", HWFaultConfigV3(
            gain_sigma=0.10, gain_mode="row", offset_sigma=0.03, p_stuck=0.005, static_seed=7000,
            act_ber=1e-3, act_encoding=f"sm{ab}", sram_ber=5e-3, copy_sram_ber=5e-3,
            mingru_ber=1e-3, mingru_propagate=True,
        )),
    ]:
        chip = ChipDefectCacheV3(model, fcfg) if fcfg.static_seed is not None else None
        probes[pname] = eval_blocks_hw_v3(model, stress_blocks, fcfg, chip=chip, batch_size=8, dyn_seed=9000, copy_cache=copy_cache)

    energy = measure_switching_energy_v3(model, suites)
    summary["quick_probes"] = {
        k: {"mean_bpb": v["mean_bpb"], "mean_ce_bpb": v["mean_ce_bpb"], "avg_buckets": v["avg_buckets"]}
        for k, v in probes.items()
    }
    summary["switching_energy"] = energy["summary"]
    out_json = RESULTS_DIR / f"{args.tag}_results.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Saved V3 summary -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
