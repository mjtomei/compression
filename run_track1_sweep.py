#!/usr/bin/env python3
"""Track 1 Controlled Rate-Distortion Study Across W1.58, FP8, and BF16.

Directly tests the core scientific hypothesis on 6.7M_2L_SubLN (HardFromStep1, L=1024, 4-domain pilot):
  - Baseline: lam_rate = 0.0
  - Regime A (Naive Rate Only):    L_task + lam * R_cond(W)
  - Regime B (Pinned Marginal):    L_task + lam * R_cond(W) + lam_pin * relu(H_target - H_0(W))^2
  - Regime C (Active Anti-Sparsity / Mutual-Information Maximization):
                                   L_task + lam * (R_cond(W) - beta * H_0(W))
    (for beta=1.0, R_cond - H_0 = -I(W_i; W_ctx): explicitly rewards conditional predictability
     while punishing sparsity and marginal-entropy collapse!)

Logs all 5 mandatory decoupled metrics + exact O(1) 1-Slot 4 KB AC eval + buckets/512 after every arm.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F

from delta_ternary_bench import DATA_DIR, RESULTS_DIR
from weight_structure_lib import (
    FormatWeightRateModel,
    HashFormerV2Fmt,
    PRESETS,
    calibrate_rate_model,
    eval_suite_ac_fmt,
    evaluate_weight_compressibility,
)

DOMAINS_TRAIN = [
    DATA_DIR / "domains_v2" / "01_fineweb_edu.bin",
    DATA_DIR / "domains_v2" / "03_code_multilang.bin",
    DATA_DIR / "domains_v2" / "08_sqlite_multi.bin",
    DATA_DIR / "domains_v2" / "11_images_highres.bin",
]

EVAL_4DOMAIN: Dict[str, Path] = {
    "prose_dickens": DATA_DIR / "bench_v2" / "silesia" / "dickens",
    "code_src":      DATA_DIR / "source_code.txt",
    "sqlite_db":     DATA_DIR / "sqlite_db.bin",
    "highres_img":   DATA_DIR / "bench_v2" / "heldout_highres_img.bin",
}


class FourDomainSampler:
    """Deterministic uniform 4-domain batch sampler (25% per domain, L=1024)."""

    def __init__(self, paths: List[Path], seed: int = 20261201):
        self.mms = [np.memmap(p, dtype=np.uint8, mode="r") for p in paths]
        self.n_blocks = [len(mm) // 4096 for mm in self.mms]
        self.seed = seed

    def make_rng(self) -> np.random.Generator:
        return np.random.default_rng(self.seed)

    def sample_batch(self, rng: np.random.Generator, bs: int, L: int = 1024):
        assert bs % len(self.mms) == 0
        per_d = bs // len(self.mms)
        chunks = []
        for mm, nb in zip(self.mms, self.n_blocks):
            blks = rng.integers(0, nb, size=per_d)
            offs = rng.integers(0, 4096 - L + 1, size=per_d)
            for b, o in zip(blks, offs):
                chunks.append(mm[b * 4096 + o : b * 4096 + o + L])
        raw_b = np.stack(chunks, axis=0)  # (bs, L) uint8
        x_in = np.empty((bs, L), dtype=np.int64)
        x_in[:, 0] = 256
        x_in[:, 1:] = raw_b[:, :-1]
        return x_in, raw_b.astype(np.int64)


def run_single_arm(
    arm_cfg: dict,
    fmt: str,
    preset_name: str,
    steps: int,
    sampler: FourDomainSampler,
    act_bits: int,
    lr: float = 1.2e-3,
    bs: int = 32,
    kb_per_step: int = 32,
    use_compile: bool = True,
    save_ckpt: bool = False,
    out_tag_prefix: str = "track1",
) -> dict:
    name = arm_cfg["name"]
    regime = arm_cfg["regime"]  # baseline | A | B | C
    lam_rate = float(arm_cfg.get("lam_rate", 0.0))
    beta = float(arm_cfg.get("beta", 0.0))
    h_target = float(arm_cfg.get("h_target", 0.0))
    lam_pin = float(arm_cfg.get("lam_pin", 20.0))
    soft_temp = float(arm_cfg.get("soft_temp", 0.15))
    rate_hidden = int(arm_cfg.get("rate_hidden", 16))
    seed = int(arm_cfg.get("seed", 42))

    print(
        f"\n====================================================================\n"
        f"[{out_tag_prefix}/{fmt}] Arm={name} | regime={regime} lam={lam_rate} beta={beta} "
        f"h_target={h_target} steps={steps} preset={preset_name} act_bits={act_bits}\n"
        f"====================================================================",
        flush=True,
    )

    torch.manual_seed(seed)
    np.random.seed(seed)
    cfg = PRESETS[preset_name]
    model = HashFormerV2Fmt(**cfg, fmt=fmt, act_bits=act_bits).cuda()
    rate_model = FormatWeightRateModel(fmt=fmt, hidden=rate_hidden, soft_temp=soft_temp).cuda()
    target_mods = model.target_linear_modules(include_hash_keys=False)

    train_model = torch.compile(model, dynamic=False) if use_compile else model
    # Compile causal 2D net for fast rate sweeps
    if use_compile:
        rate_model.net = torch.compile(rate_model.net, dynamic=True)

    opt_m = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01, fused=True)
    opt_phi = torch.optim.AdamW(rate_model.net.parameters(), lr=5e-3, weight_decay=0.0)
    opt_psi = (
        torch.optim.AdamW(rate_model.marg.parameters(), lr=2e-2, weight_decay=0.0)
        if rate_model.marg is not None
        else None
    )

    warmup = min(150, steps // 10)

    def _lr_lam(s: int) -> float:
        if s < warmup:
            return 0.1 + 0.9 * (s / max(1, warmup))
        p = (s - warmup) / max(1, steps - warmup)
        return 0.08 + 0.46 * (1.0 + math.cos(math.pi * min(1.0, p)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt_m, _lr_lam)

    L = 1024
    grad_accum = max(1, (kb_per_step * 1024) // (bs * L))
    null_final = cfg["key_bits"] - 0.4
    tau_t = torch.tensor(0.80, device="cuda", dtype=torch.float32)
    null_t = torch.tensor(null_final, device="cuda", dtype=torch.float32)

    rng = sampler.make_rng()
    model.train()
    rate_model.train()

    # Pre-warm marginal estimator on initial weights for FP8/BF16 so H_0 starts calibrated
    if opt_psi is not None and lam_rate > 0.0:
        for _ in range(30):
            opt_psi.zero_grad(set_to_none=True)
            h_fit = rate_model.compute_marginal_fit_loss(target_mods)
            h_fit.backward()
            opt_psi.step()

    t0 = time.perf_counter()
    ema_ce = None
    last_r = last_h0 = last_z = 0.0
    reg_warmup_start = 80
    reg_warmup_end = 260

    for step in range(1, steps + 1):
        frac = (step - 1) / max(1, steps - 1)
        tau = 0.80 * ((0.25 / 0.80) ** frac)
        tau_t.fill_(tau)

        opt_m.zero_grad(set_to_none=True)
        ce_v = bal_v = 0.0
        for _ in range(grad_accum):
            x_in, y_raw = sampler.sample_batch(rng, bs=bs, L=L)
            xt = torch.from_numpy(x_in).cuda(non_blocking=True)
            yt = torch.from_numpy(y_raw).cuda(non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits, bal, _ = train_model(
                    xt, tau=tau_t, null_thresh=null_t, hard_keys=True, hard_select=True, use_ckpt=False
                )
                ce_bpb = F.cross_entropy(logits.reshape(-1, 256), yt.reshape(-1)) / math.log(2.0)
                loss = (ce_bpb + 0.10 * bal) / grad_accum
            loss.backward()
            ce_v += float(ce_bpb.item()) / grad_accum
            bal_v += float(bal.item()) / grad_accum

        # Weight-compressibility regularization step (Regimes A, B, C)
        if lam_rate > 0.0:
            # Warmup q_phi on detached weights during steps 1..reg_warmup_start, then joint!
            if opt_psi is not None and (step % 2 == 1 or step <= reg_warmup_start):
                opt_psi.zero_grad(set_to_none=True)
                h_fit = rate_model.compute_marginal_fit_loss(target_mods)
                h_fit.backward()
                torch.nn.utils.clip_grad_norm_(rate_model.marg.parameters(), 2.0)
                opt_psi.step()

            if step <= reg_warmup_start:
                if step % 2 == 0:
                    opt_phi.zero_grad(set_to_none=True)
                    r_e, h0_e, z_e = rate_model.compute_losses(target_mods, update_entropy_model=True)
                    r_e.backward()
                    torch.nn.utils.clip_grad_norm_(rate_model.net.parameters(), 1.0)
                    opt_phi.step()
                    last_r, last_h0, last_z = float(r_e.item()), float(h0_e.item()), float(z_e.item())
            else:
                ramp = min(1.0, (step - reg_warmup_start) / float(max(1, reg_warmup_end - reg_warmup_start)))
                lam_eff = lam_rate * ramp
                opt_phi.zero_grad(set_to_none=True)
                r_cond, h0, z_frac = rate_model.compute_joint_losses(target_mods)
                if regime == "A":
                    reg_loss = lam_eff * r_cond
                elif regime == "B":
                    pin_pen = F.relu(h_target - h0).pow(2)
                    reg_loss = lam_eff * r_cond + (lam_pin * ramp) * pin_pen
                elif regime == "C":
                    # Reward conditional compressibility while actively punishing marginal collapse / sparsity!
                    reg_loss = lam_eff * (r_cond - beta * h0)
                else:
                    raise ValueError(f"Unknown regime={regime}")
                reg_loss.backward()
                # Step q_phi (note: its grad came from lam_eff * r_cond -> scale invariant with AdamW!)
                torch.nn.utils.clip_grad_norm_(rate_model.net.parameters(), 1.0)
                opt_phi.step()
                last_r, last_h0, last_z = float(r_cond.item()), float(h0.item()), float(z_frac.item())

        if math.isfinite(ce_v) and ce_v < 15.0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            opt_m.step()
        sched.step()
        ema_ce = ce_v if ema_ce is None else (0.95 * ema_ce + 0.05 * ce_v)

        if step % 200 == 0 or step == steps:
            el = time.perf_counter() - t0
            sps = step / max(1e-3, el)
            print(
                f"  [{name:22s}] {step:5d}/{steps} | ema={ema_ce:.4f} bal={bal_v:.3f} | "
                f"R={last_r:.3f} H0={last_h0:.3f} z={last_z*100:.1f}% | {sps:.2f} st/s ({el/60:.1f}m)",
                flush=True,
            )

    train_sec = time.perf_counter() - t0

    # 1. Exact O(1) 1-Slot 4 KB AC Evaluation on 4 held-out domains
    ev_ac = eval_suite_ac_fmt(model, EVAL_4DOMAIN, n_blocks=16)

    # 2. Freshly calibrate a clean uncompiled FP32 rate_model on the final frozen quantized weights
    #    (apples-to-apples for EVERY arm, including lam=0 baseline!)
    cal_rm = FormatWeightRateModel(fmt=fmt, hidden=rate_hidden, soft_temp=soft_temp).cuda()
    # Warm-start from trained rate_model if regularized (keeping identical capacity!)
    if lam_rate > 0.0:
        # Unwrap compiled state_dict keys if needed
        src_sd = rate_model.state_dict()
        clean_sd = {k.replace("_orig_mod.", ""): v for k, v in src_sd.items()}
        cal_rm.load_state_dict(clean_sd, strict=True)
    cal_r = calibrate_rate_model(model, cal_rm, steps=120, lr=8e-3)

    # 3. Complete 5-metric decoupled weight-compressibility & permutation-null & CSE audit
    w_audit = evaluate_weight_compressibility(
        model, fmt=fmt, rate_model=cal_rm, include_hash_keys=False, run_cse=(fmt == "w158")
    )

    if save_ckpt:
        ckpt_path = RESULTS_DIR / f"_ckpt_{out_tag_prefix}_{fmt}_{name}.pt"
        torch.save(
            {"model": model.state_dict(), "rate_model": cal_rm.state_dict(), "arm_cfg": arm_cfg},
            ckpt_path,
        )

    res = {
        "arm": arm_cfg,
        "fmt": fmt,
        "preset": preset_name,
        "act_bits": act_bits,
        "steps": steps,
        "train_sec": round(train_sec, 1),
        "final_ema_ce": round(float(ema_ce), 4),
        "calibrated_r_cond": round(cal_r, 4),
        "eval_4domain_ac": ev_ac,
        "weight_audit": w_audit,
    }

    h0_ex = w_audit["entropy"]["H0_bpw"]
    z_ex = w_audit["entropy"]["zero_pct"]
    best_bpw = w_audit["best_lossless_bpw"]
    d_struct = w_audit["structural_gain"]["delta_struct_best_bpw"]
    d_perm_n = w_audit["permutation_null"].get("delta_perm_neural_2d_ac", 0.0)
    d_perm_z = w_audit["permutation_null"].get("delta_perm_zstd19", 0.0)
    cse_str = ""
    if fmt == "w158" and "k8" in w_audit["cse"]:
        c8 = w_audit["cse"]["k8"]
        cse_str = f" | CSE_k8={c8['total_adders']/1e6:.3f}M ({c8['adds_per_nnz']:.4f}/NNZ)"
    print(
        f"==> [{fmt}/{name}] AC_bpb={ev_ac['mean_bpb']:.4f} (buk={ev_ac['avg_buckets']}/512) | "
        f"zero={z_ex:.1f}% H0={h0_ex:.4f} | best_bpw={best_bpw:.4f} "
        f"(zstd={w_audit['classical']['zstd19_best_bpw']:.4f}, nAC={w_audit['causal_ac']['neural_2d_ac']['total_mdl_bpw']:.4f}) | "
        f"dStruct={d_struct:+.4f} dPerm_nAC={d_perm_n:+.4f} dPerm_zstd={d_perm_z:+.4f}{cse_str}",
        flush=True,
    )

    del model, train_model, rate_model, cal_rm, opt_m, opt_phi, opt_psi
    gc.collect()
    torch.cuda.empty_cache()
    return res


def default_arms_for_format(fmt: str) -> List[dict]:
    if fmt == "w158":
        return [
            {"name": "baseline",        "regime": "baseline", "lam_rate": 0.0},
            {"name": "A_naive_0.25",    "regime": "A", "lam_rate": 0.25, "beta": 0.0},
            {"name": "A_naive_0.75",    "regime": "A", "lam_rate": 0.75, "beta": 0.0},
            {"name": "A_naive_2.00",    "regime": "A", "lam_rate": 2.00, "beta": 0.0},
            {"name": "B_pin_0.75",      "regime": "B", "lam_rate": 0.75, "h_target": 1.56, "lam_pin": 40.0},
            {"name": "B_pin_2.00",      "regime": "B", "lam_rate": 2.00, "h_target": 1.56, "lam_pin": 60.0},
            {"name": "C_mi_0.50",       "regime": "C", "lam_rate": 0.50, "beta": 1.0},
            {"name": "C_mi_1.50",       "regime": "C", "lam_rate": 1.50, "beta": 1.0},
            {"name": "C_mi_3.00",       "regime": "C", "lam_rate": 3.00, "beta": 1.0},
        ]
    elif fmt == "fp8":
        return [
            {"name": "baseline",        "regime": "baseline", "lam_rate": 0.0},
            {"name": "A_naive_0.08",    "regime": "A", "lam_rate": 0.08, "beta": 0.0},
            {"name": "A_naive_0.25",    "regime": "A", "lam_rate": 0.25, "beta": 0.0},
            {"name": "A_naive_0.75",    "regime": "A", "lam_rate": 0.75, "beta": 0.0},
            {"name": "B_pin_0.25",      "regime": "B", "lam_rate": 0.25, "h_target": 5.80, "lam_pin": 10.0},
            {"name": "B_pin_0.75",      "regime": "B", "lam_rate": 0.75, "h_target": 5.80, "lam_pin": 15.0},
            {"name": "C_mi_0.15",       "regime": "C", "lam_rate": 0.15, "beta": 1.0},
            {"name": "C_mi_0.50",       "regime": "C", "lam_rate": 0.50, "beta": 1.0},
            {"name": "C_mi_1.20",       "regime": "C", "lam_rate": 1.20, "beta": 1.0},
        ]
    elif fmt == "bf16":
        return [
            {"name": "baseline",        "regime": "baseline", "lam_rate": 0.0},
            {"name": "A_naive_0.04",    "regime": "A", "lam_rate": 0.04, "beta": 0.0},
            {"name": "A_naive_0.15",    "regime": "A", "lam_rate": 0.15, "beta": 0.0},
            {"name": "A_naive_0.45",    "regime": "A", "lam_rate": 0.45, "beta": 0.0},
            {"name": "B_pin_0.15",      "regime": "B", "lam_rate": 0.15, "h_target": 9.80, "lam_pin": 5.0},
            {"name": "B_pin_0.45",      "regime": "B", "lam_rate": 0.45, "h_target": 9.80, "lam_pin": 8.0},
            {"name": "C_mi_0.10",       "regime": "C", "lam_rate": 0.10, "beta": 1.0},
            {"name": "C_mi_0.30",       "regime": "C", "lam_rate": 0.30, "beta": 1.0},
            {"name": "C_mi_0.80",       "regime": "C", "lam_rate": 0.80, "beta": 1.0},
        ]
    else:
        raise ValueError(fmt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fmt", required=True, choices=["w158", "fp8", "bf16"])
    ap.add_argument("--preset", default="6.7M_2L_SubLN", choices=list(PRESETS.keys()))
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--act_bits", type=int, default=-1, help="-1 => 5 for w158, 0 for fp8/bf16")
    ap.add_argument("--arms", default="", help="Comma-separated subset of arm names to run (empty=all)")
    ap.add_argument("--arms_json", default="", help="Optional JSON string specifying custom list of arm dicts")
    ap.add_argument("--no_compile", action="store_true")
    ap.add_argument("--save_ckpt", action="store_true")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True

    act_bits = (5 if args.fmt == "w158" else 0) if args.act_bits < 0 else args.act_bits
    out_path = Path(args.out) if args.out else (RESULTS_DIR / f"track1_{args.fmt}_{args.preset}_results.json")

    if args.arms_json:
        arm_list = json.loads(args.arms_json)
    else:
        arm_list = default_arms_for_format(args.fmt)
        if args.arms:
            want = set(x.strip() for x in args.arms.split(",") if x.strip())
            arm_list = [a for a in arm_list if a["name"] in want]

    # Load existing results for incremental resume
    existing = {}
    if out_path.exists():
        data = json.loads(out_path.read_text())
        for r in data.get("results", []):
            existing[r["arm"]["name"]] = r

    sampler = FourDomainSampler(DOMAINS_TRAIN, seed=20261201)
    results = list(existing.values())
    done_names = set(existing.keys())

    for arm in arm_list:
        if arm["name"] in done_names:
            print(f"[SKIP] {arm['name']} already in {out_path}", flush=True)
            continue
        res = run_single_arm(
            arm_cfg=arm,
            fmt=args.fmt,
            preset_name=args.preset,
            steps=args.steps,
            sampler=sampler,
            act_bits=act_bits,
            use_compile=(not args.no_compile),
            save_ckpt=args.save_ckpt,
        )
        results.append(res)
        done_names.add(arm["name"])
        out_path.write_text(
            json.dumps(
                {
                    "study": "Track1_WeightCompressibility_RegimesABC",
                    "fmt": args.fmt,
                    "preset": args.preset,
                    "act_bits": act_bits,
                    "steps": args.steps,
                    "gpu": torch.cuda.get_device_name(0),
                    "results": results,
                },
                indent=2,
            )
        )
        print(f"Saved incremental results ({len(results)} arms) -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
