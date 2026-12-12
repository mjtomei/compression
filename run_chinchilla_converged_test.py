#!/usr/bin/env python3
"""Chinchilla-Converged Iso-Bytes & Training-Speed Separation Test (BF16 Llama).

Directly tests whether the PPL gap of 2D weight-compressibility regularization is:
  (A) slower optimization / training speed (caught up by Chinchilla+ tokens or 2x steps), OR
  (B) a true asymptotic converged-capacity limit determined by lossless compressed bytes.

Controlled design (ZERO embedding confound — identical d_model=256, vocab=50257):
  - `6L_base_1x`   : 6L, d=256, 4H, d_ff=688 -> 4.74M linear (~6.2 MB), 4,000 steps (131.1M toks = 27.7x lin params)
  - `4L_ctrl_1x`   : 4L, d=256, 4H, d_ff=688 -> 3.16M linear (~4.1 MB), 4,000 steps (131.1M toks = 41.5x lin params)
  - `6L_compA_1x`  : 6L compressed to <= 4.1 MB (lam=0.18, beta=0.0), 4,000 steps (131.1M toks, NO late ramp)
  - `6L_compA_2x`  : 6L compressed to <= 4.1 MB (lam=0.18, beta=0.0), 8,000 steps (262.1M toks = 2x training!)
  - `4L_ctrl_2x`   : 4L unconstrained control at 8,000 steps (262.1M toks = 83x lin params, true asymptote!)

Logs held-out FineWeb-Edu & WikiText PPL trajectories throughout training (steps 500, 1000, 2000,
3000, 4000, [6000, 8000]) + full bit-exact libarith_coder.so lossless audit + permutation null.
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
from run_standard_llm_study import (
    StandardLlamaFmt,
    ensure_gpt2_token_cache,
    eval_token_ppl,
)
from weight_structure_lib import (
    FormatWeightRateModel,
    evaluate_weight_compressibility,
)


def run_arm(
    arm_cfg: dict,
    tr_mm: np.ndarray,
    va_fw: np.ndarray,
    va_wk: np.ndarray,
) -> dict:
    name = arm_cfg["name"]
    n_layers = int(arm_cfg["n_layers"])
    steps = int(arm_cfg["steps"])
    lam_rate = float(arm_cfg.get("lam_rate", 0.0))
    beta = float(arm_cfg.get("beta", 0.0))
    lr = float(arm_cfg.get("lr", 1.0e-3))
    rate_stride = int(arm_cfg.get("rate_stride", 3))
    seq_len = 1024
    bs = 32  # 32,768 tokens/step in a single forward/backward pass!
    toks_per_step = bs * seq_len

    torch.manual_seed(42)
    np.random.seed(42)
    model = StandardLlamaFmt(
        n_layers=n_layers, d_model=256, n_heads=4, d_ff=688, vocab_size=50257, fmt="bf16"
    ).cuda()
    pc = model.param_counts()
    print(
        f"\n====================================================================\n"
        f"[ChinchillaTest] Arm={name} | {n_layers}L d=256 {pc} | lam={lam_rate} beta={beta} "
        f"steps={steps} ({steps*toks_per_step/1e6:.1f}M toks, {steps*toks_per_step/(pc['linear_m']*1e6):.1f}x lin)\n"
        f"====================================================================",
        flush=True,
    )

    all_mods = model.target_linear_modules(mlp_only=False)
    rate_model = FormatWeightRateModel(fmt="bf16", hidden=16).cuda()
    train_model = torch.compile(model, dynamic=False)
    rate_model.net = torch.compile(rate_model.net, dynamic=True)

    opt_m = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.1, fused=True)
    opt_phi = torch.optim.AdamW(rate_model.net.parameters(), lr=5e-3, weight_decay=0.0)
    opt_psi = torch.optim.AdamW(rate_model.marg.parameters(), lr=2e-2, weight_decay=0.0)

    warmup = 200
    def _lr_lam(s: int) -> float:
        if s < warmup:
            return 0.1 + 0.9 * (s / float(warmup))
        p = (s - warmup) / float(max(1, steps - warmup))
        return 0.08 + 0.46 * (1.0 + math.cos(math.pi * min(1.0, p)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt_m, _lr_lam)

    if lam_rate > 0.0:
        for _ in range(25):
            opt_psi.zero_grad(set_to_none=True)
            rate_model.compute_marginal_fit_loss(all_mods).backward()
            opt_psi.step()

    rng = np.random.default_rng(20261202)
    max_idx = len(tr_mm) - seq_len - 1
    eval_points = {500, 1000, 2000, 3000, 4000, 6000, 8000, steps}
    trajectory = []

    model.train(); rate_model.train()
    t0 = time.perf_counter()
    ema_nll = None
    last_r = last_h0 = 0.0
    reg_start, reg_end = 100, 350

    for step in range(1, steps + 1):
        opt_m.zero_grad(set_to_none=True)
        starts = rng.integers(0, max_idx, size=bs)
        x = np.stack([tr_mm[s : s + seq_len] for s in starts]).astype(np.int64)
        y = np.stack([tr_mm[s + 1 : s + seq_len + 1] for s in starts]).astype(np.int64)
        xt = torch.from_numpy(x).cuda(non_blocking=True)
        yt = torch.from_numpy(y).cuda(non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = train_model(xt, use_ckpt=False)
            loss = F.cross_entropy(logits.reshape(-1, 50257), yt.reshape(-1))
        loss.backward()
        nll_v = float(loss.item())

        if lam_rate > 0.0:
            sub_mods = all_mods[(step - 1) % rate_stride :: rate_stride]
            if step % 2 == 1 or step <= reg_start:
                opt_psi.zero_grad(set_to_none=True)
                rate_model.compute_marginal_fit_loss(sub_mods).backward()
                torch.nn.utils.clip_grad_norm_(rate_model.marg.parameters(), 2.0)
                opt_psi.step()

            if step <= reg_start:
                if step % 2 == 0:
                    opt_phi.zero_grad(set_to_none=True)
                    last_r, last_h0 = rate_model.backward_joint_chunked(
                        sub_mods, scale_r=1.0, scale_h0=0.0, detach_w=True
                    )
                    torch.nn.utils.clip_grad_norm_(rate_model.net.parameters(), 1.0)
                    opt_phi.step()
            else:
                ramp = min(1.0, (step - reg_start) / float(max(1, reg_end - reg_start)))
                opt_phi.zero_grad(set_to_none=True)
                s_r = lam_rate * ramp * rate_stride
                last_r, last_h0 = rate_model.backward_joint_chunked(
                    sub_mods, scale_r=s_r, scale_h0=s_r * beta, detach_w=False
                )
                torch.nn.utils.clip_grad_norm_(rate_model.net.parameters(), 1.0)
                opt_phi.step()

        if math.isfinite(nll_v) and nll_v < 20.0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt_m.step()
        sched.step()
        ema_nll = nll_v if ema_nll is None else (0.97 * ema_nll + 0.03 * nll_v)

        if step in eval_points:
            el = time.perf_counter() - t0
            ev_fw = eval_token_ppl(model, va_fw, seq_len=seq_len, n_seqs=128, bs=16)
            ev_wk = eval_token_ppl(model, va_wk, seq_len=seq_len, n_seqs=128, bs=16)
            model.train()
            pt = {
                "step": step,
                "tokens_m": round(step * toks_per_step / 1e6, 2),
                "ema_nll": round(ema_nll, 4),
                "fw_nll": ev_fw["nll"],
                "fw_ppl": ev_fw["ppl"],
                "wk_nll": ev_wk["nll"],
                "wk_ppl": ev_wk["ppl"],
                "R_est": round(last_r, 3),
                "H0_est": round(last_h0, 3),
                "elapsed_min": round(el / 60.0, 2),
            }
            trajectory.append(pt)
            print(
                f"  [{name:16s}] {step:5d}/{steps} ({pt['tokens_m']:5.1f}M tok) | "
                f"FW_PPL={ev_fw['ppl']:6.2f} (nll={ev_fw['nll']:.4f}) | WK_PPL={ev_wk['ppl']:6.2f} | "
                f"R={last_r:.2f} H0={last_h0:.2f} | {step*toks_per_step/el/1000:.1f}k tok/s ({el/60:.1f}m)",
                flush=True,
            )

    train_sec = time.perf_counter() - t0
    final_fw = trajectory[-1]

    # Calibrate clean FP32 rate model over all linear layers & run full bit-exact audit
    cal_rm = FormatWeightRateModel(fmt="bf16", hidden=16).cuda()
    if lam_rate > 0.0:
        cal_rm.load_state_dict({k.replace("_orig_mod.", ""): v for k, v in rate_model.state_dict().items()}, strict=True)
    del opt_m, opt_phi, opt_psi, train_model, rate_model
    gc.collect(); torch.cuda.empty_cache()

    cal_rm.train()
    opt_cal = torch.optim.AdamW(cal_rm.net.parameters(), lr=8e-3)
    for _ in range(100):
        opt_cal.zero_grad(set_to_none=True)
        cal_rm.backward_joint_chunked(all_mods, scale_r=1.0, scale_h0=0.0, detach_w=True)
        torch.nn.utils.clip_grad_norm_(cal_rm.net.parameters(), 1.0)
        opt_cal.step()
    cal_rm.eval()

    w_audit = evaluate_weight_compressibility(model, fmt="bf16", rate_model=cal_rm, include_hash_keys=True, run_cse=False)

    print(
        f"==> [{name}] FINAL FW_PPL={final_fw['fw_ppl']:.2f} (nll={final_fw['fw_nll']:.4f}) | "
        f"WK_PPL={final_fw['wk_ppl']:.2f} | H0={w_audit['entropy']['H0_bpw']:.3f} | "
        f"best_bpw={w_audit['best_lossless_bpw']:.3f} ({w_audit['best_lossless_mb']:.2f} MB) | "
        f"dStruct={w_audit['structural_gain']['delta_struct_best_bpw']:+.3f} | "
        f"dPerm={w_audit['permutation_null']['delta_perm_neural_2d_ac']:+.3f} | "
        f"ac_ok={w_audit['causal_ac']['neural_2d_ac']['ac_verified']}",
        flush=True,
    )

    del model, cal_rm, opt_cal
    gc.collect(); torch.cuda.empty_cache()

    return {
        "arm": arm_cfg,
        "param_counts": pc,
        "train_sec": round(train_sec, 1),
        "trajectory": trajectory,
        "final_val_fineweb": {"nll": final_fw["fw_nll"], "ppl": final_fw["fw_ppl"]},
        "final_val_wiki": {"nll": final_fw["wk_nll"], "ppl": final_fw["wk_ppl"]},
        "weight_audit": w_audit,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="")
    ap.add_argument("--out", default=str(RESULTS_DIR / "chinchilla_converged_isobytes_bf16_results.json"))
    args = ap.parse_args()

    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True

    # Ensure 650 MB (~148M unique FineWeb-Edu tokens) cache exists so 4000 steps = <1 epoch!
    tr_p, va_fw_p, va_wk_p = ensure_gpt2_token_cache(train_mb=650, val_mb=8)
    tr_mm = np.memmap(tr_p, dtype=np.uint16, mode="r")
    va_fw = np.memmap(va_fw_p, dtype=np.uint16, mode="r")
    va_wk = np.memmap(va_wk_p, dtype=np.uint16, mode="r")

    arms = [
        dict(name="6L_base_1x",     n_layers=6, steps=4000, lam_rate=0.0,  beta=0.0, lr=1.0e-3),
        dict(name="4L_ctrl_1x",     n_layers=4, steps=4000, lam_rate=0.0,  beta=0.0, lr=1.0e-3),
        dict(name="6L_comp_iso_1x", n_layers=6, steps=4000, lam_rate=0.05, beta=0.0, lr=1.0e-3, rate_stride=2),
        dict(name="4L_ctrl_2x",     n_layers=4, steps=8000, lam_rate=0.0,  beta=0.0, lr=1.0e-3),
        dict(name="6L_comp_iso_2x", n_layers=6, steps=8000, lam_rate=0.05, beta=0.0, lr=1.0e-3, rate_stride=2),
    ]
    if args.arms:
        want = set(x.strip() for x in args.arms.split(",") if x.strip())
        arms = [a for a in arms if a["name"] in want]

    out_path = Path(args.out)
    existing = {}
    if out_path.exists():
        for r in json.loads(out_path.read_text()).get("results", []):
            existing[r["arm"]["name"]] = r

    results = list(existing.values())
    done = set(existing.keys())
    for a in arms:
        if a["name"] in done:
            print(f"[SKIP] {a['name']} already in {out_path}", flush=True)
            continue
        r = run_arm(a, tr_mm, va_fw, va_wk)
        results.append(r)
        done.add(a["name"])
        out_path.write_text(
            json.dumps(
                {"study": "Chinchilla_Converged_IsoBytes_SpeedVsCapacity_BF16", "gpu": torch.cuda.get_device_name(0), "results": results},
                indent=2,
            )
        )
        print(f"Saved ({len(results)} arms) -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
