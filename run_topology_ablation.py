#!/usr/bin/env python3
"""Neighbor-Topology & Training-Flow Ablation on Standard BPE Llama-Style BF16/FP8 LLM.

Directly tests the user's geometric hypothesis:
  "Does changing WHO the neighbors are — interleaving across layers (adjacent depth or
   far-apart non-interacting layers + shifted neurons) instead of intra-layer spatial
   neighbors — avoid intra-layer rank collapse and improve PPL at equal compressed MB?"

Compares cleanly against `stdllm_flow_and_isobytes_bf16_results.json` (same 700 steps = 22.9M
FineWeb-Edu tokens, same seed, same held-out FineWeb & WikiText val, NO late ramp):
  1. `71M_bf16_xlayer_adj_A0.20`   : Depth-interleaved L0->L1->...->L7, lam=0.20, beta=0.0
  2. `71M_bf16_xlayer_far_A0.20`   : Far-apart bit-reversed layers [0,4,2,6,1,5,3,7] + row shift, lam=0.20, beta=0.0
  3. `71M_bf16_xlayer_far_b0.5`    : Far-apart interleaved + intermediate beta=0.5, lam=0.30
  4. `71M_bf16_mlponly_b0.5`       : Intra-layer MLP-only (attention Q/K/V/O untouched), beta=0.5, lam=0.30
  5. `71M_bf16_seriate_b0.5`       : Intra-layer + exact function-preserving MLP seriation, beta=0.5, lam=0.30
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import time
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from delta_ternary_bench import RESULTS_DIR
from run_standard_llm_study import (
    LLM_PRESETS,
    StandardLlamaFmt,
    ensure_gpt2_token_cache,
    eval_token_ppl,
    seriate_llama_mlp_neurons,
)
from weight_structure_lib import (
    FormatLinear,
    FormatWeightRateModel,
    evaluate_weight_compressibility,
)

PROJ_NAMES = ("wq", "wk", "wv", "wo", "w_gate", "w_up", "w_down")
MLP_PROJS = ("w_gate", "w_up", "w_down")


def bit_reverse_order(n: int) -> List[int]:
    """Max-distance far-apart ordering of 0..n-1 (e.g. for n=8: [0,4,2,6,1,5,3,7])."""
    bits = max(1, (n - 1).bit_length())
    pairs = [(int(f"{i:0{bits}b}"[::-1], 2), i) for i in range(n)]
    pairs.sort()
    return [i for _, i in pairs]


class _WeightViewProxy(FormatLinear):
    """Lightweight differentiable wrapper exposing an interleaved tensor as `.weight` + `.quant_weight()`."""

    def __init__(self, tensor: torch.Tensor, fmt: str = "bf16"):
        nn.Module.__init__(self)
        self.fmt = fmt
        self.act_bits = 0
        self.qmax = 0.0
        # Store as plain attribute (NOT nn.Parameter) so autograd flows straight to underlying layer weights!
        self._w_view = tensor

    @property
    def weight(self) -> torch.Tensor:
        return self._w_view


def build_topology_views(
    model: StandardLlamaFmt,
    topology: str = "intra",
    mlp_only: bool = False,
) -> List[Tuple[str, FormatLinear]]:
    """Build differentiable 2D matrix views according to neighbor topology:
      - 'intra':      each layer's (M, N) matrix independently
      - 'xlayer_adj': stack L layers per projection -> interleave rows (M, L, N) -> (M*L, N)
      - 'xlayer_far': bit-reversed far-apart layers + circular row shifts -> (M*L, N)
    """
    projs = MLP_PROJS if mlp_only else PROJ_NAMES
    if topology == "intra":
        out = []
        for li, blk in enumerate(model.blocks):
            for p in projs:
                out.append((f"b{li}.{p}", getattr(blk, p)))
        return out

    L = len(model.blocks)
    order = list(range(L)) if topology == "xlayer_adj" else bit_reverse_order(L)
    out = []
    for p in projs:
        mats = [getattr(model.blocks[li], p).weight for li in order]
        M, N = mats[0].shape
        if topology == "xlayer_far":
            # Deterministic circular row shift per layer so adjacent rows are far-apart neurons in far-apart layers!
            stride = max(1, M // (L - 1)) if L > 1 else 0
            shifted = [torch.roll(m, shifts=(idx * stride) % M, dims=0) for idx, m in enumerate(mats)]
            stacked = torch.stack(shifted, dim=0)  # (L, M, N)
        else:
            stacked = torch.stack(mats, dim=0)  # (L, M, N)
        interleaved = stacked.permute(1, 0, 2).reshape(M * L, N)
        out.append((f"{topology}.{p}", _WeightViewProxy(interleaved, fmt=model.fmt)))
    return out


def run_topology_arm(
    arm_cfg: dict,
    tr_mm: np.ndarray,
    va_fw: np.ndarray,
    va_wk: np.ndarray,
    steps: int = 700,
    seq_len: int = 1024,
    toks_per_step: int = 32768,
    micro_bs: int = 8,
) -> dict:
    name = arm_cfg["name"]
    preset_name = arm_cfg.get("preset", "55M_lin")
    fmt = arm_cfg.get("fmt", "bf16")
    topology = arm_cfg.get("topology", "intra")
    lam_rate = float(arm_cfg.get("lam_rate", 0.20))
    beta = float(arm_cfg.get("beta", 0.0))
    mlp_only = bool(arm_cfg.get("mlp_only", False))
    do_seriate = bool(arm_cfg.get("seriate", False))
    lr = float(arm_cfg.get("lr", 6e-4))

    cfg = LLM_PRESETS[preset_name]
    torch.manual_seed(42)
    np.random.seed(42)
    model = StandardLlamaFmt(**cfg, fmt=fmt).cuda()
    pc = model.param_counts()
    print(
        f"\n====================================================================\n"
        f"[TopoLLM/{fmt}] Arm={name} | topo={topology} lam={lam_rate} beta={beta} "
        f"mlp_only={mlp_only} seriate={do_seriate} steps={steps} ({steps*toks_per_step/1e6:.1f}M toks)\n"
        f"====================================================================",
        flush=True,
    )

    rate_model = FormatWeightRateModel(fmt=fmt, hidden=16).cuda()
    train_model = torch.compile(model, dynamic=False)
    rate_model.net = torch.compile(rate_model.net, dynamic=True)

    opt_m = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.1, fused=True)
    opt_phi = torch.optim.AdamW(rate_model.net.parameters(), lr=5e-3, weight_decay=0.0)
    opt_psi = torch.optim.AdamW(rate_model.marg.parameters(), lr=2e-2, weight_decay=0.0)

    warmup = min(100, steps // 10)
    def _lr_lam(s: int) -> float:
        if s < warmup:
            return 0.1 + 0.9 * (s / max(1, warmup))
        p = (s - warmup) / max(1, steps - warmup)
        return 0.10 + 0.45 * (1.0 + math.cos(math.pi * min(1.0, p)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt_m, _lr_lam)

    grad_accum = max(1, toks_per_step // (micro_bs * seq_len))
    rng = np.random.default_rng(20261201)
    max_idx = len(tr_mm) - seq_len - 1
    rate_stride = 2

    # Warmup marginal mixture
    init_views = build_topology_views(model, topology=topology, mlp_only=mlp_only)
    for _ in range(25):
        opt_psi.zero_grad(set_to_none=True)
        rate_model.compute_marginal_fit_loss(init_views).backward()
        opt_psi.step()

    model.train(); rate_model.train()
    t0 = time.perf_counter()
    ema_nll = None
    last_r = last_h0 = 0.0
    reg_start, reg_end = 50, 180

    for step in range(1, steps + 1):
        if do_seriate and step in (250, 500):
            g = seriate_llama_mlp_neurons(model, opt_m)
            print(f"  [{name}] step {step}: exact MLP seriation adj_cos_gain={g:+.4f}", flush=True)

        opt_m.zero_grad(set_to_none=True)
        nll_v = 0.0
        for _ in range(grad_accum):
            starts = rng.integers(0, max_idx, size=micro_bs)
            x = torch.from_numpy(np.stack([tr_mm[s : s + seq_len] for s in starts]).astype(np.int64)).cuda(non_blocking=True)
            y = torch.from_numpy(np.stack([tr_mm[s + 1 : s + seq_len + 1] for s in starts]).astype(np.int64)).cuda(non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = train_model(x, use_ckpt=False)
                loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1)) / grad_accum
            loss.backward()
            nll_v += float(loss.item())

        if lam_rate > 0.0:
            # Rebuild live differentiable topology views pointing directly into model.blocks weights
            views = build_topology_views(model, topology=topology, mlp_only=mlp_only)
            sub_views = views[(step - 1) % rate_stride :: rate_stride]
            if step % 2 == 1 or step <= reg_start:
                opt_psi.zero_grad(set_to_none=True)
                rate_model.compute_marginal_fit_loss(sub_views).backward()
                torch.nn.utils.clip_grad_norm_(rate_model.marg.parameters(), 2.0)
                opt_psi.step()

            if step <= reg_start:
                if step % 2 == 0:
                    opt_phi.zero_grad(set_to_none=True)
                    r_e, h_e, _ = rate_model.compute_losses(sub_views, update_entropy_model=True)
                    r_e.backward()
                    torch.nn.utils.clip_grad_norm_(rate_model.net.parameters(), 1.0)
                    opt_phi.step()
                    last_r, last_h0 = float(r_e.item()), float(h_e.item())
            else:
                ramp = min(1.0, (step - reg_start) / float(max(1, reg_end - reg_start)))
                opt_phi.zero_grad(set_to_none=True)
                r_c, h0, _ = rate_model.compute_joint_losses(sub_views)
                ((lam_rate * ramp * rate_stride) * (r_c - beta * h0)).backward()
                torch.nn.utils.clip_grad_norm_(rate_model.net.parameters(), 1.0)
                opt_phi.step()
                last_r, last_h0 = float(r_c.item()), float(h0.item())

        if math.isfinite(nll_v) and nll_v < 20.0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt_m.step()
        sched.step()
        ema_nll = nll_v if ema_nll is None else (0.95 * ema_nll + 0.05 * nll_v)

        if step % 200 == 0 or step == steps:
            el = time.perf_counter() - t0
            tps = step * toks_per_step / max(1e-3, el)
            print(
                f"  [{name:26s}] {step:4d}/{steps} | nll={ema_nll:.4f} (ppl={math.exp(min(ema_nll,15)):.2f}) | "
                f"R={last_r:.3f} H0={last_h0:.3f} | {tps/1000:.1f}k tok/s ({el/60:.1f}m)",
                flush=True,
            )

    train_sec = time.perf_counter() - t0
    ev_fw = eval_token_ppl(model, va_fw, seq_len=seq_len, n_seqs=128, bs=micro_bs)
    ev_wk = eval_token_ppl(model, va_wk, seq_len=seq_len, n_seqs=128, bs=micro_bs)

    # Calibrate & bit-exact audit over ALL linear weights using the arm's exact deterministic topology!
    all_views = build_topology_views(model, topology=topology, mlp_only=False)
    cal_rm = FormatWeightRateModel(fmt=fmt, hidden=16).cuda()
    if lam_rate > 0.0:
        clean_sd = {k.replace("_orig_mod.", ""): v for k, v in rate_model.state_dict().items()}
        cal_rm.load_state_dict(clean_sd, strict=True)
    cal_rm.train()
    opt_cal = torch.optim.AdamW(cal_rm.net.parameters(), lr=8e-3)
    for _ in range(100):
        opt_cal.zero_grad(set_to_none=True)
        r_cal, _, _ = cal_rm.compute_losses(all_views, update_entropy_model=True)
        r_cal.backward()
        torch.nn.utils.clip_grad_norm_(cal_rm.net.parameters(), 1.0)
        opt_cal.step()
    cal_rm.eval()

    # Container exposing all topology-ordered views to evaluate_weight_compressibility
    audit_container = nn.Module()
    for i, (vn, vm) in enumerate(all_views):
        setattr(audit_container, f"v_{i}", vm)
    w_audit = evaluate_weight_compressibility(
        audit_container, fmt=fmt, rate_model=cal_rm, include_hash_keys=True, run_cse=False
    )

    res = {
        "arm": arm_cfg,
        "param_counts": pc,
        "steps": steps,
        "tokens_m": round(steps * toks_per_step / 1e6, 2),
        "train_sec": round(train_sec, 1),
        "val_fineweb": ev_fw,
        "val_wiki": ev_wk,
        "weight_audit": w_audit,
    }
    print(
        f"==> [TopoLLM/{name}] FW_PPL={ev_fw['ppl']:.2f} (nll={ev_fw['nll']:.4f}) | Wiki_PPL={ev_wk['ppl']:.2f} | "
        f"H0={w_audit['entropy']['H0_bpw']:.3f} bpw | best_bpw={w_audit['best_lossless_bpw']:.3f} "
        f"({w_audit['best_lossless_mb']:.2f} MB) | dStruct={w_audit['structural_gain']['delta_struct_best_bpw']:+.3f} | "
        f"dPerm={w_audit['permutation_null']['delta_perm_neural_2d_ac']:+.3f} | ac_ok={w_audit['causal_ac']['neural_2d_ac']['ac_verified']}",
        flush=True,
    )

    del model, train_model, rate_model, cal_rm, opt_m, opt_phi, opt_psi
    gc.collect()
    torch.cuda.empty_cache()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=700)
    ap.add_argument("--arms", default="")
    ap.add_argument("--out", default=str(RESULTS_DIR / "stdllm_topology_ablation_bf16_results.json"))
    args = ap.parse_args()

    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True

    tr_p, va_fw_p, va_wk_p = ensure_gpt2_token_cache(train_mb=200, val_mb=8)
    tr_mm = np.memmap(tr_p, dtype=np.uint16, mode="r")
    va_fw = np.memmap(va_fw_p, dtype=np.uint16, mode="r")
    va_wk = np.memmap(va_wk_p, dtype=np.uint16, mode="r")

    arms = [
        dict(name="71M_bf16_xlayer_adj_A0.20", topology="xlayer_adj", lam_rate=0.20, beta=0.0, mlp_only=False, seriate=False),
        dict(name="71M_bf16_xlayer_far_A0.20", topology="xlayer_far", lam_rate=0.20, beta=0.0, mlp_only=False, seriate=False),
        dict(name="71M_bf16_xlayer_far_b0.5",  topology="xlayer_far", lam_rate=0.30, beta=0.5, mlp_only=False, seriate=False),
        dict(name="71M_bf16_mlponly_b0.5",     topology="intra",      lam_rate=0.30, beta=0.5, mlp_only=True,  seriate=False),
        dict(name="71M_bf16_seriate_b0.5",     topology="intra",      lam_rate=0.30, beta=0.5, mlp_only=False, seriate=True),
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
        r = run_topology_arm(a, tr_mm, va_fw, va_wk, steps=args.steps)
        results.append(r)
        done.add(a["name"])
        out_path.write_text(
            json.dumps({"study": "StdLLM_NeighborTopology_FlowAblation", "gpu": torch.cuda.get_device_name(0), "results": results}, indent=2)
        )
        print(f"Saved ({len(results)} arms) -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
