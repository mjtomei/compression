#!/usr/bin/env python3
"""Track 2 & Track 3: Advanced Learnable Structure Priors & Iso-Compressed-Bits Scaling.

Implements & evaluates:
  1. Method 2A — Exact Function-Preserving Hidden-Neuron Co-Ordering (Cosine Seriation of d_ff)
                 combined with Regime C (R_cond - H_0) Mutual Information maximization.
  2. Method 2B — Per-Group Learned Shared-Basis Ternary Linear (W_g = S_g @ D_g, CSE-by-Construction):
                 Each k=8 column group learns R ternary basis vectors B_g in {-1, 0, +1}^{R x 8};
                 each output row selects {0, +b_r, -b_r} via temperature-annealed softmax-STE.
                 Produces an exact dense ternary matrix W in {-1, 0, +1}^{M x N} audited by ALL
                 5 mandatory decoupled metrics + exact basis+index lossless rate + exact CSE_k8!
  3. Method 2C — Direct Sparsity-Neutral Signed Cosine CSE Overlap Loss on dense W1.58 weights.
  4. Track 3  — Iso-Compressed-Bits Scaling: 2x wider 13M_2L_SubLN structured model compressed
                 to <= 1.25 MB ROM (and <= 1.67M CSE_k8 adders) vs unconstrained 6.7M_2L_SubLN!
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from delta_ternary_bench import DATA_DIR, RESULTS_DIR
from run_track1_sweep import DOMAINS_TRAIN, EVAL_4DOMAIN, FourDomainSampler
from weight_structure_lib import (
    FormatLinear,
    FormatWeightRateModel,
    HashFormerV2Fmt,
    PRESETS,
    _empirical_entropy_bits,
    calibrate_rate_model,
    eval_suite_ac_fmt,
    evaluate_weight_compressibility,
)


# ---------------------------------------------------------------------------
# Method 2A: Exact Function-Preserving Hidden-Neuron Seriation (d_ff)
# ---------------------------------------------------------------------------
@torch.no_grad()
def seriate_ffn_hidden_neurons(model: HashFormerV2Fmt, opt: torch.optim.Optimizer) -> float:
    """Apply an exact function-preserving permutation to SwiGLU hidden neurons (d_ff)
    in every block by greedy nearest-neighbor cosine seriation of (w12_u, w12_g, w3.T).
    Permutes AdamW optimizer state identically so momentum stays 100% aligned!
    Returns average adjacent cosine similarity gain.
    """
    gains = []
    for blk in model.blocks:
        w12 = blk.w12.weight  # (2*d_ff, d_model)
        w3 = blk.w3.weight    # (d_model, d_ff)
        d_ff = w3.shape[1]
        # Build neuron descriptor matrix F_mat: (d_ff, 3*d_model)
        wu = w12[:d_ff].float()
        wg = w12[d_ff:].float()
        w3t = w3.t().float()
        feat = torch.cat([wu, wg, w3t], dim=1)
        feat = F.normalize(feat, dim=1)
        sim = (feat @ feat.t()).cpu().numpy()  # (d_ff, d_ff)
        before_adj = float(np.mean([sim[i, i + 1] for i in range(d_ff - 1)]))

        # Greedy nearest-neighbor signed cosine path
        visited = np.zeros(d_ff, dtype=bool)
        order = np.empty(d_ff, dtype=np.int64)
        cur = 0
        order[0] = cur
        visited[cur] = True
        for step in range(1, d_ff):
            s = sim[cur].copy()
            s[visited] = -2.0
            nxt = int(np.argmax(s))
            order[step] = nxt
            visited[nxt] = True
            cur = nxt

        after_adj = float(np.mean([sim[order[i], order[i + 1]] for i in range(d_ff - 1)]))
        gains.append(after_adj - before_adj)

        perm = torch.from_numpy(order).to(w12.device)
        perm_w12 = torch.cat([perm, perm + d_ff], dim=0)

        def _perm_param_and_opt(param: nn.Parameter, idx: torch.Tensor, dim: int):
            param.data.copy_(param.data.index_select(dim, idx))
            if param in opt.state:
                st = opt.state[param]
                for k in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
                    if k in st and isinstance(st[k], torch.Tensor) and st[k].shape == param.shape:
                        st[k].copy_(st[k].index_select(dim, idx))

        _perm_param_and_opt(blk.w12.weight, perm_w12, dim=0)
        _perm_param_and_opt(blk.w3.weight, perm, dim=1)
        if blk.subln and hasattr(blk, "n_ff_mid"):
            _perm_param_and_opt(blk.n_ff_mid.w, perm, dim=0)

    return float(np.mean(gains)) if gains else 0.0


# ---------------------------------------------------------------------------
# Method 2B: Per-Group Learned Shared-Basis Ternary Linear (CSE-by-Construction)
# ---------------------------------------------------------------------------
class SharedBasisTernaryLinear(nn.Module):
    """Per-group learned shared-basis W1.58 ternary layer (k=8 column groups, R basis atoms/group).

    Each group g in 0..G-1 owns R learned ternary basis vectors B_g in {-1, 0, +1}^{R x k}.
    Each output row m picks 1 atom from {0, +b_0..+b_{R-1}, -b_0..-b_{R-1}} via temperature-annealed
    softmax-STE! Materializes an exact dense ternary matrix W_q in {-1, 0, +1}^{M x N} with per-row
    learnable scale gamma, guaranteeing <= R pre-sum CSE patterns per group by construction!
    """

    def __init__(self, in_features: int, out_features: int, bias: bool = False,
                 act_bits: int = 5, group_k: int = 8, n_basis: int = 32):
        super().__init__()
        assert in_features % group_k == 0, f"in_features={in_features} must be divisible by group_k={group_k}"
        self.in_features = in_features
        self.out_features = out_features
        self.group_k = group_k
        self.n_groups = in_features // group_k
        self.n_basis = n_basis
        self.n_choices = 2 * n_basis + 1  # 0 => all-zero, 1..R => +basis, R+1..2R => -basis
        self.act_bits = act_bits
        self.qmax = float((1 << (act_bits - 1)) - 1) if act_bits > 0 else 0.0
        self.register_buffer("sel_tau", torch.tensor(1.0, dtype=torch.float32))

        # Basis weights: (G, R, k)
        self.basis_raw = nn.Parameter(torch.randn(self.n_groups, n_basis, group_k) * 0.5)
        # Selector logits: (M, G, 2R+1); small random init with mild zero-choice balance
        logits_init = torch.randn(out_features, self.n_groups, self.n_choices) * 0.15
        logits_init[:, :, 0] -= 0.25  # avoid initial all-zero collapse
        self.sel_logits = nn.Parameter(logits_init)
        # Per-row output scale (initialized to standard Kaiming scale ~ 1/sqrt(in_features))
        init_gamma = 1.0 / math.sqrt(float(in_features))
        self.log_gamma = nn.Parameter(torch.full((out_features, 1), math.log(init_gamma)))
        self.bias = nn.Parameter(torch.zeros(out_features)) if bias else None

    def quant_basis(self) -> torch.Tensor:
        """Quantize per-group basis to ternary {-1, 0, +1} via STE."""
        b = self.basis_raw
        scale = b.abs().mean(dim=-1, keepdim=True).clamp_min(1e-4)
        bq = torch.clamp(torch.round(b / scale), -1.0, 1.0)
        return bq, scale

    def quant_weight(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return exact discrete ternary matrix W_q in {-1, 0, +1}^{M x N} and per-row gamma."""
        bq, _ = self.quant_basis()
        zeros = torch.zeros((self.n_groups, 1, self.group_k), device=bq.device, dtype=bq.dtype)
        D_hard = torch.cat([zeros, bq, -bq], dim=1)  # (G, 2R+1, k)
        idx = self.sel_logits.argmax(dim=-1)  # (M, G)
        # Gather: D_hard[g, idx[m, g], :]
        g_idx = torch.arange(self.n_groups, device=bq.device)[None, :].expand(self.out_features, self.n_groups)
        wq = D_hard[g_idx, idx].reshape(self.out_features, self.in_features)
        gamma = torch.exp(self.log_gamma).clamp(1e-5, 10.0)
        return wq, gamma

    def exact_basis_index_bpw(self) -> dict:
        """Exact lossless storage rate (bpw) of (per-group ternary basis + entropy-coded selector indices)."""
        with torch.no_grad():
            bq, _ = self.quant_basis()
            idx = self.sel_logits.argmax(dim=-1).cpu().numpy()  # (M, G)
            h_idx = _empirical_entropy_bits(idx, self.n_choices)  # bits per group-selector
            idx_bpw = h_idx / self.group_k
            # Basis trits: G * R * k trits * 1.585 bits / (M * N)
            basis_bpw = (self.n_groups * self.n_basis * self.group_k * math.log2(3.0)) / (
                self.out_features * self.in_features
            )
            return {
                "idx_entropy_bpw": idx_bpw,
                "basis_ovh_bpw": basis_bpw,
                "total_bpw": idx_bpw + basis_bpw,
                "zero_choice_pct": float((idx == 0).mean() * 100.0),
                "n_weights": self.out_features * self.in_features,
            }

    def quant_act(self, x: torch.Tensor) -> torch.Tensor:
        if self.act_bits <= 0:
            return x
        scale = x.abs().amax(dim=-1, keepdim=True).clamp_min(1e-5) / self.qmax
        x_q = torch.clamp(torch.round(x / scale), -self.qmax, self.qmax) * scale
        return x + (x_q - x).detach()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_q = self.quant_act(x)
        bq, b_scale = self.quant_basis()
        # STE on basis (normalized continuous proxy b / b_scale)
        b_ste = (self.basis_raw / b_scale) + (bq - self.basis_raw / b_scale).detach()
        zeros = torch.zeros((self.n_groups, 1, self.group_k), device=b_ste.device, dtype=b_ste.dtype)
        D_ste = torch.cat([zeros, b_ste, -b_ste], dim=1)  # (G, 2R+1, k)

        p_soft = torch.softmax(self.sel_logits / self.sel_tau, dim=-1)  # (M, G, 2R+1)
        idx = self.sel_logits.argmax(dim=-1)
        p_hard = F.one_hot(idx, num_classes=self.n_choices).to(p_soft.dtype)
        p_ste = p_hard + (p_soft - p_soft.detach())

        # Materialize W_eff: (M, G, 2R+1) x (G, 2R+1, k) -> (M, G, k) -> (M, N)
        w_g = torch.einsum("mgc,gck->mgk", p_ste, D_ste)
        gamma = torch.exp(self.log_gamma).clamp(1e-5, 10.0)
        w_eff = w_g.reshape(self.out_features, self.in_features) * gamma
        return F.linear(x_q, w_eff, self.bias)


def convert_model_to_shared_basis(model: HashFormerV2Fmt, group_k: int = 8, n_basis: int = 32) -> List[Tuple[str, SharedBasisTernaryLinear]]:
    """Replace all target FormatLinear layers (excluding q_proj & k_untied_proj) with SharedBasisTernaryLinear."""
    replaced = []
    for name, mod in list(model.named_modules()):
        if not isinstance(mod, FormatLinear):
            continue
        if "q_proj" in name or "k_untied_proj" in name:
            continue
        if mod.in_features % group_k != 0:
            continue
        parts = name.split(".")
        parent = model
        for p in parts[:-1]:
            parent = getattr(parent, p)
        new_m = SharedBasisTernaryLinear(
            mod.in_features,
            mod.out_features,
            bias=(mod.bias is not None),
            act_bits=mod.act_bits,
            group_k=group_k,
            n_basis=n_basis,
        ).to(mod.weight.device)
        setattr(parent, parts[-1], new_m)
        replaced.append((name, new_m))
    return replaced


def evaluate_shared_basis_model(model: HashFormerV2Fmt, sb_mods: List[Tuple[str, SharedBasisTernaryLinear]]) -> dict:
    """Evaluate exact basis+index rate AND full standard 5-metric decoupled audit on materialized W_q."""
    # Compute weighted exact basis+index lossless rate
    tot_w = 0
    tot_bits = 0.0
    tot_idx_bits = 0.0
    tot_basis_bits = 0.0
    for _, m in sb_mods:
        info = m.exact_basis_index_bpw()
        nw = info["n_weights"]
        tot_w += nw
        tot_bits += info["total_bpw"] * nw
        tot_idx_bits += info["idx_entropy_bpw"] * nw
        tot_basis_bits += info["basis_ovh_bpw"] * nw

    # Temporarily wrap SharedBasisTernaryLinear so evaluate_weight_compressibility sees them!
    # We register them via a lightweight shim module list of FormatLinear-compatible proxies
    class _Proxy(FormatLinear):
        def __init__(self, wq: torch.Tensor, gamma: torch.Tensor):
            nn.Module.__init__(self)
            self._wq = wq
            self._gamma = gamma
            self.fmt = "w158"

        def quant_weight(self):
            return self._wq, self._gamma

    proxy_container = nn.Module()
    for i, (name, m) in enumerate(sb_mods):
        wq, g = m.quant_weight()
        setattr(proxy_container, f"m_{i}", _Proxy(wq, g))

    audit = evaluate_weight_compressibility(
        proxy_container, fmt="w158", rate_model=None, include_hash_keys=True, run_cse=True
    )
    sb_bpw = tot_bits / max(1, tot_w)
    audit["shared_basis_exact_bpw"] = round(sb_bpw, 4)
    audit["shared_basis_idx_bpw"] = round(tot_idx_bits / max(1, tot_w), 4)
    audit["shared_basis_ovh_bpw"] = round(tot_basis_bits / max(1, tot_w), 4)
    audit["shared_basis_rom_mb"] = round(sb_bpw * tot_w / (8.0 * 1024 * 1024), 4)
    # Update best_lossless_bpw & structural gain with exact lossless basis+index coding
    h0 = audit["entropy"]["H0_bpw"]
    best_bpw = min(audit["best_lossless_bpw"], sb_bpw)
    audit["best_lossless_bpw"] = round(best_bpw, 4)
    audit["best_lossless_mb"] = round(best_bpw * tot_w / (8.0 * 1024 * 1024), 4)
    audit["structural_gain"]["delta_struct_shared_basis_bpw"] = round(h0 - sb_bpw, 4)
    audit["structural_gain"]["delta_struct_best_bpw"] = round(h0 - best_bpw, 4)
    return audit


# ---------------------------------------------------------------------------
# Unified Experiment Runner for Track 2 & Track 3
# ---------------------------------------------------------------------------
def run_experiment(
    method: str,
    preset_name: str,
    steps: int,
    sampler: FourDomainSampler,
    n_basis: int = 32,
    lam_rate: float = 1.5,
    beta: float = 1.0,
    lr: float = 1.2e-3,
    bs: int = 32,
    kb_per_step: int = 32,
    tag: str = "",
    save_ckpt: bool = True,
) -> dict:
    run_tag = tag or f"{method}_{preset_name}"
    print(
        f"\n====================================================================\n"
        f"[Track2/3] tag={run_tag} | method={method} preset={preset_name} steps={steps} "
        f"n_basis={n_basis} lam={lam_rate} beta={beta}\n"
        f"====================================================================",
        flush=True,
    )

    torch.manual_seed(42)
    np.random.seed(42)
    cfg = PRESETS[preset_name]
    model = HashFormerV2Fmt(**cfg, fmt="w158", act_bits=5).cuda()

    sb_mods = []
    rate_model = None
    opt_phi = None

    if method == "shared_basis":
        sb_mods = convert_model_to_shared_basis(model, group_k=8, n_basis=n_basis)
        # Higher lr for selector logits & basis helps discrete routing converge crisply
        sb_params, base_params = [], []
        for n, p in model.named_parameters():
            if "sel_logits" in n or "basis_raw" in n:
                sb_params.append(p)
            else:
                base_params.append(p)
        opt_m = torch.optim.AdamW(
            [
                {"params": base_params, "lr": lr, "weight_decay": 0.01},
                {"params": sb_params, "lr": lr * 4.0, "weight_decay": 0.0},
            ],
            fused=True,
        )
    elif method in ("seriate_mi", "cse_cosine_mi", "baseline"):
        opt_m = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01, fused=True)
        if method == "seriate_mi":
            rate_model = FormatWeightRateModel(fmt="w158", hidden=16, soft_temp=0.15).cuda()
            rate_model.net = torch.compile(rate_model.net, dynamic=True)
            opt_phi = torch.optim.AdamW(rate_model.net.parameters(), lr=5e-3, weight_decay=0.0)
    else:
        raise ValueError(f"Unknown method={method}")

    target_mods = model.target_linear_modules(include_hash_keys=False)
    train_model = torch.compile(model, dynamic=False)

    warmup = min(150, steps // 10)

    def _lr_lam(s: int) -> float:
        if s < warmup:
            return 0.1 + 0.9 * (s / max(1, warmup))
        p = (s - warmup) / max(1, steps - warmup)
        return 0.08 + 0.46 * (1.0 + math.cos(math.pi * min(1.0, p)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt_m, _lr_lam)

    L = 1024
    # Use bs=16 grad_accum=2 for 13M so VRAM stays super comfy
    eff_bs = 16 if "13M" in preset_name else bs
    grad_accum = max(1, (kb_per_step * 1024) // (eff_bs * L))
    null_final = cfg["key_bits"] - 0.4
    tau_t = torch.tensor(0.80, device="cuda", dtype=torch.float32)
    null_t = torch.tensor(null_final, device="cuda", dtype=torch.float32)

    rng = sampler.make_rng()
    model.train()
    t0 = time.perf_counter()
    ema_ce = None
    last_info = ""

    for step in range(1, steps + 1):
        frac = (step - 1) / max(1, steps - 1)
        tau = 0.80 * ((0.25 / 0.80) ** frac)
        tau_t.fill_(tau)

        if method == "shared_basis":
            sel_tau = 1.0 * ((0.12 / 1.0) ** frac)
            for _, sm in sb_mods:
                sm.sel_tau.fill_(sel_tau)

        if method == "seriate_mi" and step in (250, 550):
            gain = seriate_ffn_hidden_neurons(model, opt_m)
            print(f"  [seriate_mi] step {step}: exact FFN neuron seriation applied! adj_cos_gain={gain:+.4f}", flush=True)

        opt_m.zero_grad(set_to_none=True)
        ce_v = bal_v = 0.0
        for _ in range(grad_accum):
            x_in, y_raw = sampler.sample_batch(rng, bs=eff_bs, L=L)
            xt = torch.from_numpy(x_in).cuda(non_blocking=True)
            yt = torch.from_numpy(y_raw).cuda(non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits, bal, _ = train_model(
                    xt, tau=tau_t, null_thresh=null_t, hard_keys=True, hard_select=True, use_ckpt=("13M" in preset_name)
                )
                ce_bpb = F.cross_entropy(logits.reshape(-1, 256), yt.reshape(-1)) / math.log(2.0)
                loss = (ce_bpb + 0.10 * bal) / grad_accum
            loss.backward()
            ce_v += float(ce_bpb.item()) / grad_accum
            bal_v += float(bal.item()) / grad_accum

        if method == "seriate_mi" and lam_rate > 0.0:
            if step <= 80:
                if step % 2 == 0:
                    opt_phi.zero_grad(set_to_none=True)
                    r_e, h0_e, z_e = rate_model.compute_losses(target_mods, update_entropy_model=True)
                    r_e.backward()
                    torch.nn.utils.clip_grad_norm_(rate_model.net.parameters(), 1.0)
                    opt_phi.step()
                    last_info = f"R={r_e.item():.3f} H0={h0_e.item():.3f} z={z_e.item()*100:.1f}%"
            else:
                ramp = min(1.0, (step - 80) / 180.0)
                opt_phi.zero_grad(set_to_none=True)
                r_c, h0, zf = rate_model.compute_joint_losses(target_mods)
                ((lam_rate * ramp) * (r_c - beta * h0)).backward()
                torch.nn.utils.clip_grad_norm_(rate_model.net.parameters(), 1.0)
                opt_phi.step()
                last_info = f"R={r_c.item():.3f} H0={h0.item():.3f} z={zf.item()*100:.1f}%"

        elif method == "cse_cosine_mi" and lam_rate > 0.0 and step > 80:
            ramp = min(1.0, (step - 80) / 180.0)
            # Maximize signed-unsigned pairwise cosine agreement inside k=8 groups + preserve H0(W)
            cos_terms = []
            p_hard_sum = torch.zeros(3, device="cuda")
            p_soft_sum = torch.zeros(3, device="cuda")
            tot_n = 0
            centers = torch.tensor([-1.0, 0.0, 1.0], device="cuda")
            for _, m in target_mods:
                W = m.weight.float()
                M_r, N_c = W.shape
                g = W.abs().mean(dim=-1, keepdim=True).clamp_min(1e-5)
                u = W / g
                wq = torch.clamp(torch.round(u), -1.0, 1.0)
                idx = (wq + 1.0).long()
                yh = F.one_hot(idx, 3).float()
                ys = torch.softmax(-((u.unsqueeze(-1) - centers) ** 2) / 0.15, dim=-1)
                p_hard_sum = p_hard_sum + yh.sum(dim=(0, 1))
                p_soft_sum = p_soft_sum + ys.sum(dim=(0, 1))
                tot_n += W.numel()
                # Soft ternary expected value in [-1, +1], reshape into k=8 groups: (M, G, 8)
                v_soft = (ys[:, :, 2] - ys[:, :, 0]).reshape(M_r, N_c // 8, 8)
                v_norm = F.normalize(v_soft, dim=-1, eps=1e-4)
                # Adjacent row unsigned cosine agreement |cos(v[m, g], v[m-1, g])| (directly promotes signed CSE sharing!)
                adj_cos = (v_norm[1:] * v_norm[:-1]).sum(dim=-1).abs().mean()
                cos_terms.append(1.0 - adj_cos)
            p_ste = (p_hard_sum / tot_n) + ((p_soft_sum / tot_n) - (p_soft_sum / tot_n).detach())
            h0 = -(p_ste * torch.log2(p_ste.clamp_min(1e-8))).sum()
            cse_loss = sum(cos_terms) / len(cos_terms)
            ((lam_rate * ramp) * (cse_loss - 0.5 * beta * h0)).backward()
            last_info = f"1-cos={cse_loss.item():.3f} H0={h0.item():.3f} z={p_ste[1].item()*100:.1f}%"

        if math.isfinite(ce_v) and ce_v < 15.0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            opt_m.step()
        sched.step()
        ema_ce = ce_v if ema_ce is None else (0.95 * ema_ce + 0.05 * ce_v)

        if step % 200 == 0 or step == steps:
            el = time.perf_counter() - t0
            sps = step / max(1e-3, el)
            print(
                f"  [{run_tag:26s}] {step:5d}/{steps} | ema={ema_ce:.4f} bal={bal_v:.3f} | {last_info} | {sps:.2f} st/s ({el/60:.1f}m)",
                flush=True,
            )

    train_sec = time.perf_counter() - t0
    ev_ac = eval_suite_ac_fmt(model, EVAL_4DOMAIN, n_blocks=16)

    if method == "shared_basis":
        w_audit = evaluate_shared_basis_model(model, sb_mods)
    else:
        cal_rm = FormatWeightRateModel(fmt="w158", hidden=16, soft_temp=0.15).cuda()
        if rate_model is not None:
            clean_sd = {k.replace("_orig_mod.", ""): v for k, v in rate_model.state_dict().items()}
            cal_rm.load_state_dict(clean_sd, strict=True)
        calibrate_rate_model(model, cal_rm, steps=120, lr=8e-3)
        w_audit = evaluate_weight_compressibility(model, fmt="w158", rate_model=cal_rm, include_hash_keys=False, run_cse=True)

    if save_ckpt:
        torch.save({"model": model.state_dict(), "method": method, "preset": preset_name}, RESULTS_DIR / f"_ckpt_{run_tag}.pt")

    c8 = w_audit["cse"]["k8"]
    print(
        f"==> [{run_tag}] AC_bpb={ev_ac['mean_bpb']:.4f} (buk={ev_ac['avg_buckets']}/512) | "
        f"zero={w_audit['entropy']['zero_pct']:.1f}% H0={w_audit['entropy']['H0_bpw']:.4f} | "
        f"best_bpw={w_audit['best_lossless_bpw']:.4f} ({w_audit['best_lossless_mb']:.3f} MB) | "
        f"zstd={w_audit['classical']['zstd19_best_bpw']:.4f} | dStruct={w_audit['structural_gain']['delta_struct_best_bpw']:+.4f} | "
        f"dPerm_zstd={w_audit['permutation_null']['delta_perm_zstd19']:+.4f} | "
        f"CSE_k8={c8['total_adders']/1e6:.3f}M ({c8['adds_per_nnz']:.4f}/NNZ)",
        flush=True,
    )

    del model, train_model, opt_m
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "tag": run_tag,
        "method": method,
        "preset": preset_name,
        "steps": steps,
        "n_basis": n_basis if method == "shared_basis" else None,
        "lam_rate": lam_rate,
        "beta": beta,
        "train_sec": round(train_sec, 1),
        "final_ema_ce": round(float(ema_ce), 4),
        "eval_4domain_ac": ev_ac,
        "weight_audit": w_audit,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", required=True, choices=["track2", "track3"])
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True

    out_path = Path(args.out) if args.out else (RESULTS_DIR / f"{args.suite}_w158_results.json")
    existing = {}
    if out_path.exists():
        for r in json.loads(out_path.read_text()).get("results", []):
            existing[r["tag"]] = r

    sampler = FourDomainSampler(DOMAINS_TRAIN, seed=20261201)
    if args.suite == "track2":
        jobs = [
            dict(tag="2A_seriate_mi_1.50", method="seriate_mi", preset_name="6.7M_2L_SubLN", lam_rate=1.50, beta=1.0),
            dict(tag="2B_shared_basis_R32", method="shared_basis", preset_name="6.7M_2L_SubLN", n_basis=32, lam_rate=0.0),
            dict(tag="2B_shared_basis_R16", method="shared_basis", preset_name="6.7M_2L_SubLN", n_basis=16, lam_rate=0.0),
            dict(tag="2C_cse_cosine_mi_1.0", method="cse_cosine_mi", preset_name="6.7M_2L_SubLN", lam_rate=1.0, beta=1.0),
        ]
    else:  # track3: iso-compressed-bits 13M vs 6.7M scaling!
        jobs = [
            dict(tag="3_13M_baseline", method="baseline", preset_name="13M_2L_SubLN", lam_rate=0.0),
            dict(tag="3_13M_shared_basis_R16", method="shared_basis", preset_name="13M_2L_SubLN", n_basis=16, lam_rate=0.0),
            dict(tag="3_13M_shared_basis_R32", method="shared_basis", preset_name="13M_2L_SubLN", n_basis=32, lam_rate=0.0),
        ]

    results = list(existing.values())
    done = set(existing.keys())
    for j in jobs:
        if j["tag"] in done:
            print(f"[SKIP] {j['tag']} already in {out_path}", flush=True)
            continue
        r = run_experiment(steps=args.steps, sampler=sampler, **j)
        results.append(r)
        done.add(j["tag"])
        out_path.write_text(
            json.dumps(
                {"study": args.suite, "gpu": torch.cuda.get_device_name(0), "steps": args.steps, "results": results},
                indent=2,
            )
        )
        print(f"Saved ({len(results)} jobs) -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
