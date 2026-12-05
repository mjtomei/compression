#!/usr/bin/env python3
"""Unified Hardware-Accurate HBM Streaming MoE Models (<=10% and <=100% HBM3E Tiers).

Implements two clean, vectorized, O(1)-in-N_experts block-routed MoE families:
  1. `WireGatherMoE`: 100% byte-parallel (ZERO serial recurrence -> multi-TB/s HBM line rate!)
     - Causal multi-tap wire-gather + 5 zero-MAC delta/n-gram LUTs
     - 1, 2, or 3 ternary W1.58 x A4 layers with ReLU^2 + SubLN (~92-97% exact A4==0!)
     - Supports BOTH 2-Nibble 16-sym head (1.15 pJ/B fixed) AND Full-256 sparse byte head (1.80 pJ/B fixed)
     - 16 zero-SRAM Local + Stride-Extrap copy candidates + 16-way 4-Way LRU DirectByteCopy SRAM (17 KB)
  2. `HashFormerV3MiniMoE`: 1-layer RecThenPar (MinGRU + 100%-tied Hash SRAM + ReLU^2 FFN)
     with 8-Expert Block-Routed MoE inside the <=100% HBM3E energy envelope!

All energy/area numbers are anchored directly to our OpenROAD ASAP7 7nm -> 3nm N3E (0.45 V)
measurements (`results/hbm_wg_silicon_pr_results.json` & README Section 3).
"""
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from delta_ternary_bench import DATA_DIR, RESULTS_DIR, TEST_FILES, parallel_mingru_scan
from dwn_byte_lut6 import byte_probs_to_bit_probs
from ema_hashformer_test import RMSNorm, ste_pm1
from frontend_ablation_ema import MultiScaleCausalConv
from run_nand_evo import binary_ac_encode_block
from train_v3_canonical import BENCH_V2_DIR, SILESIA_DIR, compute_copy_lru


def collect_29_files():
    return {
        "Silesia-12": [(p.name, p) for p in sorted(SILESIA_DIR.iterdir()) if p.is_file()],
        "Modern-7": [(p.stem.replace("heldout_", ""), p) for p in sorted(BENCH_V2_DIR.glob("heldout_*.bin"))],
        "Orig-10": [(k, Path(v)) for k, v in TEST_FILES.items() if Path(v).exists()],
    }


def nibble_probs_to_bit_probs(p_hi: np.ndarray, p_lo: np.ndarray, raw_bytes: np.ndarray) -> np.ndarray:
    """Exact chain rule P(b) = P(hi) * P(lo|hi) -> 8 conditional bit probs for bit-exact Binary AC."""
    L = len(raw_bytes)
    bit_p = np.empty((L, 8), dtype=np.float64)
    idx = np.arange(L)
    for half, probs in ((0, p_hi.astype(np.float64)), (1, p_lo.astype(np.float64))):
        nib = ((raw_bytes >> 4) & 0xF) if half == 0 else (raw_bytes & 0xF)
        bit_p[:, half * 4 + 0] = np.clip(probs[:, 8:16].sum(axis=1), 1e-6, 1.0 - 1e-6)
        b3 = (nib >> 3) & 1
        base = b3 * 8
        tot = np.array([probs[i, base[i] : base[i] + 8].sum() for i in range(L)])
        one = np.array([probs[i, base[i] + 4 : base[i] + 8].sum() for i in range(L)])
        bit_p[:, half * 4 + 1] = np.clip(one / np.maximum(tot, 1e-12), 1e-6, 1.0 - 1e-6)
        base = (nib >> 2) * 4
        tot = np.array([probs[i, base[i] : base[i] + 4].sum() for i in range(L)])
        one = np.array([probs[i, base[i] + 2 : base[i] + 4].sum() for i in range(L)])
        bit_p[:, half * 4 + 2] = np.clip(one / np.maximum(tot, 1e-12), 1e-6, 1.0 - 1e-6)
        base = (nib >> 1) * 2
        tot = probs[idx, base] + probs[idx, base + 1]
        bit_p[:, half * 4 + 3] = np.clip(probs[idx, base + 1] / np.maximum(tot, 1e-12), 1e-6, 1.0 - 1e-6)
    return bit_p.reshape(-1)


def _po2_ste(x: torch.Tensor, min_val: float = 1e-5) -> torch.Tensor:
    """Round positive scale tensor to exact power of 2 (`2^k`) with STE (eliminates BOOTH4_MUL12!)."""
    xc = x.clamp_min(min_val)
    po2 = torch.pow(2.0, torch.round(torch.log2(xc)))
    return x + (po2 - x).detach()


class ShiftNorm(nn.Module):
    """Hardware Shift-Only L1 Abs-Mean Norm (ZERO SQ12 squarers, ZERO BOOTH4_MUL12 multipliers!).

    Normalizes by exact power-of-2 of mean(|x|) and multiplies by power-of-2 learned gain -> pure
    abs-sum + barrel shift (~12 fJ/lane vs 88.9 fJ/lane for RMSNorm!).
    """

    def __init__(self, d: int, eps: float = 1e-5):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        abs_mean = x.float().abs().mean(dim=-1, keepdim=True) + self.eps
        inv_s = _po2_ste(1.0 / abs_mean, min_val=1e-4)
        # Signed power-of-2 gain (preserves sign + power-of-2 magnitude)
        w_sign = torch.where(self.w >= 0, torch.ones_like(self.w), -torch.ones_like(self.w))
        w_mag = _po2_ste(self.w.abs(), min_val=1.0 / 32.0)
        w_ste = self.w + (w_sign * w_mag - self.w).detach()
        return (x.float() * inv_s * w_ste.float()).to(x.dtype)


def make_norm(d: int, shift_only: bool = False) -> nn.Module:
    return ShiftNorm(d) if shift_only else RMSNorm(d)


def _chunk32_stats_and_l1(u: torch.Tensor, compute_pct: bool = False) -> tuple[torch.Tensor, float, float]:
    """Compute Chunk32 Group-L1 loss (for 32-col zero-skip); only syncs .item() when compute_pct=True!"""
    D = u.shape[-1]
    u_f = u.float()
    if D >= 32 and (D % 32 == 0):
        ug = u_f.view(*u_f.shape[:-1], D // 32, 32)
        c32_l1 = torch.sqrt(ug.pow(2).sum(dim=-1) + 1e-8).mean()
    else:
        c32_l1 = u_f.abs().mean()
    if not compute_pct:
        return c32_l1, 0.0, 0.0
    with torch.no_grad():
        sc = u_f.abs().amax(dim=-1, keepdim=True).clamp_min(1e-5) / 7.0
        q = torch.round(u_f / sc).clamp(-7, 7)
        act_z = float((q == 0).float().mean().item() * 100.0)
        if D >= 32 and (D % 32 == 0):
            qg = q.view(*q.shape[:-1], D // 32, 32)
            c32_z = float((qg == 0).all(dim=-1).float().mean().item() * 100.0)
        else:
            c32_z = act_z
    return c32_l1, act_z, c32_z


class StackedBitLinearMoE(nn.Module):
    """Vectorized E-Expert W1.58 Ternary x A4 (INT4 [-7,+7]) linear layer.

    Runs in O(1) time w.r.t. n_experts via single fused `torch.bmm` on selected expert weights!
    Supports:
      - `cur_zero_frac` (0.0 = standard BitNet ~38%z; 0.65 = exact `sp65` adaptive-threshold STE!)
      - `shift_only=True`: power-of-2 per-row rescale (`2^k`) eliminating `BOOTH4_MUL12` (`75.3 -> 8 fJ/row`)!
    """

    def __init__(
        self,
        n_experts: int,
        in_f: int,
        out_f: int,
        act_bits: int = 4,
        bias: bool = False,
        shift_only: bool = False,
    ):
        super().__init__()
        self.n_experts = n_experts
        self.in_f = in_f
        self.out_f = out_f
        self.act_bits = act_bits
        self.qmax = float((1 << (act_bits - 1)) - 1)
        self.shift_only = shift_only
        self.cur_zero_frac = 0.0  # updated dynamically by trainer for sp65 ramp (0.35 -> 0.65)
        # Variation-tolerant FT_BootClamp training & permanent per-chip eval masks (zero compile graph breaks!)
        self.ft_train_enabled = False
        self.ft_row_p_max = 0.05
        self.ft_tile32_prob = 0.25
        self.ft_clean_prob = 0.20
        self.eval_static_mask: torch.Tensor | None = None  # [n_experts, out_f] float32 in {0, 1}
        self.weight = nn.Parameter(torch.empty(n_experts, out_f, in_f))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        self.bias = nn.Parameter(torch.zeros(n_experts, out_f)) if bias else None

    def _quant_tensor(self, w: torch.Tensor):
        if self.cur_zero_frac > 0.0:
            # Exact per-row adaptive-threshold ternary quantization hitting `cur_zero_frac` (e.g. 0.65 = sp65!)
            abs_w = w.abs()
            k_idx = max(1, min(w.shape[-1] - 1, int(round(self.cur_zero_frac * w.shape[-1]))))
            # kthvalue is exact, differentiable-free threshold; STE passes gradients straight through!
            thresh = torch.kthvalue(abs_w.float(), k_idx, dim=-1, keepdim=True).values.to(w.dtype)
            nz_mask = (abs_w > thresh).to(w.dtype)
            wq = torch.sign(w) * nz_mask
            gamma = (abs_w * nz_mask).sum(dim=-1, keepdim=True) / nz_mask.sum(dim=-1, keepdim=True).clamp_min(1.0)
            gamma = gamma.clamp_min(1e-4)
        else:
            gamma = w.abs().mean(dim=-1, keepdim=True).clamp_min(1e-4)
            wq = torch.clamp(torch.round(w / gamma), -1.0, 1.0)
        if self.shift_only:
            gamma = _po2_ste(gamma, min_val=1e-4)
        return wq, gamma

    def quant_weight_all(self):
        return self._quant_tensor(self.weight)

    def weight_zero_pct(self) -> float:
        with torch.no_grad():
            wq, _ = self.quant_weight_all()
            return float((wq == 0).float().mean().item() * 100.0)

    def forward(self, x: torch.Tensor, exp_idx: torch.Tensor) -> torch.Tensor:
        # x: [B, L, in_f], exp_idx: [B] (int64)
        sc = x.abs().amax(dim=-1, keepdim=True).clamp_min(1e-4) / self.qmax
        if self.shift_only:
            sc = _po2_ste(sc, min_val=1e-4)
        xq = torch.clamp(torch.round(x / sc), -self.qmax, self.qmax) * sc
        x_ste = x + (xq - x).detach()

        w_sel = self.weight[exp_idx]  # [B, out_f, in_f]
        wq, gamma = self._quant_tensor(w_sel)
        w_ste = w_sel + (wq * gamma - w_sel).detach()

        y = torch.bmm(x_ste, w_ste.transpose(1, 2))  # [B, L, out_f]
        if self.bias is not None:
            y = y + self.bias[exp_idx].unsqueeze(1)

        # Variation-tolerant BootClamp: static-across-L row & 32-row tile clamping -> deterministic 0.0
        if self.training and self.ft_train_enabled:
            B = y.shape[0]
            dev = y.device
            # Per-batch-item random chip fault rate p ~ Uniform(0, ft_row_p_max), with ft_clean_prob clean chips
            p_chip = torch.rand((B, 1, 1), device=dev, dtype=torch.float32) * self.ft_row_p_max
            is_faulty = (torch.rand((B, 1, 1), device=dev, dtype=torch.float32) >= self.ft_clean_prob).float()
            p_chip = p_chip * is_faulty
            row_alive = (torch.rand((B, 1, self.out_f), device=dev, dtype=torch.float32) >= p_chip).to(y.dtype)
            if self.ft_tile32_prob > 0.0 and self.out_f >= 64:
                n_t = self.out_f // 32
                do_tile = (torch.rand((B, 1, 1), device=dev, dtype=torch.float32) < self.ft_tile32_prob)
                t_idx = torch.randint(0, n_t, (B, 1, 1), device=dev)
                t_grid = torch.arange(n_t, device=dev).view(1, 1, n_t)
                t_kill = do_tile & (t_grid == t_idx)  # [B, 1, n_t]
                t_alive_full = (~t_kill).repeat_interleave(32, dim=-1)
                if self.out_f > n_t * 32:
                    pad = torch.ones((B, 1, self.out_f - n_t * 32), device=dev, dtype=torch.bool)
                    t_alive_full = torch.cat([t_alive_full, pad], dim=-1)
                row_alive = row_alive * t_alive_full.to(y.dtype)
            y = y * row_alive
        elif (not self.training) and (self.eval_static_mask is not None):
            # Permanent per-chip, per-expert static silicon defect map held fixed across all tokens L!
            y = y * self.eval_static_mask[exp_idx].unsqueeze(1).to(y.dtype)
        return y


class BlockHistogramRouterV2(nn.Module):
    """Zero-MAC 28-dim block-prefix histogram router with DeepSeek-V3 auxiliary-loss-free bias balancing.

    Runs ONCE per block on the first 64 bytes -> 0 per-byte router MACs; transmits `ceil(log2(E))`
    bits in block header so encoder and decoder share exact `expert_id` from byte 0.
    """

    def __init__(self, n_experts: int = 16):
        super().__init__()
        self.n_experts = n_experts
        self.net = nn.Sequential(
            nn.Linear(28, 64),
            nn.SiLU(),
            nn.Linear(64, n_experts),
        )
        self.register_buffer("exp_bias", torch.zeros(n_experts))

    @torch.no_grad()
    def extract_features(self, x_in: torch.Tensor) -> torch.Tensor:
        B, L = x_in.shape
        seg = x_in[:, 1 : min(L, 65)].clamp(0, 255)  # [B, S]
        S = seg.shape[1]
        hist = F.one_hot(seg >> 4, 16).float().mean(dim=1)  # 16
        is_zero = (seg == 0).float().mean(dim=1, keepdim=True)
        is_ff = (seg == 255).float().mean(dim=1, keepdim=True)
        is_ascii = ((seg >= 32) & (seg < 127)).float().mean(dim=1, keepdim=True)
        is_hi = (seg >= 128).float().mean(dim=1, keepdim=True)
        feats = [hist, is_zero, is_ff, is_ascii, is_hi]
        for s in (1, 2, 4, 8):
            if S > s:
                eq_s = (seg[:, s:] == seg[:, :-s]).float().mean(dim=1, keepdim=True)
                sm_s = ((seg[:, s:] - seg[:, :-s]).abs() <= 4).float().mean(dim=1, keepdim=True)
            else:
                eq_s = torch.zeros_like(is_zero)
                sm_s = torch.zeros_like(is_zero)
            feats.extend([eq_s, sm_s])
        return torch.cat(feats, dim=-1)  # 16 + 4 + 8 = 28

    def update_balance_bias(self, idx: torch.Tensor):
        if self.n_experts <= 1:
            return
        with torch.no_grad():
            counts = torch.bincount(idx.detach(), minlength=self.n_experts).float()
            frac = counts / max(1.0, float(idx.numel()))
            target = 1.0 / self.n_experts
            self.exp_bias.add_(0.005 * torch.sign(target - frac)).clamp_(-0.25, 0.25)

    def forward(self, x_in: torch.Tensor, temp: float = 1.0, update_bias: bool = False):
        if self.n_experts == 1:
            idx = torch.zeros(x_in.shape[0], dtype=torch.long, device=x_in.device)
            g = torch.ones(x_in.shape[0], device=x_in.device, dtype=torch.float32)
            return idx, g, torch.zeros((), device=x_in.device)

        logits = self.net(self.extract_features(x_in))
        probs = F.softmax(logits / temp, dim=-1)
        idx = (probs + self.exp_bias.unsqueeze(0)).argmax(dim=-1)
        p_sel = probs.gather(1, idx.unsqueeze(1)).squeeze(1)
        g_ste = 1.0 + (p_sel - p_sel.detach())
        if update_bias and self.training:
            self.update_balance_bias(idx)
        load = probs.mean(dim=0)
        lb_loss = self.n_experts * (load * load).sum()
        return idx, g_ste, lb_loss


def set_weight_sparsity(model: nn.Module, zero_frac: float):
    """Set adaptive ternary weight sparsity target (`0.0` = standard BitNet ~38%z; `0.65` = sp65)."""
    for m in model.modules():
        if isinstance(m, StackedBitLinearMoE):
            m.cur_zero_frac = float(zero_frac)


def get_faultable_moe_layers(model: nn.Module, include_head: bool = False) -> list[tuple[str, StackedBitLinearMoE]]:
    """Return all internal StackedBitLinearMoE layers subject to boot-BIST static clamping."""
    layers = []
    for name, mod in model.named_modules():
        if isinstance(mod, StackedBitLinearMoE):
            if (not include_head) and (name == "head" or name.endswith(".head")):
                continue
            layers.append((name, mod))
    return layers


def set_ft_bootclamp_train(
    model: nn.Module,
    enabled: bool = True,
    row_p_max: float = 0.05,
    tile32_prob: float = 0.25,
    clean_prob: float = 0.20,
    include_head: bool = False,
):
    """Enable/disable compile-friendly FT_BootClamp variation-tolerant training masks."""
    for _, mod in get_faultable_moe_layers(model, include_head=include_head):
        mod.ft_train_enabled = bool(enabled)
        mod.ft_row_p_max = float(row_p_max)
        mod.ft_tile32_prob = float(tile32_prob)
        mod.ft_clean_prob = float(clean_prob)
        mod.eval_static_mask = None


def set_ft_bootclamp_eval(
    model: nn.Module,
    fault_type: str = "clean",
    severity: float = 0.0,
    seed: int = 0,
    device: str | torch.device = "cuda",
    include_head: bool = False,
) -> dict:
    """Install one permanent per-chip, per-expert static BootClamp defect map across all faultable layers.

    Supported `fault_type`:
      - `"clean"`: clear all eval masks
      - `"row_clamp"`: independent Bernoulli(severity) dead rows per expert & layer (permanent across all blocks!)
      - `"tile32_clamp"`: kill exactly `int(severity)` random 32-row tiles per expert across faultable layers
    """
    layers = get_faultable_moe_layers(model, include_head=include_head)
    for _, mod in layers:
        mod.eval_static_mask = None
    if fault_type == "clean" or severity <= 0:
        return {"fault_type": "clean", "severity": 0.0, "clamped_rows_pct": 0.0}

    rng = np.random.default_rng(seed)
    tot_rows = 0
    dead_rows = 0

    if fault_type == "row_clamp":
        for _, mod in layers:
            alive = (rng.random((mod.n_experts, mod.out_f)) >= float(severity)).astype(np.float32)
            mod.eval_static_mask = torch.from_numpy(alive).to(device)
            tot_rows += alive.size
            dead_rows += int((alive < 0.5).sum())
    elif fault_type == "tile32_clamp":
        k_tiles = int(round(severity))
        # Build tile catalog per expert (all separate PG_HDR experts have independent physical silicon!)
        n_exp = layers[0][1].n_experts
        masks = {nm: np.ones((mod.n_experts, mod.out_f), dtype=np.float32) for nm, mod in layers}
        tile_cat = []
        for nm, mod in layers:
            n_t = max(1, mod.out_f // 32)
            for ti in range(n_t):
                tile_cat.append((nm, ti * 32, min(mod.out_f, (ti + 1) * 32)))
        k_eff = min(k_tiles, len(tile_cat))
        for e in range(n_exp):
            chosen = rng.choice(len(tile_cat), size=k_eff, replace=False)
            for idx in chosen:
                nm, r0, r1 = tile_cat[idx]
                masks[nm][e, r0:r1] = 0.0
        for nm, mod in layers:
            arr = masks[nm]
            mod.eval_static_mask = torch.from_numpy(arr).to(device)
            tot_rows += arr.size
            dead_rows += int((arr < 0.5).sum())
    else:
        raise ValueError(f"Unknown fault_type: {fault_type}")

    return {
        "fault_type": fault_type,
        "severity": float(severity),
        "clamped_rows_pct": round(100.0 * dead_rows / max(1, tot_rows), 3),
    }


def _pg_route_mult(n_experts: int) -> float:
    if n_experts <= 1:
        return 1.00
    if n_experts <= 16:
        return 1.08
    if n_experts <= 32:
        return 1.12
    return 1.15


def _signoff_7nm_energy_and_area(
    dense_macs: int,
    sparse_mac_layers: list[tuple[int, float, float]],  # (nom_macs, w_zero_pct, chunk32_zero_pct)
    dense_w_zero_pct: float,
    n_experts: int,
    n_rescale_rows: int,
    n_norm_lanes: int,
    n_relu2_ch: int,
    n_mingru_ch: int,
    is_nibble: bool,
    shift_only: bool,
    shift_norm: bool | None = None,
    shift_rescale: bool | None = None,
    is_hfv3: bool = False,
) -> dict:
    """EXACT Signoff-Calibrated 7nm ASAP7 v6-ECO (0.40V 4.8s -> 0.38V 2.0s FT_BootClamp MEP, 55C)
    & v5 legacy reference + 3nm (0.40x) full-chip energy/area calculator!

    Anchored directly to `FT_BOOTCLAMP_V6_ECO_TRAINING_HANDOFF.md` & `asap7_v6_eco_signoff_pareto.json`:
      - v6-ECO matmul: 1.10x v5 (0.270 / 0.190 fJ/MAC @ 38%z / sp65)
      - v6-ECO row_rescale: 60.2 fJ/row (0.799x v5) or 8.0 fJ/row (`shift_rescale=True`)
      - v6-ECO rmsnorm: 78.4 fJ/lane (0.882x v5) or 12.0 fJ/lane (`shift_norm=True`)
      - v6-ECO conv_mingru: 259.7 fJ/ch (0.765x v5); relu2: 3.9 fJ/ch (0.656x v5)
      - v6-ECO HFV3 fe_be: 36 pJ/B (-92.4% copy_gate!); WireGather nibble fe_be: 70 pJ/B; full256 WG: 139 pJ/B
      - v6-ECO logic leak: 1.28x v5 (RVT_OVD 130.1x sleep cut)
      - 2.0-sigma FT_BootClamp MEP (0.38V): 0.851x of 4.8-sigma @ 0.40V (-14.9% energy, +75% speed!)
    """
    use_shift_norm = shift_only if shift_norm is None else bool(shift_norm)
    use_shift_rescale = shift_only if shift_rescale is None else bool(shift_rescale)

    def _mac_fj_v5(wz_pct: float) -> float:
        nz = max(0.10, 1.0 - wz_pct / 100.0)
        return 0.080 + 0.266 * nz

    e_mm_dense_v5 = dense_macs * _mac_fj_v5(dense_w_zero_pct) * 1e-6
    e_mm_sparse_v5 = 0.0
    tot_sparse_nom = 0
    for nom, wz, c32z in sparse_mac_layers:
        tot_sparse_nom += nom
        skip_factor = max(0.06, 0.80 * (1.0 - c32z / 100.0))
        e_mm_sparse_v5 += nom * _mac_fj_v5(wz) * skip_factor * 1e-6
    e_matmul_v5 = e_mm_dense_v5 + e_mm_sparse_v5

    # v5 baseline non-matmul & leakage (kept for continuity + exact lk_mult_v6_eco=1.28 anchor)
    rs_v5 = n_rescale_rows * (8.0 if use_shift_rescale else 75.3) * 1e-6
    rn_v5 = n_norm_lanes * (12.0 if use_shift_norm else 88.9) * 1e-6
    cm_v5 = n_mingru_ch * 339.5 * 1e-6
    r2_v5 = n_relu2_ch * 5.9 * 1e-6
    nonmm_v5 = rs_v5 + rn_v5 + cm_v5 + r2_v5
    wire_v5 = 0.08 * (e_matmul_v5 + nonmm_v5)
    febe_v5 = 0.070 if is_nibble else 0.139
    act_mm_lk_v5 = 0.15 * e_matmul_v5
    sleep_mm_lk_v5 = act_mm_lk_v5 * (max(0, n_experts - 1) / 130.1)
    act_nm_lk_v5 = 0.14 * nonmm_v5
    lk_v5 = act_mm_lk_v5 + sleep_mm_lk_v5 + act_nm_lk_v5 + 0.001
    tot_v5_raw = e_matmul_v5 + nonmm_v5 + wire_v5 + febe_v5 + lk_v5

    # Frozen v6-ECO physical macro signoff (matches asap7_v6_eco_signoff_pareto.json!)
    e_matmul_v6 = e_matmul_v5 * 1.10
    rs_v6 = n_rescale_rows * (8.0 if use_shift_rescale else 60.16) * 1e-6   # 0.799x of 75.3
    rn_v6 = n_norm_lanes * (12.0 if use_shift_norm else 78.42) * 1e-6      # 0.8821x of 88.9
    cm_v6 = n_mingru_ch * 259.65 * 1e-6                                    # 0.7648x of 339.5
    r2_v6 = n_relu2_ch * 3.87 * 1e-6                                       # 0.6564x of 5.9
    nonmm_v6 = rs_v6 + rn_v6 + cm_v6 + r2_v6
    wire_v6 = 0.08 * (e_matmul_v6 + nonmm_v6)
    febe_v6 = 0.036 if is_hfv3 else (0.070 if is_nibble else 0.139)
    lk_v6_ovd = lk_v5 * 1.28

    pm = _pg_route_mult(n_experts)
    tot_v6_raw = e_matmul_v6 + nonmm_v6 + wire_v6 + febe_v6 + lk_v6_ovd
    tot_v6_adj_4p8s = tot_v6_raw * pm
    tot_v6_adj_2p5s = tot_v6_adj_4p8s * 0.8704  # 2.5-sigma MEP vs 4.8-sigma @ 0.40V
    tot_v6_adj_2p0s = tot_v6_adj_4p8s * 0.8505  # 2.0-sigma FT_BootClamp MEP (0.38V) vs 4.8-sigma @ 0.40V

    est_3nm_v6_4p8s = tot_v6_adj_4p8s * 0.40 * 1000.0 / 8.0
    est_3nm_v6_2p0s = tot_v6_adj_2p0s * 0.40 * 1000.0 / 8.0

    # 7nm Die Area (anchored to Table 1: 0.40 um^2/MAC @ 38%z, 0.28 um^2/MAC @ sp65 + non-matmul/SRAM/halo)
    tot_active_params = dense_macs + tot_sparse_nom
    tot_params = tot_active_params * n_experts
    avg_nz = max(0.15, 1.0 - dense_w_zero_pct / 100.0)
    um2_per_mac_7nm = 0.125 + 0.443 * avg_nz  # 0.400 @ nz=0.62, 0.280 @ nz=0.35!
    mm_area_7nm_mm2 = tot_params * um2_per_mac_7nm * 1e-6
    norm_rs_area = (0.0 if use_shift_norm else 0.09) + (0.0 if use_shift_rescale else 0.09)
    nonmm_area_7nm_mm2 = (0.35 if is_nibble else 0.55) + (0.45 if n_mingru_ch > 0 else 0.05) + norm_rs_area
    die_7nm_mm2 = mm_area_7nm_mm2 + nonmm_area_7nm_mm2
    die_3nm_mm2 = die_7nm_mm2 * 0.3125  # 1/3.2x N3E scaling

    return {
        # Primary v6-ECO 7nm signoff metrics (including top-level PG/routing mult!)
        "v6_eco_4p8s_040v_raw_pj_b": round(tot_v6_raw * 1000.0, 1),
        "v6_eco_4p8s_040v_adj_pj_b": round(tot_v6_adj_4p8s * 1000.0, 1),
        "v6_eco_2p5s_mep_adj_pj_b": round(tot_v6_adj_2p5s * 1000.0, 1),
        "v6_eco_2p0s_mep_adj_pj_b": round(tot_v6_adj_2p0s * 1000.0, 1),
        "v6_eco_4p8s_3nm_pj_bit": round(est_3nm_v6_4p8s, 2),
        "v6_eco_2p0s_3nm_pj_bit": round(est_3nm_v6_2p0s, 2),
        "pg_route_mult": pm,
        "breakdown_v6_eco_7nm_pj_b": {
            "matmul": round(e_matmul_v6 * 1000.0, 1),
            "row_rescale": round(rs_v6 * 1000.0, 1),
            "norm": round(rn_v6 * 1000.0, 1),
            "conv_mingru": round(cm_v6 * 1000.0, 1),
            "relu2": round(r2_v6 * 1000.0, 1),
            "wires_8pct": round(wire_v6 * 1000.0, 1),
            "fe_be": round(febe_v6 * 1000.0, 1),
            "leak_v6_ovd": round(lk_v6_ovd * 1000.0, 1),
        },
        # Backwards-compatible v6-ECO fields (primary `signoff_7nm_read_nj_b` now reflects v6-ECO 4.8s raw)
        "signoff_7nm_read_nj_b": round(tot_v6_raw, 4),
        "signoff_7nm_leak_nj_b": round(lk_v6_ovd, 4),
        "signoff_3nm_est_pj_bit": round(est_3nm_v6_4p8s, 2),
        "v5_legacy_7nm_raw_pj_b": round(tot_v5_raw * 1000.0, 1),
        "signoff_7nm_die_mm2": round(die_7nm_mm2, 3),
        "signoff_3nm_die_mm2": round(die_3nm_mm2, 3),
        "breakdown_7nm_nj_b": {
            "matmul": round(e_matmul_v6, 4),
            "row_rescale": round(rs_v6, 4),
            "norm": round(rn_v6, 4),
            "conv_mingru": round(cm_v6, 4),
            "relu2": round(r2_v6, 4),
            "wires_8pct": round(wire_v6, 4),
            "fe_be": round(febe_v6, 4),
            "leak_pg130x": round(lk_v6_ovd, 4),
        },
        "shift_only": bool(use_shift_norm and use_shift_rescale),
        "shift_norm": use_shift_norm,
        "shift_rescale": use_shift_rescale,
    }


class WireGatherMoE(nn.Module):
    """100% Byte-Parallel Block-Routed WireGather MoE (Zero Recurrence -> Multi-TB/s HBM Line Rate!)."""

    TAPS_8 = (1, 2, 3, 4, 6, 8, 12, 16)
    TAPS_12 = (1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 24, 32)
    TAPS_16 = (1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 16, 20, 24, 32, 48, 64)
    LOCAL_OFFS = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32)

    def __init__(
        self,
        n_taps: int = 8,
        d_nb: int = 8,
        hidden_dims: tuple[int, ...] = (128,),
        n_experts: int = 32,
        head_type: str = "nibble",
        copy_key_bits: int = 9,
        copy_ways: int = 4,
        shift_only: bool = False,
        shift_norm: bool | None = None,
        shift_rescale: bool | None = None,
    ):
        super().__init__()
        self.taps = self.TAPS_8 if n_taps == 8 else (self.TAPS_12 if n_taps == 12 else self.TAPS_16)
        self.n_taps = len(self.taps)
        self.d_nb = d_nb
        self.d_in = self.n_taps * d_nb
        self.hidden_dims = tuple(hidden_dims)
        self.n_experts = n_experts
        self.head_type = head_type
        self.copy_key_bits = copy_key_bits
        self.copy_ways = copy_ways
        self.shift_norm = shift_only if shift_norm is None else bool(shift_norm)
        self.shift_rescale = shift_only if shift_rescale is None else bool(shift_rescale)
        self.shift_only = bool(self.shift_norm and self.shift_rescale)

        self.nb_emb = nn.Embedding(257, d_nb)
        # 5 Zero-MAC hardware lookup tables (pure index -> add, 0 ternary MACs!)
        self.bi_emb = nn.Embedding(513, self.d_in)
        self.tri_emb = nn.Embedding(513, self.d_in)
        self.wd2_emb = nn.Embedding(257, self.d_in)
        self.wd4_emb = nn.Embedding(257, self.d_in)
        self.wd8_emb = nn.Embedding(257, self.d_in)
        for e in (self.nb_emb, self.bi_emb, self.tri_emb, self.wd2_emb, self.wd4_emb, self.wd8_emb):
            nn.init.normal_(e.weight, std=0.02)

        self.router = BlockHistogramRouterV2(n_experts=n_experts)
        self.n_in = make_norm(self.d_in, shift_only=self.shift_norm)

        # Stacked W1.58 x A4 expert MLP layers with ReLU^2 + SubLN (or ShiftNorm!)
        self.layers = nn.ModuleList()
        self.norms = nn.ModuleList()
        prev_d = self.d_in
        for hd in self.hidden_dims:
            self.layers.append(StackedBitLinearMoE(n_experts, prev_d, hd, act_bits=4, shift_only=self.shift_rescale))
            self.norms.append(make_norm(hd, shift_only=self.shift_norm))
            prev_d = hd

        out_dim = 64 if head_type == "nibble" else 288  # 256 byte logits + 16 loc + 16 lru
        self.head = StackedBitLinearMoE(n_experts, prev_d, out_dim, act_bits=4, shift_only=self.shift_rescale)

        if head_type == "nibble":
            self.hi_to_lo_lut = nn.Embedding(256 * 16, 16)
            nn.init.zeros_(self.hi_to_lo_lut.weight)
            self.hi_lo_scale = nn.Parameter(torch.zeros(n_experts, 16, 16))
        else:
            self.hi_to_lo_lut = None
            self.hi_lo_scale = None

    @staticmethod
    def _shift(x: torch.Tensor, d: int, fill: int = 256):
        if d <= 0:
            return x
        if d >= x.shape[1]:
            return torch.full_like(x, fill)
        pad = torch.full((x.shape[0], d), fill, dtype=x.dtype, device=x.device)
        return torch.cat([pad, x[:, :-d]], dim=1)

    def forward(
        self,
        x_in: torch.Tensor,
        y_true: torch.Tensor | None = None,
        copy_precomp: tuple[torch.Tensor, torch.Tensor] | None = None,
        temp: float = 1.0,
        update_bias: bool = False,
        collect_stats: bool = False,
    ):
        B, L = x_in.shape
        exp_idx, g_ste, lb_loss = self.router(x_in, temp=temp, update_bias=update_bias)

        # Zero-MAC multi-tap causal wire-gather
        h = torch.cat([self.nb_emb(self._shift(x_in, d - 1, 256)) for d in self.taps], dim=-1)

        # 5 Zero-MAC hardware delta/n-gram LUTs
        x1 = x_in.clamp(0, 255)
        x2 = self._shift(x_in, 1, 256)
        x3 = self._shift(x_in, 2, 256)
        x4 = self._shift(x_in, 3, 256)
        x8 = self._shift(x_in, 7, 256)
        x16 = self._shift(x_in, 15, 256)
        v1, v2, v3, v4, v8, v16 = (x_in < 256), (x2 < 256), (x3 < 256), (x4 < 256), (x8 < 256), (x16 < 256)

        bi_idx = torch.where(v1 & v2, ((x1 * 31) ^ (x2.clamp(0, 255) * 7)) & 511, torch.full_like(x1, 512))
        tri_idx = torch.where(v1 & v2 & v3, ((x1 * 37) ^ (x2.clamp(0, 255) * 13) ^ (x3.clamp(0, 255) * 3)) & 511, torch.full_like(x1, 512))
        wd2_idx = torch.where(v2 & v4, (x2.clamp(0, 255) - x4.clamp(0, 255)) & 255, torch.full_like(x1, 256))
        wd4_idx = torch.where(v4 & v8, (x4.clamp(0, 255) - x8.clamp(0, 255)) & 255, torch.full_like(x1, 256))
        wd8_idx = torch.where(v8 & v16, (x8.clamp(0, 255) - x16.clamp(0, 255)) & 255, torch.full_like(x1, 256))

        h = self.n_in(h + self.bi_emb(bi_idx) + self.tri_emb(tri_idx) + self.wd2_emb(wd2_idx) + self.wd4_emb(wd4_idx) + self.wd8_emb(wd8_idx))

        act_zeros = []
        c32_zeros = []
        c32_l1_sum = torch.zeros((), device=h.device, dtype=torch.float32)
        u = h
        for li, (layer, norm) in enumerate(zip(self.layers, self.norms)):
            u_next = norm(F.relu(layer(u, exp_idx)).square())
            u = u_next
            if self.training or collect_stats:
                c32_l1, az, c32z = _chunk32_stats_and_l1(u, compute_pct=collect_stats)
                c32_l1_sum = c32_l1_sum + c32_l1
                if collect_stats:
                    act_zeros.append(az)
                    c32_zeros.append(c32z)
        c32_l1_mean = c32_l1_sum / max(1, len(self.layers))

        out = self.head(u, exp_idx) * g_ste[:, None, None].to(u.dtype)

        # 16 Zero-SRAM Local + Linear-Stride-Extrapolation Copy Candidates
        loc_cands = [self._shift(x_in, d - 1, 0).clamp(0, 255) for d in self.LOCAL_OFFS]
        loc_valids = [(self._shift(x_in, d - 1, 256) < 256).float() for d in self.LOCAL_OFFS]
        loc_cands.extend([torch.zeros_like(x1), torch.full_like(x1, 255)])
        loc_valids.extend([torch.ones_like(x1, dtype=torch.float32), torch.ones_like(x1, dtype=torch.float32)])
        for s in (1, 2, 4, 8):
            xs = self._shift(x_in, s - 1, 256)
            x2s = self._shift(x_in, 2 * s - 1, 256)
            loc_cands.append((2 * xs.clamp(0, 255) - x2s.clamp(0, 255)) & 255)
            loc_valids.append(((xs < 256) & (x2s < 256)).float())
        lc_byte = torch.stack(loc_cands, dim=-1)
        lc_val = torch.stack(loc_valids, dim=-1)

        if copy_precomp is None:
            c_byte, c_hit = compute_copy_lru(x_in, ngrams=(2, 3, 4, 6), copy_key_bits=self.copy_key_bits, copy_ways=self.copy_ways)
        else:
            c_byte, c_hit = copy_precomp

        if self.head_type == "nibble":
            assert y_true is not None
            l_hi = out[..., :16].float()
            l_lo = out[..., 16:32].float()
            g_loc = F.softplus(out[..., 32:48].float())
            g_lru = F.softplus(out[..., 48:64].float())

            y_hi = (y_true >> 4).clamp(0, 15)
            l_lo = l_lo + self.hi_to_lo_lut((x1 << 4) | y_hi).float()
            exp_hl = self.hi_lo_scale[exp_idx]  # [B, 16, 16]
            l_lo = l_lo + exp_hl.gather(1, y_hi.unsqueeze(-1).expand(-1, -1, 16)).float()

            lc_hi, lc_lo = (lc_byte >> 4).clamp(0, 15), (lc_byte & 0xF).clamp(0, 15)
            l_hi = l_hi.scatter_add(-1, lc_hi, g_loc * lc_val)
            l_lo = l_lo.scatter_add(-1, lc_lo, g_loc * lc_val * (lc_hi == y_hi.unsqueeze(-1)).float())

            c_hi, c_lo = (c_byte >> 4).clamp(0, 15), (c_byte & 0xF).clamp(0, 15)
            l_hi = l_hi.scatter_add(-1, c_hi, g_lru * c_hit)
            l_lo = l_lo.scatter_add(-1, c_lo, g_lru * c_hit * (c_hi == y_hi.unsqueeze(-1)).float())
            preds = (l_hi, l_lo)
        else:
            logits = out[..., :256].float()
            g_loc = F.softplus(out[..., 256:272].float())
            g_lru = F.softplus(out[..., 272:288].float())
            logits = logits.scatter_add(-1, lc_byte, g_loc * lc_val)
            logits = logits.scatter_add(-1, c_byte, g_lru * c_hit)
            preds = logits

        stats = {
            "act_zeros_pct": act_zeros,
            "chunk32_zeros_pct": c32_zeros,
            "chunk32_l1": c32_l1_mean,
            "copy_hit_pct": float((c_hit.sum(dim=-1) > 0).float().mean().item() * 100.0) if collect_stats else 0.0,
            "expert_ids": exp_idx.detach().cpu().tolist() if collect_stats else [],
        }
        return preds, lb_loss, stats

    def hw_report(self, act_zeros_pct: list[float], chunk32_zeros_pct: list[float] | None = None) -> dict:
        """Signoff-calibrated 7nm ASAP7 (0.40V LAGS + PG_HDR_16F_CUST 130.1x) & 3nm (0.40x) report."""
        dims = [self.d_in, *self.hidden_dims, 64 if self.head_type == "nibble" else 288]
        all_layers = [*self.layers, self.head]
        w_zeros = [ly.weight_zero_pct() for ly in all_layers]
        c32_list = chunk32_zeros_pct if chunk32_zeros_pct else [max(0.0, z - 15.0) for z in act_zeros_pct]

        dense_macs = dims[0] * dims[1]
        sparse_layers = []
        tot_nom_active = dense_macs
        eff_macs = float(dense_macs)
        for i in range(1, len(all_layers)):
            nom = dims[i] * dims[i + 1]
            tot_nom_active += nom
            az = act_zeros_pct[i - 1] if (i - 1) < len(act_zeros_pct) else 85.0
            c32z = c32_list[i - 1] if (i - 1) < len(c32_list) else 64.0
            eff_macs += nom * max(0.02, 1.0 - az / 100.0)
            sparse_layers.append((nom, w_zeros[i], c32z))

        n_rescale_rows = sum(dims[1:])
        n_norm_lanes = sum(dims[:-1])
        n_relu2_ch = sum(self.hidden_dims)
        sig = _signoff_7nm_energy_and_area(
            dense_macs=dense_macs,
            sparse_mac_layers=sparse_layers,
            dense_w_zero_pct=w_zeros[0],
            n_experts=self.n_experts,
            n_rescale_rows=n_rescale_rows,
            n_norm_lanes=n_norm_lanes,
            n_relu2_ch=n_relu2_ch,
            n_mingru_ch=0,
            is_nibble=(self.head_type == "nibble"),
            shift_only=self.shift_only,
            shift_norm=self.shift_norm,
            shift_rescale=self.shift_rescale,
            is_hfv3=False,
        )
        return {
            "family": "WireGatherMoE",
            "n_experts": self.n_experts,
            "dims": dims,
            "head_type": self.head_type,
            "active_ternary_params": int(tot_nom_active),
            "total_ternary_params": int(tot_nom_active * self.n_experts),
            "eff_macs_per_byte": int(round(eff_macs)),
            "w_zero_pct": [round(z, 1) for z in w_zeros],
            "act_zero_pct": [round(z, 1) for z in act_zeros_pct],
            "chunk32_zero_pct": [round(z, 1) for z in c32_list],
            **sig,
        }

    def export_expert0_w158_npz(self, path: Path):
        """Export REAL W1.58 ternary {-1, 0, +1} weights of Expert 0 for OpenROAD P&R."""
        arrays = {}
        with torch.no_grad():
            for i, ly in enumerate(self.layers):
                wq, _ = ly.quant_weight_all()
                arrays[f"w{i+1}"] = wq[0].cpu().numpy().astype(np.int8)
            wq_h, _ = self.head.quant_weight_all()
            arrays["head"] = wq_h[0].cpu().numpy().astype(np.int8)
        np.savez(path, **arrays)


class HashFormerV3MiniMoE(nn.Module):
    """1-Layer RecThenPar + 100%-Tied Hash SRAM + 4-Way LRU Copy + Block-Routed MoE inside <=100% HBM3E!

    Directly tests how much 1 tiny recurrent MinGRU + Hash SRAM layer beats pure-parallel WireGather
    at exact iso-100% HBM3E energy (~225K active MACs/byte -> ~3.9 pJ/bit @ 3nm 0.45 V).
    """

    def __init__(
        self,
        d_model: int = 144,
        n_heads: int = 8,
        d_ff: int = 576,
        n_experts: int = 8,
        key_bits: int = 9,
        val_bits: int = 16,
        copy_key_bits: int = 9,
        copy_ways: int = 4,
        use_stride_lut: bool = False,
        shift_only: bool = False,
        shift_norm: bool | None = None,
        shift_rescale: bool | None = None,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_ff = d_ff
        self.n_experts = n_experts
        self.key_bits = key_bits
        self.val_bits = val_bits
        self.copy_key_bits = copy_key_bits
        self.copy_ways = copy_ways
        self.use_stride_lut = use_stride_lut
        self.shift_norm = shift_only if shift_norm is None else bool(shift_norm)
        self.shift_rescale = shift_only if shift_rescale is None else bool(shift_rescale)
        self.shift_only = bool(self.shift_norm and self.shift_rescale)
        self.head_type = "full256"

        self.emb = nn.Embedding(257, d_model)
        self.bi_emb = nn.Embedding(513, d_model)
        nn.init.normal_(self.bi_emb.weight, std=0.02)
        if use_stride_lut:
            self.tri_emb = nn.Embedding(513, d_model)
            self.wd2_emb = nn.Embedding(257, d_model)
            self.wd4_emb = nn.Embedding(257, d_model)
            self.wd8_emb = nn.Embedding(257, d_model)
            for e in (self.tri_emb, self.wd2_emb, self.wd4_emb, self.wd8_emb):
                nn.init.normal_(e.weight, std=0.02)
        else:
            self.tri_emb = self.wd2_emb = self.wd4_emb = self.wd8_emb = None
        self.router = BlockHistogramRouterV2(n_experts=n_experts)

        # Stage 1: MultiScaleCausalConv + Block-Routed MinGRU (SubLN or ShiftNorm)
        self.n_rec = make_norm(d_model, shift_only=self.shift_norm)
        self.dw_conv = MultiScaleCausalConv(d_model)
        self.rec_k = StackedBitLinearMoE(n_experts, d_model, d_model, act_bits=4, bias=True, shift_only=self.shift_rescale)
        self.rec_v = StackedBitLinearMoE(n_experts, d_model, d_model, act_bits=4, shift_only=self.shift_rescale)
        hor = torch.exp(torch.linspace(math.log(1.5), math.log(512.0), d_model))
        z = 1.0 / hor
        with torch.no_grad():
            self.rec_k.bias.copy_(torch.log(z / (1.0 - z)).unsqueeze(0).expand(n_experts, -1))
        self.n_rec_sub = make_norm(d_model, shift_only=self.shift_norm)
        self.rec_out = StackedBitLinearMoE(n_experts, d_model, d_model, act_bits=4, shift_only=self.shift_rescale)

        # Stage 2: 100%-Tied Hash SRAM || ReLU^2 FFN (SubLN or ShiftNorm)
        self.n_par = make_norm(d_model, shift_only=self.shift_norm)
        self.q_proj = StackedBitLinearMoE(n_experts, d_model, n_heads * key_bits, act_bits=4, bias=True, shift_only=self.shift_rescale)
        self.v_proj = StackedBitLinearMoE(n_experts, d_model, n_heads * val_bits, act_bits=4, shift_only=self.shift_rescale)
        self.v_scale = nn.Parameter(torch.full((1, 1, n_heads, 1), 0.35))
        self.h_out = StackedBitLinearMoE(n_experts, n_heads * val_bits, d_model, act_bits=4, shift_only=self.shift_rescale)

        self.w1 = StackedBitLinearMoE(n_experts, d_model, d_ff, act_bits=4, shift_only=self.shift_rescale)
        self.n_ff_sub = make_norm(d_ff, shift_only=self.shift_norm)
        self.w2 = StackedBitLinearMoE(n_experts, d_ff, d_model, act_bits=4, shift_only=self.shift_rescale)

        self.norm = make_norm(d_model, shift_only=self.shift_norm)
        head_out = 256 + 32 if use_stride_lut else 256 + 16
        self.head = StackedBitLinearMoE(n_experts, d_model, head_out, act_bits=4, shift_only=self.shift_rescale)

    def _hash_train(self, ha, exp_idx, tau, null_thresh, hard_select: bool):
        B, L, _ = ha.shape
        qr = self.q_proj(ha, exp_idx).reshape(B, L, self.n_heads, self.key_bits)
        vr = self.v_proj(ha, exp_idx).reshape(B, L, self.n_heads, self.val_bits)
        bal = torch.tanh(qr.float()).mean(dim=(0, 1)).pow(2).mean()
        q = ste_pm1(qr)
        v = ste_pm1(vr)
        qh = q.permute(0, 2, 1, 3)
        ks = torch.zeros_like(q); ks[:, 1:] = q[:, :-1]
        kh = ks.permute(0, 2, 1, 3)
        vh = v.permute(0, 2, 1, 3)
        sim = torch.matmul(qh.to(torch.bfloat16), kh.to(torch.bfloat16).transpose(-2, -1)).float()
        pos = torch.arange(L, device=ha.device, dtype=torch.float32)
        scores = (sim + 1.20 * (pos / max(1, L - 1))[None, None, None, :]) / tau
        s_idx = torch.arange(L, device=ha.device)[None, :]
        t_idx = torch.arange(L, device=ha.device)[:, None]
        scores = scores.masked_fill(((s_idx == 0) | (s_idx > t_idx))[None, None, :, :], float("-inf"))
        if isinstance(null_thresh, torch.Tensor):
            nl = (null_thresh / tau).to(device=ha.device, dtype=torch.float32).reshape(1, 1, 1, 1)
        else:
            nl = torch.as_tensor(null_thresh / tau, device=ha.device, dtype=torch.float32).reshape(1, 1, 1, 1)
        cat = torch.cat([scores, nl.expand(B, self.n_heads, L, 1)], dim=-1)
        a_soft = torch.softmax(cat, dim=-1)
        if hard_select:
            a_hard = torch.zeros_like(a_soft).scatter_(-1, cat.argmax(-1, keepdim=True), 1.0)
            a = a_hard + (a_soft - a_soft.detach())
        else:
            a = a_soft
        y = torch.matmul(a[..., :L].to(v.dtype), vh) * self.v_scale.permute(0, 2, 1, 3).to(v.dtype)
        return self.h_out(y.transpose(1, 2).reshape(B, L, self.n_heads * self.val_bits), exp_idx), bal

    @torch.inference_mode()
    def _hash_exact_sram(self, ha, exp_idx):
        B, L, _ = ha.shape
        qr = self.q_proj(ha, exp_idx).reshape(B, L, self.n_heads, self.key_bits)
        vr = self.v_proj(ha, exp_idx).reshape(B, L, self.n_heads, self.val_bits)
        q = ste_pm1(qr); v = ste_pm1(vr)
        pw = 1 << torch.arange(self.key_bits, device=ha.device, dtype=torch.int64)
        qa = ((q > 0).to(torch.int64) * pw).sum(-1).cpu().numpy()
        ns = 1 << self.key_bits
        hp = np.full((B, L, self.n_heads), -1, dtype=np.int64)
        uniq = []
        for bi in range(B):
            for hi in range(self.n_heads):
                tab = np.full(ns, -1, dtype=np.int64)
                for t in range(1, L):
                    tab[qa[bi, t - 1, hi]] = t
                    hp[bi, t, hi] = tab[qa[bi, t, hi]]
                uniq.append(int((tab >= 0).sum()))
        ht = torch.from_numpy(hp).to(ha.device)
        valid = ht >= 0
        b_i = torch.arange(B, device=ha.device)[:, None, None]
        h_i = torch.arange(self.n_heads, device=ha.device)[None, None, :]
        g = v[b_i, ht.clamp(min=0), h_i]
        y = torch.where(valid.unsqueeze(-1), g, torch.zeros_like(g)) * self.v_scale.to(v.dtype)
        return self.h_out(y.reshape(B, L, self.n_heads * self.val_bits), exp_idx), float(np.mean(uniq))

    def forward(
        self,
        x_in: torch.Tensor,
        y_true: torch.Tensor | None = None,
        copy_precomp: tuple[torch.Tensor, torch.Tensor] | None = None,
        tau=0.45,
        null_thresh=8.6,
        hard_select: bool = False,
        exact_sram: bool = False,
        temp: float = 1.0,
        update_bias: bool = False,
        collect_stats: bool = False,
    ):
        exp_idx, g_ste, lb_loss = self.router(x_in, temp=temp, update_bias=update_bias)
        x_prev = torch.cat([torch.full_like(x_in[:, :1], 256), x_in[:, :-1]], dim=1)
        valid_bi = (x_in < 256) & (x_prev < 256)
        bi_idx = torch.where(valid_bi, (x_in.clamp(0, 255) * 131 + x_prev.clamp(0, 255) * 17) & 511, torch.full_like(x_in, 512))
        x = self.emb(x_in) + self.bi_emb(bi_idx)
        if self.use_stride_lut:
            x1 = x_in.clamp(0, 255)
            x2 = WireGatherMoE._shift(x_in, 1, 256)
            x3 = WireGatherMoE._shift(x_in, 2, 256)
            x4 = WireGatherMoE._shift(x_in, 3, 256)
            x8 = WireGatherMoE._shift(x_in, 7, 256)
            x16 = WireGatherMoE._shift(x_in, 15, 256)
            v1, v2, v3, v4, v8, v16 = (x_in < 256), (x2 < 256), (x3 < 256), (x4 < 256), (x8 < 256), (x16 < 256)
            tri_idx = torch.where(v1 & v2 & v3, ((x1 * 37) ^ (x2.clamp(0, 255) * 13) ^ (x3.clamp(0, 255) * 3)) & 511, torch.full_like(x1, 512))
            wd2_idx = torch.where(v2 & v4, (x2.clamp(0, 255) - x4.clamp(0, 255)) & 255, torch.full_like(x1, 256))
            wd4_idx = torch.where(v4 & v8, (x4.clamp(0, 255) - x8.clamp(0, 255)) & 255, torch.full_like(x1, 256))
            wd8_idx = torch.where(v8 & v16, (x8.clamp(0, 255) - x16.clamp(0, 255)) & 255, torch.full_like(x1, 256))
            x = x + self.tri_emb(tri_idx) + self.wd2_emb(wd2_idx) + self.wd4_emb(wd4_idx) + self.wd8_emb(wd8_idx)

        hc = F.silu(self.dw_conv(self.n_rec(x)))
        rec_s = parallel_mingru_scan(self.rec_k(hc, exp_idx), self.rec_v(hc, exp_idx)).to(x.dtype)
        x = x + self.rec_out(self.n_rec_sub(rec_s), exp_idx)

        hp = self.n_par(x)
        if exact_sram:
            ao, buks = self._hash_exact_sram(hp, exp_idx)
            bal = torch.zeros((), device=x.device)
        else:
            ao, bal = self._hash_train(hp, exp_idx, tau, null_thresh, hard_select)
            buks = 0.0

        u = self.n_ff_sub(F.relu(self.w1(hp, exp_idx)).square())
        fz = 0.0
        c32z = 0.0
        c32_l1 = torch.zeros((), device=x.device, dtype=torch.float32)
        if self.training or collect_stats:
            c32_l1, fz, c32z = _chunk32_stats_and_l1(u, compute_pct=collect_stats)
        x = x + ao + self.w2(u, exp_idx)

        out = self.head(self.norm(x), exp_idx) * g_ste[:, None, None].to(x.dtype)
        logits = out[..., :256].float()
        if copy_precomp is None:
            c_byte, c_hit = compute_copy_lru(x_in, ngrams=(2, 3, 4, 6), copy_key_bits=self.copy_key_bits, copy_ways=self.copy_ways)
        else:
            c_byte, c_hit = copy_precomp
        if self.use_stride_lut:
            g_loc = F.softplus(out[..., 256:272].float())
            g_lru = F.softplus(out[..., 272:288].float())
            x1 = x_in.clamp(0, 255)
            loc_cands = [WireGatherMoE._shift(x_in, d - 1, 0).clamp(0, 255) for d in WireGatherMoE.LOCAL_OFFS]
            loc_valids = [(WireGatherMoE._shift(x_in, d - 1, 256) < 256).float() for d in WireGatherMoE.LOCAL_OFFS]
            loc_cands.extend([torch.zeros_like(x1), torch.full_like(x1, 255)])
            loc_valids.extend([torch.ones_like(x1, dtype=torch.float32), torch.ones_like(x1, dtype=torch.float32)])
            for s in (1, 2, 4, 8):
                xs = WireGatherMoE._shift(x_in, s - 1, 256)
                x2s = WireGatherMoE._shift(x_in, 2 * s - 1, 256)
                loc_cands.append((2 * xs.clamp(0, 255) - x2s.clamp(0, 255)) & 255)
                loc_valids.append(((xs < 256) & (x2s < 256)).float())
            logits = logits.scatter_add(-1, torch.stack(loc_cands, dim=-1), g_loc * torch.stack(loc_valids, dim=-1))
            logits = logits.scatter_add(-1, c_byte, g_lru * c_hit)
        else:
            g_lru = F.softplus(out[..., 256:272].float())
            logits = logits.scatter_add(-1, c_byte, g_lru * c_hit)

        stats = {
            "act_zeros_pct": [fz],
            "chunk32_zeros_pct": [c32z],
            "chunk32_l1": c32_l1,
            "buckets": buks,
            "copy_hit_pct": float((c_hit.sum(dim=-1) > 0).float().mean().item() * 100.0) if collect_stats else 0.0,
            "expert_ids": exp_idx.detach().cpu().tolist() if collect_stats else [],
        }
        return logits, lb_loss + 5.0 * bal, stats

    def hw_report(self, act_zeros_pct: list[float], chunk32_zeros_pct: list[float] | None = None) -> dict:
        """Signoff-calibrated 7nm ASAP7 (0.40V LAGS + PG_HDR_16F_CUST 130.1x) & 3nm (0.40x) report."""
        d, h, kb, vb, df = self.d_model, self.n_heads, self.key_bits, self.val_bits, self.d_ff
        fz = act_zeros_pct[0] if act_zeros_pct else 95.0
        c32z = chunk32_zeros_pct[0] if chunk32_zeros_pct else max(0.0, fz - 20.0)
        head_out = 288 if self.use_stride_lut else 272
        dense_m = 3 * d * d + d * (h * kb + h * vb) + (h * vb) * d + d * df + d * head_out
        w2_nom = df * d
        tot_nom = dense_m + w2_nom
        eff_m = dense_m + w2_nom * max(0.02, 1.0 - fz / 100.0)

        dense_layers = [self.rec_k, self.rec_v, self.rec_out, self.q_proj, self.v_proj, self.h_out, self.w1, self.head]
        wz_dense = float(np.mean([ly.weight_zero_pct() for ly in dense_layers]))
        wz_w2 = self.w2.weight_zero_pct()

        n_rescale_rows = 3 * d + (h * kb) + (h * vb) + d + df + d + head_out
        n_norm_lanes = 4 * d + df
        sig = _signoff_7nm_energy_and_area(
            dense_macs=dense_m,
            sparse_mac_layers=[(w2_nom, wz_w2, c32z)],
            dense_w_zero_pct=wz_dense,
            n_experts=self.n_experts,
            n_rescale_rows=n_rescale_rows,
            n_norm_lanes=n_norm_lanes,
            n_relu2_ch=df,
            n_mingru_ch=d,
            is_nibble=False,
            shift_only=self.shift_only,
            shift_norm=self.shift_norm,
            shift_rescale=self.shift_rescale,
            is_hfv3=True,
        )
        return {
            "family": "HashFormerV3MiniMoE",
            "n_experts": self.n_experts,
            "d_model": d, "d_ff": df, "n_heads": h,
            "active_ternary_params": int(tot_nom),
            "total_ternary_params": int(tot_nom * self.n_experts),
            "eff_macs_per_byte": int(round(eff_m)),
            "w_zero_pct": [round(wz_dense, 1), round(wz_w2, 1)],
            "act_zero_pct": [round(fz, 1)],
            "chunk32_zero_pct": [round(c32z, 1)],
            **sig,
        }

    def export_expert0_w158_npz(self, path: Path):
        arrays = {}
        with torch.no_grad():
            for nm in ("rec_k", "rec_v", "rec_out", "q_proj", "v_proj", "h_out", "w1", "w2", "head"):
                wq, _ = getattr(self, nm).quant_weight_all()
                arrays[nm] = wq[0].cpu().numpy().astype(np.int8)
        np.savez(path, **arrays)


@torch.inference_mode()
def eval_model_on_files(model: nn.Module, files_dict: dict[str, Path], n_blocks_4k: int = 16, eval_subblocks: bool = True) -> dict:
    """100% Bit-Exact 4 KB Binary AC (+4B hdr + exact router bits) + aligned 512B/128B evaluation."""
    model.eval()
    is_hf = isinstance(model, HashFormerV3MiniMoE)
    is_nib = (getattr(model, "head_type", "full256") == "nibble")
    n_exp = model.n_experts
    router_bits = math.ceil(math.log2(max(1, n_exp)))

    ac_4k = {}
    sub_512 = {}
    sub_128 = {}
    z_lists = None
    c32_lists = None
    h_all = []
    exp_cnt = np.zeros(n_exp, dtype=np.int64)

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for fname, path in files_dict.items():
            if not path.exists():
                continue
            raw = np.frombuffer(path.read_bytes()[: n_blocks_4k * 4096], dtype=np.uint8)
            nb4 = min(len(raw) // 4096, n_blocks_4k)
            if nb4 == 0:
                continue
            data = raw[: nb4 * 4096]
            raw4 = data.reshape(nb4, 4096)
            xin4 = np.empty((nb4, 4096), dtype=np.int64)
            xin4[:, 0] = 256
            xin4[:, 1:] = raw4[:, :-1]
            tot_ac = tot_hdr_bits = 0
            for bi in range(nb4):
                xt = torch.from_numpy(xin4[bi : bi + 1]).cuda()
                yt = torch.from_numpy(raw4[bi : bi + 1].astype(np.int64)).cuda()
                if is_hf:
                    preds, _, st = model(xt, yt, exact_sram=True, collect_stats=True)
                else:
                    preds, _, st = model(xt, yt, collect_stats=True)
                az = st["act_zeros_pct"]
                c32z = st.get("chunk32_zeros_pct", [])
                if z_lists is None:
                    z_lists = [[] for _ in range(len(az))]
                    c32_lists = [[] for _ in range(len(c32z))]
                for i, v in enumerate(az):
                    z_lists[i].append(v)
                for i, v in enumerate(c32z):
                    c32_lists[i].append(v)
                h_all.append(st["copy_hit_pct"])
                for eid in st["expert_ids"]:
                    exp_cnt[eid] += 1

                if is_nib:
                    p_hi = torch.softmax(preds[0][0].float(), dim=-1).cpu().numpy()
                    p_lo = torch.softmax(preds[1][0].float(), dim=-1).cpu().numpy()
                    bp = nibble_probs_to_bit_probs(p_hi, p_lo, raw4[bi])
                else:
                    probs = torch.softmax(preds[0].float(), dim=-1).cpu().numpy()
                    bp = byte_probs_to_bit_probs(probs, raw4[bi])
                ac_b, _ = binary_ac_encode_block(raw4[bi], bp)
                tot_ac += ac_b
                tot_hdr_bits += 32 + router_bits  # 4-byte framing header + exact router expert_id bits
            ac_4k[fname] = round((tot_ac * 8.0 + tot_hdr_bits) / (nb4 * 4096), 4)

            if eval_subblocks:
                nb_s = min(nb4, 8)
                data_s = data[: nb_s * 4096]
                for bsz, out_d in ((512, sub_512), (128, sub_128)):
                    P = 4096 // bsz
                    chunks = data_s.reshape(nb_s * P, bsz)
                    xin_s = np.empty((len(chunks), bsz), dtype=np.int64)
                    xin_s[:, 0] = 256
                    xin_s[:, 1:] = chunks[:, :-1]
                    ce_acc = 0.0
                    for i in range(0, len(chunks), 64):
                        xt = torch.from_numpy(xin_s[i : i + 64]).cuda()
                        yt = torch.from_numpy(chunks[i : i + 64].astype(np.int64)).cuda()
                        if is_hf:
                            preds, _, _ = model(xt, yt, exact_sram=True)
                        else:
                            preds, _, _ = model(xt, yt)
                        if is_nib:
                            ce = (
                                F.cross_entropy(preds[0].float().reshape(-1, 16), (yt >> 4).reshape(-1))
                                + F.cross_entropy(preds[1].float().reshape(-1, 16), (yt & 0xF).reshape(-1))
                            ).item()
                        else:
                            ce = F.cross_entropy(preds.float().reshape(-1, 256), yt.reshape(-1)).item()
                        ce_acc += ce * len(xt)
                    hdr_bits_per_chunk = (8 if bsz <= 128 else 16) + router_bits
                    out_d[fname] = round((ce_acc / len(chunks)) / math.log(2.0) + hdr_bits_per_chunk / bsz, 4)

    mean_z = [round(float(np.mean(zl)), 1) for zl in (z_lists or [])]
    mean_c32 = [round(float(np.mean(cl)), 1) for cl in (c32_lists or [])]
    return {
        "ac_4kb": ac_4k,
        "sub_512b": sub_512,
        "sub_128b": sub_128,
        "act_zeros_pct": mean_z,
        "chunk32_zeros_pct": mean_c32,
        "copy_hit_pct": round(float(np.mean(h_all)), 1) if h_all else 0.0,
        "expert_usage": exp_cnt.tolist(),
        "active_experts": int((exp_cnt > 0).sum()),
    }
