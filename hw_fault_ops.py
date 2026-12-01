#!/usr/bin/env python3
"""Hardware-Aware & Fault-Tolerant Primitives for HashFormerV2 (Epoch 3).

Provides shared, bit-exact STE forward/backward operators used by BOTH:
  - `train_v2_hw_aware.py` (Epoch 3 HW-aware & fault-tolerant training)
  - `eval_hw_fault_robustness.py` (Exact 1-Slot 4 KB AC stress benchmark)

Design invariants:
  1. Zero-fault equivalence: when all fault rates are 0.0, `forward_hw_aware()` matches
     `HashFormerV2.forward()` bit-for-bit (and checkpoints stay 100% state_dict compatible!).
  2. Component 1 (A5 switching & zero-gating): penalizes TC5/Gray5 flips + exact `val==0`
     spatial sparsity on `h_rec_mid`, `act_mid`, `ff_out`, `x` — EXPLICITLY excluding
     `q_proj`, `k_untied_proj`, and `ao` so Hash SRAM bucket utilization stays 210-245/512.
  3. Component 2 (Static variance & defects): per-row or k=8 macro multiplicative gain mismatch,
     M4 StrongARM +/-15mV calibrated analog offset, and stuck-at ternary weight faults.
     Supports both per-step resampling (training) and fixed per-chip masks (eval).
  4. Component 3 (Dynamic near-threshold 0.45V & SEU): exact integer 5-bit A5 bit-flips
     comparing TC5 vs Gray5 (and SM5 sign-magnitude), 16-bit binary Hash SRAM upsets,
     and MinGRU state upsets (both fast transient STE and exact propagating causal scan).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as ckpt

from delta_ternary_bench import parallel_mingru_scan
from ema_hashformer_test import ste_pm1
from train_v2_canonical import BitLinearA, Dense1SlotHashAttn, HashFormerV2, HashFormerV2Block


@dataclass
class HWFaultConfig:
    # Component 2: Static chip variance & manufacturing defects
    gain_sigma: float = 0.0          # Multiplicative gain mismatch std (clipped to [0.7, 1.3])
    gain_mode: str = "row"           # "row" (per output row) or "macro_k8" (per 8-wide M4 macro)
    offset_sigma: float = 0.0        # M4 StrongARM comparator offset (fraction of output RMS)
    p_stuck: float = 0.0             # Stuck-at ternary weight defect rate in {-1, 0, +1}
    static_seed: Optional[int] = None  # None -> resample every step (train); int -> fixed chip (eval)

    # Component 3: Dynamic near-threshold (0.45V) & radiation SEUs
    a5_ber: float = 0.0              # Bit error rate per bit on A5 (INT5) activations
    a5_encoding: str = "gray5"       # "tc5", "gray5", or "sm5"
    sram_ber: float = 0.0            # Bit error rate on 16-bit binary Hash SRAM values
    mingru_ber: float = 0.0          # Bit error rate on MinGRU recurrent state
    mingru_propagate: bool = False   # If True (eval), run exact causal MinGRU scan with propagating SEUs
    protect_hash_keys: bool = False  # Optional training guard: skip A5/stuck faults on q_proj/k_untied_proj

    def any_fault_active(self) -> bool:
        return (
            self.gain_sigma > 0.0
            or self.offset_sigma > 0.0
            or self.p_stuck > 0.0
            or self.a5_ber > 0.0
            or self.sram_ber > 0.0
            or self.mingru_ber > 0.0
        )


# ---------------------------------------------------------------------------
# Component 1: A5 Activity, Bit-Flip & Exact-Zero (val==0) Sparsity Proxies
# ---------------------------------------------------------------------------

def smooth_a5_flip_loss(x: torch.Tensor, qmax: float = 15.0) -> torch.Tensor:
    """Non-oscillating A5 ([-15, +15]) temporal bit-flip proxy (monotonic L1 + 0<->-1 cliff)."""
    xf = x.float()
    sc = xf.abs().amax(dim=-1, keepdim=True).detach().clamp_min(1e-5) / qmax
    q = torch.clamp(xf / sc, -qmax, qmax)
    l1_pull = (q[:, 1:] - q[:, :-1]).abs().mean() / qmax
    s = torch.sigmoid(-q / 0.75)
    return l1_pull + 1.5 * (s[:, 1:] - s[:, :-1]).abs().mean()


def smooth_a5_zero_loss(x: torch.Tensor, qmax: float = 15.0) -> torch.Tensor:
    """Exact-zero (val==0) spatial sparsity push calibrated to INT5 deadzone |q| < 0.5.

    Combines mild scale-detached L1 with a saturating near-zero deadzone pull `tanh(|q|/2.0)`
    so quiet channels snap cleanly into exact `q == 0` (driving OpenROAD VCD zero-gating)
    without compressing large informative peak activations `amax`.
    """
    xf = x.float()
    sc = xf.abs().amax(dim=-1, keepdim=True).detach().clamp_min(1e-5) / qmax
    q_abs = torch.sqrt(torch.clamp(xf / sc, -qmax, qmax).pow(2) + 1e-4) - 1e-2
    return 0.4 * (q_abs.mean() / qmax) + 0.6 * torch.tanh(q_abs / 2.0).mean()


_POPCNT5_NP = np.array([bin(i).count("1") for i in range(32)], dtype=np.float32)


def exact_a5_tensor_metrics(t: torch.Tensor, qmax: float = 15.0) -> dict:
    """Exact INT5 hardware switching & zero-gating proxies on a [B, L, D] activation tensor."""
    tf = t.detach().float()
    sc = tf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-5) / qmax
    q = torch.clamp(torch.round(tf / sc), -15, 15).to(torch.int16).cpu().numpy()

    # 1. 5-bit Two's Complement (TC5)
    u_tc = (q & 0x1F).astype(np.int32)
    tc5 = float(_POPCNT5_NP[u_tc[:, 1:] ^ u_tc[:, :-1]].mean())

    # 2. 5-bit Offset-16 Gray Code (Gray5)
    off = (q + 16).astype(np.int32)
    u_gr = off ^ (off >> 1)
    gray5 = float(_POPCNT5_NP[u_gr[:, 1:] ^ u_gr[:, :-1]].mean())

    # 3. 5-bit Sign-Magnitude (SM5): bit4 = sign (1 if q<0), bits0..3 = |q|
    u_sm = ((q < 0).astype(np.int32) << 4) | np.abs(q).astype(np.int32)
    sm5 = float(_POPCNT5_NP[u_sm[:, 1:] ^ u_sm[:, :-1]].mean())

    eq0_pct = float((q[:, 1:] == q[:, :-1]).mean() * 100.0)
    val0_pct = float((q == 0).mean() * 100.0)
    return {
        "tc5": round(tc5, 4),
        "gray5": round(gray5, 4),
        "sm5": round(sm5, 4),
        "eq0_pct": round(eq0_pct, 2),
        "val0_pct": round(val0_pct, 2),
    }


# ---------------------------------------------------------------------------
# Component 3: Exact 5-Bit Integer Encoding & Bit-Flip Injection (STE)
# ---------------------------------------------------------------------------

def encode_a5_bits(q: torch.Tensor, encoding: str) -> torch.Tensor:
    """Encode integer q in [-15, +15] (int32) into 5-bit unsigned integer u in [0, 31]."""
    if encoding == "tc5":
        return q & 0x1F
    if encoding == "gray5":
        off = q + 16  # [1, 31]
        return off ^ (off >> 1)
    if encoding == "sm5":
        sign = (q < 0).to(torch.int32) << 4
        mag = q.abs().clamp(max=15)
        return sign | mag
    raise ValueError(f"Unknown a5_encoding: {encoding}")


def decode_a5_bits(u: torch.Tensor, encoding: str) -> torch.Tensor:
    """Decode 5-bit unsigned integer u in [0, 31] (int32) back to signed integer in [-16, +15]."""
    if encoding == "tc5":
        return torch.where(u >= 16, u - 32, u)
    if encoding == "gray5":
        g = u
        g = g ^ (g >> 1)
        g = g ^ (g >> 2)
        g = g ^ (g >> 4)
        return g - 16
    if encoding == "sm5":
        sign = (u >> 4) & 1
        mag = u & 0x0F
        return torch.where(sign == 1, -mag, mag)
    raise ValueError(f"Unknown a5_encoding: {encoding}")


_MASK_ORDER = sorted(range(32), key=lambda m: (bin(m).count("1"), m))
_MASK_POPCNT = [bin(m).count("1") for m in _MASK_ORDER]
_CDF_CACHE: dict[tuple[str, float], tuple[torch.Tensor, torch.Tensor]] = {}


def _sample_5bit_flip_mask(shape: torch.Size, device: torch.device, p_ber: float) -> torch.Tensor:
    """Sample exact independent Bernoulli(p_ber) bit-flips across 5 bits in ONE RNG call."""
    key = (str(device), round(float(p_ber), 8))
    cached = _CDF_CACHE.get(key)
    if cached is None:
        probs = [(p_ber ** k) * ((1.0 - p_ber) ** (5 - k)) for k in _MASK_POPCNT]
        cdf = np.cumsum(probs, dtype=np.float64)
        cdf[-1] = 1.0
        cdf_t = torch.tensor(cdf, device=device, dtype=torch.float32)
        lut_t = torch.tensor(_MASK_ORDER, device=device, dtype=torch.int32)
        if len(_CDF_CACHE) > 256:
            _CDF_CACHE.clear()
        _CDF_CACHE[key] = (cdf_t, lut_t)
    else:
        cdf_t, lut_t = cached
    r = torch.rand(shape, device=device, dtype=torch.float32)
    idx = torch.searchsorted(cdf_t, r, right=False).clamp(max=31)
    return lut_t[idx]


def quant_act_a5_seu(
    x: torch.Tensor,
    qmax: float = 15.0,
    p_ber: float = 0.0,
    encoding: str = "gray5",
) -> torch.Tensor:
    """Per-token symmetric A5 quantization with optional exact 5-bit SEU bit-flips (STE backward)."""
    xf = x.float()
    scale = xf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-5) / qmax
    q = torch.clamp(torch.round(xf / scale), -qmax, qmax)
    if p_ber > 0.0:
        qi = q.to(torch.int32)
        u = encode_a5_bits(qi, encoding)
        flip_mask = _sample_5bit_flip_mask(u.shape, u.device, p_ber)
        u_corrupt = u ^ flip_mask
        q_corrupt = decode_a5_bits(u_corrupt, encoding).clamp(-15, 15).to(torch.float32)
        x_q = (q_corrupt * scale).to(x.dtype)
    else:
        x_q = (q * scale).to(x.dtype)
    return x + (x_q - x).detach()


def mingru_scan_with_seu(
    k: torch.Tensor,
    v: torch.Tensor,
    p_ber: float = 0.0,
    encoding: str = "gray5",
    propagate: bool = False,
) -> torch.Tensor:
    """MinGRU scan with optional SEU bit-flips.

    - `propagate=False` (fast O(L) parallel training): injects exact propagating positive
      SEU impulses `eps_t` directly into the linear recurrence `h_t = (1-z_t)*h_{t-1} + z_t*ht_t + eps_t`
      in parallel log-space, plus transient A5 SEU bit-flips on `h_rec`! Because `eps_t` propagates
      through `A = cumsum(log(1-z))`, gradients directly teach `rec_k` to eliminate infinite-horizon
      `z ~= 0` traps and teach `rec_v` to damp extreme `h_rec` outlier peaks!
    - `propagate=True` (exact hardware eval): runs causal step-by-step recurrence where
      transient A5 bit-flips on the stored unipolar state `h[t]` propagate into `h[t+1..]`
      decaying naturally by `(1 - z_t)`!
    """
    if p_ber <= 0.0:
        return parallel_mingru_scan(k, v).to(k.dtype)

    if not propagate:
        k32 = k.float()
        v32 = v.float()
        log_a = -F.softplus(k32)
        log_z = -F.softplus(-k32)
        ht = F.softplus(v32) + 1e-4
        b = torch.exp(log_z) * ht
        A = torch.cumsum(log_a, dim=1)
        log_b0 = torch.log(b.clamp_min(1e-12))
        h_clean = torch.exp(A + torch.logcumsumexp(log_b0 - A, dim=1))
        # Per-token register full-scale (kept differentiable so outlier spikes get damped!)
        h_scale = h_clean.amax(dim=-1, keepdim=True).clamp_min(0.05)
        with torch.no_grad():
            # Effective channel upset rate from 5-bit register BER (capped for training stability)
            p_chan = min(0.05, 5.0 * p_ber)
            hit = (torch.rand_like(b) < p_chan).to(torch.float32)
            # Hardware-calibrated spike magnitudes in [1/15 .. 15/15] * h_scale
            mag_frac = torch.randint(1, 16, b.shape, device=b.device, dtype=torch.int32).float() / 15.0
        eps = hit * mag_frac * (0.3 * h_scale + 0.7 * h_scale.detach())
        log_b_seu = torch.log((b + eps).clamp_min(1e-12))
        h_prop = torch.exp(A + torch.logcumsumexp(log_b_seu - A, dim=1)).to(k.dtype)
        # Also apply transient A5 output-register SEU (STE)
        h_seu = quant_act_a5_seu(h_prop, qmax=15.0, p_ber=p_ber, encoding=encoding).clamp_min(0.0)
        return h_prop + (h_seu - h_prop).detach()

    # Exact causal propagating state SEU (evaluation mode, L=4096)
    with torch.no_grad():
        k32 = k.float()
        v32 = v.float()
        z = torch.sigmoid(k32)
        one_minus_z = 1.0 - z
        ht = F.softplus(v32) + 1e-4
        B, L, D = k32.shape
        out = torch.empty((B, L, D), device=k.device, dtype=torch.float32)
        h_cur = torch.zeros((B, D), device=k.device, dtype=torch.float32)
        # Pre-sample flip masks for entire sequence in one shot on GPU for speed!
        flip_masks = _sample_5bit_flip_mask((B, L, D), k.device, p_ber)
        has_flip = (flip_masks != 0).any(dim=(0, 2)).cpu().numpy()
        for t in range(L):
            h_cur = one_minus_z[:, t] * h_cur + z[:, t] * ht[:, t]
            if has_flip[t]:
                fm = flip_masks[:, t]  # [B, D]
                sc = h_cur.abs().amax(dim=-1, keepdim=True).clamp_min(1e-5) / 15.0
                qi = torch.clamp(torch.round(h_cur / sc), 0, 15).to(torch.int32)
                u = encode_a5_bits(qi, encoding)
                q_c = decode_a5_bits(u ^ fm, encoding).clamp(0, 15).to(torch.float32)
                h_cur = torch.where(fm != 0, q_c * sc, h_cur)
            out[:, t] = h_cur
        return out.to(k.dtype)


# ---------------------------------------------------------------------------
# Component 2: Static Chip Variance & Defect Cache (Fixed Chip vs Per-Step)
# ---------------------------------------------------------------------------

class ChipDefectCache:
    """Holds deterministic static manufacturing defects for one simulated chip instance.

    When `static_seed is not None`, all gain mismatch, analog offset, and stuck-at-trit
    masks are drawn ONCE per layer and held constant across the entire evaluation suite.
    """
    def __init__(self, model: nn.Module, cfg: HWFaultConfig):
        self.cfg = cfg
        self.cache: dict[str, dict[str, torch.Tensor]] = {}
        if cfg.static_seed is None:
            return
        dev = next(model.parameters()).device
        gen = torch.Generator(device="cpu").manual_seed(int(cfg.static_seed))
        for name, mod in model.named_modules():
            if not isinstance(mod, BitLinearA):
                continue
            O, I = mod.weight.shape
            entry: dict[str, torch.Tensor] = {}
            if cfg.gain_sigma > 0.0:
                if cfg.gain_mode == "row":
                    g = torch.normal(1.0, cfg.gain_sigma, size=(1, 1, O), generator=gen).clamp(0.7, 1.3)
                    entry["gain_row"] = g.to(device=dev, dtype=torch.float32)
                elif cfg.gain_mode == "macro_k8":
                    n_grp = (I + 7) // 8
                    g = torch.normal(1.0, cfg.gain_sigma, size=(O, n_grp, 1), generator=gen).clamp(0.7, 1.3)
                    entry["gain_macro"] = g.to(device=dev, dtype=torch.float32)
                else:
                    raise ValueError(f"Unknown gain_mode: {cfg.gain_mode}")
            if cfg.offset_sigma > 0.0:
                off = torch.normal(0.0, cfg.offset_sigma, size=(1, 1, O), generator=gen).clamp(
                    -3.0 * cfg.offset_sigma, 3.0 * cfg.offset_sigma
                )
                entry["offset_row"] = off.to(device=dev, dtype=torch.float32)
            if cfg.p_stuck > 0.0:
                m_stuck = torch.rand((O, I), generator=gen) < cfg.p_stuck
                w_stuck = torch.randint(-1, 2, (O, I), generator=gen).to(torch.float32)
                entry["m_stuck"] = m_stuck.to(device=dev)
                entry["w_stuck"] = w_stuck.to(device=dev)
            self.cache[name] = entry

    def get(self, name: str) -> Optional[dict[str, torch.Tensor]]:
        return self.cache.get(name)


def bitlinear_hw(
    mod: BitLinearA,
    x: torch.Tensor,
    name: str,
    cfg: HWFaultConfig,
    chip: Optional[ChipDefectCache] = None,
) -> torch.Tensor:
    """BitLinearA forward with optional static variance/defects and dynamic A5 SEU bit-flips."""
    if not cfg.any_fault_active():
        return mod(x)

    is_hash_key = ("q_proj" in name) or ("k_untied_proj" in name)
    eff_a5_ber = 0.0 if (cfg.protect_hash_keys and is_hash_key) else cfg.a5_ber
    eff_p_stuck = 0.0 if (cfg.protect_hash_keys and is_hash_key) else cfg.p_stuck

    # 1. A5 activation quantization + optional SEU bit-flips (STE)
    x_q = quant_act_a5_seu(x, qmax=mod.qmax, p_ber=eff_a5_ber, encoding=cfg.a5_encoding)

    # 2. Ternary weight quantization + optional stuck-at-trit faults (STE)
    w_q, gamma = mod.quant_weight()
    cached = chip.get(name) if chip is not None else None

    if eff_p_stuck > 0.0:
        if cached is not None and "m_stuck" in cached:
            m_stuck = cached["m_stuck"]
            w_stuck = cached["w_stuck"].to(w_q.dtype)
        else:
            m_stuck = torch.rand(w_q.shape, device=w_q.device, dtype=torch.float32) < eff_p_stuck
            w_stuck = torch.randint(-1, 2, w_q.shape, device=w_q.device, dtype=torch.int8).to(w_q.dtype)
        w_q = torch.where(m_stuck, w_stuck, w_q)

    w_eff_quant = w_q * gamma

    # Optional k=8 macro-group gain mismatch on quantized weights
    if cfg.gain_sigma > 0.0 and cfg.gain_mode == "macro_k8":
        O, I = w_eff_quant.shape
        n_grp = (I + 7) // 8
        if cached is not None and "gain_macro" in cached:
            g_mac = cached["gain_macro"].to(w_eff_quant.dtype)
        else:
            g_mac = (1.0 + cfg.gain_sigma * torch.randn((O, n_grp, 1), device=w_eff_quant.device, dtype=torch.float32)).clamp(0.7, 1.3).to(w_eff_quant.dtype)
        g_full = g_mac.expand(O, n_grp, 8).reshape(O, n_grp * 8)[:, :I]
        w_eff_quant = w_eff_quant * g_full

    w_eff = mod.weight + (w_eff_quant - mod.weight).detach()
    y = F.linear(x_q, w_eff, mod.bias)

    # 3. Per-row multiplicative gain mismatch (most demanding corner)
    if cfg.gain_sigma > 0.0 and cfg.gain_mode == "row":
        if cached is not None and "gain_row" in cached:
            g_row = cached["gain_row"].to(y.dtype)
        else:
            g_row = (1.0 + cfg.gain_sigma * torch.randn((1, 1, y.shape[-1]), device=y.device, dtype=torch.float32)).clamp(0.7, 1.3).to(y.dtype)
        y = y * g_row

    # 4. M4 StrongARM analog comparator offset noise (scale-invariant per-row static offset)
    if cfg.offset_sigma > 0.0:
        if cached is not None and "offset_row" in cached:
            off_row = cached["offset_row"]
        else:
            off_row = (cfg.offset_sigma * torch.randn((1, 1, y.shape[-1]), device=y.device, dtype=torch.float32)).clamp(
                -3.0 * cfg.offset_sigma, 3.0 * cfg.offset_sigma
            )
        rms = y.detach().float().pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-4)
        y = y + (off_row * rms).to(y.dtype)

    return y


# ---------------------------------------------------------------------------
# Full Functional HashFormerV2 HW-Aware Forward (Train + Exact 1-Slot Eval)
# ---------------------------------------------------------------------------

def _hash_attn_encode_hw(
    attn: Dense1SlotHashAttn,
    x: torch.Tensor,
    prefix: str,
    cfg: HWFaultConfig,
    chip: Optional[ChipDefectCache],
    hard_keys: bool = True,
):
    B, L, _ = x.shape
    qr = bitlinear_hw(attn.q_proj, x, f"{prefix}.q_proj", cfg, chip).reshape(B, L, attn.n_heads, attn.key_bits)
    ku = bitlinear_hw(attn.k_untied_proj, x, f"{prefix}.k_untied_proj", cfg, chip).reshape(B, L, attn.n_heads - attn.n_tied, attn.key_bits)
    kr = torch.cat([qr[:, :, : attn.n_tied, :], ku], dim=2)
    vr = bitlinear_hw(attn.v_proj, x, f"{prefix}.v_proj", cfg, chip).reshape(B, L, attn.n_heads, attn.val_bits)
    bal = torch.tanh(kr.float()).mean(dim=(0, 1)).pow(2).mean() + torch.tanh(qr.float()).mean(dim=(0, 1)).pow(2).mean()
    q = ste_pm1(qr) if hard_keys else torch.tanh(qr)
    k = ste_pm1(kr) if hard_keys else torch.tanh(kr)
    v = ste_pm1(vr)
    return q, k, v, bal


def _hash_attn_train_hw(
    attn: Dense1SlotHashAttn,
    x: torch.Tensor,
    prefix: str,
    cfg: HWFaultConfig,
    chip: Optional[ChipDefectCache],
    tau,
    null_thresh,
    hard_keys: bool = True,
    hard_select: bool = False,
):
    B, L, _ = x.shape
    q, k, v, bal = _hash_attn_encode_hw(attn, x, prefix, cfg, chip, hard_keys=hard_keys)
    q_h = q.permute(0, 2, 1, 3)
    k_shift = torch.zeros_like(k)
    k_shift[:, 1:] = k[:, :-1]
    k_h = k_shift.permute(0, 2, 1, 3)
    v_h = v.permute(0, 2, 1, 3)

    # Dynamic 16-bit Hash SRAM value upsets (STE keeps unflipped gradient direction)
    if cfg.sram_ber > 0.0:
        flip = torch.where(
            torch.rand(v_h.shape, device=v_h.device, dtype=torch.float32) < cfg.sram_ber,
            -1.0,
            1.0,
        ).to(v_h.dtype)
        v_h = v_h + (v_h * flip - v_h).detach()

    sim = torch.matmul(q_h.to(torch.bfloat16), k_h.to(torch.bfloat16).transpose(-2, -1)).float()
    pos = torch.arange(L, device=x.device, dtype=torch.float32)
    recency = 1.20 * (pos / max(1, L - 1))
    scores = (sim + recency[None, None, None, :]) / tau

    s_idx = torch.arange(L, device=x.device)[None, :]
    t_idx = torch.arange(L, device=x.device)[:, None]
    scores = scores.masked_fill(((s_idx == 0) | (s_idx > t_idx))[None, None, :, :], float("-inf"))
    nl_val = null_thresh / tau
    if not isinstance(nl_val, torch.Tensor):
        nl_val = torch.tensor(nl_val, device=x.device, dtype=torch.float32)
    null_logit = nl_val.to(torch.float32).reshape(1, 1, 1, 1).expand(B, attn.n_heads, L, 1)
    cat_scores = torch.cat([scores, null_logit], dim=-1)
    attn_soft = torch.softmax(cat_scores, dim=-1)
    if hard_select:
        idx_max = cat_scores.argmax(dim=-1, keepdim=True)
        attn_hard = torch.zeros_like(attn_soft).scatter_(-1, idx_max, 1.0)
        attn_w = attn_hard + (attn_soft - attn_soft.detach())
    else:
        attn_w = attn_soft
    y = torch.matmul(attn_w[..., :L].to(v.dtype), v_h) * attn.v_scale.permute(0, 2, 1, 3).to(v.dtype)
    out = bitlinear_hw(attn.out_proj, y.transpose(1, 2).reshape(B, L, attn.n_heads * attn.val_bits), f"{prefix}.out_proj", cfg, chip)
    return out, bal


@torch.inference_mode()
def _hash_attn_exact_sram_hw(
    attn: Dense1SlotHashAttn,
    x: torch.Tensor,
    prefix: str,
    cfg: HWFaultConfig,
    chip: Optional[ChipDefectCache],
):
    B, L, _ = x.shape
    q, k, v, _ = _hash_attn_encode_hw(attn, x, prefix, cfg, chip, hard_keys=True)
    powers = 1 << torch.arange(attn.key_bits, device=x.device, dtype=torch.int64)
    q_addr = ((q > 0).to(torch.int64) * powers).sum(-1).cpu().numpy()
    k_addr = ((k > 0).to(torch.int64) * powers).sum(-1).cpu().numpy()
    n_slots = 1 << attn.key_bits
    hit_pos = np.full((B, L, attn.n_heads), -1, dtype=np.int64)
    uniq_b = []
    for bi in range(B):
        for hi in range(attn.n_heads):
            table = np.full(n_slots, -1, dtype=np.int64)
            qa, ka = q_addr[bi, :, hi], k_addr[bi, :, hi]
            for t in range(1, L):
                table[ka[t - 1]] = t
                hit_pos[bi, t, hi] = table[qa[t]]
            uniq_b.append(int((table >= 0).sum()))
    hit_t = torch.from_numpy(hit_pos).to(x.device)
    valid = hit_t >= 0
    b_idx = torch.arange(B, device=x.device)[:, None, None]
    h_idx = torch.arange(attn.n_heads, device=x.device)[None, None, :]
    gathered = v[b_idx, hit_t.clamp(min=0), h_idx]
    if cfg.sram_ber > 0.0:
        flip = torch.where(
            torch.rand(gathered.shape, device=gathered.device, dtype=torch.float32) < cfg.sram_ber,
            -1.0,
            1.0,
        ).to(gathered.dtype)
        gathered = gathered * flip
    y = torch.where(valid.unsqueeze(-1), gathered, torch.zeros_like(gathered)) * attn.v_scale.to(v.dtype)
    stats = {"hit_pct": float(valid[:, 1:].float().mean().item() * 100.0), "buckets": float(np.mean(uniq_b))}
    out = bitlinear_hw(attn.out_proj, y.reshape(B, L, attn.n_heads * attn.val_bits), f"{prefix}.out_proj", cfg, chip)
    return out, stats


def _block_hw(
    blk: HashFormerV2Block,
    x: torch.Tensor,
    bi: int,
    cfg: HWFaultConfig,
    chip: Optional[ChipDefectCache],
    tau,
    null_thresh,
    hard_keys: bool = True,
    hard_select: bool = False,
    exact_sram: bool = False,
    compute_hw_loss: bool = False,
    collect_traces: Optional[dict] = None,
):
    pfx = f"blocks.{bi}"
    if blk.parallel_sub:
        xn = blk.n_rec(x)
        hc = F.silu(blk._conv(xn))
        rk = bitlinear_hw(blk.rec_k, hc, f"{pfx}.rec_k", cfg, chip)
        rv = bitlinear_hw(blk.rec_v, hc, f"{pfx}.rec_v", cfg, chip)
        h_rec = mingru_scan_with_seu(rk, rv, p_ber=cfg.mingru_ber, encoding=cfg.a5_encoding, propagate=cfg.mingru_propagate).to(x.dtype)
        h_rec_in = blk.n_rec_mid(h_rec) if blk.subln else h_rec
        rec_o = bitlinear_hw(blk.rec_out, h_rec_in, f"{pfx}.rec_out", cfg, chip)
        if exact_sram:
            ao, st = _hash_attn_exact_sram_hw(blk.hash_attn, xn, f"{pfx}.hash_attn", cfg, chip)
            bal = torch.zeros((), device=x.device)
        else:
            ao, bal = _hash_attn_train_hw(
                blk.hash_attn, xn, f"{pfx}.hash_attn", cfg, chip,
                tau=tau, null_thresh=null_thresh, hard_keys=hard_keys, hard_select=hard_select,
            )
            st = None
        u, g = bitlinear_hw(blk.w12, xn, f"{pfx}.w12", cfg, chip).chunk(2, dim=-1)
        act = F.silu(u) * g
        act_in = blk.n_ff_mid(act) if blk.subln else act
        ff_out = bitlinear_hw(blk.w3, act_in, f"{pfx}.w3", cfg, chip)
        x = x + rec_o + ao + ff_out
    else:
        xn = blk.n_rec(x)
        hc = F.silu(blk._conv(xn))
        rk = bitlinear_hw(blk.rec_k, hc, f"{pfx}.rec_k", cfg, chip)
        rv = bitlinear_hw(blk.rec_v, hc, f"{pfx}.rec_v", cfg, chip)
        h_rec = mingru_scan_with_seu(rk, rv, p_ber=cfg.mingru_ber, encoding=cfg.a5_encoding, propagate=cfg.mingru_propagate).to(x.dtype)
        h_rec_in = blk.n_rec_mid(h_rec) if blk.subln else h_rec
        x = x + bitlinear_hw(blk.rec_out, h_rec_in, f"{pfx}.rec_out", cfg, chip)
        ha = blk.n_attn(x)
        if exact_sram:
            ao, st = _hash_attn_exact_sram_hw(blk.hash_attn, ha, f"{pfx}.hash_attn", cfg, chip)
            bal = torch.zeros((), device=x.device)
        else:
            ao, bal = _hash_attn_train_hw(
                blk.hash_attn, ha, f"{pfx}.hash_attn", cfg, chip,
                tau=tau, null_thresh=null_thresh, hard_keys=hard_keys, hard_select=hard_select,
            )
            st = None
        x = x + ao
        hf = blk.n_ff(x)
        u, g = bitlinear_hw(blk.w12, hf, f"{pfx}.w12", cfg, chip).chunk(2, dim=-1)
        act = F.silu(u) * g
        act_in = blk.n_ff_mid(act) if blk.subln else act
        ff_out = bitlinear_hw(blk.w3, act_in, f"{pfx}.w3", cfg, chip)
        x = x + ff_out

    if collect_traces is not None:
        for tname, ten in [
            ("xn", xn),
            ("hc_conv", hc),
            ("h_rec", h_rec),
            ("h_rec_in", h_rec_in),
            ("act", act),
            ("act_in", act_in),
            ("ff_out", ff_out),
            ("hash_out", ao),
            ("residual", x),
        ]:
            collect_traces.setdefault(tname, []).append(exact_a5_tensor_metrics(ten, blk.qmax))

    if compute_hw_loss:
        # IMPORTANT: Explicitly EXCLUDE q_proj, k_untied_proj, and ao from flip & zero penalties
        # so Hash SRAM bucket utilization remains healthy (210-245 / 512)!
        # Put lighter temporal-flip weight on h_rec_in (0.15) so it does not oppose MinGRU SEU damping,
        # and stronger flip + val==0 zero-gating weight on SwiGLU act_in / ff_out / residual (~67% of MACs!).
        fl = (
            0.15 * smooth_a5_flip_loss(h_rec_in, blk.qmax)
            + 0.40 * smooth_a5_flip_loss(act_in, blk.qmax)
            + 0.25 * smooth_a5_flip_loss(ff_out, blk.qmax)
            + 0.20 * smooth_a5_flip_loss(x, blk.qmax)
        )
        zl = (
            0.25 * smooth_a5_zero_loss(h_rec_in, blk.qmax)
            + 0.40 * smooth_a5_zero_loss(act_in, blk.qmax)
            + 0.20 * smooth_a5_zero_loss(ff_out, blk.qmax)
            + 0.15 * smooth_a5_zero_loss(x, blk.qmax)
        )
    else:
        fl = torch.zeros((), device=x.device)
        zl = torch.zeros((), device=x.device)

    return x, bal, fl, zl, st


def forward_hw_aware(
    model: HashFormerV2,
    x_in: torch.Tensor,
    cfg: HWFaultConfig,
    chip: Optional[ChipDefectCache] = None,
    tau=0.25,
    null_thresh=8.6,
    hard_keys: bool = True,
    hard_select: bool = False,
    exact_sram: bool = False,
    use_ckpt: bool = True,
    compute_hw_loss: bool = False,
    collect_traces: Optional[dict] = None,
):
    """Run HashFormerV2 with HW-aware fault injection and Component 1 switching/zero losses."""
    h = model.emb(x_in)
    bals, fls, zls, stats = [], [], [], []
    do_ckpt = model.training and (not exact_sram) and use_ckpt and (collect_traces is None)
    for bi, blk in enumerate(model.blocks):
        if do_ckpt:
            def _fn(inp, _b=blk, _bi=bi):
                o, b, f, z, _ = _block_hw(
                    _b, inp, _bi, cfg, chip,
                    tau=tau, null_thresh=null_thresh, hard_keys=hard_keys, hard_select=hard_select,
                    exact_sram=False, compute_hw_loss=compute_hw_loss, collect_traces=None,
                )
                return o, b, f, z
            h, bal, fl, zl = ckpt.checkpoint(_fn, h, use_reentrant=False)
            st = None
        else:
            h, bal, fl, zl, st = _block_hw(
                blk, h, bi, cfg, chip,
                tau=tau, null_thresh=null_thresh, hard_keys=hard_keys, hard_select=hard_select,
                exact_sram=exact_sram, compute_hw_loss=compute_hw_loss, collect_traces=collect_traces,
            )
        bals.append(bal)
        fls.append(fl)
        zls.append(zl)
        if st is not None:
            stats.append(st)
    n = len(model.blocks)
    logits = bitlinear_hw(model.head, model.norm(h), "head", cfg, chip)
    return logits, sum(bals) / n, sum(fls) / n, sum(zls) / n, stats


def _self_test():
    """Fast CPU unit test for bit encodings, zero-fault equivalence, chip cache, and STE gradients."""
    torch.manual_seed(0)
    # 1. Round-trip bit encodings for all q in [-15, 15]
    q_all = torch.arange(-15, 16, dtype=torch.int32)
    for enc in ("tc5", "gray5", "sm5"):
        u = encode_a5_bits(q_all, enc)
        assert int(u.min()) >= 0 and int(u.max()) <= 31, f"{enc} out of 5-bit range"
        q_rt = decode_a5_bits(u, enc)
        assert torch.equal(q_all, q_rt), f"{enc} round-trip failed: {q_all} vs {q_rt}"

    # Verify Gray5 adjacent distance == 1 for all consecutive q
    u_g = encode_a5_bits(q_all, "gray5")
    diffs = u_g[1:] ^ u_g[:-1]
    pop = torch.tensor([bin(int(v)).count("1") for v in diffs])
    assert int(pop.max()) == 1 and int(pop.min()) == 1, f"Gray5 not unit-distance: {pop}"

    # 2. Zero-fault bit-exact equivalence with HashFormerV2.forward
    m = HashFormerV2(d_model=48, n_layers=2, n_heads=4, d_ff=96, key_bits=6, val_bits=8, act_bits=5, parallel_sub=True, subln=True)
    m.eval()
    x = torch.randint(0, 256, (2, 32))
    x[:, 0] = 256
    with torch.no_grad():
        l_ref, _, _, st_ref = m(x, exact_sram=True)
        l_hw, _, _, _, st_hw = forward_hw_aware(m, x, HWFaultConfig(), exact_sram=True)
        assert torch.allclose(l_ref, l_hw, atol=0.0, rtol=0.0), f"Zero-fault mismatch: {(l_ref - l_hw).abs().max()}"
        assert st_ref == st_hw, f"SRAM stats mismatch: {st_ref} vs {st_hw}"

    # 3. Deterministic ChipDefectCache across repeated calls
    cfg_static = HWFaultConfig(gain_sigma=0.10, offset_sigma=0.03, p_stuck=0.02, static_seed=12345)
    chip1 = ChipDefectCache(m, cfg_static)
    chip2 = ChipDefectCache(m, cfg_static)
    with torch.no_grad():
        o1, _, _, _, _ = forward_hw_aware(m, x, cfg_static, chip=chip1, exact_sram=True)
        o2, _, _, _, _ = forward_hw_aware(m, x, cfg_static, chip=chip2, exact_sram=True)
        assert torch.allclose(o1, o2, atol=0.0, rtol=0.0), "Static chip seed not deterministic!"
        assert (o1 - l_ref).abs().max().item() > 1e-3, "Static faults had no effect!"

    # 4. Full STE gradient flow with all components active simultaneously
    m.train()
    cfg_train = HWFaultConfig(gain_sigma=0.10, offset_sigma=0.03, p_stuck=0.005, a5_ber=0.003, a5_encoding="gray5", sram_ber=0.005, mingru_ber=0.002)
    logits, bal, fl, zl, _ = forward_hw_aware(m, x, cfg_train, tau=0.25, null_thresh=5.6, hard_keys=True, hard_select=True, exact_sram=False, use_ckpt=False, compute_hw_loss=True)
    loss = logits.pow(2).mean() + 0.1 * bal + 0.1 * fl + 0.05 * zl
    loss.backward()
    n_grad = sum(1 for p in m.parameters() if p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0)
    assert n_grad == sum(1 for _ in m.parameters()), f"Missing/non-finite grads: {n_grad}/{sum(1 for _ in m.parameters())}"

    # 5. Propagating MinGRU SEU eval sanity
    m.eval()
    cfg_mg = HWFaultConfig(mingru_ber=0.01, a5_encoding="gray5", mingru_propagate=True)
    with torch.no_grad():
        o_mg, _, _, _, _ = forward_hw_aware(m, x, cfg_mg, exact_sram=True)
        assert torch.isfinite(o_mg).all(), "MinGRU propagating SEU produced non-finite output!"

    print("hw_fault_ops.py self-test PASSED (all 5 checks)!")


if __name__ == "__main__":
    _self_test()
