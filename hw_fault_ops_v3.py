#!/usr/bin/env python3
"""Hardware-Aware & Fault-Tolerant Primitives for HashFormerV3 (W1.58 x A4 INT4 + ReLU^2).

Adapts the verified Epoch 3 HW-aware & fault-tolerant flow cleanly onto `HashFormerV3`:
  - Supports `A4` (`INT4`, `[-7, +7]`) and `A5` (`INT5`, `[-15, +15]`) via generic `act_bits`.
  - Exact 1-RNG CDF bit-flip sampler for `TC4`/`Gray4`/`SM4` (and `TC5`/`Gray5`/`SM5`).
  - Zero-fault bit-exact equivalence (`atol=0, rtol=0`) with `HashFormerV3.forward()` and
    100% identical `state_dict` compatibility with `train_v3_canonical.py`.
  - Component 1 (A4 switching & exact `val==0` sparsity): excludes `q_proj` and `ao` so
    100% tied keys preserve `340-410/512` active Hash SRAM buckets.
  - Component 2 (Static variance & defects): per-row or k=8 macro gain mismatch, M4 StrongARM
    `+/-15 mV` calibrated comparator offset, stuck-at ternary weight faults (`ChipDefectCache`).
  - Component 3 (Dynamic 0.45V & radiation SEUs): `A4` (`TC4`/`Gray4`/`SM4`) activation SEUs,
    32b/16b Tied Hash SRAM value upsets, DirectByteCopy 4-Way LRU SRAM byte/tag upsets, and
    `MinGRU` propagating recurrent state SEUs (`O(L)` parallel training + causal eval).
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
from train_v3_canonical import (
    BitLinearA,
    HashFormerV3,
    HashFormerV3Block,
    TiedHashAttnV3,
    compute_copy_lru,
)


@dataclass
class HWFaultConfigV3:
    # Component 2: Static chip variance & manufacturing defects
    gain_sigma: float = 0.0
    gain_mode: str = "row"             # "row" or "macro_k8"
    offset_sigma: float = 0.0
    p_stuck: float = 0.0
    static_seed: Optional[int] = None  # None -> resample per microbatch; int -> fixed chip (eval)

    # Component 3: Dynamic near-threshold (0.45V) & radiation SEUs
    act_ber: float = 0.0               # Bit error rate per bit on A4/A5 activations
    act_encoding: str = "sm4"          # "tc", "gray", "sm" (or "tc4"/"gray4"/"sm4"/"tc5"/"gray5"/"sm5")
    sram_ber: float = 0.0              # Bit error rate on Tied Hash SRAM values (val_bits=16 or 32)
    copy_sram_ber: float = 0.0         # Bit error rate on 4-Way LRU DirectByteCopy SRAM (8b byte + tag/valid)
    mingru_ber: float = 0.0            # Bit error rate on MinGRU recurrent state
    mingru_propagate: bool = False     # True in eval: exact causal propagating state SEUs
    protect_hash_keys: bool = False

    def any_fault_active(self) -> bool:
        return (
            self.gain_sigma > 0.0
            or self.offset_sigma > 0.0
            or self.p_stuck > 0.0
            or self.act_ber > 0.0
            or self.sram_ber > 0.0
            or self.copy_sram_ber > 0.0
            or self.mingru_ber > 0.0
        )


def _norm_enc(enc: str) -> str:
    e = enc.lower().rstrip("0123456789")
    if e not in ("tc", "gray", "sm"):
        raise ValueError(f"Unknown activation bit encoding: {enc}")
    return e


# ---------------------------------------------------------------------------
# Component 1: Generic A4/A5 Activity, Flip & Exact-Zero (val==0) Proxies
# ---------------------------------------------------------------------------

def smooth_abits_flip_loss(x: torch.Tensor, qmax: float = 7.0) -> torch.Tensor:
    """Non-oscillating temporal bit-flip proxy (monotonic L1 in q/qmax + 0<->-1 cliff)."""
    xf = x.float()
    sc = xf.abs().amax(dim=-1, keepdim=True).detach().clamp_min(1e-5) / qmax
    q = torch.clamp(xf / sc, -qmax, qmax)
    l1_pull = (q[:, 1:] - q[:, :-1]).abs().mean() / qmax
    s = torch.sigmoid(-q / 0.65)
    return l1_pull + 1.5 * (s[:, 1:] - s[:, :-1]).abs().mean()


def smooth_abits_zero_loss(x: torch.Tensor, qmax: float = 7.0) -> torch.Tensor:
    """Exact-zero (val==0) spatial sparsity push calibrated to INT4/INT5 deadzone |q| < 0.5."""
    xf = x.float()
    sc = xf.abs().amax(dim=-1, keepdim=True).detach().clamp_min(1e-5) / qmax
    q_abs = torch.sqrt(torch.clamp(xf / sc, -qmax, qmax).pow(2) + 1e-4) - 1e-2
    dead_scale = max(1.2, qmax / 5.0)
    return 0.4 * (q_abs.mean() / qmax) + 0.6 * torch.tanh(q_abs / dead_scale).mean()


_POPCNT_NP = np.array([bin(i).count("1") for i in range(64)], dtype=np.float32)


def exact_abits_tensor_metrics(t: torch.Tensor, act_bits: int = 4) -> dict:
    """Exact A4/A5 hardware switching & zero-gating proxies on a [B, L, D] tensor."""
    qmax = float((1 << (act_bits - 1)) - 1)
    mask = (1 << act_bits) - 1
    half = 1 << (act_bits - 1)
    tf = t.detach().float()
    sc = tf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-5) / qmax
    q = torch.clamp(torch.round(tf / sc), -qmax, qmax).to(torch.int16).cpu().numpy()

    u_tc = (q & mask).astype(np.int32)
    tc = float(_POPCNT_NP[u_tc[:, 1:] ^ u_tc[:, :-1]].mean())

    off = (q + half).astype(np.int32)
    u_gr = off ^ (off >> 1)
    gray = float(_POPCNT_NP[u_gr[:, 1:] ^ u_gr[:, :-1]].mean())

    u_sm = ((q < 0).astype(np.int32) << (act_bits - 1)) | np.abs(q).astype(np.int32)
    sm = float(_POPCNT_NP[u_sm[:, 1:] ^ u_sm[:, :-1]].mean())

    eq0_pct = float((q[:, 1:] == q[:, :-1]).mean() * 100.0)
    val0_pct = float((q == 0).mean() * 100.0)
    return {
        "tc": round(tc, 4),
        "gray": round(gray, 4),
        "sm": round(sm, 4),
        "eq0_pct": round(eq0_pct, 2),
        "val0_pct": round(val0_pct, 2),
    }


# ---------------------------------------------------------------------------
# Component 3: Exact N-Bit (A4/A5) Integer Encoding & 1-RNG CDF SEU Injection
# ---------------------------------------------------------------------------

def encode_abits(q: torch.Tensor, encoding: str, act_bits: int = 4) -> torch.Tensor:
    """Encode signed int32 q in [-qmax, +qmax] into act_bits-wide unsigned integer u."""
    e = _norm_enc(encoding)
    mask = (1 << act_bits) - 1
    half = 1 << (act_bits - 1)
    qmax = half - 1
    if e == "tc":
        return q & mask
    if e == "gray":
        off = q + half  # [1, 2*half - 1]
        return off ^ (off >> 1)
    # "sm": bit (act_bits-1) = sign, lower (act_bits-1) bits = |q|
    sign = (q < 0).to(torch.int32) << (act_bits - 1)
    mag = q.abs().clamp(max=qmax)
    return sign | mag


def decode_abits(u: torch.Tensor, encoding: str, act_bits: int = 4) -> torch.Tensor:
    """Decode act_bits-wide unsigned int32 u back to signed integer in [-half, +qmax]."""
    e = _norm_enc(encoding)
    half = 1 << (act_bits - 1)
    full = 1 << act_bits
    if e == "tc":
        return torch.where(u >= half, u - full, u)
    if e == "gray":
        g = u
        shift = 1
        while shift < act_bits:
            g = g ^ (g >> shift)
            shift <<= 1
        return g - half
    # "sm"
    sign = (u >> (act_bits - 1)) & 1
    mag = u & (half - 1)
    return torch.where(sign == 1, -mag, mag)


_CDF_CACHE_N: dict[tuple[str, int, float], tuple[torch.Tensor, torch.Tensor]] = {}


def _sample_nbits_flip_mask(shape: torch.Size, device: torch.device, p_ber: float, n_bits: int) -> torch.Tensor:
    """Sample exact independent Bernoulli(p_ber) bit-flips across n_bits in ONE RNG call."""
    key = (str(device), int(n_bits), round(float(p_ber), 8))
    cached = _CDF_CACHE_N.get(key)
    n_states = 1 << n_bits
    if cached is None:
        order = sorted(range(n_states), key=lambda m: (bin(m).count("1"), m))
        probs = [(p_ber ** bin(m).count("1")) * ((1.0 - p_ber) ** (n_bits - bin(m).count("1"))) for m in order]
        cdf = np.cumsum(probs, dtype=np.float64)
        cdf[-1] = 1.0
        cdf_t = torch.tensor(cdf, device=device, dtype=torch.float32)
        lut_t = torch.tensor(order, device=device, dtype=torch.int32)
        if len(_CDF_CACHE_N) > 256:
            _CDF_CACHE_N.clear()
        _CDF_CACHE_N[key] = (cdf_t, lut_t)
    else:
        cdf_t, lut_t = cached
    r = torch.rand(shape, device=device, dtype=torch.float32)
    idx = torch.searchsorted(cdf_t, r, right=False).clamp(max=n_states - 1)
    return lut_t[idx]


def quant_act_seu(
    x: torch.Tensor,
    act_bits: int = 4,
    p_ber: float = 0.0,
    encoding: str = "sm4",
) -> torch.Tensor:
    """Per-token symmetric A4/A5 quantization with optional exact bit-level SEU flips (STE)."""
    qmax = float((1 << (act_bits - 1)) - 1)
    qmax_i = int(qmax)
    xf = x.float()
    scale = xf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-5) / qmax
    q = torch.clamp(torch.round(xf / scale), -qmax, qmax)
    if p_ber > 0.0:
        qi = q.to(torch.int32)
        u = encode_abits(qi, encoding, act_bits=act_bits)
        fm = _sample_nbits_flip_mask(u.shape, u.device, p_ber, n_bits=act_bits)
        q_c = decode_abits(u ^ fm, encoding, act_bits=act_bits).clamp(-qmax_i, qmax_i).to(torch.float32)
        x_q = (q_c * scale).to(x.dtype)
    else:
        x_q = (q * scale).to(x.dtype)
    return x + (x_q - x).detach()


def mingru_scan_with_seu_v3(
    k: torch.Tensor,
    v: torch.Tensor,
    act_bits: int = 4,
    p_ber: float = 0.0,
    encoding: str = "gray4",
    propagate: bool = False,
) -> torch.Tensor:
    """MinGRU scan with exact propagating SEU impulses (parallel O(L) train / causal eval)."""
    if p_ber <= 0.0:
        return parallel_mingru_scan(k, v).to(k.dtype)

    qmax_i = (1 << (act_bits - 1)) - 1
    qmax_f = float(qmax_i)

    if not propagate:
        k32, v32 = k.float(), v.float()
        log_a = -F.softplus(k32)
        log_z = -F.softplus(-k32)
        ht = F.softplus(v32) + 1e-4
        b = torch.exp(log_z) * ht
        A = torch.cumsum(log_a, dim=1)
        log_b0 = torch.log(b.clamp_min(1e-12))
        h_clean = torch.exp(A + torch.logcumsumexp(log_b0 - A, dim=1))
        h_scale = h_clean.amax(dim=-1, keepdim=True).clamp_min(0.05)
        with torch.no_grad():
            p_chan = min(0.05, float(act_bits) * p_ber)
            hit = (torch.rand_like(b) < p_chan).to(torch.float32)
            mag_frac = torch.randint(1, qmax_i + 1, b.shape, device=b.device, dtype=torch.int32).float() / qmax_f
        eps = hit * mag_frac * (0.3 * h_scale + 0.7 * h_scale.detach())
        log_b_seu = torch.log((b + eps).clamp_min(1e-12))
        h_prop = torch.exp(A + torch.logcumsumexp(log_b_seu - A, dim=1)).to(k.dtype)
        h_seu = quant_act_seu(h_prop, act_bits=act_bits, p_ber=p_ber, encoding=encoding).clamp_min(0.0)
        return h_prop + (h_seu - h_prop).detach()

    # Exact causal propagating state SEU (evaluation mode)
    with torch.no_grad():
        k32, v32 = k.float(), v.float()
        z = torch.sigmoid(k32)
        one_minus_z = 1.0 - z
        ht = F.softplus(v32) + 1e-4
        B, L, D = k32.shape
        out = torch.empty((B, L, D), device=k.device, dtype=torch.float32)
        h_cur = torch.zeros((B, D), device=k.device, dtype=torch.float32)
        flip_masks = _sample_nbits_flip_mask((B, L, D), k.device, p_ber, n_bits=act_bits)
        has_flip = (flip_masks != 0).any(dim=(0, 2)).cpu().numpy()
        for t in range(L):
            h_cur = one_minus_z[:, t] * h_cur + z[:, t] * ht[:, t]
            if has_flip[t]:
                fm = flip_masks[:, t]
                sc = h_cur.abs().amax(dim=-1, keepdim=True).clamp_min(1e-5) / qmax_f
                qi = torch.clamp(torch.round(h_cur / sc), 0, qmax_i).to(torch.int32)
                u = encode_abits(qi, encoding, act_bits=act_bits)
                q_c = decode_abits(u ^ fm, encoding, act_bits=act_bits).clamp(0, qmax_i).to(torch.float32)
                h_cur = torch.where(fm != 0, q_c * sc, h_cur)
            out[:, t] = h_cur
        return out.to(k.dtype)


# ---------------------------------------------------------------------------
# Component 2: Deterministic Static Chip Defect Cache
# ---------------------------------------------------------------------------

class ChipDefectCacheV3:
    """Deterministic static manufacturing defects for one simulated V3 chip instance."""
    def __init__(self, model: nn.Module, cfg: HWFaultConfigV3):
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
                entry["m_stuck"] = (torch.rand((O, I), generator=gen) < cfg.p_stuck).to(device=dev)
                entry["w_stuck"] = torch.randint(-1, 2, (O, I), generator=gen).to(device=dev, dtype=torch.float32)
            self.cache[name] = entry

    def get(self, name: str) -> Optional[dict[str, torch.Tensor]]:
        return self.cache.get(name)


def bitlinear_hw_v3(
    mod: BitLinearA,
    x: torch.Tensor,
    name: str,
    cfg: HWFaultConfigV3,
    chip: Optional[ChipDefectCacheV3] = None,
) -> torch.Tensor:
    if not cfg.any_fault_active():
        return mod(x)

    is_hash_key = ("q_proj" in name)
    eff_act_ber = 0.0 if (cfg.protect_hash_keys and is_hash_key) else cfg.act_ber
    eff_p_stuck = 0.0 if (cfg.protect_hash_keys and is_hash_key) else cfg.p_stuck

    x_q = quant_act_seu(x, act_bits=mod.act_bits, p_ber=eff_act_ber, encoding=cfg.act_encoding)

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
    if cfg.gain_sigma > 0.0 and cfg.gain_mode == "macro_k8":
        O, I = w_eff_quant.shape
        n_grp = (I + 7) // 8
        if cached is not None and "gain_macro" in cached:
            g_mac = cached["gain_macro"].to(w_eff_quant.dtype)
        else:
            g_mac = (1.0 + cfg.gain_sigma * torch.randn((O, n_grp, 1), device=w_eff_quant.device, dtype=torch.float32)).clamp(0.7, 1.3).to(w_eff_quant.dtype)
        w_eff_quant = w_eff_quant * g_mac.expand(O, n_grp, 8).reshape(O, n_grp * 8)[:, :I]

    w_eff = mod.weight + (w_eff_quant - mod.weight).detach()
    y = F.linear(x_q, w_eff, mod.bias)

    if cfg.gain_sigma > 0.0 and cfg.gain_mode == "row":
        if cached is not None and "gain_row" in cached:
            g_row = cached["gain_row"].to(y.dtype)
        else:
            g_row = (1.0 + cfg.gain_sigma * torch.randn((1, 1, y.shape[-1]), device=y.device, dtype=torch.float32)).clamp(0.7, 1.3).to(y.dtype)
        y = y * g_row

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
# Functional HashFormerV3 HW-Aware Forward (Train + Exact 1-Slot Eval)
# ---------------------------------------------------------------------------

def _tied_attn_encode_hw(attn: TiedHashAttnV3, x: torch.Tensor, prefix: str, cfg: HWFaultConfigV3, chip: Optional[ChipDefectCacheV3]):
    B, L, _ = x.shape
    qr = bitlinear_hw_v3(attn.q_proj, x, f"{prefix}.q_proj", cfg, chip).reshape(B, L, attn.n_heads, attn.key_bits)
    vr = bitlinear_hw_v3(attn.v_proj, x, f"{prefix}.v_proj", cfg, chip).reshape(B, L, attn.n_heads, attn.val_bits)
    bal = 2.0 * torch.tanh(qr.float()).mean(dim=(0, 1)).pow(2).mean()
    return ste_pm1(qr), ste_pm1(vr), bal


def _tied_attn_train_hw(attn: TiedHashAttnV3, x: torch.Tensor, prefix: str, cfg: HWFaultConfigV3, chip: Optional[ChipDefectCacheV3], tau, null_thresh, hard_select: bool = True):
    B, L, _ = x.shape
    q, v, bal = _tied_attn_encode_hw(attn, x, prefix, cfg, chip)
    q_h = q.permute(0, 2, 1, 3)
    k_s = torch.zeros_like(q); k_s[:, 1:] = q[:, :-1]
    k_h = k_s.permute(0, 2, 1, 3)
    v_h = v.permute(0, 2, 1, 3)
    if cfg.sram_ber > 0.0:
        flip = torch.where(torch.rand(v_h.shape, device=v_h.device, dtype=torch.float32) < cfg.sram_ber, -1.0, 1.0).to(v_h.dtype)
        v_h = v_h + (v_h * flip - v_h).detach()

    sim = torch.matmul(q_h.to(torch.bfloat16), k_h.to(torch.bfloat16).transpose(-2, -1)).float()
    pos = torch.arange(L, device=x.device, dtype=torch.float32)
    scores = (sim + 1.20 * (pos / max(1, L - 1))[None, None, None, :]) / tau
    s_idx = torch.arange(L, device=x.device)[None, :]
    t_idx = torch.arange(L, device=x.device)[:, None]
    scores = scores.masked_fill(((s_idx == 0) | (s_idx > t_idx))[None, None, :, :], float("-inf"))
    nl_val = null_thresh / tau
    if not isinstance(nl_val, torch.Tensor):
        nl_val = torch.tensor(nl_val, device=x.device, dtype=torch.float32)
    nl = nl_val.to(torch.float32).reshape(1, 1, 1, 1).expand(B, attn.n_heads, L, 1)
    cat = torch.cat([scores, nl], dim=-1)
    a_soft = torch.softmax(cat, dim=-1)
    if hard_select:
        idx = cat.argmax(dim=-1, keepdim=True)
        a = torch.zeros_like(a_soft).scatter_(-1, idx, 1.0) + (a_soft - a_soft.detach())
    else:
        a = a_soft
    y = torch.matmul(a[..., :L].to(v.dtype), v_h) * attn.v_scale.permute(0, 2, 1, 3).to(v.dtype)
    return bitlinear_hw_v3(attn.out_proj, y.transpose(1, 2).reshape(B, L, attn.n_heads * attn.val_bits), f"{prefix}.out_proj", cfg, chip), bal


@torch.inference_mode()
def _tied_attn_exact_sram_hw(attn: TiedHashAttnV3, x: torch.Tensor, prefix: str, cfg: HWFaultConfigV3, chip: Optional[ChipDefectCacheV3]):
    B, L, _ = x.shape
    q, v, _ = _tied_attn_encode_hw(attn, x, prefix, cfg, chip)
    powers = 1 << torch.arange(attn.key_bits, device=x.device, dtype=torch.int64)
    addr = ((q > 0).to(torch.int64) * powers).sum(-1).cpu().numpy()
    n_slots = 1 << attn.key_bits
    hit = np.full((B, L, attn.n_heads), -1, dtype=np.int64)
    uniq = []
    for bi in range(B):
        for hi in range(attn.n_heads):
            tbl = np.full(n_slots, -1, dtype=np.int64)
            a = addr[bi, :, hi]
            for t in range(1, L):
                tbl[a[t - 1]] = t
                hit[bi, t, hi] = tbl[a[t]]
            uniq.append(int((tbl >= 0).sum()))
    ht = torch.from_numpy(hit).to(x.device)
    vld = ht >= 0
    bi_t = torch.arange(B, device=x.device)[:, None, None]
    hi_t = torch.arange(attn.n_heads, device=x.device)[None, None, :]
    g = v[bi_t, ht.clamp(min=0), hi_t]
    if cfg.sram_ber > 0.0:
        flip = torch.where(torch.rand(g.shape, device=g.device, dtype=torch.float32) < cfg.sram_ber, -1.0, 1.0).to(g.dtype)
        g = g * flip
    y = torch.where(vld.unsqueeze(-1), g, torch.zeros_like(g)) * attn.v_scale.to(v.dtype)
    out = bitlinear_hw_v3(attn.out_proj, y.reshape(B, L, attn.n_heads * attn.val_bits), f"{prefix}.out_proj", cfg, chip)
    return out, {"hit_pct": float(vld[:, 1:].float().mean().item() * 100.0), "buckets": float(np.mean(uniq))}


def _corrupt_copy_lru(pred_b: torch.Tensor, hit_m: torch.Tensor, p_ber: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Simulate bit-flips in 4-Way LRU DirectByteCopy SRAM (8-bit stored byte + 9-bit tag/valid)."""
    if p_ber <= 0.0:
        return pred_b, hit_m
    # 8-bit stored byte flip (exact 1-RNG per nibble = 2 fast 4-bit CDF lookups)
    lo = _sample_nbits_flip_mask(pred_b.shape, pred_b.device, p_ber, n_bits=4).to(torch.int64)
    hi = _sample_nbits_flip_mask(pred_b.shape, pred_b.device, p_ber, n_bits=4).to(torch.int64)
    pred_c = pred_b ^ (lo | (hi << 4))
    # Any upset in 8-bit tag or 1-bit valid turns a valid hit into a miss with prob 1-(1-p_ber)^9
    p_tag_miss = 1.0 - ((1.0 - p_ber) ** 9)
    tag_corrupt = (torch.rand(hit_m.shape, device=hit_m.device, dtype=torch.float32) < p_tag_miss)
    hit_c = torch.where(tag_corrupt, torch.zeros_like(hit_m), hit_m)
    return pred_c, hit_c


def _block_hw_v3(
    blk: HashFormerV3Block,
    x: torch.Tensor,
    bi: int,
    act_bits: int,
    cfg: HWFaultConfigV3,
    chip: Optional[ChipDefectCacheV3],
    tau,
    null_thresh,
    hard_select: bool = True,
    exact_sram: bool = False,
    compute_hw_loss: bool = False,
    collect_traces: Optional[dict] = None,
):
    pfx = f"blocks.{bi}"
    xn_rec = blk.n_rec(x)
    hc = F.silu(blk.dw_conv(xn_rec))
    rk = bitlinear_hw_v3(blk.rec_k, hc, f"{pfx}.rec_k", cfg, chip)
    rv = bitlinear_hw_v3(blk.rec_v, hc, f"{pfx}.rec_v", cfg, chip)
    hr = mingru_scan_with_seu_v3(rk, rv, act_bits=act_bits, p_ber=cfg.mingru_ber, encoding=cfg.act_encoding, propagate=cfg.mingru_propagate).to(x.dtype)
    hr_in = blk.n_rec_mid(hr)
    x = x + bitlinear_hw_v3(blk.rec_out, hr_in, f"{pfx}.rec_out", cfg, chip)

    xn = blk.n_par(x)
    if exact_sram:
        ao, st = _tied_attn_exact_sram_hw(blk.hash_attn, xn, f"{pfx}.hash_attn", cfg, chip)
        bal = torch.zeros((), device=x.device)
    else:
        ao, bal = _tied_attn_train_hw(blk.hash_attn, xn, f"{pfx}.hash_attn", cfg, chip, tau=tau, null_thresh=null_thresh, hard_select=hard_select)
        st = None

    if blk.ffn_type == "relu2":
        act = F.relu(bitlinear_hw_v3(blk.w1, xn, f"{pfx}.w1", cfg, chip)).square()
        act_in = blk.n_ff_mid(act)
        ff = bitlinear_hw_v3(blk.w2, act_in, f"{pfx}.w2", cfg, chip)
    else:
        u, g = bitlinear_hw_v3(blk.w12, xn, f"{pfx}.w12", cfg, chip).chunk(2, dim=-1)
        act = F.silu(u) * g
        act_in = blk.n_ff_mid(act)
        ff = bitlinear_hw_v3(blk.w3, act_in, f"{pfx}.w3", cfg, chip)

    x_out = x + ao + ff

    if exact_sram and st is not None:
        sc = act.abs().amax(dim=-1, keepdim=True).clamp_min(1e-5) / blk.qmax
        aq = torch.clamp(torch.round(act / sc), -blk.qmax, blk.qmax)
        st["ffn_zero_pct"] = float((aq == 0).float().mean().item() * 100.0)

    if collect_traces is not None:
        for tname, ten in [
            ("xn_rec", xn_rec),
            ("hc_conv", hc),
            ("h_rec", hr),
            ("h_rec_in", hr_in),
            ("xn_par", xn),
            ("act", act),
            ("act_in", act_in),
            ("ff_out", ff),
            ("hash_out", ao),
            ("residual", x_out),
        ]:
            collect_traces.setdefault(tname, []).append(exact_abits_tensor_metrics(ten, act_bits=act_bits))

    if compute_hw_loss:
        # Exclude q_proj and ao so 100% tied keys keep 340-410/512 active buckets!
        fl = (
            0.15 * smooth_abits_flip_loss(hr_in, blk.qmax)
            + 0.40 * smooth_abits_flip_loss(act_in, blk.qmax)
            + 0.25 * smooth_abits_flip_loss(ff, blk.qmax)
            + 0.20 * smooth_abits_flip_loss(x_out, blk.qmax)
        )
        zl = (
            0.25 * smooth_abits_zero_loss(hr_in, blk.qmax)
            + 0.40 * smooth_abits_zero_loss(act_in, blk.qmax)
            + 0.20 * smooth_abits_zero_loss(ff, blk.qmax)
            + 0.15 * smooth_abits_zero_loss(x_out, blk.qmax)
        )
    else:
        fl = torch.zeros((), device=x.device)
        zl = torch.zeros((), device=x.device)

    return x_out, bal, fl, zl, st, xn


def forward_hw_aware_v3(
    model: HashFormerV3,
    x_in: torch.Tensor,
    cfg: HWFaultConfigV3,
    chip: Optional[ChipDefectCacheV3] = None,
    tau=0.25,
    null_thresh=8.6,
    hard_select: bool = True,
    exact_sram: bool = False,
    use_ckpt: bool = False,
    compute_hw_loss: bool = False,
    copy_precomp=None,
    collect_traces: Optional[dict] = None,
):
    """Run HashFormerV3 with HW-aware fault injection and Component 1 switching/zero losses."""
    h = model.emb(x_in)
    if model.bi_emb is not None:
        p1 = torch.zeros_like(x_in); p1[:, 1:] = x_in[:, :-1]
        h = h + model.bi_emb(((x_in * 131 + p1 * 17) & (model.bigram_slots - 1)))
    bals, fls, zls, stats, last_xn = [], [], [], [], h
    do_ckpt = model.training and (not exact_sram) and use_ckpt and (collect_traces is None)

    for bi, blk in enumerate(model.blocks):
        if do_ckpt:
            def _fn(inp, _b=blk, _bi=bi):
                o, b, f, z, _, xn = _block_hw_v3(
                    _b, inp, _bi, model.act_bits, cfg, chip,
                    tau=tau, null_thresh=null_thresh, hard_select=hard_select,
                    exact_sram=False, compute_hw_loss=compute_hw_loss, collect_traces=None,
                )
                return o, b, f, z, xn
            h, bal, fl, zl, last_xn = ckpt.checkpoint(_fn, h, use_reentrant=False)
            st = None
        else:
            h, bal, fl, zl, st, last_xn = _block_hw_v3(
                blk, h, bi, model.act_bits, cfg, chip,
                tau=tau, null_thresh=null_thresh, hard_select=hard_select,
                exact_sram=exact_sram, compute_hw_loss=compute_hw_loss, collect_traces=collect_traces,
            )
        bals.append(bal); fls.append(fl); zls.append(zl)
        if st is not None:
            stats.append(st)

    logits = bitlinear_hw_v3(model.head, model.norm(h), "head", cfg, chip)
    pred_b, hit_m = compute_copy_lru(x_in, model.copy_ngrams, model.copy_key_bits, model.copy_ways) if copy_precomp is None else copy_precomp
    if cfg.copy_sram_ber > 0.0:
        pred_b, hit_m = _corrupt_copy_lru(pred_b, hit_m, cfg.copy_sram_ber)
    alpha = F.softplus(model.copy_gate(last_xn.float())) * hit_m
    logits = logits.float().scatter_add(-1, pred_b, alpha).to(logits.dtype)
    n = len(model.blocks)
    return logits, sum(bals) / n, sum(fls) / n, sum(zls) / n, stats


def _self_test():
    """Fast CPU unit test for A4/A5 encodings, zero-fault equivalence, chip cache, and STE grads."""
    torch.manual_seed(0)
    # 1. Exact round-trip for BOTH A4 [-7..+7] and A5 [-15..+15]
    for bits in (4, 5):
        qmax = (1 << (bits - 1)) - 1
        q_all = torch.arange(-qmax, qmax + 1, dtype=torch.int32)
        for enc in ("tc", "gray", "sm"):
            u = encode_abits(q_all, enc, act_bits=bits)
            assert int(u.min()) >= 0 and int(u.max()) < (1 << bits), f"A{bits} {enc} out of range"
            assert torch.equal(q_all, decode_abits(u, enc, act_bits=bits)), f"A{bits} {enc} round-trip failed"
        u_g = encode_abits(q_all, "gray", act_bits=bits)
        pop = torch.tensor([bin(int(v)).count("1") for v in (u_g[1:] ^ u_g[:-1])])
        assert int(pop.max()) == 1 and int(pop.min()) == 1, f"Gray{bits} not unit-distance"

    # 2. Zero-fault bit-exact equivalence with HashFormerV3.forward
    m = HashFormerV3(d_model=48, n_layers=2, n_heads=4, d_ff=128, key_bits=6, val_bits=16,
                     copy_key_bits=6, copy_ways=2, bigram_slots=64, act_bits=4, ffn_type="relu2")
    m.eval()
    x = torch.randint(0, 256, (2, 32))
    x[:, 16:] = x[:, :16]  # ensure 2/3/4/6-byte n-gram repeats trigger Copy4H LRU hits
    x[:, 0] = 256
    with torch.no_grad():
        l_ref, _, st_ref = m(x, exact_sram=True)
        l_hw, _, _, _, st_hw = forward_hw_aware_v3(m, x, HWFaultConfigV3(), exact_sram=True)
        assert torch.allclose(l_ref, l_hw, atol=0.0, rtol=0.0), f"Zero-fault mismatch: {(l_ref-l_hw).abs().max()}"
        assert st_ref == st_hw, f"Stats mismatch: {st_ref} vs {st_hw}"

    # 3. Deterministic ChipDefectCacheV3
    cfg_st = HWFaultConfigV3(gain_sigma=0.12, offset_sigma=0.03, p_stuck=0.02, static_seed=42)
    c1, c2 = ChipDefectCacheV3(m, cfg_st), ChipDefectCacheV3(m, cfg_st)
    with torch.no_grad():
        o1, _, _, _, _ = forward_hw_aware_v3(m, x, cfg_st, chip=c1, exact_sram=True)
        o2, _, _, _, _ = forward_hw_aware_v3(m, x, cfg_st, chip=c2, exact_sram=True)
        assert torch.allclose(o1, o2, atol=0.0, rtol=0.0), "ChipDefectCacheV3 non-deterministic!"
        assert (o1 - l_ref).abs().max().item() > 1e-3

    # 4. Full STE gradient flow across every V3 parameter
    m.train()
    cfg_tr = HWFaultConfigV3(gain_sigma=0.12, offset_sigma=0.03, p_stuck=0.008, act_ber=0.003,
                             act_encoding="sm4", sram_ber=0.01, copy_sram_ber=0.01, mingru_ber=0.001)
    logits, bal, fl, zl, _ = forward_hw_aware_v3(m, x, cfg_tr, tau=0.25, null_thresh=5.6,
                                                 hard_select=True, exact_sram=False, compute_hw_loss=True)
    (logits.pow(2).mean() + 0.1 * bal + 0.1 * fl + 0.05 * zl).backward()
    n_grad = sum(1 for p in m.parameters() if p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0)
    assert n_grad == sum(1 for _ in m.parameters()), f"Missing/non-finite grads: {n_grad}/{sum(1 for _ in m.parameters())}"

    # 5. Propagating MinGRU A4 SEU eval sanity
    m.eval()
    cfg_mg = HWFaultConfigV3(mingru_ber=0.01, act_encoding="gray4", mingru_propagate=True, copy_sram_ber=0.01)
    with torch.no_grad():
        o_mg, _, _, _, _ = forward_hw_aware_v3(m, x, cfg_mg, exact_sram=True)
        assert torch.isfinite(o_mg).all()

    print("hw_fault_ops_v3.py self-test PASSED (all 5 checks, A4+A5 bit-exact)!")


if __name__ == "__main__":
    _self_test()
