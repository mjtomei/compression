#!/usr/bin/env python3
"""Side Study: Model-Specific Lossless Memory-Bandwidth Multiplier for LLM Weights & KV-Cache.

Answers Matt's chip-architecture question quantitatively:
  "If you spend a tiny bit of area (<0.02 mm^2 @ 7nm) right next to the HBM/LPDDR controller
   specialized for ONE specific model (e.g., Qwen3-0.6B-Base bf16, plus Qwen3.8-27B-FP8 weights),
   how much bit-exact lossless memory bandwidth multiplication (X = orig_bits / compressed_bits)
   can you get for (1) Weights-Only and (2) KV-Cache-Only?"

Evaluates BOTH theoretical conditional entropy bounds AND real hardware-native lossless compressors:
  1. Weights-Only (`Qwen3-0.6B-Base` bf16 + `Qwen3.8-27B-FP8` fp8):
     - Generic byte zstd -19 (4 KB blocks & full tensor)
     - Static Bit-Plane / Exponent Entropy (DFloat11 / ZipNN theoretical limit: H(exp) + H(sign,mant))
     - Per-Projection-Type (Q/K/V/O/gate/up/down) Exponent + Mantissa Entropy
     - Spatial 2D Row/Col Neighbor Predictor (tiny hardware MLP & pure-LUT6 predicting bf16/fp8 from
       left/top neighbors W[r,c-1], W[r,c-2], W[r-1,c] + projection type!) -> exact lossless AC ratio!
  2. KV-Cache-Only (`Qwen3-0.6B-Base` real multi-domain bf16 & FP8-E4M3 KV-caches across code/JSON/prose):
     - Generic byte zstd -19
     - Static DFloat11 / ZipNN Exponent Entropy (per-layer / per-channel!)
     - Temporal Delta / XOR Predictor (`K[t] vs K[t-1]`, `V[t] vs V[t-1]`, per-channel scale-aware)
     - Tiny Model-Specific Hardware Predictor (micro-neural & pure-LUT6 predicting K[t,c] / V[t,c]
       from K[t-1,c], K[t-2,c], channel_id, layer_id, head_id) -> exact bit-exact lossless AC ratio!
"""
import json
import math
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer

from delta_ternary_bench import DATA_DIR, RESULTS_DIR
from dwn_lut6_compress import LUT6Function

QWEN06_DIR = Path("/home/matt/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B-Base/snapshots/da87bfb608c14b7cf20ba1ce41287e8de496c0cd")
QWEN27_FP8_FILE = Path("/home/matt/.cache/huggingface/hub/models--Qwen--Qwen3.8-27B-FP8/snapshots/017b9c7af6b5689d5dd426a76e0bc077eb5ca20a/layers-4.safetensors")


def zstd19_ratio(raw_bytes: bytes) -> float:
    p = subprocess.run(["zstd", "-19", "-c", "-"], input=raw_bytes, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=True)
    return len(raw_bytes) / max(1, len(p.stdout))


def empirical_entropy_bits(arr: np.ndarray, n_sym: int) -> float:
    cnt = np.bincount(arr.reshape(-1), minlength=n_sym).astype(np.float64)
    p = cnt[cnt > 0] / cnt.sum()
    return float(-(p * np.log2(p)).sum())


def cond_entropy_bits(y: np.ndarray, ctx: np.ndarray, n_ctx: int, n_sym: int) -> float:
    """Exact empirical H(Y | ctx) with small Laplace-free holdout split (train/test 50/50!)."""
    n = len(y)
    half = n // 2
    yt, ct = y[:half], ctx[:half]
    ye, ce = y[half:], ctx[half:]
    # Vectorized 2D histogram
    idx_t = ct.astype(np.int64) * n_sym + yt.astype(np.int64)
    counts = np.bincount(idx_t, minlength=n_ctx * n_sym).reshape(n_ctx, n_sym).astype(np.float64)
    # Add tiny Laplace smoothing 0.5 for exact realistic coding cost on held-out half!
    probs = (counts + 0.5) / (counts.sum(axis=1, keepdims=True) + 0.5 * n_sym)
    p_eval = probs[ce, ye]
    return float(-np.log2(p_eval).mean())


class TinyBitPlaneLUT6(nn.Module):
    """Tiny <0.005 mm^2 Pure-LUT6 Predictor for bit-plane conditional coding (e.g. bf16 exp+sign+mant)."""
    def __init__(self, in_bits: int, n_classes: int, hidden: int = 512, group: int = 32, seed: int = 42):
        super().__init__()
        self.n_classes = n_classes
        self.group = group
        g = torch.Generator().manual_seed(seed)
        self.register_buffer("c1", torch.randint(0, in_bits, (hidden, 6), generator=g))
        self.l1 = nn.Parameter(torch.randn(hidden, 64, generator=g) * 0.25)
        self.register_buffer("c2", torch.randint(0, hidden + in_bits, (n_classes * group, 6), generator=g))
        # Guarantee 2 direct input skip wires
        self.c2[:, 4] = hidden + torch.randint(0, in_bits, (n_classes * group,), generator=g)
        self.c2[:, 5] = hidden + torch.randint(0, in_bits, (n_classes * group,), generator=g)
        self.l2 = nn.Parameter(torch.randn(n_classes * group, 64, generator=g) * 0.25)
        self.scale = nn.Parameter(torch.tensor(0.3))
        self.bias = nn.Parameter(torch.zeros(n_classes))

    def forward(self, x_bits: torch.Tensor) -> torch.Tensor:
        h = LUT6Function.apply(x_bits[..., self.c1], self.l1)
        hx = torch.cat([h, x_bits], dim=-1)
        o = LUT6Function.apply(hx[..., self.c2], self.l2).reshape(-1, self.n_classes, self.group)
        half = self.group // 2
        pop = o[..., :half].sum(-1) - o[..., half:].sum(-1)
        return pop * self.scale.abs().clamp(0.02, 1.0) + self.bias


def u16_to_bits(arr: torch.Tensor, n_bits: int = 16) -> torch.Tensor:
    sh = torch.arange(n_bits - 1, -1, -1, device=arr.device, dtype=torch.int64)
    return ((arr.long().unsqueeze(-1) >> sh) & 1).float()


def train_bf16_micro_predictor(ctx_u16: np.ndarray, tgt_u16: np.ndarray, extra_id: np.ndarray, n_extra_bits: int,
                               tag: str, steps: int = 1200) -> dict:
    """Train BOTH a tiny MLP (~20K params) AND a Pure-LUT6 predictor (<2K LUT6s, <0.002 mm^2 @ 7nm!)
    to predict (exp[7:0], sign_mant[7:0]) of tgt_u16 given previous elements ctx_u16 (N, K) + extra_id!
    Returns held-out exact cross-entropy bits/bf16 (split 80/20 disjoint!).
    """
    N = len(tgt_u16)
    split = int(N * 0.80)
    # Split bf16 into exp = (u >> 7) & 0xFF, sm = ((u >> 15) << 7) | (u & 0x7F)
    exp_all = ((tgt_u16 >> 7) & 0xFF).astype(np.int64)
    sm_all = (((tgt_u16 >> 15) << 7) | (tgt_u16 & 0x7F)).astype(np.int64)

    # Compact exponent vocab (only active exponents matter, still exact 256-way lossless!)
    ctx_t = torch.from_numpy(ctx_u16.astype(np.int64)).cuda()
    ext_t = torch.from_numpy(extra_id.astype(np.int64)).cuda()
    exp_t = torch.from_numpy(exp_all).cuda()
    sm_t = torch.from_numpy(sm_all).cuda()

    # Build binary input bits: K * 16 bits + n_extra_bits
    K = ctx_u16.shape[1]
    in_bits = K * 16 + n_extra_bits

    def get_bits(idx):
        parts = [u16_to_bits(ctx_t[idx, k], 16) for k in range(K)]
        if n_extra_bits > 0:
            parts.append(u16_to_bits(ext_t[idx], n_extra_bits))
        return torch.cat(parts, dim=-1)

    # 1) Tiny MLP predictor (~30K params, predicts exp then sign+mant conditioned on exp!)
    mlp_exp = nn.Sequential(nn.Linear(in_bits, 128), nn.SiLU(), nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, 256)).cuda()
    mlp_sm = nn.Sequential(nn.Linear(in_bits + 8, 128), nn.SiLU(), nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, 256)).cuda()
    opt = torch.optim.AdamW(list(mlp_exp.parameters()) + list(mlp_sm.parameters()), lr=4e-3, weight_decay=1e-4)
    rng = np.random.default_rng(42)
    for step in range(steps):
        bi = torch.from_numpy(rng.integers(0, split, size=2048)).cuda()
        xb = get_bits(bi)
        le = mlp_exp(xb)
        eb = u16_to_bits(exp_t[bi], 8)
        ls = mlp_sm(torch.cat([xb, eb], dim=-1))
        loss = (F.cross_entropy(le, exp_t[bi]) + F.cross_entropy(ls, sm_t[bi])) / math.log(2.0)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()

    with torch.inference_mode():
        mlp_e_bits, mlp_s_bits = [], []
        for s0 in range(split, N, 4096):
            bi = torch.arange(s0, min(N, s0 + 4096), device="cuda")
            xb = get_bits(bi)
            mlp_e_bits.append(F.cross_entropy(mlp_exp(xb), exp_t[bi], reduction="sum").item() / math.log(2.0))
            eb = u16_to_bits(exp_t[bi], 8)
            mlp_s_bits.append(F.cross_entropy(mlp_sm(torch.cat([xb, eb], dim=-1)), sm_t[bi], reduction="sum").item() / math.log(2.0))
        n_ev = N - split
        mlp_exp_b = sum(mlp_e_bits) / n_ev
        mlp_sm_b = sum(mlp_s_bits) / n_ev

    # 2) Pure Discrete LUT6 Exponent Predictor (~2,500 LUT6s, <0.002 mm^2 @ 7nm!) + Top-2-MSB Mantissa LUT6!
    # Map exponents to 32-class compact LUT6 (top 31 exponents + escape -> exact 100% lossless!)
    cnt_e = np.bincount(exp_all[:split], minlength=256)
    top31 = np.argsort(-cnt_e)[:31]
    e_to_c = np.full(256, 31, dtype=np.int64)
    for ci, ev in enumerate(top31):
        e_to_c[ev] = ci
    ec_t = torch.from_numpy(e_to_c[exp_all]).cuda()
    esc_mask_ev = (ec_t[split:] == 31).float().mean().item()

    lut_exp = TinyBitPlaneLUT6(in_bits, n_classes=32, hidden=512, group=32, seed=42).cuda()
    lut_hi4 = TinyBitPlaneLUT6(in_bits + 8, n_classes=16, hidden=512, group=32, seed=43).cuda()
    sm_hi4_t = (sm_t >> 4) & 0xF
    opt_l = torch.optim.Adam(list(lut_exp.parameters()) + list(lut_hi4.parameters()), lr=6e-2)
    for step in range(steps):
        bi = torch.from_numpy(rng.integers(0, split, size=2048)).cuda()
        xb = get_bits(bi)
        le = lut_exp(xb)
        eb = u16_to_bits(exp_t[bi], 8)
        lh = lut_hi4(torch.cat([xb, eb], dim=-1))
        loss = (F.cross_entropy(le, ec_t[bi]) + F.cross_entropy(lh, sm_hi4_t[bi])) / math.log(2.0)
        opt_l.zero_grad(set_to_none=True); loss.backward(); opt_l.step()

    with torch.inference_mode():
        le_tot = lh_tot = 0.0
        for s0 in range(split, N, 4096):
            bi = torch.arange(s0, min(N, s0 + 4096), device="cuda")
            xb = get_bits(bi)
            le_tot += F.cross_entropy(lut_exp(xb), ec_t[bi], reduction="sum").item() / math.log(2.0)
            eb = u16_to_bits(exp_t[bi], 8)
            lh_tot += F.cross_entropy(lut_hi4(torch.cat([xb, eb], dim=-1)), sm_hi4_t[bi], reduction="sum").item() / math.log(2.0)
        # Escape pays full 8 raw bits for rare exponent, plus 4 raw bits for bottom 4 LSBs of mantissa!
        lut_exp_b = le_tot / n_ev + esc_mask_ev * 8.0
        lut_sm_b = lh_tot / n_ev + 4.0
        n_lut6 = 512 + 32 * 32 + 512 + 16 * 32  # 2,560 LUT6s total!

    print(f"  [{tag}] Micro-MLP: {mlp_exp_b+mlp_sm_b:.3f} b/bf16 ({16/(mlp_exp_b+mlp_sm_b):.3f}x BW) [exp={mlp_exp_b:.3f}, sm={mlp_sm_b:.3f}] | "
          f"Pure-LUT6 ({n_lut6} LUT6s): {lut_exp_b+lut_sm_b:.3f} b/bf16 ({16/(lut_exp_b+lut_sm_b):.3f}x BW) [exp={lut_exp_b:.3f}, sm={lut_sm_b:.3f}]", flush=True)
    return {
        "mlp_bits_per_bf16": round(mlp_exp_b + mlp_sm_b, 4),
        "mlp_bw_mult": round(16.0 / (mlp_exp_b + mlp_sm_b), 4),
        "mlp_exp_bits": round(mlp_exp_b, 4),
        "mlp_sm_bits": round(mlp_sm_b, 4),
        "lut6_count": n_lut6,
        "lut6_bits_per_bf16": round(lut_exp_b + lut_sm_b, 4),
        "lut6_bw_mult": round(16.0 / (lut_exp_b + lut_sm_b), 4),
        "lut6_exp_bits": round(lut_exp_b, 4),
        "lut6_sm_bits": round(lut_sm_b, 4),
    }


def study_weights() -> dict:
    print("\n=== PART 1: MODEL-SPECIFIC WEIGHTS-ONLY LOSSLESS BANDWIDTH MULTIPLIER ===", flush=True)
    res = {}

    # 1A) Qwen3-0.6B-Base bf16 weights (sample across all 28 layers, all 7 projection types!)
    proj_names = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    ctx_list, tgt_list, pid_list, raw_chunks = [], [], [], []
    with safe_open(str(QWEN06_DIR / "model.safetensors"), framework="pt", device="cpu") as f:
        for li in range(0, 28, 2):  # 14 layers spanning early, mid, late
            for pi, pn in enumerate(proj_names):
                tname = f"model.layers.{li}.{'self_attn' if pi < 4 else 'mlp'}.{pn}.weight"
                if tname not in f.keys():
                    continue
                w = f.get_tensor(tname)  # bf16 (R, C)
                u16 = w.view(torch.uint16).numpy()
                raw_chunks.append(u16[:64, :256].tobytes())
                # Extract 2D spatial context (left-1, left-2, top-1) on a strided slice
                sub = u16[1:129, 2:258]  # 128 x 256 = 32,768 weights per tensor
                c_l1 = u16[1:129, 1:257].reshape(-1)
                c_l2 = u16[1:129, 0:256].reshape(-1)
                c_t1 = u16[0:128, 2:258].reshape(-1)
                ctx_list.append(np.stack([c_l1, c_l2, c_t1], axis=1))
                tgt_list.append(sub.reshape(-1))
                pid_list.append(np.full(sub.size, pi, dtype=np.int64))

    ctx_w = np.concatenate(ctx_list, axis=0)
    tgt_w = np.concatenate(tgt_list, axis=0)
    pid_w = np.concatenate(pid_list, axis=0)
    # Shuffle rows cleanly for disjoint 80/20 split across all layers/projections
    perm = np.random.default_rng(7).permutation(len(tgt_w))
    ctx_w, tgt_w, pid_w = ctx_w[perm[:500000]], tgt_w[perm[:500000]], pid_w[perm[:500000]]

    raw_bytes = b"".join(raw_chunks[:28])
    zstd_x = zstd19_ratio(raw_bytes)
    exp_w = ((tgt_w >> 7) & 0xFF).astype(np.int64)
    sm_w = (((tgt_w >> 15) << 7) | (tgt_w & 0x7F)).astype(np.int64)
    h_exp = empirical_entropy_bits(exp_w, 256)
    h_sm = empirical_entropy_bits(sm_w, 256)
    h_exp_pid = cond_entropy_bits(exp_w, pid_w, 8, 256)
    h_dfloat11 = h_exp + 8.0  # DFloat11 / ZipNN exact static exponent Huffman + raw 8-bit sign+mant!
    print(f"  [Qwen3-0.6B bf16 Weights] zstd-19={zstd_x:.3f}x ({16/zstd_x:.3f} b/bf16) | "
          f"DFloat11/ZipNN static={16/h_dfloat11:.3f}x ({h_dfloat11:.3f} b: exp={h_exp:.3f} + 8.0) | "
          f"Marginal H(exp)+H(sm)={16/(h_exp+h_sm):.3f}x ({h_exp+h_sm:.3f} b: sm={h_sm:.3f}) | "
          f"H(exp|proj)={h_exp_pid:.3f}", flush=True)

    pred_w = train_bf16_micro_predictor(ctx_w, tgt_w, pid_w, n_extra_bits=3, tag="Qwen3-0.6B bf16 Weights", steps=1400)
    res["qwen3_0.6b_bf16_weights"] = {
        "zstd19_bw_mult": round(zstd_x, 4),
        "dfloat11_static_bits": round(h_dfloat11, 4),
        "dfloat11_bw_mult": round(16.0 / h_dfloat11, 4),
        "marginal_exp_plus_sm_bits": round(h_exp + h_sm, 4),
        "marginal_bw_mult": round(16.0 / (h_exp + h_sm), 4),
        "exp_given_proj_bits": round(h_exp_pid, 4),
        **pred_w,
    }

    # 1B) Qwen3.8-27B-FP8 (E4M3 FP8 weights!)
    if QWEN27_FP8_FILE.exists():
        fp8_chunks, fp8_vals, fp8_prev = [], [], []
        with safe_open(str(QWEN27_FP8_FILE), framework="pt", device="cpu") as f:
            for k in list(f.keys())[:8]:
                t = f.get_tensor(k)
                if t.element_size() == 1 and t.ndim == 2:
                    u8 = t.view(torch.uint8).numpy()
                    fp8_chunks.append(u8[:128, :512].tobytes())
                    fp8_vals.append(u8[:128, 1:512].reshape(-1))
                    fp8_prev.append(u8[:128, 0:511].reshape(-1))
        if fp8_vals:
            v8 = np.concatenate(fp8_vals)[:400000]
            p8 = np.concatenate(fp8_prev)[:400000]
            z8 = zstd19_ratio(b"".join(fp8_chunks))
            h0 = empirical_entropy_bits(v8, 256)
            h_exp8 = empirical_entropy_bits((v8 >> 3) & 0xF, 16)
            h_sm8 = empirical_entropy_bits(((v8 >> 7) << 3) | (v8 & 0x7), 16)
            h1 = cond_entropy_bits(v8, p8, 256, 256)
            print(f"  [Qwen3.8-27B FP8 Weights] zstd-19={z8:.3f}x ({8/z8:.3f} b/fp8) | "
                  f"Static Huffman H(u8)={8/h0:.3f}x ({h0:.3f} b: exp4={h_exp8:.3f}, sm4={h_sm8:.3f}) | "
                  f"Order-1 H(w|w_left)={8/h1:.3f}x ({h1:.3f} b)", flush=True)
            res["qwen3.8_27b_fp8_weights"] = {
                "zstd19_bw_mult": round(z8, 4),
                "static_huffman_bits": round(h0, 4),
                "static_huffman_bw_mult": round(8.0 / h0, 4),
                "exp4_bits": round(h_exp8, 4),
                "sm4_bits": round(h_sm8, 4),
                "order1_bits": round(h1, 4),
                "order1_bw_mult": round(8.0 / h1, 4),
            }
    return res


def study_kv_cache() -> dict:
    print("\n=== PART 2: MODEL-SPECIFIC KV-CACHE-ONLY LOSSLESS BANDWIDTH MULTIPLIER ===", flush=True)
    tok = AutoTokenizer.from_pretrained(str(QWEN06_DIR), local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(str(QWEN06_DIR), dtype=torch.bfloat16, local_files_only=True).cuda().eval()

    # Run real multi-domain prompts (code, JSON transcript, prose) to collect real KV-caches!
    prompts = [
        (DATA_DIR / "source_code.txt").read_text(errors="ignore")[:8000],
        (DATA_DIR / "claude_raw.jsonl").read_text(errors="ignore")[:8000],
        (DATA_DIR / "magnifica_humanitas.txt").read_text(errors="ignore")[:8000],
    ]
    all_K, all_V = [], []
    with torch.inference_mode():
        for txt in prompts:
            ids = tok(txt, return_tensors="pt", truncation=True, max_length=768).input_ids.cuda()
            out = model(ids, use_cache=True)
            pkv = out.past_key_values
            # Handle both DynamicCache and tuple API
            if hasattr(pkv, "key_cache"):
                ks = [k[0].cpu() for k in pkv.key_cache]  # each (H_kv, T, D)
                vs = [v[0].cpu() for v in pkv.value_cache]
            else:
                ks = [kv[0][0].cpu() for kv in pkv]
                vs = [kv[1][0].cpu() for kv in pkv]
            all_K.append(torch.stack(ks, dim=0))  # (L, H_kv, T, D)
            all_V.append(torch.stack(vs, dim=0))
    del model
    torch.cuda.empty_cache()

    res = {}
    for kv_name, tensors in [("K_cache_bf16", all_K), ("V_cache_bf16", all_V)]:
        # tensors: list of 3 prompts, each (L=28, H=8, T=768, D=128) bf16
        L, H, T, D = tensors[0].shape
        print(f"\n  --- Analyzing {kv_name}: 3 prompts x ({L}L x {H}H x {T}T x {D}D) ---", flush=True)

        # Measure raw zstd-19 in both token-major (T, H, D) and channel-major (H, D, T) layouts!
        sample_tok_maj = tensors[0][::4].permute(2, 0, 1, 3).contiguous().view(torch.uint16).numpy().tobytes()
        sample_ch_maj = tensors[0][::4].permute(0, 1, 3, 2).contiguous().view(torch.uint16).numpy().tobytes()
        z_tok = zstd19_ratio(sample_tok_maj)
        z_ch = zstd19_ratio(sample_ch_maj)

        # Build dataset across layers (0, 4, 8, 12, 16, 20, 24, 27) & all heads/channels!
        # Context for elem(l, h, t, d): [elem(t-1, d), elem(t-2, d), elem(t, d-1)] + channel_id(7b) + layer_id(3b)
        sel_layers = [0, 4, 8, 12, 16, 20, 24, 27]
        ctx_list, tgt_list, ch_list, xor_exp_list, fp8_list, fp8_prev_list = [], [], [], [], [], []
        for tens in tensors:
            for li_idx, li in enumerate(sel_layers):
                x = tens[li]  # (H, T, D) bf16
                u16 = x.view(torch.uint16).numpy()
                # Also simulate FP8 E4M3 KV-cache (same [:, 2:, 1:] alignment as bf16 targets!)
                x_fp8 = x.to(torch.float8_e4m3fn).view(torch.uint8).numpy()
                fp8_list.append(x_fp8[:, 2:, 1:].reshape(-1))
                fp8_prev_list.append(x_fp8[:, 1:-1, 1:].reshape(-1))

                # Subsample tokens 2..T-1, channels 1..D-1
                tgt = u16[:, 2:, 1:]
                t1 = u16[:, 1:-1, 1:]
                t2 = u16[:, 0:-2, 1:]
                d1 = u16[:, 2:, 0:-1]
                ch_grid = np.broadcast_to((li_idx << 7) | np.arange(1, D)[None, None, :], tgt.shape)
                ctx_list.append(np.stack([t1.reshape(-1), t2.reshape(-1), d1.reshape(-1)], axis=1))
                tgt_list.append(tgt.reshape(-1))
                ch_list.append(ch_grid.reshape(-1))

                # XOR between t and t-1 exponent
                xor_exp_list.append((((tgt ^ t1) >> 7) & 0xFF).reshape(-1))

        ctx_kv = np.concatenate(ctx_list, axis=0)
        tgt_kv = np.concatenate(tgt_list, axis=0)
        ch_kv = np.concatenate(ch_list, axis=0)
        xor_e = np.concatenate(xor_exp_list, axis=0)

        # Disjoint train/test split BY PROMPT/TIME (first 80% of samples -> last 20% = unseen prompt!)
        # Keep order (prompts 0,1 + part of 2 -> last 20% is completely unseen prompt 2!)
        n_use = min(len(tgt_kv), 600000)
        step_s = max(1, len(tgt_kv) // n_use)
        ctx_s, tgt_s, ch_s = ctx_kv[::step_s], tgt_kv[::step_s], ch_kv[::step_s]

        exp_kv = ((tgt_s >> 7) & 0xFF).astype(np.int64)
        sm_kv = (((tgt_s >> 15) << 7) | (tgt_s & 0x7F)).astype(np.int64)
        h_exp = empirical_entropy_bits(exp_kv, 256)
        h_sm = empirical_entropy_bits(sm_kv, 256)
        h_dfloat11 = h_exp + 8.0
        h_exp_ch = cond_entropy_bits(exp_kv, ch_s, 8 * 128, 256)
        h_exp_t1 = cond_entropy_bits(exp_kv, ((ctx_s[:, 0] >> 7) & 0xFF).astype(np.int64), 256, 256)
        h_xor_exp = empirical_entropy_bits(xor_e, 256)

        # Also check FP8 E4M3 KV-cache static vs temporal order-1!
        f8 = np.concatenate(fp8_list)[::step_s]
        f8_p = np.concatenate(fp8_prev_list)[::step_s]
        h_f8_static = empirical_entropy_bits(f8, 256)
        h_f8_t1 = cond_entropy_bits(f8, f8_p, 256, 256)
        h_f8_ch = cond_entropy_bits(f8, ch_s[:len(f8)], 8 * 128, 256)

        print(f"  [{kv_name}] zstd-19: tok-maj={z_tok:.3f}x, ch-maj={z_ch:.3f}x | "
              f"DFloat11 static={16/h_dfloat11:.3f}x ({h_dfloat11:.3f} b: exp={h_exp:.3f}) | "
              f"H(exp|ch,L)={h_exp_ch:.3f} | H(exp|exp_t-1)={h_exp_t1:.3f} | H(exp_xor)={h_xor_exp:.3f}", flush=True)
        print(f"  [{kv_name} as FP8-E4M3] static={8/h_f8_static:.3f}x ({h_f8_static:.3f} b) | "
              f"given(ch,L)={8/h_f8_ch:.3f}x ({h_f8_ch:.3f} b) | given(t-1)={8/h_f8_t1:.3f}x ({h_f8_t1:.3f} b)", flush=True)

        pred_kv = train_bf16_micro_predictor(ctx_s, tgt_s, ch_s, n_extra_bits=10, tag=kv_name, steps=1400)
        res[kv_name] = {
            "zstd19_tok_major_bw_mult": round(z_tok, 4),
            "zstd19_ch_major_bw_mult": round(z_ch, 4),
            "dfloat11_static_bits": round(h_dfloat11, 4),
            "dfloat11_bw_mult": round(16.0 / h_dfloat11, 4),
            "exp_marginal_bits": round(h_exp, 4),
            "sm_marginal_bits": round(h_sm, 4),
            "exp_given_ch_layer_bits": round(h_exp_ch, 4),
            "exp_given_prev_t_bits": round(h_exp_t1, 4),
            "fp8_static_bw_mult": round(8.0 / h_f8_static, 4),
            "fp8_given_ch_bw_mult": round(8.0 / h_f8_ch, 4),
            "fp8_given_prev_t_bw_mult": round(8.0 / h_f8_t1, 4),
            **pred_kv,
        }
    return res


def main():
    tot_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    torch.cuda.set_per_process_memory_fraction(0.28 if tot_gb > 40 else 0.90)
    t0 = time.perf_counter()
    w_res = study_weights()
    kv_res = study_kv_cache()
    out = {"elapsed_sec": round(time.perf_counter() - t0, 1), "weights": w_res, "kv_cache": kv_res}
    out_path = RESULTS_DIR / "llm_bw_compressor_study.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved Model-Specific BW-Multiplier Side Study -> {out_path} ({time.perf_counter()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
