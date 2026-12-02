#!/usr/bin/env python3
"""Extract REAL trained HashFormerV3 (8.5M IsoArea A4 + ReLU^2) weights & consecutive
A4 (INT4 [-7,+7]) / UINT3 (ReLU^2 [0..7]) activation traces on CPU!

Measures exact LAGS Bit-Serial Early-Zero & Leading-Zero Skip pulse counts across group sizes
k = 4, 8, 16, 32 on real trained V3 layers (`w1`, `w2`, `rec_k`, `rec_out`, `out_proj`),
and saves compact real weights + traces for our F3 + LAGS OpenROAD P&R + VCD suite!
"""
import json
import os
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import torch
import torch.nn.functional as F

from delta_ternary_bench import RESULTS_DIR, TEST_FILES, parallel_mingru_scan
from train_v3_canonical import HashFormerV3, PRESETS_V3

torch.set_num_threads(min(8, os.cpu_count() or 4))


def quant_ternary(w: torch.Tensor) -> np.ndarray:
    gamma = w.abs().mean(dim=-1, keepdim=True).clamp_min(1e-5)
    return torch.clamp(torch.round(w / gamma), -1.0, 1.0).to(torch.int8).numpy()


def quant_a4(x: torch.Tensor) -> np.ndarray:
    xf = x.float()
    sc = xf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-5) / 7.0
    return torch.clamp(torch.round(xf / sc), -7.0, 7.0).to(torch.int8).numpy()


def group_pulse_stats(q: np.ndarray, k: int, is_unsigned_3b: bool = False) -> dict:
    """Measure exact LAGS Bit-Serial Early-Zero + Leading-Zero Skip pulse distribution for group width k!
    `q`: shape (B, L, D) int8 in [-7,+7] (or [0..7] for UINT3 ReLU^2).
    For each k-input group at each token:
      - If all k values == 0  -> 0 pulses! (Early-Zero Skip via local k-input NOR!)
      - Else let m = max(|q|) in 1..7:
          * UINT3 (unsigned [0..7], max 3 pulses):
              m == 1      -> 1 pulse  (only bit 0 nonzero!)
              m in {2, 3} -> 2 pulses (bits 0..1 nonzero!)
              m in {4..7} -> 3 pulses (bits 0..2 nonzero!)
          * INT4 (signed [-7,+7] in sign-magnitude or 2's-comp, max 4 pulses;
                  note in sign-magnitude bit-serial, sign simply XORs the ternary weight sgn_i,
                  so ONLY magnitude bits 0..2 need pulses -> MAX 3 PULSES TOO!!
                  We report BOTH 2's-comp 4-pulse AND sign-magnitude 3-pulse!)
    """
    B, L, D = q.shape
    ng = D // k
    qg = np.abs(q[:, :, : ng * k]).reshape(B * L, ng, k)
    gmax = qg.max(axis=2)  # (N_tok, ng) in 0..7
    p0 = float((gmax == 0).mean())
    p1 = float((gmax == 1).mean())
    p2 = float(((gmax >= 2) & (gmax <= 3)).mean())
    p3 = float((gmax >= 4).mean())
    avg_pulses_sm3 = 0.0 * p0 + 1.0 * p1 + 2.0 * p2 + 3.0 * p3
    # In 2's-complement (where negative numbers have MSB=1 -> full 4 pulses whenever any entry < 0):
    has_neg = (q[:, :, : ng * k].reshape(B * L, ng, k) < 0).any(axis=2)
    pulses_tc4 = np.where(gmax == 0, 0, np.where(has_neg, 4, np.where(gmax == 1, 1, np.where(gmax <= 3, 2, 3))))
    avg_pulses_tc4 = float(pulses_tc4.mean())
    return {
        "k": k,
        "zero_group_pct": round(p0 * 100.0, 2),
        "p1_pct": round(p1 * 100.0, 2),
        "p2_pct": round(p2 * 100.0, 2),
        "p3_pct": round(p3 * 100.0, 2),
        "avg_pulses_sm3": round(avg_pulses_sm3, 3),
        "avg_pulses_tc4": round(avg_pulses_tc4, 3),
        "effective_max_pulses": 3 if is_unsigned_3b else 4,
        "skip_savings_vs_full_pct": round((1.0 - (avg_pulses_sm3 / (3.0 if is_unsigned_3b else 4.0))) * 100.0, 2),
    }


def main():
    t0 = time.perf_counter()
    ckpt_p = RESULTS_DIR / "HashFormerV3_8.5M_IsoArea_A4_Universal_1.5GB.pt"
    ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    sd = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
    cfg = ck.get("cfg", PRESETS_V3["8.5M_V3_A4_IsoArea"]) if isinstance(ck, dict) else PRESETS_V3["8.5M_V3_A4_IsoArea"]
    model = HashFormerV3(**cfg)
    model.load_state_dict(sd)
    model.eval()
    print(f"Loaded {ckpt_p.name}: d={cfg['d_model']}, d_ff={cfg['d_ff']}, 2L, A4+ReLU^2", flush=True)

    # Check if n_ff_mid.w has any negative signs (fold into w2 columns if so -> pure UINT3 input!)
    b0 = model.blocks[0]
    b1 = model.blocks[1]
    neg_subln_0 = int((b0.n_ff_mid.w < 0).sum().item())
    neg_subln_1 = int((b1.n_ff_mid.w < 0).sum().item())
    print(f"SubLN n_ff_mid.w negative entries: blk0={neg_subln_0}/{cfg['d_ff']}, blk1={neg_subln_1}/{cfg['d_ff']}", flush=True)

    # Real CPU forward pass on 4 diverse real datasets (256 consecutive tokens each = 1,024 tokens)
    ds_names = ["magnifica_humanitas", "source_code", "elf_tar", "sqlite_db"]
    L_seq = 256
    blocks_np = np.stack([
        np.frombuffer(Path(TEST_FILES[n]).read_bytes()[:L_seq], dtype=np.uint8).copy()
        for n in ds_names
    ])
    x_in = np.empty((len(ds_names), L_seq), dtype=np.int64)
    x_in[:, 0] = 256
    x_in[:, 1:] = blocks_np[:, :-1]
    xt = torch.from_numpy(x_in)

    captured = {}
    with torch.inference_mode():
        h = model.emb(xt)
        if model.bi_emb is not None:
            x_prev = torch.zeros_like(xt); x_prev[:, 1:] = xt[:, :-1]
            bi_idx = (131 * xt + 17 * x_prev) & (model.bigram_slots - 1)
            h = h + model.bi_emb(bi_idx)
        for li, blk in enumerate(model.blocks):
            hc = F.silu(blk.dw_conv(blk.n_rec(h)))
            if li == 1:
                captured["b1_rec_k_in"] = quant_a4(hc)
            hr = parallel_mingru_scan(blk.rec_k(hc), blk.rec_v(hc)).to(h.dtype)
            hr_n = blk.n_rec_mid(hr)
            if li == 1:
                captured["b1_rec_out_in"] = quant_a4(hr_n)
            h = h + blk.rec_out(hr_n)
            xn = blk.n_par(h)
            if li == 1:
                captured["b1_w1_in"] = quant_a4(xn)
            ao, st = blk.hash_attn.forward_exact_sram(xn)
            act = F.relu(blk.w1(xn)).square()
            act_n = blk.n_ff_mid(act)
            if li == 1:
                # Fold sign of SubLN weight into W_w2 so input to w2 is guaranteed non-negative UINT3 [0..7]!
                sgn_w = torch.where(blk.n_ff_mid.w >= 0, 1.0, -1.0)
                act_u3 = quant_a4(act_n * sgn_w)  # strictly in [0..7]!
                captured["b1_w2_in_u3"] = np.clip(act_u3, 0, 7).astype(np.int8)
                w2_q = quant_ternary(blk.w2.weight) * sgn_w.numpy().astype(np.int8)[None, :]
            ff = blk.w2(act_n)
            h = h + ao + ff

    W_dict = {
        "b1_rec_k": quant_ternary(b1.rec_k.weight),
        "b1_rec_out": quant_ternary(b1.rec_out.weight),
        "b1_w1": quant_ternary(b1.w1.weight),
        "b1_w2": w2_q.astype(np.int8),
        "b1_out_proj": quant_ternary(b1.hash_attn.out_proj.weight),
    }

    pop4 = np.array([bin(i).count("1") for i in range(16)], dtype=np.float32)
    stats = {"checkpoint": ckpt_p.name, "cfg": cfg, "layers": {}}

    print("\n=== REAL HASHFORMERV3 (8.5M A4 + ReLU^2) ACTIVATION & LAGS PULSE-SKIP STATS ===", flush=True)
    for lname, akey, is_u3 in [
        ("b1_w1", "b1_w1_in", False),
        ("b1_rec_k", "b1_rec_k_in", False),
        ("b1_rec_out", "b1_rec_out_in", False),
        ("b1_w2", "b1_w2_in_u3", True),
    ]:
        W = W_dict[lname]
        q = captured[akey]
        u4 = q.astype(np.int32) & 0xF
        ch_zero = (q == 0).mean(axis=(0, 1)) * 100.0
        ch_eq0 = (q[:, 1:, :] == q[:, :-1, :]).mean(axis=(0, 1)) * 100.0
        tc4 = float(pop4[u4[:, 1:, :] ^ u4[:, :-1, :]].mean())
        gstats = {f"k{k}": group_pulse_stats(q, k, is_unsigned_3b=is_u3) for k in (4, 8, 16, 32)}
        stats["layers"][lname] = {
            "w_shape": list(W.shape),
            "w_zero_pct": round(float((W == 0).mean() * 100.0), 2),
            "is_unsigned_3b": is_u3,
            "act_zero_pct": round(float(ch_zero.mean()), 2),
            "act_zero_p10_p90": [round(float(np.percentile(ch_zero, 10)), 1), round(float(np.percentile(ch_zero, 90)), 1)],
            "act_eq0_pct": round(float(ch_eq0.mean()), 2),
            "act_tc4_flips": round(tc4, 3),
            "lags_group_skip": gstats,
        }
        g4, g8 = gstats["k4"], gstats["k8"]
        print(f"  [{lname:<10} {'UINT3' if is_u3 else 'INT4 '}] W0={stats['layers'][lname]['w_zero_pct']:4.1f}% | "
              f"A0={ch_zero.mean():5.2f}% (p10={np.percentile(ch_zero,10):4.1f}..p90={np.percentile(ch_zero,90):4.1f}%) | "
              f"eq0={ch_eq0.mean():5.1f}% | tc4={tc4:.3f} | "
              f"LAGS k=4: {g4['zero_group_pct']:5.1f}% 0-pulse, avg={g4['avg_pulses_sm3']:.2f}p(SM)/{g4['avg_pulses_tc4']:.2f}p(TC) | "
              f"k=8: {g8['zero_group_pct']:5.1f}% 0-pulse, avg={g8['avg_pulses_sm3']:.2f}p(SM)/{g8['avg_pulses_tc4']:.2f}p(TC)", flush=True)

    # Save real V3 slices + traces for OpenROAD P&R + VCD!
    np.savez_compressed(
        RESULTS_DIR / "v3_8p5m_a4_traces.npz",
        W_b1_w1=W_dict["b1_w1"][:64, :],
        W_b1_w2=W_dict["b1_w2"][:64, :],
        W_b1_rec_k=W_dict["b1_rec_k"][:64, :],
        W_b1_rec_out=W_dict["b1_rec_out"][:64, :],
        A4_b1_w1=captured["b1_w1_in"],
        U3_b1_w2=captured["b1_w2_in_u3"],
        A4_b1_rec_k=captured["b1_rec_k_in"],
        A4_b1_rec_out=captured["b1_rec_out_in"],
    )
    out_j = RESULTS_DIR / "v3_8p5m_a4_lags_stats.json"
    out_j.write_text(json.dumps(stats, indent=2))
    print(f"\nSaved -> {out_j} & v3_8p5m_a4_traces.npz ({time.perf_counter()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
