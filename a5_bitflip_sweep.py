#!/usr/bin/env python3
"""Non-Oscillating A5 (INT5) Internal-State Bit-Flip Sweep on 23.0M Dense 1-Slot HashFormer!

Replaces oscillating periodic LSB cosines with a clean, monotonic Two's-Complement A5 flip surrogate
applied directly to ALL internal states & accumulators (`h_rec`, `hash_out`, `ffn_act`, `ffn_out`, `residual`):
  - Smooth normalized A5 L1 temporal pull: `|q_norm[t] - q_norm[t-1]|` (pushes `q[t] -> q[t-1]` cleanly + rewards quiet channels -> 0!)
  - Explicit Sign-Crossing Cliff Penalty: `2.5 * |sigmoid(-q[t]/0.75) - sigmoid(-q[t-1]/0.75)|` (eliminates the 5-bit `0 <-> -1` cliff!)

Measures exact 10-dataset 4 KB AC bpb + exact 5-bit Two's-Comp & Gray Hamming flips + exact `eq0` skip % across every internal state!
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torch.utils.checkpoint as ckpt

from act_precision_ablation import patch_activation_bits
from delta_ternary_bench import DATA_DIR, RESULTS_DIR, TEST_FILES, parallel_mingru_scan
from scaled_ternary_1slot import ScaledTernary1SlotHashFormer, eval_scaled_10ds


def smooth_a5_flip_loss(x: torch.Tensor) -> torch.Tensor:
    """Non-oscillating A5 ([-15, +15]) bit-flip proxy: monotonic L1 in q/15 + explicit 0 <-> -1 sign-cliff penalty."""
    xf = x.float()
    sc = xf.abs().amax(dim=-1, keepdim=True).detach().clamp_min(1e-5) / 15.0
    q = torch.clamp(xf / sc, -15.0, 15.0)
    # 1. Monotonic L1 in normalized [-1, 1] units (drives |q[t] - q[t-1]| -> 0 cleanly, zero LSB oscillation!)
    l1_pull = (q[:, 1:] - q[:, :-1]).abs().mean() / 15.0
    # 2. Explicit Two's-Comp sign-crossing penalty (0 <-> -1 flips all 5 bits in INT5!)
    s = torch.sigmoid(-q / 0.75)
    sign_pen = (s[:, 1:] - s[:, :-1]).abs().mean()
    return l1_pull + 1.5 * sign_pen


def forward_a5_internal_flips(model: ScaledTernary1SlotHashFormer, x_in: torch.Tensor, tau: float = 0.20):
    h = model.emb(x_in)
    bals, fls = [], []
    use_ckpt = model.training
    for blk in model.blocks:
        def _fn(inp, _b=blk):
            hc = F.silu(_b._conv(_b.n_rec(inp)))
            h_rec = parallel_mingru_scan(_b.rec_k(hc), _b.rec_v(hc)).to(inp.dtype)
            x1 = inp + _b.rec_out(h_rec)
            ha = _b.n_attn(x1)
            ao, _, _, bal = _b.hash_attn.forward_train(ha, tau=tau, null_thresh=8.6, hard_keys=True, hard_select=True)
            x2 = x1 + ao
            hf = _b.n_ff(x2)
            u, g = _b.w12(hf).chunk(2, dim=-1)
            act = F.silu(u) * g
            ff_out = _b.w3(act)
            x3 = x2 + ff_out
            fl = (
                0.25 * smooth_a5_flip_loss(h_rec)
                + 0.15 * smooth_a5_flip_loss(ao)
                + 0.25 * smooth_a5_flip_loss(act)
                + 0.15 * smooth_a5_flip_loss(ff_out)
                + 0.20 * smooth_a5_flip_loss(x3)
            )
            return x3, bal, fl
        if use_ckpt:
            h, bal, fl = ckpt.checkpoint(_fn, h, use_reentrant=False)
        else:
            h, bal, fl = _fn(h)
        bals.append(bal); fls.append(fl)
    n = len(model.blocks)
    return model.head(model.norm(h)), sum(bals) / n, sum(fls) / n


def _exact_a5_metrics(t: torch.Tensor, pop_lut: np.ndarray) -> tuple[float, float, float]:
    sc = t.float().abs().amax(dim=-1, keepdim=True).clamp_min(1e-5) / 15.0
    q = torch.clamp(torch.round(t.float() / sc), -15, 15).to(torch.int16).cpu().numpy()
    u5 = (q & 0x1F).astype(np.int32)
    tc = float(pop_lut[u5[:, 1:] ^ u5[:, :-1]].mean())
    off = (q + 16).astype(np.int32)
    gr = off ^ (off >> 1)
    gray = float(pop_lut[gr[:, 1:] ^ gr[:, :-1]].mean())
    eq0 = float((q[:, 1:] == q[:, :-1]).mean() * 100.0)
    return tc, gray, eq0


@torch.inference_mode()
def measure_a5_internal_flips(model: ScaledTernary1SlotHashFormer, sample_blocks: np.ndarray) -> dict:
    model.eval()
    pop_lut = np.array([bin(i).count("1") for i in range(32)], dtype=np.float32)
    buckets = {k: [[], [], []] for k in ("mingru_state", "hash_out", "ffn_act", "ffn_out", "residual")}
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        x_in = np.empty((len(sample_blocks), 4096), dtype=np.int64)
        x_in[:, 0] = 256; x_in[:, 1:] = sample_blocks[:, :-1]
        h = model.emb(torch.from_numpy(x_in).cuda())
        for blk in model.blocks:
            hc = F.silu(blk._conv(blk.n_rec(h)))
            h_rec = parallel_mingru_scan(blk.rec_k(hc), blk.rec_v(hc)).to(h.dtype)
            x1 = h + blk.rec_out(h_rec)
            ha = blk.n_attn(x1)
            ao = torch.cat([blk.hash_attn.forward_exact_sram(ha[i : i + 1])[0] for i in range(len(sample_blocks))], dim=0)
            x2 = x1 + ao
            hf = blk.n_ff(x2)
            u, g = blk.w12(hf).chunk(2, dim=-1)
            act = F.silu(u) * g
            ff_out = blk.w3(act)
            h = x2 + ff_out
            for name, ten in [("mingru_state", h_rec), ("hash_out", ao), ("ffn_act", act), ("ffn_out", ff_out), ("residual", h)]:
                a, b, c = _exact_a5_metrics(ten, pop_lut)
                buckets[name][0].append(a); buckets[name][1].append(b); buckets[name][2].append(c)

    out = {}
    weights = {"mingru_state": 0.25, "hash_out": 0.15, "ffn_act": 0.25, "ffn_out": 0.15, "residual": 0.20}
    tot_tc = tot_gr = tot_eq0 = 0.0
    for k, (tc_l, gr_l, eq_l) in buckets.items():
        tc_m, gr_m, eq_m = float(np.mean(tc_l)), float(np.mean(gr_l)), float(np.mean(eq_l))
        out[f"{k}_tc5"] = round(tc_m, 3); out[f"{k}_gray5"] = round(gr_m, 3); out[f"{k}_eq0_pct"] = round(eq_m, 1)
        tot_tc += weights[k] * tc_m; tot_gr += weights[k] * gr_m; tot_eq0 += weights[k] * eq_m
    out["weighted_internal_tc5"] = round(tot_tc, 3)
    out["weighted_internal_gray5"] = round(tot_gr, 3)
    out["weighted_internal_eq0_pct"] = round(tot_eq0, 1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(RESULTS_DIR / "Ternary_W158_8L_d512_12H9b_1Slot_DenseVerify_2GB.pt"))
    ap.add_argument("--corpus", default=str(DATA_DIR / "_corpus_2gb_standard.bin"))
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--lambdas", default="0.0,0.05,0.15,0.40,1.00,2.50")
    ap.add_argument("--out", default="a5_nonosc_internal_sweep_23M_results.json")
    args = ap.parse_args()

    tot_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    torch.cuda.set_per_process_memory_fraction(0.28 if tot_gb > 40 else 0.90)
    raw_mm = np.memmap(args.corpus, dtype=np.uint8, mode="r")
    n_blocks = len(raw_mm) // 4096
    test_data = {n: np.array(np.frombuffer(Path(p).read_bytes()[:65536], dtype=np.uint8)[:65536], copy=True) for n, p in TEST_FILES.items()}
    sample_blocks = np.stack([
        test_data["magnifica_humanitas"][:4096], test_data["source_code"][:4096],
        test_data["elf_tar"][:4096], test_data["sqlite_db"][:4096], test_data["raw_image_512"][:4096],
    ])

    lambdas = [float(x) for x in args.lambdas.split(",")]
    out_path = RESULTS_DIR / args.out
    results = json.loads(out_path.read_text())["results"] if out_path.exists() else []
    done = {round(float(r["lam_flip"]), 6) for r in results}

    for lam in lambdas:
        if round(lam, 6) in done:
            print(f"Skipping already-done lam={lam}", flush=True)
            continue
        t0 = time.perf_counter()
        torch.manual_seed(42)
        model = ScaledTernary1SlotHashFormer(
            d_model=512, n_layers=8, n_heads=12, d_ff=1152, key_bits=9, val_bits=16, sparse_gates=False
        ).cuda()
        model.load_state_dict(torch.load(args.ckpt, map_location="cuda", weights_only=True))
        patch_activation_bits(model, 5)

        opt = torch.optim.AdamW(model.parameters(), lr=8.0e-4, weight_decay=0.01)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=1.0e-4)
        rng = np.random.default_rng(1234)
        model.train()
        print(f"\n=== [A5 Non-Oscillating Internal Sweep lam={lam}] steps={args.steps} ===", flush=True)
        ema = None
        for step in range(1, args.steps + 1):
            frac = (step - 1) / max(1, args.steps - 1)
            tau = 0.25 * ((0.10 / 0.25) ** frac)
            bs, L, grad_accum = (4, 1024, 2) if step <= int(args.steps * 0.90) else (1, 4096, 2)
            opt.zero_grad(set_to_none=True)
            ce_v = fl_v = 0.0
            for _ in range(grad_accum):
                blks = rng.integers(0, n_blocks, size=bs)
                if L < 4096:
                    offs = rng.integers(0, 4096 - L + 1, size=bs)
                    raw_b = np.stack([raw_mm[b * 4096 + o : b * 4096 + o + L] for b, o in zip(blks, offs)])
                else:
                    raw_b = np.stack([raw_mm[b * 4096 : (b + 1) * 4096] for b in blks])
                x_in = np.empty((bs, L), dtype=np.int64); x_in[:, 0] = 256; x_in[:, 1:] = raw_b[:, :-1]
                xt = torch.from_numpy(x_in).cuda(); yt = torch.from_numpy(raw_b.astype(np.int64)).cuda()
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits, bal, fl = forward_a5_internal_flips(model, xt, tau=tau)
                    ce_bpb = F.cross_entropy(logits.reshape(-1, 256), yt.reshape(-1)) / math.log(2.0)
                    loss = (ce_bpb + 0.02 * bal + lam * fl) / grad_accum
                loss.backward()
                ce_v += ce_bpb.item() / grad_accum; fl_v += fl.item() / grad_accum
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            ema = ce_v if ema is None else 0.95 * ema + 0.05 * ce_v
            if step % 200 == 0 or step == args.steps:
                print(f"  [a5 lam={lam:4.2f}] step {step:4d}/{args.steps} | L={L:4d} | ema={ema:.4f} | fl_proxy={fl_v:.3f} | {time.perf_counter()-t0:.0f}s", flush=True)

        ev = eval_scaled_10ds(model, test_data, n_blocks=16)
        im = measure_a5_internal_flips(model, sample_blocks)
        row = {
            "lam_flip": lam,
            "all10_bpb": ev["mean_all10"],
            "text5_bpb": ev["mean_text5"],
            "bin5_bpb": ev["mean_bin5"],
            **im,
            "datasets": ev["datasets"],
            "elapsed_sec": round(time.perf_counter() - t0, 1),
        }
        results.append(row)
        print(f"==> [A5 lam={lam:4.2f}] all10={ev['mean_all10']:.4f} (text5={ev['mean_text5']:.4f}, bin5={ev['mean_bin5']:.4f}) | "
              f"INTERNAL TC5={im['weighted_internal_tc5']:.2f}/5 Gray5={im['weighted_internal_gray5']:.2f}/5 "
              f"(MinGRU={im['mingru_state_tc5']:.2f}, Res={im['residual_tc5']:.2f}, Act={im['ffn_act_tc5']:.2f}) | "
              f"eq0={im['weighted_internal_eq0_pct']:.1f}%", flush=True)
        out_path.write_text(json.dumps({"results": results}, indent=2))
        del model; torch.cuda.empty_cache()

    print(f"\nSaved A5 Non-Oscillating Internal Sweep -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
