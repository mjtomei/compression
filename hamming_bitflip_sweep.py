#!/usr/bin/env python3
"""Exact STE Bit-Plane Hamming Distance Bit-Flip Minimization on INTERNAL STATE + Outputs!

Fixes BOTH limitations of L1 activation-delta proxies:
  1. Forward pass computes 100% EXACT Two's-Complement INT8 Hamming distance
     `popcount((q[t] & 0xFF) ^ (q[t-1] & 0xFF))` across all 8 bit-planes (so `-1 <-> 0`
     costs 8 flips and `63 <-> 64` costs 7 flips, while `0 <-> 64` costs only 1 flip!),
     with smooth periodic cosine + sign-sigmoid STE gradients on every bit plane!
  2. Applied directly to INTERNAL STATE & ACCUMULATOR outputs of every layer:
       - MinGRU internal recurrent state register `h_rec[t]`
       - Hash SRAM retrieved value bus `ao[t]`
       - FFN internal gated activation `act[t]` AND accumulated output `w3(act)[t]`
       - Layer residual stream state `x[t]`

Runs an apples-to-apples Epoch-2 sweep from our verified `23.0M` Dense `1-Slot 1R1W`
checkpoint (`Ternary_W158_8L_d512_12H9b_1Slot_DenseVerify_2GB.pt`) and reports exact
10-dataset lossless 4 KB AC bpb + exact Two's-Comp & Gray Hamming flips on EVERY internal state!
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as ckpt

from delta_ternary_bench import DATA_DIR, RESULTS_DIR, TEST_FILES, parallel_mingru_scan
from scaled_ternary_1slot import ScaledTernary1SlotHashFormer, eval_scaled_10ds


def ste_twos_comp_hamming(x: torch.Tensor) -> torch.Tensor:
    """Differentiable EXACT Two's-Complement INT8 Hamming distance between consecutive bytes t-1 -> t.

    Forward value: exact mean bit-flips per INT8 channel in [0, 8].
    Backward gradient: Straight-Through Estimator via exact periodic bit-plane surrogates
      - bits k = 0..6: 0.5 * (1 - cos(pi * (q - (0.5 * 2^k - 0.5)) / 2^k))
      - bit  k = 7 (sign): sigmoid(-q / 2.0)
    So boundaries like -1 <-> 0 (8 flips) and 63 <-> 64 (7 flips) receive full multi-bit gradient!
    """
    xf = x.float()
    sc = xf.abs().amax(dim=-1, keepdim=True).detach().clamp_min(1e-5) / 127.0
    q_cont = torch.clamp(xf / sc, -127.0, 127.0)
    q_int = torch.round(q_cont).to(torch.int16)
    u8 = (q_int & 0xFF)  # exact Two's-Complement unsigned byte 0..255

    shifts = torch.arange(8, device=x.device, dtype=torch.int16)
    b_hard = ((u8.unsqueeze(-1) >> shifts) & 1).float()  # (B, L, D, 8)

    # Smooth bit-plane surrogates matching Two's-Complement bit transitions
    ks = torch.arange(7, device=x.device, dtype=torch.float32)
    pow2 = torch.pow(2.0, ks)  # [1, 2, 4, 8, 16, 32, 64]
    centers = 0.5 * pow2 - 0.5
    b_soft_06 = 0.5 * (1.0 - torch.cos(math.pi * (q_cont.unsqueeze(-1) - centers) / pow2))
    b_soft_7 = torch.sigmoid(-q_cont.unsqueeze(-1) / 2.0)
    b_soft = torch.cat([b_soft_06, b_soft_7], dim=-1)

    b_ste = b_hard + (b_soft - b_soft.detach())
    # Exact bit XOR per plane: |b[t] - b[t-1]| in {0, 1} forward; sign(b_hard[t] - b_hard[t-1]) backward!
    flips = (b_ste[:, 1:] - b_ste[:, :-1]).abs().sum(dim=-1)  # (B, L-1, D) in [0..8]
    return flips.mean()


def forward_with_internal_hamming(
    model: ScaledTernary1SlotHashFormer,
    x_in: torch.Tensor,
    tau: float = 0.25,
    null_thresh: float = 8.6,
    hard_keys: bool = True,
    hard_select: bool = True,
):
    """Run ScaledTernary1SlotHashFormer with checkpointing and return exact internal-state Hamming loss."""
    h = model.emb(x_in)
    bals, hams = [], []
    use_ckpt = model.training

    for blk in model.blocks:
        def _blk_fn(inp, _b=blk):
            hc = F.silu(_b._conv(_b.n_rec(inp)))
            h_rec = parallel_mingru_scan(_b.rec_k(hc), _b.rec_v(hc)).to(inp.dtype)
            x1 = inp + _b.rec_out(h_rec)

            ha = _b.n_attn(x1)
            ao, _, _, bal = _b.hash_attn.forward_train(
                ha, tau=tau, null_thresh=null_thresh, hard_keys=hard_keys, hard_select=hard_select
            )
            x2 = x1 + ao

            hf = _b.n_ff(x2)
            u, g = _b.w12(hf).chunk(2, dim=-1)
            act = F.silu(u) * g
            ff_out = _b.w3(act)
            x3 = x2 + ff_out

            # Exact Two's-Complement Hamming flips across INTERNAL STATE + ACCUMULATORS:
            #   25% MinGRU state register h_rec
            #   15% Hash SRAM retrieved output ao
            #   25% FFN gated internal state act
            #   15% FFN accumulator output ff_out
            #   20% Residual stream state x3
            ham = (
                0.25 * ste_twos_comp_hamming(h_rec)
                + 0.15 * ste_twos_comp_hamming(ao)
                + 0.25 * ste_twos_comp_hamming(act)
                + 0.15 * ste_twos_comp_hamming(ff_out)
                + 0.20 * ste_twos_comp_hamming(x3)
            )
            return x3, bal, ham

        if use_ckpt:
            h, bal, ham = ckpt.checkpoint(_blk_fn, h, use_reentrant=False)
        else:
            h, bal, ham = _blk_fn(h)
        bals.append(bal)
        hams.append(ham)

    n = len(model.blocks)
    return model.head(model.norm(h)), sum(bals) / n, sum(hams) / n


def _exact_wire_metrics(t: torch.Tensor, pop_lut: np.ndarray) -> tuple[float, float, float]:
    sc = t.float().abs().amax(dim=-1, keepdim=True).clamp_min(1e-5) / 127.0
    q = torch.clamp(torch.round(t.float() / sc), -127, 127).to(torch.int16).cpu().numpy()
    u8 = (q & 0xFF).astype(np.uint8)
    tc = float(pop_lut[u8[:, 1:] ^ u8[:, :-1]].mean())
    off = (q + 128).astype(np.uint8)
    gr = off ^ (off >> 1)
    gray = float(pop_lut[gr[:, 1:] ^ gr[:, :-1]].mean())
    eq0 = float((q[:, 1:] == q[:, :-1]).mean() * 100.0)
    return tc, gray, eq0


@torch.inference_mode()
def measure_internal_state_flips(model: ScaledTernary1SlotHashFormer, sample_blocks: np.ndarray) -> dict:
    """Measure exact Two's-Comp Hamming, Gray Hamming, and exact delta==0 skip % on EVERY internal state!"""
    model.eval()
    pop_lut = np.array([bin(i).count("1") for i in range(256)], dtype=np.float32)
    buckets = {k: [[], [], []] for k in ("mingru_state", "hash_out", "ffn_act", "ffn_out", "residual")}

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        x_in = np.empty((len(sample_blocks), 4096), dtype=np.int64)
        x_in[:, 0] = 256
        x_in[:, 1:] = sample_blocks[:, :-1]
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
                a, b, c = _exact_wire_metrics(ten, pop_lut)
                buckets[name][0].append(a)
                buckets[name][1].append(b)
                buckets[name][2].append(c)

    out = {}
    weights = {"mingru_state": 0.25, "hash_out": 0.15, "ffn_act": 0.25, "ffn_out": 0.15, "residual": 0.20}
    tot_tc = tot_gr = tot_eq0 = 0.0
    for k, (tc_l, gr_l, eq_l) in buckets.items():
        tc_m, gr_m, eq_m = float(np.mean(tc_l)), float(np.mean(gr_l)), float(np.mean(eq_l))
        out[f"{k}_tc_flips"] = round(tc_m, 3)
        out[f"{k}_gray_flips"] = round(gr_m, 3)
        out[f"{k}_eq0_pct"] = round(eq_m, 1)
        tot_tc += weights[k] * tc_m
        tot_gr += weights[k] * gr_m
        tot_eq0 += weights[k] * eq_m
    out["weighted_internal_tc_flips"] = round(tot_tc, 3)
    out["weighted_internal_gray_flips"] = round(tot_gr, 3)
    out["weighted_internal_eq0_pct"] = round(tot_eq0, 1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--ckpt", default=str(RESULTS_DIR / "Ternary_W158_8L_d512_12H9b_1Slot_DenseVerify_2GB.pt"))
    ap.add_argument("--corpus", default=str(DATA_DIR / "_corpus_2gb_standard.bin"))
    ap.add_argument("--d_model", type=int, default=512)
    ap.add_argument("--n_layers", type=int, default=8)
    ap.add_argument("--n_heads", type=int, default=12)
    ap.add_argument("--d_ff", type=int, default=1152)
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--lambdas", default="0.0,0.03,0.10,0.25,0.60,1.50")
    ap.add_argument("--out", default="hamming_internal_sweep_23M_results.json")
    args = ap.parse_args()

    if args.dry_run:
        # Verify exact forward Hamming AND multi-bit gradient at -1 <-> 0 vs 0 <-> 64!
        pop_lut = np.array([bin(i).count("1") for i in range(256)], dtype=np.float32)
        torch.manual_seed(0)
        x = torch.randn(2, 32, 64, requires_grad=True)
        h_ste = ste_twos_comp_hamming(x)
        h_ste.backward()
        sc = x.detach().abs().amax(dim=-1, keepdim=True).clamp_min(1e-5) / 127.0
        q = torch.clamp(torch.round(x.detach() / sc), -127, 127).to(torch.int16).numpy()
        u8 = (q & 0xFF).astype(np.uint8)
        h_ref = float(pop_lut[u8[:, 1:] ^ u8[:, :-1]].mean())
        assert abs(h_ste.item() - h_ref) < 1e-5, f"Mismatch {h_ste.item()} vs {h_ref}"

        # Check specific boundary transitions: (-1 <-> 0 = 8 flips) vs (63 <-> 64 = 7 flips) vs (0 <-> 64 = 1 flip)
        for label, v0, v1, exp_fl in [("0<->-1", 0.0, -1.0, 8), ("63<->64", 63.0, 64.0, 7), ("0<->64", 0.0, 64.0, 1)]:
            # Include a +127 anchor channel so scale = 1.0 exact!
            t = torch.tensor([[[127.0, v0], [127.0, v1]]], requires_grad=True)
            loss = ste_twos_comp_hamming(t) * 2.0  # sum over the 2 channels (anchor has 0 flips!)
            loss.backward()
            print(f"  {label:8s}: exact_flips={loss.item():.1f} (exp={exp_fl}) | grad(v0)={t.grad[0,0,1].item():+.3f} grad(v1)={t.grad[0,1,1].item():+.3f}")
            assert abs(loss.item() - exp_fl) < 1e-5
        print(f"HAMMING STE DRY RUN OK! random_diff={abs(h_ste.item()-h_ref):.1e} | grad_norm={x.grad.norm().item():.3f}")
        return

    tot_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    torch.cuda.set_per_process_memory_fraction(0.28 if tot_gb > 40 else 0.90)
    raw_mm = np.memmap(args.corpus, dtype=np.uint8, mode="r")
    n_blocks = len(raw_mm) // 4096
    test_data = {n: np.array(np.frombuffer(Path(p).read_bytes()[:65536], dtype=np.uint8)[:65536], copy=True) for n, p in TEST_FILES.items()}
    sample_blocks = np.stack([
        test_data["magnifica_humanitas"][:4096],
        test_data["source_code"][:4096],
        test_data["elf_tar"][:4096],
        test_data["sqlite_db"][:4096],
        test_data["raw_image_512"][:4096],
    ])

    lambdas = [float(x) for x in args.lambdas.split(",")]
    out_path = RESULTS_DIR / args.out
    results = json.loads(out_path.read_text())["results"] if out_path.exists() else []
    done_lams = {round(float(r["lam_hamming"]), 6) for r in results}

    for lam_h in lambdas:
        if round(lam_h, 6) in done_lams:
            print(f"Skipping already-completed lam_hamming={lam_h}", flush=True)
            continue
        t0 = time.perf_counter()
        torch.manual_seed(42)
        model = ScaledTernary1SlotHashFormer(
            d_model=args.d_model, n_layers=args.n_layers, n_heads=args.n_heads,
            d_ff=args.d_ff, key_bits=9, val_bits=16, sparse_gates=False
        ).cuda()
        model.load_state_dict(torch.load(args.ckpt, map_location="cuda", weights_only=True))

        opt = torch.optim.AdamW(model.parameters(), lr=8.0e-4, weight_decay=0.01)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=1.0e-4)
        rng = np.random.default_rng(1234)
        model.train()

        print(f"\n=== [Internal-State Exact STE Hamming lam={lam_h}] steps={args.steps} | Dense 1-Slot ===", flush=True)
        ema = None
        for step in range(1, args.steps + 1):
            frac = (step - 1) / max(1, args.steps - 1)
            tau = 0.25 * ((0.10 / 0.25) ** frac)
            bs, L, grad_accum = (4, 1024, 2) if step <= int(args.steps * 0.90) else (1, 4096, 2)
            opt.zero_grad(set_to_none=True)
            ce_v = ham_v = 0.0
            for _ in range(grad_accum):
                blks = rng.integers(0, n_blocks, size=bs)
                if L < 4096:
                    offs = rng.integers(0, 4096 - L + 1, size=bs)
                    raw_batch = np.stack([raw_mm[b * 4096 + o : b * 4096 + o + L] for b, o in zip(blks, offs)])
                else:
                    raw_batch = np.stack([raw_mm[b * 4096 : (b + 1) * 4096] for b in blks])
                x_in = np.empty((bs, L), dtype=np.int64); x_in[:, 0] = 256; x_in[:, 1:] = raw_batch[:, :-1]
                xt = torch.from_numpy(x_in).cuda()
                yt = torch.from_numpy(raw_batch.astype(np.int64)).cuda()
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits, bal, ham = forward_with_internal_hamming(model, xt, tau=tau, null_thresh=8.6, hard_keys=True, hard_select=True)
                    ce_bpb = F.cross_entropy(logits.reshape(-1, 256), yt.reshape(-1)) / math.log(2.0)
                    loss = (ce_bpb + 0.02 * bal + lam_h * ham) / grad_accum
                loss.backward()
                ce_v += ce_bpb.item() / grad_accum
                ham_v += ham.item() / grad_accum
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            ema = ce_v if ema is None else 0.95 * ema + 0.05 * ce_v
            if step % 200 == 0 or step == args.steps:
                print(f"  [ham={lam_h:4.2f}] step {step:4d}/{args.steps} | L={L:4d} | ema={ema:.4f} | "
                      f"internal_TC_flips={ham_v:.2f}/8 | {time.perf_counter()-t0:.1f}s", flush=True)

        ev = eval_scaled_10ds(model, test_data, n_blocks=16)
        im = measure_internal_state_flips(model, sample_blocks)
        avg_hit = round(float(np.mean([s["hit_rate_pct"] for s in ev["layer_sram_stats"]])), 1)
        row = {
            "lam_hamming": lam_h,
            "all10_bpb": ev["mean_all10"],
            "text5_bpb": ev["mean_text5"],
            "bin5_bpb": ev["mean_bin5"],
            "sram_hit_pct": avg_hit,
            **im,
            "datasets": ev["datasets"],
            "elapsed_sec": round(time.perf_counter() - t0, 1),
        }
        results.append(row)
        print(f"==> [lam_ham={lam_h:4.2f}] all10={ev['mean_all10']:.4f} (text5={ev['mean_text5']:.4f}, bin5={ev['mean_bin5']:.4f}) | "
              f"hit={avg_hit}% | INTERNAL TC={im['weighted_internal_tc_flips']:.2f}/8 Gray={im['weighted_internal_gray_flips']:.2f}/8 "
              f"(MinGRU={im['mingru_state_tc_flips']:.2f}, Res={im['residual_tc_flips']:.2f}, Act={im['ffn_act_tc_flips']:.2f}) | "
              f"eq0={im['weighted_internal_eq0_pct']:.1f}%", flush=True)
        out_path.write_text(json.dumps({"results": results}, indent=2))
        del model
        torch.cuda.empty_cache()

    print(f"\nSaved Internal-State Exact STE Hamming Pareto -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
