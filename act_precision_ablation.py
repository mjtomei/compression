#!/usr/bin/env python3
"""Activation Precision Ablation (INT8 vs INT6 vs INT5 vs INT4 vs INT3) on W1.58 Ternary Dense 1-Slot HashFormer!

Starts from our verified `23.0M` Dense `1-Slot 1R1W` checkpoint (`2.7350 bpb`) and tests every
activation bit-width `A_bits in [8, 6, 5, 4, 3]` (signed symmetric per-token quantization `[-qmax, +qmax]`):
  1. Zero-shot exact 10-dataset 4 KB AC bpb (immediate drop without retraining)
  2. Short QAT fine-tune (500 steps = 4.1 MB fresh data) -> exact 10-dataset 4 KB AC bpb
  3. Exact Two's-Complement Hamming bit-flips per channel at that bit-width `A_bits`!
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from delta_ternary_bench import DATA_DIR, RESULTS_DIR, TEST_FILES
from scaled_ternary_1slot import ScaledTernary1SlotHashFormer, eval_scaled_10ds
from ternary_hashformer import BitLinearA8


def patch_activation_bits(model: ScaledTernary1SlotHashFormer, bits: int):
    """Monkey-patch every BitLinearA8.quant_act_int8 to symmetric signed `bits`-bit quantization."""
    qmax = float((1 << (bits - 1)) - 1)  # 8->127, 6->31, 5->15, 4->7, 3->3

    def _make_qfn(qm: float):
        def _quant(x: torch.Tensor) -> torch.Tensor:
            scale = x.abs().amax(dim=-1, keepdim=True).clamp_min(1e-5) / qm
            x_q = torch.clamp(torch.round(x / scale), -qm, qm) * scale
            return x + (x_q - x).detach()
        return _quant

    qfn = _make_qfn(qmax)
    for m in model.modules():
        if isinstance(m, BitLinearA8):
            m.quant_act_int8 = qfn
    return int(qmax)


@torch.inference_mode()
def measure_abits_flips(model: ScaledTernary1SlotHashFormer, sample_blocks: np.ndarray, bits: int) -> dict:
    """Measure exact `bits`-bit Two's-Complement Hamming flips & delta==0 skip % on FFN wires."""
    model.eval()
    qmax = (1 << (bits - 1)) - 1
    mask = (1 << bits) - 1
    pop_lut = np.array([bin(i).count("1") for i in range(1 << bits)], dtype=np.float32)

    tc_list, eq0_list = [], []
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        x_in = np.empty((len(sample_blocks), 4096), dtype=np.int64)
        x_in[:, 0] = 256
        x_in[:, 1:] = sample_blocks[:, :-1]
        h = model.emb(torch.from_numpy(x_in).cuda())
        for blk in model.blocks:
            hf = blk.n_ff(h)
            u, g = blk.w12(hf).chunk(2, dim=-1)
            act = F.silu(u) * g
            for wt, ten in ((0.67, hf), (0.33, act)):
                sc = ten.float().abs().amax(dim=-1, keepdim=True).clamp_min(1e-5) / float(qmax)
                q = torch.clamp(torch.round(ten.float() / sc), -qmax, qmax).to(torch.int16).cpu().numpy()
                u_b = (q & mask).astype(np.int32)
                tc = float(pop_lut[u_b[:, 1:] ^ u_b[:, :-1]].mean())
                eq0 = float((q[:, 1:] == q[:, :-1]).mean() * 100.0)
                tc_list.append((wt, tc))
                eq0_list.append((wt, eq0))
            h = torch.cat([blk(h[i : i + 1], exact_sram=True)[0] for i in range(len(sample_blocks))], dim=0)

    n_layers = len(model.blocks)
    tc_m = sum(w * v for w, v in tc_list) / n_layers
    eq0_m = sum(w * v for w, v in eq0_list) / n_layers
    return {"abits_tc_flips": round(tc_m, 3), "abits_eq0_pct": round(eq0_m, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(RESULTS_DIR / "Ternary_W158_8L_d512_12H9b_1Slot_DenseVerify_2GB.pt"))
    ap.add_argument("--corpus", default=str(DATA_DIR / "_corpus_2gb_standard.bin"))
    ap.add_argument("--bits", default="8,6,5,4,3")
    ap.add_argument("--qat_steps", type=int, default=400)
    ap.add_argument("--out", default="act_precision_ablation_23M_results.json")
    args = ap.parse_args()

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

    bit_list = [int(b) for b in args.bits.split(",")]
    results = []
    out_path = RESULTS_DIR / args.out

    for bits in bit_list:
        t0 = time.perf_counter()
        torch.manual_seed(42)
        model = ScaledTernary1SlotHashFormer(
            d_model=512, n_layers=8, n_heads=12, d_ff=1152, key_bits=9, val_bits=16, sparse_gates=False
        ).cuda()
        model.load_state_dict(torch.load(args.ckpt, map_location="cuda", weights_only=True))
        qmax = patch_activation_bits(model, bits)

        # 1. Zero-shot eval (4 blocks/ds for speed, then full 16 blocks after QAT!)
        ev_zs = eval_scaled_10ds(model, test_data, n_blocks=8)
        print(f"\n=== [A{bits} ([-{qmax},+{qmax}])] Zero-Shot all10={ev_zs['mean_all10']:.4f} "
              f"(text5={ev_zs['mean_text5']:.4f}, bin5={ev_zs['mean_bin5']:.4f}) ===", flush=True)

        # 2. Short QAT fine-tune (skip for A8 baseline or run same steps so apples-to-apples!)
        if args.qat_steps > 0:
            opt = torch.optim.AdamW(model.parameters(), lr=6.0e-4, weight_decay=0.01)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.qat_steps, eta_min=1.0e-4)
            rng = np.random.default_rng(777)
            model.train()
            ema = None
            for step in range(1, args.qat_steps + 1):
                frac = (step - 1) / max(1, args.qat_steps - 1)
                tau = 0.25 * ((0.10 / 0.25) ** frac)
                bs, L, grad_accum = (2, 1024, 4) if step <= int(args.qat_steps * 0.90) else (1, 4096, 2)
                opt.zero_grad(set_to_none=True)
                ce_v = 0.0
                for _ in range(grad_accum):
                    blks = rng.integers(0, n_blocks, size=bs)
                    if L < 4096:
                        offs = rng.integers(0, 4096 - L + 1, size=bs)
                        raw_b = np.stack([raw_mm[b * 4096 + o : b * 4096 + o + L] for b, o in zip(blks, offs)])
                    else:
                        raw_b = np.stack([raw_mm[b * 4096 : (b + 1) * 4096] for b in blks])
                    x_in = np.empty((bs, L), dtype=np.int64); x_in[:, 0] = 256; x_in[:, 1:] = raw_b[:, :-1]
                    xt = torch.from_numpy(x_in).cuda()
                    yt = torch.from_numpy(raw_b.astype(np.int64)).cuda()
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        logits, _, _, bal, _, _ = model(xt, tau=tau, null_thresh=8.6, hard_keys=True, hard_select=True)
                        ce_bpb = F.cross_entropy(logits.reshape(-1, 256), yt.reshape(-1)) / math.log(2.0)
                        loss = (ce_bpb + 0.02 * bal) / grad_accum
                    loss.backward()
                    ce_v += ce_bpb.item() / grad_accum
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sched.step()
                ema = ce_v if ema is None else 0.95 * ema + 0.05 * ce_v
                if step % 200 == 0 or step == args.qat_steps:
                    print(f"  [A{bits} QAT] step {step:4d}/{args.qat_steps} | L={L:4d} | ema={ema:.4f} | {time.perf_counter()-t0:.0f}s", flush=True)

        ev_qat = eval_scaled_10ds(model, test_data, n_blocks=16)
        fl = measure_abits_flips(model, sample_blocks, bits)
        row = {
            "act_bits": bits,
            "qmax": qmax,
            "zeroshot_all10_8blk": ev_zs["mean_all10"],
            "qat_all10_16blk": ev_qat["mean_all10"],
            "qat_text5": ev_qat["mean_text5"],
            "qat_bin5": ev_qat["mean_bin5"],
            **fl,
            "datasets": ev_qat["datasets"],
            "elapsed_sec": round(time.perf_counter() - t0, 1),
        }
        results.append(row)
        print(f"==> [A{bits}] ZeroShot={ev_zs['mean_all10']:.4f} -> QAT({args.qat_steps}st) all10={ev_qat['mean_all10']:.4f} "
              f"(text5={ev_qat['mean_text5']:.4f}, bin5={ev_qat['mean_bin5']:.4f}) | "
              f"TC-flips={fl['abits_tc_flips']:.2f}/{bits} | eq0={fl['abits_eq0_pct']:.1f}%", flush=True)
        out_path.write_text(json.dumps({"results": results}, indent=2))
        del model
        torch.cuda.empty_cache()

    print(f"\nSaved Activation Precision Ablation -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
