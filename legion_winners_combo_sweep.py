#!/usr/bin/env python3
"""Winning-Combo Stacking Sweep on legion-wsl RTX 3080 (L=512 vs Multi-L, 1L vs 2L, Zybo, vb=32, ReLU2).

Stacks ONLY our verified hardware-native winners from legion_arch_upgrades_sweep.py:
  - 100% Tied Keys (k == q, deletes k_untied_proj -> LESS hardware, 410/512 buks, -0.023..-0.031 bpb!)
  - DirectByteCopy_4H (2/3/4/6B tagged byte-copy SRAM, +4.25 KB SRAM, 0 extra hops, -0.028 bpb!)
  - 2L_RecThenPar_4Stage (-0.045 bpb at 4KB, -0.083 bpb at 256B, 6% smaller ROM!)

Tests 9 clean arms (1,500 steps/arm, exact 1-Slot across 4KB / 2KB / 1KB / 512B / 256B):
  W1_1L_Tied_Copy4H_L512       : 1L_RecPar (2 stages) + 100% Tied + Copy4H (2/3/4/6B), 36.25 KB SRAM
  W2_1L_Tied_Copy6H_L512       : 1L_RecPar (2 stages) + 100% Tied + Copy6H (1/2/3/4/6/8B), 38.4 KB SRAM
  W3_1L_Tied_Copy4H_MultiL     : W1 with clean Multi-L {256, 512, 1024} (apples-to-apples vs W1!)
  W4_1L_Tied_Copy4H_vb32       : W1 with val_bits=32 (68.25 KB SRAM)
  W5_2L_Tied_Copy4H_4Stage     : 2L_RecPar (4 stages, d=528, 6.7M) + 100% Tied + Copy4H, 36.25 KB SRAM
  W6_2L_Tied_Copy4H_MultiL     : W5 with clean Multi-L {256, 512, 1024}
  W7_2L_Tied_Copy4H_ReLU2      : W5 with ReLU^2 FFN (96% A5==0 sparsity, 0 SiLU LUTs!)
  W8_Zybo_1L_Tied_Copy4H       : 2.1M_Zybo 1L_RecPar (2 stages) + 100% Tied + Copy4H (20.25 KB SRAM)
  W9_Zybo_2L_Tied_Copy4H       : 2.1M_Zybo 2L_RecPar (4 stages) + 100% Tied + Copy4H (20.25 KB SRAM)
"""
import gc
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from legion_arch_upgrades_sweep import (
    AMP_DTYPE,
    USE_COMPILE,
    HashFormerUpgraded,
    compute_exact_byte_copy,
    eval_multi_blocksize,
    load_corpus_and_eval,
)

RESULTS_PATH = Path("/home/matt/compression/results/legion_winners_combo_sweep_results.json")


def run_arm(name: str, cfg: dict, corp: np.ndarray, eval_files: dict, steps: int = 1500):
    torch.manual_seed(42)
    np.random.seed(42)
    m_cfg = {k: v for k, v in cfg.items() if k not in ("L_list", "lr")}
    model = HashFormerUpgraded(**m_cfg).cuda()
    hw = model.hw_stats()
    L_list = cfg.get("L_list", [512])
    lr_max = cfg.get("lr", 2.5e-3)
    print(f"\n=== [{name}] HW={hw} | L={L_list} | steps={steps} ===", flush=True)

    # Compile once per distinct L so Multi-L runs at full compiled speed (zero recompile thrash!)
    if USE_COMPILE:
        if len(L_list) == 1:
            train_fns = {int(L_list[0]): torch.compile(model)}
        else:
            train_fns = {int(L): torch.compile(model) for L in set(L_list)}
    else:
        train_fns = {int(L): model for L in set(L_list)}

    opt = torch.optim.AdamW(model.parameters(), lr=lr_max, betas=(0.9, 0.95), weight_decay=0.01, fused=True)
    n_corp = len(corp)
    t0 = time.time()
    ema = None
    model.train()
    tau_t = torch.tensor(0.80, device="cuda", dtype=torch.float32)
    nl_t = torch.tensor(8.6, device="cuda", dtype=torch.float32)
    rng = np.random.default_rng(1337)

    for step in range(1, steps + 1):
        if step <= 100:
            lr = lr_max * step / 100.0
        else:
            prog = (step - 100) / max(1, steps - 100)
            lr = lr_max * (0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = lr
        tau_t.fill_(0.80 - 0.55 * (step / steps))

        L = int(L_list[(step - 1) % len(L_list)])
        bs = max(1, 4096 // L)
        ga = 8
        fn = train_fns[L]

        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        step_bal = 0.0
        for _ in range(ga):
            starts = rng.integers(0, (n_corp - L) // 256, size=bs) * 256
            raw = np.stack([corp[s : s + L] for s in starts], axis=0)
            x_in_np = np.empty((bs, L), dtype=np.int64)
            x_in_np[:, 0] = 256
            x_in_np[:, 1:] = raw[:, :-1]
            xt = torch.from_numpy(x_in_np).cuda(non_blocking=True)
            yt = torch.from_numpy(raw.astype(np.int64)).cuda(non_blocking=True)

            c_pre = compute_exact_byte_copy(xt, model.direct_copy_ngrams, model.key_bits) if model.direct_copy_ngrams else None
            with torch.amp.autocast("cuda", dtype=AMP_DTYPE):
                logits, bal, _ = fn(xt, tau=tau_t, null_thresh=nl_t, exact_sram=False, copy_precomp=c_pre)
                ce = F.cross_entropy(logits.float().reshape(-1, 256), yt.reshape(-1))
                loss = (ce + 0.10 * bal) / ga
            loss.backward()
            step_loss += ce.item() / ga
            step_bal += bal.item() / ga

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        bpb_s = step_loss / math.log(2.0)
        ema = bpb_s if ema is None else 0.96 * ema + 0.04 * bpb_s
        if step % 300 == 0 or step == steps:
            el = time.time() - t0
            print(f"  [{name:26s}] {step:4d}/{steps} | ema={ema:.4f} bal={step_bal:.3f} | {step/el:.2f} step/s | {el:.0f}s", flush=True)

    el_train = time.time() - t0
    ev = eval_multi_blocksize(model, eval_files)
    el_tot = time.time() - t0
    e4 = ev["4096"]
    print(
        f"==> [{name:26s}] 4KB={e4['avg_bpb']:.4f} | 2KB={ev['2048']['avg_bpb']:.4f} | "
        f"1KB={ev['1024']['avg_bpb']:.4f} | 512B={ev['512']['avg_bpb']:.4f} | 256B={ev['256']['avg_bpb']:.4f} "
        f"(buks={e4['buks']:.1f}, ffn0={e4['ffn_zero_pct']:.1f}%, cpHit={e4['copy_hit_pct']:.1f}%) | {el_tot:.1f}s",
        flush=True,
    )
    res = {
        "name": name,
        "config": cfg,
        "hw": hw,
        "train_sec": round(el_train, 1),
        "elapsed_sec": round(el_tot, 1),
        "steps_per_sec": round(steps / el_train, 2),
        "eval_by_size": ev,
    }
    del train_fns, model, opt
    gc.collect()
    torch.cuda.empty_cache()
    return res


def main():
    print(f"GPU: {torch.cuda.get_device_name(0)} ({torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB) | AMP={AMP_DTYPE} | compile={USE_COMPILE}", flush=True)
    corp, eval_files = load_corpus_and_eval()

    arms = [
        ("W1_1L_Tied_Copy4H_L512", dict(
            d_model=744, n_layers=1, n_heads=32, d_ff=1680, key_bits=9, val_bits=16,
            tied_all=True, direct_copy_ngrams=(2, 3, 4, 6), L_list=[512],
        )),
        ("W2_1L_Tied_Copy6H_L512", dict(
            d_model=744, n_layers=1, n_heads=32, d_ff=1680, key_bits=9, val_bits=16,
            tied_all=True, direct_copy_ngrams=(1, 2, 3, 4, 6, 8), L_list=[512],
        )),
        ("W3_1L_Tied_Copy4H_MultiL", dict(
            d_model=744, n_layers=1, n_heads=32, d_ff=1680, key_bits=9, val_bits=16,
            tied_all=True, direct_copy_ngrams=(2, 3, 4, 6), L_list=[256, 512, 1024],
        )),
        ("W4_1L_Tied_Copy4H_vb32", dict(
            d_model=744, n_layers=1, n_heads=32, d_ff=1680, key_bits=9, val_bits=32,
            tied_all=True, direct_copy_ngrams=(2, 3, 4, 6), L_list=[512],
        )),
        ("W5_2L_Tied_Copy4H_4Stage", dict(
            d_model=528, n_layers=2, n_heads=16, d_ff=1280, key_bits=9, val_bits=16,
            tied_all=True, direct_copy_ngrams=(2, 3, 4, 6), L_list=[512],
        )),
        ("W6_2L_Tied_Copy4H_MultiL", dict(
            d_model=528, n_layers=2, n_heads=16, d_ff=1280, key_bits=9, val_bits=16,
            tied_all=True, direct_copy_ngrams=(2, 3, 4, 6), L_list=[256, 512, 1024],
        )),
        ("W7_2L_Tied_Copy4H_ReLU2", dict(
            d_model=528, n_layers=2, n_heads=16, d_ff=1920, key_bits=9, val_bits=16,
            tied_all=True, direct_copy_ngrams=(2, 3, 4, 6), ffn_type="relu2", L_list=[512],
        )),
        ("W8_Zybo_1L_Tied_Copy4H", dict(
            d_model=408, n_layers=1, n_heads=16, d_ff=936, key_bits=9, val_bits=16,
            tied_all=True, direct_copy_ngrams=(2, 3, 4, 6), L_list=[512],
        )),
        ("W9_Zybo_2L_Tied_Copy4H", dict(
            d_model=288, n_layers=2, n_heads=8, d_ff=744, key_bits=9, val_bits=16,
            tied_all=True, direct_copy_ngrams=(2, 3, 4, 6), L_list=[512],
        )),
    ]

    results = []
    for name, cfg in arms:
        r = run_arm(name, cfg, corp, eval_files, steps=1500)
        results.append(r)
        RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(RESULTS_PATH, "w") as f:
            json.dump({"gpu": torch.cuda.get_device_name(0), "steps": 1500, "results": results}, f, indent=2)

    print("\n=== ALL 9 WINNING-COMBO ARMS COMPLETE! ===", flush=True)
    for r in results:
        e = r["eval_by_size"]
        print(f"  {r['name']:26s} | 4KB={e['4096']['avg_bpb']:.4f} | 2KB={e['2048']['avg_bpb']:.4f} | 1KB={e['1024']['avg_bpb']:.4f} | 512B={e['512']['avg_bpb']:.4f} | 256B={e['256']['avg_bpb']:.4f} | ROM={r['hw']['packed_mb']:.2f}MB | SRAM={r['hw']['sram_kb']:5.1f}KB", flush=True)


if __name__ == "__main__":
    main()
