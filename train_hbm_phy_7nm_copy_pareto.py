#!/usr/bin/env python3
"""Real-7nm <=10 mm^2/TB Strict-Lean (<=5 KB ROM) HBM3E PHY + Copy Pareto 8-Arm Shootout!

Directive from `%408` (using `%8`'s hardened LAT2P silicon: 1.07 um^2/wt, 1.77 fJ/wt; 16-stream real 7nm):
Exact same Strict-Lean front-end (`nb_emb` + factored 256x16 `hi_to_lo_lut` + 16 zero-SRAM local wire-gather
predictors, ZERO wide bi/tri/wd ROMs, `E=1` Pure-Dense, `sp65`, `ShiftOnly`, `c32_lambda=0.0`, `lr=1.5e-3`,
`1000 MB` real corpus, 29-file 4KB AC + 512B/256B/128B + Modern-7):
  (1) `U0_K1_Copy256B_1way`:      48x96->50,    K=1, ngrams=(2,4)     key_bits=6 (64 slots)  ways=1 [~7.5mm2/TB, ~1.72pJ/b]
  (2) `U0_K1_Copy1KB_1way`:       48x96->51,    K=1, ngrams=(2,3,4)   key_bits=8 (256 slots) ways=1 [~8.7mm2/TB, ~2.05pJ/b]
  (3) `U0_K2_Copy1p5KB_2way`:     48x96->2x52,  K=2, ngrams=(2,4)     key_bits=7 (128 slots) ways=2 [7.1-7.6mm2/TB, 1.79pJ/b]
  (4) `U0_K2_Copy1p5KB_1way3ng`:  48x96->2x51,  K=2, ngrams=(2,3,4)   key_bits=8 (256 slots) ways=1 [~7.0-7.5mm2/TB, ~1.58pJ/b]
  (5) `U0_K2_Copy3KB_1way4ng`:    48x96->2x52,  K=2, ngrams=(2,3,4,6) key_bits=8 (256 slots) ways=1 [~8.2mm2/TB, ~1.90pJ/b]
  (6) `U1_K2_Copy384B_1way`:      64x128->2x50, K=2, ngrams=(2,4)     key_bits=6 (64 slots)  ways=1 [~7.7mm2/TB, ~1.82pJ/b]
  (7) `U1_K2_Copy1p5KB_1way3ng`:  64x128->2x51, K=2, ngrams=(2,3,4)   key_bits=8 (256 slots) ways=1 [~9.1mm2/TB, ~2.05pJ/b]
  (8) `U1_K2_Copy1p5KB_2way`:     64x128->2x52, K=2, ngrams=(2,4)     key_bits=7 (128 slots) ways=2 [9.28mm2/TB, 2.29pJ/b]

Saves merged JSON to `results/hbm_phy_7nm_copy_pareto_results.json` and real `sp65` `.npz` packs to
`results/hbm_phy_7nm_copy_pareto_npz/`.
"""
import argparse
import gc
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from delta_ternary_bench import DATA_DIR, RESULTS_DIR
from hbm_moe_models import collect_29_files, set_weight_sparsity
from train_hbm_phy_7nm_lean_dense import LeanWireGatherDense, eval_lean_29_suites
from train_hbm_phy_7nm_u0_vs_u1k2 import compute_copy_lru_k2
from train_v3_canonical import compute_copy_lru


COPY_PARETO_ARMS = [
    {
        "tag": "U0_K1_Copy256B_1way",
        "cfg": dict(n_taps=8, d_nb=6, hidden_dims=(96,), k_bytes=1, use_tiny_copy=True, copy_ngrams=(2, 4), copy_key_bits=6, copy_ways=1, shift_only=True),
        "est_7nm_mm2_tb": "~7.5", "est_7nm_pj_bit": "~1.72",
        "target_sp": 0.65, "train_mb": 1000.0, "lr": 1.5e-3, "bs": 64, "ga": 1,
    },
    {
        "tag": "U0_K1_Copy1KB_1way",
        "cfg": dict(n_taps=8, d_nb=6, hidden_dims=(96,), k_bytes=1, use_tiny_copy=True, copy_ngrams=(2, 3, 4), copy_key_bits=8, copy_ways=1, shift_only=True),
        "est_7nm_mm2_tb": "~8.7", "est_7nm_pj_bit": "~2.05",
        "target_sp": 0.65, "train_mb": 1000.0, "lr": 1.5e-3, "bs": 64, "ga": 1,
    },
    {
        "tag": "U0_K2_Copy1p5KB_2way",
        "cfg": dict(n_taps=8, d_nb=6, hidden_dims=(96,), k_bytes=2, use_tiny_copy=True, copy_ngrams=(2, 4), copy_key_bits=7, copy_ways=2, shift_only=True),
        "est_7nm_mm2_tb": "7.1-7.6", "est_7nm_pj_bit": "1.79",
        "target_sp": 0.65, "train_mb": 1000.0, "lr": 1.5e-3, "bs": 64, "ga": 1,
    },
    {
        "tag": "U0_K2_Copy1p5KB_1way3ng",
        "cfg": dict(n_taps=8, d_nb=6, hidden_dims=(96,), k_bytes=2, use_tiny_copy=True, copy_ngrams=(2, 3, 4), copy_key_bits=8, copy_ways=1, shift_only=True),
        "est_7nm_mm2_tb": "~7.0-7.5", "est_7nm_pj_bit": "~1.58",
        "target_sp": 0.65, "train_mb": 1000.0, "lr": 1.5e-3, "bs": 64, "ga": 1,
    },
    {
        "tag": "U0_K2_Copy3KB_1way4ng",
        "cfg": dict(n_taps=8, d_nb=6, hidden_dims=(96,), k_bytes=2, use_tiny_copy=True, copy_ngrams=(2, 3, 4, 6), copy_key_bits=8, copy_ways=1, shift_only=True),
        "est_7nm_mm2_tb": "~8.2", "est_7nm_pj_bit": "~1.90",
        "target_sp": 0.65, "train_mb": 1000.0, "lr": 1.5e-3, "bs": 64, "ga": 1,
    },
    {
        "tag": "U1_K2_Copy384B_1way",
        "cfg": dict(n_taps=8, d_nb=8, hidden_dims=(128,), k_bytes=2, use_tiny_copy=True, copy_ngrams=(2, 4), copy_key_bits=6, copy_ways=1, shift_only=True),
        "est_7nm_mm2_tb": "~7.7", "est_7nm_pj_bit": "~1.82",
        "target_sp": 0.65, "train_mb": 1000.0, "lr": 1.5e-3, "bs": 64, "ga": 1,
    },
    {
        "tag": "U1_K2_Copy1p5KB_1way3ng",
        "cfg": dict(n_taps=8, d_nb=8, hidden_dims=(128,), k_bytes=2, use_tiny_copy=True, copy_ngrams=(2, 3, 4), copy_key_bits=8, copy_ways=1, shift_only=True),
        "est_7nm_mm2_tb": "~9.1", "est_7nm_pj_bit": "~2.05",
        "target_sp": 0.65, "train_mb": 1000.0, "lr": 1.5e-3, "bs": 64, "ga": 1,
    },
    {
        "tag": "U1_K2_Copy1p5KB_2way",
        "cfg": dict(n_taps=8, d_nb=8, hidden_dims=(128,), k_bytes=2, use_tiny_copy=True, copy_ngrams=(2, 4), copy_key_bits=7, copy_ways=2, shift_only=True),
        "est_7nm_mm2_tb": "9.28", "est_7nm_pj_bit": "2.29",
        "target_sp": 0.65, "train_mb": 1000.0, "lr": 1.5e-3, "bs": 64, "ga": 1,
    },
]


def train_copy_arm(arm: dict, corp_mm: np.memmap, suites: dict, use_compile: bool, ckpt_dir: Path, npz_dir: Path, steps_override: int | None = None) -> dict:
    t0 = time.perf_counter()
    tag = arm["tag"]
    cfg = arm["cfg"]
    S = cfg["k_bytes"]
    bs, ga = arm["bs"], arm["ga"]
    L = 512
    bytes_per_step = bs * ga * L
    steps = steps_override if steps_override else int(round(arm["train_mb"] * 1e6 / bytes_per_step))
    lr_max = arm["lr"]
    target_sp = arm["target_sp"]

    torch.manual_seed(42)
    np.random.seed(42)
    model = LeanWireGatherDense(**cfg).cuda()
    set_weight_sparsity(model, target_sp)

    fn = None
    if use_compile:
        if S == 1:
            class _W1C(torch.nn.Module):
                def __init__(self, m): super().__init__(); self.m = m
                def forward(self, y, cp):
                    preds, _ = self.m(y, copy_precomp=cp, collect_stats=False)
                    return preds[0], preds[1]
            fn = torch.compile(_W1C(model))
        else:
            class _W2C(torch.nn.Module):
                def __init__(self, m): super().__init__(); self.m = m
                def forward(self, y, cp):
                    preds, _ = self.m(y, copy_precomp=cp, collect_stats=False)
                    return preds[0], preds[1], preds[2], preds[3]
            fn = torch.compile(_W2C(model))

    opt = torch.optim.AdamW(model.parameters(), lr=lr_max, betas=(0.9, 0.95), weight_decay=0.01, fused=True)
    n_blks = len(corp_mm) // 4096
    rng = np.random.default_rng(20261229 + abs(hash(tag)) % 10000)
    warmup = min(500, max(50, steps // 15))
    log_every = max(1, steps // 10)

    print(
        f"\n=== [COPY-PARETO-7nm:{tag}] K={S} ng={cfg['copy_ngrams']} slots={1<<cfg['copy_key_bits']} w={cfg['copy_ways']} "
        f"| est={arm['est_7nm_mm2_tb']}mm2/TB {arm['est_7nm_pj_bit']}pJ/b | {steps} steps ({steps*bytes_per_step/1e6:.0f} MB) ===",
        flush=True,
    )

    model.train()
    ema = None
    t_tr = time.perf_counter()

    for step in range(1, steps + 1):
        cur_lr = (
            lr_max * step / warmup
            if step <= warmup
            else lr_max * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / max(1, steps - warmup))))
        )
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        opt.zero_grad(set_to_none=True)
        step_ce = 0.0
        for _ in range(ga):
            b_sel = rng.integers(0, n_blks, size=bs)
            offs = rng.integers(0, (4096 - L) // 2 + 1, size=bs) * 2
            offs[: bs // 2] = 0
            raw = np.stack([corp_mm[b * 4096 + o : b * 4096 + o + L] for b, o in zip(b_sel, offs)], axis=0)
            yt = torch.from_numpy(raw.astype(np.int64)).cuda(non_blocking=True)

            if S == 1:
                xin = np.empty((bs, L), dtype=np.int64)
                xin[:, 0] = 256
                xin[:, 1:] = raw[:, :-1]
                xt = torch.from_numpy(xin).cuda(non_blocking=True)
                cp = compute_copy_lru(
                    xt, ngrams=cfg["copy_ngrams"], copy_key_bits=cfg["copy_key_bits"], copy_ways=cfg["copy_ways"],
                )
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    lhi, llo = fn(yt, cp) if use_compile else model(yt, copy_precomp=cp, collect_stats=False)[0]
                    ce = (
                        F.cross_entropy(lhi.float().reshape(-1, 16), (yt >> 4).reshape(-1))
                        + F.cross_entropy(llo.float().reshape(-1, 16), (yt & 0xF).reshape(-1))
                    )
            else:
                cp = compute_copy_lru_k2(
                    yt, ngrams=cfg["copy_ngrams"], copy_key_bits=cfg["copy_key_bits"], copy_ways=cfg["copy_ways"],
                )
                y0, y1 = yt[:, 0::2], yt[:, 1::2]
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    l0_hi, l0_lo, l1_hi, l1_lo = fn(yt, cp) if use_compile else model(yt, copy_precomp=cp, collect_stats=False)[0]
                    ce0 = (
                        F.cross_entropy(l0_hi.float().reshape(-1, 16), (y0 >> 4).reshape(-1))
                        + F.cross_entropy(l0_lo.float().reshape(-1, 16), (y0 & 0xF).reshape(-1))
                    )
                    ce1 = (
                        F.cross_entropy(l1_hi.float().reshape(-1, 16), (y1 >> 4).reshape(-1))
                        + F.cross_entropy(l1_lo.float().reshape(-1, 16), (y1 & 0xF).reshape(-1))
                    )
                    ce = 0.5 * (ce0 + ce1)

            (ce / ga).backward()
            step_ce += ce.item() / ga

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        bpb = step_ce / math.log(2.0)
        ema = bpb if ema is None else (0.98 * ema + 0.02 * bpb)
        if step % log_every == 0 or step == steps:
            dt = time.perf_counter() - t_tr
            sps = step / max(dt, 1e-6)
            eta = (steps - step) / max(sps, 1e-6) / 60.0
            print(f"  [{tag:24s}] {step:6d}/{steps} | ema={ema:.4f} | {sps:.1f} step/s | ETA {eta:.1f}m", flush=True)

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    npz_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"tag": tag, "cfg": cfg, "target_sp": target_sp, "state_dict": model.state_dict()}, ckpt_dir / f"{tag}.pt")
    model.export_w158_npz(npz_dir / f"{tag}_sp65.npz")

    ev = eval_lean_29_suites(model, suites, n_blocks_4k=16)
    hw = model.hw_report(ev["act_zeros_pct"])

    el = round(time.perf_counter() - t0, 1)
    a4 = ev["ac_4kb_16blk"]
    a4b = ev["ac_4kb_16blk_bypass"]
    s256 = ev["sub_256b"]
    print(
        f"==> [{tag}] params={hw['active_params_per_step']} ({hw['active_params_per_byte']}/B) ROM={hw['lean_rom_kb_4bit']}KB Copy={hw['copy_sram_bytes_per_stream']}B | "
        f"4KB AC={a4['avg3']:.4f} (byp={a4b['avg3']:.4f}, {8.0/a4b['avg3']:.2f}x | "
        f"Sil={a4['Silesia-12']['mean_bpb']:.3f} Mod={a4['Modern-7']['mean_bpb']:.3f} Orig={a4['Orig-10']['mean_bpb']:.3f}) | "
        f"512B={ev['sub_512b']['avg3']:.3f} 256B={s256['avg3']:.3f} ({8.0/s256['avg3']:.2f}x) 128B={ev['sub_128b']['avg3']:.3f} | "
        f"hit={ev['copy_hit_pct']}% | {el}s",
        flush=True,
    )

    del model, fn, opt
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "tag": tag,
        "cfg": cfg,
        "est_7nm_mm2_tb": arm["est_7nm_mm2_tb"],
        "est_7nm_pj_bit": arm["est_7nm_pj_bit"],
        "target_sp": target_sp,
        "lr": lr_max,
        "steps": steps,
        "train_mb": round(steps * bytes_per_step / 1e6, 1),
        "hw_lean": hw,
        "eval": ev,
        "elapsed_s": el,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", type=str, default="")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--out", type=str, default="")
    ap.add_argument("--merge", type=str, default="")
    args = ap.parse_args()

    final_out = RESULTS_DIR / "hbm_phy_7nm_copy_pareto_results.json"
    if args.merge:
        merged = {}
        gpus = []
        for p_str in [s.strip() for s in args.merge.split(",") if s.strip()]:
            d = json.loads(Path(p_str).read_text())
            if d.get("gpu") and d["gpu"] not in gpus:
                gpus.append(d["gpu"])
            for r in d.get("results", []):
                merged[r["tag"]] = r
        final_out.write_text(json.dumps({
            "schema_version": "hbm_phy_7nm_copy_pareto_1.0",
            "gpus": gpus,
            "results": [merged[a["tag"]] for a in COPY_PARETO_ARMS if a["tag"] in merged],
        }, indent=2))
        print(f"MERGED {len(merged)}/8 Copy-Pareto PHY arms -> {final_out}", flush=True)
        return

    out_path = Path(args.out) if args.out else final_out
    ckpt_dir = RESULTS_DIR / "hbm_phy_7nm_copy_pareto_ckpts"
    npz_dir = RESULTS_DIR / "hbm_phy_7nm_copy_pareto_npz"
    corp_path = DATA_DIR / "_corpus_v2_real_2.5gb.bin"
    if not corp_path.exists():
        corp_path = DATA_DIR / "_corpus_v2_real_22gb.bin"
    corp_mm = np.memmap(corp_path, dtype=np.uint8, mode="r")
    suites = collect_29_files()

    print(f"GPU: {torch.cuda.get_device_name(0)} | corpus={corp_path.name} | compile={args.compile} | out={out_path.name}", flush=True)
    existing = {}
    if out_path.exists() and not args.steps:
        try:
            for r in json.loads(out_path.read_text()).get("results", []):
                existing[r["tag"]] = r
        except Exception:
            pass

    sel = [s.strip() for s in args.only.split(",") if s.strip()]
    for arm in COPY_PARETO_ARMS:
        if sel and not any(f == arm["tag"] for f in sel):
            continue
        if arm["tag"] in existing and not args.steps:
            print(f"[SKIP] {arm['tag']} already done", flush=True)
            continue
        res = train_copy_arm(arm, corp_mm, suites, args.compile, ckpt_dir, npz_dir, args.steps)
        existing[arm["tag"]] = res
        out_path.write_text(json.dumps({
            "schema_version": "hbm_phy_7nm_copy_pareto_1.0",
            "gpu": torch.cuda.get_device_name(0),
            "results": [existing[a["tag"]] for a in COPY_PARETO_ARMS if a["tag"] in existing],
        }, indent=2))
        print(f"Saved incremental ({len(existing)} arms) -> {out_path}", flush=True)

    print("\n=== COPY-PARETO HBM3E PHY SHARD COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
