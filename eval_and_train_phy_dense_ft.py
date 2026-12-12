#!/usr/bin/env python3
"""Static Failure-Tolerant (`FT_BootClamp`) Evaluation & Training for Pure In-Order Dense (`E=1`) 7nm HBM3E PHY!

1. Zero-shot permanent per-chip static fault evaluation on our saved clean Pure-Dense PHY checkpoints:
     - `U0_Dense_K1_ShiftOnly` (`48x96 -> 96x64`, 10.8K params, 1B/pass)
     - `U1_Dense_K2_Indep_ShiftOnly` (`64x128 + 2x64`, 24.6K/2B = 12.3K/B, 2B/pass)
2. Trains 3 static-fault-tolerant (`FT_BootClamp`) Pure-Dense (`E=1`, `sp65`, `ShiftOnly`, `c32_lambda=0.0`, `lr=2.0e-3`)
   models on the exact same 1000 MB corpus (`_corpus_v2_real_2.5gb.bin`):
     - `U0_Dense_K1_ShiftOnly_FT` (`48x96 -> 96x64`, 1B/pass)
     - `U0_Dense_K2_Indep_ShiftOnly_FT` (`48x96 + 2x64`, 16.9K/2B = 8.45K/B, 2B/pass — #1 real-7nm PHY area/energy winner!)
     - `U1_Dense_K2_Indep_ShiftOnly_FT` (`64x128 + 2x64`, 24.6K/2B = 12.3K/B, 2B/pass)
3. Evaluates every model across 5 independent permanent chip defect maps per fault level on all 29 real files:
     - `clean_0pct` (plus full 16-blk bit-exact 4KB AC & 512B/256B/128B sub-blocks)
     - `sigma2p5_0p62pct_rows`, `sigma2p0_2p27pct_rows`, `rows_5p0pct`, `rows_10p0pct`, `tile32_1`

Saves to `/home/matt/compression/results/hbm_phy_7nm_dense_ft_results.json`.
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
from hbm_moe_models import (
    WireGatherMoE,
    collect_29_files,
    set_ft_bootclamp_eval,
    set_ft_bootclamp_train,
    set_weight_sparsity,
)
from train_hbm_phy_7nm_u0_vs_u1k2 import (
    WireGatherK2Dense,
    compute_copy_lru_k2,
    eval_dense_29_suites,
)
from train_v3_canonical import compute_copy_lru


FAULT_POINTS = [
    ("clean_0pct", "clean", 0.0, 1),
    ("sigma2p5_0p62pct_rows", "row_clamp", 0.0062, 5),
    ("sigma2p0_2p27pct_rows", "row_clamp", 0.0227, 5),
    ("rows_5p0pct", "row_clamp", 0.0500, 5),
    ("rows_10p0pct", "row_clamp", 0.1000, 5),
    ("tile32_1", "tile32_clamp", 1.0, 5),
]

FT_PHY_ARMS = [
    {
        "tag": "U0_Dense_K1_ShiftOnly_FT",
        "kind": "k1",
        "cfg": dict(
            n_taps=8, d_nb=6, hidden_dims=(96,), n_experts=1,
            head_type="nibble", shift_only=True,
        ),
        "target_sp": 0.65,
        "ft_row_p_max": 0.08,
        "ft_tile32_prob": 0.12,
        "train_mb": 1000.0,
        "lr": 2.0e-3,
        "bs": 64,
        "ga": 1,
        "clean_ckpt": "U0_Dense_K1_ShiftOnly.pt",
    },
    {
        "tag": "U0_Dense_K2_Indep_ShiftOnly_FT",
        "kind": "k2",
        "cfg": dict(
            n_taps=8, d_nb=6, hidden_dims=(96,), n_experts=1,
            shift_only=True, cond_bias=False,
        ),
        "target_sp": 0.65,
        "ft_row_p_max": 0.08,
        "ft_tile32_prob": 0.12,
        "train_mb": 1000.0,
        "lr": 2.0e-3,
        "bs": 64,
        "ga": 1,
        "clean_ckpt": None,
    },
    {
        "tag": "U1_Dense_K2_Indep_ShiftOnly_FT",
        "kind": "k2",
        "cfg": dict(
            n_taps=8, d_nb=8, hidden_dims=(128,), n_experts=1,
            shift_only=True, cond_bias=False,
        ),
        "target_sp": 0.65,
        "ft_row_p_max": 0.08,
        "ft_tile32_prob": 0.12,
        "train_mb": 1000.0,
        "lr": 2.0e-3,
        "bs": 64,
        "ga": 1,
        "clean_ckpt": "U1_Dense_K2_Indep_ShiftOnly.pt",
    },
]


@torch.inference_mode()
def precompute_phy_eval_cache(suites: dict, n_blocks: int = 8) -> dict:
    """Preload all 29 files (n_blocks x 4KB) + both K=1 and K=2 LRU copy tensors ONCE!"""
    items = []
    suite_map = {s: [] for s in suites}
    cur = 0
    for sname, flist in suites.items():
        for fname, path in flist:
            if not path.exists():
                continue
            raw = np.frombuffer(path.read_bytes()[: n_blocks * 4096], dtype=np.uint8)
            nb = min(len(raw) // 4096, n_blocks)
            if nb == 0:
                continue
            raw4 = raw[: nb * 4096].reshape(nb, 4096)
            yt = torch.from_numpy(raw4.astype(np.int64)).cuda()
            xin = np.empty((nb, 4096), dtype=np.int64)
            xin[:, 0] = 256
            xin[:, 1:] = raw4[:, :-1]
            xt = torch.from_numpy(xin).cuda()
            cp1 = compute_copy_lru(xt, ngrams=(2, 3, 4, 6), copy_key_bits=9, copy_ways=4)
            cp2 = compute_copy_lru_k2(yt, copy_key_bits=9, copy_ways=4)
            items.append((sname, fname, nb, xt, yt, cp1, cp2))
            suite_map[sname].append((fname, cur, cur + nb))
            cur += nb
    return {"items": items, "suite_map": suite_map, "n_total_blocks": cur}


@torch.inference_mode()
def eval_phy_fault_grid(tag: str, model, kind: str, cache: dict) -> dict:
    """Evaluate permanent per-chip static BootClamp masks across all 29 files (5 seeds per fault level)."""
    t0 = time.perf_counter()
    model.eval()
    set_ft_bootclamp_train(model, enabled=False)
    suite_map = cache["suite_map"]
    bypass_4k = 8.0 + 32.0 / 4096.0
    grid = {}
    print(f"\n--- Static Fault Grid [{tag}] (kind={kind}, 29 files x {cache['n_total_blocks']} 4KB blks) ---", flush=True)

    for pt_idx, (pt_name, ftype, sev, n_seeds) in enumerate(FAULT_POINTS):
        vals_raw, vals_byp, clamps = [], [], []
        suite_acc = {s: [] for s in suite_map}
        for s_i in range(n_seeds):
            seed = 50000 * (pt_idx + 1) + 137 * (s_i + 1)
            info = set_ft_bootclamp_eval(model, ftype, sev, seed=seed, device="cuda", include_head=False)
            clamps.append(info["clamped_rows_pct"])

            blk_bpb = []
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                for sname, fname, nb, xt, yt, cp1, cp2 in cache["items"]:
                    if kind == "k1":
                        (lhi, llo), _, _ = model(xt, yt, copy_precomp=cp1)
                        ce = (
                            F.cross_entropy(lhi.float().transpose(1, 2), (yt >> 4), reduction="none").mean(dim=1)
                            + F.cross_entropy(llo.float().transpose(1, 2), (yt & 0xF), reduction="none").mean(dim=1)
                        )
                    else:
                        (l0_hi, l0_lo, l1_hi, l1_lo), _, _ = model(yt, copy_precomp=cp2)
                        y0, y1 = yt[:, 0::2], yt[:, 1::2]
                        ce0 = (
                            F.cross_entropy(l0_hi.float().transpose(1, 2), (y0 >> 4), reduction="none").mean(dim=1)
                            + F.cross_entropy(l0_lo.float().transpose(1, 2), (y0 & 0xF), reduction="none").mean(dim=1)
                        )
                        ce1 = (
                            F.cross_entropy(l1_hi.float().transpose(1, 2), (y1 >> 4), reduction="none").mean(dim=1)
                            + F.cross_entropy(l1_lo.float().transpose(1, 2), (y1 & 0xF), reduction="none").mean(dim=1)
                        )
                        ce = 0.5 * (ce0 + ce1)
                    bpb = (ce / math.log(2.0) + 32.0 / 4096.0).cpu().numpy()
                    blk_bpb.append(bpb)
            vec = np.concatenate(blk_bpb, axis=0)
            vec_byp = np.minimum(vec, bypass_4k)

            s_raw, s_byp = {}, {}
            for sname, flist in suite_map.items():
                s_raw[sname] = float(np.mean([float(np.mean(vec[s0:s1])) for _, s0, s1 in flist]))
                s_byp[sname] = float(np.mean([float(np.mean(vec_byp[s0:s1])) for _, s0, s1 in flist]))
                suite_acc[sname].append(s_byp[sname])
            vals_raw.append(float(np.mean(list(s_raw.values()))))
            vals_byp.append(float(np.mean(list(s_byp.values()))))

        entry = {
            "fault_type": ftype,
            "severity": sev,
            "n_seeds": n_seeds,
            "mean_clamped_rows_pct": round(float(np.mean(clamps)), 2),
            "bpb_raw": {"mean": round(float(np.mean(vals_raw)), 4), "std": round(float(np.std(vals_raw)), 4), "worst": round(float(np.max(vals_raw)), 4)},
            "bpb_bypass": {"mean": round(float(np.mean(vals_byp)), 4), "std": round(float(np.std(vals_byp)), 4), "worst": round(float(np.max(vals_byp)), 4)},
            "suites_bypass": {s: round(float(np.mean(v)), 4) for s, v in suite_acc.items()},
        }
        grid[pt_name] = entry
        print(
            f"  {pt_name:24s} (clamp={entry['mean_clamped_rows_pct']:5.2f}%): "
            f"byp={entry['bpb_bypass']['mean']:.4f}±{entry['bpb_bypass']['std']:.4f} (worst={entry['bpb_bypass']['worst']:.4f}) "
            f"[Sil={entry['suites_bypass']['Silesia-12']:.3f} Mod={entry['suites_bypass']['Modern-7']:.3f} Orig={entry['suites_bypass']['Orig-10']:.3f}]",
            flush=True,
        )

    set_ft_bootclamp_eval(model, "clean", 0.0)
    print(f"--- Fault Grid [{tag}] done in {time.perf_counter() - t0:.1f}s ---", flush=True)
    return grid


def train_phy_ft_arm(arm: dict, corp_mm: np.memmap, suites: dict, cache: dict, use_compile: bool, ckpt_dir: Path, npz_dir: Path) -> dict:
    t0 = time.perf_counter()
    tag = arm["tag"]
    kind = arm["kind"]
    cfg = arm["cfg"]
    bs, ga = arm["bs"], arm["ga"]
    L = 512
    bytes_per_step = bs * ga * L
    steps = int(round(arm["train_mb"] * 1e6 / bytes_per_step))
    lr_max = arm["lr"]
    target_sp = arm["target_sp"]

    torch.manual_seed(42)
    np.random.seed(42)
    model = (WireGatherMoE(**cfg) if kind == "k1" else WireGatherK2Dense(**cfg)).cuda()
    set_weight_sparsity(model, target_sp)
    set_ft_bootclamp_train(
        model,
        enabled=True,
        row_p_max=arm["ft_row_p_max"],
        tile32_prob=arm["ft_tile32_prob"],
        clean_prob=0.20,
        include_head=False,
    )

    fn = None
    if use_compile:
        if kind == "k1":
            class _W1(torch.nn.Module):
                def __init__(self, m): super().__init__(); self.m = m
                def forward(self, x, y, cp):
                    preds, _, _ = self.m(x, y, copy_precomp=cp, update_bias=False, collect_stats=False)
                    return preds[0], preds[1]
            fn = torch.compile(_W1(model))
        else:
            class _W2(torch.nn.Module):
                def __init__(self, m): super().__init__(); self.m = m
                def forward(self, y, cp):
                    preds, _, _ = self.m(y, copy_precomp=cp, collect_stats=False)
                    return preds[0], preds[1], preds[2], preds[3]
            fn = torch.compile(_W2(model))

    opt = torch.optim.AdamW(model.parameters(), lr=lr_max, betas=(0.9, 0.95), weight_decay=0.01, fused=True)
    n_blks = len(corp_mm) // 4096
    rng = np.random.default_rng(20261225 + abs(hash(tag)) % 10000)
    warmup = min(500, max(50, steps // 15))
    log_every = max(1, steps // 10)

    print(
        f"\n=== [PHY-DENSE-FT:{tag}] E=1 kind={kind} sp={target_sp:.2f} ShiftOnly lr={lr_max:.1e} "
        f"row_p<={arm['ft_row_p_max']:.2f} tile32_p={arm['ft_tile32_prob']:.2f} | {steps} steps ({arm['train_mb']:.0f} MB) ===",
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

            if kind == "k1":
                xin = np.empty((bs, L), dtype=np.int64)
                xin[:, 0] = 256
                xin[:, 1:] = raw[:, :-1]
                xt = torch.from_numpy(xin).cuda(non_blocking=True)
                cp = compute_copy_lru(xt, ngrams=(2, 3, 4, 6), copy_key_bits=9, copy_ways=4)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    if use_compile:
                        lhi, llo = fn(xt, yt, cp)
                    else:
                        (lhi, llo), _, _ = model(xt, yt, copy_precomp=cp, update_bias=False, collect_stats=False)
                    ce = (
                        F.cross_entropy(lhi.float().reshape(-1, 16), (yt >> 4).reshape(-1))
                        + F.cross_entropy(llo.float().reshape(-1, 16), (yt & 0xF).reshape(-1))
                    )
            else:
                cp = compute_copy_lru_k2(yt, copy_key_bits=9, copy_ways=4)
                y0, y1 = yt[:, 0::2], yt[:, 1::2]
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    if use_compile:
                        l0_hi, l0_lo, l1_hi, l1_lo = fn(yt, cp)
                    else:
                        (l0_hi, l0_lo, l1_hi, l1_lo), _, _ = model(yt, copy_precomp=cp, collect_stats=False)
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
            print(f"  [{tag:32s}] {step:6d}/{steps} | ema={ema:.4f} | {sps:.1f} step/s | ETA {eta:.1f}m", flush=True)

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    npz_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"tag": tag, "kind": kind, "cfg": cfg, "target_sp": target_sp, "state_dict": model.state_dict()}, ckpt_dir / f"{tag}.pt")
    if kind == "k1":
        model.export_expert0_w158_npz(npz_dir / f"{tag}_sp65.npz")
    else:
        model.export_w158_npz(npz_dir / f"{tag}_sp65.npz")

    set_ft_bootclamp_train(model, enabled=False)
    set_ft_bootclamp_eval(model, "clean", 0.0)
    ev = eval_dense_29_suites(model, kind, suites, n_blocks_4k=16)
    hw = model.hw_report(ev["act_zeros_pct"], ev["chunk32_zeros_pct"])
    grid = eval_phy_fault_grid(tag, model, kind, cache)

    el = round(time.perf_counter() - t0, 1)
    a4 = ev["ac_4kb_16blk"]
    a4b = ev["ac_4kb_16blk_bypass"]
    print(
        f"==> [{tag}] CLEAN 4KB AC={a4['avg3']:.4f} (byp={a4b['avg3']:.4f}, {8.0/a4b['avg3']:.2f}x) | "
        f"256B={ev['sub_256b']['avg3']:.4f} ({8.0/ev['sub_256b']['avg3']:.2f}x) | "
        f"2.0s={grid['sigma2p0_2p27pct_rows']['bpb_bypass']['mean']:.4f} | "
        f"5%={grid['rows_5p0pct']['bpb_bypass']['mean']:.4f} | "
        f"10%={grid['rows_10p0pct']['bpb_bypass']['mean']:.4f} | {el}s",
        flush=True,
    )

    del model, fn, opt
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "tag": tag,
        "kind": kind,
        "cfg": cfg,
        "target_sp": target_sp,
        "ft_row_p_max": arm["ft_row_p_max"],
        "ft_tile32_prob": arm["ft_tile32_prob"],
        "lr": lr_max,
        "hw_v6_eco": hw,
        "eval_clean": ev,
        "fault_grid": grid,
        "elapsed_s": el,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--compile", action="store_true")
    args = ap.parse_args()

    out_path = RESULTS_DIR / "hbm_phy_7nm_dense_ft_results.json"
    clean_ckpt_dir = RESULTS_DIR / "hbm_phy_7nm_dense_ckpts"
    ft_ckpt_dir = RESULTS_DIR / "hbm_phy_7nm_dense_ft_ckpts"
    ft_npz_dir = RESULTS_DIR / "hbm_phy_7nm_dense_ft_npz"

    corp_path = DATA_DIR / "_corpus_v2_real_2.5gb.bin"
    if not corp_path.exists():
        corp_path = DATA_DIR / "_corpus_v2_real_22gb.bin"
    corp_mm = np.memmap(corp_path, dtype=np.uint8, mode="r")
    suites = collect_29_files()

    print(f"GPU: {torch.cuda.get_device_name(0)} | corpus={corp_path.name} | compile={args.compile}", flush=True)
    cache = precompute_phy_eval_cache(suites, n_blocks=8)
    print(f"Precomputed 29-file K1+K2 eval cache: {cache['n_total_blocks']} x 4KB blocks", flush=True)

    # 1. Zero-shot static fault eval on saved clean Pure-Dense PHY checkpoints!
    zero_shot = []
    for arm in FT_PHY_ARMS:
        ck_name = arm.get("clean_ckpt")
        if not ck_name:
            continue
        ck_p = clean_ckpt_dir / ck_name
        if not ck_p.exists():
            print(f"[WARN] Missing clean ckpt: {ck_p}", flush=True)
            continue
        ck = torch.load(ck_p, map_location="cuda", weights_only=False)
        model = (WireGatherMoE(**ck["cfg"]) if ck["kind"] == "k1" else WireGatherK2Dense(**ck["cfg"])).cuda()
        model.load_state_dict(ck["state_dict"], strict=True)
        set_weight_sparsity(model, float(ck.get("target_sp", 0.65)))
        ztag = f"ZERO_SHOT_CLEAN_{ck['tag']}"
        grid = eval_phy_fault_grid(ztag, model, ck["kind"], cache)
        zero_shot.append({"tag": ztag, "kind": ck["kind"], "paired_ft": arm["tag"], "fault_grid": grid})
        del model
        gc.collect()
        torch.cuda.empty_cache()

    # 2. Train all 3 static-fault-tolerant FT_BootClamp Pure-Dense PHY arms!
    ft_results = []
    for arm in FT_PHY_ARMS:
        res = train_phy_ft_arm(arm, corp_mm, suites, cache, args.compile, ft_ckpt_dir, ft_npz_dir)
        ft_results.append(res)
        out_path.write_text(json.dumps({
            "schema_version": "hbm_phy_7nm_dense_ft_1.0",
            "gpu": torch.cuda.get_device_name(0),
            "zero_shot_clean": zero_shot,
            "ft_arms": ft_results,
        }, indent=2))
        print(f"Saved incremental ({len(ft_results)}/3 FT arms) -> {out_path}", flush=True)

    print("\n=== ALL PURE-DENSE PHY STATIC-FAULT-TOLERANT RUNS COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
