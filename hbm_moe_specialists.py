#!/usr/bin/env python3
"""Per-Workload Targeted HBM Streaming MoE Suite (Track 2: 1-Via-Mask Metal Respin!).

Models the Frozen-FEOL Metal/Via-Only ECO scenario: one base HBM controller silicon die,
retrained per customer workload and customized via 1-2 upper metal/via masks!

Trains all 8 official workloads (`sdrbench_fp`, `audio_pcm16`, `highres_img`, `elf_x86_64`,
`real_bf16_w`, `loghub`, `code`, `prose`) at BOTH HBM energy tiers (100% byte-parallel):
  - `tier10`  (<= 10% HBM3E, ~0.017 mm^2 @ 3nm): WG_MoE8_64x144_2Hop_Nib (8 micro-experts, 2-hop sparse)
  - `tier100` (<= 100% HBM3E, ~0.28 mm^2 @ 3nm): WG_MoE8_Deep3L_Full256 (8 micro-experts, 12-tap 3-layer)

Evaluates with 100% BIT-EXACT 4 KB Binary AC (+4B hdr + exact router bits) & 512B/128B against:
  - `zstd -19 + 112 KB specialist dict`
  - Our `6.7M_V3_A4` full HashFormerV3 specialists (`results/all8_specialists_6.7M_V3_A4_results.json`)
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
from hbm_moe_models import WireGatherMoE, eval_model_on_files
from train_v3_canonical import compute_copy_lru
from train_v3_specialists import DOMAIN_SPECS, build_domain_index_map

# Reference 6.7M_V3_A4 full specialist bpb (from all8_specialists_6.7M_V3_A4_results.json)
V3_67M_SPEC_BPB = {
    "sdrbench_fp": 1.7611,
    "audio_pcm16": 4.3956,
    "highres_img": 3.9376,
    "elf_x86_64": 3.5314,
    "real_bf16_w": 5.2207,
    "loghub": 0.1647,
    "code": 1.8054,
    "prose": 2.2875,
}

TIER_CONFIGS = {
    "tier10": {
        "label": "Spec10_WG_MoE8_64x128_2Hop_Nib",
        "cfg": dict(n_taps=8, d_nb=8, hidden_dims=(128, 128), n_experts=8, head_type="nibble"),
        "steps": 6000,   # 197 MB (bs=64, L=512 -> 32 KB/step)
        "lr": 3.5e-3,
        "bs": 64,
    },
    "tier100": {
        "label": "Spec100_WG_MoE8_Deep3L_Full256",
        "cfg": dict(n_taps=12, d_nb=16, hidden_dims=(640, 448, 448), n_experts=8, head_type="full256"),
        "steps": 7500,   # 246 MB
        "lr": 2.2e-3,
        "bs": 64,
    },
}


def train_one(
    tier_name: str,
    task: str,
    corp_mm: np.memmap,
    block_indices: np.ndarray,
    use_compile: bool,
    ckpt_dir: Path,
    npz_dir: Path,
    steps_override: int | None = None,
) -> dict:
    t0 = time.perf_counter()
    tc = TIER_CONFIGS[tier_name]
    spec = DOMAIN_SPECS[task]
    cfg = tc["cfg"]
    bs, L = tc["bs"], 512
    steps = steps_override if steps_override else tc["steps"]
    lr_max = tc["lr"]
    run_key = f"{tier_name}:{task}"

    torch.manual_seed(42)
    np.random.seed(42)
    model = WireGatherMoE(**cfg).cuda()
    is_nib = (model.head_type == "nibble")
    opt = torch.optim.AdamW(model.parameters(), lr=lr_max, betas=(0.9, 0.95), weight_decay=0.01, fused=True)

    if use_compile:
        class _W(torch.nn.Module):
            def __init__(self, m): super().__init__(); self.m = m
            def forward(self, x, y, cp, temp):
                return self.m(x, y, copy_precomp=cp, temp=temp, update_bias=True)
        fn = torch.compile(_W(model))
    else:
        fn = None

    rng = np.random.default_rng(20261204 + abs(hash(run_key)) % 100000)
    n_dom = len(block_indices)
    temp_t = torch.tensor(1.5, device="cuda", dtype=torch.float32)
    print(
        f"\n=== [HBM-SPEC {run_key}] {tc['label']} | domain={n_dom:,} blks | {steps} steps ({steps*bs*L/1e6:.0f} MB) ===",
        flush=True,
    )

    model.train()
    ema = None
    warmup = min(300, max(1, steps // 20))
    for step in range(1, steps + 1):
        if step <= warmup:
            cur_lr = lr_max * step / max(1, warmup)
        else:
            prog = (step - warmup) / max(1, steps - warmup)
            cur_lr = lr_max * (0.06 + 0.94 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        temp_t.fill_(max(0.5, 1.5 - 1.0 * (step / steps)))

        b_sel = block_indices[rng.integers(0, n_dom, size=bs)]
        offs = rng.integers(0, 4096 - L + 1, size=bs)
        offs[: bs // 2] = 0
        raw = np.stack([corp_mm[b, o : o + L] for b, o in zip(b_sel, offs)], axis=0)
        xin = np.empty((bs, L), dtype=np.int64); xin[:, 0] = 256; xin[:, 1:] = raw[:, :-1]
        xt = torch.from_numpy(xin).cuda(non_blocking=True)
        yt = torch.from_numpy(raw.astype(np.int64)).cuda(non_blocking=True)
        c_pre = compute_copy_lru(xt, ngrams=(2, 3, 4, 6), copy_key_bits=model.copy_key_bits, copy_ways=model.copy_ways)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            preds, aux, _ = fn(xt, yt, c_pre, temp_t) if use_compile else model(xt, yt, copy_precomp=c_pre, temp=temp_t, update_bias=True)
            if is_nib:
                ce = (
                    F.cross_entropy(preds[0].float().reshape(-1, 16), (yt >> 4).reshape(-1))
                    + F.cross_entropy(preds[1].float().reshape(-1, 16), (yt & 0xF).reshape(-1))
                )
            else:
                ce = F.cross_entropy(preds.float().reshape(-1, 256), yt.reshape(-1))
            loss = ce + 0.015 * aux
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        bpb_s = ce.item() / math.log(2.0)
        ema = bpb_s if ema is None else 0.96 * ema + 0.04 * bpb_s
        if step % max(1, steps // 6) == 0 or step == steps:
            el = time.perf_counter() - t0
            sps = step / max(1e-3, el)
            eta_m = (steps - step) / max(1e-3, sps) / 60.0
            print(f"  [{run_key:20s}] {step:5d}/{steps} | ema={ema:.4f} aux={aux.item():.2f} | {sps:.2f} step/s | ETA {eta_m:.1f}m", flush=True)

    if use_compile:
        del fn
        torch._dynamo.reset()
    gc.collect(); torch.cuda.empty_cache()

    ev = eval_model_on_files(model, spec["eval"], n_blocks_4k=16, eval_subblocks=True)
    hw = model.hw_report(ev["act_zeros_pct"])
    torch.save({"model": model.state_dict(), "tier": tier_name, "task": task, "cfg": cfg, "hw": hw}, ckpt_dir / f"HBM_{tier_name}_{task}.pt")
    model.export_expert0_w158_npz(npz_dir / f"HBM_{tier_name}_{task}_w158.npz")

    primary = ev["ac_4kb"][task]
    zstd_b = spec["zstd19_spec_112KB"]
    v3_67m = V3_67M_SPEC_BPB[task]
    el_tot = round(time.perf_counter() - t0, 1)
    print(
        f"==> [HBM-SPEC {run_key}] 4KB AC = {primary:.4f} bpb "
        f"({primary - zstd_b:+.4f} vs zstd_spec {zstd_b:.4f}, {zstd_b/primary:.2f}x | vs 6.7M_V3 {v3_67m:.4f}: {primary - v3_67m:+.4f})\n"
        f"    512B={ev['sub_512b'].get(task)} 128B={ev['sub_128b'].get(task)} | "
        f"HBM3E={hw['pct_hbm3e_w158']:.1f}% ({hw['total_3nm_w158_pj_bit']:.3f} pJ/b) | {hw['engine_3nm_mm2']:.4f} mm2 | "
        f"act_z={ev['act_zeros_pct']} | active_exp={ev['active_experts']}/{model.n_experts} | {el_tot:.0f}s",
        flush=True,
    )

    row = {
        "key": run_key,
        "tier": tier_name,
        "label": tc["label"],
        "task": task,
        "steps": steps,
        "train_mb": round(steps * bs * L / 1e6, 1),
        "primary_bpb": primary,
        "zstd19_spec_112KB": zstd_b,
        "ratio_vs_zstd_spec": round(zstd_b / primary, 3),
        "delta_vs_zstd_spec": round(primary - zstd_b, 4),
        "ref_6.7M_V3_A4_spec": v3_67m,
        "hw": hw,
        "eval": ev,
        "elapsed_s": el_tot,
    }
    del model, opt
    gc.collect(); torch.cuda.empty_cache()
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiers", default="tier10,tier100")
    ap.add_argument("--tasks", default="sdrbench_fp,audio_pcm16,highres_img,elf_x86_64,real_bf16_w,loghub,code,prose")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--steps_override", type=int, default=None)
    ap.add_argument("--out_json", default=str(RESULTS_DIR / "hbm_moe_specialists_results.json"))
    args = ap.parse_args()

    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True

    corpus_path = DATA_DIR / "_corpus_v2_real_22gb.bin"
    manifest_path = DATA_DIR / "_corpus_v2_real_22gb_manifest.json"
    print(f"Reconstructing exact 14-domain block map from {manifest_path} ...", flush=True)
    tot_blocks, idx_map = build_domain_index_map(manifest_path)
    corp_mm = np.memmap(corpus_path, dtype=np.uint8, mode="r").reshape(tot_blocks, 4096)

    ckpt_dir = RESULTS_DIR / "hbm_moe_specialists"
    npz_dir = RESULTS_DIR / "hbm_moe_w158_npz"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    npz_dir.mkdir(parents=True, exist_ok=True)
    out_json = Path(args.out_json)

    results = []
    if out_json.exists():
        try:
            results = json.loads(out_json.read_text()).get("results", [])
        except Exception:
            results = []
    done = {r["key"] for r in results}
    gpu_name = torch.cuda.get_device_name(0)
    print(f"GPU: {gpu_name} | tiers={args.tiers} | compile={args.compile} | already_done={len(done)}", flush=True)

    tiers = [t.strip() for t in args.tiers.split(",") if t.strip()]
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    for tier in tiers:
        for task in tasks:
            rk = f"{tier}:{task}"
            if rk in done:
                print(f"Skipping already-done {rk}", flush=True)
                continue
            b_idx = np.concatenate([idx_map[p] for p in DOMAIN_SPECS[task]["parts"]])
            row = train_one(tier, task, corp_mm, b_idx, args.compile, ckpt_dir, npz_dir, args.steps_override)
            results.append(row)
            out_json.write_text(json.dumps({"gpu": gpu_name, "results": results}, indent=2))
            print(f"Saved incremental specialist scoreboard ({len(results)}/{len(tiers)*len(tasks)}) -> {out_json}", flush=True)

    print("\n=== ALL PER-WORKLOAD TARGETED HBM MoE SPECIALISTS COMPLETE ===", flush=True)
    for r in results:
        hw = r["hw"]
        print(
            f"  {r['key']:20s}: {r['primary_bpb']:.4f} vs zstd_spec {r['zstd19_spec_112KB']:.4f} ({r['ratio_vs_zstd_spec']:.2f}x) "
            f"| 6.7M_V3={r['ref_6.7M_V3_A4_spec']:.4f} | HBM3E={hw['pct_hbm3e_w158']:.1f}% ({hw['engine_3nm_mm2']:.4f} mm2)",
            flush=True,
        )


if __name__ == "__main__":
    main()
