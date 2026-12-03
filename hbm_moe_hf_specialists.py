#!/usr/bin/env python3
"""Per-Workload Targeted H4 (1L HashFormerV3-Mini-MoE8 + Zero-MAC Stride LUTs, ~91% HBM3E, 0.09 mm^2) Specialists!

Runs on the idle RTX 3080 Ti (~3.5 min/workload -> ~28 min for all 8) to complete our 4-way comparison:
  zstd_spec vs <=10% WireGather vs <=100% Deep3L WireGather vs <=100% H4 HashFormerV3-Mini vs 6.7M_V3_A4!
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
from hbm_moe_models import HashFormerV3MiniMoE, eval_model_on_files
from hbm_moe_specialists import V3_67M_SPEC_BPB
from train_v3_canonical import compute_copy_lru
from train_v3_specialists import DOMAIN_SPECS, build_domain_index_map


def train_one(task: str, corp_mm: np.memmap, block_indices: np.ndarray, steps: int, use_compile: bool, ckpt_dir: Path) -> dict:
    t0 = time.perf_counter()
    spec = DOMAIN_SPECS[task]
    cfg = dict(d_model=132, n_heads=8, d_ff=528, n_experts=8, key_bits=9, val_bits=16, use_stride_lut=True)
    bs, ga, L = 32, 2, 512
    lr_max = 2.5e-3

    torch.manual_seed(42); np.random.seed(42)
    model = HashFormerV3MiniMoE(**cfg).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=lr_max, betas=(0.9, 0.95), weight_decay=0.01, fused=True)

    fn_soft = fn_hard = None
    if use_compile:
        class _W(torch.nn.Module):
            def __init__(self, m, hs): super().__init__(); self.m = m; self.hs = hs
            def forward(self, x, cp, tau, nl, temp):
                return self.m(x, copy_precomp=cp, tau=tau, null_thresh=nl, hard_select=self.hs, temp=temp, update_bias=True)
        fn_soft = torch.compile(_W(model, False))
        fn_hard = torch.compile(_W(model, True))

    soft_steps = int(steps * 0.60)
    tau_t = torch.tensor(1.0, device="cuda", dtype=torch.float32)
    nl_t = torch.tensor(8.6, device="cuda", dtype=torch.float32)
    temp_t = torch.tensor(1.5, device="cuda", dtype=torch.float32)
    rng = np.random.default_rng(20261205 + abs(hash(task)) % 100000)
    n_dom = len(block_indices)

    print(f"\n=== [H4-SPEC:{task}] {steps} steps ({steps*bs*ga*L/1e6:.0f} MB, d=132, 8-exp, StrideLUT) ===", flush=True)
    model.train()
    ema = None
    warmup = min(350, max(1, steps // 20))
    for step in range(1, steps + 1):
        cur_lr = (lr_max * step / max(1, warmup)) if step <= warmup else lr_max * (0.06 + 0.94 * 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / max(1, steps - warmup))))
        for pg in opt.param_groups: pg["lr"] = cur_lr
        temp_t.fill_(max(0.5, 1.5 - 1.0 * (step / steps)))
        if step <= soft_steps:
            tau_t.fill_(1.00 - 0.55 * (step / max(1, soft_steps))); hs_i = 0
        else:
            tau_t.fill_(0.45 - 0.25 * ((step - soft_steps) / max(1, steps - soft_steps))); hs_i = 1

        opt.zero_grad(set_to_none=True)
        sl = sa = 0.0
        for _ in range(ga):
            b_sel = block_indices[rng.integers(0, n_dom, size=bs)]
            offs = rng.integers(0, 4096 - L + 1, size=bs)
            offs[: bs // 2] = 0
            raw = np.stack([corp_mm[b, o : o + L] for b, o in zip(b_sel, offs)], axis=0)
            xin = np.empty((bs, L), dtype=np.int64); xin[:, 0] = 256; xin[:, 1:] = raw[:, :-1]
            xt = torch.from_numpy(xin).cuda(non_blocking=True)
            yt = torch.from_numpy(raw.astype(np.int64)).cuda(non_blocking=True)
            c_pre = compute_copy_lru(xt, ngrams=(2, 3, 4, 6), copy_key_bits=9, copy_ways=4)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                if use_compile:
                    logits, aux, _ = (fn_soft if hs_i == 0 else fn_hard)(xt, c_pre, tau_t, nl_t, temp_t)
                else:
                    logits, aux, _ = model(xt, copy_precomp=c_pre, tau=tau_t, null_thresh=nl_t, hard_select=(hs_i == 1), temp=temp_t, update_bias=True)
                ce = F.cross_entropy(logits.float().reshape(-1, 256), yt.reshape(-1))
                loss = (ce + 0.015 * aux) / ga
            loss.backward()
            sl += ce.item() / ga; sa += aux.item() / ga

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        bpb_s = sl / math.log(2.0)
        ema = bpb_s if ema is None else 0.96 * ema + 0.04 * bpb_s
        if step % max(1, steps // 5) == 0 or step == steps:
            el = time.perf_counter() - t0; sps = step / max(1e-3, el)
            print(f"  [H4:{task:12s}] {step:5d}/{steps} | hs={hs_i} | ema={ema:.4f} aux={sa:.2f} | {sps:.1f} step/s | ETA {(steps-step)/max(1e-3,sps)/60:.1f}m", flush=True)

    if use_compile:
        del fn_soft, fn_hard
        torch._dynamo.reset()
    gc.collect(); torch.cuda.empty_cache()

    ev = eval_model_on_files(model, spec["eval"], n_blocks_4k=16, eval_subblocks=True)
    hw = model.hw_report(ev["act_zeros_pct"])
    torch.save({"model": model.state_dict(), "task": task, "cfg": cfg, "hw": hw}, ckpt_dir / f"HBM_H4_spec_{task}.pt")
    primary = ev["ac_4kb"][task]
    zstd_b = spec["zstd19_spec_112KB"]
    v3_67m = V3_67M_SPEC_BPB[task]
    el_tot = round(time.perf_counter() - t0, 1)
    print(
        f"==> [H4-SPEC:{task}] 4KB AC = {primary:.4f} bpb ({primary-zstd_b:+.4f} vs zstd {zstd_b:.4f}, {zstd_b/primary:.2f}x | vs 6.7M_V3 {v3_67m:.4f}: {primary-v3_67m:+.4f})\n"
        f"    512B={ev['sub_512b'].get(task)} 128B={ev['sub_128b'].get(task)} | HBM3E={hw['pct_hbm3e_w158']:.1f}% ({hw['engine_3nm_mm2']:.4f} mm2) | {el_tot:.0f}s",
        flush=True,
    )
    row = {
        "key": f"tier100_hf:{task}", "tier": "tier100_hf", "task": task, "steps": steps,
        "primary_bpb": primary, "zstd19_spec_112KB": zstd_b,
        "ratio_vs_zstd_spec": round(zstd_b / primary, 3), "delta_vs_zstd_spec": round(primary - zstd_b, 4),
        "ref_6.7M_V3_A4_spec": v3_67m, "hw": hw, "eval": ev, "elapsed_s": el_tot,
    }
    del model, opt
    gc.collect(); torch.cuda.empty_cache()
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=7500)
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--tasks", default="sdrbench_fp,audio_pcm16,highres_img,elf_x86_64,real_bf16_w,loghub,code,prose")
    ap.add_argument("--out_json", default=str(RESULTS_DIR / "hbm_moe_hf_specialists_results.json"))
    args = ap.parse_args()

    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True

    tot_blocks, idx_map = build_domain_index_map(DATA_DIR / "_corpus_v2_real_22gb_manifest.json")
    corp_mm = np.memmap(DATA_DIR / "_corpus_v2_real_22gb.bin", dtype=np.uint8, mode="r").reshape(tot_blocks, 4096)
    ckpt_dir = RESULTS_DIR / "hbm_moe_specialists"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    out_json = Path(args.out_json)
    results = json.loads(out_json.read_text()).get("results", []) if out_json.exists() else []
    done = {r["task"] for r in results}

    for task in [t.strip() for t in args.tasks.split(",") if t.strip()]:
        if task in done: continue
        b_idx = np.concatenate([idx_map[p] for p in DOMAIN_SPECS[task]["parts"]])
        results.append(train_one(task, corp_mm, b_idx, args.steps, args.compile, ckpt_dir))
        out_json.write_text(json.dumps({"gpu": torch.cuda.get_device_name(0), "results": results}, indent=2))
    print("\n=== ALL 8 H4 (100% HBM3E HashFormerV3-Mini) SPECIALISTS COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
