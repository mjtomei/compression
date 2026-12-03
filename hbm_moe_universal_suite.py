#!/usr/bin/env python3
"""Universal HBM Streaming MoE Suite (Tracks 1 & 3): <=10% HBM3E and <=100% HBM3E Tiers!

Trains 7 universal block-routed MoE models on our full 21.9 GB real corpus (`_corpus_v2_real_22gb.bin`)
and evaluates with 100% BIT-EXACT 29-file 4 KB Binary AC (+4B hdr + exact router bits) & 512B/128B:
  - Tier 1 (<= 10% HBM3E, 100% Byte-Parallel): U1 (32-exp 64x128), U2 (32-exp 2-Hop 64x144x144),
    U3 (32-exp 80x160 W1.58), U4 (32-exp 64x128 Full-256 head)
  - Tier 2 (<= 100% HBM3E): H1 (16-exp Deep-3L WireGather), H2 (16-exp Wide-2L 16-tap WireGather),
    H3 (8-exp 1-Layer HashFormerV3-Mini RecThenPar + Hash SRAM)
Exports true W1.58 ternary {-1,0,+1} weights for OpenROAD ASAP7/3nm P&R verification!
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
    HashFormerV3MiniMoE,
    WireGatherMoE,
    collect_29_files,
    eval_model_on_files,
)
from train_v3_canonical import compute_copy_lru


UNIVERSAL_ARMS = [
    # --- Tier 1: <= 10% HBM3E Overhead (<= 0.40 pJ/bit @ 3nm 0.45 V, 100% Byte-Parallel) ---
    {
        "tag": "U1_WG_MoE32_64x128_Nib",
        "tier": "10pct_HBM3E",
        "family": "wg",
        "cfg": dict(n_taps=8, d_nb=8, hidden_dims=(128,), n_experts=32, head_type="nibble"),
        "train_mb": 800.0,
        "lr": 3.5e-3,
        "bs": 64,
        "ga": 1,
    },
    {
        "tag": "U2_WG_MoE32_64x128_2Hop_Nib",
        "tier": "10pct_HBM3E",
        "family": "wg",
        "cfg": dict(n_taps=8, d_nb=8, hidden_dims=(128, 128), n_experts=32, head_type="nibble"),
        "train_mb": 800.0,
        "lr": 3.0e-3,
        "bs": 64,
        "ga": 1,
    },
    {
        "tag": "U3_WG_MoE32_80x160_Nib",
        "tier": "10pct_HBM3E",
        "family": "wg",
        "cfg": dict(n_taps=8, d_nb=10, hidden_dims=(160,), n_experts=32, head_type="nibble"),
        "train_mb": 800.0,
        "lr": 3.0e-3,
        "bs": 64,
        "ga": 1,
    },
    {
        "tag": "U4_WG_MoE32_64x112_Full256",
        "tier": "10pct_HBM3E",
        "family": "wg",
        "cfg": dict(n_taps=8, d_nb=8, hidden_dims=(112,), n_experts=32, head_type="full256"),
        "train_mb": 800.0,
        "lr": 3.0e-3,
        "bs": 64,
        "ga": 1,
    },
    # --- Tier 2: <= 100% HBM3E Overhead (<= 4.0 pJ/bit @ 3nm 0.45 V) ---
    {
        "tag": "H1_WG_MoE16_Deep3L_100pct",
        "tier": "100pct_HBM3E",
        "family": "wg",
        "cfg": dict(n_taps=12, d_nb=16, hidden_dims=(640, 448, 448), n_experts=16, head_type="full256"),
        "train_mb": 1000.0,
        "lr": 2.2e-3,
        "bs": 64,
        "ga": 1,
    },
    {
        "tag": "H2_WG_MoE16_Wide2L_100pct",
        "tier": "100pct_HBM3E",
        "family": "wg",
        "cfg": dict(n_taps=16, d_nb=14, hidden_dims=(640, 448), n_experts=16, head_type="full256"),
        "train_mb": 1000.0,
        "lr": 2.2e-3,
        "bs": 64,
        "ga": 1,
    },
    {
        "tag": "H3_HFV3_Mini1L_MoE8_100pct",
        "tier": "100pct_HBM3E",
        "family": "hf_mini",
        "cfg": dict(d_model=132, n_heads=8, d_ff=528, n_experts=8, key_bits=9, val_bits=16),
        "train_mb": 1000.0,
        "lr": 2.5e-3,
        "bs": 32,
        "ga": 2,
    },
    {
        "tag": "H4_HFV3_Mini1L_MoE8_Stride_100pct",
        "tier": "100pct_HBM3E",
        "family": "hf_mini",
        "cfg": dict(d_model=132, n_heads=8, d_ff=528, n_experts=8, key_bits=9, val_bits=16, use_stride_lut=True),
        "train_mb": 1000.0,
        "lr": 2.5e-3,
        "bs": 32,
        "ga": 2,
    },
]


def eval_29_suites(model, suites: dict) -> dict:
    ac_out, sub512_out, sub128_out = {}, {}, {}
    z_all, h_all = [], []
    exp_tot = np.zeros(model.n_experts, dtype=np.int64)
    for sname, flist in suites.items():
        fdict = {fn: p for fn, p in flist}
        r = eval_model_on_files(model, fdict, n_blocks_4k=16, eval_subblocks=True)
        ac_out[sname] = {"mean_bpb": round(float(np.mean(list(r["ac_4kb"].values()))), 4), "datasets": r["ac_4kb"]}
        sub512_out[sname] = round(float(np.mean(list(r["sub_512b"].values()))), 4)
        sub128_out[sname] = round(float(np.mean(list(r["sub_128b"].values()))), 4)
        z_all.append(r["act_zeros_pct"])
        h_all.append(r["copy_hit_pct"])
        exp_tot += np.array(r["expert_usage"], dtype=np.int64)
    ac_out["avg3"] = round(float(np.mean([ac_out[s]["mean_bpb"] for s in suites])), 4)
    sub512_out["avg3"] = round(float(np.mean([sub512_out[s] for s in suites])), 4)
    sub128_out["avg3"] = round(float(np.mean([sub128_out[s] for s in suites])), 4)
    mean_z = [round(float(np.mean([zs[i] for zs in z_all])), 1) for i in range(len(z_all[0]))]
    return {
        "ac_4kb_16blk": ac_out,
        "sub_512b": sub512_out,
        "sub_128b": sub128_out,
        "act_zeros_pct": mean_z,
        "copy_hit_pct": round(float(np.mean(h_all)), 1),
        "expert_usage": exp_tot.tolist(),
        "active_experts": int((exp_tot > 0).sum()),
    }


def train_arm(arm: dict, corp_mm: np.memmap, suites: dict, use_compile: bool, ckpt_dir: Path, npz_dir: Path, steps_override: int | None = None) -> dict:
    t0 = time.perf_counter()
    tag = arm["tag"]
    cfg = arm["cfg"]
    fam = arm["family"]
    bs, ga, L = arm["bs"], arm["ga"], 512
    total_steps = steps_override if steps_override else int(round((arm["train_mb"] * 1e6) / (bs * ga * L)))
    lr_max = arm["lr"]

    torch.manual_seed(42)
    np.random.seed(42)
    model = (WireGatherMoE(**cfg) if fam == "wg" else HashFormerV3MiniMoE(**cfg)).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=lr_max, betas=(0.9, 0.95), weight_decay=0.01, fused=True)

    is_hf = (fam == "hf_mini")
    is_nib = (getattr(model, "head_type", "full256") == "nibble")
    soft_steps = int(total_steps * 0.60) if is_hf else 0

    fn_soft = fn_hard = fn_wg = None
    if use_compile:
        if is_hf:
            class _HFWrap(torch.nn.Module):
                def __init__(self, m, hs): super().__init__(); self.m = m; self.hs = hs
                def forward(self, x, cp, tau, nl, temp):
                    return self.m(x, copy_precomp=cp, tau=tau, null_thresh=nl, hard_select=self.hs, temp=temp, update_bias=True)
            fn_soft = torch.compile(_HFWrap(model, False))
            fn_hard = torch.compile(_HFWrap(model, True))
        else:
            class _WGWrap(torch.nn.Module):
                def __init__(self, m): super().__init__(); self.m = m
                def forward(self, x, y, cp, temp):
                    return self.m(x, y, copy_precomp=cp, temp=temp, update_bias=True)
            fn_wg = torch.compile(_WGWrap(model))

    tau_t = torch.tensor(1.0, device="cuda", dtype=torch.float32)
    nl_t = torch.tensor(8.6, device="cuda", dtype=torch.float32)
    temp_t = torch.tensor(1.5, device="cuda", dtype=torch.float32)
    n_blks = len(corp_mm) // 4096
    rng = np.random.default_rng(20261203 + abs(hash(tag)) % 100000)

    print(
        f"\n=== [HBM-UNIV:{tag}] tier={arm['tier']} | cfg={cfg} | {total_steps} steps ({total_steps*bs*ga*L/1e6:.0f} MB, bs={bs}, ga={ga}) ===",
        flush=True,
    )

    model.train()
    ema = None
    warmup = min(500, max(1, total_steps // 20))
    for step in range(1, total_steps + 1):
        if step <= warmup:
            cur_lr = lr_max * step / max(1, warmup)
        else:
            prog = (step - warmup) / max(1, total_steps - warmup)
            cur_lr = lr_max * (0.06 + 0.94 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        temp_t.fill_(max(0.5, 1.5 - 1.0 * (step / total_steps)))
        if is_hf:
            if step <= soft_steps:
                tau_t.fill_(1.00 - 0.55 * (step / max(1, soft_steps)))
                hs_i = 0
            else:
                p_h = (step - soft_steps) / max(1, total_steps - soft_steps)
                tau_t.fill_(0.45 - 0.25 * p_h)
                hs_i = 1

        opt.zero_grad(set_to_none=True)
        sl = sb = 0.0
        for _ in range(ga):
            b_sel = rng.integers(0, n_blks, size=bs)
            offs = rng.integers(0, 4096 - L + 1, size=bs)
            offs[: bs // 2] = 0
            raw = np.stack([corp_mm[b * 4096 + o : b * 4096 + o + L] for b, o in zip(b_sel, offs)], axis=0)
            xin = np.empty((bs, L), dtype=np.int64); xin[:, 0] = 256; xin[:, 1:] = raw[:, :-1]
            xt = torch.from_numpy(xin).cuda(non_blocking=True)
            yt = torch.from_numpy(raw.astype(np.int64)).cuda(non_blocking=True)
            c_pre = compute_copy_lru(xt, ngrams=(2, 3, 4, 6), copy_key_bits=model.copy_key_bits, copy_ways=model.copy_ways)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                if is_hf:
                    if use_compile:
                        preds, aux, _ = (fn_soft if hs_i == 0 else fn_hard)(xt, c_pre, tau_t, nl_t, temp_t)
                    else:
                        preds, aux, _ = model(xt, copy_precomp=c_pre, tau=tau_t, null_thresh=nl_t, hard_select=(hs_i == 1), temp=temp_t, update_bias=True)
                    ce = F.cross_entropy(preds.float().reshape(-1, 256), yt.reshape(-1))
                else:
                    if use_compile:
                        preds, aux, _ = fn_wg(xt, yt, c_pre, temp_t)
                    else:
                        preds, aux, _ = model(xt, yt, copy_precomp=c_pre, temp=temp_t, update_bias=True)
                    if is_nib:
                        ce = (
                            F.cross_entropy(preds[0].float().reshape(-1, 16), (yt >> 4).reshape(-1))
                            + F.cross_entropy(preds[1].float().reshape(-1, 16), (yt & 0xF).reshape(-1))
                        )
                    else:
                        ce = F.cross_entropy(preds.float().reshape(-1, 256), yt.reshape(-1))
                loss = (ce + 0.015 * aux) / ga
            loss.backward()
            sl += ce.item() / ga
            sb += aux.item() / ga

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        bpb_s = sl / math.log(2.0)
        ema = bpb_s if ema is None else 0.96 * ema + 0.04 * bpb_s

        if step % max(1, total_steps // 10) == 0 or step == total_steps:
            el = time.perf_counter() - t0
            sps = step / max(1e-3, el)
            eta_m = (total_steps - step) / max(1e-3, sps) / 60.0
            print(f"  [{tag:28s}] {step:6d}/{total_steps} | ema={ema:.4f} aux={sb:.2f} | {sps:.2f} step/s | ETA {eta_m:.1f}m", flush=True)

    if use_compile:
        del fn_soft, fn_hard, fn_wg
        torch._dynamo.reset()
    gc.collect(); torch.cuda.empty_cache()

    ev = eval_29_suites(model, suites)
    hw = model.hw_report(ev["act_zeros_pct"])
    torch.save({"model": model.state_dict(), "arm": arm, "hw": hw}, ckpt_dir / f"{tag}.pt")
    if fam == "wg":
        model.export_expert0_w158_npz(npz_dir / f"{tag}_w158.npz")

    ac = ev["ac_4kb_16blk"]
    el_tot = round(time.perf_counter() - t0, 1)
    print(
        f"==> [{tag}] 4KB AC: Sil12={ac['Silesia-12']['mean_bpb']:.4f} | Mod7={ac['Modern-7']['mean_bpb']:.4f} | "
        f"Orig10={ac['Orig-10']['mean_bpb']:.4f} | avg3={ac['avg3']:.4f} ({8/ac['avg3']:.2f}x) | "
        f"512B={ev['sub_512b']['avg3']:.4f} 128B={ev['sub_128b']['avg3']:.4f}\n"
        f"    HW(3nm 0.45V): {hw['pct_hbm3e_w158']:.1f}% HBM3E (dense bound {hw['pct_hbm3e_dense_bound']:.1f}%) | "
        f"{hw['total_3nm_w158_pj_bit']:.3f} pJ/b | {hw['engine_3nm_mm2']:.4f} mm2 | effMACs={hw['eff_macs_per_byte']:,} | "
        f"act_z={ev['act_zeros_pct']} | active_exp={ev['active_experts']}/{model.n_experts} | {el_tot:.0f}s",
        flush=True,
    )

    row = {
        "tag": tag, "tier": arm["tier"], "family": fam, "cfg": cfg,
        "steps": total_steps, "train_mb": round(total_steps * bs * ga * L / 1e6, 1),
        "hw": hw, "eval": ev, "elapsed_s": el_tot,
    }
    del model, opt
    gc.collect(); torch.cuda.empty_cache()
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default=str(DATA_DIR / "_corpus_v2_real_22gb.bin"))
    ap.add_argument("--arms", default=",".join(a["tag"] for a in UNIVERSAL_ARMS))
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--steps_override", type=int, default=None)
    ap.add_argument("--out_json", default=str(RESULTS_DIR / "hbm_moe_universal_suite_results.json"))
    args = ap.parse_args()

    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True

    corp_mm = np.memmap(args.corpus, dtype=np.uint8, mode="r")
    suites = collect_29_files()
    ckpt_dir = RESULTS_DIR / "hbm_moe_universal"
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
    done = {r["tag"] for r in results}
    wanted = {t.strip() for t in args.arms.split(",") if t.strip()}
    gpu_name = torch.cuda.get_device_name(0)
    print(f"GPU: {gpu_name} | compile={args.compile} | already_done={sorted(done)}", flush=True)

    for arm in UNIVERSAL_ARMS:
        if arm["tag"] not in wanted or arm["tag"] in done:
            continue
        row = train_arm(arm, corp_mm, suites, args.compile, ckpt_dir, npz_dir, args.steps_override)
        results.append(row)
        out_json.write_text(json.dumps({"gpu": gpu_name, "results": results}, indent=2))
        print(f"Saved incremental universal scoreboard ({len(results)}) -> {out_json}", flush=True)

    print("\n=== UNIVERSAL HBM MoE SUITE COMPLETE ===", flush=True)
    for r in results:
        ac = r["eval"]["ac_4kb_16blk"]; hw = r["hw"]
        print(
            f"  {r['tag']:28s} [{r['tier']:12s}]: avg3={ac['avg3']:.4f} ({8/ac['avg3']:.2f}x) "
            f"[Sil={ac['Silesia-12']['mean_bpb']:.3f} Mod={ac['Modern-7']['mean_bpb']:.3f} Orig={ac['Orig-10']['mean_bpb']:.3f}] | "
            f"HBM3E={hw['pct_hbm3e_w158']:.1f}% ({hw['total_3nm_w158_pj_bit']:.3f} pJ/b) | {hw['engine_3nm_mm2']:.4f} mm2",
            flush=True,
        )


if __name__ == "__main__":
    main()
