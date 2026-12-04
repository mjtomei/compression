#!/usr/bin/env python3
"""Signoff-Calibrated v2 MoE Compressor Training & Multi-Mode Routing Suite (MOE_V2_SIGNOFF_TRAINING_HANDOFF.md).

Trains 6 hardware-co-designed v2 MoE models with:
  1. `sp65` (65% exact adaptive-threshold ternary weight sparsity -> -30% matmul energy & area!)
  2. `Chunk32` Group-L1 ReLU^2 regularizer -> pushes 32-col zero chunks from ~64% -> 80-90%!
  3. Shift-Only Power-of-2 Rescale & Norm ablation (`BOOTH4_MUL12` + `SQ12` -> pure barrel shift!)
  4. Larger power-gated expert pools (`E=16, 32, 64` enabled by PG_HDR_16F_CUST 130.1x LVT sleep cut!)

Evaluates EVERY model on all 29 official real files with:
  - Exact 4 KB Binary AC (+4B hdr + exact router bits) & 512B/128B (1-pass 64B histogram router)
  - Top-2 & Top-4 router-filtered write-argmin (2x/4x write, 1x read)
  - Full write-argmin + raw 8.0 bpb bypass (Ex write, 1x read) + 25% dead-expert self-healing!
  - Real signoff-calibrated 7nm (0.40V LAGS + PG_HDR) nJ/B & 3nm (0.40x) pJ/bit + die area!
  - Exports real `sp65` {-1, 0, +1} Expert-0 weights (.npz) for OpenROAD signoff verification.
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
    set_weight_sparsity,
)
from train_v3_canonical import compute_copy_lru


V2_ARMS = [
    # --- Tier 1: Ultra-Low Energy 100% Byte-Parallel WireGatherMoE (~0.09-0.19 nJ/B @ 7nm!) ---
    {
        "tag": "U2v2_WG_MoE32_96x192_2Hop_sp65_C32",
        "tier": "Tier1_WireGather",
        "family": "wg",
        "cfg": dict(n_taps=8, d_nb=12, hidden_dims=(192, 192), n_experts=32, head_type="nibble", shift_only=False),
        "target_sp": 0.65,
        "c32_lambda": 0.015,
        "train_mb": 1000.0,
        "lr": 3.2e-3,
        "bs": 64,
        "ga": 1,
    },
    {
        "tag": "U2v2_ShiftOnly_96x192_2Hop_sp65_C32",
        "tier": "Tier1_WireGather_ShiftOnly",
        "family": "wg",
        "cfg": dict(n_taps=8, d_nb=12, hidden_dims=(192, 192), n_experts=32, head_type="nibble", shift_only=True),
        "target_sp": 0.65,
        "c32_lambda": 0.015,
        "train_mb": 1000.0,
        "lr": 3.2e-3,
        "bs": 64,
        "ga": 1,
    },
    {
        "tag": "U5v2_WG_MoE64_64x160_2Hop_sp65_C32",
        "tier": "Tier1_WireGather_E64",
        "family": "wg",
        "cfg": dict(n_taps=8, d_nb=8, hidden_dims=(160, 160), n_experts=64, head_type="nibble", shift_only=False),
        "target_sp": 0.65,
        "c32_lambda": 0.015,
        "train_mb": 1000.0,
        "lr": 3.2e-3,
        "bs": 64,
        "ga": 1,
    },
    # --- Tier 2: Sub-2.80 bpb High-Ratio MoE (~0.40-0.70 nJ/B @ 7nm!) ---
    {
        "tag": "H4v2_HFV3_Mini1L_MoE16_d162_sp65_C32",
        "tier": "Tier2_HFV3_Mini",
        "family": "hf_mini",
        "cfg": dict(d_model=162, n_heads=8, d_ff=768, n_experts=16, key_bits=9, val_bits=16, use_stride_lut=True, shift_only=False),
        "target_sp": 0.65,
        "c32_lambda": 0.012,
        "train_mb": 1200.0,
        "lr": 2.4e-3,
        "bs": 32,
        "ga": 2,
    },
    {
        "tag": "H4v2_ShiftOnly_MoE16_d162_sp65_C32",
        "tier": "Tier2_HFV3_Mini_ShiftOnly",
        "family": "hf_mini",
        "cfg": dict(d_model=162, n_heads=8, d_ff=768, n_experts=16, key_bits=9, val_bits=16, use_stride_lut=True, shift_only=True),
        "target_sp": 0.65,
        "c32_lambda": 0.012,
        "train_mb": 1200.0,
        "lr": 2.4e-3,
        "bs": 32,
        "ga": 2,
    },
    {
        "tag": "H2v2_WG_MoE32_Wide2L_sp65_C32",
        "tier": "Tier2_WireGather_Wide2L",
        "family": "wg",
        "cfg": dict(n_taps=16, d_nb=16, hidden_dims=(960, 640), n_experts=32, head_type="full256", shift_only=False),
        "target_sp": 0.65,
        "c32_lambda": 0.015,
        "train_mb": 1200.0,
        "lr": 2.2e-3,
        "bs": 64,
        "ga": 1,
    },
]


@torch.inference_mode()
def eval_routing_modes_and_selfheal(model, suites: dict, n_blocks: int = 8) -> dict:
    """Evaluate 1-pass router, Top-2, Top-4, Full Write-argmin (+bypass), and 25% dead-expert self-healing."""
    model.eval()
    E = model.n_experts
    is_hf = isinstance(model, HashFormerV3MiniMoE)
    is_nib = (getattr(model, "head_type", "full256") == "nibble")
    hdr_bits = 32 + math.ceil(math.log2(E + 1))
    bypass_bpb = 8.0 + hdr_bits / 4096.0

    all_rows, all_probs = [], []
    suite_map = {s: [] for s in suites}

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for sname, flist in suites.items():
            for fname, path in flist:
                raw = np.frombuffer(path.read_bytes()[: n_blocks * 4096], dtype=np.uint8)
                nb = min(len(raw) // 4096, n_blocks)
                if nb == 0:
                    continue
                raw4 = raw[: nb * 4096].reshape(nb, 4096)
                xin4 = np.empty((nb, 4096), dtype=np.int64)
                xin4[:, 0] = 256
                xin4[:, 1:] = raw4[:, :-1]
                xt = torch.from_numpy(xin4).cuda()
                yt = torch.from_numpy(raw4.astype(np.int64)).cuda()
                c_pre = compute_copy_lru(xt, ngrams=(2, 3, 4, 6), copy_key_bits=model.copy_key_bits, copy_ways=model.copy_ways)

                # Router ranking probabilities (including balance bias!)
                feats = model.router.extract_features(xt)
                r_scores = (F.softmax(model.router.net(feats), dim=-1) + model.router.exp_bias.unsqueeze(0)).cpu().numpy()

                mat = np.empty((nb, E), dtype=np.float32)
                for e in range(E):
                    orig_fwd = model.router.forward
                    model.router.forward = lambda x_in, temp=1.0, update_bias=False, _e=e: (
                        torch.full((x_in.shape[0],), _e, dtype=torch.long, device=x_in.device),
                        torch.ones(x_in.shape[0], device=x_in.device, dtype=torch.float32),
                        torch.zeros((), device=x_in.device),
                    )
                    try:
                        if is_hf:
                            preds, _, _ = model(xt, yt, copy_precomp=c_pre, exact_sram=True)
                        else:
                            preds, _, _ = model(xt, yt, copy_precomp=c_pre)
                    finally:
                        model.router.forward = orig_fwd

                    if is_nib:
                        lhi, llo = preds
                        ce = (
                            F.cross_entropy(lhi.float().transpose(1, 2), (yt >> 4), reduction="none").mean(dim=1)
                            + F.cross_entropy(llo.float().transpose(1, 2), (yt & 0xF), reduction="none").mean(dim=1)
                        ).cpu().numpy()
                    else:
                        ce = F.cross_entropy(preds.float().transpose(1, 2), yt, reduction="none").mean(dim=1).cpu().numpy()
                    mat[:, e] = ce / math.log(2.0) + hdr_bits / 4096.0

                s0 = len(all_rows)
                for bi in range(nb):
                    all_rows.append(mat[bi])
                    all_probs.append(r_scores[bi])
                suite_map[sname].append((fname, s0, len(all_rows)))

    bpb_mat = np.stack(all_rows, axis=0)   # [N, E]
    r_mat = np.stack(all_probs, axis=0)    # [N, E]
    N = bpb_mat.shape[0]
    order = np.argsort(-r_mat, axis=1)     # descending router preference per block

    def _score(vec):
        res = {}
        for sn, fl in suite_map.items():
            res[sn] = round(float(np.mean([float(np.mean(vec[s0:s1])) for _, s0, s1 in fl])), 4)
        res["avg3"] = round(float(np.mean(list(res.values()))), 4)
        return res

    r_top1 = _score(np.minimum(bpb_mat[np.arange(N), order[:, 0]], bypass_bpb))
    r_top2 = _score(np.minimum(np.take_along_axis(bpb_mat, order[:, : min(2, E)], axis=1).min(axis=1), bypass_bpb))
    r_top4 = _score(np.minimum(np.take_along_axis(bpb_mat, order[:, : min(4, E)], axis=1).min(axis=1), bypass_bpb))
    r_full = _score(np.minimum(bpb_mat.min(axis=1), bypass_bpb))

    # 25% dead-expert self-healing (N=10 random defect maps)
    n_dead = max(1, E // 4)
    rng = np.random.default_rng(20261214 + E)
    sh_vals = []
    for _ in range(10):
        dead = set(rng.choice(E, size=n_dead, replace=False).tolist())
        alive = [e for e in range(E) if e not in dead]
        sh_vals.append(_score(np.minimum(bpb_mat[:, alive].min(axis=1), bypass_bpb))["avg3"])

    return {
        "router_top1_bypass": r_top1,
        "write_top2_argmin": r_top2,
        "write_top4_argmin": r_top4,
        "write_full_argmin": r_full,
        "selfheal_25pct_dead_avg3": round(float(np.mean(sh_vals)), 4),
        "selfheal_25pct_dead_worst": round(float(np.max(sh_vals)), 4),
    }


def eval_29_suites(model, suites: dict) -> dict:
    ac_out, sub512_out, sub128_out = {}, {}, {}
    z_all, c32_all, h_all = [], [], []
    exp_tot = np.zeros(model.n_experts, dtype=np.int64)
    for sname, flist in suites.items():
        fdict = {fn: p for fn, p in flist}
        r = eval_model_on_files(model, fdict, n_blocks_4k=16, eval_subblocks=True)
        ac_out[sname] = {"mean_bpb": round(float(np.mean(list(r["ac_4kb"].values()))), 4), "datasets": r["ac_4kb"]}
        sub512_out[sname] = round(float(np.mean(list(r["sub_512b"].values()))), 4)
        sub128_out[sname] = round(float(np.mean(list(r["sub_128b"].values()))), 4)
        z_all.append(r["act_zeros_pct"])
        c32_all.append(r["chunk32_zeros_pct"])
        h_all.append(r["copy_hit_pct"])
        exp_tot += np.array(r["expert_usage"], dtype=np.int64)
    ac_out["avg3"] = round(float(np.mean([ac_out[s]["mean_bpb"] for s in suites])), 4)
    sub512_out["avg3"] = round(float(np.mean([sub512_out[s] for s in suites])), 4)
    sub128_out["avg3"] = round(float(np.mean([sub128_out[s] for s in suites])), 4)
    mean_z = [round(float(np.mean([zs[i] for zs in z_all])), 1) for i in range(len(z_all[0]))]
    mean_c32 = [round(float(np.mean([cs[i] for cs in c32_all])), 1) for i in range(len(c32_all[0]))]
    return {
        "ac_4kb_16blk": ac_out,
        "sub_512b": sub512_out,
        "sub_128b": sub128_out,
        "act_zeros_pct": mean_z,
        "chunk32_zeros_pct": mean_c32,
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
    target_sp = float(arm.get("target_sp", 0.65))
    c32_lam = float(arm.get("c32_lambda", 0.015))

    torch.manual_seed(42)
    np.random.seed(42)
    model = (WireGatherMoE(**cfg) if fam == "wg" else HashFormerV3MiniMoE(**cfg)).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=lr_max, betas=(0.9, 0.95), weight_decay=0.01, fused=True)

    is_hf = (fam == "hf_mini")
    is_nib = (getattr(model, "head_type", "full256") == "nibble")
    soft_steps = int(total_steps * 0.60) if is_hf else 0

    # Lock sp65 at 0.65 cleanly after brief ramp? Wait: torch.compile caches Python attributes like `cur_zero_frac`!
    # So ramp in 4 discrete plateaus (0.35 -> 0.45 -> 0.55 -> 0.65) or set exact 0.65 from step 1 if compiled!
    # Setting target_sp=0.65 directly from step 1 with STE avoids ALL dynamo recompiles and gives full-budget sp65 convergence!
    set_weight_sparsity(model, target_sp)

    fn_soft = fn_hard = fn_wg = None
    if use_compile:
        if is_hf:
            class _HFWrap(torch.nn.Module):
                def __init__(self, m, hs): super().__init__(); self.m = m; self.hs = hs
                def forward(self, x, cp, tau, nl, temp):
                    preds, aux, st = self.m(x, copy_precomp=cp, tau=tau, null_thresh=nl, hard_select=self.hs, temp=temp, update_bias=True)
                    return preds, aux, st["chunk32_l1"]
            fn_soft = torch.compile(_HFWrap(model, False))
            fn_hard = torch.compile(_HFWrap(model, True))
        else:
            class _WGWrap(torch.nn.Module):
                def __init__(self, m): super().__init__(); self.m = m
                def forward(self, x, y, cp, temp):
                    preds, aux, st = self.m(x, y, copy_precomp=cp, temp=temp, update_bias=True)
                    return preds, aux, st["chunk32_l1"]
            fn_wg = torch.compile(_WGWrap(model))

    tau_t = torch.tensor(1.0, device="cuda", dtype=torch.float32)
    nl_t = torch.tensor(8.6, device="cuda", dtype=torch.float32)
    temp_t = torch.tensor(1.5, device="cuda", dtype=torch.float32)
    n_blks = len(corp_mm) // 4096
    rng = np.random.default_rng(20261215 + abs(hash(tag)) % 100000)

    print(
        f"\n=== [MoE-V2:{tag}] tier={arm['tier']} | sp={target_sp:.2f} c32_lam={c32_lam} shift_only={cfg.get('shift_only', False)} | "
        f"{total_steps} steps ({total_steps*bs*ga*L/1e6:.0f} MB, bs={bs}, ga={ga}) ===",
        flush=True,
    )

    model.train()
    ema = None
    warmup = min(500, max(1, total_steps // 20))
    for step in range(1, total_steps + 1):
        cur_lr = (lr_max * step / warmup) if step <= warmup else lr_max * (0.06 + 0.94 * 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / max(1, total_steps - warmup))))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        temp_t.fill_(max(0.5, 1.5 - 1.0 * (step / total_steps)))
        if is_hf:
            if step <= soft_steps:
                tau_t.fill_(1.00 - 0.55 * (step / max(1, soft_steps)))
                hs_i = 0
            else:
                tau_t.fill_(0.45 - 0.25 * ((step - soft_steps) / max(1, total_steps - soft_steps)))
                hs_i = 1

        # Smoothly ramp Chunk32 group-L1 after warmup so features form first, then prune chunks cleanly!
        c32_w = c32_lam * min(1.0, max(0.0, (step - warmup) / max(1, total_steps * 0.25)))

        opt.zero_grad(set_to_none=True)
        sl = sa = sc32 = 0.0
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
                        preds, aux, c32_l1 = (fn_soft if hs_i == 0 else fn_hard)(xt, c_pre, tau_t, nl_t, temp_t)
                    else:
                        preds, aux, st = model(xt, copy_precomp=c_pre, tau=tau_t, null_thresh=nl_t, hard_select=(hs_i == 1), temp=temp_t, update_bias=True)
                        c32_l1 = st["chunk32_l1"]
                    ce = F.cross_entropy(preds.float().reshape(-1, 256), yt.reshape(-1))
                else:
                    if use_compile:
                        preds, aux, c32_l1 = fn_wg(xt, yt, c_pre, temp_t)
                    else:
                        preds, aux, st = model(xt, yt, copy_precomp=c_pre, temp=temp_t, update_bias=True)
                        c32_l1 = st["chunk32_l1"]
                    if is_nib:
                        ce = (
                            F.cross_entropy(preds[0].float().reshape(-1, 16), (yt >> 4).reshape(-1))
                            + F.cross_entropy(preds[1].float().reshape(-1, 16), (yt & 0xF).reshape(-1))
                        )
                    else:
                        ce = F.cross_entropy(preds.float().reshape(-1, 256), yt.reshape(-1))
                loss = (ce + 0.015 * aux + c32_w * c32_l1) / ga
            loss.backward()
            sl += ce.item() / ga
            sa += aux.item() / ga
            sc32 += c32_l1.item() / ga

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        bpb_s = sl / math.log(2.0)
        ema = bpb_s if ema is None else 0.96 * ema + 0.04 * bpb_s

        if step % max(1, total_steps // 10) == 0 or step == total_steps:
            el = time.perf_counter() - t0
            sps = step / max(1e-3, el)
            eta_m = (total_steps - step) / max(1e-3, sps) / 60.0
            print(f"  [{tag:35s}] {step:6d}/{total_steps} | ema={ema:.4f} aux={sa:.2f} c32={sc32:.2f} | {sps:.1f} step/s | ETA {eta_m:.1f}m", flush=True)

    if use_compile:
        del fn_soft, fn_hard, fn_wg
        torch._dynamo.reset()
    gc.collect(); torch.cuda.empty_cache()

    ev = eval_29_suites(model, suites)
    rm = eval_routing_modes_and_selfheal(model, suites, n_blocks=8)
    hw = model.hw_report(ev["act_zeros_pct"], ev["chunk32_zeros_pct"])
    torch.save({"model": model.state_dict(), "arm": arm, "hw": hw}, ckpt_dir / f"{tag}.pt")
    model.export_expert0_w158_npz(npz_dir / f"{tag}_sp65.npz")

    ac = ev["ac_4kb_16blk"]
    el_tot = round(time.perf_counter() - t0, 1)
    print(
        f"==> [{tag}] 1-Pass 4KB AC: Sil={ac['Silesia-12']['mean_bpb']:.4f} Mod={ac['Modern-7']['mean_bpb']:.4f} Orig={ac['Orig-10']['mean_bpb']:.4f} | "
        f"avg3={ac['avg3']:.4f} ({8/ac['avg3']:.2f}x) | 512B={ev['sub_512b']['avg3']:.4f} 128B={ev['sub_128b']['avg3']:.4f}\n"
        f"    Write-argmin: Top1={rm['router_top1_bypass']['avg3']:.4f} | Top2={rm['write_top2_argmin']['avg3']:.4f} | "
        f"Top4={rm['write_top4_argmin']['avg3']:.4f} | Full={rm['write_full_argmin']['avg3']:.4f} | 25%-Dead={rm['selfheal_25pct_dead_avg3']:.4f}\n"
        f"    Signoff (7nm 0.40V LAGS+PG): Read={hw['signoff_7nm_read_nj_b']:.3f} nJ/B (Leak={hw['signoff_7nm_leak_nj_b']:.3f}) | "
        f"3nm={hw['signoff_3nm_est_pj_bit']:.2f} pJ/b | Die={hw['signoff_7nm_die_mm2']:.2f} mm2 | "
        f"w_z={hw['w_zero_pct']} act_z={hw['act_zero_pct']} c32_z={hw['chunk32_zero_pct']} | exp={ev['active_experts']}/{model.n_experts} | {el_tot:.0f}s",
        flush=True,
    )

    row = {
        "tag": tag, "tier": arm["tier"], "family": fam, "cfg": cfg,
        "target_sp": target_sp, "c32_lambda": c32_lam,
        "steps": total_steps, "train_mb": round(total_steps * bs * ga * L / 1e6, 1),
        "hw": hw, "eval": ev, "routing_modes": rm, "elapsed_s": el_tot,
    }
    del model, opt
    gc.collect(); torch.cuda.empty_cache()
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default=str(DATA_DIR / "_corpus_v2_real_2.5gb.bin"))
    ap.add_argument("--arms", default=",".join(a["tag"] for a in V2_ARMS))
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--steps_override", type=int, default=None)
    ap.add_argument("--out_json", default=str(RESULTS_DIR / "moe_v2_signoff_suite_results.json"))
    args = ap.parse_args()

    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True

    corpus_p = Path(args.corpus)
    if not corpus_p.exists():
        corpus_p = DATA_DIR / "_corpus_v2_real_22gb.bin"
    corp_mm = np.memmap(corpus_p, dtype=np.uint8, mode="r")
    suites = collect_29_files()
    ckpt_dir = RESULTS_DIR / "hbm_moe_v2"
    npz_dir = RESULTS_DIR / "hbm_moe_v2_npz"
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
    print(f"GPU: {gpu_name} | corpus={corpus_p.name} ({len(corp_mm)/1e9:.2f} GB) | compile={args.compile} | already_done={sorted(done)}", flush=True)

    for arm in V2_ARMS:
        if arm["tag"] not in wanted or arm["tag"] in done:
            continue
        row = train_arm(arm, corp_mm, suites, args.compile, ckpt_dir, npz_dir, args.steps_override)
        results.append(row)
        out_json.write_text(json.dumps({"gpu": gpu_name, "results": results}, indent=2))
        print(f"Saved incremental v2 signoff scoreboard ({len(results)}/{len(V2_ARMS)}) -> {out_json}", flush=True)

    print("\n=== SIGNOFF-CALIBRATED V2 MoE SUITE COMPLETE ===", flush=True)
    for r in results:
        ac = r["eval"]["ac_4kb_16blk"]; hw = r["hw"]; rm = r["routing_modes"]
        print(
            f"  {r['tag']:36s}: 1pass={ac['avg3']:.3f} | Top2={rm['write_top2_argmin']['avg3']:.3f} | "
            f"Top4={rm['write_top4_argmin']['avg3']:.3f} | Full={rm['write_full_argmin']['avg3']:.3f} | "
            f"7nm={hw['signoff_7nm_read_nj_b']:.3f} nJ/B (3nm={hw['signoff_3nm_est_pj_bit']:.1f} pJ/b) | "
            f"Die={hw['signoff_7nm_die_mm2']:.2f}mm2 | c32_z={hw['chunk32_zero_pct']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
