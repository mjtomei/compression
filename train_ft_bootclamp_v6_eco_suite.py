#!/usr/bin/env python3
"""v6-ECO Variation-Tolerant (`FT_BootClamp`) 4-Arm Training & Lower-Sigma (2.5s / 2.0s / 5% / tile32) Suite!

Directive from `%408` (`FT_BOOTCLAMP_V6_ECO_TRAINING_HANDOFF.md`) combining:
  - Frozen `v6-ECO` physical macro signoff (`copy_gate -92.4%` -> `HFV3 fe_be: 139 -> 36 pJ/B`!)
  - `compression-mc` Suite C variable-sigma OCV curves (`2.5s = 0.62%`, `2.0s = 2.27%`, `0.20V SLVT = 5.0%` clamped rows)
  - Compile-friendly static-across-L `FT_BootClamp` curriculum (`p_row ~ U[0%, 5%]` + `tile32` drop + 20% clean)

4 Arms (same 2.5 GB corpus `_corpus_v2_real_2.5gb.bin`, same 1000-1200 MB budget, 29 real files):
  1. `D5_Dense_HFV3_1L_d384_FT_BootClamp` (E=1, sp65 + C32 -> sub-1 nJ/B Dense `1x` write!)
  2. `H4v3_HFV3_Mini1L_MoE16_ExactNorm_ShiftRescale_FT` (E=16, d=162, Exact RMSNorm + 2^k ShiftRescale, sp45 + C32)
  3. `H4v2_ShiftOnly_MoE16_FT_BootClamp` (E=16, d=162, ShiftNorm + 2^k ShiftRescale, sp65 + C32)
  4. `U5v2_WG_MoE64_FT_BootClamp` (E=64, 64x160 WireGather, sp50 + C32)

Evaluates EVERY arm (plus optional zero-shot clean baseline checkpoints!) across 5 independent permanent
silicon chip seeds per fault point:
  - `clean (0%)` (full 16-blk bit-exact 4KB Binary AC + 512B/128B + router Top-1/Top-2/Top-4/Full argmin)
  - `2.5sigma_0.62pct_rows`, `2.0sigma_2.27pct_rows`, `5.0pct_rows`, `tile32_2`, `tile32_4`
  - Plus `dead_expert = 25%` (for MoE arms) on clean, `2.0sigma`, and `5.0%` rows under 1-pass / Top-4 / Full argmin!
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
    set_ft_bootclamp_eval,
    set_ft_bootclamp_train,
    set_weight_sparsity,
)
from train_moe_v2_signoff_suite import eval_29_suites, eval_routing_modes_and_selfheal
from train_v3_canonical import compute_copy_lru


FT_ARMS = [
    {
        "tag": "D5_Dense_HFV3_1L_d384_FT_BootClamp",
        "family": "hf_mini",
        "cfg": dict(
            d_model=384, n_heads=8, d_ff=1536, n_experts=1,
            key_bits=9, val_bits=16, use_stride_lut=True,
            shift_norm=False, shift_rescale=False,
        ),
        "target_sp": 0.65,
        "c32_lambda": 0.012,
        "ft_row_p_max": 0.055,
        "ft_tile32_prob": 0.25,
        "train_mb": 1200.0,
        "lr": 2.0e-3,
        "bs": 32,
        "ga": 2,
        "clean_baseline_ckpt": "D5_Dense_HFV3_1L_d384_2M_sp65_C32.pt",
    },
    {
        "tag": "H4v3_HFV3_Mini1L_MoE16_ExactNorm_ShiftRescale_FT",
        "family": "hf_mini",
        "cfg": dict(
            d_model=162, n_heads=8, d_ff=768, n_experts=16,
            key_bits=9, val_bits=16, use_stride_lut=True,
            shift_norm=False, shift_rescale=True,
        ),
        "target_sp": 0.45,
        "c32_lambda": 0.012,
        "ft_row_p_max": 0.055,
        "ft_tile32_prob": 0.25,
        "train_mb": 1200.0,
        "lr": 2.4e-3,
        "bs": 32,
        "ga": 2,
        "clean_baseline_ckpt": None,
    },
    {
        "tag": "H4v2_ShiftOnly_MoE16_FT_BootClamp",
        "family": "hf_mini",
        "cfg": dict(
            d_model=162, n_heads=8, d_ff=768, n_experts=16,
            key_bits=9, val_bits=16, use_stride_lut=True,
            shift_norm=True, shift_rescale=True,
        ),
        "target_sp": 0.65,
        "c32_lambda": 0.012,
        "ft_row_p_max": 0.055,
        "ft_tile32_prob": 0.25,
        "train_mb": 1200.0,
        "lr": 2.4e-3,
        "bs": 32,
        "ga": 2,
        "clean_baseline_ckpt": "H4v2_ShiftOnly_MoE16_d162_sp65_C32.pt",
    },
    {
        "tag": "U5v2_WG_MoE64_FT_BootClamp",
        "family": "wg",
        "cfg": dict(
            n_taps=8, d_nb=8, hidden_dims=(160, 160), n_experts=64,
            head_type="nibble", shift_norm=False, shift_rescale=False,
        ),
        "target_sp": 0.50,
        "c32_lambda": 0.015,
        "ft_row_p_max": 0.055,
        "ft_tile32_prob": 0.20,
        "train_mb": 1000.0,
        "lr": 3.4e-3,
        "bs": 64,
        "ga": 1,
        "clean_baseline_ckpt": "U5v2_WG_MoE64_64x160_2Hop_sp65_C32.pt",
    },
]


FAULT_POINTS = [
    ("clean_0pct", "clean", 0.0, 1),
    ("sigma2p5_0p62pct_rows", "row_clamp", 0.0062, 5),
    ("sigma2p0_2p27pct_rows", "row_clamp", 0.0227, 5),
    ("rows_5p0pct", "row_clamp", 0.0500, 5),
    ("tile32_2", "tile32_clamp", 2.0, 5),
    ("tile32_4", "tile32_clamp", 4.0, 5),
]


def _build_model(arm: dict):
    if arm["family"] == "wg":
        return WireGatherMoE(**arm["cfg"]).cuda()
    return HashFormerV3MiniMoE(**arm["cfg"]).cuda()


@torch.inference_mode()
def precompute_29_eval_cache(suites: dict, n_blocks: int = 4, copy_key_bits: int = 9, copy_ways: int = 4) -> dict:
    """Preload all 29 files (n_blocks x 4KB each) + LRU copy tensors ONCE for super-fast 25-chip sweeps!"""
    items = []
    suite_map = {s: [] for s in suites}
    blk_cursor = 0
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
            c_pre = compute_copy_lru(xt, ngrams=(2, 3, 4, 6), copy_key_bits=copy_key_bits, copy_ways=copy_ways)
            items.append((sname, fname, nb, xt, yt, c_pre))
            suite_map[sname].append((fname, blk_cursor, blk_cursor + nb))
            blk_cursor += nb
    return {"items": items, "suite_map": suite_map, "n_total_blocks": blk_cursor}


@torch.inference_mode()
def eval_one_chip_map(model, cache: dict) -> dict:
    """Evaluate the currently-installed permanent static fault map across all 29 files & all E experts."""
    model.eval()
    E = model.n_experts
    is_hf = isinstance(model, HashFormerV3MiniMoE)
    is_nib = (getattr(model, "head_type", "full256") == "nibble")
    hdr_bits = 32 + math.ceil(math.log2(E + 1)) if E > 1 else 32
    bypass_bpb = 8.0 + hdr_bits / 4096.0
    suite_map = cache["suite_map"]

    all_rows = []
    all_logits = []
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for sname, fname, nb, xt, yt, c_pre in cache["items"]:
            if E > 1:
                r_logits = model.router.net(model.router.extract_features(xt)).float() + model.router.exp_bias.unsqueeze(0)
                r_logits_np = r_logits.cpu().numpy()
            else:
                r_logits_np = np.zeros((nb, 1), dtype=np.float32)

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
                    ce_hi = F.cross_entropy(lhi.float().transpose(1, 2), (yt >> 4), reduction="none").mean(dim=1)
                    ce_lo = F.cross_entropy(llo.float().transpose(1, 2), (yt & 0xF), reduction="none").mean(dim=1)
                    ce_blk = (ce_hi + ce_lo).cpu().numpy()
                else:
                    ce_blk = F.cross_entropy(preds.float().transpose(1, 2), yt, reduction="none").mean(dim=1).cpu().numpy()
                mat[:, e] = ce_blk / math.log(2.0) + hdr_bits / 4096.0
            for bi in range(nb):
                all_rows.append(mat[bi])
                all_logits.append(r_logits_np[bi])

    M = np.stack(all_rows, axis=0)  # [N, E]
    L_r = np.stack(all_logits, axis=0)  # [N, E]
    N = M.shape[0]

    def _score(vec: np.ndarray) -> dict:
        out = {}
        for sname, flist in suite_map.items():
            out[sname] = round(float(np.mean([float(np.mean(vec[s0:s1])) for _, s0, s1 in flist])), 4)
        out["avg3"] = round(float(np.mean(list(out.values()))), 4)
        return out

    # 1-pass router (+ raw 8.0 bypass so bad chips never expand!)
    top1_idx = L_r.argmax(axis=1)
    v_1p_raw = M[np.arange(N), top1_idx]
    v_1p_byp = np.minimum(v_1p_raw, bypass_bpb)
    res = {
        "one_pass_raw": _score(v_1p_raw),
        "one_pass_bypass": _score(v_1p_byp),
    }

    if E > 1:
        # Top-4 router-filtered write-argmin + bypass
        k4 = min(4, E)
        t4_idx = np.argpartition(-L_r, k4 - 1, axis=1)[:, :k4]
        v_t4 = np.minimum(np.take_along_axis(M, t4_idx, axis=1).min(axis=1), bypass_bpb)
        # Full E-expert write-argmin + bypass
        v_full = np.minimum(M.min(axis=1), bypass_bpb)
        res["top4_argmin"] = _score(v_t4)
        res["full_argmin"] = _score(v_full)

        # Simultaneous 25% dead experts (20 random expert-death trials on this physical chip!)
        n_dead = max(1, E // 4)
        rng = np.random.default_rng(20261215 + E * 7)
        d25_1p, d25_t4, d25_full = [], [], []
        for _ in range(20):
            dead = set(rng.choice(E, size=n_dead, replace=False).tolist())
            alive = [e for e in range(E) if e not in dead]
            alive_mask = np.array([e not in dead for e in range(E)], dtype=bool)
            # 1-pass with dead-expert-aware router mask (boot BIST masks dead experts in router!)
            L_masked = np.where(alive_mask[None, :], L_r, -1e9)
            a_top1 = L_masked.argmax(axis=1)
            d25_1p.append(_score(np.minimum(M[np.arange(N), a_top1], bypass_bpb))["avg3"])
            # Top-4 alive router-filtered argmin
            k4_a = min(4, len(alive))
            a_t4 = np.argpartition(-L_masked, k4_a - 1, axis=1)[:, :k4_a]
            d25_t4.append(_score(np.minimum(np.take_along_axis(M, a_t4, axis=1).min(axis=1), bypass_bpb))["avg3"])
            # Full alive argmin
            d25_full.append(_score(np.minimum(M[:, alive].min(axis=1), bypass_bpb))["avg3"])
        res["dead25_1pass_avg3"] = round(float(np.mean(d25_1p)), 4)
        res["dead25_top4_avg3"] = round(float(np.mean(d25_t4)), 4)
        res["dead25_full_avg3"] = round(float(np.mean(d25_full)), 4)
        res["dead25_full_worst"] = round(float(np.max(d25_full)), 4)
    return res


def eval_fault_grid(tag: str, model, cache: dict) -> dict:
    """Run the full 6-point variation-tolerant fault grid (5 random permanent chips per fault point)."""
    t0 = time.perf_counter()
    E = model.n_experts
    set_ft_bootclamp_train(model, enabled=False)
    grid = {}
    print(f"\n--- Fault-Grid Eval [{tag}] (E={E}, 29 files x {cache['n_total_blocks']} 4KB blks) ---", flush=True)
    for pt_idx, (pt_name, ftype, sev, n_seeds) in enumerate(FAULT_POINTS):
        per_seed = []
        clamped_pcts = []
        for s_i in range(n_seeds):
            seed = 10000 * (pt_idx + 1) + 101 * (s_i + 1)
            info = set_ft_bootclamp_eval(model, ftype, sev, seed=seed, device="cuda")
            clamped_pcts.append(info["clamped_rows_pct"])
            r = eval_one_chip_map(model, cache)
            per_seed.append(r)

        def _agg(key: str, sub: str = "avg3"):
            vals = [x[key][sub] if sub else x[key] for x in per_seed]
            return {
                "mean": round(float(np.mean(vals)), 4),
                "std": round(float(np.std(vals)), 4),
                "worst": round(float(np.max(vals)), 4),
                "best": round(float(np.min(vals)), 4),
            }

        entry = {
            "fault_type": ftype,
            "severity": sev,
            "n_seeds": n_seeds,
            "mean_clamped_rows_pct": round(float(np.mean(clamped_pcts)), 3),
            "one_pass_raw": _agg("one_pass_raw", "avg3"),
            "one_pass_bypass": _agg("one_pass_bypass", "avg3"),
            "one_pass_suites": {
                sn: round(float(np.mean([x["one_pass_bypass"][sn] for x in per_seed])), 4)
                for sn in ("Silesia-12", "Modern-7", "Orig-10")
            },
        }
        if E > 1:
            entry["top4_argmin"] = _agg("top4_argmin", "avg3")
            entry["full_argmin"] = _agg("full_argmin", "avg3")
            entry["full_argmin_suites"] = {
                sn: round(float(np.mean([x["full_argmin"][sn] for x in per_seed])), 4)
                for sn in ("Silesia-12", "Modern-7", "Orig-10")
            }
            entry["dead25_1pass"] = _agg("dead25_1pass_avg3", "")
            entry["dead25_top4"] = _agg("dead25_top4_avg3", "")
            entry["dead25_full"] = _agg("dead25_full_avg3", "")
            print(
                f"  {pt_name:24s} (clamp={entry['mean_clamped_rows_pct']:5.2f}%): "
                f"1p={entry['one_pass_bypass']['mean']:.4f}±{entry['one_pass_bypass']['std']:.4f} (w={entry['one_pass_bypass']['worst']:.4f}) | "
                f"t4={entry['top4_argmin']['mean']:.4f} | "
                f"full={entry['full_argmin']['mean']:.4f}±{entry['full_argmin']['std']:.4f} (w={entry['full_argmin']['worst']:.4f}) | "
                f"d25_full={entry['dead25_full']['mean']:.4f}",
                flush=True,
            )
        else:
            print(
                f"  {pt_name:24s} (clamp={entry['mean_clamped_rows_pct']:5.2f}%): "
                f"Dense={entry['one_pass_bypass']['mean']:.4f}±{entry['one_pass_bypass']['std']:.4f} "
                f"(worst={entry['one_pass_bypass']['worst']:.4f}) "
                f"[Sil={entry['one_pass_suites']['Silesia-12']:.3f} Mod={entry['one_pass_suites']['Modern-7']:.3f} Orig={entry['one_pass_suites']['Orig-10']:.3f}]",
                flush=True,
            )
        grid[pt_name] = entry

    set_ft_bootclamp_eval(model, "clean", 0.0)
    print(f"--- Fault-Grid Eval [{tag}] finished in {time.perf_counter() - t0:.1f}s ---", flush=True)
    return grid


def train_ft_arm(arm: dict, corp_mm: np.memmap, suites: dict, cache: dict, use_compile: bool, ckpt_dir: Path, npz_dir: Path, steps_override: int | None = None) -> dict:
    t0 = time.perf_counter()
    tag = arm["tag"]
    cfg = arm["cfg"]
    fam = arm["family"]
    bs, ga = arm["bs"], arm["ga"]
    L = 512
    bytes_per_step = bs * ga * L
    steps = steps_override if steps_override else int(round(arm["train_mb"] * 1e6 / bytes_per_step))
    lr_max = arm["lr"]
    target_sp = arm["target_sp"]
    c32_lam = arm["c32_lambda"]

    torch.manual_seed(42)
    np.random.seed(42)
    model = _build_model(arm)

    # Set constant compile-friendly FT_BootClamp flags BEFORE torch.compile!
    set_weight_sparsity(model, target_sp)
    set_ft_bootclamp_train(
        model,
        enabled=True,
        row_p_max=arm["ft_row_p_max"],
        tile32_prob=arm["ft_tile32_prob"],
        clean_prob=0.20,
        include_head=False,
    )
    is_hf = (fam == "hf_mini")
    upd_bias = (cfg["n_experts"] > 1)
    fn_soft = fn_hard = fn_wg = None
    if use_compile:
        if is_hf:
            class _HFWrap(torch.nn.Module):
                def __init__(self, m, hs, ub): super().__init__(); self.m = m; self.hs = hs; self.ub = ub
                def forward(self, x, cp, tau, nl, temp):
                    preds, aux, st = self.m(x, copy_precomp=cp, tau=tau, null_thresh=nl, hard_select=self.hs, temp=temp, update_bias=self.ub, collect_stats=False)
                    return preds, aux, st["chunk32_l1"]
            fn_soft = torch.compile(_HFWrap(model, False, upd_bias))
            fn_hard = torch.compile(_HFWrap(model, True, upd_bias))
        else:
            class _WGWrap(torch.nn.Module):
                def __init__(self, m, ub): super().__init__(); self.m = m; self.ub = ub
                def forward(self, x, y, cp, temp):
                    preds, aux, st = self.m(x, y, copy_precomp=cp, temp=temp, update_bias=self.ub, collect_stats=False)
                    return preds, aux, st["chunk32_l1"]
            fn_wg = torch.compile(_WGWrap(model, upd_bias))
    opt = torch.optim.AdamW(model.parameters(), lr=lr_max, betas=(0.9, 0.95), weight_decay=0.01, fused=True)
    tau_t = torch.tensor(0.70, device="cuda", dtype=torch.float32)
    nl_t = torch.tensor(6.5, device="cuda", dtype=torch.float32)
    temp_t = torch.tensor(1.35, device="cuda", dtype=torch.float32)

    n_blks = len(corp_mm) // 4096
    rng = np.random.default_rng(20261215 + abs(hash(tag)) % 10000)
    warmup = min(500, max(50, steps // 15))
    log_every = max(1, steps // 10)
    is_nib = (cfg.get("head_type", "full256") == "nibble")

    print(
        f"\n=== [FT_BootClamp:{tag}] E={cfg['n_experts']} sp={target_sp:.2f} "
        f"shift_norm={cfg['shift_norm']} shift_rs={cfg['shift_rescale']} "
        f"row_p<={arm['ft_row_p_max']:.3f} tile32_p={arm['ft_tile32_prob']:.2f} | "
        f"{steps} steps ({steps*bytes_per_step/1e6:.0f} MB, bs={bs}, ga={ga}) ===",
        flush=True,
    )

    model.train()
    ema = None
    ema_c32 = None
    t_tr = time.perf_counter()

    for step in range(1, steps + 1):
        cur_lr = (
            lr_max * step / warmup
            if step <= warmup
            else lr_max * (0.06 + 0.94 * 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / max(1, steps - warmup))))
        )
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        temp_t.fill_(max(0.50, 1.35 - 0.85 * (step / steps)))
        tau_t.fill_(max(0.18, 0.70 - 0.52 * (step / steps)))
        nl_t.fill_(6.5 + 2.3 * min(1.0, step / max(1, steps * 0.6)))
        hard_sel = step > int(steps * 0.55)
        # Smooth ramp on Chunk32 Group-L1
        cur_c32_lam = c32_lam * min(1.0, max(0.0, (step - warmup) / max(1, steps * 0.35)))

        opt.zero_grad(set_to_none=True)
        step_ce = 0.0
        step_c32 = 0.0
        for _ in range(ga):
            b_sel = rng.integers(0, n_blks, size=bs)
            offs = rng.integers(0, 4096 - L + 1, size=bs)
            offs[: bs // 2] = 0
            raw = np.stack([corp_mm[b * 4096 + o : b * 4096 + o + L] for b, o in zip(b_sel, offs)], axis=0)
            xin = np.empty((bs, L), dtype=np.int64)
            xin[:, 0] = 256
            xin[:, 1:] = raw[:, :-1]
            xt = torch.from_numpy(xin).cuda(non_blocking=True)
            yt = torch.from_numpy(raw.astype(np.int64)).cuda(non_blocking=True)
            c_pre = compute_copy_lru(xt, ngrams=(2, 3, 4, 6), copy_key_bits=9, copy_ways=4)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                if is_hf:
                    if use_compile:
                        preds, lb_loss, c32_l1 = (fn_hard if hard_sel else fn_soft)(xt, c_pre, tau_t, nl_t, temp_t)
                    else:
                        preds, lb_loss, st = model(
                            xt, copy_precomp=c_pre, tau=tau_t, null_thresh=nl_t,
                            hard_select=hard_sel, temp=temp_t, update_bias=upd_bias, collect_stats=False,
                        )
                        c32_l1 = st["chunk32_l1"]
                else:
                    if use_compile:
                        preds, lb_loss, c32_l1 = fn_wg(xt, yt, c_pre, temp_t)
                    else:
                        preds, lb_loss, st = model(xt, yt, copy_precomp=c_pre, temp=temp_t, update_bias=upd_bias, collect_stats=False)
                        c32_l1 = st["chunk32_l1"]
                if is_nib:
                    ce = (
                        F.cross_entropy(preds[0].float().reshape(-1, 16), (yt >> 4).reshape(-1))
                        + F.cross_entropy(preds[1].float().reshape(-1, 16), (yt & 0xF).reshape(-1))
                    )
                else:
                    ce = F.cross_entropy(preds.float().reshape(-1, 256), yt.reshape(-1))
                loss = (ce + 0.015 * lb_loss + cur_c32_lam * c32_l1) / ga
            loss.backward()
            step_ce += ce.item() / ga
            step_c32 += float(c32_l1.item()) / ga

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        bpb = step_ce / math.log(2.0)
        ema = bpb if ema is None else (0.98 * ema + 0.02 * bpb)
        ema_c32 = step_c32 if ema_c32 is None else (0.98 * ema_c32 + 0.02 * step_c32)
        if step % log_every == 0 or step == steps:
            dt = time.perf_counter() - t_tr
            sps = step / max(dt, 1e-6)
            eta = (steps - step) / max(sps, 1e-6) / 60.0
            print(
                f"  [{tag:48s}] {step:6d}/{steps} | ema={ema:.4f} c32={ema_c32:.2f} | {sps:.1f} step/s | ETA {eta:.1f}m",
                flush=True,
            )

    # Save checkpoint & real W1.58 ternary expert-0 .npz
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    npz_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"tag": tag, "family": fam, "cfg": cfg, "target_sp": target_sp, "state_dict": model.state_dict()}, ckpt_dir / f"{tag}.pt")
    model.export_expert0_w158_npz(npz_dir / f"{tag}_sp{int(round(target_sp*100))}.npz")

    # Clean 16-block bit-exact 4KB Binary AC eval + v6-ECO hw_report()
    set_ft_bootclamp_train(model, enabled=False)
    set_ft_bootclamp_eval(model, "clean", 0.0)
    ev = eval_29_suites(model, suites)
    hw = model.hw_report(ev["act_zeros_pct"], ev["chunk32_zeros_pct"])
    rm = eval_routing_modes_and_selfheal(model, suites, n_blocks=8) if cfg["n_experts"] > 1 else None

    # Full 6-point x 5-seed permanent silicon BootClamp fault grid!
    fault_grid = eval_fault_grid(tag, model, cache)

    el = round(time.perf_counter() - t0, 1)
    a4 = ev["ac_4kb_16blk"]
    sil_b = a4["Silesia-12"]["mean_bpb"] if isinstance(a4["Silesia-12"], dict) else a4["Silesia-12"]
    mod_b = a4["Modern-7"]["mean_bpb"] if isinstance(a4["Modern-7"], dict) else a4["Modern-7"]
    ori_b = a4["Orig-10"]["mean_bpb"] if isinstance(a4["Orig-10"], dict) else a4["Orig-10"]
    print(
        f"==> [{tag}] CLEAN 4KB AC: Sil={sil_b:.4f} Mod={mod_b:.4f} Orig={ori_b:.4f} | "
        f"avg3={a4['avg3']:.4f} ({8.0/a4['avg3']:.2f}x) | "
        f"v6-ECO 4.8s={hw['v6_eco_4p8s_040v_adj_pj_b']:.1f} -> 2.0s MEP={hw['v6_eco_2p0s_mep_adj_pj_b']:.1f} pJ/B "
        f"({hw['v6_eco_2p0s_3nm_pj_bit']:.2f} pJ/b@3nm) | Die={hw['signoff_7nm_die_mm2']:.2f}mm2 | {el}s",
        flush=True,
    )

    del model, fn_soft, fn_hard, fn_wg, opt
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "tag": tag,
        "family": fam,
        "cfg": cfg,
        "target_sp": target_sp,
        "c32_lambda": c32_lam,
        "ft_row_p_max": arm["ft_row_p_max"],
        "ft_tile32_prob": arm["ft_tile32_prob"],
        "steps": steps,
        "train_mb": round(steps * bytes_per_step / 1e6, 1),
        "hw_v6_eco": hw,
        "eval_clean_ac": ev,
        "routing_modes_clean_8blk": rm,
        "fault_grid": fault_grid,
        "elapsed_s": el,
    }


def eval_clean_baselines(suites: dict, cache: dict, ckpt_dir_v2: Path) -> list[dict]:
    """Evaluate existing clean-trained v2 checkpoints zero-shot on the EXACT same 6-point x 5-seed fault grid!"""
    out = []
    for arm in FT_ARMS:
        ck_name = arm.get("clean_baseline_ckpt")
        if not ck_name:
            continue
        ck_p = ckpt_dir_v2 / ck_name
        if not ck_p.exists():
            print(f"[WARN] Clean baseline checkpoint missing: {ck_p}", flush=True)
            continue
        ck = torch.load(ck_p, map_location="cuda", weights_only=False)
        cfg = dict(ck["cfg"])
        # Ensure shift_norm / shift_rescale keys present cleanly
        if "shift_only" in cfg:
            cfg.setdefault("shift_norm", cfg["shift_only"])
            cfg.setdefault("shift_rescale", cfg["shift_only"])
        model = (WireGatherMoE(**cfg) if ck["family"] == "wg" else HashFormerV3MiniMoE(**cfg)).cuda()
        model.load_state_dict(ck["state_dict"], strict=True)
        set_weight_sparsity(model, float(ck.get("target_sp", 0.65)))
        btag = f"ZERO_SHOT_CLEAN_{ck['tag']}"
        grid = eval_fault_grid(btag, model, cache)
        out.append({
            "tag": btag,
            "source_ckpt": ck_name,
            "paired_ft_arm": arm["tag"],
            "n_experts": cfg["n_experts"],
            "fault_grid": grid,
        })
        del model
        gc.collect()
        torch.cuda.empty_cache()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", type=str, default="", help="Comma-separated arm tags (or substrings) to run")
    ap.add_argument("--compile", action="store_true", help="Enable torch.compile")
    ap.add_argument("--steps", type=int, default=None, help="Override steps (smoke test)")
    ap.add_argument("--out", type=str, default="", help="Custom output JSON path (for multi-GPU sharding)")
    ap.add_argument("--eval-clean-baselines", action="store_true", help="Also eval existing clean v2 ckpts zero-shot on fault grid")
    ap.add_argument("--eval-saved-arms", type=str, default="", help="Comma-separated FT arm tags to load from results/hbm_moe_v6_ft/<tag>.pt and eval without retraining")
    ap.add_argument("--merge", type=str, default="", help="Comma-separated shard JSONs to merge into final suite JSON")
    args = ap.parse_args()

    final_out = RESULTS_DIR / "ft_bootclamp_v6_eco_suite_results.json"
    if args.merge:
        merged_arms = {}
        merged_baselines = {}
        gpus = []
        for p_str in [s.strip() for s in args.merge.split(",") if s.strip()]:
            d = json.loads(Path(p_str).read_text())
            if d.get("gpu") and d["gpu"] not in gpus:
                gpus.append(d["gpu"])
            for r in d.get("ft_arms", []):
                merged_arms[r["tag"]] = r
            for b in d.get("zero_shot_clean_baselines", []):
                merged_baselines[b["tag"]] = b
        order = [a["tag"] for a in FT_ARMS]
        ordered_arms = [merged_arms[t] for t in order if t in merged_arms]
        for t, r in merged_arms.items():
            if t not in order:
                ordered_arms.append(r)
        payload = {
            "schema_version": "ft_bootclamp_v6_eco_1.0",
            "gpus": gpus,
            "ft_arms": ordered_arms,
            "zero_shot_clean_baselines": list(merged_baselines.values()),
        }
        final_out.write_text(json.dumps(payload, indent=2))
        print(f"MERGED {len(ordered_arms)} FT arms + {len(merged_baselines)} zero-shot baselines -> {final_out}", flush=True)
        return

    out_path = Path(args.out) if args.out else final_out
    ckpt_dir = RESULTS_DIR / "hbm_moe_v6_ft"
    npz_dir = RESULTS_DIR / "hbm_moe_v6_ft_npz"
    corp_path = DATA_DIR / "_corpus_v2_real_2.5gb.bin"
    if not corp_path.exists():
        corp_path = DATA_DIR / "_corpus_v2_real_22gb.bin"
    corp_mm = np.memmap(corp_path, dtype=np.uint8, mode="r")
    suites = collect_29_files()

    print(f"GPU: {torch.cuda.get_device_name(0)} | corpus={corp_path.name} | compile={args.compile} | out={out_path.name}", flush=True)
    cache = precompute_29_eval_cache(suites, n_blocks=4)
    print(f"Precomputed 29-file fault-eval cache: {cache['n_total_blocks']} x 4KB blocks", flush=True)

    existing_arms = {}
    existing_baselines = []
    if out_path.exists():
        try:
            prev = json.loads(out_path.read_text())
            for r in prev.get("ft_arms", []):
                existing_arms[r["tag"]] = r
            existing_baselines = prev.get("zero_shot_clean_baselines", [])
        except Exception:
            pass

    sel_filters = [s.strip() for s in args.only.split(",") if s.strip()]
    arms_to_run = []
    for arm in FT_ARMS:
        if sel_filters and not any(f in arm["tag"] for f in sel_filters):
            continue
        if arm["tag"] in existing_arms and not args.steps:
            print(f"[SKIP] Already completed {arm['tag']}", flush=True)
            continue
        arms_to_run.append(arm)

    for arm in arms_to_run:
        res = train_ft_arm(arm, corp_mm, suites, cache, args.compile, ckpt_dir, npz_dir, args.steps)
        existing_arms[arm["tag"]] = res
        out_path.write_text(json.dumps({
            "schema_version": "ft_bootclamp_v6_eco_1.0",
            "gpu": torch.cuda.get_device_name(0),
            "ft_arms": list(existing_arms.values()),
            "zero_shot_clean_baselines": existing_baselines,
        }, indent=2))
        print(f"Saved incremental ({len(existing_arms)} arms) -> {out_path}", flush=True)

    if args.eval_saved_arms:
        saved_filters = [s.strip() for s in args.eval_saved_arms.split(",") if s.strip()]
        for arm in FT_ARMS:
            if not any(f in arm["tag"] for f in saved_filters):
                continue
            ck_p = ckpt_dir / f"{arm['tag']}.pt"
            if not ck_p.exists():
                print(f"[WARN] Saved FT ckpt missing: {ck_p}", flush=True)
                continue
            t0 = time.perf_counter()
            ck = torch.load(ck_p, map_location="cuda", weights_only=False)
            model = _build_model(arm)
            model.load_state_dict(ck["state_dict"], strict=True)
            set_weight_sparsity(model, float(arm["target_sp"]))
            set_ft_bootclamp_train(model, enabled=False)
            set_ft_bootclamp_eval(model, "clean", 0.0)
            ev = eval_29_suites(model, suites)
            hw = model.hw_report(ev["act_zeros_pct"], ev["chunk32_zeros_pct"])
            rm = eval_routing_modes_and_selfheal(model, suites, n_blocks=8) if arm["cfg"]["n_experts"] > 1 else None
            fault_grid = eval_fault_grid(arm["tag"], model, cache)
            a4 = ev["ac_4kb_16blk"]
            sil_b = a4["Silesia-12"]["mean_bpb"] if isinstance(a4["Silesia-12"], dict) else a4["Silesia-12"]
            mod_b = a4["Modern-7"]["mean_bpb"] if isinstance(a4["Modern-7"], dict) else a4["Modern-7"]
            ori_b = a4["Orig-10"]["mean_bpb"] if isinstance(a4["Orig-10"], dict) else a4["Orig-10"]
            print(
                f"==> [{arm['tag']}] (EVAL SAVED) CLEAN 4KB AC: Sil={sil_b:.4f} Mod={mod_b:.4f} Orig={ori_b:.4f} | "
                f"avg3={a4['avg3']:.4f} | v6-ECO 4.8s={hw['v6_eco_4p8s_040v_adj_pj_b']:.1f} -> "
                f"2.0s MEP={hw['v6_eco_2p0s_mep_adj_pj_b']:.1f} pJ/B ({hw['v6_eco_2p0s_3nm_pj_bit']:.2f} pJ/b@3nm)",
                flush=True,
            )
            existing_arms[arm["tag"]] = {
                "tag": arm["tag"],
                "family": arm["family"],
                "cfg": arm["cfg"],
                "target_sp": arm["target_sp"],
                "c32_lambda": arm["c32_lambda"],
                "ft_row_p_max": arm["ft_row_p_max"],
                "ft_tile32_prob": arm["ft_tile32_prob"],
                "steps": int(round(arm["train_mb"] * 1e6 / (arm["bs"] * arm["ga"] * 512))),
                "train_mb": arm["train_mb"],
                "hw_v6_eco": hw,
                "eval_clean_ac": ev,
                "routing_modes_clean_8blk": rm,
                "fault_grid": fault_grid,
                "elapsed_s": round(time.perf_counter() - t0, 1),
            }
            out_path.write_text(json.dumps({
                "schema_version": "ft_bootclamp_v6_eco_1.0",
                "gpu": torch.cuda.get_device_name(0),
                "ft_arms": list(existing_arms.values()),
                "zero_shot_clean_baselines": existing_baselines,
            }, indent=2))
            del model
            gc.collect()
            torch.cuda.empty_cache()

    if args.eval_clean_baselines:
        existing_baselines = eval_clean_baselines(suites, cache, RESULTS_DIR / "hbm_moe_v2")
        out_path.write_text(json.dumps({
            "schema_version": "ft_bootclamp_v6_eco_1.0",
            "gpu": torch.cuda.get_device_name(0),
            "ft_arms": list(existing_arms.values()),
            "zero_shot_clean_baselines": existing_baselines,
        }, indent=2))
        print(f"Saved {len(existing_baselines)} zero-shot clean baselines -> {out_path}", flush=True)

    print("\n=== FT_BOOTCLAMP v6-ECO SHARD COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
