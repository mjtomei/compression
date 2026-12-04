#!/usr/bin/env python3
"""Write-Side All-Expert argmin_k Routing + Automatic MoE Defect Self-Healing Demo!

Demonstrates Matt's key HBM insight (write energy >> read energy -> test all N experts on write,
pick k* = argmin_k(compressed_bytes), store log2(N)-bit expert_id in page header, wake ONLY expert k*
on reads with N-1 experts power-gated):
  1. Zero-shot on existing `U2_WG_MoE32_64x128_2Hop_Nib` (32 experts, 9.1% HBM3E, 0.044 mm^2):
     - Static Histogram Router vs Write-Side All-Expert argmin_k (+ raw 8.0 bpb bypass)
     - Catastrophic expert-death sweep: 0, 1, 2, 4, 8, 16 permanently dead experts (0% -> 50% dead!)
  2. Zero-shot on existing `H4_HFV3_Mini1L_MoE8_Stride_100pct` (8 experts, 90.4% HBM3E, 0.091 mm^2):
     - Static Router vs Write-Side argmin_k across 0, 1, 2, 4 permanently dead experts (0% -> 50% dead!)
  3. Routerless Fault-Trained `WG_MoE16_SelfHeal` (16 experts, <=10% HBM3E, 0.024 mm^2):
     - Trained directly for write-side argmin_k + random expert death (0-4 dead experts) + static
       sub-VT row clamping (0-10% dead rows) -> unified low-VDD + wafer-scale self-healing!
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
)
from train_v3_canonical import compute_copy_lru


@torch.inference_mode()
def compute_all_expert_bpb_matrix(model, suites: dict, n_blocks: int = 8) -> dict:
    """Evaluate EVERY expert e in [0..E-1] on every 4KB block of all 29 files once!

    Returns:
      - `bpb_mat`: [N_total_blocks, E] exact per-block bpb (with 4B header + log2(E+1) bits)
      - `router_idx`: [N_total_blocks] expert chosen by the static learned histogram router
      - `suite_slices`: dict mapping suite_name -> list of (file_name, start_blk, end_blk)
    """
    model.eval()
    E = model.n_experts
    is_hf = isinstance(model, HashFormerV3MiniMoE)
    is_nib = (getattr(model, "head_type", "full256") == "nibble")
    hdr_bits = 32 + math.ceil(math.log2(E + 1))  # 4B framing + expert_id (incl. raw bypass)

    all_rows = []
    all_ridx = []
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

                # Static router prediction (if model has a trained router)
                r_idx, _, _ = model.router(xt, temp=1.0, update_bias=False)
                r_idx_np = r_idx.cpu().numpy()

                # Evaluate each expert e in [0..E-1] on all nb blocks!
                mat = np.empty((nb, E), dtype=np.float32)
                for e in range(E):
                    # Temporarily override router to return constant expert e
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

                s0 = len(all_rows)
                for bi in range(nb):
                    all_rows.append(mat[bi])
                    all_ridx.append(int(r_idx_np[bi]))
                suite_map[sname].append((fname, s0, len(all_rows)))

    return {
        "bpb_mat": np.stack(all_rows, axis=0),  # [N_blk, E]
        "router_idx": np.array(all_ridx, dtype=np.int64),
        "suite_map": suite_map,
        "E": E,
    }


def score_selection(bpb_mat: np.ndarray, chosen_bpb: np.ndarray, suite_map: dict) -> dict:
    res = {}
    for sname, flist in suite_map.items():
        fmeans = [float(np.mean(chosen_bpb[s0:s1])) for _, s0, s1 in flist]
        res[sname] = round(float(np.mean(fmeans)), 4)
    res["avg3"] = round(float(np.mean(list(res.values()))), 4)
    return res


def analyze_self_healing(label: str, data: dict, dead_counts: list[int], n_trials: int = 20, has_router: bool = True) -> dict:
    bpb_mat = data["bpb_mat"]  # [N, E]
    r_idx = data["router_idx"]
    suite_map = data["suite_map"]
    E = data["E"]
    N = bpb_mat.shape[0]
    bypass_bpb = 8.0 + (32 + math.ceil(math.log2(E + 1))) / 4096.0

    print(f"\n=== Self-Healing & Write-argmin Analysis [{label}] (E={E} experts, {N} x 4KB blocks) ===", flush=True)
    out = {"E": E, "dead_sweep": {}}

    for n_dead in dead_counts:
        if n_dead >= E:
            continue
        rng = np.random.default_rng(20261208 + n_dead * 31)
        nt = 1 if n_dead == 0 else n_trials
        stat_avg3, argmin_avg3, argmin_byp_avg3 = [], [], []
        stat_s, am_s, amb_s = [], [], []

        for _ in range(nt):
            dead = set(rng.choice(E, size=n_dead, replace=False).tolist()) if n_dead > 0 else set()
            alive = [e for e in range(E) if e not in dead]

            # 1. Static router: if routed to a dead expert -> falls back to raw 8.0 bpb bypass!
            if has_router:
                sb = np.array([bypass_bpb if int(r_idx[i]) in dead else bpb_mat[i, int(r_idx[i])] for i in range(N)])
                sr = score_selection(bpb_mat, sb, suite_map)
                stat_avg3.append(sr["avg3"]); stat_s.append(sr)

            # 2. Write-side argmin over all ALIVE experts (zero router!)
            ab = bpb_mat[:, alive].min(axis=1)
            ar = score_selection(bpb_mat, ab, suite_map)
            argmin_avg3.append(ar["avg3"]); am_s.append(ar)

            # 3. Write-side argmin + Expert-0 raw 8.0 bpb bypass (zero-expansion guarantee!)
            abb = np.minimum(ab, bypass_bpb)
            abr = score_selection(bpb_mat, abb, suite_map)
            argmin_byp_avg3.append(abr["avg3"]); amb_s.append(abr)

        entry = {
            "n_dead": n_dead,
            "dead_pct": round(100.0 * n_dead / E, 1),
            "write_argmin_avg3": round(float(np.mean(argmin_avg3)), 4),
            "write_argmin_worst": round(float(np.max(argmin_avg3)), 4),
            "write_argmin_bypass_avg3": round(float(np.mean(argmin_byp_avg3)), 4),
            "write_argmin_bypass_sil12": round(float(np.mean([r["Silesia-12"] for r in amb_s])), 4),
            "write_argmin_bypass_mod7": round(float(np.mean([r["Modern-7"] for r in amb_s])), 4),
            "write_argmin_bypass_orig10": round(float(np.mean([r["Orig-10"] for r in amb_s])), 4),
        }
        if has_router:
            entry["static_router_avg3"] = round(float(np.mean(stat_avg3)), 4)
            entry["static_router_worst"] = round(float(np.max(stat_avg3)), 4)
        out["dead_sweep"][str(n_dead)] = entry

        r_str = f"static_router={entry['static_router_avg3']:.4f} (worst {entry['static_router_worst']:.4f}) | " if has_router else ""
        print(
            f"  dead={n_dead:2d}/{E:2d} ({entry['dead_pct']:4.1f}%): {r_str}"
            f"write_argmin={entry['write_argmin_avg3']:.4f} | +bypass={entry['write_argmin_bypass_avg3']:.4f} "
            f"[Sil={entry['write_argmin_bypass_sil12']:.3f} Mod={entry['write_argmin_bypass_mod7']:.3f} Orig={entry['write_argmin_bypass_orig10']:.3f}]",
            flush=True,
        )
    return out


def train_routerless_selfheal_moe(
    corp_mm: np.memmap,
    steps: int = 8000,
    n_experts: int = 16,
    bs: int = 64,
    L: int = 512,
    lr_max: float = 3.5e-3,
) -> WireGatherMoE:
    """Train a 16-expert <=10% HBM3E WireGatherMoE DIRECTLY for routerless write-side argmin_k
    + random expert death (0-4 dead experts) + static sub-VT row clamping (0-10% dead rows)!"""
    t0 = time.perf_counter()
    torch.manual_seed(42); np.random.seed(42)
    cfg = dict(n_taps=8, d_nb=8, hidden_dims=(128, 128), n_experts=n_experts, head_type="nibble")
    model = WireGatherMoE(**cfg).cuda()
    # Delete router parameters from optimizer (routerless write-argmin!)
    for p in model.router.parameters():
        p.requires_grad_(False)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr_max, betas=(0.9, 0.95), weight_decay=0.01, fused=True)

    n_blks = len(corp_mm) // 4096
    rng = np.random.default_rng(20261209)
    # Keep track of soft usage for balanced specialization without any router!
    ema_usage = torch.full((n_experts,), 1.0 / n_experts, device="cuda")

    print(
        f"\n=== Training Routerless Self-Healing WG_MoE16_SelfHeal (E={n_experts}, <=10% HBM3E) | {steps} steps ({steps*bs*L/1e6:.0f} MB) ===",
        flush=True,
    )

    model.train()
    ema_bpb = None
    warmup = min(400, steps // 15)
    for step in range(1, steps + 1):
        cur_lr = (lr_max * step / warmup) if step <= warmup else lr_max * (0.06 + 0.94 * 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / max(1, steps - warmup))))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        # Temperature for softmin over experts (anneals 0.25 -> 0.04 so experts cleanly specialize!)
        tau_sm = max(0.04, 0.25 - 0.21 * (step / steps))

        b_sel = rng.integers(0, n_blks, size=bs)
        offs = rng.integers(0, 4096 - L + 1, size=bs)
        offs[: bs // 2] = 0
        raw = np.stack([corp_mm[b * 4096 + o : b * 4096 + o + L] for b, o in zip(b_sel, offs)], axis=0)
        xin = np.empty((bs, L), dtype=np.int64); xin[:, 0] = 256; xin[:, 1:] = raw[:, :-1]
        xt = torch.from_numpy(xin).cuda(non_blocking=True)
        yt = torch.from_numpy(raw.astype(np.int64)).cuda(non_blocking=True)
        c_pre = compute_copy_lru(xt, ngrams=(2, 3, 4, 6), copy_key_bits=9, copy_ways=4)

        # Randomly kill 0..4 experts per batch (simulating wafer-scale dead experts!)
        n_kill = int(rng.integers(0, 5)) if step > 400 else 0
        alive_e = np.sort(rng.choice(n_experts, size=n_experts - n_kill, replace=False)).tolist()

        # Also apply static sub-VT row clamping (p in [0%, 10%]) on 50% of steps!
        row_p = float(rng.uniform(0.0, 0.10)) if (step > 400 and rng.random() < 0.5) else 0.0

        opt.zero_grad(set_to_none=True)
        # Compute shared zero-MAC wire-gather + LUT input ONCE for all experts!
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h = torch.cat([model.nb_emb(model._shift(xt, d - 1, 256)) for d in model.taps], dim=-1)
            x1 = xt.clamp(0, 255)
            x2 = model._shift(xt, 1, 256); x3 = model._shift(xt, 2, 256)
            x4 = model._shift(xt, 3, 256); x8 = model._shift(xt, 7, 256); x16 = model._shift(xt, 15, 256)
            v1, v2, v3, v4, v8, v16 = (xt < 256), (x2 < 256), (x3 < 256), (x4 < 256), (x8 < 256), (x16 < 256)
            bi_idx = torch.where(v1 & v2, ((x1 * 31) ^ (x2.clamp(0, 255) * 7)) & 511, torch.full_like(x1, 512))
            tri_idx = torch.where(v1 & v2 & v3, ((x1 * 37) ^ (x2.clamp(0, 255) * 13) ^ (x3.clamp(0, 255) * 3)) & 511, torch.full_like(x1, 512))
            wd2_idx = torch.where(v2 & v4, (x2.clamp(0, 255) - x4.clamp(0, 255)) & 255, torch.full_like(x1, 256))
            wd4_idx = torch.where(v4 & v8, (x4.clamp(0, 255) - x8.clamp(0, 255)) & 255, torch.full_like(x1, 256))
            wd8_idx = torch.where(v8 & v16, (x8.clamp(0, 255) - x16.clamp(0, 255)) & 255, torch.full_like(x1, 256))
            h_in = model.n_in(h + model.bi_emb(bi_idx) + model.tri_emb(tri_idx) + model.wd2_emb(wd2_idx) + model.wd4_emb(wd4_idx) + model.wd8_emb(wd8_idx))

            # Precompute local & LRU copy candidates ONCE
            y_hi = (yt >> 4).clamp(0, 15)
            y_lo = (yt & 0xF).clamp(0, 15)
            lut_lo_base = model.hi_to_lo_lut((x1 << 4) | y_hi).float()
            loc_cands = [model._shift(xt, d - 1, 0).clamp(0, 255) for d in model.LOCAL_OFFS]
            loc_valids = [(model._shift(xt, d - 1, 256) < 256).float() for d in model.LOCAL_OFFS]
            loc_cands.extend([torch.zeros_like(x1), torch.full_like(x1, 255)])
            loc_valids.extend([torch.ones_like(x1, dtype=torch.float32), torch.ones_like(x1, dtype=torch.float32)])
            for s in (1, 2, 4, 8):
                xs = model._shift(xt, s - 1, 256); x2s = model._shift(xt, 2 * s - 1, 256)
                loc_cands.append((2 * xs.clamp(0, 255) - x2s.clamp(0, 255)) & 255)
                loc_valids.append(((xs < 256) & (x2s < 256)).float())
            lc_byte = torch.stack(loc_cands, dim=-1); lc_val = torch.stack(loc_valids, dim=-1)
            lc_hi, lc_lo = (lc_byte >> 4).clamp(0, 15), (lc_byte & 0xF).clamp(0, 15)
            lc_lo_m = lc_val * (lc_hi == y_hi.unsqueeze(-1)).float()
            c_byte, c_hit = c_pre
            c_hi, c_lo = (c_byte >> 4).clamp(0, 15), (c_byte & 0xF).clamp(0, 15)
            c_lo_m = c_hit * (c_hi == y_hi.unsqueeze(-1)).float()

            # Evaluate a random subset of 6 alive experts (or all alive for fast convergence!)
            # Actually evaluate 6 random alive experts per step -> 3x faster & enforces self-healing!
            eval_e = alive_e if len(alive_e) <= 6 else np.sort(rng.choice(alive_e, size=6, replace=False)).tolist()
            blk_losses = []
            for e in eval_e:
                e_vec = torch.full((bs,), e, dtype=torch.long, device="cuda")
                u = h_in
                for ly, nm in zip(model.layers, model.norms):
                    u_lin = ly(u, e_vec)
                    if row_p > 0.0:
                        rm = (torch.rand(1, 1, u_lin.shape[-1], device="cuda") >= row_p).to(u_lin.dtype)
                        u_lin = u_lin * rm
                    u = nm(F.relu(u_lin).square())
                out = model.head(u, e_vec)
                l_hi = out[..., :16].float()
                l_lo = out[..., 16:32].float() + lut_lo_base + model.hi_lo_scale[e][y_hi].float()
                g_loc = F.softplus(out[..., 32:48].float())
                g_lru = F.softplus(out[..., 48:64].float())
                l_hi = l_hi.scatter_add(-1, lc_hi, g_loc * lc_val)
                l_lo = l_lo.scatter_add(-1, lc_lo, g_loc * lc_lo_m)
                l_hi = l_hi.scatter_add(-1, c_hi, g_lru * c_hit)
                l_lo = l_lo.scatter_add(-1, c_lo, g_lru * c_lo_m)
                ce_b = (
                    F.cross_entropy(l_hi.transpose(1, 2), y_hi, reduction="none").mean(dim=1)
                    + F.cross_entropy(l_lo.transpose(1, 2), y_lo, reduction="none").mean(dim=1)
                )
                blk_losses.append(ce_b)

            L_mat = torch.stack(blk_losses, dim=1)  # [B, K]
            # Softmin weights over the K candidate experts -> winner gets strongest gradient!
            # Add tiny usage penalty to prevent single-expert collapse
            u_pen = torch.tensor([ema_usage[e].item() for e in eval_e], device="cuda")
            w_sm = F.softmax((-L_mat.detach() - 0.15 * (u_pen - 1.0 / n_experts)) / tau_sm, dim=1)
            loss = (w_sm * L_mat).sum(dim=1).mean()

            with torch.no_grad():
                best_k = L_mat.argmin(dim=1)
                for ki, e in enumerate(eval_e):
                    frac = float((best_k == ki).float().mean().item())
                    ema_usage[e] = 0.98 * ema_usage[e] + 0.02 * (frac * len(eval_e) / n_experts)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        min_bpb = float(L_mat.min(dim=1).values.mean().item() / math.log(2.0))
        ema_bpb = min_bpb if ema_bpb is None else 0.96 * ema_bpb + 0.04 * min_bpb
        if step % max(1, steps // 8) == 0 or step == steps:
            el = time.perf_counter() - t0
            sps = step / max(1e-3, el)
            print(f"  [WG_MoE16_SelfHeal] {step:5d}/{steps} | min_ema={ema_bpb:.4f} | {sps:.2f} step/s | ETA {(steps-step)/max(1e-3,sps)/60:.1f}m", flush=True)

    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps_train", type=int, default=6000)
    ap.add_argument("--n_blocks", type=int, default=8)
    ap.add_argument("--out_json", default=str(RESULTS_DIR / "moe_write_argmin_selfheal_results.json"))
    args = ap.parse_args()

    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True

    suites = collect_29_files()
    out_all = {"gpu": torch.cuda.get_device_name(0), "n_blocks_4k": args.n_blocks, "models": {}}
    out_path = Path(args.out_json)

    # 1. Existing U2_WG_MoE32_64x128_2Hop_Nib (32 experts, 9.1% HBM3E, 0.044 mm^2)
    ck_u2 = torch.load(RESULTS_DIR / "hbm_moe_universal/U2_WG_MoE32_64x128_2Hop_Nib.pt", map_location="cuda", weights_only=False)
    m_u2 = WireGatherMoE(**ck_u2["arm"]["cfg"]).cuda()
    m_u2.load_state_dict(ck_u2["model"])
    d_u2 = compute_all_expert_bpb_matrix(m_u2, suites, n_blocks=args.n_blocks)
    out_all["models"]["U2_WG_MoE32_ZeroShot"] = analyze_self_healing("U2_WG_MoE32 (9.1% HBM3E)", d_u2, [0, 1, 2, 4, 8, 16], has_router=True)
    del m_u2; gc.collect(); torch.cuda.empty_cache()
    out_path.write_text(json.dumps(out_all, indent=2))

    # 2. Existing H4_HFV3_Mini1L_MoE8_Stride_100pct (8 experts, 90.4% HBM3E, 0.091 mm^2)
    ck_h4 = torch.load(RESULTS_DIR / "hbm_moe_universal/H4_HFV3_Mini1L_MoE8_Stride_100pct.pt", map_location="cuda", weights_only=False)
    m_h4 = HashFormerV3MiniMoE(**ck_h4["arm"]["cfg"]).cuda()
    m_h4.load_state_dict(ck_h4["model"])
    d_h4 = compute_all_expert_bpb_matrix(m_h4, suites, n_blocks=args.n_blocks)
    out_all["models"]["H4_HFV3_Mini_MoE8_ZeroShot"] = analyze_self_healing("H4_Mini_MoE8 (90.4% HBM3E)", d_h4, [0, 1, 2, 4], has_router=True)
    del m_h4; gc.collect(); torch.cuda.empty_cache()
    out_path.write_text(json.dumps(out_all, indent=2))

    # 3. Train NEW Routerless Fault-Tolerant WG_MoE16_SelfHeal (<=10% HBM3E, 0.024 mm^2)
    corp_mm = np.memmap(DATA_DIR / "_corpus_v2_real_22gb.bin", dtype=np.uint8, mode="r")
    m_sh = train_routerless_selfheal_moe(corp_mm, steps=args.steps_train, n_experts=16)
    torch.save({"model": m_sh.state_dict()}, RESULTS_DIR / "hbm_moe_universal/WG_MoE16_Routerless_SelfHeal.pt")
    d_sh = compute_all_expert_bpb_matrix(m_sh, suites, n_blocks=args.n_blocks)
    out_all["models"]["WG_MoE16_Routerless_SelfHeal"] = analyze_self_healing("WG_MoE16_SelfHeal (<=10% HBM3E)", d_sh, [0, 1, 2, 4, 8], has_router=False)

    # Also test WG_MoE16_SelfHeal under SIMULTANEOUS sub-VT row clamping (5% & 10% dead rows) + 2 dead experts!
    print("\n--- Combined Low-VDD (5% / 10% dead rows) + 2 Dead Experts on WG_MoE16_SelfHeal ---", flush=True)
    comb = {}
    for row_p in (0.05, 0.10):
        # Permanently clamp row_p of rows on both hidden layers
        orig_sd = {k: v.clone() for k, v in m_sh.state_dict().items()}
        rng = np.random.default_rng(777 + int(row_p * 1000))
        with torch.no_grad():
            for ly in m_sh.layers:
                rm = torch.from_numpy((rng.random((ly.n_experts, ly.out_f, 1)) >= row_p).astype(np.float32)).cuda()
                ly.weight.mul_(rm)
        d_c = compute_all_expert_bpb_matrix(m_sh, suites, n_blocks=args.n_blocks)
        comb[f"row_{int(row_p*100)}pct"] = analyze_self_healing(f"WG_MoE16_SelfHeal + {int(row_p*100)}% dead rows", d_c, [0, 2, 4], has_router=False)
        m_sh.load_state_dict(orig_sd)
    out_all["models"]["WG_MoE16_SelfHeal_Combined_LowV_DeadExp"] = comb
    out_path.write_text(json.dumps(out_all, indent=2))
    print(f"\n=== ALL WRITE-ARGMIN & SELF-HEALING DEMOS COMPLETE -> {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
