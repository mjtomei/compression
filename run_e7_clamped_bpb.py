#!/usr/bin/env python3
"""E7 Closure: Exact Clamped Baked-Weight bpb Impact on #1 U0_K2_1L using Physical Post-SPEF Row Ranking!

Evaluates the exact physical rows ranked slowest by post-route 3D-.spef OpenSTA of
u0_gpu_w1_r0_c0_bootclamp (1/96 = 1.04%, 2/96 = 2.08%, 4/96 = 4.17%, plus 10-seed random controls)
via bit-exact 4 KB Binary Arithmetic Coding on GB10 GPU, AND cross-checks against the exact
GPU-retrained Stage-1 U0_K2_1L 10-seed FT_BootClamp results in results/hbm_phy_7nm_gpu_stage1.json.
"""
import json
import time
from pathlib import Path

import numpy as np
import torch

from delta_ternary_bench import RESULTS_DIR
from hbm_moe_models import collect_29_files, nibble_probs_to_bit_probs, set_ft_bootclamp_eval, set_ft_bootclamp_train, set_weight_sparsity
from run_nand_evo import binary_ac_encode_block
from train_hbm_phy_7nm_gpu_pareto import load_gpu_eval_pages, load_gpu_manifest, strided_indices
from train_hbm_phy_7nm_lean_dense import LeanWireGatherDense
from train_hbm_phy_7nm_u0_vs_u1k2 import compute_copy_lru_k2


@torch.inference_mode()
def eval_u0_on_gpu19(model: LeanWireGatherDense, cached: list, cats: dict) -> dict:
    model.eval()
    r4_wl = {}
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for w, p4, yt4, cp4 in cached:
            tot4 = 0
            for i in range(0, len(p4), 8):
                cp_s = tuple(t[i : i + 8] for t in cp4)
                preds, _ = model(yt4[i : i + 8], copy_precomp=cp_s, collect_stats=False)
                p0_hi = torch.softmax(preds[0].float(), dim=-1).cpu().numpy()
                p0_lo = torch.softmax(preds[1].float(), dim=-1).cpu().numpy()
                p1_hi = torch.softmax(preds[2].float(), dim=-1).cpu().numpy()
                p1_lo = torch.softmax(preds[3].float(), dim=-1).cpu().numpy()
                for bi in range(len(p0_hi)):
                    ph = np.empty((4096, 16), dtype=np.float32); pl = np.empty((4096, 16), dtype=np.float32)
                    ph[0::2], ph[1::2] = p0_hi[bi], p1_hi[bi]
                    pl[0::2], pl[1::2] = p0_lo[bi], p1_lo[bi]
                    bp = nibble_probs_to_bit_probs(ph, pl, p4[i + bi])
                    ac_b, _ = binary_ac_encode_block(p4[i + bi], bp)
                    tot4 += min(ac_b, 4096)
            r4_wl[w] = (tot4 * 8.0 + len(p4) * 32.0) / (len(p4) * 4096.0)
    nc18 = float(np.mean([v for w, v in r4_wl.items() if cats[w] != "gpu_adversarial"]))
    all19 = float(np.mean(list(r4_wl.values())))
    return {"avg18_clean_4kb_bpb": round(nc18, 4), "avg19_all_4kb_bpb": round(all19, 4)}


@torch.inference_mode()
def eval_u0_on_cpu29(model: LeanWireGatherDense, cached29: list) -> dict:
    model.eval()
    by_suite = {}
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for sname, fname, p4, yt4, cp4 in cached29:
            preds, _ = model(yt4, copy_precomp=cp4, collect_stats=False)
            p0_hi = torch.softmax(preds[0].float(), dim=-1).cpu().numpy()
            p0_lo = torch.softmax(preds[1].float(), dim=-1).cpu().numpy()
            p1_hi = torch.softmax(preds[2].float(), dim=-1).cpu().numpy()
            p1_lo = torch.softmax(preds[3].float(), dim=-1).cpu().numpy()
            tot4 = 0
            for bi in range(len(p0_hi)):
                ph = np.empty((4096, 16), dtype=np.float32); pl = np.empty((4096, 16), dtype=np.float32)
                ph[0::2], ph[1::2] = p0_hi[bi], p1_hi[bi]
                pl[0::2], pl[1::2] = p0_lo[bi], p1_lo[bi]
                bp = nibble_probs_to_bit_probs(ph, pl, p4[bi])
                ac_b, _ = binary_ac_encode_block(p4[bi], bp)
                tot4 += min(ac_b, 4096)
            bpb = (tot4 * 8.0 + len(p4) * 32.0) / (len(p4) * 4096.0)
            by_suite.setdefault(sname, []).append(bpb)
    smeans = {s: round(float(np.mean(vs)), 4) for s, vs in sorted(by_suite.items())}
    avg3 = round(float(np.mean(list(smeans.values()))), 4)
    return {"avg3_4kb_bpb": avg3, "by_suite_4kb_bpb": smeans}


def set_exact_row_mask(model: LeanWireGatherDense, clamped_rows: list[int]):
    mask = torch.ones((1, 96), dtype=torch.float32, device="cuda")
    for r in clamped_rows:
        mask[0, int(r)] = 0.0
    model.layers[0].eval_static_mask = mask


def main():
    t0 = time.perf_counter()
    pilot = json.loads((RESULTS_DIR / "b2_bootclamp_pilot.json").read_text())
    slow_rows = [int(r) for r, _ in pilot["slowest_10_rows_070v"]]
    print(f"[E7] Physical post-SPEF slowest rows in u0_gpu_w1_r0_c0_bootclamp: {slow_rows[:6]}", flush=True)

    ckpt_p = RESULTS_DIR / "hbm_phy_7nm_final_pareto_ft_ckpts" / "U0_K2_1L_ExactNorm_1p5KB_FT.pt"
    ck = torch.load(ckpt_p, map_location="cuda", weights_only=False)
    cfg = dict(ck["cfg"])
    model = LeanWireGatherDense(**cfg).cuda()
    model.load_state_dict(ck["state_dict"], strict=True)
    set_weight_sparsity(model, 0.65)
    set_ft_bootclamp_train(model, enabled=False)
    model.eval()

    # Build 29-file CPU/universal eval cache (4x4KB blocks per file -> fast & exact!)
    suites = collect_29_files()
    cached29 = []
    for sname, flist in suites.items():
        for fname, path in flist:
            raw = np.frombuffer(path.read_bytes()[: 4 * 4096], dtype=np.uint8)
            nb = min(len(raw) // 4096, 4)
            if nb == 0: continue
            p4 = raw[: nb * 4096].reshape(nb, 4096)
            yt4 = torch.from_numpy(p4.astype(np.int64)).cuda()
            cp4 = compute_copy_lru_k2(yt4, ngrams=cfg["copy_ngrams"], copy_key_bits=cfg["copy_key_bits"], copy_ways=cfg["copy_ways"])
            cached29.append((sname, fname, p4, yt4, cp4))

    # Build 19-WL GPU HBM eval cache (16x4KB strided pages per WL)
    _, wls, cats = load_gpu_manifest()
    eval4, _ = load_gpu_eval_pages(wls, n_eval_4k=16, n_eval_512_pages=8)
    cached_gpu = []
    for w in wls:
        p4 = eval4[w]
        yt4 = torch.from_numpy(p4.astype(np.int64)).cuda()
        cp4 = compute_copy_lru_k2(yt4, ngrams=cfg["copy_ngrams"], copy_key_bits=cfg["copy_key_bits"], copy_ways=cfg["copy_ways"])
        cached_gpu.append((w, p4, yt4, cp4))

    # 1. Exact physical delay-ranked row clamping (0, 1, 2, 4 slowest physical rows!)
    phys_cases = [
        ("clean_0rows", []),
        ("phys_slowest_1row_1p04pct", slow_rows[:1]),
        ("phys_slowest_2rows_2p08pct", slow_rows[:2]),
        ("phys_slowest_4rows_4p17pct", slow_rows[:4]),
    ]
    phys_results = {}
    base29 = base_gpu = None
    for tag, rows in phys_cases:
        set_exact_row_mask(model, rows)
        r29 = eval_u0_on_cpu29(model, cached29)
        rgpu = eval_u0_on_gpu19(model, cached_gpu, cats)
        if base29 is None:
            base29 = r29["avg3_4kb_bpb"]
            base_gpu = rgpu["avg18_clean_4kb_bpb"]
        phys_results[tag] = {
            "clamped_rows": rows,
            "clamped_pct": round(100.0 * len(rows) / 96.0, 2),
            "cpu29_4kb_bpb": r29["avg3_4kb_bpb"],
            "cpu29_delta_bpb": round(r29["avg3_4kb_bpb"] - base29, 4),
            "cpu29_by_suite": r29["by_suite_4kb_bpb"],
            "gpu19_avg18_4kb_bpb": rgpu["avg18_clean_4kb_bpb"],
            "gpu19_delta_bpb": round(rgpu["avg18_clean_4kb_bpb"] - base_gpu, 4),
        }
        print(
            f"  [E7 {tag:26s}] rows={rows} | CPU29={r29['avg3_4kb_bpb']:.4f} (d={r29['avg3_4kb_bpb']-base29:+.4f}) "
            f"| GPU19={rgpu['avg18_clean_4kb_bpb']:.4f} (d={rgpu['avg18_clean_4kb_bpb']-base_gpu:+.4f})",
            flush=True,
        )

    # 2. 10-seed random k-row control on CPU29 (verifies slowest physical rows have zero extra sensitivity!)
    rand_ctrl = {}
    for k_rows in (1, 2, 4):
        d29s = []
        for s in range(10):
            rng = np.random.default_rng(7000 + k_rows * 100 + s)
            rpick = sorted(rng.choice(96, size=k_rows, replace=False).tolist())
            set_exact_row_mask(model, rpick)
            r29 = eval_u0_on_cpu29(model, cached29)
            d29s.append(r29["avg3_4kb_bpb"] - base29)
        rand_ctrl[f"rand_10seed_{k_rows}rows"] = {
            "k_rows": k_rows, "clamped_pct": round(100.0 * k_rows / 96.0, 2),
            "cpu29_delta_mean_bpb": round(float(np.mean(d29s)), 4),
            "cpu29_delta_std_bpb": round(float(np.std(d29s)), 4),
            "cpu29_delta_max_bpb": round(float(np.max(d29s)), 4),
        }
        print(
            f"  [E7 rand_10seed_{k_rows}rows] CPU29 dMean={np.mean(d29s):+.4f} +/- {np.std(d29s):.4f} (dMax={np.max(d29s):+.4f})",
            flush=True,
        )

    # 3. Also include exact GPU-retrained U0_K2_1L Stage-1 10-seed FT_BootClamp metrics from hbm_phy_7nm_gpu_stage1.json!
    gpu_s1 = json.loads((RESULTS_DIR / "hbm_phy_7nm_gpu_stage1.json").read_text())["models"]["U0_K2_1L"]["ft_bootclamp_10seed"]

    out = {
        "model": "U0_K2_1L_ExactNorm_1p5KB_FT (sp65, 96x48 w1 matching u0_gpu_w1_r0_c0_bootclamp)",
        "physical_slowest_rows_from_spef_sta": pilot["slowest_10_rows_070v"][:6],
        "physical_row_clamp_eval": phys_results,
        "random_10seed_control_cpu29": rand_ctrl,
        "gpu_retrained_u0_stage1_10seed_ref": gpu_s1,
        "wall_s": round(time.perf_counter() - t0, 1),
    }
    out_p = RESULTS_DIR / "e7_u0_bootclamp_bpb.json"
    out_p.write_text(json.dumps(out, indent=2))
    print(f"[DONE] Saved {out_p} in {out['wall_s']}s", flush=True)


if __name__ == "__main__":
    main()
