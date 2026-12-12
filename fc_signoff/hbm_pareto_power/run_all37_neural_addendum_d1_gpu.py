#!/usr/bin/env python3
"""
Matt Addendum Companion: Complete ALL-5-Codec x ALL-37-App live 3D-.spef SDF+ZD neural codec matrix:
  - D1 (d1_gpu_w1_r0_c0, d1_gpu_head_r1_c0) @ 0.70V & 0.50V across ALL 37/37 apps (21 CPU + 16 GPU)
  - D2 (d2_gpu_w2_r0_c2, d2_gpu_head_r0_c0) @ 0.50V across ALL 16/16 GPU kernels
  - D3 (d3_gpu_w1_r4_c1, d3_gpu_head_r5_c0) @ 0.50V across ALL 16/16 GPU kernels
  - D5 (d5_gpu_w1_r0_c4, d5_gpu_head_r4_c2) @ 0.50V across ALL 16/16 GPU kernels
Merges directly into work_all37_hero_power/all37_neural_sdf_vcd_audit.json!
"""
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, "/home/matt/compression/fc_signoff/hbm_pareto_power")
import run_all37_neural_sdf_vcd as base

ADDENDUM_MACROS = [
    {"model": "D1", "wave": "d1", "kind": "matvec", "name": "d1_gpu_w1_r0_c0",   "wdir": "wave2_baked_work", "sdir": "baked_waves1_3/d1", "vec_key": "wg_w1_bitpar_p4_48x96_u60",   "in_w": 192, "out_w": 384, "vks": ("070v", "050v"), "doms": ("CPU", "GPU")},
    {"model": "D1", "wave": "d1", "kind": "head",   "name": "d1_gpu_head_r1_c0", "wdir": "wave2_baked_work", "sdir": "baked_waves1_3/d1", "vec_key": "wg_head_bitpar_p4_96x52_u60", "in_w": 288, "out_w": 312, "vks": ("070v", "050v"), "doms": ("CPU", "GPU")},
    {"model": "D2", "wave": "d2", "kind": "matvec", "name": "d2_gpu_w2_r0_c2",   "wdir": "wave3_baked_work", "sdir": "baked_waves1_3/d2", "vec_key": "wg_w1_bitpar_p4_48x96_u60",   "in_w": 192, "out_w": 384, "vks": ("050v",),        "doms": ("GPU",)},
    {"model": "D2", "wave": "d2", "kind": "head",   "name": "d2_gpu_head_r0_c0", "wdir": "wave3_baked_work", "sdir": "baked_waves1_3/d2", "vec_key": "wg_head_bitpar_p4_96x52_u60", "in_w": 288, "out_w": 312, "vks": ("050v",),        "doms": ("GPU",)},
    {"model": "D3", "wave": "d3", "kind": "matvec", "name": "d3_gpu_w1_r4_c1",   "wdir": "wave4_baked_work", "sdir": "baked_wave4_d3",    "vec_key": "wg_w1_bitpar_p4_48x96_u60",   "in_w": 192, "out_w": 384, "vks": ("050v",),        "doms": ("GPU",)},
    {"model": "D3", "wave": "d3", "kind": "head",   "name": "d3_gpu_head_r5_c0", "wdir": "wave4_baked_work", "sdir": "baked_wave4_d3",    "vec_key": "wg_head_bitpar_p4_96x52_u60", "in_w": 288, "out_w": 312, "vks": ("050v",),        "doms": ("GPU",)},
    {"model": "D5", "wave": "d5", "kind": "matvec", "name": "d5_gpu_w1_r0_c4",   "wdir": "wave5_baked_work", "sdir": "baked_wave5_d5",    "vec_key": "wg_w1_bitpar_p4_48x96_u60",   "in_w": 192, "out_w": 384, "vks": ("050v",),        "doms": ("GPU",)},
    {"model": "D5", "wave": "d5", "kind": "head",   "name": "d5_gpu_head_r4_c2", "wdir": "wave5_baked_work", "sdir": "baked_wave5_d5",    "vec_key": "wg_head_bitpar_p4_96x52_u60", "in_w": 288, "out_w": 312, "vks": ("050v",),        "doms": ("GPU",)},
]


def main():
    t0 = time.time()
    vdata = json.loads((base.WORK / "all37_real_neural_vectors.json").read_text())
    n_vecs, warmup, apps = vdata["meta"]["n_steps"], vdata["meta"]["warmup"], vdata["apps"]
    audit_p = base.WORK / "all37_neural_sdf_vcd_audit.json"
    existing = json.loads(audit_p.read_text())
    results = existing["results"]

    hex_paths = {}
    for app in apps:
        for vk_key in ("wg_w1_bitpar_p4_48x96_u60", "wg_head_bitpar_p4_96x52_u60"):
            hex_paths[(app, vk_key)] = str(base.VECS_DIR / f"{app}__{vk_key}.hex")

    comp_tasks = [(sp, vk, use_sdf, n_vecs) for sp in ADDENDUM_MACROS for vk in sp["vks"] for use_sdf in (True, False)]
    bins = {}
    with ThreadPoolExecutor(max_workers=12) as ex:
        for btag, bp, tclk_ps in ex.map(lambda a: base.compile_sim_bin(*a), comp_tasks):
            bins[btag] = (bp, tclk_ps)

    run_tasks = []
    for sp in ADDENDUM_MACROS:
        mod = sp["name"]
        for vk in sp["vks"]:
            bin_sdf, tclk_ps = bins[f"{mod}__{vk}__sdf"]
            bin_zd, _        = bins[f"{mod}__{vk}__zd"]
            for app, ad in sorted(apps.items()):
                if ad["domain"] not in sp["doms"]:
                    continue
                if kind_exists := results.get(sp["model"], {}).get(vk, {}).get(app, {}).get(sp["kind"]):
                    continue
                run_tasks.append((sp, vk, app, ad["domain"], hex_paths[(app, sp["vec_key"])], bin_sdf, bin_zd, tclk_ps, n_vecs, warmup))

    print(f"[ADDENDUM] Running {len(run_tasks)} live SDF+ZD pairs (D1 all-37 + D2/D3/D5 GPU-16) on 10 cores...", flush=True)
    done = 0
    with ThreadPoolExecutor(max_workers=10) as ex:
        for (model, kind, vk, app), s in ex.map(base.run_one_app, run_tasks):
            results.setdefault(model, {}).setdefault(vk, {}).setdefault(app, {})[kind] = s
            done += 1
            if done % 25 == 0 or done == len(run_tasks):
                print(f"  [{done:3d}/{len(run_tasks)}] {model} {kind:6s} {vk} {app:24s} E_lvt={s['lvt_e_dyn_avg_pj']:6.3f}pJ PAPR={s['papr_lvt']:.2f}x gl={s['diff_glitch_pct']:.1f}%", flush=True)

    for p in base.WORK.glob("sim_bin_*"): p.unlink()
    for p in base.WORK.glob("tb_bin_*"): p.unlink()

    existing["n_pairs"] += len(run_tasks)
    existing["n_vcds_generated"] += len(run_tasks) * 2
    existing["n_cpp_replays"] += len(run_tasks) * 3
    existing["addendum_wall_s"] = round(time.time() - t0, 1)
    existing["results"] = results
    audit_p.write_text(json.dumps(existing, indent=2) + "\n")
    print(f"\n[DONE ADDENDUM] Merged {len(run_tasks)} pairs -> total {existing['n_pairs']} pairs ({existing['n_cpp_replays']} C++17 replays) in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
