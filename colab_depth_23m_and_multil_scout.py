#!/usr/bin/env python3
"""Colab Sweep [2/2]: Depth/Stage Knee (6.7M 1L..4L) + 23M Scout (2L/4L/8L) + Multi-L Block Targeting.

Imports clean primitives from colab_sram_copy_design_space.py (uploaded alongside it).
Evaluates bit-exact O(1) 1-Slot across 5 block sizes (4096 / 2048 / 1024 / 512 / 256 B).
"""
import json
from pathlib import Path
import torch

from colab_sram_copy_design_space import HAS_BF16, AMP_DTYPE, USE_COMPILE, build_corpus, run_arm

RESULTS_PATH = Path("/content/hf_depth23m/colab_depth_23m_and_multil_results.json")


def main():
    import os
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    gpu = torch.cuda.get_device_name(0)
    steps = 1800 if HAS_BF16 else 700
    print(f"GPU: {gpu} | AMP={AMP_DTYPE} | compile={USE_COMPILE} | steps={steps}", flush=True)
    corp, eval_files = build_corpus()

    only_arm = os.environ.get("ONLY_ARM", "").strip()
    results = []
    done_names = set()
    if RESULTS_PATH.exists():
        try:
            prev = json.loads(RESULTS_PATH.read_text())
            results = prev.get("results", [])
            done_names = {r["name"] for r in results}
            print(f"Resuming with {len(done_names)} already-completed arms: {sorted(done_names)}", flush=True)
        except Exception:
            pass

    arms = [
        # Part A: 6.7M Depth / Pipeline-Stage Knee (Tied + Copy4H, Multi-L {256,512,1024})
        ("D1_6.7M_1L_2Stage",  dict(d_model=744, n_layers=1, n_heads=32, d_ff=1680, key_bits=9, val_bits=16, copy_key_bits=11, L_list=[256, 512, 1024])),
        ("D2_6.7M_2L_4Stage",  dict(d_model=528, n_layers=2, n_heads=16, d_ff=1280, key_bits=9, val_bits=16, copy_key_bits=11, L_list=[256, 512, 1024])),
        ("D3_6.7M_3L_6Stage",  dict(d_model=432, n_layers=3, n_heads=12, d_ff=1008, key_bits=9, val_bits=16, copy_key_bits=11, L_list=[256, 512, 1024])),
        ("D4_6.7M_4L_8Stage",  dict(d_model=384, n_layers=4, n_heads=8,  d_ff=864,  key_bits=9, val_bits=16, copy_key_bits=11, L_list=[256, 512, 1024])),

        # Part B: 23M Architecture Scout (Tied + Copy4H, Multi-L {256,512,1024})
        ("M1_23M_2L_4Stage",   dict(d_model=960, n_layers=2, n_heads=32, d_ff=2256, key_bits=9, val_bits=16, copy_key_bits=11, L_list=[256, 512, 1024], lr=1.6e-3)),
        ("M2_23M_4L_8Stage",   dict(d_model=672, n_layers=4, n_heads=16, d_ff=1632, key_bits=9, val_bits=16, copy_key_bits=11, L_list=[256, 512, 1024], lr=1.6e-3)),
        ("M3_23M_8L_16Stage",  dict(d_model=504, n_layers=8, n_heads=12, d_ff=1152, key_bits=9, val_bits=16, copy_key_bits=11, L_list=[256, 512, 1024], lr=1.4e-3)),

        # Part C: Block-Size Targeting Mixes on D2_6.7M_2L_4Stage
        ("L1_Pure_L256",          dict(d_model=528, n_layers=2, n_heads=16, d_ff=1280, key_bits=9, val_bits=16, copy_key_bits=11, L_list=[256])),
        ("L2_Pure_L1024",         dict(d_model=528, n_layers=2, n_heads=16, d_ff=1280, key_bits=9, val_bits=16, copy_key_bits=11, L_list=[1024])),
        ("L3_FullRange_256_2048", dict(d_model=528, n_layers=2, n_heads=16, d_ff=1280, key_bits=9, val_bits=16, copy_key_bits=11, L_list=[256, 512, 1024, 2048])),
        ("L4_ShortBiased_Mix",    dict(d_model=528, n_layers=2, n_heads=16, d_ff=1280, key_bits=9, val_bits=16, copy_key_bits=11, L_list=[256, 256, 512, 1024])),
    ]

    for name, cfg in arms:
        if only_arm and name != only_arm:
            continue
        if name in done_names:
            continue
        r = run_arm(name, cfg, corp, eval_files, steps=steps)
        results.append(r)
        done_names.add(name)
        with open(RESULTS_PATH, "w") as f:
            json.dump({"gpu": gpu, "steps": steps, "results": results}, f, indent=2)

    print("\n=== DEPTH + 23M SCOUT + MULTI-L TARGETING COMPLETE! ===", flush=True)
    for r in results:
        e = r["eval_by_size"]
        print(f"  {r['name']:24s} | ROM={r['hw']['packed_mb']:.2f}MB | 4KB={e['4096']['avg_bpb']:.4f} 2KB={e['2048']['avg_bpb']:.4f} 1KB={e['1024']['avg_bpb']:.4f} 512B={e['512']['avg_bpb']:.4f} 256B={e['256']['avg_bpb']:.4f}", flush=True)


if __name__ == "__main__":
    main()
