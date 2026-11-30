#!/usr/bin/env python3
"""Exact 10-Dataset Lossless 4 KB AC Verification for Evolved & SDC-Minimized DWN_Byte_LUT6 Models."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from delta_ternary_bench import RESULTS_DIR, TEST_FILES, extract_lz_only
from dwn_byte_lut6 import eval_byte_dwn_10datasets
from run_dwn_byte_evo import load_bin_into_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bins", nargs="+", required=True, help="Pairs of name:path_to_bin")
    ap.add_argument("--out_json", required=True)
    args = ap.parse_args()

    torch.cuda.set_per_process_memory_fraction(0.28)
    t0 = time.perf_counter()
    test_data = {}
    for name, path in TEST_FILES.items():
        raw = Path(path).read_bytes()[: 65536]
        arr = np.array(np.frombuffer(raw, dtype=np.uint8)[: (len(raw) // 4096) * 4096], copy=True)
        mp, ml = extract_lz_only(arr, block_size=4096)
        test_data[name] = (arr, mp, ml)

    out = {}
    for spec in args.bins:
        label, bpath = spec.split(":", 1)
        model, npz_d = load_bin_into_model(Path(bpath))
        npz_out = RESULTS_DIR / f"{label}_lut6.npz"
        if not npz_out.exists():
            np.savez_compressed(npz_out, **npz_d)
        ver = eval_byte_dwn_10datasets(model, test_data)
        out[label] = ver
        print(
            f"==> [{label:22s}] 10-DS LOSSLESS 4KB AC | active_LUT6={ver['active_lut6']:,} "
            f"({ver['asic_gate_equivalents']/1e3:5.1f} kGE, 7nm={ver['area_total_with_lz_ac_7nm_mm2']:.4f} mm²) | "
            f"all10={ver['mean_ac_bpb_all10']:.4f} (text5={ver['mean_ac_bpb_text5']:.4f}, bin5={ver['mean_ac_bpb_bin5']:.4f}) bpb | "
            f"tog={ver['mean_lut_toggles_per_byte']:.0f}/B | E_tot={ver['total_dyn_with_lz_ac_pj_7nm']:.1f} pJ/B",
            flush=True,
        )
        del model
        torch.cuda.empty_cache()

    Path(args.out_json).write_text(json.dumps({"elapsed_sec": round(time.perf_counter() - t0, 1), "models": out}, indent=2))
    print(f"Saved -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
