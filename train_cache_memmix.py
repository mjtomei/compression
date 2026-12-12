#!/usr/bin/env python3
"""Train Headline Universal + Memory-Workload (14 Real Domains + 6 Disjoint Mem-Workload Categories)
W1.58 x A4 (ReLU^2 + SubLN) Cache-Line Codecs across 64 B, 128 B, and 256 B!"""
import json
from pathlib import Path
import numpy as np
import torch

import train_cache_neural as tcn
from train_cache_phase2_and_nano import train_nano_arm

WORK_DIR = Path.home() / "compression"
MEMMIX_CORPUS = WORK_DIR / "data" / "_cache_univ_plus_mem_256mb.bin"
RESULTS_DIR = WORK_DIR / "results"


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    corpus_u8 = np.fromfile(MEMMIX_CORPUS, dtype=np.uint8)
    eval_npz = np.load(tcn.EVAL_NPZ)
    eval_data = {k: eval_npz[k] for k in eval_npz.files}
    print(f"Loaded Universal+MemMix corpus: {len(corpus_u8)/1e6:.1f} MB | Eval: {len(eval_data)} files", flush=True)

    arms = [
        dict(name="M1_64B_Nano4C_2PMSB16_Mem",   schedule="2P-MSB16",      L=64,  d_nb=12, d_ff=160, nibble_head=False, is_nano=True, steps=4500),
        dict(name="M2_64B_Nano4C_4PWL_Nib_Mem",  schedule="4P-WordLane",   L=64,  d_nb=12, d_ff=128, nibble_head=True,  is_nano=True, steps=4500),
        dict(name="M3_64B_4PWL_500K_2Blk_Mem",   schedule="4P-WordLaneLE", L=64,  d_model=176, d_ff=512, n_blocks=2, n_groups=8, use_lz_copy=True, steps=5000),
        dict(name="M4_64B_8PStr8_500K_2Blk_Mem", schedule="8P-Stride8",    L=64,  d_model=176, d_ff=512, n_blocks=2, n_groups=8, use_lz_copy=True, steps=5500),
        dict(name="M5_256B_8PStr8_500K_2Blk_Mem",schedule="8P-Stride8",    L=256, d_model=144, d_ff=384, n_blocks=2, n_groups=2, use_lz_copy=True, batch_size=128, steps=4000),
    ]

    out_p = RESULTS_DIR / "cache_neural_memmix_results.json"
    res = json.loads(out_p.read_text()) if out_p.exists() else {}
    for arm in arms:
        if arm["name"] in res:
            continue
        if arm.get("is_nano"):
            res[arm["name"]] = train_nano_arm(arm, corpus_u8, eval_data, device, save_ckpt=True)
        else:
            res[arm["name"]] = tcn.train_arm(arm, corpus_u8, eval_data, device, save_ckpt=True)
        out_p.write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
