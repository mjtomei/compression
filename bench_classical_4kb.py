#!/usr/bin/env python3
"""Exact 4 KB Independent-Block Classical & PAQ/PPMd Baseline Suite on All 10 Held-Out Datasets.

Evaluates the exact same 16 x 4096-byte (64 KB) slices per dataset used by all our neural/DWN models:
  - gzip -9 (DEFLATE)
  - bzip2 -9 (BWT)
  - lzma -9 (raw LZMA2 + 4B hdr, and full xz)
  - brotli -11 (built-in 120 KB static dictionary + context-modeled Huffman)
  - PPMd (order-6 & order-8 statistical context modeling + range coding)
  - zstd -1, zstd -3 (HW-ASIC level), zstd -19 (no dict)
  - zstd -1, zstd -3, zstd -19 + Universal 112 KB Dict (data/zstd_dicts/universal_10domain.dict)
  - zpaq -m5 (Matt Mahoney's PAQ context-mixing family on windows-wsl, if available!)
"""
import bz2
import json
import lzma
import subprocess
import tempfile
import time
import zlib
from pathlib import Path

import brotli
import numpy as np
import pyppmd

from delta_ternary_bench import DATA_DIR, RESULTS_DIR, TEST_FILES

DICT_PATH = DATA_DIR / "zstd_dicts" / "universal_10domain.dict"


def zstd_block_bytes(blk: bytes, level: int, use_dict: bool) -> int:
    cmd = ["zstd", f"-{level}", "--no-check", "-c", "-q"]
    if use_dict:
        cmd.extend(["-D", str(DICT_PATH)])
    r = subprocess.run(cmd, input=blk, capture_output=True, check=True)
    return len(r.stdout)


def bench_codec(blocks_by_ds: dict, fn) -> dict:
    text5 = ["claude_raw_jsonl", "claude_transcript", "agy_raw_jsonl", "source_code", "magnifica_humanitas"]
    bin5 = ["elf_tar", "elf_sqlite3", "sqlite_db", "raw_image_512", "raw_bf16_weights"]
    ds_res = {}
    for name, blks in blocks_by_ds.items():
        tot_b = sum(fn(b) for b in blks)
        ds_res[name] = round(tot_b * 8.0 / (len(blks) * 4096), 4)
    return {
        "mean_all10": round(float(np.mean(list(ds_res.values()))), 4),
        "mean_text5": round(float(np.mean([ds_res[k] for k in text5])), 4),
        "mean_bin5": round(float(np.mean([ds_res[k] for k in bin5])), 4),
        "datasets": ds_res,
    }


def bench_zpaq_wsl(blocks_by_ds: dict, method: str = "5") -> dict | None:
    """Run real zpaq (PAQ context mixer) on all 160 independent 4 KB blocks on windows-wsl in parallel!"""
    text5 = ["claude_raw_jsonl", "claude_transcript", "agy_raw_jsonl", "source_code", "magnifica_humanitas"]
    bin5 = ["elf_tar", "elf_sqlite3", "sqlite_db", "raw_image_512", "raw_bf16_weights"]
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        for name, blks in blocks_by_ds.items():
            for i, b in enumerate(blks):
                (td_p / f"{name}__{i:02d}.bin").write_bytes(b)
        tar_r = subprocess.run(["tar", "-cf", "-", "-C", td, "."], capture_output=True, check=True)
        # Upload tar to windows-wsl and run zpaq in parallel across 16 cores (160 x 4 KB blocks -> ~5 sec!)
        r = subprocess.run(
            ["ssh", "-o", "BatchMode=yes", "-o", "RemoteCommand=none", "-o", "RequestTTY=no",
             "windows-wsl", "wsl -d Ubuntu-24.04 -- bash -s"],
            input=b"set -e\nrm -rf ~/zpaq_bench && mkdir -p ~/zpaq_bench\ntar -xf - -C ~/zpaq_bench\n",
            check=False,
        )
        # Send tar separately cleanly
        subprocess.run(
            ["ssh", "-o", "BatchMode=yes", "-o", "RemoteCommand=none", "-o", "RequestTTY=no",
             "windows-wsl", "wsl -d Ubuntu-24.04 -- bash -c 'rm -rf ~/zpaq_bench && mkdir -p ~/zpaq_bench && tar -xf - -C ~/zpaq_bench'"],
            input=tar_r.stdout, check=True,
        )
        run_sh = f"""
set -e
cd ~/zpaq_bench
ls *.bin | xargs -P 16 -I {{}} bash -c 'f="{{}}"; zpaq a "${{f}}.zpaq" "$f" -m{method} >/dev/null 2>&1; sz=$(stat -c%s "${{f}}.zpaq"); echo "$f $sz"'
"""
        out = subprocess.run(
            ["ssh", "-o", "BatchMode=yes", "-o", "RemoteCommand=none", "-o", "RequestTTY=no",
             "windows-wsl", "wsl -d Ubuntu-24.04 -- bash -s"],
            input=run_sh, capture_output=True, text=True, check=True,
        ).stdout
    sums = {k: 0 for k in blocks_by_ds}
    cnts = {k: 0 for k in blocks_by_ds}
    for line in out.splitlines():
        parts = line.strip().split()
        if len(parts) != 2:
            continue
        fn, sz = parts[0], int(parts[1])
        ds = fn.split("__")[0]
        if ds in sums:
            sums[ds] += sz
            cnts[ds] += 1
    ds_res = {k: round(sums[k] * 8.0 / (cnts[k] * 4096), 4) for k in blocks_by_ds if cnts[k] > 0}
    return {
        "mean_all10": round(float(np.mean(list(ds_res.values()))), 4),
        "mean_text5": round(float(np.mean([ds_res[k] for k in text5])), 4),
        "mean_bin5": round(float(np.mean([ds_res[k] for k in bin5])), 4),
        "datasets": ds_res,
    }


def main():
    t0 = time.perf_counter()
    blocks_by_ds = {}
    for name, path in TEST_FILES.items():
        raw = Path(path).read_bytes()[:65536]
        nb = min(len(raw) // 4096, 16)
        blocks_by_ds[name] = [raw[i * 4096 : (i + 1) * 4096] for i in range(nb)]

    codecs = [
        ("gzip -9 (raw+4B)",          lambda b: len(zlib.compress(b, 9)) + 4),
        ("bzip2 -9",                  lambda b: len(bz2.compress(b, 9))),
        ("lzma -9 (raw+4B)",          lambda b: len(lzma.compress(b, format=lzma.FORMAT_RAW, filters=[{"id": lzma.FILTER_LZMA2, "preset": 9}])) + 4),
        ("PPMd (order-6, raw+4B)",    lambda b: len(pyppmd.compress(b, max_order=6, mem_size=1 << 20)) + 4),
        ("PPMd (order-8, raw+4B)",    lambda b: len(pyppmd.compress(b, max_order=8, mem_size=1 << 20)) + 4),
        ("Brotli -11 (120K built-in)",lambda b: len(brotli.compress(b, quality=11))),
        ("zstd -1 (no dict)",         lambda b: zstd_block_bytes(b, 1, False)),
        ("zstd -3 (HW-ASIC, no dict)",lambda b: zstd_block_bytes(b, 3, False)),
        ("zstd -19 (no dict)",        lambda b: zstd_block_bytes(b, 19, False)),
        ("zstd -1 + Univ 112K Dict",  lambda b: zstd_block_bytes(b, 1, True)),
        ("zstd -3 + Univ 112K Dict",  lambda b: zstd_block_bytes(b, 3, True)),
        ("zstd -19 + Univ 112K Dict", lambda b: zstd_block_bytes(b, 19, True)),
    ]

    results = {}
    print("=== Exact 4 KB Independent-Block Classical & Context-Mixing Baselines (10 Datasets x 16 Blocks) ===")
    print(f"{'Compressor':28s} | {'all10':>7s} | {'text5':>7s} | {'bin5':>7s} | {'image':>6s} | {'bf16':>6s} | {'code':>6s} | {'elf':>6s}")
    print("-" * 92)
    for label, fn in codecs:
        r = bench_codec(blocks_by_ds, fn)
        results[label] = r
        ds = r["datasets"]
        print(f"{label:28s} | {r['mean_all10']:7.4f} | {r['mean_text5']:7.4f} | {r['mean_bin5']:7.4f} | "
              f"{ds['raw_image_512']:6.3f} | {ds['raw_bf16_weights']:6.3f} | {ds['source_code']:6.3f} | {ds['elf_tar']:6.3f}", flush=True)

    # Also test real ZPAQ (PAQ context-mixing family!) on windows-wsl
    try:
        for m in ("2", "5"):
            lbl = f"ZPAQ -m{m} (PAQ mixer)"
            r = bench_zpaq_wsl(blocks_by_ds, method=m)
            results[lbl] = r
            ds = r["datasets"]
            print(f"{lbl:28s} | {r['mean_all10']:7.4f} | {r['mean_text5']:7.4f} | {r['mean_bin5']:7.4f} | "
                  f"{ds['raw_image_512']:6.3f} | {ds['raw_bf16_weights']:6.3f} | {ds['source_code']:6.3f} | {ds['elf_tar']:6.3f}", flush=True)
    except Exception as e:
        print(f"[zpaq skipped: {e}]", flush=True)

    out_path = RESULTS_DIR / "classical_4kb_baselines.json"
    out_path.write_text(json.dumps({"elapsed_sec": round(time.perf_counter() - t0, 1), "baselines": results}, indent=2))
    print(f"\nSaved -> {out_path} ({time.perf_counter()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
