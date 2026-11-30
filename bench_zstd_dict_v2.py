#!/usr/bin/env python3
"""Train & Evaluate `zstd -19` WITH Trained Dictionaries (112 KB & 1 MB — Universal AND Per-Domain Specialist!)
on our exact 4 KB independent-block benchmark suites (Silesia-12, Modern-7, Orig-10)!"""
import json
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np

from delta_ternary_bench import DATA_DIR, RESULTS_DIR, TEST_FILES

DOMAINS_DIR = DATA_DIR / "domains_v2"
BENCH_DIR = DATA_DIR / "bench_v2"
SILESIA_DIR = BENCH_DIR / "silesia"


def train_zstd_dict(sample_files: list[Path], dict_path: Path, max_bytes: int, blocks_per_file: int = 200):
    rng = np.random.default_rng(42)
    with tempfile.TemporaryDirectory() as td:
        sdir = Path(td)
        idx = 0
        for sf in sample_files:
            if not sf.exists():
                continue
            mm = np.memmap(sf, dtype=np.uint8, mode="r")
            nb = len(mm) // 4096
            if nb == 0:
                continue
            picks = rng.choice(nb, size=min(blocks_per_file, nb), replace=False)
            for b in picks:
                (sdir / f"s_{idx:06d}.bin").write_bytes(mm[b * 4096 : (b + 1) * 4096].tobytes())
                idx += 1
        cmd = ["zstd", "--train", f"--maxdict={max_bytes}", "-q", "-o", str(dict_path)] + [str(p) for p in sorted(sdir.glob("*.bin"))]
        subprocess.check_call(cmd)


def eval_zstd19_4kb(path: Path, dict_path: Path | None = None, n_blocks: int = 16) -> float:
    raw = path.read_bytes()[: n_blocks * 4096]
    nb = len(raw) // 4096
    if nb == 0:
        return 8.0
    cmd = ["zstd", "-19", "-q", "-c"] + (["-D", str(dict_path)] if dict_path else [])
    tot = 0
    for i in range(nb):
        out = subprocess.check_output(cmd, input=raw[i * 4096 : (i + 1) * 4096])
        tot += len(out)
    return round(tot * 8.0 / (nb * 4096), 4)


def main():
    t0 = time.perf_counter()
    all_doms = sorted(DOMAINS_DIR.glob("*.bin"))
    silesia_map = {p.name: p for p in sorted(SILESIA_DIR.iterdir()) if p.is_file()}
    modern_map = {p.stem.replace("heldout_", ""): p for p in sorted(BENCH_DIR.glob("heldout_*.bin"))}
    orig10_map = {k: Path(v) for k, v in TEST_FILES.items()}

    # Map each test file to its best-matching specialist training domain!
    spec_domain_for_modern = {
        "elf_x86_64":  [DOMAINS_DIR / "04_elf_x86_64.bin"],
        "elf_arm64":   [DOMAINS_DIR / "05_elf_arm64.bin"],
        "elf_riscv64": [DOMAINS_DIR / "06_elf_riscv64.bin"],
        "loghub":      [DOMAINS_DIR / "10_loghub_real.bin"],
        "highres_img": [DOMAINS_DIR / "11_images_highres.bin"],
        "sdrbench_fp": [DOMAINS_DIR / "12_sdrbench_fp.bin"],
        "audio_pcm16": [DOMAINS_DIR / "14_librispeech_pcm.bin"],
    }
    spec_domain_for_orig10 = {
        "claude_raw_jsonl":    [DOMAINS_DIR / "07_jsonl_public.bin"],
        "claude_transcript":   [DOMAINS_DIR / "01_fineweb_edu.bin"],
        "agy_raw_jsonl":       [DOMAINS_DIR / "07_jsonl_public.bin"],
        "source_code":         [DOMAINS_DIR / "03_code_multilang.bin"],
        "magnifica_humanitas": [DOMAINS_DIR / "01_fineweb_edu.bin", DOMAINS_DIR / "02_wikipedia.bin"],
        "elf_tar":             [DOMAINS_DIR / "05_elf_arm64.bin"],
        "elf_sqlite3":         [DOMAINS_DIR / "05_elf_arm64.bin"],
        "sqlite_db":           [DOMAINS_DIR / "08_sqlite_multi.bin"],
        "raw_image_512":       [DOMAINS_DIR / "11_images_highres.bin"],
        "raw_bf16_weights":    [DOMAINS_DIR / "13_real_bf16_w.bin"],
    }
    spec_domain_for_silesia = {
        "dickens": [DOMAINS_DIR / "01_fineweb_edu.bin", DOMAINS_DIR / "02_wikipedia.bin"],
        "mozilla": [DOMAINS_DIR / "04_elf_x86_64.bin"],
        "mr":      [DOMAINS_DIR / "11_images_highres.bin"],
        "nci":     [DOMAINS_DIR / "09_csv_real.bin"],
        "ooffice": [DOMAINS_DIR / "04_elf_x86_64.bin"],
        "osdb":    [DOMAINS_DIR / "08_sqlite_multi.bin"],
        "reymont": [DOMAINS_DIR / "01_fineweb_edu.bin"],
        "samba":   [DOMAINS_DIR / "03_code_multilang.bin"],
        "sao":     [DOMAINS_DIR / "12_sdrbench_fp.bin"],
        "webster": [DOMAINS_DIR / "02_wikipedia.bin"],
        "x-ray":   [DOMAINS_DIR / "11_images_highres.bin"],
        "xml":     [DOMAINS_DIR / "07_jsonl_public.bin", DOMAINS_DIR / "02_wikipedia.bin"],
    }

    out = {}
    with tempfile.TemporaryDirectory() as td:
        d_dir = Path(td)
        # 1. Universal zstd dictionaries (112 KB standard + 1 MB large!)
        d_u112 = d_dir / "univ_112k.dict"
        d_u1m = d_dir / "univ_1m.dict"
        print("Training Universal zstd dicts (112 KB & 1 MB) across all 14 real domains...", flush=True)
        train_zstd_dict(all_doms, d_u112, max_bytes=112 * 1024, blocks_per_file=200)
        train_zstd_dict(all_doms, d_u1m, max_bytes=1024 * 1024, blocks_per_file=250)

        for label, dp in [("zstd19_nodict", None), ("zstd19_univ_112KB", d_u112), ("zstd19_univ_1MB", d_u1m)]:
            sil = {k: eval_zstd19_4kb(p, dp) for k, p in silesia_map.items()}
            mod = {k: eval_zstd19_4kb(p, dp) for k, p in modern_map.items()}
            o10 = {k: eval_zstd19_4kb(p, dp) for k, p in orig10_map.items()}
            out[label] = {
                "silesia12_mean": round(float(np.mean(list(sil.values()))), 4), "silesia12": sil,
                "modern7_mean": round(float(np.mean(list(mod.values()))), 4), "modern7": mod,
                "orig10_mean": round(float(np.mean(list(o10.values()))), 4), "orig10": o10,
            }
            print(f"[{label:18s}] Silesia-12={out[label]['silesia12_mean']:.4f} | Modern-7={out[label]['modern7_mean']:.4f} | Orig-10={out[label]['orig10_mean']:.4f}", flush=True)

        # 2. Per-Domain Specialist 112 KB dictionaries (best-case static zstd dictionary!)
        print("Training Per-Domain Specialist 112 KB zstd dicts...", flush=True)
        cache_dicts = {}
        def _get_spec_dict(dom_list: list[Path]) -> Path:
            key = "+".join(p.stem for p in dom_list)
            if key not in cache_dicts:
                dp = d_dir / f"spec_{key}.dict"
                train_zstd_dict(dom_list, dp, max_bytes=112 * 1024, blocks_per_file=800)
                cache_dicts[key] = dp
            return cache_dicts[key]

        sil_s = {k: eval_zstd19_4kb(p, _get_spec_dict(spec_domain_for_silesia[k])) for k, p in silesia_map.items()}
        mod_s = {k: eval_zstd19_4kb(p, _get_spec_dict(spec_domain_for_modern[k])) for k, p in modern_map.items()}
        o10_s = {k: eval_zstd19_4kb(p, _get_spec_dict(spec_domain_for_orig10[k])) for k, p in orig10_map.items()}
        out["zstd19_spec_112KB"] = {
            "silesia12_mean": round(float(np.mean(list(sil_s.values()))), 4), "silesia12": sil_s,
            "modern7_mean": round(float(np.mean(list(mod_s.values()))), 4), "modern7": mod_s,
            "orig10_mean": round(float(np.mean(list(o10_s.values()))), 4), "orig10": o10_s,
        }
        print(f"[{'zstd19_spec_112KB':18s}] Silesia-12={out['zstd19_spec_112KB']['silesia12_mean']:.4f} | Modern-7={out['zstd19_spec_112KB']['modern7_mean']:.4f} | Orig-10={out['zstd19_spec_112KB']['orig10_mean']:.4f}", flush=True)

    out["elapsed_sec"] = round(time.perf_counter() - t0, 1)
    dst = RESULTS_DIR / "zstd19_dict_v2_baselines.json"
    dst.write_text(json.dumps(out, indent=2))
    print(f"\nSaved complete zstd+dict baselines -> {dst}", flush=True)


if __name__ == "__main__":
    main()
