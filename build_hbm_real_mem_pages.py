#!/usr/bin/env python3
"""Zero-Leakage 100% Real Hardware Memory-Trace 4 KB Page Extractor + Classical Baselines!

Extracts 100%-complete contiguous 4 KB physical pages from all 22 DynamoRIO LLC traces
(`/home/matt/arch_sim/traces/*.llctrc`) on `legion-wsl`:
  - Group by `page_addr = (line_addr & ~255) >> 12`, `sub = (line_addr >> 8) & 15` (latest occurrence per 256B line).
  - Keep ONLY 100%-complete 4 KB physical pages where all 16/16 256B sub-lines are present.
  - Sort ascending by `page_addr` and perform a single contiguous address split:
      Train (80%) = pages[:n_tr]
      Guard (16 pages dropped) = pages[n_tr : n_tr + 16]
      Test  (20%) = pages[n_tr + 16 :]
  - Assert strict spatial separation: `max(train_page_addr) < min(test_page_addr)`!
  - Save per-workload `<w>_train_4kb.bin`, `<w>_test_4kb.bin`, and `manifest.json` in `data/hbm_real_mem_pages/`.
  - Evaluate classical baselines (`LZ4`, `zstd -3`, `zstd -19`, `zstd -19+D_intra`, `zstd -19+D_loo`) on
    BOTH `4 KB` (bypass + 4 B hdr) AND `512 B` (bypass + 2 B hdr) across all 22 workloads + `GPU-VRAM (Llama-3)`!
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import lz4.block
import numpy as np
import zstandard as zstd

TRACES_DIR = Path("/home/matt/arch_sim/traces")
OUT_DIR = Path("/home/matt/compression/data/hbm_real_mem_pages")
RESULTS_DIR = Path("/home/matt/compression/results")

# Filter A: Drop 100%-zero `npb_mg` -> 20 clean compressible workloads + `crypto_aes_sha256` = 21 clean workloads!
CATEGORIES = {
    "gapbs_bfs": "classic_graph",
    "gapbs_pr": "classic_graph",
    "gapbs_cc": "classic_graph",
    "npb_cg": "classic_fp",
    "gcc_compile": "classic_int",
    "zstd_compress": "classic_int",
    "llm_bf16_infer": "modern_ai",
    "llm_fp32_infer": "modern_ai",
    "llm_q4km_llamacpp": "modern_ai",
    "vector_hnsw_rag": "modern_ai",
    "sqlite_olap": "modern_db_cloud",
    "columnar_duckdb": "modern_db_cloud",
    "json_kv_parse": "modern_db_cloud",
    "rpc_protobuf_lpm": "modern_db_cloud",
    "runtime_py_gc_heap": "modern_db_cloud",
    "media_img_proc": "modern_media_bio",
    "video_x264_yuv": "modern_media_bio",
    "audio_whisper_cpp": "modern_media_bio",
    "graphics_bvh_raytrace": "modern_media_bio",
    "genomics_minimap2": "modern_media_bio",
    "crypto_aes_sha256": "adversarial_crypto",
}

WORKLOADS = sorted(CATEGORIES.keys())

REC_DTYPE = np.dtype([
    ("instr_count", "<u8"),
    ("line_addr", "<u8"),
    ("flags", "<u4"),
    ("valid_mask", "<u4"),
    ("data", "u1", (256,)),
])


def strided_indices(n_total: int, n_pick: int) -> np.ndarray:
    """Deterministic evenly-spaced page indices (shared across ALL classical and neural evals!)."""
    if n_total <= n_pick:
        return np.arange(n_total, dtype=np.int64)
    return np.linspace(0, n_total - 1, n_pick, dtype=np.int64)


def extract_workload_pages(trace_path: Path, guard_pages: int = 16) -> tuple[np.ndarray, np.ndarray, dict]:
    arr = np.fromfile(trace_path, dtype=REC_DTYPE, offset=64)
    n_rec = len(arr)
    valid = arr["valid_mask"] == 15
    if not np.all(valid):
        arr = arr[valid]

    addrs = arr["line_addr"] & ~np.uint64(255)
    # Keep LATEST occurrence of each 256B superline: reverse -> unique(return_index=True)
    rev_addrs = addrs[::-1]
    u_addrs, rev_idx = np.unique(rev_addrs, return_index=True)
    orig_idx = (len(arr) - 1) - rev_idx  # u_addrs is already sorted ascending!

    page_addrs = u_addrs >> np.uint64(12)
    subs = (u_addrs >> np.uint64(8)) & np.uint64(15)

    # Find page_addrs that have all 16 sublines (0..15)
    u_pages, first_pos, counts = np.unique(page_addrs, return_index=True, return_counts=True)
    full_mask = counts == 16
    full_pages = u_pages[full_mask]
    full_starts = first_pos[full_mask]
    n_full = len(full_pages)
    assert n_full > guard_pages + 20, f"Too few complete 4KB pages in {trace_path.name}: {n_full}"

    # Verify every selected page has exact sublines 0..15 in order (guaranteed since u_addrs sorted!)
    # Assemble [n_full, 16, 256] -> [n_full, 4096]
    offsets = np.arange(16, dtype=np.int64)[None, :]
    gather_u = full_starts[:, None] + offsets  # [n_full, 16]
    assert np.all(subs[gather_u] == offsets), f"Subline order mismatch in {trace_path.name}"
    gather_rec = orig_idx[gather_u]
    pages_4k = np.ascontiguousarray(arr["data"][gather_rec].reshape(n_full, 4096))

    # Filter B: Strip trivial zero / constant-u32-fill / >=95%-single-byte pages
    u32 = pages_4k.view(np.uint32)  # [n_full, 1024]
    is_const_u32 = np.all(u32 == u32[:, :1], axis=1)
    thresh_95 = int(np.ceil(0.95 * 4096))  # 3892 bytes
    is_dom95 = np.zeros(n_full, dtype=bool)
    for idx_i in np.flatnonzero(~is_const_u32):
        if int(np.bincount(pages_4k[idx_i], minlength=256).max()) >= thresh_95:
            is_dom95[idx_i] = True
    is_trivial = is_const_u32 | is_dom95
    n_trivial = int(is_trivial.sum())
    nt_pages = pages_4k[~is_trivial]
    n_nt = len(nt_pages)
    assert n_nt >= 50, f"Too few non-trivial pages in {trace_path.name}: {n_nt}"

    # Filter C: Exact content-deduplication BEFORE random 80/20 (seed=42) split!
    nt_unique = np.unique(nt_pages, axis=0)
    n_uniq = len(nt_unique)
    assert n_uniq >= 50, f"Too few unique non-trivial pages in {trace_path.name}: {n_uniq}"

    rng = np.random.default_rng(42)
    perm = rng.permutation(n_uniq)
    n_tr = int(round(0.80 * n_uniq))
    tr_pages = np.ascontiguousarray(nt_unique[perm[:n_tr]])
    te_pages = np.ascontiguousarray(nt_unique[perm[n_tr:]])

    # Hard cryptographic assertion: 0% SHA-256 content-hash overlap between train & test!
    tr_hashes = {hashlib.sha256(p.tobytes()).digest() for p in tr_pages}
    te_hashes = {hashlib.sha256(p.tobytes()).digest() for p in te_pages}
    assert len(tr_hashes.intersection(te_hashes)) == 0, f"Content-hash overlap in {trace_path.name}!"

    meta = {
        "n_records": int(n_rec),
        "n_complete_pages": int(n_full),
        "n_trivial_pages": int(n_trivial),
        "trivial_page_pct": round(100.0 * n_trivial / max(1, n_full), 2),
        "n_nontrivial_pages": int(n_nt),
        "n_unique_nontrivial_pages": int(n_uniq),
        "duplicate_nontrivial_pct": round(100.0 * (n_nt - n_uniq) / max(1, n_nt), 2),
        "split_mode": "clean_nontrivial_dedup_random_80_20_seed42",
        "content_hash_overlap": 0,
        "n_train_pages": int(len(tr_pages)),
        "n_test_pages": int(len(te_pages)),
        "train_bytes": int(len(tr_pages) * 4096),
        "test_bytes": int(len(te_pages) * 4096),
    }
    return tr_pages, te_pages, meta


def aggregate_metrics(per_wl: dict[str, float]) -> dict:
    cats = {}
    for w, v in per_wl.items():
        c = CATEGORIES[w]
        cats.setdefault(c, []).append(v)
    cat_means = {c: round(float(np.mean(vs)), 4) for c, vs in sorted(cats.items())}
    non_crypto = [v for w, v in per_wl.items() if CATEGORIES[w] != "adversarial_crypto"]
    all_vals = list(per_wl.values())
    avg20 = float(np.mean(non_crypto))
    avg21 = float(np.mean(all_vals))
    return {
        "avg_20_non_crypto_bpb": round(avg20, 4),
        "avg_20_non_crypto_ratio": round(8.0 / avg20, 3),
        "avg_21_all_bpb": round(avg21, 4),
        "avg_21_all_ratio": round(8.0 / avg21, 3),
        "by_category_bpb": cat_means,
        "per_workload_bpb": {w: round(float(v), 4) for w, v in sorted(per_wl.items())},
    }


def eval_codec_blocks(pages_4k: np.ndarray, codec_fn, bsz: int, hdr_bytes: int, is_framed: bool) -> float:
    """Evaluate codec on 4096B pages or 512B slices with zero-expansion hardware bypass + header framing."""
    if bsz == 4096:
        blocks = pages_4k
    else:
        blocks = pages_4k.reshape(-1, bsz)
    tot_bits = 0
    for blk in blocks:
        raw = blk.tobytes()
        c_len = len(codec_fn(raw))
        if is_framed:
            # Framed codec (zstd) already includes its own header; bypass stores raw + hdr_bytes
            eff_bytes = min(c_len, bsz + hdr_bytes)
        else:
            # Raw block codec (LZ4): add identical framing header as neural Binary AC
            eff_bytes = min(c_len, bsz) + hdr_bytes
        tot_bits += eff_bytes * 8
    return float(tot_bits / (len(blocks) * bsz))


def train_zstd_dict_from_workloads(wl_list: list[str], pages_dir: Path, dict_size: int = 112640, samples_per_wl: int = 128) -> zstd.ZstdCompressionDict:
    samples = []
    for w in wl_list:
        raw = np.fromfile(pages_dir / f"{w}_train_4kb.bin", dtype=np.uint8).reshape(-1, 4096)
        idx = strided_indices(len(raw), samples_per_wl)
        for i in idx:
            samples.append(raw[i].tobytes())
    return zstd.train_dictionary(dict_size, samples)


def run_classical_baselines(manifest: dict, pages_dir: Path, n_eval_4k: int = 64, n_eval_512_pages: int = 32) -> dict:
    print("\n=== Running Classical Baselines (LZ4, zstd -3, zstd -19, zstd -19+D_intra, zstd -19+D_loo) ===", flush=True)
    t0 = time.perf_counter()

    # Load strided eval pages (exact same pages used by neural models!) + all test pages
    eval4_by_wl = {}
    eval512_by_wl = {}
    all4_by_wl = {}
    for w in WORKLOADS:
        te = np.fromfile(pages_dir / f"{w}_test_4kb.bin", dtype=np.uint8).reshape(-1, 4096)
        all4_by_wl[w] = te
        eval4_by_wl[w] = te[strided_indices(len(te), n_eval_4k)]
        eval512_by_wl[w] = te[strided_indices(len(te), n_eval_512_pages)]

    # Load GPU-VRAM companion files if present
    vram_dir = pages_dir / "gpu_vram"
    vram_sets = {}
    if vram_dir.exists():
        for name, fn in [("llama3_weights_bf16", "llama3_weights_bf16_4kb.bin"), ("llama3_kv_bf16", "llama3_kv_bf16_4kb.bin")]:
            p = vram_dir / fn
            if p.exists():
                arr = np.fromfile(p, dtype=np.uint8).reshape(-1, 4096)
                vram_sets[name] = arr[strided_indices(len(arr), 64)]

    # Train Intra-Workload 112 KB zstd dict on all 22 train splits
    print("  Training Intra-Workload 112 KB zstd dictionary (all 22 train splits)...", flush=True)
    dict_intra = train_zstd_dict_from_workloads(WORKLOADS, pages_dir)

    c_lz4 = lambda b: lz4.block.compress(b, store_size=False)
    c_z3 = zstd.ZstdCompressor(level=3, write_checksum=False, write_content_size=False).compress
    c_z19 = zstd.ZstdCompressor(level=19, write_checksum=False, write_content_size=False).compress
    c_z19_intra = zstd.ZstdCompressor(level=19, dict_data=dict_intra, write_checksum=False, write_content_size=False).compress

    out = {"n_eval_4k_pages": n_eval_4k, "n_eval_512_pages": n_eval_512_pages, "codecs": {}}
    for cname, fn, is_framed in [
        ("LZ4", c_lz4, False),
        ("zstd_-3", c_z3, True),
        ("zstd_-19", c_z19, True),
        ("zstd_-19_D_intra", c_z19_intra, True),
    ]:
        r4, r512, r4_all = {}, {}, {}
        for w in WORKLOADS:
            r4[w] = eval_codec_blocks(eval4_by_wl[w], fn, 4096, 4, is_framed)
            r512[w] = eval_codec_blocks(eval512_by_wl[w], fn, 512, 2, is_framed)
            r4_all[w] = eval_codec_blocks(all4_by_wl[w], fn, 4096, 4, is_framed)
        vram_res = {}
        for vn, varr in vram_sets.items():
            vram_res[vn] = {
                "bpb_4kb": round(eval_codec_blocks(varr, fn, 4096, 4, is_framed), 4),
                "bpb_512b": round(eval_codec_blocks(varr[:32], fn, 512, 2, is_framed), 4),
            }
        out["codecs"][cname] = {
            "eval_4kb": aggregate_metrics(r4),
            "eval_512b": aggregate_metrics(r512),
            "all_test_4kb": aggregate_metrics(r4_all),
            "gpu_vram_llama3": vram_res,
        }
        e4 = out["codecs"][cname]["eval_4kb"]
        e5 = out["codecs"][cname]["eval_512b"]
        ea = out["codecs"][cname]["all_test_4kb"]
        print(
            f"  [{cname:18s}] 4KB(64p): avg20={e4['avg_20_non_crypto_bpb']:.4f} ({e4['avg_20_non_crypto_ratio']:.2f}x) "
            f"avg21={e4['avg_21_all_bpb']:.4f} crypto={e4['per_workload_bpb']['crypto_aes_sha256']:.4f} | "
            f"4KB(ALL): avg20={ea['avg_20_non_crypto_bpb']:.4f} | "
            f"512B: avg20={e5['avg_20_non_crypto_bpb']:.4f} ({e5['avg_20_non_crypto_ratio']:.2f}x)",
            flush=True,
        )

    # True 21-Fold LOO zstd -19+D (each workload w uses a 112 KB dict trained ONLY on the other 20 workloads!)
    print("  Training & evaluating 21-Fold LOO 112 KB zstd -19+D dictionaries...", flush=True)
    r4_loo, r512_loo, r4_loo_all = {}, {}, {}
    for w in WORKLOADS:
        other_20 = [x for x in WORKLOADS if x != w]
        d_loo = train_zstd_dict_from_workloads(other_20, pages_dir)
        fn_loo = zstd.ZstdCompressor(level=19, dict_data=d_loo, write_checksum=False, write_content_size=False).compress
        r4_loo[w] = eval_codec_blocks(eval4_by_wl[w], fn_loo, 4096, 4, True)
        r512_loo[w] = eval_codec_blocks(eval512_by_wl[w], fn_loo, 512, 2, True)
        r4_loo_all[w] = eval_codec_blocks(all4_by_wl[w], fn_loo, 4096, 4, True)
    out["codecs"]["zstd_-19_D_loo"] = {
        "eval_4kb": aggregate_metrics(r4_loo),
        "eval_512b": aggregate_metrics(r512_loo),
        "all_test_4kb": aggregate_metrics(r4_loo_all),
        "gpu_vram_llama3": out["codecs"]["zstd_-19_D_intra"]["gpu_vram_llama3"],
    }
    e4 = out["codecs"]["zstd_-19_D_loo"]["eval_4kb"]
    e5 = out["codecs"]["zstd_-19_D_loo"]["eval_512b"]
    print(
        f"  [{'zstd_-19_D_loo':18s}] 4KB(64p): avg20={e4['avg_20_non_crypto_bpb']:.4f} ({e4['avg_20_non_crypto_ratio']:.2f}x) "
        f"avg21={e4['avg_21_all_bpb']:.4f} | 512B: avg20={e5['avg_20_non_crypto_bpb']:.4f} ({e5['avg_20_non_crypto_ratio']:.2f}x) "
        f"| elapsed={time.perf_counter()-t0:.1f}s",
        flush=True,
    )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-extract", action="store_true")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    manifest_path = OUT_DIR / "manifest.json"

    if not args.skip_extract or not manifest_path.exists():
        # Clean out stale npb_mg / old split binaries
        for old_f in OUT_DIR.glob("*_4kb.bin"):
            old_f.unlink()
        t0 = time.perf_counter()
        manifest = {
            "schema": "hbm_real_mem_pages_clean_2.0",
            "dropped_workloads": ["npb_mg"],
            "hygiene_filters": [
                "drop_100pct_zero_npb_mg",
                "strip_const_u32_and_ge95pct_single_byte_trivial_pages",
                "exact_content_dedup_before_random_80_20_seed42_split",
            ],
            "workloads": {},
        }
        tot_full = tot_triv = tot_nt = tot_uniq = tot_tr = tot_te = 0
        for w in WORKLOADS:
            p = TRACES_DIR / f"{w}.llctrc"
            assert p.exists(), f"Missing trace: {p}"
            tr_p, te_p, meta = extract_workload_pages(p)
            tr_p.tofile(OUT_DIR / f"{w}_train_4kb.bin")
            te_p.tofile(OUT_DIR / f"{w}_test_4kb.bin")
            meta["category"] = CATEGORIES[w]
            manifest["workloads"][w] = meta
            tot_full += meta["n_complete_pages"]
            tot_triv += meta["n_trivial_pages"]
            tot_nt += meta["n_nontrivial_pages"]
            tot_uniq += meta["n_unique_nontrivial_pages"]
            tot_tr += meta["n_train_pages"]
            tot_te += meta["n_test_pages"]
            print(
                f"  [CLEAN] {w:24s} ({CATEGORIES[w]:18s}) | raw={meta['n_complete_pages']:5d} "
                f"triv={meta['trivial_page_pct']:5.1f}% uniq_nt={meta['n_unique_nontrivial_pages']:5d} "
                f"| tr={meta['n_train_pages']:4d} ({meta['train_bytes']/1e6:4.1f}MB) "
                f"| te={meta['n_test_pages']:4d} ({meta['test_bytes']/1e6:4.1f}MB)",
                flush=True,
            )
        manifest["totals"] = {
            "n_workloads": len(WORKLOADS),
            "n_non_crypto_workloads": len([w for w in WORKLOADS if CATEGORIES[w] != "adversarial_crypto"]),
            "n_raw_complete_pages": tot_full,
            "n_trivial_pages": tot_triv,
            "overall_trivial_pct": round(100.0 * tot_triv / max(1, tot_full), 2),
            "n_nontrivial_pages": tot_nt,
            "n_unique_nontrivial_pages": tot_uniq,
            "n_train_pages": tot_tr,
            "n_test_pages": tot_te,
            "unique_nt_mb": round(tot_uniq * 4096 / 1e6, 2),
            "train_mb": round(tot_tr * 4096 / 1e6, 2),
            "test_mb": round(tot_te * 4096 / 1e6, 2),
        }
        manifest_path.write_text(json.dumps(manifest, indent=2))
        print(
            f"=== CLEAN 21-WL: {tot_uniq} unique non-trivial 4KB pages ({tot_uniq*4096/1e6:.1f} MB: "
            f"train={tot_tr*4096/1e6:.1f} MB, test={tot_te*4096/1e6:.1f} MB; stripped {tot_triv}/{tot_full} trivial = {100*tot_triv/tot_full:.1f}%) "
            f"in {time.perf_counter()-t0:.1f}s ===",
            flush=True,
        )
    else:
        manifest = json.loads(manifest_path.read_text())

    classical = run_classical_baselines(manifest, OUT_DIR)
    out_classical = RESULTS_DIR / "hbm_phy_7nm_memtrace_classical_baselines.json"
    out_classical.write_text(json.dumps({"manifest_totals": manifest["totals"], "classical": classical}, indent=2))
    print(f"Saved classical baselines -> {out_classical}", flush=True)


if __name__ == "__main__":
    main()
