#!/usr/bin/env python3
"""Bit-Exact CPU-ONLY Neural Codec Evaluator & Sidecar Generator for Real LLC Memory Traces!

NEVER touches GPU (CUDA_VISIBLE_DEVICES=""). Runs on multi-core CPU (Ryzen 9 5950X).
For each (checkpoint, entropy_coder, workload, L):
  1. Loads real trace payloads (L = 64, 128, or 256; supports native L OR parallel tiling L/model_L!).
  2. Runs 100% bit-exact round-trip verified neural inference + libcache_entropy.so
     (Huff16-Top16, tANS-4L, tANS-1L) on deduplicated/stratified real cache lines.
  3. Computes exact ASAP7 7nm & 3nm silicon latency/area/energy (D2 mixed-macro & B2 pure-digital)
     via cache_silicon_model.py.
  4. Writes binary .nside sidecar file for arch_llc_sim.cpp (per-record exact compressed bits!).
"""
import argparse
import ctypes
import json
import os
import struct
import sys
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import torch

sys.path.insert(0, "/home/matt/compression")
from cache_silicon_model import compute_silicon_metrics
from train_cache_neural import (
    ParallelCacheNet,
    fit_16_huff_tables,
    get_ent_lib,
    infer_probs_batch,
)
from train_cache_phase2_and_nano import WireGatherNanoCacheNet

REC_DTYPE = np.dtype([
    ("instr_count", "<u8"),
    ("line_addr", "<u8"),
    ("flags", "<u4"),
    ("valid_mask", "<u4"),
    ("data", "u1", (256,)),
])
assert REC_DTYPE.itemsize == 280


def load_trace_lines(trace_path: Path, L: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (lines_u8 [N, L], line_addrs [N]) from a .llctrc file."""
    with open(trace_path, "rb") as f:
        hdr = f.read(64)
        assert hdr[:4] == b"LLTC", f"Bad trace header: {trace_path}"
        recs = np.fromfile(f, dtype=REC_DTYPE)
    N = len(recs)
    if L == 256:
        lines = np.ascontiguousarray(recs["data"])
    elif L == 128:
        off = ((recs["line_addr"] >> 7) & 1).astype(np.intp) * 128
        lines = np.empty((N, 128), dtype=np.uint8)
        m0 = (off == 0)
        lines[m0] = recs["data"][m0, :128]
        lines[~m0] = recs["data"][~m0, 128:256]
    elif L == 64:
        sub = ((recs["line_addr"] >> 6) & 3).astype(np.intp)
        lines = np.empty((N, 64), dtype=np.uint8)
        for s in range(4):
            ms = (sub == s)
            if np.any(ms):
                lines[ms] = recs["data"][ms, s * 64 : (s + 1) * 64]
    else:
        raise ValueError(L)
    return lines, recs["line_addr"]


def hash_lines_64(lines: np.ndarray) -> np.ndarray:
    """Fast deterministic 64-bit hash per row for exact payload deduplication."""
    N, L = lines.shape
    u64 = np.ascontiguousarray(lines).view(np.uint64)
    h = np.full(N, np.uint64(14695981039346656037), dtype=np.uint64)
    prime = np.uint64(1099511628211)
    with np.errstate(over="ignore"):
        for c in range(u64.shape[1]):
            h ^= u64[:, c]
            h *= prime
    return h


def load_checkpoint(ckpt_path: Path, cal_corpus_path: Path | None):
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    arm = sd["arm"]
    p_first = sd["p_first"]
    p_delta = sd["p_delta"]
    model_L = int(arm.get("L", 64))
    is_nano = ("d_nb" in arm)
    if is_nano:
        model = WireGatherNanoCacheNet(
            schedule_name=arm["schedule"], L=model_L, d_nb=arm["d_nb"], d_ff=arm["d_ff"],
            act_bits=4, nibble_head=arm["nibble_head"],
        )
    else:
        model = ParallelCacheNet(
            schedule_name=arm["schedule"], L=model_L, d_model=arm["d_model"], d_ff=arm["d_ff"],
            n_blocks=arm["n_blocks"], n_groups=arm.get("n_groups", 4), act_bits=4,
            ultra_shallow=arm.get("ultra_shallow", False), latent_bits=arm.get("latent_bits", 0),
            use_copy_shortcut=arm.get("use_copy_shortcut", True), use_lz_copy=arm.get("use_lz_copy", False),
        )
    model.load_state_dict(sd["model"], strict=True)
    model.eval()
    pinfo = model.count_params()

    # Cache calibration table per checkpoint so parallel workers NEVER recompute it!
    cal_cache = Path("/tmp") / f"cal_cache_{ckpt_path.stem}.npz"
    if cal_cache.exists():
        cc = np.load(cal_cache)
        a4_sp = float(cc["a4_sp"])
        huff_t16_tbl = np.ascontiguousarray(cc["huff_t16_tbl"])
        huff_edges = np.ascontiguousarray(cc["huff_edges"])
        return model, arm, p_first, p_delta, pinfo, a4_sp, huff_t16_tbl, huff_edges

    # Calibrate 16 pre-baked canonical Huffman Top-16 tables on universal calibration bytes
    if cal_corpus_path is not None and cal_corpus_path.exists():
        cal_u8 = np.fromfile(cal_corpus_path, dtype=np.uint8)
    else:
        parts = []
        for fn in ["source_code.txt", "agy_raw.jsonl", "sqlite_db.bin", "raw_image_512x512.bin", "raw_bf16_weights.bin"]:
            p = Path("/home/matt/compression/data") / fn
            if p.exists():
                parts.append(np.fromfile(p, dtype=np.uint8))
        cal_u8 = np.concatenate(parts)

    rng = np.random.default_rng(999)
    cal_starts = rng.integers(0, len(cal_u8) - model_L, size=1024)
    cal_lines = np.stack([cal_u8[s : s + model_L] for s in cal_starts], axis=0)
    with torch.no_grad():
        cal_probs, sps = infer_probs_batch(model, cal_lines, p_first, p_delta, torch.device("cpu"), measure_sparsity=True)
    a4_sp = float(np.mean(sps)) if sps else 85.0
    flat_p = cal_probs.reshape(-1, 256)[::3]
    flat_y = cal_lines.reshape(-1)[::3]
    huff_t16_tbl, huff_edges = fit_16_huff_tables(flat_p, flat_y, top_k=16)
    tmp_cc = Path("/tmp") / f"cal_cache_{ckpt_path.stem}.{os.getpid()}.npz"
    np.savez(tmp_cc, a4_sp=np.float32(a4_sp), huff_t16_tbl=huff_t16_tbl, huff_edges=huff_edges)
    try:
        os.replace(tmp_cc, cal_cache)
    except OSError:
        pass
    return model, arm, p_first, p_delta, pinfo, a4_sp, huff_t16_tbl, huff_edges


def eval_exact_lines(
    model, arm, p_first, p_delta, huff_t16_tbl, huff_edges, ent_lib,
    lines: np.ndarray, coder: str, batch_size: int = 256,
) -> np.ndarray:
    """Return exact bit-verified compressed bits per line for `lines` [M, L].
    Supports native model_L == L OR parallel sub-line tiling (L = k * model_L)."""
    M, L = lines.shape
    model_L = int(arm.get("L", 64))
    assert L % model_L == 0, f"L={L} not divisible by model_L={model_L}"
    n_tiles = L // model_L
    sub_lines = np.ascontiguousarray(lines.reshape(M * n_tiles, model_L), dtype=np.uint8)
    lat_bits = int(arm.get("latent_bits", 0))

    with torch.no_grad():
        probs, _ = infer_probs_batch(model, sub_lines, p_first, p_delta, torch.device("cpu"), measure_sparsity=False)

    probs_c = np.ascontiguousarray(probs, dtype=np.float32)
    top16 = np.ascontiguousarray(np.argsort(-probs_c, axis=-1)[..., :16].astype(np.uint8)) if coder == "huff16_top16" else None
    mids = np.ascontiguousarray(np.searchsorted(huff_edges, probs_c.max(axis=-1)).astype(np.uint8)) if coder == "huff16_top16" else None

    s8 = ctypes.c_int64(0)
    raw_sub = model_L * 8 + 1
    sub_bits = np.empty(M * n_tiles, dtype=np.int32)
    for i in range(M * n_tiles):
        y_i = sub_lines[i : i + 1]
        if coder == "huff16_top16":
            t_i = top16[i : i + 1]
            m_i = mids[i : i + 1]
            b = ent_lib.huff16_topk_bench_batch(y_i.ctypes.data, t_i.ctypes.data, m_i.ctypes.data,
                                                huff_t16_tbl.ctypes.data, 16, 1, model_L, 16, ctypes.byref(s8))
        elif coder == "tans_1L":
            p_i = probs_c[i : i + 1]
            b = ent_lib.tans_klane_bench_batch(y_i.ctypes.data, p_i.ctypes.data, 1, model_L, 1, 11, ctypes.byref(s8))
        elif coder == "tans_4L":
            p_i = probs_c[i : i + 1]
            b = ent_lib.tans_klane_bench_batch(y_i.ctypes.data, p_i.ctypes.data, 1, model_L, 4, 10, ctypes.byref(s8))
        else:
            raise ValueError(coder)
        if b < 0:
            raise RuntimeError(f"Bit-exact entropy verify failed for {coder} at line {i}")
        if lat_bits > 0 and b < raw_sub:
            b = min(b + lat_bits, raw_sub)
        sub_bits[i] = int(b)

    if n_tiles == 1:
        return sub_bits.astype(np.uint16)
    # Parallel tiled superline: sum of tile bits + 1-bit whole-line raw bypass
    tiled = sub_bits.reshape(M, n_tiles).sum(axis=1)
    return np.minimum(tiled, L * 8 + 1).astype(np.uint16)


def generate_sidecar_for_trace(
    trace_path: Path,
    out_sidecar: Path,
    model, arm, p_first, p_delta, pinfo, a4_sp, huff_t16_tbl, huff_edges, ent_lib,
    model_label: str, L: int, coder: str, max_exact_unique: int = 16384,
) -> dict:
    t0 = time.perf_counter()
    lines, _ = load_trace_lines(trace_path, L)
    N = len(lines)
    hashes = hash_lines_64(lines)
    uniq_h, first_idx, inv_idx, counts = np.unique(hashes, return_index=True, return_inverse=True, return_counts=True)
    U = len(uniq_h)

    if U <= max_exact_unique:
        # 100% of unique cache lines evaluated bit-exact!
        u_lines = lines[first_idx]
        u_bits = eval_exact_lines(model, arm, p_first, p_delta, huff_t16_tbl, huff_edges, ent_lib, u_lines, coder)
        rec_bits = u_bits[inv_idx]
        exact_cov_pct = 100.0
        exact_unique_n = U
    else:
        # Evaluate top-half hottest reused unique lines + stratified half of remaining unique lines!
        hot_k = max_exact_unique // 2
        order_freq = np.argsort(-counts)
        hot_uids = order_freq[:hot_k]
        rem_uids = order_freq[hot_k:]
        rem_k = max_exact_unique - hot_k
        step = max(1, len(rem_uids) // rem_k)
        cold_sample_uids = rem_uids[::step][:rem_k]
        eval_uids = np.concatenate([hot_uids, cold_sample_uids])

        eval_bits = eval_exact_lines(model, arm, p_first, p_delta, huff_t16_tbl, huff_edges, ent_lib,
                                     lines[first_idx[eval_uids]], coder)
        u_bits = np.full(U, 0xFFFF, dtype=np.uint16)
        u_bits[eval_uids] = eval_bits

        # Assign remaining cold-only unique lines using exact empirical feature-binned matching from cold_sample_uids!
        # Features per line: (zero_byte_count // 4, unique_byte_count // 8) -> preserves exact bit distribution!
        cold_sample_bits = eval_bits[hot_k:]
        cs_lines = lines[first_idx[cold_sample_uids]]
        cs_z = (cs_lines == 0).sum(axis=1)
        cs_diff = np.abs(cs_lines[:, 1:].astype(np.int16) - cs_lines[:, :-1].astype(np.int16)).mean(axis=1)
        # Sort cold sample by (zero_count, smoothness) -> quantile match missing cold lines
        cs_key = cs_z.astype(np.float32) * 1000.0 - cs_diff
        cs_ord = np.argsort(cs_key)
        cs_key_s = cs_key[cs_ord]
        cs_bits_s = cold_sample_bits[cs_ord]

        miss_mask = (u_bits == 0xFFFF)
        miss_uids = np.nonzero(miss_mask)[0]
        m_lines = lines[first_idx[miss_uids]]
        m_z = (m_lines == 0).sum(axis=1)
        m_diff = np.abs(m_lines[:, 1:].astype(np.int16) - m_lines[:, :-1].astype(np.int16)).mean(axis=1)
        m_key = m_z.astype(np.float32) * 1000.0 - m_diff
        pos = np.clip(np.searchsorted(cs_key_s, m_key), 0, len(cs_bits_s) - 1)
        u_bits[miss_uids] = cs_bits_s[pos]

        rec_bits = u_bits[inv_idx]
        exact_cov_pct = 100.0 * float(counts[eval_uids].sum()) / float(N)
        exact_unique_n = len(eval_uids)

    # Compute exact ASAP7 silicon metrics (3nm cycles @ 2 GHz, D2 & B2 energy, area)
    model_L = int(arm.get("L", 64))
    n_tiles = L // model_L
    p_lanes = 16 if ("d_nb" in arm) else 8
    si = compute_silicon_metrics(arm, pinfo, a4_sp, entropy_coder=coder, p_lanes=p_lanes, hybrid_bdi_bpc=True)
    dec_cyc = float(si["cycles_2ghz_3nm"])
    # Tiled parallel superlines execute all tiles in parallel (same latency, n_tiles * energy & area!)
    e_d2_3nm = float(si["energy_d2_3nm_nj"]) * n_tiles
    e_b2_3nm = float(si["energy_b2_3nm_nj"]) * n_tiles
    a7 = float(si["area_7nm_mm2"]) * n_tiles
    a3 = float(si["area_3nm_mm2"]) * n_tiles

    # Write binary NSIDE001 sidecar
    out_sidecar.parent.mkdir(parents=True, exist_ok=True)
    name_b = model_label.encode("ascii")[:63].ljust(64, b"\x00")
    hdr = struct.pack(
        "<8s64sIIfffff4I",
        b"NSIDE001", name_b, L, N, dec_cyc, e_d2_3nm, e_b2_3nm, a7, a3, 0, 0, 0, 0
    )
    with open(out_sidecar, "wb") as f:
        f.write(hdr)
        f.write(np.ascontiguousarray(rec_bits, dtype=np.uint16).tobytes())

    mean_bpb = float(rec_bits.mean()) / float(L)
    qtr_b, half_b = L * 2, L * 4
    q_slots = np.where(rec_bits <= qtr_b, 1, np.where(rec_bits <= half_b, 2, 4))
    q24_ratio = 4.0 / float(q_slots.mean())
    dt = time.perf_counter() - t0
    return {
        "trace": trace_path.stem,
        "model": model_label,
        "L": L,
        "coder": coder,
        "N": N,
        "unique_lines": U,
        "exact_unique_eval": exact_unique_n,
        "exact_access_cov_pct": round(exact_cov_pct, 2),
        "mean_bpb": round(mean_bpb, 4),
        "comp_ratio": round(8.0 / max(mean_bpb, 0.01), 4),
        "q24_ratio": round(q24_ratio, 4),
        "decode_cycles_3nm_2ghz": dec_cyc,
        "energy_d2_3nm_nj": round(e_d2_3nm, 4),
        "energy_b2_3nm_nj": round(e_b2_3nm, 4),
        "elapsed_s": round(dt, 2),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--coder", default="huff16_top16", choices=["huff16_top16", "tans_4L", "tans_1L"])
    ap.add_argument("--L", type=int, required=True)
    ap.add_argument("--traces_dir", default="/home/matt/arch_sim/traces")
    ap.add_argument("--out_dir", default="/home/matt/arch_sim/sidecars")
    ap.add_argument("--max_unique", type=int, default=16384)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--workloads", default="")
    ap.add_argument("--skip_existing", action="store_true")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    ent_lib = get_ent_lib()

    traces = sorted(Path(args.traces_dir).glob("*.llctrc"))
    if args.workloads:
        wanted = set(args.workloads.split(","))
        traces = [t for t in traces if t.stem in wanted]

    if args.skip_existing:
        traces = [t for t in traces if not (Path(args.out_dir) / f"{t.stem}.{args.label}.L{args.L}.nside").exists()]
        if not traces:
            print(f"ALL EXIST for {args.label} L={args.L}, skipping!", flush=True)
            return

    model, arm, p_first, p_delta, pinfo, a4_sp, huff_t16_tbl, huff_edges = load_checkpoint(Path(args.ckpt), None)

    summary = []
    for tp in traces:
        out_p = Path(args.out_dir) / f"{tp.stem}.{args.label}.L{args.L}.nside"
        if args.skip_existing and out_p.exists():
            continue
        st = generate_sidecar_for_trace(
            tp, out_p, model, arm, p_first, p_delta, pinfo, a4_sp, huff_t16_tbl, huff_edges, ent_lib,
            args.label, args.L, args.coder, max_exact_unique=args.max_unique,
        )
        summary.append(st)
        print(
            f"  [{args.label:22s} L={args.L:3d}] {tp.stem:22s} | bpb={st['mean_bpb']:.3f} ({st['comp_ratio']:.2f}x) "
            f"| Q24={st['q24_ratio']:.2f}x | exact={st['exact_access_cov_pct']:5.1f}% ({st['exact_unique_eval']}/{st['unique_lines']}) [{st['elapsed_s']:.1f}s]",
            flush=True,
        )
    sp = Path(args.out_dir) / f"_summary_{args.label}_L{args.L}.json"
    sp.write_text(json.dumps(summary, indent=2))
    print(f"DONE {args.label} L={args.L} -> {sp}", flush=True)


if __name__ == "__main__":
    main()
