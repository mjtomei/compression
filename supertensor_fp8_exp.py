#!/usr/bin/env python3
"""
FP8 Supertensor Compression Experiment on Qwen3.8-27B-FP8 (torch.float8_e4m3fn, 1 byte/weight).
- Phase 1A: All 6 3D orderings of (L=4, D_out=17408, D_in=5120) + 128x128 block-tile orderings + random shuffle control.
- Phase 1B: 4D cross-tensor interleaving of coupled MLP (L=2, M=3 [gate, up, down.T], D_out=17408, D_in=5120).
- Phase 2: Pure Black-Box GA (Zstd-1 & LZ4) + Raw-Byte Seriation + Memetic GA (global & per-layer D_out),
  strictly accounting for exact index-mapping storage and verifying bit-exact round-trip reconstruction.
"""

import ctypes
import glob
import itertools
import json
import os
import struct
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from safetensors import safe_open

from supertensor_ga_reorder import (
    Genome,
    apply_genome,
    apply_genome_into,
    compress_lz4_size,
    compress_zstd_bytes,
    compress_zstd_size,
    eval_genome,
    invert_genome_from_bytes,
    run_ga,
    serialize_index_map,
)


def load_qwen_fp8_up(num_layers: int = 4):
    base = sorted(
        glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--Qwen--Qwen3.8-27B-FP8/snapshots/*"))
    )[0]
    wmap = json.load(open(os.path.join(base, "model.safetensors.index.json")))["weight_map"]
    tensors = []
    for l in range(num_layers):
        k = f"model.language_model.layers.{l}.mlp.up_proj.weight"
        sf = os.path.join(base, wmap[k])
        with safe_open(sf, framework="pt") as f:
            t = f.get_tensor(k).contiguous().view(torch.uint8).numpy()
        tensors.append(t)
    arr = np.stack(tensors, axis=0)  # (L, 17408, 5120) uint8
    return arr[..., None]  # (L, D_out, D_in, B=1)


def load_qwen_fp8_mlp_4d(num_layers: int = 2):
    base = sorted(
        glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--Qwen--Qwen3.8-27B-FP8/snapshots/*"))
    )[0]
    wmap = json.load(open(os.path.join(base, "model.safetensors.index.json")))["weight_map"]
    layers = []
    for l in range(num_layers):
        mats = []
        for proj in ["gate_proj", "up_proj", "down_proj"]:
            k = f"model.language_model.layers.{l}.mlp.{proj}.weight"
            sf = os.path.join(base, wmap[k])
            with safe_open(sf, framework="pt") as f:
                t = f.get_tensor(k)
            if proj == "down_proj":
                t = t.T.contiguous()
            mats.append(t.contiguous().view(torch.uint8).numpy())
        layers.append(np.stack(mats, axis=0))  # (M=3, 17408, 5120)
    return np.stack(layers, axis=0)  # (L, M, D_out, D_in)


def compute_fp8_raw_byte_seriations(arr: np.ndarray):
    """Pure uint8 histogram seriation along L, D_in, D_out (global & per-layer)."""
    L, D_out, D_in, B = arr.shape
    assert B == 1
    a3 = arr[:, :, :, 0]
    t0 = time.time()

    # Layer histograms
    feat_L = np.zeros((L, 256), dtype=np.float32)
    for l in range(L):
        feat_L[l] = np.bincount(a3[l].ravel(), minlength=256)
    feat_L /= feat_L.sum(axis=1, keepdims=True) + 1e-9
    pL = feat_L + 1e-12
    perm_L_ent = np.argsort(-(pL * np.log2(pL)).sum(axis=1)).astype(np.uint16)

    # D_in histograms (5120 channels) — vectorized
    feat_in = np.zeros((D_in, 256), dtype=np.float32)
    for l in range(L):
        cols = a3[l].T  # (5120, 17408)
        # Process in chunks of 512 cols to keep memory small
        for s in range(0, D_in, 512):
            e = min(D_in, s + 512)
            sub = np.ascontiguousarray(cols[s:e])
            offsets = (np.arange(e - s, dtype=np.int32) * 256)[:, None]
            cnt = np.bincount((sub.astype(np.int32) + offsets).ravel(), minlength=(e - s) * 256)
            feat_in[s:e] += cnt.reshape(e - s, 256)
    feat_in /= feat_in.sum(axis=1, keepdims=True) + 1e-9
    p_in = feat_in + 1e-12
    perm_in_ent = np.argsort(-(p_in * np.log2(p_in)).sum(axis=1)).astype(np.uint16)
    fc_in = feat_in - feat_in.mean(axis=0, keepdims=True)
    _, _, vt_in = np.linalg.svd(fc_in, full_matrices=False)
    perm_in_pca = np.argsort(fc_in @ vt_in[0]).astype(np.uint16)

    # Global & per-layer D_out histograms (17408 rows)
    feat_out_global = np.zeros((D_out, 256), dtype=np.float32)
    perm_out_pl_ent = np.zeros((L, D_out), dtype=np.uint16)
    perm_out_pl_pca = np.zeros((L, D_out), dtype=np.uint16)
    for l in range(L):
        fl = np.zeros((D_out, 256), dtype=np.float32)
        for s in range(0, D_out, 1024):
            e = min(D_out, s + 1024)
            sub = a3[l, s:e]
            offsets = (np.arange(e - s, dtype=np.int32) * 256)[:, None]
            cnt = np.bincount((sub.astype(np.int32) + offsets).ravel(), minlength=(e - s) * 256)
            fl[s:e] = cnt.reshape(e - s, 256)
        feat_out_global += fl
        fl /= fl.sum(axis=1, keepdims=True) + 1e-9
        pl = fl + 1e-12
        perm_out_pl_ent[l] = np.argsort(-(pl * np.log2(pl)).sum(axis=1)).astype(np.uint16)
        fcl = fl - fl.mean(axis=0, keepdims=True)
        _, _, vtl = np.linalg.svd(fcl, full_matrices=False)
        perm_out_pl_pca[l] = np.argsort(fcl @ vtl[0]).astype(np.uint16)

    feat_out_global /= feat_out_global.sum(axis=1, keepdims=True) + 1e-9
    po = feat_out_global + 1e-12
    perm_out_ent = np.argsort(-(po * np.log2(po)).sum(axis=1)).astype(np.uint16)
    fco = feat_out_global - feat_out_global.mean(axis=0, keepdims=True)
    _, _, vto = np.linalg.svd(fco, full_matrices=False)
    perm_out_pca = np.argsort(fco @ vto[0]).astype(np.uint16)

    print(f"Computed FP8 raw-byte seriations in {time.time()-t0:.2f}s", flush=True)
    return {
        "perm_L_ent": perm_L_ent,
        "perm_in_ent": perm_in_ent,
        "perm_in_pca": perm_in_pca,
        "perm_out_ent": perm_out_ent,
        "perm_out_pca": perm_out_pca,
        "perm_out_pl_ent": perm_out_pl_ent,
        "perm_out_pl_pca": perm_out_pl_pca,
    }


def main():
    arr = load_qwen_fp8_up(num_layers=4)
    L, D_out, D_in, B = arr.shape
    print(f"Loaded Qwen3.8-27B-FP8 mlp.up_proj (layers 0..3): shape={arr.shape} ({arr.nbytes/1e6:.2f} MB)", flush=True)

    # Check empirical zero-order byte entropy (just for reference)
    counts = np.bincount(arr.ravel(), minlength=256).astype(np.float64)
    probs = counts[counts > 0] / counts.sum()
    h0 = float(-(probs * np.log2(probs)).sum())
    print(f"Empirical 0-order byte entropy H0 = {h0:.4f} bpb ({100*h0/8:.3f}%), unique byte values = {len(probs)}/256", flush=True)

    # ------------------------------------------------------------------
    # PHASE 1A: All 6 3D orderings + 128x128 block-tile orderings + random shuffle control
    # ------------------------------------------------------------------
    print(f"\n{'='*86}", flush=True)
    print("FP8 PHASE 1A: All 6 3D orderings + 128x128 block-tiled orderings + shuffle control", flush=True)
    print(f"{'='*86}", flush=True)
    axis_names = ["L", "D_out", "D_in"]
    a3 = arr[:, :, :, 0]
    a5 = a3.reshape(L, D_out // 128, 128, D_in // 128, 128)  # (L=0, Bo=1, bo=2, Bi=3, bi=4)
    p1a_tasks = []
    for perm in itertools.permutations(range(3)):
        name = "(" + ", ".join(axis_names[i] for i in perm) + ")"
        p1a_tasks.append((name, perm, False))
    for name, perm5 in [
        ("block128 (L, Bo, Bi, bo, bi)", (0, 1, 3, 2, 4)),
        ("block128 (L, Bi, Bo, bi, bo)", (0, 3, 1, 4, 2)),
        ("block128 (Bo, Bi, L, bo, bi)", (1, 3, 0, 2, 4)),
        ("block128 (Bi, Bo, L, bi, bo)", (3, 1, 0, 4, 2)),
    ]:
        p1a_tasks.append((name, perm5, True))

    def _eval_p1a(item):
        name, perm, is5 = item
        buf = np.ascontiguousarray((a5 if is5 else a3).transpose(perm))
        return {
            "name": name,
            "perm": list(perm),
            "zstd1": compress_zstd_size(buf, 1),
            "zstd3": compress_zstd_size(buf, 3),
            "lz4": compress_lz4_size(buf),
        }

    with ThreadPoolExecutor(max_workers=8) as ex:
        p1a_results = list(ex.map(_eval_p1a, p1a_tasks))

    # Random shuffle control
    rng = np.random.default_rng(42)
    shuf = a3.ravel().copy()
    rng.shuffle(shuf)
    ctrl_z1 = compress_zstd_size(shuf, 1)
    ctrl_z3 = compress_zstd_size(shuf, 3)
    ctrl_l4 = compress_lz4_size(shuf)

    p1a_results.sort(key=lambda r: r["zstd1"])
    print(f"{'Order':<32} | {'Zstd1 %':>8} {'Zstd1 bpb':>9} | {'Zstd3 %':>8} | {'LZ4 %':>8} | {'Zstd1 bytes':>13}", flush=True)
    print("-" * 92, flush=True)
    for r in p1a_results:
        print(
            f"{r['name']:<32} | {100*r['zstd1']/arr.nbytes:7.3f}% {8*r['zstd1']/arr.nbytes:9.4f} "
            f"| {100*r['zstd3']/arr.nbytes:7.3f}% | {100*r['lz4']/arr.nbytes:7.3f}% | {r['zstd1']:13,d}",
            flush=True,
        )
    print("-" * 92, flush=True)
    print(
        f"{'CTRL random_shuffle':<32} | {100*ctrl_z1/arr.nbytes:7.3f}% {8*ctrl_z1/arr.nbytes:9.4f} "
        f"| {100*ctrl_z3/arr.nbytes:7.3f}% | {100*ctrl_l4/arr.nbytes:7.3f}% | {ctrl_z1:13,d}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # PHASE 1B: 4D Cross-Tensor Interleaving (L=2, M=3 [gate, up, down.T], D_out, D_in)
    # ------------------------------------------------------------------
    print(f"\n{'='*86}", flush=True)
    print("FP8 PHASE 1B: Cross-Tensor Interleaving (gate, up, down.T) layers 0..1 (534.77 MB)", flush=True)
    print(f"{'='*86}", flush=True)
    arr4d = load_qwen_fp8_mlp_4d(num_layers=2)
    m_names = ["L", "M", "D_out", "D_in"]
    p1b_perms = [
        (0, 1, 2, 3),  # (L, M, D_out, D_in) default
        (0, 1, 3, 2),  # (L, M, D_in, D_out)
        (1, 0, 3, 2),  # (M, L, D_in, D_out)
        (0, 2, 3, 1),  # (L, D_out, D_in, M) interleave M innermost
        (0, 3, 2, 1),  # (L, D_in, D_out, M)
        (2, 3, 0, 1),  # (D_out, D_in, L, M)
        (3, 2, 0, 1),  # (D_in, D_out, L, M)
        (0, 2, 1, 3),  # (L, D_out, M, D_in)
        (0, 3, 1, 2),  # (L, D_in, M, D_out)
    ]

    def _eval_p1b(perm):
        buf = np.ascontiguousarray(arr4d.transpose(perm))
        return {
            "name": "(" + ", ".join(m_names[i] for i in perm) + ")",
            "perm": list(perm),
            "zstd1": compress_zstd_size(buf, 1),
            "zstd3": compress_zstd_size(buf, 3),
            "lz4": compress_lz4_size(buf),
        }

    with ThreadPoolExecutor(max_workers=6) as ex:
        p1b_results = list(ex.map(_eval_p1b, p1b_perms))
    p1b_results.sort(key=lambda r: r["zstd1"])
    for r in p1b_results:
        print(
            f"{r['name']:<26} | Zstd1={100*r['zstd1']/arr4d.nbytes:7.3f}% ({8*r['zstd1']/arr4d.nbytes:.4f} bpb) "
            f"| Zstd3={100*r['zstd3']/arr4d.nbytes:7.3f}% | LZ4={100*r['lz4']/arr4d.nbytes:7.3f}%",
            flush=True,
        )
    del arr4d

    # ------------------------------------------------------------------
    # PHASE 2: GA + Raw-Byte Seriation on FP8 (L=4, D_out=17408, D_in=5120, B=1)
    # ------------------------------------------------------------------
    id_L = np.arange(L, dtype=np.uint16)
    id_out = np.arange(D_out, dtype=np.uint16)
    id_in = np.arange(D_in, dtype=np.uint16)

    init_pure = [
        Genome((0, 2, 1, 3), id_L, id_out, id_in),  # (L, D_in, D_out, B)
        Genome((0, 1, 2, 3), id_L, id_out, id_in),  # (L, D_out, D_in, B)
        Genome((2, 0, 1, 3), id_L, id_out, id_in),  # (D_in, L, D_out, B)
        Genome((2, 1, 0, 3), id_L, id_out, id_in),  # (D_in, D_out, L, B)
        Genome((1, 0, 2, 3), id_L, id_out, id_in),  # (D_out, L, D_in, B)
    ]
    best_g_pure, best_f_pure, hist_pure = run_ga(
        "FP8 2A: Pure Black-Box GA (Zstd-1, global axis perms + dim_order)",
        arr,
        init_pure,
        codec="zstd1",
        generations=20,
        pop_size=10,
        evolve_dim=True,
        workers=8,
        seed=501,
    )

    best_g_lz4, best_f_lz4, hist_lz4 = run_ga(
        "FP8 2B: Pure Black-Box GA (LZ4, global axis perms + dim_order)",
        arr,
        init_pure,
        codec="lz4",
        generations=20,
        pop_size=10,
        evolve_dim=True,
        workers=8,
        seed=502,
    )

    ser = compute_fp8_raw_byte_seriations(arr)
    ser_cands = [
        ("ser_global_ent (L,D_in,D_out)", Genome((0, 2, 1, 3), ser["perm_L_ent"], ser["perm_out_ent"], ser["perm_in_ent"])),
        ("ser_global_pca (L,D_in,D_out)", Genome((0, 2, 1, 3), ser["perm_L_ent"], ser["perm_out_pca"], ser["perm_in_pca"])),
        ("ser_global_ent (L,D_out,D_in)", Genome((0, 1, 2, 3), ser["perm_L_ent"], ser["perm_out_ent"], ser["perm_in_ent"])),
        ("ser_global_pca (L,D_out,D_in)", Genome((0, 1, 2, 3), ser["perm_L_ent"], ser["perm_out_pca"], ser["perm_in_pca"])),
        ("ser_global_ent (D_in,L,D_out)", Genome((2, 0, 1, 3), ser["perm_L_ent"], ser["perm_out_ent"], ser["perm_in_ent"])),
        ("ser_global_ent (D_in,D_out,L)", Genome((2, 1, 0, 3), ser["perm_L_ent"], ser["perm_out_ent"], ser["perm_in_ent"])),
        ("ser_perlayer_ent (L,D_out,D_in)", Genome((0, 1, 2, 3), ser["perm_L_ent"], ser["perm_out_pl_ent"][ser["perm_L_ent"]], ser["perm_in_ent"], per_layer_dout=True)),
        ("ser_perlayer_pca (L,D_out,D_in)", Genome((0, 1, 2, 3), ser["perm_L_ent"], ser["perm_out_pl_pca"][ser["perm_L_ent"]], ser["perm_in_pca"], per_layer_dout=True)),
        ("ser_perlayer_ent (L,D_in,D_out)", Genome((0, 2, 1, 3), ser["perm_L_ent"], ser["perm_out_pl_ent"][ser["perm_L_ent"]], ser["perm_in_ent"], per_layer_dout=True)),
        ("ser_perlayer_ent (D_in,D_out,L)", Genome((2, 1, 0, 3), ser["perm_L_ent"], ser["perm_out_pl_ent"][ser["perm_L_ent"]], ser["perm_in_ent"], per_layer_dout=True)),
    ]
    print(f"\n{'='*86}", flush=True)
    print("FP8 RAW-BYTE SERIATION CANDIDATES (exact total = stream + map)", flush=True)
    print(f"{'='*86}", flush=True)
    ser_res = {}
    with ThreadPoolExecutor(max_workers=8) as ex:
        def _eval_ser(item):
            label, g = item
            return label, eval_genome(arr, g, "zstd1"), eval_genome(arr, g, "zstd3"), eval_genome(arr, g, "lz4")
        for label, z1, z3, l4 in ex.map(_eval_ser, ser_cands):
            ser_res[label] = {"zstd1": z1, "zstd3": z3, "lz4": l4}
            print(
                f"{label:<34} | Zstd1={z1[0]:12,d} (map={z1[2]:7,d}, {100*z1[0]/arr.nbytes:.4f}%) "
                f"| Zstd3={z3[0]:12,d} ({100*z3[0]/arr.nbytes:.4f}%) "
                f"| LZ4={l4[0]:12,d} ({100*l4[0]/arr.nbytes:.4f}%)",
                flush=True,
            )

    best_g_mem_glob, best_f_mem_glob, hist_mem_glob = run_ga(
        "FP8 2C: Memetic GA (Zstd-1, global axis perms)",
        arr,
        [best_g_pure] + [g for _, g in ser_cands[:6]],
        codec="zstd1",
        generations=15,
        pop_size=10,
        evolve_dim=True,
        workers=8,
        seed=503,
    )
    best_g_mem_pl, best_f_mem_pl, hist_mem_pl = run_ga(
        "FP8 2D: Memetic GA (Zstd-1, per-layer D_out + global L/D_in)",
        arr,
        [g for _, g in ser_cands[6:]],
        codec="zstd1",
        generations=15,
        pop_size=10,
        evolve_dim=True,
        workers=8,
        seed=504,
    )

    # Bit-exact roundtrip verification on overall FP8 winner
    win_name, win_g, win_f = min(
        [("2A_pure", best_g_pure, best_f_pure), ("2C_mem_global", best_g_mem_glob, best_f_mem_glob), ("2D_mem_perlayer", best_g_mem_pl, best_f_mem_pl)],
        key=lambda x: x[2][0],
    )
    buf_win = apply_genome(arr, win_g)
    comp_stream = compress_zstd_bytes(buf_win, level=1)
    idx_map = serialize_index_map(win_g)
    recon = invert_genome_from_bytes(comp_stream, idx_map, arr.shape)
    exact_match = bool(np.array_equal(recon, arr))
    print(f"\nFP8 WINNER ({win_name}): total={len(comp_stream)+len(idx_map):,} "
          f"(stream={len(comp_stream):,} + map={len(idx_map):,}) [{100*(len(comp_stream)+len(idx_map))/arr.nbytes:.4f}%] "
          f"| exact_roundtrip={exact_match}", flush=True)
    assert exact_match

    out = {
        "raw_bytes": arr.nbytes,
        "h0_bpb": h0,
        "phase1a_3d_and_block128": p1a_results,
        "phase1a_ctrl": {"zstd1": ctrl_z1, "zstd3": ctrl_z3, "lz4": ctrl_l4},
        "phase1b_4d_cross_tensor": p1b_results,
        "seriation": ser_res,
        "ga_2a_pure_zstd1": {"best": best_f_pure, "dim": list(best_g_pure.dim_order), "history": hist_pure},
        "ga_2b_pure_lz4": {"best": best_f_lz4, "dim": list(best_g_lz4.dim_order), "history": hist_lz4},
        "ga_2c_mem_global": {"best": best_f_mem_glob, "dim": list(best_g_mem_glob.dim_order), "history": hist_mem_glob},
        "ga_2d_mem_perlayer": {"best": best_f_mem_pl, "dim": list(best_g_mem_pl.dim_order), "history": hist_mem_pl},
        "winner": {"name": win_name, "stream": len(comp_stream), "map": len(idx_map), "total": len(comp_stream) + len(idx_map), "exact": exact_match},
    }
    os.makedirs("results", exist_ok=True)
    with open("results/supertensor_fp8.json", "w") as f:
        json.dump(out, f, indent=2)
    print("Saved results to results/supertensor_fp8.json", flush=True)


if __name__ == "__main__":
    main()
