#!/usr/bin/env python3
"""
Fast GPU-accelerated + C-SA completion of:
  1. Factored within-dimension seriation + Simulated Annealing + Memetic GA (global & per-layer D_out)
     on BF16 (Qwen3-0.6B-Base up_proj, 176 MB) and FP8 (Qwen3.8-27B-FP8 up_proj layers 0..3, 356 MB).
  2. Free 2D tile/block permutations (128x128 & 64x64) with Simulated Annealing on cheap raw-byte
     block similarity (histogram PCA + Hellinger/sqrt-hist features) + Memetic GA on Zstd-1 & LZ4.
  3. Exact lossless index-map accounting & bit-exact roundtrip verification on every winner.

Uses PyTorch CUDA for all histogram/PCA math (zero OpenBLAS SVD contention) and C for
gather-transpose + 2M-step Simulated Annealing (<0.5s!).
"""

import ctypes
import glob
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from safetensors import safe_open

from supertensor_block_perm import (
    eval_tile_perm_independent,
    eval_tile_perm_shared,
    make_tiles,
    run_tile_ga,
    tile_map_dtype,
    verify_roundtrip,
)
from supertensor_ga_reorder import (
    Genome,
    apply_genome,
    compress_lz4_size,
    compress_zstd_bytes,
    compress_zstd_size,
    eval_genome,
    invert_genome_from_bytes,
    run_ga,
    serialize_index_map,
)

_lib = ctypes.CDLL("/home/matt/compression/libtensor_reorder.so")
_lib.simulated_annealing_order.argtypes = [
    ctypes.c_void_p,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_void_p,
    ctypes.c_int,
    ctypes.c_double,
    ctypes.c_double,
    ctypes.c_uint64,
]
_lib.simulated_annealing_order.restype = ctypes.c_double


def sa_order_features(feat: np.ndarray, init_perm: np.ndarray | None = None, steps: int = 2_000_000, seed: int = 42) -> np.ndarray:
    """Run C 2-opt/swap Simulated Annealing minimizing adjacent squared L2 distance in feature space."""
    f = np.ascontiguousarray(feat, dtype=np.float32)
    N, D = f.shape
    if init_perm is None:
        perm = np.arange(N, dtype=np.int32)
    else:
        perm = np.ascontiguousarray(init_perm, dtype=np.int32).copy()
    # Calibrate temperature to typical pairwise distance
    rng = np.random.default_rng(seed)
    a = rng.integers(0, N, size=min(2000, N))
    b = rng.integers(0, N, size=min(2000, N))
    d2 = float(np.mean(np.sum((f[a] - f[b]) ** 2, axis=1)))
    t_start = max(1e-6, d2 * 0.5)
    t_end = max(1e-9, d2 * 1e-4)
    _lib.simulated_annealing_order(f.ctypes.data, N, D, perm.ctypes.data, steps, t_start, t_end, seed)
    return perm


@torch.inference_mode()
def gpu_hist_features(rows_u8: np.ndarray, k_pca: int = 16):
    """
    rows_u8: (N, M) uint8. Computes exact 256-bin normalized histograms on GPU,
    returns (entropy (N,), pca_proj (N, k_pca), hellinger_pca (N, k_pca)).
    """
    N, M = rows_u8.shape
    hists = torch.zeros((N, 256), dtype=torch.float32, device="cuda")
    chunk = 2048
    for s in range(0, N, chunk):
        e = min(N, s + chunk)
        x = torch.from_numpy(np.ascontiguousarray(rows_u8[s:e])).to(device="cuda", dtype=torch.int64)
        # scatter_add into (e-s, 256)
        ones = torch.ones_like(x, dtype=torch.float32)
        hists[s:e].scatter_add_(1, x, ones)
    hists /= float(M)
    p = hists.clamp_min(1e-12)
    ent = -(p * torch.log2(p)).sum(dim=1).cpu().numpy()

    # Standard histogram PCA
    hc = hists - hists.mean(dim=0, keepdim=True)
    q = min(k_pca, min(N, 256) - 1)
    U, S, _ = torch.svd_lowrank(hc, q=max(1, q), niter=4)
    pca = (U * S).cpu().numpy().astype(np.float32)

    # Hellinger (sqrt-prob) PCA — Euclidean distance in sqrt-prob space approximates Jensen-Shannon divergence!
    hs = torch.sqrt(hists)
    hsc = hs - hs.mean(dim=0, keepdim=True)
    Us, Ss, _ = torch.svd_lowrank(hsc, q=max(1, q), niter=4)
    hpca = (Us * Ss).cpu().numpy().astype(np.float32)
    return ent, pca, hpca


def compute_fast_axis_perms(arr: np.ndarray):
    """GPU histograms + C Simulated Annealing for L, D_in, D_out (global & per-layer)."""
    L, D_out, D_in, B = arr.shape
    t0 = time.time()

    # Combine byte-planes by concatenating their Hellinger PCA features
    # 1. Layer axis L
    ent_L_tot = np.zeros(L, dtype=np.float64)
    feat_L_list = []
    for b in range(B):
        e, _, hp = gpu_hist_features(arr[:, :, :, b].reshape(L, -1), k_pca=min(8, max(1, L - 1)))
        ent_L_tot += e
        feat_L_list.append(hp)
    feat_L = np.concatenate(feat_L_list, axis=1)
    perm_L_ent = np.argsort(ent_L_tot).astype(np.uint16)
    perm_L_sa = sa_order_features(feat_L, init_perm=perm_L_ent, steps=200_000, seed=11).astype(np.uint16)

    # 2. D_in axis
    ent_in_tot = np.zeros(D_in, dtype=np.float64)
    feat_in_list = []
    for b in range(B):
        rows = np.ascontiguousarray(arr[:, :, :, b].transpose(2, 0, 1).reshape(D_in, -1))
        e, _, hp = gpu_hist_features(rows, k_pca=16)
        ent_in_tot += e
        feat_in_list.append(hp)
    feat_in = np.concatenate(feat_in_list, axis=1)
    perm_in_ent = np.argsort(ent_in_tot).astype(np.uint16)
    perm_in_pca = np.argsort(feat_in[:, 0]).astype(np.uint16)
    perm_in_sa = sa_order_features(feat_in, init_perm=perm_in_ent, steps=1_000_000, seed=22).astype(np.uint16)

    # 3. Global D_out axis
    ent_out_tot = np.zeros(D_out, dtype=np.float64)
    feat_out_list = []
    for b in range(B):
        rows = np.ascontiguousarray(arr[:, :, :, b].transpose(1, 0, 2).reshape(D_out, -1))
        e, _, hp = gpu_hist_features(rows, k_pca=16)
        ent_out_tot += e
        feat_out_list.append(hp)
    feat_out = np.concatenate(feat_out_list, axis=1)
    perm_out_ent = np.argsort(ent_out_tot).astype(np.uint16)
    perm_out_pca = np.argsort(feat_out[:, 0]).astype(np.uint16)
    perm_out_sa = sa_order_features(feat_out, init_perm=perm_out_ent, steps=1_000_000, seed=33).astype(np.uint16)

    # 4. Per-layer D_out axis
    perm_out_pl_ent = np.zeros((L, D_out), dtype=np.uint16)
    perm_out_pl_sa = np.zeros((L, D_out), dtype=np.uint16)
    for l in range(L):
        el = np.zeros(D_out, dtype=np.float64)
        fl_list = []
        for b in range(B):
            e, _, hp = gpu_hist_features(arr[l, :, :, b], k_pca=12)
            el += e
            fl_list.append(hp)
        fl = np.concatenate(fl_list, axis=1)
        pe = np.argsort(el).astype(np.uint16)
        perm_out_pl_ent[l] = pe
        perm_out_pl_sa[l] = sa_order_features(fl, init_perm=pe, steps=400_000, seed=100 + l).astype(np.uint16)

    print(f"  GPU hist + C-SA axis permutations computed in {time.time()-t0:.2f}s", flush=True)
    return {
        "L_ent": perm_L_ent,
        "L_sa": perm_L_sa,
        "in_ent": perm_in_ent,
        "in_pca": perm_in_pca,
        "in_sa": perm_in_sa,
        "out_ent": perm_out_ent,
        "out_pca": perm_out_pca,
        "out_sa": perm_out_sa,
        "out_pl_ent": perm_out_pl_ent,
        "out_pl_sa": perm_out_pl_sa,
    }


def run_factored_and_blocks(
    tag: str,
    arr: np.ndarray,
    default_dim: tuple[int, int, int, int],
    best_dims: list[tuple[int, int, int, int]],
    tile_sizes: list[tuple[int, int]],
    ga_tile: tuple[int, int],
):
    L, D_out, D_in, B = arr.shape
    print(f"\n{'#'*88}", flush=True)
    print(f"SUITE: {tag} | shape={arr.shape} ({arr.nbytes/1e6:.2f} MB)", flush=True)
    print(f"{'#'*88}", flush=True)

    id_L = np.arange(L, dtype=np.uint16)
    id_out = np.arange(D_out, dtype=np.uint16)
    id_in = np.arange(D_in, dtype=np.uint16)

    # Baselines
    res = {"raw_bytes": arr.nbytes, "baselines": {}, "factored_sa": {}, "blocks": {}}
    for d in [default_dim] + [x for x in best_dims if x != default_dim]:
        g = Genome(d, id_L, id_out, id_in)
        z1, z3, l4 = eval_genome(arr, g, "zstd1"), eval_genome(arr, g, "zstd3"), eval_genome(arr, g, "lz4")
        res["baselines"][str(d)] = {"zstd1": z1, "zstd3": z3, "lz4": l4}
        print(
            f"  BASE dim={d} | Zstd1={z1[0]:12,d} ({100*z1[0]/arr.nbytes:.4f}%) "
            f"| Zstd3={z3[0]:12,d} ({100*z3[0]/arr.nbytes:.4f}%) | LZ4={l4[0]:12,d} ({100*l4[0]/arr.nbytes:.4f}%)",
            flush=True,
        )

    # --- PART A: Factored Axis Seriation + C-Simulated Annealing + Memetic GA ---
    p = compute_fast_axis_perms(arr)
    d0 = best_dims[0]
    d1 = best_dims[1] if len(best_dims) > 1 else best_dims[0]
    d2 = best_dims[2] if len(best_dims) > 2 else best_dims[0]
    factored_cands = [
        (f"global_ent {d0}", Genome(d0, p["L_ent"], p["out_ent"], p["in_ent"])),
        (f"global_sa  {d0}", Genome(d0, p["L_sa"], p["out_sa"], p["in_sa"])),
        (f"global_sa  {d1}", Genome(d1, p["L_sa"], p["out_sa"], p["in_sa"])),
        (f"global_sa  {d2}", Genome(d2, p["L_sa"], p["out_sa"], p["in_sa"])),
        (f"global_in_only_sa {d0}", Genome(d0, p["L_sa"], id_out, p["in_sa"])),
        (f"perlayer_ent {d0}", Genome(d0, p["L_ent"], p["out_pl_ent"][p["L_ent"]], p["in_ent"], per_layer_dout=True)),
        (f"perlayer_sa  {d0}", Genome(d0, p["L_sa"], p["out_pl_sa"][p["L_sa"]], p["in_sa"], per_layer_dout=True)),
        (f"perlayer_sa  {d1}", Genome(d1, p["L_sa"], p["out_pl_sa"][p["L_sa"]], p["in_sa"], per_layer_dout=True)),
        (f"perlayer_sa  {d2}", Genome(d2, p["L_sa"], p["out_pl_sa"][p["L_sa"]], p["in_sa"], per_layer_dout=True)),
    ]
    print(f"\n--- PART A: Factored Axis Seriation + C-Simulated Annealing (exact total = stream + map) ---", flush=True)
    with ThreadPoolExecutor(max_workers=10) as ex:
        def _ev(item):
            lbl, g = item
            return lbl, g, eval_genome(arr, g, "zstd1"), eval_genome(arr, g, "zstd3"), eval_genome(arr, g, "lz4")
        f_evaluated = list(ex.map(_ev, factored_cands))
    for lbl, g, z1, z3, l4 in f_evaluated:
        res["factored_sa"][lbl] = {"zstd1": z1, "zstd3": z3, "lz4": l4}
        print(
            f"  {lbl:<32} | Zstd1={z1[0]:12,d} (map={z1[2]:7,d}, {100*z1[0]/arr.nbytes:.4f}%) "
            f"| Zstd3={z3[0]:12,d} ({100*z3[0]/arr.nbytes:.4f}%) | LZ4={l4[0]:12,d} ({100*l4[0]/arr.nbytes:.4f}%)",
            flush=True,
        )

    # Memetic GA refinement on best factored global + per-layer genomes
    best_glob_g, best_glob_f, _ = run_ga(
        f"{tag} Factored Memetic GA (global, Zstd-1)",
        arr,
        [g for _, g, _, _, _ in f_evaluated[:5]],
        codec="zstd1",
        generations=15,
        pop_size=10,
        evolve_dim=True,
        workers=10,
        seed=801,
    )
    res["factored_memetic_global"] = {
        "zstd1": best_glob_f,
        "zstd3": eval_genome(arr, best_glob_g, "zstd3"),
        "lz4": eval_genome(arr, best_glob_g, "lz4"),
        "dim": list(best_glob_g.dim_order),
    }

    # Verify round-trip on best factored genome (global vs per-layer)
    best_fact_g = best_glob_g
    best_fact_tot = best_glob_f[0]
    for _, g, z1, _, _ in f_evaluated:
        if z1[0] < best_fact_tot:
            best_fact_tot = z1[0]
            best_fact_g = g
    buf_f = apply_genome(arr, best_fact_g)
    c_f = compress_zstd_bytes(buf_f, 1)
    m_f = serialize_index_map(best_fact_g)
    recon_f = invert_genome_from_bytes(c_f, m_f, arr.shape)
    assert np.array_equal(recon_f, arr), "Factored roundtrip mismatch!"
    print(f"  [VERIFIED BIT-EXACT] Best Factored: stream={len(c_f):,} + map={len(m_f):,} = {len(c_f)+len(m_f):,} ({100*(len(c_f)+len(m_f))/arr.nbytes:.4f}%)", flush=True)

    # --- PART B: Free 2D Tile/Block Permutations + Simulated Annealing + GA ---
    print(f"\n--- PART B: Free 2D Tile/Block Permutations + C-Simulated Annealing ---", flush=True)
    best_blk = None
    for bh, bw in tile_sizes:
        tiles = make_tiles(arr, bh, bw)  # (B, N_tiles, bh*bw)
        _, N, T = tiles.shape
        dt = tile_map_dtype(N)
        id_p = np.arange(N, dtype=dt)
        rand_p = np.random.default_rng(42).permutation(N).astype(dt)

        t0 = time.time()
        ent_comb = np.zeros(N, dtype=np.float64)
        hp_list = []
        indep_ent, indep_sa = [], []
        for b in range(B):
            eb, _, hpb = gpu_hist_features(tiles[b], k_pca=12)
            ent_comb += eb
            hp_list.append(hpb)
            pe = np.argsort(eb).astype(dt)
            indep_ent.append(pe)
            indep_sa.append(sa_order_features(hpb, init_perm=pe, steps=2_000_000, seed=900 + b).astype(dt))
        hp_comb = np.concatenate(hp_list, axis=1)
        p_ent = np.argsort(ent_comb).astype(dt)
        p_pca = np.argsort(hp_comb[:, 0]).astype(dt)
        p_sa = sa_order_features(hp_comb, init_perm=p_ent, steps=2_000_000, seed=950).astype(dt)
        p_sa_rand = sa_order_features(hp_comb, init_perm=rand_p, steps=2_000_000, seed=951).astype(dt)
        print(f"\n  Tile {bh}x{bw} ({N:,} tiles x {T:,}B, B={B}, map={N*np.dtype(dt).itemsize:,}B/plane) — GPU hist + 2M-step SA in {time.time()-t0:.2f}s", flush=True)

        blk_res = {}
        shared_cands = [
            ("identity_tiled", id_p),
            ("random_tile_perm", rand_p),
            ("tile_ent_sort", p_ent),
            ("tile_hpca1_sort", p_pca),
            ("tile_SA_2M_from_ent", p_sa),
            ("tile_SA_2M_from_rand", p_sa_rand),
        ]
        for cname, perm in shared_cands:
            z1 = eval_tile_perm_shared(tiles, perm, "zstd1")
            z3 = eval_tile_perm_shared(tiles, perm, "zstd3")
            l4 = eval_tile_perm_shared(tiles, perm, "lz4")
            blk_res[cname] = {"zstd1": z1, "zstd3": z3, "lz4": l4}
            print(
                f"    {cname:<24} | Zstd1={z1[0]:12,d} (map={z1[2]:7,d}, {100*z1[0]/arr.nbytes:.4f}%) "
                f"| Zstd3={z3[0]:12,d} ({100*z3[0]/arr.nbytes:.4f}%) | LZ4={l4[0]:12,d} ({100*l4[0]/arr.nbytes:.4f}%)",
                flush=True,
            )
            if best_blk is None or z1[0] < best_blk[0]:
                best_blk = (z1[0], f"{bh}x{bw}:{cname}", bh, bw, [perm] * B)

        if B > 1:
            for cname, ps in [("tile_indep_ent", indep_ent), ("tile_indep_SA_2M", indep_sa)]:
                z1 = eval_tile_perm_independent(tiles, ps, "zstd1")
                z3 = eval_tile_perm_independent(tiles, ps, "zstd3")
                l4 = eval_tile_perm_independent(tiles, ps, "lz4")
                blk_res[cname] = {"zstd1": z1, "zstd3": z3, "lz4": l4}
                print(
                    f"    {cname:<24} | Zstd1={z1[0]:12,d} (map={z1[2]:7,d}, {100*z1[0]/arr.nbytes:.4f}%) "
                    f"| Zstd3={z3[0]:12,d} ({100*z3[0]/arr.nbytes:.4f}%) | LZ4={l4[0]:12,d} ({100*l4[0]/arr.nbytes:.4f}%)",
                    flush=True,
                )
                if z1[0] < best_blk[0]:
                    best_blk = (z1[0], f"{bh}x{bw}:{cname}", bh, bw, ps)

        if (bh, bw) == ga_tile:
            p_ga_mem, f_ga_mem = run_tile_ga(
                f"{tag} {bh}x{bw} Memetic GA (Zstd-1)",
                tiles,
                [p_sa, p_ent, p_pca, id_p],
                codec="zstd1",
                generations=15,
                pop_size=10,
                workers=10,
                seed=990,
            )
            blk_res["tile_memetic_GA_zstd1"] = {
                "zstd1": f_ga_mem,
                "zstd3": eval_tile_perm_shared(tiles, p_ga_mem, "zstd3"),
                "lz4": eval_tile_perm_shared(tiles, p_ga_mem, "lz4"),
            }
            if f_ga_mem[0] < best_blk[0]:
                best_blk = (f_ga_mem[0], f"{bh}x{bw}:tile_memetic_GA_zstd1", bh, bw, [p_ga_mem] * B)

        res["blocks"][f"{bh}x{bw}"] = blk_res

    tot_b, wname, wbh, wbw, wperms = best_blk
    sb, mb = verify_roundtrip(arr, wbh, wbw, wperms)
    print(
        f"  [VERIFIED BIT-EXACT] Best Block ({wname}): stream={sb:,} + map={mb:,} = {sb+mb:,} ({100*(sb+mb)/arr.nbytes:.4f}%)",
        flush=True,
    )
    res["best_block_verified"] = {"name": wname, "stream": sb, "map": mb, "total": sb + mb, "exact": True}
    return res


def main():
    out = {}

    # 1. BF16 Qwen3-0.6B-Base mlp.up_proj (28, 3072, 1024, 2)
    path = sorted(
        glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B-Base/snapshots/*/*.safetensors"))
    )[0]
    with safe_open(path, framework="pt") as f:
        keys = sorted([k for k in f.keys() if k.endswith("mlp.up_proj.weight")], key=lambda s: int(s.split(".")[2]))
        bf16_arr = np.stack([f.get_tensor(k).view(torch.uint8).numpy() for k in keys], axis=0).reshape(len(keys), 3072, 1024, 2)

    out["bf16_qwen3_up"] = run_factored_and_blocks(
        "BF16 Qwen3-0.6B up_proj",
        bf16_arr,
        default_dim=(0, 1, 2, 3),
        best_dims=[(3, 2, 0, 1), (0, 3, 2, 1), (0, 3, 1, 2)],
        tile_sizes=[(128, 128), (64, 64)],
        ga_tile=(64, 64),
    )
    del bf16_arr

    # 2. FP8 Qwen3.8-27B-FP8 mlp.up_proj layers 0..3 (4, 17408, 5120, 1)
    base = sorted(glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--Qwen--Qwen3.8-27B-FP8/snapshots/*")))[0]
    wmap = json.load(open(os.path.join(base, "model.safetensors.index.json")))["weight_map"]
    fp8_tensors = []
    for l in range(4):
        k = f"model.language_model.layers.{l}.mlp.up_proj.weight"
        with safe_open(os.path.join(base, wmap[k]), framework="pt") as f:
            fp8_tensors.append(f.get_tensor(k).contiguous().view(torch.uint8).numpy())
    fp8_arr = np.stack(fp8_tensors, axis=0)[..., None]

    out["fp8_qwen38_up"] = run_factored_and_blocks(
        "FP8 Qwen3.8-27B up_proj (L=4)",
        fp8_arr,
        default_dim=(0, 1, 2, 3),
        best_dims=[(0, 1, 2, 3), (0, 2, 1, 3), (2, 0, 1, 3)],
        tile_sizes=[(128, 128), (64, 64)],
        ga_tile=(128, 128),
    )
    del fp8_arr

    os.makedirs("results", exist_ok=True)
    with open("results/supertensor_sa_and_blocks.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\nALL DONE! Saved results/supertensor_sa_and_blocks.json", flush=True)


if __name__ == "__main__":
    main()
