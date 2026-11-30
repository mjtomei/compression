#!/usr/bin/env python3
"""
Phase 3: Free Tile/Block Permutations across layers & coordinates on BF16 (Qwen3-0.6B-Base)
and FP8 (Qwen3.8-27B-FP8).

Unlike factored axis permutations (perm_L, perm_D_out, perm_D_in), free block permutation
partitions the supertensor into non-overlapping 2D tiles (e.g., 64x64 or 128x128) and allows
ANY tile from ANY layer and coordinate to sit adjacent to ANY other tile — paying exact
tile-index map storage and verifying bit-exact round-trip reconstruction.

Zero per-field bit manipulation — purely raw uint8 bytes.
"""

import glob
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from safetensors import safe_open

from supertensor_ga_reorder import (
    compress_lz4_size,
    compress_zstd_bytes,
    compress_zstd_size,
    decompress_zstd_bytes,
    mutate_perm,
    ox1_crossover,
)


def make_tiles(arr4d: np.ndarray, bh: int, bw: int):
    """
    arr4d: (L, D_out, D_in, B) uint8
    Returns tiles per byte-plane: shape (B, N_tiles, bh * bw) uint8, C-contiguous
    where N_tiles = L * (D_out // bh) * (D_in // bw).
    """
    L, H, W, B = arr4d.shape
    assert H % bh == 0 and W % bw == 0, f"Shape {(H, W)} not divisible by {(bh, bw)}"
    nh, nw = H // bh, W // bw
    # (L, nh, bh, nw, bw, B) -> (B, L, nh, nw, bh, bw) -> (B, N_tiles, tile_bytes)
    t = arr4d.reshape(L, nh, bh, nw, bw, B).transpose(5, 0, 1, 3, 2, 4)
    return np.ascontiguousarray(t.reshape(B, L * nh * nw, bh * bw))


def unmake_tiles(tiles: np.ndarray, orig_shape: tuple[int, int, int, int], bh: int, bw: int) -> np.ndarray:
    L, H, W, B = orig_shape
    nh, nw = H // bh, W // bw
    t = tiles.reshape(B, L, nh, nw, bh, bw).transpose(1, 2, 4, 3, 5, 0)
    return np.ascontiguousarray(t.reshape(orig_shape))


def tile_map_dtype(n_tiles: int):
    return np.uint16 if n_tiles <= 65535 else np.uint32


def eval_tile_perm_shared(tiles: np.ndarray, perm: np.ndarray, codec: str = "zstd1") -> tuple[int, int, int]:
    """Apply same tile permutation to all byte-planes (B outermost), return (total, stream, map)."""
    buf = np.ascontiguousarray(tiles[:, perm, :])
    stream = compress_zstd_size(buf, 1) if codec == "zstd1" else (
        compress_zstd_size(buf, 3) if codec == "zstd3" else compress_lz4_size(buf)
    )
    dt = tile_map_dtype(len(perm))
    map_sz = 4 if np.array_equal(perm, np.arange(len(perm), dtype=perm.dtype)) else 4 + len(perm) * np.dtype(dt).itemsize
    return stream + map_sz, stream, map_sz


def eval_tile_perm_independent(tiles: np.ndarray, perms: list[np.ndarray], codec: str = "zstd1") -> tuple[int, int, int]:
    """Apply independent tile permutation per byte-plane, return (total, stream, map)."""
    B = tiles.shape[0]
    parts = [tiles[b, perms[b], :] for b in range(B)]
    buf = np.ascontiguousarray(np.stack(parts, axis=0))
    stream = compress_zstd_size(buf, 1) if codec == "zstd1" else (
        compress_zstd_size(buf, 3) if codec == "zstd3" else compress_lz4_size(buf)
    )
    dt = tile_map_dtype(tiles.shape[1])
    map_sz = 4 + B * tiles.shape[1] * np.dtype(dt).itemsize
    return stream + map_sz, stream, map_sz


def compute_tile_seriations(tiles: np.ndarray):
    """
    Pure raw-byte tile histograms (no float knowledge):
    - per-plane histograms (N_tiles, 256) and combined histograms (N_tiles, B*256)
    - entropy sort, PCA-1 sort, and fast quantized k-means / bucketed nearest-neighbor TSP seriation.
    """
    B, N, T = tiles.shape
    t0 = time.time()
    hists = np.zeros((B, N, 256), dtype=np.float32)
    chunk = 2048
    for b in range(B):
        for s in range(0, N, chunk):
            e = min(N, s + chunk)
            sub = tiles[b, s:e]
            offs = (np.arange(e - s, dtype=np.int32) * 256)[:, None]
            cnt = np.bincount((sub.astype(np.int32) + offs).ravel(), minlength=(e - s) * 256)
            hists[b, s:e] = cnt.reshape(e - s, 256) / float(T)

    dt = tile_map_dtype(N)
    # Combined features across byte-planes
    comb = hists.transpose(1, 0, 2).reshape(N, B * 256)
    p_comb = comb + 1e-12
    ent_comb = -(p_comb * np.log2(p_comb)).sum(axis=1)
    perm_comb_ent = np.argsort(ent_comb).astype(dt)

    fc = comb - comb.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(fc, full_matrices=False)
    proj = fc @ vt[:8].T  # top 8 PCs for fast NN/hilbert-like seriation
    perm_comb_pca1 = np.argsort(proj[:, 0]).astype(dt)

    # Fast greedy nearest-neighbor seriation in 8D PCA space (on GPU via torch for instant speed!)
    def fast_nn_seriation(vecs: np.ndarray, start_idx: int) -> np.ndarray:
        v = torch.from_numpy(vecs.astype(np.float32)).cuda()
        v = v / (v.norm(dim=1, keepdim=True) + 1e-9)
        n = v.shape[0]
        visited = torch.zeros(n, dtype=torch.bool, device="cuda")
        order = np.empty(n, dtype=np.int64)
        cur = int(start_idx)
        for step in range(n):
            order[step] = cur
            visited[cur] = True
            if step == n - 1:
                break
            sims = v @ v[cur]
            sims[visited] = -1e9
            cur = int(torch.argmax(sims).item())
        return order.astype(dt)

    # Also build per-plane independent seriations
    indep_ent = []
    indep_pca1 = []
    indep_nn = []
    for b in range(B):
        hb = hists[b]
        pb = hb + 1e-12
        eb = -(pb * np.log2(pb)).sum(axis=1)
        pe = np.argsort(eb).astype(dt)
        indep_ent.append(pe)
        fcb = hb - hb.mean(axis=0, keepdims=True)
        _, _, vtb = np.linalg.svd(fcb, full_matrices=False)
        proj_b = fcb @ vtb[:8].T
        indep_pca1.append(np.argsort(proj_b[:, 0]).astype(dt))
        if N <= 25000:
            indep_nn.append(fast_nn_seriation(proj_b, int(pe[0])))
        else:
            indep_nn.append(np.argsort(proj_b[:, 0]).astype(dt))

    perm_comb_nn = fast_nn_seriation(proj, int(perm_comb_ent[0])) if N <= 25000 else perm_comb_pca1.copy()
    print(f"  Computed tile seriations (N={N}, tile={T}B, B={B}) in {time.time()-t0:.2f}s", flush=True)
    return {
        "shared_ent": perm_comb_ent,
        "shared_pca1": perm_comb_pca1,
        "shared_nn": perm_comb_nn,
        "indep_ent": indep_ent,
        "indep_pca1": indep_pca1,
        "indep_nn": indep_nn,
    }


def run_tile_ga(
    name: str,
    tiles: np.ndarray,
    init_perms: list[np.ndarray],
    codec: str = "zstd1",
    generations: int = 20,
    pop_size: int = 10,
    workers: int = 8,
    seed: int = 777,
):
    rng = np.random.default_rng(seed)
    N = tiles.shape[1]
    pop = [p.copy() for p in init_perms[:pop_size]]
    while len(pop) < pop_size:
        parent = pop[int(rng.integers(0, len(init_perms)))]
        pop.append(mutate_perm(parent, rng, scale=0.8))

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        fits = list(ex.map(lambda p: eval_tile_perm_shared(tiles, p, codec), pop))
        order = np.argsort([f[0] for f in fits])
        pop = [pop[i] for i in order]
        fits = [fits[i] for i in order]
        init_best = fits[0]
        print(
            f"  [{name}] Gen  0: total={fits[0][0]:12,d} (stream={fits[0][1]:12,d} + map={fits[0][2]:6,d}) "
            f"[{100*fits[0][0]/tiles.nbytes:.4f}%]",
            flush=True,
        )
        for gen in range(1, generations + 1):
            scale = max(0.10, 1.0 - 0.90 * (gen / generations))
            cands = []
            while len(cands) < pop_size - 2:
                t1 = min(rng.choice(pop_size, size=3, replace=False))
                if rng.random() < 0.35:
                    t2 = min(rng.choice(pop_size, size=3, replace=False))
                    ch = ox1_crossover(pop[t1], pop[t2], rng)
                    if rng.random() < 0.85:
                        ch = mutate_perm(ch, rng, scale=scale)
                else:
                    ch = mutate_perm(pop[t1], rng, scale=scale)
                cands.append(ch)
            cfits = list(ex.map(lambda p: eval_tile_perm_shared(tiles, p, codec), cands))
            all_pop = [pop[0].copy(), pop[1].copy()] + cands
            all_fits = [fits[0], fits[1]] + cfits
            order = np.argsort([f[0] for f in all_fits])
            pop = [all_pop[i] for i in order]
            fits = [all_fits[i] for i in order]
            if gen % 5 == 0 or gen == generations:
                print(
                    f"  [{name}] Gen {gen:2d}: total={fits[0][0]:12,d} (stream={fits[0][1]:12,d} + map={fits[0][2]:6,d}) "
                    f"[{100*fits[0][0]/tiles.nbytes:.4f}%] delta={fits[0][0]-init_best[0]:+9,d} B ({time.time()-t0:.1f}s)",
                    flush=True,
                )
    return pop[0], fits[0]


def verify_roundtrip(arr4d: np.ndarray, bh: int, bw: int, perms: list[np.ndarray]):
    tiles = make_tiles(arr4d, bh, bw)
    B = tiles.shape[0]
    reordered = np.ascontiguousarray(np.stack([tiles[b, perms[b], :] for b in range(B)], axis=0))
    comp = compress_zstd_bytes(reordered, 1)
    decomp = decompress_zstd_bytes(comp, reordered.nbytes).reshape(reordered.shape)
    inv_tiles = np.empty_like(decomp)
    for b in range(B):
        inv = np.argsort(perms[b])
        inv_tiles[b] = decomp[b, inv, :]
    recon = unmake_tiles(inv_tiles, arr4d.shape, bh, bw)
    assert np.array_equal(recon, arr4d), "Block permutation round-trip mismatch!"
    dt = tile_map_dtype(tiles.shape[1])
    map_bytes = 4 + B * tiles.shape[1] * np.dtype(dt).itemsize
    return len(comp), map_bytes


def run_suite(label: str, arr4d: np.ndarray, tile_sizes: list[tuple[int, int]], ga_tile: tuple[int, int]):
    print(f"\n{'='*86}", flush=True)
    print(f"FREE TILE/BLOCK PERMUTATIONS: {label} | shape={arr4d.shape} ({arr4d.nbytes/1e6:.2f} MB)", flush=True)
    print(f"{'='*86}", flush=True)
    results = {}
    best_overall = None

    for bh, bw in tile_sizes:
        tiles = make_tiles(arr4d, bh, bw)
        B, N, T = tiles.shape
        dt = tile_map_dtype(N)
        id_p = np.arange(N, dtype=dt)
        rng = np.random.default_rng(42)
        rand_p = rng.permutation(N).astype(dt)
        ser = compute_tile_seriations(tiles)

        print(f"\n--- Tile {bh}x{bw} ({N:,} tiles x {T:,}B per plane, B={B}, map={N*np.dtype(dt).itemsize:,}B/plane) ---", flush=True)
        entries = {}
        cands_shared = [
            ("identity_tiled", id_p),
            ("random_tile_perm", rand_p),
            ("ser_shared_ent", ser["shared_ent"]),
            ("ser_shared_pca1", ser["shared_pca1"]),
            ("ser_shared_nn", ser["shared_nn"]),
        ]
        for cname, p in cands_shared:
            z1 = eval_tile_perm_shared(tiles, p, "zstd1")
            z3 = eval_tile_perm_shared(tiles, p, "zstd3")
            l4 = eval_tile_perm_shared(tiles, p, "lz4")
            entries[cname] = {"zstd1": z1, "zstd3": z3, "lz4": l4}
            print(
                f"  {cname:<22} | Zstd1={z1[0]:12,d} (map={z1[2]:7,d}, {100*z1[0]/arr4d.nbytes:.4f}%) "
                f"| Zstd3={z3[0]:12,d} ({100*z3[0]/arr4d.nbytes:.4f}%) | LZ4={l4[0]:12,d} ({100*l4[0]/arr4d.nbytes:.4f}%)",
                flush=True,
            )
            if best_overall is None or z1[0] < best_overall[0]:
                best_overall = (z1[0], f"{bh}x{bw}:{cname}", bh, bw, [p] * B)

        if B > 1:
            for cname, ps in [
                ("ser_indep_ent", ser["indep_ent"]),
                ("ser_indep_pca1", ser["indep_pca1"]),
                ("ser_indep_nn", ser["indep_nn"]),
            ]:
                z1 = eval_tile_perm_independent(tiles, ps, "zstd1")
                z3 = eval_tile_perm_independent(tiles, ps, "zstd3")
                l4 = eval_tile_perm_independent(tiles, ps, "lz4")
                entries[cname] = {"zstd1": z1, "zstd3": z3, "lz4": l4}
                print(
                    f"  {cname:<22} | Zstd1={z1[0]:12,d} (map={z1[2]:7,d}, {100*z1[0]/arr4d.nbytes:.4f}%) "
                    f"| Zstd3={z3[0]:12,d} ({100*z3[0]/arr4d.nbytes:.4f}%) | LZ4={l4[0]:12,d} ({100*l4[0]/arr4d.nbytes:.4f}%)",
                    flush=True,
                )
                if z1[0] < best_overall[0]:
                    best_overall = (z1[0], f"{bh}x{bw}:{cname}", bh, bw, ps)

        if (bh, bw) == ga_tile:
            # Pure Black-Box GA from identity/random tiles
            p_ga_pure, f_ga_pure = run_tile_ga(
                f"{label} {bh}x{bw} Pure GA (Zstd-1)", tiles, [id_p, rand_p], codec="zstd1", generations=20, pop_size=10, workers=8, seed=701
            )
            p_ga_lz4, f_ga_lz4 = run_tile_ga(
                f"{label} {bh}x{bw} Pure GA (LZ4)", tiles, [id_p, rand_p], codec="lz4", generations=20, pop_size=10, workers=8, seed=702
            )
            p_ga_mem, f_ga_mem = run_tile_ga(
                f"{label} {bh}x{bw} Memetic GA (Zstd-1)",
                tiles,
                [ser["shared_nn"], ser["shared_ent"], ser["shared_pca1"], p_ga_pure],
                codec="zstd1",
                generations=20,
                pop_size=10,
                workers=8,
                seed=703,
            )
            entries["ga_pure_zstd1"] = {"zstd1": f_ga_pure, "lz4": eval_tile_perm_shared(tiles, p_ga_pure, "lz4")}
            entries["ga_pure_lz4"] = {"lz4": f_ga_lz4, "zstd1": eval_tile_perm_shared(tiles, p_ga_lz4, "zstd1")}
            entries["ga_memetic_zstd1"] = {
                "zstd1": f_ga_mem,
                "zstd3": eval_tile_perm_shared(tiles, p_ga_mem, "zstd3"),
                "lz4": eval_tile_perm_shared(tiles, p_ga_mem, "lz4"),
            }
            if f_ga_mem[0] < best_overall[0]:
                best_overall = (f_ga_mem[0], f"{bh}x{bw}:ga_memetic_zstd1", bh, bw, [p_ga_mem] * B)

        results[f"{bh}x{bw}"] = entries

    # Bit-exact roundtrip verification on winner
    tot, wname, wbh, wbw, wperms = best_overall
    stream_b, map_b = verify_roundtrip(arr4d, wbh, wbw, wperms)
    print(
        f"\n  ROUND-TRIP VERIFIED ({label} winner={wname}): "
        f"stream={stream_b:,} + map={map_b:,} = {stream_b+map_b:,} ({100*(stream_b+map_b)/arr4d.nbytes:.4f}%) | EXACT=True",
        flush=True,
    )
    results["winner"] = {"name": wname, "stream": stream_b, "map": map_b, "total": stream_b + map_b, "exact": True}
    return results


def main():
    out = {}

    # 1. BF16 Qwen3-0.6B-Base mlp.up_proj (28, 3072, 1024, 2)
    path = sorted(
        glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B-Base/snapshots/*/*.safetensors"))
    )[0]
    with safe_open(path, framework="pt") as f:
        keys = sorted([k for k in f.keys() if k.endswith("mlp.up_proj.weight")], key=lambda s: int(s.split(".")[2]))
        bf16_arr = np.stack([f.get_tensor(k).view(torch.uint8).numpy() for k in keys], axis=0).reshape(len(keys), 3072, 1024, 2)
    out["bf16_qwen3_up"] = run_suite("BF16 Qwen3-0.6B up_proj", bf16_arr, tile_sizes=[(128, 128), (64, 64)], ga_tile=(64, 64))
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
    out["fp8_qwen38_up"] = run_suite("FP8 Qwen3.8-27B up_proj (L=4)", fp8_arr, tile_sizes=[(128, 128), (64, 64)], ga_tile=(128, 128))
    del fp8_arr

    os.makedirs("results", exist_ok=True)
    with open("results/supertensor_block_perm.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\nSaved results to results/supertensor_block_perm.json", flush=True)


if __name__ == "__main__":
    main()
