#!/usr/bin/env python3
"""Stage A: Extract exact per-page bit-exact compressed byte distributions (RTX 3080)
and real chronological .llctrc trace statistics (zero/const bypass rates & empirical
overwrite compressed-size deltas) across all 21 clean workloads + Llama-3 VRAM.

Memory-safe: streams one .llctrc via np.memmap and one PyTorch checkpoint at a time
so peak host RAM stays minimal while coexisting with background OpenROAD jobs.
"""
import gc
import json
import sys
import time
from pathlib import Path

import lz4.block
import numpy as np
import torch
import zstandard as zstd

sys.path.insert(0, "/home/matt/compression")
from build_hbm_real_mem_pages import CATEGORIES, OUT_DIR as PAGES_DIR, REC_DTYPE, RESULTS_DIR, TRACES_DIR, WORKLOADS, strided_indices
from hbm_moe_models import byte_probs_to_bit_probs, nibble_probs_to_bit_probs
from run_nand_evo import binary_ac_encode_block
from train_hbm_phy_7nm_memtrace_pareto import MODELS_SPEC, build_model
from train_hbm_phy_7nm_u0_vs_u1k2 import compute_copy_lru_k2
from train_v3_canonical import compute_copy_lru

OUT_DIR = Path("/home/matt/compression/hbm_sys_sim")
CKPT_DIR = RESULTS_DIR / "hbm_phy_7nm_memtrace_ckpts"


@torch.inference_mode()
def get_neural_block_bytes(model, spec: dict, blocks: np.ndarray) -> np.ndarray:
    """Return exact integer Binary AC compressed byte count (before bypass/header) per block."""
    model.eval()
    fam = spec["family"]
    cfg = spec["cfg"]
    nb, bsz = blocks.shape
    batch_sz = 8 if bsz == 4096 else 64
    out = np.empty(nb, dtype=np.int32)

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, nb, batch_sz):
            chunk = blocks[i : i + batch_sz]
            yt = torch.from_numpy(chunk.astype(np.int64)).cuda()
            if fam == "lean_k2":
                cp = compute_copy_lru_k2(
                    yt, ngrams=cfg["copy_ngrams"],
                    copy_key_bits=cfg["copy_key_bits"], copy_ways=cfg["copy_ways"],
                )
                preds, _ = model(yt, copy_precomp=cp, collect_stats=False)
                l0_hi, l0_lo, l1_hi, l1_lo = preds
                p0_hi = torch.softmax(l0_hi.float(), dim=-1).cpu().numpy()
                p1_hi = torch.softmax(l1_hi.float(), dim=-1).cpu().numpy()
                p0_lo = torch.softmax(l0_lo.float(), dim=-1).cpu().numpy()
                p1_lo = torch.softmax(l1_lo.float(), dim=-1).cpu().numpy()
                for bi in range(len(chunk)):
                    p_hi = np.empty((bsz, 16), dtype=np.float32)
                    p_lo = np.empty((bsz, 16), dtype=np.float32)
                    p_hi[0::2], p_hi[1::2] = p0_hi[bi], p1_hi[bi]
                    p_lo[0::2], p_lo[1::2] = p0_lo[bi], p1_lo[bi]
                    bp = nibble_probs_to_bit_probs(p_hi, p_lo, chunk[bi])
                    ac_b, _ = binary_ac_encode_block(chunk[bi], bp)
                    out[i + bi] = int(ac_b)
            else:
                xin = np.empty((len(chunk), bsz), dtype=np.int64)
                xin[:, 0] = 256
                xin[:, 1:] = chunk[:, :-1]
                xt = torch.from_numpy(xin).cuda()
                cp = compute_copy_lru(
                    xt, ngrams=(2, 3, 4, 6),
                    copy_key_bits=cfg["copy_key_bits"], copy_ways=cfg["copy_ways"],
                )
                preds, _, _ = model(xt, yt, copy_precomp=cp, exact_sram=True, collect_stats=False)
                probs = torch.softmax(preds.float(), dim=-1).cpu().numpy()
                for bi in range(len(chunk)):
                    bp = byte_probs_to_bit_probs(probs[bi], chunk[bi])
                    ac_b, _ = binary_ac_encode_block(chunk[bi], bp)
                    out[i + bi] = int(ac_b)
    return out


def get_classical_block_bytes(blocks: np.ndarray, codec_fn) -> np.ndarray:
    out = np.empty(len(blocks), dtype=np.int32)
    for i, blk in enumerate(blocks):
        out[i] = len(codec_fn(blk.tobytes()))
    return out


def profile_real_traces() -> dict:
    """Stream each of the 21 .llctrc traces via np.memmap (<150MB RAM) and measure:
      1. Exact 1-bit zero/const-u32 block rates on ALL complete 4KB pages & 512B blocks
         (and also across all chronologically touched accesses!).
      2. Empirical overwrite size-change dynamics when the SAME 4KB page or 512B block
         receives multiple dirty writebacks (measured directly on real before->after
         payload snapshots with LZ4 and zstd -3!).
    """
    c_lz4 = lambda b: lz4.block.compress(b, store_size=False)
    c_z3 = zstd.ZstdCompressor(level=3, write_checksum=False, write_content_size=False).compress

    profiles = {}
    for wi, w in enumerate(WORKLOADS):
        t0 = time.perf_counter()
        tp = TRACES_DIR / f"{w}.llctrc"
        arr = np.memmap(tp, dtype=REC_DTYPE, mode="r", offset=64)
        n_rec = len(arr)

        # Read addresses and flags cleanly (24 MB total per trace)
        addrs = np.array(arr["line_addr"], dtype=np.uint64)
        flags = np.array(arr["flags"], dtype=np.uint32)
        vm = np.array(arr["valid_mask"], dtype=np.uint32)
        valid_idx = np.flatnonzero(vm == 15)
        if len(valid_idx) < n_rec:
            addrs = addrs[valid_idx]
            flags = flags[valid_idx]
        else:
            valid_idx = None

        is_wr = (flags & 3) == 1
        line256 = addrs & ~np.uint64(255)
        p4k = addrs >> np.uint64(12)
        b512 = addrs >> np.uint64(9)

        # 1) Determine const-u32 status of every 256B record in small chunks
        n_v = len(addrs)
        rec_is_const = np.zeros(n_v, dtype=bool)
        rec_is_zero = np.zeros(n_v, dtype=bool)
        rec_const_val = np.zeros(n_v, dtype=np.uint32)
        for s in range(0, n_v, 50000):
            e = min(n_v, s + 50000)
            if valid_idx is None:
                d = np.array(arr["data"][s:e]).view(np.uint32)
            else:
                d = np.array(arr["data"][valid_idx[s:e]]).view(np.uint32)
            c = np.all(d == d[:, :1], axis=1)
            rec_is_const[s:e] = c
            rec_const_val[s:e] = d[:, 0]
            rec_is_zero[s:e] = c & (d[:, 0] == 0)

        # Latest occurrence per 256B line -> complete 4KB pages and complete 512B blocks
        rev_l = line256[::-1]
        u_l, rev_i = np.unique(rev_l, return_index=True)
        orig_i = (n_v - 1) - rev_i
        u_const = rec_is_const[orig_i]
        u_val = rec_const_val[orig_i]
        u_zero = rec_is_zero[orig_i]

        # Complete 4KB pages (all 16 sublines)
        u_p4 = u_l >> np.uint64(12)
        up4, fp4, cp4 = np.unique(u_p4, return_index=True, return_counts=True)
        m4 = cp4 == 16
        fs4 = fp4[m4]
        n_full4 = int(len(fs4))
        offs16 = np.arange(16, dtype=np.int64)[None, :]
        g4 = fs4[:, None] + offs16
        all_c4 = np.all(u_const[g4], axis=1)
        same_v4 = np.all(u_val[g4] == u_val[g4[:, :1]], axis=1)
        const_4k = all_c4 & same_v4
        zero_4k = np.all(u_zero[g4], axis=1)
        const_4k_pct = 100.0 * float(const_4k.sum()) / max(1, n_full4)
        zero_4k_pct = 100.0 * float(zero_4k.sum()) / max(1, n_full4)

        # Also check ALL touched 4KB pages (even partial): a page is const-u32 if ALL its observed 256B lines are identical const-u32
        # (Use sort by p4k on latest 256B lines — u_p4 is already sorted!)
        # Segment reductions via reduceat
        seg_const4 = np.logical_and.reduceat(u_const, fp4)
        seg_samev4 = np.logical_and.reduceat(u_val == np.repeat(u_val[fp4], cp4), fp4)
        touched_const_4k_pct = 100.0 * float((seg_const4 & seg_samev4).sum()) / max(1, len(up4))

        # Complete 512B blocks (both 256B sublines)
        u_b5 = u_l >> np.uint64(9)
        ub5, fp5, cp5 = np.unique(u_b5, return_index=True, return_counts=True)
        m5 = cp5 == 2
        fs5 = fp5[m5]
        n_full5 = int(len(fs5))
        c5_0, c5_1 = u_const[fs5], u_const[fs5 + 1]
        v5_0, v5_1 = u_val[fs5], u_val[fs5 + 1]
        const_512 = c5_0 & c5_1 & (v5_0 == v5_1)
        zero_512 = u_zero[fs5] & u_zero[fs5 + 1]
        const_512_pct = 100.0 * float(const_512.sum()) / max(1, n_full5)
        zero_512_pct = 100.0 * float(zero_512.sum()) / max(1, n_full5)

        seg_const5 = np.logical_and.reduceat(u_const, fp5)
        seg_samev5 = np.logical_and.reduceat(u_val == np.repeat(u_val[fp5], cp5), fp5)
        touched_const_512_pct = 100.0 * float((seg_const5 & seg_samev5).sum()) / max(1, len(ub5))

        # Dynamic access-weighted const-256B rate
        dyn_const_rec_pct = 100.0 * float(rec_is_const.sum()) / max(1, n_v)
        dyn_zero_rec_pct = 100.0 * float(rec_is_zero.sum()) / max(1, n_v)

        # 2) Measure REAL empirical overwrite size changes on repeated dirty writebacks!
        # Track up to 128 multi-written 4KB pages and 256 multi-written 512B blocks
        wr_pos = np.flatnonzero(is_wr)
        wr_p4 = p4k[wr_pos]
        wr_b5 = b512[wr_pos]
        up4_wr, cp4_wr = np.unique(wr_p4, return_counts=True)
        hot_p4 = up4_wr[cp4_wr >= 2]
        if len(hot_p4) > 128:
            hot_p4 = hot_p4[strided_indices(len(hot_p4), 128)]
        hot_p4_set = set(hot_p4.tolist())

        ub5_wr, cp5_wr = np.unique(wr_b5, return_counts=True)
        hot_b5 = ub5_wr[cp5_wr >= 2]
        if len(hot_b5) > 256:
            hot_b5 = hot_b5[strided_indices(len(hot_b5), 256)]
        hot_b5_set = set(hot_b5.tolist())

        # Reconstruct live snapshots for hot pages/blocks and measure deltas on each writeback
        p4_buf = {}
        p4_prev_b = {}  # (lz4_bursts, z3_bursts)
        d4_lz4, d4_z3 = [], []

        b5_buf = {}
        b5_prev_b = {}
        d5_lz4, d5_z3 = [], []

        # Single fast scan over records touching hot pages/blocks
        # Pre-filter indices via np.isin (fast vectorized)
        mask_hot = np.isin(p4k, hot_p4) | np.isin(b512, hot_b5)
        hot_idx = np.flatnonzero(mask_hot)
        # Cap at 40,000 events so profiling takes <2s per trace
        if len(hot_idx) > 40000:
            hot_idx = hot_idx[:40000]

        for k_i in hot_idx:
            raw_i = int(valid_idx[k_i]) if valid_idx is not None else int(k_i)
            a = int(addrs[k_i])
            wflag = bool(is_wr[k_i])
            pg = a >> 12
            sub16 = (a >> 8) & 15
            blk5 = a >> 9
            sub2 = (a >> 8) & 1
            dat = np.array(arr["data"][raw_i], dtype=np.uint8)

            if pg in hot_p4_set:
                buf = p4_buf.get(pg)
                if buf is None:
                    buf = np.zeros((16, 256), dtype=np.uint8)
                    p4_buf[pg] = buf
                buf[sub16] = dat
                if wflag:
                    raw_b = buf.tobytes()
                    l_b = min(128, (min(len(c_lz4(raw_b)), 4096) + 4 + 31) // 32)
                    if l_b > 126:
                        l_b = 128
                    z_b = min(128, (min(len(c_z3(raw_b)), 4100) + 31) // 32)
                    if z_b > 126:
                        z_b = 128
                    prev = p4_prev_b.get(pg)
                    if prev is not None:
                        d4_lz4.append(l_b - prev[0])
                        d4_z3.append(z_b - prev[1])
                    p4_prev_b[pg] = (l_b, z_b)

            if blk5 in hot_b5_set:
                buf5 = b5_buf.get(blk5)
                if buf5 is None:
                    buf5 = np.zeros((2, 256), dtype=np.uint8)
                    b5_buf[blk5] = buf5
                buf5[sub2] = dat
                if wflag:
                    raw_b = buf5.tobytes()
                    l_b = min(16, (min(len(c_lz4(raw_b)), 512) + 2 + 31) // 32)
                    if l_b > 15:
                        l_b = 16
                    z_b = min(16, (min(len(c_z3(raw_b)), 514) + 31) // 32)
                    if z_b > 15:
                        z_b = 16
                    prev = b5_prev_b.get(blk5)
                    if prev is not None:
                        d5_lz4.append(l_b - prev[0])
                        d5_z3.append(z_b - prev[1])
                    b5_prev_b[blk5] = (l_b, z_b)

        def _ow_stats(deltas):
            if not deltas:
                return {"n_ow": 0, "p_grow": 0.0, "p_shrink": 0.0, "p_same": 1.0, "std_delta_bursts": 0.0, "mean_abs_delta_bursts": 0.0}
            a = np.array(deltas, dtype=np.float64)
            return {
                "n_ow": int(len(a)),
                "p_grow": round(float(np.mean(a > 0)), 4),
                "p_shrink": round(float(np.mean(a < 0)), 4),
                "p_same": round(float(np.mean(a == 0)), 4),
                "std_delta_bursts": round(float(np.std(a)), 3),
                "mean_abs_delta_bursts": round(float(np.mean(np.abs(a))), 3),
            }

        profiles[w] = {
            "category": CATEGORIES[w],
            "n_valid_records": int(n_v),
            "n_writebacks": int(is_wr.sum()),
            "write_frac_pct": round(100.0 * float(is_wr.sum()) / max(1, n_v), 2),
            "unique_4kb_pages": int(len(up4)),
            "complete_4kb_pages": int(n_full4),
            "unique_512b_blocks": int(len(ub5)),
            "complete_512b_blocks": int(n_full5),
            "const_u32_4kb_complete_pct": round(const_4k_pct, 2),
            "zero_4kb_complete_pct": round(zero_4k_pct, 2),
            "const_u32_4kb_touched_pct": round(touched_const_4k_pct, 2),
            "const_u32_512b_complete_pct": round(const_512_pct, 2),
            "zero_512b_complete_pct": round(zero_512_pct, 2),
            "const_u32_512b_touched_pct": round(touched_const_512_pct, 2),
            "dyn_const_256b_rec_pct": round(dyn_const_rec_pct, 2),
            "dyn_zero_256b_rec_pct": round(dyn_zero_rec_pct, 2),
            "overwrite_4kb_lz4": _ow_stats(d4_lz4),
            "overwrite_4kb_zstd3": _ow_stats(d4_z3),
            "overwrite_512b_lz4": _ow_stats(d5_lz4),
            "overwrite_512b_zstd3": _ow_stats(d5_z3),
        }
        del arr
        print(
            f"  [TRACE {wi+1:2d}/21] {w:22s} | 4KB_const={const_4k_pct:5.1f}% 512B_const={const_512_pct:5.1f}% "
            f"| wr={profiles[w]['write_frac_pct']:4.1f}% | OW4_z3 grow={profiles[w]['overwrite_4kb_zstd3']['p_grow']:.2f} "
            f"std={profiles[w]['overwrite_4kb_zstd3']['std_delta_bursts']:.1f}B "
            f"| OW5_z3 grow={profiles[w]['overwrite_512b_zstd3']['p_grow']:.2f} ({time.perf_counter()-t0:.1f}s)",
            flush=True,
        )
    return profiles


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()

    # 1) Load exact deterministic strided eval sets matching build_hbm_real_mem_pages & train_hbm_phy_7nm_memtrace_pareto
    eval4, eval512 = {}, {}
    for w in WORKLOADS:
        te = np.fromfile(PAGES_DIR / f"{w}_test_4kb.bin", dtype=np.uint8).reshape(-1, 4096)
        eval4[w] = te[strided_indices(len(te), 64)]
        eval512[w] = te[strided_indices(len(te), 32)].reshape(-1, 512)

    vdir = PAGES_DIR / "gpu_vram"
    vram_sets = {}
    for vn, fn in [("llama3_weights_bf16", "llama3_weights_bf16_4kb.bin"), ("llama3_kv_bf16", "llama3_kv_bf16_4kb.bin")]:
        arr = np.fromfile(vdir / fn, dtype=np.uint8).reshape(-1, 4096)
        # Evaluate ALL available pages for 4KB (320 weights / 256 KV) and 64 strided pages (512 blocks) for 512B!
        # Also record exact 64/32 strided indices for 1:1 verification against Pareto report
        vram_sets[vn] = (arr, arr[strided_indices(len(arr), 64)].reshape(-1, 512))

    arrays_to_save = {}
    summary = {"classical": {}, "neural_intra": {}, "llama3_vram": {}}

    # 2) Classical codecs: LZ4, zstd -3, zstd -19
    print("=== 1. Extracting exact per-block compressed byte counts: Classical Codecs ===", flush=True)
    c_lz4 = lambda b: lz4.block.compress(b, store_size=False)
    c_z3 = zstd.ZstdCompressor(level=3, write_checksum=False, write_content_size=False).compress
    c_z19 = zstd.ZstdCompressor(level=19, write_checksum=False, write_content_size=False).compress

    for cname, fn, is_framed in [("LZ4", c_lz4, False), ("zstd_-3", c_z3, True), ("zstd_-19", c_z19, True)]:
        t0 = time.perf_counter()
        b4_list, b5_list = [], []
        for w in WORKLOADS:
            c4 = get_classical_block_bytes(eval4[w], fn)
            c5 = get_classical_block_bytes(eval512[w], fn)
            arrays_to_save[f"{cname}__{w}__4kb"] = c4
            arrays_to_save[f"{cname}__{w}__512b"] = c5
            if CATEGORIES[w] != "adversarial_crypto":
                eff4 = np.minimum(c4, 4096 + 4) if is_framed else (np.minimum(c4, 4096) + 4)
                eff5 = np.minimum(c5, 512 + 2) if is_framed else (np.minimum(c5, 512) + 2)
                b4_list.append(float(eff4.sum() * 8.0 / (len(c4) * 4096.0)))
                b5_list.append(float(eff5.sum() * 8.0 / (len(c5) * 512.0)))
        for vn, (vp4, vp5) in vram_sets.items():
            c4 = get_classical_block_bytes(vp4, fn)
            c5 = get_classical_block_bytes(vp5, fn)
            arrays_to_save[f"{cname}__{vn}__4kb"] = c4
            arrays_to_save[f"{cname}__{vn}__512b"] = c5
        avg20_4 = float(np.mean(b4_list))
        avg20_5 = float(np.mean(b5_list))
        summary["classical"][cname] = {"avg20_4kb_bpb": round(avg20_4, 4), "avg20_512b_bpb": round(avg20_5, 4)}
        print(f"  [{cname:10s}] avg20 4KB={avg20_4:.4f} ({8/avg20_4:.2f}x) | 512B={avg20_5:.4f} ({8/avg20_5:.2f}x) ({time.perf_counter()-t0:.1f}s)", flush=True)

    # 3) Neural Pareto models from Stage 1 checkpoints on RTX 3080 (one checkpoint at a time!)
    print("\n=== 2. Extracting exact per-block Binary AC byte counts: 5 Neural Pareto Models (RTX 3080) ===", flush=True)
    for spec in MODELS_SPEC:
        tag = spec["tag"]
        t0 = time.perf_counter()
        ckpt = torch.load(CKPT_DIR / f"S1_{tag}.pt", map_location="cuda", weights_only=False)
        model = build_model(spec)
        model.load_state_dict(ckpt["state_dict"])
        del ckpt

        b4_list, b5_list = [], []
        for w in WORKLOADS:
            c4 = get_neural_block_bytes(model, spec, eval4[w])
            c5 = get_neural_block_bytes(model, spec, eval512[w])
            arrays_to_save[f"{tag}__{w}__4kb"] = c4
            arrays_to_save[f"{tag}__{w}__512b"] = c5
            if CATEGORIES[w] != "adversarial_crypto":
                b4 = float((np.minimum(c4, 4096).sum() * 8.0 + len(c4) * 32.0) / (len(c4) * 4096.0))
                b5 = float((np.minimum(c5, 512).sum() * 8.0 + len(c5) * 16.0) / (len(c5) * 512.0))
                b4_list.append(b4)
                b5_list.append(b5)

        vram_s = {}
        for vn, (vp4, vp5) in vram_sets.items():
            c4 = get_neural_block_bytes(model, spec, vp4)
            c5 = get_neural_block_bytes(model, spec, vp5)
            arrays_to_save[f"{tag}__{vn}__4kb"] = c4
            arrays_to_save[f"{tag}__{vn}__512b"] = c5
            b4 = float((np.minimum(c4, 4096).sum() * 8.0 + len(c4) * 32.0) / (len(c4) * 4096.0))
            b5 = float((np.minimum(c5, 512).sum() * 8.0 + len(c5) * 16.0) / (len(c5) * 512.0))
            vram_s[vn] = {"bpb_4kb": round(b4, 4), "bpb_512b": round(b5, 4)}

        avg20_4 = float(np.mean(b4_list))
        avg20_5 = float(np.mean(b5_list))
        summary["neural_intra"][tag] = {"avg20_4kb_bpb": round(avg20_4, 4), "avg20_512b_bpb": round(avg20_5, 4), "vram": vram_s}
        print(
            f"  [{tag:18s}] avg20 4KB={avg20_4:.4f} ({8/avg20_4:.2f}x) | 512B={avg20_5:.4f} ({8/avg20_5:.2f}x) "
            f"| VRAM W={vram_s['llama3_weights_bf16']['bpb_4kb']:.4f} KV={vram_s['llama3_kv_bf16']['bpb_4kb']:.4f} ({time.perf_counter()-t0:.1f}s)",
            flush=True,
        )
        del model
        gc.collect()
        torch.cuda.empty_cache()

    np.savez_compressed(OUT_DIR / "page_byte_dists.npz", **arrays_to_save)
    print(f"Saved {len(arrays_to_save)} exact per-block byte distributions -> {OUT_DIR / 'page_byte_dists.npz'}", flush=True)

    # 4) Stream all 21 real .llctrc traces for zero/const bypass rates & empirical overwrite deltas
    print("\n=== 3. Profiling all 21 real .llctrc traces (zero/const bypass & overwrite deltas) ===", flush=True)
    profiles = profile_real_traces()
    out_prof = {"summary_check": summary, "workloads": profiles}
    (OUT_DIR / "trace_profile_21wl.json").write_text(json.dumps(out_prof, indent=2))
    print(f"\n=== Stage A COMPLETE in {time.perf_counter()-t_all:.1f}s -> {OUT_DIR / 'trace_profile_21wl.json'} ===", flush=True)


if __name__ == "__main__":
    main()
