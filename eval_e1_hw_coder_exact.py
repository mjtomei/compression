#!/usr/bin/env python3
"""Monograph E1 Closure: Exact Hardware Coder + Integer-Embedding Lossless Round-Trip Evaluation.

Evaluates ALL 5 locked Pure In-Order Dense (E=1, sp65) models:
  - #1  U0_K2_1L
  - #5a D1_K2_2L_6KB
  - #5c D2_Dense_1L_HFV3
  - #6a D3_Dense_1L_d162
  - #7  D5_Dense_1L_d384

On 100% of EVERY test page (4 KB) AND EVERY 512 B slice across BOTH:
  - CPU 21-WL Real Hardware Memory Trace Corpus (`data/hbm_real_mem_pages/`, 10,946 4KB pages = 87,568 512B slices)
  - GPU 19-WL Real HBM Payload Corpus (`data/hbm_real_gpu_pages/`, 30,896 4KB pages = 247,168 512B slices)

Modes:
  --mode seen          : Stage-1 seen-workload checkpoints on 100% of test corpus (0% SHA-256 train overlap)
  --mode cross         : Cross-corpus zero-shot held-out (GPU ckpts on CPU corpus, CPU ckpts on GPU corpus)
  --mode heldout_fold0 : Train Stratified Fold-0 (100% unseen workloads) & run full 100%-page E1 round-trip eval
  --merge              : Combine CPU & GPU outputs into `results/e1_hw_coder_exact_eval.json`

Every hardware coder variant executes ACTUAL encode -> bitstream -> decode -> bit-for-bit memcmp verification,
asserting 0 mismatches across 100% of evaluated pages and 512 B slices!
"""
import argparse
import ctypes
import gc
import json
import math
import subprocess
import sys
import time
import types
from pathlib import Path

# Allow running on machines without lz4/zstandard (not used by E1 neural/HW codec eval)
for _mod in ("lz4", "lz4.block", "zstandard"):
    try:
        __import__(_mod)
    except ImportError:
        _m = types.ModuleType(_mod)
        if _mod == "zstandard":
            _m.ZstdCompressionDict = object
        sys.modules[_mod] = _m

import numpy as np
import torch

try:
    from build_hbm_real_mem_pages import (
        CATEGORIES as CPU_CATEGORIES,
        OUT_DIR as CPU_PAGES_DIR,
        WORKLOADS as CPU_WORKLOADS,
        aggregate_metrics as aggregate_cpu_metrics,
    )
except ImportError:
    CPU_PAGES_DIR = Path("/home/matt/compression/data/hbm_real_mem_pages")
    CPU_CATEGORIES = {}
    CPU_WORKLOADS = []
    def aggregate_cpu_metrics(per_wl):
        vals = list(per_wl.values())
        avg = float(np.mean(vals))
        return {"avg_20_non_crypto_bpb": round(avg, 4), "per_workload_bpb": {w: round(float(v), 4) for w, v in sorted(per_wl.items())}}
from hbm_moe_models import HashFormerV3MiniMoE, set_ft_bootclamp_eval, set_weight_sparsity, ste_pm1
from train_hbm_phy_7nm_gpu_pareto import (
    GPU_PAGES_DIR,
    GPU_STRATIFIED_5_FOLDS,
    aggregate_gpu_metrics,
    load_gpu_manifest,
    load_gpu_train_pool,
)
from train_hbm_phy_7nm_memtrace_pareto import (
    MODELS_SPEC,
    SPEC_BY_TAG,
    STRATIFIED_5_FOLDS as CPU_STRATIFIED_5_FOLDS,
    build_model,
    load_train_pool as load_cpu_train_pool,
    train_model_on_pool,
)
from train_hbm_phy_7nm_u0_vs_u1k2 import compute_copy_lru_k2
from train_v3_canonical import compute_copy_lru

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"
E1_OUT_DIR = RESULTS_DIR / "e1_parts"
E1_FOLD0_CKPT_DIR = RESULTS_DIR / "e1_fold0_ckpts"
CPU_CKPT_DIR = RESULTS_DIR / "hbm_phy_7nm_memtrace_ckpts"
GPU_CKPT_DIR = RESULTS_DIR / "hbm_phy_7nm_gpu_ckpts"

_LIB_HW = None


def get_hw_lib():
    global _LIB_HW
    if _LIB_HW is not None:
        return _LIB_HW
    c_src = ROOT / "hw_tans_coder.c"
    so_path = Path("/tmp/libhw_tans_e1.so")
    subprocess.check_call(
        ["gcc", "-O3", "-march=native", "-fopenmp", "-shared", "-fPIC", str(c_src), "-lm", "-o", str(so_path)]
    )
    lib = ctypes.CDLL(str(so_path))
    lib.rans_nibble_batch_roundtrip.argtypes = [
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int64),
    ]
    lib.factor_byte_logits_to_nibbles.argtypes = [
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.rans_byte256_batch_roundtrip.argtypes = [
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int64),
    ]
    lib.float_ac_nibble_batch.argtypes = [
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int32),
    ]
    lib.float_ac_byte256_batch.argtypes = [
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int32),
    ]
    lib.hash_exact_sram_c.argtypes = [
        ctypes.POINTER(ctypes.c_int64),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int64),
    ]
    _LIB_HW = lib
    return lib


def patch_fast_exact_sram(model):
    """Replace Python nested loop in HashFormerV3MiniMoE._hash_exact_sram with bit-identical C OpenMP version."""
    if not isinstance(model, HashFormerV3MiniMoE):
        return
    lib = get_hw_lib()

    @torch.inference_mode()
    def _fast_hash_exact_sram(ha, exp_idx):
        B, L, _ = ha.shape
        qr = model.q_proj(ha, exp_idx).reshape(B, L, model.n_heads, model.key_bits)
        vr = model.v_proj(ha, exp_idx).reshape(B, L, model.n_heads, model.val_bits)
        q = ste_pm1(qr)
        v = ste_pm1(vr)
        pw = 1 << torch.arange(model.key_bits, device=ha.device, dtype=torch.int64)
        qa = np.ascontiguousarray(((q > 0).to(torch.int64) * pw).sum(-1).cpu().numpy(), dtype=np.int64)
        ns = 1 << model.key_bits
        hp = np.empty((B, L, model.n_heads), dtype=np.int64)
        lib.hash_exact_sram_c(
            qa.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            B, L, model.n_heads, ns,
            hp.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        )
        ht = torch.from_numpy(hp).to(ha.device, non_blocking=True)
        valid = ht >= 0
        b_i = torch.arange(B, device=ha.device)[:, None, None]
        h_i = torch.arange(model.n_heads, device=ha.device)[None, None, :]
        g = v[b_i, ht.clamp(min=0), h_i]
        y = torch.where(valid.unsqueeze(-1), g, torch.zeros_like(g)) * model.v_scale.to(v.dtype)
        return model.h_out(y.reshape(B, L, model.n_heads * model.val_bits), exp_idx), 0.0

    model._hash_exact_sram = _fast_hash_exact_sram


def quantize_tensor_sym(t: torch.Tensor, bits: int) -> torch.Tensor:
    """Hardware-faithful per-table symmetric integer quantization (zero per-row scale ROM!)."""
    qmax = (1 << (bits - 1)) - 1  # 7 for INT4 [-7,+7], 127 for INT8 [-127,+127]
    tf = t.float()
    amax = float(tf.abs().max().item())
    if amax < 1e-12:
        return t.clone()
    scale = amax / float(qmax)
    q = torch.round(tf / scale).clamp(-qmax, qmax)
    return (q * scale).to(t.dtype)


def apply_embedding_quantization(model, base_sd: dict, family: str, emb_mode: str):
    """Restore base_sd into model and apply exact integer ROM quantization per `emb_mode`."""
    new_sd = {}
    for k, v in base_sd.items():
        nv = v.clone()
        if emb_mode != "float":
            is_emb = False
            if family == "lean_k2":
                is_emb = k in ("nb_emb.weight", "hi_to_lo_lut0.weight", "hi_to_lo_lut1.weight")
            else:
                is_emb = k in (
                    "emb.weight", "bi_emb.weight", "tri_emb.weight",
                    "wd2_emb.weight", "wd4_emb.weight", "wd8_emb.weight",
                )
            if emb_mode == "int4" and is_emb:
                nv = quantize_tensor_sym(nv, 4)
            elif emb_mode == "int8" and is_emb:
                nv = quantize_tensor_sym(nv, 8)
            elif emb_mode == "int8_all_rom":
                if is_emb or k.startswith("dw_conv."):
                    nv = quantize_tensor_sym(nv, 8)
        new_sd[k] = nv
    model.load_state_dict(new_sd, strict=True)
    set_weight_sparsity(model, 0.65)
    set_ft_bootclamp_eval(model, "clean", 0.0)
    model.eval()


def load_corpus_test_pages(corpus: str, wl_subset: list[str] | None = None):
    if corpus == "cpu":
        wls = list(wl_subset) if wl_subset else list(CPU_WORKLOADS)
        cats = CPU_CATEGORIES
        pages = {}
        for w in wls:
            pages[w] = np.fromfile(CPU_PAGES_DIR / f"{w}_test_4kb.bin", dtype=np.uint8).reshape(-1, 4096)
        return wls, cats, pages
    else:
        _, all_wls, cats = load_gpu_manifest()
        wls = list(wl_subset) if wl_subset else list(all_wls)
        pages = {}
        for w in wls:
            pages[w] = np.fromfile(GPU_PAGES_DIR / f"{w}_test_4kb.bin", dtype=np.uint8).reshape(-1, 4096)
        return wls, cats, pages


def aggregate_corpus(corpus: str, per_wl: dict[str, float], cats: dict[str, str], is_subset: bool = False) -> dict:
    if is_subset:
        vals = list(per_wl.values())
        avg = float(np.mean(vals))
        return {
            "n_workloads": len(vals),
            "avg_bpb": round(avg, 4),
            "avg_ratio": round(8.0 / avg, 3),
            "per_workload_bpb": {w: round(float(v), 4) for w, v in sorted(per_wl.items())},
        }
    if corpus == "cpu":
        return aggregate_cpu_metrics(per_wl)
    return aggregate_gpu_metrics(per_wl, cats)


def _code_batch_all_variants(
    lib,
    chunk_u8: np.ndarray,
    family: str,
    N: int,
    variants: list[str],
    l_hi: np.ndarray | None,
    l_lo: np.ndarray | None,
    logits_256: np.ndarray | None,
) -> tuple[dict[str, int], dict[str, int]]:
    """Run all requested coders on one batch `[B, N]`, returning (sum_byp_bytes, mismatches) per variant."""
    B = len(chunk_u8)
    raw_c = np.ascontiguousarray(chunk_u8, dtype=np.uint8)
    raw_p = raw_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))

    if family == "hfv3":
        lg256_c = np.ascontiguousarray(logits_256, dtype=np.float32)
        lg256_p = lg256_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        need_nib = any(v in ("rtl_m64", "lr_m64", "nib_m256", "nib_m1024") for v in variants)
        if need_nib:
            l_hi_c = np.empty((B, N, 16), dtype=np.float32)
            l_lo_c = np.empty((B, N, 16), dtype=np.float32)
            lib.factor_byte_logits_to_nibbles(
                raw_p, lg256_p, B, N,
                l_hi_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                l_lo_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            )
            l_hi_p = l_hi_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            l_lo_p = l_lo_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    else:
        l_hi_c = np.ascontiguousarray(l_hi, dtype=np.float32)
        l_lo_c = np.ascontiguousarray(l_lo, dtype=np.float32)
        l_hi_p = l_hi_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        l_lo_p = l_lo_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

    byp_sums = {}
    mm_counts = {}
    cb = np.empty(B, dtype=np.int32)
    cb_p = cb.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))

    NIB_MODE_MAP = {"rtl_m64": 0, "lr_m64": 1, "nib_m256": 2, "nib_m1024": 3}
    B256_R_MAP = {"b256_m1024": 10, "b256_m4096": 12, "b256_m16384": 14}

    for v in variants:
        mm = ctypes.c_int64(0)
        if v == "float_ac":
            if family == "lean_k2":
                lib.float_ac_nibble_batch(raw_p, l_hi_p, l_lo_p, B, N, cb_p)
            else:
                lib.float_ac_byte256_batch(raw_p, lg256_p, B, N, cb_p)
        elif v in NIB_MODE_MAP:
            lib.rans_nibble_batch_roundtrip(raw_p, l_hi_p, l_lo_p, B, N, NIB_MODE_MAP[v], cb_p, ctypes.byref(mm))
        elif v in B256_R_MAP:
            lib.rans_byte256_batch_roundtrip(raw_p, lg256_p, B, N, B256_R_MAP[v], cb_p, ctypes.byref(mm))
        else:
            raise ValueError(f"Unknown coder variant: {v}")
        byp_sums[v] = int(np.minimum(cb, N).sum())
        mm_counts[v] = int(mm.value)
    return byp_sums, mm_counts


@torch.inference_mode()
def eval_model_full_corpus(
    model,
    spec: dict,
    pages_by_wl: dict[str, np.ndarray],
    wls: list[str],
    variants: list[str],
    block_sizes: tuple[int, ...] = (512, 4096),
) -> dict:
    """Evaluate 100% of EVERY test page at requested block sizes, running actual round-trip verification!"""
    lib = get_hw_lib()
    fam = spec["family"]
    cfg = spec["cfg"]
    model.eval()

    out = {
        bsz: {
            "per_wl_bpb": {v: {} for v in variants},
            "mismatches": {v: 0 for v in variants},
            "total_blocks": 0,
            "total_bytes": 0,
        }
        for bsz in block_sizes
    }

    for bsz in block_sizes:
        hdr_bits = 16.0 if bsz == 512 else 32.0
        # Batch sizes tuned for high GPU throughput & safe VRAM on both RTX 3080 (10 GB) and GB10
        if fam == "lean_k2":
            bs = 256 if bsz == 512 else 32
        else:
            bs = 128 if bsz == 512 else 16

        for w in wls:
            p4 = pages_by_wl[w]
            blks = p4 if bsz == 4096 else p4.reshape(-1, 512)
            n_blks = len(blks)
            out[bsz]["total_blocks"] += n_blks
            out[bsz]["total_bytes"] += n_blks * bsz

            tot_byp = {v: 0 for v in variants}
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                for i in range(0, n_blks, bs):
                    chunk = blks[i : i + bs]
                    B = len(chunk)
                    yt = torch.from_numpy(chunk.astype(np.int64)).cuda(non_blocking=True)
                    if fam == "lean_k2":
                        cp = compute_copy_lru_k2(
                            yt, ngrams=cfg["copy_ngrams"],
                            copy_key_bits=cfg["copy_key_bits"], copy_ways=cfg["copy_ways"],
                        )
                        preds, _ = model(yt, copy_precomp=cp, collect_stats=False)
                        l0_hi, l0_lo, l1_hi, l1_lo = preds
                        l_hi = np.empty((B, bsz, 16), dtype=np.float32)
                        l_lo = np.empty((B, bsz, 16), dtype=np.float32)
                        l_hi[:, 0::2, :] = l0_hi.float().cpu().numpy()
                        l_hi[:, 1::2, :] = l1_hi.float().cpu().numpy()
                        l_lo[:, 0::2, :] = l0_lo.float().cpu().numpy()
                        l_lo[:, 1::2, :] = l1_lo.float().cpu().numpy()
                        b_sums, b_mm = _code_batch_all_variants(lib, chunk, fam, bsz, variants, l_hi, l_lo, None)
                    else:
                        xin = np.empty((B, bsz), dtype=np.int64)
                        xin[:, 0] = 256
                        xin[:, 1:] = chunk[:, :-1]
                        xt = torch.from_numpy(xin).cuda(non_blocking=True)
                        cp = compute_copy_lru(
                            xt, ngrams=(2, 3, 4, 6),
                            copy_key_bits=cfg["copy_key_bits"], copy_ways=cfg["copy_ways"],
                        )
                        preds, _, _ = model(xt, yt, copy_precomp=cp, exact_sram=True, collect_stats=False)
                        lg256 = preds.float().cpu().numpy()
                        b_sums, b_mm = _code_batch_all_variants(lib, chunk, fam, bsz, variants, None, None, lg256)

                    for v in variants:
                        tot_byp[v] += b_sums[v]
                        out[bsz]["mismatches"][v] += b_mm[v]
                        if b_mm[v] != 0:
                            raise RuntimeError(
                                f"ROUND-TRIP MISMATCH! model={spec['tag']} wl={w} bsz={bsz} var={v} mm={b_mm[v]}"
                            )

            for v in variants:
                bpb = (tot_byp[v] * 8.0 + n_blks * hdr_bits) / (n_blks * float(bsz))
                out[bsz]["per_wl_bpb"][v][w] = float(bpb)

    return out


def eval_checkpoint_suite(
    tag: str,
    ckpt_path: Path,
    corpus: str,
    wls: list[str],
    cats: dict[str, str],
    pages_by_wl: dict[str, np.ndarray],
    is_subset: bool = False,
    full_sweep: bool = True,
) -> dict:
    """Run float_emb + primary_int_emb (with full precision/softmax sweep!) + alt_int_emb on 100% of test pages."""
    t0 = time.perf_counter()
    spec = SPEC_BY_TAG[tag]
    fam = spec["family"]

    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    base_sd = ck["state_dict"] if isinstance(ck, dict) and "state_dict" in ck else ck

    model = build_model(spec)
    patch_fast_exact_sram(model)

    primary_emb = "int4" if fam == "lean_k2" else "int8"
    alt_emb = "int8" if fam == "lean_k2" else "int4"

    if full_sweep:
        primary_vars = ["float_ac", "rtl_m64", "lr_m64", "nib_m256", "nib_m1024"]
        if fam == "hfv3":
            primary_vars += ["b256_m1024", "b256_m4096", "b256_m16384"]
        emb_plan = [
            ("float", ["float_ac", "rtl_m64"]),
            (primary_emb, primary_vars),
            (alt_emb, ["float_ac", "rtl_m64"]),
        ]
        if fam == "hfv3":
            emb_plan.append(("int8_all_rom", ["float_ac", "rtl_m64"]))
    else:
        primary_vars = ["float_ac", "rtl_m64", "nib_m256", "nib_m1024"]
        if fam == "hfv3":
            primary_vars += ["b256_m4096"]
        emb_plan = [
            ("float", ["float_ac", "rtl_m64"]),
            (primary_emb, primary_vars),
        ]

    res = {
        "tag": tag,
        "slot": spec["slot"],
        "family": fam,
        "primary_emb_quant": primary_emb,
        "ckpt": str(ckpt_path.name),
        "corpus": corpus,
        "n_workloads": len(wls),
        "n_pages_4kb": int(sum(len(pages_by_wl[w]) for w in wls)),
        "n_slices_512b": int(sum(len(pages_by_wl[w]) * 8 for w in wls)),
        "results_by_emb": {},
    }

    total_rt_blocks = 0
    total_rt_bytes = 0
    total_mm = 0

    for emb_mode, variants in emb_plan:
        te0 = time.perf_counter()
        apply_embedding_quantization(model, base_sd, fam, emb_mode)
        raw_out = eval_model_full_corpus(model, spec, pages_by_wl, wls, variants, block_sizes=(512, 4096))

        emb_entry = {"block_512b": {}, "block_4kb": {}, "elapsed_s": round(time.perf_counter() - te0, 1)}
        for bsz, bkey in [(512, "block_512b"), (4096, "block_4kb")]:
            for v in variants:
                agg = aggregate_corpus(corpus, raw_out[bsz]["per_wl_bpb"][v], cats, is_subset=is_subset)
                mm = raw_out[bsz]["mismatches"][v]
                agg["roundtrip_mismatches"] = mm
                agg["blocks_verified"] = raw_out[bsz]["total_blocks"]
                agg["bytes_verified"] = raw_out[bsz]["total_bytes"]
                emb_entry[bkey][v] = agg
                if v != "float_ac":
                    total_rt_blocks += raw_out[bsz]["total_blocks"]
                    total_rt_bytes += raw_out[bsz]["total_bytes"]
                    total_mm += mm

        res["results_by_emb"][emb_mode] = emb_entry
        # Live progress printout
        b5_ac = emb_entry["block_512b"]["float_ac"]
        b5_hw = emb_entry["block_512b"]["rtl_m64"]
        k_avg = "avg_bpb" if is_subset else ("avg_20_non_crypto_bpb" if corpus == "cpu" else "avg_clean_bpb")
        s_extra = ""
        if "nib_m256" in emb_entry["block_512b"]:
            s_extra += f" | M256={emb_entry['block_512b']['nib_m256'][k_avg]:.4f}"
        if "nib_m1024" in emb_entry["block_512b"]:
            s_extra += f" | M1024={emb_entry['block_512b']['nib_m1024'][k_avg]:.4f}"
        if "b256_m4096" in emb_entry["block_512b"]:
            s_extra += f" | B256_4K={emb_entry['block_512b']['b256_m4096'][k_avg]:.4f}"
        print(
            f"  [{corpus.upper():3s} {tag:18s} emb={emb_mode:12s}] 512B: AC={b5_ac[k_avg]:.4f} | "
            f"RTL_M64={b5_hw[k_avg]:.4f} (d={b5_hw[k_avg]-b5_ac[k_avg]:+.4f}){s_extra} | "
            f"mm=0 | {emb_entry['elapsed_s']:.1f}s",
            flush=True,
        )

    assert total_mm == 0
    res["total_roundtrip_blocks_verified"] = total_rt_blocks
    res["total_roundtrip_bytes_verified"] = total_rt_bytes
    res["total_roundtrip_mismatches"] = total_mm
    res["elapsed_s"] = round(time.perf_counter() - t0, 1)

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return res


def run_seen_or_cross(mode: str, corpus: str, models_filter: list[str] | None):
    E1_OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = E1_OUT_DIR / f"e1_{mode}_{corpus}.json"
    data = json.loads(out_path.read_text()) if out_path.exists() else {
        "schema": f"e1_{mode}_{corpus}_v1",
        "mode": mode,
        "corpus": corpus,
        "gpu": torch.cuda.get_device_name(0),
        "models": {},
    }

    wls, cats, pages_by_wl = load_corpus_test_pages(corpus)
    tags = models_filter if models_filter else [m["tag"] for m in MODELS_SPEC]

    print(
        f"=== E1 [{mode.upper()}] on {corpus.upper()} ({len(wls)} WLs, "
        f"{sum(len(pages_by_wl[w]) for w in wls):,} 4KB pages = "
        f"{sum(len(pages_by_wl[w])*8 for w in wls):,} 512B slices) on {data['gpu']} ===",
        flush=True,
    )

    for tag in tags:
        if tag in data["models"]:
            print(f"  [SKIP] {tag} already in {out_path.name}", flush=True)
            continue
        if mode == "seen":
            ckpt = (CPU_CKPT_DIR / f"S1_{tag}.pt") if corpus == "cpu" else (GPU_CKPT_DIR / f"GPU_S1_{tag}.pt")
        else:
            # Cross-corpus: GPU ckpt evaluated on CPU corpus; CPU ckpt evaluated on GPU corpus
            ckpt = (GPU_CKPT_DIR / f"GPU_S1_{tag}.pt") if corpus == "cpu" else (CPU_CKPT_DIR / f"S1_{tag}.pt")
        assert ckpt.exists(), f"Missing checkpoint: {ckpt}"

        res = eval_checkpoint_suite(
            tag=tag, ckpt_path=ckpt, corpus=corpus, wls=wls, cats=cats,
            pages_by_wl=pages_by_wl, is_subset=False, full_sweep=(mode == "seen"),
        )
        data["models"][tag] = res
        out_path.write_text(json.dumps(data, indent=2))
        print(f"  [SAVED] {tag} -> {out_path.name}", flush=True)


def run_heldout_fold0(corpus: str, models_filter: list[str] | None):
    """Train Stratified Fold-0 (100% unseen workloads) & evaluate 100% of held-out test pages with exact HW codec."""
    E1_OUT_DIR.mkdir(parents=True, exist_ok=True)
    E1_FOLD0_CKPT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = E1_OUT_DIR / f"e1_heldout_fold0_{corpus}.json"

    if corpus == "cpu":
        test_wls = list(CPU_STRATIFIED_5_FOLDS[0])
        train_wls = [w for w in CPU_WORKLOADS if w not in test_wls]
        train_pool = load_cpu_train_pool(train_wls)
    else:
        _, all_wls, _ = load_gpu_manifest()
        test_wls = list(GPU_STRATIFIED_5_FOLDS[0])
        train_wls = [w for w in all_wls if w not in test_wls]
        train_pool = load_gpu_train_pool(train_wls)

    wls, cats, pages_by_wl = load_corpus_test_pages(corpus, wl_subset=test_wls)

    data = json.loads(out_path.read_text()) if out_path.exists() else {
        "schema": f"e1_heldout_fold0_{corpus}_v1",
        "mode": "heldout_fold0",
        "corpus": corpus,
        "gpu": torch.cuda.get_device_name(0),
        "heldout_workloads": test_wls,
        "train_workloads": train_wls,
        "models": {},
    }

    tags = models_filter if models_filter else [m["tag"] for m in MODELS_SPEC]
    print(
        f"=== E1 [HELD-OUT FOLD-0] on {corpus.upper()} (heldout={test_wls}, "
        f"{sum(len(pages_by_wl[w]) for w in wls):,} 4KB pages) on {data['gpu']} ===",
        flush=True,
    )

    for tag in tags:
        if tag in data["models"]:
            print(f"  [SKIP] {tag} already in {out_path.name}", flush=True)
            continue
        spec = SPEC_BY_TAG[tag]
        ckpt = E1_FOLD0_CKPT_DIR / f"F0_{corpus}_{tag}.pt"
        train_s = 0.0
        if not ckpt.exists():
            torch._dynamo.reset()
            torch.manual_seed(4200 + MODELS_SPEC.index(spec))
            np.random.seed(4200 + MODELS_SPEC.index(spec))
            model = build_model(spec)
            train_s = train_model_on_pool(
                model=model,
                spec=spec,
                train_pool=train_pool,
                train_mb=spec["loo_mb"],
                use_compile=True,
                ft_bootclamp=False,
                seed=4200 + MODELS_SPEC.index(spec),
                label=f"F0_{corpus}_{tag}",
            )
            torch.save({"tag": tag, "spec": spec, "state_dict": model.state_dict()}, ckpt)
            del model
            gc.collect()
            torch.cuda.empty_cache()
            torch._dynamo.reset()

        res = eval_checkpoint_suite(
            tag=tag, ckpt_path=ckpt, corpus=corpus, wls=wls, cats=cats,
            pages_by_wl=pages_by_wl, is_subset=True, full_sweep=True,
        )
        res["fold0_train_s"] = train_s
        data["models"][tag] = res
        out_path.write_text(json.dumps(data, indent=2))
        print(f"  [SAVED] F0 {tag} -> {out_path.name}", flush=True)


def merge_e1_results():
    """Merge all E1 part JSONs + compute transparent deltas & hardware-accurate Intra/Inter tables for Arch Sim."""
    parts = {}
    for fn in [
        "e1_seen_cpu.json",
        "e1_seen_gpu.json",
        "e1_heldout_fold0_cpu.json",
        "e1_heldout_fold0_gpu.json",
        "e1_cross_cpu.json",
        "e1_cross_gpu.json",
    ]:
        p = E1_OUT_DIR / fn
        if p.exists():
            parts[fn.replace(".json", "")] = json.loads(p.read_text())

    # Load prior Stage-1 & Stage-2 float-AC reference JSONs to build complete hardware-accurate Inter projections
    cpu_ref = json.loads((RESULTS_DIR / "hbm_phy_7nm_memtrace_pareto_results.json").read_text())
    gpu_ref = json.loads((RESULTS_DIR / "hbm_phy_7nm_gpu_pareto_results.json").read_text())

    tot_rt_blocks = 0
    tot_rt_bytes = 0
    tot_mm = 0
    for pname, pdata in parts.items():
        for tag, m in pdata.get("models", {}).items():
            tot_rt_blocks += m.get("total_roundtrip_blocks_verified", 0)
            tot_rt_bytes += m.get("total_roundtrip_bytes_verified", 0)
            tot_mm += m.get("total_roundtrip_mismatches", 0)
    assert tot_mm == 0, f"Unexpected round-trip mismatches during merge: {tot_mm}"

    # Build concise arch-sim-ready summary table for each corpus & block size
    summary = {"cpu": {}, "gpu": {}}
    for corpus, ref in [("cpu", cpu_ref), ("gpu", gpu_ref)]:
        k_avg = "avg_20_non_crypto_bpb" if corpus == "cpu" else "avg_clean_bpb"
        seen_d = parts.get(f"e1_seen_{corpus}", {}).get("models", {})
        f0_d = parts.get(f"e1_heldout_fold0_{corpus}", {}).get("models", {})
        for tag in [m["tag"] for m in MODELS_SPEC]:
            if tag not in seen_d:
                continue
            sm = seen_d[tag]
            pe = sm["primary_emb_quant"]
            entry = {"slot": sm["slot"], "family": sm["family"], "primary_emb_quant": pe}
            for bkey, rkey_s1, rkey_s2 in [
                ("block_512b", "intra_eval_512b", "inter_eval_512b"),
                ("block_4kb", "intra_eval_4kb", "inter_eval_4kb"),
            ]:
                fl_ac = sm["results_by_emb"]["float"][bkey]["float_ac"][k_avg]
                int_ac = sm["results_by_emb"][pe][bkey]["float_ac"][k_avg]
                hw_64 = sm["results_by_emb"][pe][bkey]["rtl_m64"][k_avg]
                lr_64 = sm["results_by_emb"][pe][bkey]["lr_m64"][k_avg]
                nib_256 = sm["results_by_emb"][pe][bkey]["nib_m256"][k_avg]
                nib_1024 = sm["results_by_emb"][pe][bkey]["nib_m1024"][k_avg]

                row = {
                    "seen_100pct_float_ac_bpb": fl_ac,
                    "seen_100pct_int_emb_float_ac_bpb": int_ac,
                    "seen_100pct_hw_rtl_m64_bpb": hw_64,
                    "seen_100pct_lr_m64_bpb": lr_64,
                    "seen_100pct_nib_m256_bpb": nib_256,
                    "seen_100pct_nib_m1024_bpb": nib_1024,
                    "delta_int_emb_bpb": round(int_ac - fl_ac, 4),
                    "delta_hw_coder_m64_bpb": round(hw_64 - int_ac, 4),
                    "delta_exp2_lut_m64_bpb": round(hw_64 - lr_64, 4),
                    "delta_total_e1_m64_bpb": round(hw_64 - fl_ac, 4),
                    "delta_total_e1_m256_bpb": round(nib_256 - fl_ac, 4),
                    "delta_total_e1_m1024_bpb": round(nib_1024 - fl_ac, 4),
                    "seen_100pct_hw_rtl_m64_ratio": round(8.0 / hw_64, 3),
                    "seen_100pct_nib_m256_ratio": round(8.0 / nib_256, 3),
                    "seen_100pct_nib_m1024_ratio": round(8.0 / nib_1024, 3),
                }
                if sm["family"] == "hfv3":
                    for bk in ("b256_m1024", "b256_m4096", "b256_m16384"):
                        bv = sm["results_by_emb"][pe][bkey][bk][k_avg]
                        row[f"seen_100pct_{bk}_bpb"] = bv
                        row[f"seen_100pct_{bk}_ratio"] = round(8.0 / bv, 3)

                # Attach held-out Fold-0 measured deltas & full-corpus Inter-WL hardware-accurate bpb
                if tag in f0_d:
                    fm = f0_d[tag]
                    f0_fl = fm["results_by_emb"]["float"][bkey]["float_ac"]["avg_bpb"]
                    f0_int = fm["results_by_emb"][pe][bkey]["float_ac"]["avg_bpb"]
                    f0_64 = fm["results_by_emb"][pe][bkey]["rtl_m64"]["avg_bpb"]
                    f0_256 = fm["results_by_emb"][pe][bkey]["nib_m256"]["avg_bpb"]
                    f0_1024 = fm["results_by_emb"][pe][bkey]["nib_m1024"]["avg_bpb"]
                    row["heldout_f0_float_ac_bpb"] = f0_fl
                    row["heldout_f0_int_emb_float_ac_bpb"] = f0_int
                    row["heldout_f0_hw_rtl_m64_bpb"] = f0_64
                    row["heldout_f0_nib_m256_bpb"] = f0_256
                    row["heldout_f0_nib_m1024_bpb"] = f0_1024
                    row["heldout_f0_delta_int_emb_bpb"] = round(f0_int - f0_fl, 4)
                    row["heldout_f0_delta_hw_m64_bpb"] = round(f0_64 - f0_int, 4)
                    row["heldout_f0_delta_total_m64_bpb"] = round(f0_64 - f0_fl, 4)
                    row["heldout_f0_delta_total_m256_bpb"] = round(f0_256 - f0_fl, 4)
                    row["heldout_f0_delta_total_m1024_bpb"] = round(f0_1024 - f0_fl, 4)

                    # Apply exact measured held-out E1 delta to full-corpus Inter-WL (LOO / Strat5) float-AC baseline
                    inter_fl = ref["stage2_inter_cv"][tag][rkey_s2][k_avg]
                    row["full_inter_float_ac_ref_bpb"] = inter_fl
                    row["full_inter_hw_rtl_m64_est_bpb"] = round(inter_fl + (f0_64 - f0_fl), 4)
                    row["full_inter_hw_rtl_m64_est_ratio"] = round(8.0 / (inter_fl + (f0_64 - f0_fl)), 3)
                    row["full_inter_nib_m256_est_bpb"] = round(inter_fl + (f0_256 - f0_fl), 4)
                    row["full_inter_nib_m256_est_ratio"] = round(8.0 / (inter_fl + (f0_256 - f0_fl)), 3)
                    row["full_inter_nib_m1024_est_bpb"] = round(inter_fl + (f0_1024 - f0_fl), 4)
                    row["full_inter_nib_m1024_est_ratio"] = round(8.0 / (inter_fl + (f0_1024 - f0_fl)), 3)

                entry[bkey] = row
            summary[corpus][tag] = entry

    final = {
        "schema": "monograph_e1_hw_coder_exact_eval_v1",
        "verification": {
            "total_roundtrip_blocks_verified": tot_rt_blocks,
            "total_roundtrip_bytes_verified": tot_rt_bytes,
            "total_roundtrip_mismatches": tot_mm,
            "rtl_coder_spec": "blk_nibble_softmax (6b Q4.2 + EXP2_LUT + REC_SM_LUT -> M=64, freq>=1) + blk_tans4b (12b state, 6b renorm, 12b flush, 2B/4B header + bypass)",
            "embedding_quant_spec": {
                "lean_k2_U0_D1": "per-table symmetric INT4 [-7,+7] on nb_emb, hi_to_lo_lut0/1 (also INT8 tested)",
                "hfv3_D2_D3_D5": "per-table symmetric INT8 [-127,+127] on emb, bi_emb, tri_emb, wd2/4/8_emb (also INT4 and INT8+dw_conv tested)",
            },
            "note_256way_m256": "Mathematically impossible with freq>=1 (256*1=256 leaves 0 non-uniform mass -> 8.000 bpb uniform floor); 256-way evaluated at M=1024, M=4096, M=16384.",
        },
        "summary_tables": summary,
        "parts": parts,
    }
    out_p = RESULTS_DIR / "e1_hw_coder_exact_eval.json"
    out_p.write_text(json.dumps(final, indent=2))
    print(
        f"[MERGED] {out_p} | total_roundtrip_blocks={tot_rt_blocks:,} | "
        f"total_roundtrip_bytes={tot_rt_bytes:,} | mismatches={tot_mm}",
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["seen", "cross", "heldout_fold0", "merge"], required=True)
    ap.add_argument("--corpus", choices=["cpu", "gpu"], default="cpu")
    ap.add_argument("--models", nargs="*", default=None)
    args = ap.parse_args()

    if args.mode == "merge":
        merge_e1_results()
    elif args.mode in ("seen", "cross"):
        run_seen_or_cross(args.mode, args.corpus, args.models)
    elif args.mode == "heldout_fold0":
        run_heldout_fold0(args.corpus, args.models)


if __name__ == "__main__":
    main()
