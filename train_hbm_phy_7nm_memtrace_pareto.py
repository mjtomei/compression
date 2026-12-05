#!/usr/bin/env python3
"""Real-7nm Pure In-Order Dense (E=1, sp65) HBM3E Pareto on 100% Real Hardware Memory Traces!

Implements BOTH:
  - STAGE 1 (`--stage 1`): Intra-Workload Training (100% real DynamoRIO LLC 4KB pages, balanced across all 22
    workloads, contiguous 5-stripe 80/20 split with 16-page bilateral guard) + `FT_BootClamp` 10-seed eval at
    `f = 1.2%` (`3.0s @ Y_ft=99.95%`) & `f = 4.0%` (`2.5s @ Y_ft=99.95%`) + companion `GPU-VRAM (Llama-3)` eval
    + real `sp65` `.npz` exports across all 5 locked Pure-Dense models:
      #1  U0_K2_1L          (14.6K,  48->96->2x52,    K=2, 1.5KB Copy, ExactNorm+ShiftRescale)
      #5a D1_K2_2L_6KB      (76.8K,  96->192->192->2x56, K=2, 6.0KB Copy, ExactNorm+ShiftRescale)
      #5c D2_Dense_1L_HFV3  (105.6K, 1L HFV3 d=78, d_ff=256, h=8, kb=8, E=1, K=1)
      #6a D3_Dense_1L_d162  (427.4K, 1L HFV3 d=162, d_ff=768, h=8, kb=9, E=1, K=1)
      #7  D5_Dense_1L_d384  (1.86M,  1L HFV3 d=384, d_ff=1536, h=8, kb=10, E=1, K=1)

  - STAGE 2 (`--stage 2 --model <tag>`): True Zero-Leakage Inter-Workload CV!
      * 22-Fold Leave-One-Workload-Out (LOO-CV) for `U0_K2_1L`, `D1_K2_2L_6KB`, `D2_Dense_1L_HFV3`, `D3_Dense_1L_d162`
      * Domain-Stratified 5-Fold Inter-Workload CV (or `--loo22`) for `D5_Dense_1L_d384`
      * 100% resume-safe per-fold incremental JSON + bit-exact `4 KB` & `512 B` Binary AC evaluation!

  - MERGE (`--merge`): Combines classical baselines + Stage 1 + Stage 2 into
    `results/hbm_phy_7nm_memtrace_pareto_results.json`.
"""
import argparse
import gc
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from build_hbm_real_mem_pages import (
    CATEGORIES,
    OUT_DIR as PAGES_DIR,
    RESULTS_DIR,
    WORKLOADS,
    aggregate_metrics,
    strided_indices,
)
from hbm_moe_models import (
    HashFormerV3MiniMoE,
    byte_probs_to_bit_probs,
    nibble_probs_to_bit_probs,
    set_ft_bootclamp_eval,
    set_ft_bootclamp_train,
    set_weight_sparsity,
)
from run_nand_evo import binary_ac_encode_block
from train_hbm_phy_7nm_lean_dense import LeanWireGatherDense
from train_hbm_phy_7nm_u0_vs_u1k2 import compute_copy_lru_k2
from train_v3_canonical import compute_copy_lru


MODELS_SPEC = [
    {
        "tag": "U0_K2_1L",
        "slot": "#1",
        "family": "lean_k2",
        "cfg": dict(
            n_taps=8, d_nb=6, hidden_dims=(96,), k_bytes=2,
            use_tiny_copy=True, copy_ngrams=(2, 4), copy_key_bits=7, copy_ways=2,
            shift_only=False, shift_norm=False, shift_rescale=True,
        ),
        "bs": 64, "ga": 1, "lr": 1.5e-3, "c32_lambda": 0.0,
        "stage1_mb": 600.0, "loo_mb": 350.0, "ft_tile32_prob": 0.15,
    },
    {
        "tag": "D1_K2_2L_6KB",
        "slot": "#5a",
        "family": "lean_k2",
        "cfg": dict(
            n_taps=8, d_nb=12, hidden_dims=(192, 192), k_bytes=2,
            use_tiny_copy=True, copy_ngrams=(2, 3, 4, 6), copy_key_bits=8, copy_ways=2,
            shift_only=False, shift_norm=False, shift_rescale=True,
        ),
        "bs": 64, "ga": 1, "lr": 1.5e-3, "c32_lambda": 0.0,
        "stage1_mb": 600.0, "loo_mb": 400.0, "ft_tile32_prob": 0.20,
    },
    {
        "tag": "D2_Dense_1L_HFV3",
        "slot": "#5c",
        "family": "hfv3",
        "cfg": dict(
            d_model=78, d_ff=256, n_heads=8, key_bits=8, val_bits=16,
            copy_key_bits=8, copy_ways=4, n_experts=1, use_stride_lut=True,
            shift_norm=False, shift_rescale=False,
        ),
        "bs": 32, "ga": 2, "lr": 2.2e-3, "c32_lambda": 0.012,
        "stage1_mb": 600.0, "loo_mb": 350.0, "ft_tile32_prob": 0.25,
    },
    {
        "tag": "D3_Dense_1L_d162",
        "slot": "#6a",
        "family": "hfv3",
        "cfg": dict(
            d_model=162, d_ff=768, n_heads=8, key_bits=9, val_bits=16,
            copy_key_bits=9, copy_ways=4, n_experts=1, use_stride_lut=True,
            shift_norm=False, shift_rescale=False,
        ),
        "bs": 32, "ga": 2, "lr": 2.0e-3, "c32_lambda": 0.012,
        "stage1_mb": 600.0, "loo_mb": 350.0, "ft_tile32_prob": 0.25,
    },
    {
        "tag": "D5_Dense_1L_d384",
        "slot": "#7",
        "family": "hfv3",
        "cfg": dict(
            d_model=384, d_ff=1536, n_heads=8, key_bits=10, val_bits=16,
            copy_key_bits=9, copy_ways=4, n_experts=1, use_stride_lut=True,
            shift_norm=False, shift_rescale=False,
        ),
        "bs": 32, "ga": 2, "lr": 2.0e-3, "c32_lambda": 0.012,
        "stage1_mb": 600.0, "loo_mb": 450.0, "ft_tile32_prob": 0.25,
    },
]

SPEC_BY_TAG = {m["tag"]: m for m in MODELS_SPEC}

FAULT_SPECS = [
    ("clean_0pct", "clean", 0.0, 1, 0),
    ("f1p2pct_3p0s_Y9995", "row_clamp", 0.012, 10, 1000),
    ("f4p0pct_2p5s_Y9995", "row_clamp", 0.040, 10, 2000),
]

# Domain-Stratified 5-Fold partition of all 21 clean workloads (npb_mg dropped; balanced across all 6 categories!)
STRATIFIED_5_FOLDS = [
    ["llm_bf16_infer", "sqlite_olap", "media_img_proc", "gapbs_bfs", "npb_cg"],
    ["llm_fp32_infer", "columnar_duckdb", "video_x264_yuv", "gapbs_cc"],
    ["llm_q4km_llamacpp", "json_kv_parse", "audio_whisper_cpp", "gapbs_pr"],
    ["vector_hnsw_rag", "rpc_protobuf_lpm", "graphics_bvh_raytrace", "gcc_compile"],
    ["runtime_py_gc_heap", "genomics_minimap2", "zstd_compress", "crypto_aes_sha256"],
]


def build_model(spec: dict):
    if spec["family"] == "lean_k2":
        m = LeanWireGatherDense(**spec["cfg"]).cuda()
    else:
        m = HashFormerV3MiniMoE(**spec["cfg"]).cuda()
    set_weight_sparsity(m, 0.65)
    return m


def reinit_model_in_place(model, spec: dict, seed: int):
    """Exact fresh initialization into an existing compiled model (zero Dynamo recompile penalty across folds!)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    fresh = build_model(spec)
    with torch.no_grad():
        for p, fp in zip(model.parameters(), fresh.parameters()):
            p.copy_(fp)
        for b, fb in zip(model.buffers(), fresh.buffers()):
            b.copy_(fb)
    set_weight_sparsity(model, 0.65)
    del fresh


def load_train_pool(wl_list: list[str]) -> list[np.ndarray]:
    """Load each training workload's `train_4kb.bin` into RAM as [n_pages, 4096] uint8 arrays."""
    pool = []
    for w in wl_list:
        arr = np.fromfile(PAGES_DIR / f"{w}_train_4kb.bin", dtype=np.uint8).reshape(-1, 4096)
        pool.append(arr)
    return pool


def sample_balanced_batch(pool: list[np.ndarray], bs: int, L: int, rng: np.random.Generator, even_offs: bool = True) -> np.ndarray:
    """Balanced workload sampling: pick workload uniformly at random per batch item, then random page & offset."""
    n_w = len(pool)
    w_sel = rng.integers(0, n_w, size=bs)
    if even_offs:
        offs = rng.integers(0, (4096 - L) // 2 + 1, size=bs) * 2
    else:
        offs = rng.integers(0, 4096 - L + 1, size=bs)
    offs[: bs // 2] = 0  # 50% cold-start at byte 0 of 4KB page!
    out = np.empty((bs, L), dtype=np.uint8)
    for i in range(bs):
        pages = pool[w_sel[i]]
        pi = int(rng.integers(0, len(pages)))
        o = int(offs[i])
        out[i] = pages[pi, o : o + L]
    return out


def make_compiled_wrappers(model, spec: dict, use_compile: bool):
    if not use_compile:
        return None, None
    if spec["family"] == "lean_k2":
        class _W2C(torch.nn.Module):
            def __init__(self, m):
                super().__init__()
                self.m = m

            def forward(self, y, cp):
                preds, _ = self.m(y, copy_precomp=cp, collect_stats=False)
                return preds[0], preds[1], preds[2], preds[3]

        return torch.compile(_W2C(model)), None
    else:
        class _HFWrap(torch.nn.Module):
            def __init__(self, m, hs: bool):
                super().__init__()
                self.m = m
                self.hs = hs

            def forward(self, x_in, c_pre, tau_t, nl_t, temp_t):
                preds, lb_loss, st = self.m(
                    x_in, copy_precomp=c_pre, tau=tau_t, null_thresh=nl_t,
                    hard_select=self.hs, temp=temp_t, update_bias=False, collect_stats=False,
                )
                return preds, lb_loss, st["chunk32_l1"]

        return torch.compile(_HFWrap(model, False)), torch.compile(_HFWrap(model, True))


def train_model_on_pool(
    model,
    spec: dict,
    train_pool: list[np.ndarray],
    train_mb: float,
    use_compile: bool,
    ft_bootclamp: bool,
    seed: int,
    label: str,
    compiled_fns: tuple | None = None,
    steps_override: int | None = None,
) -> float:
    t0 = time.perf_counter()
    fam = spec["family"]
    cfg = spec["cfg"]
    bs, ga = spec["bs"], spec["ga"]
    lr_max = spec["lr"]
    c32_lam = spec["c32_lambda"]
    L = 512
    bytes_per_step = bs * ga * L
    steps = steps_override if steps_override else int(round(train_mb * 1e6 / bytes_per_step))

    if compiled_fns is not None:
        fn_a, fn_b = compiled_fns
    else:
        fn_a, fn_b = make_compiled_wrappers(model, spec, use_compile)

    set_weight_sparsity(model, 0.65)
    # Enable FT_BootClamp in final 40% of steps (or disable if ft_bootclamp=False)
    ft_start = int(round(steps * 0.60)) if ft_bootclamp else (steps + 1)
    set_ft_bootclamp_train(model, enabled=False)

    opt = torch.optim.AdamW(model.parameters(), lr=lr_max, betas=(0.9, 0.95), weight_decay=0.01, fused=True)
    rng = np.random.default_rng(seed)
    warmup = min(400, max(40, steps // 15))
    log_every = max(1, steps // 5)

    tau_t = torch.tensor(0.70, device="cuda", dtype=torch.float32)
    nl_t = torch.tensor(6.5, device="cuda", dtype=torch.float32)
    temp_t = torch.tensor(1.0, device="cuda", dtype=torch.float32)
    soft_steps = int(round(steps * 0.55))

    model.train()
    ema = None
    ft_active = False

    for step in range(1, steps + 1):
        if ft_bootclamp and (not ft_active) and step >= ft_start:
            set_ft_bootclamp_train(
                model, enabled=True, row_p_max=0.055,
                tile32_prob=spec["ft_tile32_prob"], clean_prob=0.20, include_head=False,
            )
            ft_active = True

        cur_lr = (
            lr_max * step / warmup
            if step <= warmup
            else lr_max * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / max(1, steps - warmup))))
        )
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        if fam == "hfv3":
            tau_t.fill_(max(0.18, 0.70 - 0.52 * (step / max(1, steps))))
            nl_t.fill_(6.5 + 2.3 * min(1.0, step / max(1, steps * 0.55)))
            hard_sel = step > soft_steps
        else:
            hard_sel = False

        opt.zero_grad(set_to_none=True)
        step_ce = 0.0
        for _ in range(ga):
            raw = sample_balanced_batch(train_pool, bs, L, rng, even_offs=(fam == "lean_k2"))
            yt = torch.from_numpy(raw.astype(np.int64)).cuda(non_blocking=True)

            if fam == "lean_k2":
                cp = compute_copy_lru_k2(
                    yt, ngrams=cfg["copy_ngrams"], copy_key_bits=cfg["copy_key_bits"], copy_ways=cfg["copy_ways"],
                )
                y0, y1 = yt[:, 0::2], yt[:, 1::2]
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    l0_hi, l0_lo, l1_hi, l1_lo = fn_a(yt, cp) if fn_a is not None else model(yt, copy_precomp=cp, collect_stats=False)[0]
                    ce0 = (
                        F.cross_entropy(l0_hi.float().reshape(-1, 16), (y0 >> 4).reshape(-1))
                        + F.cross_entropy(l0_lo.float().reshape(-1, 16), (y0 & 0xF).reshape(-1))
                    )
                    ce1 = (
                        F.cross_entropy(l1_hi.float().reshape(-1, 16), (y1 >> 4).reshape(-1))
                        + F.cross_entropy(l1_lo.float().reshape(-1, 16), (y1 & 0xF).reshape(-1))
                    )
                    ce = 0.5 * (ce0 + ce1)
                    loss = ce / ga
            else:
                xin = np.empty((bs, L), dtype=np.int64)
                xin[:, 0] = 256
                xin[:, 1:] = raw[:, :-1]
                xt = torch.from_numpy(xin).cuda(non_blocking=True)
                cp = compute_copy_lru(xt, ngrams=(2, 3, 4, 6), copy_key_bits=cfg["copy_key_bits"], copy_ways=cfg["copy_ways"])
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    if fn_a is not None:
                        preds, _, c32_l1 = (fn_b if hard_sel else fn_a)(xt, cp, tau_t, nl_t, temp_t)
                    else:
                        preds, _, st = model(
                            xt, copy_precomp=cp, tau=tau_t, null_thresh=nl_t,
                            hard_select=hard_sel, temp=temp_t, update_bias=False, collect_stats=False,
                        )
                        c32_l1 = st["chunk32_l1"]
                    ce = F.cross_entropy(preds.float().reshape(-1, 256), yt.reshape(-1))
                    loss = (ce + c32_lam * c32_l1) / ga

            loss.backward()
            step_ce += ce.item() / ga

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        bpb = step_ce / math.log(2.0)
        ema = bpb if ema is None else (0.98 * ema + 0.02 * bpb)
        if step % log_every == 0 or step == steps:
            dt = time.perf_counter() - t0
            sps = step / max(dt, 1e-6)
            eta = (steps - step) / max(sps, 1e-6) / 60.0
            print(f"  [{label:36s}] {step:5d}/{steps} | ema={ema:.4f} | {sps:.1f} st/s | ETA {eta:.1f}m", flush=True)

    set_ft_bootclamp_train(model, enabled=False)
    set_ft_bootclamp_eval(model, "clean", 0.0)
    del opt
    return round(time.perf_counter() - t0, 1)


@torch.inference_mode()
def eval_model_on_pages_ac(
    model,
    spec: dict,
    pages_4k: np.ndarray,
    pages_512_src: np.ndarray,
    collect_stats: bool = False,
) -> tuple[float, float, dict]:
    """Bit-exact 4 KB Binary AC (bypass + 4 B hdr) AND 512 B Binary AC (bypass + 2 B hdr)!"""
    model.eval()
    fam = spec["family"]
    cfg = spec["cfg"]
    nb4 = len(pages_4k)
    z_list, c32_list, hit_list = [], [], []

    # 1) Bit-exact 4 KB Binary AC (batch size 8 to stay lightweight in VRAM)
    tot_byp_4k = 0
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, nb4, 8):
            chunk = pages_4k[i : i + 8]
            yt = torch.from_numpy(chunk.astype(np.int64)).cuda()
            if fam == "lean_k2":
                cp = compute_copy_lru_k2(yt, ngrams=cfg["copy_ngrams"], copy_key_bits=cfg["copy_key_bits"], copy_ways=cfg["copy_ways"])
                preds, st = model(yt, copy_precomp=cp, collect_stats=collect_stats)
                l0_hi, l0_lo, l1_hi, l1_lo = preds
                p0_hi = torch.softmax(l0_hi.float(), dim=-1).cpu().numpy()
                p1_hi = torch.softmax(l1_hi.float(), dim=-1).cpu().numpy()
                p0_lo = torch.softmax(l0_lo.float(), dim=-1).cpu().numpy()
                p1_lo = torch.softmax(l1_lo.float(), dim=-1).cpu().numpy()
                for bi in range(len(chunk)):
                    p_hi = np.empty((4096, 16), dtype=np.float32)
                    p_lo = np.empty((4096, 16), dtype=np.float32)
                    p_hi[0::2], p_hi[1::2] = p0_hi[bi], p1_hi[bi]
                    p_lo[0::2], p_lo[1::2] = p0_lo[bi], p1_lo[bi]
                    bp = nibble_probs_to_bit_probs(p_hi, p_lo, chunk[bi])
                    ac_b, _ = binary_ac_encode_block(chunk[bi], bp)
                    tot_byp_4k += min(ac_b, 4096)
            else:
                xin = np.empty((len(chunk), 4096), dtype=np.int64)
                xin[:, 0] = 256
                xin[:, 1:] = chunk[:, :-1]
                xt = torch.from_numpy(xin).cuda()
                cp = compute_copy_lru(xt, ngrams=(2, 3, 4, 6), copy_key_bits=cfg["copy_key_bits"], copy_ways=cfg["copy_ways"])
                preds, _, st = model(xt, yt, copy_precomp=cp, exact_sram=True, collect_stats=collect_stats)
                probs = torch.softmax(preds.float(), dim=-1).cpu().numpy()
                for bi in range(len(chunk)):
                    bp = byte_probs_to_bit_probs(probs[bi], chunk[bi])
                    ac_b, _ = binary_ac_encode_block(chunk[bi], bp)
                    tot_byp_4k += min(ac_b, 4096)
            if collect_stats:
                z_list.append(st["act_zeros_pct"])
                if "chunk32_zeros_pct" in st:
                    c32_list.append(st["chunk32_zeros_pct"])
                hit_list.append(st.get("copy_hit_pct", 0.0))

    bpb_4k = (tot_byp_4k * 8.0 + nb4 * 32.0) / (nb4 * 4096.0)

    # 2) Bit-exact 512 B Binary AC (bypass + 2 B hdr) on slices of the exact same test pages!
    chunks_512 = pages_512_src.reshape(-1, 512)
    n512 = len(chunks_512)
    tot_byp_512 = 0
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, n512, 64):
            chunk = chunks_512[i : i + 64]
            yt = torch.from_numpy(chunk.astype(np.int64)).cuda()
            if fam == "lean_k2":
                cp = compute_copy_lru_k2(yt, ngrams=cfg["copy_ngrams"], copy_key_bits=cfg["copy_key_bits"], copy_ways=cfg["copy_ways"])
                preds, _ = model(yt, copy_precomp=cp, collect_stats=False)
                l0_hi, l0_lo, l1_hi, l1_lo = preds
                p0_hi = torch.softmax(l0_hi.float(), dim=-1).cpu().numpy()
                p1_hi = torch.softmax(l1_hi.float(), dim=-1).cpu().numpy()
                p0_lo = torch.softmax(l0_lo.float(), dim=-1).cpu().numpy()
                p1_lo = torch.softmax(l1_lo.float(), dim=-1).cpu().numpy()
                for bi in range(len(chunk)):
                    p_hi = np.empty((512, 16), dtype=np.float32)
                    p_lo = np.empty((512, 16), dtype=np.float32)
                    p_hi[0::2], p_hi[1::2] = p0_hi[bi], p1_hi[bi]
                    p_lo[0::2], p_lo[1::2] = p0_lo[bi], p1_lo[bi]
                    bp = nibble_probs_to_bit_probs(p_hi, p_lo, chunk[bi])
                    ac_b, _ = binary_ac_encode_block(chunk[bi], bp)
                    tot_byp_512 += min(ac_b, 512)
            else:
                xin = np.empty((len(chunk), 512), dtype=np.int64)
                xin[:, 0] = 256
                xin[:, 1:] = chunk[:, :-1]
                xt = torch.from_numpy(xin).cuda()
                cp = compute_copy_lru(xt, ngrams=(2, 3, 4, 6), copy_key_bits=cfg["copy_key_bits"], copy_ways=cfg["copy_ways"])
                preds, _, _ = model(xt, yt, copy_precomp=cp, exact_sram=True, collect_stats=False)
                probs = torch.softmax(preds.float(), dim=-1).cpu().numpy()
                for bi in range(len(chunk)):
                    bp = byte_probs_to_bit_probs(probs[bi], chunk[bi])
                    ac_b, _ = binary_ac_encode_block(chunk[bi], bp)
                    tot_byp_512 += min(ac_b, 512)

    bpb_512 = (tot_byp_512 * 8.0 + n512 * 16.0) / (n512 * 512.0)
    stats = {}
    if collect_stats and z_list:
        stats["act_zeros_pct"] = [round(float(np.mean([z[k] for z in z_list])), 1) for k in range(len(z_list[0]))]
        if c32_list:
            stats["chunk32_zeros_pct"] = [round(float(np.mean([z[k] for z in c32_list])), 1) for k in range(len(c32_list[0]))]
        stats["copy_hit_pct"] = round(float(np.mean(hit_list)), 1)
    return float(bpb_4k), float(bpb_512), stats


def load_eval_pages(n_eval_4k: int = 64, n_eval_512_pages: int = 32) -> tuple[dict, dict, dict]:
    eval4, eval512 = {}, {}
    for w in WORKLOADS:
        te = np.fromfile(PAGES_DIR / f"{w}_test_4kb.bin", dtype=np.uint8).reshape(-1, 4096)
        eval4[w] = te[strided_indices(len(te), n_eval_4k)]
        eval512[w] = te[strided_indices(len(te), n_eval_512_pages)]
    vram = {}
    vdir = PAGES_DIR / "gpu_vram"
    for vn, fn in [("llama3_weights_bf16", "llama3_weights_bf16_4kb.bin"), ("llama3_kv_bf16", "llama3_kv_bf16_4kb.bin")]:
        p = vdir / fn
        if p.exists():
            arr = np.fromfile(p, dtype=np.uint8).reshape(-1, 4096)
            vram[vn] = (arr[strided_indices(len(arr), 64)], arr[strided_indices(len(arr), 32)])
    return eval4, eval512, vram


@torch.inference_mode()
def eval_10seed_fault_grid_memtrace(label: str, model, spec: dict, eval4: dict, eval512: dict) -> dict:
    """10-seed permanent fault-map eval @ f=1.2% (3.0s) and f=4.0% (2.5s) across all 22 workloads (32p 4KB + 16p 512B)."""
    set_ft_bootclamp_train(model, enabled=False)
    # Pre-slice 32 pages (4KB) & 16 pages (128x512B) per workload + precompute copy LRU ONCE for speed!
    fam = spec["family"]
    cfg = spec["cfg"]
    cached = []
    for w in WORKLOADS:
        p4 = eval4[w][strided_indices(len(eval4[w]), 32)]
        p5 = eval512[w][strided_indices(len(eval512[w]), 16)].reshape(-1, 512)
        yt4 = torch.from_numpy(p4.astype(np.int64)).cuda()
        yt5 = torch.from_numpy(p5.astype(np.int64)).cuda()
        if fam == "lean_k2":
            cp4 = compute_copy_lru_k2(yt4, ngrams=cfg["copy_ngrams"], copy_key_bits=cfg["copy_key_bits"], copy_ways=cfg["copy_ways"])
            cp5 = compute_copy_lru_k2(yt5, ngrams=cfg["copy_ngrams"], copy_key_bits=cfg["copy_key_bits"], copy_ways=cfg["copy_ways"])
            cached.append((w, p4, yt4, cp4, p5, yt5, cp5, None, None))
        else:
            x4 = np.empty((len(p4), 4096), dtype=np.int64); x4[:, 0] = 256; x4[:, 1:] = p4[:, :-1]
            x5 = np.empty((len(p5), 512), dtype=np.int64); x5[:, 0] = 256; x5[:, 1:] = p5[:, :-1]
            xt4 = torch.from_numpy(x4).cuda(); xt5 = torch.from_numpy(x5).cuda()
            cp4 = compute_copy_lru(xt4, ngrams=(2, 3, 4, 6), copy_key_bits=cfg["copy_key_bits"], copy_ways=cfg["copy_ways"])
            cp5 = compute_copy_lru(xt5, ngrams=(2, 3, 4, 6), copy_key_bits=cfg["copy_key_bits"], copy_ways=cfg["copy_ways"])
            cached.append((w, p4, yt4, cp4, p5, yt5, cp5, xt4, xt5))

    def _run_one_map():
        r4_wl, r5_wl = {}, {}
        model.eval()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for w, p4, yt4, cp4, p5, yt5, cp5, xt4, xt5 in cached:
                tot4 = 0
                for i in range(0, len(p4), 8):
                    if fam == "lean_k2":
                        cp_s = tuple(t[i : i + 8] for t in cp4)
                        preds, _ = model(yt4[i : i + 8], copy_precomp=cp_s, collect_stats=False)
                        p0_hi = torch.softmax(preds[0].float(), dim=-1).cpu().numpy()
                        p0_lo = torch.softmax(preds[1].float(), dim=-1).cpu().numpy()
                        p1_hi = torch.softmax(preds[2].float(), dim=-1).cpu().numpy()
                        p1_lo = torch.softmax(preds[3].float(), dim=-1).cpu().numpy()
                        for bi in range(len(p0_hi)):
                            ph = np.empty((4096, 16), dtype=np.float32); pl = np.empty((4096, 16), dtype=np.float32)
                            ph[0::2], ph[1::2] = p0_hi[bi], p1_hi[bi]
                            pl[0::2], pl[1::2] = p0_lo[bi], p1_lo[bi]
                            bp = nibble_probs_to_bit_probs(ph, pl, p4[i + bi])
                            ac_b, _ = binary_ac_encode_block(p4[i + bi], bp)
                            tot4 += min(ac_b, 4096)
                    else:
                        cp_s = tuple(t[i : i + 8] for t in cp4)
                        preds, _, _ = model(xt4[i : i + 8], yt4[i : i + 8], copy_precomp=cp_s, exact_sram=True, collect_stats=False)
                        probs = torch.softmax(preds.float(), dim=-1).cpu().numpy()
                        for bi in range(len(probs)):
                            bp = byte_probs_to_bit_probs(probs[bi], p4[i + bi])
                            ac_b, _ = binary_ac_encode_block(p4[i + bi], bp)
                            tot4 += min(ac_b, 4096)
                r4_wl[w] = (tot4 * 8.0 + len(p4) * 32.0) / (len(p4) * 4096.0)

                tot5 = 0
                for i in range(0, len(p5), 64):
                    if fam == "lean_k2":
                        cp_s = tuple(t[i : i + 64] for t in cp5)
                        preds, _ = model(yt5[i : i + 64], copy_precomp=cp_s, collect_stats=False)
                        p0_hi = torch.softmax(preds[0].float(), dim=-1).cpu().numpy()
                        p0_lo = torch.softmax(preds[1].float(), dim=-1).cpu().numpy()
                        p1_hi = torch.softmax(preds[2].float(), dim=-1).cpu().numpy()
                        p1_lo = torch.softmax(preds[3].float(), dim=-1).cpu().numpy()
                        for bi in range(len(p0_hi)):
                            ph = np.empty((512, 16), dtype=np.float32); pl = np.empty((512, 16), dtype=np.float32)
                            ph[0::2], ph[1::2] = p0_hi[bi], p1_hi[bi]
                            pl[0::2], pl[1::2] = p0_lo[bi], p1_lo[bi]
                            bp = nibble_probs_to_bit_probs(ph, pl, p5[i + bi])
                            ac_b, _ = binary_ac_encode_block(p5[i + bi], bp)
                            tot5 += min(ac_b, 512)
                    else:
                        cp_s = tuple(t[i : i + 64] for t in cp5)
                        preds, _, _ = model(xt5[i : i + 64], yt5[i : i + 64], copy_precomp=cp_s, exact_sram=True, collect_stats=False)
                        probs = torch.softmax(preds.float(), dim=-1).cpu().numpy()
                        for bi in range(len(probs)):
                            bp = byte_probs_to_bit_probs(probs[bi], p5[i + bi])
                            ac_b, _ = binary_ac_encode_block(p5[i + bi], bp)
                            tot5 += min(ac_b, 512)
                r5_wl[w] = (tot5 * 8.0 + len(p5) * 16.0) / (len(p5) * 512.0)

        nc4 = float(np.mean([v for w, v in r4_wl.items() if CATEGORIES[w] != "adversarial_crypto"]))
        nc5 = float(np.mean([v for w, v in r5_wl.items() if CATEGORIES[w] != "adversarial_crypto"]))
        return nc4, nc5

    out = {}
    c4 = c5 = None
    for fname, ftype, sev, n_seeds, seed_base in FAULT_SPECS:
        v4s, v5s, cl = [], [], []
        for si in range(n_seeds):
            meta = set_ft_bootclamp_eval(model, fault_type=ftype, severity=sev, seed=seed_base + si, include_head=False)
            nc4, nc5 = _run_one_map()
            v4s.append(nc4); v5s.append(nc5); cl.append(meta["clamped_rows_pct"])
        m4, s4, mx4 = float(np.mean(v4s)), float(np.std(v4s)), float(np.max(v4s))
        m5, s5, mx5 = float(np.mean(v5s)), float(np.std(v5s)), float(np.max(v5s))
        if c4 is None:
            c4, c5 = m4, m5
        out[fname] = {
            "n_seeds": n_seeds,
            "clamped_rows_pct_mean": round(float(np.mean(cl)), 3),
            "avg20_4kb_mean": round(m4, 4), "avg20_4kb_std": round(s4, 4), "avg20_4kb_max": round(mx4, 4),
            "avg20_4kb_delta_mean": round(m4 - c4, 4), "avg20_4kb_delta_max": round(mx4 - c4, 4),
            "avg20_512b_mean": round(m5, 4), "avg20_512b_std": round(s5, 4), "avg20_512b_max": round(mx5, 4),
            "avg20_512b_delta_mean": round(m5 - c5, 4), "avg20_512b_delta_max": round(mx5 - c5, 4),
        }
        print(
            f"  [FT:{label:18s} | {fname:18s}] cl={np.mean(cl):.2f}% | "
            f"4KB avg20={m4:.4f}+/-{s4:.4f} (dM={m4-c4:+.4f}, dMx={mx4-c4:+.4f}) | "
            f"512B avg20={m5:.4f} (dM={m5-c5:+.4f}, dMx={mx5-c5:+.4f})",
            flush=True,
        )
    set_ft_bootclamp_eval(model, "clean", 0.0)
    del cached
    torch.cuda.empty_cache()
    return out


def run_stage1(args):
    out_path = RESULTS_DIR / "hbm_phy_7nm_memtrace_stage1.json"
    ckpt_dir = RESULTS_DIR / "hbm_phy_7nm_memtrace_ckpts"
    npz_dir = RESULTS_DIR / "hbm_phy_7nm_memtrace_npz"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    npz_dir.mkdir(parents=True, exist_ok=True)

    train_pool = load_train_pool(WORKLOADS)
    eval4, eval512, vram = load_eval_pages(64, 32)

    state = {"schema": "hbm_phy_7nm_memtrace_stage1_1.0", "gpu": torch.cuda.get_device_name(0), "models": {}}
    if out_path.exists() and not args.steps:
        try:
            state = json.loads(out_path.read_text())
        except Exception:
            pass

    sel = [s.strip() for s in args.only.split(",") if s.strip()]
    for spec in MODELS_SPEC:
        tag = spec["tag"]
        if sel and tag not in sel:
            continue
        if tag in state["models"] and not args.steps:
            print(f"[SKIP Stage 1] {tag} already completed", flush=True)
            continue

        print(f"\n==================== STAGE 1 (INTRA + FT_BootClamp): {spec['slot']} {tag} ====================", flush=True)
        torch.manual_seed(42); np.random.seed(42)
        model = build_model(spec)
        tr_s = train_model_on_pool(
            model, spec, train_pool, train_mb=spec["stage1_mb"], use_compile=args.compile,
            ft_bootclamp=True, seed=20260101 + abs(hash(tag)) % 1000, label=f"S1_{tag}", steps_override=args.steps,
        )

        # Save checkpoint & sp65 .npz pack
        torch.save({"tag": tag, "spec": spec, "state_dict": model.state_dict()}, ckpt_dir / f"S1_{tag}.pt")
        if spec["family"] == "lean_k2":
            model.export_w158_npz(npz_dir / f"{tag}_memtrace_sp65.npz")
        else:
            model.export_expert0_w158_npz(npz_dir / f"{tag}_memtrace_sp65.npz")

        # Clean 22-workload bit-exact 4KB AC & 512B AC eval
        r4, r5 = {}, {}
        z_acc, c32_acc, hit_acc = [], [], []
        for w in WORKLOADS:
            b4, b5, st = eval_model_on_pages_ac(model, spec, eval4[w], eval512[w], collect_stats=True)
            r4[w] = b4; r5[w] = b5
            if "act_zeros_pct" in st: z_acc.append(st["act_zeros_pct"])
            if "chunk32_zeros_pct" in st: c32_acc.append(st["chunk32_zeros_pct"])
            hit_acc.append(st.get("copy_hit_pct", 0.0))

        mean_z = [round(float(np.mean([x[i] for x in z_acc])), 1) for i in range(len(z_acc[0]))]
        mean_c32 = [round(float(np.mean([x[i] for x in c32_acc])), 1) for i in range(len(c32_acc[0]))] if c32_acc else []
        hw = model.hw_report(mean_z) if spec["family"] == "lean_k2" else model.hw_report(mean_z, mean_c32)

        # Companion GPU-VRAM (Llama-3) zero-shot eval
        vram_res = {}
        for vn, (vp4, vp5) in vram.items():
            vb4, vb5, _ = eval_model_on_pages_ac(model, spec, vp4, vp5, collect_stats=False)
            vram_res[vn] = {"bpb_4kb": round(vb4, 4), "ratio_4kb": round(8.0 / vb4, 3), "bpb_512b": round(vb5, 4), "ratio_512b": round(8.0 / vb5, 3)}

        agg4 = aggregate_metrics(r4)
        agg5 = aggregate_metrics(r5)
        print(
            f"==> [S1:{tag}] 4KB: avg20={agg4['avg_20_non_crypto_bpb']:.4f} ({agg4['avg_20_non_crypto_ratio']:.2f}x) "
            f"avg21={agg4['avg_21_all_bpb']:.4f} crypto={agg4['per_workload_bpb']['crypto_aes_sha256']:.4f} | "
            f"512B: avg20={agg5['avg_20_non_crypto_bpb']:.4f} ({agg5['avg_20_non_crypto_ratio']:.2f}x) | "
            f"VRAM_W={vram_res.get('llama3_weights_bf16',{}).get('bpb_4kb')} KV={vram_res.get('llama3_kv_bf16',{}).get('bpb_4kb')} | "
            f"act_z={mean_z} c32_z={mean_c32} | tr={tr_s}s",
            flush=True,
        )

        # 10-seed FT_BootClamp fault grid (f=1.2% @ 3.0s, f=4.0% @ 2.5s)
        ft_grid = eval_10seed_fault_grid_memtrace(tag, model, spec, eval4, eval512)

        state["models"][tag] = {
            "tag": tag,
            "slot": spec["slot"],
            "family": spec["family"],
            "cfg": spec["cfg"],
            "train_mb": spec["stage1_mb"],
            "train_s": tr_s,
            "act_zeros_pct": mean_z,
            "chunk32_zeros_pct": mean_c32,
            "copy_hit_pct": round(float(np.mean(hit_acc)), 1),
            "hw": hw,
            "intra_eval_4kb": agg4,
            "intra_eval_512b": agg5,
            "gpu_vram_llama3": vram_res,
            "ft_bootclamp_10seed": ft_grid,
        }
        out_path.write_text(json.dumps(state, indent=2))
        print(f"Saved Stage 1 incremental ({len(state['models'])}/5 models) -> {out_path}", flush=True)

        del model
        gc.collect()
        torch.cuda.empty_cache()
        torch._dynamo.reset()

    print("\n=== STAGE 1 COMPLETE ===", flush=True)


def run_stage2(args):
    tag = args.model
    assert tag in SPEC_BY_TAG, f"Unknown model: {tag}"
    spec = SPEC_BY_TAG[tag]
    if args.mode in ("loo21", "strat5"):
        mode = args.mode
    else:
        # Option C default: 21-fold LOO on U0/D1/D2; Domain-Stratified 5-Fold on D3/D5
        mode = "strat5" if tag in ("D3_Dense_1L_d162", "D5_Dense_1L_d384") else "loo21"
    out_path = RESULTS_DIR / f"hbm_phy_7nm_memtrace_{mode}_{tag}.json"

    # Preload ALL 21 clean train pools + eval sets ONCE into RAM
    all_train = {w: np.fromfile(PAGES_DIR / f"{w}_train_4kb.bin", dtype=np.uint8).reshape(-1, 4096) for w in WORKLOADS}
    eval4, eval512, _ = load_eval_pages(64, 32)

    state = {
        "schema": f"hbm_phy_7nm_memtrace_{mode}_clean_2.0",
        "tag": tag, "slot": spec["slot"], "mode": mode,
        "gpu": torch.cuda.get_device_name(0),
        "loo_mb": spec["loo_mb"],
        "folds_done": {},
    }
    if out_path.exists() and not args.steps:
        try:
            state = json.loads(out_path.read_text())
        except Exception:
            pass

    folds = [(f"fold{i}", grp) for i, grp in enumerate(STRATIFIED_5_FOLDS)] if mode == "strat5" else [(w, [w]) for w in WORKLOADS]

    # Build & compile model ONCE; reinit in-place per fold (zero Dynamo recompile penalty across 21 folds!)
    model = build_model(spec)
    compiled_fns = make_compiled_wrappers(model, spec, args.compile)

    t_all = time.perf_counter()
    for fi, (fold_name, held_out_wls) in enumerate(folds):
        if fold_name in state["folds_done"] and not args.steps:
            print(f"[SKIP Stage 2 {tag}] {fold_name} already done", flush=True)
            continue

        held_set = set(held_out_wls)
        train_wls = [w for w in WORKLOADS if w not in held_set]
        assert len(held_set.intersection(train_wls)) == 0, "LOO leakage!"
        train_pool = [all_train[w] for w in train_wls]

        reinit_model_in_place(model, spec, seed=4200 + fi)
        tr_s = train_model_on_pool(
            model, spec, train_pool, train_mb=spec["loo_mb"], use_compile=args.compile,
            ft_bootclamp=False, seed=20260500 + fi * 17, label=f"S2_{tag}_{fold_name}",
            compiled_fns=compiled_fns, steps_override=args.steps,
        )

        fold_res = {"held_out": held_out_wls, "n_train_workloads": len(train_wls), "train_s": tr_s, "per_workload": {}}
        for hw_w in held_out_wls:
            b4, b5, _ = eval_model_on_pages_ac(model, spec, eval4[hw_w], eval512[hw_w], collect_stats=False)
            fold_res["per_workload"][hw_w] = {"bpb_4kb": round(b4, 4), "bpb_512b": round(b5, 4)}
            print(f"  ==> [LOO:{tag} | {hw_w:24s}] UNSEEN 4KB={b4:.4f} ({8/b4:.2f}x) | 512B={b5:.4f} ({8/b5:.2f}x) | {tr_s}s", flush=True)

        state["folds_done"][fold_name] = fold_res
        # Recompute aggregate across all completed held-out workloads so far
        r4_all, r5_all = {}, {}
        for fr in state["folds_done"].values():
            for w_k, w_v in fr["per_workload"].items():
                r4_all[w_k] = w_v["bpb_4kb"]
                r5_all[w_k] = w_v["bpb_512b"]
        if len(r4_all) == len(WORKLOADS):
            state["inter_eval_4kb"] = aggregate_metrics(r4_all)
            state["inter_eval_512b"] = aggregate_metrics(r5_all)
            state["total_elapsed_s"] = round(time.perf_counter() - t_all, 1)
            print(
                f"\n*** [{tag} {mode.upper()} COMPLETE] UNSEEN 4KB: avg20={state['inter_eval_4kb']['avg_20_non_crypto_bpb']:.4f} "
                f"({state['inter_eval_4kb']['avg_20_non_crypto_ratio']:.2f}x) avg21={state['inter_eval_4kb']['avg_21_all_bpb']:.4f} | "
                f"512B: avg20={state['inter_eval_512b']['avg_20_non_crypto_bpb']:.4f} ({state['inter_eval_512b']['avg_20_non_crypto_ratio']:.2f}x) ***",
                flush=True,
            )
        out_path.write_text(json.dumps(state, indent=2))

    del model, compiled_fns
    gc.collect()
    torch.cuda.empty_cache()
    torch._dynamo.reset()


def merge_all():
    out_path = RESULTS_DIR / "hbm_phy_7nm_memtrace_pareto_results.json"
    merged = {
        "schema": "hbm_phy_7nm_memtrace_pareto_clean_2.0",
        "manifest": json.loads((PAGES_DIR / "manifest.json").read_text()) if (PAGES_DIR / "manifest.json").exists() else None,
        "classical": None,
        "stage1_intra_and_ft": None,
        "stage2_inter_cv": {},
    }
    cp = RESULTS_DIR / "hbm_phy_7nm_memtrace_classical_baselines.json"
    if cp.exists():
        merged["classical"] = json.loads(cp.read_text())
    s1 = RESULTS_DIR / "hbm_phy_7nm_memtrace_stage1.json"
    if s1.exists():
        merged["stage1_intra_and_ft"] = json.loads(s1.read_text())
    for spec in MODELS_SPEC:
        tag = spec["tag"]
        for mode in ("loo21", "strat5"):
            p = RESULTS_DIR / f"hbm_phy_7nm_memtrace_{mode}_{tag}.json"
            if p.exists():
                key = tag if tag not in merged["stage2_inter_cv"] else f"{tag}_{mode}"
                merged["stage2_inter_cv"][key] = json.loads(p.read_text())
    out_path.write_text(json.dumps(merged, indent=2))
    print(f"MERGED master clean memtrace Pareto JSON -> {out_path} (stage2 keys: {list(merged['stage2_inter_cv'].keys())})", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, choices=[1, 2], default=None)
    ap.add_argument("--model", type=str, default="")
    ap.add_argument("--mode", type=str, choices=["auto", "loo21", "strat5"], default="auto")
    ap.add_argument("--only", type=str, default="")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--merge", action="store_true")
    args = ap.parse_args()

    if args.merge:
        merge_all()
        return
    if args.stage == 1:
        run_stage1(args)
    elif args.stage == 2:
        run_stage2(args)
    else:
        raise SystemExit("Specify --stage 1, --stage 2 --model <tag>, or --merge")


if __name__ == "__main__":
    main()
