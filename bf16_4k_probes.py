#!/usr/bin/env python3
"""
BF16 4 KB Context Probe Suite on Qwen3-0.6B-Base (mlp.up_proj & coupled gate_proj+up_proj).
Tests all four high-leverage hypotheses apples-to-apples at REAL HashFormerV2 context length
(L=1024 compiled fast train -> L=4096 fine-tune -> unbiased 4 MB L=4096 eval + exact 4 KB SRAM AC):

  Probe 0  : Baseline (B, SA-D_in, L, D_out) at L=4096 (fixes win_len=256 handicap!)
  Probe A1 : Big-endian byte order (SA-D_in, L, D_out, B=[1,0]) -> B0 sits 1 byte after its own B1!
  Probe A2 : Paired-block [B1_512 | B0_512] x 4 per 4 KB block -> keeps B1 contiguous AND conditions B0 on B1!
  Probe B1 : Per-layer correlated-neuron SA ordering (B, L, SA_perlayer_D_out, D_in) -> 4 correlated neurons per 4 KB block!
  Probe B2 : Per-layer correlated-neuron PAIR-interleaved (B, L, pair_k, D_in, 2) -> correlated neuron pairs at distance 1 byte!
  Probe C1 : Cross-tensor block-interleaved [gate_512 | up_512] (B outermost) -> tests nonlinear cross-matrix correlation!
  Probe C2 : Cross-tensor element-interleaved (B, L, D_out, D_in, M=[gate, up]) -> gate & up at distance 1 byte!
  Probe D  : Capacity scaling (small 188KB vs medium 375KB vs 1.1MB 4-layer) on the winning layout!

Zero manual per-field bit manipulation — purely raw uint8 byte layouts.
"""

import ctypes
import glob
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from torch.func import functional_call

from dwn_byte_lut6 import byte_probs_to_bit_probs
from run_nand_evo import binary_ac_encode_block
from supertensor_ga_reorder import compress_zstd_size
from train_v2_canonical import BitLinearA, HashFormerV2

_lib = ctypes.CDLL("/home/matt/compression/libtensor_reorder.so")
_lib.simulated_annealing_order.argtypes = [
    ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
    ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_uint64,
]
_lib.simulated_annealing_order.restype = ctypes.c_double


def c_sa(feat: np.ndarray, init_perm: np.ndarray, steps: int = 500_000, seed: int = 42) -> np.ndarray:
    f = np.ascontiguousarray(feat, dtype=np.float32)
    N, D = f.shape
    perm = np.ascontiguousarray(init_perm, dtype=np.int32).copy()
    rng = np.random.default_rng(seed)
    a = rng.integers(0, N, size=min(1000, N))
    b = rng.integers(0, N, size=min(1000, N))
    d2 = float(np.mean(np.sum((f[a] - f[b]) ** 2, axis=1)))
    _lib.simulated_annealing_order(f.ctypes.data, N, D, perm.ctypes.data, steps, max(1e-6, d2 * 0.5), max(1e-9, d2 * 1e-4), seed)
    return perm.astype(np.int64)


def packed_bytes(model: HashFormerV2) -> int:
    tern = sum(m.weight.numel() for m in model.modules() if isinstance(m, BitLinearA))
    tot = sum(p.numel() for p in model.parameters())
    return int(math.ceil(tern * 1.585 / 8.0) + (tot - tern) * 2)


@torch.inference_mode()
def gpu_hellinger_pca(rows_u8: np.ndarray, k_pca: int = 12):
    N, M = rows_u8.shape
    hists = torch.zeros((N, 256), dtype=torch.float32, device="cuda")
    for s in range(0, N, 2048):
        e = min(N, s + 2048)
        x = torch.from_numpy(np.ascontiguousarray(rows_u8[s:e])).to("cuda", dtype=torch.int64)
        hists[s:e].scatter_add_(1, x, torch.ones_like(x, dtype=torch.float32))
    hists /= float(M)
    p = hists.clamp_min(1e-12)
    ent = -(p * torch.log2(p)).sum(dim=1).cpu().numpy()
    hs = torch.sqrt(hists)
    hsc = hs - hs.mean(dim=0, keepdim=True)
    U, S, _ = torch.svd_lowrank(hsc, q=min(k_pca, min(N, 256) - 1), niter=4)
    return ent, (U * S).cpu().numpy().astype(np.float32)


def load_qwen3_mlp():
    path = sorted(
        glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B-Base/snapshots/*/*.safetensors"))
    )[0]
    with safe_open(path, framework="pt") as f:
        up_keys = sorted([k for k in f.keys() if k.endswith("mlp.up_proj.weight")], key=lambda s: int(s.split(".")[2]))
        gate_keys = sorted([k for k in f.keys() if k.endswith("mlp.gate_proj.weight")], key=lambda s: int(s.split(".")[2]))
        up_bf16 = torch.stack([f.get_tensor(k) for k in up_keys], dim=0)     # (28, 3072, 1024) bf16
        gate_bf16 = torch.stack([f.get_tensor(k) for k in gate_keys], dim=0) # (28, 3072, 1024) bf16
    up_u8 = up_bf16.contiguous().view(torch.uint8).numpy().reshape(len(up_keys), 3072, 1024, 2)
    gate_u8 = gate_bf16.contiguous().view(torch.uint8).numpy().reshape(len(gate_keys), 3072, 1024, 2)
    return up_bf16, up_u8, gate_u8


def build_probe_streams(up_bf16: torch.Tensor, up_u8: np.ndarray, gate_u8: np.ndarray):
    """
    Build all probe streams as contiguous 2D arrays of shape (N_blocks, 4096) uint8
    plus a boolean mask `b1_mask` of shape (4096,) or per-block type so we can report
    B0 (mantissa+exp_lo) and B1 (sign+exp_hi) bpb SEPARATELY for every probe!
    """
    L, D_out, D_in, B = up_u8.shape
    t0 = time.perf_counter()

    # Shared SA ordering on D_in (residual stream)
    t_bdlo = np.ascontiguousarray(up_u8.transpose(3, 2, 0, 1))  # (2, 1024, 28, 3072)
    e0, hp0 = gpu_hellinger_pca(t_bdlo[0].reshape(1024, -1), k_pca=12)
    e1, hp1 = gpu_hellinger_pca(t_bdlo[1].reshape(1024, -1), k_pca=12)
    perm_in = c_sa(np.concatenate([hp0, hp1], axis=1), np.argsort(e0 + e1), steps=600_000, seed=42)
    t_bdlo_sa = np.ascontiguousarray(t_bdlo[:, perm_in, :, :])  # (2, 1024, 28, 3072)

    # Probe 0: Baseline (B, SA-D_in, L, D_out) -> first half of 4KB blocks are B0, second half B1
    p0_flat = t_bdlo_sa.ravel()
    n_blk = len(p0_flat) // 4096
    p0_blocks = p0_flat[: n_blk * 4096].reshape(n_blk, 4096)
    p0_is_b1 = np.zeros((n_blk, 4096), dtype=np.bool_)
    p0_is_b1[n_blk // 2 :] = True

    # Probe A1: Big-endian byte order (SA-D_in, L, D_out, B=[1, 0]) -> B1[t], B0[t] at distance 1 byte!
    t_a1 = np.ascontiguousarray(t_bdlo_sa.transpose(1, 2, 3, 0)[..., ::-1])  # (1024, 28, 3072, 2) with [B1, B0]
    pa1_blocks = t_a1.ravel()[: n_blk * 4096].reshape(n_blk, 4096)
    pa1_is_b1 = np.zeros((1, 4096), dtype=np.bool_)
    pa1_is_b1[0, 0::2] = True  # even indices are B1, odd are B0!

    # Probe A2: Paired-block [B1_512 | B0_512] x 4 inside each 4 KB block!
    # Reshape each byte-plane into chunks of 512 bytes: (N_512, 512)
    b0_512 = t_bdlo_sa[0].ravel()[: (n_blk // 2) * 4096].reshape(-1, 512)
    b1_512 = t_bdlo_sa[1].ravel()[: (n_blk // 2) * 4096].reshape(-1, 512)
    # Interleave [B1_512, B0_512] -> (N_512, 2, 512) -> (n_blk, 4096)
    pa2_blocks = np.ascontiguousarray(np.stack([b1_512, b0_512], axis=1)).reshape(n_blk, 4096)
    pa2_is_b1 = np.zeros((1, 4096), dtype=np.bool_)
    for g in range(4):
        pa2_is_b1[0, g * 1024 : g * 1024 + 512] = True

    # Probe A3: Paired-block [B1_2048 | B0_2048] inside each 4 KB block!
    b0_2k = t_bdlo_sa[0].ravel()[: (n_blk // 2) * 4096].reshape(-1, 2048)
    b1_2k = t_bdlo_sa[1].ravel()[: (n_blk // 2) * 4096].reshape(-1, 2048)
    pa3_blocks = np.ascontiguousarray(np.stack([b1_2k, b0_2k], axis=1)).reshape(n_blk, 4096)
    pa3_is_b1 = np.zeros((1, 4096), dtype=np.bool_)
    pa3_is_b1[0, :2048] = True

    # Probe B1 & B2: Per-layer correlated-neuron SA ordering!
    # For each layer l independently, project normalized W_f32[l] (3072, 1024) -> top 24 PCs on GPU, run C-SA!
    perms_pl = np.zeros((L, D_out), dtype=np.int64)
    up_reordered = np.empty_like(up_u8)
    for l in range(L):
        wl = up_bf16[l].cuda().float()  # (3072, 1024)
        wl = wl / (wl.norm(dim=1, keepdim=True) + 1e-6)
        U, S, _ = torch.svd_lowrank(wl, q=24, niter=4)
        feat = (U * S).cpu().numpy().astype(np.float32)
        p_l = c_sa(feat, np.argsort(feat[:, 0]), steps=400_000, seed=100 + l)
        perms_pl[l] = p_l
        up_reordered[l] = up_u8[l, p_l]
    # Also apply SA-D_in along D_in so both axes are clean
    up_reordered_in = np.ascontiguousarray(up_reordered[:, :, perm_in, :])

    # B1: (B, L, SA_perlayer_D_out, SA_D_in) -> 4 consecutive correlated neurons (4 x 1024 B) per 4 KB block!
    pb1_blocks = np.ascontiguousarray(up_reordered_in.transpose(3, 0, 1, 2)).ravel()[: n_blk * 4096].reshape(n_blk, 4096)
    pb1_is_b1 = p0_is_b1.copy()

    # B2: Pair-interleaved correlated neurons: (B, L, pair=1536, SA_D_in=1024, 2) -> correlated neuron pair at dist 1 byte!
    pb2_arr = up_reordered_in.transpose(3, 0, 1, 2).reshape(2, L, D_out // 2, 2, D_in).transpose(0, 1, 2, 4, 3)
    pb2_blocks = np.ascontiguousarray(pb2_arr).ravel()[: n_blk * 4096].reshape(n_blk, 4096)
    pb2_is_b1 = p0_is_b1.copy()

    # Probe B3: Combine Per-layer correlated-neuron SA + Paired-block [B1_2048 | B0_2048] (2 correlated neurons' B1 then B0!)
    b0_pl_2k = pb1_blocks[: n_blk // 2].reshape(-1, 2048)
    b1_pl_2k = pb1_blocks[n_blk // 2 :].reshape(-1, 2048)
    pb3_blocks = np.ascontiguousarray(np.stack([b1_pl_2k, b0_pl_2k], axis=1)).reshape(n_blk, 4096)
    pb3_is_b1 = pa3_is_b1.copy()

    # Probe C1 & C2: Cross-tensor interleaving (gate_proj + up_proj, 352.3 MB -> 86,016 4KB blocks)
    # Order both by (B, L, D_out, SA_D_in) so (l, i, j) match pixel-for-pixel between gate and up!
    g_ord = np.ascontiguousarray(gate_u8[:, :, perm_in, :].transpose(3, 0, 1, 2))  # (2, 28, 3072, 1024)
    u_ord = np.ascontiguousarray(up_u8[:, :, perm_in, :].transpose(3, 0, 1, 2))    # (2, 28, 3072, 1024)
    # C1: [gate_512 | up_512] within each byte-plane!
    g_512 = g_ord.reshape(2, -1, 512)
    u_512 = u_ord.reshape(2, -1, 512)
    pc1_arr = np.ascontiguousarray(np.stack([g_512, u_512], axis=2))  # (2, N512, 2, 512)
    n_blk_2x = pc1_arr.nbytes // 4096
    pc1_blocks = pc1_arr.ravel()[: n_blk_2x * 4096].reshape(n_blk_2x, 4096)
    pc1_is_b1 = np.zeros((n_blk_2x, 4096), dtype=np.bool_)
    pc1_is_b1[n_blk_2x // 2 :] = True

    # C2: Element-interleaved (B, L, D_out, SA_D_in, M=[gate, up]) -> gate & up at distance 1 byte!
    pc2_arr = np.ascontiguousarray(np.stack([g_ord, u_ord], axis=-1))  # (2, 28, 3072, 1024, 2)
    pc2_blocks = pc2_arr.ravel()[: n_blk_2x * 4096].reshape(n_blk_2x, 4096)
    pc2_is_b1 = pc1_is_b1.copy()

    # C0: Separate gate & up control (same 2x data, no cross-tensor interleaving!)
    pc0_blocks = np.ascontiguousarray(np.stack([g_ord, u_ord], axis=1)).ravel()[: n_blk_2x * 4096].reshape(n_blk_2x, 4096)
    pc0_is_b1 = pc1_is_b1.copy()

    print(f"Built all 9 probe streams in {time.perf_counter()-t0:.1f}s", flush=True)
    return [
        ("P0_base_(B,SA-Din,L,Dout)",         p0_blocks,  p0_is_b1,  2048),
        ("PA1_bigendian_[B1,B0]_dist1",       pa1_blocks, pa1_is_b1, 2048),
        ("PA2_paired_[B1_512|B0_512]",        pa2_blocks, pa2_is_b1, 2048),
        ("PA3_paired_[B1_2048|B0_2048]",      pa3_blocks, pa3_is_b1, 2048),
        ("PB1_perlayer_SA_neurons_(B,L,O,I)", pb1_blocks, pb1_is_b1, 2048 + 2 * L * D_out),
        ("PB2_perlayer_SA_pair_dist1",        pb2_blocks, pb2_is_b1, 2048 + 2 * L * D_out),
        ("PB3_perlayer_SA+[B1_2K|B0_2K]",     pb3_blocks, pb3_is_b1, 2048 + 2 * L * D_out),
        ("PC0_gate+up_SEPARATE_ctrl",         pc0_blocks, pc0_is_b1, 2048),
        ("PC1_gate+up_[g512|u512]",           pc1_blocks, pc1_is_b1, 2048),
        ("PC2_gate+up_interleaved_dist1",     pc2_blocks, pc2_is_b1, 2048),
    ]


def make_runner_4096(cfg: dict, bs_4096: int = 8):
    """Tries static torch.compile(dynamic=False) at L=4096; falls back cleanly to eager if Inductor hits SplitScan bug."""
    tmpl = HashFormerV2(**cfg).cuda()
    try:
        @torch.compile(dynamic=False)
        def _fn(params, buffers, x, tau, nth):
            return functional_call(
                tmpl, (params, buffers), (x,),
                dict(tau=tau, null_thresh=nth, hard_keys=True, hard_select=True, use_ckpt=False),
            )
        t0 = time.perf_counter()
        x = torch.randint(0, 256, (bs_4096, 4096), device="cuda")
        y = torch.randint(0, 256, (bs_4096, 4096), device="cuda")
        tau = torch.tensor(0.5, device="cuda"); nth = torch.tensor(8.6, device="cuda")
        m = HashFormerV2(**cfg).cuda()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits, bal, _, _ = _fn(dict(m.named_parameters()), dict(m.named_buffers()), x, tau, nth)
            (F.cross_entropy(logits.reshape(-1, 256), y.reshape(-1)) + 0.04 * bal).backward()
        torch.cuda.synchronize()
        # Time 3 compiled steps
        t1 = time.perf_counter()
        for _ in range(3):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits, bal, _, _ = _fn(dict(m.named_parameters()), dict(m.named_buffers()), x, tau, nth)
                (F.cross_entropy(logits.reshape(-1, 256), y.reshape(-1)) + 0.04 * bal).backward()
        torch.cuda.synchronize()
        sps = 3.0 / max(1e-3, time.perf_counter() - t1)
        print(f"Compiled STATIC L=4096 graph in {time.perf_counter()-t0:.1f}s -> {sps:.2f} step/s @ bs={bs_4096}!", flush=True)
        del m
        return _fn, True
    except Exception as e:
        print(f"Static L=4096 compile failed ({type(e).__name__}: {str(e)[:120]}), using eager L=4096!", flush=True)
        return None, False


def train_and_eval_4k(
    name: str,
    blocks: np.ndarray,
    is_b1_mask: np.ndarray,
    map_bytes: int,
    cfg: dict,
    compiled_4096,
    steps_4096: int = 240,
    bs_4096: int = 8,
    eval_blocks: int = 512,
):
    """
    Trains a fresh HashFormerV2 100% at FULL L=4096 (4 KB context from step 1!),
    then evaluates on `eval_blocks` stratified 4 KB blocks (2.1 MB!) reporting
    total bpb, B0 bpb, B1 bpb, Total MDL, and exact 4 KB 1-slot SRAM Binary AC!
    """
    t0 = time.perf_counter()
    N_blk = blocks.shape[0]
    raw_bytes = blocks.nbytes
    zstd1_b = compress_zstd_size(blocks, 1)
    zstd1_bpb = 8.0 * zstd1_b / raw_bytes

    torch.manual_seed(42)
    model = HashFormerV2(**cfg).cuda()
    mod_bytes = packed_bytes(model)
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=0.01, fused=True)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps_4096, eta_min=2.0e-4)

    blk_gpu = torch.from_numpy(blocks).cuda()
    tau_t = torch.tensor(0.85, device="cuda", dtype=torch.float32)
    nth_t = torch.tensor(-1.5, device="cuda", dtype=torch.float32)
    null_final = cfg["key_bits"] - 0.4
    params, buffers = dict(model.named_parameters()), dict(model.named_buffers())
    gen = torch.Generator(device="cuda").manual_seed(12345)

    model.train()
    for st in range(1, steps_4096 + 1):
        frac = (st - 1) / max(1, steps_4096 - 1)
        tau = 0.85 * ((0.14 / 0.85) ** frac)
        nth = -1.5 + (null_final + 1.5) * min(1.0, frac / 0.25)
        tau_t.fill_(tau); nth_t.fill_(nth)

        bi = torch.randint(0, N_blk, (bs_4096,), generator=gen, device="cuda")
        yt = blk_gpu[bi].to(torch.int64)
        xt = torch.empty_like(yt)
        xt[:, 0] = 256
        xt[:, 1:] = yt[:, :-1]

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            if compiled_4096 is not None:
                logits, bal, _, _ = compiled_4096(params, buffers, xt, tau_t, nth_t)
            else:
                logits, bal, _, _ = model(xt, tau=tau_t, null_thresh=nth_t, hard_keys=True, hard_select=True, use_ckpt=False)
            ce = F.cross_entropy(logits.reshape(-1, 256), yt.reshape(-1)) / math.log(2.0)
            loss = ce + 0.04 * bal
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.7)
        opt.step(); sched.step()

    # Stratified 4 KB Evaluation across `eval_blocks` evenly spaced across the whole stream (2.1 MB!)
    model.eval()
    eval_ids = np.linspace(0, N_blk - 1, eval_blocks, dtype=np.int64)
    b0_sum = b0_cnt = b1_sum = b1_cnt = 0.0
    tot_sum = tot_cnt = 0.0
    ac_ids = set(np.linspace(0, eval_blocks - 1, 32, dtype=np.int64).tolist())
    ac_bytes_tot = 0
    ac_raw_tot = 0
    sram_hits = []

    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for i0 in range(0, eval_blocks, bs_4096):
            i1 = min(eval_blocks, i0 + bs_4096)
            ids = eval_ids[i0:i1]
            yt = blk_gpu[torch.from_numpy(ids).cuda()].to(torch.int64)
            xt = torch.empty_like(yt)
            xt[:, 0] = 256
            xt[:, 1:] = yt[:, :-1]
            if compiled_4096 is not None and (i1 - i0) == bs_4096:
                logits, _, _, _ = compiled_4096(params, buffers, xt, torch.tensor(0.14, device="cuda"), torch.tensor(null_final, device="cuda"))
            else:
                logits, _, _, _ = model(xt, tau=0.14, null_thresh=null_final, hard_keys=True, hard_select=True, use_ckpt=False)
            ce_tok = (F.cross_entropy(logits.reshape(-1, 256), yt.reshape(-1), reduction="none").reshape(i1 - i0, 4096).float() / math.log(2.0)).cpu().numpy()
            tot_sum += float(ce_tok.sum()); tot_cnt += ce_tok.size
            for loc_j, blk_id in enumerate(ids):
                m_b1 = is_b1_mask[0] if is_b1_mask.shape[0] == 1 else is_b1_mask[blk_id]
                b1_vals = ce_tok[loc_j][m_b1]
                b0_vals = ce_tok[loc_j][~m_b1]
                b1_sum += float(b1_vals.sum()); b1_cnt += len(b1_vals)
                b0_sum += float(b0_vals.sum()); b0_cnt += len(b0_vals)

        for idx_pos in sorted(ac_ids):
            blk_id = int(eval_ids[idx_pos])
            raw_b = blocks[blk_id]
            x_in = np.empty((1, 4096), dtype=np.int64); x_in[0, 0] = 256; x_in[0, 1:] = raw_b[:-1]
            logits, _, _, lstats = model(torch.from_numpy(x_in).cuda(), exact_sram=True)
            for st in lstats:
                sram_hits.append(st["hit_pct"])
            probs = torch.softmax(logits[0].float(), dim=-1).cpu().numpy()
            ac_b, _ = binary_ac_encode_block(raw_b, byte_probs_to_bit_probs(probs, raw_b))
            ac_bytes_tot += ac_b + 4
            ac_raw_tot += 4096

    stream_bpb = tot_sum / tot_cnt
    b0_bpb = b0_sum / max(1.0, b0_cnt)
    b1_bpb = b1_sum / max(1.0, b1_cnt)
    ovh_bpb = 8.0 * (mod_bytes + map_bytes) / raw_bytes
    total_mdl = stream_bpb + ovh_bpb
    exact_ac_bpb = 8.0 * ac_bytes_tot / ac_raw_tot
    exact_ac_total = exact_ac_bpb + ovh_bpb
    dt = time.perf_counter() - t0
    print(
        f"{name:<36} | Zstd1={zstd1_bpb:.4f} | 4K_stream={stream_bpb:.4f} (B0={b0_bpb:.4f}, B1={b1_bpb:.4f}) "
        f"| MDL={total_mdl:.4f} ({100*total_mdl/8:.3f}%) | AC4K={exact_ac_total:.4f} (hit={np.mean(sram_hits):.1f}%) | {dt:.1f}s",
        flush=True,
    )
    del blk_gpu, model
    torch.cuda.empty_cache()
    return {
        "name": name,
        "raw_bytes": raw_bytes,
        "zstd1_bpb": zstd1_bpb,
        "stream_4k_bpb": stream_bpb,
        "b0_bpb": b0_bpb,
        "b1_bpb": b1_bpb,
        "model_bytes": mod_bytes,
        "map_bytes": map_bytes,
        "ovh_bpb": ovh_bpb,
        "total_mdl_bpb": total_mdl,
        "exact_ac_4k_bpb": exact_ac_bpb,
        "exact_ac_total_bpb": exact_ac_total,
        "sram_hit_pct": float(np.mean(sram_hits)),
        "elapsed_s": round(dt, 1),
    }


def main():
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True

    up_bf16, up_u8, gate_u8 = load_qwen3_mlp()
    probes = build_probe_streams(up_bf16, up_u8, gate_u8)

    cfg_small = dict(d_model=144, n_layers=2, n_heads=6, d_ff=336, key_bits=9, val_bits=16, act_bits=5)
    fn_4k, is_comp = make_runner_4096(cfg_small, bs_4096=8)
    steps_probe = 320 if is_comp else 160

    print(f"\n{'='*138}", flush=True)
    print(f"BF16 FULL-4K-FROM-STEP-1 PROBE SUITE (L=4096 x {steps_probe} steps @ bs=8, key_bits=9, compiled={is_comp})", flush=True)
    print(f"{'='*138}", flush=True)

    results = []
    for name, blocks, is_b1, map_b in probes:
        r = train_and_eval_4k(
            name, blocks, is_b1, map_b, cfg_small, fn_4k,
            steps_4096=steps_probe, bs_4096=8, eval_blocks=512,
        )
        results.append(r)
        os.makedirs("results", exist_ok=True)
        with open("results/bf16_4k_probes.json", "w") as f:
            json.dump(results, f, indent=2)

    # Probe D: Scale capacity on the BEST single-tensor (up_proj) layout!
    up_only = [r for r in results if not r["name"].startswith("PC")]
    best_r = min(up_only, key=lambda r: r["total_mdl_bpb"])
    best_entry = [p for p in probes if p[0] == best_r["name"]][0]
    print(f"\n{'='*138}", flush=True)
    print(f"PROBE D: CAPACITY SCALING AT FULL L=4096 ON WINNER: {best_r['name']} (small MDL={best_r['total_mdl_bpb']:.4f} bpb)", flush=True)
    print(f"{'='*138}", flush=True)

    for tag, cfg_cap, bs_c, st_comp, st_eag in [
        ("PD1_medium_3L_d192", dict(d_model=192, n_layers=3, n_heads=6, d_ff=448, key_bits=9, val_bits=16, act_bits=5), 8, 450, 200),
        ("PD2_large_4L_d288",  dict(d_model=288, n_layers=4, n_heads=8, d_ff=672, key_bits=9, val_bits=16, act_bits=5), 4, 550, 220),
    ]:
        fn_cap, comp_c = make_runner_4096(cfg_cap, bs_4096=bs_c)
        rc = train_and_eval_4k(
            f"{tag} [{best_entry[0]}]", best_entry[1], best_entry[2], best_entry[3], cfg_cap, fn_cap,
            steps_4096=st_comp if comp_c else st_eag, bs_4096=bs_c, eval_blocks=512,
        )
        results.append(rc)
        with open("results/bf16_4k_probes.json", "w") as f:
            json.dump(results, f, indent=2)

    print("\nSaved -> results/bf16_4k_probes.json", flush=True)


if __name__ == "__main__":
    main()
