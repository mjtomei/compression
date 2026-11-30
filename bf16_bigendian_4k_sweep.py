#!/usr/bin/env python3
"""
Part 1: Exhaustive Big-Endian [B1, B0] 4 KB Dimension-Ordering & Cross-Tensor Sweep
        directly under HashFormerV2 (L=1024 compiled warmup -> full L=4096 fine-tune
        -> 2.1 MB stratified 4 KB eval + exact 4 KB 1-slot SRAM Binary AC).
Part 2: Deep Training (small 188KB & medium 375KB) + Section-Specialized Portfolio (K=4)
        on the winning Big-Endian [B1, B0] layout, checking how far below H0(B1,B0)=5.2773 bpb
        and per-row H0~5.2597 bpb we can push exact lossless compression!

Zero manual per-field bit manipulation — purely raw uint8 byte permutations.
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


def make_compiled_1024(cfg: dict, bs_1024: int = 32):
    tmpl = HashFormerV2(**cfg).cuda()

    @torch.compile(dynamic=False)
    def _fn(params, buffers, x, tau, nth):
        return functional_call(tmpl, (params, buffers), (x,), dict(tau=tau, null_thresh=nth, hard_keys=True, hard_select=True, use_ckpt=False))

    t0 = time.perf_counter()
    x = torch.randint(0, 256, (bs_1024, 1024), device="cuda")
    y = torch.randint(0, 256, (bs_1024, 1024), device="cuda")
    tau = torch.tensor(0.5, device="cuda")
    nth = torch.tensor(8.6, device="cuda")
    m = HashFormerV2(**cfg).cuda()
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        logits, bal, _, _ = _fn(dict(m.named_parameters()), dict(m.named_buffers()), x, tau, nth)
        (F.cross_entropy(logits.reshape(-1, 256), y.reshape(-1)) + 0.04 * bal).backward()
    torch.cuda.synchronize()
    print(f"Compiled L=1024 graph for d={cfg['d_model']} L={cfg['n_layers']} in {time.perf_counter()-t0:.1f}s", flush=True)
    del m
    return _fn


def build_bigendian_layouts():
    path = sorted(
        glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B-Base/snapshots/*/*.safetensors"))
    )[0]
    with safe_open(path, framework="pt") as f:
        up_keys = sorted([k for k in f.keys() if k.endswith("mlp.up_proj.weight")], key=lambda s: int(s.split(".")[2]))
        gate_keys = sorted([k for k in f.keys() if k.endswith("mlp.gate_proj.weight")], key=lambda s: int(s.split(".")[2]))
        up_bf16 = torch.stack([f.get_tensor(k) for k in up_keys], dim=0)
        gate_bf16 = torch.stack([f.get_tensor(k) for k in gate_keys], dim=0)
    L, D_out, D_in = up_bf16.shape
    # Big-endian raw bytes [B1, B0] (simply reversing the last byte axis!)
    up_be = np.ascontiguousarray(up_bf16.contiguous().view(torch.uint8).numpy().reshape(L, D_out, D_in, 2)[..., ::-1])
    gate_be = np.ascontiguousarray(gate_bf16.contiguous().view(torch.uint8).numpy().reshape(L, D_out, D_in, 2)[..., ::-1])

    t0 = time.perf_counter()
    # SA ordering along D_in (residual stream)
    u_din_b1 = np.ascontiguousarray(up_be[:, :, :, 0].transpose(2, 0, 1).reshape(D_in, -1))
    u_din_b0 = np.ascontiguousarray(up_be[:, :, :, 1].transpose(2, 0, 1).reshape(D_in, -1))
    e1, hp1 = gpu_hellinger_pca(u_din_b1, k_pca=12)
    e0, hp0 = gpu_hellinger_pca(u_din_b0, k_pca=12)
    perm_in = c_sa(np.concatenate([hp1, hp0], axis=1), np.argsort(e1 + e0), steps=600_000, seed=42)

    # Per-layer correlated-neuron SA ordering along D_out
    up_be_pl = np.empty_like(up_be)
    for l in range(L):
        wl = up_bf16[l].cuda().float()
        wl = wl / (wl.norm(dim=1, keepdim=True) + 1e-6)
        U, S, _ = torch.svd_lowrank(wl, q=24, niter=4)
        feat = (U * S).cpu().numpy().astype(np.float32)
        p_l = c_sa(feat, np.argsort(feat[:, 0]), steps=350_000, seed=100 + l)
        up_be_pl[l] = up_be[l, p_l]

    def to_4k(arr):
        flat = np.ascontiguousarray(arr).ravel()
        nb = len(flat) // 4096
        return flat[: nb * 4096].reshape(nb, 4096)

    up_be_sain = np.ascontiguousarray(up_be[:, :, perm_in, :])
    gate_be_sain = np.ascontiguousarray(gate_be[:, :, perm_in, :])

    # Cross-tensor block-interleaved [gate_1024B | up_1024B] in (L, SA_D_in, D_out, [B1,B0]) order
    g_lid = np.ascontiguousarray(gate_be_sain.transpose(0, 2, 1, 3)).reshape(-1, 1024)
    u_lid = np.ascontiguousarray(up_be_sain.transpose(0, 2, 1, 3)).reshape(-1, 1024)
    be10_blk = to_4k(np.stack([g_lid, u_lid], axis=1))

    # Cross-tensor element-interleaved [gate_B1, gate_B0, up_B1, up_B0] in (L, SA_D_in, D_out, M=2, [B1,B0])
    be9_elem = to_4k(np.stack([gate_be_sain.transpose(0, 2, 1, 3), up_be_sain.transpose(0, 2, 1, 3)], axis=3))

    layouts = [
        ("BE1_(L,D_out,D_in,[B1,B0])",          to_4k(up_be),                                     0),
        ("BE2_(L,D_in,D_out,[B1,B0])",          to_4k(up_be.transpose(0, 2, 1, 3)),               0),
        ("BE3_(D_in,L,D_out,[B1,B0])",          to_4k(up_be.transpose(2, 0, 1, 3)),               0),
        ("BE4_(SA-D_in,L,D_out,[B1,B0])",       to_4k(up_be_sain.transpose(2, 0, 1, 3)),          2 * D_in),
        ("BE5_(D_out,L,D_in,[B1,B0])",          to_4k(up_be.transpose(1, 0, 2, 3)),               0),
        ("BE6_(D_in,D_out,L,[B1,B0])",          to_4k(up_be.transpose(2, 1, 0, 3)),               0),
        ("BE7_(D_out,D_in,L,[B1,B0])",          to_4k(up_be.transpose(1, 2, 0, 3)),               0),
        ("BE8_(L,SA-pl-D_out,SA-D_in,[B1,B0])", to_4k(up_be_pl[:, :, perm_in, :]),                2 * D_in + 2 * L * D_out),
        ("BE9_gate+up_elem_(L,Din,Dout,M,BE)",  be9_elem,                                         2 * D_in),
        ("BE10_gate+up_[g1K|u1K]_BE",           be10_blk,                                         2 * D_in),
    ]
    print(f"Built all 10 Big-Endian [B1, B0] 4 KB layouts in {time.perf_counter()-t0:.1f}s", flush=True)
    return layouts


def train_eval_be_4k(
    name: str,
    blocks: np.ndarray,
    map_bytes: int,
    cfg: dict,
    compiled_1024,
    steps_1024: int = 420,
    steps_4096: int = 100,
    bs_1024: int = 32,
    bs_4096: int = 8,
    eval_blocks: int = 512,
    ac_blocks: int = 48,
    return_model: bool = False,
):
    """
    Fast compiled L=1024 -> full L=4096 fine-tune -> 2.1 MB stratified 4 KB eval + exact 4 KB 1-slot SRAM AC.
    Note: in ALL big-endian [B1, B0] layouts, even byte positions are B1 and odd byte positions are B0!
    """
    t0 = time.perf_counter()
    N_blk = blocks.shape[0]
    raw_bytes = blocks.nbytes

    torch.manual_seed(42)
    model = HashFormerV2(**cfg).cuda()
    mod_bytes = packed_bytes(model)
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=0.01, fused=True)
    tot_steps = steps_1024 + steps_4096
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=tot_steps, eta_min=1.5e-4)

    blk_gpu = torch.from_numpy(blocks).cuda()
    arange_1k = torch.arange(1024, dtype=torch.int64, device="cuda")
    tau_t = torch.tensor(0.85, device="cuda", dtype=torch.float32)
    nth_t = torch.tensor(-1.5, device="cuda", dtype=torch.float32)
    null_final = cfg["key_bits"] - 0.4
    params, buffers = dict(model.named_parameters()), dict(model.named_buffers())
    gen = torch.Generator(device="cuda").manual_seed(12345)

    model.train()
    # Stage 1: Fast compiled L=1024 (32 KB/step)
    for st in range(1, steps_1024 + 1):
        frac = (st - 1) / max(1, tot_steps - 1)
        tau = 0.85 * ((0.14 / 0.85) ** frac)
        nth = -1.5 + (null_final + 1.5) * min(1.0, frac / 0.25)
        tau_t.fill_(tau); nth_t.fill_(nth)

        bi = torch.randint(0, N_blk, (bs_1024,), generator=gen, device="cuda")
        # Always even-aligned 1024-byte chunk so even=B1, odd=B0!
        off = torch.randint(0, 4, (bs_1024,), generator=gen, device="cuda") * 1024
        idx = off[:, None] + arange_1k[None, :]
        yt = blk_gpu[bi[:, None], idx].to(torch.int64)
        prev_idx = (off - 1).clamp_min(0)
        prev_b = blk_gpu[bi, prev_idx].to(torch.int64)
        xt = torch.empty_like(yt)
        xt[:, 0] = torch.where(off == 0, 256, prev_b)
        xt[:, 1:] = yt[:, :-1]

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits, bal, _, _ = compiled_1024(params, buffers, xt, tau_t, nth_t)
            ce = F.cross_entropy(logits.reshape(-1, 256), yt.reshape(-1)) / math.log(2.0)
            loss = ce + 0.04 * bal
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.7)
        opt.step(); sched.step()

    # Stage 2: Full L=4096 eager fine-tune
    for st in range(steps_1024 + 1, tot_steps + 1):
        frac = (st - 1) / max(1, tot_steps - 1)
        tau = 0.85 * ((0.14 / 0.85) ** frac)
        tau_t.fill_(tau); nth_t.fill_(null_final)

        bi = torch.randint(0, N_blk, (bs_4096,), generator=gen, device="cuda")
        yt = blk_gpu[bi].to(torch.int64)
        xt = torch.empty_like(yt)
        xt[:, 0] = 256
        xt[:, 1:] = yt[:, :-1]

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits, bal, _, _ = model(xt, tau=tau_t, null_thresh=nth_t, hard_keys=True, hard_select=True, use_ckpt=False)
            ce = F.cross_entropy(logits.reshape(-1, 256), yt.reshape(-1)) / math.log(2.0)
            loss = ce + 0.04 * bal
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.7)
        opt.step(); sched.step()

    # Stratified 4 KB eval (2.1 MB) + Exact 4 KB 1-slot SRAM Binary AC
    model.eval()
    eval_ids = np.linspace(0, N_blk - 1, eval_blocks, dtype=np.int64)
    b1_sum = b0_sum = tot_cnt_half = 0.0
    ac_ids = np.linspace(0, eval_blocks - 1, ac_blocks, dtype=np.int64)
    ac_bytes_tot = 0
    sram_hits = []

    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for i0 in range(0, eval_blocks, 8):
            i1 = min(eval_blocks, i0 + 8)
            ids = eval_ids[i0:i1]
            yt = blk_gpu[torch.from_numpy(ids).cuda()].to(torch.int64)
            xt = torch.empty_like(yt); xt[:, 0] = 256; xt[:, 1:] = yt[:, :-1]
            logits, _, _, _ = model(xt, tau=0.14, null_thresh=null_final, hard_keys=True, hard_select=True, use_ckpt=False)
            ce_tok = (F.cross_entropy(logits.reshape(-1, 256), yt.reshape(-1), reduction="none").reshape(i1 - i0, 4096).float() / math.log(2.0)).cpu().numpy()
            b1_sum += float(ce_tok[:, 0::2].sum())
            b0_sum += float(ce_tok[:, 1::2].sum())
            tot_cnt_half += (i1 - i0) * 2048

        for idx_pos in ac_ids:
            blk_id = int(eval_ids[int(idx_pos)])
            raw_b = blocks[blk_id]
            x_in = np.empty((1, 4096), dtype=np.int64); x_in[0, 0] = 256; x_in[0, 1:] = raw_b[:-1]
            logits, _, _, lstats = model(torch.from_numpy(x_in).cuda(), exact_sram=True)
            for st in lstats:
                sram_hits.append(st["hit_pct"])
            probs = torch.softmax(logits[0].float(), dim=-1).cpu().numpy()
            ac_b, _ = binary_ac_encode_block(raw_b, byte_probs_to_bit_probs(probs, raw_b))
            ac_bytes_tot += ac_b + 4

    b1_bpb = b1_sum / tot_cnt_half
    b0_bpb = b0_sum / tot_cnt_half
    stream_bpb = 0.5 * (b1_bpb + b0_bpb)
    ovh_bpb = 8.0 * (mod_bytes + map_bytes) / raw_bytes
    total_mdl = stream_bpb + ovh_bpb
    exact_ac_bpb = 8.0 * ac_bytes_tot / (len(ac_ids) * 4096)
    exact_ac_total = exact_ac_bpb + ovh_bpb
    dt = time.perf_counter() - t0
    print(
        f"{name:<38} | 4K_stream={stream_bpb:.4f} (B0={b0_bpb:.4f}, B1={b1_bpb:.4f}) "
        f"| MDL={total_mdl:.4f} ({100*total_mdl/8:.3f}%) | AC4K={exact_ac_total:.4f} (hit={np.mean(sram_hits):.1f}%) | {dt:.1f}s",
        flush=True,
    )
    res = {
        "name": name, "raw_bytes": raw_bytes, "stream_4k_bpb": stream_bpb,
        "b0_bpb": b0_bpb, "b1_bpb": b1_bpb, "model_bytes": mod_bytes,
        "map_bytes": map_bytes, "ovh_bpb": ovh_bpb, "total_mdl_bpb": total_mdl,
        "exact_ac_4k_bpb": exact_ac_bpb, "exact_ac_total_bpb": exact_ac_total,
        "sram_hit_pct": float(np.mean(sram_hits)), "elapsed_s": round(dt, 1),
    }
    del blk_gpu
    if return_model:
        return res, model
    del model
    torch.cuda.empty_cache()
    return res


def run_section_portfolio_on_winner(
    win_name: str,
    blocks: np.ndarray,
    map_bytes: int,
    cfg: dict,
    compiled_1024,
    n_sections: int = 32,
    K: int = 4,
    steps_1024: int = 600,
    steps_4096: int = 100,
):
    """
    Tests whether section-specialized HashFormerV2 models (K=4 specialists across 32 homogeneous
    sections of the winning Big-Endian [B1,B0] layout) beat a single model in exact Total MDL
    AND exact 4 KB 1-slot SRAM Binary Arithmetic Coding!
    """
    print(f"\n{'='*132}", flush=True)
    print(f"PART 2B: SECTION-SPECIALIZED PORTFOLIO (K={K} specialists x {n_sections} sections) ON WINNER: {win_name}", flush=True)
    print(f"{'='*132}", flush=True)
    N_blk = blocks.shape[0]
    raw_bytes = blocks.nbytes
    blk_per_sec = N_blk // n_sections
    sec_blocks = [blocks[s * blk_per_sec : (s + 1) * blk_per_sec] for s in range(n_sections)]

    # Compute per-section empirical 16-bit weight entropy so niches group similar sections!
    sec_ents = []
    for s in range(n_sections):
        u16 = np.ascontiguousarray(sec_blocks[s]).view(np.uint16).ravel()
        c = np.bincount(u16, minlength=65536).astype(np.float64)
        p = c[c > 0] / c.sum()
        sec_ents.append(float(-(p * np.log2(p)).sum()) / 2.0)
    sec_order = np.argsort(sec_ents)
    splits = [list(x) for x in np.array_split(sec_order, K)]
    print(f"Section 16-bit H0 range: min={min(sec_ents):.4f}, med={np.median(sec_ents):.4f}, max={max(sec_ents):.4f} bpb", flush=True)

    specialists = []
    for k in range(K):
        sub_blk = np.concatenate([sec_blocks[s] for s in splits[k]], axis=0)
        rk, mk = train_eval_be_4k(
            f"  Portfolio_spec#{k} ({len(splits[k])} secs, H0={np.mean([sec_ents[s] for s in splits[k]]):.4f})",
            sub_blk, 0, cfg, compiled_1024,
            steps_1024=steps_1024, steps_4096=steps_4096, bs_1024=32, bs_4096=8, eval_blocks=128, ac_blocks=16, return_model=True,
        )
        specialists.append(mk)

    # Score all K specialists across ALL n_sections (16 stratified 4KB blocks/section = 2.1 MB total!)
    null_final = cfg["key_bits"] - 0.4
    bpb_mat = np.zeros((K, n_sections), dtype=np.float64)
    b0_mat = np.zeros((K, n_sections), dtype=np.float64)
    b1_mat = np.zeros((K, n_sections), dtype=np.float64)
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for s in range(n_sections):
            sb = sec_blocks[s]
            ids = np.linspace(0, len(sb) - 1, 16, dtype=np.int64)
            yt = torch.from_numpy(sb[ids].astype(np.int64)).cuda()
            xt = torch.empty_like(yt); xt[:, 0] = 256; xt[:, 1:] = yt[:, :-1]
            for k, mk in enumerate(specialists):
                mk.eval()
                ce_list = []
                for j0 in range(0, 16, 8):
                    logits, _, _, _ = mk(xt[j0 : j0 + 8], tau=0.14, null_thresh=null_final, hard_keys=True, hard_select=True, use_ckpt=False)
                    ce_tok = (F.cross_entropy(logits.reshape(-1, 256), yt[j0 : j0 + 8].reshape(-1), reduction="none").reshape(8, 4096).float() / math.log(2.0)).cpu().numpy()
                    ce_list.append(ce_tok)
                ce_all = np.concatenate(ce_list, axis=0)
                b1_mat[k, s] = float(ce_all[:, 0::2].mean())
                b0_mat[k, s] = float(ce_all[:, 1::2].mean())
                bpb_mat[k, s] = 0.5 * (b1_mat[k, s] + b0_mat[k, s])

    # Exact backward-elimination MDL subset selection!
    mod_b = packed_bytes(specialists[0])
    keep = list(range(K))
    def _eval_subset(sub):
        ow = np.argmin(bpb_mat[sub], axis=0)
        st_bpb = float(bpb_mat[sub][ow, np.arange(n_sections)].mean())
        st_b0 = float(b0_mat[sub][ow, np.arange(n_sections)].mean())
        st_b1 = float(b1_mat[sub][ow, np.arange(n_sections)].mean())
        act = len(set(int(x) for x in ow))
        ovh = 8.0 * (act * mod_b + map_bytes + n_sections) / raw_bytes
        return st_bpb + ovh, st_bpb, st_b0, st_b1, ovh, ow, act

    best_sub = keep
    best_tuple = _eval_subset(keep)
    while len(keep) > 1:
        improved = False
        for pos in range(len(keep)):
            cand = keep[:pos] + keep[pos + 1 :]
            tup = _eval_subset(cand)
            if tup[0] < best_tuple[0]:
                best_tuple = tup
                best_sub = cand
                improved = True
        if not improved:
            break
        keep = best_sub

    mdl_tot, st_bpb, st_b0, st_b1, ovh, owners, act_k = best_tuple

    # Exact 4 KB 1-slot SRAM Binary AC verification (2 blocks per section = 64 blocks = 256 KB stratified!)
    ac_bytes_tot = 0
    sram_hits = []
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for s in range(n_sections):
            mk = specialists[best_sub[int(owners[s])]]
            sb = sec_blocks[s]
            for blk_id in np.linspace(0, len(sb) - 1, 2, dtype=np.int64):
                raw_b = sb[int(blk_id)]
                x_in = np.empty((1, 4096), dtype=np.int64); x_in[0, 0] = 256; x_in[0, 1:] = raw_b[:-1]
                logits, _, _, lstats = mk(torch.from_numpy(x_in).cuda(), exact_sram=True)
                for st in lstats:
                    sram_hits.append(st["hit_pct"])
                probs = torch.softmax(logits[0].float(), dim=-1).cpu().numpy()
                ac_b, _ = binary_ac_encode_block(raw_b, byte_probs_to_bit_probs(probs, raw_b))
                ac_bytes_tot += ac_b + 4
    ac_bpb = 8.0 * ac_bytes_tot / (n_sections * 2 * 4096)
    ac_tot = ac_bpb + ovh
    print(
        f"\n==> PORTFOLIO RESULT (active K={act_k}/{K}): 4K_stream={st_bpb:.4f} (B0={st_b0:.4f}, B1={st_b1:.4f}) "
        f"| TOTAL MDL={mdl_tot:.4f} ({100*mdl_tot/8:.3f}%, ovh={ovh:.4f}) | EXACT 4K AC={ac_tot:.4f} ({100*ac_tot/8:.3f}%, hit={np.mean(sram_hits):.1f}%)",
        flush=True,
    )
    return {
        "winner_layout": win_name, "active_k": act_k, "stream_4k_bpb": st_bpb,
        "b0_bpb": st_b0, "b1_bpb": st_b1, "ovh_bpb": ovh, "total_mdl_bpb": mdl_tot,
        "exact_ac_4k_bpb": ac_bpb, "exact_ac_total_bpb": ac_tot, "sram_hit_pct": float(np.mean(sram_hits)),
    }


def main():
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True

    layouts = build_bigendian_layouts()
    cfg_small = dict(d_model=144, n_layers=2, n_heads=6, d_ff=336, key_bits=9, val_bits=16, act_bits=5)
    fn_small = make_compiled_1024(cfg_small, bs_1024=32)

    print(f"\n{'='*132}", flush=True)
    print("PART 1: EXHAUSTIVE BIG-ENDIAN [B1,B0] 4 KB DIMENSION & CROSS-TENSOR SWEEP (420x1K compiled + 100x4K eager)", flush=True)
    print(f"{'='*132}", flush=True)
    p1_res = []
    for name, blocks, map_b in layouts:
        r = train_eval_be_4k(name, blocks, map_b, cfg_small, fn_small, steps_1024=420, steps_4096=100)
        p1_res.append(r)
        os.makedirs("results", exist_ok=True)
        with open("results/bf16_bigendian_4k_sweep.json", "w") as f:
            json.dump({"part1_sweep": p1_res}, f, indent=2)

    # Pick overall winning single-tensor layout (BE1..BE8)
    up_res = [r for r in p1_res if not r["name"].startswith(("BE9", "BE10"))]
    best_up = min(up_res, key=lambda r: r["total_mdl_bpb"])
    best_entry = [x for x in layouts if x[0] == best_up["name"]][0]

    print(f"\n{'='*132}", flush=True)
    print(f"PART 2A: DEEP TRAINING (1200x1K + 200x4K = 46 MB!) ON WINNING LAYOUT: {best_up['name']} (Part 1 MDL={best_up['total_mdl_bpb']:.4f})", flush=True)
    print(f"{'='*132}", flush=True)
    p2a_small = train_eval_be_4k(
        f"DEEP_small_2L_d144 [{best_up['name']}]", best_entry[1], best_entry[2], cfg_small, fn_small,
        steps_1024=1200, steps_4096=200, eval_blocks=512, ac_blocks=64,
    )
    cfg_med = dict(d_model=192, n_layers=3, n_heads=6, d_ff=448, key_bits=9, val_bits=16, act_bits=5)
    fn_med = make_compiled_1024(cfg_med, bs_1024=32)
    p2a_med = train_eval_be_4k(
        f"DEEP_medium_3L_d192 [{best_up['name']}]", best_entry[1], best_entry[2], cfg_med, fn_med,
        steps_1024=1200, steps_4096=200, eval_blocks=512, ac_blocks=64,
    )

    # Part 2B: Section-Specialized Portfolio (K=4 small specialists) on the winning Big-Endian layout!
    p2b_port = run_section_portfolio_on_winner(
        best_up["name"], best_entry[1], best_entry[2], cfg_small, fn_small,
        n_sections=32, K=4, steps_1024=600, steps_4096=100,
    )

    out = {
        "part1_sweep": p1_res,
        "part2a_deep_small": p2a_small,
        "part2a_deep_medium": p2a_med,
        "part2b_portfolio_k4": p2b_port,
    }
    with open("results/bf16_bigendian_4k_sweep.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\nALL DONE! Saved -> results/bf16_bigendian_4k_sweep.json", flush=True)


if __name__ == "__main__":
    main()
