#!/usr/bin/env python3
"""
Pure-MDL Streaming & Huge-Window Discovery Suite on Qwen3-0.6B-Base BF16 MLP Supertensors.
NO shorter-window warmup anywhere — 100% direct huge-window & stateful streaming TBPTT from step 1!
NO manual per-field bit manipulation — purely raw uint8 byte layouts/permutations.

Part 1: Context Window & Streaming TBPTT Scaling on BE1_(L, D_out, D_in, [B1, B0])
        (W=4K reset vs W=16K+Stream64K vs W=32K+Stream128K vs Sliding-KV C=8K+M=8K Stream64K)
Part 2: Exhaustive Big-Endian [B1, B0] Dimension-Ordering & Cross-Tensor Sweep (BE1..BE11)
        trained directly at L=16,384 Stateful Streaming TBPTT (64 KB trajectories) from step 1!
Part 3: 5-Tier Capacity Scaling (tiny 83KB, small 208KB, medium 443KB, large 1.15MB, xl 2.84MB)
        + Full 6.29 MB Single-Layer Zero-Reset Continuous Streaming Binary AC on the winning layout!
"""

from __future__ import annotations

import ctypes
import glob
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

from streaming_mdl_model import StreamingFlashMinGRU, TIERS, eval_streaming_chunks

RESULTS_PATH = Path("/home/matt/compression/results/bf16_streaming_sweep.json")
CKPT_DIR = Path("/home/matt/compression/results/streaming_ckpts")
CKPT_DIR.mkdir(parents=True, exist_ok=True)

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


def build_layouts():
    t0 = time.perf_counter()
    path = sorted(
        glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B-Base/snapshots/*/*.safetensors"))
    )[0]
    with safe_open(path, framework="pt") as f:
        up_keys = sorted([k for k in f.keys() if k.endswith("mlp.up_proj.weight")], key=lambda s: int(s.split(".")[2]))
        gate_keys = sorted([k for k in f.keys() if k.endswith("mlp.gate_proj.weight")], key=lambda s: int(s.split(".")[2]))
        down_keys = sorted([k for k in f.keys() if k.endswith("mlp.down_proj.weight")], key=lambda s: int(s.split(".")[2]))
        up_bf16 = torch.stack([f.get_tensor(k) for k in up_keys], dim=0)        # (28, 3072, 1024)
        gate_bf16 = torch.stack([f.get_tensor(k) for k in gate_keys], dim=0)    # (28, 3072, 1024)
        down_t_bf16 = torch.stack([f.get_tensor(k).T.contiguous() for k in down_keys], dim=0)  # (28, 3072, 1024)

    L, D_out, D_in = up_bf16.shape

    def to_be(t_bf16):
        return np.ascontiguousarray(t_bf16.contiguous().view(torch.uint8).numpy().reshape(L, D_out, D_in, 2)[..., ::-1])

    up_be = to_be(up_bf16)
    gate_be = to_be(gate_bf16)
    down_be = to_be(down_t_bf16)

    # SA ordering along D_in (residual stream)
    u_din_b1 = np.ascontiguousarray(up_be[:, :, :, 0].transpose(2, 0, 1).reshape(D_in, -1))
    u_din_b0 = np.ascontiguousarray(up_be[:, :, :, 1].transpose(2, 0, 1).reshape(D_in, -1))
    e1, hp1 = gpu_hellinger_pca(u_din_b1, k_pca=12)
    e0, hp0 = gpu_hellinger_pca(u_din_b0, k_pca=12)
    perm_in = c_sa(np.concatenate([hp1, hp0], axis=1), np.argsort(e1 + e0), steps=600_000, seed=42)

    # Per-layer correlated-neuron SA ordering along D_out (places similar neurons side-by-side!)
    up_be_pl = np.empty_like(up_be)
    for l in range(L):
        wl = up_bf16[l].cuda().float()
        wl = wl / (wl.norm(dim=1, keepdim=True) + 1e-6)
        U, S, _ = torch.svd_lowrank(wl, q=24, niter=4)
        feat = (U * S).cpu().numpy().astype(np.float32)
        p_l = c_sa(feat, np.argsort(feat[:, 0]), steps=350_000, seed=100 + l)
        up_be_pl[l] = up_be[l, p_l]

    def flat_u8(arr):
        return np.ascontiguousarray(arr).ravel()

    up_be_sain = np.ascontiguousarray(up_be[:, :, perm_in, :])

    # Cross-tensor paired layouts aligned on the EXACT same hidden neuron i & residual channel j!
    # BE9: (L, D_out, D_in, M=2 [gate, up], [B1, B0]) -> paired weights 2 bytes apart!
    be9_gu_elem = flat_u8(np.stack([gate_be, up_be], axis=3))
    # BE10: (L, D_out, M=2 [gate, up], D_in, [B1, B0]) -> paired 2048B neuron rows adjacent!
    be10_gu_rows = flat_u8(np.stack([gate_be, up_be], axis=2))
    # BE11: (L, D_out, D_in, M=3 [gate, up, down.T], [B1, B0]) -> all 3 SwiGLU weights paired!
    be11_gud_elem = flat_u8(np.stack([gate_be, up_be, down_be], axis=3))

    layouts = {
        "BE1_(L,D_out,D_in,[B1,B0])":          (flat_u8(up_be),                                     0),
        "BE2_(L,D_in,D_out,[B1,B0])":          (flat_u8(up_be.transpose(0, 2, 1, 3)),               0),
        "BE3_(D_in,L,D_out,[B1,B0])":          (flat_u8(up_be.transpose(2, 0, 1, 3)),               0),
        "BE4_(SA-D_in,L,D_out,[B1,B0])":       (flat_u8(up_be_sain.transpose(2, 0, 1, 3)),          2 * D_in),
        "BE5_(D_out,L,D_in,[B1,B0])":          (flat_u8(up_be.transpose(1, 0, 2, 3)),               0),
        "BE6_(D_in,D_out,L,[B1,B0])":          (flat_u8(up_be.transpose(2, 1, 0, 3)),               0),
        "BE7_(D_out,D_in,L,[B1,B0])":          (flat_u8(up_be.transpose(1, 2, 0, 3)),               0),
        "BE8_(L,SA-pl-D_out,SA-D_in,[B1,B0])": (flat_u8(up_be_pl[:, :, perm_in, :]),                2 * D_in + 2 * L * D_out),
        "BE9_gate+up_elem_(L,Dout,Din,M2,BE)": (be9_gu_elem,                                        0),
        "BE10_gate+up_rows_(L,Dout,M2,Din,BE)":(be10_gu_rows,                                       0),
        "BE11_gate+up+downT_elem_(M3,BE)":     (be11_gud_elem,                                      0),
    }
    print(f"Built all {len(layouts)} Big-Endian [B1,B0] layouts in {time.perf_counter()-t0:.1f}s", flush=True)
    return layouts


def train_and_eval_streaming(
    tag: str,
    raw_u8: np.ndarray,
    map_bytes: int,
    tier: str = "small",
    chunk_len: int = 16384,
    n_tbptt_chunks: int = 4,     # contiguous trajectory = chunk_len * n_tbptt_chunks (e.g. 64 KB!)
    kv_mem_train: int = 0,       # >0 enables sliding KV cache across TBPTT chunks during training!
    bs: int = 8,                 # total diverse trajectories per optimizer step (always >= 8!)
    micro_bs: int = 8,           # micro-batch size per forward/backward pass (grad_accum = bs // micro_bs)
    steps: int = 400,            # total optimizer steps (each step processes bs * chunk_len bytes)
    lr: float = 2.5e-3,
    eval_stream_len: int = 65536,
    eval_n_streams: int = 32,    # 32 x 64 KB = 2.1 MB stratified eval
    eval_kv_mem: int = 8192,
    ac_streams: int = 4,         # 4 x 64 KB = 256 KB exact lossless streaming Binary AC!
    save_ckpt: bool = False,
    full_layer_eval: bool = False,
) -> tuple[dict, StreamingFlashMinGRU]:
    """Train StreamingFlashMinGRU DIRECTLY at full huge window / stateful TBPTT from step 1!
    Uses exact micro-batched stateful TBPTT (`grad_accum = bs // micro_bs`) so every optimizer
    step averages across `bs >= 8` diverse layers/locations even at L = 16K / 32K!
    """
    t0 = time.perf_counter()
    assert bs % micro_bs == 0, f"bs={bs} must be divisible by micro_bs={micro_bs}"
    grad_accum = bs // micro_bs
    raw_bytes = len(raw_u8)
    traj_len = chunk_len * n_tbptt_chunks

    torch.manual_seed(42)
    model = StreamingFlashMinGRU(**TIERS[tier]).cuda()
    mod_bytes = model.packed_bytes()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01, fused=True)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.06)

    # Keep entire tensor on GPU for zero-copy streaming chunk slicing! (176-528 MB fits easily in 128 GB!)
    raw_gpu = torch.from_numpy(raw_u8).cuda()
    max_start = (raw_bytes - traj_len) // 2  # even-aligned starts so even=B1, odd=B0 ALWAYS!
    arange_c = torch.arange(chunk_len, dtype=torch.int64, device="cuda")
    gen = torch.Generator(device="cuda").manual_seed(2026)

    model.train()
    step = 0
    ema_loss = None
    use_ckpt = (tier in ("large", "xl")) and (kv_mem_train == 0)

    while step < steps:
        # Sample `bs` fresh diverse contiguous trajectories of length `traj_len` (even-aligned)
        all_starts = torch.randint(0, max_start, (bs,), generator=gen, device="cuda") * 2
        mb_starts = [all_starts[g * micro_bs : (g + 1) * micro_bs] for g in range(grad_accum)]
        mb_states = [None for _ in range(grad_accum)]
        mb_prev = [torch.full((micro_bs,), 256, dtype=torch.int64, device="cuda") for _ in range(grad_accum)]

        for ci in range(n_tbptt_chunks):
            if step >= steps:
                break
            opt.zero_grad(set_to_none=True)
            step_ce = 0.0
            for ga in range(grad_accum):
                c_starts = mb_starts[ga] + ci * chunk_len
                idx = c_starts[:, None] + arange_c[None, :]
                yt = raw_gpu[idx].to(torch.int64)
                xt = torch.empty_like(yt)
                xt[:, 0] = mb_prev[ga]
                xt[:, 1:] = yt[:, :-1]
                mb_prev[ga] = yt[:, -1]

                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits, nst = model(
                        xt,
                        states=mb_states[ga] if n_tbptt_chunks > 1 else None,
                        pos_offset=ci * chunk_len if n_tbptt_chunks > 1 else 0,
                        kv_mem_len=kv_mem_train if n_tbptt_chunks > 1 else 0,
                        scan_chunk=1024,
                        use_ckpt=use_ckpt,
                    )
                    ce_bpb = F.cross_entropy(logits.reshape(-1, 256), yt.reshape(-1)) / math.log(2.0)
                    loss = ce_bpb / grad_accum
                loss.backward()
                mb_states[ga] = nst
                step_ce += float(ce_bpb.item()) / grad_accum

            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.7)
            opt.step()
            sched.step()
            step += 1
            ema_loss = step_ce if ema_loss is None else 0.95 * ema_loss + 0.05 * step_ce

    train_s = time.perf_counter() - t0
    sps = steps / max(1e-3, train_s)

    # Stratified streaming evaluation across the ENTIRE tensor (even-aligned starts!)
    eval_starts = (np.linspace(0, (raw_bytes - eval_stream_len) // 2, eval_n_streams, dtype=np.int64)) * 2
    ev_chunk = min(chunk_len, 16384)
    # 1. Pure continuous streaming (conv + mingru carried, kv_mem=eval_kv_mem)
    ev_stream = eval_streaming_chunks(
        model,
        raw_u8,
        eval_starts,
        stream_len=eval_stream_len,
        chunk_len=ev_chunk,
        kv_mem_len=eval_kv_mem,
        batch_streams=2 if tier in ("large", "xl") else 4,
        ac_streams=ac_streams,
    )
    # 2. Also measure pure non-overlapping chunk-reset eval if eval_kv_mem > 0 (fast, no AC) to quantify streaming gain!
    ev_nokv = eval_streaming_chunks(
        model,
        raw_u8,
        eval_starts,
        stream_len=eval_stream_len,
        chunk_len=ev_chunk,
        kv_mem_len=0,
        batch_streams=4,
        ac_streams=0,
    )

    ovh_bpb = 8.0 * (mod_bytes + map_bytes) / raw_bytes
    stream_bpb = ev_stream["stream_bpb"]
    total_mdl = stream_bpb + ovh_bpb
    ac_total = (ev_stream["exact_ac_bpb"] + ovh_bpb) if ev_stream["exact_ac_bpb"] is not None else None

    full_layer_res = None
    if full_layer_eval:
        # Stream an ENTIRE 6.29 MB layer (layer 14, middle of network) continuously with ZERO resets!
        layer_bytes = 3072 * 1024 * 2  # 6,291,456 bytes (exact 384 x 16KB chunks!)
        layer_start = 14 * layer_bytes
        if layer_start + layer_bytes <= raw_bytes:
            t_fl = time.perf_counter()
            fl_ev = eval_streaming_chunks(
                model,
                raw_u8,
                np.array([layer_start], dtype=np.int64),
                stream_len=layer_bytes,
                chunk_len=16384,
                kv_mem_len=eval_kv_mem,
                batch_streams=1,
                ac_streams=1,
            )
            full_layer_res = {
                "layer_idx": 14,
                "layer_bytes": layer_bytes,
                "stream_bpb": fl_ev["stream_bpb"],
                "b0_bpb": fl_ev["b0_bpb"],
                "b1_bpb": fl_ev["b1_bpb"],
                "exact_ac_bpb": fl_ev["exact_ac_bpb"],
                "exact_ac_total_bpb": fl_ev["exact_ac_bpb"] + ovh_bpb,
                "first_4_chunks": fl_ev["per_chunk_bpb"][:4],
                "mid_4_chunks": fl_ev["per_chunk_bpb"][190:194],
                "last_4_chunks": fl_ev["per_chunk_bpb"][-4:],
                "eval_s": round(time.perf_counter() - t_fl, 1),
            }

    dt = time.perf_counter() - t0
    print(
        f"{tag:<42} | {tier:<6} C={chunk_len:5d}x{n_tbptt_chunks} bs={bs:2d} kv={kv_mem_train:4d} "
        f"| str={stream_bpb:.4f} (B0={ev_stream['b0_bpb']:.4f}, B1={ev_stream['b1_bpb']:.4f}) "
        f"| noKV={ev_nokv['stream_bpb']:.4f} | MDL={total_mdl:.4f} ({100*total_mdl/8:.3f}%) "
        f"| AC64K={ac_total:.4f} | {sps:.2f}st/s {dt:.0f}s",
        flush=True,
    )
    if full_layer_res is not None:
        print(
            f"   >>> FULL 6.29 MB LAYER-14 ZERO-RESET STREAM: str={full_layer_res['stream_bpb']:.4f} "
            f"(B0={full_layer_res['b0_bpb']:.4f}, B1={full_layer_res['b1_bpb']:.4f}) "
            f"| ExactAC_Total={full_layer_res['exact_ac_total_bpb']:.4f} ({100*full_layer_res['exact_ac_total_bpb']/8:.3f}%) "
            f"| chunks[0..3]={full_layer_res['first_4_chunks']} -> [-4:]={full_layer_res['last_4_chunks']} ({full_layer_res['eval_s']}s)",
            flush=True,
        )

    res = {
        "tag": tag,
        "tier": tier,
        "raw_bytes": raw_bytes,
        "chunk_len": chunk_len,
        "n_tbptt_chunks": n_tbptt_chunks,
        "bs": bs,
        "micro_bs": micro_bs,
        "kv_mem_train": kv_mem_train,
        "eval_kv_mem": eval_kv_mem,
        "steps": steps,
        "stream_bpb": stream_bpb,
        "nokv_stream_bpb": ev_nokv["stream_bpb"],
        "b0_bpb": ev_stream["b0_bpb"],
        "b1_bpb": ev_stream["b1_bpb"],
        "per_chunk_bpb": ev_stream["per_chunk_bpb"],
        "model_bytes": mod_bytes,
        "map_bytes": map_bytes,
        "ovh_bpb": ovh_bpb,
        "total_mdl_bpb": total_mdl,
        "exact_ac_bpb": ev_stream["exact_ac_bpb"],
        "exact_ac_total_bpb": ac_total,
        "steps_per_sec": round(sps, 2),
        "elapsed_s": round(dt, 1),
        "full_layer_eval": full_layer_res,
    }
    if save_ckpt:
        safe = tag.replace("/", "_").replace(" ", "_").replace("(", "").replace(")", "").replace(",", "_")
        torch.save({"tier": tier, "cfg": TIERS[tier], "state_dict": model.state_dict(), "res": res}, CKPT_DIR / f"{safe}.pt")
    del raw_gpu
    torch.cuda.empty_cache()
    return res, model


def save_results(out: dict):
    RESULTS_PATH.write_text(json.dumps(out, indent=2))


def main():
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True

    layouts = build_layouts()
    out = {"part1_context_streaming": [], "part2_layout_sweep": [], "part3_capacity_scaling": []}

    # ==============================================================================================
    # PART 1: CONTEXT WINDOW & STREAMING TBPTT SCALING ON BE1 (Matched bs >= 8, ZERO short warmup!)
    # ==============================================================================================
    print("\n" + "=" * 144)
    print("PART 1: HUGE-WINDOW & STREAMING TBPTT SCALING ON BE1_(L, D_out, D_in, [B1, B0]) (Matched bs >= 8, 100% direct huge context from step 1!)")
    print("=" * 144, flush=True)
    be1_u8, be1_map = layouts["BE1_(L,D_out,D_in,[B1,B0])"]

    part1_cfgs = [
        # (tag, chunk_len, n_tbptt, kv_mem_train, bs, micro_bs, steps, eval_stream_len, eval_kv_mem)
        ("P1_W4K_reset_bs32",       4096,  1,    0, 32, 16, 400,  65536, 4096),
        ("P1_W16K_stream64K_bs8",  16384,  4,    0,  8,  8, 400,  65536, 8192),
        ("P1_W32K_stream128K_bs8", 32768,  4,    0,  8,  4, 400, 131072, 8192),
        ("P1_KVStream_C8K_M8K_bs8", 8192,  8, 8192,  8,  4, 400,  65536, 8192),
    ]
    for tag, clen, ntb, kvm, bs, mbs, st, esl, ekv in part1_cfgs:
        r, m = train_and_eval_streaming(
            tag, be1_u8, be1_map, tier="small",
            chunk_len=clen, n_tbptt_chunks=ntb, kv_mem_train=kvm, bs=bs, micro_bs=mbs, steps=st,
            eval_stream_len=esl, eval_n_streams=32 if esl == 65536 else 16,
            eval_kv_mem=ekv, ac_streams=4 if esl == 65536 else 2,
            save_ckpt=(tag in ("P1_W16K_stream64K_bs8", "P1_W32K_stream128K_bs8")),
        )
        out["part1_context_streaming"].append(r)
        save_results(out)
        del m
        torch.cuda.empty_cache()

    best_p1 = min(out["part1_context_streaming"], key=lambda x: x["total_mdl_bpb"])
    print(f"\n>>> PART 1 WINNER: {best_p1['tag']} | MDL={best_p1['total_mdl_bpb']:.4f} | AC={best_p1['exact_ac_total_bpb']:.4f}", flush=True)

    # Pick the best huge-window streaming config for Part 2 (default W16K_stream64K_bs8; switch to W32K if it beats W16K by >=0.002!)
    r_w16 = out["part1_context_streaming"][1]
    r_w32 = out["part1_context_streaming"][2]
    if r_w32["total_mdl_bpb"] <= r_w16["total_mdl_bpb"] - 0.002:
        p2_chunk, p2_ntb, p2_kvm, p2_bs, p2_mbs, p2_reuse_idx = 32768, 4, 0, 8, 4, 2
    else:
        p2_chunk, p2_ntb, p2_kvm, p2_bs, p2_mbs, p2_reuse_idx = 16384, 4, 0, 8, 8, 1

    # ==============================================================================================
    # PART 2: EXHAUSTIVE BIG-ENDIAN [B1,B0] DIMENSION & CROSS-TENSOR SWEEP AT HUGE CONTEXT (bs=8!)
    # ==============================================================================================
    print("\n" + "=" * 144)
    print(f"PART 2: FULL BIG-ENDIAN [B1,B0] DIMENSION & CROSS-TENSOR SWEEP (C={p2_chunk}x{p2_ntb}, bs={p2_bs}, kv_train={p2_kvm}, ZERO short warmup!)")
    print("=" * 144, flush=True)

    for name, (arr_u8, map_b) in layouts.items():
        if name == "BE1_(L,D_out,D_in,[B1,B0])":
            r_be1 = dict(out["part1_context_streaming"][p2_reuse_idx])
            r_be1["tag"] = name
            out["part2_layout_sweep"].append(r_be1)
            print(f"{name:<42} | (reused Part 1: MDL={r_be1['total_mdl_bpb']:.4f}, AC64K={r_be1['exact_ac_total_bpb']:.4f})", flush=True)
            save_results(out)
            continue
        r, m = train_and_eval_streaming(
            name, arr_u8, map_b, tier="small",
            chunk_len=p2_chunk, n_tbptt_chunks=p2_ntb, kv_mem_train=p2_kvm, bs=p2_bs, micro_bs=p2_mbs, steps=400,
            eval_stream_len=65536, eval_n_streams=32, eval_kv_mem=8192, ac_streams=4,
        )
        out["part2_layout_sweep"].append(r)
        save_results(out)
        del m
        torch.cuda.empty_cache()

    single_res = [r for r in out["part2_layout_sweep"] if not r["tag"].startswith(("BE9_", "BE10_", "BE11_"))]
    best_single = min(single_res, key=lambda x: x["total_mdl_bpb"])
    best_overall = min(out["part2_layout_sweep"], key=lambda x: x["total_mdl_bpb"])
    print(f"\n>>> PART 2 BEST SINGLE-TENSOR: {best_single['tag']} | MDL={best_single['total_mdl_bpb']:.4f} | AC64K={best_single['exact_ac_total_bpb']:.4f}", flush=True)
    print(f">>> PART 2 BEST OVERALL:       {best_overall['tag']} | MDL={best_overall['total_mdl_bpb']:.4f} | AC64K={best_overall['exact_ac_total_bpb']:.4f}", flush=True)

    # ==============================================================================================
    # PART 3: 5-TIER CAPACITY SCALING (tiny -> xl, bs=8!) + FULL 6.29 MB SINGLE-LAYER STREAMING AC
    # ==============================================================================================
    win_name = best_overall["tag"]
    win_u8, win_map = layouts[win_name]
    print("\n" + "=" * 144)
    print(f"PART 3: 5-TIER CAPACITY SCALING ON [{win_name}] (800 steps @ C={p2_chunk}x{p2_ntb}, bs=8) + FULL 6.29 MB LAYER STREAMING!")
    print("=" * 144, flush=True)

    tier_runs = [
        # (tier, steps, lr, micro_bs)
        ("tiny",   800, 3.0e-3, min(8, p2_mbs)),
        ("small",  800, 2.5e-3, min(8, p2_mbs)),
        ("medium", 800, 2.0e-3, min(4, p2_mbs)),
        ("large",  800, 1.5e-3, min(4, p2_mbs)),
        ("xl",     640, 1.2e-3, min(2, p2_mbs)),
    ]
    for tname, st, lr, mbs in tier_runs:
        r, m = train_and_eval_streaming(
            f"P3_{tname}_{win_name}", win_u8, win_map, tier=tname,
            chunk_len=p2_chunk, n_tbptt_chunks=p2_ntb, kv_mem_train=p2_kvm, bs=p2_bs, micro_bs=mbs, steps=st, lr=lr,
            eval_stream_len=65536, eval_n_streams=32, eval_kv_mem=8192, ac_streams=4,
            save_ckpt=True, full_layer_eval=(tname in ("small", "medium", "large")),
        )
        out["part3_capacity_scaling"].append(r)
        save_results(out)
        del m
        torch.cuda.empty_cache()

    print("\nALL 3 PARTS COMPLETE! Saved to", RESULTS_PATH, flush=True)


if __name__ == "__main__":
    main()
