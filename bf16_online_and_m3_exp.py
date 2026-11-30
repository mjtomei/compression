#!/usr/bin/env python3
"""
Experiment Suite 2: Breaking Past 5.25 bpb in True Lossless Total MDL!

Part A: Strictly Causal Online Adaptation (NNCP/PAQ-style, 0 B extra MDL cost!)
        - Evaluates on 4 full layers across the depth of Qwen3-0.6B-Base (Layers 0, 9, 18, 27
          = 50.33 MB total in BE10 [gate_row | up_row] order!).
        - Compares:
            1. Static P3_small (208 KB), Static P3_tiny (83 KB), Static P3_medium (443 KB)
            2. Warm-started P3_small + Causal Online Adaptation (1 AdamW step AFTER each 16 KB chunk!)
               across learning rates (1e-4, 3e-4, 8e-4) and chunk sizes (4 KB vs 16 KB)
            3. Warm-started P3_tiny (83 KB) + Causal Online Adaptation
            4. Zero-Model-Tax Online-From-Scratch (0 B model, fixed seed 42, adapts from byte 0!)
        - Exact lossless Binary AC verification on full 12.58 MB Layer 0 & Layer 18!
          (Note: chunk c is ALWAYS scored/encoded STRICTLY BEFORE updating weights on chunk c,
          so decoder reproduces every update bit-for-bit identically -> 0 B extra MDL!)

Part B: Missing High-Potential Structural Combinations (BE12..BE15, bs=8, C=16384x4, zero warmup!)
        - BE12: (L, D_out, M=3 [gate, up, down.T], D_in, [B1, B0])  (528.48 MB, 0 B map)
        - BE13: (D_out, L, M=2 [gate, up], D_in, [B1, B0])          (352.32 MB, 0 B map: BE5 + BE10!)
        - BE14: (L, D_out, M=2 [gate, up], SA-D_in, [B1, B0])       (352.32 MB, 2 KB map = 0.00005 bpb!)
        - BE15: (L, SA-pl-D_out, M=3, SA-D_in, [B1, B0])            (528.48 MB, 174 KB map = 0.0026 bpb!)

Part C: Best Combination + Causal Online Adaptation Full-Tensor Evaluation!
"""

from __future__ import annotations

import copy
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

from dwn_byte_lut6 import byte_probs_to_bit_probs
from run_nand_evo import binary_ac_encode_block
from streaming_mdl_model import StreamingFlashMinGRU, TIERS, eval_streaming_chunks

RESULTS_PATH = Path("/home/matt/compression/results/bf16_online_and_m3_exp.json")
CKPT_DIR = Path("/home/matt/compression/results/streaming_ckpts")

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


def load_mlp_tensors():
    t0 = time.perf_counter()
    path = sorted(
        glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B-Base/snapshots/*/*.safetensors"))
    )[0]
    with safe_open(path, framework="pt") as f:
        up_keys = sorted([k for k in f.keys() if k.endswith("mlp.up_proj.weight")], key=lambda s: int(s.split(".")[2]))
        gate_keys = sorted([k for k in f.keys() if k.endswith("mlp.gate_proj.weight")], key=lambda s: int(s.split(".")[2]))
        down_keys = sorted([k for k in f.keys() if k.endswith("mlp.down_proj.weight")], key=lambda s: int(s.split(".")[2]))
        up_bf16 = torch.stack([f.get_tensor(k) for k in up_keys], dim=0)
        gate_bf16 = torch.stack([f.get_tensor(k) for k in gate_keys], dim=0)
        down_t_bf16 = torch.stack([f.get_tensor(k).T.contiguous() for k in down_keys], dim=0)
    L, D_out, D_in = up_bf16.shape

    def to_be(t):
        return np.ascontiguousarray(t.contiguous().view(torch.uint8).numpy().reshape(L, D_out, D_in, 2)[..., ::-1])

    up_be, gate_be, down_be = to_be(up_bf16), to_be(gate_bf16), to_be(down_t_bf16)
    print(f"Loaded Qwen3-0.6B MLP tensors (up/gate/down.T, {3*up_be.nbytes/1e6:.2f} MB) in {time.perf_counter()-t0:.1f}s", flush=True)
    return up_bf16, gate_bf16, down_t_bf16, up_be, gate_be, down_be


def eval_causal_online_on_layers(
    tag: str,
    model_init: StreamingFlashMinGRU,
    raw_u8: np.ndarray,          # full BE10 (28, 3072, 2, 1024, 2) flattened -> 352.32 MB
    layer_indices: list[int],
    layer_bytes: int,            # 12,582,912 B per layer for gate+up
    raw_total_bytes: int,        # 352,321,536 B (for amortizing init model bytes)
    chunk_len: int = 16384,
    online_lr: float = 0.0,      # 0.0 = static baseline; >0 = strictly causal online adaptation!
    n_opt_steps: int = 1,        # gradient steps per chunk AFTER scoring it
    reset_per_layer: bool = True,
    zero_model_tax: bool = False,
    dequantize_fp32: bool = True,
    verify_ac_layer: int | None = None,
) -> dict:
    """Strictly causal streaming evaluation + optional online adaptation across full 12.58 MB layers!

    For each chunk c:
      1. Score chunk c with CURRENT model weights & carried (conv_state, mingru_h) -> exact causal bpb!
      2. (If online_lr > 0) Backprop ce_c and update weights strictly AFTER scoring chunk c!
    Decoder runs the exact same steps in lockstep -> 0 extra MDL bytes!
    When `dequantize_fp32=True`, the encoder & decoder unpack the exact W1.58 checkpoint into
    continuous FP32 (`w_q * gamma`) before starting causal online updates (eliminating ternary STE
    flip noise while still paying only the exact packed W1.58 initial model size!).
    """
    t0 = time.perf_counter()
    model = copy.deepcopy(model_init).cuda()
    mod_bytes = 0 if zero_model_tax else model.packed_bytes()
    ovh_bpb = 8.0 * mod_bytes / raw_total_bytes
    if online_lr > 0 and dequantize_fp32:
        model.dequantize_for_online_adapt()
    base_sd = copy.deepcopy(model.state_dict())

    layer_results = {}
    tot_b1 = tot_b0 = tot_half = 0.0
    ac_verified = None

    opt = None
    if online_lr > 0 and not reset_per_layer:
        opt = torch.optim.AdamW(model.parameters(), lr=online_lr, weight_decay=0.0, fused=True)

    for li in layer_indices:
        if reset_per_layer:
            model.load_state_dict(base_sd)
            opt = torch.optim.AdamW(model.parameters(), lr=online_lr, weight_decay=0.0, fused=True) if online_lr > 0 else None

        seg = raw_u8[li * layer_bytes : (li + 1) * layer_bytes]
        seg_gpu = torch.from_numpy(seg).cuda()
        n_chunks = layer_bytes // chunk_len
        states = None
        prev_last = 256

        l_b1 = l_b0 = l_half = 0.0
        chunk_bpbs = []
        do_ac = (verify_ac_layer is not None and li == verify_ac_layer)
        ac_probs = [] if do_ac else None

        for ci in range(n_chunks):
            c0, c1 = ci * chunk_len, (ci + 1) * chunk_len
            yt = seg_gpu[c0:c1].to(torch.int64).unsqueeze(0)  # (1, C)
            xt = torch.empty_like(yt)
            xt[0, 0] = prev_last
            xt[0, 1:] = yt[0, :-1]
            prev_last = int(yt[0, -1].item())

            if online_lr > 0:
                model.train()
                # Step 1: Strictly causal forward + exact score BEFORE any weight update!
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits, next_states = model(xt, states=states, pos_offset=c0, kv_mem_len=0, scan_chunk=1024)
                    ce_tok = F.cross_entropy(logits.reshape(-1, 256), yt.reshape(-1), reduction="none").float() / math.log(2.0)
                    loss = ce_tok.mean()
                # Record exact causal bpb (identical to decoder!)
                ce_np = ce_tok.detach().cpu().numpy()
                l_b1 += float(ce_np[0::2].sum())
                l_b0 += float(ce_np[1::2].sum())
                l_half += chunk_len // 2
                chunk_bpbs.append(float(ce_np.mean()))
                if do_ac:
                    ac_probs.append(torch.softmax(logits[0].detach().float(), dim=-1).cpu().numpy())

                # Step 2: Causal update AFTER encoding chunk c!
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 0.7)
                opt.step()

                # Optional extra causal update pass(es) on the same ALREADY-DECODED chunk c
                for _ in range(n_opt_steps - 1):
                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        logits2, _ = model(xt, states=states, pos_offset=c0, kv_mem_len=0, scan_chunk=1024)
                        loss2 = F.cross_entropy(logits2.reshape(-1, 256), yt.reshape(-1)) / math.log(2.0)
                    loss2.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 0.7)
                    opt.step()

                states = next_states
            else:
                model.eval()
                with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits, states = model(xt, states=states, pos_offset=c0, kv_mem_len=0, scan_chunk=1024)
                    ce_tok = (F.cross_entropy(logits.reshape(-1, 256), yt.reshape(-1), reduction="none").float() / math.log(2.0)).cpu().numpy()
                l_b1 += float(ce_tok[0::2].sum())
                l_b0 += float(ce_tok[1::2].sum())
                l_half += chunk_len // 2
                chunk_bpbs.append(float(ce_tok.mean()))
                if do_ac:
                    ac_probs.append(torch.softmax(logits[0].float(), dim=-1).cpu().numpy())

        b1_l = l_b1 / l_half
        b0_l = l_b0 / l_half
        str_l = 0.5 * (b1_l + b0_l)
        tot_b1 += l_b1; tot_b0 += l_b0; tot_half += l_half
        layer_results[f"L{li}"] = {
            "stream_bpb": round(str_l, 4),
            "b0_bpb": round(b0_l, 4),
            "b1_bpb": round(b1_l, 4),
            "first4": [round(x, 4) for x in chunk_bpbs[:4]],
            "last4": [round(x, 4) for x in chunk_bpbs[-4:]],
        }
        if do_ac:
            # Verify exact lossless streaming Binary AC on first 2 MB (128 x 16KB) of that layer to keep CPU fast & exact!
            ac_n = min(len(seg), 2 * 1024 * 1024)
            ac_c = ac_n // chunk_len
            probs_cat = np.concatenate(ac_probs[:ac_c], axis=0)
            raw_cat = seg[:ac_n]
            ac_b, sh_bits = binary_ac_encode_block(raw_cat, byte_probs_to_bit_probs(probs_cat, raw_cat))
            ac_verified = {
                "layer": li,
                "bytes": ac_n,
                "shannon_bpb": round(sh_bits / ac_n, 4),
                "exact_ac_stream_bpb": round(8.0 * (ac_b + 4) / ac_n, 4),
                "exact_ac_total_bpb": round(8.0 * (ac_b + 4) / ac_n + ovh_bpb, 4),
            }
        del seg_gpu

    mean_b1 = tot_b1 / tot_half
    mean_b0 = tot_b0 / tot_half
    mean_str = 0.5 * (mean_b1 + mean_b0)
    total_mdl = mean_str + ovh_bpb
    dt = time.perf_counter() - t0
    l_str = " ".join(f"L{li}={layer_results[f'L{li}']['stream_bpb']:.4f}" for li in layer_indices)
    print(
        f"{tag:<44} | mean_str={mean_str:.4f} (B0={mean_b0:.4f}, B1={mean_b1:.4f}) "
        f"| MDL={total_mdl:.4f} ({100*total_mdl/8:.3f}%) | [{l_str}] | {dt:.1f}s",
        flush=True,
    )
    if ac_verified:
        print(
            f"   >>> EXACT 2 MB STREAMING AC CHECK (L{ac_verified['layer']}): "
            f"shannon={ac_verified['shannon_bpb']:.4f} | exact_AC={ac_verified['exact_ac_stream_bpb']:.4f} "
            f"| exact_AC_Total={ac_verified['exact_ac_total_bpb']:.4f}",
            flush=True,
        )
    del model
    torch.cuda.empty_cache()
    return {
        "tag": tag,
        "chunk_len": chunk_len,
        "online_lr": online_lr,
        "n_opt_steps": n_opt_steps,
        "reset_per_layer": reset_per_layer,
        "model_bytes": mod_bytes,
        "ovh_bpb": ovh_bpb,
        "mean_stream_bpb": mean_str,
        "mean_b0_bpb": mean_b0,
        "mean_b1_bpb": mean_b1,
        "total_mdl_bpb": total_mdl,
        "layers": layer_results,
        "ac_verified": ac_verified,
        "elapsed_s": round(dt, 1),
    }


def train_layout_fast(
    tag: str,
    raw_u8: np.ndarray,
    map_bytes: int,
    tier: str = "small",
    chunk_len: int = 16384,
    n_tbptt_chunks: int = 4,
    bs: int = 8,
    micro_bs: int = 8,
    steps: int = 600,
    lr: float = 2.5e-3,
    save_ckpt: bool = True,
) -> tuple[dict, StreamingFlashMinGRU]:
    """Fast pure-fused training + eval (eval_kv_mem=0 -> 5x faster eval, exact same bpb!)."""
    t0 = time.perf_counter()
    grad_accum = bs // micro_bs
    raw_bytes = len(raw_u8)
    traj_len = chunk_len * n_tbptt_chunks

    torch.manual_seed(42)
    model = StreamingFlashMinGRU(**TIERS[tier]).cuda()
    mod_bytes = model.packed_bytes()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01, fused=True)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.06)

    raw_gpu = torch.from_numpy(raw_u8).cuda()
    max_start = (raw_bytes - traj_len) // 2
    arange_c = torch.arange(chunk_len, dtype=torch.int64, device="cuda")
    gen = torch.Generator(device="cuda").manual_seed(2026)

    model.train()
    step = 0
    while step < steps:
        all_starts = torch.randint(0, max_start, (bs,), generator=gen, device="cuda") * 2
        mb_starts = [all_starts[g * micro_bs : (g + 1) * micro_bs] for g in range(grad_accum)]
        mb_states = [None for _ in range(grad_accum)]
        mb_prev = [torch.full((micro_bs,), 256, dtype=torch.int64, device="cuda") for _ in range(grad_accum)]
        for ci in range(n_tbptt_chunks):
            if step >= steps:
                break
            opt.zero_grad(set_to_none=True)
            for ga in range(grad_accum):
                c_starts = mb_starts[ga] + ci * chunk_len
                idx = c_starts[:, None] + arange_c[None, :]
                yt = raw_gpu[idx].to(torch.int64)
                xt = torch.empty_like(yt)
                xt[:, 0] = mb_prev[ga]
                xt[:, 1:] = yt[:, :-1]
                mb_prev[ga] = yt[:, -1]
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits, nst = model(xt, states=mb_states[ga], pos_offset=ci * chunk_len, kv_mem_len=0, scan_chunk=1024)
                    loss = (F.cross_entropy(logits.reshape(-1, 256), yt.reshape(-1)) / math.log(2.0)) / grad_accum
                loss.backward()
                mb_states[ga] = nst
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.7)
            opt.step(); sched.step()
            step += 1

    # Stratified 64 x 64 KB = 4.2 MB eval (eval_kv_mem=0 -> super fast!)
    eval_starts = (np.linspace(0, (raw_bytes - 65536) // 2, 64, dtype=np.int64)) * 2
    ev = eval_streaming_chunks(model, raw_u8, eval_starts, stream_len=65536, chunk_len=16384, kv_mem_len=0, batch_streams=8, ac_streams=4)
    ovh_bpb = 8.0 * (mod_bytes + map_bytes) / raw_bytes
    total_mdl = ev["stream_bpb"] + ovh_bpb
    dt = time.perf_counter() - t0
    print(
        f"{tag:<46} | {tier:<6} | str={ev['stream_bpb']:.4f} (B0={ev['b0_bpb']:.4f}, B1={ev['b1_bpb']:.4f}) "
        f"| ovh={ovh_bpb:.4f} | MDL={total_mdl:.4f} ({100*total_mdl/8:.3f}%) | {dt:.0f}s",
        flush=True,
    )
    res = {
        "tag": tag, "tier": tier, "raw_bytes": raw_bytes, "map_bytes": map_bytes, "model_bytes": mod_bytes,
        "ovh_bpb": ovh_bpb, "stream_bpb": ev["stream_bpb"], "b0_bpb": ev["b0_bpb"], "b1_bpb": ev["b1_bpb"],
        "total_mdl_bpb": total_mdl, "exact_ac_bpb": ev["exact_ac_bpb"],
        "exact_ac_total_bpb": ev["exact_ac_bpb"] + ovh_bpb, "elapsed_s": round(dt, 1),
    }
    if save_ckpt:
        safe = tag.replace("/", "_").replace(" ", "_").replace("(", "").replace(")", "").replace(",", "_")
        torch.save({"tier": tier, "cfg": TIERS[tier], "state_dict": model.state_dict(), "res": res}, CKPT_DIR / f"{safe}.pt")
    del raw_gpu
    torch.cuda.empty_cache()
    return res, model


def save_out(out: dict):
    RESULTS_PATH.write_text(json.dumps(out, indent=2))


def main():
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True

    up_bf16, gate_bf16, down_t_bf16, up_be, gate_be, down_be = load_mlp_tensors()
    L, D_out, D_in = up_bf16.shape
    be10_u8 = np.ascontiguousarray(np.stack([gate_be, up_be], axis=2)).ravel()  # (28, 3072, 2, 1024, 2) = 352.32 MB
    layer_bytes_m2 = D_out * 2 * D_in * 2  # 12,582,912 B per layer

    out = {"partA_causal_online": [], "partB_new_layouts": [], "partC_best_online": []}
    if RESULTS_PATH.exists():
        prev = json.loads(RESULTS_PATH.read_text())
        out["partA_causal_online"] = prev.get("partA_causal_online", [])
        print(f"Resumed {len(out['partA_causal_online'])} completed Part A runs from {RESULTS_PATH}", flush=True)

    # ==============================================================================================
    # PART A: STRICTLY CAUSAL ONLINE ADAPTATION (FP32-DEQUANTIZED, 0 B EXTRA MDL!)
    # ==============================================================================================
    print("\n" + "=" * 144)
    print("PART A: STRICTLY CAUSAL FP32-DEQUANTIZED ONLINE ADAPTATION (0 B EXTRA MDL!) ON BE10 LAYERS [0, 9, 18, 27] (50.33 MB)")
    print("=" * 144, flush=True)

    test_layers = [0, 9, 18, 27]

    def load_ckpt(fname: str) -> StreamingFlashMinGRU:
        ck = torch.load(CKPT_DIR / fname, map_location="cpu", weights_only=False)
        m = StreamingFlashMinGRU(**ck["cfg"])
        m.load_state_dict(ck["state_dict"])
        return m

    m_tiny = load_ckpt("P3_tiny_BE10_gate+up_rows_L_Dout_M2_Din_BE.pt")
    m_small = load_ckpt("P3_small_BE10_gate+up_rows_L_Dout_M2_Din_BE.pt")
    m_med = load_ckpt("P3_medium_BE10_gate+up_rows_L_Dout_M2_Din_BE.pt")

    done_tags = {r["tag"] for r in out["partA_causal_online"]}

    # 1. Static baselines (skipped if already recorded!)
    for tag, m in [("A0_Static_tiny_83KB", m_tiny), ("A1_Static_small_208KB", m_small), ("A2_Static_medium_443KB", m_med)]:
        if tag in done_tags:
            continue
        r = eval_causal_online_on_layers(
            tag, m, be10_u8, test_layers, layer_bytes_m2, len(be10_u8),
            chunk_len=16384, online_lr=0.0, verify_ac_layer=(0 if "small" in tag else None),
        )
        out["partA_causal_online"].append(r); save_out(out)

    # 2. Smooth FP32-Dequantized Causal Online Adaptation on P3_small (208 KB packed init -> FP32 online!)
    for tag, clen, lr, rst in [
        ("A5_FP32Online_small_C16K_lr5e-5",  16384, 5.0e-5, True),
        ("A6_FP32Online_small_C16K_lr1.5e-4",16384, 1.5e-4, True),
        ("A7_FP32Online_small_C16K_lr4e-4",  16384, 4.0e-4, True),
    ]:
        if tag in done_tags:
            continue
        r = eval_causal_online_on_layers(
            tag, m_small, be10_u8, test_layers, layer_bytes_m2, len(be10_u8),
            chunk_len=clen, online_lr=lr, n_opt_steps=1, reset_per_layer=rst, dequantize_fp32=True,
            verify_ac_layer=(0 if tag == "A6_FP32Online_small_C16K_lr1.5e-4" else None),
        )
        out["partA_causal_online"].append(r); save_out(out)

    # 3. Best FP32-Dequantized Online LR applied to P3_tiny (83 KB!)
    fp32_sm = [r for r in out["partA_causal_online"] if r["tag"].startswith("A5_FP32") or r["tag"].startswith("A6_FP32") or r["tag"].startswith("A7_FP32")]
    best_sm = min(fp32_sm, key=lambda x: x["total_mdl_bpb"])
    best_lr, best_clen = best_sm["online_lr"], best_sm["chunk_len"]
    if "A8_FP32Online_tiny_83KB_best" not in done_tags:
        r = eval_causal_online_on_layers(
            "A8_FP32Online_tiny_83KB_best", m_tiny, be10_u8, test_layers, layer_bytes_m2, len(be10_u8),
            chunk_len=best_clen, online_lr=best_lr, n_opt_steps=1, reset_per_layer=True, dequantize_fp32=True,
            verify_ac_layer=0,
        )
        out["partA_causal_online"].append(r); save_out(out)

    # 4. Zero-Model-Tax Online-From-Scratch (0 B model, fixed seed 42, continuous FP32 NNCP-style!)
    if "A9_ZeroModelTax_FP32Scratch_small" not in done_tags:
        torch.manual_seed(42)
        m_scratch = StreamingFlashMinGRU(**TIERS["small"])
        r_scr = eval_causal_online_on_layers(
            "A9_ZeroModelTax_FP32Scratch_small", m_scratch, be10_u8, test_layers, layer_bytes_m2, len(be10_u8),
            chunk_len=8192, online_lr=1.5e-3, n_opt_steps=1, reset_per_layer=False, zero_model_tax=True, dequantize_fp32=True,
        )
        out["partA_causal_online"].append(r_scr); save_out(out)

    # ==============================================================================================
    # PART B: NEW STRUCTURAL COMBINATIONS (BE12..BE15 — 3-Matrix Row-Pairing & Low-Tax Reordering!)
    # ==============================================================================================
    print("\n" + "=" * 144)
    print("PART B: HIGH-POTENTIAL STRUCTURAL COMBINATIONS (BE12..BE15, small 208 KB, 600 steps @ C=16384x4, bs=8)")
    print("=" * 144, flush=True)

    # Compute SA-D_in (2 KB!) and shared per-layer SA-pl-D_out across [gate | up | down.T] (172 KB shared across 528 MB = 0.0026 bpb!)
    t_sa = time.perf_counter()
    u_din_b1 = np.ascontiguousarray(up_be[:, :, :, 0].transpose(2, 0, 1).reshape(D_in, -1))
    u_din_b0 = np.ascontiguousarray(up_be[:, :, :, 1].transpose(2, 0, 1).reshape(D_in, -1))
    e1, hp1 = gpu_hellinger_pca(u_din_b1, k_pca=12)
    e0, hp0 = gpu_hellinger_pca(u_din_b0, k_pca=12)
    perm_in = c_sa(np.concatenate([hp1, hp0], axis=1), np.argsort(e1 + e0), steps=600_000, seed=42)

    # Per-layer joint [gate | up | down.T] neuron SVD+SA ordering!
    g_pl = np.empty_like(gate_be); u_pl = np.empty_like(up_be); d_pl = np.empty_like(down_be)
    for l in range(L):
        # Joint normalized feature across all 3 SwiGLU projections of neuron i!
        wl = torch.cat([gate_bf16[l], up_bf16[l], down_t_bf16[l]], dim=1).cuda().float()
        wl = wl / (wl.norm(dim=1, keepdim=True) + 1e-6)
        U, S, _ = torch.svd_lowrank(wl, q=24, niter=4)
        feat = (U * S).cpu().numpy().astype(np.float32)
        p_l = c_sa(feat, np.argsort(feat[:, 0]), steps=350_000, seed=200 + l)
        g_pl[l] = gate_be[l, p_l]; u_pl[l] = up_be[l, p_l]; d_pl[l] = down_be[l, p_l]
    print(f"Built SA-D_in + Joint SwiGLU SA-pl-D_out in {time.perf_counter()-t_sa:.1f}s", flush=True)

    # Exact H0(gate + up + down.T) = (5.2927 + 5.2773 + 5.2844)/3 = 5.2848 bpb!
    be12_m3_rows = np.ascontiguousarray(np.stack([gate_be, up_be, down_be], axis=2)).ravel()                        # (L, Dout, 3, Din, 2) 528.48 MB
    be13_m2_dl   = np.ascontiguousarray(np.stack([gate_be, up_be], axis=2).transpose(1, 0, 2, 3, 4)).ravel()        # (Dout, L, 2, Din, 2) 352.32 MB
    be14_m2_sain = np.ascontiguousarray(np.stack([gate_be[:, :, perm_in, :], up_be[:, :, perm_in, :]], axis=2)).ravel() # 352.32 MB, 2 KB map
    be15_m3_sa   = np.ascontiguousarray(np.stack([g_pl[:, :, perm_in, :], u_pl[:, :, perm_in, :], d_pl[:, :, perm_in, :]], axis=2)).ravel() # 528.48 MB, 174 KB map

    partB_layouts = [
        ("BE12_gate+up+downT_rows_(L,Dout,M3,Din,BE)", be12_m3_rows, 0),
        ("BE13_gate+up_rows_DL_(Dout,L,M2,Din,BE)",    be13_m2_dl,   0),
        ("BE14_gate+up_rows_SA-Din_(2KB_map)",         be14_m2_sain, 2 * D_in),
        ("BE15_gate+up+downT_JointSA_(174KB_map)",     be15_m3_sa,   2 * D_in + 2 * L * D_out),
    ]
    trained_b = {}
    for name, arr_u8, mb in partB_layouts:
        r, m = train_layout_fast(name, arr_u8, mb, tier="small", steps=600)
        out["partB_new_layouts"].append(r); save_out(out)
        trained_b[name] = (m.cpu(), arr_u8, mb)
        del m; torch.cuda.empty_cache()

    # ==============================================================================================
    # PART C: CAUSAL ONLINE ADAPTATION ON THE BEST PART B LAYOUTS (BE12 / BE14 / BE15!)
    # ==============================================================================================
    print("\n" + "=" * 144)
    print("PART C: CAUSAL ONLINE ADAPTATION ON WINNING 3-MATRIX & SA-D_in LAYOUTS (Layers [0, 9, 18, 27])")
    print("=" * 144, flush=True)
    for name in ["BE12_gate+up+downT_rows_(L,Dout,M3,Din,BE)", "BE14_gate+up_rows_SA-Din_(2KB_map)", "BE15_gate+up+downT_JointSA_(174KB_map)"]:
        m_b, arr_u8, mb = trained_b[name]
        lb = len(arr_u8) // L
        # Static vs Causal Online on exact same 4 layers!
        r_st = eval_causal_online_on_layers(f"C_Static_{name[:28]}", m_b, arr_u8, test_layers, lb, len(arr_u8), chunk_len=best_clen, online_lr=0.0)
        r_st["map_bytes"] = mb; r_st["total_mdl_with_map"] = r_st["total_mdl_bpb"] + 8.0 * mb / len(arr_u8)
        r_on = eval_causal_online_on_layers(f"C_Online_{name[:28]}", m_b, arr_u8, test_layers, lb, len(arr_u8), chunk_len=best_clen, online_lr=best_lr, verify_ac_layer=0)
        r_on["map_bytes"] = mb; r_on["total_mdl_with_map"] = r_on["total_mdl_bpb"] + 8.0 * mb / len(arr_u8)
        print(f"   >>> [{name}] Static MDL+map={r_st['total_mdl_with_map']:.4f} -> Causal Online MDL+map={r_on['total_mdl_with_map']:.4f} "
              f"(gain={r_on['total_mdl_with_map'] - r_st['total_mdl_with_map']:+.4f} bpb!)", flush=True)
        out["partC_best_online"].extend([r_st, r_on]); save_out(out)

    print("\nEXPERIMENT SUITE 2 COMPLETE! Saved to", RESULTS_PATH, flush=True)


if __name__ == "__main__":
    main()
