#!/usr/bin/env python3
"""4 KB Byte-Level Transformer (Pure LLM Baseline — NO Hardcoded LZ77!) +
Attention-Map Forensics & Hard Top-K Sparse-Retrieval Ceiling Study.

Measures on our exact 10-domain 4 KB lossless corpus:
  1. True Pure-Attention LLM lossless 4 KB AC bpb (sets the full-attention ceiling!)
  2. Hard Top-K Sparse Attention Ablation: restrict EVERY head to only local 12 bytes
     + top-K earlier positions (K = 0, 1, 2, 4, 8, Full) -> exact ceiling of K-head sparse retrieval!
  3. Attention Forensics per domain & per head:
       - Attention sparsity (mass in top-1, top-4, top-8 positions)
       - What the non-local (s < t-12) top-1 attended position actually is:
         exact 3-gram, exact 2-gram, exact 1-gram, fuzzy MSB4 match, 2D/power-of-2 stride,
         BOS sink, exact value copy (b[s*]==b[t]), and near-copy (|b[s*]-b[t]| <= 4)!
"""
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from delta_ternary_bench import DATA_DIR, RESULTS_DIR, TEST_FILES
from dwn_byte_lut6 import byte_probs_to_bit_probs
from run_nand_evo import binary_ac_encode_block


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.w


def build_rope_cache(max_len: int, head_dim: int, device: torch.device):
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    t = torch.arange(max_len, device=device).float()
    freqs = torch.outer(t, inv_freq)  # (L, hd/2)
    return torch.cos(freqs)[None, None, :, :], torch.sin(freqs)[None, None, :, :]


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: (B, H, L, hd)
    x1, x2 = x[..., 0::2], x[..., 1::2]
    L = x.shape[2]
    c, s = cos[:, :, :L, :], sin[:, :, :L, :]
    out = torch.empty_like(x)
    out[..., 0::2] = x1 * c - x2 * s
    out[..., 1::2] = x1 * s + x2 * c
    return out


class CausalSelfAttn(nn.Module):
    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        self.n_heads = n_heads
        self.hd = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, topk_nonlocal: int = -1, return_attn: bool = False):
        B, L, D = x.shape
        qkv = self.qkv(x).reshape(B, L, 3, self.n_heads, self.hd).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        if topk_nonlocal < 0 and not return_attn:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            return self.proj(y.transpose(1, 2).reshape(B, L, D)), None

        # Explicit attention scores for Top-K sparse ablation or forensics (chunked/eval only!)
        scale = 1.0 / math.sqrt(self.hd)
        scores = torch.matmul(q, k.transpose(-2, -1)) * scale  # (B, H, L, L)
        idx = torch.arange(L, device=x.device)
        causal_mask = idx[None, :] > idx[:, None]  # s > t
        scores = scores.masked_fill(causal_mask[None, None, :, :], float("-inf"))

        if topk_nonlocal >= 0:
            # Keep local window [t-11 .. t] (12 positions including current input b[t-1..t-12]) + top-K earlier!
            # Remember input at step t is b[t-1] (shifted by 1), so s in [t-11..t] is exact 12-byte local window!
            local_mask = (idx[None, :] >= (idx[:, None] - 11)) & (~causal_mask)
            nonlocal_mask = (idx[None, :] < (idx[:, None] - 11))
            if topk_nonlocal == 0:
                scores = scores.masked_fill(nonlocal_mask[None, None, :, :], float("-inf"))
            else:
                nl_scores = scores.masked_fill(~nonlocal_mask[None, None, :, :], float("-inf"))
                k_eff = min(topk_nonlocal, L)
                _, top_idx = torch.topk(nl_scores, k=k_eff, dim=-1)
                keep = local_mask[None, None, :, :].expand(B, self.n_heads, L, L).clone()
                keep.scatter_(-1, top_idx, True)
                # Ensure causal safety (when row t < 12 + K, topk may pick -inf causal positions; mask them back!)
                keep = keep & (~causal_mask[None, None, :, :])
                scores = scores.masked_fill(~keep, float("-inf"))

        attn = torch.softmax(scores, dim=-1)
        y = torch.matmul(attn, v)
        out = self.proj(y.transpose(1, 2).reshape(B, L, D))
        return out, (attn if return_attn else None)


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int):
        super().__init__()
        self.n1 = RMSNorm(d_model)
        self.attn = CausalSelfAttn(d_model, n_heads)
        self.n2 = RMSNorm(d_model)
        self.w12 = nn.Linear(d_model, 2 * d_ff, bias=False)
        self.w3 = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x, cos, sin, topk_nonlocal: int = -1, return_attn: bool = False):
        h, attn = self.attn(self.n1(x), cos, sin, topk_nonlocal=topk_nonlocal, return_attn=return_attn)
        x = x + h
        u, g = self.w12(self.n2(x)).chunk(2, dim=-1)
        x = x + self.w3(F.silu(u) * g)
        return x, attn


class ByteTransformer4KB(nn.Module):
    """Pure Byte-Level 4 KB Causal Transformer (NO LZ77, NO hand-crafted features!)."""
    def __init__(self, d_model: int = 192, n_layers: int = 4, n_heads: int = 4, d_ff: int = 512):
        super().__init__()
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.emb = nn.Embedding(257, d_model)  # 0..255 bytes + 256 BOS
        self.blocks = nn.ModuleList([TransformerBlock(d_model, n_heads, d_ff) for _ in range(n_layers)])
        self.norm = RMSNorm(d_model)
        self.head = nn.Linear(d_model, 256, bias=False)

    def forward(self, x_in: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, topk_nonlocal: int = -1, return_attn: bool = False):
        h = self.emb(x_in)
        attns = []
        for blk in self.blocks:
            h, a = blk(h, cos, sin, topk_nonlocal=topk_nonlocal, return_attn=return_attn)
            if return_attn:
                attns.append(a)
        logits = self.head(self.norm(h))
        return logits, attns


def analyze_attention_forensics(model: ByteTransformer4KB, cos: torch.Tensor, sin: torch.Tensor, test_data: dict) -> dict:
    """Measure exact attention sparsity & what non-local (s < t-12) top-1 attended positions actually are!"""
    model.eval()
    domain_stats = {}
    head_summary = {}  # (layer, head) -> accumulated stats across all 10 domains!

    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for ds_name, arr in test_data.items():
            # Use first full 4096-byte block (eval positions t=32..4095 so non-local history exists!)
            blk = arr[:4096]
            x_in = np.empty(4096, dtype=np.int64)
            x_in[0] = 256
            x_in[1:] = blk[:-1]
            xt = torch.from_numpy(x_in[None, :]).cuda()
            _, attns = model(xt, cos, sin, topk_nonlocal=-1, return_attn=True)
            # attns: list of n_layers tensors of shape (1, H, 4096, 4096)

            # Evaluate positions t = 64..4095 (stride 2 -> 2016 positions/block for ultra-fast exact stats!)
            t_pos = np.arange(64, 4096, 2)
            # Precompute byte arrays on CPU for exact pattern matching
            b = blk.astype(np.int32)

            ds_agg = {
                "top1_mass": [], "top4_mass": [], "top8_mass": [], "nonlocal_mass": [],
                "nl_bos_sink": [], "nl_exact3": [], "nl_exact2": [], "nl_exact1": [],
                "nl_fuzzy_msb4": [], "nl_stride_pow2_or_512": [],
                "nl_exact_val_copy": [], "nl_near_val_copy_pm4": [],
            }

            for li, att in enumerate(attns):
                A = att[0, :, t_pos, :].float().cpu().numpy()  # (H, N_t, 4096)
                for hi in range(model.n_heads):
                    ah = A[hi]  # (N_t, 4096)
                    # Sort top-8 mass per row
                    part8 = np.partition(ah, -8, axis=-1)[:, -8:]
                    part8_sorted = np.sort(part8, axis=-1)[:, ::-1]
                    t1_m = float(part8_sorted[:, 0].mean())
                    t4_m = float(part8_sorted[:, :4].sum(axis=-1).mean())
                    t8_m = float(part8_sorted[:, :8].sum(axis=-1).mean())

                    # Mask out local 12-byte window [t-11..t] to inspect NON-LOCAL attention!
                    nl_mass_list = []
                    s_star = np.empty(len(t_pos), dtype=np.int32)
                    for idx_i, tv in enumerate(t_pos):
                        row = ah[idx_i, : tv - 11]  # strictly non-local s < t-11
                        nl_mass_list.append(row.sum())
                        s_star[idx_i] = int(np.argmax(row))
                    nl_m = float(np.mean(nl_mass_list))

                    # Note alignment: token at index `s` in `x_in` is byte `b[s-1]` (for s >= 1), and target at `t` is `b[t]`,
                    # so `x_in[s]` matching `x_in[t]` means `b[s-1] == b[t-1]`, and the byte AFTER `x_in[s]` is `b[s]`!
                    # Check BOTH s* (value at attended pos = b[s*-1]) and s*+1 (next byte = b[s*], induction copy)!
                    s = s_star
                    valid3 = s >= 4
                    bos = (s < 8)
                    ex1 = valid3 & (b[s - 1] == b[t_pos - 1])
                    ex2 = ex1 & (b[s - 2] == b[t_pos - 2])
                    ex3 = ex2 & (b[s - 3] == b[t_pos - 3])
                    fmsb = valid3 & (~ex2) & (((b[s - 1] >> 4) == (b[t_pos - 1] >> 4)) & ((b[s - 2] >> 4) == (b[t_pos - 2] >> 4)))
                    lag = t_pos - s
                    is_stride = np.isin(lag, [16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048])
                    # Does the attended position (either b[s] induction-next or b[s-1] direct-token) equal target b[t]?
                    tgt = b[t_pos]
                    val_next = b[np.minimum(s, 4095)]
                    val_curr = b[np.maximum(s - 1, 0)]
                    ex_copy = (val_next == tgt) | (val_curr == tgt)
                    near_copy = (np.abs(val_next - tgt) <= 4) | (np.abs(val_curr - tgt) <= 4)

                    h_metrics = {
                        "top1_mass": t1_m, "top4_mass": t4_m, "top8_mass": t8_m, "nonlocal_mass": nl_m,
                        "nl_bos_sink": float(bos.mean()),
                        "nl_exact3": float(ex3.mean()),
                        "nl_exact2": float(ex2.mean()),
                        "nl_exact1": float(ex1.mean()),
                        "nl_fuzzy_msb4": float(fmsb.mean()),
                        "nl_stride_pow2_or_512": float(is_stride.mean()),
                        "nl_exact_val_copy": float(ex_copy.mean()),
                        "nl_near_val_copy_pm4": float(near_copy.mean()),
                    }
                    for k, v in h_metrics.items():
                        ds_agg[k].append(v)
                    hk = f"L{li}_H{hi}"
                    if hk not in head_summary:
                        head_summary[hk] = {k: [] for k in h_metrics}
                    for k, v in h_metrics.items():
                        head_summary[hk][k].append(v)

            domain_stats[ds_name] = {k: round(float(np.mean(v)), 4) for k, v in ds_agg.items()}
            # Also report max across heads for non-local copy/induction/stride (shows specialist heads!)
            domain_stats[ds_name]["best_head_nl_exact3"] = round(float(np.max(ds_agg["nl_exact3"])), 4)
            domain_stats[ds_name]["best_head_nl_stride"] = round(float(np.max(ds_agg["nl_stride_pow2_or_512"])), 4)
            domain_stats[ds_name]["best_head_nl_copy"] = round(float(np.max(ds_agg["nl_exact_val_copy"])), 4)
            domain_stats[ds_name]["best_head_nl_near4"] = round(float(np.max(ds_agg["nl_near_val_copy_pm4"])), 4)

    head_avg = {hk: {k: round(float(np.mean(v)), 4) for k, v in d.items()} for hk, d in head_summary.items()}
    return {"per_domain": domain_stats, "per_head_avg": head_avg}


def eval_transformer_10ds(model: ByteTransformer4KB, cos: torch.Tensor, sin: torch.Tensor, test_data: dict, topk_nonlocal: int = -1, n_blocks: int = 16, do_ac: bool = True) -> dict:
    model.eval()
    text5 = ["claude_raw_jsonl", "claude_transcript", "agy_raw_jsonl", "source_code", "magnifica_humanitas"]
    bin5 = ["elf_tar", "elf_sqlite3", "sqlite_db", "raw_image_512", "raw_bf16_weights"]
    ds_res = {}
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for name, arr in test_data.items():
            nb = min(len(arr) // 4096, n_blocks)
            raw_b = arr[: nb * 4096].reshape(nb, 4096)
            x_in = np.empty((nb, 4096), dtype=np.int64)
            x_in[:, 0] = 256
            x_in[:, 1:] = raw_b[:, :-1]

            tot_ac, tot_hdr, tot_sh = 0, 0, 0.0
            for bi in range(nb):
                xt = torch.from_numpy(x_in[bi : bi + 1]).cuda()
                logits, _ = model(xt, cos, sin, topk_nonlocal=topk_nonlocal, return_attn=False)
                if do_ac:
                    probs = torch.softmax(logits[0].float(), dim=-1).cpu().numpy()
                    bp = byte_probs_to_bit_probs(probs, raw_b[bi])
                    ac_b, sh_b = binary_ac_encode_block(raw_b[bi], bp)
                    tot_ac += ac_b; tot_hdr += 4; tot_sh += sh_b
                else:
                    ce = F.cross_entropy(logits[0].float(), torch.from_numpy(raw_b[bi]).cuda().long()).item() / math.log(2.0)
                    tot_sh += ce * 4096.0
            eval_bytes = nb * 4096
            bpb = (tot_ac + tot_hdr) * 8.0 / eval_bytes if do_ac else (tot_sh / eval_bytes)
            ds_res[name] = round(bpb, 4)

    return {
        "mean_all10": round(float(np.mean(list(ds_res.values()))), 4),
        "mean_text5": round(float(np.mean([ds_res[k] for k in text5])), 4),
        "mean_bin5": round(float(np.mean([ds_res[k] for k in bin5])), 4),
        "datasets": ds_res,
    }


def main():
    torch.cuda.set_per_process_memory_fraction(0.28)
    t_all = time.perf_counter()
    print("=== 4 KB Byte-Level Transformer (Pure LLM Baseline) + Attention Forensics ===", flush=True)

    raw_mm = np.memmap(DATA_DIR / "_fpga_big_train_200mb.bin", dtype=np.uint8, mode="r")
    corpus = np.array(raw_mm[: 64 * 1024 * 1024], copy=True)
    n_blocks = len(corpus) // 4096

    test_data = {}
    for name, path in TEST_FILES.items():
        raw = Path(path).read_bytes()[: 65536]
        test_data[name] = np.array(np.frombuffer(raw, dtype=np.uint8)[: (len(raw) // 4096) * 4096], copy=True)

    torch.manual_seed(42)
    model = ByteTransformer4KB(d_model=192, n_layers=4, n_heads=4, d_ff=512).cuda()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model: 4L x 4H d=192 SwiGLU-512 RoPE Byte-Transformer | params={n_params/1e6:.2f}M (NO LZ77!)", flush=True)

    cos, sin = build_rope_cache(4096, 192 // 4, torch.device("cuda"))
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=0.01)
    total_steps = 3400  # 2800 steps @ L=1024 (bs=8 -> 8KB/step) + 600 steps @ L=4096 (bs=2 -> 8KB/step) = 27.9 MB seen!
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=1.5e-4)
    rng = np.random.default_rng(77)

    model.train()
    ema = None
    for step in range(1, total_steps + 1):
        if step <= 2800:
            bs, L = 8, 1024
            blks = rng.integers(0, n_blocks, size=bs)
            offs = rng.integers(0, 4096 - L + 1, size=bs)
            idx = (blks * 4096 + offs)[:, None] + np.arange(L)[None, :]
            raw_batch = corpus[idx]
        else:
            bs, L = 2, 4096
            blks = rng.integers(0, n_blocks, size=bs)
            raw_batch = corpus.reshape(n_blocks, 4096)[blks]

        x_in = np.empty((bs, L), dtype=np.int64)
        x_in[:, 0] = 256
        x_in[:, 1:] = raw_batch[:, :-1]
        xt = torch.from_numpy(x_in).cuda()
        yt = torch.from_numpy(raw_batch.astype(np.int64)).cuda()

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits, _ = model(xt, cos, sin)
            loss_bpb = F.cross_entropy(logits.reshape(-1, 256), yt.reshape(-1)) / math.log(2.0)
        loss_bpb.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        v = loss_bpb.item()
        ema = v if ema is None else 0.95 * ema + 0.05 * v
        if step in (500, 1000, 1500, 2000, 2800, 3100, 3400):
            print(f"  [step {step:4d}/{total_steps} | L={L:4d} | {time.perf_counter()-t_all:5.1f}s] ema_bpb={ema:.4f} (cur={v:.4f})", flush=True)

    torch.save(model.state_dict(), RESULTS_DIR / "byte_transformer_4kb.pt")

    # 1. Exact 10-Dataset Lossless 4 KB AC Evaluation (Full Attention!)
    full_ac = eval_transformer_10ds(model, cos, sin, test_data, topk_nonlocal=-1, n_blocks=16, do_ac=True)
    print(f"\n==> [Pure 4KB Byte-Transformer (1.77M, Full Attn)] 10-DS LOSSLESS 4KB AC: "
          f"all10={full_ac['mean_all10']:.4f} (text5={full_ac['mean_text5']:.4f}, bin5={full_ac['mean_bin5']:.4f}) bpb", flush=True)
    for k, v in full_ac["datasets"].items():
        print(f"    {k:20s}: {v:.4f} bpb", flush=True)

    # 2. Hard Top-K Sparse Non-Local Attention Ablation (local 12B + top-K earlier positions per head!)
    print("\n=== Hard Top-K Sparse Attention Ablation (12B local window + top-K earlier positions, 4 blks/ds) ===", flush=True)
    topk_results = {}
    for K in (0, 1, 2, 4, 8, 16, -1):
        lbl = "Full_4096" if K < 0 else f"Local12_plus_Top{K}"
        r = eval_transformer_10ds(model, cos, sin, test_data, topk_nonlocal=K, n_blocks=4, do_ac=False)
        topk_results[lbl] = r
        print(f"  {lbl:20s} | all10={r['mean_all10']:.4f} | text5={r['mean_text5']:.4f} | bin5={r['mean_bin5']:.4f}", flush=True)

    # 3. Attention Forensics: WHAT is the LLM paying attention to outside the 12-byte local window?!
    forensics = analyze_attention_forensics(model, cos, sin, test_data)
    print("\n=== Attention Forensics: Sparsity & Non-Local Top-1 Target Breakdown (Per Domain) ===", flush=True)
    print(f"{'Dataset':20s} | {'Top1%':>5s} {'Top4%':>5s} {'NL%':>5s} | {'BOS%':>5s} {'Ex3%':>5s} {'Ex2%':>5s} {'Fuzz%':>5s} {'Strd%':>5s} | {'BestCopy%':>9s} {'BestNear4%':>10s}")
    print("-" * 105)
    for ds, d in forensics["per_domain"].items():
        print(f"{ds:20s} | {d['top1_mass']*100:5.1f} {d['top4_mass']*100:5.1f} {d['nonlocal_mass']*100:5.1f} | "
              f"{d['nl_bos_sink']*100:5.1f} {d['nl_exact3']*100:5.1f} {d['nl_exact2']*100:5.1f} {d['nl_fuzzy_msb4']*100:5.1f} "
              f"{d['nl_stride_pow2_or_512']*100:5.1f} | {d['best_head_nl_copy']*100:8.1f}% {d['best_head_nl_near4']*100:9.1f}%", flush=True)

    print("\n=== Specialist Heads Discovered Across All 10 Domains (16 Heads = 4L x 4H) ===", flush=True)
    for hk, d in forensics["per_head_avg"].items():
        print(f"  {hk}: top1={d['top1_mass']*100:4.1f}% top4={d['top4_mass']*100:4.1f}% nl={d['nonlocal_mass']*100:4.1f}% | "
              f"bos={d['nl_bos_sink']*100:4.1f}% ex3={d['nl_exact3']*100:4.1f}% ex2={d['nl_exact2']*100:4.1f}% "
              f"fuzz={d['nl_fuzzy_msb4']*100:4.1f}% strd={d['nl_stride_pow2_or_512']*100:4.1f}% "
              f"copy={d['nl_exact_val_copy']*100:4.1f}% near4={d['nl_near_val_copy_pm4']*100:4.1f}%", flush=True)

    out_path = RESULTS_DIR / "byte_transformer_forensics.json"
    out_path.write_text(json.dumps({
        "elapsed_sec": round(time.perf_counter() - t_all, 1),
        "n_params": n_params,
        "full_4kb_ac": full_ac,
        "topk_ablation": topk_results,
        "forensics": forensics,
    }, indent=2))
    print(f"\nSaved Transformer baseline & attention forensics -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
