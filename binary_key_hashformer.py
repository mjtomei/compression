#!/usr/bin/env python3
"""Step 2a: 4-Layer Cut-Down 10-Bit Binary-Key Hash Attention + Gated Recurrence
(4L Binary-Key HashFormer — O(1) SRAM Lookup per Byte Over Full 4 KB Block!).

Key architectural properties:
  1. NO hardcoded LZ77 / mpred / hand-crafted delta or ASCII flags — 100% pure raw bytes!
  2. Every layer (4 layers x 4 heads) has:
     - Local causal Conv1d (k=8, pure shift-register local context)
     - Gated Recurrence (unipolar MinGRU -> persistent block-level memory / looping!)
     - Cut-Down 10-Bit Binary-Key Associative Attention:
         * Computes 10-bit binary query q[t] and 10-bit binary write-key k[t] in {-1,+1}^10
         * Strictly causal 1-step induction alignment: writes (key=k[s-1], val=v[s]) after
           observing b[s-1], then queries with q[t] -> retrieves the exact byte/feature that
           FOLLOWED the most recent matching 10-bit key anywhere in the 4 KB block!
         * Trained via exact NULL-sink + recency-ramped Hamming attention with temperature
           annealing (tau: 0.8 -> 0.05) so soft training converges MATHEMATICALLY to an
           exact O(1) 1,024-entry direct-mapped SRAM lookup Table[1024]!
         * Verified at test time using BOTH the training forward pass AND the 100% EXACT
           O(1) hardware Table[1024] SRAM simulator (zero soft->hardware gap check!) across
           all 10 held-out 4 KB lossless datasets!
  3. Compares two hardware-value budgets:
     - Variant A (`4L_BinKey10_FullV`): 10-bit binary keys + d_v=48 values (isolates key cutdown!)
     - Variant B (`4L_BinKey10_BinV16`): 10-bit binary keys + 16-bit BINARY values ({-1,+1}^16 ->
       only ~48 KB total SRAM across all 4 layers, 3.4x smaller than zstd+112K Dict!)
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from delta_ternary_bench import DATA_DIR, RESULTS_DIR, TEST_FILES, parallel_mingru_scan
from dwn_byte_lut6 import byte_probs_to_bit_probs
from run_nand_evo import binary_ac_encode_block


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.w


def ste_binarize(x: torch.Tensor) -> torch.Tensor:
    """Straight-through binarization to exact {-1.0, +1.0} with smooth tanh gradient."""
    soft = torch.tanh(x)
    hard = torch.where(x >= 0.0, torch.ones_like(x), -torch.ones_like(x))
    return hard + (soft - soft.detach())


class BinaryKeyHashAttn(nn.Module):
    """O(1) 10-bit Binary-Key Direct-Mapped Hash Attention (1,024-entry SRAM per head!).

    Training mode: Exact NULL-sink + recency-ramped Hamming attention (O(L^2) on GPU, annealed tau).
    Hardware eval mode (`exact_sram=True`): 100% exact O(1) 1,024-entry SRAM table simulation!
    """
    def __init__(self, d_model: int, n_heads: int = 4, key_bits: int = 10, val_bits: int = 0):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.key_bits = key_bits
        self.val_bits = val_bits  # 0 => continuous d_v = d_model // n_heads; >0 => binary {-1,+1}^val_bits!
        self.dv = val_bits if val_bits > 0 else (d_model // n_heads)

        # Compact key/query/value projections (step 2b will replace these with LUT6s!)
        self.q_proj = nn.Linear(d_model, n_heads * key_bits, bias=True)
        self.k_proj = nn.Linear(d_model, n_heads * key_bits, bias=True)
        self.v_proj = nn.Linear(d_model, n_heads * self.dv, bias=False)
        # Learnable NULL-miss fallback value per head
        self.null_v = nn.Parameter(torch.zeros(n_heads, self.dv))
        self.out_proj = nn.Linear(n_heads * self.dv, d_model, bias=False)
        # Per-head learnable binary-value output scale (helps binary values match residual scale)
        self.v_scale = nn.Parameter(torch.ones(1, 1, n_heads, 1) * (0.25 if val_bits > 0 else 1.0))

    def _encode_qkv(self, x: torch.Tensor, hard_keys: bool = True):
        B, L, _ = x.shape
        qr = self.q_proj(x).reshape(B, L, self.n_heads, self.key_bits)
        kr = self.k_proj(x).reshape(B, L, self.n_heads, self.key_bits)
        vr = self.v_proj(x).reshape(B, L, self.n_heads, self.dv)

        if hard_keys:
            q = ste_binarize(qr)
            k = ste_binarize(kr)
        else:
            q = torch.tanh(qr)
            k = torch.tanh(kr)

        v = ste_binarize(vr) * self.v_scale if self.val_bits > 0 else vr
        return q, k, v  # (B, L, H, B_k / dv)

    def forward_soft_hamming(self, x: torch.Tensor, tau: float = 0.25, hard_keys: bool = True):
        """Differentiable Hamming-key attention converging to exact Table[1024] SRAM lookup as tau -> 0!"""
        B, L, _ = x.shape
        q, k, v = self._encode_qkv(x, hard_keys=hard_keys)

        # Strictly causal 1-step induction shift:
        #   Write key k_prev[s] = k[s-1] paired with value v[s] (for s = 1..L-1)!
        #   At step t, query q[t] can match any s in [1..t] (so key came from s-1 < t, value v[s] is already observed!).
        q = q.permute(0, 2, 1, 3)  # (B, H, L, Kb)
        k_shift = torch.zeros_like(k)
        k_shift[:, 1:] = k[:, :-1]
        k_shift = k_shift.permute(0, 2, 1, 3)  # (B, H, L, Kb)
        v = v.permute(0, 2, 1, 3)  # (B, H, L, dv)

        # Hamming similarity in [-Kb, +Kb]
        sim = torch.matmul(q.float(), k_shift.float().transpose(-2, -1))  # (B, H, L, L)

        # Recency ramp in [0, 0.35]: newest exact match strictly wins ties, while ANY 1-bit mismatch
        # (<= Kb - 2 + 0.35 = Kb - 1.65) stays strictly below NULL sink (Kb - 0.5)!
        pos = torch.arange(L, device=x.device, dtype=torch.float32)
        recency = 0.35 * (pos / max(1, L - 1))  # (L,)
        scores = (sim + recency[None, None, None, :]) / tau

        # Causal mask: allow ONLY 1 <= s <= t (s=0 has no valid previous key k[-1]!)
        s_idx = torch.arange(L, device=x.device)[None, :]
        t_idx = torch.arange(L, device=x.device)[:, None]
        invalid = (s_idx == 0) | (s_idx > t_idx)
        scores = scores.masked_fill(invalid[None, None, :, :], float("-inf"))

        # Append NULL / miss sink at fixed threshold (Kb - 0.5) / tau!
        null_logit = torch.full((B, self.n_heads, L, 1), (self.key_bits - 0.5) / tau, device=x.device, dtype=torch.float32)
        scores_ext = torch.cat([scores, null_logit], dim=-1)  # (B, H, L, L+1)
        attn = torch.softmax(scores_ext, dim=-1)  # (B, H, L, L+1)

        # Weighted value sum: attn[..., :L] @ v + attn[..., L:] * null_v
        y = torch.matmul(attn[..., :L].to(v.dtype), v)  # (B, H, L, dv)
        nv = self.null_v[None, :, None, :].to(v.dtype) * (self.v_scale.permute(0, 2, 1, 3).to(v.dtype) if self.val_bits > 0 else 1.0)
        y = y + attn[..., L:].to(v.dtype) * nv
        y = y.transpose(1, 2).reshape(B, L, self.n_heads * self.dv)
        return self.out_proj(y)

    @torch.inference_mode()
    def forward_exact_sram(self, x: torch.Tensor) -> tuple[torch.Tensor, dict]:
        """100% EXACT O(1)-per-byte Hardware 1,024-Entry Direct-Mapped SRAM Simulation!
        Zero dot products, zero O(L^2) matrix — literally Table[h][addr] = s!
        """
        B, L, _ = x.shape
        q, k, v = self._encode_qkv(x, hard_keys=True)  # (B, L, H, Kb / dv)

        # Convert {-1, +1}^Kb to integer SRAM addresses in [0 .. 2^Kb - 1]
        powers = (1 << torch.arange(self.key_bits, device=x.device, dtype=torch.int64))
        q_addr = ((q > 0).to(torch.int64) * powers).sum(dim=-1).cpu().numpy()  # (B, L, H)
        k_addr = ((k > 0).to(torch.int64) * powers).sum(dim=-1).cpu().numpy()  # (B, L, H)

        n_slots = 1 << self.key_bits
        # Exact causal O(1) SRAM lookup per sequence & head!
        hit_pos = np.full((B, L, self.n_heads), -1, dtype=np.int64)
        uniq_buckets_used = []
        for bi in range(B):
            for hi in range(self.n_heads):
                table = np.full(n_slots, -1, dtype=np.int64)
                qa = q_addr[bi, :, hi]
                ka = k_addr[bi, :, hi]
                for t in range(1, L):
                    # Step 1: Write previous key k[t-1] -> slot pointing to v[t] (just-observed b[t-1]!)
                    table[ka[t - 1]] = t
                    # Step 2: Query current q[t] in O(1) SRAM read!
                    hit_pos[bi, t, hi] = table[qa[t]]
                uniq_buckets_used.append(int((table >= 0).sum()))

        hit_t = torch.from_numpy(hit_pos).to(x.device)  # (B, L, H)
        valid = (hit_t >= 0)  # (B, L, H)
        safe_pos = hit_t.clamp(min=0)

        # Gather v[b, safe_pos[b,t,h], h, :] cleanly!
        b_idx = torch.arange(B, device=x.device)[:, None, None]
        h_idx = torch.arange(self.n_heads, device=x.device)[None, None, :]
        gathered = v[b_idx, safe_pos, h_idx]  # (B, L, H, dv)
        nv = self.null_v[None, None, :, :].to(v.dtype) * (self.v_scale.to(v.dtype) if self.val_bits > 0 else 1.0)
        y = torch.where(valid.unsqueeze(-1), gathered, nv)
        y = y.reshape(B, L, self.n_heads * self.dv)

        stats = {
            "hit_rate": float(valid[:, 1:].float().mean().item()),
            "avg_buckets_used": float(np.mean(uniq_buckets_used)),
        }
        return self.out_proj(y), stats


class HashFormerBlock(nn.Module):
    """One Hardware-Native Layer:
       1. Local Causal Conv1d (k=8 shift register) + Gated MinGRU Recurrence (looping/block state!)
       2. O(1) 10-Bit Binary-Key Associative Hash Attention (full 4 KB reach!)
       3. SwiGLU FFN (Step 2b compiles this + projections to pure LUT6s!)
    """
    def __init__(self, d_model: int, n_heads: int, d_ff: int, key_bits: int = 10, val_bits: int = 0):
        super().__init__()
        self.n_rec = RMSNorm(d_model)
        # Depthwise causal Conv1d (kernel=8) + Gated MinGRU recurrence (1-byte/cycle O(1) state!)
        self.dw_conv = nn.Conv1d(d_model, d_model, kernel_size=8, padding=7, groups=d_model)
        self.rec_kv = nn.Linear(d_model, 2 * d_model, bias=False)
        self.rec_out = nn.Linear(d_model, d_model, bias=False)

        self.n_attn = RMSNorm(d_model)
        self.hash_attn = BinaryKeyHashAttn(d_model, n_heads=n_heads, key_bits=key_bits, val_bits=val_bits)

        self.n_ff = RMSNorm(d_model)
        self.w12 = nn.Linear(d_model, 2 * d_ff, bias=False)
        self.w3 = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor, tau: float = 0.25, hard_keys: bool = True, exact_sram: bool = False):
        # 1. Local Conv8 + Gated Recurrence (parallel log-space MinGRU scan = bit-exact O(1) hardware loop!)
        h = self.n_rec(x)
        hc = self.dw_conv(h.transpose(1, 2))[..., : x.shape[1]].transpose(1, 2)
        rk, rv = self.rec_kv(F.silu(hc)).chunk(2, dim=-1)
        rs = parallel_mingru_scan(rk, rv).to(x.dtype)
        x = x + self.rec_out(rs)

        # 2. Cut-Down 10-Bit Binary-Key Hash Attention (O(1) SRAM lookup over full 4 KB block!)
        ha = self.n_attn(x)
        sram_stats = None
        if exact_sram:
            ao, sram_stats = self.hash_attn.forward_exact_sram(ha)
        else:
            ao = self.hash_attn.forward_soft_hamming(ha, tau=tau, hard_keys=hard_keys)
        x = x + ao

        # 3. FFN
        u, g = self.w12(self.n_ff(x)).chunk(2, dim=-1)
        x = x + self.w3(F.silu(u) * g)
        return x, sram_stats


class BinaryKeyHashFormer4L(nn.Module):
    def __init__(self, d_model: int = 192, n_layers: int = 4, n_heads: int = 4, d_ff: int = 448, key_bits: int = 10, val_bits: int = 0):
        super().__init__()
        self.emb = nn.Embedding(257, d_model)
        self.blocks = nn.ModuleList([
            HashFormerBlock(d_model, n_heads=n_heads, d_ff=d_ff, key_bits=key_bits, val_bits=val_bits)
            for _ in range(n_layers)
        ])
        self.norm = RMSNorm(d_model)
        self.head = nn.Linear(d_model, 256, bias=False)

    def forward(self, x_in: torch.Tensor, tau: float = 0.25, hard_keys: bool = True, exact_sram: bool = False):
        h = self.emb(x_in)
        layer_stats = []
        for blk in self.blocks:
            h, st = blk(h, tau=tau, hard_keys=hard_keys, exact_sram=exact_sram)
            if st is not None:
                layer_stats.append(st)
        return self.head(self.norm(h)), layer_stats


def eval_hashformer_10ds(model: BinaryKeyHashFormer4L, test_data: dict, exact_sram: bool = True, n_blocks: int = 16) -> dict:
    model.eval()
    text5 = ["claude_raw_jsonl", "claude_transcript", "agy_raw_jsonl", "source_code", "magnifica_humanitas"]
    bin5 = ["elf_tar", "elf_sqlite3", "sqlite_db", "raw_image_512", "raw_bf16_weights"]
    ds_res = {}
    hit_rates = [[] for _ in range(len(model.blocks))]
    buckets_used = [[] for _ in range(len(model.blocks))]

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
                logits, lstats = model(xt, tau=0.05, hard_keys=True, exact_sram=exact_sram)
                if exact_sram:
                    for li, st in enumerate(lstats):
                        hit_rates[li].append(st["hit_rate"])
                        buckets_used[li].append(st["avg_buckets_used"])
                probs = torch.softmax(logits[0].float(), dim=-1).cpu().numpy()
                bp = byte_probs_to_bit_probs(probs, raw_b[bi])
                ac_b, sh_b = binary_ac_encode_block(raw_b[bi], bp)
                tot_ac += ac_b; tot_hdr += 4; tot_sh += sh_b
            eval_bytes = nb * 4096
            ds_res[name] = round((tot_ac + tot_hdr) * 8.0 / eval_bytes, 4)

    out = {
        "exact_sram": exact_sram,
        "mean_all10": round(float(np.mean(list(ds_res.values()))), 4),
        "mean_text5": round(float(np.mean([ds_res[k] for k in text5])), 4),
        "mean_bin5": round(float(np.mean([ds_res[k] for k in bin5])), 4),
        "datasets": ds_res,
    }
    if exact_sram:
        out["layer_sram_stats"] = [
            {"layer": li, "hit_rate_pct": round(100.0 * float(np.mean(hit_rates[li])), 1),
             "avg_buckets_of_1024": round(float(np.mean(buckets_used[li])), 1)}
            for li in range(len(model.blocks))
        ]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["both", "fullv", "binv16"], default="both")
    args = ap.parse_args()

    torch.cuda.set_per_process_memory_fraction(0.28)
    t_all = time.perf_counter()
    print("=== Step 2a: 4-Layer Cut-Down 10-Bit Binary-Key HashFormer (O(1) SRAM Attention + MinGRU Loop) ===", flush=True)

    raw_mm = np.memmap(DATA_DIR / "_fpga_big_train_200mb.bin", dtype=np.uint8, mode="r")
    corpus = np.array(raw_mm[: 64 * 1024 * 1024], copy=True)
    n_blocks = len(corpus) // 4096

    test_data = {}
    for name, path in TEST_FILES.items():
        raw = Path(path).read_bytes()[: 65536]
        test_data[name] = np.array(np.frombuffer(raw, dtype=np.uint8)[: (len(raw) // 4096) * 4096], copy=True)

    cfgs = []
    if args.variant in ("both", "fullv"):
        cfgs.append(("4L_BinKey10_FullV",  dict(d_model=192, n_layers=4, n_heads=4, d_ff=448, key_bits=10, val_bits=0)))
    if args.variant in ("both", "binv16"):
        cfgs.append(("4L_BinKey10_BinV16", dict(d_model=192, n_layers=4, n_heads=4, d_ff=448, key_bits=10, val_bits=16)))

    all_res = {}
    for label, cfg in cfgs:
        t0 = time.perf_counter()
        torch.manual_seed(42)
        model = BinaryKeyHashFormer4L(**cfg).cuda()
        n_params = sum(p.numel() for p in model.parameters())
        print(f"\n--- Training [{label}] | params={n_params/1e6:.2f}M | NO LZ77! ---", flush=True)

        opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=0.01)
        total_steps = 3200  # 2600 @ L=1024 (bs=8 -> 8KB/step) + 600 @ L=4096 (bs=2 -> 8KB/step)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=1.5e-4)
        rng = np.random.default_rng(77)

        model.train()
        ema = None
        for step in range(1, total_steps + 1):
            # Smooth temperature annealing: tau 0.80 -> 0.05 (hard exact SRAM match limit!)
            frac = (step - 1) / max(1, total_steps - 1)
            tau = 0.80 * ((0.05 / 0.80) ** frac)
            hard_keys = (step > 400)  # first 400 steps smooth tanh warmup, then exact {-1,+1} STE binary keys!

            if step <= 2600:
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
                logits, _ = model(xt, tau=tau, hard_keys=hard_keys, exact_sram=False)
                loss_bpb = F.cross_entropy(logits.reshape(-1, 256), yt.reshape(-1)) / math.log(2.0)
            loss_bpb.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()

            v = loss_bpb.item()
            ema = v if ema is None else 0.95 * ema + 0.05 * v
            if step in (500, 1000, 1600, 2200, 2600, 2900, 3200):
                print(f"  [{label}] step {step:4d}/{total_steps} | L={L:4d} | tau={tau:.3f} | ema={ema:.4f} | {time.perf_counter()-t0:.1f}s", flush=True)

        torch.save(model.state_dict(), RESULTS_DIR / f"{label}.pt")

        # Verify BOTH soft tau=0.05 (4 blocks) AND 100% EXACT O(1) Hardware Table[1024] SRAM (all 16 blocks)!
        soft_check = eval_hashformer_10ds(model, test_data, exact_sram=False, n_blocks=4)
        exact_hw = eval_hashformer_10ds(model, test_data, exact_sram=True, n_blocks=16)
        exact_hw_4b = eval_hashformer_10ds(model, test_data, exact_sram=True, n_blocks=4)
        gap = exact_hw_4b["mean_all10"] - soft_check["mean_all10"]

        print(f"==> [{label}] EXACT O(1) HARDWARE SRAM Table[1024] (16 blks/ds): "
              f"all10={exact_hw['mean_all10']:.4f} (text5={exact_hw['mean_text5']:.4f}, bin5={exact_hw['mean_bin5']:.4f}) bpb | "
              f"soft->HW gap={gap:+.4f} bpb!", flush=True)
        for st in exact_hw["layer_sram_stats"]:
            print(f"    L{st['layer']}: SRAM hit_rate={st['hit_rate_pct']:5.1f}% | buckets_used={st['avg_buckets_of_1024']:5.1f}/1024", flush=True)
        for k, v in exact_hw["datasets"].items():
            print(f"    {k:20s}: {v:.4f} bpb", flush=True)

        all_res[label] = {
            "config": cfg,
            "n_params": n_params,
            "train_sec": round(time.perf_counter() - t0, 1),
            "soft_4blk_all10": soft_check["mean_all10"],
            "exact_sram_4blk_all10": exact_hw_4b["mean_all10"],
            "soft_to_hw_gap_bpb": round(gap, 4),
            "exact_sram_16blk": exact_hw,
        }
        (RESULTS_DIR / "binary_key_hashformer_results.json").write_text(
            json.dumps({"elapsed_sec": round(time.perf_counter() - t_all, 1), "models": all_res}, indent=2)
        )
        del model
        torch.cuda.empty_cache()

    print(f"\nSaved Step 2a Binary-Key HashFormer results -> {RESULTS_DIR / 'binary_key_hashformer_results.json'}", flush=True)


if __name__ == "__main__":
    main()
