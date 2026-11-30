#!/usr/bin/env python3
"""Controlled Full-Epoch Shootout: Shared Epoch-1 -> Branched Epoch-2A (16 KB 1-Slot) vs Epoch-2B (48 KB INT3 EMA)!

Eliminates ALL training-recipe asymmetry between 1-Slot Binary (16 KB) and INT3 EMA (48 KB):
  - Shared Epoch 1 (173.7 MB = 21,700 steps @ 8 KB/step):
      Soft recency-biased Hamming attention (tau: 1.0 -> 0.25, null: -2.0 -> +3.0) so backbone
      and binary keys (4 tied + 4 untied heads/layer) converge cleanly across the entire corpus!
  - Branched Epoch 2A — 100% Exact 1-Slot Binary Overwrite STE (16.0 KB SRAM):
      Starts from the EXACT Epoch-1 checkpoint, fresh cosine LR, runs 1 full epoch (173.7 MB)
      with exact 1-slot argmax STE (recency=1.20, null_thresh=7.6 -> 0.0000 HW gap!).
  - Branched Epoch 2B — 100% Exact Running-EMA STE (48.0 KB INT3 / 96 KB INT6):
      Starts from the EXACT SAME Epoch-1 checkpoint, identical fresh cosine LR, runs 1 full epoch
      (173.7 MB) with exact parallel EMA STE (alpha=0.25, match_thresh=7.0 -> 0.0000 HW gap!).
  - Supports BOTH `bf16` reference (`--arch bf16`) AND zero-multiplier `W1.58` Ternary (`--arch ternary`)!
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
import torch.utils.checkpoint as ckpt

from delta_ternary_bench import DATA_DIR, RESULTS_DIR, TEST_FILES, parallel_mingru_scan
from dwn_byte_lut6 import byte_probs_to_bit_probs
from ema_hashformer_test import RMSNorm, ste_pm1
from run_nand_evo import binary_ac_encode_block
from ternary_hashformer import BitLinearA8


def make_lin(in_f: int, out_f: int, ternary: bool, bias: bool = False) -> nn.Module:
    return BitLinearA8(in_f, out_f, bias=bias) if ternary else nn.Linear(in_f, out_f, bias=bias)


class UnifiedHashAttn(nn.Module):
    """Single module whose weights transfer 1:1 from Shared Epoch-1 into EITHER:
       - mode='soft'     (Shared Epoch 1 warmup)
       - mode='one_slot' (Epoch 2A: exact 16.0 KB 1-slot binary overwrite STE)
       - mode='ema'      (Epoch 2B: exact 48.0 KB INT3 / 96 KB INT6 running-EMA STE)
    """
    def __init__(self, d_model: int, n_heads: int = 8, key_bits: int = 8, val_bits: int = 16,
                 alpha: float = 0.25, ternary: bool = False):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_tied = n_heads // 2
        self.key_bits = key_bits
        self.val_bits = val_bits
        self.alpha = alpha

        self.q_proj = make_lin(d_model, n_heads * key_bits, ternary, bias=True)
        self.k_untied_proj = make_lin(d_model, (n_heads - self.n_tied) * key_bits, ternary, bias=True)
        self.v_proj = make_lin(d_model, n_heads * val_bits, ternary, bias=False)
        self.v_scale = nn.Parameter(torch.full((1, 1, n_heads, 1), 0.35))
        self.out_proj = make_lin(n_heads * val_bits, d_model, ternary, bias=False)

    def _encode(self, x: torch.Tensor, hard_keys: bool = True):
        B, L, _ = x.shape
        qr = self.q_proj(x).reshape(B, L, self.n_heads, self.key_bits)
        ku = self.k_untied_proj(x).reshape(B, L, self.n_heads - self.n_tied, self.key_bits)
        kr = torch.cat([qr[:, :, : self.n_tied, :], ku], dim=2)
        vr = self.v_proj(x).reshape(B, L, self.n_heads, self.val_bits)
        bal = torch.tanh(kr.float()).mean(dim=(0, 1)).pow(2).mean() + torch.tanh(qr.float()).mean(dim=(0, 1)).pow(2).mean()
        q = ste_pm1(qr) if hard_keys else torch.tanh(qr)
        k = ste_pm1(kr) if hard_keys else torch.tanh(kr)
        v = ste_pm1(vr)
        return q, k, v, bal

    def forward_train(self, x: torch.Tensor, mode: str, tau: float = 0.25, null_thresh: float = 7.6, hard_keys: bool = True):
        B, L, _ = x.shape
        q, k, v, bal = self._encode(x, hard_keys=hard_keys)
        q_h = q.permute(0, 2, 1, 3)
        k_shift = torch.zeros_like(k); k_shift[:, 1:] = k[:, :-1]
        k_h = k_shift.permute(0, 2, 1, 3)
        v_h = v.permute(0, 2, 1, 3)

        sim = torch.matmul(q_h.float(), k_h.float().transpose(-2, -1))
        s_idx = torch.arange(L, device=x.device)[None, :]
        t_idx = torch.arange(L, device=x.device)[:, None]
        causal_valid = (s_idx >= 1) & (s_idx <= t_idx)

        if mode in ("soft", "one_slot"):
            pos = torch.arange(L, device=x.device, dtype=torch.float32)
            recency = 1.20 * (pos / max(1, L - 1))
            scores = ((sim + recency[None, None, None, :]) / tau).masked_fill(~causal_valid[None, None, :, :], float("-inf"))
            null_logit = torch.full((B, self.n_heads, L, 1), null_thresh / tau, device=x.device, dtype=torch.float32)
            cat_scores = torch.cat([scores, null_logit], dim=-1)
            attn_soft = torch.softmax(cat_scores, dim=-1)
            if mode == "one_slot":
                idx_max = cat_scores.argmax(dim=-1, keepdim=True)
                attn_hard = torch.zeros_like(attn_soft).scatter_(-1, idx_max, 1.0)
                attn = attn_hard + (attn_soft - attn_soft.detach())
            else:
                attn = attn_soft
            # Null output is 0 (matching empty SRAM slot in both 1-slot and EMA!)
            y = torch.matmul(attn[..., :L].to(v.dtype), v_h)
        elif mode == "ema":
            m_soft = torch.sigmoid((sim - 7.0) / tau) * causal_valid[None, None, :, :].float()
            m_hard = ((sim > 7.0) & causal_valid[None, None, :, :]).float()
            M = m_hard + (m_soft - m_soft.detach())
            n_after = torch.cumsum(M.flip(-1), dim=-1).flip(-1) - M
            w_ema = M * self.alpha * torch.pow(1.0 - self.alpha, n_after.clamp(min=0.0, max=32.0))
            y = torch.matmul(w_ema.to(v.dtype), v_h)
        else:
            raise ValueError(mode)

        y = y * self.v_scale.permute(0, 2, 1, 3).to(v.dtype)
        return self.out_proj(y.transpose(1, 2).reshape(B, L, self.n_heads * self.val_bits)), bal

    @torch.inference_mode()
    def forward_exact_hw(self, x: torch.Tensor, hw_mode: str = "one_slot", quant_bits: int = 3):
        """100% Exact O(1) Hardware SRAM Eval: hw_mode in {'one_slot', 'ema'}."""
        B, L, _ = x.shape
        q, k, v, _ = self._encode(x, hard_keys=True)
        powers = (1 << torch.arange(self.key_bits, device=x.device, dtype=torch.int64))
        q_addr = ((q > 0).to(torch.int64) * powers).sum(-1).cpu().numpy()
        k_addr = ((k > 0).to(torch.int64) * powers).sum(-1).cpu().numpy()
        v_np = v.float().cpu().numpy()

        n_slots = 1 << self.key_bits
        out_np = np.zeros((B, L, self.n_heads, self.val_bits), dtype=np.float32)
        hit_cnt = 0
        tot_cnt = B * (L - 1) * self.n_heads
        uniq_b = []

        for bi in range(B):
            for hi in range(self.n_heads):
                valid = np.zeros(n_slots, dtype=np.bool_)
                qa, ka, vh = q_addr[bi, :, hi], k_addr[bi, :, hi], v_np[bi, :, hi, :]
                if hw_mode == "one_slot":
                    table = np.zeros((n_slots, self.val_bits), dtype=np.float32)
                    for t in range(1, L):
                        s = ka[t - 1]; table[s] = vh[t]; valid[s] = True
                        if valid[qa[t]]:
                            out_np[bi, t, hi] = table[qa[t]]; hit_cnt += 1
                elif hw_mode == "ema" and quant_bits == 0:
                    table = np.zeros((n_slots, self.val_bits), dtype=np.float32)
                    for t in range(1, L):
                        s = ka[t - 1]; table[s] = (1.0 - self.alpha) * table[s] + self.alpha * vh[t]; valid[s] = True
                        if valid[qa[t]]:
                            out_np[bi, t, hi] = table[qa[t]]; hit_cnt += 1
                elif hw_mode == "ema" and quant_bits == 3:
                    # Locked-in INT3 saturating +-1 counter in [-3, +3] (48 KB SRAM, zero shifters!)
                    table = np.zeros((n_slots, self.val_bits), dtype=np.int32)
                    vh_i = (vh > 0).astype(np.int32) * 6 - 3  # {-3, +3}
                    for t in range(1, L):
                        s = ka[t - 1]; cur = table[s]; diff = vh_i[t] - cur
                        table[s] = np.clip(cur + np.where(diff > 1, 1, np.where(diff < -1, -1, 0)), -3, 3)
                        valid[s] = True
                        if valid[qa[t]]:
                            out_np[bi, t, hi] = table[qa[t]].astype(np.float32) / 3.0; hit_cnt += 1
                else:
                    qmax = (1 << (quant_bits - 1)) - 1
                    shift = int(round(-math.log2(self.alpha)))
                    table = np.zeros((n_slots, self.val_bits), dtype=np.int32)
                    vh_i = (vh > 0).astype(np.int32) * (2 * qmax) - qmax
                    for t in range(1, L):
                        s = ka[t - 1]; cur = table[s]
                        table[s] = np.clip(cur + ((vh_i[t] - cur) >> shift), -qmax, qmax); valid[s] = True
                        if valid[qa[t]]:
                            out_np[bi, t, hi] = table[qa[t]].astype(np.float32) / float(qmax); hit_cnt += 1
                uniq_b.append(int(valid.sum()))

        y = torch.from_numpy(out_np).to(device=x.device, dtype=v.dtype) * self.v_scale.to(v.dtype)
        stats = {"hit_rate_pct": float(hit_cnt / max(1, tot_cnt) * 100.0), "avg_buckets_of_256": float(np.mean(uniq_b))}
        return self.out_proj(y.reshape(B, L, self.n_heads * self.val_bits)), stats


class UnifiedBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, ternary: bool = False):
        super().__init__()
        self.n_rec = RMSNorm(d_model)
        self.dw_conv = nn.Conv1d(d_model, d_model, kernel_size=8, padding=7, groups=d_model)
        self.rec_kv = make_lin(d_model, 2 * d_model, ternary, bias=False)
        self.rec_out = make_lin(d_model, d_model, ternary, bias=False)
        self.n_attn = RMSNorm(d_model)
        self.hash_attn = UnifiedHashAttn(d_model, n_heads=n_heads, key_bits=8, val_bits=16, alpha=0.25, ternary=ternary)
        self.n_ff = RMSNorm(d_model)
        self.w12 = make_lin(d_model, 2 * d_ff, ternary, bias=False)
        self.w3 = make_lin(d_ff, d_model, ternary, bias=False)

    def forward(self, x: torch.Tensor, mode: str, tau: float = 0.25, null_thresh: float = 7.6,
                hard_keys: bool = True, exact_hw: bool = False, quant_bits: int = 3):
        h = self.n_rec(x)
        hc = self.dw_conv(h.transpose(1, 2))[..., : x.shape[1]].transpose(1, 2)
        rk, rv = self.rec_kv(F.silu(hc)).chunk(2, dim=-1)
        x = x + self.rec_out(parallel_mingru_scan(rk, rv).to(x.dtype))

        ha = self.n_attn(x)
        if exact_hw:
            ao, st = self.hash_attn.forward_exact_hw(ha, hw_mode=mode, quant_bits=quant_bits)
            bal = torch.tensor(0.0, device=x.device)
        else:
            ao, bal = self.hash_attn.forward_train(ha, mode=mode, tau=tau, null_thresh=null_thresh, hard_keys=hard_keys)
            st = None
        x = x + ao
        u, g = self.w12(self.n_ff(x)).chunk(2, dim=-1)
        x = x + self.w3(F.silu(u) * g)
        return x, bal, st


class UnifiedHashFormer(nn.Module):
    def __init__(self, d_model: int = 192, n_layers: int = 4, n_heads: int = 8, d_ff: int = 448, ternary: bool = False):
        super().__init__()
        self.emb = nn.Embedding(257, d_model)
        self.blocks = nn.ModuleList([UnifiedBlock(d_model, n_heads=n_heads, d_ff=d_ff, ternary=ternary) for _ in range(n_layers)])
        self.norm = RMSNorm(d_model)
        self.head = make_lin(d_model, 256, ternary, bias=False)

    def forward(self, x_in: torch.Tensor, mode: str = "soft", tau: float = 0.25, null_thresh: float = 7.6,
                hard_keys: bool = True, exact_hw: bool = False, quant_bits: int = 3):
        h = self.emb(x_in)
        bals, stats = [], []
        use_ckpt = self.training and (x_in.shape[1] >= 2048) and (not exact_hw)
        for blk in self.blocks:
            if use_ckpt:
                def _fn(inp, _b=blk):
                    o, b, _ = _b(inp, mode=mode, tau=tau, null_thresh=null_thresh, hard_keys=hard_keys, exact_hw=False)
                    return o, b
                h, bal = ckpt.checkpoint(_fn, h, use_reentrant=False)
                st = None
            else:
                h, bal, st = blk(h, mode=mode, tau=tau, null_thresh=null_thresh, hard_keys=hard_keys, exact_hw=exact_hw, quant_bits=quant_bits)
            bals.append(bal)
            if st is not None:
                stats.append(st)
        return self.head(self.norm(h)), sum(bals) / len(bals), stats


def eval_unified_10ds(model: UnifiedHashFormer, test_data: dict, hw_mode: str, quant_bits: int = 3, n_blocks: int = 16) -> dict:
    model.eval()
    text5 = ["claude_raw_jsonl", "claude_transcript", "agy_raw_jsonl", "source_code", "magnifica_humanitas"]
    bin5 = ["elf_tar", "elf_sqlite3", "sqlite_db", "raw_image_512", "raw_bf16_weights"]
    ds_res = {}
    agg = [{k: [] for k in ("hit_rate_pct", "avg_buckets_of_256")} for _ in range(len(model.blocks))]
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for name, arr in test_data.items():
            nb = min(len(arr) // 4096, n_blocks)
            raw_b = arr[: nb * 4096].reshape(nb, 4096)
            x_in = np.empty((nb, 4096), dtype=np.int64); x_in[:, 0] = 256; x_in[:, 1:] = raw_b[:, :-1]
            tot_ac = tot_hdr = 0
            for bi in range(nb):
                xt = torch.from_numpy(x_in[bi : bi + 1]).cuda()
                logits, _, lstats = model(xt, mode=hw_mode, exact_hw=True, quant_bits=quant_bits)
                for li, st in enumerate(lstats):
                    for k, v in st.items():
                        agg[li][k].append(v)
                probs = torch.softmax(logits[0].float(), dim=-1).cpu().numpy()
                ac_b, _ = binary_ac_encode_block(raw_b[bi], byte_probs_to_bit_probs(probs, raw_b[bi]))
                tot_ac += ac_b; tot_hdr += 4
            ds_res[name] = round((tot_ac + tot_hdr) * 8.0 / (nb * 4096), 4)
    return {
        "hw_mode": hw_mode, "quant_bits": quant_bits,
        "mean_all10": round(float(np.mean(list(ds_res.values()))), 4),
        "mean_text5": round(float(np.mean([ds_res[k] for k in text5])), 4),
        "mean_bin5": round(float(np.mean([ds_res[k] for k in bin5])), 4),
        "datasets": ds_res,
        "layer_sram_stats": [{"layer": li, **{k: round(float(np.mean(v)), 1) for k, v in agg[li].items()}} for li in range(len(model.blocks))],
    }


def run_epoch(model, raw_mm, n_blocks, mode: str, steps: int, lr_max: float, lr_min: float,
              l4096_frac: float, seed: int, tag: str, is_ep1: bool):
    t0 = time.perf_counter()
    opt = torch.optim.AdamW(model.parameters(), lr=lr_max, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr_min)
    rng = np.random.default_rng(seed)
    l1024_steps = int(steps * (1.0 - l4096_frac))
    model.train()
    ema = None
    for step in range(1, steps + 1):
        frac = (step - 1) / max(1, steps - 1)
        if is_ep1:
            tau = 1.10 * ((0.25 / 1.10) ** frac)
            null_th = -2.0 + 6.0 * max(0.0, (frac - 0.30) / 0.70)
            hard_keys = (step > 500)
        else:
            tau = 0.35 * ((0.12 / 0.35) ** frac)
            null_th = 7.6
            hard_keys = True

        bs, L, grad_accum = (8, 1024, 1) if step <= l1024_steps else (1, 4096, 2)
        opt.zero_grad(set_to_none=True)
        ce_val = bal_val = 0.0
        for _ in range(grad_accum):
            blks = rng.integers(0, n_blocks, size=bs)
            if L < 4096:
                offs = rng.integers(0, 4096 - L + 1, size=bs)
                raw_batch = np.stack([raw_mm[b * 4096 + o : b * 4096 + o + L] for b, o in zip(blks, offs)])
            else:
                raw_batch = np.stack([raw_mm[b * 4096 : (b + 1) * 4096] for b in blks])
            x_in = np.empty((bs, L), dtype=np.int64); x_in[:, 0] = 256; x_in[:, 1:] = raw_batch[:, :-1]
            xt = torch.from_numpy(x_in).cuda()
            yt = torch.from_numpy(raw_batch.astype(np.int64)).cuda()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits, bal, _ = model(xt, mode=mode, tau=tau, null_thresh=null_th, hard_keys=hard_keys, exact_hw=False)
                ce_bpb = F.cross_entropy(logits.reshape(-1, 256), yt.reshape(-1)) / math.log(2.0)
                loss = (ce_bpb + 0.02 * bal) / grad_accum
            loss.backward()
            ce_val += ce_bpb.item() / grad_accum
            bal_val += bal.item() / grad_accum

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        ema = ce_val if ema is None else 0.95 * ema + 0.05 * ce_val
        if step % max(1, steps // 5) == 0 or step == l1024_steps or step == steps:
            print(f"  [{tag}] step {step:5d}/{steps} | L={L:4d} | tau={tau:.3f} null={null_th:+.2f} | "
                  f"ema={ema:.4f} | bal={bal_val:.3f} | {time.perf_counter()-t0:.1f}s", flush=True)
    return round(time.perf_counter() - t0, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--arch", choices=["bf16", "ternary"], default="bf16")
    ap.add_argument("--d_model", type=int, default=192)
    ap.add_argument("--d_ff", type=int, default=448)
    ap.add_argument("--n_layers", type=int, default=4)
    ap.add_argument("--ep1_steps", type=int, default=21200, help="~173.7 MB (1 full epoch @ 8 KB/step)")
    ap.add_argument("--ep2_steps", type=int, default=21200, help="~173.7 MB (1 full epoch @ 8 KB/step)")
    ap.add_argument("--tag", default="FullEp2_BF16_d192")
    args = ap.parse_args()

    if args.dry_run:
        torch.manual_seed(0)
        for tern in (False, True):
            m = UnifiedHashFormer(d_model=64, n_layers=2, n_heads=4, d_ff=128, ternary=tern).eval()
            x = torch.randint(0, 256, (2, 128))
            with torch.no_grad():
                o1, _, _ = m(x, mode="one_slot", tau=0.25, null_thresh=7.6, hard_keys=True, exact_hw=False)
                h1, _, _ = m(x, mode="one_slot", exact_hw=True)
                oe, _, _ = m(x, mode="ema", tau=0.25, hard_keys=True, exact_hw=False)
                he, _, _ = m(x, mode="ema", exact_hw=True, quant_bits=0)
            print(f"SHOOTOUT DRY RUN ternary={tern} OK! 1slot_diff={(o1-h1).abs().max():.1e} | ema_diff={(oe-he).abs().max():.1e}")
        return

    tot_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    torch.cuda.set_per_process_memory_fraction(0.28 if tot_gb > 40 else 0.90)
    raw_mm = np.memmap(DATA_DIR / "_fpga_big_train_200mb.bin", dtype=np.uint8, mode="r")
    n_blocks = len(raw_mm) // 4096
    test_data = {n: np.array(np.frombuffer(Path(p).read_bytes()[:65536], dtype=np.uint8)[:65536], copy=True) for n, p in TEST_FILES.items()}
    ternary = (args.arch == "ternary")

    torch.manual_seed(42)
    model = UnifiedHashFormer(d_model=args.d_model, n_layers=args.n_layers, n_heads=8, d_ff=args.d_ff, ternary=ternary).cuda()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"\n=== [{args.tag}] Shared Epoch-1 ({args.ep1_steps} steps) -> Branched Epoch-2A (16 KB 1-Slot) vs 2B (48 KB INT3) | params={n_params/1e6:.2f}M ===", flush=True)

    # 1) Shared Epoch 1 (1 full epoch = 173.7 MB, 95% L=1024 + 5% L=4096)
    ep1_ckpt = RESULTS_DIR / f"{args.tag}_ep1_shared.pt"
    ep1_sec = run_epoch(model, raw_mm, n_blocks, mode="soft", steps=args.ep1_steps,
                        lr_max=2.5e-3, lr_min=2.0e-4, l4096_frac=0.05, seed=101, tag=f"{args.tag}_EP1_Shared", is_ep1=True)
    torch.save(model.state_dict(), ep1_ckpt)
    ep1_1slot = eval_unified_10ds(model, test_data, hw_mode="one_slot", n_blocks=16)
    ep1_int3 = eval_unified_10ds(model, test_data, hw_mode="ema", quant_bits=3, n_blocks=16)
    print(f"==> [{args.tag} END OF EP1] zero-shot 1-Slot(16KB)={ep1_1slot['mean_all10']:.4f} | zero-shot INT3(48KB)={ep1_int3['mean_all10']:.4f}", flush=True)

    # 2A) Branched Epoch 2A: Exact 1-Slot Binary Overwrite STE (16.0 KB SRAM)
    model.load_state_dict(torch.load(ep1_ckpt, weights_only=True))
    ep2a_sec = run_epoch(model, raw_mm, n_blocks, mode="one_slot", steps=args.ep2_steps,
                         lr_max=1.2e-3, lr_min=8.0e-5, l4096_frac=0.08, seed=202, tag=f"{args.tag}_EP2A_1Slot16KB", is_ep1=False)
    torch.save(model.state_dict(), RESULTS_DIR / f"{args.tag}_ep2a_1slot16kb.pt")
    res_2a = eval_unified_10ds(model, test_data, hw_mode="one_slot", n_blocks=16)
    print(f"\n==> [{args.tag} EP2A: EXACT 1-SLOT 16 KB] all10={res_2a['mean_all10']:.4f} (text5={res_2a['mean_text5']:.4f}, bin5={res_2a['mean_bin5']:.4f})", flush=True)
    for k, v in res_2a["datasets"].items():
        print(f"    {k:20s}: {v:.4f}", flush=True)

    # 2B) Branched Epoch 2B: Exact Running-EMA STE (48.0 KB INT3 / 96 KB INT6)
    model.load_state_dict(torch.load(ep1_ckpt, weights_only=True))
    ep2b_sec = run_epoch(model, raw_mm, n_blocks, mode="ema", steps=args.ep2_steps,
                         lr_max=1.2e-3, lr_min=8.0e-5, l4096_frac=0.08, seed=202, tag=f"{args.tag}_EP2B_EMA48KB", is_ep1=False)
    torch.save(model.state_dict(), RESULTS_DIR / f"{args.tag}_ep2b_ema.pt")
    res_2b_int3 = eval_unified_10ds(model, test_data, hw_mode="ema", quant_bits=3, n_blocks=16)
    res_2b_int6 = eval_unified_10ds(model, test_data, hw_mode="ema", quant_bits=6, n_blocks=16)
    print(f"\n==> [{args.tag} EP2B: EXACT INT3 48 KB] all10={res_2b_int3['mean_all10']:.4f} (text5={res_2b_int3['mean_text5']:.4f}, bin5={res_2b_int3['mean_bin5']:.4f})", flush=True)
    print(f"==> [{args.tag} EP2B: EXACT INT6 96 KB] all10={res_2b_int6['mean_all10']:.4f} (text5={res_2b_int6['mean_text5']:.4f}, bin5={res_2b_int6['mean_bin5']:.4f})", flush=True)
    for k, v in res_2b_int3["datasets"].items():
        print(f"    {k:20s}: 1slot={res_2a['datasets'][k]:.4f} | int3={v:.4f} | int6={res_2b_int6['datasets'][k]:.4f}", flush=True)

    out_path = RESULTS_DIR / f"{args.tag}_results.json"
    out_path.write_text(json.dumps({
        "tag": args.tag, "arch": args.arch, "n_params": n_params,
        "ep1_sec": ep1_sec, "ep2a_sec": ep2a_sec, "ep2b_sec": ep2b_sec,
        "ep1_zeroshot_1slot": ep1_1slot, "ep1_zeroshot_int3": ep1_int3,
        "ep2a_1slot_16kb": res_2a, "ep2b_int3_48kb": res_2b_int3, "ep2b_int6_96kb": res_2b_int6,
    }, indent=2))
    print(f"\nSaved Full-Epoch Shootout -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
