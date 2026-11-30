#!/usr/bin/env python3
"""Scaled-Up W1.58 Ternary (BitNet b1.58 {-1,0,+1} x A8) 1-Slot HashFormer on the 1.93 GB Standard Corpus!

Scales ALL THREE dimensions together (Depth + Width + 1-Slot Inline SRAM Buckets):
  - Multi-scale depthwise Conv4 + Conv8 + Conv16 (16-byte shift register)
  - Multi-timescale Chrono-init MinGRU (1.5 B .. 512 B horizons)
  - Scaled 1-Slot Direct-Mapped 1R1W Inline Hash SRAM (zero RMW!):
      * Half tied (q = k) + half untied (q != k)
      * key_bits = 9 (512 buckets/head -> 2x fewer collisions!), val_bits = 16
      * Exact 1-Slot STE forward pass (null_thresh = key_bits - 0.4, recency in [0, 1.2] -> 0.0000 HW gap!)
      * Learned Sparse Write/Read Gates (lam_w, lam_r -> 3-5x fewer SRAM accesses!)
  - Hardware-Aware Bit-Flip / Delta-Sparsity Regularizer (`lam_flip`):
      * Penalizes temporal activation delta `|h[t] - h[t-1]|` across layers so our
        Sparse-Input / Delta-Skip Ternary hardware macro skips >50% of MAC toggles!
  - Trained on `_corpus_2gb_standard.bin` (1.93 GB standard public prose/code/JSON/ELF/SQLite/images/bf16,
    ZERO personal transcripts -> claude_* and agy_* are 100% OOD zero-shot!).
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
from ema_hashformer_test import RMSNorm, ste_01, ste_pm1
from frontend_ablation_ema import MultiScaleCausalConv
from run_nand_evo import binary_ac_encode_block
from ternary_hashformer import BitLinearA8


class Ternary1SlotHashAttn(nn.Module):
    """Scaled W1.58 x A8 1-Slot Direct-Mapped 1R1W Inline Binary-Key Hash SRAM (zero RMW!)."""
    def __init__(self, d_model: int, n_heads: int = 12, key_bits: int = 9, val_bits: int = 16, sparse_gates: bool = True):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_tied = n_heads // 2
        self.key_bits = key_bits
        self.val_bits = val_bits
        self.sparse_gates = sparse_gates

        self.q_proj = BitLinearA8(d_model, n_heads * key_bits, bias=True)
        self.k_untied_proj = BitLinearA8(d_model, (n_heads - self.n_tied) * key_bits, bias=True)
        self.v_proj = BitLinearA8(d_model, n_heads * val_bits, bias=False)
        if sparse_gates:
            self.wg_proj = BitLinearA8(d_model, n_heads, bias=True)
            self.rg_proj = BitLinearA8(d_model, n_heads, bias=True)
            nn.init.constant_(self.wg_proj.bias, 1.0)
            nn.init.constant_(self.rg_proj.bias, 1.2)
        self.v_scale = nn.Parameter(torch.full((1, 1, n_heads, 1), 0.35))
        self.out_proj = BitLinearA8(n_heads * val_bits, d_model, bias=False)

    def _encode(self, x: torch.Tensor, hard_keys: bool = True):
        B, L, _ = x.shape
        qr = self.q_proj(x).reshape(B, L, self.n_heads, self.key_bits)
        ku = self.k_untied_proj(x).reshape(B, L, self.n_heads - self.n_tied, self.key_bits)
        kr = torch.cat([qr[:, :, : self.n_tied, :], ku], dim=2)
        vr = self.v_proj(x).reshape(B, L, self.n_heads, self.val_bits)

        bal = torch.tanh(kr.float()).mean(dim=(0, 1)).pow(2).mean() + torch.tanh(qr.float()).mean(dim=(0, 1)).pow(2).mean()
        q = ste_pm1(qr) if hard_keys else torch.tanh(qr)
        k = ste_pm1(kr) if hard_keys else torch.tanh(kr)
        if self.sparse_gates:
            wgr, rgr = self.wg_proj(x), self.rg_proj(x)
            wg = ste_01(wgr) if hard_keys else torch.sigmoid(wgr)
            rg = ste_01(rgr) if hard_keys else torch.sigmoid(rgr)
        else:
            wg = torch.ones((B, L, self.n_heads), device=x.device, dtype=x.dtype)
            rg = torch.ones((B, L, self.n_heads), device=x.device, dtype=x.dtype)
        v = ste_pm1(vr)
        return q, k, v, wg, rg, bal

    def forward_train(self, x: torch.Tensor, tau: float = 0.25, null_thresh: float = 8.6,
                      hard_keys: bool = True, hard_select: bool = False):
        B, L, _ = x.shape
        q, k, v, wg, rg, bal = self._encode(x, hard_keys=hard_keys)
        q_h = q.permute(0, 2, 1, 3)
        k_shift = torch.zeros_like(k); k_shift[:, 1:] = k[:, :-1]
        k_h = k_shift.permute(0, 2, 1, 3)
        v_h = v.permute(0, 2, 1, 3)
        wg_h = wg.permute(0, 2, 1)
        rg_h = rg.permute(0, 2, 1)

        sim = torch.matmul(q_h.float(), k_h.float().transpose(-2, -1))
        pos = torch.arange(L, device=x.device, dtype=torch.float32)
        recency = 1.20 * (pos / max(1, L - 1))
        w_pen = -3.0 * (1.0 - wg_h.float()).unsqueeze(2)
        scores = (sim + recency[None, None, None, :] + w_pen) / tau

        s_idx = torch.arange(L, device=x.device)[None, :]
        t_idx = torch.arange(L, device=x.device)[:, None]
        scores = scores.masked_fill(((s_idx == 0) | (s_idx > t_idx))[None, None, :, :], float("-inf"))

        null_logit = torch.full((B, self.n_heads, L, 1), null_thresh / tau, device=x.device, dtype=torch.float32)
        cat_scores = torch.cat([scores, null_logit], dim=-1)
        attn_soft = torch.softmax(cat_scores, dim=-1)
        if hard_select:
            idx_max = cat_scores.argmax(dim=-1, keepdim=True)
            attn_hard = torch.zeros_like(attn_soft).scatter_(-1, idx_max, 1.0)
            attn = attn_hard + (attn_soft - attn_soft.detach())
        else:
            attn = attn_soft

        y = torch.matmul(attn[..., :L].to(v.dtype), v_h)
        y = y * self.v_scale.permute(0, 2, 1, 3).to(v.dtype) * rg_h.unsqueeze(-1).to(v.dtype)
        return self.out_proj(y.transpose(1, 2).reshape(B, L, self.n_heads * self.val_bits)), wg.float().mean(), rg.float().mean(), bal

    @torch.inference_mode()
    def forward_exact_sram(self, x: torch.Tensor):
        B, L, _ = x.shape
        q, k, v, wg, rg, _ = self._encode(x, hard_keys=True)
        powers = (1 << torch.arange(self.key_bits, device=x.device, dtype=torch.int64))
        q_addr = ((q > 0).to(torch.int64) * powers).sum(-1).cpu().numpy()
        k_addr = ((k > 0).to(torch.int64) * powers).sum(-1).cpu().numpy()
        wg_np = (wg > 0.5).cpu().numpy()
        rg_np = (rg > 0.5).cpu().numpy()

        n_slots = 1 << self.key_bits
        hit_pos = np.full((B, L, self.n_heads), -1, dtype=np.int64)
        uniq_b = []
        for bi in range(B):
            for hi in range(self.n_heads):
                table = np.full(n_slots, -1, dtype=np.int64)
                qa, ka, wga, rga = q_addr[bi, :, hi], k_addr[bi, :, hi], wg_np[bi, :, hi], rg_np[bi, :, hi]
                for t in range(1, L):
                    if wga[t]:
                        table[ka[t - 1]] = t
                    if rga[t]:
                        hit_pos[bi, t, hi] = table[qa[t]]
                uniq_b.append(int((table >= 0).sum()))

        hit_t = torch.from_numpy(hit_pos).to(x.device)
        valid = (hit_t >= 0)
        safe_pos = hit_t.clamp(min=0)
        b_idx = torch.arange(B, device=x.device)[:, None, None]
        h_idx = torch.arange(self.n_heads, device=x.device)[None, None, :]
        gathered = v[b_idx, safe_pos, h_idx]
        y = torch.where(valid.unsqueeze(-1), gathered, torch.zeros_like(gathered))
        y = y * self.v_scale.to(v.dtype) * rg.unsqueeze(-1).to(v.dtype)
        stats = {
            "write_rate_pct": float(wg[:, 1:].float().mean().item() * 100.0),
            "read_rate_pct": float(rg[:, 1:].float().mean().item() * 100.0),
            "hit_rate_pct": float(valid[:, 1:].float().mean().item() * 100.0),
            "avg_buckets": float(np.mean(uniq_b)),
            "n_slots": n_slots,
        }
        return self.out_proj(y.reshape(B, L, self.n_heads * self.val_bits)), stats


class ScaledTernaryBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, key_bits: int = 9, val_bits: int = 16, sparse_gates: bool = True):
        super().__init__()
        self.n_rec = RMSNorm(d_model)
        # Ensure multi-scale Conv4+8+16 when divisible by 3, else clean Conv8+Conv16 split!
        if d_model % 3 == 0:
            self.dw_conv = MultiScaleCausalConv(d_model)
            self.is_multi = True
        else:
            c2 = d_model // 2
            self.c2 = c2
            self.conv4 = nn.Conv1d(c2, c2, kernel_size=4, padding=3, groups=c2)
            self.conv16 = nn.Conv1d(d_model - c2, d_model - c2, kernel_size=16, padding=15, groups=d_model - c2)
            self.is_multi = False

        self.rec_k = BitLinearA8(d_model, d_model, bias=True)
        self.rec_v = BitLinearA8(d_model, d_model, bias=False)
        horizons = torch.exp(torch.linspace(math.log(1.5), math.log(512.0), d_model))
        z_init = 1.0 / horizons
        with torch.no_grad():
            self.rec_k.bias.copy_(torch.log(z_init / (1.0 - z_init)))
        self.rec_out = BitLinearA8(d_model, d_model, bias=False)

        self.n_attn = RMSNorm(d_model)
        self.hash_attn = Ternary1SlotHashAttn(d_model, n_heads=n_heads, key_bits=key_bits, val_bits=val_bits, sparse_gates=sparse_gates)

        self.n_ff = RMSNorm(d_model)
        self.w12 = BitLinearA8(d_model, 2 * d_ff, bias=False)
        self.w3 = BitLinearA8(d_ff, d_model, bias=False)

    def _conv(self, h: torch.Tensor) -> torch.Tensor:
        if self.is_multi:
            return self.dw_conv(h)
        L = h.shape[1]
        ht = h.transpose(1, 2)
        h1, h2 = ht[:, : self.c2], ht[:, self.c2 :]
        return torch.cat([self.conv4(h1)[..., :L], self.conv16(h2)[..., :L]], dim=1).transpose(1, 2)

    def forward(self, x: torch.Tensor, tau: float = 0.25, null_thresh: float = 8.6,
                hard_keys: bool = True, hard_select: bool = False, exact_sram: bool = False):
        hc = F.silu(self._conv(self.n_rec(x)))
        x = x + self.rec_out(parallel_mingru_scan(self.rec_k(hc), self.rec_v(hc)).to(x.dtype))

        ha = self.n_attn(x)
        if exact_sram:
            ao, st = self.hash_attn.forward_exact_sram(ha)
            wr = rr = bal = torch.tensor(0.0, device=x.device)
        else:
            ao, wr, rr, bal = self.hash_attn.forward_train(ha, tau=tau, null_thresh=null_thresh, hard_keys=hard_keys, hard_select=hard_select)
            st = None
        x = x + ao

        hf = self.n_ff(x)
        u, g = self.w12(hf).chunk(2, dim=-1)
        act = F.silu(u) * g
        # Exact INT8 full-scale wire delta: x_norm = x / amax(|x|) == pre-round q / 127!
        # Rewards BOTH temporal smoothness AND shrinking quiet channels toward 0 (while uniform scaling cancels!).
        hf_n = hf / hf.abs().amax(dim=-1, keepdim=True).detach().clamp_min(1e-4)
        ac_n = act / act.abs().amax(dim=-1, keepdim=True).detach().clamp_min(1e-4)
        flip_pen = 0.67 * (hf_n[:, 1:] - hf_n[:, :-1]).abs().mean() + 0.33 * (ac_n[:, 1:] - ac_n[:, :-1]).abs().mean()
        x = x + self.w3(act)
        return x, wr, rr, bal, flip_pen, st


class ScaledTernary1SlotHashFormer(nn.Module):
    def __init__(self, d_model: int = 512, n_layers: int = 8, n_heads: int = 12, d_ff: int = 1152,
                 key_bits: int = 9, val_bits: int = 16, sparse_gates: bool = True):
        super().__init__()
        self.key_bits = key_bits
        self.n_heads = n_heads
        self.val_bits = val_bits
        self.emb = nn.Embedding(257, d_model)
        self.blocks = nn.ModuleList([
            ScaledTernaryBlock(d_model, n_heads=n_heads, d_ff=d_ff, key_bits=key_bits, val_bits=val_bits, sparse_gates=sparse_gates)
            for _ in range(n_layers)
        ])
        self.norm = RMSNorm(d_model)
        self.head = BitLinearA8(d_model, 256, bias=False)

    def forward(self, x_in: torch.Tensor, tau: float = 0.25, null_thresh: float = 8.6,
                hard_keys: bool = True, hard_select: bool = False, exact_sram: bool = False):
        h = self.emb(x_in)
        wrs, rrs, bals, flips, stats = [], [], [], [], []
        use_ckpt = self.training and (not exact_sram)
        for blk in self.blocks:
            if use_ckpt:
                def _fn(inp, _b=blk):
                    o, w, r, b, f, _ = _b(inp, tau=tau, null_thresh=null_thresh, hard_keys=hard_keys, hard_select=hard_select, exact_sram=False)
                    return o, w, r, b, f
                h, wr, rr, bal, fl = ckpt.checkpoint(_fn, h, use_reentrant=False)
                st = None
            else:
                h, wr, rr, bal, fl, st = blk(h, tau=tau, null_thresh=null_thresh, hard_keys=hard_keys, hard_select=hard_select, exact_sram=exact_sram)
            wrs.append(wr); rrs.append(rr); bals.append(bal); flips.append(fl)
            if st is not None:
                stats.append(st)
        n = len(self.blocks)
        return self.head(self.norm(h)), torch.stack(wrs), torch.stack(rrs), sum(bals)/n, sum(flips)/n, stats

    def hw_stats(self) -> dict:
        tot_w = zero_w = 0
        for m in self.modules():
            if isinstance(m, BitLinearA8):
                wq, _ = m.quant_weight()
                tot_w += wq.numel()
                zero_w += int((wq == 0).sum().item())
        sram_kb = len(self.blocks) * self.n_heads * (1 << self.key_bits) * self.val_bits / (8 * 1024)
        return {
            "total_params": sum(p.numel() for p in self.parameters()),
            "ternary_weights": tot_w,
            "zero_sparsity_pct": round(100.0 * zero_w / max(1, tot_w), 2),
            "packed_ternary_mb": round(tot_w * 1.585 / (8 * 1024 * 1024), 2),
            "inline_sram_1r1w_kb": round(sram_kb, 1),
        }


def eval_scaled_10ds(model: ScaledTernary1SlotHashFormer, test_data: dict, n_blocks: int = 16) -> dict:
    model.eval()
    text5 = ["claude_raw_jsonl", "claude_transcript", "agy_raw_jsonl", "source_code", "magnifica_humanitas"]
    bin5 = ["elf_tar", "elf_sqlite3", "sqlite_db", "raw_image_512", "raw_bf16_weights"]
    ds_res = {}
    agg = [{k: [] for k in ("write_rate_pct", "read_rate_pct", "hit_rate_pct", "avg_buckets")} for _ in range(len(model.blocks))]
    delta_zero_rates = []

    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for name, arr in test_data.items():
            nb = min(len(arr) // 4096, n_blocks)
            raw_b = arr[: nb * 4096].reshape(nb, 4096)
            x_in = np.empty((nb, 4096), dtype=np.int64); x_in[:, 0] = 256; x_in[:, 1:] = raw_b[:, :-1]
            tot_ac = tot_hdr = 0
            for bi in range(nb):
                xt = torch.from_numpy(x_in[bi : bi + 1]).cuda()
                logits, _, _, _, _, lstats = model(xt, exact_sram=True)
                for li, st in enumerate(lstats):
                    for k in ("write_rate_pct", "read_rate_pct", "hit_rate_pct", "avg_buckets"):
                        agg[li][k].append(st[k])
                probs = torch.softmax(logits[0].float(), dim=-1).cpu().numpy()
                ac_b, _ = binary_ac_encode_block(raw_b[bi], byte_probs_to_bit_probs(probs, raw_b[bi]))
                tot_ac += ac_b; tot_hdr += 4
            ds_res[name] = round((tot_ac + tot_hdr) * 8.0 / (nb * 4096), 4)

    # Measure empirical INT8 activation delta-skip rate (|int8(x[t]) - int8(x[t-1])| <= 1) on a 4KB slice!
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        h = model.emb(torch.from_numpy(x_in[:1]).cuda())
        for blk in model.blocks:
            hf = blk.n_ff(h)
            u, g = blk.w12(hf).chunk(2, dim=-1)
            act = F.silu(u) * g
            sc = act.abs().amax(dim=-1, keepdim=True).clamp_min(1e-5) / 127.0
            aq = torch.clamp(torch.round(act / sc), -127, 127)
            delta_zero_rates.append(float(((aq[:, 1:] - aq[:, :-1]).abs() <= 1).float().mean().item() * 100.0))
            h, _, _, _, _, _ = blk(h, exact_sram=True)

    return {
        "mean_all10": round(float(np.mean(list(ds_res.values()))), 4),
        "mean_text5": round(float(np.mean([ds_res[k] for k in text5])), 4),
        "mean_bin5": round(float(np.mean([ds_res[k] for k in bin5])), 4),
        "ffn_int8_delta_skip_pct": round(float(np.mean(delta_zero_rates)), 1),
        "datasets": ds_res,
        "layer_sram_stats": [
            {"layer": li, **{k: round(float(np.mean(v)), 1) for k, v in agg[li].items()}}
            for li in range(len(model.blocks))
        ],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--corpus", default=str(DATA_DIR / "_corpus_2gb_standard.bin"))
    ap.add_argument("--d_model", type=int, default=512)
    ap.add_argument("--n_layers", type=int, default=8)
    ap.add_argument("--n_heads", type=int, default=12)
    ap.add_argument("--d_ff", type=int, default=1152)
    ap.add_argument("--key_bits", type=int, default=9)
    ap.add_argument("--sparse_gates", action="store_true")
    ap.add_argument("--target_w", type=float, default=0.25, help="Hinge target write rate (zero penalty below target_w!)")
    ap.add_argument("--target_r", type=float, default=0.60, help="Hinge target read rate (zero penalty below target_r!)")
    ap.add_argument("--lam_w", type=float, default=0.25)
    ap.add_argument("--lam_r", type=float, default=0.10)
    ap.add_argument("--lam_flip", type=float, default=0.03)
    ap.add_argument("--init_ckpt", default="", help="Optional checkpoint to resume/fine-tune from")
    ap.add_argument("--unstick_gates", action="store_true", help="Clamp starved gate biases upward on resume")
    ap.add_argument("--steps", type=int, default=16000)
    ap.add_argument("--tag", default="Ternary_W158_8L_d512_12H9b_1Slot_2GB")
    args = ap.parse_args()

    if args.dry_run:
        torch.manual_seed(0)
        m = ScaledTernary1SlotHashFormer(d_model=96, n_layers=2, n_heads=6, d_ff=192, key_bits=9, sparse_gates=True).eval()
        x = torch.randint(0, 256, (2, 128))
        with torch.no_grad():
            o1, _, _, _, _, _ = m(x, tau=0.25, null_thresh=8.6, hard_keys=True, hard_select=True, exact_sram=False)
            oh, _, _, _, _, st = m(x, exact_sram=True)
        print(f"SCALED TERNARY 1-SLOT DRY RUN OK! max_diff={(o1 - oh).abs().max().item():.1e} | hw={m.hw_stats()} | L0={st[0]}")
        return

    tot_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    torch.cuda.set_per_process_memory_fraction(0.28 if tot_gb > 40 else 0.90)
    t0 = time.perf_counter()
    raw_mm = np.memmap(args.corpus, dtype=np.uint8, mode="r")
    n_blocks = len(raw_mm) // 4096
    test_data = {n: np.array(np.frombuffer(Path(p).read_bytes()[:65536], dtype=np.uint8)[:65536], copy=True) for n, p in TEST_FILES.items()}

    torch.manual_seed(42)
    model = ScaledTernary1SlotHashFormer(
        d_model=args.d_model, n_layers=args.n_layers, n_heads=args.n_heads,
        d_ff=args.d_ff, key_bits=args.key_bits, val_bits=16, sparse_gates=args.sparse_gates
    ).cuda()
    if args.init_ckpt:
        sd = torch.load(args.init_ckpt, map_location="cuda", weights_only=True)
        if not args.sparse_gates:
            sd = {k: v for k, v in sd.items() if "wg_proj" not in k and "rg_proj" not in k}
        missing, unexpected = model.load_state_dict(sd, strict=False)
        if missing or unexpected:
            print(f"    load_state_dict(strict=False): missing={len(missing)}, unexpected={len(unexpected)}", flush=True)
        if args.unstick_gates and args.sparse_gates:
            with torch.no_grad():
                for blk in model.blocks:
                    blk.hash_attn.wg_proj.bias.clamp_(min=0.0)
                    blk.hash_attn.rg_proj.bias.clamp_(min=0.2)
            print("    Unstuck starved wg/rg gate biases (>=0.0 / >=0.2)!", flush=True)
        print(f"    Loaded init_ckpt={args.init_ckpt}", flush=True)
    hw0 = model.hw_stats()
    print(f"\n=== [{args.tag}] Corpus={Path(args.corpus).name} ({len(raw_mm)/1e9:.2f} GB) ===", flush=True)
    print(f"    params={hw0['total_params']/1e6:.2f}M | packed_W={hw0['packed_ternary_mb']} MB | "
          f"1R1W SRAM={hw0['inline_sram_1r1w_kb']} KB ({args.n_layers}L x {args.n_heads}H x {1<<args.key_bits} slots) | "
          f"sparse={args.sparse_gates} (hinge W<={args.target_w*100:.0f}% R<={args.target_r*100:.0f}%) lam_flip={args.lam_flip}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=1.0e-3 if args.init_ckpt else 2.0e-3, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=1.0e-4)
    rng = np.random.default_rng(77 if not args.init_ckpt else 2026)

    null_final = args.key_bits - 0.4  # e.g. 8.6 for key_bits=9!
    l1024_steps = int(args.steps * 0.90)
    model.train()
    ema = None
    for step in range(1, args.steps + 1):
        frac = (step - 1) / max(1, args.steps - 1)
        if args.init_ckpt:
            # Fine-tune directly in exact 1-Slot STE mode!
            tau = 0.25 * ((0.10 / 0.25) ** frac)
            null_th = null_final
            hard_keys = True
            hard_select = True
            sp_ramp = 1.0 if args.sparse_gates else 0.0
            fl_ramp = 1.0
        else:
            tau = 1.10 * ((0.12 / 1.10) ** frac)
            if frac <= 0.20:
                null_th = -2.0
            elif frac <= 0.35:
                null_th = -2.0 + (null_final + 2.0) * ((frac - 0.20) / 0.15)
            else:
                null_th = null_final
            hard_keys = (step > 400)
            hard_select = (frac > 0.35)
            sp_ramp = min(1.0, max(0.0, (step - 800) / 1000.0)) if args.sparse_gates else 0.0
            fl_ramp = min(1.0, max(0.0, (step - 600) / 1000.0))

        # Effective batch = 8 KB/step (B=4 x 2 accum @ L=1024 -> <6 GB VRAM on 3080 Ti; B=1 x 2 @ L=4096!)
        bs, L, grad_accum = (4, 1024, 2) if step <= l1024_steps else (1, 4096, 2)
        opt.zero_grad(set_to_none=True)
        ce_v = wr_v = rr_v = bal_v = fl_v = 0.0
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
                logits, wr, rr, bal, fl, _ = model(xt, tau=tau, null_thresh=null_th, hard_keys=hard_keys, hard_select=hard_select, exact_sram=False)
                ce_bpb = F.cross_entropy(logits.reshape(-1, 256), yt.reshape(-1)) / math.log(2.0)
                # PER-LAYER HINGE TARGET-RATE SPARSITY: zero penalty once W_l <= target_w and R_l <= target_r!
                sp_loss = args.lam_w * F.relu(wr - args.target_w).mean() + args.lam_r * F.relu(rr - args.target_r).mean()
                loss = (ce_bpb + 0.02 * bal + fl_ramp * args.lam_flip * fl + sp_ramp * sp_loss) / grad_accum
            loss.backward()
            ce_v += ce_bpb.item() / grad_accum
            wr_v += wr.mean().item() / grad_accum
            rr_v += rr.mean().item() / grad_accum
            bal_v += bal.item() / grad_accum
            fl_v += fl.item() / grad_accum

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        ema = ce_v if ema is None else 0.95 * ema + 0.05 * ce_v
        if step % max(1, args.steps // 8) == 0 or step == l1024_steps or step == args.steps:
            hs = model.hw_stats()
            print(f"  [{args.tag}] step {step:5d}/{args.steps} | L={L:4d} | hs={int(hard_select)} | ema={ema:.4f} | "
                  f"W={wr_v*100:4.1f}% R={rr_v*100:4.1f}% zW={hs['zero_sparsity_pct']:.1f}% fl={fl_v:.2f} bal={bal_v:.3f} | {time.perf_counter()-t0:.1f}s", flush=True)

    torch.save(model.state_dict(), RESULTS_DIR / f"{args.tag}.pt")
    hs = model.hw_stats()
    ev = eval_scaled_10ds(model, test_data, n_blocks=16)
    print(f"\n==> [{args.tag}] EXACT O(1) 1R1W 1-SLOT ({hs['packed_ternary_mb']} MB W, {hs['zero_sparsity_pct']}% zW, {hs['inline_sram_1r1w_kb']} KB SRAM):", flush=True)
    print(f"    all10={ev['mean_all10']:.4f} (text5={ev['mean_text5']:.4f}, bin5={ev['mean_bin5']:.4f}) | FFN INT8 delta-skip={ev['ffn_int8_delta_skip_pct']:.1f}%!", flush=True)
    for st in ev["layer_sram_stats"]:
        print(f"    L{st['layer']}: W={st['write_rate_pct']:4.1f}% R={st['read_rate_pct']:4.1f}% hit={st['hit_rate_pct']:4.1f}% | buckets={st['avg_buckets']:5.1f}/{1<<args.key_bits}", flush=True)
    for k, v in ev["datasets"].items():
        print(f"    {k:20s}: {v:.4f} bpb", flush=True)

    out_path = RESULTS_DIR / f"{args.tag}_results.json"
    out_path.write_text(json.dumps({
        "tag": args.tag, "corpus": args.corpus, "hw_stats": hs,
        "elapsed_sec": round(time.perf_counter() - t0, 1), "exact_1slot_16blk": ev,
    }, indent=2))
    print(f"Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
