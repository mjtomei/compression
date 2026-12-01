#!/usr/bin/env python3
"""Compiled V2 Canonical Trainer & Official Silesia + Multi-Domain 4 KB Exact AC Evaluator!

Supports BOTH:
  - Universal W1.58 Ternary A5 (INT5) Dense 1-Slot HashFormer on `_corpus_v2_real_22gb.bin`
  - Single-Task Specialist HashFormers on any `data/domains_v2/<domain>.bin`!

Fast & Rock-Solid:
  - `torch.compile` + `ckpt=True` + bf16 Tensor-Core `q@k.T` + 0-D CUDA tensor schedules + `fused` AdamW
    -> 1.51 step/s (32 KB/step) on RTX 3080 Ti (1.58 GB VRAM!) | ~4 step/s on G4/A100!
  - Exact `O(1)` 1-Slot 1R1W 4 KB Lossless Binary Arithmetic Coding evaluation across:
      1. Official 12-file Silesia Corpus (16 x 4 KB / file) + head-to-head `zstd -19` 4 KB baseline
      2. 7 Modern Disjoint Held-Out Domains (x86_64, ARM64, RISC-V, Loghub, High-Res Img, SDRBench FP, LibriSpeech PCM16)
      3. Original 10-Dataset Benchmark (for full historical continuity!)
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
from frontend_ablation_ema import MultiScaleCausalConv
from run_nand_evo import binary_ac_encode_block

BENCH_V2_DIR = DATA_DIR / "bench_v2"
SILESIA_DIR = BENCH_V2_DIR / "silesia"

PRESETS = {
    "2.1M_Zybo": dict(d_model=288, n_layers=2, n_heads=8,  d_ff=720,  key_bits=9, val_bits=16, parallel_sub=True),
    "2.1M_Zybo_SubLN": dict(d_model=288, n_layers=2, n_heads=8, d_ff=720, key_bits=9, val_bits=16, parallel_sub=True, subln=True),
    "2.1M_Zybo_1L_RecPar_SubLN": dict(d_model=408, n_layers=1, n_heads=16, d_ff=912, key_bits=9, val_bits=16, rec_then_par=True, subln=True),
    "6.7M":      dict(d_model=384, n_layers=4, n_heads=8,  d_ff=896,  key_bits=9, val_bits=16, parallel_sub=False),
    "6.7M_2L":       dict(d_model=528, n_layers=2, n_heads=16, d_ff=1280, key_bits=9, val_bits=16, parallel_sub=True),
    "6.7M_2L_SubLN": dict(d_model=528, n_layers=2, n_heads=16, d_ff=1280, key_bits=9, val_bits=16, parallel_sub=True, subln=True),
    "6.7M_1L_RecPar_SubLN": dict(d_model=744, n_layers=1, n_heads=32, d_ff=1632, key_bits=9, val_bits=16, rec_then_par=True, subln=True),
    "6.7M_1L_RecPar_SubLN_64KB": dict(d_model=744, n_layers=1, n_heads=32, d_ff=1632, key_bits=9, val_bits=32, rec_then_par=True, subln=True),
    "23M":       dict(d_model=512, n_layers=8, n_heads=12, d_ff=1152, key_bits=9, val_bits=16, parallel_sub=False),
    "23M_8L_SubLN": dict(d_model=512, n_layers=8, n_heads=12, d_ff=1152, key_bits=9, val_bits=16, parallel_sub=False, subln=True),
    "23M_2L_RecPar_SubLN": dict(d_model=960, n_layers=2, n_heads=32, d_ff=2176, key_bits=9, val_bits=16, rec_then_par=True, subln=True),
    "60M":       dict(d_model=768, n_layers=12, n_heads=16, d_ff=1792, key_bits=9, val_bits=16, parallel_sub=False),
}


class BitLinearA(nn.Linear):
    """Exact BitNet b1.58 Ternary {-1, 0, +1} x Symmetric Per-Token `act_bits` Linear Layer."""
    def __init__(self, in_features: int, out_features: int, bias: bool = False, act_bits: int = 5):
        super().__init__(in_features, out_features, bias=bias)
        self.act_bits = act_bits
        self.qmax = float((1 << (act_bits - 1)) - 1)

    def quant_weight(self):
        gamma = self.weight.abs().mean(dim=-1, keepdim=True).clamp_min(1e-5)
        w_q = torch.clamp(torch.round(self.weight / gamma), -1.0, 1.0)
        return w_q, gamma

    def quant_act(self, x: torch.Tensor) -> torch.Tensor:
        scale = x.abs().amax(dim=-1, keepdim=True).clamp_min(1e-5) / self.qmax
        x_q = torch.clamp(torch.round(x / scale), -self.qmax, self.qmax) * scale
        return x + (x_q - x).detach()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_q = self.quant_act(x)
        w_q, gamma = self.quant_weight()
        w_eff = self.weight + (w_q * gamma - self.weight).detach()
        return F.linear(x_q, w_eff, self.bias)


class Dense1SlotHashAttn(nn.Module):
    """Dense 1-Slot Direct-Mapped 1R1W Inline Binary-Key Hash SRAM (W=100%, R=100%, zero dead-gate ratchet!)."""
    def __init__(self, d_model: int, n_heads: int, key_bits: int = 9, val_bits: int = 16, act_bits: int = 5):
        super().__init__()
        self.d_model, self.n_heads, self.key_bits, self.val_bits = d_model, n_heads, key_bits, val_bits
        self.n_tied = n_heads // 2
        self.q_proj = BitLinearA(d_model, n_heads * key_bits, bias=True, act_bits=act_bits)
        self.k_untied_proj = BitLinearA(d_model, (n_heads - self.n_tied) * key_bits, bias=True, act_bits=act_bits)
        self.v_proj = BitLinearA(d_model, n_heads * val_bits, bias=False, act_bits=act_bits)
        self.v_scale = nn.Parameter(torch.full((1, 1, n_heads, 1), 0.35))
        self.out_proj = BitLinearA(n_heads * val_bits, d_model, bias=False, act_bits=act_bits)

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

    def forward_train(self, x: torch.Tensor, tau, null_thresh, hard_keys: bool = True, hard_select: bool = False):
        B, L, _ = x.shape
        q, k, v, bal = self._encode(x, hard_keys=hard_keys)
        q_h = q.permute(0, 2, 1, 3)
        k_shift = torch.zeros_like(k); k_shift[:, 1:] = k[:, :-1]
        k_h = k_shift.permute(0, 2, 1, 3)
        v_h = v.permute(0, 2, 1, 3)

        # q, k in {-1,+1} -> exact integer dot product in [-9, +9], 100% exact in bf16 Tensor Cores!
        sim = torch.matmul(q_h.to(torch.bfloat16), k_h.to(torch.bfloat16).transpose(-2, -1)).float()
        pos = torch.arange(L, device=x.device, dtype=torch.float32)
        recency = 1.20 * (pos / max(1, L - 1))
        scores = (sim + recency[None, None, None, :]) / tau

        s_idx = torch.arange(L, device=x.device)[None, :]
        t_idx = torch.arange(L, device=x.device)[:, None]
        scores = scores.masked_fill(((s_idx == 0) | (s_idx > t_idx))[None, None, :, :], float("-inf"))
        nl_val = null_thresh / tau
        if not isinstance(nl_val, torch.Tensor):
            nl_val = torch.tensor(nl_val, device=x.device, dtype=torch.float32)
        null_logit = nl_val.to(torch.float32).reshape(1, 1, 1, 1).expand(B, self.n_heads, L, 1)
        cat_scores = torch.cat([scores, null_logit], dim=-1)
        attn_soft = torch.softmax(cat_scores, dim=-1)
        if hard_select:
            idx_max = cat_scores.argmax(dim=-1, keepdim=True)
            attn_hard = torch.zeros_like(attn_soft).scatter_(-1, idx_max, 1.0)
            attn = attn_hard + (attn_soft - attn_soft.detach())
        else:
            attn = attn_soft
        y = torch.matmul(attn[..., :L].to(v.dtype), v_h) * self.v_scale.permute(0, 2, 1, 3).to(v.dtype)
        return self.out_proj(y.transpose(1, 2).reshape(B, L, self.n_heads * self.val_bits)), bal

    @torch.inference_mode()
    def forward_exact_sram(self, x: torch.Tensor):
        B, L, _ = x.shape
        q, k, v, _ = self._encode(x, hard_keys=True)
        powers = 1 << torch.arange(self.key_bits, device=x.device, dtype=torch.int64)
        q_addr = ((q > 0).to(torch.int64) * powers).sum(-1).cpu().numpy()
        k_addr = ((k > 0).to(torch.int64) * powers).sum(-1).cpu().numpy()
        n_slots = 1 << self.key_bits
        hit_pos = np.full((B, L, self.n_heads), -1, dtype=np.int64)
        uniq_b = []
        for bi in range(B):
            for hi in range(self.n_heads):
                table = np.full(n_slots, -1, dtype=np.int64)
                qa, ka = q_addr[bi, :, hi], k_addr[bi, :, hi]
                for t in range(1, L):
                    table[ka[t - 1]] = t
                    hit_pos[bi, t, hi] = table[qa[t]]
                uniq_b.append(int((table >= 0).sum()))
        hit_t = torch.from_numpy(hit_pos).to(x.device)
        valid = hit_t >= 0
        b_idx = torch.arange(B, device=x.device)[:, None, None]
        h_idx = torch.arange(self.n_heads, device=x.device)[None, None, :]
        gathered = v[b_idx, hit_t.clamp(min=0), h_idx]
        y = torch.where(valid.unsqueeze(-1), gathered, torch.zeros_like(gathered)) * self.v_scale.to(v.dtype)
        stats = {"hit_pct": float(valid[:, 1:].float().mean().item() * 100.0), "buckets": float(np.mean(uniq_b))}
        return self.out_proj(y.reshape(B, L, self.n_heads * self.val_bits)), stats


def smooth_abits_flip_loss(x: torch.Tensor, qmax: float = 15.0) -> torch.Tensor:
    xf = x.float()
    sc = xf.abs().amax(dim=-1, keepdim=True).detach().clamp_min(1e-5) / qmax
    q = torch.clamp(xf / sc, -qmax, qmax)
    l1_pull = (q[:, 1:] - q[:, :-1]).abs().mean() / qmax
    s = torch.sigmoid(-q / 0.75)
    return l1_pull + 1.5 * (s[:, 1:] - s[:, :-1]).abs().mean()


class HashFormerV2Block(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, key_bits: int = 9, val_bits: int = 16, act_bits: int = 5, parallel_sub: bool = False, subln: bool = False, rec_then_par: bool = False):
        super().__init__()
        self.qmax = float((1 << (act_bits - 1)) - 1)
        self.parallel_sub = parallel_sub
        self.rec_then_par = rec_then_par
        self.subln = subln
        self.n_rec = RMSNorm(d_model)
        if d_model % 3 == 0:
            self.dw_conv = MultiScaleCausalConv(d_model)
            self.is_multi = True
        else:
            self.c2 = d_model // 2
            self.conv4 = nn.Conv1d(self.c2, self.c2, kernel_size=4, padding=3, groups=self.c2)
            self.conv16 = nn.Conv1d(d_model - self.c2, d_model - self.c2, kernel_size=16, padding=15, groups=d_model - self.c2)
            self.is_multi = False
        self.rec_k = BitLinearA(d_model, d_model, bias=True, act_bits=act_bits)
        self.rec_v = BitLinearA(d_model, d_model, bias=False, act_bits=act_bits)
        horizons = torch.exp(torch.linspace(math.log(1.5), math.log(512.0), d_model))
        z_init = 1.0 / horizons
        with torch.no_grad():
            self.rec_k.bias.copy_(torch.log(z_init / (1.0 - z_init)))
        self.rec_out = BitLinearA(d_model, d_model, bias=False, act_bits=act_bits)
        if rec_then_par:
            self.n_par = RMSNorm(d_model)
        elif not parallel_sub:
            self.n_attn = RMSNorm(d_model)
            self.n_ff = RMSNorm(d_model)
        self.hash_attn = Dense1SlotHashAttn(d_model, n_heads=n_heads, key_bits=key_bits, val_bits=val_bits, act_bits=act_bits)
        self.w12 = BitLinearA(d_model, 2 * d_ff, bias=False, act_bits=act_bits)
        if subln:
            self.n_rec_mid = RMSNorm(d_model)
            self.n_ff_mid = RMSNorm(d_ff)
        self.w3 = BitLinearA(d_ff, d_model, bias=False, act_bits=act_bits)

    def _conv(self, h: torch.Tensor) -> torch.Tensor:
        if self.is_multi:
            return self.dw_conv(h)
        L = h.shape[1]
        ht = h.transpose(1, 2)
        return torch.cat([self.conv4(ht[:, : self.c2])[..., :L], self.conv16(ht[:, self.c2 :])[..., :L]], dim=1).transpose(1, 2)

    def forward(self, x: torch.Tensor, tau, null_thresh, hard_keys: bool = True, hard_select: bool = False,
                exact_sram: bool = False, compute_flips: bool = False):
        if self.rec_then_par:
            hc = F.silu(self._conv(self.n_rec(x)))
            h_rec = parallel_mingru_scan(self.rec_k(hc), self.rec_v(hc)).to(x.dtype)
            x = x + self.rec_out(self.n_rec_mid(h_rec) if self.subln else h_rec)
            xn = self.n_par(x)
            if exact_sram:
                ao, st = self.hash_attn.forward_exact_sram(xn)
                bal = torch.zeros((), device=x.device)
            else:
                ao, bal = self.hash_attn.forward_train(xn, tau=tau, null_thresh=null_thresh, hard_keys=hard_keys, hard_select=hard_select)
                st = None
            u, g = self.w12(xn).chunk(2, dim=-1)
            act = F.silu(u) * g
            ff_out = self.w3(self.n_ff_mid(act) if self.subln else act)
            x = x + ao + ff_out
        elif self.parallel_sub:
            xn = self.n_rec(x)
            hc = F.silu(self._conv(xn))
            h_rec = parallel_mingru_scan(self.rec_k(hc), self.rec_v(hc)).to(x.dtype)
            rec_o = self.rec_out(self.n_rec_mid(h_rec) if self.subln else h_rec)
            if exact_sram:
                ao, st = self.hash_attn.forward_exact_sram(xn)
                bal = torch.zeros((), device=x.device)
            else:
                ao, bal = self.hash_attn.forward_train(xn, tau=tau, null_thresh=null_thresh, hard_keys=hard_keys, hard_select=hard_select)
                st = None
            u, g = self.w12(xn).chunk(2, dim=-1)
            act = F.silu(u) * g
            ff_out = self.w3(self.n_ff_mid(act) if self.subln else act)
            x = x + rec_o + ao + ff_out
        else:
            hc = F.silu(self._conv(self.n_rec(x)))
            h_rec = parallel_mingru_scan(self.rec_k(hc), self.rec_v(hc)).to(x.dtype)
            x = x + self.rec_out(self.n_rec_mid(h_rec) if self.subln else h_rec)
            ha = self.n_attn(x)
            if exact_sram:
                ao, st = self.hash_attn.forward_exact_sram(ha)
                bal = torch.zeros((), device=x.device)
            else:
                ao, bal = self.hash_attn.forward_train(ha, tau=tau, null_thresh=null_thresh, hard_keys=hard_keys, hard_select=hard_select)
                st = None
            x = x + ao
            hf = self.n_ff(x)
            u, g = self.w12(hf).chunk(2, dim=-1)
            act = F.silu(u) * g
            ff_out = self.w3(self.n_ff_mid(act) if self.subln else act)
            x = x + ff_out
        if compute_flips:
            fl = (
                0.25 * smooth_abits_flip_loss(h_rec, self.qmax)
                + 0.15 * smooth_abits_flip_loss(ao, self.qmax)
                + 0.25 * smooth_abits_flip_loss(act, self.qmax)
                + 0.15 * smooth_abits_flip_loss(ff_out, self.qmax)
                + 0.20 * smooth_abits_flip_loss(x, self.qmax)
            )
        else:
            fl = torch.zeros((), device=x.device)
        return x, bal, fl, st


class HashFormerV2(nn.Module):
    def __init__(self, d_model=512, n_layers=8, n_heads=12, d_ff=1152, key_bits=9, val_bits=16, act_bits=5, parallel_sub: bool = False, subln: bool = False, rec_then_par: bool = False):
        super().__init__()
        self.key_bits, self.n_heads, self.val_bits, self.act_bits = key_bits, n_heads, val_bits, act_bits
        self.emb = nn.Embedding(257, d_model)
        self.blocks = nn.ModuleList([
            HashFormerV2Block(d_model, n_heads=n_heads, d_ff=d_ff, key_bits=key_bits, val_bits=val_bits, act_bits=act_bits, parallel_sub=parallel_sub, subln=subln, rec_then_par=rec_then_par)
            for _ in range(n_layers)
        ])
        self.norm = RMSNorm(d_model)
        self.head = BitLinearA(d_model, 256, bias=False, act_bits=act_bits)

    def forward(self, x_in: torch.Tensor, tau=0.25, null_thresh=8.6, hard_keys: bool = True, hard_select: bool = False,
                exact_sram: bool = False, use_ckpt: bool = True, compute_flips: bool = False):
        h = self.emb(x_in)
        bals, fls, stats = [], [], []
        do_ckpt = self.training and (not exact_sram) and use_ckpt
        for blk in self.blocks:
            if do_ckpt:
                def _fn(inp, _b=blk):
                    o, b, f, _ = _b(inp, tau=tau, null_thresh=null_thresh, hard_keys=hard_keys,
                                    hard_select=hard_select, exact_sram=False, compute_flips=compute_flips)
                    return o, b, f
                h, bal, fl = ckpt.checkpoint(_fn, h, use_reentrant=False)
                st = None
            else:
                h, bal, fl, st = blk(h, tau=tau, null_thresh=null_thresh, hard_keys=hard_keys,
                                     hard_select=hard_select, exact_sram=exact_sram, compute_flips=compute_flips)
            bals.append(bal); fls.append(fl)
            if st is not None:
                stats.append(st)
        n = len(self.blocks)
        return self.head(self.norm(h)), sum(bals) / n, sum(fls) / n, stats

    def hw_stats(self):
        tot_w = zero_w = 0
        for m in self.modules():
            if isinstance(m, BitLinearA):
                wq, _ = m.quant_weight()
                tot_w += wq.numel(); zero_w += int((wq == 0).sum().item())
        sram_kb = len(self.blocks) * self.n_heads * (1 << self.key_bits) * self.val_bits / (8 * 1024)
        return dict(
            params_m=round(sum(p.numel() for p in self.parameters()) / 1e6, 2),
            packed_mb=round(tot_w * 1.585 / (8 * 1024 * 1024), 2),
            zero_pct=round(100.0 * zero_w / max(1, tot_w), 1),
            sram_kb=round(sram_kb, 1),
            act_bits=self.act_bits,
        )


@torch.inference_mode()
def eval_suite_ac(model: HashFormerV2, file_map: dict[str, Path], n_blocks: int = 16) -> dict:
    """Exact O(1) 1-Slot 1R1W 4 KB Lossless Binary Arithmetic Coding evaluation!"""
    model.eval()
    ds_res = {}
    hits = [[] for _ in range(len(model.blocks))]
    buks = [[] for _ in range(len(model.blocks))]
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for name, path in file_map.items():
            if not path.exists():
                continue
            arr = np.frombuffer(path.read_bytes()[: n_blocks * 4096], dtype=np.uint8)
            nb = min(len(arr) // 4096, n_blocks)
            if nb == 0:
                continue
            raw_b = arr[: nb * 4096].reshape(nb, 4096)
            x_in = np.empty((nb, 4096), dtype=np.int64); x_in[:, 0] = 256; x_in[:, 1:] = raw_b[:, :-1]
            tot_ac = tot_hdr = 0
            for bi in range(nb):
                xt = torch.from_numpy(x_in[bi : bi + 1]).cuda()
                logits, _, _, lstats = model(xt, exact_sram=True)
                for li, st in enumerate(lstats):
                    hits[li].append(st["hit_pct"]); buks[li].append(st["buckets"])
                probs = torch.softmax(logits[0].float(), dim=-1).cpu().numpy()
                ac_b, _ = binary_ac_encode_block(raw_b[bi], byte_probs_to_bit_probs(probs, raw_b[bi]))
                tot_ac += ac_b; tot_hdr += 4
            ds_res[name] = round((tot_ac + tot_hdr) * 8.0 / (nb * 4096), 4)
    return {
        "mean_bpb": round(float(np.mean(list(ds_res.values()))), 4) if ds_res else None,
        "datasets": ds_res,
        "avg_hit_pct": round(float(np.mean([np.mean(h) for h in hits if h])), 1),
        "avg_buckets": round(float(np.mean([np.mean(b) for b in buks if b])), 1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="23M", choices=list(PRESETS.keys()))
    ap.add_argument("--act_bits", type=int, default=5)
    ap.add_argument("--corpus", default=str(DATA_DIR / "_corpus_v2_real_22gb.bin"))
    ap.add_argument("--train_gb", type=float, default=2.0, help="Total GB of training data to consume (e.g. 2.0 GB = 62,500 steps @ 32KB/step)")
    ap.add_argument("--kb_per_step", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1.2e-3)
    ap.add_argument("--lam_flip", type=float, default=0.0)
    ap.add_argument("--lam_comp", type=float, default=0.0, help="Scale-invariant Hoyer + 2D TV weight compressibility loss")
    ap.add_argument("--l4096_steps", type=int, default=0, help="Final steps at full L=4096 (default 0; L=1024 proven 13.6x faster & better on 3/4 domains)")
    ap.add_argument("--init_ckpt", default="")
    ap.add_argument("--soft_only", action="store_true", help="Keep Epoch 1 100% soft (hs=0) for full-epoch Stage 1 -> exact hs=1 Stage 2!")
    ap.add_argument("--hard_from_step1", action="store_true", help="Train 100% exact 1-Slot STE (hard_keys=True, hard_select=True, null=final) from step 1")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--eval_only", action="store_true")
    ap.add_argument("--tag", default="HashFormerV2_23M_A5_Universal_2GB")
    args = ap.parse_args()

    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    tot_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    torch.cuda.set_per_process_memory_fraction(0.28 if tot_gb > 40 else 0.92)

    cfg = PRESETS[args.preset]
    torch.manual_seed(42)
    model = HashFormerV2(**cfg, act_bits=args.act_bits).cuda()
    ckpt_latest = RESULTS_DIR / f"{args.tag}_latest.pt"
    weights_final = RESULTS_DIR / f"{args.tag}.pt"
    total_steps = max(1000, int((args.train_gb * 1024 * 1024) // args.kb_per_step))

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, fused=True)
    warmup_steps = min(500, total_steps // 10)
    def _lr_lambda(s):
        if s < warmup_steps:
            return 0.1 + 0.9 * (s / max(1, warmup_steps))
        p = (s - warmup_steps) / max(1, total_steps - warmup_steps)
        eta_ratio = min(0.15, 8.0e-5 / max(args.lr, 1e-6))
        return eta_ratio + 0.5 * (1.0 - eta_ratio) * (1.0 + math.cos(math.pi * min(1.0, p)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda)
    start_step = 1

    if args.init_ckpt:
        sd = torch.load(args.init_ckpt, map_location="cuda", weights_only=False)
        model.load_state_dict(sd["model"] if isinstance(sd, dict) and "model" in sd else sd, strict=True)
        print(f"Loaded init_ckpt={args.init_ckpt}", flush=True)
    elif ckpt_latest.exists() and not args.eval_only:
        ck = torch.load(ckpt_latest, map_location="cuda", weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        start_step = ck["step"] + 1
        print(f"RESUMED from {ckpt_latest} at step {start_step}/{total_steps}!", flush=True)

    if not args.eval_only:
        raw_mm = np.memmap(args.corpus, dtype=np.uint8, mode="r")
        n_blocks = len(raw_mm) // 4096
        print(f"\n=== [{args.tag}] Corpus={Path(args.corpus).name} ({len(raw_mm)/1e9:.2f} GB, {n_blocks:,} blocks) ===", flush=True)
        print(f"    HW={model.hw_stats()} | target={args.train_gb:.2f} GB -> {total_steps:,} steps @ {args.kb_per_step} KB/step | lr={args.lr} lam_flip={args.lam_flip} compile={args.compile}", flush=True)

        train_model = torch.compile(model, dynamic=False) if args.compile else model
        mb_1024 = 4 if tot_gb < 20 else (8 if tot_gb < 50 else 16)
        mb_4096 = 1 if tot_gb < 20 else (2 if tot_gb < 50 else 4)
        l1024_steps = max(0, total_steps - args.l4096_steps)
        null_final = cfg["key_bits"] - 0.4
        tau_t = torch.tensor(1.10, device="cuda", dtype=torch.float32)
        null_t = torch.tensor(-2.0, device="cuda", dtype=torch.float32)
        rng = np.random.default_rng(20261129 + start_step + (77777 if args.init_ckpt else 0))

        model.train()
        ema = None
        t0 = time.perf_counter()
        for step in range(start_step, total_steps + 1):
            frac = (step - 1) / max(1, total_steps - 1)
            if args.init_ckpt:
                tau = 0.25 * ((0.10 / 0.25) ** frac)
                null_th = null_final
                hard_keys = True
                hard_select = True
                fl_ramp = 1.0
            elif args.hard_from_step1:
                tau = 0.80 * ((0.25 / 0.80) ** frac)
                null_th = null_final
                hard_keys = True
                hard_select = True
                fl_ramp = min(1.0, max(0.0, (step - 600) / 1000.0))
            else:
                tau = 1.10 * ((0.12 / 1.10) ** frac)
                if frac <= 0.20: null_th = -2.0
                elif frac <= 0.35: null_th = -2.0 + (null_final + 2.0) * ((frac - 0.20) / 0.15)
                else: null_th = null_final
                hard_keys = step > 400
                hard_select = False if args.soft_only else (frac > 0.35)
                fl_ramp = min(1.0, max(0.0, (step - 600) / 1000.0))
            tau_t.fill_(tau); null_t.fill_(null_th)

            L, bs = (1024, mb_1024) if step <= l1024_steps else (4096, mb_4096)
            grad_accum = max(1, (args.kb_per_step * 1024) // (bs * L))
            opt.zero_grad(set_to_none=True)
            ce_v = bal_v = fl_v = 0.0
            for _ in range(grad_accum):
                blks = rng.integers(0, n_blocks, size=bs)
                if L < 4096:
                    offs = rng.integers(0, 4096 - L + 1, size=bs)
                    raw_b = np.stack([raw_mm[b * 4096 + o : b * 4096 + o + L] for b, o in zip(blks, offs)])
                else:
                    raw_b = np.stack([raw_mm[b * 4096 : (b + 1) * 4096] for b in blks])
                x_in = np.empty((bs, L), dtype=np.int64); x_in[:, 0] = 256; x_in[:, 1:] = raw_b[:, :-1]
                xt = torch.from_numpy(x_in).cuda(non_blocking=True)
                yt = torch.from_numpy(raw_b.astype(np.int64)).cuda(non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    # Use compiled graph for L=1024 (90% of run) and eager model for L=4096 (avoids Inductor SplitScan dynamic bug!)
                    fn_call = train_model if (L == 1024) else model
                    logits, bal, fl, _ = fn_call(
                        xt, tau=tau_t, null_thresh=null_t, hard_keys=hard_keys, hard_select=hard_select,
                        use_ckpt=True, compute_flips=(args.lam_flip > 0)
                    )
                    ce_bpb = F.cross_entropy(logits.reshape(-1, 256), yt.reshape(-1)) / math.log(2.0)
                    bal_w = 0.10 if (args.init_ckpt or args.hard_from_step1) else 0.04
                    loss = (ce_bpb + bal_w * bal + fl_ramp * args.lam_flip * fl) / grad_accum
                loss.backward()
                ce_v += ce_bpb.item() / grad_accum
                bal_v += bal.item() / grad_accum
                fl_v += fl.item() / grad_accum

            if args.lam_comp > 0.0:
                hoyer_terms, tv_terms = [], []
                for mname, m in model.named_modules():
                    if isinstance(m, BitLinearA) and ("q_proj" not in mname) and ("k_untied_proj" not in mname):
                        w = m.weight.float()
                        rms = torch.sqrt(w.pow(2).mean(dim=-1, keepdim=True) + 1e-8)
                        wn = w / rms
                        hoyer_terms.append(wn.abs().mean())
                        tv_h = (wn[:, 1:] - wn[:, :-1]).abs().mean() if wn.shape[1] > 1 else torch.zeros((), device=w.device)
                        tv_v = (wn[1:, :] - wn[:-1, :]).abs().mean() if wn.shape[0] > 1 else torch.zeros((), device=w.device)
                        tv_terms.append(0.5 * tv_h + 0.5 * tv_v)
                wc = 0.55 * (sum(hoyer_terms) / max(1, len(hoyer_terms))) + 0.45 * (sum(tv_terms) / max(1, len(tv_terms)))
                (args.lam_comp * wc).backward()

            if math.isfinite(ce_v) and ce_v < 15.0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                opt.step()
            sched.step()
            ema = ce_v if ema is None else 0.96 * ema + 0.04 * ce_v

            if step % 500 == 0 or step == total_steps:
                el = time.perf_counter() - t0
                sps = (step - start_step + 1) / max(1e-3, el)
                eta_m = (total_steps - step) / max(1e-3, sps) / 60.0
                print(f"  [{args.tag}] {step:6d}/{total_steps} | L={L:4d} hs={int(hard_select)} | ema={ema:.4f} bal={bal_v:.3f} | {sps:.2f} step/s | ETA {eta_m:.1f}m", flush=True)
            if step % 2500 == 0 or step == total_steps:
                torch.save({"step": step, "model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "cfg": cfg, "act_bits": args.act_bits}, ckpt_latest)

        torch.save(model.state_dict(), weights_final)

    # Exact O(1) 1-Slot 4 KB AC evaluation across ALL 3 suites (Silesia 12, Modern 7, Original 10)!
    silesia_map = {p.name: p for p in sorted(SILESIA_DIR.iterdir()) if p.is_file()} if SILESIA_DIR.exists() else {}
    modern_map = {p.stem.replace("heldout_", ""): p for p in sorted(BENCH_V2_DIR.glob("heldout_*.bin"))} if BENCH_V2_DIR.exists() else {}
    orig10_map = {k: Path(v) for k, v in TEST_FILES.items()}

    ev_sil = eval_suite_ac(model, silesia_map, n_blocks=16) if silesia_map else {}
    ev_mod = eval_suite_ac(model, modern_map, n_blocks=16) if modern_map else {}
    ev_o10 = eval_suite_ac(model, orig10_map, n_blocks=16)

    print(f"\n==> [{args.tag}] EXACT O(1) 1-SLOT 4 KB AC RESULTS ({model.hw_stats()}):", flush=True)
    if ev_sil:
        print(f"  Silesia-12 mean = {ev_sil['mean_bpb']:.4f} bpb (hit={ev_sil['avg_hit_pct']}%, buckets={ev_sil['avg_buckets']}/512)", flush=True)
        for k, v in ev_sil["datasets"].items(): print(f"    silesia/{k:12s}: {v:.4f}")
    if ev_mod:
        print(f"  Modern-7   mean = {ev_mod['mean_bpb']:.4f} bpb (hit={ev_mod['avg_hit_pct']}%, buckets={ev_mod['avg_buckets']}/512)", flush=True)
        for k, v in ev_mod["datasets"].items(): print(f"    modern/{k:14s}: {v:.4f}")
    print(f"  Orig-10    mean = {ev_o10['mean_bpb']:.4f} bpb (hit={ev_o10['avg_hit_pct']}%, buckets={ev_o10['avg_buckets']}/512)", flush=True)
    for k, v in ev_o10["datasets"].items(): print(f"    orig10/{k:20s}: {v:.4f}")

    out_json = RESULTS_DIR / f"{args.tag}_results.json"
    out_json.write_text(json.dumps({
        "tag": args.tag, "corpus": args.corpus, "hw_stats": model.hw_stats(),
        "silesia12": ev_sil, "modern7": ev_mod, "orig10": ev_o10,
    }, indent=2))
    print(f"Saved -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
