#!/usr/bin/env python3
"""Zero-Multiplier W1.58 Ternary (BitNet b1.58 {-1, 0, +1}) + INT8-Activation HashFormer!

Uses the EXACT enhanced front-end & O(1) shift-add EMA SRAM as `frontend_ablation_ema.py`:
  - Every linear layer (`fe_proj`, `rec_k`, `rec_v`, `rec_out`, `q_proj`, `k_untied_proj`,
    `v_proj`, `out_proj`, `w12`, `w3`, `head`) is `BitLinearA8`:
      * Weights quantized via STE to exact `{-1, 0, +1} * gamma_row` (1.58 bits/weight -> ZERO multipliers!)
      * Activations quantized via STE to exact per-token `INT8` (`[-127, +127]`)
  - Reports exact zero-weight sparsity (skipped adds!), packed weight ROM/SRAM size (KB),
    and exact 10-dataset lossless 4 KB AC bpb with bit-accurate `INT6/INT4/INT3/INT2` EMA SRAM!
  - Also supports `--d_model 288 --d_ff 672` (power/area-equivalent upsized Ternary, since
    Ternary add/skip MACs are ~5x smaller & lower-energy than bf16/INT8 multipliers!).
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
from frontend_ablation_ema import MultiScaleCausalConv, extract_frontend_features
from run_nand_evo import binary_ac_encode_block


class BitLinearA8(nn.Linear):
    """Exact BitNet b1.58 W1.58 ({-1, 0, +1}) x A8 (per-token INT8) Zero-Multiplier Linear Layer."""
    def __init__(self, in_features: int, out_features: int, bias: bool = False):
        super().__init__(in_features, out_features, bias=bias)

    def quant_weight(self):
        # Per-output-row absmean scaling (BitNet b1.58 exact formula)
        gamma = self.weight.abs().mean(dim=-1, keepdim=True).clamp_min(1e-5)
        w_q = torch.clamp(torch.round(self.weight / gamma), -1.0, 1.0)
        return w_q, gamma

    def quant_act_int8(self, x: torch.Tensor) -> torch.Tensor:
        scale = x.abs().amax(dim=-1, keepdim=True).clamp_min(1e-5) / 127.0
        x_q = torch.clamp(torch.round(x / scale), -127.0, 127.0) * scale
        return x + (x_q - x).detach()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_q = self.quant_act_int8(x)
        w_q, gamma = self.quant_weight()
        w_eff = self.weight + (w_q * gamma - self.weight).detach()
        return F.linear(x_q, w_eff, self.bias)


class TernaryEMAInlineHashAttn(nn.Module):
    """Ternary W1.58 x A8 8-head (4 tied + 4 untied), 8-bit key, 16-ch O(1) Running-EMA SRAM."""
    def __init__(self, d_model: int, n_heads: int = 8, key_bits: int = 8, val_bits: int = 16,
                 alpha: float = 0.25, sparse_gates: bool = False):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_tied = n_heads // 2
        self.key_bits = key_bits
        self.val_bits = val_bits
        self.alpha = alpha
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

        bal_loss = torch.tanh(kr.float()).mean(dim=(0, 1)).pow(2).mean() + torch.tanh(qr.float()).mean(dim=(0, 1)).pow(2).mean()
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
        return q, k, v, wg, rg, bal_loss

    def forward_parallel_ema(self, x: torch.Tensor, tau: float = 0.35, match_thresh: float = 7.0,
                             hard_keys: bool = True, hard_match: bool = False, use_warmup_softmax: bool = False):
        B, L, _ = x.shape
        q, k, v, wg, rg, bal_loss = self._encode(x, hard_keys=hard_keys)
        q_h = q.permute(0, 2, 1, 3)
        k_shift = torch.zeros_like(k); k_shift[:, 1:] = k[:, :-1]
        k_h = k_shift.permute(0, 2, 1, 3)
        v_h = v.permute(0, 2, 1, 3)
        wg_h = wg.permute(0, 2, 1)
        rg_h = rg.permute(0, 2, 1)

        sim = torch.matmul(q_h.float(), k_h.float().transpose(-2, -1))
        s_idx = torch.arange(L, device=x.device)[None, :]
        t_idx = torch.arange(L, device=x.device)[:, None]
        causal_valid = (s_idx >= 1) & (s_idx <= t_idx)

        if use_warmup_softmax:
            pos = torch.arange(L, device=x.device, dtype=torch.float32)
            recency = 0.50 * (pos / max(1, L - 1))
            w_pen = -3.0 * (1.0 - wg_h.float()).unsqueeze(2)
            scores = ((sim + recency[None, None, None, :] + w_pen) / tau).masked_fill(~causal_valid[None, None, :, :], float("-inf"))
            null_logit = torch.full((B, self.n_heads, L, 1), -2.0 / tau, device=x.device, dtype=torch.float32)
            attn = torch.softmax(torch.cat([scores, null_logit], dim=-1), dim=-1)[..., :L]
            y = torch.matmul(attn.to(v.dtype), v_h)
        else:
            w_pen = -3.0 * (1.0 - wg_h.float()).unsqueeze(2)
            m_score = sim + w_pen
            m_soft = torch.sigmoid((m_score - match_thresh) / tau) * causal_valid[None, None, :, :].float()
            if hard_match:
                m_hard = ((m_score > match_thresh) & causal_valid[None, None, :, :]).float()
                M = m_hard + (m_soft - m_soft.detach())
            else:
                M = m_soft
            n_after = torch.cumsum(M.flip(-1), dim=-1).flip(-1) - M
            w_ema = M * self.alpha * torch.pow(1.0 - self.alpha, n_after.clamp(min=0.0, max=32.0))
            y = torch.matmul(w_ema.to(v.dtype), v_h)

        y = y * self.v_scale.permute(0, 2, 1, 3).to(v.dtype) * rg_h.unsqueeze(-1).to(v.dtype)
        y = y.transpose(1, 2).reshape(B, L, self.n_heads * self.val_bits)
        return self.out_proj(y), wg.float().mean(), rg.float().mean(), bal_loss

    @torch.inference_mode()
    def forward_exact_ema_sram(self, x: torch.Tensor, quant_bits: int = 6):
        B, L, _ = x.shape
        q, k, v, wg, rg, _ = self._encode(x, hard_keys=True)
        powers = (1 << torch.arange(self.key_bits, device=x.device, dtype=torch.int64))
        q_addr = ((q > 0).to(torch.int64) * powers).sum(-1).cpu().numpy()
        k_addr = ((k > 0).to(torch.int64) * powers).sum(-1).cpu().numpy()
        v_np = v.float().cpu().numpy()
        wg_np = (wg > 0.5).cpu().numpy()
        rg_np = (rg > 0.5).cpu().numpy()

        n_slots = 1 << self.key_bits
        out_np = np.zeros((B, L, self.n_heads, self.val_bits), dtype=np.float32)
        hit_cnt = 0
        tot_cnt = B * (L - 1) * self.n_heads
        uniq_b = []
        qmax = 1 if quant_bits == 0 else (3 if quant_bits == 2 else ((1 << (quant_bits - 1)) - 1))
        shift = int(round(-math.log2(self.alpha)))

        for bi in range(B):
            for hi in range(self.n_heads):
                valid = np.zeros(n_slots, dtype=np.bool_)
                qa, ka, wga, rga = q_addr[bi, :, hi], k_addr[bi, :, hi], wg_np[bi, :, hi], rg_np[bi, :, hi]
                vh = v_np[bi, :, hi, :]
                if quant_bits == 0:
                    table = np.zeros((n_slots, self.val_bits), dtype=np.float32)
                    for t in range(1, L):
                        if wga[t]:
                            s = ka[t - 1]; table[s] = (1.0 - self.alpha) * table[s] + self.alpha * vh[t]; valid[s] = True
                        if rga[t] and valid[qa[t]]:
                            out_np[bi, t, hi] = table[qa[t]]; hit_cnt += 1
                elif quant_bits == 2:
                    table = np.zeros((n_slots, self.val_bits), dtype=np.int32)
                    vh_s = (vh > 0).astype(np.int32) * 2 - 1
                    for t in range(1, L):
                        if wga[t]:
                            s = ka[t - 1]
                            if not valid[s]:
                                table[s] = vh_s[t]; valid[s] = True
                            else:
                                table[s] = np.clip(table[s] + 2 * vh_s[t], -3, 3)
                        if rga[t] and valid[qa[t]]:
                            out_np[bi, t, hi] = table[qa[t]].astype(np.float32) / 3.0; hit_cnt += 1
                else:
                    table = np.zeros((n_slots, self.val_bits), dtype=np.int32)
                    vh_i = (vh > 0).astype(np.int32) * (2 * qmax) - qmax
                    for t in range(1, L):
                        if wga[t]:
                            s = ka[t - 1]; cur = table[s]
                            if quant_bits == 3:
                                diff = vh_i[t] - cur
                                nxt = cur + np.where(diff > 1, 1, np.where(diff < -1, -1, 0))
                            else:
                                nxt = cur + ((vh_i[t] - cur) >> shift)
                            table[s] = np.clip(nxt, -qmax, qmax); valid[s] = True
                        if rga[t] and valid[qa[t]]:
                            out_np[bi, t, hi] = table[qa[t]].astype(np.float32) / float(qmax); hit_cnt += 1
                uniq_b.append(int(valid.sum()))

        y = torch.from_numpy(out_np).to(device=x.device, dtype=v.dtype) * self.v_scale.to(v.dtype) * rg.unsqueeze(-1).to(v.dtype)
        stats = {
            "write_rate_pct": float(wg[:, 1:].float().mean().item() * 100.0),
            "read_rate_pct": float(rg[:, 1:].float().mean().item() * 100.0),
            "hit_rate_pct": float(hit_cnt / max(1, tot_cnt) * 100.0),
            "avg_buckets_of_256": float(np.mean(uniq_b)),
        }
        return self.out_proj(y.reshape(B, L, self.n_heads * self.val_bits)), stats


class TernaryEMABlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, alpha: float = 0.25, sparse_gates: bool = False):
        super().__init__()
        self.n_rec = RMSNorm(d_model)
        self.dw_conv = MultiScaleCausalConv(d_model)
        self.rec_k = BitLinearA8(d_model, d_model, bias=True)
        self.rec_v = BitLinearA8(d_model, d_model, bias=False)
        horizons = torch.exp(torch.linspace(math.log(1.5), math.log(512.0), d_model))
        z_init = 1.0 / horizons
        with torch.no_grad():
            self.rec_k.bias.copy_(torch.log(z_init / (1.0 - z_init)))
        self.rec_out = BitLinearA8(d_model, d_model, bias=False)

        self.n_attn = RMSNorm(d_model)
        self.hash_attn = TernaryEMAInlineHashAttn(d_model, n_heads=n_heads, key_bits=8, val_bits=16, alpha=alpha, sparse_gates=sparse_gates)

        self.n_ff = RMSNorm(d_model)
        self.w12 = BitLinearA8(d_model, 2 * d_ff, bias=False)
        self.w3 = BitLinearA8(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor, tau: float = 0.35, match_thresh: float = 7.0,
                hard_keys: bool = True, hard_match: bool = False, use_warmup_softmax: bool = False,
                exact_sram: bool = False, quant_bits: int = 6):
        hc = F.silu(self.dw_conv(self.n_rec(x)))
        x = x + self.rec_out(parallel_mingru_scan(self.rec_k(hc), self.rec_v(hc)).to(x.dtype))
        ha = self.n_attn(x)
        if exact_sram:
            ao, st = self.hash_attn.forward_exact_ema_sram(ha, quant_bits=quant_bits)
            wr = rr = bal = torch.tensor(0.0, device=x.device)
        else:
            ao, wr, rr, bal = self.hash_attn.forward_parallel_ema(
                ha, tau=tau, match_thresh=match_thresh, hard_keys=hard_keys,
                hard_match=hard_match, use_warmup_softmax=use_warmup_softmax
            )
            st = None
        x = x + ao
        u, g = self.w12(self.n_ff(x)).chunk(2, dim=-1)
        x = x + self.w3(F.silu(u) * g)
        return x, wr, rr, bal, st


class TernaryEMAHashFormer(nn.Module):
    def __init__(self, d_model: int = 192, n_layers: int = 4, n_heads: int = 8, d_ff: int = 448,
                 alpha: float = 0.25, sparse_gates: bool = False):
        super().__init__()
        self.emb = nn.Embedding(257, d_model)
        self.emb_hi = nn.Embedding(16, 32)
        self.emb_lo = nn.Embedding(16, 32)
        self.emb_h2 = nn.Embedding(1024, 48)
        self.emb_h4 = nn.Embedding(2048, 48)
        self.emb_h8 = nn.Embedding(2048, 48)
        self.emb_d1 = nn.Embedding(256, 32)
        self.emb_d4 = nn.Embedding(256, 32)
        self.fe_proj = BitLinearA8(32 + 32 + 48 + 48 + 48 + 32 + 32 + 52, d_model, bias=False)
        self.blocks = nn.ModuleList([
            TernaryEMABlock(d_model, n_heads=n_heads, d_ff=d_ff, alpha=alpha, sparse_gates=sparse_gates)
            for _ in range(n_layers)
        ])
        self.norm = RMSNorm(d_model)
        self.head = BitLinearA8(d_model, 256, bias=False)

    def forward(self, raw_u8: torch.Tensor, tau: float = 0.35, match_thresh: float = 7.0,
                hard_keys: bool = True, hard_match: bool = False, use_warmup_softmax: bool = False,
                exact_sram: bool = False, quant_bits: int = 6):
        feats = extract_frontend_features(raw_u8)
        h = self.emb(feats["x_tok"])
        fe = torch.cat([
            self.emb_hi(feats["hi_nib"]), self.emb_lo(feats["lo_nib"]),
            self.emb_h2(feats["h2"]), self.emb_h4(feats["h4"]), self.emb_h8(feats["h8"]),
            self.emb_d1(feats["d1"]), self.emb_d4(feats["d4"]), feats["bit_feats"].to(h.dtype),
        ], dim=-1)
        h = h + self.fe_proj(fe)

        wrs, rrs, bals, stats = [], [], [], []
        use_ckpt = self.training and (raw_u8.shape[1] >= 2048) and (not exact_sram)
        for blk in self.blocks:
            if use_ckpt:
                def _fn(inp, _b=blk):
                    o, w, r, b, _ = _b(inp, tau=tau, match_thresh=match_thresh, hard_keys=hard_keys,
                                       hard_match=hard_match, use_warmup_softmax=use_warmup_softmax,
                                       exact_sram=False, quant_bits=0)
                    return o, w, r, b
                h, wr, rr, bal = ckpt.checkpoint(_fn, h, use_reentrant=False)
                st = None
            else:
                h, wr, rr, bal, st = blk(
                    h, tau=tau, match_thresh=match_thresh, hard_keys=hard_keys,
                    hard_match=hard_match, use_warmup_softmax=use_warmup_softmax,
                    exact_sram=exact_sram, quant_bits=quant_bits
                )
            wrs.append(wr); rrs.append(rr); bals.append(bal)
            if st is not None:
                stats.append(st)
        return self.head(self.norm(h)), sum(wrs) / len(wrs), sum(rrs) / len(rrs), sum(bals) / len(bals), stats

    def ternary_stats(self) -> dict:
        tot_w = zero_w = 0
        for m in self.modules():
            if isinstance(m, BitLinearA8):
                wq, _ = m.quant_weight()
                tot_w += wq.numel()
                zero_w += int((wq == 0).sum().item())
        return {
            "ternary_weights": tot_w,
            "zero_sparsity_pct": round(100.0 * zero_w / max(1, tot_w), 2),
            "packed_ternary_kb": round(tot_w * 1.585 / (8 * 1024), 1),
        }


def eval_tern_10ds(model: TernaryEMAHashFormer, test_data: dict, quant_bits: int = 6, n_blocks: int = 16) -> dict:
    model.eval()
    text5 = ["claude_raw_jsonl", "claude_transcript", "agy_raw_jsonl", "source_code", "magnifica_humanitas"]
    bin5 = ["elf_tar", "elf_sqlite3", "sqlite_db", "raw_image_512", "raw_bf16_weights"]
    ds_res = {}
    agg = [{k: [] for k in ("write_rate_pct", "read_rate_pct", "hit_rate_pct", "avg_buckets_of_256")} for _ in range(len(model.blocks))]

    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for name, arr in test_data.items():
            nb = min(len(arr) // 4096, n_blocks)
            raw_b = arr[: nb * 4096].reshape(nb, 4096)
            tot_ac, tot_hdr = 0, 0
            for bi in range(nb):
                rt = torch.from_numpy(raw_b[bi : bi + 1].astype(np.int64)).cuda()
                logits, _, _, _, lstats = model(rt, exact_sram=True, quant_bits=quant_bits)
                for li, st in enumerate(lstats):
                    for k, v in st.items():
                        agg[li][k].append(v)
                probs = torch.softmax(logits[0].float(), dim=-1).cpu().numpy()
                ac_b, _ = binary_ac_encode_block(raw_b[bi], byte_probs_to_bit_probs(probs, raw_b[bi]))
                tot_ac += ac_b; tot_hdr += 4
            ds_res[name] = round((tot_ac + tot_hdr) * 8.0 / (nb * 4096), 4)
    return {
        "quant_bits": quant_bits,
        "mean_all10": round(float(np.mean(list(ds_res.values()))), 4),
        "mean_text5": round(float(np.mean([ds_res[k] for k in text5])), 4),
        "mean_bin5": round(float(np.mean([ds_res[k] for k in bin5])), 4),
        "datasets": ds_res,
        "layer_sram_stats": [
            {"layer": li, **{k: round(float(np.mean(v)), 1) for k, v in agg[li].items()}}
            for li in range(len(model.blocks))
        ],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--d_model", type=int, default=192)
    ap.add_argument("--n_layers", type=int, default=4)
    ap.add_argument("--n_heads", type=int, default=8)
    ap.add_argument("--d_ff", type=int, default=448)
    ap.add_argument("--sparse_gates", action="store_true")
    ap.add_argument("--lam_w", type=float, default=0.005)
    ap.add_argument("--lam_r", type=float, default=0.002)
    ap.add_argument("--steps", type=int, default=3400)
    ap.add_argument("--tag", default="Ternary_W158_EMA25_FE2_4L_d192")
    args = ap.parse_args()

    if args.dry_run:
        torch.manual_seed(0)
        m = TernaryEMAHashFormer(d_model=96, n_layers=2, n_heads=4, d_ff=192, sparse_gates=True).eval()
        raw = torch.randint(0, 256, (2, 128))
        with torch.no_grad():
            o1, _, _, _, _ = m(raw, hard_keys=True, hard_match=True, exact_sram=False)
            o_hw, _, _, _, _ = m(raw, exact_sram=True, quant_bits=0)
        print(f"TERNARY DRY RUN OK! sram_diff={(o1 - o_hw).abs().max().item():.1e} | stats={m.ternary_stats()}")
        return

    tot_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    torch.cuda.set_per_process_memory_fraction(0.28 if tot_gb > 40 else 0.90)
    t0 = time.perf_counter()
    raw_mm = np.memmap(DATA_DIR / "_fpga_big_train_200mb.bin", dtype=np.uint8, mode="r")
    n_blocks = len(raw_mm) // 4096
    test_data = {n: np.array(np.frombuffer(Path(p).read_bytes()[:65536], dtype=np.uint8)[:65536], copy=True) for n, p in TEST_FILES.items()}

    torch.manual_seed(42)
    model = TernaryEMAHashFormer(
        d_model=args.d_model, n_layers=args.n_layers, n_heads=args.n_heads,
        d_ff=args.d_ff, alpha=0.25, sparse_gates=args.sparse_gates
    ).cuda()
    n_params = sum(p.numel() for p in model.parameters())
    tstats = model.ternary_stats()
    print(f"\n=== [{args.tag}] W1.58 Ternary x A8 | params={n_params/1e6:.2f}M | packed_W={tstats['packed_ternary_kb']} KB | sparse={args.sparse_gates} ===", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=3.0e-3, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=1.5e-4)
    rng = np.random.default_rng(77)

    l1024_steps = int(args.steps * 0.80)
    model.train()
    ema = None
    for step in range(1, args.steps + 1):
        frac = (step - 1) / max(1, args.steps - 1)
        use_warmup = (frac <= 0.25)
        tau = 1.00 * ((0.20 / 1.00) ** frac)
        hard_keys = (step > 350)
        hard_match = (frac > 0.25)
        sp_ramp = min(1.0, max(0.0, (step - 1000) / 1000.0)) if args.sparse_gates else 0.0

        bs, L, grad_accum = (8, 1024, 1) if step <= l1024_steps else (1, 4096, 2)
        opt.zero_grad(set_to_none=True)
        ce_val = wr_val = rr_val = bal_val = 0.0
        for _ in range(grad_accum):
            blks = rng.integers(0, n_blocks, size=bs)
            if L < 4096:
                offs = rng.integers(0, 4096 - L + 1, size=bs)
                raw_batch = np.stack([raw_mm[b * 4096 + o : b * 4096 + o + L] for b, o in zip(blks, offs)])
            else:
                raw_batch = np.stack([raw_mm[b * 4096 : (b + 1) * 4096] for b in blks])
            rt = torch.from_numpy(raw_batch.astype(np.int64)).cuda()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits, wr, rr, bal, _ = model(
                    rt, tau=tau, match_thresh=7.0, hard_keys=hard_keys,
                    hard_match=hard_match, use_warmup_softmax=use_warmup, exact_sram=False
                )
                ce_bpb = F.cross_entropy(logits.reshape(-1, 256), rt.reshape(-1)) / math.log(2.0)
                loss = (ce_bpb + 0.02 * bal + sp_ramp * (args.lam_w * wr + args.lam_r * rr)) / grad_accum
            loss.backward()
            ce_val += ce_bpb.item() / grad_accum
            wr_val += wr.item() / grad_accum
            rr_val += rr.item() / grad_accum
            bal_val += bal.item() / grad_accum

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        ema = ce_val if ema is None else 0.95 * ema + 0.05 * ce_val
        if step % 680 == 0 or step == l1024_steps or step == args.steps:
            ts = model.ternary_stats()
            print(f"  [{args.tag}] step {step:4d}/{args.steps} | L={L:4d} | ema={ema:.4f} | "
                  f"W={wr_val*100:4.1f}% R={rr_val*100:4.1f}% zero_w={ts['zero_sparsity_pct']:.1f}% | {time.perf_counter()-t0:.1f}s", flush=True)

    torch.save(model.state_dict(), RESULTS_DIR / f"{args.tag}.pt")
    tstats = model.ternary_stats()
    hw_q6 = eval_tern_10ds(model, test_data, quant_bits=6, n_blocks=16)
    hw_q4 = eval_tern_10ds(model, test_data, quant_bits=4, n_blocks=16)
    hw_q3 = eval_tern_10ds(model, test_data, quant_bits=3, n_blocks=16)
    hw_q2 = eval_tern_10ds(model, test_data, quant_bits=2, n_blocks=16)
    print(f"\n==> [{args.tag}] W1.58 TERNARY x A8 ({tstats['packed_ternary_kb']} KB W, {tstats['zero_sparsity_pct']}% zeros!):", flush=True)
    print(f"    INT6 EMA (96 KB) : all10={hw_q6['mean_all10']:.4f} (text5={hw_q6['mean_text5']:.4f}, bin5={hw_q6['mean_bin5']:.4f})", flush=True)
    print(f"    INT4 EMA (64 KB) : all10={hw_q4['mean_all10']:.4f} (text5={hw_q4['mean_text5']:.4f}, bin5={hw_q4['mean_bin5']:.4f})", flush=True)
    print(f"    INT3 EMA (48 KB) : all10={hw_q3['mean_all10']:.4f} (text5={hw_q3['mean_text5']:.4f}, bin5={hw_q3['mean_bin5']:.4f})", flush=True)
    print(f"    INT2 SAT (32 KB) : all10={hw_q2['mean_all10']:.4f} (text5={hw_q2['mean_text5']:.4f}, bin5={hw_q2['mean_bin5']:.4f})", flush=True)
    for k, v in hw_q6["datasets"].items():
        print(f"    {k:20s}: int6={v:.4f} | int4={hw_q4['datasets'][k]:.4f} | int3={hw_q3['datasets'][k]:.4f} | int2={hw_q2['datasets'][k]:.4f}", flush=True)

    out_path = RESULTS_DIR / f"{args.tag}_results.json"
    out_path.write_text(json.dumps({
        "tag": args.tag, "n_params": n_params, "ternary_stats": tstats,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "exact_ema_int6_16blk": hw_q6, "exact_ema_int4_16blk": hw_q4,
        "exact_ema_int3_16blk": hw_q3, "exact_ema_int2_16blk": hw_q2,
    }, indent=2))
    print(f"Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
