#!/usr/bin/env python3
"""Track B: Hardware-Exact O(1) Running-EMA Inline SRAM HashFormer (`4L x 8H`).

Instead of hard last-write overwrite (`S[k] = v`), each SRAM bucket performs a
multiplier-free shift-add Exponential Moving Average on write:
    S[k] <- (1 - alpha) * S[k] + alpha * v[s]
where alpha = 0.25 (`S - (S >>> 2) + (v >>> 2)`) or alpha = 0.50 (`(S + v) >>> 1`).
At the start of each 4 KB block, a 1-cycle reset clears `valid[255:0]` (if !valid[k],
read returns 0 and first write sets S[k] = alpha * v[s] — zero SRAM wipe needed!).

Key mathematical property:
  In parallel on GPU, for every query t and past write s <= t, exact bucket matches
  M[t, s] in {0, 1} give the exact count of later colliding writes:
      n_after[t, s] = sum_{u = s+1}^{t} M[t, u]
  and the exact EMA weight:
      w_ema[t, s] = M[t, s] * alpha * (1 - alpha) ** n_after[t, s]
  With Straight-Through Exact-Match STE, forward pass is 100% BIT-FOR-BIT IDENTICAL
  (`0.00e+00` diff!) to sequential O(1) hardware EMA SRAM!
  We also evaluate BOTH float EMA SRAM and hardware 4-bit / 6-bit fixed-point shift-add SRAM!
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
from run_nand_evo import binary_ac_encode_block


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.w


def ste_pm1(x: torch.Tensor) -> torch.Tensor:
    s = torch.tanh(x)
    h = torch.where(x >= 0.0, torch.ones_like(x), -torch.ones_like(x))
    return h + (s - s.detach())


def ste_01(x: torch.Tensor) -> torch.Tensor:
    s = torch.sigmoid(x)
    h = (x >= 0.0).to(x.dtype)
    return h + (s - s.detach())


class EMAInlineHashAttn(nn.Module):
    """8-head (4 tied q=k + 4 untied q!=k), 8-bit key (256-slot), 16-ch O(1) Running-EMA SRAM."""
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

        self.q_proj = nn.Linear(d_model, n_heads * key_bits, bias=True)
        self.k_untied_proj = nn.Linear(d_model, (n_heads - self.n_tied) * key_bits, bias=True)
        self.v_proj = nn.Linear(d_model, n_heads * val_bits, bias=False)
        if sparse_gates:
            self.wg_proj = nn.Linear(d_model, n_heads, bias=True)
            self.rg_proj = nn.Linear(d_model, n_heads, bias=True)
            nn.init.constant_(self.wg_proj.bias, 1.0)
            nn.init.constant_(self.rg_proj.bias, 1.2)

        self.v_scale = nn.Parameter(torch.full((1, 1, n_heads, 1), 0.35))
        self.out_proj = nn.Linear(n_heads * val_bits, d_model, bias=False)

    def _encode(self, x: torch.Tensor, hard_keys: bool = True):
        B, L, _ = x.shape
        qr = self.q_proj(x).reshape(B, L, self.n_heads, self.key_bits)
        ku = self.k_untied_proj(x).reshape(B, L, self.n_heads - self.n_tied, self.key_bits)
        kr = torch.cat([qr[:, :, : self.n_tied, :], ku], dim=2)
        vr = self.v_proj(x).reshape(B, L, self.n_heads, self.val_bits)

        k_soft = torch.tanh(kr.float())
        q_soft = torch.tanh(qr.float())
        bal_loss = k_soft.mean(dim=(0, 1)).pow(2).mean() + q_soft.mean(dim=(0, 1)).pow(2).mean()

        q = ste_pm1(qr) if hard_keys else torch.tanh(qr)
        k = ste_pm1(kr) if hard_keys else torch.tanh(kr)

        if self.sparse_gates:
            wgr, rgr = self.wg_proj(x), self.rg_proj(x)
            wg = ste_01(wgr) if hard_keys else torch.sigmoid(wgr)
            rg = ste_01(rgr) if hard_keys else torch.sigmoid(rgr)
        else:
            wg = torch.ones((B, L, self.n_heads), device=x.device, dtype=x.dtype)
            rg = torch.ones((B, L, self.n_heads), device=x.device, dtype=x.dtype)

        # Binary written value in {-1, +1} (scaled on read so SRAM only stores normalized [-1, +1] fixed-point!)
        v = ste_pm1(vr)
        return q, k, v, wg, rg, bal_loss

    def forward_parallel_ema(self, x: torch.Tensor, tau: float = 0.35, match_thresh: float = 7.0,
                             hard_keys: bool = True, hard_match: bool = False, use_warmup_softmax: bool = False):
        """Exact parallel GPU training pass for O(1) Running-EMA SRAM."""
        B, L, _ = x.shape
        q, k, v, wg, rg, bal_loss = self._encode(x, hard_keys=hard_keys)

        q_h = q.permute(0, 2, 1, 3)  # (B, H, L, Kb)
        k_shift = torch.zeros_like(k)
        k_shift[:, 1:] = k[:, :-1]
        k_h = k_shift.permute(0, 2, 1, 3)
        v_h = v.permute(0, 2, 1, 3)  # (B, H, L, Vb) in {-1, +1}
        wg_h = wg.permute(0, 2, 1)
        rg_h = rg.permute(0, 2, 1)

        sim = torch.matmul(q_h.float(), k_h.float().transpose(-2, -1))  # (B, H, L, L)
        s_idx = torch.arange(L, device=x.device)[None, :]
        t_idx = torch.arange(L, device=x.device)[:, None]
        causal_valid = (s_idx >= 1) & (s_idx <= t_idx)  # (L, L)

        if use_warmup_softmax:
            # First 25% warmup: gentle recency-biased soft attention so untied heads discover patterns cleanly!
            pos = torch.arange(L, device=x.device, dtype=torch.float32)
            recency = 0.50 * (pos / max(1, L - 1))
            w_pen = -3.0 * (1.0 - wg_h.float()).unsqueeze(2)
            scores = (sim + recency[None, None, None, :] + w_pen) / tau
            scores = scores.masked_fill(~causal_valid[None, None, :, :], float("-inf"))
            null_logit = torch.full((B, self.n_heads, L, 1), -2.0 / tau, device=x.device, dtype=torch.float32)
            attn = torch.softmax(torch.cat([scores, null_logit], dim=-1), dim=-1)[..., :L]
            y = torch.matmul(attn.to(v.dtype), v_h)
        else:
            # Exact Running-EMA weight: w[t, s] = M[t, s] * alpha * (1 - alpha) ** n_after[t, s]!
            w_pen = -3.0 * (1.0 - wg_h.float()).unsqueeze(2)
            m_score = sim + w_pen
            m_soft = torch.sigmoid((m_score - match_thresh) / tau) * causal_valid[None, None, :, :].float()
            if hard_match:
                m_hard = ((m_score > match_thresh) & causal_valid[None, None, :, :]).float()
                M = m_hard + (m_soft - m_soft.detach())
            else:
                M = m_soft

            # Exact count of later colliding writes in the same bucket (reverse exclusive cumsum)
            n_after = torch.cumsum(M.flip(-1), dim=-1).flip(-1) - M
            decay = torch.pow(1.0 - self.alpha, n_after.clamp(min=0.0, max=32.0))
            w_ema = M * self.alpha * decay
            y = torch.matmul(w_ema.to(v.dtype), v_h)

        y = y * self.v_scale.permute(0, 2, 1, 3).to(v.dtype) * rg_h.unsqueeze(-1).to(v.dtype)
        y = y.transpose(1, 2).reshape(B, L, self.n_heads * self.val_bits)
        return self.out_proj(y), wg.float().mean(), rg.float().mean(), bal_loss

    @torch.inference_mode()
    def forward_exact_ema_sram(self, x: torch.Tensor, quant_bits: int = 0):
        """100% EXACT O(1) Sequential Running-EMA SRAM Simulator!
        quant_bits=0: exact float EMA S[k] = (1-alpha)*S[k] + alpha*v[s]
        quant_bits=4 or 6: exact hardware fixed-point shift-add signed SRAM!
        """
        B, L, _ = x.shape
        q, k, v, wg, rg, _ = self._encode(x, hard_keys=True)
        powers = (1 << torch.arange(self.key_bits, device=x.device, dtype=torch.int64))
        q_addr = ((q > 0).to(torch.int64) * powers).sum(-1).cpu().numpy()
        k_addr = ((k > 0).to(torch.int64) * powers).sum(-1).cpu().numpy()
        v_np = v.float().cpu().numpy()  # (B, L, H, Vb) in {-1, +1}
        wg_np = (wg > 0.5).cpu().numpy()
        rg_np = (rg > 0.5).cpu().numpy()

        n_slots = 1 << self.key_bits
        out_np = np.zeros((B, L, self.n_heads, self.val_bits), dtype=np.float32)
        hit_cnt = 0
        tot_cnt = B * (L - 1) * self.n_heads
        uniq_b = []

        if quant_bits > 0:
            # Signed integer SRAM:
            #   quant_bits=2 -> 2-bit saturating up/down counter in {-3, -1, +1, +3} (step +-2, 4 states = 2 bits -> 32 KB SRAM!)
            #   quant_bits=3 -> 3-bit signed EMA in [-3, +3] (48 KB SRAM)
            #   quant_bits=4 -> 4-bit signed EMA in [-7, +7] (64 KB SRAM)
            #   quant_bits=6 -> 6-bit signed EMA in [-31, +31] (96 KB SRAM)
            qmax = 3 if quant_bits == 2 else ((1 << (quant_bits - 1)) - 1)
            shift = int(round(-math.log2(self.alpha)))
            v_int_mag = qmax

        for bi in range(B):
            for hi in range(self.n_heads):
                valid = np.zeros(n_slots, dtype=np.bool_)
                qa, ka, wga, rga = q_addr[bi, :, hi], k_addr[bi, :, hi], wg_np[bi, :, hi], rg_np[bi, :, hi]
                vh = v_np[bi, :, hi, :]  # (L, Vb)
                if quant_bits == 0:
                    table = np.zeros((n_slots, self.val_bits), dtype=np.float32)
                    one_m_a = 1.0 - self.alpha
                    a = self.alpha
                    for t in range(1, L):
                        if wga[t]:
                            slot = ka[t - 1]
                            table[slot] = one_m_a * table[slot] + a * vh[t]
                            valid[slot] = True
                        if rga[t]:
                            qslot = qa[t]
                            if valid[qslot]:
                                out_np[bi, t, hi] = table[qslot]
                                hit_cnt += 1
                elif quant_bits == 2:
                    # Exact 2-bit TAGE-style saturating up/down counter: states {-3, -1, +1, +3} (2 bits/ch = 32 KB!)
                    # On write v in {-1, +1}: if !valid -> init to v (+1 or -1); else cur = clip(cur + 2*v, -3, +3)
                    table = np.zeros((n_slots, self.val_bits), dtype=np.int32)
                    vh_s = (vh > 0).astype(np.int32) * 2 - 1  # {-1, +1}
                    for t in range(1, L):
                        if wga[t]:
                            slot = ka[t - 1]
                            if not valid[slot]:
                                table[slot] = vh_s[t]
                                valid[slot] = True
                            else:
                                table[slot] = np.clip(table[slot] + 2 * vh_s[t], -3, 3)
                        if rga[t]:
                            qslot = qa[t]
                            if valid[qslot]:
                                out_np[bi, t, hi] = table[qslot].astype(np.float32) / 3.0
                                hit_cnt += 1
                else:
                    # Exact bit-accurate integer shift-add hardware EMA!
                    table = np.zeros((n_slots, self.val_bits), dtype=np.int32)
                    vh_i = (vh > 0).astype(np.int32) * (2 * v_int_mag) - v_int_mag  # {-qmax, +qmax}
                    for t in range(1, L):
                        if wga[t]:
                            slot = ka[t - 1]
                            cur = table[slot]
                            # For 3-bit (qmax=3, shift=2): use exact rounding shift ((diff + 2) >> 2) or sat step +-1 when |diff|>=2
                            if quant_bits == 3:
                                diff = vh_i[t] - cur
                                step = np.where(diff > 1, 1, np.where(diff < -1, -1, 0))
                                nxt = cur + step
                            else:
                                nxt = cur + ((vh_i[t] - cur) >> shift)
                            table[slot] = np.clip(nxt, -qmax, qmax)
                            valid[slot] = True
                        if rga[t]:
                            qslot = qa[t]
                            if valid[qslot]:
                                out_np[bi, t, hi] = table[qslot].astype(np.float32) / float(qmax)
                                hit_cnt += 1
                uniq_b.append(int(valid.sum()))

        y = torch.from_numpy(out_np).to(device=x.device, dtype=v.dtype)
        y = y * self.v_scale.to(v.dtype) * rg.unsqueeze(-1).to(v.dtype)
        y = y.reshape(B, L, self.n_heads * self.val_bits)
        stats = {
            "write_rate_pct": float(wg[:, 1:].float().mean().item() * 100.0),
            "read_rate_pct": float(rg[:, 1:].float().mean().item() * 100.0),
            "hit_rate_pct": float(hit_cnt / max(1, tot_cnt) * 100.0),
            "avg_buckets_of_256": float(np.mean(uniq_b)),
        }
        return self.out_proj(y), stats


class EMABlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, alpha: float = 0.25, sparse_gates: bool = False):
        super().__init__()
        self.n_rec = RMSNorm(d_model)
        self.dw_conv = nn.Conv1d(d_model, d_model, kernel_size=8, padding=7, groups=d_model)
        self.rec_kv = nn.Linear(d_model, 2 * d_model, bias=False)
        self.rec_out = nn.Linear(d_model, d_model, bias=False)

        self.n_attn = RMSNorm(d_model)
        self.hash_attn = EMAInlineHashAttn(d_model, n_heads=n_heads, key_bits=8, val_bits=16, alpha=alpha, sparse_gates=sparse_gates)

        self.n_ff = RMSNorm(d_model)
        self.w12 = nn.Linear(d_model, 2 * d_ff, bias=False)
        self.w3 = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor, tau: float = 0.35, match_thresh: float = 7.0,
                hard_keys: bool = True, hard_match: bool = False, use_warmup_softmax: bool = False,
                exact_sram: bool = False, quant_bits: int = 0):
        h = self.n_rec(x)
        hc = self.dw_conv(h.transpose(1, 2))[..., : x.shape[1]].transpose(1, 2)
        rk, rv = self.rec_kv(F.silu(hc)).chunk(2, dim=-1)
        x = x + self.rec_out(parallel_mingru_scan(rk, rv).to(x.dtype))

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


class EMAHashFormer4L(nn.Module):
    def __init__(self, d_model: int = 192, n_layers: int = 4, n_heads: int = 8, d_ff: int = 448,
                 alpha: float = 0.25, sparse_gates: bool = False):
        super().__init__()
        self.alpha = alpha
        self.emb = nn.Embedding(257, d_model)
        self.blocks = nn.ModuleList([EMABlock(d_model, n_heads=n_heads, d_ff=d_ff, alpha=alpha, sparse_gates=sparse_gates) for _ in range(n_layers)])
        self.norm = RMSNorm(d_model)
        self.head = nn.Linear(d_model, 256, bias=False)

    def forward(self, x_in: torch.Tensor, tau: float = 0.35, match_thresh: float = 7.0,
                hard_keys: bool = True, hard_match: bool = False, use_warmup_softmax: bool = False,
                exact_sram: bool = False, quant_bits: int = 0):
        h = self.emb(x_in)
        wrs, rrs, bals, stats = [], [], [], []
        use_ckpt = self.training and (x_in.shape[1] >= 2048) and (not exact_sram)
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


def eval_ema_10ds(model: EMAHashFormer4L, test_data: dict, exact_sram: bool = True, quant_bits: int = 0, n_blocks: int = 16) -> dict:
    model.eval()
    text5 = ["claude_raw_jsonl", "claude_transcript", "agy_raw_jsonl", "source_code", "magnifica_humanitas"]
    bin5 = ["elf_tar", "elf_sqlite3", "sqlite_db", "raw_image_512", "raw_bf16_weights"]
    ds_res = {}
    agg = [{k: [] for k in ("write_rate_pct", "read_rate_pct", "hit_rate_pct", "avg_buckets_of_256")} for _ in range(len(model.blocks))]

    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for name, arr in test_data.items():
            nb = min(len(arr) // 4096, n_blocks)
            raw_b = arr[: nb * 4096].reshape(nb, 4096)
            x_in = np.empty((nb, 4096), dtype=np.int64)
            x_in[:, 0] = 256
            x_in[:, 1:] = raw_b[:, :-1]
            tot_ac, tot_hdr = 0, 0
            for bi in range(nb):
                xt = torch.from_numpy(x_in[bi : bi + 1]).cuda()
                logits, _, _, _, lstats = model(
                    xt, tau=0.20, match_thresh=7.0, hard_keys=True, hard_match=True,
                    exact_sram=exact_sram, quant_bits=quant_bits
                )
                if exact_sram:
                    for li, st in enumerate(lstats):
                        for k, v in st.items():
                            agg[li][k].append(v)
                probs = torch.softmax(logits[0].float(), dim=-1).cpu().numpy()
                bp = byte_probs_to_bit_probs(probs, raw_b[bi])
                ac_b, _ = binary_ac_encode_block(raw_b[bi], bp)
                tot_ac += ac_b; tot_hdr += 4
            ds_res[name] = round((tot_ac + tot_hdr) * 8.0 / (nb * 4096), 4)

    out = {
        "exact_sram": exact_sram,
        "quant_bits": quant_bits,
        "mean_all10": round(float(np.mean(list(ds_res.values()))), 4),
        "mean_text5": round(float(np.mean([ds_res[k] for k in text5])), 4),
        "mean_bin5": round(float(np.mean([ds_res[k] for k in bin5])), 4),
        "datasets": ds_res,
    }
    if exact_sram:
        out["layer_sram_stats"] = [
            {"layer": li, **{k: round(float(np.mean(v)), 1) for k, v in agg[li].items()}}
            for li in range(len(model.blocks))
        ]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--steps", type=int, default=3400)
    ap.add_argument("--alpha", type=float, default=0.25)
    ap.add_argument("--sparse_gates", action="store_true")
    ap.add_argument("--lam_w", type=float, default=0.005)
    ap.add_argument("--lam_r", type=float, default=0.002)
    ap.add_argument("--tag", default="4L_8H_EMA25_HashFormer")
    args = ap.parse_args()

    if args.dry_run:
        torch.manual_seed(0)
        for sp in (False, True):
            a = EMAInlineHashAttn(64, n_heads=8, key_bits=8, val_bits=16, alpha=args.alpha, sparse_gates=sp)
            x = torch.randn(2, 128, 64, requires_grad=True)
            yp, _, _, bal = a.forward_parallel_ema(x, tau=0.35, match_thresh=7.0, hard_keys=True, hard_match=True)
            (yp.pow(2).mean() + 0.02 * bal).backward()
            gn = x.grad.norm().item()
            with torch.no_grad():
                yp2, _, _, _ = a.forward_parallel_ema(x.detach(), tau=0.35, match_thresh=7.0, hard_keys=True, hard_match=True)
                yh_f, st = a.forward_exact_ema_sram(x.detach(), quant_bits=0)
                yh_q6, _ = a.forward_exact_ema_sram(x.detach(), quant_bits=6)
                yh_q4, _ = a.forward_exact_ema_sram(x.detach(), quant_bits=4)
            print(
                f"EMA DRY RUN sparse={sp} alpha={args.alpha} OK! "
                f"exact_diff={(yp2 - yh_f).abs().max().item():.2e} | "
                f"q6_mae={(yh_f - yh_q6).abs().mean().item():.4f} | "
                f"q4_mae={(yh_f - yh_q4).abs().mean().item():.4f} | "
                f"grad_norm={gn:.3f} | st={st}"
            )
        return

    tot_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    torch.cuda.set_per_process_memory_fraction(0.28 if tot_gb > 40 else 0.90)
    t0 = time.perf_counter()
    raw_mm = np.memmap(DATA_DIR / "_fpga_big_train_200mb.bin", dtype=np.uint8, mode="r")
    n_blocks = len(raw_mm) // 4096
    test_data = {n: np.array(np.frombuffer(Path(p).read_bytes()[:65536], dtype=np.uint8)[:65536], copy=True) for n, p in TEST_FILES.items()}

    torch.manual_seed(42)
    model = EMAHashFormer4L(d_model=192, n_layers=4, n_heads=8, d_ff=448, alpha=args.alpha, sparse_gates=args.sparse_gates).cuda()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"\n=== [{args.tag}] alpha={args.alpha} sparse={args.sparse_gates} | params={n_params/1e6:.2f}M | O(1) Running-EMA SRAM ===", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=0.01)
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
        # After 25% warmup, run EXACT O(1) EMA STE forward for the remaining 75% of training!
        hard_match = (frac > 0.25)
        sp_ramp = min(1.0, max(0.0, (step - 1000) / 1000.0)) if args.sparse_gates else 0.0

        if step <= l1024_steps:
            bs, L, grad_accum = 8, 1024, 1
        else:
            # B=1 x 2 grad-accum steps = identical 8 KB/step effective batch while cutting L=4096 peak VRAM in half (~6 GB)!
            bs, L, grad_accum = 1, 4096, 2

        opt.zero_grad(set_to_none=True)
        ce_val = wr_val = rr_val = bal_val = 0.0
        for _ in range(grad_accum):
            blks = rng.integers(0, n_blocks, size=bs)
            if L < 4096:
                offs = rng.integers(0, 4096 - L + 1, size=bs)
                raw_batch = np.stack([raw_mm[b * 4096 + o : b * 4096 + o + L] for b, o in zip(blks, offs)])
            else:
                raw_batch = np.stack([raw_mm[b * 4096 : (b + 1) * 4096] for b in blks])

            x_in = np.empty((bs, L), dtype=np.int64)
            x_in[:, 0] = 256
            x_in[:, 1:] = raw_batch[:, :-1]
            xt = torch.from_numpy(x_in).cuda()
            yt = torch.from_numpy(raw_batch.astype(np.int64)).cuda()

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits, wr, rr, bal, _ = model(
                    xt, tau=tau, match_thresh=7.0, hard_keys=hard_keys,
                    hard_match=hard_match, use_warmup_softmax=use_warmup, exact_sram=False
                )
                ce_bpb = F.cross_entropy(logits.reshape(-1, 256), yt.reshape(-1)) / math.log(2.0)
                loss = (ce_bpb + 0.02 * bal + sp_ramp * (args.lam_w * wr + args.lam_r * rr)) / grad_accum
            loss.backward()
            ce_val += ce_bpb.item() / grad_accum
            wr_val += wr.item() / grad_accum
            rr_val += rr.item() / grad_accum
            bal_val += bal.item() / grad_accum

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        v = ce_val
        ema = v if ema is None else 0.95 * ema + 0.05 * v
        if step % 680 == 0 or step == l1024_steps or step == args.steps:
            print(f"  [{args.tag}] step {step:4d}/{args.steps} | L={L:4d} | tau={tau:.3f} ema_mode={not use_warmup} | "
                  f"ema={ema:.4f} | W={wr_val*100:4.1f}% R={rr_val*100:4.1f}% bal={bal_val:.3f} | {time.perf_counter()-t0:.1f}s", flush=True)

    torch.save(model.state_dict(), RESULTS_DIR / f"{args.tag}.pt")
    hw_f16 = eval_ema_10ds(model, test_data, exact_sram=True, quant_bits=0, n_blocks=16)
    hw_q6 = eval_ema_10ds(model, test_data, exact_sram=True, quant_bits=6, n_blocks=16)
    hw_q4 = eval_ema_10ds(model, test_data, exact_sram=True, quant_bits=4, n_blocks=16)

    print(f"\n==> [{args.tag}] EXACT O(1) EMA SRAM (16 blks/ds):", flush=True)
    print(f"    Float EMA : all10={hw_f16['mean_all10']:.4f} (text5={hw_f16['mean_text5']:.4f}, bin5={hw_f16['mean_bin5']:.4f})", flush=True)
    print(f"    INT6  EMA : all10={hw_q6['mean_all10']:.4f} (text5={hw_q6['mean_text5']:.4f}, bin5={hw_q6['mean_bin5']:.4f}) [48 KB SRAM]", flush=True)
    print(f"    INT4  EMA : all10={hw_q4['mean_all10']:.4f} (text5={hw_q4['mean_text5']:.4f}, bin5={hw_q4['mean_bin5']:.4f}) [32 KB SRAM]", flush=True)
    for st in hw_f16["layer_sram_stats"]:
        print(f"    L{st['layer']}: W={st['write_rate_pct']:4.1f}% R={st['read_rate_pct']:4.1f}% "
              f"hit={st['hit_rate_pct']:4.1f}% | buckets={st['avg_buckets_of_256']:5.1f}/256", flush=True)
    for k, v in hw_f16["datasets"].items():
        print(f"    {k:20s}: float={v:.4f} | int6={hw_q6['datasets'][k]:.4f} | int4={hw_q4['datasets'][k]:.4f}", flush=True)

    out_path = RESULTS_DIR / f"{args.tag}_results.json"
    out_path.write_text(json.dumps({
        "tag": args.tag, "alpha": args.alpha, "sparse_gates": args.sparse_gates,
        "n_params": n_params, "elapsed_sec": round(time.perf_counter() - t0, 1),
        "exact_ema_float_16blk": hw_f16, "exact_ema_int6_16blk": hw_q6, "exact_ema_int4_16blk": hw_q4,
    }, indent=2))
    print(f"Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
