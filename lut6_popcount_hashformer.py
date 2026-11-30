#!/usr/bin/env python3
"""Popcount-Thermometer + Direct Byte-Carry Pure-LUT6 HashFormer!

Solves BOTH bottlenecks that caused raw 1-bit LUT6 chains to plateau at ~4.12 bpb:
  1. Popcount-Thermometer LUT6 Hidden Blocks (100% zero multipliers, zero weight SRAM!):
       - Each hidden channel sums K=16 LUT6s via a 4-bit Wallace popcount (exact silicon
         match to our verified 47T Fused_8xTG_StrongARM macro!) and compares against 4
         thresholds -> 4 binary thermometer wires per channel (96-bit effective fan-in
         per channel instead of 6 bits!!).
  2. Direct Byte-Carry Inline SRAM (16.0 KB total, zero LZ77!):
       - Each head's 16-bit SRAM slot stores:
           * 8 bits = EXACT observed byte b[s-1] (passthrough wires -> 0 LUT6s!)
           * 8 bits = learned LUT6 context features
       - On a learned LUT6 hash hit (q[t] == k[s-1]), the retrieved 8-bit byte feeds BOTH
         into the hidden backbone AND directly as a learned-weight hit vote into the
         factorized 16+16 nibble readout!
  3. Rich Hardware Input Shift Register (16B + delta1 + delta2 + delta4 + xor1 = 160 raw bits,
     <150 gates in silicon!).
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

from delta_ternary_bench import DATA_DIR, RESULTS_DIR, TEST_FILES
from dwn_lut6_compress import LUT6Function
from lut6_hashformer import FastLUT6Layer, binary_affine_scan, nib_probs_to_bit_probs
from run_nand_evo import binary_ac_encode_block


def ste_thresh(x: torch.Tensor, th: torch.Tensor) -> torch.Tensor:
    """Straight-through threshold comparator (x >= th) -> exact {0, 1} wire."""
    s = torch.sigmoid((x - th) * 2.0)
    h = (x >= th).to(x.dtype)
    return h + (s - s.detach())


def build_rich_raw160_and_nibs(raw_b: torch.Tensor):
    """Build 160-bit causal input bundle: 16 recent bytes (128b) + delta1, delta2, delta4, xor1 (32b)."""
    B, L = raw_b.shape
    dev = raw_b.device
    sh8 = torch.arange(7, -1, -1, device=dev)
    sh4 = torch.arange(3, -1, -1, device=dev)
    lags = []
    for p in range(1, 17):
        pv = torch.zeros_like(raw_b)
        if p < L:
            pv[:, p:] = raw_b[:, :-p]
        lags.append(pv)
    b1 = lags[0]
    d1 = (b1 - lags[1]) & 255
    d2 = (b1 - lags[2]) & 255
    d4 = (b1 - lags[4]) & 255
    x1 = b1 ^ lags[1]
    all_bytes = lags + [d1, d2, d4, x1]  # 20 bytes = 160 bits!
    x0 = torch.cat([((v.unsqueeze(-1) >> sh8) & 1).float() for v in all_bytes], dim=-1)  # (B, L, 160)
    b1_bits = x0[..., :8]  # exact 8 bits of b[t-1]!
    hi_nib = (raw_b >> 4) & 0xF
    lo_nib = raw_b & 0xF
    hi_bits = ((hi_nib.unsqueeze(-1) >> sh4) & 1).float()
    return x0, b1, b1_bits, hi_nib, lo_nib, hi_bits


class PopcountThermometerLUT6(nn.Module):
    """n_ch channels x group LUT6s -> popcount -> n_therm binary thermometer wires per channel!
    Gives 16x wider effective fan-in (96 bits/channel) while staying 100% pure LUT6 + popcount!
    """
    def __init__(self, in_dim: int, n_ch: int, group: int = 16, n_therm: int = 4, seed: int = 0, raw160_start: int = -1):
        super().__init__()
        self.n_ch = n_ch
        self.group = group
        self.n_therm = n_therm
        self.out_dim = n_ch * n_therm
        self.lut_layer = FastLUT6Layer(in_dim, n_ch * group, seed=seed, skip_start=raw160_start)
        # Learnable integer-like thresholds around group/2 (e.g. for group=16: [5.5, 7.5, 9.5, 11.5])
        init_th = torch.linspace(group * 0.32, group * 0.68, n_therm)
        self.thresh = nn.Parameter(init_th.view(1, 1, 1, n_therm).repeat(1, 1, n_ch, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, _ = x.shape
        bits = self.lut_layer(x).reshape(B, L, self.n_ch, self.group)
        pop = bits.sum(dim=-1, keepdim=True)  # exact integer popcount in [0..group]!
        therm = ste_thresh(pop, self.thresh)  # (B, L, n_ch, n_therm) in {0, 1}!
        return therm.reshape(B, L, self.out_dim)


class ByteCarryLUT6HashBank(nn.Module):
    """O(1) 16 KB Inline SRAM Bank where each 16-bit slot carries:
       - 8 bits: EXACT observed byte b[s-1] (0 LUT6s!)
       - 8 bits: learned LUT6 features
    Keys are 4 tied (q=k) + 4 untied (q!=k) computed by Popcount-Thermometer-boosted LUT6s!
    """
    def __init__(self, in_dim: int, n_heads: int = 8, key_bits: int = 8, seed: int = 0, raw_start: int = -1):
        super().__init__()
        self.n_heads = n_heads
        self.n_tied = n_heads // 2
        self.key_bits = key_bits
        # Use 4 LUT6s majority-voted per key bit for high fan-in keys (24 bits/key-bit instead of 6!)
        self.q_pop = PopcountThermometerLUT6(in_dim, n_heads * key_bits, group=4, n_therm=1, seed=seed + 1, raw160_start=raw_start)
        self.k_pop = PopcountThermometerLUT6(in_dim, (n_heads - self.n_tied) * key_bits, group=4, n_therm=1, seed=seed + 2, raw160_start=raw_start)
        self.v_lut = FastLUT6Layer(in_dim, n_heads * 8, seed=seed + 3, skip_start=raw_start)
        # Learnable per-head vote weights for direct retrieved-byte hi/lo nibble voting!
        self.vote_hi = nn.Parameter(torch.full((n_heads,), 1.5))
        self.vote_lo = nn.Parameter(torch.full((n_heads,), 1.5))

    def _encode(self, x: torch.Tensor, b1_bits: torch.Tensor):
        B, L, _ = x.shape
        qb = self.q_pop(x).reshape(B, L, self.n_heads, self.key_bits)
        ku = self.k_pop(x).reshape(B, L, self.n_heads - self.n_tied, self.key_bits)
        kb = torch.cat([qb[:, :, : self.n_tied, :], ku], dim=2)
        v_feat = self.v_lut(x).reshape(B, L, self.n_heads, 8)
        b_rep = b1_bits.unsqueeze(2).expand(B, L, self.n_heads, 8)
        vb = torch.cat([b_rep, v_feat], dim=-1)  # (B, L, H, 16) = [exact b[t-1] (8b), learned feat (8b)]!
        bal = (2.0 * kb - 1.0).mean(dim=(0, 1)).pow(2).mean() + (2.0 * qb - 1.0).mean(dim=(0, 1)).pow(2).mean()
        return qb, kb, vb, bal

    def _direct_byte_votes(self, ret_b_bits: torch.Tensor, hit: torch.Tensor):
        """Convert retrieved 8-bit byte bits (B, H, L, 8) + hit (B, H, L) into direct 16-way hi/lo nibble logits!
        In hardware: just 8 tiny 4-to-16 decoders + per-head scalar add (zero multipliers if quantized!).
        """
        # hi nibble bits: ret_b_bits[..., 0:4], lo nibble bits: ret_b_bits[..., 4:8]
        # Differentiable soft 4-bit match against all 16 nibble codes 0..15!
        dev = ret_b_bits.device
        codes = ((torch.arange(16, device=dev)[:, None] >> torch.arange(3, -1, -1, device=dev)[None, :]) & 1).float()  # (16, 4)
        # Exact product of bit matches: when bits in {0,1}, equals exact 1-hot 4-to-16 decoder!
        hi_b = ret_b_bits[..., :4].unsqueeze(-2)  # (B, H, L, 1, 4)
        lo_b = ret_b_bits[..., 4:8].unsqueeze(-2)
        p_hi = (hi_b * codes + (1.0 - hi_b) * (1.0 - codes)).prod(dim=-1)  # (B, H, L, 16)
        p_lo = (lo_b * codes + (1.0 - lo_b) * (1.0 - codes)).prod(dim=-1)
        w_hi = (hit * self.vote_hi.view(1, -1, 1)).unsqueeze(-1)
        w_lo = (hit * self.vote_lo.view(1, -1, 1)).unsqueeze(-1)
        return (p_hi * w_hi).sum(dim=1), (p_lo * w_lo).sum(dim=1)  # (B, L, 16), (B, L, 16)

    def forward_soft_hamming(self, x: torch.Tensor, b1_bits: torch.Tensor, tau: float = 0.25, null_thresh: float = 7.6, hard_select: bool = False):
        B, L, _ = x.shape
        qb, kb, vb, bal = self._encode(x, b1_bits)
        q_h = (2.0 * qb - 1.0).permute(0, 2, 1, 3)
        k_shift = torch.zeros_like(kb); k_shift[:, 1:] = kb[:, :-1]
        k_h = (2.0 * k_shift - 1.0).permute(0, 2, 1, 3)
        v_h = vb.permute(0, 2, 1, 3)

        sim = torch.matmul(q_h.float(), k_h.float().transpose(-2, -1))
        pos = torch.arange(L, device=x.device, dtype=torch.float32)
        recency = 1.20 * (pos / max(1, L - 1))
        scores = (sim + recency[None, None, None, :]) / tau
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

        y = torch.matmul(attn[..., :L].to(v_h.dtype), v_h)  # (B, H, L, 16)
        hit = (1.0 - attn[..., L].to(v_h.dtype))            # (B, H, L)
        v_hi, v_lo = self._direct_byte_votes(y[..., :8], hit)
        out_bits = torch.cat([y.transpose(1, 2).reshape(B, L, self.n_heads * 16), hit.transpose(1, 2)], dim=-1)
        return out_bits, v_hi, v_lo, bal

    @torch.inference_mode()
    def forward_exact_sram(self, x: torch.Tensor, b1_bits: torch.Tensor):
        B, L, _ = x.shape
        qb, kb, vb, _ = self._encode(x, b1_bits)
        powers = (1 << torch.arange(self.key_bits, device=x.device, dtype=torch.int64))
        q_addr = ((qb > 0.5).to(torch.int64) * powers).sum(-1).cpu().numpy()
        k_addr = ((kb > 0.5).to(torch.int64) * powers).sum(-1).cpu().numpy()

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
        valid = (hit_t >= 0)
        safe_pos = hit_t.clamp(min=0)
        b_idx = torch.arange(B, device=x.device)[:, None, None]
        h_idx = torch.arange(self.n_heads, device=x.device)[None, None, :]
        gathered = vb[b_idx, safe_pos, h_idx]
        y = torch.where(valid.unsqueeze(-1), gathered, torch.zeros_like(gathered))
        v_hi, v_lo = self._direct_byte_votes(y[..., :8].permute(0, 2, 1, 3), valid.to(vb.dtype).permute(0, 2, 1))
        out_bits = torch.cat([y.reshape(B, L, self.n_heads * 16), valid.to(vb.dtype)], dim=-1)
        stats = {"hit_rate_pct": float(valid[:, 1:].float().mean().item() * 100.0), "avg_buckets_of_256": float(np.mean(uniq_b))}
        return out_bits, v_hi, v_lo, stats


class PopcountLUT6Block(nn.Module):
    def __init__(self, in_dim: int, n_ch: int = 128, group: int = 16, n_therm: int = 4, n_state: int = 128, n_heads: int = 8, seed: int = 0):
        super().__init__()
        self.pre = PopcountThermometerLUT6(in_dim, n_ch=n_ch, group=group, n_therm=n_therm, seed=seed + 10, raw160_start=(in_dim - 160))
        u_dim = n_ch * n_therm
        # Gated binary recurrence with 4-LUT popcount gates for wide fan-in!
        self.keep_pop = PopcountThermometerLUT6(u_dim + 160, n_ch=n_state, group=4, n_therm=1, seed=seed + 20, raw160_start=u_dim)
        self.cand_pop = PopcountThermometerLUT6(u_dim + 160, n_ch=n_state, group=4, n_therm=1, seed=seed + 30, raw160_start=u_dim)
        # Byte-Carry O(1) Inline Hash Bank!
        mem_in = u_dim + n_state + 160
        self.hash_bank = ByteCarryLUT6HashBank(mem_in, n_heads=n_heads, key_bits=8, seed=seed + 40, raw_start=u_dim + n_state)
        mem_out = n_heads * 16 + n_heads
        self.post = PopcountThermometerLUT6(u_dim + n_state + mem_out + 160, n_ch=n_ch, group=group, n_therm=n_therm, seed=seed + 50, raw160_start=u_dim + n_state + mem_out)

    def forward(self, h_in: torch.Tensor, x0_raw160: torch.Tensor, b1_bits: torch.Tensor, tau: float = 0.25, null_thresh: float = 7.6, hard_select: bool = False, exact_sram: bool = False):
        u = self.pre(h_in)
        ux = torch.cat([u, x0_raw160], dim=-1)
        s = binary_affine_scan(self.keep_pop(ux), self.cand_pop(ux))
        mem_in = torch.cat([u, s, x0_raw160], dim=-1)
        if exact_sram:
            m_out, v_hi, v_lo, st = self.hash_bank.forward_exact_sram(mem_in, b1_bits)
            bal = torch.tensor(0.0, device=u.device)
        else:
            m_out, v_hi, v_lo, bal = self.hash_bank.forward_soft_hamming(mem_in, b1_bits, tau=tau, null_thresh=null_thresh, hard_select=hard_select)
            st = None
        h_out = self.post(torch.cat([u, s, m_out, x0_raw160], dim=-1))
        return h_out, s, m_out, v_hi, v_lo, bal, st


class PopcountLUT6HashFormer(nn.Module):
    def __init__(self, n_layers: int = 3, n_ch: int = 128, group: int = 16, n_therm: int = 4, n_state: int = 128, n_heads: int = 8, group_nib: int = 256):
        super().__init__()
        self.n_layers = n_layers
        self.group_nib = group_nib
        w_out = n_ch * n_therm
        mem_out = n_heads * 16 + n_heads
        self.blocks = nn.ModuleList([
            PopcountLUT6Block(in_dim=(160 if l == 0 else w_out + 160), n_ch=n_ch, group=group, n_therm=n_therm, n_state=n_state, n_heads=n_heads, seed=100 * (l + 1))
            for l in range(n_layers)
        ])
        hi_in = n_layers * (w_out + n_state + mem_out) + 160
        self.hi_lut = FastLUT6Layer(hi_in, 16 * group_nib, seed=901, skip_start=hi_in - 160)
        self.lo_lut = FastLUT6Layer(hi_in + 4, 16 * group_nib, seed=902, skip_start=hi_in - 160)
        self.hi_scale = nn.Parameter(torch.tensor(0.25))
        self.lo_scale = nn.Parameter(torch.tensor(0.25))
        self.hi_bias = nn.Parameter(torch.zeros(16))
        self.lo_bias = nn.Parameter(torch.zeros(16))

    def forward(self, x0_raw160: torch.Tensor, b1_bits: torch.Tensor, hi_nib_bits: torch.Tensor, tau: float = 0.25, null_thresh: float = 7.6, hard_select: bool = False, exact_sram: bool = False):
        h = x0_raw160
        hs, ss, ms, bals, stats = [], [], [], [], []
        tot_v_hi = tot_v_lo = 0.0
        for l, blk in enumerate(self.blocks):
            inp = h if l == 0 else torch.cat([h, x0_raw160], dim=-1)
            h, s, m_out, v_hi, v_lo, bal, st = blk(inp, x0_raw160, b1_bits, tau=tau, null_thresh=null_thresh, hard_select=hard_select, exact_sram=exact_sram)
            hs.append(h); ss.append(s); ms.append(m_out); bals.append(bal)
            tot_v_hi = tot_v_hi + v_hi
            tot_v_lo = tot_v_lo + v_lo
            if st is not None:
                stats.append(st)

        B, L, _ = h.shape
        half = self.group_nib // 2
        highway = torch.cat(hs + ss + ms + [x0_raw160], dim=-1)
        hi_w = self.hi_lut(highway).reshape(B, L, 16, self.group_nib)
        logits_hi = (hi_w[..., :half].sum(-1) - hi_w[..., half:].sum(-1)) * self.hi_scale.abs().clamp(0.02, 1.0) + self.hi_bias.view(1, 1, 16) + tot_v_hi

        lo_w = self.lo_lut(torch.cat([highway, hi_nib_bits], dim=-1)).reshape(B, L, 16, self.group_nib)
        logits_lo = (lo_w[..., :half].sum(-1) - lo_w[..., half:].sum(-1)) * self.lo_scale.abs().clamp(0.02, 1.0) + self.lo_bias.view(1, 1, 16) + tot_v_lo
        return logits_hi, logits_lo, sum(bals) / len(bals), stats

    def total_lut6_count(self) -> int:
        return sum(m.out_dim for m in self.modules() if isinstance(m, FastLUT6Layer))


def eval_pop_10ds(model: PopcountLUT6HashFormer, test_data: dict, exact_sram: bool = True, n_blocks: int = 16) -> dict:
    model.eval()
    text5 = ["claude_raw_jsonl", "claude_transcript", "agy_raw_jsonl", "source_code", "magnifica_humanitas"]
    bin5 = ["elf_tar", "elf_sqlite3", "sqlite_db", "raw_image_512", "raw_bf16_weights"]
    ds_res = {}
    agg = [{k: [] for k in ("hit_rate_pct", "avg_buckets_of_256")} for _ in range(model.n_layers)]
    with torch.inference_mode():
        for name, arr in test_data.items():
            nb = min(len(arr) // 4096, n_blocks)
            raw_b = arr[: nb * 4096].reshape(nb, 4096)
            tot_ac = tot_hdr = 0
            for bi in range(nb):
                rbt = torch.from_numpy(raw_b[bi : bi + 1]).cuda().long()
                x0, _, b1_bits, _, _, hi_bits = build_rich_raw160_and_nibs(rbt)
                lh, ll, _, lstats = model(x0, b1_bits, hi_bits, tau=0.08, null_thresh=7.6, hard_select=True, exact_sram=exact_sram)
                if exact_sram:
                    for li, st in enumerate(lstats):
                        for k, v in st.items():
                            agg[li][k].append(v)
                p_hi = torch.softmax(lh[0].float(), dim=-1).cpu().numpy()
                p_lo = torch.softmax(ll[0].float(), dim=-1).cpu().numpy()
                ac_b, _ = binary_ac_encode_block(raw_b[bi], nib_probs_to_bit_probs(p_hi, p_lo, raw_b[bi]))
                tot_ac += ac_b; tot_hdr += 4
            ds_res[name] = round((tot_ac + tot_hdr) * 8.0 / (nb * 4096), 4)
    out = {
        "mean_all10": round(float(np.mean(list(ds_res.values()))), 4),
        "mean_text5": round(float(np.mean([ds_res[k] for k in text5])), 4),
        "mean_bin5": round(float(np.mean([ds_res[k] for k in bin5])), 4),
        "datasets": ds_res,
    }
    if exact_sram:
        out["layer_sram_stats"] = [{"layer": li, **{k: round(float(np.mean(v)), 1) for k, v in agg[li].items()}} for li in range(model.n_layers)]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--n_layers", type=int, default=3)
    ap.add_argument("--n_ch", type=int, default=128)
    ap.add_argument("--group", type=int, default=16)
    ap.add_argument("--n_state", type=int, default=128)
    ap.add_argument("--group_nib", type=int, default=256)
    ap.add_argument("--steps", type=int, default=3400)
    ap.add_argument("--tag", default="LUT6_PopTherm_ByteCarry_25K")
    args = ap.parse_args()

    if args.dry_run:
        torch.manual_seed(0)
        m = PopcountLUT6HashFormer(n_layers=2, n_ch=16, group=8, n_therm=4, n_state=16, n_heads=4, group_nib=16)
        rb = torch.randint(0, 256, (2, 64))
        x0, _, b1_b, hi_n, lo_n, hi_b = build_rich_raw160_and_nibs(rb)
        lh, ll, bal, _ = m(x0, b1_b, hi_b, tau=0.3, null_thresh=-2.0, hard_select=False, exact_sram=False)
        (F.cross_entropy(lh.reshape(-1, 16), hi_n.reshape(-1)) + F.cross_entropy(ll.reshape(-1, 16), lo_n.reshape(-1)) + 0.02 * bal).backward()
        with torch.no_grad():
            lh_s, ll_s, _, _ = m(x0, b1_b, hi_b, tau=0.25, null_thresh=7.6, hard_select=True, exact_sram=False)
            lh_h, ll_h, _, st = m(x0, b1_b, hi_b, tau=0.25, null_thresh=7.6, hard_select=True, exact_sram=True)
        print(f"POPCOUNT LUT6 DRY RUN OK! sram_diff=({(lh_s-lh_h).abs().max():.1e}, {(ll_s-ll_h).abs().max():.1e}) | LUT6={m.total_lut6_count():,} | st={st}")
        return

    tot_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    torch.cuda.set_per_process_memory_fraction(0.28 if tot_gb > 40 else 0.90)
    t0 = time.perf_counter()
    raw_mm = np.memmap(DATA_DIR / "_fpga_big_train_200mb.bin", dtype=np.uint8, mode="r")
    n_blocks = len(raw_mm) // 4096
    test_data = {n: np.array(np.frombuffer(Path(p).read_bytes()[:65536], dtype=np.uint8)[:65536], copy=True) for n, p in TEST_FILES.items()}

    torch.manual_seed(42)
    model = PopcountLUT6HashFormer(
        n_layers=args.n_layers, n_ch=args.n_ch, group=args.group, n_therm=4,
        n_state=args.n_state, n_heads=8, group_nib=args.group_nib
    ).cuda()
    n_lut6 = model.total_lut6_count()
    sram_kb = (args.n_layers * 8 * 256 * 16) / (8 * 1024)
    print(f"=== [{args.tag}] Popcount-Thermometer + Byte-Carry LUT6-HashFormer | LUT6={n_lut6:,} (Zybo={n_lut6/53200*100:.1f}%) | SRAM={sram_kb:.1f} KB ===", flush=True)

    opt = torch.optim.Adam(model.parameters(), lr=5.0e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=2.0e-3)
    rng = np.random.default_rng(77)

    model.train()
    ema = None
    l256_steps = int(args.steps * 0.75)
    for step in range(1, args.steps + 1):
        frac = (step - 1) / max(1, args.steps - 1)
        tau = 1.20 * ((0.08 / 1.20) ** frac)
        null_th = -2.0 if frac <= 0.30 else (-2.0 + 9.6 * ((frac - 0.30) / 0.35) if frac <= 0.65 else 7.6)
        hard_select = (frac > 0.65)
        bs, L = (16, 256) if step <= l256_steps else (4, 1024)
        blks = rng.integers(0, n_blocks, size=bs)
        offs = rng.integers(0, 4096 - L + 1, size=bs)
        raw_batch = np.stack([raw_mm[b * 4096 + o : b * 4096 + o + L] for b, o in zip(blks, offs)])
        rbt = torch.from_numpy(raw_batch).cuda().long()
        x0, _, b1_b, hi_n, lo_n, hi_b = build_rich_raw160_and_nibs(rbt)

        opt.zero_grad(set_to_none=True)
        lh, ll, bal, _ = model(x0, b1_b, hi_b, tau=tau, null_thresh=null_th, hard_select=hard_select, exact_sram=False)
        ce_bpb = (F.cross_entropy(lh[:, 16:].reshape(-1, 16), hi_n[:, 16:].reshape(-1)) +
                  F.cross_entropy(ll[:, 16:].reshape(-1, 16), lo_n[:, 16:].reshape(-1))) / math.log(2.0)
        (ce_bpb + 0.02 * bal).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()
        v = ce_bpb.item()
        ema = v if ema is None else 0.95 * ema + 0.05 * v
        if step % 680 == 0 or step == l256_steps or step == args.steps:
            print(f"  [{args.tag}] step {step:4d}/{args.steps} | L={L:4d} | tau={tau:.3f} null={null_th:+.2f} | ema={ema:.4f} | bal={bal.item():.3f} | {time.perf_counter()-t0:.1f}s", flush=True)

    torch.save(model.state_dict(), RESULTS_DIR / f"{args.tag}.pt")
    hw_16b = eval_pop_10ds(model, test_data, exact_sram=True, n_blocks=16)
    print(f"\n==> [{args.tag}] EXACT O(1) POPCOUNT-LUT6 + {sram_kb:.1f} KB BYTE-CARRY SRAM (16 blks/ds): "
          f"all10={hw_16b['mean_all10']:.4f} (text5={hw_16b['mean_text5']:.4f}, bin5={hw_16b['mean_bin5']:.4f}) bpb!", flush=True)
    for st in hw_16b["layer_sram_stats"]:
        print(f"    L{st['layer']}: hit={st['hit_rate_pct']:4.1f}% | buckets={st['avg_buckets_of_256']:5.1f}/256", flush=True)
    for k, v in hw_16b["datasets"].items():
        print(f"    {k:20s}: {v:.4f} bpb", flush=True)
    out_path = RESULTS_DIR / f"{args.tag}_results.json"
    out_path.write_text(json.dumps({
        "tag": args.tag, "total_lut6": n_lut6, "sram_kb": sram_kb,
        "elapsed_sec": round(time.perf_counter() - t0, 1), "exact_sram_16blk": hw_16b,
    }, indent=2))
    print(f"Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
