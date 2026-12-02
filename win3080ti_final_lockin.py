#!/usr/bin/env python3
"""3-Arm 10,000-Step (0.32 GB/arm) Final Architecture Lock-In on Real 22 GB Corpus (windows-wsl RTX 3080 Ti).

Evaluates ALL 29 real files (Silesia-12, Modern-7, Orig-10) on the EXACT SAME 32 KB/file slice:
  - Bit-exact O(1) Binary AC at 4 KB (+4B header)
  - Exact aligned multi-block-size (4096 / 2048 / 1024 / 512 / 256 B) with realistic framing headers!

Arms (~1.3 MB ROM, 81 KB state/SRAM, ZERO dynamic multipliers, Pure L=512):
  F1_GrandChampion_Hash_vb32  : 2L_RecPar_SubLN + 100% Tied + vb=32 (64 KB) + 4-Way Copy4H (17 KB) + BigramEmb + Soft60->Hard40
  F2_HW_GatedDeltaNet_Copy4H  : 2L HW-Native GatedDeltaNet (Sparse-Ternary M=16 Q/K, Po2 g/beta, INT8 S_t 64 KB, SubLN) + 4-Way Copy4H (17 KB) + BigramEmb
  F3_UltraLowPower_A4_ReLU2   : Same F1 Grand Champion with A4 (INT4 [-7,+7]) + ReLU^2 FFN (~97% exact zero sparsity, 0 SiLU LUTs!)
"""
import gc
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
from legion_arch_upgrades_sweep import AMP_DTYPE, USE_COMPILE, BitLinearA, MultiScaleCausalConv, RMSNorm, parallel_mingru_scan, ste_pm1
from legion_copy2way_bigram_stack import compute_copy_lru

BENCH_V2_DIR = DATA_DIR / "bench_v2"
SILESIA_DIR = BENCH_V2_DIR / "silesia"
CORPUS_PATH = DATA_DIR / "_corpus_v2_real_22gb.bin"
RESULTS_PATH = RESULTS_DIR / "win3080ti_final_lockin_results.json"


# ---------------------------------------------------------------------------
# Hardware-Native Zero-Multiplier GatedDeltaNet Primitives (matches pane 0.1!)
# ---------------------------------------------------------------------------
def ste_int_quant(x: torch.Tensor, bits: int = 8, dim=(-2, -1)) -> torch.Tensor:
    qmax = float((1 << (bits - 1)) - 1)
    sc = x.abs().amax(dim=dim, keepdim=True).clamp_min(1e-4) / qmax
    xq = torch.clamp(torch.round(x / sc), -qmax, qmax) * sc
    return x + (xq - x).detach()


def ste_sparse_ternary_fixed_m(x: torch.Tensor, m: int = 16) -> torch.Tensor:
    xf = x.float()
    _, top_idx = xf.abs().topk(m, dim=-1, sorted=False)
    mask = torch.zeros_like(xf, dtype=torch.bool).scatter_(-1, top_idx, True)
    signs = torch.where(xf >= 0, 1.0, -1.0)
    t_hard = torch.where(mask, signs, torch.zeros_like(xf))
    hard_unit = t_hard * (1.0 / math.sqrt(float(m)))
    soft_unit = F.normalize(xf, dim=-1, eps=1e-6)
    return hard_unit + (soft_unit - soft_unit.detach())


def ste_po2_decay(g_logits: torch.Tensor):
    g_soft = torch.sigmoid(g_logits.float()).clamp(1e-4, 1.0 - 1e-4)
    one_minus_g = (1.0 - g_soft).clamp(min=2.0 ** -8, max=0.5)
    e = torch.clamp(torch.round(-torch.log2(one_minus_g)), 1.0, 8.0)
    g_hard = 1.0 - torch.pow(2.0, -e)
    g = g_hard + (g_soft - g_soft.detach())
    return g, torch.log(g.clamp_min(1e-5))


def ste_po2_beta(b_logits: torch.Tensor):
    b_soft = torch.sigmoid(b_logits.float()).clamp(1e-4, 1.0)
    e = torch.clamp(torch.round(-torch.log2(b_soft.clamp_min(2.0 ** -4))), 0.0, 4.0)
    b_hard = torch.pow(2.0, -e)
    return b_hard + (b_soft - b_soft.detach())


def gated_deltanet_chunkwise_hw(q, k, v, log_g, beta, chunk_size: int = 32, quant_state_bits: int = 8):
    B, H, L, dk = q.shape
    dv = v.shape[-1]
    orig_dtype = q.dtype
    pad = (chunk_size - (L % chunk_size)) % chunk_size
    if pad > 0:
        q = F.pad(q, (0, 0, 0, pad)); k = F.pad(k, (0, 0, 0, pad)); v = F.pad(v, (0, 0, 0, pad))
        log_g = F.pad(log_g, (0, pad), value=0.0); beta = F.pad(beta, (0, pad), value=0.0)
    Lp = q.shape[2]; N = Lp // chunk_size; C = chunk_size
    q_c = q.float().reshape(B, H, N, C, dk)
    k_c = k.float().reshape(B, H, N, C, dk)
    v_c = v.float().reshape(B, H, N, C, dv)
    lg_c = log_g.float().reshape(B, H, N, C)
    beta_c = beta.float().reshape(B, H, N, C)

    cum_lg = torch.cumsum(lg_c, dim=-1)
    gamma = torch.exp(cum_lg)
    idx = torch.arange(C, device=q.device)
    diff_lg = (cum_lg.unsqueeze(-1) - cum_lg.unsqueeze(-2)).clamp(min=-30.0, max=0.0)
    D_inc = torch.where(idx[:, None] >= idx[None, :], torch.exp(diff_lg), torch.zeros_like(diff_lg))
    D_strict = torch.where(idx[:, None] > idx[None, :], torch.exp(diff_lg), torch.zeros_like(diff_lg))

    kk = torch.matmul(k_c, k_c.transpose(-1, -2))
    A = torch.eye(C, device=q.device, dtype=torch.float32) + kk * D_strict * beta_c.unsqueeze(-1)
    rhs = torch.cat([k_c * (beta_c * gamma).unsqueeze(-1), v_c * beta_c.unsqueeze(-1)], dim=-1)
    sol = torch.linalg.solve_triangular(A, rhs, upper=False, unitriangular=True)
    W, U_tilde = sol[..., :dk], sol[..., dk:]

    qk_d = torch.matmul(q_c, k_c.transpose(-1, -2)) * D_inc
    q_gamma = q_c * gamma.unsqueeze(-1)
    gamma_last = gamma[..., -1]
    k_to_end = k_c * torch.exp((cum_lg[..., -1:] - cum_lg).clamp(min=-30.0, max=0.0)).unsqueeze(-1)

    S = torch.zeros(B, H, dv, dk, device=q.device, dtype=torch.float32)
    ys = []
    for ci in range(N):
        ST = S.transpose(-1, -2)
        U_c = U_tilde[:, :, ci] - torch.matmul(W[:, :, ci], ST)
        Y_c = torch.matmul(q_gamma[:, :, ci], ST) + torch.matmul(qk_d[:, :, ci], U_c)
        ys.append(Y_c)
        S = S * gamma_last[:, :, ci, None, None] + torch.matmul(U_c.transpose(-1, -2), k_to_end[:, :, ci])
        if quant_state_bits > 0:
            S = ste_int_quant(S, bits=quant_state_bits, dim=(-2, -1))
    return torch.cat(ys, dim=2)[:, :, :L, :].to(orig_dtype)


# ---------------------------------------------------------------------------
# Model 1 & 3: Grand Champion 2L_RecPar_SubLN + 100% Tied + vb=32 + 4-Way Copy4H + BigramEmb
# ---------------------------------------------------------------------------
class TiedHashAttnFlex(nn.Module):
    def __init__(self, d_model, n_heads, key_bits=9, val_bits=32, act_bits=5):
        super().__init__()
        self.n_heads, self.key_bits, self.val_bits = n_heads, key_bits, val_bits
        self.q_proj = BitLinearA(d_model, n_heads * key_bits, bias=True, act_bits=act_bits)
        self.v_proj = BitLinearA(d_model, n_heads * val_bits, bias=False, act_bits=act_bits)
        self.v_scale = nn.Parameter(torch.full((1, 1, n_heads, 1), 0.35))
        self.out_proj = BitLinearA(n_heads * val_bits, d_model, bias=False, act_bits=act_bits)

    def _encode(self, x):
        B, L, _ = x.shape
        qr = self.q_proj(x).reshape(B, L, self.n_heads, self.key_bits)
        vr = self.v_proj(x).reshape(B, L, self.n_heads, self.val_bits)
        bal = 2.0 * torch.tanh(qr.float()).mean(dim=(0, 1)).pow(2).mean()
        return ste_pm1(qr), ste_pm1(vr), bal

    def forward_train(self, x, tau, null_thresh, hard_select=True):
        B, L, _ = x.shape
        q, v, bal = self._encode(x)
        q_h = q.permute(0, 2, 1, 3)
        k_s = torch.zeros_like(q); k_s[:, 1:] = q[:, :-1]
        k_h = k_s.permute(0, 2, 1, 3)
        v_h = v.permute(0, 2, 1, 3)
        sim = torch.matmul(q_h.to(AMP_DTYPE), k_h.to(AMP_DTYPE).transpose(-2, -1)).float()
        pos = torch.arange(L, device=x.device, dtype=torch.float32)
        scores = (sim + 1.20 * (pos / max(1, L - 1))[None, None, None, :]) / tau
        s_idx = torch.arange(L, device=x.device)[None, :]
        t_idx = torch.arange(L, device=x.device)[:, None]
        scores = scores.masked_fill(((s_idx == 0) | (s_idx > t_idx))[None, None, :, :], float("-inf"))
        nl = (null_thresh / tau).to(torch.float32).reshape(1, 1, 1, 1).expand(B, self.n_heads, L, 1)
        cat = torch.cat([scores, nl], dim=-1)
        a_soft = torch.softmax(cat, dim=-1)
        if hard_select:
            idx = cat.argmax(dim=-1, keepdim=True)
            a = torch.zeros_like(a_soft).scatter_(-1, idx, 1.0) + (a_soft - a_soft.detach())
        else:
            a = a_soft
        y = torch.matmul(a[..., :L].to(v.dtype), v_h) * self.v_scale.permute(0, 2, 1, 3).to(v.dtype)
        return self.out_proj(y.transpose(1, 2).reshape(B, L, self.n_heads * self.val_bits)), bal

    @torch.inference_mode()
    def forward_exact_sram(self, x):
        B, L, _ = x.shape
        q, v, _ = self._encode(x)
        powers = 1 << torch.arange(self.key_bits, device=x.device, dtype=torch.int64)
        addr = ((q > 0).to(torch.int64) * powers).sum(-1).cpu().numpy()
        n_slots = 1 << self.key_bits
        hit = np.full((B, L, self.n_heads), -1, dtype=np.int64)
        uniq = []
        for bi in range(B):
            for hi in range(self.n_heads):
                tbl = np.full(n_slots, -1, dtype=np.int64)
                a = addr[bi, :, hi]
                for t in range(1, L):
                    tbl[a[t - 1]] = t
                    hit[bi, t, hi] = tbl[a[t]]
                uniq.append(int((tbl >= 0).sum()))
        ht = torch.from_numpy(hit).to(x.device)
        vld = ht >= 0
        bi = torch.arange(B, device=x.device)[:, None, None]
        hi = torch.arange(self.n_heads, device=x.device)[None, None, :]
        g = v[bi, ht.clamp(min=0), hi]
        y = torch.where(vld.unsqueeze(-1), g, torch.zeros_like(g)) * self.v_scale.to(v.dtype)
        return self.out_proj(y.reshape(B, L, self.n_heads * self.val_bits)), {"buckets": float(np.mean(uniq))}


class RecParBlockFlex(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, key_bits=9, val_bits=32, act_bits=5, ffn_type="swiglu"):
        super().__init__()
        self.ffn_type = ffn_type
        self.qmax = float((1 << (act_bits - 1)) - 1)
        self.n_rec = RMSNorm(d_model)
        self.dw_conv = MultiScaleCausalConv(d_model)
        self.rec_k = BitLinearA(d_model, d_model, bias=True, act_bits=act_bits)
        self.rec_v = BitLinearA(d_model, d_model, bias=False, act_bits=act_bits)
        horizons = torch.exp(torch.linspace(math.log(1.5), math.log(512.0), d_model))
        z0 = 1.0 / horizons
        with torch.no_grad(): self.rec_k.bias.copy_(torch.log(z0 / (1.0 - z0)))
        self.n_rec_mid = RMSNorm(d_model)
        self.rec_out = BitLinearA(d_model, d_model, bias=False, act_bits=act_bits)
        self.n_par = RMSNorm(d_model)
        self.hash_attn = TiedHashAttnFlex(d_model, n_heads, key_bits=key_bits, val_bits=val_bits, act_bits=act_bits)
        if ffn_type == "relu2":
            self.w1 = BitLinearA(d_model, d_ff, bias=False, act_bits=act_bits)
            self.n_ff_mid = RMSNorm(d_ff)
            self.w2 = BitLinearA(d_ff, d_model, bias=False, act_bits=act_bits)
        else:
            self.w12 = BitLinearA(d_model, 2 * d_ff, bias=False, act_bits=act_bits)
            self.n_ff_mid = RMSNorm(d_ff)
            self.w3 = BitLinearA(d_ff, d_model, bias=False, act_bits=act_bits)

    def forward(self, x, tau, null_thresh, hard_select=True, exact_sram=False):
        hc = F.silu(self.dw_conv(self.n_rec(x)))
        hr = parallel_mingru_scan(self.rec_k(hc), self.rec_v(hc)).to(x.dtype)
        x = x + self.rec_out(self.n_rec_mid(hr))
        xn = self.n_par(x)
        if exact_sram:
            ao, st = self.hash_attn.forward_exact_sram(xn)
            bal = torch.zeros((), device=x.device)
        else:
            ao, bal = self.hash_attn.forward_train(xn, tau=tau, null_thresh=null_thresh, hard_select=hard_select)
            st = None
        if self.ffn_type == "relu2":
            act = F.relu(self.w1(xn)).square()
            ff = self.w2(self.n_ff_mid(act))
        else:
            u, g = self.w12(xn).chunk(2, dim=-1)
            act = F.silu(u) * g
            ff = self.w3(self.n_ff_mid(act))
        if exact_sram and st is not None:
            sc = act.abs().amax(dim=-1, keepdim=True).clamp_min(1e-5) / self.qmax
            aq = torch.clamp(torch.round(act / sc), -self.qmax, self.qmax)
            st["ffn_zero_pct"] = float((aq == 0).float().mean().item() * 100.0)
        return x + ao + ff, bal, st, xn


# ---------------------------------------------------------------------------
# Model 2: Hardware-Native Zero-Multiplier GatedDeltaNet + 4-Way Copy4H + BigramEmb
# ---------------------------------------------------------------------------
class HWGatedDeltaNetBlock(nn.Module):
    """Exact pane 0.1 HW-Native GatedDeltaNet (Sparse-Ternary M=16 Q/K, Po2 g/beta, INT8 S_t) + SubLN + SwiGLU!
    State SRAM: 8 heads x 64 x 64 x 1B (INT8) = 32 KB/layer -> 64 KB across 2 layers (iso-SRAM with F1!)."""
    def __init__(self, d_model=528, n_heads=8, head_dim=64, d_ff=1344, act_bits=5):
        super().__init__()
        self.n_heads, self.head_dim = n_heads, head_dim
        self.d_attn = n_heads * head_dim  # 512
        self.n_gdn = RMSNorm(d_model)
        self.dw_conv = MultiScaleCausalConv(d_model)
        self.q_proj = BitLinearA(d_model, self.d_attn, bias=False, act_bits=act_bits)
        self.k_proj = BitLinearA(d_model, self.d_attn, bias=False, act_bits=act_bits)
        self.v_proj = BitLinearA(d_model, self.d_attn, bias=False, act_bits=act_bits)
        self.g_proj = BitLinearA(d_model, n_heads, bias=True, act_bits=act_bits)
        self.b_proj = BitLinearA(d_model, n_heads, bias=True, act_bits=act_bits)
        with torch.no_grad():
            self.g_proj.bias.fill_(2.5)   # high retention initial decay
            self.b_proj.bias.fill_(-1.0)
        self.n_out_mid = RMSNorm(self.d_attn)
        self.o_proj = BitLinearA(self.d_attn, d_model, bias=False, act_bits=act_bits)

        self.n_ff = RMSNorm(d_model)
        self.w12 = BitLinearA(d_model, 2 * d_ff, bias=False, act_bits=act_bits)
        self.n_ff_mid = RMSNorm(d_ff)
        self.w3 = BitLinearA(d_ff, d_model, bias=False, act_bits=act_bits)

    def forward(self, x, tau, null_thresh, hard_select=True, exact_sram=False):
        B, L, _ = x.shape
        hc = F.silu(self.dw_conv(self.n_gdn(x)))
        q = ste_sparse_ternary_fixed_m(self.q_proj(hc).reshape(B, L, self.n_heads, self.head_dim), m=16).transpose(1, 2)
        k = ste_sparse_ternary_fixed_m(self.k_proj(hc).reshape(B, L, self.n_heads, self.head_dim), m=16).transpose(1, 2)
        v = self.v_proj(hc).reshape(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        _, log_g = ste_po2_decay(self.g_proj(hc).transpose(1, 2))
        beta = ste_po2_beta(self.b_proj(hc).transpose(1, 2))
        y = gated_deltanet_chunkwise_hw(q, k, v, log_g, beta, chunk_size=32, quant_state_bits=8)
        y = y.transpose(1, 2).reshape(B, L, self.d_attn)
        x = x + self.o_proj(self.n_out_mid(y))

        xn = self.n_ff(x)
        u, g = self.w12(xn).chunk(2, dim=-1)
        ff = self.w3(self.n_ff_mid(F.silu(u) * g))
        x = x + ff
        st = {"buckets": 0.0, "ffn_zero_pct": 0.0} if exact_sram else None
        return x, torch.zeros((), device=x.device), st, xn


class LockInModel(nn.Module):
    def __init__(self, arch="hash", d_model=528, n_layers=2, n_heads=16, d_ff=1280,
                 val_bits=32, act_bits=5, ffn_type="swiglu"):
        super().__init__()
        self.arch, self.n_layers, self.n_heads, self.val_bits, self.act_bits = arch, n_layers, n_heads, val_bits, act_bits
        self.copy_ngrams = (2, 3, 4, 6)
        self.copy_key_bits, self.copy_ways = 9, 4  # 4-Way LRU Copy4H = 17.0 KB!
        self.emb = nn.Embedding(257, d_model)
        self.bi_emb = nn.Embedding(512, d_model)
        nn.init.normal_(self.bi_emb.weight, std=0.02)
        if arch == "gdn":
            self.blocks = nn.ModuleList([
                HWGatedDeltaNetBlock(d_model=d_model, n_heads=8, head_dim=64, d_ff=d_ff, act_bits=act_bits)
                for _ in range(n_layers)
            ])
        else:
            self.blocks = nn.ModuleList([
                RecParBlockFlex(d_model=d_model, n_heads=n_heads, d_ff=d_ff, key_bits=9,
                                val_bits=val_bits, act_bits=act_bits, ffn_type=ffn_type)
                for _ in range(n_layers)
            ])
        self.norm = RMSNorm(d_model)
        self.head = BitLinearA(d_model, 256, bias=False, act_bits=act_bits)
        self.copy_gate = nn.Linear(d_model, len(self.copy_ngrams) * self.copy_ways, bias=True)
        nn.init.zeros_(self.copy_gate.weight)
        nn.init.constant_(self.copy_gate.bias, 0.5)

    def forward(self, x_in, tau=0.25, null_thresh=8.6, hard_select=True, exact_sram=False, copy_precomp=None):
        h = self.emb(x_in)
        p1 = torch.zeros_like(x_in); p1[:, 1:] = x_in[:, :-1]
        h = h + self.bi_emb(((x_in * 131 + p1 * 17) & 511))
        bals, stats, last_xn = [], [], h
        for blk in self.blocks:
            h, bal, st, last_xn = blk(h, tau=tau, null_thresh=null_thresh, hard_select=hard_select, exact_sram=exact_sram)
            bals.append(bal)
            if st is not None: stats.append(st)
        logits = self.head(self.norm(h))
        pred_b, hit_m = compute_copy_lru(x_in, self.copy_ngrams, self.copy_key_bits, self.copy_ways) if copy_precomp is None else copy_precomp
        alpha = F.softplus(self.copy_gate(last_xn.float())) * hit_m
        logits = logits.float().scatter_add(-1, pred_b, alpha).to(logits.dtype)
        return logits, sum(bals) / len(self.blocks), stats

    def hw_stats(self):
        tot_w = sum(m.weight.numel() for m in self.modules() if isinstance(m, BitLinearA))
        mem_kb = (self.n_layers * 8 * 64 * 64 / 1024.0) if self.arch == "gdn" else (self.n_layers * self.n_heads * 512 * self.val_bits / (8 * 1024))
        copy_kb = len(self.copy_ngrams) * self.copy_ways * (1 << self.copy_key_bits) * 17.0 / (8 * 1024)
        return dict(
            params_m=round(sum(p.numel() for p in self.parameters()) / 1e6, 2),
            packed_mb=round(tot_w * 1.585 / (8 * 1024 * 1024), 2),
            act_bits=self.act_bits,
            mem_sram_kb=round(mem_kb, 1),
            copy_sram_kb=round(copy_kb, 1),
            total_sram_kb=round(mem_kb + copy_kb, 1),
        )


class HSWrap(nn.Module):
    def __init__(self, base: LockInModel, hard_select: bool):
        super().__init__()
        self.base = base; self.hs = hard_select
    def forward(self, x_in, tau, null_thresh, copy_precomp=None):
        return self.base(x_in, tau=tau, null_thresh=null_thresh, hard_select=self.hs, exact_sram=False, copy_precomp=copy_precomp)


def get_suites():
    return {
        "silesia12": {p.name: p for p in sorted(SILESIA_DIR.iterdir()) if p.is_file()},
        "modern7": {p.stem.replace("heldout_", ""): p for p in sorted(BENCH_V2_DIR.glob("heldout_*.bin"))},
        "orig10": {k: Path(v) for k, v in TEST_FILES.items() if Path(v).exists()},
    }


@torch.inference_mode()
def eval_aligned_29(model: LockInModel, suites: dict, n_blocks_4k: int = 8):
    """Exact aligned 32 KB/file evaluation across ALL 29 files (exact 4 KB AC + exact aligned 4K/2K/1K/512/256/128B!)."""
    model.eval()
    block_sizes = (4096, 2048, 1024, 512, 256, 128)
    res = {"ac_4kb": {}, "by_size": {str(b): {} for b in block_sizes}, "buks_4k": 0.0, "ffn_zero_4k": 0.0}
    buks_all, fz_all = [], []

    with torch.amp.autocast("cuda", dtype=AMP_DTYPE):
        for sname, fmap in suites.items():
            ac_ds = {}
            sz_ds = {str(b): {} for b in block_sizes}
            for fname, path in fmap.items():
                raw = np.frombuffer(path.read_bytes()[: n_blocks_4k * 4096], dtype=np.uint8)
                nb4 = min(len(raw) // 4096, n_blocks_4k)
                if nb4 == 0: continue
                data = raw[: nb4 * 4096]
                raw4 = data.reshape(nb4, 4096)
                xin4 = np.empty((nb4, 4096), dtype=np.int64); xin4[:, 0] = 256; xin4[:, 1:] = raw4[:, :-1]
                tot_ac = tot_hdr = 0; ce4_sum = 0.0
                for bi in range(nb4):
                    xt = torch.from_numpy(xin4[bi:bi+1]).cuda()
                    yt = torch.from_numpy(raw4[bi:bi+1].astype(np.int64)).cuda()
                    logits, _, sts = model(xt, exact_sram=True)
                    ce4_sum += F.cross_entropy(logits.float().reshape(-1, 256), yt.reshape(-1)).item()
                    for st in sts:
                        if st.get("buckets", 0) > 0: buks_all.append(st["buckets"])
                        if st.get("ffn_zero_pct", 0) > 0: fz_all.append(st["ffn_zero_pct"])
                    probs = torch.softmax(logits[0].float(), dim=-1).cpu().numpy()
                    ac_b, _ = binary_ac_encode_block(raw4[bi], byte_probs_to_bit_probs(probs, raw4[bi]))
                    tot_ac += ac_b; tot_hdr += 4
                ac_ds[fname] = round((tot_ac + tot_hdr) * 8.0 / (nb4 * 4096), 4)
                sz_ds["4096"][fname] = round((ce4_sum / nb4) / math.log(2.0) + 32.0 / 4096.0, 4)

                # Aligned same-32KB sub-block eval (realistic 4B/2B/1B sub-block framing headers!)
                for bsz in (2048, 1024, 512, 256, 128):
                    P = 4096 // bsz
                    chunks = data.reshape(nb4 * P, bsz)
                    xin_s = np.empty((nb4 * P, bsz), dtype=np.int64); xin_s[:, 0] = 256; xin_s[:, 1:] = chunks[:, :-1]
                    ce_acc = 0.0; n_tot = len(chunks)
                    for i in range(0, n_tot, 64):
                        xt = torch.from_numpy(xin_s[i:i+64]).cuda()
                        yt = torch.from_numpy(chunks[i:i+64].astype(np.int64)).cuda()
                        logits, _, _ = model(xt, exact_sram=True)
                        ce_acc += F.cross_entropy(logits.float().reshape(-1, 256), yt.reshape(-1)).item() * len(xt)
                    hdr_b = P if bsz <= 128 else 2 * P
                    sz_ds[str(bsz)][fname] = round((ce_acc / n_tot) / math.log(2.0) + (hdr_b * 8.0) / 4096.0, 4)

            res["ac_4kb"][sname] = {"mean_bpb": round(float(np.mean(list(ac_ds.values()))), 4), "datasets": ac_ds}
            for bsz in block_sizes:
                res["by_size"][str(bsz)][sname] = round(float(np.mean(list(sz_ds[str(bsz)].values()))), 4)

    res["buks_4k"] = round(float(np.mean(buks_all)), 1) if buks_all else 0.0
    res["ffn_zero_4k"] = round(float(np.mean(fz_all)), 1) if fz_all else 0.0
    res["ac_4kb"]["avg3"] = round(float(np.mean([res["ac_4kb"][s]["mean_bpb"] for s in suites])), 4)
    for bsz in block_sizes:
        res["by_size"][str(bsz)]["avg3"] = round(float(np.mean([res["by_size"][str(bsz)][s] for s in suites])), 4)
    return res


def run_arm(name, cfg, corp, suites, steps=10000):
    torch._dynamo.reset()
    torch.manual_seed(42); np.random.seed(42)
    soft_frac = cfg.get("soft_frac", 0.60)
    lr_max = cfg.get("lr", 2.0e-3)
    m_cfg = {k: v for k, v in cfg.items() if k not in ("soft_frac", "lr")}
    model = LockInModel(**m_cfg).cuda()
    hw = model.hw_stats()
    soft_steps = int(steps * soft_frac)
    print(f"\n=== [{name}] HW={hw} | L=512 | soft_steps={soft_steps}/{steps} ===", flush=True)

    fn_hard = torch.compile(HSWrap(model, True)) if USE_COMPILE else HSWrap(model, True)
    fn_soft = (torch.compile(HSWrap(model, False)) if USE_COMPILE else HSWrap(model, False)) if soft_steps > 0 else None

    opt = torch.optim.AdamW(model.parameters(), lr=lr_max, betas=(0.9, 0.95), weight_decay=0.01, fused=True)
    tau_t = torch.tensor(0.80, device="cuda", dtype=torch.float32)
    nl_t = torch.tensor(8.6, device="cuda", dtype=torch.float32)
    rng = np.random.default_rng(2026); n_corp = len(corp)
    L = 512; bs = 32; ga = 2  # 32 KB/step (4x larger microbatch -> 95%+ 3080 Ti utilization!)
    t0 = time.time(); ema = None; model.train()

    for step in range(1, steps + 1):
        lr = lr_max * (step / 300.0) if step <= 300 else lr_max * (0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * (step - 300) / max(1, steps - 300))))
        for pg in opt.param_groups: pg["lr"] = lr
        if step <= soft_steps:
            tau_t.fill_(1.00 - 0.55 * (step / max(1, soft_steps)))
            fn = fn_soft; hs_i = 0
        else:
            p_h = (step - soft_steps) / max(1, steps - soft_steps)
            t0_v = 0.45 if soft_steps > 0 else 0.80
            t1_v = 0.20 if soft_steps > 0 else 0.25
            tau_t.fill_(t0_v - (t0_v - t1_v) * p_h)
            fn = fn_hard; hs_i = 1

        opt.zero_grad(set_to_none=True)
        sl = sb = 0.0
        for _ in range(ga):
            starts = rng.integers(0, (n_corp - L - 4096) // 4096, size=bs) * 4096
            raw = np.stack([corp[s:s+L] for s in starts], axis=0)
            xin = np.empty((bs, L), dtype=np.int64); xin[:, 0] = 256; xin[:, 1:] = raw[:, :-1]
            xt = torch.from_numpy(xin).cuda(non_blocking=True)
            yt = torch.from_numpy(raw.astype(np.int64)).cuda(non_blocking=True)
            c_pre = compute_copy_lru(xt, model.copy_ngrams, model.copy_key_bits, model.copy_ways)
            with torch.amp.autocast("cuda", dtype=AMP_DTYPE):
                logits, bal, _ = fn(xt, tau=tau_t, null_thresh=nl_t, copy_precomp=c_pre)
                ce = F.cross_entropy(logits.float().reshape(-1, 256), yt.reshape(-1))
                loss = (ce + 0.10 * bal) / ga
            loss.backward()
            sl += ce.item() / ga; sb += bal.item() / ga
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        bpb_s = sl / math.log(2.0)
        ema = bpb_s if ema is None else 0.96 * ema + 0.04 * bpb_s
        if step % 1000 == 0 or step == steps:
            el = time.time() - t0; sps = step / el
            print(f"  [{name:28s}] {step:5d}/{steps} | hs={hs_i} | ema={ema:.4f} bal={sb:.3f} | {sps:.2f} step/s | ETA {(steps-step)/sps/60:.1f}m", flush=True)

    el_tr = time.time() - t0
    ev = eval_aligned_29(model, suites, n_blocks_4k=8)
    ac = ev["ac_4kb"]; bsz = ev["by_size"]
    print(
        f"==> [{name:28s}] AC-4KB: Sil12={ac['silesia12']['mean_bpb']:.4f} | Mod7={ac['modern7']['mean_bpb']:.4f} | "
        f"Orig10={ac['orig10']['mean_bpb']:.4f} (avg3={ac['avg3']:.4f}) | "
        f"Aligned avg3: 4K={bsz['4096']['avg3']:.4f} 2K={bsz['2048']['avg3']:.4f} 1K={bsz['1024']['avg3']:.4f} "
        f"512={bsz['512']['avg3']:.4f} 256={bsz['256']['avg3']:.4f} 128={bsz['128']['avg3']:.4f} | "
        f"buks={ev['buks_4k']:.1f} ffn0={ev['ffn_zero_4k']:.1f}% | {(time.time()-t0)/60:.1f}m",
        flush=True,
    )
    del fn_hard, fn_soft, model, opt
    gc.collect(); torch.cuda.empty_cache(); torch._dynamo.reset()
    return {"name": name, "config": cfg, "hw": hw, "train_sec": round(el_tr, 1), "eval_29files": ev}


def main():
    print(f"GPU: {torch.cuda.get_device_name(0)} | AMP={AMP_DTYPE} | compile={USE_COMPILE}", flush=True)
    corp = np.memmap(CORPUS_PATH, dtype=np.uint8, mode="r")
    suites = get_suites()
    arms = [
        ("F1_GrandChampion_Hash_vb32", dict(arch="hash", d_model=528, n_layers=2, n_heads=16, d_ff=1280, val_bits=32, act_bits=5, ffn_type="swiglu", soft_frac=0.60)),
        ("F2_HW_GatedDeltaNet_Copy4H", dict(arch="gdn",  d_model=528, n_layers=2, n_heads=8,  d_ff=1536, val_bits=32, act_bits=5, ffn_type="swiglu", soft_frac=0.0)),
        ("F3_UltraLowPower_A4_ReLU2",  dict(arch="hash", d_model=528, n_layers=2, n_heads=16, d_ff=1920, val_bits=32, act_bits=4, ffn_type="relu2",  soft_frac=0.60)),
    ]
    results = []
    done_names = set()
    if RESULTS_PATH.exists():
        try:
            prev = json.loads(RESULTS_PATH.read_text())
            results = prev.get("results", [])
            done_names = {r["name"] for r in results}
            print(f"Resuming from {RESULTS_PATH} with completed arms: {sorted(done_names)}", flush=True)
        except Exception:
            pass
    for name, cfg in arms:
        if name in done_names:
            continue
        r = run_arm(name, cfg, corp, suites, steps=10000)
        results.append(r)
        done_names.add(name)
        with open(RESULTS_PATH, "w") as f:
            json.dump({"gpu": torch.cuda.get_device_name(0), "steps": 10000, "results": results}, f, indent=2)

    print("\n=== ALL 3 FINAL ARCHITECTURE LOCK-IN ARMS COMPLETE! ===", flush=True)
    for r in results:
        ac = r["eval_29files"]["ac_4kb"]; bsz = r["eval_29files"]["by_size"]
        print(
            f"  {r['name']:28s} | ROM={r['hw']['packed_mb']:.2f}MB A{r['hw']['act_bits']} SRAM={r['hw']['total_sram_kb']:.0f}KB | "
            f"Sil12={ac['silesia12']['mean_bpb']:.4f} Mod7={ac['modern7']['mean_bpb']:.4f} Orig10={ac['orig10']['mean_bpb']:.4f} (avg3={ac['avg3']:.4f}) | "
            f"128B={bsz['128']['avg3']:.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
