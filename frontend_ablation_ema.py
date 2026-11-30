#!/usr/bin/env python3
"""Input Front-End + Multi-Timescale MinGRU + Sparse-EMA Ablations on Top of 4L_8H_EMA25_HashFormer.

Directly compares against our 4L_8H_EMA25_Dense baseline (2.8053 float / 2.8063 INT6 / 2.8256 INT4):
  1. `EMA25_FE1_MultiConv_Chrono`:
       - Multi-scale depthwise causal Conv4 + Conv8 + Conv16 (split across d_model channels -> zero param bloat!)
       - Multi-timescale MinGRU forget-gate bias init (log-spaced horizons 2B..512B -> zero extra hardware!)
  2. `EMA25_FE2_Arith_DWORD_QWORD`:
       - Everything in FE1 PLUS:
       - Arithmetic/Bitwise input taps (<150 gates in silicon!):
           delta1 (b[t-1]-b[t-2]), delta2 (stride-2/bf16), delta4 (stride-4/DWORD/RGBA),
           delta8 (stride-8/QWORD), xor1, xor4, and exact equality flags eq1/eq2/eq4/eq8!
       - Multi-order XOR-folded N-gram & Nibble input embeddings up to full 4B DWORD + 8B QWORD:
           1B byte + hi/lo nibble + 2B bigram (1K) + 4B DWORD (2K) + 8B QWORD (2K) + delta1/delta4!
  3. `EMA25_FE3_Sparse`:
       - Everything in FE2 PLUS learned 1-bit sparse Write/Read gates (lam_w=0.005, lam_r=0.002),
         testing 5x fewer RMW EMA writes (enabling 1R1W SRAM!) alongside the full front-end!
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
from ema_hashformer_test import EMAInlineHashAttn, RMSNorm
from run_nand_evo import binary_ac_encode_block


def extract_frontend_features(raw_u8: torch.Tensor) -> dict[str, torch.Tensor]:
    """Strictly causal input features at position t from raw_u8[0 .. t-1] (NEVER sees raw_u8[t]!).
    raw_u8: (B, L) int64 in 0..255.
    """
    B, L = raw_u8.shape
    dev = raw_u8.device
    # b_lag[k] = byte at t - k (for k = 1..9), 0 when out of bounds
    lags = {}
    for k in range(1, 10):
        z = torch.zeros((B, L), device=dev, dtype=torch.int64)
        if k < L:
            z[:, k:] = raw_u8[:, :-k]
        lags[k] = z

    b1 = lags[1]
    x_tok = b1.clone()
    x_tok[:, 0] = 256  # BOS at position 0

    # Hardware-native XOR-shift / CRC-style hashes (zero multipliers in RTL!)
    # 2B bigram hash (10-bit -> 1024 entries)
    h2 = ((b1 * 257) ^ (lags[2] * 31) ^ (lags[2] >> 3)) & 1023
    # 4B DWORD hash (11-bit -> 2048 entries)
    h4 = ((b1 * 131) ^ (lags[2] * 521) ^ (lags[3] * 1031) ^ (lags[4] * 17)) & 2047
    # 8B QWORD hash (11-bit -> 2048 entries)
    h8 = (h4 ^ (lags[5] * 257) ^ (lags[6] * 613) ^ (lags[7] * 1229) ^ (lags[8] * 89)) & 2047

    # Arithmetic & bitwise taps (<150 gates in hardware!)
    d1 = (b1 - lags[2]) & 255
    d2 = (b1 - lags[3]) & 255
    d4 = (b1 - lags[5]) & 255
    d8 = (b1 - lags[9]) & 255
    x1 = b1 ^ lags[2]
    x4 = b1 ^ lags[5]

    # Exact bit-plane + equality flags vector (6 * 8 + 4 = 52 binary bits -> 1 tiny linear projection!)
    sh8 = torch.arange(7, -1, -1, device=dev, dtype=torch.int64)
    bit_feats = torch.cat([
        ((v.unsqueeze(-1) >> sh8) & 1).float()
        for v in (d1, d2, d4, d8, x1, x4)
    ] + [
        (b1 == lags[2]).float().unsqueeze(-1),
        (b1 == lags[3]).float().unsqueeze(-1),
        (b1 == lags[5]).float().unsqueeze(-1),
        (b1 == lags[9]).float().unsqueeze(-1),
    ], dim=-1)  # (B, L, 52)

    return {
        "x_tok": x_tok,
        "hi_nib": (b1 >> 4) & 15,
        "lo_nib": b1 & 15,
        "h2": h2,
        "h4": h4,
        "h8": h8,
        "d1": d1,
        "d4": d4,
        "bit_feats": bit_feats,
    }


class MultiScaleCausalConv(nn.Module):
    """Parallel depthwise Conv4 + Conv8 + Conv16 split across channels (exact same width, 16-byte shift reg!)."""
    def __init__(self, d_model: int):
        super().__init__()
        assert d_model % 3 == 0
        c = d_model // 3
        self.c = c
        self.conv4 = nn.Conv1d(c, c, kernel_size=4, padding=3, groups=c)
        self.conv8 = nn.Conv1d(c, c, kernel_size=8, padding=7, groups=c)
        self.conv16 = nn.Conv1d(c, c, kernel_size=16, padding=15, groups=c)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, D)
        L = x.shape[1]
        xt = x.transpose(1, 2)
        x4, x8, x16 = xt.split(self.c, dim=1)
        y4 = self.conv4(x4)[..., :L]
        y8 = self.conv8(x8)[..., :L]
        y16 = self.conv16(x16)[..., :L]
        return torch.cat([y4, y8, y16], dim=1).transpose(1, 2)


class EnhancedEMABlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, alpha: float = 0.25,
                 sparse_gates: bool = False, multi_conv: bool = True, chrono_init: bool = True):
        super().__init__()
        self.n_rec = RMSNorm(d_model)
        self.dw_conv = MultiScaleCausalConv(d_model) if multi_conv else nn.Conv1d(d_model, d_model, kernel_size=8, padding=7, groups=d_model)
        self.multi_conv = multi_conv
        # Separate bias on gate k so Chrono multi-timescale horizons (2B..512B) initialize cleanly!
        self.rec_k = nn.Linear(d_model, d_model, bias=True)
        self.rec_v = nn.Linear(d_model, d_model, bias=False)
        if chrono_init:
            # In parallel_mingru_scan: z = sigmoid(k) is the UPDATE rate; 1 - z = keep rate!
            # Horizon H => z = 1/H => k_bias = log(z / (1 - z)) = -log(H - 1)!
            # Log-space horizons from 1.5 B (fast) up to 512 B (slow block-level state!)
            horizons = torch.exp(torch.linspace(math.log(1.5), math.log(512.0), d_model))
            z_init = 1.0 / horizons
            k_bias = torch.log(z_init / (1.0 - z_init))
            with torch.no_grad():
                self.rec_k.bias.copy_(k_bias)
        else:
            nn.init.zeros_(self.rec_k.bias)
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
        if self.multi_conv:
            hc = self.dw_conv(h)
        else:
            hc = self.dw_conv(h.transpose(1, 2))[..., : x.shape[1]].transpose(1, 2)
        h_act = F.silu(hc)
        rk = self.rec_k(h_act)
        rv = self.rec_v(h_act)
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


class FrontendEMAHashFormer(nn.Module):
    def __init__(self, d_model: int = 192, n_layers: int = 4, n_heads: int = 8, d_ff: int = 448,
                 alpha: float = 0.25, sparse_gates: bool = False,
                 multi_conv: bool = True, chrono_init: bool = True, rich_frontend: bool = False):
        super().__init__()
        self.rich_frontend = rich_frontend
        self.emb = nn.Embedding(257, d_model)
        if rich_frontend:
            # Compact multi-order n-gram (2B / 4B DWORD / 8B QWORD) + nibble + delta/XOR front-end!
            self.emb_hi = nn.Embedding(16, 32)
            self.emb_lo = nn.Embedding(16, 32)
            self.emb_h2 = nn.Embedding(1024, 48)
            self.emb_h4 = nn.Embedding(2048, 48)
            self.emb_h8 = nn.Embedding(2048, 48)
            self.emb_d1 = nn.Embedding(256, 32)
            self.emb_d4 = nn.Embedding(256, 32)
            self.fe_proj = nn.Linear(32 + 32 + 48 + 48 + 48 + 32 + 32 + 52, d_model, bias=False)
            nn.init.normal_(self.fe_proj.weight, std=0.02)

        self.blocks = nn.ModuleList([
            EnhancedEMABlock(d_model, n_heads=n_heads, d_ff=d_ff, alpha=alpha,
                             sparse_gates=sparse_gates, multi_conv=multi_conv, chrono_init=chrono_init)
            for _ in range(n_layers)
        ])
        self.norm = RMSNorm(d_model)
        self.head = nn.Linear(d_model, 256, bias=False)

    def forward(self, raw_u8: torch.Tensor, tau: float = 0.35, match_thresh: float = 7.0,
                hard_keys: bool = True, hard_match: bool = False, use_warmup_softmax: bool = False,
                exact_sram: bool = False, quant_bits: int = 0):
        feats = extract_frontend_features(raw_u8)
        h = self.emb(feats["x_tok"])
        if self.rich_frontend:
            fe = torch.cat([
                self.emb_hi(feats["hi_nib"]),
                self.emb_lo(feats["lo_nib"]),
                self.emb_h2(feats["h2"]),
                self.emb_h4(feats["h4"]),
                self.emb_h8(feats["h8"]),
                self.emb_d1(feats["d1"]),
                self.emb_d4(feats["d4"]),
                feats["bit_feats"].to(h.dtype),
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


def eval_fe_10ds(model: FrontendEMAHashFormer, test_data: dict, quant_bits: int = 6, n_blocks: int = 16) -> dict:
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
                bp = byte_probs_to_bit_probs(probs, raw_b[bi])
                ac_b, _ = binary_ac_encode_block(raw_b[bi], bp)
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
    ap.add_argument("--steps", type=int, default=3400)
    ap.add_argument("--suite", choices=["all3", "fe1", "fe2", "fe3_sparse"], default="all3")
    args = ap.parse_args()

    if args.dry_run:
        torch.manual_seed(0)
        raw = torch.randint(0, 256, (2, 128))
        # Strict causal test: flipping raw[:, 64] must NOT change outputs at t <= 64!
        raw2 = raw.clone()
        raw2[:, 64] = (raw2[:, 64] + 1) & 255
        for rich, sp in [(False, False), (True, False), (True, True)]:
            m = FrontendEMAHashFormer(d_model=96, n_layers=2, n_heads=4, d_ff=192, alpha=0.25,
                                      sparse_gates=sp, multi_conv=True, chrono_init=True, rich_frontend=rich).eval()
            with torch.no_grad():
                o1, _, _, _, _ = m(raw, hard_keys=True, hard_match=True, exact_sram=False)
                o2, _, _, _, _ = m(raw2, hard_keys=True, hard_match=True, exact_sram=False)
                o_hw, _, _, _, _ = m(raw, exact_sram=True, quant_bits=0)
            causal_diff = (o1[:, :65] - o2[:, :65]).abs().max().item()
            sram_diff = (o1 - o_hw).abs().max().item()
            assert causal_diff == 0.0, f"CAUSAL LEAK! {causal_diff}"
            assert sram_diff < 1e-4, f"SRAM MISMATCH! {sram_diff}"
            print(f"FE DRY RUN rich={rich} sparse={sp} OK! causal_diff={causal_diff:.1e} | sram_diff={sram_diff:.1e} | params={sum(p.numel() for p in m.parameters())/1e6:.2f}M")
        return

    tot_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    torch.cuda.set_per_process_memory_fraction(0.28 if tot_gb > 40 else 0.90)
    t_all = time.perf_counter()
    raw_mm = np.memmap(DATA_DIR / "_fpga_big_train_200mb.bin", dtype=np.uint8, mode="r")
    n_blocks = len(raw_mm) // 4096
    test_data = {n: np.array(np.frombuffer(Path(p).read_bytes()[:65536], dtype=np.uint8)[:65536], copy=True) for n, p in TEST_FILES.items()}

    specs = []
    if args.suite in ("all3", "fe1"):
        specs.append(("EMA25_FE1_MultiConv_Chrono", False, False, 0.0, 0.0))
    if args.suite in ("all3", "fe2"):
        specs.append(("EMA25_FE2_Arith_DWORD_QWORD", True, False, 0.0, 0.0))
    if args.suite in ("all3", "fe3_sparse"):
        specs.append(("EMA25_FE3_Arith_QWORD_Sparse", True, True, 0.005, 0.002))

    summary = {}
    out_path = RESULTS_DIR / "frontend_ablation_ema_results.json"
    if out_path.exists():
        try:
            summary = json.loads(out_path.read_text()).get("models", {})
        except Exception:
            pass

    for tag, rich, sp, lam_w, lam_r in specs:
        t0 = time.perf_counter()
        torch.manual_seed(42)
        model = FrontendEMAHashFormer(
            d_model=192, n_layers=4, n_heads=8, d_ff=448, alpha=0.25,
            sparse_gates=sp, multi_conv=True, chrono_init=True, rich_frontend=rich
        ).cuda()
        n_params = sum(p.numel() for p in model.parameters())
        print(f"\n=== [{tag}] rich_fe={rich} sparse={sp} | params={n_params/1e6:.2f}M | Conv4+8+16 + Chrono-MinGRU + EMA25 ===", flush=True)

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
            hard_match = (frac > 0.25)
            sp_ramp = min(1.0, max(0.0, (step - 1000) / 1000.0)) if sp else 0.0

            if step <= l1024_steps:
                bs, L, grad_accum = 8, 1024, 1
            else:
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
                rt = torch.from_numpy(raw_batch.astype(np.int64)).cuda()

                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits, wr, rr, bal, _ = model(
                        rt, tau=tau, match_thresh=7.0, hard_keys=hard_keys,
                        hard_match=hard_match, use_warmup_softmax=use_warmup, exact_sram=False
                    )
                    ce_bpb = F.cross_entropy(logits.reshape(-1, 256), rt.reshape(-1)) / math.log(2.0)
                    loss = (ce_bpb + 0.02 * bal + sp_ramp * (lam_w * wr + lam_r * rr)) / grad_accum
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
                print(f"  [{tag}] step {step:4d}/{args.steps} | L={L:4d} | tau={tau:.3f} ema_mode={not use_warmup} | "
                      f"ema={ema:.4f} | W={wr_val*100:4.1f}% R={rr_val*100:4.1f}% bal={bal_val:.3f} | {time.perf_counter()-t0:.1f}s", flush=True)

        torch.save(model.state_dict(), RESULTS_DIR / f"{tag}.pt")
        hw_q6 = eval_fe_10ds(model, test_data, quant_bits=6, n_blocks=16)
        hw_q4 = eval_fe_10ds(model, test_data, quant_bits=4, n_blocks=16)
        hw_q3 = eval_fe_10ds(model, test_data, quant_bits=3, n_blocks=16)
        hw_q2 = eval_fe_10ds(model, test_data, quant_bits=2, n_blocks=16)
        print(f"\n==> [{tag}] EXACT O(1) SHIFT-ADD / COUNTER EMA SRAM (16 blks/ds):", flush=True)
        print(f"    INT6 EMA (96 KB) : all10={hw_q6['mean_all10']:.4f} (text5={hw_q6['mean_text5']:.4f}, bin5={hw_q6['mean_bin5']:.4f})", flush=True)
        print(f"    INT4 EMA (64 KB) : all10={hw_q4['mean_all10']:.4f} (text5={hw_q4['mean_text5']:.4f}, bin5={hw_q4['mean_bin5']:.4f})", flush=True)
        print(f"    INT3 EMA (48 KB) : all10={hw_q3['mean_all10']:.4f} (text5={hw_q3['mean_text5']:.4f}, bin5={hw_q3['mean_bin5']:.4f})", flush=True)
        print(f"    INT2 SAT (32 KB) : all10={hw_q2['mean_all10']:.4f} (text5={hw_q2['mean_text5']:.4f}, bin5={hw_q2['mean_bin5']:.4f})", flush=True)
        for st in hw_q6["layer_sram_stats"]:
            print(f"    L{st['layer']}: W={st['write_rate_pct']:4.1f}% R={st['read_rate_pct']:4.1f}% "
                  f"hit={st['hit_rate_pct']:4.1f}% | buckets={st['avg_buckets_of_256']:5.1f}/256", flush=True)
        for k, v in hw_q6["datasets"].items():
            print(f"    {k:20s}: int6={v:.4f} | int4={hw_q4['datasets'][k]:.4f} | int3={hw_q3['datasets'][k]:.4f} | int2={hw_q2['datasets'][k]:.4f}", flush=True)

        summary[tag] = {
            "rich_frontend": rich, "sparse_gates": sp, "n_params": n_params,
            "elapsed_sec": round(time.perf_counter() - t0, 1),
            "exact_ema_int6_16blk": hw_q6, "exact_ema_int4_16blk": hw_q4,
            "exact_ema_int3_16blk": hw_q3, "exact_ema_int2_16blk": hw_q2,
        }
        out_path.write_text(json.dumps({"elapsed_sec": round(time.perf_counter() - t_all, 1), "models": summary}, indent=2))
        del model
        torch.cuda.empty_cache()

    print(f"\nSaved Front-End EMA Ablations -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
