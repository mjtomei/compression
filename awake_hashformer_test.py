#!/usr/bin/env python3
"""Awake O(1) Inline Binary-Key HashFormer (`4L x 8H`, 16.0 KB Total Inline SRAM)
Fixing the NULL-sink Cold-Start Bug — Testing BOTH Non-Sparse (Dense) AND Gentle-Sparse!

Four targeted fixes over the starved run:
  1. NULL-Sink Curriculum: anneal null_thresh from -2.0 (step 0..35%: pure soft binary attention
     so ALL 8 heads get full dense gradients to discover long-range induction & fuzzy matches!)
     up to +7.5 (step 35%..85%: exact 8-bit SRAM match limit) alongside tau: 1.2 -> 0.04!
  2. Half Tied (`q = k`, 4 heads/layer -> instant exact-context induction from step 1!)
     + Half Untied (`q != k`, 4 heads/layer -> asymmetric structural queries!).
  3. Key Bit-Balance Anti-Collapse Regularizer (`0.02 * (mean(k)^2 + mean(q)^2)` -> spreads
     keys uniformly across all 256 SRAM slots instead of collapsing to 5 buckets!).
  4. Direct Head-to-Head Comparison:
       - `4L_8H_Awake_Dense`  (non-sparse: 100% W/R, tests maximum recall lift over NoHash 3.056!)
       - `4L_8H_Awake_Sparse` (gentle-sparse: lam_w=0.005, lam_r=0.002 -> ~25-45% W/R without starving!)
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


def ste_pm1(x: torch.Tensor) -> torch.Tensor:
    s = torch.tanh(x)
    h = torch.where(x >= 0.0, torch.ones_like(x), -torch.ones_like(x))
    return h + (s - s.detach())


def ste_01(x: torch.Tensor) -> torch.Tensor:
    s = torch.sigmoid(x)
    h = (x >= 0.0).to(x.dtype)
    return h + (s - s.detach())


class AwakeInlineHashAttn(nn.Module):
    """8-head (4 tied q=k + 4 untied q!=k), 8-bit key (256-slot), 16-bit inline binary value SRAM (512 B/head)."""
    def __init__(self, d_model: int, n_heads: int = 8, key_bits: int = 8, val_bits: int = 16, sparse_gates: bool = False):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_tied = n_heads // 2
        self.key_bits = key_bits
        self.val_bits = val_bits
        self.sparse_gates = sparse_gates

        self.q_proj = nn.Linear(d_model, n_heads * key_bits, bias=True)
        # Only untied heads need separate k_proj!
        self.k_untied_proj = nn.Linear(d_model, (n_heads - self.n_tied) * key_bits, bias=True)
        self.v_proj = nn.Linear(d_model, n_heads * val_bits, bias=False)
        if sparse_gates:
            self.wg_proj = nn.Linear(d_model, n_heads, bias=True)
            self.rg_proj = nn.Linear(d_model, n_heads, bias=True)
            nn.init.constant_(self.wg_proj.bias, 1.0)
            nn.init.constant_(self.rg_proj.bias, 1.2)

        self.null_v = nn.Parameter(torch.zeros(n_heads, val_bits))
        self.v_scale = nn.Parameter(torch.full((1, 1, n_heads, 1), 0.25))
        self.out_proj = nn.Linear(n_heads * val_bits, d_model, bias=False)

    def _encode(self, x: torch.Tensor, hard_keys: bool = True):
        B, L, _ = x.shape
        qr = self.q_proj(x).reshape(B, L, self.n_heads, self.key_bits)
        ku = self.k_untied_proj(x).reshape(B, L, self.n_heads - self.n_tied, self.key_bits)
        kr = torch.cat([qr[:, :, : self.n_tied, :], ku], dim=2)
        vr = self.v_proj(x).reshape(B, L, self.n_heads, self.val_bits)

        # Anti-collapse key bit-balance loss (encourages 50/50 +1/-1 per bit across batch & seq!)
        k_soft = torch.tanh(kr.float())
        q_soft = torch.tanh(qr.float())
        bal_loss = k_soft.mean(dim=(0, 1)).pow(2).mean() + q_soft.mean(dim=(0, 1)).pow(2).mean()

        if hard_keys:
            q = ste_pm1(qr)
            k = ste_pm1(kr)
        else:
            q = torch.tanh(qr)
            k = torch.tanh(kr)

        if self.sparse_gates:
            wgr, rgr = self.wg_proj(x), self.rg_proj(x)
            wg = ste_01(wgr) if hard_keys else torch.sigmoid(wgr)
            rg = ste_01(rgr) if hard_keys else torch.sigmoid(rgr)
        else:
            wg = torch.ones((B, L, self.n_heads), device=x.device, dtype=x.dtype)
            rg = torch.ones((B, L, self.n_heads), device=x.device, dtype=x.dtype)

        v = ste_pm1(vr) * self.v_scale
        return q, k, v, wg, rg, bal_loss

    def forward_soft_hamming(self, x: torch.Tensor, tau: float = 0.25, null_thresh: float = 7.6, hard_keys: bool = True, hard_select: bool = False):
        B, L, _ = x.shape
        q, k, v, wg, rg, bal_loss = self._encode(x, hard_keys=hard_keys)

        q_h = q.permute(0, 2, 1, 3)
        k_shift = torch.zeros_like(k)
        k_shift[:, 1:] = k[:, :-1]
        k_h = k_shift.permute(0, 2, 1, 3)
        v_h = v.permute(0, 2, 1, 3)
        wg_h = wg.permute(0, 2, 1)
        rg_h = rg.permute(0, 2, 1)

        sim = torch.matmul(q_h.float(), k_h.float().transpose(-2, -1))
        pos = torch.arange(L, device=x.device, dtype=torch.float32)
        # recency in [0, 1.2]: exact match (8 + rec >= 8.0) > null_thresh (7.6) > 1-bit miss (6 + rec <= 7.2)!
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
            # Straight-Through Exact-SRAM Select: forward = 100% exact last-write SRAM overwrite (0.0000 gap!),
            # backward = smooth softmax gradient!
            idx_max = cat_scores.argmax(dim=-1, keepdim=True)
            attn_hard = torch.zeros_like(attn_soft).scatter_(-1, idx_max, 1.0)
            attn = attn_hard + (attn_soft - attn_soft.detach())
        else:
            attn = attn_soft

        y = torch.matmul(attn[..., :L].to(v.dtype), v_h)
        nv = self.null_v[None, :, None, :].to(v.dtype) * self.v_scale.permute(0, 2, 1, 3).to(v.dtype)
        y = (y + attn[..., L:].to(v.dtype) * nv) * rg_h.unsqueeze(-1).to(v.dtype)
        y = y.transpose(1, 2).reshape(B, L, self.n_heads * self.val_bits)
        return self.out_proj(y), wg.float().mean(), rg.float().mean(), bal_loss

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
        nv = self.null_v[None, None, :, :].to(v.dtype) * self.v_scale.to(v.dtype)
        y = torch.where(valid.unsqueeze(-1), gathered, nv) * rg.unsqueeze(-1).to(v.dtype)
        y = y.reshape(B, L, self.n_heads * self.val_bits)
        stats = {
            "write_rate_pct": float(wg[:, 1:].float().mean().item() * 100.0),
            "read_rate_pct": float(rg[:, 1:].float().mean().item() * 100.0),
            "hit_rate_pct": float(valid[:, 1:].float().mean().item() * 100.0),
            "avg_buckets_of_256": float(np.mean(uniq_b)),
        }
        return self.out_proj(y), stats


class AwakeBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, sparse_gates: bool = False):
        super().__init__()
        self.n_rec = RMSNorm(d_model)
        self.dw_conv = nn.Conv1d(d_model, d_model, kernel_size=8, padding=7, groups=d_model)
        self.rec_kv = nn.Linear(d_model, 2 * d_model, bias=False)
        self.rec_out = nn.Linear(d_model, d_model, bias=False)

        self.n_attn = RMSNorm(d_model)
        self.hash_attn = AwakeInlineHashAttn(d_model, n_heads=n_heads, key_bits=8, val_bits=16, sparse_gates=sparse_gates)

        self.n_ff = RMSNorm(d_model)
        self.w12 = nn.Linear(d_model, 2 * d_ff, bias=False)
        self.w3 = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor, tau: float = 0.25, null_thresh: float = 7.6, hard_keys: bool = True, hard_select: bool = False, exact_sram: bool = False):
        h = self.n_rec(x)
        hc = self.dw_conv(h.transpose(1, 2))[..., : x.shape[1]].transpose(1, 2)
        rk, rv = self.rec_kv(F.silu(hc)).chunk(2, dim=-1)
        x = x + self.rec_out(parallel_mingru_scan(rk, rv).to(x.dtype))

        ha = self.n_attn(x)
        if exact_sram:
            ao, st = self.hash_attn.forward_exact_sram(ha)
            wr = rr = bal = torch.tensor(0.0, device=x.device)
        else:
            ao, wr, rr, bal = self.hash_attn.forward_soft_hamming(ha, tau=tau, null_thresh=null_thresh, hard_keys=hard_keys, hard_select=hard_select)
            st = None
        x = x + ao

        u, g = self.w12(self.n_ff(x)).chunk(2, dim=-1)
        x = x + self.w3(F.silu(u) * g)
        return x, wr, rr, bal, st


class AwakeHashFormer4L(nn.Module):
    def __init__(self, d_model: int = 192, n_layers: int = 4, n_heads: int = 8, d_ff: int = 448, sparse_gates: bool = False):
        super().__init__()
        self.emb = nn.Embedding(257, d_model)
        self.blocks = nn.ModuleList([AwakeBlock(d_model, n_heads=n_heads, d_ff=d_ff, sparse_gates=sparse_gates) for _ in range(n_layers)])
        self.norm = RMSNorm(d_model)
        self.head = nn.Linear(d_model, 256, bias=False)

    def forward(self, x_in: torch.Tensor, tau: float = 0.25, null_thresh: float = 7.6, hard_keys: bool = True, hard_select: bool = False, exact_sram: bool = False):
        h = self.emb(x_in)
        wrs, rrs, bals, stats = [], [], [], []
        for blk in self.blocks:
            h, wr, rr, bal, st = blk(h, tau=tau, null_thresh=null_thresh, hard_keys=hard_keys, hard_select=hard_select, exact_sram=exact_sram)
            wrs.append(wr); rrs.append(rr); bals.append(bal)
            if st is not None:
                stats.append(st)
        return self.head(self.norm(h)), sum(wrs)/len(wrs), sum(rrs)/len(rrs), sum(bals)/len(bals), stats


def eval_awake_10ds(model: AwakeHashFormer4L, test_data: dict, exact_sram: bool = True, n_blocks: int = 16) -> dict:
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
                logits, _, _, _, lstats = model(xt, tau=0.08, null_thresh=7.6, hard_keys=True, hard_select=False, exact_sram=exact_sram)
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
    ap.add_argument("--suite", choices=["both", "dense", "sparse"], default="both")
    args = ap.parse_args()

    if args.dry_run:
        torch.manual_seed(0)
        for sp in (False, True):
            a = AwakeInlineHashAttn(64, n_heads=8, key_bits=8, val_bits=16, sparse_gates=sp)
            x = torch.randn(2, 64, 64)
            # Notice: with hard_select=True, EXACT bit-for-bit SRAM equivalence holds even at healthy tau=0.25!
            ys, _, _, _ = a.forward_soft_hamming(x, tau=0.25, null_thresh=7.6, hard_keys=True, hard_select=True)
            yh, st = a.forward_exact_sram(x)
            print(f"AWAKE DRY RUN sparse={sp} (STE hard_select @ tau=0.25) OK! max_diff={(ys - yh).abs().max().item():.2e} | st={st}")
        return

    torch.cuda.set_per_process_memory_fraction(0.28)
    t_all = time.perf_counter()
    raw_mm = np.memmap(DATA_DIR / "_fpga_big_train_200mb.bin", dtype=np.uint8, mode="r")
    n_blocks = len(raw_mm) // 4096
    test_data = {n: np.array(np.frombuffer(Path(p).read_bytes()[:65536], dtype=np.uint8)[:65536], copy=True) for n, p in TEST_FILES.items()}

    specs = []
    if args.suite in ("both", "dense"):
        specs.append(("4L_8H_Awake_Dense",  False, 0.0,   0.0))
    if args.suite in ("both", "sparse"):
        specs.append(("4L_8H_Awake_Sparse", True,  0.005, 0.002))

    summary = {}
    for tag, sp, lam_w, lam_r in specs:
        t0 = time.perf_counter()
        torch.manual_seed(42)
        model = AwakeHashFormer4L(d_model=192, n_layers=4, n_heads=8, d_ff=448, sparse_gates=sp).cuda()
        n_params = sum(p.numel() for p in model.parameters())
        print(f"\n=== [{tag}] sparse={sp} | params={n_params/1e6:.2f}M | 16.0 KB Inline SRAM (4 tied + 4 untied heads/L) ===", flush=True)

        opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=0.01)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=1.5e-4)
        rng = np.random.default_rng(77)

        l1024_steps = int(args.steps * 0.80)
        model.train()
        ema = None
        for step in range(1, args.steps + 1):
            frac = (step - 1) / max(1, args.steps - 1)
            # 1) Smooth temperature 1.2 -> 0.08 (healthy gradient scale — STE hard_select guarantees 0.0000 HW gap!)
            tau = 1.20 * ((0.08 / 1.20) ** frac)
            # 2) NULL-sink curriculum: -2.0 (fully awake soft attention) for first 30%, ramp -2.0 -> +7.6 (30%..65%),
            #    then lock at +7.6 with EXACT Straight-Through Hardware-SRAM Select for the final 35% of training!
            if frac <= 0.30:
                null_th = -2.0
            elif frac <= 0.65:
                null_th = -2.0 + 9.6 * ((frac - 0.30) / 0.35)
            else:
                null_th = 7.6
            hard_keys = (step > 350)
            hard_select = (frac > 0.65)
            sp_ramp = min(1.0, max(0.0, (step - 1000) / 1000.0)) if sp else 0.0

            if step <= l1024_steps:
                bs, L = 8, 1024
                blks = rng.integers(0, n_blocks, size=bs)
                offs = rng.integers(0, 4096 - L + 1, size=bs)
                raw_batch = np.stack([raw_mm[b * 4096 + o : b * 4096 + o + L] for b, o in zip(blks, offs)])
            else:
                bs, L = 2, 4096
                blks = rng.integers(0, n_blocks, size=bs)
                raw_batch = np.stack([raw_mm[b * 4096 : (b + 1) * 4096] for b in blks])

            x_in = np.empty((bs, L), dtype=np.int64)
            x_in[:, 0] = 256
            x_in[:, 1:] = raw_batch[:, :-1]
            xt = torch.from_numpy(x_in).cuda()
            yt = torch.from_numpy(raw_batch.astype(np.int64)).cuda()

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits, wr, rr, bal, _ = model(xt, tau=tau, null_thresh=null_th, hard_keys=hard_keys, hard_select=hard_select, exact_sram=False)
                ce_bpb = F.cross_entropy(logits.reshape(-1, 256), yt.reshape(-1)) / math.log(2.0)
                loss = ce_bpb + 0.02 * bal + sp_ramp * (lam_w * wr + lam_r * rr)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()

            v = ce_bpb.item()
            ema = v if ema is None else 0.95 * ema + 0.05 * v
            if step % 680 == 0 or step == l1024_steps or step == args.steps:
                print(f"  [{tag}] step {step:4d}/{args.steps} | L={L:4d} | tau={tau:.3f} null={null_th:+.2f} | "
                      f"ema={ema:.4f} | W={wr.item()*100:4.1f}% R={rr.item()*100:4.1f}% bal={bal.item():.3f} | {time.perf_counter()-t0:.1f}s", flush=True)

        torch.save(model.state_dict(), RESULTS_DIR / f"{tag}.pt")
        soft_4b = eval_awake_10ds(model, test_data, exact_sram=False, n_blocks=4)
        hw_4b = eval_awake_10ds(model, test_data, exact_sram=True, n_blocks=4)
        hw_16b = eval_awake_10ds(model, test_data, exact_sram=True, n_blocks=16)
        gap = hw_4b["mean_all10"] - soft_4b["mean_all10"]

        print(f"==> [{tag}] EXACT O(1) 16.0 KB INLINE SRAM (16 blks/ds): "
              f"all10={hw_16b['mean_all10']:.4f} (text5={hw_16b['mean_text5']:.4f}, bin5={hw_16b['mean_bin5']:.4f}) bpb | "
              f"soft->HW gap={gap:+.4f} bpb!", flush=True)
        for st in hw_16b["layer_sram_stats"]:
            print(f"    L{st['layer']}: W={st['write_rate_pct']:4.1f}% R={st['read_rate_pct']:4.1f}% "
                  f"hit={st['hit_rate_pct']:4.1f}% | buckets={st['avg_buckets_of_256']:5.1f}/256", flush=True)
        for k, v in hw_16b["datasets"].items():
            print(f"    {k:20s}: {v:.4f} bpb", flush=True)

        summary[tag] = {
            "sparse_gates": sp, "n_params": n_params, "total_sram_kb": 16.0,
            "elapsed_sec": round(time.perf_counter() - t0, 1),
            "soft_4blk_all10": soft_4b["mean_all10"], "hw_4blk_all10": hw_4b["mean_all10"],
            "soft_to_hw_gap_bpb": round(gap, 4), "exact_sram_16blk": hw_16b,
        }
        (RESULTS_DIR / "awake_hashformer_results.json").write_text(
            json.dumps({"elapsed_sec": round(time.perf_counter() - t_all, 1), "models": summary}, indent=2)
        )
        del model
        torch.cuda.empty_cache()

    print(f"\nSaved Awake HashFormer results -> {RESULTS_DIR / 'awake_hashformer_results.json'}", flush=True)


if __name__ == "__main__":
    main()
