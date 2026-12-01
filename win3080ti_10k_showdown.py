#!/usr/bin/env python3
"""5-Arm 10,000-Step (320 MB/arm) Scale Showdown on Real 22 GB Corpus (windows-wsl RTX 3080 Ti).

Evaluates on ALL 29 real benchmark files (Silesia-12, Modern-7, Orig-10) across 5 block sizes
(4096 B, 2048 B, 1024 B, 512 B, 256 B) with bit-exact O(1) 1-Slot SRAM (+4B header) AND
bit-exact 4 KB Binary Arithmetic Coding!

Arms (10,000 steps x 32 KB/step = 320 MB/arm):
  S1_2L_Tied_Copy4H_Hard1_MultiL   : 2L_RecPar (4 stages) + 100% Tied + Copy4H, 36.25 KB, HardFromStep1 + Multi-L {256,512,1024}
  S2_2L_Tied_Copy4H_SoftHard_MultiL: Same as S1, Soft (hs=0) 60% -> Hard (hs=1) 40% (settles Hard1 vs Soft->Hard at 10k scale!)
  S3_2L_Tied_Copy4H_Hard1_L512     : Same as S1, pure L=512 (settles Multi-L vs L=512 across all 5 block sizes at 10k scale!)
  S4_1L_Tied_Copy4H_Hard1_MultiL   : 1L_RecPar (2 stages) + 100% Tied + Copy4H, 36.25 KB, HardFromStep1 + Multi-L (2-stage vs 4-stage!)
  S5_2L_Tied_Copy4H_vb32_68KB      : Same as S1 with val_bits=32 (68.25 KB SRAM) (verifies vb=32 SRAM payoff at 10k scale!)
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
from legion_arch_upgrades_sweep import (
    AMP_DTYPE,
    USE_COMPILE,
    HashFormerUpgraded,
    compute_exact_byte_copy,
)

BENCH_V2_DIR = DATA_DIR / "bench_v2"
SILESIA_DIR = BENCH_V2_DIR / "silesia"
CORPUS_PATH = DATA_DIR / "_corpus_v2_real_22gb.bin"
RESULTS_PATH = RESULTS_DIR / "win3080ti_10k_showdown_results.json"


def forward_with_hs(model: HashFormerUpgraded, x_in: torch.Tensor, tau, null_thresh,
                    hard_select: bool = True, exact_sram: bool = False, copy_precomp=None):
    """Exact forward supporting both hard_select=False (Soft) and hard_select=True (Hard STE)."""
    h = model.emb(x_in)
    bskip = model.byte_skip_emb(x_in) if model.byte_skip_emb is not None else None
    bals, stats = [], []
    last_xn = h
    for i, blk in enumerate(model.blocks):
        if blk.conv_4scale:
            hc = blk.conv(blk.n_rec(h))
        else:
            hc = F.silu(blk.dw_conv(blk.n_rec(h)))
        from legion_arch_upgrades_sweep import parallel_mingru_scan
        h_rec = parallel_mingru_scan(blk.rec_k(hc), blk.rec_v(hc)).to(h.dtype)
        h = h + blk.rec_out(blk.n_rec_mid(h_rec))
        if i == 0 and bskip is not None:
            h = h + bskip
        xn = blk.n_par(h)
        if exact_sram:
            ao, st = blk.hash_attn.forward_exact_sram(xn)
            bal = torch.zeros((), device=h.device)
        else:
            ao, bal = blk.hash_attn.forward_train(
                xn, tau=tau, null_thresh=null_thresh, hard_keys=True, hard_select=hard_select
            )
            st = None
        if blk.ffn_type == "relu2":
            act = F.relu(blk.w1(xn)).square()
            ff_out = blk.w2(blk.n_ff_mid(act))
        else:
            u, g = blk.w12(xn).chunk(2, dim=-1)
            act = F.silu(u) * g
            ff_out = blk.w3(blk.n_ff_mid(act))
        h = h + ao + ff_out
        last_xn = xn
        bals.append(bal)
        if st is not None:
            stats.append(st)

    logits = model.head(model.norm(h))
    if model.direct_copy_ngrams is not None:
        if copy_precomp is None:
            pred_b, hit_m = compute_exact_byte_copy(x_in, model.direct_copy_ngrams, key_bits=model.key_bits)
        else:
            pred_b, hit_m = copy_precomp
        alpha = F.softplus(model.copy_gate(last_xn.float())) * hit_m
        logits = logits.float().scatter_add(-1, pred_b, alpha).to(logits.dtype)
        if exact_sram and stats:
            stats[-1]["copy_hit_pct"] = float(hit_m[:, 1:].mean().item() * 100.0)
    return logits, sum(bals) / len(model.blocks), stats


class ShowdownWrapper(nn.Module):
    def __init__(self, base: HashFormerUpgraded, hard_select: bool = True):
        super().__init__()
        self.base = base
        self.hard_select = hard_select

    def forward(self, x_in, tau, null_thresh, copy_precomp=None):
        return forward_with_hs(self.base, x_in, tau=tau, null_thresh=null_thresh,
                               hard_select=self.hard_select, exact_sram=False, copy_precomp=copy_precomp)


def get_suites():
    silesia_map = {p.name: p for p in sorted(SILESIA_DIR.iterdir()) if p.is_file()} if SILESIA_DIR.exists() else {}
    modern_map = {p.stem.replace("heldout_", ""): p for p in sorted(BENCH_V2_DIR.glob("heldout_*.bin"))} if BENCH_V2_DIR.exists() else {}
    orig10_map = {k: Path(v) for k, v in TEST_FILES.items() if Path(v).exists()}
    return {"silesia12": silesia_map, "modern7": modern_map, "orig10": orig10_map}


@torch.inference_mode()
def eval_all_29_multi_size(model: HashFormerUpgraded, suites: dict, n_blocks_4k: int = 8):
    """Exact O(1) 1-Slot evaluation across all 29 files:
      - Bit-exact Binary AC on 4 KB blocks (n_blocks_4k=8 blocks/file -> super crisp & fast!)
      - Exact 1-Slot cross-entropy (+4B header) across 4096 / 2048 / 1024 / 512 / 256 B!
    """
    model.eval()
    block_sizes = (4096, 2048, 1024, 512, 256)
    res = {"ac_4kb": {}, "by_size": {str(b): {} for b in block_sizes}, "buks_4k": 0.0, "copy_hit_4k": 0.0}
    buks_all, cp_all = [], []

    with torch.amp.autocast("cuda", dtype=AMP_DTYPE):
        for sname, fmap in suites.items():
            ac_ds = {}
            sz_ds = {str(b): {} for b in block_sizes}
            for fname, path in fmap.items():
                raw = np.frombuffer(path.read_bytes()[: n_blocks_4k * 4096], dtype=np.uint8)
                nb4 = min(len(raw) // 4096, n_blocks_4k)
                if nb4 == 0:
                    continue
                # 1. Exact 4 KB Binary AC + exact 4 KB CE
                raw4 = raw[: nb4 * 4096].reshape(nb4, 4096)
                xin4 = np.empty((nb4, 4096), dtype=np.int64)
                xin4[:, 0] = 256; xin4[:, 1:] = raw4[:, :-1]
                tot_ac = tot_hdr = 0
                ce4_sum = 0.0
                for bi in range(nb4):
                    xt = torch.from_numpy(xin4[bi : bi + 1]).cuda()
                    yt = torch.from_numpy(raw4[bi : bi + 1].astype(np.int64)).cuda()
                    logits, _, sts = forward_with_hs(model, xt, tau=0.25, null_thresh=8.6, exact_sram=True)
                    ce4_sum += F.cross_entropy(logits.float().reshape(-1, 256), yt.reshape(-1)).item()
                    for st in sts:
                        buks_all.append(st["buckets"])
                        if "copy_hit_pct" in st:
                            cp_all.append(st["copy_hit_pct"])
                    probs = torch.softmax(logits[0].float(), dim=-1).cpu().numpy()
                    ac_b, _ = binary_ac_encode_block(raw4[bi], byte_probs_to_bit_probs(probs, raw4[bi]))
                    tot_ac += ac_b; tot_hdr += 4
                ac_ds[fname] = round((tot_ac + tot_hdr) * 8.0 / (nb4 * 4096), 4)
                sz_ds["4096"][fname] = round((ce4_sum / nb4) / math.log(2.0) + 32.0 / 4096.0, 4)

                # 2. Sub-block exact 1-Slot eval (2048, 1024, 512, 256) on same bytes!
                for bsz in (2048, 1024, 512, 256):
                    n_sub = min(len(raw) // bsz, max(8, (nb4 * 4096) // bsz))
                    n_sub = min(n_sub, 16)
                    raw_s = raw[: n_sub * bsz].reshape(n_sub, bsz)
                    xin_s = np.empty((n_sub, bsz), dtype=np.int64)
                    xin_s[:, 0] = 256; xin_s[:, 1:] = raw_s[:, :-1]
                    xt = torch.from_numpy(xin_s).cuda()
                    yt = torch.from_numpy(raw_s.astype(np.int64)).cuda()
                    logits, _, _ = forward_with_hs(model, xt, tau=0.25, null_thresh=8.6, exact_sram=True)
                    ce = F.cross_entropy(logits.float().reshape(-1, 256), yt.reshape(-1)).item()
                    sz_ds[str(bsz)][fname] = round(ce / math.log(2.0) + 32.0 / bsz, 4)

            res["ac_4kb"][sname] = {
                "mean_bpb": round(float(np.mean(list(ac_ds.values()))), 4),
                "datasets": ac_ds,
            }
            for bsz in block_sizes:
                vals = list(sz_ds[str(bsz)].values())
                res["by_size"][str(bsz)][sname] = round(float(np.mean(vals)), 4)

    res["buks_4k"] = round(float(np.mean(buks_all)), 1) if buks_all else 0.0
    res["copy_hit_4k"] = round(float(np.mean(cp_all)), 1) if cp_all else 0.0
    # Overall 29-file unweighted suite averages
    res["ac_4kb"]["avg3"] = round(float(np.mean([res["ac_4kb"][s]["mean_bpb"] for s in suites])), 4)
    for bsz in block_sizes:
        res["by_size"][str(bsz)]["avg3"] = round(float(np.mean([res["by_size"][str(bsz)][s] for s in suites])), 4)
    return res


def run_arm(name: str, cfg: dict, corp: np.memmap, suites: dict, steps: int = 10000):
    torch._dynamo.reset()
    torch.manual_seed(42)
    np.random.seed(42)
    m_cfg = {k: v for k, v in cfg.items() if k not in ("L_list", "lr", "soft_frac")}
    model = HashFormerUpgraded(**m_cfg).cuda()
    hw = model.hw_stats()
    L_list = cfg["L_list"]
    lr_max = cfg.get("lr", 2.0e-3)
    soft_frac = cfg.get("soft_frac", 0.0)
    soft_steps = int(steps * soft_frac)
    print(f"\n=== [{name}] HW={hw} | L={L_list} | soft_steps={soft_steps}/{steps} ===", flush=True)

    # Compile separate wrappers per (hard_select, L) so ZERO dynamo recompile thrash!
    def make_fns(hs_flag: bool):
        w = ShowdownWrapper(model, hard_select=hs_flag)
        if USE_COMPILE:
            return {int(L): torch.compile(w) for L in set(L_list)}
        return {int(L): w for L in set(L_list)}

    fns_hard = make_fns(True)
    fns_soft = make_fns(False) if soft_steps > 0 else None

    opt = torch.optim.AdamW(model.parameters(), lr=lr_max, betas=(0.9, 0.95), weight_decay=0.01, fused=True)
    n_corp = len(corp)
    t0 = time.time()
    ema = None
    model.train()
    tau_t = torch.tensor(0.80, device="cuda", dtype=torch.float32)
    nl_t = torch.tensor(8.6, device="cuda", dtype=torch.float32)
    rng = np.random.default_rng(2026)

    for step in range(1, steps + 1):
        if step <= 300:
            lr = lr_max * step / 300.0
        else:
            prog = (step - 300) / max(1, steps - 300)
            lr = lr_max * (0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = lr

        if step <= soft_steps:
            # Soft stage: tau 1.0 -> 0.45, hs=0
            p_s = step / max(1, soft_steps)
            tau_t.fill_(1.00 - 0.55 * p_s)
            fns = fns_soft
            hs_i = 0
        else:
            # Hard stage: tau 0.80 -> 0.25 (or 0.45 -> 0.20 if post-soft), hs=1
            p_h = (step - soft_steps) / max(1, steps - soft_steps)
            t_start = 0.45 if soft_steps > 0 else 0.80
            t_end = 0.20 if soft_steps > 0 else 0.25
            tau_t.fill_(t_start - (t_start - t_end) * p_h)
            fns = fns_hard
            hs_i = 1

        L = int(L_list[(step - 1) % len(L_list)])
        bs = max(1, 4096 // L)
        ga = 8
        fn = fns[L]

        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        step_bal = 0.0
        for _ in range(ga):
            starts = rng.integers(0, (n_corp - L - 4096) // 4096, size=bs) * 4096
            raw = np.stack([corp[s : s + L] for s in starts], axis=0)
            x_in_np = np.empty((bs, L), dtype=np.int64)
            x_in_np[:, 0] = 256
            x_in_np[:, 1:] = raw[:, :-1]
            xt = torch.from_numpy(x_in_np).cuda(non_blocking=True)
            yt = torch.from_numpy(raw.astype(np.int64)).cuda(non_blocking=True)

            c_pre = compute_exact_byte_copy(xt, model.direct_copy_ngrams, model.key_bits) if model.direct_copy_ngrams else None
            with torch.amp.autocast("cuda", dtype=AMP_DTYPE):
                logits, bal, _ = fn(xt, tau=tau_t, null_thresh=nl_t, copy_precomp=c_pre)
                ce = F.cross_entropy(logits.float().reshape(-1, 256), yt.reshape(-1))
                loss = (ce + 0.10 * bal) / ga
            loss.backward()
            step_loss += ce.item() / ga
            step_bal += bal.item() / ga

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        bpb_s = step_loss / math.log(2.0)
        ema = bpb_s if ema is None else 0.96 * ema + 0.04 * bpb_s
        if step % 1000 == 0 or step == steps:
            el = time.time() - t0
            sps = step / el
            eta_m = (steps - step) / max(1e-3, sps) / 60.0
            print(f"  [{name:32s}] {step:5d}/{steps} | hs={hs_i} L={L:4d} | ema={ema:.4f} bal={step_bal:.3f} | {sps:.2f} step/s | ETA {eta_m:.1f}m", flush=True)

    el_train = time.time() - t0
    ev = eval_all_29_multi_size(model, suites, n_blocks_4k=8)
    el_tot = time.time() - t0
    ac = ev["ac_4kb"]
    bsz = ev["by_size"]
    print(
        f"==> [{name:32s}] AC-4KB: Sil12={ac['silesia12']['mean_bpb']:.4f} | Mod7={ac['modern7']['mean_bpb']:.4f} | "
        f"Orig10={ac['orig10']['mean_bpb']:.4f} (avg3={ac['avg3']:.4f}) | "
        f"SubBlk avg3: 4K={bsz['4096']['avg3']:.4f} 2K={bsz['2048']['avg3']:.4f} 1K={bsz['1024']['avg3']:.4f} "
        f"512={bsz['512']['avg3']:.4f} 256={bsz['256']['avg3']:.4f} | buks={ev['buks_4k']:.1f} | {el_tot/60:.1f}m",
        flush=True,
    )
    res = {
        "name": name,
        "config": cfg,
        "hw": hw,
        "train_sec": round(el_train, 1),
        "elapsed_sec": round(el_tot, 1),
        "steps_per_sec": round(steps / el_train, 2),
        "eval_29files": ev,
    }
    del fns_hard, fns_soft, model, opt
    gc.collect()
    torch.cuda.empty_cache()
    torch._dynamo.reset()
    return res


def main():
    print(f"GPU: {torch.cuda.get_device_name(0)} ({torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB) | AMP={AMP_DTYPE} | compile={USE_COMPILE}", flush=True)
    corp = np.memmap(CORPUS_PATH, dtype=np.uint8, mode="r")
    suites = get_suites()
    print(f"Corpus: {len(corp)/1e9:.2f} GB | Suites: { {k: len(v) for k, v in suites.items()} }", flush=True)

    arms = [
        ("S1_2L_Tied_Copy4H_Hard1_MultiL", dict(
            d_model=528, n_layers=2, n_heads=16, d_ff=1280, key_bits=9, val_bits=16,
            tied_all=True, direct_copy_ngrams=(2, 3, 4, 6), L_list=[256, 512, 1024], soft_frac=0.0,
        )),
        ("S2_2L_Tied_Copy4H_SoftHard_MultiL", dict(
            d_model=528, n_layers=2, n_heads=16, d_ff=1280, key_bits=9, val_bits=16,
            tied_all=True, direct_copy_ngrams=(2, 3, 4, 6), L_list=[256, 512, 1024], soft_frac=0.60,
        )),
        ("S3_2L_Tied_Copy4H_Hard1_L512", dict(
            d_model=528, n_layers=2, n_heads=16, d_ff=1280, key_bits=9, val_bits=16,
            tied_all=True, direct_copy_ngrams=(2, 3, 4, 6), L_list=[512], soft_frac=0.0,
        )),
        ("S4_1L_Tied_Copy4H_Hard1_MultiL", dict(
            d_model=744, n_layers=1, n_heads=32, d_ff=1680, key_bits=9, val_bits=16,
            tied_all=True, direct_copy_ngrams=(2, 3, 4, 6), L_list=[256, 512, 1024], soft_frac=0.0,
        )),
        ("S5_2L_Tied_Copy4H_vb32_68KB", dict(
            d_model=528, n_layers=2, n_heads=16, d_ff=1280, key_bits=9, val_bits=32,
            tied_all=True, direct_copy_ngrams=(2, 3, 4, 6), L_list=[256, 512, 1024], soft_frac=0.0,
        )),
    ]

    results = []
    for name, cfg in arms:
        r = run_arm(name, cfg, corp, suites, steps=10000)
        results.append(r)
        RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(RESULTS_PATH, "w") as f:
            json.dump({"gpu": torch.cuda.get_device_name(0), "steps": 10000, "results": results}, f, indent=2)

    print("\n=== ALL 5 10K-STEP SHOWDOWN ARMS COMPLETE! ===", flush=True)
    for r in results:
        ac = r["eval_29files"]["ac_4kb"]
        bsz = r["eval_29files"]["by_size"]
        print(
            f"  {r['name']:33s} | Sil12={ac['silesia12']['mean_bpb']:.4f} Mod7={ac['modern7']['mean_bpb']:.4f} "
            f"Orig10={ac['orig10']['mean_bpb']:.4f} | 4K={bsz['4096']['avg3']:.4f} 2K={bsz['2048']['avg3']:.4f} "
            f"1K={bsz['1024']['avg3']:.4f} 512={bsz['512']['avg3']:.4f} 256={bsz['256']['avg3']:.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
