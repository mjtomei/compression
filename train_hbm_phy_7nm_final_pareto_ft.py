#!/usr/bin/env python3
"""Final 5-Point Pure In-Order Dense (E=1) HBM3E PHY Pareto + Y_ft=99.95% FT_BootClamp Suite!

Directive from `%408` (locked 100% Pure In-Order Dense `E=1`, Y_ft = 99.95% <= 1.01x HBM package failure rate
-> f = 1.2% clamped rows @ 3.0sigma, f = 4.0% clamped rows @ 2.5sigma):

  PART (A) — UNLOCK `#5 D1_K2_2L` MIDPOINT (~3.5-3.6 bpb @ ~33-38 mm^2/TB):
    Exact `D1_Dense_K2_2L_ExactNorm` (`96x192 -> 192x192 -> 2x(48+8)`, E=1, sp65, ExactNorm + ShiftRescale,
    `<=5.5 KB` ROM, `c32_lambda=0.0`, `lr=1.5e-3`, `1000 MB` real corpus) with 2 bigger Copy SRAM sizes:
      (A1) `D1_K2_2L_Copy6KB_2way4ng`:  ngrams=(2,3,4,6), key_bits=8 (256 slots), ways=2 -> 6 KB/str
      (A2) `D1_K2_2L_Copy12KB_2way4ng`: ngrams=(2,3,4,6), key_bits=9 (512 slots), ways=2 -> 12 KB/str

  PART (B) — EMPIRICAL `Y_ft = 99.95%` `FT_BootClamp` FINE-TUNING & 10-SEED FAULT EVAL:
    Fine-tune with `FT_BootClamp` (permanent random row clamps up to 5.5% + tile32 + 20% clean) and evaluate
    29-file bit-exact `4 KB AC` (bypass + 4B hdr) + `512 B` (bypass + 2B hdr) across 10 random permanent fault
    maps at BOTH `f = 1.2%` (3.0s @ Y=99.95%) AND `f = 4.0%` (2.5s @ Y=99.95%) — BOTH zero-shot clean baseline
    AND after `FT_BootClamp` fine-tuning — on:
      (B1) `#1 U0_K2_1L_ExactNorm_1p5KB`
      (B2) `#5 D1` winner from Part (A)
      (B3) `#6a D3_Dense_HFV3_1L_d162_sp65`

Saves `results/hbm_phy_7nm_final_pareto_ft_results.json` and real `sp65` `.npz` packs in
`results/hbm_phy_7nm_final_pareto_ft_npz/`.
"""
import argparse
import gc
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from delta_ternary_bench import DATA_DIR, RESULTS_DIR
from hbm_moe_models import (
    HashFormerV3MiniMoE,
    byte_probs_to_bit_probs,
    collect_29_files,
    nibble_probs_to_bit_probs,
    set_ft_bootclamp_eval,
    set_ft_bootclamp_train,
    set_weight_sparsity,
)
from run_nand_evo import binary_ac_encode_block
from train_hbm_phy_7nm_lean_dense import LeanWireGatherDense, eval_lean_29_suites
from train_hbm_phy_7nm_u0_vs_u1k2 import compute_copy_lru_k2
from train_moe_v2_signoff_suite import eval_29_suites
from train_v3_canonical import compute_copy_lru


PART_A_ARMS = [
    {
        "tag": "D1_K2_2L_Copy6KB_2way4ng",
        "cfg": dict(
            n_taps=8, d_nb=12, hidden_dims=(192, 192), k_bytes=2,
            use_tiny_copy=True, copy_ngrams=(2, 3, 4, 6), copy_key_bits=8, copy_ways=2,
            shift_only=False, shift_norm=False, shift_rescale=True,
        ),
        "copy_desc": "6.0 KB/str (256x2x4ng, 8 preds/B)",
        "target_sp": 0.65, "train_mb": 1000.0, "lr": 1.5e-3, "bs": 64, "ga": 1,
    },
    {
        "tag": "D1_K2_2L_Copy12KB_2way4ng",
        "cfg": dict(
            n_taps=8, d_nb=12, hidden_dims=(192, 192), k_bytes=2,
            use_tiny_copy=True, copy_ngrams=(2, 3, 4, 6), copy_key_bits=9, copy_ways=2,
            shift_only=False, shift_norm=False, shift_rescale=True,
        ),
        "copy_desc": "12.0 KB/str (512x2x4ng, 8 preds/B)",
        "target_sp": 0.65, "train_mb": 1000.0, "lr": 1.5e-3, "bs": 64, "ga": 1,
    },
]

FAULT_SPECS = [
    ("clean_0pct", "clean", 0.0, 1, 0),
    ("f1p2pct_3p0s_Y9995", "row_clamp", 0.012, 10, 1000),
    ("f4p0pct_2p5s_Y9995", "row_clamp", 0.040, 10, 2000),
]


def _save_json(path: Path, state: dict):
    path.write_text(json.dumps(state, indent=2))


def train_lean_k2_arm(
    tag: str,
    cfg: dict,
    corp_mm: np.memmap,
    suites: dict,
    use_compile: bool,
    ckpt_dir: Path,
    npz_dir: Path,
    train_mb: float = 1000.0,
    lr_max: float = 1.5e-3,
    target_sp: float = 0.65,
    bs: int = 64,
    ga: int = 1,
    init_ckpt: Path | None = None,
    ft_enable: bool = False,
    ft_row_p_max: float = 0.055,
    ft_tile32_prob: float = 0.20,
    ft_clean_prob: float = 0.20,
    steps_override: int | None = None,
) -> tuple[LeanWireGatherDense, dict]:
    t0 = time.perf_counter()
    L = 512
    bytes_per_step = bs * ga * L
    steps = steps_override if steps_override else int(round(train_mb * 1e6 / bytes_per_step))

    torch.manual_seed(42)
    np.random.seed(42)
    model = LeanWireGatherDense(**cfg).cuda()
    if init_ckpt is not None:
        ck = torch.load(init_ckpt, map_location="cuda", weights_only=False)
        sd = ck["state_dict"] if "state_dict" in ck else ck["model"]
        model.load_state_dict(sd, strict=True)
        print(f"  [WARM-START] Loaded {init_ckpt.name}", flush=True)
    set_weight_sparsity(model, target_sp)
    if ft_enable:
        set_ft_bootclamp_train(
            model, enabled=True, row_p_max=ft_row_p_max,
            tile32_prob=ft_tile32_prob, clean_prob=ft_clean_prob, include_head=False,
        )
    else:
        set_ft_bootclamp_train(model, enabled=False)

    fn = None
    if use_compile:
        class _W2C(torch.nn.Module):
            def __init__(self, m):
                super().__init__()
                self.m = m

            def forward(self, y, cp):
                preds, _ = self.m(y, copy_precomp=cp, collect_stats=False)
                return preds[0], preds[1], preds[2], preds[3]

        fn = torch.compile(_W2C(model))

    opt = torch.optim.AdamW(model.parameters(), lr=lr_max, betas=(0.9, 0.95), weight_decay=0.01, fused=True)
    n_blks = len(corp_mm) // 4096
    rng = np.random.default_rng(20261230 + abs(hash(tag)) % 10000)
    warmup = min(400, max(50, steps // 15))
    log_every = max(1, steps // 10)

    mode_str = f"FT_BootClamp(p<={ft_row_p_max*100:.1f}%,t32={ft_tile32_prob})" if ft_enable else "CLEAN"
    dims_str = "->".join(str(x) for x in [model.d_in, *model.hidden_dims, model.out_dim])
    print(
        f"\n=== [{tag}] {mode_str} | dims={dims_str} | ng={cfg['copy_ngrams']} slots={1<<cfg['copy_key_bits']} w={cfg['copy_ways']} "
        f"| {steps} steps ({steps*bytes_per_step/1e6:.0f} MB, lr={lr_max}) ===",
        flush=True,
    )

    model.train()
    ema = None
    t_tr = time.perf_counter()

    for step in range(1, steps + 1):
        cur_lr = (
            lr_max * step / warmup
            if step <= warmup
            else lr_max * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / max(1, steps - warmup))))
        )
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        opt.zero_grad(set_to_none=True)
        step_ce = 0.0
        for _ in range(ga):
            b_sel = rng.integers(0, n_blks, size=bs)
            offs = rng.integers(0, (4096 - L) // 2 + 1, size=bs) * 2
            offs[: bs // 2] = 0
            raw = np.stack([corp_mm[b * 4096 + o : b * 4096 + o + L] for b, o in zip(b_sel, offs)], axis=0)
            yt = torch.from_numpy(raw.astype(np.int64)).cuda(non_blocking=True)

            cp = compute_copy_lru_k2(
                yt, ngrams=cfg["copy_ngrams"], copy_key_bits=cfg["copy_key_bits"], copy_ways=cfg["copy_ways"],
            )
            y0, y1 = yt[:, 0::2], yt[:, 1::2]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                l0_hi, l0_lo, l1_hi, l1_lo = fn(yt, cp) if use_compile else model(yt, copy_precomp=cp, collect_stats=False)[0]
                ce0 = (
                    F.cross_entropy(l0_hi.float().reshape(-1, 16), (y0 >> 4).reshape(-1))
                    + F.cross_entropy(l0_lo.float().reshape(-1, 16), (y0 & 0xF).reshape(-1))
                )
                ce1 = (
                    F.cross_entropy(l1_hi.float().reshape(-1, 16), (y1 >> 4).reshape(-1))
                    + F.cross_entropy(l1_lo.float().reshape(-1, 16), (y1 & 0xF).reshape(-1))
                )
                ce = 0.5 * (ce0 + ce1)

            (ce / ga).backward()
            step_ce += ce.item() / ga

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        bpb = step_ce / math.log(2.0)
        ema = bpb if ema is None else (0.98 * ema + 0.02 * bpb)
        if step % log_every == 0 or step == steps:
            dt = time.perf_counter() - t_tr
            sps = step / max(dt, 1e-6)
            eta = (steps - step) / max(sps, 1e-6) / 60.0
            print(f"  [{tag:30s}] {step:6d}/{steps} | ema={ema:.4f} | {sps:.1f} step/s | ETA {eta:.1f}m", flush=True)

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    npz_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"tag": tag, "cfg": cfg, "target_sp": target_sp, "state_dict": model.state_dict()}, ckpt_dir / f"{tag}.pt")
    model.export_w158_npz(npz_dir / f"{tag}_sp65.npz")

    set_ft_bootclamp_train(model, enabled=False)
    set_ft_bootclamp_eval(model, "clean", 0.0)
    ev = eval_lean_29_suites(model, suites, n_blocks_4k=16)
    hw = model.hw_report(ev["act_zeros_pct"])
    el = round(time.perf_counter() - t0, 1)

    a4 = ev["ac_4kb_16blk"]
    a4b = ev["ac_4kb_16blk_bypass"]
    print(
        f"==> [{tag}] params={hw['active_params_per_step']} ({hw['active_params_per_byte']}/B) "
        f"ROM={hw['lean_rom_kb_4bit']}KB Copy={hw['copy_sram_bytes_per_stream']}B | "
        f"act_z={ev['act_zeros_pct']} | 4KB AC={a4['avg3']:.4f} (byp={a4b['avg3']:.4f}, {8.0/a4b['avg3']:.2f}x | "
        f"Sil={a4['Silesia-12']['mean_bpb']:.3f} Mod={a4['Modern-7']['mean_bpb']:.3f} Orig={a4['Orig-10']['mean_bpb']:.3f}) | "
        f"512B={ev['sub_512b']['avg3']:.3f} 256B={ev['sub_256b']['avg3']:.3f} 128B={ev['sub_128b']['avg3']:.3f} | "
        f"hit={ev['copy_hit_pct']}% | {el}s",
        flush=True,
    )

    del fn, opt
    gc.collect()
    torch.cuda.empty_cache()

    info = {
        "tag": tag,
        "cfg": cfg,
        "target_sp": target_sp,
        "lr": lr_max,
        "steps": steps,
        "train_mb": round(steps * bytes_per_step / 1e6, 1),
        "ft_enable": ft_enable,
        "hw_lean": hw,
        "eval_clean": ev,
        "elapsed_s": el,
    }
    return model, info


def finetune_d3_hfv3_ft(
    init_ckpt: Path,
    corp_mm: np.memmap,
    suites: dict,
    use_compile: bool,
    ckpt_dir: Path,
    npz_dir: Path,
    train_mb: float = 600.0,
    lr_max: float = 1.2e-3,
    bs: int = 32,
    ga: int = 2,
    c32_lam: float = 0.012,
    ft_row_p_max: float = 0.055,
    ft_tile32_prob: float = 0.25,
    ft_clean_prob: float = 0.20,
    steps_override: int | None = None,
) -> tuple[HashFormerV3MiniMoE, dict]:
    t0 = time.perf_counter()
    tag = "D3_Dense_HFV3_1L_d162_sp65_FT_BootClamp"
    ck = torch.load(init_ckpt, map_location="cuda", weights_only=False)
    cfg = dict(ck["arm"]["cfg"] if "arm" in ck else ck["cfg"])
    if "shift_only" in cfg:
        cfg.setdefault("shift_norm", cfg["shift_only"])
        cfg.setdefault("shift_rescale", cfg["shift_only"])
    sd = ck["model"] if "model" in ck else ck["state_dict"]

    model = HashFormerV3MiniMoE(**cfg).cuda()
    model.load_state_dict(sd, strict=True)
    set_weight_sparsity(model, 0.65)
    set_ft_bootclamp_train(
        model, enabled=True, row_p_max=ft_row_p_max,
        tile32_prob=ft_tile32_prob, clean_prob=ft_clean_prob, include_head=False,
    )

    L = 512
    bytes_per_step = bs * ga * L
    steps = steps_override if steps_override else int(round(train_mb * 1e6 / bytes_per_step))

    fn_hard = None
    if use_compile:
        class _HFWrap(torch.nn.Module):
            def __init__(self, m):
                super().__init__()
                self.m = m

            def forward(self, x_in, c_pre, tau_t, nl_t, temp_t):
                preds, lb_loss, st = self.m(
                    x_in, copy_precomp=c_pre, tau=tau_t, null_thresh=nl_t,
                    hard_select=True, temp=temp_t, update_bias=False, collect_stats=False,
                )
                return preds, lb_loss, st["chunk32_l1"]

        fn_hard = torch.compile(_HFWrap(model))

    tau_t = torch.tensor(0.18, device="cuda", dtype=torch.float32)
    nl_t = torch.tensor(8.8, device="cuda", dtype=torch.float32)
    temp_t = torch.tensor(1.0, device="cuda", dtype=torch.float32)

    opt = torch.optim.AdamW(model.parameters(), lr=lr_max, betas=(0.9, 0.95), weight_decay=0.01, fused=True)
    n_blks = len(corp_mm) // 4096
    rng = np.random.default_rng(20261231)
    warmup = min(400, max(50, steps // 15))
    log_every = max(1, steps // 10)

    print(
        f"\n=== [{tag}] Warm-start {init_ckpt.name} | FT_BootClamp(p<={ft_row_p_max*100:.1f}%,t32={ft_tile32_prob}) "
        f"| {steps} steps ({steps*bytes_per_step/1e6:.0f} MB, lr={lr_max}) ===",
        flush=True,
    )

    model.train()
    ema = None
    t_tr = time.perf_counter()

    for step in range(1, steps + 1):
        cur_lr = (
            lr_max * step / warmup
            if step <= warmup
            else lr_max * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / max(1, steps - warmup))))
        )
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        opt.zero_grad(set_to_none=True)
        step_ce = 0.0
        for _ in range(ga):
            b_sel = rng.integers(0, n_blks, size=bs)
            offs = rng.integers(0, 4096 - L + 1, size=bs)
            offs[: bs // 2] = 0
            raw = np.stack([corp_mm[b * 4096 + o : b * 4096 + o + L] for b, o in zip(b_sel, offs)], axis=0)
            xin = np.empty((bs, L), dtype=np.int64)
            xin[:, 0] = 256
            xin[:, 1:] = raw[:, :-1]
            xt = torch.from_numpy(xin).cuda(non_blocking=True)
            yt = torch.from_numpy(raw.astype(np.int64)).cuda(non_blocking=True)
            c_pre = compute_copy_lru(xt, ngrams=(2, 3, 4, 6), copy_key_bits=9, copy_ways=4)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                if use_compile:
                    preds, lb_loss, c32_l1 = fn_hard(xt, c_pre, tau_t, nl_t, temp_t)
                else:
                    preds, lb_loss, st = model(
                        xt, copy_precomp=c_pre, tau=tau_t, null_thresh=nl_t,
                        hard_select=True, temp=temp_t, update_bias=False, collect_stats=False,
                    )
                    c32_l1 = st["chunk32_l1"]
                ce = F.cross_entropy(preds.float().reshape(-1, 256), yt.reshape(-1))
                loss = (ce + c32_lam * c32_l1) / ga
            loss.backward()
            step_ce += ce.item() / ga

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        bpb = step_ce / math.log(2.0)
        ema = bpb if ema is None else (0.98 * ema + 0.02 * bpb)
        if step % log_every == 0 or step == steps:
            dt = time.perf_counter() - t_tr
            sps = step / max(dt, 1e-6)
            eta = (steps - step) / max(sps, 1e-6) / 60.0
            print(f"  [{tag:40s}] {step:6d}/{steps} | ema={ema:.4f} | {sps:.1f} step/s | ETA {eta:.1f}m", flush=True)

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    npz_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"tag": tag, "family": "hf_mini", "cfg": cfg, "target_sp": 0.65, "state_dict": model.state_dict()}, ckpt_dir / f"{tag}.pt")
    model.export_expert0_w158_npz(npz_dir / f"{tag}_sp65.npz")

    set_ft_bootclamp_train(model, enabled=False)
    set_ft_bootclamp_eval(model, "clean", 0.0)
    ev = eval_29_suites(model, suites)
    hw = model.hw_report(ev["act_zeros_pct"], ev["chunk32_zeros_pct"])
    el = round(time.perf_counter() - t0, 1)

    a4 = ev["ac_4kb_16blk"]
    print(
        f"==> [{tag}] CLEAN 4KB AC={a4['avg3']:.4f} ({8.0/a4['avg3']:.2f}x | "
        f"Sil={a4['Silesia-12']['mean_bpb']:.3f} Mod={a4['Modern-7']['mean_bpb']:.3f} Orig={a4['Orig-10']['mean_bpb']:.3f}) | "
        f"512B={ev['sub_512b']['avg3']:.3f} 128B={ev['sub_128b']['avg3']:.3f} | "
        f"c32_z={ev['chunk32_zeros_pct']} | {el}s",
        flush=True,
    )

    del fn_hard, opt
    gc.collect()
    torch.cuda.empty_cache()

    info = {
        "tag": tag,
        "cfg": cfg,
        "target_sp": 0.65,
        "lr": lr_max,
        "steps": steps,
        "train_mb": round(steps * bytes_per_step / 1e6, 1),
        "hw_v6_eco": hw,
        "eval_clean": ev,
        "elapsed_s": el,
    }
    return model, info


@torch.inference_mode()
def build_lean_k2_eval_cache(suites: dict, copy_ngrams: tuple, copy_key_bits: int, copy_ways: int, n_blk_4k: int = 8, n_blk_512: int = 4) -> dict:
    """Preload all 29 files (4KB + 512B) + exact K=2 LRU Copy tensors ONCE for fast 21-chip bit-exact AC eval!"""
    items = []
    for sname, flist in suites.items():
        for fname, path in flist:
            if not path.exists():
                continue
            raw = np.frombuffer(path.read_bytes()[: n_blk_4k * 4096], dtype=np.uint8)
            nb4 = min(len(raw) // 4096, n_blk_4k)
            if nb4 == 0:
                continue
            raw4 = raw[: nb4 * 4096].reshape(nb4, 4096)
            yt4 = torch.from_numpy(raw4.astype(np.int64)).cuda()
            cp4 = compute_copy_lru_k2(yt4, ngrams=copy_ngrams, copy_key_bits=copy_key_bits, copy_ways=copy_ways)

            nb_s = min(nb4, n_blk_512)
            raw512 = raw[: nb_s * 4096].reshape(nb_s * 8, 512)
            yt512 = torch.from_numpy(raw512.astype(np.int64)).cuda()
            cp512 = compute_copy_lru_k2(yt512, ngrams=copy_ngrams, copy_key_bits=copy_key_bits, copy_ways=copy_ways)
            items.append((sname, fname, raw4, yt4, cp4, yt512, cp512))
    return {"items": items, "suites": list(suites.keys()), "n_blk_4k": n_blk_4k, "n_blk_512": n_blk_512}


@torch.inference_mode()
def build_hfv3_eval_cache(suites: dict, n_blk_4k: int = 8, n_blk_512: int = 4) -> dict:
    """Preload all 29 files (4KB + 512B) + Copy4H LRU tensors ONCE for fast 21-chip bit-exact AC eval of D3!"""
    items = []
    for sname, flist in suites.items():
        for fname, path in flist:
            if not path.exists():
                continue
            raw = np.frombuffer(path.read_bytes()[: n_blk_4k * 4096], dtype=np.uint8)
            nb4 = min(len(raw) // 4096, n_blk_4k)
            if nb4 == 0:
                continue
            raw4 = raw[: nb4 * 4096].reshape(nb4, 4096)
            xin4 = np.empty((nb4, 4096), dtype=np.int64)
            xin4[:, 0] = 256
            xin4[:, 1:] = raw4[:, :-1]
            xt4 = torch.from_numpy(xin4).cuda()
            yt4 = torch.from_numpy(raw4.astype(np.int64)).cuda()
            cp4 = compute_copy_lru(xt4, ngrams=(2, 3, 4, 6), copy_key_bits=9, copy_ways=4)

            nb_s = min(nb4, n_blk_512)
            raw512 = raw[: nb_s * 4096].reshape(nb_s * 8, 512)
            xin512 = np.empty((len(raw512), 512), dtype=np.int64)
            xin512[:, 0] = 256
            xin512[:, 1:] = raw512[:, :-1]
            xt512 = torch.from_numpy(xin512).cuda()
            yt512 = torch.from_numpy(raw512.astype(np.int64)).cuda()
            cp512 = compute_copy_lru(xt512, ngrams=(2, 3, 4, 6), copy_key_bits=9, copy_ways=4)
            items.append((sname, fname, raw4, xt4, yt4, cp4, xt512, yt512, cp512))
    return {"items": items, "suites": list(suites.keys()), "n_blk_4k": n_blk_4k, "n_blk_512": n_blk_512}


@torch.inference_mode()
def eval_one_fault_map_ac_and_512b(model, cache: dict, is_hfv3: bool) -> dict:
    """Bit-exact 4KB Binary AC (with bypass + 4B hdr) AND 512B (with bypass + 2B hdr) across all 29 files!"""
    model.eval()
    by_suite_4k_byp = {s: [] for s in cache["suites"]}
    by_suite_4k_raw = {s: [] for s in cache["suites"]}
    by_suite_512 = {s: [] for s in cache["suites"]}

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        if not is_hfv3:
            for sname, fname, raw4, yt4, cp4, yt512, cp512 in cache["items"]:
                nb4 = len(raw4)
                preds4, _ = model(yt4, copy_precomp=cp4, collect_stats=False)
                l0_hi, l0_lo, l1_hi, l1_lo = preds4
                p0_hi = torch.softmax(l0_hi.float(), dim=-1).cpu().numpy()
                p1_hi = torch.softmax(l1_hi.float(), dim=-1).cpu().numpy()
                p0_lo = torch.softmax(l0_lo.float(), dim=-1).cpu().numpy()
                p1_lo = torch.softmax(l1_lo.float(), dim=-1).cpu().numpy()
                tot_raw = tot_byp = 0
                for bi in range(nb4):
                    p_hi = np.empty((4096, 16), dtype=np.float32)
                    p_lo = np.empty((4096, 16), dtype=np.float32)
                    p_hi[0::2], p_hi[1::2] = p0_hi[bi], p1_hi[bi]
                    p_lo[0::2], p_lo[1::2] = p0_lo[bi], p1_lo[bi]
                    bp = nibble_probs_to_bit_probs(p_hi, p_lo, raw4[bi])
                    ac_b, _ = binary_ac_encode_block(raw4[bi], bp)
                    tot_raw += ac_b
                    tot_byp += min(ac_b, 4096)
                by_suite_4k_raw[sname].append((tot_raw * 8.0 + nb4 * 32.0) / (nb4 * 4096.0))
                by_suite_4k_byp[sname].append((tot_byp * 8.0 + nb4 * 32.0) / (nb4 * 4096.0))

                # 512B chunks (bypass + 16b hdr)
                p512, _ = model(yt512, copy_precomp=cp512, collect_stats=False)
                y0, y1 = yt512[:, 0::2], yt512[:, 1::2]
                ce0 = (
                    F.cross_entropy(p512[0].float().transpose(1, 2), (y0 >> 4), reduction="none").mean(dim=1)
                    + F.cross_entropy(p512[1].float().transpose(1, 2), (y0 & 0xF), reduction="none").mean(dim=1)
                )
                ce1 = (
                    F.cross_entropy(p512[2].float().transpose(1, 2), (y1 >> 4), reduction="none").mean(dim=1)
                    + F.cross_entropy(p512[3].float().transpose(1, 2), (y1 & 0xF), reduction="none").mean(dim=1)
                )
                bpb_512 = torch.clamp(0.5 * (ce0 + ce1) / math.log(2.0), max=8.0) + 16.0 / 512.0
                by_suite_512[sname].append(float(bpb_512.mean().item()))
        else:
            for sname, fname, raw4, xt4, yt4, cp4, xt512, yt512, cp512 in cache["items"]:
                nb4 = len(raw4)
                preds4, _, _ = model(xt4, yt4, copy_precomp=cp4, exact_sram=True, collect_stats=False)
                probs4 = torch.softmax(preds4.float(), dim=-1).cpu().numpy()
                tot_raw = tot_byp = 0
                for bi in range(nb4):
                    bp = byte_probs_to_bit_probs(probs4[bi], raw4[bi])
                    ac_b, _ = binary_ac_encode_block(raw4[bi], bp)
                    tot_raw += ac_b
                    tot_byp += min(ac_b, 4096)
                by_suite_4k_raw[sname].append((tot_raw * 8.0 + nb4 * 32.0) / (nb4 * 4096.0))
                by_suite_4k_byp[sname].append((tot_byp * 8.0 + nb4 * 32.0) / (nb4 * 4096.0))

                p512, _, _ = model(xt512, yt512, copy_precomp=cp512, exact_sram=True, collect_stats=False)
                ce_512 = F.cross_entropy(p512.float().transpose(1, 2), yt512, reduction="none").mean(dim=1)
                bpb_512 = torch.clamp(ce_512 / math.log(2.0), max=8.0) + 16.0 / 512.0
                by_suite_512[sname].append(float(bpb_512.mean().item()))

    def _agg(d: dict) -> dict:
        out = {s: round(float(np.mean(v)), 4) for s, v in d.items()}
        out["avg3"] = round(float(np.mean(list(out.values()))), 4)
        return out

    return {
        "ac_4kb_byp": _agg(by_suite_4k_byp),
        "ac_4kb_raw": _agg(by_suite_4k_raw),
        "sub_512b": _agg(by_suite_512),
    }


def eval_10seed_fault_grid(label: str, model, cache: dict, is_hfv3: bool) -> dict:
    set_ft_bootclamp_train(model, enabled=False)
    out = {}
    clean_4k = clean_512 = None
    for fname, ftype, sev, n_seeds, seed_base in FAULT_SPECS:
        r4_byp, r4_raw, r512, mod7, clamped = [], [], [], [], []
        for si in range(n_seeds):
            meta = set_ft_bootclamp_eval(model, fault_type=ftype, severity=sev, seed=seed_base + si, include_head=False)
            res = eval_one_fault_map_ac_and_512b(model, cache, is_hfv3=is_hfv3)
            r4_byp.append(res["ac_4kb_byp"]["avg3"])
            r4_raw.append(res["ac_4kb_raw"]["avg3"])
            r512.append(res["sub_512b"]["avg3"])
            mod7.append(res["ac_4kb_byp"]["Modern-7"])
            clamped.append(meta["clamped_rows_pct"])
        m4 = float(np.mean(r4_byp))
        s4 = float(np.std(r4_byp))
        mx4 = float(np.max(r4_byp))
        m512 = float(np.mean(r512))
        s512 = float(np.std(r512))
        mx512 = float(np.max(r512))
        if clean_4k is None:
            clean_4k, clean_512 = m4, m512
        out[fname] = {
            "fault_type": ftype,
            "target_severity": sev,
            "n_seeds": n_seeds,
            "clamped_rows_pct_mean": round(float(np.mean(clamped)), 3),
            "clamped_rows_pct_max": round(float(np.max(clamped)), 3),
            "ac_4kb_byp_mean": round(m4, 4),
            "ac_4kb_byp_std": round(s4, 4),
            "ac_4kb_byp_max": round(mx4, 4),
            "ac_4kb_byp_delta_mean": round(m4 - clean_4k, 4),
            "ac_4kb_byp_delta_max": round(mx4 - clean_4k, 4),
            "ac_4kb_raw_mean": round(float(np.mean(r4_raw)), 4),
            "modern7_mean": round(float(np.mean(mod7)), 4),
            "sub_512b_mean": round(m512, 4),
            "sub_512b_std": round(s512, 4),
            "sub_512b_max": round(mx512, 4),
            "sub_512b_delta_mean": round(m512 - clean_512, 4),
            "sub_512b_delta_max": round(mx512 - clean_512, 4),
            "per_seed_4kb_byp": [round(x, 4) for x in r4_byp],
            "per_seed_512b": [round(x, 4) for x in r512],
            "per_seed_clamped_pct": [round(x, 3) for x in clamped],
        }
        print(
            f"  [FAULT:{label:36s} | {fname:18s}] clamped={np.mean(clamped):.2f}% (max {np.max(clamped):.2f}%) | "
            f"4KB={m4:.4f}+/-{s4:.4f} (dMean={m4-clean_4k:+.4f}, dMax={mx4-clean_4k:+.4f}) | "
            f"512B={m512:.4f}+/-{s512:.4f} (dMean={m512-clean_512:+.4f}, dMax={mx512-clean_512:+.4f})",
            flush=True,
        )
    set_ft_bootclamp_eval(model, "clean", 0.0)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--steps-a", type=int, default=None)
    ap.add_argument("--steps-b", type=int, default=None)
    args = ap.parse_args()

    out_path = RESULTS_DIR / "hbm_phy_7nm_final_pareto_ft_results.json"
    ckpt_dir = RESULTS_DIR / "hbm_phy_7nm_final_pareto_ft_ckpts"
    npz_dir = RESULTS_DIR / "hbm_phy_7nm_final_pareto_ft_npz"
    corp_path = DATA_DIR / "_corpus_v2_real_2.5gb.bin"
    if not corp_path.exists():
        corp_path = DATA_DIR / "_corpus_v2_real_22gb.bin"
    corp_mm = np.memmap(corp_path, dtype=np.uint8, mode="r")
    suites = collect_29_files()

    print(f"GPU: {torch.cuda.get_device_name(0)} | corpus={corp_path.name} | compile={args.compile}", flush=True)
    state = {
        "schema_version": "hbm_phy_7nm_final_pareto_ft_1.0",
        "gpu": torch.cuda.get_device_name(0),
        "y_ft_spec": {"y_ft_pct": 99.95, "f_3p0s_pct": 1.2, "f_2p5s_pct": 4.0, "n_seeds": 10},
        "part_a_d1_copy_unlock": [],
        "part_b_ft_bootclamp": {},
    }

    # =========================================================================
    # PART (A): UNLOCK #5 D1_K2_2L MIDPOINT (Copy6KB & Copy12KB, 2-way 4-ng)
    # =========================================================================
    part_a_results = []
    for arm in PART_A_ARMS:
        model, info = train_lean_k2_arm(
            tag=arm["tag"], cfg=arm["cfg"], corp_mm=corp_mm, suites=suites,
            use_compile=args.compile, ckpt_dir=ckpt_dir, npz_dir=npz_dir,
            train_mb=arm["train_mb"], lr_max=arm["lr"], target_sp=arm["target_sp"],
            bs=arm["bs"], ga=arm["ga"], ft_enable=False, steps_override=args.steps_a,
        )
        info["copy_desc"] = arm["copy_desc"]
        part_a_results.append(info)
        state["part_a_d1_copy_unlock"] = part_a_results
        _save_json(out_path, state)
        del model
        gc.collect()
        torch.cuda.empty_cache()

    # Select Part (A) winner (lowest 4KB AC bypass avg3)
    d1_winner = min(part_a_results, key=lambda r: r["eval_clean"]["ac_4kb_16blk_bypass"]["avg3"])
    state["part_a_winner_tag"] = d1_winner["tag"]
    print(f"\n>>> PART (A) WINNER FOR (B2): {d1_winner['tag']} (4KB byp={d1_winner['eval_clean']['ac_4kb_16blk_bypass']['avg3']:.4f}) <<<", flush=True)
    _save_json(out_path, state)

    # =========================================================================
    # PART (B1): #1 U0_K2_1L_ExactNorm_1p5KB — Zero-Shot + FT_BootClamp (10 seeds)
    # =========================================================================
    u0_ckpt = RESULTS_DIR / "hbm_phy_7nm_exactnorm_pareto_ckpts" / "U0_K2_1L_ExactNorm_1p5KB.pt"
    u0_ck = torch.load(u0_ckpt, map_location="cuda", weights_only=False)
    u0_cfg = dict(u0_ck["cfg"])
    u0_cache = build_lean_k2_eval_cache(
        suites, u0_cfg["copy_ngrams"], u0_cfg["copy_key_bits"], u0_cfg["copy_ways"], n_blk_4k=8, n_blk_512=4,
    )

    print("\n=== [B1-ZERO-SHOT] Evaluating clean U0_K2_1L_ExactNorm_1p5KB on 10-seed fault grid ===", flush=True)
    u0_clean = LeanWireGatherDense(**u0_cfg).cuda()
    u0_clean.load_state_dict(u0_ck["state_dict"], strict=True)
    set_weight_sparsity(u0_clean, 0.65)
    u0_zs_grid = eval_10seed_fault_grid("ZS_U0_K2_1L_ExactNorm", u0_clean, u0_cache, is_hfv3=False)
    del u0_clean
    gc.collect()
    torch.cuda.empty_cache()

    u0_ft_model, u0_ft_info = train_lean_k2_arm(
        tag="U0_K2_1L_ExactNorm_1p5KB_FT", cfg=u0_cfg, corp_mm=corp_mm, suites=suites,
        use_compile=args.compile, ckpt_dir=ckpt_dir, npz_dir=npz_dir,
        train_mb=600.0, lr_max=1.0e-3, target_sp=0.65, bs=64, ga=1,
        init_ckpt=u0_ckpt, ft_enable=True, ft_row_p_max=0.055, ft_tile32_prob=0.15, ft_clean_prob=0.20,
        steps_override=args.steps_b,
    )
    u0_ft_grid = eval_10seed_fault_grid("FT_U0_K2_1L_ExactNorm", u0_ft_model, u0_cache, is_hfv3=False)
    state["part_b_ft_bootclamp"]["B1_U0_K2_1L_ExactNorm_1p5KB"] = {
        "zero_shot_fault_grid_10seed": u0_zs_grid,
        "ft_bootclamp_info": u0_ft_info,
        "ft_bootclamp_fault_grid_10seed": u0_ft_grid,
    }
    _save_json(out_path, state)
    del u0_ft_model, u0_cache
    gc.collect()
    torch.cuda.empty_cache()

    # =========================================================================
    # PART (B2): #5 D1 Winner from Part (A) — Zero-Shot + FT_BootClamp (10 seeds)
    # =========================================================================
    d1_tag = d1_winner["tag"]
    d1_cfg = dict(d1_winner["cfg"])
    d1_ckpt = ckpt_dir / f"{d1_tag}.pt"
    d1_cache = build_lean_k2_eval_cache(
        suites, d1_cfg["copy_ngrams"], d1_cfg["copy_key_bits"], d1_cfg["copy_ways"], n_blk_4k=8, n_blk_512=4,
    )

    print(f"\n=== [B2-ZERO-SHOT] Evaluating clean {d1_tag} on 10-seed fault grid ===", flush=True)
    d1_clean = LeanWireGatherDense(**d1_cfg).cuda()
    d1_clean.load_state_dict(torch.load(d1_ckpt, map_location="cuda", weights_only=False)["state_dict"], strict=True)
    set_weight_sparsity(d1_clean, 0.65)
    d1_zs_grid = eval_10seed_fault_grid(f"ZS_{d1_tag}", d1_clean, d1_cache, is_hfv3=False)
    del d1_clean
    gc.collect()
    torch.cuda.empty_cache()

    d1_ft_model, d1_ft_info = train_lean_k2_arm(
        tag=f"{d1_tag}_FT", cfg=d1_cfg, corp_mm=corp_mm, suites=suites,
        use_compile=args.compile, ckpt_dir=ckpt_dir, npz_dir=npz_dir,
        train_mb=600.0, lr_max=1.0e-3, target_sp=0.65, bs=64, ga=1,
        init_ckpt=d1_ckpt, ft_enable=True, ft_row_p_max=0.055, ft_tile32_prob=0.20, ft_clean_prob=0.20,
        steps_override=args.steps_b,
    )
    d1_ft_grid = eval_10seed_fault_grid(f"FT_{d1_tag}", d1_ft_model, d1_cache, is_hfv3=False)
    state["part_b_ft_bootclamp"]["B2_D1_Winner"] = {
        "winner_tag": d1_tag,
        "zero_shot_fault_grid_10seed": d1_zs_grid,
        "ft_bootclamp_info": d1_ft_info,
        "ft_bootclamp_fault_grid_10seed": d1_ft_grid,
    }
    _save_json(out_path, state)
    del d1_ft_model, d1_cache
    gc.collect()
    torch.cuda.empty_cache()

    # =========================================================================
    # PART (B3): #6a D3_Dense_HFV3_1L_d162_sp65 — Zero-Shot + FT_BootClamp (10 seeds)
    # =========================================================================
    d3_ckpt = RESULTS_DIR / "hbm_moe_v2" / "D3_Dense_HFV3_1L_d162_sp65_C32.pt"
    d3_ck = torch.load(d3_ckpt, map_location="cuda", weights_only=False)
    d3_cfg = dict(d3_ck["arm"]["cfg"] if "arm" in d3_ck else d3_ck["cfg"])
    if "shift_only" in d3_cfg:
        d3_cfg.setdefault("shift_norm", d3_cfg["shift_only"])
        d3_cfg.setdefault("shift_rescale", d3_cfg["shift_only"])
    d3_cache = build_hfv3_eval_cache(suites, n_blk_4k=8, n_blk_512=4)

    print("\n=== [B3-ZERO-SHOT] Evaluating clean D3_Dense_HFV3_1L_d162_sp65 on 10-seed fault grid ===", flush=True)
    d3_clean = HashFormerV3MiniMoE(**d3_cfg).cuda()
    d3_clean.load_state_dict(d3_ck["model"] if "model" in d3_ck else d3_ck["state_dict"], strict=True)
    set_weight_sparsity(d3_clean, 0.65)
    d3_zs_grid = eval_10seed_fault_grid("ZS_D3_Dense_HFV3_d162", d3_clean, d3_cache, is_hfv3=True)
    del d3_clean
    gc.collect()
    torch.cuda.empty_cache()

    d3_ft_model, d3_ft_info = finetune_d3_hfv3_ft(
        init_ckpt=d3_ckpt, corp_mm=corp_mm, suites=suites, use_compile=args.compile,
        ckpt_dir=ckpt_dir, npz_dir=npz_dir, train_mb=600.0, lr_max=1.2e-3,
        bs=32, ga=2, c32_lam=0.012, ft_row_p_max=0.055, ft_tile32_prob=0.25, ft_clean_prob=0.20,
        steps_override=args.steps_b,
    )
    d3_ft_grid = eval_10seed_fault_grid("FT_D3_Dense_HFV3_d162", d3_ft_model, d3_cache, is_hfv3=True)
    state["part_b_ft_bootclamp"]["B3_D3_Dense_HFV3_1L_d162_sp65"] = {
        "zero_shot_fault_grid_10seed": d3_zs_grid,
        "ft_bootclamp_info": d3_ft_info,
        "ft_bootclamp_fault_grid_10seed": d3_ft_grid,
    }
    _save_json(out_path, state)
    del d3_ft_model, d3_cache
    gc.collect()
    torch.cuda.empty_cache()

    print("\n=== ALL FINAL PARETO (A) + Y_ft=99.95% FT_BOOTCLAMP (B) RUNS COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
