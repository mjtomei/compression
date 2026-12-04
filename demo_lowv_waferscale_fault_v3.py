#!/usr/bin/env python3
"""Unified Low-Voltage (Sub-VT) & Wafer-Scale Static Fault-Aware Training Demo on 2.1M_Zybo_V3_A4.

Implements the exact physical fault model from the ASAP7 v5 hardware pane (pane 1.1):
  1. Low-VDD boot-BIST clamped row dropout (0.5% - 20% permanent dead rows -> deterministic 0)
  2. Wafer-scale 32-row tile clamping (1, 2, 4, 8 permanently dead 32-row tiles -> deterministic 0)
  3. Wafer-scale power-island knockout (1%, 2%, 5% contiguous channel-block kill -> deterministic 0)
  4. Unclamped stuck-at-rail fault test (permanent +/-amax saturation spikes without boot-BIST clamp!)

Compares on all 29 official real files (averaged over N=5 independent permanent silicon defect maps):
  - Baseline `HashFormerV3_2.1M_Zybo_A4_Universal_1GB.pt` (zero-shot)
  - `FT_BootClamp`: Hierarchical Static-Mask Fault-Aware Fine-Tuned (boot-BIST clamp model)
  - `FT_Unclamped`: Fine-Tuned with unclamped stuck-at-rail faults (tests if RMSNorm survives without clamp!)
"""
import argparse
import copy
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
from train_v3_canonical import (
    BENCH_V2_DIR,
    PRESETS_V3,
    SILESIA_DIR,
    BitLinearA,
    HashFormerV3,
    compute_copy_lru,
)


def collect_29_files() -> dict[str, list[tuple[str, Path]]]:
    return {
        "Silesia-12": [(p.name, p) for p in sorted(SILESIA_DIR.iterdir()) if p.is_file()],
        "Modern-7": [(p.stem.replace("heldout_", ""), p) for p in sorted(BENCH_V2_DIR.glob("heldout_*.bin"))],
        "Orig-10": [(k, Path(v)) for k, v in TEST_FILES.items() if Path(v).exists()],
    }


def get_faultable_layers(model: HashFormerV3, include_head: bool = False) -> list[tuple[str, BitLinearA]]:
    layers = []
    for name, mod in model.named_modules():
        if isinstance(mod, BitLinearA):
            if (not include_head) and name == "head":
                continue
            layers.append((name, mod))
    return layers


class StaticFaultInjector:
    """Applies permanent static silicon defect masks (constant across the whole sequence L!)
    via PyTorch forward hooks on all faultable BitLinearA layers.

    Supports:
      - `clamp_zero`: boot-BIST 1-bit row/tile/island clamp -> deterministic 0.0
      - `unclamped_rail`: permanent stuck-at +/-amax saturation spike (no clamp latch!)
    """

    def __init__(self, layers: list[tuple[str, BitLinearA]]):
        self.layers = layers
        self.handles = []
        self.active = False
        self.mode = "clamp_zero"
        # masks[name]: float tensor [B, 1, out_f] (or [1, 1, out_f]) in {0.0, 1.0} where 0 = dead
        self.masks: dict[str, torch.Tensor] = {}
        # rail_signs[name]: {-1, +1} stuck polarity for unclamped_rail mode
        self.rail_signs: dict[str, torch.Tensor] = {}
        for name, mod in layers:
            self.handles.append(mod.register_forward_hook(self._make_hook(name)))

    def _make_hook(self, name: str):
        def _hook(_mod, _inp, out):
            if (not self.active) or (name not in self.masks):
                return out
            m = self.masks[name]  # [B_or_1, 1, out_f], 1.0 = alive, 0.0 = dead
            if self.mode == "clamp_zero":
                return out * m.to(out.dtype)
            else:
                # Unclamped stuck-at-rail: dead row outputs permanent +/-amax(out) saturation spike!
                amax = out.detach().abs().amax(dim=-1, keepdim=True).clamp_min(1.0)
                rail = self.rail_signs[name].to(out.dtype) * amax.to(out.dtype)
                return torch.where(m > 0.5, out, rail)
        return _hook

    def clear(self):
        self.active = False
        self.masks.clear()
        self.rail_signs.clear()

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles.clear()

    def set_eval_map(self, fault_type: str, severity: float, seed: int, device="cuda"):
        """Create one permanent die/wafer defect map across all faultable layers."""
        rng = np.random.default_rng(seed)
        self.masks.clear()
        self.rail_signs.clear()
        if fault_type == "clean" or severity <= 0:
            self.active = False
            return

        self.mode = "unclamped_rail" if fault_type == "unclamped_row" else "clamp_zero"
        if fault_type in ("row_clamp", "unclamped_row"):
            for name, mod in self.layers:
                out_f = mod.out_features
                alive = (rng.random(out_f) >= severity).astype(np.float32)
                self.masks[name] = torch.from_numpy(alive).to(device).view(1, 1, out_f)
                if self.mode == "unclamped_rail":
                    sgn = rng.choice([-1.0, 1.0], size=out_f).astype(np.float32)
                    self.rail_signs[name] = torch.from_numpy(sgn).to(device).view(1, 1, out_f)

        elif fault_type == "tile32_clamp":
            # Kill exactly `int(severity)` random 32-row tiles across the whole chip!
            all_tiles = []
            for name, mod in self.layers:
                out_f = mod.out_features
                self.masks[name] = torch.ones(1, 1, out_f, device=device)
                n_t = max(1, out_f // 32)
                for ti in range(n_t):
                    all_tiles.append((name, ti * 32, min(out_f, (ti + 1) * 32)))
            k = min(int(round(severity)), len(all_tiles))
            chosen = rng.choice(len(all_tiles), size=k, replace=False)
            for idx in chosen:
                nm, r0, r1 = all_tiles[idx]
                self.masks[nm][..., r0:r1] = 0.0

        elif fault_type == "island_clamp":
            # Power-island knockout: kill a contiguous block of `severity` fraction of total rows in a random layer
            tot_rows = sum(mod.out_features for _, mod in self.layers)
            kill_rows = max(16, int(round(tot_rows * severity)))
            for name, mod in self.layers:
                self.masks[name] = torch.ones(1, 1, mod.out_features, device=device)
            # Pick weighted layer(s) to knock out contiguous island
            rem = kill_rows
            order = rng.permutation(len(self.layers))
            for li in order:
                if rem <= 0:
                    break
                nm, mod = self.layers[li]
                out_f = mod.out_features
                span = min(rem, max(32, out_f // 4))
                r0 = int(rng.integers(0, max(1, out_f - span + 1)))
                self.masks[nm][..., r0 : r0 + span] = 0.0
                rem -= span
        else:
            raise ValueError(f"Unknown fault_type={fault_type}")
        self.active = True

    def sample_train_batch_masks(self, B: int, mode: str, rng: np.random.Generator, device="cuda"):
        """Sample per-sequence STATIC permanent defect masks (constant across all L bytes!)."""
        self.mode = "unclamped_rail" if mode == "unclamped" else "clamp_zero"
        self.masks.clear()
        self.rail_signs.clear()

        # Assign each sequence b in [0..B-1] a fault regime:
        # 20% clean, 45% row-level (0.5%..15%), 20% 32-row tile kill (1..8 tiles), 15% power island (1%..6%)
        regimes = rng.random(B)
        row_ps = np.where(regimes < 0.20, 0.0, np.where(regimes < 0.65, rng.uniform(0.005, 0.16, size=B), 0.0))

        # Pre-allocate per-layer masks [B, 1, out_f]
        layer_masks = {}
        for name, mod in self.layers:
            out_f = mod.out_features
            m = np.ones((B, out_f), dtype=np.float32)
            # Row dropout on sequences in [0.20, 0.65)
            row_seqs = np.flatnonzero(row_ps > 0)
            if len(row_seqs) > 0:
                u = rng.random((len(row_seqs), out_f))
                m[row_seqs] = (u >= row_ps[row_seqs, None]).astype(np.float32)
            layer_masks[name] = m

        # Tile-32 kills on sequences in [0.65, 0.85)
        all_tiles = []
        for name, mod in self.layers:
            out_f = mod.out_features
            for ti in range(max(1, out_f // 32)):
                all_tiles.append((name, ti * 32, min(out_f, (ti + 1) * 32)))
        tile_seqs = np.flatnonzero((regimes >= 0.65) & (regimes < 0.85))
        for b in tile_seqs:
            k = int(rng.integers(1, 9))
            for idx in rng.choice(len(all_tiles), size=min(k, len(all_tiles)), replace=False):
                nm, r0, r1 = all_tiles[idx]
                layer_masks[nm][b, r0:r1] = 0.0

        # Island kills on sequences in [0.85, 1.00)
        tot_rows = sum(mod.out_features for _, mod in self.layers)
        isl_seqs = np.flatnonzero(regimes >= 0.85)
        for b in isl_seqs:
            sev = float(rng.uniform(0.01, 0.06))
            rem = max(32, int(round(tot_rows * sev)))
            for li in rng.permutation(len(self.layers)):
                if rem <= 0:
                    break
                nm, mod = self.layers[li]
                out_f = mod.out_features
                span = min(rem, max(32, out_f // 4))
                r0 = int(rng.integers(0, max(1, out_f - span + 1)))
                layer_masks[nm][b, r0 : r0 + span] = 0.0
                rem -= span

        for name, m in layer_masks.items():
            self.masks[name] = torch.from_numpy(m).to(device).unsqueeze(1)  # [B, 1, out_f]
            if self.mode == "unclamped_rail":
                sgn = rng.choice([-1.0, 1.0], size=m.shape).astype(np.float32)
                self.rail_signs[name] = torch.from_numpy(sgn).to(device).unsqueeze(1)
        self.active = True


@torch.inference_mode()
def eval_29_fast_exact_sram(model: HashFormerV3, suites: dict, n_blocks: int = 8) -> dict:
    """Fast exact-SRAM evaluation on all 29 real files (n_blocks x 4KB + 4B header overhead).
    Matches exact 4KB AC within ~0.002 bpb while running ~12x faster for N=5 fault-map Monte Carlo!"""
    model.eval()
    suite_means = {}
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for sname, flist in suites.items():
            vals = []
            for _fname, path in flist:
                raw = np.frombuffer(path.read_bytes()[: n_blocks * 4096], dtype=np.uint8)
                nb = min(len(raw) // 4096, n_blocks)
                if nb == 0:
                    continue
                raw4 = raw[: nb * 4096].reshape(nb, 4096)
                xin4 = np.empty((nb, 4096), dtype=np.int64)
                xin4[:, 0] = 256
                xin4[:, 1:] = raw4[:, :-1]
                xt = torch.from_numpy(xin4).cuda()
                yt = torch.from_numpy(raw4.astype(np.int64)).cuda()
                logits, _, _ = model(xt, exact_sram=True)
                ce = F.cross_entropy(logits.float().reshape(-1, 256), yt.reshape(-1)).item()
                vals.append(ce / math.log(2.0) + 32.0 / 4096.0)
            suite_means[sname] = round(float(np.mean(vals)), 4)
    suite_means["avg3"] = round(float(np.mean(list(suite_means.values()))), 4)
    return suite_means


def evaluate_fault_sweep(
    label: str,
    model: HashFormerV3,
    injector: StaticFaultInjector,
    suites: dict,
    n_maps: int = 5,
    n_blocks: int = 8,
) -> dict:
    print(f"\n--- Fault Sweep [{label}] (29 files x {n_blocks}x4KB, N={n_maps} static silicon maps/pt) ---", flush=True)
    points = [
        ("clean", 0.0, "clean_0%"),
        ("row_clamp", 0.005, "row_0.5%"),
        ("row_clamp", 0.01, "row_1%"),
        ("row_clamp", 0.02, "row_2%"),
        ("row_clamp", 0.05, "row_5%"),
        ("row_clamp", 0.10, "row_10%"),
        ("row_clamp", 0.20, "row_20%"),
        ("tile32_clamp", 1, "tile32_1"),
        ("tile32_clamp", 2, "tile32_2"),
        ("tile32_clamp", 4, "tile32_4"),
        ("tile32_clamp", 8, "tile32_8"),
        ("island_clamp", 0.01, "island_1%"),
        ("island_clamp", 0.02, "island_2%"),
        ("island_clamp", 0.05, "island_5%"),
        ("unclamped_row", 0.005, "unclamped_0.5%"),
        ("unclamped_row", 0.01, "unclamped_1%"),
        ("unclamped_row", 0.02, "unclamped_2%"),
        ("unclamped_row", 0.05, "unclamped_5%"),
    ]
    out = {}
    clean_avg3 = None
    for ftype, sev, pname in points:
        nm = 1 if ftype == "clean" else n_maps
        runs = []
        for mi in range(nm):
            injector.set_eval_map(ftype, sev, seed=10000 + mi * 97 + abs(hash(pname)) % 1000)
            runs.append(eval_29_fast_exact_sram(model, suites, n_blocks=n_blocks))
        avg3s = [r["avg3"] for r in runs]
        mean_avg3 = round(float(np.mean(avg3s)), 4)
        std_avg3 = round(float(np.std(avg3s)), 4)
        worst_avg3 = round(float(np.max(avg3s)), 4)
        if clean_avg3 is None:
            clean_avg3 = mean_avg3
        delta = round(mean_avg3 - clean_avg3, 4)
        out[pname] = {
            "fault_type": ftype,
            "severity": sev,
            "mean_avg3": mean_avg3,
            "std_avg3": std_avg3,
            "worst_avg3": worst_avg3,
            "delta_vs_clean": delta,
            "sil12": round(float(np.mean([r["Silesia-12"] for r in runs])), 4),
            "mod7": round(float(np.mean([r["Modern-7"] for r in runs])), 4),
            "orig10": round(float(np.mean([r["Orig-10"] for r in runs])), 4),
        }
        print(
            f"  [{label:14s}] {pname:15s}: avg3={mean_avg3:.4f} ±{std_avg3:.4f} (worst={worst_avg3:.4f}, Δ={delta:+.4f}) "
            f"| Sil={out[pname]['sil12']:.3f} Mod={out[pname]['mod7']:.3f} Orig={out[pname]['orig10']:.3f}",
            flush=True,
        )
    injector.clear()
    return out


def finetune_fault_aware(
    base_state: dict,
    mode: str,
    steps: int,
    lr_max: float,
    corp_mm: np.memmap,
    bs: int = 64,
    L: int = 512,
) -> HashFormerV3:
    t0 = time.perf_counter()
    torch.manual_seed(42)
    np.random.seed(42)
    cfg = PRESETS_V3["2.1M_Zybo_V3_A4"]
    model = HashFormerV3(**cfg).cuda()
    model.load_state_dict(base_state)
    layers = get_faultable_layers(model, include_head=False)
    injector = StaticFaultInjector(layers)

    opt = torch.optim.AdamW(model.parameters(), lr=lr_max, betas=(0.9, 0.95), weight_decay=0.01, fused=True)
    tau_t = torch.tensor(0.25, device="cuda", dtype=torch.float32)
    nl_t = torch.tensor(float(model.key_bits) - 0.4, device="cuda", dtype=torch.float32)
    n_blks = len(corp_mm) // 4096
    rng = np.random.default_rng(20261206 if mode == "clamp_zero" else 20261207)

    print(
        f"\n=== Fault-Aware FT [{mode}] on 2.1M_Zybo_V3_A4 | {steps} steps ({steps*bs*L/1e6:.0f} MB, bs={bs}, L={L}, lr={lr_max}) ===",
        flush=True,
    )
    model.train()
    ema = None
    warmup = min(300, max(1, steps // 15))
    for step in range(1, steps + 1):
        cur_lr = (lr_max * step / warmup) if step <= warmup else lr_max * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / max(1, steps - warmup))))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        tau_t.fill_(0.35 - 0.15 * (step / steps))

        b_sel = rng.integers(0, n_blks, size=bs)
        offs = rng.integers(0, 4096 - L + 1, size=bs)
        offs[: bs // 2] = 0
        raw = np.stack([corp_mm[b * 4096 + o : b * 4096 + o + L] for b, o in zip(b_sel, offs)], axis=0)
        xin = np.empty((bs, L), dtype=np.int64)
        xin[:, 0] = 256
        xin[:, 1:] = raw[:, :-1]
        xt = torch.from_numpy(xin).cuda(non_blocking=True)
        yt = torch.from_numpy(raw.astype(np.int64)).cuda(non_blocking=True)
        c_pre = compute_copy_lru(xt, model.copy_ngrams, model.copy_key_bits, model.copy_ways)

        injector.sample_train_batch_masks(bs, mode=mode, rng=rng, device="cuda")
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits, bal, _ = model(xt, tau=tau_t, null_thresh=nl_t, hard_select=True, exact_sram=False, copy_precomp=c_pre)
            ce = F.cross_entropy(logits.float().reshape(-1, 256), yt.reshape(-1))
            loss = ce + 0.05 * bal
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        bpb_s = ce.item() / math.log(2.0)
        ema = bpb_s if ema is None else 0.96 * ema + 0.04 * bpb_s
        if step % max(1, steps // 8) == 0 or step == steps:
            el = time.perf_counter() - t0
            sps = step / max(1e-3, el)
            print(f"  [FT:{mode:10s}] {step:5d}/{steps} | ema={ema:.4f} | {sps:.2f} step/s | ETA {(steps-step)/max(1e-3,sps)/60:.1f}m", flush=True)

    injector.clear()
    injector.remove()
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(RESULTS_DIR / "HashFormerV3_2.1M_Zybo_A4_Universal_1GB.pt"))
    ap.add_argument("--corpus", default=str(DATA_DIR / "_corpus_v2_real_22gb.bin"))
    ap.add_argument("--steps_clamp", type=int, default=8000)
    ap.add_argument("--steps_unclamped", type=int, default=4000)
    ap.add_argument("--n_maps", type=int, default=5)
    ap.add_argument("--n_blocks", type=int, default=8)
    ap.add_argument("--out_json", default=str(RESULTS_DIR / "lowv_waferscale_fault_demo_2.1M_results.json"))
    args = ap.parse_args()

    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True

    suites = collect_29_files()
    corp_mm = np.memmap(args.corpus, dtype=np.uint8, mode="r")

    sd_raw = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    base_state = sd_raw["model"] if isinstance(sd_raw, dict) and "model" in sd_raw else sd_raw

    cfg = PRESETS_V3["2.1M_Zybo_V3_A4"]
    n_tiles_32 = sum(max(1, m.out_features // 32) for _, m in get_faultable_layers(HashFormerV3(**cfg), False))
    tot_rows = sum(m.out_features for _, m in get_faultable_layers(HashFormerV3(**cfg), False))
    print(f"Model: 2.1M_Zybo_V3_A4 | faultable rows={tot_rows:,} | 32-row tiles={n_tiles_32}", flush=True)

    out_all = {
        "model": "2.1M_Zybo_V3_A4",
        "faultable_rows": tot_rows,
        "faultable_tiles_32": n_tiles_32,
        "n_maps": args.n_maps,
        "n_blocks_4k": args.n_blocks,
        "gpu": torch.cuda.get_device_name(0),
        "arms": {},
    }
    out_path = Path(args.out_json)

    # 1. Zero-shot Baseline
    m_base = HashFormerV3(**cfg).cuda()
    m_base.load_state_dict(base_state)
    inj_base = StaticFaultInjector(get_faultable_layers(m_base, include_head=False))
    out_all["arms"]["Baseline_ZeroShot"] = evaluate_fault_sweep("Baseline", m_base, inj_base, suites, args.n_maps, args.n_blocks)
    inj_base.remove()
    del m_base
    gc.collect(); torch.cuda.empty_cache()
    out_path.write_text(json.dumps(out_all, indent=2))

    # 2. Boot-BIST Clamped Fault-Aware FT
    m_clamp = finetune_fault_aware(base_state, mode="clamp_zero", steps=args.steps_clamp, lr_max=6.0e-4, corp_mm=corp_mm)
    torch.save({"model": m_clamp.state_dict(), "cfg": cfg}, RESULTS_DIR / "HashFormerV3_2.1M_Zybo_A4_FaultAware_BootClamp.pt")
    inj_c = StaticFaultInjector(get_faultable_layers(m_clamp, include_head=False))
    out_all["arms"]["FT_BootClamp"] = evaluate_fault_sweep("FT_BootClamp", m_clamp, inj_c, suites, args.n_maps, args.n_blocks)
    inj_c.remove()
    del m_clamp
    gc.collect(); torch.cuda.empty_cache()
    out_path.write_text(json.dumps(out_all, indent=2))

    # 3. Unclamped Stuck-at-Rail Fault-Aware FT (answers whether RMSNorm alone suffices without 1-bit clamp!)
    m_unc = finetune_fault_aware(base_state, mode="unclamped", steps=args.steps_unclamped, lr_max=5.0e-4, corp_mm=corp_mm)
    torch.save({"model": m_unc.state_dict(), "cfg": cfg}, RESULTS_DIR / "HashFormerV3_2.1M_Zybo_A4_FaultAware_Unclamped.pt")
    inj_u = StaticFaultInjector(get_faultable_layers(m_unc, include_head=False))
    out_all["arms"]["FT_Unclamped"] = evaluate_fault_sweep("FT_Unclamped", m_unc, inj_u, suites, args.n_maps, args.n_blocks)
    inj_u.remove()
    del m_unc
    gc.collect(); torch.cuda.empty_cache()
    out_path.write_text(json.dumps(out_all, indent=2))

    print(f"\n=== ALL LOW-V & WAFERSCALE FAULT DEMOS COMPLETE -> {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
