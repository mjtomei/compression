#!/usr/bin/env python3
"""Comprehensive Hardware-Aware & Fault-Tolerant Evaluation Suite for HashFormerV2.

Evaluates one or more checkpoints across ALL 6 stress axes from HW_AWARE_TRAINING_HANDOFF_BRIEF.md:
  1. Clean Baseline (0 faults): Full 29-file x 16-block Exact 1-Slot 4 KB AC (Silesia-12, Modern-7, Orig-10)
  2. Static Gain Mismatch (sigma_g in {0%, 5%, 10%, 15%, 20%}, multi-seed mean +/- std)
  3. Static M4 StrongARM Comparator Offset (offset_sigma in {0, 2%, 4%, 6%, 10%}, multi-seed)
  4. Static Stuck-At Ternary Weight Faults (p_stuck in {0%, 0.1%, 0.5%, 1.0%, 2.0%, 5.0%}, multi-seed)
  5. Dynamic A5 SEU Bit-Flips comparing TC5 vs Gray5 vs SM5 (BER in {0, 1e-4, 5e-4, 1e-3, 3e-3, 1e-2})
  6. Dynamic 16-bit Hash SRAM Upsets (BER in {0, 1e-3, 5e-3, 1e-2, 5e-2})
  7. Dynamic Propagating MinGRU State Upsets (BER in {0, 1e-4, 1e-3, 5e-3, 1e-2})
  8. Combined Realistic Near-Threshold Corner (gain 10% + offset 3% + stuck 0.5% + A5 1e-3 + SRAM 5e-3 + MinGRU 1e-3)
  9. Switching Energy Proxies (Layer-wise TC5 flips, Gray5 flips, SM5 flips, eq0% temporal skip, val==0 spatial sparsity %)

Saves incremental JSON to `results/hw_aware_ep3_fault_sweep.json` (or `--out`) and prints a compact summary table.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from delta_ternary_bench import DATA_DIR, RESULTS_DIR, TEST_FILES
from dwn_byte_lut6 import byte_probs_to_bit_probs
from hw_fault_ops import ChipDefectCache, HWFaultConfig, forward_hw_aware
from run_nand_evo import binary_ac_encode_block
from train_v2_canonical import BENCH_V2_DIR, PRESETS, SILESIA_DIR, HashFormerV2

# Balanced 12-file stress panel (4 Silesia + 4 Modern + 4 Orig-10) for fast multi-seed fault sweeps
STRESS_PANEL_NAMES = {
    "silesia": ["dickens", "mozilla", "ooffice", "x-ray"],
    "modern": ["audio_pcm16", "elf_x86_64", "highres_img", "sdrbench_fp"],
    "orig10": ["source_code", "magnifica_humanitas", "sqlite_db", "raw_bf16_weights"],
}

ENERGY_PANEL_NAMES = [
    ("silesia", "dickens"),
    ("silesia", "mozilla"),
    ("silesia", "ooffice"),
    ("silesia", "x-ray"),
    ("modern", "elf_x86_64"),
    ("modern", "audio_pcm16"),
    ("orig10", "source_code"),
    ("orig10", "raw_image_512"),
]


def get_suite_maps() -> dict[str, dict[str, Path]]:
    silesia_map = {p.name: p for p in sorted(SILESIA_DIR.iterdir()) if p.is_file()} if SILESIA_DIR.exists() else {}
    modern_map = {p.stem.replace("heldout_", ""): p for p in sorted(BENCH_V2_DIR.glob("heldout_*.bin"))} if BENCH_V2_DIR.exists() else {}
    orig10_map = {k: Path(v) for k, v in TEST_FILES.items()}
    return {"silesia12": silesia_map, "modern7": modern_map, "orig10": orig10_map}


def load_blocks(file_map: dict[str, Path], n_blocks: int) -> dict[str, np.ndarray]:
    out = {}
    for name, path in file_map.items():
        if not path.exists():
            continue
        arr = np.frombuffer(path.read_bytes()[: n_blocks * 4096], dtype=np.uint8)
        nb = min(len(arr) // 4096, n_blocks)
        if nb > 0:
            out[name] = arr[: nb * 4096].reshape(nb, 4096).copy()
    return out


def build_stress_panel(suites: dict[str, dict[str, Path]], n_blocks: int) -> dict[str, np.ndarray]:
    file_map: dict[str, Path] = {}
    for key, sname in [("silesia", "silesia12"), ("modern", "modern7"), ("orig10", "orig10")]:
        for ds in STRESS_PANEL_NAMES[key]:
            if ds in suites[sname]:
                file_map[f"{key}/{ds}"] = suites[sname][ds]
    return load_blocks(file_map, n_blocks=n_blocks)


@torch.inference_mode()
def eval_blocks_hw(
    model: HashFormerV2,
    blocks_by_ds: dict[str, np.ndarray],
    cfg: HWFaultConfig,
    chip: ChipDefectCache | None = None,
    batch_size: int = 4,
    dyn_seed: int | None = None,
    compute_ac: bool = True,
) -> dict:
    """Evaluate exact 1-Slot 4 KB AC bpb + exact CE bpb (NLL/ln2) + hash stats under `cfg`."""
    model.eval()
    device = next(model.parameters()).device
    use_amp = device.type == "cuda"
    if dyn_seed is not None:
        torch.manual_seed(dyn_seed)
        if use_amp:
            torch.cuda.manual_seed_all(dyn_seed)

    ds_ac: dict[str, float] = {}
    ds_ce: dict[str, float] = {}
    hits = [[] for _ in range(len(model.blocks))]
    buks = [[] for _ in range(len(model.blocks))]

    for name, raw_b in blocks_by_ds.items():
        nb = len(raw_b)
        x_in = np.empty((nb, 4096), dtype=np.int64)
        x_in[:, 0] = 256
        x_in[:, 1:] = raw_b[:, :-1]
        tot_ac = tot_hdr = 0
        ce_sum = 0.0
        for s in range(0, nb, batch_size):
            e = min(nb, s + batch_size)
            xt = torch.from_numpy(x_in[s:e]).to(device)
            yt = torch.from_numpy(raw_b[s:e].astype(np.int64)).to(device)
            if use_amp:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits, _, _, _, lstats = forward_hw_aware(model, xt, cfg, chip=chip, exact_sram=True)
            else:
                logits, _, _, _, lstats = forward_hw_aware(model, xt, cfg, chip=chip, exact_sram=True)
            for li, st in enumerate(lstats):
                hits[li].append(st["hit_pct"])
                buks[li].append(st["buckets"])
            logits_f = logits.float()
            ce_b = F.cross_entropy(logits_f.reshape(-1, 256), yt.reshape(-1), reduction="sum").item() / math.log(2.0)
            ce_sum += ce_b
            if compute_ac:
                probs_np = torch.softmax(logits_f, dim=-1).cpu().numpy()
                for bi in range(e - s):
                    p = probs_np[bi]
                    if not np.isfinite(p).all():
                        ac_b = 4096
                    else:
                        ac_b, _ = binary_ac_encode_block(raw_b[s + bi], byte_probs_to_bit_probs(p, raw_b[s + bi]))
                        ac_b = min(ac_b, 4096)  # 4 KB raw bailout cap (1 header bit)
                    tot_ac += ac_b
                    tot_hdr += 4
        ds_ce[name] = round(ce_sum / (nb * 4096), 4)
        if compute_ac:
            ds_ac[name] = round((tot_ac + tot_hdr) * 8.0 / (nb * 4096), 4)

    res = {
        "mean_ce_bpb": round(float(np.mean(list(ds_ce.values()))), 4) if ds_ce else None,
        "avg_hit_pct": round(float(np.mean([np.mean(h) for h in hits if h])), 1),
        "avg_buckets": round(float(np.mean([np.mean(b) for b in buks if b])), 1),
    }
    if compute_ac:
        res["mean_bpb"] = round(float(np.mean(list(ds_ac.values()))), 4) if ds_ac else None
        res["datasets"] = ds_ac
    res["datasets_ce"] = ds_ce
    return res


@torch.inference_mode()
def measure_switching_energy(model: HashFormerV2, suites: dict[str, dict[str, Path]]) -> dict:
    """Measure layer-wise A5 TC5/Gray5/SM5 bit-flips, eq0% temporal skip, and exact val==0 spatial sparsity."""
    model.eval()
    device = next(model.parameters()).device
    use_amp = device.type == "cuda"

    blocks = []
    for key, ds in ENERGY_PANEL_NAMES:
        sname = {"silesia": "silesia12", "modern": "modern7", "orig10": "orig10"}[key]
        p = suites[sname].get(ds)
        if p is not None and p.exists():
            arr = np.frombuffer(p.read_bytes()[:4096], dtype=np.uint8)
            if len(arr) == 4096:
                blocks.append(arr.copy())
    raw_b = np.stack(blocks)
    x_in = np.empty((len(raw_b), 4096), dtype=np.int64)
    x_in[:, 0] = 256
    x_in[:, 1:] = raw_b[:, :-1]
    xt = torch.from_numpy(x_in).to(device)

    traces: dict[str, list[dict]] = {}
    if use_amp:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            forward_hw_aware(model, xt, HWFaultConfig(), exact_sram=True, collect_traces=traces)
    else:
        forward_hw_aware(model, xt, HWFaultConfig(), exact_sram=True, collect_traces=traces)

    per_tensor = {}
    for tname, layer_list in traces.items():
        per_tensor[tname] = {
            k: round(float(np.mean([d[k] for d in layer_list])), 3 if "pct" not in k else 2)
            for k in ("tc5", "gray5", "sm5", "eq0_pct", "val0_pct")
        }
        per_tensor[tname]["per_layer"] = layer_list

    # Weighted energy proxy across regularized internal states (excluding hash_out!)
    reg_weights = {"h_rec_in": 0.30, "act_in": 0.30, "ff_out": 0.20, "residual": 0.20}
    summary = {}
    for metric in ("tc5", "gray5", "sm5", "eq0_pct", "val0_pct"):
        summary[f"weighted_reg_{metric}"] = round(
            sum(w * per_tensor[t][metric] for t, w in reg_weights.items() if t in per_tensor), 3 if "pct" not in metric else 2
        )
    # Also compute all-MatMul-input average (xn, hc_conv, h_rec_in, act_in) -> direct OpenROAD VCD zero-gating driver!
    mm_inputs = ["xn", "hc_conv", "h_rec_in", "act_in"]
    for metric in ("tc5", "gray5", "sm5", "eq0_pct", "val0_pct"):
        summary[f"matmul_inputs_{metric}"] = round(
            float(np.mean([per_tensor[t][metric] for t in mm_inputs if t in per_tensor])), 3 if "pct" not in metric else 2
        )

    return {"summary": summary, "per_tensor": per_tensor}


def load_model(preset: str, ckpt_path: str, act_bits: int = 5, device: str = "cuda") -> HashFormerV2:
    cfg = PRESETS[preset]
    model = HashFormerV2(**cfg, act_bits=act_bits).to(device)
    sd = torch.load(ckpt_path, map_location=device, weights_only=False)
    state = sd["model"] if isinstance(sd, dict) and "model" in sd else sd
    model.load_state_dict(state, strict=True)
    model.eval()
    return model


def _agg_seeds(rows: list[dict]) -> dict:
    ac_vals = [r["mean_bpb"] for r in rows]
    ce_vals = [r["mean_ce_bpb"] for r in rows]
    buk_vals = [r["avg_buckets"] for r in rows]
    hit_vals = [r["avg_hit_pct"] for r in rows]
    return {
        "mean_bpb": round(float(np.mean(ac_vals)), 4),
        "std_bpb": round(float(np.std(ac_vals)), 4),
        "mean_ce_bpb": round(float(np.mean(ce_vals)), 4),
        "std_ce_bpb": round(float(np.std(ce_vals)), 4),
        "avg_buckets": round(float(np.mean(buk_vals)), 1),
        "avg_hit_pct": round(float(np.mean(hit_vals)), 1),
        "seeds": len(rows),
    }


def evaluate_checkpoint(
    label: str,
    preset: str,
    ckpt_path: str,
    suites: dict[str, dict[str, Path]],
    stress_blocks: dict[str, np.ndarray],
    n_seeds: int = 5,
    clean_blocks: int = 16,
    batch_size: int = 4,
    skip_full_clean: bool = False,
    device: str = "cuda",
) -> dict:
    t0 = time.perf_counter()
    print(f"\n================ Evaluating [{label}] ({preset}) ================", flush=True)
    model = load_model(preset, ckpt_path, act_bits=5, device=device)
    hw_stats = model.hw_stats()
    print(f"  HW stats: {hw_stats}", flush=True)

    out: dict = {
        "label": label,
        "preset": preset,
        "ckpt": Path(ckpt_path).name,
        "hw_stats": hw_stats,
    }

    # 1. Clean 29-file 16-block Exact 1-Slot 4 KB AC Baseline
    if not skip_full_clean:
        t1 = time.perf_counter()
        clean_suites = {}
        for sname in ("silesia12", "modern7", "orig10"):
            if suites[sname]:
                blks = load_blocks(suites[sname], n_blocks=clean_blocks)
                clean_suites[sname] = eval_blocks_hw(model, blks, HWFaultConfig(), batch_size=batch_size)
        out["clean_full_29file"] = clean_suites
        print(
            f"  [Clean 29-file {clean_blocks}-blk] "
            f"Sil={clean_suites['silesia12']['mean_bpb']:.4f} (buk={clean_suites['silesia12']['avg_buckets']}) | "
            f"Mod={clean_suites['modern7']['mean_bpb']:.4f} (buk={clean_suites['modern7']['avg_buckets']}) | "
            f"Orig10={clean_suites['orig10']['mean_bpb']:.4f} (buk={clean_suites['orig10']['avg_buckets']}) "
            f"({time.perf_counter()-t1:.1f}s)",
            flush=True,
        )

    # Clean score on the 12-file stress panel (baseline reference for delta bpb!)
    clean_panel = eval_blocks_hw(model, stress_blocks, HWFaultConfig(), batch_size=batch_size)
    out["clean_stress_panel"] = {
        "mean_bpb": clean_panel["mean_bpb"],
        "mean_ce_bpb": clean_panel["mean_ce_bpb"],
        "avg_buckets": clean_panel["avg_buckets"],
        "avg_hit_pct": clean_panel["avg_hit_pct"],
    }
    print(f"  [Stress panel clean ref] AC={clean_panel['mean_bpb']:.4f} | CE={clean_panel['mean_ce_bpb']:.4f} | buk={clean_panel['avg_buckets']}/512", flush=True)

    # 2. Switching Energy Proxies
    energy = measure_switching_energy(model, suites)
    out["switching_energy"] = energy
    es = energy["summary"]
    print(
        f"  [Energy Proxies] reg: TC5={es['weighted_reg_tc5']:.3f} Gray5={es['weighted_reg_gray5']:.3f} SM5={es['weighted_reg_sm5']:.3f} "
        f"eq0={es['weighted_reg_eq0_pct']:.1f}% val0={es['weighted_reg_val0_pct']:.1f}% | "
        f"matmul_in val0={es['matmul_inputs_val0_pct']:.1f}%",
        flush=True,
    )

    # 3. Static Gain Mismatch Sweep (0%, 5%, 10%, 15%, 20% — multi-seed)
    gain_sweep = {}
    for sg in (0.0, 0.05, 0.10, 0.15, 0.20):
        if sg == 0.0:
            gain_sweep["0.00"] = {**out["clean_stress_panel"], "std_bpb": 0.0, "std_ce_bpb": 0.0, "seeds": 1}
            continue
        rows = []
        for s in range(n_seeds):
            cfg = HWFaultConfig(gain_sigma=sg, gain_mode="row", static_seed=1000 + s)
            chip = ChipDefectCache(model, cfg)
            rows.append(eval_blocks_hw(model, stress_blocks, cfg, chip=chip, batch_size=batch_size))
        agg = _agg_seeds(rows)
        gain_sweep[f"{sg:.2f}"] = agg
        print(f"  [Static Gain sigma={sg*100:4.1f}%] AC={agg['mean_bpb']:.4f} +/- {agg['std_bpb']:.4f} | CE={agg['mean_ce_bpb']:.4f} | buk={agg['avg_buckets']}", flush=True)
    out["static_gain_mismatch"] = gain_sweep

    # 4. Static M4 StrongARM Comparator Offset Sweep
    off_sweep = {}
    for so in (0.0, 0.02, 0.04, 0.06, 0.10):
        if so == 0.0:
            off_sweep["0.00"] = {**out["clean_stress_panel"], "std_bpb": 0.0, "std_ce_bpb": 0.0, "seeds": 1}
            continue
        rows = []
        for s in range(n_seeds):
            cfg = HWFaultConfig(offset_sigma=so, static_seed=2000 + s)
            chip = ChipDefectCache(model, cfg)
            rows.append(eval_blocks_hw(model, stress_blocks, cfg, chip=chip, batch_size=batch_size))
        agg = _agg_seeds(rows)
        off_sweep[f"{so:.2f}"] = agg
        print(f"  [Static Offset sigma={so*100:4.1f}%] AC={agg['mean_bpb']:.4f} +/- {agg['std_bpb']:.4f} | CE={agg['mean_ce_bpb']:.4f} | buk={agg['avg_buckets']}", flush=True)
    out["static_analog_offset"] = off_sweep

    # 5. Static Stuck-At Ternary Weight Faults (0%, 0.1%, 0.5%, 1.0%, 2.0%, 5.0% — multi-seed)
    stuck_sweep = {}
    for ps in (0.0, 0.001, 0.005, 0.01, 0.02, 0.05):
        key = f"{ps:.4f}"
        if ps == 0.0:
            stuck_sweep[key] = {**out["clean_stress_panel"], "std_bpb": 0.0, "std_ce_bpb": 0.0, "seeds": 1}
            continue
        rows = []
        for s in range(n_seeds):
            cfg = HWFaultConfig(p_stuck=ps, static_seed=3000 + s)
            chip = ChipDefectCache(model, cfg)
            rows.append(eval_blocks_hw(model, stress_blocks, cfg, chip=chip, batch_size=batch_size))
        agg = _agg_seeds(rows)
        stuck_sweep[key] = agg
        print(f"  [Static Stuck p={ps*100:5.2f}%] AC={agg['mean_bpb']:.4f} +/- {agg['std_bpb']:.4f} | CE={agg['mean_ce_bpb']:.4f} | buk={agg['avg_buckets']}", flush=True)
    out["static_stuck_trits"] = stuck_sweep

    # 6. Dynamic A5 SEU Bit-Flips: TC5 vs Gray5 vs SM5
    a5_seu = {}
    for enc in ("tc5", "gray5", "sm5"):
        enc_map = {}
        for ber in (0.0, 1e-4, 5e-4, 1e-3, 3e-3, 1e-2):
            key = f"{ber:.1e}" if ber > 0 else "0"
            if ber == 0.0:
                enc_map[key] = {**out["clean_stress_panel"], "std_bpb": 0.0, "std_ce_bpb": 0.0, "seeds": 1}
                continue
            rows = []
            for s in range(min(3, n_seeds)):
                cfg = HWFaultConfig(a5_ber=ber, a5_encoding=enc)
                rows.append(eval_blocks_hw(model, stress_blocks, cfg, batch_size=batch_size, dyn_seed=4000 + s))
            agg = _agg_seeds(rows)
            enc_map[key] = agg
            print(f"  [Dyn A5 {enc:5s} BER={key:>7s}] AC={agg['mean_bpb']:.4f} | CE={agg['mean_ce_bpb']:.4f} | buk={agg['avg_buckets']}", flush=True)
        a5_seu[enc] = enc_map
    out["dynamic_a5_seu"] = a5_seu

    # 7. Dynamic 16-bit Hash SRAM Upsets
    sram_sweep = {}
    for ber in (0.0, 1e-3, 5e-3, 1e-2, 5e-2):
        key = f"{ber:.1e}" if ber > 0 else "0"
        if ber == 0.0:
            sram_sweep[key] = {**out["clean_stress_panel"], "std_bpb": 0.0, "std_ce_bpb": 0.0, "seeds": 1}
            continue
        rows = []
        for s in range(min(3, n_seeds)):
            cfg = HWFaultConfig(sram_ber=ber)
            rows.append(eval_blocks_hw(model, stress_blocks, cfg, batch_size=batch_size, dyn_seed=5000 + s))
        agg = _agg_seeds(rows)
        sram_sweep[key] = agg
        print(f"  [Dyn HashSRAM BER={key:>7s}] AC={agg['mean_bpb']:.4f} | CE={agg['mean_ce_bpb']:.4f} | buk={agg['avg_buckets']}", flush=True)
    out["dynamic_hash_sram_seu"] = sram_sweep

    # 8. Dynamic Propagating MinGRU State Upsets (Gray5)
    mingru_sweep = {}
    for ber in (0.0, 1e-4, 1e-3, 5e-3, 1e-2):
        key = f"{ber:.1e}" if ber > 0 else "0"
        if ber == 0.0:
            mingru_sweep[key] = {**out["clean_stress_panel"], "std_bpb": 0.0, "std_ce_bpb": 0.0, "seeds": 1}
            continue
        rows = []
        for s in range(min(3, n_seeds)):
            cfg = HWFaultConfig(mingru_ber=ber, a5_encoding="gray5", mingru_propagate=True)
            rows.append(eval_blocks_hw(model, stress_blocks, cfg, batch_size=batch_size, dyn_seed=6000 + s))
        agg = _agg_seeds(rows)
        mingru_sweep[key] = agg
        print(f"  [Dyn MinGRU(prop) BER={key:>7s}] AC={agg['mean_bpb']:.4f} | CE={agg['mean_ce_bpb']:.4f}", flush=True)
    out["dynamic_mingru_seu"] = mingru_sweep

    # 9. Combined Realistic Near-Threshold 0.45V Chip Corner
    # (Static: 10% gain + 3% M4 offset + 0.5% stuck trits | Dynamic: 1e-3 A5 Gray5 + 5e-3 SRAM + 1e-3 MinGRU prop)
    comb_rows = []
    for s in range(n_seeds):
        cfg = HWFaultConfig(
            gain_sigma=0.10, gain_mode="row", offset_sigma=0.03, p_stuck=0.005, static_seed=7000 + s,
            a5_ber=1e-3, a5_encoding="gray5", sram_ber=5e-3, mingru_ber=1e-3, mingru_propagate=True,
        )
        chip = ChipDefectCache(model, cfg)
        comb_rows.append(eval_blocks_hw(model, stress_blocks, cfg, chip=chip, batch_size=batch_size, dyn_seed=7100 + s))
    out["combined_near_threshold_corner"] = _agg_seeds(comb_rows)
    c = out["combined_near_threshold_corner"]
    print(f"  [Combined 0.45V Corner] AC={c['mean_bpb']:.4f} +/- {c['std_bpb']:.4f} | CE={c['mean_ce_bpb']:.4f} | buk={c['avg_buckets']}", flush=True)

    out["elapsed_sec"] = round(time.perf_counter() - t0, 1)
    del model
    if device == "cuda":
        torch.cuda.empty_cache()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="6.7M_2L_SubLN", choices=list(PRESETS.keys()))
    ap.add_argument("--ckpt", action="append", required=True, help="Either path or label=path (repeatable)")
    ap.add_argument("--n_seeds", type=int, default=5)
    ap.add_argument("--stress_blocks", type=int, default=4, help="4 KB blocks per file in 12-file stress panel")
    ap.add_argument("--clean_blocks", type=int, default=16, help="4 KB blocks per file in full 29-file clean eval")
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--skip_full_clean", action="store_true")
    ap.add_argument("--out", default=str(RESULTS_DIR / "hw_aware_ep3_fault_sweep.json"))
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        tot_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        torch.cuda.set_per_process_memory_fraction(0.28 if tot_gb > 40 else 0.90)

    suites = get_suite_maps()
    stress_blocks = build_stress_panel(suites, n_blocks=args.stress_blocks)
    print(f"Loaded stress panel: {len(stress_blocks)} datasets x {args.stress_blocks} blocks ({sum(len(v) for v in stress_blocks.values())} x 4 KB)", flush=True)

    out_path = Path(args.out)
    data = json.loads(out_path.read_text()) if out_path.exists() else {"models": {}}

    for spec in args.ckpt:
        if "=" in spec:
            label, path = spec.split("=", 1)
        else:
            path = spec
            label = Path(spec).stem
        res = evaluate_checkpoint(
            label=label, preset=args.preset, ckpt_path=path,
            suites=suites, stress_blocks=stress_blocks,
            n_seeds=args.n_seeds, clean_blocks=args.clean_blocks,
            batch_size=args.batch_size, skip_full_clean=args.skip_full_clean,
            device=device,
        )
        data["models"][label] = res
        out_path.write_text(json.dumps(data, indent=2))
        print(f"Saved [{label}] -> {out_path} ({res['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
