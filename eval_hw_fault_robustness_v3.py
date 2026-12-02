#!/usr/bin/env python3
"""Comprehensive Hardware-Aware & Fault-Tolerant Evaluation Suite for HashFormerV3 (W1.58 x A4 + ReLU^2).

Evaluates any `HashFormerV3` checkpoint (`2.1M_Zybo_V3_A4`, `6.7M_V3_A4`, `8.5M_V3_A4_IsoArea`,
`23M_4L_V3_A4`, `23M_4L_V3_A4_vb32`, `6.7M_V3_A5_SwiGLU`) across:
  1. Clean Baseline (0 faults): Full 29-file x 16-block Exact 1-Slot 4 KB AC (Silesia-12, Modern-7, Orig-10)
  2. Static Gain Mismatch (sigma_g in {0%, 5%, 10%, 15%, 20%}, multi-seed)
  3. Static M4 StrongARM Comparator Offset (offset_sigma in {0, 2%, 4%, 6%, 10%}, multi-seed)
  4. Static Stuck-At Ternary Weight Faults (p_stuck in {0%, 0.1%, 0.5%, 1.0%, 2.0%, 5.0%}, multi-seed)
  5. Dynamic A4/A5 SEU Bit-Flips comparing TC vs Gray vs SM (BER in {0, 1e-4, 5e-4, 1e-3, 3e-3, 1e-2})
  6. Dynamic Tied Hash SRAM Upsets (BER in {0, 1e-3, 5e-3, 1e-2, 5e-2})
  7. Dynamic 4-Way LRU DirectByteCopy SRAM Upsets (BER in {0, 1e-3, 5e-3, 1e-2, 5e-2})
  8. Dynamic Propagating MinGRU State Upsets (Gray4/Gray5, BER in {0, 1e-4, 1e-3, 5e-3, 1e-2})
  9. Combined Realistic Near-Threshold 0.45V Corner (Static + Dynamic + Both SRAMs + MinGRU)
 10. Switching Energy Proxies (Layer-wise TC/Gray/SM flips, eq0% temporal skip, exact val==0 spatial sparsity %)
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

from delta_ternary_bench import RESULTS_DIR
from dwn_byte_lut6 import byte_probs_to_bit_probs
from eval_hw_fault_robustness import (
    ENERGY_PANEL_NAMES,
    _agg_seeds,
    build_stress_panel,
    get_suite_maps,
    load_blocks,
)
from hw_fault_ops_v3 import ChipDefectCacheV3, HWFaultConfigV3, forward_hw_aware_v3
from run_nand_evo import binary_ac_encode_block
from train_v3_canonical import PRESETS_V3, HashFormerV3, compute_copy_lru


def load_v3_model(ckpt_path: str, preset: str = "", device: str = "cuda") -> HashFormerV3:
    sd = torch.load(ckpt_path, map_location=device, weights_only=False)
    if isinstance(sd, dict) and "cfg" in sd:
        cfg = dict(sd["cfg"])
        if "copy_ngrams" in cfg:
            cfg["copy_ngrams"] = tuple(cfg["copy_ngrams"])
        state = sd["model"]
    else:
        if not preset:
            raise ValueError("Checkpoint lacks embedded `cfg`; pass --preset explicitly.")
        cfg = PRESETS_V3[preset]
        state = sd["model"] if isinstance(sd, dict) and "model" in sd else sd
    model = HashFormerV3(**cfg).to(device)
    model.load_state_dict(state, strict=True)
    model.eval()
    return model


@torch.inference_mode()
def eval_blocks_hw_v3(
    model: HashFormerV3,
    blocks_by_ds: dict[str, np.ndarray],
    cfg: HWFaultConfigV3,
    chip: ChipDefectCacheV3 | None = None,
    batch_size: int = 4,
    dyn_seed: int | None = None,
    compute_ac: bool = True,
    copy_cache: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
) -> dict:
    """Evaluate exact 1-Slot 4 KB AC bpb + exact CE bpb + hash & FFN zero% stats under `cfg`."""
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
    ffz = [[] for _ in range(len(model.blocks))]

    for name, raw_b in blocks_by_ds.items():
        nb = len(raw_b)
        x_in = np.empty((nb, 4096), dtype=np.int64)
        x_in[:, 0] = 256
        x_in[:, 1:] = raw_b[:, :-1]
        tot_ac = tot_hdr = 0
        ce_sum = 0.0

        cached_cp = copy_cache.get(name) if copy_cache is not None else None
        if cached_cp is None and copy_cache is not None:
            xt_all = torch.from_numpy(x_in).to(device)
            cached_cp = compute_copy_lru(xt_all, model.copy_ngrams, model.copy_key_bits, model.copy_ways)
            copy_cache[name] = cached_cp

        for s in range(0, nb, batch_size):
            e = min(nb, s + batch_size)
            xt = torch.from_numpy(x_in[s:e]).to(device)
            yt = torch.from_numpy(raw_b[s:e].astype(np.int64)).to(device)
            c_pre = (cached_cp[0][s:e], cached_cp[1][s:e]) if cached_cp is not None else None
            if use_amp:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits, _, _, _, lstats = forward_hw_aware_v3(model, xt, cfg, chip=chip, exact_sram=True, copy_precomp=c_pre)
            else:
                logits, _, _, _, lstats = forward_hw_aware_v3(model, xt, cfg, chip=chip, exact_sram=True, copy_precomp=c_pre)
            for li, st in enumerate(lstats):
                hits[li].append(st["hit_pct"])
                buks[li].append(st["buckets"])
                if "ffn_zero_pct" in st:
                    ffz[li].append(st["ffn_zero_pct"])
            logits_f = logits.float()
            ce_sum += F.cross_entropy(logits_f.reshape(-1, 256), yt.reshape(-1), reduction="sum").item() / math.log(2.0)
            if compute_ac:
                probs_np = torch.softmax(logits_f, dim=-1).cpu().numpy()
                for bi in range(e - s):
                    p = probs_np[bi]
                    if not np.isfinite(p).all():
                        ac_b = 4096
                    else:
                        ac_b, _ = binary_ac_encode_block(raw_b[s + bi], byte_probs_to_bit_probs(p, raw_b[s + bi]))
                        ac_b = min(ac_b, 4096)
                    tot_ac += ac_b
                    tot_hdr += 4
        ds_ce[name] = round(ce_sum / (nb * 4096), 4)
        if compute_ac:
            ds_ac[name] = round((tot_ac + tot_hdr) * 8.0 / (nb * 4096), 4)

    res = {
        "mean_ce_bpb": round(float(np.mean(list(ds_ce.values()))), 4) if ds_ce else None,
        "avg_hit_pct": round(float(np.mean([np.mean(h) for h in hits if h])), 1),
        "avg_buckets": round(float(np.mean([np.mean(b) for b in buks if b])), 1),
        "avg_ffn_zero_pct": round(float(np.mean([np.mean(z) for z in ffz if z])), 1) if any(ffz) else 0.0,
    }
    if compute_ac:
        res["mean_bpb"] = round(float(np.mean(list(ds_ac.values()))), 4) if ds_ac else None
        res["datasets"] = ds_ac
    res["datasets_ce"] = ds_ce
    return res


@torch.inference_mode()
def measure_switching_energy_v3(model: HashFormerV3, suites: dict[str, dict[str, Path]]) -> dict:
    """Measure layer-wise A4/A5 TC/Gray/SM bit-flips, eq0% temporal skip, and exact val==0 sparsity."""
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
            forward_hw_aware_v3(model, xt, HWFaultConfigV3(), exact_sram=True, collect_traces=traces)
    else:
        forward_hw_aware_v3(model, xt, HWFaultConfigV3(), exact_sram=True, collect_traces=traces)

    per_tensor = {}
    for tname, layer_list in traces.items():
        per_tensor[tname] = {
            k: round(float(np.mean([d[k] for d in layer_list])), 3 if "pct" not in k else 2)
            for k in ("tc", "gray", "sm", "eq0_pct", "val0_pct")
        }
        per_tensor[tname]["per_layer"] = layer_list

    reg_weights = {"h_rec_in": 0.15, "act_in": 0.40, "ff_out": 0.25, "residual": 0.20}
    summary = {"act_bits": model.act_bits}
    for metric in ("tc", "gray", "sm", "eq0_pct", "val0_pct"):
        summary[f"weighted_reg_{metric}"] = round(
            sum(w * per_tensor[t][metric] for t, w in reg_weights.items() if t in per_tensor), 3 if "pct" not in metric else 2
        )
    mm_inputs = ["xn_rec", "hc_conv", "h_rec_in", "xn_par", "act_in"]
    for metric in ("tc", "gray", "sm", "eq0_pct", "val0_pct"):
        summary[f"matmul_inputs_{metric}"] = round(
            float(np.mean([per_tensor[t][metric] for t in mm_inputs if t in per_tensor])), 3 if "pct" not in metric else 2
        )
    summary["ffn_act_val0_pct"] = per_tensor["act"]["val0_pct"]
    summary["ffn_act_in_val0_pct"] = per_tensor["act_in"]["val0_pct"]
    return {"summary": summary, "per_tensor": per_tensor}


def evaluate_checkpoint_v3(
    label: str,
    ckpt_path: str,
    suites: dict[str, dict[str, Path]],
    stress_blocks: dict[str, np.ndarray],
    preset: str = "",
    n_seeds: int = 5,
    clean_blocks: int = 16,
    batch_size: int = 4,
    skip_full_clean: bool = False,
    device: str = "cuda",
) -> dict:
    t0 = time.perf_counter()
    model = load_v3_model(ckpt_path, preset=preset, device=device)
    ab = model.act_bits
    hw_stats = model.hw_stats()
    print(f"\n================ Evaluating V3 [{label}] (A{ab} {model.ffn_type}) ================", flush=True)
    print(f"  HW stats: {hw_stats}", flush=True)

    out: dict = {
        "label": label,
        "cfg": model.cfg,
        "ckpt": Path(ckpt_path).name,
        "hw_stats": hw_stats,
    }

    if not skip_full_clean:
        t1 = time.perf_counter()
        clean_suites = {}
        for sname in ("silesia12", "modern7", "orig10"):
            if suites[sname]:
                blks = load_blocks(suites[sname], n_blocks=clean_blocks)
                clean_suites[sname] = eval_blocks_hw_v3(model, blks, HWFaultConfigV3(), batch_size=batch_size)
        out["clean_full_29file"] = clean_suites
        print(
            f"  [Clean 29-file {clean_blocks}-blk] "
            f"Sil={clean_suites['silesia12']['mean_bpb']:.4f} (buk={clean_suites['silesia12']['avg_buckets']}, ffn0={clean_suites['silesia12']['avg_ffn_zero_pct']}%) | "
            f"Mod={clean_suites['modern7']['mean_bpb']:.4f} | Orig10={clean_suites['orig10']['mean_bpb']:.4f} ({time.perf_counter()-t1:.1f}s)",
            flush=True,
        )

    # Precompute Copy4H LRU once for the entire stress panel (0 extra C cost across 90 fault configs!)
    copy_cache: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    clean_panel = eval_blocks_hw_v3(model, stress_blocks, HWFaultConfigV3(), batch_size=batch_size, copy_cache=copy_cache)
    out["clean_stress_panel"] = {
        "mean_bpb": clean_panel["mean_bpb"],
        "mean_ce_bpb": clean_panel["mean_ce_bpb"],
        "avg_buckets": clean_panel["avg_buckets"],
        "avg_hit_pct": clean_panel["avg_hit_pct"],
        "avg_ffn_zero_pct": clean_panel["avg_ffn_zero_pct"],
    }
    print(f"  [Stress panel clean] AC={clean_panel['mean_bpb']:.4f} | CE={clean_panel['mean_ce_bpb']:.4f} | buk={clean_panel['avg_buckets']}/512 | ffn0={clean_panel['avg_ffn_zero_pct']}%", flush=True)

    energy = measure_switching_energy_v3(model, suites)
    out["switching_energy"] = energy
    es = energy["summary"]
    print(
        f"  [Energy A{ab}] reg: TC={es['weighted_reg_tc']:.3f} Gray={es['weighted_reg_gray']:.3f} SM={es['weighted_reg_sm']:.3f} "
        f"eq0={es['weighted_reg_eq0_pct']:.1f}% val0={es['weighted_reg_val0_pct']:.1f}% | "
        f"matmul_in val0={es['matmul_inputs_val0_pct']:.1f}% | FFN act val0={es['ffn_act_val0_pct']:.1f}%",
        flush=True,
    )

    # Static Gain Mismatch
    gain_sweep = {}
    for sg in (0.0, 0.05, 0.10, 0.15, 0.20):
        if sg == 0.0:
            gain_sweep["0.00"] = {**out["clean_stress_panel"], "std_bpb": 0.0, "std_ce_bpb": 0.0, "seeds": 1}
            continue
        rows = [
            eval_blocks_hw_v3(
                model, stress_blocks,
                cfg := HWFaultConfigV3(gain_sigma=sg, gain_mode="row", static_seed=1000 + s),
                chip=ChipDefectCacheV3(model, cfg), batch_size=batch_size, copy_cache=copy_cache,
            )
            for s in range(n_seeds)
        ]
        gain_sweep[f"{sg:.2f}"] = _agg_seeds(rows)
        a = gain_sweep[f"{sg:.2f}"]
        print(f"  [Static Gain sigma={sg*100:4.1f}%] AC={a['mean_bpb']:.4f} +/- {a['std_bpb']:.4f} | buk={a['avg_buckets']}", flush=True)
    out["static_gain_mismatch"] = gain_sweep

    # Static M4 Offset
    off_sweep = {}
    for so in (0.0, 0.02, 0.04, 0.06, 0.10):
        if so == 0.0:
            off_sweep["0.00"] = {**out["clean_stress_panel"], "std_bpb": 0.0, "std_ce_bpb": 0.0, "seeds": 1}
            continue
        rows = [
            eval_blocks_hw_v3(
                model, stress_blocks,
                cfg := HWFaultConfigV3(offset_sigma=so, static_seed=2000 + s),
                chip=ChipDefectCacheV3(model, cfg), batch_size=batch_size, copy_cache=copy_cache,
            )
            for s in range(n_seeds)
        ]
        off_sweep[f"{so:.2f}"] = _agg_seeds(rows)
        a = off_sweep[f"{so:.2f}"]
        print(f"  [Static Offset sigma={so*100:4.1f}%] AC={a['mean_bpb']:.4f} +/- {a['std_bpb']:.4f}", flush=True)
    out["static_analog_offset"] = off_sweep

    # Static Stuck-At Ternary Trits
    stuck_sweep = {}
    for ps in (0.0, 0.001, 0.005, 0.01, 0.02, 0.05):
        key = f"{ps:.4f}"
        if ps == 0.0:
            stuck_sweep[key] = {**out["clean_stress_panel"], "std_bpb": 0.0, "std_ce_bpb": 0.0, "seeds": 1}
            continue
        rows = [
            eval_blocks_hw_v3(
                model, stress_blocks,
                cfg := HWFaultConfigV3(p_stuck=ps, static_seed=3000 + s),
                chip=ChipDefectCacheV3(model, cfg), batch_size=batch_size, copy_cache=copy_cache,
            )
            for s in range(n_seeds)
        ]
        stuck_sweep[key] = _agg_seeds(rows)
        a = stuck_sweep[key]
        print(f"  [Static Stuck p={ps*100:5.2f}%] AC={a['mean_bpb']:.4f} +/- {a['std_bpb']:.4f}", flush=True)
    out["static_stuck_trits"] = stuck_sweep

    # Dynamic A4/A5 SEU: TC vs Gray vs SM
    act_seu = {}
    for enc in ("tc", "gray", "sm"):
        enc_key = f"{enc}{ab}"
        enc_map = {}
        for ber in (0.0, 1e-4, 5e-4, 1e-3, 3e-3, 1e-2):
            key = f"{ber:.1e}" if ber > 0 else "0"
            if ber == 0.0:
                enc_map[key] = {**out["clean_stress_panel"], "std_bpb": 0.0, "std_ce_bpb": 0.0, "seeds": 1}
                continue
            rows = [
                eval_blocks_hw_v3(model, stress_blocks, HWFaultConfigV3(act_ber=ber, act_encoding=enc_key),
                                  batch_size=batch_size, dyn_seed=4000 + s, copy_cache=copy_cache)
                for s in range(min(3, n_seeds))
            ]
            enc_map[key] = _agg_seeds(rows)
            a = enc_map[key]
            print(f"  [Dyn A{ab} {enc_key:5s} BER={key:>7s}] AC={a['mean_bpb']:.4f} | buk={a['avg_buckets']}", flush=True)
        act_seu[enc_key] = enc_map
    out[f"dynamic_a{ab}_seu"] = act_seu

    # Dynamic Tied Hash SRAM Upsets
    sram_sweep = {}
    for ber in (0.0, 1e-3, 5e-3, 1e-2, 5e-2):
        key = f"{ber:.1e}" if ber > 0 else "0"
        if ber == 0.0:
            sram_sweep[key] = {**out["clean_stress_panel"], "std_bpb": 0.0, "std_ce_bpb": 0.0, "seeds": 1}
            continue
        rows = [
            eval_blocks_hw_v3(model, stress_blocks, HWFaultConfigV3(sram_ber=ber),
                              batch_size=batch_size, dyn_seed=5000 + s, copy_cache=copy_cache)
            for s in range(min(3, n_seeds))
        ]
        sram_sweep[key] = _agg_seeds(rows)
        print(f"  [Dyn HashSRAM BER={key:>7s}] AC={sram_sweep[key]['mean_bpb']:.4f}", flush=True)
    out["dynamic_hash_sram_seu"] = sram_sweep

    # Dynamic 4-Way LRU DirectByteCopy SRAM Upsets
    copy_sweep = {}
    for ber in (0.0, 1e-3, 5e-3, 1e-2, 5e-2):
        key = f"{ber:.1e}" if ber > 0 else "0"
        if ber == 0.0:
            copy_sweep[key] = {**out["clean_stress_panel"], "std_bpb": 0.0, "std_ce_bpb": 0.0, "seeds": 1}
            continue
        rows = [
            eval_blocks_hw_v3(model, stress_blocks, HWFaultConfigV3(copy_sram_ber=ber),
                              batch_size=batch_size, dyn_seed=5500 + s, copy_cache=copy_cache)
            for s in range(min(3, n_seeds))
        ]
        copy_sweep[key] = _agg_seeds(rows)
        print(f"  [Dyn CopySRAM BER={key:>7s}] AC={copy_sweep[key]['mean_bpb']:.4f}", flush=True)
    out["dynamic_copy_sram_seu"] = copy_sweep

    # Dynamic Propagating MinGRU State Upsets
    mg_sweep = {}
    for ber in (0.0, 1e-4, 1e-3, 5e-3, 1e-2):
        key = f"{ber:.1e}" if ber > 0 else "0"
        if ber == 0.0:
            mg_sweep[key] = {**out["clean_stress_panel"], "std_bpb": 0.0, "std_ce_bpb": 0.0, "seeds": 1}
            continue
        rows = [
            eval_blocks_hw_v3(model, stress_blocks, HWFaultConfigV3(mingru_ber=ber, act_encoding=f"gray{ab}", mingru_propagate=True),
                              batch_size=batch_size, dyn_seed=6000 + s, copy_cache=copy_cache)
            for s in range(min(3, n_seeds))
        ]
        mg_sweep[key] = _agg_seeds(rows)
        print(f"  [Dyn MinGRU(prop) BER={key:>7s}] AC={mg_sweep[key]['mean_bpb']:.4f}", flush=True)
    out["dynamic_mingru_seu"] = mg_sweep

    # Combined Realistic 0.45V Corner (comparing both Gray and SM wire encodings!)
    for enc in ("gray", "sm"):
        ek = f"{enc}{ab}"
        comb_rows = []
        for s in range(n_seeds):
            cfg = HWFaultConfigV3(
                gain_sigma=0.10, gain_mode="row", offset_sigma=0.03, p_stuck=0.005, static_seed=7000 + s,
                act_ber=1e-3, act_encoding=ek, sram_ber=5e-3, copy_sram_ber=5e-3,
                mingru_ber=1e-3, mingru_propagate=True,
            )
            comb_rows.append(
                eval_blocks_hw_v3(model, stress_blocks, cfg, chip=ChipDefectCacheV3(model, cfg),
                                  batch_size=batch_size, dyn_seed=7100 + s, copy_cache=copy_cache)
            )
        out[f"combined_045v_{ek}"] = _agg_seeds(comb_rows)
        c = out[f"combined_045v_{ek}"]
        print(f"  [Combined 0.45V ({ek})] AC={c['mean_bpb']:.4f} +/- {c['std_bpb']:.4f} | buk={c['avg_buckets']}", flush=True)

    out["elapsed_sec"] = round(time.perf_counter() - t0, 1)
    del model
    if device == "cuda":
        torch.cuda.empty_cache()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="", help="Optional fallback preset if ckpt lacks `cfg`")
    ap.add_argument("--ckpt", action="append", required=True, help="Either path or label=path (repeatable)")
    ap.add_argument("--n_seeds", type=int, default=5)
    ap.add_argument("--stress_blocks", type=int, default=4)
    ap.add_argument("--clean_blocks", type=int, default=16)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--skip_full_clean", action="store_true")
    ap.add_argument("--out", default=str(RESULTS_DIR / "hw_aware_v3_ep3_fault_sweep.json"))
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        tot_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        torch.cuda.set_per_process_memory_fraction(0.28 if tot_gb > 40 else 0.90)

    suites = get_suite_maps()
    stress_blocks = build_stress_panel(suites, n_blocks=args.stress_blocks)
    out_path = Path(args.out)
    data = json.loads(out_path.read_text()) if out_path.exists() else {"models": {}}

    for spec in args.ckpt:
        label, path = spec.split("=", 1) if "=" in spec else (Path(spec).stem, spec)
        res = evaluate_checkpoint_v3(
            label=label, ckpt_path=path, suites=suites, stress_blocks=stress_blocks,
            preset=args.preset, n_seeds=args.n_seeds, clean_blocks=args.clean_blocks,
            batch_size=args.batch_size, skip_full_clean=args.skip_full_clean, device=device,
        )
        data["models"][label] = res
        out_path.write_text(json.dumps(data, indent=2) + "\n")
        print(f"Saved [{label}] -> {out_path} ({res['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
