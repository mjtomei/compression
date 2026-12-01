#!/usr/bin/env python3
"""Render scannable Markdown comparison tables from `results/hw_aware_ep3_fault_sweep.json`."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from delta_ternary_bench import RESULTS_DIR


def fmt_delta(val: float, base: float) -> str:
    d = val - base
    return f"{val:.4f} ({d:+.4f})"


def render_report(data: dict) -> str:
    models = data.get("models", {})
    if not models:
        return "No models found in sweep JSON."
    names = list(models.keys())
    lines = ["# HashFormerV2 Epoch 3 Hardware-Aware & Fault-Tolerant Benchmark", ""]

    # 1. Clean 29-file 16-blk + Switching Energy Summary
    lines.append("## 1. Clean 1-Slot 4 KB AC Baseline & Switching Energy Proxies")
    lines.append("| Model | Sil-12 | Mod-7 | Orig-10 | Buckets | Reg TC5 | Reg Gray5 | Reg SM5 | Reg eq0% | Reg val0% | MatMul val0% |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for n in names:
        m = models[n]
        cl = m.get("clean_full_29file", {})
        s12 = f"{cl['silesia12']['mean_bpb']:.4f}" if "silesia12" in cl else "-"
        m7 = f"{cl['modern7']['mean_bpb']:.4f}" if "modern7" in cl else "-"
        o10 = f"{cl['orig10']['mean_bpb']:.4f}" if "orig10" in cl else "-"
        buk = f"{cl['silesia12']['avg_buckets']:.1f}" if "silesia12" in cl else f"{m['clean_stress_panel']['avg_buckets']:.1f}"
        es = m.get("switching_energy", {}).get("summary", {})
        lines.append(
            f"| {n} | {s12} | {m7} | {o10} | {buk} | "
            f"{es.get('weighted_reg_tc5', 0):.3f} | {es.get('weighted_reg_gray5', 0):.3f} | {es.get('weighted_reg_sm5', 0):.3f} | "
            f"{es.get('weighted_reg_eq0_pct', 0):.1f}% | {es.get('weighted_reg_val0_pct', 0):.1f}% | {es.get('matmul_inputs_val0_pct', 0):.1f}% |"
        )
    lines.append("")

    # Helper for 1D sweeps
    def add_sweep(title: str, key: str, pts: list[str], metric: str = "mean_bpb"):
        lines.append(f"## {title}")
        hdr = "| Model | " + " | ".join(pts) + " |"
        sep = "|---|" + "|".join(["---:"] * len(pts)) + "|"
        lines.append(hdr)
        lines.append(sep)
        for n in names:
            sw = models[n].get(key, {})
            base = models[n]["clean_stress_panel"][metric]
            cells = []
            for p in pts:
                if p not in sw:
                    cells.append("-")
                elif p in ("0", "0.00", "0.0000"):
                    cells.append(f"{sw[p][metric]:.4f}")
                else:
                    std_k = "std_bpb" if metric == "mean_bpb" else "std_ce_bpb"
                    st = sw[p].get(std_k, 0.0)
                    d = sw[p][metric] - base
                    if st > 0:
                        cells.append(f"{sw[p][metric]:.4f}±{st:.3f} ({d:+.3f})")
                    else:
                        cells.append(f"{sw[p][metric]:.4f} ({d:+.3f})")
            lines.append(f"| {n} | " + " | ".join(cells) + " |")
        lines.append("")

    add_sweep("2. Static Gain Mismatch (Per-Row, Multi-Seed AC bpb)", "static_gain_mismatch", ["0.00", "0.05", "0.10", "0.15", "0.20"])
    add_sweep("3. Static M4 StrongARM Comparator Offset (AC bpb)", "static_analog_offset", ["0.00", "0.02", "0.04", "0.06", "0.10"])
    add_sweep("4. Static Stuck-At Ternary Weight Faults (AC bpb)", "static_stuck_trits", ["0.0000", "0.0010", "0.0050", "0.0100", "0.0200", "0.0500"])

    # 5. Dynamic A5 SEU (TC5 vs Gray5 vs SM5)
    lines.append("## 5. Dynamic A5 SEU Bit-Flips: TC5 vs Gray5 vs SM5 (CE bpb / AC bpb)")
    pts = ["0", "1.0e-04", "5.0e-04", "1.0e-03", "3.0e-03", "1.0e-02"]
    lines.append("| Model / Enc | " + " | ".join(pts) + " |")
    lines.append("|---|" + "|".join(["---:"] * len(pts)) + "|")
    for n in names:
        a5 = models[n].get("dynamic_a5_seu", {})
        base = models[n]["clean_stress_panel"]["mean_bpb"]
        for enc in ("tc5", "gray5", "sm5"):
            if enc not in a5:
                continue
            cells = []
            for p in pts:
                e = a5[enc].get(p)
                if e is None:
                    cells.append("-")
                elif p == "0":
                    cells.append(f"{e['mean_bpb']:.4f}")
                else:
                    cells.append(f"{e['mean_bpb']:.4f} ({e['mean_bpb']-base:+.3f})")
            lines.append(f"| {n} ({enc.upper()}) | " + " | ".join(cells) + " |")
    lines.append("")

    add_sweep("6. Dynamic 16-bit Hash SRAM Upsets (AC bpb)", "dynamic_hash_sram_seu", ["0", "1.0e-03", "5.0e-03", "1.0e-02", "5.0e-02"])
    add_sweep("7. Dynamic Propagating MinGRU State Upsets (Gray5, AC bpb)", "dynamic_mingru_seu", ["0", "1.0e-04", "1.0e-03", "5.0e-03", "1.0e-02"])

    # 8. Combined 0.45V Corner
    lines.append("## 8. Combined Near-Threshold 0.45V Chip Corner (Gain 10% + Off 3% + Stuck 0.5% + A5 1e-3 + SRAM 5e-3 + MinGRU 1e-3)")
    lines.append("| Model | Clean Panel | Combined 0.45V AC bpb | Delta | Combined CE bpb | Buckets/512 |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for n in names:
        cl = models[n]["clean_stress_panel"]["mean_bpb"]
        c = models[n].get("combined_near_threshold_corner", {})
        if c:
            lines.append(
                f"| {n} | {cl:.4f} | {c['mean_bpb']:.4f} ± {c['std_bpb']:.4f} | {c['mean_bpb']-cl:+.4f} | "
                f"{c['mean_ce_bpb']:.4f} | {c['avg_buckets']:.1f} |"
            )
    lines.append("")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", default=str(RESULTS_DIR / "hw_aware_ep3_fault_sweep.json"))
    args = ap.parse_args()
    data = json.loads(Path(args.inp).read_text())
    print(render_report(data))


if __name__ == "__main__":
    main()
