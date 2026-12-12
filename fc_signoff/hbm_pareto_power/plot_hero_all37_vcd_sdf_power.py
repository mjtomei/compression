#!/usr/bin/env python3
"""
4-Panel Publication-Grade Figure for ALL-37-App (21 CPU + 16 GPU) x 4-Hero x ALL-5-Codec
Real 3D-.spef VCD+SDF Average & Peak-Cycle Power, 50ps di/dt, and Glitch Signoff.
Output: /home/matt/compression/fc_signoff/fig_hero_all37_vcd_sdf_power.png
"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path("/home/matt/compression")
IN_JSON = ROOT / "results/hero_all37_apps_vcd_sdf_power.json"
OUT_PNG = ROOT / "fc_signoff/fig_hero_all37_vcd_sdf_power.png"


def main():
    d = json.loads(IN_JSON.read_text())
    heroes = d["heroes"]

    plt.rcParams.update({
        "font.size": 8.5,
        "axes.titlesize": 10.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.2,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.5,
    })

    fig, axes = plt.subplots(2, 2, figsize=(17.5, 11.5), dpi=180)
    fig.suptitle(
        "ALL-37-App (21 CPU + 16 GPU) Real 3D-.spef VCD+SDF Average & Peak-Cycle Power — 4 Hero Architectures x All 5 Codecs (3nm LVT 90°C, 0.50V)",
        fontsize=12.5, fontweight="bold", y=0.985,
    )

    # ── Panel A: All 21 CPU Apps — Hero 3 DDR5 IOD (D2 @ 0.50V) & Hero 4 CXL 3.0 (D3 @ 0.50V) ──
    ax = axes[0, 0]
    h3_d2 = heroes["HERO_3_CPU_DDR5_IOD_256GBs"]["by_vdd"]["0.50V"]["D2"]["per_app"]
    h4_d3 = heroes["HERO_4_CXL3_AIC_128GBs"]["by_vdd"]["0.50V"]["D3"]["per_app"]
    cpu_sorted = sorted(h3_d2.keys(), key=lambda a: h3_d2[a]["lvt_90c"]["p_avg_3nm_w"], reverse=True)
    x = np.arange(len(cpu_sorted))
    w = 0.28
    h3_avg = [h3_d2[a]["lvt_90c"]["p_avg_3nm_w"] for a in cpu_sorted]
    h3_pk  = [h3_d2[a]["lvt_90c"]["p_peak_cyc_3nm_w"] for a in cpu_sorted]
    h4_avg = [h4_d3[a]["lvt_90c"]["p_avg_3nm_w"] for a in cpu_sorted]
    h4_pk  = [h4_d3[a]["lvt_90c"]["p_peak_cyc_3nm_w"] for a in cpu_sorted]

    ax.bar(x - w / 2, h3_avg, w, label="Hero 3 DDR5 D2 Avg (3nm)", color="#1f77b4")
    ax.bar(x + w / 2, h4_avg, w, label="Hero 4 CXL D3 Avg (3nm)", color="#ff7f0e")
    ax.scatter(x - w / 2, h3_pk, s=22, marker="^", color="#0b3c6d", zorder=5, label="Hero 3 D2 Peak-Cycle Burst")
    ax.scatter(x + w / 2, h4_pk, s=22, marker="D", color="#a63603", zorder=5, label="Hero 4 D3 Peak-Cycle Burst")
    ax.set_xticks(x)
    ax.set_xticklabels(cpu_sorted, rotation=45, ha="right", fontsize=6.8)
    ax.set_ylim(0, 69)
    ax.set_ylabel("3nm Chip Power (W, LVT 90°C)")
    ax.set_title("A. All 21 CPU Apps: Avg (Per-Lane ICG) vs Peak-Cycle Power (0.50V)")
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    ax.legend(loc="upper center", ncol=2, frameon=True)

    # ── Panel B: All 16 GPU Kernels — Hero 1 R1 Base Die (U0) & Hero 2 R2 UCIe-A IOD (U0) ──
    ax = axes[0, 1]
    h1_u0 = heroes["HERO_1_GPU_R1_BASEDIE_1000GBs"]["by_vdd"]["0.50V"]["U0"]["per_app"]
    h2_u0 = heroes["HERO_2_GPU_R2_UCIE_IOD_1500GBs"]["by_vdd"]["0.50V"]["U0"]["per_app"]
    gpu_sorted = sorted(h1_u0.keys(), key=lambda a: (h1_u0[a]["lvt_90c"]["p_avg_3nm_w"], h2_u0[a]["lvt_90c"]["p_peak_cyc_3nm_w"]), reverse=True)
    xg = np.arange(len(gpu_sorted))
    h1_avg = [h1_u0[a]["lvt_90c"]["p_avg_3nm_w"] for a in gpu_sorted]
    h1_pk  = [h1_u0[a]["lvt_90c"]["p_peak_cyc_3nm_w"] for a in gpu_sorted]
    h2_avg = [h2_u0[a]["lvt_90c"]["p_avg_3nm_w"] for a in gpu_sorted]
    h2_pk  = [h2_u0[a]["lvt_90c"]["p_peak_cyc_3nm_w"] for a in gpu_sorted]

    ax.bar(xg - w / 2, h1_avg, w, label="Hero 1 R1 U0 1.0TB/s Avg", color="#2ca02c")
    ax.bar(xg + w / 2, h2_avg, w, label="Hero 2 R2 U0 1.5TB/s Avg", color="#9467bd")
    ax.scatter(xg - w / 2, h1_pk, s=24, marker="^", color="#0e5a0e", zorder=5, label="Hero 1 R1 Peak-Cycle")
    ax.scatter(xg + w / 2, h2_pk, s=24, marker="D", color="#4b2170", zorder=5, label="Hero 2 R2 Peak-Cycle")
    ax.axhline(15.0, color="#2ca02c", linestyle=":", linewidth=1.2, label="Hero 1 Thermal Cap (15 W)")
    ax.set_xticks(xg)
    ax.set_xticklabels([a.replace("__", "\n") for a in gpu_sorted], rotation=48, ha="right", fontsize=6.5)
    ax.set_ylabel("3nm Stack Power (W, LVT 90°C)")
    ax.set_title("B. All 16 GPU Kernels: R1 (1.0TB/s) & R2 (1.5TB/s) U0 Avg vs Peak (0.50V)")
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    ax.legend(loc="upper right", ncol=2, frameon=True)

    # ── Panel C: ALL-5-Codec x 4-Hero Thermal Opening Heatmap (Worst-Case App Avg W / Budget) ──
    ax = axes[1, 0]
    row_specs = [
        ("HERO_1_GPU_R1_BASEDIE_1000GBs", "0.50V", "Hero 1 GPU R1 1.0TB/s @0.50V (<=15W)"),
        ("HERO_1_GPU_R1_BASEDIE_1000GBs", "0.55V", "Hero 1 GPU R1 1.0TB/s @0.55V (<=15W)"),
        ("HERO_2_GPU_R2_UCIE_IOD_1500GBs", "0.50V", "Hero 2 GPU R2 1.5TB/s @0.50V (<=40W)"),
        ("HERO_2_GPU_R2_UCIE_IOD_1500GBs", "0.55V", "Hero 2 GPU R2 1.5TB/s @0.55V (<=40W)"),
        ("HERO_3_CPU_DDR5_IOD_256GBs",    "0.50V", "Hero 3 CPU DDR5 256GB/s @0.50V (<=35W)"),
        ("HERO_3_CPU_DDR5_IOD_256GBs",    "0.70V", "Hero 3 CPU DDR5 256GB/s @0.70V (<=35W)"),
        ("HERO_4_CXL3_AIC_128GBs",        "0.50V", "Hero 4 CXL 3.0 128GB/s @0.50V (<=150W)"),
    ]
    codecs = ["U0", "D1", "D2", "D3", "D5"]
    mat_ratio = np.zeros((len(row_specs), len(codecs)))
    annots = []
    for i, (hid, vdd, _) in enumerate(row_specs):
        row_a = []
        for j, c in enumerate(codecs):
            s = heroes[hid]["by_vdd"][vdd][c]["summary"]
            wc = s["worst_case_avg_3nm_w"]
            bud = s["thermal_budget_3nm_w"]
            area = s["area_3nm_mm2"]
            ratio = wc / bud
            mat_ratio[i, j] = min(2.0, ratio)
            tag = "OPEN" if s["passes_worst_app_avg_thermal_budget"] else "OVER"
            row_a.append(f"{wc:.1f}W\n({area:.0f}mm²)\n{tag}")
        annots.append(row_a)

    im = ax.imshow(mat_ratio, cmap="RdYlGn_r", vmin=0.0, vmax=1.5, aspect="auto")
    ax.set_xticks(np.arange(len(codecs)))
    ax.set_xticklabels(codecs, fontsize=9, fontweight="bold")
    ax.set_yticks(np.arange(len(row_specs)))
    ax.set_yticklabels([r[2] for r in row_specs], fontsize=7.5)
    for i in range(len(row_specs)):
        for j in range(len(codecs)):
            txt_c = "white" if mat_ratio[i, j] > 1.15 else "black"
            ax.text(j, i, annots[i][j], ha="center", va="center", fontsize=6.8, color=txt_c, fontweight="bold")
    cbar = fig.colorbar(im, ax=ax, fraction=0.038, pad=0.02)
    cbar.set_label("Worst-Case App Avg Power / Thermal Budget", fontsize=7.5)
    ax.set_title("C. Right-Sizing Thermal Opening Matrix: All 5 Codecs x 4 Heroes (3nm)")

    # ── Panel D: Per-App Live Neural VCD Switching Factor vs Live .sdf Glitch % Across ALL 37 Apps ──
    ax = axes[1, 1]
    u0_cpu = heroes["HERO_3_CPU_DDR5_IOD_256GBs"]["by_vdd"]["0.50V"]["D2"]["per_app"]
    u0_gpu = heroes["HERO_1_GPU_R1_BASEDIE_1000GBs"]["by_vdd"]["0.50V"]["U0"]["per_app"]

    c_gl = [v["neural_diff_glitch_pct"] for v in u0_cpu.values()]
    c_rel = [v["neural_vcd_rel_factor"] for v in u0_cpu.values()]
    c_sz = [v["neural_papr_lvt"] * 60 for v in u0_cpu.values()]

    g_gl = [v["neural_diff_glitch_pct"] for v in u0_gpu.values()]
    g_rel = [v["neural_vcd_rel_factor"] for v in u0_gpu.values()]
    g_sz = [v["neural_papr_lvt"] * 60 for v in u0_gpu.values()]

    ax.scatter(c_gl, c_rel, s=c_sz, c="#1f77b4", alpha=0.82, edgecolors="k", linewidths=0.5, label="21 CPU Apps (D2 @ 0.50V, 28.5 A/ns/PC active)")
    ax.scatter(g_gl, g_rel, s=g_sz, c="#d62728", alpha=0.85, marker="s", edgecolors="k", linewidths=0.5, label="16 GPU Kernels (U0 @ 0.50V, 7.05 A/ns/PC active)")
    ax.axhline(1.0, color="gray", linestyle="--", linewidth=1.0, alpha=0.7)

    offsets = {
        "media_img_proc": (-52, -12),
        "runtime_py_gc_heap": (-62, -10),
        "npb_cg": (6, 4),
        "gapbs_cc": (6, -10),
        "llm_fp32_infer": (-58, -12),
        "sm90__gpu_bfs_pr": (6, -4),
        "sm90__gemv_bf16": (-56, 6),
        "sm90__sdpa_kv_decode": (-62, 6),
    }
    for app, v in list(u0_cpu.items()) + list(u0_gpu.items()):
        if app in offsets:
            ax.annotate(
                app.replace("sm90__", "sm90:").replace("nvbit__", "nvb:"),
                (v["neural_diff_glitch_pct"], v["neural_vcd_rel_factor"]),
                textcoords="offset points", xytext=offsets[app], fontsize=6.8,
                arrowprops=dict(arrowstyle="-", color="gray", lw=0.6),
            )

    ax.set_xlim(3.12, 3.88)
    ax.set_ylim(0.68, 1.24)
    ax.set_xlabel("Live 3D-.spef Neural Macro Differential Glitch (% of Active Dynamic Energy)")
    ax.set_ylabel("Per-App Real-Page Dynamic Switching Factor (vs GPU Ref)")
    ax.set_title("D. Live .sdf Switching Spread & Glitch Across All 37 Real Apps (size ∝ PAPR)")
    ax.grid(True, alpha=0.3, linestyle="--")
    ax.legend(loc="lower left", frameon=True)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(OUT_PNG, dpi=180)
    print(f"[DONE] Saved 4-panel figure -> {OUT_PNG}")


if __name__ == "__main__":
    main()
