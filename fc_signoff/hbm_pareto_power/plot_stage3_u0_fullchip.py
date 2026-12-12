#!/usr/bin/env python3
"""Generate publication-grade FINAL #1 U0 32-PC 1.024 TB/s Full-Chip SDF-VCD Power Rollup Figure."""
import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE = "/home/matt/compression/fc_signoff/hbm_pareto_power"
JSON_PATH = "/home/matt/compression/results/stage3_u0_fullchip_sdf_vcd_power.json"

plt.rcParams.update({
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "legend.fontsize": 8.0,
    "figure.dpi": 170,
    "axes.grid": True,
    "grid.alpha": 0.25,
})

SC_ORDER = [
    ("gpu_adamw_active",     "GPU AdamW\n(Active)"),
    ("gpu_gemv_bf16_active", "GPU GEMV\n(Active)"),
    ("cpu_duckdb_active",    "CPU DuckDB\n(Active)"),
    ("cpu_gapbs_bfs_active", "CPU BFS\n(Active)"),
    ("mode00_passthrough",   "Pass-Through\n(Mode 00)"),
    ("synth_a25_baseline",   "Synth α=0.25\n(SDF-VCD)"),
]


def main():
    d = json.load(open(JSON_PATH))
    fc70 = d["fullchip_32pc_1tbs_rollup"]["070v_2p00ghz"]["scenarios"]
    fc50 = d["fullchip_32pc_1tbs_rollup"]["050v_0p489ghz"]["scenarios"]
    ref = d["opensta_p49_vectorless_ref"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.6))
    x = np.arange(len(SC_ORDER))
    w = 0.20

    # Left: 0.70V @ 2.00 GHz (1.024 TB/s peak) — SLVT 55C, SLVT 90C, LVT 55C, LVT 90C vs OpenSTA 35.50 W
    corners = [
        ("SLVT_55C", "SLVT 55°C", "#fc8d59", -0.30),
        ("SLVT_90C", "SLVT 90°C", "#b30000", -0.10),
        ("LVT_55C",  "LVT 55°C",  "#6baed6",  0.10),
        ("LVT_90C",  "LVT 90°C",  "#08519c",  0.30),
    ]
    for ck, lbl, col, dx in corners:
        dyn = [fc70[sc][ck]["p_dyn_w"] for sc, _ in SC_ORDER]
        lk  = [fc70[sc][ck]["p_leak_w"] for sc, _ in SC_ORDER]
        ax1.bar(x + dx, dyn, width=w, color=col, alpha=0.88, label=f"{lbl} (Dyn)")
        ax1.bar(x + dx, lk, width=w, bottom=dyn, color=col, alpha=0.38, hatch="///", edgecolor=col)
    ax1.axhline(ref["opensta_a25_070v_2p0ghz_w"], color="#252525", ls="--", lw=1.6,
                label=f"%49 OpenSTA α=0.25 ({ref['opensta_a25_070v_2p0ghz_w']:.2f} W / {ref['opensta_a25_070v_2p0ghz_pj_b']:.2f} pJ/b)")
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in SC_ORDER], fontsize=8.3)
    ax1.set_ylabel("Full-Chip 32-PC Power (W)")
    ax1.set_title("0.70V @ 2.00 GHz (1.024 TB/s Shoreline, 20.935 mm²)")
    ax1.set_ylim(0, 50)
    ax1.legend(ncol=2, loc="upper right", fontsize=7.6)

    # Annotate Pass-Through & GPU active pJ/b
    pt90 = fc70["mode00_passthrough"]["SLVT_90C"]["p_tot_w"]
    ptl90 = fc70["mode00_passthrough"]["LVT_90C"]["p_tot_w"]
    ax1.annotate(f"PT Mode 00:\nSLVT 90°C={pt90:.2f}W\nLVT  90°C={ptl90:.2f}W",
                 xy=(4, pt90 + 0.8), xytext=(3.35, 16.5),
                 arrowprops=dict(arrowstyle="->", color="#333333"),
                 fontsize=7.8, fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.3", fc="#fff7bc", ec="#d95f0e"))

    # Right: 0.50V @ 0.489 GHz (Near-Threshold HBM4 Base Die) vs OpenSTA 7.53 W
    for ck, lbl, col, dx in corners:
        dyn = [fc50[sc][ck]["p_dyn_w"] for sc, _ in SC_ORDER]
        lk  = [fc50[sc][ck]["p_leak_w"] for sc, _ in SC_ORDER]
        ax2.bar(x + dx, dyn, width=w, color=col, alpha=0.88, label=f"{lbl} (Dyn)")
        ax2.bar(x + dx, lk, width=w, bottom=dyn, color=col, alpha=0.38, hatch="///", edgecolor=col)
    ax2.axhline(ref["opensta_a25_050v_0p489ghz_w"], color="#252525", ls="--", lw=1.6,
                label=f"%49 OpenSTA α=0.25 ({ref['opensta_a25_050v_0p489ghz_w']:.2f} W / {ref['opensta_a25_050v_0p489ghz_pj_b']:.2f} pJ/b)")
    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for _, lbl in SC_ORDER], fontsize=8.3)
    ax2.set_ylabel("Full-Chip 32-PC Power (W)")
    ax2.set_title("0.50V @ 0.489 GHz (HBM4 Base Die Near-Threshold, 250 GB/s)")
    ax2.set_ylim(0, 8.6)
    ax2.legend(ncol=2, loc="upper right", fontsize=7.6)

    g50_s90 = fc50["gpu_adamw_active"]["SLVT_90C"]
    g50_l90 = fc50["gpu_adamw_active"]["LVT_90C"]
    ax2.text(0.02, 0.72,
             f"Real BSIM4 SRAMs + Real Traces:\n"
             f"GPU Active @ 90°C: SLVT={g50_s90['p_tot_w']:.2f}W ({g50_s90['pj_per_bit']:.2f} pJ/b)\n"
             f"LVT={g50_l90['p_tot_w']:.2f}W ({g50_l90['pj_per_bit']:.2f} pJ/b, leak={g50_l90['p_leak_w']:.2f}W vs {g50_s90['p_leak_w']:.2f}W)\n"
             f"34–44% BELOW OpenSTA α=0.25 (7.53 W)!",
             transform=ax2.transAxes, fontsize=7.8, fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.3", fc="#e5f5e0", ec="#238b45", alpha=0.95))

    fig.suptitle("FINAL #1 U0 (hbm3e_u0_1tbs_cap_bw, 32-PC, 3,712 Hardened Macros, 28,285 pF) — 4-Level Hierarchical SDF-VCD Full-Chip Power Rollup",
                 fontsize=11.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    out = os.path.join(BASE, "fig_stage3_u0_fullchip_32pc_rollup.png")
    fig.savefig(out, dpi=170, bbox_inches="tight")
    plt.close(fig)
    print("[PLOT]", out)


if __name__ == "__main__":
    main()
