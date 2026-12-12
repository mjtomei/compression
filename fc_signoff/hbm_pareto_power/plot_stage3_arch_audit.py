#!/usr/bin/env python3
"""Generate publication-grade Stage-3 Arch-Driven SDF-VCD Power Audit figures."""
import csv
import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE = "/home/matt/compression/fc_signoff/hbm_pareto_power"
JSON_PATH = "/home/matt/compression/results/stage3_arch_vcd_power_audit.json"

plt.rcParams.update({
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "legend.fontsize": 8.2,
    "figure.dpi": 160,
    "axes.grid": True,
    "grid.alpha": 0.25,
})

WL_LABELS = {
    "gpu_gemv_bf16": "GPU GEMV\n(BF16)",
    "gpu_sdpa_kv":   "GPU SDPA\n(KV Cache)",
    "gpu_adamw":     "GPU AdamW\n(zsmalloc)",
    "gpu_spmv":      "GPU SpMV\n(97% MTC)",
    "gpu_mode00_pt": "GPU PT\n(Mode 00)",
    "cpu_gapbs_bfs": "CPU GAPBS\n(BFS)",
    "cpu_duckdb":    "CPU DuckDB\n(OLAP)",
    "cpu_mode00_pt": "CPU PT\n(Mode 00)",
}


def load_cycle_csv(path):
    t_ns, p_tot, p_clk, p_macro, p_leak = [], [], [], [], []
    with open(path) as f:
        for row in csv.DictReader(f):
            t_ns.append(float(row["t_ns"]))
            p_tot.append(float(row["p_tot_mw"]))
            # convert pJ/cyc to mW using cycle duration
            p_clk.append(float(row["e_int_clk_pj"]) + float(row["e_sw_clk_pj"]))
            p_leak.append(float(row["e_leak_pj"]))
    return np.array(t_ns), np.array(p_tot)


def plot_fig1_waveforms(d):
    fig, axes = plt.subplots(2, 3, figsize=(14.5, 7.0), sharey=True)
    panels = [
        ("gpu_adamw",     "GPU AdamW (82% Buf-SRAM CE, 1.6% Idle)"),
        ("gpu_spmv",      "GPU SpMV (97% MTC, 15.4% Idle Bubbles)"),
        ("gpu_gemv_bf16", "GPU GEMV BF16 (Dense Streaming)"),
        ("cpu_duckdb",    "CPU DuckDB OLAP (73% Buf-SRAM CE)"),
        ("cpu_gapbs_bfs", "CPU GAPBS BFS (44.1% Idle Bubbles!)"),
        ("cpu_mode00_pt", "CPU Pass-Through Mode 00 (38.2% Idle)"),
    ]
    for ax, (wl, title) in zip(axes.flat, panels):
        rs = d["runs"][f"arch_driven__{wl}__070v_SLVT_90C"]
        rl = d["runs"][f"arch_driven__{wl}__070v_LVT_90C"]
        t_s, p_s = load_cycle_csv(rs["cycles_csv"])
        t_l, p_l = load_cycle_csv(rl["cycles_csv"])
        t_s = (t_s - t_s[0]) * 1e-3  # us
        t_l = (t_l - t_l[0]) * 1e-3
        # Smooth rolling 5-cycle trace + raw envelope
        ax.plot(t_s, p_s, color="#d62728", alpha=0.35, lw=0.6)
        k = 7
        sm_s = np.convolve(p_s, np.ones(k)/k, mode="valid")
        sm_l = np.convolve(p_l, np.ones(k)/k, mode="valid")
        ax.plot(t_s[:len(sm_s)], sm_s, color="#b2182b", lw=1.4, label=f"SLVT 90°C (avg {rs['p_tot_mw']:.2f} mW)")
        ax.plot(t_l[:len(sm_l)], sm_l, color="#2166ac", lw=1.4, label=f"LVT  90°C (avg {rl['p_tot_mw']:.2f} mW)")
        ax.axhline(rs["p_clk_mw"], color="#636363", ls="--", lw=1.0, label=f"Ungated Clk Tree ({rs['p_clk_mw']:.2f} mW)")
        ax.set_title(title, fontsize=9.5)
        ax.set_xlabel("Time (µs)")
        ax.set_ylim(5.5, 16.5)
        ax.legend(loc="upper right", framealpha=0.88, fontsize=7.5)
        ax.text(0.02, 0.05, f"Peak={rs['p_peak_cyc_mw']:.2f} mW | PAPR={rs['papr']:.2f}× | di/dt={rs['peak_didt_ma_per_ns']:.0f} mA/ns",
                transform=ax.transAxes, fontsize=7.6, bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#cccccc", alpha=0.9))
    axes[0, 0].set_ylabel("Sub-Controller + SRAM Power (mW)")
    axes[1, 0].set_ylabel("Sub-Controller + SRAM Power (mW)")
    fig.suptitle("Stage-3 Real Arch-Driven SDF-VCD P(t) Waveforms — FINAL K=32 zsmalloc Controller + BSIM4 SRAMs (0.70V @ 1.20 GHz, 90°C)",
                 fontsize=12, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out = os.path.join(BASE, "fig_stage3_arch_pt_waveforms.png")
    fig.savefig(out, dpi=170)
    plt.close(fig)
    print("[PLOT]", out)


def plot_fig2_thermal_vt(d):
    wls = d["arch_driven_workloads"]
    x = np.arange(len(wls))
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13.5, 8.2))

    # Top panel: 0.70V @ 1.20 GHz (SLVT 55C, SLVT 90C, LVT 55C, LVT 90C)
    corners_70 = [
        ("070v_SLVT_55C", "SLVT 55°C", "#fc8d59", -0.30),
        ("070v_SLVT_90C", "SLVT 90°C", "#b30000", -0.10),
        ("070v_LVT_55C",  "LVT 55°C",  "#6baed6",  0.10),
        ("070v_LVT_90C",  "LVT 90°C",  "#08519c",  0.30),
    ]
    w = 0.19
    for ck, lbl, col, dx in corners_70:
        dyn = [d["runs"][f"arch_driven__{wl}__{ck}"]["p_dyn_mw"] for wl in wls]
        lk  = [d["runs"][f"arch_driven__{wl}__{ck}"]["p_leak_mw"] for wl in wls]
        ax1.bar(x + dx, dyn, width=w, color=col, alpha=0.88, label=f"{lbl} (Dyn)")
        ax1.bar(x + dx, lk, width=w, bottom=dyn, color=col, alpha=0.40, hatch="///", edgecolor=col)
    ax1.set_xticks(x)
    ax1.set_xticklabels([WL_LABELS[wl] for wl in wls])
    ax1.set_ylabel("Per-Sub-Controller Power (mW)")
    ax1.set_title("0.70V @ 1.20 GHz — Dynamic (solid) + Thermal Leakage (hatched): 55°C Nominal vs 90°C Stacked HBM4 Junction (SLVT vs LVT)")
    ax1.set_ylim(0, 13.5)
    ax1.legend(ncol=4, loc="upper right")
    ax1.text(0.01, 0.90, "90°C SLVT leak = 2.30 mW (20–23% of total) -> LVT cuts leak 6.2× to 0.37 mW (-23% to -27% total power!)",
             transform=ax1.transAxes, fontsize=8.5, fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.3", fc="#fff7bc", ec="#d95f0e", alpha=0.95))

    # Bottom panel: 0.50V @ 0.342 GHz (SLVT 55C, SLVT 90C, LVT 55C, LVT 90C)
    corners_50 = [
        ("050v_SLVT_55C", "SLVT 55°C", "#fc8d59", -0.30),
        ("050v_SLVT_90C", "SLVT 90°C", "#b30000", -0.10),
        ("050v_LVT_55C",  "LVT 55°C",  "#6baed6",  0.10),
        ("050v_LVT_90C",  "LVT 90°C",  "#08519c",  0.30),
    ]
    for ck, lbl, col, dx in corners_50:
        dyn = [d["runs"][f"arch_driven__{wl}__{ck}"]["p_dyn_mw"] for wl in wls]
        lk  = [d["runs"][f"arch_driven__{wl}__{ck}"]["p_leak_mw"] for wl in wls]
        ax2.bar(x + dx, dyn, width=w, color=col, alpha=0.88, label=f"{lbl} (Dyn)")
        ax2.bar(x + dx, lk, width=w, bottom=dyn, color=col, alpha=0.40, hatch="///", edgecolor=col)
    ax2.set_xticks(x)
    ax2.set_xticklabels([WL_LABELS[wl] for wl in wls])
    ax2.set_ylabel("Per-Sub-Controller Power (mW)")
    ax2.set_title("0.50V @ 0.342 GHz (Near-Threshold HBM4 Base Die) — 55°C vs 90°C (SLVT vs LVT, LVT Closes Timing w/ +787 ps WNS!)")
    ax2.set_ylim(0, 2.75)
    ax2.legend(ncol=4, loc="upper right")
    ax2.text(0.01, 0.88, "0.50V 90°C: SLVT leak = 36–40% of total (2.09 mW avg) -> LVT cuts total power 35–40% (1.30 mW avg, 32-PC = 41.6 mW!)",
             transform=ax2.transAxes, fontsize=8.5, fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.3", fc="#e5f5e0", ec="#238b45", alpha=0.95))

    fig.tight_layout()
    out = os.path.join(BASE, "fig_stage3_thermal_vt_leakage_55c_90c.png")
    fig.savefig(out, dpi=170)
    plt.close(fig)
    print("[PLOT]", out)


def plot_fig3_glitch_idle_didt(d):
    wls = d["arch_driven_workloads"]
    x = np.arange(len(wls))
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.5, 4.8))

    # Panel A: True Idle-Bubble % vs Idle-Bubble Clock-Tree Burn %
    idle_pct = [d["runs"][f"arch_driven__{wl}__070v_SLVT_90C"]["telemetry"]["true_idle_bubble_pct"] for wl in wls]
    clk_burn = [d["runs"][f"arch_driven__{wl}__070v_SLVT_90C"]["idle_bubble_analysis"]["idle_bubble_clk_burn_pct_of_total"] for wl in wls]
    ax1.bar(x - 0.18, idle_pct, width=0.35, color="#756bb1", label="True Idle-Bubble Cycles (%)")
    ax1.bar(x + 0.18, clk_burn, width=0.35, color="#e6550d", label="Idle-Bubble Clk-Tree Burn (% E_tot)")
    ax1.set_xticks(x)
    ax1.set_xticklabels([WL_LABELS[wl] for wl in wls], fontsize=7.8)
    ax1.set_ylabel("Percentage (%)")
    ax1.set_title("(a) Idle Bubbles & Ungated Clk-Tree Burn")
    ax1.legend(loc="upper left", fontsize=7.8)

    # Panel B: Exact .sdf Intra-Cycle Glitch % of Non-Clock Logic Switching
    g70 = [d["runs"][f"arch_driven__{wl}__070v_SLVT_90C"]["glitch_intra_pct_of_nonclk_logic"] for wl in wls]
    g50 = [d["runs"][f"arch_driven__{wl}__050v_SLVT_90C"]["glitch_intra_pct_of_nonclk_logic"] for wl in wls]
    ax2.bar(x - 0.18, g70, width=0.35, color="#d95f02", label="0.70V @ 1.20 GHz (.sdf)")
    ax2.bar(x + 0.18, g50, width=0.35, color="#1b9e77", label="0.50V @ 0.342 GHz (.sdf)")
    ax2.set_xticks(x)
    ax2.set_xticklabels([WL_LABELS[wl] for wl in wls], fontsize=7.8)
    ax2.set_ylabel("Glitch % of Non-Clock Logic Switching")
    ax2.set_title("(b) Exact .sdf Intra-Cycle Glitch Share")
    ax2.legend(loc="upper left", fontsize=7.8)

    # Panel C: Per-Cycle PAPR & Sub-Cycle 50ps Peak di/dt
    didt70 = [d["runs"][f"arch_driven__{wl}__070v_SLVT_90C"]["peak_didt_ma_per_ns"] for wl in wls]
    didt50 = [d["runs"][f"arch_driven__{wl}__050v_SLVT_90C"]["peak_didt_ma_per_ns"] for wl in wls]
    papr70 = [d["runs"][f"arch_driven__{wl}__070v_SLVT_90C"]["papr"] for wl in wls]
    ax3.bar(x - 0.18, didt70, width=0.35, color="#de2d26", alpha=0.85, label="Peak di/dt 0.70V (mA/ns)")
    ax3.bar(x + 0.18, didt50, width=0.35, color="#3182bd", alpha=0.85, label="Peak di/dt 0.50V (mA/ns)")
    ax3.set_xticks(x)
    ax3.set_xticklabels([WL_LABELS[wl] for wl in wls], fontsize=7.8)
    ax3.set_ylabel("Peak 50 ps di/dt (mA/ns)")
    ax3.set_ylim(0, 2250)
    ax3_r = ax3.twinx()
    ax3_r.plot(x, papr70, "ko-", lw=1.5, ms=4.5, label="Cycle PAPR (0.70V)")
    ax3_r.set_ylabel("Per-Cycle PAPR (Peak/Avg)")
    ax3_r.set_ylim(1.0, 1.8)
    ax3_r.grid(False)
    ax3.set_title("(c) Sub-Cycle Peak di/dt & Cycle PAPR")
    lines1, labels1 = ax3.get_legend_handles_labels()
    lines2, labels2 = ax3_r.get_legend_handles_labels()
    ax3.legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=7.3)

    fig.suptitle("Stage-3 Real Arch-Driven Silicon Power Audit: Idle-Bubble Burn, .sdf Glitches, and Sub-Cycle di/dt (FINAL K=32 zsmalloc Ctrl)",
                 fontsize=11.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    out = os.path.join(BASE, "fig_stage3_glitch_didt_idle_burn.png")
    fig.savefig(out, dpi=170, bbox_inches="tight")
    plt.close(fig)
    print("[PLOT]", out)


def main():
    d = json.load(open(JSON_PATH))
    plot_fig1_waveforms(d)
    plot_fig2_thermal_vt(d)
    plot_fig3_glitch_idle_didt(d)


if __name__ == "__main__":
    main()
