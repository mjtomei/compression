#!/usr/bin/env python3
"""Generate publication-grade Stage-3 CPU DRAM-Cache SDF-VCD Power Audit Figure."""
import csv
import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE = "/home/matt/compression/fc_signoff/hbm_pareto_power"
JSON_PATH = "/home/matt/compression/results/stage3_dramcache_vcd_power_audit.json"

plt.rcParams.update({
    "font.size": 9.2,
    "axes.titlesize": 10.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.2,
    "legend.fontsize": 7.8,
    "figure.dpi": 170,
    "axes.grid": True,
    "grid.alpha": 0.25,
})

LABELS = {
    "win1_ddr5_2x_gapbs_pr_q4_active":       "Win1: DDR5 2x\nGAPBS PR (Q4 Active)",
    "win2_cxl3_2x_gapbs_bfs_sparse_mbpf":    "Win2: CXL3 2x\nGAPBS BFS (MBPF)",
    "win3_ddr5_3x_crypto_aes_mode00_1w64":   "Win3: DDR5 3x\nAES Mode 00 (1w64)",
    "win4_dynamic_switch_q4_to_1w64_drain":  "Win4: Dynamic Switch\nQ4→1w64 + Drain",
}


def load_cyc(path):
    t, p = [], []
    with open(path) as f:
        for row in csv.DictReader(f):
            t.append(float(row["t_ns"]))
            p.append(float(row["p_tot_mw"]))
    t = np.array(t)
    return (t - t[0]) * 1e-3, np.array(p)


def main():
    d = json.load(open(JSON_PATH))
    wls = d["windows"]

    fig = plt.figure(figsize=(15.5, 9.0))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.1, 1.0], hspace=0.35, wspace=0.28)

    # Top row: 4 real-time P(t) waveforms (0.70V @ 1.00 GHz, 90C SLVT vs LVT)
    for i, wl in enumerate(wls):
        ax = fig.add_subplot(gs[0, i])
        rs = d["runs"][f"{wl}__070v_SLVT_90C"]
        rl = d["runs"][f"{wl}__070v_LVT_90C"]
        ts, ps = load_cyc(rs["cycles_csv"])
        tl, pl = load_cyc(rl["cycles_csv"])
        k = 7
        sms = np.convolve(ps, np.ones(k)/k, mode="valid")
        sml = np.convolve(pl, np.ones(k)/k, mode="valid")
        ax.plot(ts, ps, color="#d62728", alpha=0.28, lw=0.6)
        ax.plot(ts[:len(sms)], sms, color="#b2182b", lw=1.4, label=f"SLVT 90°C ({rs['p_tot_mw']:.2f} mW)")
        ax.plot(tl[:len(sml)], sml, color="#2166ac", lw=1.4, label=f"LVT  90°C ({rl['p_tot_mw']:.2f} mW)")
        ax.axhline(rs["p_clk_mw"], color="#636363", ls="--", lw=1.0, label=f"Clk Tree ({rs['p_clk_mw']:.2f} mW)")
        ax.set_title(LABELS[wl], fontsize=9.0)
        ax.set_xlabel("Time (µs)")
        if i == 0:
            ax.set_ylabel("Per-PC Ctrl + 5-SRAM Power (mW)")
        ax.legend(loc="upper right", fontsize=7.0, framealpha=0.88)
        t = rs["telemetry"]
        ax.text(0.02, 0.04,
                f"cdc={t['codec_clk_en_duty_pct']:.1f}% | mtc={t['mtc_16kb_ce_duty_pct']:.0f}% dbc={t['dbc_16kb_ce_duty_pct']:.0f}%\n"
                f"Peak={rs['p_peak_cyc_mw']:.1f}mW | di/dt={rs['peak_didt_ma_per_ns']:.0f} mA/ns",
                transform=ax.transAxes, fontsize=7.0,
                bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#cccccc", alpha=0.9))

    # Bottom left (2 cols): 0.70V @ 1.00 GHz 55C vs 90C SLVT vs LVT
    ax_b1 = fig.add_subplot(gs[1, 0:2])
    x = np.arange(len(wls))
    w = 0.19
    corners = [
        ("SLVT_55C", "SLVT 55°C", "#fc8d59", -0.30),
        ("SLVT_90C", "SLVT 90°C", "#b30000", -0.10),
        ("LVT_55C",  "LVT 55°C",  "#6baed6",  0.10),
        ("LVT_90C",  "LVT 90°C",  "#08519c",  0.30),
    ]
    for ck, lbl, col, dx in corners:
        dyn = [d["runs"][f"{wl}__070v_{ck}"]["p_dyn_mw"] for wl in wls]
        lk  = [d["runs"][f"{wl}__070v_{ck}"]["p_leak_mw"] for wl in wls]
        ax_b1.bar(x + dx, dyn, width=w, color=col, alpha=0.88, label=f"{lbl} (Dyn)")
        ax_b1.bar(x + dx, lk, width=w, bottom=dyn, color=col, alpha=0.38, hatch="///", edgecolor=col)
    ax_b1.set_xticks(x)
    ax_b1.set_xticklabels([LABELS[wl] for wl in wls], fontsize=8.0)
    ax_b1.set_ylabel("Per-PC Ctrl + 5-SRAM Power (mW)")
    ax_b1.set_title("0.70V @ 1.00 GHz — Dynamic (solid) + Thermal Leakage (hatched): 55°C vs 90°C")
    ax_b1.legend(ncol=2, loc="upper right", fontsize=7.5)

    # Bottom right (2 cols): 0.50V @ 0.342 GHz 55C vs 90C SLVT vs LVT
    ax_b2 = fig.add_subplot(gs[1, 2:4])
    for ck, lbl, col, dx in corners:
        dyn = [d["runs"][f"{wl}__050v_{ck}"]["p_dyn_mw"] for wl in wls]
        lk  = [d["runs"][f"{wl}__050v_{ck}"]["p_leak_mw"] for wl in wls]
        ax_b2.bar(x + dx, dyn, width=w, color=col, alpha=0.88, label=f"{lbl} (Dyn)")
        ax_b2.bar(x + dx, lk, width=w, bottom=dyn, color=col, alpha=0.38, hatch="///", edgecolor=col)
    ax_b2.set_xticks(x)
    ax_b2.set_xticklabels([LABELS[wl] for wl in wls], fontsize=8.0)
    ax_b2.set_ylabel("Per-PC Ctrl + 5-SRAM Power (mW)")
    ax_b2.set_title("0.50V @ 0.342 GHz (HBM4 Base Die) — 55°C vs 90°C (SLVT vs LVT)")
    ax_b2.legend(ncol=2, loc="upper right", fontsize=7.5)

    fig.suptitle("Stage-3 CPU DRAM-Cache Real 3D-SPEF SDF-VCD Power Audit — %50 pc_hbm3e_ctrl_dramcache (51,315 cells) + %53 5 BSIM4 SRAM/AVFS Macros",
                 fontsize=11.5, fontweight="bold", y=0.98)
    out = os.path.join(BASE, "fig_stage3_dramcache_vcd_audit.png")
    fig.savefig(out, dpi=170, bbox_inches="tight")
    plt.close(fig)
    print("[PLOT]", out)


if __name__ == "__main__":
    main()
