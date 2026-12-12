#!/usr/bin/env python3
"""Generate publication-grade 4-panel Stage-3 Unified Rev-2 CPU+GPU SDF-VCD Power & C5 ICG Audit figure."""
import csv
import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

AUDIT_JSON = "/home/matt/compression/results/stage3_rev2_vcd_power_audit.json"
OUT_PNG = "/home/matt/compression/fc_signoff/fig_stage3_rev2_vcd_audit.png"

d = json.load(open(AUDIT_JSON))
runs = d["runs"]

WINS = [
    ("win1_ddr5_2x_gapbs_pr_rev2_hum_vbq_2bankdbc", "W1: CPU PR\n(HUM+2B-DBC)"),
    ("win2_cxl3_2x_gapbs_bfs_sparse_mbpf_mshr",     "W2: CPU BFS\n(Sparse MBPF)"),
    ("win3_ddr5_3x_crypto_aes_mode00_1w64_icg",     "W3: CPU AES\n(mode=00 ICG)"),
    ("win4_dynamic_switch_q4_to_1w64_drain_rev2",   "W4: CPU Drain\n(Q4->1w64)"),
    ("win5_gpu_gemv_512b_active",                   "W5: GPU GEMV\n(512B Active)"),
    ("win6_gpu_sparse_idletag_pt",                  "W6: GPU PT\n(Idle-Tag)"),
]

plt.rcParams.update({
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "legend.fontsize": 8.2,
    "figure.dpi": 180,
})

fig, axes = plt.subplots(2, 2, figsize=(15.5, 9.8))
fig.suptitle(
    "Stage-3 Unified Rev-2 CPU+GPU SDF-VCD Power, 3x ICGx2 Clock-Gating & Thermal Audit\n"
    "(pc_hbm3e_ctrl_rev2 [165,138 cells, 15,365 DFFs, 3x ICGx2] + 6x B11 Compact-v2 8T/AVFS Macros, 100.00% VCD Cov)",
    fontsize=12.5, fontweight="bold", y=0.985,
)

# Panel A: Stacked per-PC Power Breakdown @ 0.70V LVT 90C (0.580 GHz) & 0.50V LVT 90C (0.275 GHz)
ax = axes[0, 0]
x = np.arange(len(WINS))
w_bar = 0.36
for off, ck, alpha in [(-w_bar/2 - 0.01, "070v_LVT_90C", 1.0), (+w_bar/2 + 0.01, "050v_LVT_90C", 0.78)]:
    p_clk  = np.array([runs[f"{w}__{ck}"]["p_clk_mw"] for w, _ in WINS])
    p_log  = np.array([runs[f"{w}__{ck}"]["p_dyn_mw"] - runs[f"{w}__{ck}"]["p_clk_mw"] - runs[f"{w}__{ck}"]["p_macro_dyn_mw"] for w, _ in WINS])
    p_macd = np.array([runs[f"{w}__{ck}"]["p_macro_dyn_mw"] for w, _ in WINS])
    p_ctrl_l = np.array([runs[f"{w}__{ck}"]["p_leak_mw"] - runs[f"{w}__{ck}"]["p_macro_leak_uw"]/1000.0 for w, _ in WINS])
    p_mac_l = np.array([runs[f"{w}__{ck}"]["p_macro_leak_uw"]/1000.0 for w, _ in WINS])
    kw = {"edgecolor": "black", "linewidth": 0.4, "alpha": alpha}
    is_left = off < 0
    ax.bar(x + off, p_clk, w_bar, color="#2b6cb0", label="Clock Tree (CTS+ICG)" if is_left else None, **kw)
    ax.bar(x + off, p_log, w_bar, bottom=p_clk, color="#dd6b20", label="Non-Clk Logic (incl. Glitch)" if is_left else None, **kw)
    ax.bar(x + off, p_macd, w_bar, bottom=p_clk+p_log, color="#38a169", label="6x B11 8T SRAM/AVFS Dyn" if is_left else None, **kw)
    ax.bar(x + off, p_ctrl_l, w_bar, bottom=p_clk+p_log+p_macd, color="#805ad5", label="Ctrl Leakage (90°C BSIM4)" if is_left else None, **kw)
    ax.bar(x + off, p_mac_l, w_bar, bottom=p_clk+p_log+p_macd+p_ctrl_l, color="#d53f8c", label="6x B11 8T/AVFS Leak (90°C)" if is_left else None, **kw)
    tot = p_clk + p_log + p_macd + p_ctrl_l + p_mac_l
    for xi, tv in zip(x + off, tot):
        ax.text(xi, tv + 0.25, f"{tv:.1f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
ax.set_xticks(x)
ax.set_xticklabels([lbl for _, lbl in WINS], fontsize=8.0)
ax.set_ylabel("Per-PC Total Power (mW)")
ax.set_ylim(0, 18.8)
ax.set_title("A. Per-PC Power Breakdown: Left=0.70V LVT 90°C | Right=0.50V LVT 90°C")
ax.grid(axis="y", linestyle="--", alpha=0.35)
ax.legend(loc="upper left", ncol=2, framealpha=0.92)

# Panel B: C5 ICGx2 Clock-Gating Duty & Measured Clock-Tree Power Savings
ax = axes[0, 1]
mshr_d = [runs[f"{w}__070v_LVT_90C"]["telemetry"]["icg_mshr_en_duty_pct"] for w, _ in WINS]
q4_d   = [runs[f"{w}__070v_LVT_90C"]["telemetry"]["icg_q4_en_duty_pct"] for w, _ in WINS]
vbq_d  = [runs[f"{w}__070v_LVT_90C"]["telemetry"]["icg_vbq_en_duty_pct"] for w, _ in WINS]
cdc_d  = [runs[f"{w}__070v_LVT_90C"]["telemetry"]["codec_clk_en_duty_pct"] for w, _ in WINS]
w5_clk = runs["win5_gpu_gemv_512b_active__070v_LVT_90C"]["p_clk_mw"]
clk_sav = [100.0 * (w5_clk - runs[f"{w}__070v_LVT_90C"]["p_clk_mw"]) / w5_clk for w, _ in WINS]

bw = 0.20
ax.bar(x - 1.5*bw, mshr_d, bw, color="#3182ce", label="ICG_MSHR (1,600 FFs)", edgecolor="k", lw=0.3)
ax.bar(x - 0.5*bw, q4_d,   bw, color="#38a169", label="ICG_Q4 (1,465 FFs)", edgecolor="k", lw=0.3)
ax.bar(x + 0.5*bw, vbq_d,  bw, color="#d69e2e", label="ICG_VBQ (336 FFs)", edgecolor="k", lw=0.3)
ax.bar(x + 1.5*bw, cdc_d,  bw, color="#e53e3e", label="codec_clk_en (downstream)", edgecolor="k", lw=0.3)
ax.set_xticks(x)
ax.set_xticklabels([lbl for _, lbl in WINS], fontsize=8.0)
ax.set_ylabel("Clock-Enable Duty Cycle (%)")
ax.set_ylim(0, 122)
ax.grid(axis="y", linestyle="--", alpha=0.35)
ax2 = ax.twinx()
ax2.plot(x, clk_sav, "ko-", linewidth=2.0, markersize=6, label="Measured Clk-Tree Saving (%)")
for xi, sv in zip(x, clk_sav):
    ax2.text(xi, sv + 0.7, f"-{sv:.1f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#1a202c")
ax2.set_ylabel("Measured Clock-Tree Saving vs W5 (%)", color="#1a202c")
ax2.set_ylim(-1.0, 18.0)
ax.set_title("B. C5 Native 3x ICGx2 Duty Cycles & Measured Clock-Tree Savings")
h1, l1 = ax.get_legend_handles_labels()
h2, l2 = ax2.get_legend_handles_labels()
ax.legend(h1 + h2, l1 + l2, loc="upper left", ncol=2, framealpha=0.92, fontsize=7.6)

# Panel C: Full 8-Corner 32-PC Rollup (SLVT vs LVT, 55C vs 90C, 0.70V vs 0.50V)
ax = axes[1, 0]
corners = ["070v_SLVT_55C", "070v_SLVT_90C", "070v_LVT_55C", "070v_LVT_90C",
           "050v_SLVT_55C", "050v_SLVT_90C", "050v_LVT_55C", "050v_LVT_90C"]
clabels = ["0.70V\nSLVT 55°", "0.70V\nSLVT 90°", "0.70V\nLVT 55°", "0.70V\nLVT 90°",
           "0.50V\nSLVT 55°", "0.50V\nSLVT 90°", "0.50V\nLVT 55°", "0.50V\nLVT 90°"]
cx = np.arange(len(corners))
cpu_avg = [np.mean([runs[f"{w}__{ck}"]["p_tot_32pc_w"] for w, _ in WINS[:4]]) for ck in corners]
gpu_avg = [np.mean([runs[f"{w}__{ck}"]["p_tot_32pc_w"] for w, _ in WINS[4:]]) for ck in corners]
lk_32   = [np.mean([runs[f"{w}__{ck}"]["p_leak_32pc_mw"]/1000.0 for w, _ in WINS]) for ck in corners]
ax.bar(cx - 0.19, cpu_avg, 0.36, color="#2b6cb0", edgecolor="k", lw=0.4, label="32-PC CPU Avg (W1–W4)")
ax.bar(cx + 0.19, gpu_avg, 0.36, color="#dd6b20", edgecolor="k", lw=0.4, label="32-PC GPU Avg (W5–W6)")
ax.plot(cx, lk_32, "rd--", lw=1.6, ms=5.5, label="32-PC Static Leakage Floor (BSIM4)")
for xi, cv, gv in zip(cx, cpu_avg, gpu_avg):
    ax.text(xi - 0.19, cv + 0.018, f"{cv:.2f}W", ha="center", va="bottom", fontsize=7.0, color="#1a365d", fontweight="bold")
    ax.text(xi + 0.19, gv + 0.018, f"{gv:.2f}W", ha="center", va="bottom", fontsize=7.0, color="#7b341e", fontweight="bold")
ax.set_xticks(cx)
ax.set_xticklabels(clabels, fontsize=8.0)
ax.set_ylabel("32-PC Total Power (W)")
ax.set_ylim(0, 1.15)
ax.set_title("C. 32-PC Regime-1 Total Power (Ctrl + 6x B11 8T/AVFS) Across All 8 Corners")
ax.grid(axis="y", linestyle="--", alpha=0.35)
ax.legend(loc="upper right", framealpha=0.92)

# Panel D: Cycle-by-Cycle Transient Power Waveform (W2 CPU Sparse ICG vs W5 GPU Active @ 0.70V LVT 90C)
ax = axes[1, 1]
for wkey, color, lbl in [
    ("win5_gpu_gemv_512b_active__070v_LVT_90C", "#dd6b20", "W5: GPU 512B Active (ICG=100%, avg=15.33mW)"),
    ("win2_cxl3_2x_gapbs_bfs_sparse_mbpf_mshr__070v_LVT_90C", "#2b6cb0", "W2: CPU BFS Sparse (ICG=47.6%, avg=13.86mW)"),
    ("win3_ddr5_3x_crypto_aes_mode00_1w64_icg__070v_LVT_90C", "#38a169", "W3: CPU AES mode=00 (ICG=58.6%, avg=13.80mW)"),
]:
    csv_p = runs[wkey]["cycles_csv"]
    pmws = []
    with open(csv_p) as f:
        for row in csv.DictReader(f):
            pmws.append(float(row["p_tot_mw"]))
    arr = np.array(pmws)
    sm = np.convolve(arr, np.ones(8) / 8.0, mode="valid")
    ax.plot(np.arange(len(sm)), sm, color=color, lw=1.35, label=lbl, alpha=0.92)
ax.set_xlabel("Verified Silicon Cycle (post-reset, 0.580 GHz @ 0.70V LVT 90°C)")
ax.set_ylabel("Per-PC Power (mW, 8-cyc MA)")
ax.set_xlim(0, 1600)
ax.set_ylim(10.5, 22.0)
ax.set_title("D. Live SDF-VCD Transient Power Waveforms: Active vs ICG-Gated Idle")
ax.grid(True, linestyle="--", alpha=0.35)
ax.legend(loc="upper right", framealpha=0.92, fontsize=7.8)

plt.tight_layout(rect=[0, 0.01, 1, 0.94])
plt.savefig(OUT_PNG, dpi=180)
print(f"[SAVED] {OUT_PNG} ({os.path.getsize(OUT_PNG)//1024} KB)")
