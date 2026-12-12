#!/usr/bin/env python3
"""Generate publication-grade 4-panel ALL-5 Unified Rev-2 + Compact v2 8T + 587-Baked Full-Chip Power Rollup figure."""
import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROLLUP_JSON = "/home/matt/compression/results/all5_rev2_8t_baked_fullchip_power_rollup.json"
OUT_PNG = "/home/matt/compression/fc_signoff/fig_all5_rev2_8t_fullchip_power.png"

d = json.load(open(ROLLUP_JSON))
R = d["rollup_v3_global_safe_99p95"]
CAL = d["all5_live_sdf_vcd_calibration"]["wave_summary"]
MODS = ["U0", "D1", "D2", "D3", "D5"]
VDDS = ["0.70V", "0.55V", "0.50V"]

plt.rcParams.update({
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "legend.fontsize": 8.0,
    "figure.dpi": 180,
})

fig, axes = plt.subplots(2, 2, figsize=(16.0, 10.0))
fig.suptitle(
    "ALL-5 (U0–D5) 4-Level Unified Rev-2 + Compact v2 8T + 587/587 GPU-Baked Full-Chip SDF-VCD Power Rollup\n"
    "(Locked v3.0 99.95% Global-Safe FT_BootClamp @ 1.0 TB/s | 180 Live SDF-VCD Replays | Real 7nm ASAP7 Silicon + 3nm Projection)",
    fontsize=12.2, fontweight="bold", y=0.985,
)

# Panel A: ALL-5 Active 1 TB/s Power vs Voltage (Log Scale, Real 7nm LVT 90C + 3nm Projection)
ax = axes[0, 0]
x = np.arange(len(MODS))
w = 0.25
colors = {"0.70V": "#c53030", "0.55V": "#dd6b20", "0.50V": "#2b6cb0"}
for idx, v in enumerate(VDDS):
    vals_7nm = [R[v][m]["corners"]["LVT_90C"]["GPU_512B_Active"]["p_tot_7nm_w"] for m in MODS]
    vals_3nm = [R[v][m]["corners"]["LVT_90C"]["GPU_512B_Active"]["p_tot_3nm_proj_w"] for m in MODS]
    off = (idx - 1) * w
    ax.bar(x + off, vals_7nm, w, color=colors[v], edgecolor="k", lw=0.4, label=f"{v} 7nm LVT 90°C")
    ax.plot(x + off, vals_3nm, "wo", markersize=4.5, markeredgecolor="k", markeredgewidth=0.8,
            label="3nm Equivalent (dots)" if idx == 0 else None)
    for xi, yv in zip(x + off, vals_7nm):
        lbl = f"{yv:.1f}W" if yv < 100 else f"{yv:.0f}W"
        ax.text(xi, yv * 1.13, lbl, ha="center", va="bottom", fontsize=6.8, fontweight="bold", rotation=0)
ax.axhline(25.0, color="#2f855a", ls="--", lw=1.4, label="HBM3E Base-Die Thermal Ceiling (~25 W)")
ax.set_yscale("log")
ax.set_ylim(5, 16000)
ax.set_xticks(x)
ax.set_xticklabels(["U0\n(3 mac/ln)", "D1\n(18 mac/ln)", "D2\n(34 mac/ln)", "D3\n(119 mac/ln)", "D5\n(413 mac/ln)"])
ax.set_ylabel("Full-Chip 32-PC Active Power @ 1.0 TB/s (W, log)")
ax.set_title("A. ALL-5 GPU 512B Active 1 TB/s Power Across 0.70V / 0.55V / 0.50V")
ax.grid(axis="y", which="both", ls="--", alpha=0.3)
ax.legend(loc="upper left", ncol=2, framealpha=0.92)

# Panel B: U0 & D1 Zoom — 4-Level Hierarchical Breakdown & Active vs CPU vs PT Power (LVT 90C)
ax = axes[0, 1]
groups = [
    ("U0\n0.70V", "0.70V", "U0", "GPU_512B_Active"),
    ("U0\n0.55V", "0.55V", "U0", "GPU_512B_Active"),
    ("U0\n0.50V", "0.50V", "U0", "GPU_512B_Active"),
    ("U0 CPU\n0.50V", "0.50V", "U0", "CPU_Active_W1"),
    ("U0 PT\n0.50V", "0.50V", "U0", "GPU_IdleTag_PT"),
    ("D1\n0.50V", "0.50V", "D1", "GPU_512B_Active"),
    ("D1 CPU\n0.50V", "0.50V", "D1", "CPU_Active_W1"),
    ("D1 PT\n0.50V", "0.50V", "D1", "GPU_IdleTag_PT"),
]
gx = np.arange(len(groups))
c_baked, c_a8, c_ctrl, c_fab, c_lk = [], [], [], [], []
for _, v, m, md in groups:
    b = R[v][m]["corners"]["LVT_90C"][md]["breakdown_w"]
    c_baked.append(b["L0_baked_587_dyn"] + b["L0_bootclamp_mission_dyn"])
    c_a8.append(b["L0_a8_nonclamp_dyn"] + b["L0_lane_8t_sram_rom_dyn"])
    c_ctrl.append(b["L0_ctrl_rev2_nsub_dyn"] + b["L0_bank_5x8t_sram_dyn"])
    c_fab.append(b["L1_lane_fabric_dyn"] + b["L2_pc_bank_fabric_dyn"] + b["L3_L4_top_spine_dyn"])
    c_lk.append(R[v][m]["corners"]["LVT_90C"][md]["p_leak_7nm_w"])
c_baked, c_a8, c_ctrl, c_fab, c_lk = map(np.array, (c_baked, c_a8, c_ctrl, c_fab, c_lk))
ax.bar(gx, c_baked, 0.58, color="#2b6cb0", edgecolor="k", lw=0.4, label="L0 Baked Macros + BootClamp")
ax.bar(gx, c_a8,    0.58, bottom=c_baked, color="#38a169", edgecolor="k", lw=0.4, label="L0 A8 Non-Clamp + 8T Lane Mem")
ax.bar(gx, c_ctrl,  0.58, bottom=c_baked+c_a8, color="#d69e2e", edgecolor="k", lw=0.4, label="L0 N_sub Rev-2 Ctrl + 5x 8T SRAM")
ax.bar(gx, c_fab,   0.58, bottom=c_baked+c_a8+c_ctrl, color="#dd6b20", edgecolor="k", lw=0.4, label="L1–L4 3D-SPEF Routing Fabric")
ax.bar(gx, c_lk,    0.58, bottom=c_baked+c_a8+c_ctrl+c_fab, color="#805ad5", edgecolor="k", lw=0.4, label="Total 90°C BSIM4 Leakage")
tot = c_baked + c_a8 + c_ctrl + c_fab + c_lk
for xi, tv in zip(gx, tot):
    ax.text(xi, tv + 1.2, f"{tv:.1f}W", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
ax.set_xticks(gx)
ax.set_xticklabels([g[0] for g in groups], fontsize=8.0)
ax.set_ylabel("32-PC Full-Chip Power (W, 7nm LVT 90°C)")
ax.set_ylim(0, 92)
ax.set_title("B. 4-Level Breakdown: U0 (Base-Die Winner) & D1 Across Active / CPU / PT")
ax.grid(axis="y", ls="--", alpha=0.35)
ax.legend(loc="upper left", ncol=2, framealpha=0.92, fontsize=7.6)

# Panel C: Live SDF-VCD vs OpenSTA a=0.25 Calibration & Real .sdf Glitch % Across ALL 5 Waves
ax = axes[1, 0]
waves = ["u0", "d1", "d2", "d3", "d5"]
wx = np.arange(len(waves))
mv70 = [CAL[wv]["matvec"]["070v_gpu_trace"]["vcd_over_osta_mean"] for wv in waves]
hd70 = [CAL[wv]["head"]["070v_gpu_trace"]["vcd_over_osta_mean"] for wv in waves]
mv50 = [CAL[wv]["matvec"]["050v_gpu_trace"]["vcd_over_osta_mean"] for wv in waves]
gl70 = [CAL[wv]["matvec"]["070v_gpu_trace"]["diff_glitch_pct_mean"] for wv in waves]
gl50 = [CAL[wv]["matvec"]["050v_gpu_trace"]["diff_glitch_pct_mean"] for wv in waves]
ax.bar(wx - 0.25, mv70, 0.24, color="#2b6cb0", edgecolor="k", lw=0.4, label="Matvec VCD/OpenSTA @ 0.70V")
ax.bar(wx + 0.00, hd70, 0.24, color="#38a169", edgecolor="k", lw=0.4, label="Head VCD/OpenSTA @ 0.70V")
ax.bar(wx + 0.25, mv50, 0.24, color="#805ad5", edgecolor="k", lw=0.4, label="Matvec VCD/OpenSTA @ 0.50V")
ax.axhline(1.0, color="gray", ls=":", lw=1.2, label="Vectorless OpenSTA a=0.25 (1.0×)")
ax.set_xticks(wx)
ax.set_xticklabels(["U0\n(Wave 1)", "D1\n(Wave 2)", "D2\n(Wave 3)", "D3\n(Wave 4)", "D5\n(Wave 5)"])
ax.set_ylabel("Measured Real-Trace VCD / OpenSTA Ratio (×)")
ax.set_ylim(0, 2.2)
ax.grid(axis="y", ls="--", alpha=0.35)
ax2 = ax.twinx()
ax2.plot(wx, gl70, "ro-", lw=1.8, ms=5.5, label="Diff .sdf Glitch @ 0.70V (%)")
ax2.plot(wx, gl50, "rs--", lw=1.5, ms=5.0, label="Diff .sdf Glitch @ 0.50V (%)")
ax2.set_ylabel("Differential .sdf vs ZD Glitch (%)", color="#c53030")
ax2.set_ylim(0, 10.0)
ax.set_title("C. 132 Live SDF-VCD Replays: Real-Trace Activity Factor & .sdf Glitch (All 5 Waves)")
h1, l1 = ax.get_legend_handles_labels()
h2, l2 = ax2.get_legend_handles_labels()
ax.legend(h1 + h2, l1 + l2, loc="upper left", ncol=2, framealpha=0.92, fontsize=7.4)

# Panel D: Energy Efficiency (pJ/bit) vs Die Area (mm2, 7nm) Pareto Frontier (LVT 90C vs SLVT 90C)
ax = axes[1, 1]
for v, mk, col in [("0.70V", "o", "#c53030"), ("0.55V", "s", "#dd6b20"), ("0.50V", "^", "#2b6cb0")]:
    areas = [R[v][m]["v3_global_safe_spec"]["area_7nm_mm2"] for m in MODS]
    pjb_l = [R[v][m]["corners"]["LVT_90C"]["GPU_512B_Active"]["energy_7nm_pj_per_bit"] for m in MODS]
    pjb_s = [R[v][m]["corners"]["SLVT_90C"]["GPU_512B_Active"]["energy_7nm_pj_per_bit"] for m in MODS]
    ax.plot(areas, pjb_l, f"{mk}-", color=col, lw=2.0, ms=7.0, label=f"{v} LVT 90°C (7nm)")
    ax.plot(areas, pjb_s, f"{mk}--", color=col, lw=1.1, ms=4.5, alpha=0.55, label=f"{v} SLVT 90°C")
    if v == "0.50V":
        for m, ar, pb in zip(MODS, areas, pjb_l):
            ax.annotate(f"{m} ({pb:.1f} pJ/b)", (ar, pb), textcoords="offset points", xytext=(6, -12), fontsize=7.8, fontweight="bold", color="#1a365d")
ax.axhline(3.5, color="#2f855a", ls="--", lw=1.3, label="HBM3E Base-Die I/O Reference (~3.5 pJ/b)")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlim(18, 9000)
ax.set_ylim(1.5, 1500)
ax.set_xlabel("Full-Chip 32-PC Die Area (mm², Real 7nm ASAP7, log)")
ax.set_ylabel("Active Compression Energy (pJ/bit @ 1.0 TB/s, log)")
ax.set_title("D. ALL-5 Silicon Energy vs Area Pareto Frontier (LVT vs SLVT, 90°C)")
ax.grid(True, which="both", ls="--", alpha=0.3)
ax.legend(loc="upper left", ncol=2, framealpha=0.92, fontsize=7.5)

plt.tight_layout(rect=[0, 0.01, 1, 0.94])
plt.savefig(OUT_PNG, dpi=180)
print(f"[SAVED] {OUT_PNG} ({os.path.getsize(OUT_PNG)//1024} KB)")
