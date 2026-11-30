#!/usr/bin/env python3
"""Generate unified 2x2 summary figure across all three hardware compression tracks."""
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RESULTS = Path("/home/matt/compression/results")
ART_DIR = Path("/home/matt/.gemini/antigravity-cli/brain/d5daa29e-4849-4656-97d4-5612e1b1e6fc")

cse = json.loads((RESULTS / "cse_ternary_results.json").read_text())
dl = json.loads((RESULTS / "difflogic_results.json").read_text())["models"]
ne = json.loads((RESULTS / "nand_evo_results.json").read_text())

fig, axes = plt.subplots(2, 2, figsize=(15, 11.5), dpi=150)
fig.patch.set_facecolor("#ffffff")

# -------------------------------------------------------------------------
# Panel A: End-to-End 4 KB Compression (all10 bpb) vs. 7nm Total Energy (pJ/B)
# -------------------------------------------------------------------------
ax = axes[0, 0]

# Evolved NAND2 frontier (+2.0 pJ/B for shared 6KB LZ77 + Binary AC)
ne_e = [p["nand_energy_pj_glitch_7nm"] + 2.0 for p in ne["verified_10dataset_ac"]]
ne_b = [p["mean_ac_bpb_all10"] for p in ne["verified_10dataset_ac"]]
ax.plot(ne_e, ne_b, "o-", color="#2b8cbe", lw=2, ms=6, label="Track 3: Evolved NAND2 (0–13 NANDs) + LZ/AC")

# DiffLogic 4-way A/B (total incl. LZ/AC)
dl_colors = {
    "DiffLogic_MaxComp": ("#e34a33", "D", "DiffLogic MaxComp (1,289g)"),
    "DiffLogic_Balanced_CapGlitch": ("#fc8d59", "s", "DiffLogic Cap+Glitch (211g)"),
    "DiffLogic_UltraLP_CapGlitch": ("#fdcc8a", "^", "DiffLogic UltraLP Cap+Gl (104g)"),
    "DiffLogic_Balanced_SimpleFlip": ("#999999", "x", "DiffLogic SimpleFlip (198g)"),
}
for k, (col, mk, lbl) in dl_colors.items():
    m = dl[k]
    ax.scatter([m["total_dyn_with_lz_ac_pj_7nm"]], [m["mean_ac_bpb_all10"]], c=col, marker=mk, s=85, zorder=6, edgecolors="k", linewidths=0.7, label=lbl)

# Hardware zstd & zstd + Universal 112KB Dict (7nm encode @ 100% duty)
z_nd = cse["silicon_comparison"]["zstd_asic"]["zstd_4kb_nodict__7nm"]
z_dc = cse["silicon_comparison"]["zstd_asic"]["zstd_4kb_plus_112k_dict__7nm"]
ax.scatter([z_nd["enc_total_pj_100pct_duty"]], [4.123], c="#1b9e77", marker="*", s=220, zorder=8, edgecolors="k", label="HW zstd -19 (4KB, no dict)")
ax.scatter([z_dc["enc_total_pj_100pct_duty"]], [3.734], c="#006d2c", marker="*", s=260, zorder=8, edgecolors="k", label="HW zstd -19 + Univ 112K Dict")

# Rolled & Unrolled Ternary 1.38M (7nm @ 100% duty)
t_models = [
    ("W1.58A8_Dense", "#756bb1", "W1.58A8 Dense"),
    ("W1.58A8_Sparse65", "#54278f", "W1.58A8 Sparse61%"),
    ("W1.58A4_Dense", "#9e9ac8", "W1.58A4 (4b act)"),
]
for idx, (mk_name, col, short) in enumerate(t_models):
    bpb = cse["cse_models"][mk_name]["mean_ac_bpb_all10"]
    r7 = cse["silicon_comparison"]["ternary_asic"][f"{mk_name}__rolled__7nm"]
    u7 = cse["silicon_comparison"]["ternary_asic"][f"{mk_name}__unrolled__7nm"]
    ax.scatter([r7["total_pj_100pct_duty"]], [bpb], c=col, marker="P", s=110, edgecolors="k", zorder=7,
               label=f"Rolled Ternary ({short})" if idx != 1 else f"Rolled Ternary ({short})")
    ax.scatter([u7["total_pj_100pct_duty"]], [bpb], c=col, marker="o", s=100, facecolors="none", edgecolors=col, linewidths=2.2, zorder=7,
               label=f"Unrolled CSE+CSA ({short})")

ax.axhline(5.925, ls=":", color="#888888", lw=1.2)
ax.text(1.5, 5.98, "6 KB LZ77 hint alone (5.925 bpb)", fontsize=8.5, color="#555555")
ax.set_xscale("log")
ax.set_xlabel("Total End-to-End 7 nm Energy (pJ / byte, incl. LZ77 + Entropy Coder)", fontsize=10, fontweight="bold")
ax.set_ylabel("4 KB Lossless Compression (all10 avg bpb, lower = better)", fontsize=10, fontweight="bold")
ax.set_title("A. Compression vs. Total 7 nm Chip Energy (All 3 Tracks + HW zstd)", fontsize=11, fontweight="bold")
ax.grid(True, which="both", alpha=0.25)
ax.set_ylim(2.4, 7.0)
ax.set_xlim(1.3, 18000)
ax.legend(fontsize=7.3, loc="upper right", ncol=1, framealpha=0.9)

# -------------------------------------------------------------------------
# Panel B: End-to-End 4 KB Compression vs. Total 7nm Silicon Area (mm^2)
# -------------------------------------------------------------------------
ax = axes[0, 1]
ne_a = [0.0025 + p["transistors"] / 4.0 * 0.045 / 1e6 for p in ne["verified_10dataset_ac"]]
ax.plot(ne_a, ne_b, "o-", color="#2b8cbe", lw=2, ms=6, label="Evolved NAND2 + LZ/AC (~0.0025 mm²)")

for k, (col, mk, lbl) in dl_colors.items():
    m = dl[k]
    ax.scatter([m["area_total_with_lz_ac_7nm_mm2"]], [m["mean_ac_bpb_all10"]], c=col, marker=mk, s=85, zorder=6, edgecolors="k", linewidths=0.7, label=lbl)

ax.scatter([z_nd["area_mm2"]], [4.123], c="#1b9e77", marker="*", s=220, zorder=8, edgecolors="k", label=f"HW zstd ({z_nd['area_mm2']:.3f} mm²)")
ax.scatter([z_dc["area_mm2"]], [3.734], c="#006d2c", marker="*", s=260, zorder=8, edgecolors="k", label=f"HW zstd+Dict ({z_dc['area_mm2']:.3f} mm²)")

for mk_name, col, short in t_models:
    bpb = cse["cse_models"][mk_name]["mean_ac_bpb_all10"]
    r7 = cse["silicon_comparison"]["ternary_asic"][f"{mk_name}__rolled__7nm"]
    u7 = cse["silicon_comparison"]["ternary_asic"][f"{mk_name}__unrolled__7nm"]
    ax.scatter([r7["area_mm2"]], [bpb], c=col, marker="P", s=110, edgecolors="k", zorder=7, label=f"Rolled {short} ({r7['area_mm2']:.2f} mm²)")
    ax.scatter([u7["area_mm2"]], [bpb], c=col, marker="o", s=100, facecolors="none", edgecolors=col, linewidths=2.2, zorder=7, label=f"Unrolled {short} ({u7['area_mm2']:.2f} mm²)")

# Annotate sweet-spot zone for scaled DWN / LUT6
ax.axvspan(0.008, 0.030, color="#ffffcc", alpha=0.45, zorder=1)
ax.text(0.015, 2.55, "Target Scaled LUT6 /\n100k-Gate Sweet Spot", ha="center", fontsize=8.5, color="#8c6d00", fontweight="bold")

ax.set_xscale("log")
ax.set_xlabel("Total End-to-End 7 nm Silicon Area (mm², incl. LZ77 + SRAM + AC)", fontsize=10, fontweight="bold")
ax.set_ylabel("4 KB Lossless Compression (all10 avg bpb)", fontsize=10, fontweight="bold")
ax.set_title("B. Compression vs. Total 7 nm Silicon Area (All 3 Tracks + HW zstd)", fontsize=11, fontweight="bold")
ax.grid(True, which="both", alpha=0.25)
ax.set_ylim(2.4, 7.0)
ax.set_xlim(0.0018, 3.5)
ax.legend(fontsize=7.2, loc="upper right", ncol=1, framealpha=0.9)

# -------------------------------------------------------------------------
# Panel C: Track 1 CSE + CSA + Sparsity + W1.58A4 Waterfall (Glitch Flips/Byte)
# -------------------------------------------------------------------------
ax = axes[1, 0]
names_c = ["W1.58A8\nDense (33% z)", "W1.58A8\nSparse (61% z)", "W1.58A4\n4-bit Act (34% z)"]
keys_c = ["W1.58A8_Dense", "W1.58A8_Sparse65", "W1.58A4_Dense"]
x = np.arange(len(keys_c))
w = 0.20

naive_gl = [cse["cse_models"][k]["totals"]["naive_flips_glitch"] / 1e6 for k in keys_c]
csa_gl   = [cse["cse_models"][k]["totals"]["csa_flips_glitch"] / 1e6 for k in keys_c]
cse_gl   = [cse["cse_models"][k]["totals"]["cse_flips_glitch"] / 1e6 for k in keys_c]
pnc_gl   = [cse["cse_models"][k]["totals"]["posneg_cse_flips_glitch"] / 1e6 for k in keys_c]

b1 = ax.bar(x - 1.5 * w, naive_gl, w, label="Naive Ripple Tree", color="#d73027")
b2 = ax.bar(x - 0.5 * w, csa_gl,   w, label="Unsigned Pos/Neg + CSA 3:2", color="#fc8d59")
b3 = ax.bar(x + 0.5 * w, cse_gl,   w, label="Signed Greedy CSE (Ripple)", color="#91bfdb")
b4 = ax.bar(x + 1.5 * w, pnc_gl,   w, label="Pos/Neg CSE + CSA 3:2 (Best)", color="#2166ac")

for bars in (b1, b2, b3, b4):
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.2, f"{h:.2f}M", ha="center", va="bottom", fontsize=7.5)

ax.set_xticks(x)
ax.set_xticklabels(names_c, fontsize=9.5, fontweight="bold")
ax.set_ylabel("Measured Glitching Bit-Flips / Byte (Millions)", fontsize=10, fontweight="bold")
ax.set_title("C. Track 1: CSE + CSA + Sparsity + 4b Act Cuts Switching 5.0× (11.94M → 2.38M)", fontsize=10.5, fontweight="bold")
ax.set_ylim(0, 14.0)
ax.grid(True, axis="y", alpha=0.25)
ax.legend(fontsize=8.5, loc="upper right")

# -------------------------------------------------------------------------
# Panel D: Track 2 (DiffLogic A/B) vs Track 3 (Evolved NAND2) Core-Only Pareto
# -------------------------------------------------------------------------
ax = axes[1, 1]
ne_ec = [max(p["nand_energy_pj_glitch_7nm"], 3e-4) for p in ne["verified_10dataset_ac"]]
ax.plot(ne_ec, ne_b, "o-", color="#2b8cbe", lw=2.2, ms=7, label="Track 3: Evolved NAND2 Frontier (0–13 NANDs)")
for p, ec in zip(ne["verified_10dataset_ac"], ne_ec):
    if p["active_nands"] in (0, 2, 4, 9, 13):
        ax.annotate(f"{p['active_nands']}N ({p['transistors']}T)", (ec, p["mean_ac_bpb_all10"]),
                    textcoords="offset points", xytext=(5, 4), fontsize=7.5, color="#08519c")

for k, (col, mk, lbl) in dl_colors.items():
    m = dl[k]
    ax.scatter([m["core_dyn_timing_pj_7nm"]], [m["mean_ac_bpb_all10"]], c=col, marker=mk, s=115, zorder=7, edgecolors="k", linewidths=0.8, label=lbl)
    ax.annotate(f"{m['surviving_total_gates']}g\n({m['total_transistors']}T)",
                (m["core_dyn_timing_pj_7nm"], m["mean_ac_bpb_all10"]),
                textcoords="offset points", xytext=(-18, -22), fontsize=7.5, color="#333333")

ax.axhline(5.925, ls=":", color="#888888", lw=1.2, label="6 KB LZ77 hint alone (5.925 bpb)")
ax.set_xscale("log")
ax.set_xlabel("Predictor-Core-Only 7 nm Event-Driven Timing Energy (pJ / byte)", fontsize=10, fontweight="bold")
ax.set_ylabel("4 KB Lossless Compression (all10 avg bpb)", fontsize=10, fontweight="bold")
ax.set_title("D. Granular Gate Regime: DiffLogic Cap+Glitch A/B vs. Evolved NAND2", fontsize=10.5, fontweight="bold")
ax.grid(True, which="both", alpha=0.25)
ax.set_xlim(2e-4, 4.0)
ax.set_ylim(4.8, 6.9)
ax.legend(fontsize=7.8, loc="lower left", framealpha=0.9)

plt.suptitle("Three-Track Hardware Compression Study: Ternary CSE+CSA vs. DiffLogic Cap+Glitch vs. Evolved NAND2", fontsize=13.5, fontweight="bold", y=0.99)
plt.tight_layout(rect=[0, 0, 1, 0.965])

out1 = RESULTS / "three_tracks_hardware_pareto.png"
out2 = ART_DIR / "three_tracks_hardware_pareto.png"
fig.savefig(out1, dpi=150)
shutil.copy2(out1, out2)
print(f"Saved unified 2x2 plot -> {out1} and {out2}")
