#!/usr/bin/env python3
"""Generate unified 4-panel publication figure summarizing all verified overnight results:
  (A) 4 KB Lossless Compression (bpb) vs. Total 7nm ASIC Silicon Area (mm²)
  (B) 4 KB Lossless Compression (bpb) vs. Total 7nm System Energy (pJ/B)
  (C) Real ngspice 42 BSIM3v3 (130nm) Cell & Coupled-Macro Energy Breakdown
  (D) Real ngspice 42 Monte Carlo (sigma_Vt=40mV) Startup BIST Tile-Disabling Yield vs. Energy
"""
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("/home/matt/compression")
RES = ROOT / "results"
ART = Path("/home/matt/.gemini/antigravity-cli/brain/d5daa29e-4849-4656-97d4-5612e1b1e6fc")


def main():
    dwn_bit = json.loads((RES / "dwn_lut6_results.json").read_text())["models"]
    dwn_byte = json.loads((RES / "dwn_byte_lut6_results.json").read_text())["models"]
    sdc16 = json.loads((RES / "dwn_byte16k_evo_sdc_verified.json").read_text())["models"]
    sdc32 = json.loads((RES / "dwn_byte32k_evo_sdc_verified.json").read_text())["models"]
    rot_evo = json.loads((RES / "evo_rot_10ds_verified.json").read_text())
    spice_cal = json.loads((RES / "spice_calibration_results.json").read_text())
    fused = json.loads((RES / "fused_macro_spice_results.json").read_text())["macros"]

    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "figure.facecolor": "white",
    })
    fig, axs = plt.subplots(2, 2, figsize=(15.5, 11.2), dpi=180)

    # =========================================================================
    # Panel A: All-10 Lossless 4KB bpb vs Total 7nm Silicon Area (mm^2)
    # =========================================================================
    ax = axs[0, 0]
    # Baselines
    ax.axhline(4.123, color="#7f8c8d", ls="--", lw=1.2, alpha=0.8)
    ax.text(0.16, 4.145, "4 KB zstd -19 (no dict): 4.123 bpb", color="#555", fontsize=8.3)
    ax.axhline(3.734, color="#c0392b", ls="-.", lw=1.5, alpha=0.85)
    ax.text(0.16, 3.760, "4 KB zstd -19 + 112 KB Dict: 3.734 bpb", color="#c0392b", fontsize=8.3, fontweight="bold")

    pts_area = [
        # (name, area_7nm, bpb, color, marker, size, dx, dy)
        ("HW zstd -19\n(no dict)", 0.015, 4.123, "#7f8c8d", "s", 85, -14, 14),
        ("HW zstd -19\n+ 112K Dict", 0.052, 3.734, "#c0392b", "s", 110, 6, 10),
        ("DiffLogic\nMaxComp", 0.0028, 5.090, "#9b59b6", "^", 75, 8, -4),
        ("From-Scratch Evo\n4T NAND2 (3K)", rot_evo["rot_nand"]["area_total_with_lz_ac_7nm_mm2"], rot_evo["rot_nand"]["mean_ac_bpb_all10"], "#e67e22", "D", 75, 8, 8),
        ("From-Scratch Evo\n4T TG-MUX2 (3.1K)", rot_evo["rot_tgmux"]["area_total_with_lz_ac_7nm_mm2"], rot_evo["rot_tgmux"]["mean_ac_bpb_all10"], "#d35400", "D", 85, 8, -14),
        ("DWN Bitwise\n4K LUT6", dwn_bit["DWN_LUT6_4K"]["area_total_with_lz_ac_7nm_mm2"], dwn_bit["DWN_LUT6_4K"]["mean_ac_bpb_all10"], "#2980b9", "o", 80, 8, -10),
        ("DWN-Byte 16K\n+ SDC025 (Evo)", sdc16["dwn_byte16k_sdc025"]["area_total_with_lz_ac_7nm_mm2"], sdc16["dwn_byte16k_sdc025"]["mean_ac_bpb_all10"], "#16a085", "P", 105, -86, 12),
        ("DWN-Byte 16K\n+ SDC005 (II=1B)", sdc16["dwn_byte16k_sdc005"]["area_total_with_lz_ac_7nm_mm2"], sdc16["dwn_byte16k_sdc005"]["mean_ac_bpb_all10"], "#1abc9c", "P", 110, -86, -24),
        ("DWN-Byte 32K\n+ SDC025 (Evo)", sdc32["dwn_byte32k_sdc025"]["area_total_with_lz_ac_7nm_mm2"], sdc32["dwn_byte32k_sdc025"]["mean_ac_bpb_all10"], "#27ae60", "*", 170, 10, 4),
        ("DWN-Byte 32K\n+ SDC005 (Best!)", sdc32["dwn_byte32k_sdc005"]["area_total_with_lz_ac_7nm_mm2"], sdc32["dwn_byte32k_sdc005"]["mean_ac_bpb_all10"], "#1e8449", "*", 220, 10, -24),
        ("Rolled Ternary\nW1.58A4 (1.4M)", 0.112, 2.994, "#34495e", "v", 95, -55, 12),
        ("Unrolled Ternary\nW1.58A4 CSE+CSA", 1.170, 2.994, "#2c3e50", "v", 95, -82, -24),
    ]
    for lbl, x, y, c, mk, sz, dx, dy in pts_area:
        ax.scatter([x], [y], color=c, marker=mk, s=sz, zorder=5, edgecolors="black", linewidths=0.7)
        arr = dict(arrowstyle="-", color="#888", lw=0.7) if "16K" in lbl else None
        ax.annotate(lbl, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=7.6,
                    arrowprops=arr,
                    fontweight="bold" if "Best!" in lbl or "112K" in lbl else "normal",
                    color=c if "Best!" in lbl or "112K" in lbl else "#222")

    # Shade domination region over HW zstd + 112K Dict
    ax.axvspan(0.0018, 0.052, ymin=0, ymax=(3.734 - 2.75) / (5.35 - 2.75), color="#2ecc71", alpha=0.08)
    ax.text(0.0021, 2.86, "STRICTLY BEATS HW zstd + 112KB Dict\n(Better bpb AND Smaller 7nm Silicon!)", color="#1e8449", fontsize=8.0, fontweight="bold")
    ax.set_xscale("log")
    ax.set_xlim(0.0018, 2.2)
    ax.set_ylim(2.75, 5.35)
    ax.set_xlabel("Total 7 nm ASIC Silicon Area (mm², incl. LZ77 + Entropy Coder)")
    ax.set_ylabel("Verified Lossless 4 KB Compression (bpb, all-10 avg ↓)")
    ax.set_title("(A) 4 KB Lossless Compression vs. 7 nm ASIC Silicon Area")

    # =========================================================================
    # Panel B: All-10 Lossless 4KB bpb vs Total 7nm System Energy (pJ/B)
    # =========================================================================
    ax = axs[0, 1]
    ax.axhline(4.123, color="#7f8c8d", ls="--", lw=1.2, alpha=0.8)
    ax.axhline(3.734, color="#c0392b", ls="-.", lw=1.5, alpha=0.85)

    pts_eng = [
        ("HW zstd -19\n+ 112K Dict (Enc)", 11.1, 3.734, "#c0392b", "s", 110, 7, 10),
        ("DiffLogic\nMaxComp", 3.51, 5.090, "#9b59b6", "^", 75, 7, -3),
        ("From-Scratch Evo\n4T TG-MUX2", rot_evo["rot_tgmux"]["total_dyn_with_lz_ac_pj_7nm"], rot_evo["rot_tgmux"]["mean_ac_bpb_all10"], "#d35400", "D", 85, 7, -5),
        ("DWN Bitwise\n4K LUT6", dwn_bit["DWN_LUT6_4K"]["total_dyn_with_lz_ac_pj_7nm"], dwn_bit["DWN_LUT6_4K"]["mean_ac_bpb_all10"], "#2980b9", "o", 80, 7, 4),
        ("DWN-Byte 16K\n(Std CMOS)", sdc16["dwn_byte16k_sdc005"]["total_dyn_with_lz_ac_pj_7nm"], sdc16["dwn_byte16k_sdc005"]["mean_ac_bpb_all10"], "#1abc9c", "P", 105, 8, -4),
        ("DWN-Byte 16K\n(Fused StrongARM\n+ BIST 1.25V est.)", 9.8, sdc16["dwn_byte16k_sdc005"]["mean_ac_bpb_all10"], "#0e6251", "P", 130, -108, -18),
        ("DWN-Byte 32K\n+ SDC005 (Std CMOS)", sdc32["dwn_byte32k_sdc005"]["total_dyn_with_lz_ac_pj_7nm"], sdc32["dwn_byte32k_sdc005"]["mean_ac_bpb_all10"], "#1e8449", "*", 210, 9, -12),
        ("DWN-Byte 32K\n(Fused StrongARM\n+ BIST 1.25V est.)", 18.2, sdc32["dwn_byte32k_sdc005"]["mean_ac_bpb_all10"], "#145a32", "*", 190, -20, -48),
        ("Rolled Ternary\nW1.58A4", 857.0, 2.994, "#34495e", "v", 95, -75, 12),
        ("Unrolled Ternary\nW1.58A4 CSE+CSA", 4273.0, 2.994, "#2c3e50", "v", 95, -92, -24),
    ]
    ax.annotate("", xy=(9.8, 3.593), xytext=(26.6, 3.593), arrowprops=dict(arrowstyle="->", color="#0e6251", lw=1.6, ls="--"))
    ax.annotate("", xy=(18.2, 3.491), xytext=(53.5, 3.491), arrowprops=dict(arrowstyle="->", color="#145a32", lw=1.6, ls="--"))
    for lbl, x, y, c, mk, sz, dx, dy in pts_eng:
        ax.scatter([x], [y], color=c, marker=mk, s=sz, zorder=5, edgecolors="black", linewidths=0.7)
        arr = dict(arrowstyle="-", color="#0e6251", lw=0.7) if "Fused" in lbl else None
        ax.annotate(lbl, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=7.5,
                    arrowprops=arr,
                    fontweight="bold" if "Fused" in lbl or "112K" in lbl else "normal",
                    color=c if "Fused" in lbl or "112K" in lbl else "#222")

    ax.set_xscale("log")
    ax.set_xlim(1.5, 8000)
    ax.set_ylim(2.75, 5.35)
    ax.set_xlabel("Total 7 nm System Energy (pJ/Byte, incl. LZ77 + Entropy Coder)")
    ax.set_ylabel("Verified Lossless 4 KB Compression (bpb, all-10 avg ↓)")
    ax.set_title("(B) 4 KB Lossless Compression vs. 7 nm Energy (Std CMOS → Fused SPICE)")

    # =========================================================================
    # Panel C: Real ngspice 42 BSIM3v3 (130nm) Cell & Coupled-Macro Energy
    # =========================================================================
    ax = axs[1, 0]
    ng = spice_cal["ngspice_circuits"]
    labels = [
        "AOI21\n(6T)",
        "TGMUX2\n(6T)",
        "NAND2\n(4T)",
        "NAND-MUX\n(16T)",
        "StrongARM\nCapPop8\n(16T)",
        "Digital\nPop8\n(120T)",
        "Fused 8xTG\nStrongARM\n(47T, Opt)",
        "Digital 8xMUX\nWallacePop8\n(248T)",
    ]
    e_tt = [
        ng["AOI21_6T"]["corners"]["TT_1.8V_27C"]["e_per_transition_fJ_130nm"],
        ng["TGMUX2_6T"]["corners"]["TT_1.8V_27C"]["e_per_transition_fJ_130nm"],
        ng["NAND2_4T"]["corners"]["TT_1.8V_27C"]["e_per_transition_fJ_130nm"],
        ng["MUX2_NAND16T"]["corners"]["TT_1.8V_27C"]["e_per_transition_fJ_130nm"],
        ng["StrongARM_CapPop8_16T"]["corners"]["TT_1.8V_27C"]["e_per_transition_fJ_130nm"],
        ng["Digital_Pop8_120T"]["corners"]["TT_1.8V_27C"]["e_per_transition_fJ_130nm"],
        fused["Fused_8xTG_StrongARM_47T_Opt"]["corners"]["TT_1.8V_27C"]["e_per_decision_fJ_130nm"],
        fused["Digital_8xMUX_WallacePop8_248T"]["corners"]["TT_1.8V_27C"]["e_per_decision_fJ_130nm"],
    ]
    e_low = [
        ng["AOI21_6T"]["corners"]["NearThresh_0.85V"]["e_per_transition_fJ_130nm"],
        ng["TGMUX2_6T"]["corners"]["NearThresh_0.85V"]["e_per_transition_fJ_130nm"],
        ng["NAND2_4T"]["corners"]["NearThresh_0.85V"]["e_per_transition_fJ_130nm"],
        ng["MUX2_NAND16T"]["corners"]["NearThresh_0.85V"]["e_per_transition_fJ_130nm"],
        ng["StrongARM_CapPop8_16T"]["corners"]["NearThresh_0.85V"]["e_per_transition_fJ_130nm"],
        ng["Digital_Pop8_120T"]["corners"]["NearThresh_0.85V"]["e_per_transition_fJ_130nm"],
        fused["Fused_8xTG_StrongARM_47T_Opt"]["corners"]["BIST_1.25V_27C"]["e_per_decision_fJ_130nm"],
        fused["Digital_8xMUX_WallacePop8_248T"]["corners"]["BIST_1.25V_27C"]["e_per_decision_fJ_130nm"],
    ]
    x = np.arange(len(labels))
    w = 0.38
    b1 = ax.bar(x - w/2, e_tt, w, label="1.80 V TT (27°C)", color="#2980b9", edgecolor="black", linewidth=0.6)
    b2 = ax.bar(x + w/2, e_low, w, label="Low-V (0.85 V NT / 1.25 V BIST)", color="#27ae60", edgecolor="black", linewidth=0.6)
    ax.set_yscale("log")
    ax.set_ylim(0.5, 1600)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.0)
    ax.set_ylabel("Real ngspice 42 Energy (fJ/op @ 130 nm, log ↓)")
    ax.set_title("(C) Real ngspice 42 BSIM3v3: Standard Cells vs. Fused Coupled Macros")
    ax.legend(loc="upper left", fontsize=8.5)
    for rect in list(b1) + list(b2):
        h = rect.get_height()
        ax.text(rect.get_x() + rect.get_width()/2, h * 1.12, f"{h:.1f}", ha="center", va="bottom", fontsize=7.0, rotation=0)
    ax.annotate("13.4× lower @ 1.8V\n35.8× w/ BIST 1.25V!", xy=(6, 52.7), xytext=(4.3, 850),
                arrowprops=dict(arrowstyle="->", color="#c0392b", lw=1.4), fontsize=8.2, fontweight="bold", color="#c0392b")

    # =========================================================================
    # Panel D: Real ngspice 42 Monte Carlo (sigma_Vt=40mV) BIST Yield vs Energy
    # =========================================================================
    ax = axs[1, 1]
    mc = spice_cal["strongarm_mc_bist_sweep"]
    vdds = [mc[k]["vdd"] for k in ("1.80V", "1.35V", "1.25V", "1.15V", "0.95V")]
    yields = [mc[k]["yield_pct"] for k in ("1.80V", "1.35V", "1.25V", "1.15V", "0.95V")]
    engs = [mc[k]["avg_e_per_decision_fJ_130nm"] for k in ("1.80V", "1.35V", "1.25V", "1.15V", "0.95V")]

    ax2 = ax.twinx()
    l1 = ax.plot(vdds, yields, "o-", color="#27ae60", lw=2.3, ms=8, label="Tile Yield (% passing 1-LSB 5/8 vs 3/8)")
    l2 = ax2.plot(vdds, engs, "s--", color="#c0392b", lw=2.3, ms=8, label="Real SPICE Energy (fJ/decision @ 130nm)")
    ax.invert_xaxis()
    ax.set_ylim(-5, 112)
    ax2.set_ylim(0, 48)
    ax.set_xlabel("Supply Voltage Vdd (V, decreasing → aggressive scaling)")
    ax.set_ylabel("Monte Carlo Tile Yield (% pass, N=32, σVt=40 mV)", color="#1e8449")
    ax2.set_ylabel("Energy per 8-Input Popcount Decision (fJ @ 130 nm)", color="#c0392b")
    ax.set_title("(D) Real ngspice Monte Carlo: Startup BIST Tile-Disabling Sweet Spot")

    # Highlight 1.25V BIST sweet spot (place box cleanly in open upper-middle space!)
    ax.axvline(1.25, color="#f39c12", ls=":", lw=2.0)
    ax.annotate(
        "BIST Sweet Spot (1.25 V):\n93.8% yield (mask 6.2% outlier tiles)\n→ 14.1 fJ (2.78× lower vs 1.80 V,\n   29.8× lower vs Digital Pop8!)",
        xy=(1.25, 93.8), xytext=(1.77, 25),
        arrowprops=dict(arrowstyle="->", color="#d35400", lw=1.6),
        bbox=dict(boxstyle="round,pad=0.35", fc="#fef9e7", ec="#f39c12", lw=1.2, alpha=0.96),
        fontsize=8.1, fontweight="bold", color="#7e5109",
    )
    lines = l1 + l2
    ax.legend(lines, [l.get_label() for l in lines], loc="lower left", fontsize=8.3)

    plt.suptitle(
        "Overnight Silicon-Aware Lossless 4 KB Compression: Scaled DWN-Byte LUT6, SDC/Evolution, Yosys+ABC & Real ngspice 42",
        fontsize=13, fontweight="bold", y=0.992,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.975])
    out_res = RES / "overnight_pareto_complete.png"
    out_art = ART / "overnight_pareto_complete.png"
    plt.savefig(out_res, dpi=180)
    shutil.copy2(out_res, out_art)
    print(f"Saved publication plot -> {out_res} and {out_art}")


if __name__ == "__main__":
    main()
