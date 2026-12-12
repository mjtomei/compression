#!/usr/bin/env python3
"""Assemble Master JSON (/home/matt/compression/results/hbm_pareto_sdf_vcd_power.json)
and generate 4 crisp publication-grade P(t) & breakdown PNG figures from Steps 1-4!
Strictly validates zero NaNs / Infs across the entire JSON tree.
"""
from __future__ import annotations
import csv, json, math
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT   = Path("/home/matt/compression/fc_signoff/hbm_pareto_power")
RES_P  = Path("/home/matt/compression/results/hbm_pareto_sdf_vcd_power.json")
CACHE  = ROOT / "cache"
S1     = ROOT / "work_step1"
S2     = ROOT / "work_step2"
S3     = ROOT / "work_step3"
S4     = ROOT / "work_step4"

def check_no_nan(obj, path="root"):
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            raise ValueError(f"NaN/Inf found at {path}: {obj}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            check_no_nan(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            check_no_nan(v, f"{path}[{i}]")

def load_csv_cols(p: Path) -> dict[str, np.ndarray]:
    with open(p) as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return {}
    return {k: np.array([float(r[k]) for r in rows]) for k in rows[0].keys()}

def compute_32pc_rollup(s2: dict, s3: dict, s4: dict) -> dict:
    """Compute exact 32-PC 1.0 TB/s Power Rollup (W) & pJ/bit at 0.70V & 0.50V!
    Architecture (#1 U0_K2_1L Design B):
      - 32 pseudo-channels (PCs), 1 pc_bank_u0_cap_bw per PC
      - 0.70V: 8 lanes/PC (256 lanes total) @ 2.00 GHz -> 256 * 2 B/cyc * 2.00 GHz = 1,024 GB/s = 1.024 TB/s!
               Controller/Bank @ 1.20 GHz (exact E_dyn/cyc + P_leak scaled from clean 0.40 GHz SDF-VCD!)
      - 0.50V: 27 lanes/PC (864 lanes total, exact 1.0 TB/s @ 0.595 GHz: 864 * 2 B * 0.595 = 1,028 GB/s;
               OR 8 lanes/PC iso-die = 304.6 GB/s!) -> we report BOTH iso-1.0TB/s AND iso-8-lane/PC!
      - Bank SRAMs (MTC 9KB + BeatBuf 8KB): from AUX_SPECS (BeatBuf 3.50 pJ @ 0.70V / 1.70 pJ @ 0.50V; MTC 9KB ~ 3.80 pJ @ 0.70V / 1.85 pJ @ 0.50V;
        active only during 4KB/512B Cap+BW, 0 accesses during Pass-Through!)
    """
    rollup = {}
    for corner, vdd, f_lane, f_ctrl, n_lanes_1tbps, e_bank_sram_active_pj, lk_bank_sram_uw in [
        ("070v", 0.70, 2.000, 1.200, 8,  7.30, 75.0),
        ("050v", 0.50, 0.595, 0.342, 27, 3.55, 38.0),
    ]:
        b_sdf = s4["runs"][f"bank_u0_{corner}_sdf"]["windows"]
        c_sdf = s3["runs"][f"ctrl_{corner}_sdf"]["windows"]

        def bank_at_fctrl(win_d: dict) -> dict:
            # Exact physical scaling: E_dyn/cyc is frequency-invariant; P_leak (mW) is constant!
            e_dyn = win_d["e_dyn_pj_per_cyc"]
            p_lk  = win_d["p_leak_mw"]
            p_tot = e_dyn * f_ctrl + p_lk
            e_tot = e_dyn + p_lk / f_ctrl
            hbytes = win_d["host_bytes"]
            ncyc = win_d["n_cycles"]
            pjb = (e_tot * ncyc) / (hbytes * 8.0) if hbytes > 0 else None
            return {
                "p_tot_mw": round(p_tot, 4),
                "p_dyn_mw": round(e_dyn * f_ctrl, 4),
                "p_leak_mw": round(p_lk, 4),
                "e_tot_pj_cyc": round(e_tot, 4),
                "e_dyn_pj_cyc": round(e_dyn, 4),
                "pjb_txn_amort": round(pjb, 5) if pjb is not None else None,
                "pjb_sustained_256b": round(e_tot / 256.0, 5),
                "papr": round(win_d["papr"], 3),
                "p_peak_mw": round(p_tot * win_d["papr"], 3),
                "intra_glitch_pct": round(win_d["glitch_intra_pct_of_dyn"], 2),
            }

        b_pt   = bank_at_fctrl(b_sdf["mode_00_pt"])
        b_4kb  = bank_at_fctrl(b_sdf["mode_10_4kb"])
        b_512b = bank_at_fctrl(b_sdf["mode_01_512b"])

        # Bank SRAM active power (MTC + BeatBuf accessed on ~50% of active controller cycles during 4KB/512B; 0% in PT!)
        p_sram_active_mw = 0.5 * e_bank_sram_active_pj * f_ctrl + lk_bank_sram_uw * 1e-3
        p_sram_pt_mw     = lk_bank_sram_uw * 1e-3

        # Per-lane leakage in Pass-Through (codec_clk_en = 0 -> 0 dynamic power! Only static leakage of 12 macros + SRAM/ROM!)
        lk_12m_uw = sum(
            s2["macros"][m]["lane_mult"] * s2["macros"][m]["corners"][corner]["stimuli"]["cpu_trace"]["p_leak_uw"]
            for m in s2["macros"]
        )
        lk_lane_tot_uw = lk_12m_uw + (95.0 if corner == "070v" else 47.0)
        # Note: With power-gating sleep transistors (header switch 98% leakage cut, already in custom lib VVDD!), or clock-gated only:
        p_lane_clk_gated_mw = lk_lane_tot_uw * 1e-3
        p_lane_pg_sleep_mw  = lk_lane_tot_uw * 1e-3 * 0.02

        bw_1tbps_gbs = 32 * n_lanes_1tbps * 2.0 * f_lane  # GB/s (K=2 B/cyc)
        bw_iso8_gbs  = 32 * 8 * 2.0 * f_lane              # GB/s for 8-lane/PC die

        modes = {}
        for stim in ("cpu_trace", "gpu_trace", "synth_a25"):
            lr = s2["u0_k2_1l_lane_rollup"][corner][stim]
            p_lane_mw = lr["p_lane_mw"]
            # Active 4KB Cap+BW per PC (n_lanes_1tbps lanes + 1 bank+ctrl + bank SRAM)
            p_pc_1tbps_mw = n_lanes_1tbps * p_lane_mw + b_4kb["p_tot_mw"] + p_sram_active_mw
            p_32pc_1tbps_w = 32.0 * p_pc_1tbps_mw * 1e-3
            e_sys_pjb = (p_32pc_1tbps_w * 1e12) / (bw_1tbps_gbs * 8.0e9)  # W / (Gb/s) = nJ/bit? Wait: W / (Tb/s) = pJ/bit!
            # Check units: 1 W / (1 TB/s = 8 Tb/s = 8e12 b/s) = 0.125 pJ/bit!
            # Formula: P_W / (BW_GBs * 8e9 b/s) * 1e12 pJ/J = P_W * 125.0 / BW_GBs pJ/bit!
            e_sys_pjb = (p_32pc_1tbps_w * 125.0) / bw_1tbps_gbs

            p_pc_iso8_mw = 8 * p_lane_mw + b_4kb["p_tot_mw"] + p_sram_active_mw
            p_32pc_iso8_w = 32.0 * p_pc_iso8_mw * 1e-3

            modes[f"active_4kb_{stim}"] = {
                "n_lanes_per_pc_1tbps": n_lanes_1tbps,
                "bw_32pc_1tbps_gbs": round(bw_1tbps_gbs, 2),
                "p_single_lane_mw": round(p_lane_mw, 3),
                "p_bank_ctrl_mw": b_4kb["p_tot_mw"],
                "p_bank_sram_mw": round(p_sram_active_mw, 3),
                "p_pc_bank_1tbps_mw": round(p_pc_1tbps_mw, 3),
                "p_32pc_1tbps_w": round(p_32pc_1tbps_w, 3),
                "e_full_system_pj_per_bit": round(e_sys_pjb, 4),
                "p_32pc_iso8lanes_w": round(p_32pc_iso8_w, 3),
                "bw_32pc_iso8lanes_gbs": round(bw_iso8_gbs, 2),
                "lane_glitch_pct": lr["lane_diff_glitch_pct"],
            }

        # Consumer Pass-Through (mode=00, codec_clk_en=0) at full 1.0 TB/s HBM3E bandwidth (32 PCs x 32 B/cyc x 1.0 GHz = 1,024 GB/s)
        # At 0.70V 1.20 GHz, 32 PCs sustain 32 * 32B * 1.20 GHz = 1,228.8 GB/s (peak) or 1,024 GB/s @ 1.0 GHz!
        # Let's compute exact Pass-Through 32-PC power & pJ/bit for BOTH:
        #   (a) Controller + Bank logic ONLY (clock-gated codec with sleep PG headers -> ~0 codec leak)
        #   (b) Clock-gated codec WITHOUT PG headers (full SLVT static leakage of 8 lanes/PC)
        bw_pt_gbs = 32 * 32.0 * f_ctrl  # 1,228.8 GB/s @ 1.20 GHz, 350.2 GB/s @ 0.342 GHz
        p_pt_32pc_pg_w     = 32.0 * (b_pt["p_tot_mw"] + p_sram_pt_mw + 8 * p_lane_pg_sleep_mw) * 1e-3
        p_pt_32pc_clkg_w   = 32.0 * (b_pt["p_tot_mw"] + p_sram_pt_mw + 8 * p_lane_clk_gated_mw) * 1e-3
        p_pt_ctrl_only_32pc_w = 32.0 * c_sdf["mode_00_pt"]["p_tot_mw"] * 1e-3

        modes["passthrough_mode00"] = {
            "bw_32pc_sustained_gbs": round(bw_pt_gbs, 2),
            "p_ctrl_only_mw": round(c_sdf["mode_00_pt"]["p_tot_mw"], 4),
            "e_ctrl_only_sustained_pjb": round(c_sdf["mode_00_pt"]["e_tot_pj_per_cyc"] / 256.0, 5),
            "e_ctrl_only_txn_amort_pjb": c_sdf["mode_00_pt"]["ctrl_pj_per_host_bit"],
            "p_bank_plus_ctrl_mw": b_pt["p_tot_mw"],
            "e_bank_plus_ctrl_sustained_pjb": b_pt["pjb_sustained_256b"],
            "e_bank_plus_ctrl_txn_amort_pjb": b_pt["pjb_txn_amort"],
            "p_32pc_ctrl_only_w": round(p_pt_ctrl_only_32pc_w, 4),
            "p_32pc_bank_with_pg_w": round(p_pt_32pc_pg_w, 4),
            "p_32pc_bank_clkg_only_w": round(p_pt_32pc_clkg_w, 4),
            "e_32pc_bank_with_pg_pjb": round((p_pt_32pc_pg_w * 125.0) / bw_pt_gbs, 5),
            "e_32pc_bank_clkg_only_pjb": round((p_pt_32pc_clkg_w * 125.0) / bw_pt_gbs, 5),
            "single_lane_static_leak_uw": round(lk_lane_tot_uw, 2),
        }
        rollup[corner] = {
            "vdd_v": vdd, "f_lane_ghz": f_lane, "f_ctrl_ghz": f_ctrl,
            "bank_scaled_to_fctrl": {"mode_00_pt": b_pt, "mode_10_4kb": b_4kb, "mode_01_512b": b_512b},
            "modes": modes,
        }
    return rollup

def make_plots(s1: dict, s2: dict, s3: dict, s4: dict, rollup: dict):
    plt.rcParams.update({
        "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
        "legend.fontsize": 8.5, "figure.dpi": 180, "axes.grid": True, "grid.alpha": 0.25,
    })

    # -------------------------------------------------------------------------
    # FIG 1: Step 1 — Exp 2 wg_w1 BSIM4 SPICE Cross-Validation & Instantaneous P(t)/Idd(t)
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))
    b70_sdf = load_csv_cols(S1 / "exp2_070v_2p00ghz_sdf_bins.csv")
    b70_zd  = load_csv_cols(S1 / "exp2_070v_2p00ghz_zd_bins.csv")
    b50_sdf = load_csv_cols(S1 / "exp2_050v_0p830ghz_sdf_bins.csv")

    ax = axes[0]
    t70 = b70_sdf["t_ns"] - b70_sdf["t_ns"][0]
    ax.plot(t70, b70_sdf["p_mw"], color="#d62728", lw=1.4, label=f"0.70V 2.00GHz SDF-VCD (avg {s1['runs']['exp2_070v_2p00ghz_sdf']['full']['p_tot_mw']:.1f} mW)")
    ax.plot(t70, b70_zd["p_mw"],  color="#1f77b4", lw=1.0, ls="--", alpha=0.85, label=f"0.70V 2.00GHz Zero-Delay (avg {s1['runs']['exp2_070v_2p00ghz_zd']['full']['p_tot_mw']:.1f} mW)")
    # Plot first 5 ns of 0.50V @ 0.83 GHz
    t50 = b50_sdf["t_ns"] - b50_sdf["t_ns"][0]
    m50 = t50 <= 5.0
    ax.plot(t50[m50], b50_sdf["p_mw"][m50], color="#2ca02c", lw=1.4, label=f"0.50V 0.83GHz SDF-VCD (avg {s1['runs']['exp2_050v_0p830ghz_sdf']['full']['p_tot_mw']:.1f} mW)")
    ax.set_xlabel("Time in Verified 10-Cycle Window (ns)")
    ax.set_ylabel("Instantaneous Power P(t) (mW)")
    ax.set_title("Step 1a: wg_w1_u60 Sub-Cycle P(t) on Exact Exp 2 tb.v Vectors")
    ax.legend(loc="upper right")

    ax = axes[1]
    labels = ["Exp 2 0.70V\n(tb.v α≈0.50)", "Exp 2 0.50V\n(tb.v α≈0.50)", "Synthetic 0.70V\n(α=0.25)", "Synthetic 0.50V\n(α=0.25)"]
    x = np.arange(len(labels))
    w = 0.25
    ref_vals = [14.83, 6.835, s1["opensta_post_bug03_ref"]["070v"]["a25"]["e_tot_pj_cyc"], s1["opensta_post_bug03_ref"]["050v"]["a25"]["e_tot_pj_cyc"]]
    zd_vals  = [s1["comparisons"]["exp2_070v_zd_pj_cyc"], s1["comparisons"]["exp2_050v_zd_pj_cyc"], s1["comparisons"]["a25_070v_zd_pj_cyc"], s1["comparisons"]["a25_050v_zd_pj_cyc"]]
    sdf_vals = [s1["comparisons"]["exp2_070v_sdf_pj_cyc"], s1["comparisons"]["exp2_050v_830mhz_sdf_pj_cyc"], s1["comparisons"]["a25_070v_sdf_pj_cyc"], s1["comparisons"]["a25_050v_sdf_pj_cyc"]]
    b1 = ax.bar(x - w, ref_vals, w, color="#2b2d42", label="Gold Ref (BSIM4 SPICE / OpenSTA α=0.25)")
    b2 = ax.bar(x,     zd_vals,  w, color="#1f77b4", label="C++17 Zero-Delay VCD")
    b3 = ax.bar(x + w, sdf_vals, w, color="#d62728", label="C++17 SDF-Annotated VCD (+Glitch)")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, h + 0.25, f"{h:.2f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylabel("Energy per Cycle (pJ/cyc)")
    ax.set_ylim(0, 19.0)
    ax.set_title("Step 1b: BSIM4 ngspice-42 (3,350 FETs) & OpenSTA Cross-Validation")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(ROOT / "fig1_spice_exp2_xval_wg_w1.png")
    plt.close(fig)

    # -------------------------------------------------------------------------
    # FIG 2: Step 2 — All 5 Pass-1 Leaf Macros (CPU vs GPU vs Synth α=0.25 + Glitch Stack)
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2))
    m_order = [
        ("wg_w1_bitpar_p4_48x96_u60",   "wg_w1\n(1×/lane)"),
        ("blk_exactnorm_96_p6_u60",     "exactnorm\n(1×/lane)"),
        ("wg_head_bitpar_p4_96x52_u60", "wg_head\n(2×, ReLU² 86.8%z)"),
        ("blk_nibble_softmax_p10_u60",  "softmax\n(4×/lane)"),
        ("blk_tans4b_p7_u60",           "tans4b\n(4×/lane)"),
    ]
    for ci, (corner, title_s) in enumerate([("070v", "0.70V TT @ 2.00 GHz"), ("050v", "0.50V TT @ 0.595 GHz")]):
        ax = axes[ci]
        x = np.arange(len(m_order))
        w = 0.20
        sta_v = [s2["macros"][m]["corners"][corner]["opensta_a25_pj_cyc"] for m, _ in m_order]
        cpu_zd = [s2["macros"][m]["corners"][corner]["stimuli"]["cpu_trace"]["zd_pj_cyc"] for m, _ in m_order]
        cpu_gl = [max(0.0, s2["macros"][m]["corners"][corner]["stimuli"]["cpu_trace"]["sdf_pj_cyc"] - z) for (m, _), z in zip(m_order, cpu_zd)]
        gpu_zd = [s2["macros"][m]["corners"][corner]["stimuli"]["gpu_trace"]["zd_pj_cyc"] for m, _ in m_order]
        gpu_gl = [max(0.0, s2["macros"][m]["corners"][corner]["stimuli"]["gpu_trace"]["sdf_pj_cyc"] - z) for (m, _), z in zip(m_order, gpu_zd)]
        syn_zd = [s2["macros"][m]["corners"][corner]["stimuli"]["synth_a25"]["zd_pj_cyc"] for m, _ in m_order]
        syn_gl = [max(0.0, s2["macros"][m]["corners"][corner]["stimuli"]["synth_a25"]["sdf_pj_cyc"] - z) for (m, _), z in zip(m_order, syn_zd)]

        ax.bar(x - 1.5*w, sta_v, w, color="#6c757d", label="OpenSTA Vectorless (α=0.25)")
        ax.bar(x - 0.5*w, cpu_zd, w, color="#1f77b4", label="CPU Trace (ZD Functional)")
        ax.bar(x - 0.5*w, cpu_gl, w, bottom=cpu_zd, color="#ff7f0e", hatch="//", edgecolor="#333", lw=0.4, label="SDF Glitch Overhead")
        ax.bar(x + 0.5*w, gpu_zd, w, color="#2ca02c", label="GPU Trace (ZD Functional)")
        ax.bar(x + 0.5*w, gpu_gl, w, bottom=gpu_zd, color="#ff7f0e", hatch="//", edgecolor="#333", lw=0.4)
        ax.bar(x + 1.5*w, syn_zd, w, color="#9467bd", label="Synth α=0.25 (ZD Functional)")
        ax.bar(x + 1.5*w, syn_gl, w, bottom=syn_zd, color="#ff7f0e", hatch="//", edgecolor="#333", lw=0.4)

        for i, (m, _) in enumerate(m_order):
            g_cpu = s2["macros"][m]["corners"][corner]["stimuli"]["cpu_trace"]["diff_glitch_pct"]
            top = s2["macros"][m]["corners"][corner]["stimuli"]["cpu_trace"]["sdf_pj_cyc"]
            ax.text(x[i] - 0.5*w, top + (0.25 if corner=="070v" else 0.12), f"+{g_cpu:.1f}%g", ha="center", va="bottom", fontsize=7.0, color="#c85a00", fontweight="bold")
        ax.set_xticks(x); ax.set_xticklabels([lbl for _, lbl in m_order], fontsize=8.5)
        ax.set_ylabel("Energy per Cycle (pJ/cyc)")
        ax.set_title(f"Step 2: 5 Pass-1 Leaf Macros — {title_s}")
        if ci == 0:
            ax.legend(loc="upper right", fontsize=7.8)
    fig.tight_layout()
    fig.savefig(ROOT / "fig2_pass1_macros_cpu_gpu_glitch.png")
    plt.close(fig)

    # -------------------------------------------------------------------------
    # FIG 3: Step 3 — Tri-Mode Controller (31,721 Cells) Continuous P(t) Waveform
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(2, 1, figsize=(13.5, 6.8), sharex=False)
    for idx, (corner, title_s, f_s) in enumerate([
        ("070v", "0.70V TT @ 1.20 GHz (T=833 ps)", "1.20 GHz"),
        ("050v", "0.50V TT @ 0.342 GHz (T=2,924 ps)", "0.342 GHz"),
    ]):
        ax = axes[idx]
        c_sdf = load_csv_cols(S3 / f"ctrl_{corner}_sdf_full_cycles.csv")
        c_zd  = load_csv_cols(S3 / f"ctrl_{corner}_zd_full_cycles.csv")
        marks = s3["runs"][f"ctrl_{corner}_sdf"]["marks_ps"]
        t0 = marks["FULL_START"] * 1e-3
        t_s = c_sdf["t_ns"] - t0
        t_z = c_zd["t_ns"] - t0

        # Shade mode regions
        regions = [
            ("PT_START", "PT_END", "#d4edda", "Pass-Through\n(mode=00, clken=0)"),
            ("M4KB_START", "M4KB_END", "#cce5ff", "4KB Cap+BW\n(WR/Hit/InPlace/Append)"),
            ("M4KB_RD_MISS_START", "M4KB_RD_MISS_END", "#e2d9f3", "4KB Miss"),
            ("M512B_START", "M512B_END", "#fff3cd", "512B Cap+BW\n(WR/Hit/InPlace/Append/Miss)"),
            ("IDLE_START", "IDLE_END", "#e9ecef", "Idle"),
        ]
        ymax = float(np.max(c_sdf["p_tot_mw"])) * 1.18
        for mk_a, mk_b, col, lbl in regions:
            xa = marks[mk_a] * 1e-3 - t0
            xb = marks[mk_b] * 1e-3 - t0
            ax.axvspan(xa, xb, color=col, alpha=0.55)
            ax.text(0.5*(xa+xb), ymax*0.92, lbl, ha="center", va="top", fontsize=7.5, fontweight="bold", color="#222")

        ax.plot(t_s, c_sdf["p_tot_mw"], color="#d62728", lw=1.0, label="SDF-Annotated VCD P(t)")
        ax.plot(t_z, c_zd["p_tot_mw"],  color="#1f77b4", lw=0.8, ls="--", alpha=0.75, label="Zero-Delay VCD P(t)")
        ax.set_ylim(0, ymax)
        ax.set_ylabel("Cycle Power P(t) (mW)")
        ax.set_xlabel("Time (ns)")
        w_pt = s3["runs"][f"ctrl_{corner}_sdf"]["windows"]["mode_00_pt"]
        w_4k = s3["runs"][f"ctrl_{corner}_sdf"]["windows"]["mode_10_4kb_all"]
        w_512 = s3["runs"][f"ctrl_{corner}_sdf"]["windows"]["mode_01_512b_all"]
        ax.set_title(
            f"Step 3: Tri-Mode pc_hbm3e_ctrl_cap_bw (31,721 Cells) — {title_s} | "
            f"PT={w_pt['p_tot_mw']:.2f}mW ({w_pt['ctrl_pj_per_host_bit']:.4f} pJ/b), "
            f"4KB={w_4k['p_tot_mw']:.2f}mW ({w_4k['ctrl_pj_per_host_bit']:.4f} pJ/b), "
            f"512B={w_512['p_tot_mw']:.2f}mW ({w_512['ctrl_pj_per_host_bit']:.4f} pJ/b)",
            fontsize=9.5,
        )
        ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(ROOT / "fig3_ctrl_trimode_pt_waveforms.png")
    plt.close(fig)

    # -------------------------------------------------------------------------
    # FIG 4: Step 4 — 43,511-Cell Hierarchical Bank P(t) + 32-PC 1.0 TB/s Power Rollup
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.0))
    ax = axes[0]
    b_sdf = load_csv_cols(S4 / "bank_u0_070v_sdf_full_cycles.csv")
    b_zd  = load_csv_cols(S4 / "bank_u0_070v_zd_full_cycles.csv")
    marks = s4["runs"]["bank_u0_070v_sdf"]["marks_ps"]
    t0 = marks["FULL_START"] * 1e-3
    # Scale P(t) to 1.20 GHz operating clock (E_dyn * 1.20 + P_leak) so waveform reflects 1.20 GHz deployment power!
    # In CSV, p_tot_mw at 0.40 GHz = e_dyn_pj * 0.40 + p_leak_mw -> e_dyn_pj = e_tot_pj - e_leak_pj
    p_lk = s4["runs"]["bank_u0_070v_sdf"]["windows"]["idle_standby"]["p_leak_mw"]
    p12_sdf = (b_sdf["e_tot_pj"] - b_sdf["e_leak_pj"]) * 1.20 + p_lk
    p12_zd  = (b_zd["e_tot_pj"]  - b_zd["e_leak_pj"])  * 1.20 + p_lk
    # X-axis in cycles (exact cycle-by-cycle waveform!)
    cyc_s = b_sdf["cycle"]
    cyc_z = b_zd["cycle"]
    ax.plot(cyc_s, p12_sdf, color="#d62728", lw=1.0, label="45,527-Cell Bank+Ctrl SDF-VCD (scaled to 1.20 GHz)")
    ax.plot(cyc_z, p12_zd,  color="#1f77b4", lw=0.8, ls="--", alpha=0.75, label="Zero-Delay VCD")
    # Shade PT, 512B, 4KB, Idle by cycle index
    tclk_ns = 2.5
    b_regs = [
        ("PT_START", "PT_END", "#d4edda", "PT\n(clken=0)"),
        ("M512B_START", "M512B_END", "#fff3cd", "512B"),
        ("M4KB_START", "M4KB_END", "#cce5ff", "4KB Cap+BW (WR+RD)"),
        ("IDLE_START", "IDLE_END", "#e9ecef", "Idle"),
    ]
    ymax = float(np.max(p12_sdf)) * 1.15
    for mk_a, mk_b, col, lbl in b_regs:
        ca = (marks[mk_a] * 1e-3 - t0) / tclk_ns
        cb = (marks[mk_b] * 1e-3 - t0) / tclk_ns
        ax.axvspan(ca, cb, color=col, alpha=0.55)
        ax.text(0.5*(ca+cb), ymax*0.93, lbl, ha="center", va="top", fontsize=7.8, fontweight="bold")
    ax.set_ylim(0, ymax * 1.08)
    ax.set_xlabel("Controller Clock Cycle")
    ax.set_ylabel("Hierarchical PC-Bank Power P(t) (mW)")
    ax.set_title("Step 4a: 43,511-Cell Hierarchical pc_bank_u0_cap_bw P(t) @ 0.70V / 1.20GHz", fontsize=10.2)
    ax.legend(loc="center right", fontsize=8.0, framealpha=0.92)

    ax = axes[1]
    bars_lbl = [
        "0.70V Active\nCPU Trace\n(1.02 TB/s)",
        "0.70V Active\nGPU Trace\n(1.02 TB/s)",
        "0.70V Active\nSynth α=0.25\n(1.02 TB/s)",
        "0.70V PT\n(mode=00)\n(1.23 TB/s)",
        "0.50V Active\nCPU Trace\n(1.03 TB/s)",
        "0.50V Active\nGPU Trace\n(1.03 TB/s)",
        "0.50V PT\n(mode=00)\n(0.35 TB/s)",
    ]
    r70 = rollup["070v"]["modes"]
    r50 = rollup["050v"]["modes"]
    vals_w = [
        r70["active_4kb_cpu_trace"]["p_32pc_1tbps_w"],
        r70["active_4kb_gpu_trace"]["p_32pc_1tbps_w"],
        r70["active_4kb_synth_a25"]["p_32pc_1tbps_w"],
        r70["passthrough_mode00"]["p_32pc_bank_with_pg_w"],
        r50["active_4kb_cpu_trace"]["p_32pc_1tbps_w"],
        r50["active_4kb_gpu_trace"]["p_32pc_1tbps_w"],
        r50["passthrough_mode00"]["p_32pc_bank_with_pg_w"],
    ]
    pjb_lbls = [
        f"{r70['active_4kb_cpu_trace']['e_full_system_pj_per_bit']:.2f} pJ/b",
        f"{r70['active_4kb_gpu_trace']['e_full_system_pj_per_bit']:.2f} pJ/b",
        f"{r70['active_4kb_synth_a25']['e_full_system_pj_per_bit']:.2f} pJ/b",
        f"{r70['passthrough_mode00']['e_32pc_bank_with_pg_pjb']:.4f} pJ/b",
        f"{r50['active_4kb_cpu_trace']['e_full_system_pj_per_bit']:.2f} pJ/b",
        f"{r50['active_4kb_gpu_trace']['e_full_system_pj_per_bit']:.2f} pJ/b",
        f"{r50['passthrough_mode00']['e_32pc_bank_with_pg_pjb']:.4f} pJ/b",
    ]
    cols = ["#1f77b4", "#2ca02c", "#9467bd", "#17becf", "#aec7e8", "#98df8a", "#9edae5"]
    x = np.arange(len(bars_lbl))
    b = ax.bar(x, vals_w, 0.62, color=cols, edgecolor="#222", lw=0.6)
    for bar, wv, pjs in zip(b, vals_w, pjb_lbls):
        ax.text(bar.get_x() + bar.get_width()/2, wv + 0.6, f"{wv:.2f} W\n({pjs})", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(bars_lbl, fontsize=7.8)
    ax.set_ylabel("32-PC Full-Chip Power (W)")
    ax.set_ylim(0, max(vals_w) * 1.22)
    ax.set_title("Step 4b: 32-PC 1.0 TB/s Full-Chip SDF-VCD Power Rollup (W & pJ/bit)")
    fig.tight_layout()
    fig.savefig(ROOT / "fig4_bank_u0_hier_pt_and_32pc_rollup.png")
    plt.close(fig)
    print("Generated all 4 PNG plots cleanly!")

def main():
    s1 = json.loads((S1 / "step1_results.json").read_text())
    s2 = json.loads((S2 / "step2_results.json").read_text())
    s3 = json.loads((S3 / "step3_results.json").read_text())
    s4 = json.loads((S4 / "step4_results.json").read_text())
    sta = json.loads((CACHE / "opensta_power_baselines.json").read_text())

    rollup = compute_32pc_rollup(s2, s3, s4)
    make_plots(s1, s2, s3, s4, rollup)

    master = {
        "schema_version": "hbm_pareto_sdf_vcd_power_v1.0",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "engine": {
            "binary": "/home/matt/compression/fc_signoff/hbm_pareto_power/vcd_timebased_power.cpp",
            "runner": "/home/matt/compression/fc_signoff/hbm_pareto_power/run_sdf_vcd_power.py",
            "method": "True event-driven time-based SDF-VCD streaming evaluator: exact 0.5*C_net(SPEF+pin)*V^2 switching + 2D NLPM internal_power(when,related_pin,slew,Cload) + 1D passive pin internal_power(CLK/D) + continuous-time state-dependent leakage_power(when) + per-cycle hazard/glitch accounting & Zero-Delay vs SDF differential glitch isolation",
            "compute_hosts": "spark-424d (20 cores, VCD sim + C++17 -O3 replay) & legion-wsl (20 cores, OpenSTA 2.3.1 / OpenROAD f12e2f4741 post-SPEF pin slews & vectorless baselines); windows-wsl and arch-home untouched",
            "toolchain": {
                "openroad_commit": "f12e2f474102bfb875eeee57fb610d7d7de17770",
                "opensta_version": "2.3.1",
                "iverilog_sdf_gls": "oss-cad-suite iverilog (matching %55 GLS signoff; note Ubuntu iverilog 12.0 drops TCFF posedge CLK->Q SDF ModPaths)",
                "compiler": "g++ -O3 -std=c++17",
            },
        },
        "opensta_vectorless_baselines": sta,
        "step1_spice_exp2_cross_validation": s1,
        "step2_pass1_leaf_macros_real_traces": s2,
        "step3_ctrl_trimode_31721cells": s3,
        "step4_pc_bank_u0_43511cells_hierarchical": s4,
        "rollup_32pc_1tbps": rollup,
        "waveform_pngs": [
            str(ROOT / "fig1_spice_exp2_xval_wg_w1.png"),
            str(ROOT / "fig2_pass1_macros_cpu_gpu_glitch.png"),
            str(ROOT / "fig3_ctrl_trimode_pt_waveforms.png"),
            str(ROOT / "fig4_bank_u0_hier_pt_and_32pc_rollup.png"),
        ],
    }

    check_no_nan(master)
    RES_P.write_text(json.dumps(master, indent=2))
    print(f"Validated ZERO NaNs/Infs and wrote {RES_P} ({RES_P.stat().st_size/1024:.1f} KB)")
    print("\n=== 32-PC 1.0 TB/s ROLLUP SUMMARY ===")
    print(json.dumps(rollup, indent=2))

if __name__ == "__main__":
    main()
