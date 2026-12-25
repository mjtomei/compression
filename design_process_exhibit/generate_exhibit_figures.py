#!/usr/bin/env python3
"""
Generate publication-quality draft exhibit figures (PNG, SVG, PDF) directly from
the cutoff-locked measured telemetry + fitted parametric PERT / critical-path /
empirical-literature-calibration datasets in design_process_exhibit/data/.

Outputs:
  1. figures/fig_design_process_speedup.{png,svg,pdf}     (Main 4-panel exhibit)
  2. figures/fig_work_package_and_sensitivity.{png,svg,pdf} (8-WP PERT + 5x5 Gap/Pad heatmap)
  3. figures/fig_empirical_complexity_fit.{png,svg,pdf}   (Two-axis complexity OLS fit vs published tapeouts)
"""
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D

ROOT = "/home/matt/compression/design_process_exhibit"
DATA = os.path.join(ROOT, "data")
FIGS = os.path.join(ROOT, "figures")
os.makedirs(FIGS, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.titlesize": 9.6,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.3,
    "axes.edgecolor": "#4B5563",
    "axes.linewidth": 0.75,
    "xtick.labelsize": 7.6,
    "ytick.labelsize": 7.6,
    "legend.fontsize": 6.9,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.dpi": 300,
})

C_NAVY = "#1E3A5F"
C_STEEL = "#3B7EA1"
C_TEAL = "#0F766E"
C_CRIMSON = "#B91C1C"
C_AMBER = "#C27803"
C_SLATE = "#64748B"
C_CF_BG = "#F6F3EC"
C_CF_BORDER = "#B45309"


def load_all():
    with open(os.path.join(DATA, "timing_and_interaction_metrics.json")) as f:
        timing = json.load(f)
    with open(os.path.join(DATA, "sourced_event_ledger.json")) as f:
        ledger = json.load(f)
    with open(os.path.join(DATA, "evidence_coverage.json")) as f:
        cov = json.load(f)
    with open(os.path.join(DATA, "fitted_parametric_model.json")) as f:
        fitm = json.load(f)
    return timing, ledger, cov, fitm


def layer_y_span(ev):
    d = ev["direction"]
    mapping = {
        "ML -> Circuits": (3.0, 2.0),
        "ML -> Circuits -> Layout": (3.0, 1.0),
        "Arch <-> ML": (0.0, 3.0),
        "Circuits -> ML": (2.0, 3.0),
        "Circuits <-> Layout": (2.0, 1.0),
        "Circuits -> Layout": (2.0, 1.05),
        "Layout / Arch -> ML": (0.5, 3.0),
        "Arch -> ML": (0.0, 3.0),
        "Layout / Arch -> Microarch": (0.2, 1.15),
        "Circuits / Layout -> Microarch": (2.0, 1.0),
        "Verification -> Layout": (0.85, 1.35),
        "Circuits -> Microarch": (2.0, 1.1),
        "Signoff (SDF-GLS) -> Circuits / Layout": (1.0, 2.0),
        "Signoff (SDF-GLS) -> Layout": (0.85, 1.35),
        "Audit (Monograph) -> Full Stack": (0.0, 3.0),
        "Arch -> Microarch": (0.0, 1.1),
        "Verification / SDF-GLS -> Microarch / Layout": (0.15, 1.25),
        "Arch + Signoff -> Microarch": (0.0, 1.2),
        "ML -> Layout": (3.0, 1.0),
        "Circuits (BSIM4) -> Layout": (2.0, 1.0),
        "Circuits (SRAM) -> Layout": (2.0, 1.12),
        "Circuits (MC Tail) -> Microarch / Arch": (2.0, 0.2),
        "Signoff (A7) -> Circuits / Layout": (0.95, 2.10),
        "Signoff / MC -> Circuits / Layout": (1.1, 2.05),
        "ML / Verification -> Circuits / Layout": (3.0, 1.2),
        "Layout -> Microarch -> Arch": (1.0, 0.0),
        "Full-Stack Silicon -> Arch": (2.1, 0.0),
        "Physical Layout <-> SDF-GLS": (1.0, 2.0),
        "Power Audit -> Computer Arch <-> RTL Sim": (2.0, 0.0),
        "Power Audit -> Physical Layout <-> SDF-GLS": (2.0, 1.0),
        "SDF-GLS -> Physical Layout -> SDF-GLS": (1.9, 1.05),
        "Paper Audit -> ML Eval <-> Computer Arch": (0.0, 3.0),
    }
    return mapping.get(d, (1.5, 1.5))


def make_main_exhibit(timing, ledger, cov, fitm):
    fig = plt.figure(figsize=(15.5, 10.2))
    gs = fig.add_gridspec(
        2, 2,
        height_ratios=[1.16, 1.04],
        width_ratios=[1.22, 1.0],
        hspace=0.39,
        wspace=0.28,
        left=0.068, right=0.972, top=0.900, bottom=0.125,
    )

    fig.suptitle(
        "Design-Process Quantification: Rapid Cross-Layer Iteration, Closure Backtracks & Speedup (Draft Exhibit)",
        fontsize=12.4, fontweight="bold", color="#111827", y=0.968,
    )
    fig.text(
        0.5, 0.935,
        f"Pairs with Monograph Fig. 1 (4-level feedback loop)  •  Measured logs: {cov['agy_sessions_included']} AGY + {cov['claude_sessions_included']} Claude sessions (excl. waferscale/analog/curriculum), {cov['git_commits_total']} git commits (Nov 27 – Dec 25, 2026)  •  Final Rev-3",
        ha="center", va="center", fontsize=7.5, color="#4B5563",
    )

    # =========================================================================
    # PANEL A: Cross-Layer Iteration & Reversal Timeline [MEASURED]
    # =========================================================================
    axA = fig.add_subplot(gs[0, 0])
    axA.set_title("A. Cross-Layer Iterations, Reversals & Closure Backtracks Across 4 Levels  [MEASURED]", loc="left", pad=8)

    for y, col in [(3, "#EEF2FF"), (2, "#ECFDF5"), (1, "#EFF6FF"), (0, "#FEF3C7")]:
        axA.axhspan(y - 0.44, y + 0.44, color=col, alpha=0.55, zorder=0)

    style_map = {
        "Reversal": ("D", C_CRIMSON, 56, 5),
        "Re-Layout / Silicon ECO": ("s", C_NAVY, 50, 4),
        "Cross-Layer Iteration": ("o", C_TEAL, 44, 3),
    }

    display_x = [ev["day_offset"] for ev in ledger]
    for i in range(1, len(display_x)):
        if display_x[i] - display_x[i - 1] < 0.16:
            display_x[i] = display_x[i - 1] + 0.16

    for ev, dx in zip(ledger, display_x):
        y0, y1 = layer_y_span(ev)
        mk, col, sz, z = style_map[ev["type"]]
        axA.annotate(
            "", xy=(dx, y1), xytext=(dx, y0),
            arrowprops=dict(
                arrowstyle="-|>,head_length=0.33,head_width=0.19",
                color=col, lw=1.1 if ev["is_reversal"] else 0.85,
                alpha=0.70, shrinkA=3, shrinkB=4,
            ),
            zorder=z - 1,
        )
        axA.scatter(dx, y1, marker=mk, s=sz, color=col, edgecolor="white", linewidth=0.65, zorder=z)
        axA.scatter(dx, y0, marker="o", s=10, color=col, alpha=0.52, zorder=z - 1)

    def find_ev_x(sub):
        for ev, dx in zip(ledger, display_x):
            if sub in ev["title"]:
                return ev["id"], dx, layer_y_span(ev)[1]
        return "?", 0.0, 1.5

    callouts = [
        ("DiffLogic", (0.2, 1.38), "DI-01: LUT/DiffLogic\n→ HashFormer"),
        ("Gen-1", (1.6, 0.22), "DI-02: Gen-1\nASAP7 P&R"),
        ("HashFormerV3 Lock-In", (2.4, 2.38), "DI-04: HashFormerV3\n(A4 + ReLU² + Copy)"),
        ("Multi-Stream HBM-MoE", (6.5, 3.12), "DI-07/08: MoE Killed +\n124-Cell SPICE Rechar"),
        ("Bit-Serial", (4.5, 0.22), "DI-12..15: BitPar + BUG-01\n(19m) + 6-Tile H-Tree"),
        ("Regime-2 Paused", (6.9, -0.37), "DI-17..20: Zero-DCD Top,\n1.66B Deadlock → Rev-2"),
        ("Compact v2 8T", (11.5, 2.36), "DI-22..30: 6T→8T→v2 8T,\nAVFS Drop, A7 & Stage-4"),
        ("Worst-Case Power", (13.3, -0.37), "DI-32..34: Right-Sizing, 37-App\nVCD, Physical ICGx4 + BUG-18"),
        ("Rev-2 Retired", (17.2, 3.10), "DI-36/37: Rev-2 PDN+Ant\n→ Rev-3 Dual-VT Spec Lock"),
        ("16GB HBM Capacity", (19.6, 0.24), "DI-38: Stage-K6 Ctrl +\n64c 16GB HBM Cliff"),
        ("1-Fin LVT DFF", (20.8, 2.34), "DI-39: 4.8σ 1-Fin LVT DFF\nCliff → 0-LVT-DFF (16/16 A7)"),
        ("Final Rev-3 10/10", (22.6, -0.37), "DI-40: 10/10 Sealed (177/177\nGLS, 108 Power, Round-Trip)"),
    ]
    for sub, (tx, ty), label in callouts:
        _, ex, yt = find_ev_x(sub)
        axA.annotate(
            label, xy=(ex, yt), xytext=(tx, ty),
            fontsize=5.9, color="#1F2937", fontweight="medium",
            bbox=dict(boxstyle="round,pad=0.17", fc="white", ec="#CBD5E1", lw=0.6, alpha=0.95),
            arrowprops=dict(arrowstyle="-", color="#64748B", lw=0.62, shrinkA=1, shrinkB=4),
            zorder=8,
        )

    axA.set_yticks([0, 1, 2, 3])
    axA.set_yticklabels(["Computer Arch &\nSystem Sim", "Physical Layout &\nMicroarchitecture", "Circuits &\nVariation", "ML Architecture"])
    axA.set_ylim(-0.58, 3.72)
    axA.set_xlim(-0.4, 29.3)
    day_labels = [
        "N27", "N28", "N29", "N30", "D1", "D2", "D3", "D4", "D5", "D6",
        "D7", "D8", "D9", "D10", "D11", "D12", "D13", "D14", "D15", "D16",
        "D17", "D18", "D19", "D20", "D21", "D22", "D23", "D24", "D25",
    ]
    ticks_A = list(range(0, 29, 2))
    axA.set_xticks(ticks_A)
    axA.set_xticklabels([f"D{d}\n{day_labels[d]}" for d in ticks_A], fontsize=6.4)
    axA.set_xlabel(f"Elapsed Project Timeline ({timing['elapsed_days']:.2f} Calendar Days = {timing['elapsed_hours']:.1f} h / 3.99 Wks; Cutoff Dec 25 10:22 CST)")
    axA.grid(axis="x", linestyle=":", color="#CBD5E1", linewidth=0.6)
    axA.spines["top"].set_visible(False)
    axA.spines["right"].set_visible(False)

    lc = timing["ledger_counts"]
    pt = lc["primary_type_counts"]
    legA = [
        Line2D([0], [0], marker="D", color="w", markerfacecolor=C_CRIMSON, markersize=6.0, label=f"Major Reversal (n={pt.get('Reversal', 0)})"),
        Line2D([0], [0], marker="s", color="w", markerfacecolor=C_NAVY, markersize=6.0, label=f"Re-Layout / ECO (n={pt.get('Re-Layout / Silicon ECO', 0)}; {lc['substantial_relayout_or_eco_passes']}*)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=C_TEAL, markersize=6.0, label=f"Cross-Layer Turn (n={pt.get('Cross-Layer Iteration', 0)})"),
    ]
    axA.legend(handles=legA, loc="upper left", frameon=True, facecolor="white", edgecolor="#E2E8F0", borderpad=0.28, fontsize=6.4)

    up_pct = round(100.0 * lc["upward_feedback_events"] / lc["total_distinct_iterations"], 1)
    axA.text(
        0.99, 0.98,
        f"{lc['total_distinct_iterations']} distinct iterations ({lc['iterations_per_calendar_day']}/day)\n"
        f"{lc['closure_backtracks']} closure backtracks • {lc['upward_feedback_events']}/{lc['total_distinct_iterations']} ({up_pct:.0f}%) upward/bidir.",
        transform=axA.transAxes, ha="right", va="top", fontsize=6.6, fontweight="bold",
        color=C_NAVY, bbox=dict(boxstyle="round,pad=0.25", fc="#F1F5F9", ec=C_NAVY, lw=0.7),
    )

    # =========================================================================
    # PANEL B: Daily Activity Decomposition & Concurrency [MEASURED]
    # =========================================================================
    axB = fig.add_subplot(gs[0, 1])
    axB.set_title("B. Daily Time Decomposition & Session Concurrency  [MEASURED]", loc="left", pad=8)

    daily = timing["daily_timeline"]
    dates = [d["date_cst"][5:] for d in daily]
    x = np.arange(len(dates))
    h_hrs = [d["human_active_hrs_all_15m_2m"] for d in daily]
    u_hrs = [d["agy_wall_union_hrs_10m"] for d in daily]
    w_hrs = [d["combined_worker_hrs_10m"] for d in daily]
    p_conc = [d["peak_concurrent_agy_5m"] for d in daily]

    h_tot = timing["matt_active_human_hours_sensitivity"]["agy_plus_claude"]["gap_15m"]["pad_2m"]
    u_tot = timing["parallel_worker_hours_sensitivity"]["step_gap_10m"]["agy_wall_union_hours"]
    w_tot = timing["parallel_worker_hours_sensitivity"]["step_gap_10m"]["combined_worker_hours"]

    w = 0.27
    axB.bar(x - w, h_hrs, width=w, color=C_AMBER, label=f"Matt Active Human Hrs (G=15m, +2m) — {h_tot:.1f} h", zorder=3)
    axB.bar(x, u_hrs, width=w, color=C_SLATE, alpha=0.82, label=f"Wall-Clock Agent Union Hrs (g=10m) — {u_tot:.1f} h", zorder=3)
    axB.bar(x + w, w_hrs, width=w, color=C_STEEL, label=f"Aggregate Parallel Worker-Hrs (g=10m) — {w_tot:.1f} h", zorder=3)

    axB.set_ylabel("Hours per Calendar Day (CST)")
    ticks_B = list(range(0, len(dates), 2))
    axB.set_xticks(ticks_B)
    axB.set_xticklabels([dates[i].replace("11-", "N").replace("12-", "D") for i in ticks_B], fontsize=6.5)
    axB.set_xlabel("Calendar Day (CST, Nov 27 – Dec 25; Autonomous Rev-3 Closure Dec 15–25)")
    axB.set_ylim(0, 74)
    axB.grid(axis="y", linestyle=":", color="#CBD5E1", linewidth=0.6, zorder=0)
    axB.spines["top"].set_visible(False)

    max_conc = max(p_conc)
    axB2 = axB.twinx()
    axB2.plot(x, p_conc, color=C_CRIMSON, marker="o", markersize=3.6, linewidth=1.4, linestyle="-",
              label=f"Peak 5-min Active AGY Sessions (max={max_conc})", zorder=5)
    axB2.set_ylabel("Peak Concurrent Sessions", color=C_CRIMSON)
    axB2.tick_params(axis="y", labelcolor=C_CRIMSON)
    axB2.set_ylim(0, 16.5)
    axB2.spines["top"].set_visible(False)

    h1, l1 = axB.get_legend_handles_labels()
    h2, l2 = axB2.get_legend_handles_labels()
    axB.legend(h1 + h2, l1 + l2, loc="upper left", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=6.3, borderpad=0.28)

    mc = timing["message_classification"]
    inf = timing["matt_active_human_hours_sensitivity"]["naive_unfiltered_inflation_pct"]
    axB.text(
        0.62, 0.96,
        f"Human vs. dispatch separation:\n"
        f"• {mc['combined_human_turns']:,} human turns ({100*mc['combined_human_turns']/(mc['combined_human_turns']+mc['combined_inter_agent_dispatches']):.1f}%)\n"
        f"• {mc['combined_inter_agent_dispatches']:,} inter-agent ({100*mc['combined_inter_agent_dispatches']/(mc['combined_human_turns']+mc['combined_inter_agent_dispatches']):.1f}%)\n"
        f"• Rev-3 (Dec 11–25): +7.9h human,\n  +136.7h agent (17.3:1)\n"
        f"Unfiltered inflates +{inf:.1f}%",
        transform=axB.transAxes, ha="left", va="top", fontsize=6.1, color="#1F2937",
        bbox=dict(boxstyle="round,pad=0.24", fc="#FFFBEB", ec="#D97706", lw=0.65),
    )

    # =========================================================================
    # PANEL C: Measured Time Denominators & Sensitivity [MEASURED]
    # =========================================================================
    axC = fig.add_subplot(gs[1, 0])
    axC.set_title("C. Measured Time Denominators & Session-Gap Sensitivity  [MEASURED]", loc="left", pad=8)

    sens_all = timing["matt_active_human_hours_sensitivity"]["agy_plus_claude"]
    ws = timing["parallel_worker_hours_sensitivity"]

    y_pos = np.array([3.0, 2.0, 1.0, 0.0])
    labels_C = [
        "Elapsed Project\nWall-Clock Span",
        f"Aggregate Parallel\nWorker-Hours\n({cov['agy_sessions_included']} AGY + {cov['claude_sessions_included']} Claude)",
        "Wall-Clock Active\nAgent Union\n(≥1 AGY active)",
        "Matt Active Human\nInteraction Time\n(AGY + Claude)",
    ]
    bases_C = [
        timing["elapsed_hours"],
        ws["step_gap_10m"]["combined_worker_hours"],
        ws["step_gap_10m"]["agy_wall_union_hours"],
        sens_all["gap_15m"]["pad_2m"],
    ]
    lows_C = [
        timing["elapsed_hours"],
        ws["step_gap_3m"]["combined_worker_hours"],
        ws["step_gap_3m"]["agy_wall_union_hours"],
        sens_all["gap_5m"]["pad_2m"],
    ]
    highs_C = [
        timing["elapsed_hours"],
        ws["step_gap_15m"]["combined_worker_hours"],
        ws["step_gap_15m"]["agy_wall_union_hours"],
        sens_all["gap_30m"]["pad_5m"],
    ]
    cols_C = ["#334155", C_STEEL, C_SLATE, C_AMBER]

    axC.barh(y_pos, bases_C, height=0.50, color=cols_C, alpha=0.88, edgecolor="white", zorder=3)
    for y, b, lo, hi in zip(y_pos, bases_C, lows_C, highs_C):
        if hi > lo:
            axC.plot([lo, hi], [y, y], color="#111827", lw=2.0, zorder=5)
            axC.plot([lo, lo], [y - 0.11, y + 0.11], color="#111827", lw=1.6, zorder=5)
            axC.plot([hi, hi], [y - 0.11, y + 0.11], color="#111827", lw=1.6, zorder=5)

    for g in (5, 10, 15, 20, 30):
        axC.scatter(sens_all[f"gap_{g}m"]["pad_2m"], 0.0, s=22, color="white", edgecolor="#111827", lw=0.9, zorder=6)

    ann_C = [
        f"{bases_C[0]:.1f} h  ({timing['elapsed_days']:.2f} days; exact)",
        f"{bases_C[1]:.1f} h  [{lows_C[1]:.1f}–{highs_C[1]:.1f} h; g=3–15m]",
        f"{bases_C[2]:.1f} h  [{lows_C[2]:.1f}–{highs_C[2]:.1f} h; {ws['step_gap_10m']['agy_mean_concurrency']:.2f}× conc.]",
        f"{bases_C[3]:.1f} h  [{lows_C[3]:.1f}–{highs_C[3]:.1f} h; G=5–30m]",
    ]
    for y, hi, txt in zip(y_pos, highs_C, ann_C):
        axC.text(hi + 6.0, y, txt, va="center", ha="left", fontsize=7.4, fontweight="bold", color="#111827")

    axC.set_yticks(y_pos)
    axC.set_yticklabels(labels_C)
    axC.set_xlim(0, 980)
    axC.set_ylim(-0.62, 3.55)
    axC.set_xlabel("Hours (Distinct, Non-Interchangeable Measured Denominators)")
    axC.grid(axis="x", linestyle=":", color="#CBD5E1", linewidth=0.6, zorder=0)
    axC.spines["top"].set_visible(False)
    axC.spines["right"].set_visible(False)

    axC.text(
        0.00, -0.185,
        "Activity proxy (not engineer-hours): tmux compression group has 11+ core project windows (peak active concurrency = 14 sessions on Dec 12).",
        transform=axC.transAxes, ha="left", va="top", fontsize=6.5, color="#475569", style="italic",
    )

    # =========================================================================
    # PANEL D: Fitted Parametric PERT & Critical-Path Speedups (B0 & B1) [MODEL]
    # =========================================================================
    axD = fig.add_subplot(gs[1, 1])
    axD.set_facecolor(C_CF_BG)
    for sp in ("left", "bottom", "top", "right"):
        axD.spines[sp].set_color(C_CF_BORDER)
        axD.spines[sp].set_linewidth(0.95)
    axD.set_title("D. External-Anchored & Conservative PERT Speedups  [MODEL]", loc="left", pad=8, color="#7C2D12", fontsize=9.1)

    fs0 = fitm["fitted_speedups_vs_observed"]["B0_PERT"]
    fs1 = fitm["fitted_speedups_vs_observed"]["B1_PERT"]
    ea_full = fitm["external_anchored_estimates"]["External_Full_HW_Anchored_Full_Stack"]
    tot_act = bases_C[3] + bases_C[1]

    yD = np.array([2.0, 1.0, 0.0])
    labels_D = [
        f"Human-Hour Multiplier\n(CF Eng-Hrs ÷\n{bases_C[3]:.1f} Matt Active Hrs)",
        f"Wall-Clock vs. Team\n(CF Team Days ÷\n{timing['elapsed_days']:.2f} Elapsed Days)",
        f"Total Active-Hr Ratio\n(CF Eng-Hrs ÷\n{tot_act:.1f} Hum+Agent Hrs)",
    ]

    # Plot B0 PERT + External-Lit B0 star (upper track +0.14) and B1 linear (lower track -0.16)
    b0_specs = [
        (fs0["human_hr_mult"], fs0["human_hr_PERT_95pct_indep"], fs0["human_hr_correlated_range"], ea_full["B0_human_hr_mult"], C_AMBER),
        (fs0["wall_clock_mult"], fs0["wall_clock_range"], fs0["wall_clock_range"], ea_full["B0_wall_clock_mult"], C_CRIMSON),
        (fs0["active_hr_mult"], fs0["active_hr_correlated_range"], fs0["active_hr_correlated_range"], ea_full["B0_active_hr_mult"], C_NAVY),
    ]
    b1_specs = [
        (fs1["human_hr_mult"], fs1["human_hr_PERT_95pct_indep"], fs1["human_hr_correlated_range"], ea_full["B1_human_hr_mult"], C_AMBER),
        (fs1["wall_clock_mult"], fs1["wall_clock_range"], fs1["wall_clock_range"], ea_full["B1_wall_clock_mult"], C_CRIMSON),
        (fs1["active_hr_mult"], fs1["active_hr_correlated_range"], fs1["active_hr_correlated_range"], ea_full["B1_active_hr_mult"], C_NAVY),
    ]

    axD.set_xscale("log")
    for idx, (y, (m0, inner0, corr0, ext0, col), (m1, inner1, corr1, ext1, _)) in enumerate(zip(yD, b0_specs, b1_specs)):
        # B0 correlated O..P dashed whisker + PERT ±2σ thick band
        axD.plot([corr0[0], corr0[1]], [y + 0.14, y + 0.14], color=col, lw=1.3, linestyle="--", alpha=0.72, zorder=3)
        axD.plot([inner0[0], inner0[1]], [y + 0.14, y + 0.14], color=col, lw=5.5, solid_capstyle="round", alpha=0.45, zorder=4)
        axD.scatter(m0, y + 0.14, marker="D", s=54, color=col, edgecolor="white", lw=0.85, zorder=6)
        axD.scatter(ext0, y + 0.14, marker="*", s=115, color="#111827", edgecolor="white", lw=0.6, zorder=7)

        lbl_top = f"Ext-Lit B0: {ext0:.1f}×  |  PERT B0: {m0:.1f}× ({corr0[0]:.0f}–{corr0[1]:.0f}×)"
        if idx == 0:
            axD.text(280.0, y + 0.28, lbl_top, ha="right", va="bottom", fontsize=6.4, fontweight="bold", color="#111827")
        else:
            axD.text(np.sqrt(m0 * ext0), y + 0.28, lbl_top, ha="center", va="bottom", fontsize=6.4, fontweight="bold", color="#111827")

        # B1 correlated band + PERT circle + Ext-Lit B1 hollow star
        axD.plot([corr1[0], corr1[1]], [y - 0.16, y - 0.16], color=col, lw=2.8, solid_capstyle="round", alpha=0.30, zorder=4)
        axD.scatter(m1, y - 0.16, marker="o", s=38, color="white", edgecolor=col, lw=1.5, zorder=6)
        axD.scatter(ext1, y - 0.16, marker="*", s=78, color="white", edgecolor="#111827", lw=0.9, zorder=7)
        lbl_bot = f"B1 linear: {m1:.1f}× PERT | {ext1:.1f}× Ext-Lit"
        if idx == 0:
            axD.text(145.0, y - 0.30, lbl_bot, ha="right", va="top", fontsize=6.1, color="#4B5563")
        else:
            axD.text(np.sqrt(m1 * ext1), y - 0.30, lbl_bot, ha="center", va="top", fontsize=6.1, color="#4B5563")

    axD.set_yticks(yD)
    axD.set_yticklabels(labels_D)
    axD.set_xlim(2.2, 310)
    axD.set_ylim(-0.68, 2.75)
    axD.set_xticks([3, 5, 10, 20, 40, 80, 160, 250])
    axD.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    axD.set_xlabel("Speedup / Leverage Multiplier (×, Log Scale; Comparable Denominators Only)")
    axD.grid(axis="x", linestyle=":", color="#D6CCC2", linewidth=0.7, zorder=0)

    t0_pert = fitm["PERT_totals"]["B0_path_matched"]["PERT_expected_pw"]
    t1_pert = fitm["PERT_totals"]["B1_oracle_spec_linear"]["PERT_expected_pw"]
    c0_pert = fitm["critical_path_calendar_model"]["B0_calendar_weeks"]["PERT_base"]
    c1_pert = fitm["critical_path_calendar_model"]["B1_calendar_weeks"]["PERT_base"]
    legD = [
        Line2D([0], [0], marker="*", color="w", markerfacecolor="#111827", markersize=8.0, label=f"Ext-Lit B0 ({ea_full['B0_pw']:.0f} pw; {ea_full['B0_cal_wks']:.0f} wks)"),
        Line2D([0], [0], marker="D", color="w", markerfacecolor="#374151", markersize=5.4, label=f"Conservative PERT B0 ({t0_pert:.1f} pw; {c0_pert:.1f} wks)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="white", markeredgecolor="#374151", markeredgewidth=1.4, markersize=5.2, label=f"PERT B1 Linear ({t1_pert:.1f} pw; {c1_pert:.1f} wks)"),
        Line2D([0], [0], color="#374151", lw=1.3, linestyle="--", label="PERT ±2σ (band) & corr O..P (dash)"),
    ]
    axD.legend(handles=legD, loc="lower right", frameon=True, facecolor="white", edgecolor="#D6CCC2", fontsize=5.8, borderpad=0.24)

    axD.text(
        0.00, -0.185,
        "Primary external anchor: Hammer/EPOCHS/Piton/Celerity HW OLS + non-HW PERT; conservative bottom-up PERT discounts HW 33–54% for prototype scope.",
        transform=axD.transAxes, ha="left", va="top", fontsize=6.0, color="#7C2D12", style="italic",
    )

    fig.text(
        0.068, 0.012,
        f"*Note: {lc['substantial_relayout_or_eco_passes']} of {lc['total_distinct_iterations']} events involve substantial physical layout/re-layout passes ({pt.get('Re-Layout / Silicon ECO', 0)} primary + {lc['substantial_relayout_or_eco_passes'] - pt.get('Re-Layout / Silicon ECO', 0)} dual-tagged); {lc['closure_backtracks']} are closure backtracks catching 30+ bugs/cliffs (BUG-01..18, BUG-R2-01..09, R2-B06b, PDN, 1-fin LVT DFF). Final Rev-3.",
        fontsize=6.5, color="#6B7280",
    )

    for ext in ("png", "svg", "pdf"):
        fig.savefig(os.path.join(FIGS, f"fig_design_process_speedup.{ext}"), bbox_inches="tight")
    plt.close(fig)
    print("Saved fig_design_process_speedup.{png,svg,pdf}")


def make_companion_figure(timing, fitm):
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(15.0, 6.0),
        gridspec_kw={"width_ratios": [1.28, 1.0], "wspace": 0.34},
    )
    fig.suptitle(
        "Methodology Companion: Complexity-Adjusted Parametric PERT Work Packages & Human-Time Sensitivity",
        fontsize=11.3, fontweight="bold", color="#111827", y=0.985,
    )

    ax1.set_facecolor(C_CF_BG)
    ax1.set_title("A. Parametric PERT Effort by Work Package (B0 vs. B1 Linear & Observed)", loc="left", pad=9, fontsize=8.9)
    wps = fitm["parametric_work_packages"]
    short_wp_names = [
        "WP-1 (C=1.15): ML Arch, 40-Fold LOO",
        "WP-2 (C=1.35): Dual-VT SPICE & 4.8σ IS",
        "WP-3 (C=1.30): 6T→8T→v2 8T SRAM",
        "WP-4 (C=1.25): Rev-1→2→3 10/10 P&R",
        "WP-5 (C=1.25): Ctrl R1→3, 177 GLS, VCD",
        "WP-6 (C=1.20): Arch, 16GB Cliff & Sim",
        "WP-7 (C=1.15): Sync, Monograph, Papers",
        "WP-8 (C=0.90): A7 16-Blk LEC/LVS/PDN",
    ]
    all_labels = short_wp_names + [
        "OBS: Combined Active (Human+Agent)",
        "OBS: Matt Active Human (Base)",
    ]
    y = np.arange(len(all_labels))[::-1]

    sens = timing["matt_active_human_hours_sensitivity"]["agy_plus_claude"]
    ws = timing["parallel_worker_hours_sensitivity"]
    lows = [w["B0"]["O"] for w in wps] + [
        (sens["gap_5m"]["pad_2m"] + ws["step_gap_3m"]["combined_worker_hours"]) / 40.0,
        sens["gap_5m"]["pad_2m"] / 40.0,
    ]
    bases = [w["B0"]["PERT"] for w in wps] + [
        (sens["gap_15m"]["pad_2m"] + ws["step_gap_10m"]["combined_worker_hours"]) / 40.0,
        sens["gap_15m"]["pad_2m"] / 40.0,
    ]
    highs = [w["B0"]["P"] for w in wps] + [
        (sens["gap_30m"]["pad_5m"] + ws["step_gap_15m"]["combined_worker_hours"]) / 40.0,
        sens["gap_30m"]["pad_5m"] / 40.0,
    ]
    b1_pts = [w["B1"]["PERT"] for w in wps]

    bar_cols = [C_NAVY] * len(wps) + [C_STEEL, C_AMBER]
    ax1.barh(y, bases, height=0.54, color=bar_cols, alpha=0.86, edgecolor="white", zorder=3)
    for yi, lo, hi in zip(y, lows, highs):
        ax1.plot([lo, hi], [yi, yi], color="#111827", lw=1.6, zorder=5)
        ax1.plot([lo, lo], [yi - 0.13, yi + 0.13], color="#111827", lw=1.3, zorder=5)
        ax1.plot([hi, hi], [yi - 0.13, yi + 0.13], color="#111827", lw=1.3, zorder=5)
    ax1.scatter(b1_pts, y[:len(wps)], marker="o", s=34, color="white", edgecolor=C_CRIMSON, lw=1.5, zorder=6)

    for yi, b, lo, hi in zip(y, bases, lows, highs):
        ax1.text(hi + 0.55, yi, f"{b:.1f} pw [{lo:.1f}–{hi:.1f}]", va="center", ha="left", fontsize=6.9, fontweight="bold", color="#111827")

    ax1.axhline(1.5, color=C_CF_BORDER, lw=1.25, linestyle="--", zorder=4)
    ax1.axhspan(-0.55, 1.5, color="white", alpha=0.95, zorder=1)
    t0 = fitm["PERT_totals"]["B0_path_matched"]
    t1 = fitm["PERT_totals"]["B1_oracle_spec_linear"]
    ax1.text(
        67.0, 1.75,
        f"PARAMETRIC PERT TOTALS (REV-3 FINAL):\n"
        f"• B0: {t0['PERT_expected_pw']:.1f} pw (±2σ: {t0['PERT_95pct_indep_pw'][0]:.0f}–{t0['PERT_95pct_indep_pw'][1]:.0f}; corr {t0['correlated_low_O_pw']:.0f}–{t0['correlated_high_P_pw']:.0f})\n"
        f"• B1 Linear (○): {t1['PERT_expected_pw']:.1f} pw (corr {t1['correlated_low_O_pw']:.0f}–{t1['correlated_high_P_pw']:.0f})",
        ha="right", va="bottom", fontsize=6.4, fontweight="bold", color="#7C2D12",
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=C_CF_BORDER, lw=0.7),
    )
    ax1.text(67.0, 1.32, "↓ MEASURED LOGS (1 pw = 40 h)", ha="right", va="top", fontsize=6.8, fontweight="bold", color=C_NAVY)

    ax1.set_yticks(y)
    ax1.set_yticklabels(all_labels, fontsize=7.1)
    ax1.set_xlim(0, 68.0)
    ax1.set_ylim(-0.55, len(all_labels) - 0.35)
    ax1.set_xlabel("Effort in Person-Weeks (PERT E=(O+4M+P)/6; whiskers show correlated O–P)")
    ax1.grid(axis="x", linestyle=":", color="#CBD5E1", linewidth=0.6, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    ax2.set_title("B. Matt Active Hours: Gap × Pad Grid  [MEASURED, Excl. Waferscale]", loc="left", pad=9, fontsize=8.9)
    gaps = [5, 10, 15, 20, 30]
    pads = [0, 1, 2, 3, 5]
    mat = np.array([[sens[f"gap_{g}m"][f"pad_{p}m"] for p in pads] for g in gaps])
    bursts = [sens[f"gap_{g}m"]["bursts"] for g in gaps]

    im = ax2.imshow(mat, cmap="YlOrBr", aspect="auto", vmin=35, vmax=112)
    for i in range(len(gaps)):
        for j in range(len(pads)):
            val = mat[i, j]
            is_base = (gaps[i] == 15 and pads[j] == 2)
            ax2.text(
                j, i, f"{val:.1f} h" + ("\n(Base)" if is_base else ""),
                ha="center", va="center",
                fontsize=7.7 if is_base else 7.5,
                fontweight="bold" if is_base else "normal",
                color="white" if val > 80 else "#111827",
            )
            if is_base:
                rect = mpatches.Rectangle((j - 0.48, i - 0.48), 0.96, 0.96, fill=False, edgecolor=C_NAVY, lw=2.3, zorder=5)
                ax2.add_patch(rect)

    ax2.set_xticks(range(len(pads)))
    ax2.set_xticklabels([f"+{p} min" + (" (raw)" if p == 0 else "") for p in pads])
    ax2.set_yticks(range(len(gaps)))
    ax2.set_yticklabels([f"{g} min\n({b} bursts)" for g, b in zip(gaps, bursts)])
    ax2.set_xlabel("Boundary Pad per Interaction Burst (pre/post reading & review)")
    ax2.set_ylabel("Max Intra-Burst Session Gap Threshold (G)")

    cbar = fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
    cbar.set_label("Active Human Hours (AGY + Claude)", fontsize=7.8)

    fig.subplots_adjust(left=0.22, right=0.94, top=0.87, bottom=0.12)
    for ext in ("png", "svg", "pdf"):
        fig.savefig(os.path.join(FIGS, f"fig_work_package_and_sensitivity.{ext}"), bbox_inches="tight")
    plt.close(fig)
    print("Saved fig_work_package_and_sensitivity.{png,svg,pdf}")


def make_empirical_fit_figure(fitm):
    """Figure 3: Two-Axis Complexity OLS Calibration Fit against Published Agile/Academic ASIC Tapeouts."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.4), gridspec_kw={"wspace": 0.25})
    fig.suptitle(
        "Empirical Calibration Against Published Agile/Academic ASIC Tapeouts (Two-Axis Complexity Fit)",
        fontsize=11.4, fontweight="bold", color="#111827", y=0.985,
    )
    fig.text(
        0.5, 0.932,
        "I_comp = F_breadth × [F_node · F_hier · F_custom · F_verif] × F_reuse × F_scope  •  Small-sample calibration anchor (n=4–5); bottom-up PERT sits on the conservative side",
        ha="center", va="center", fontsize=7.6, color="#4B5563",
    )

    fits = fitm["empirical_literature_fits"]
    xc = fitm["external_fit_cross_check"]

    # --- Panel A: Physical Design Fit (Hammer + Piton PD) ---
    pf = fits["pd_fit"]
    ax1.set_title(f"A. Physical Design Effort Fit (n={pf['n_points']}, R²_log={pf['r_squared_log']:.3f})", loc="left", pad=8, fontsize=9.2)
    xs = np.linspace(0.24, 2.35, 100)
    ys = pf["alpha"] * (xs ** pf["beta"]) * (52.0 / 12.0)
    y_lo = ys * np.exp(-pf["rmse_log"])
    y_hi = ys * np.exp(pf["rmse_log"])

    ax1.fill_between(xs, y_lo, y_hi, color=C_STEEL, alpha=0.16, label="±1σ log-RMSE band")
    ax1.plot(xs, ys, color=C_STEEL, lw=1.8, label=f"OLS Fit: {pf['alpha']:.2f}·I^{pf['beta']:.2f} pm")

    # Published points
    offsets_A = {
        "Hammer Small Test-Chip (Low)": (-14, 22),
        "Hammer Small Test-Chip (High)": (-54, 16),
        "WaterSerpent (22-core 16nm)": (-56, -18),
        "Eagle (9-core 16nm Baseline)": (8, -24),
        "Piton (25-core 32nm PD Phase)": (-82, 8),
    }
    for b in pf["benchmarks"]:
        ax1.scatter(b["I_comp"], b["pw"], s=58, color=C_NAVY, edgecolor="white", lw=0.8, zorder=5)
        dx, dy = offsets_A.get(b["name"], (6, 6))
        short = (b["name"]
                 .replace("Hammer Small Test-Chip (Low)", "Hammer TC-Low")
                 .replace("Hammer Small Test-Chip (High)", "Hammer TC-High")
                 .replace(" (25-core 32nm PD Phase)", " PD")
                 .replace(" (9-core 16nm Baseline)", "")
                 .replace(" (22-core 16nm)", ""))
        ax1.annotate(f"{short}\n({b['pm']:.0f} pm)", xy=(b["I_comp"], b["pw"]), xytext=(dx, dy),
                     textcoords="offset points", fontsize=6.6, color="#1F2937",
                     arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.5))

    # Plot OUR bottom-up PERT PD (WP-4+WP-8) vs OLS prediction
    i0 = pf["our_project_pd_prediction"]["B0_path_matched"]["I_comp"]
    i1 = pf["our_project_pd_prediction"]["B1_linear"]["I_comp"]
    p0_fit = pf["our_project_pd_prediction"]["B0_path_matched"]["pred_pw"]
    p0_bu = xc["PD_WP4_plus_WP8"]["bottom_up_B0_PERT_pw"]
    p1_bu = xc["PD_WP4_plus_WP8"]["bottom_up_B1_PERT_pw"]

    ax1.scatter([i0], [p0_bu], marker="D", s=74, color=C_CRIMSON, edgecolor="white", lw=0.9, zorder=7, label="Our Bottom-Up PERT B0 (WP-4+8)")
    ax1.scatter([i1], [p1_bu], marker="o", s=54, color="white", edgecolor=C_CRIMSON, lw=1.6, zorder=7, label="Our Bottom-Up PERT B1 Linear")
    ax1.plot([i0, i0], [p0_bu, p0_fit], color=C_CRIMSON, lw=1.1, linestyle=":", zorder=6)
    ax1.annotate(f"Our B0 PERT: {p0_bu:.1f} pw\n(OLS fit: {p0_fit:.1f} pw — conservative!)",
                 xy=(i0, p0_bu), xytext=(36, -16), textcoords="offset points",
                 va="center", fontsize=6.7, fontweight="bold", color=C_CRIMSON,
                 bbox=dict(boxstyle="round,pad=0.22", fc="#FEF2F2", ec=C_CRIMSON, lw=0.6),
                 arrowprops=dict(arrowstyle="->", color=C_CRIMSON, lw=0.7))

    ax1.set_xlabel("Two-Axis Physical Complexity Index (I_comp)")
    ax1.set_ylabel("Physical Design + Signoff Effort (Person-Weeks)")
    ax1.set_xlim(0.16, 2.48)
    ax1.set_ylim(0, 125)
    ax1.grid(linestyle=":", color="#CBD5E1", linewidth=0.6)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=6.6)

    # --- Panel B: Full Pre-Silicon Hardware Fit (Hammer + EPOCHS-1 + Piton + Celerity) ---
    hf = fits["full_hw_fit"]
    ax2.set_title(f"B. Full Pre-Silicon Hardware Effort Fit (n={hf['n_points']}, R²_log={hf['r_squared_log']:.3f})", loc="left", pad=8, fontsize=9.2)
    xs2 = np.linspace(0.30, 3.35, 100)
    ys2 = hf["alpha"] * (xs2 ** hf["beta"]) * (52.0 / 12.0)
    ax2.fill_between(xs2, ys2 * np.exp(-hf["rmse_log"]), ys2 * np.exp(hf["rmse_log"]), color=C_TEAL, alpha=0.15, label="±1σ log-RMSE band")
    ax2.plot(xs2, ys2, color=C_TEAL, lw=1.8, label=f"OLS Fit: {hf['alpha']:.2f}·I^{hf['beta']:.2f} pm")

    offsets_B = {
        "Hammer Small Agile SoC (Mid)": (-16, 22),
        "EPOCHS-1 (12nm ESP, 23 Accels)": (12, -8),
        "Piton (32nm 25-core Pre-Si)": (-78, 10),
        "Celerity (16nm 511-core Pre-Si)": (-92, -16),
    }
    for b in hf["benchmarks"]:
        ax2.scatter(b["I_comp"], b["pw"], s=58, color=C_NAVY, edgecolor="white", lw=0.8, zorder=5)
        dx, dy = offsets_B.get(b["name"], (6, 6))
        short = b["name"].split(" (")[0].replace("Hammer Small Agile SoC", "Hammer Agile SoC")
        ax2.annotate(f"{short}\n({b['pm']:.0f} pm)", xy=(b["I_comp"], b["pw"]), xytext=(dx, dy),
                     textcoords="offset points", fontsize=6.6, color="#1F2937",
                     arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.5))

    hi0 = hf["our_project_hw_prediction"]["B0_path_matched"]["I_comp"]
    hi1 = hf["our_project_hw_prediction"]["B1_linear"]["I_comp"]
    hp0_fit = hf["our_project_hw_prediction"]["B0_path_matched"]["pred_pw"]
    hp0_bu = xc["Full_Hardware_WP2_to_WP5_plus_WP8"]["bottom_up_B0_PERT_pw"]
    hp1_bu = xc["Full_Hardware_WP2_to_WP5_plus_WP8"]["bottom_up_B1_PERT_pw"]

    ax2.scatter([hi0], [hp0_bu], marker="D", s=74, color=C_CRIMSON, edgecolor="white", lw=0.9, zorder=7, label="Our Bottom-Up PERT B0 (WP-2..5+8)")
    ax2.scatter([hi1], [hp1_bu], marker="o", s=54, color="white", edgecolor=C_CRIMSON, lw=1.6, zorder=7, label="Our Bottom-Up PERT B1 Linear")
    ax2.plot([hi0, hi0], [hp0_bu, hp0_fit], color=C_CRIMSON, lw=1.1, linestyle=":", zorder=6)
    v_pct = xc["Wilson_verification_share_check"]["our_hw_verif_signoff_share_pct"]
    ax2.annotate(f"Our B0 HW PERT: {hp0_bu:.1f} pw\n(OLS fit: {hp0_fit:.1f} pw; reflects\n{v_pct:.0f}% vs Wilson 56% verif share)",
                 xy=(hi0, hp0_bu), xytext=(36, -16), textcoords="offset points",
                 va="center", fontsize=6.5, fontweight="bold", color=C_CRIMSON,
                 bbox=dict(boxstyle="round,pad=0.22", fc="#FEF2F2", ec=C_CRIMSON, lw=0.6),
                 arrowprops=dict(arrowstyle="->", color=C_CRIMSON, lw=0.7))

    ax2.set_xlabel("Two-Axis Hardware Complexity Index (I_comp)")
    ax2.set_ylabel("Pre-Silicon Hardware Effort (Person-Weeks)")
    ax2.set_xlim(0.22, 3.35)
    ax2.set_ylim(0, 480)
    ax2.grid(linestyle=":", color="#CBD5E1", linewidth=0.6)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=6.6)

    fig.subplots_adjust(left=0.07, right=0.97, top=0.84, bottom=0.13)
    for ext in ("png", "svg", "pdf"):
        fig.savefig(os.path.join(FIGS, f"fig_empirical_complexity_fit.{ext}"), bbox_inches="tight")
    plt.close(fig)
    print("Saved fig_empirical_complexity_fit.{png,svg,pdf}")


def main():
    timing, ledger, cov, fitm = load_all()
    make_main_exhibit(timing, ledger, cov, fitm)
    make_companion_figure(timing, fitm)
    make_empirical_fit_figure(fitm)


if __name__ == "__main__":
    main()
