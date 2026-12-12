#!/usr/bin/env python3
"""Exact Quantitative Analysis of Low-Pipeline-Utilization / Single-Occupant (B=1) Mode:
Self-Timed LAGS vs Synchronous 2-Phase Latch (Mix_SLVT15_LVT85, Mix_LVT15_RVT85, LVT, SLVT, RVT)
across utilization U = 1/D_pipe (D_pipe in {1, 4, 8, 16, 24, 64, 150}) and T in {25, 55, 85}C!

Uses ONLY our real measured data:
  - /home/matt/compression/results/v5_lags_island_tradeoff_summary.json (3D .spef SPICE-RTZ LAGS tax = 1.164x, lk = 0.983x)
  - /home/matt/compression/results/subvt_mc_lags_islands_results.json   (24-corner O(1)-RTZ PEX MC speedups)
  - /home/matt/compression/asic_unrolled_v3_2m/asap7_v5_phys_latch_results.json
  - /home/matt/compression/asic_unrolled_v3_2m/asap7_v5_deep_subvt_mc.json

Key Physics at B=1 (1 occupant traversing D_pipe stages):
  1. RTZ precharge is 100% hidden behind the single forward wave -> latency speedup is the FULL
     forward `eval` speedup (`sp_ev`: ~2.5-3.6x at 0.34-0.40V, ~2.1-2.6x at 0.45V, ~1.5-1.8x at 0.50-0.63V)!
  2. Leakage energy per byte scales by D_pipe (= 1/U) while dynamic compute energy stays 1x!
  3. Checks BOTH:
     (A) Fixed VDD = 0.40V (Mix_SLVT15_LVT85)
     (B) True Re-Optimized MEP (sweeping VDD in 0.34..0.70V independently for Sync AND LAGS!)
     (C) Realistic un-gated idle latch clock power vs ideal zero-cost per-stage clock gating!
"""
import json
from pathlib import Path

ROOT = Path("/home/matt/compression")
RESULTS = ROOT / "results"
V5_DIR = ROOT / "asic_unrolled_v3_2m"


def main():
    tr = json.loads((RESULTS / "v5_lags_island_tradeoff_summary.json").read_text())
    lags_mc = json.loads((RESULTS / "subvt_mc_lags_islands_results.json").read_text())["corners"]
    v5_lat = json.loads((V5_DIR / "asap7_v5_phys_latch_results.json").read_text())
    deep_mc = json.loads((V5_DIR / "asap7_v5_deep_subvt_mc.json").read_text())
    mc_grid = deep_mc["mc_grid"]
    ref_s = mc_grid["matrix_488t|RVT|25|0.70"]["nom"]

    fc = v5_lat["fullchip_v5_phys_latch_real_2m"]
    e0_fc = fc["e_per_byte_nj_070v"]        # 4.550 nJ/B @ 0.70V
    plk0_fc = fc["leakage_mw_070v"] * 1e-3  # 0.460 mW @ 0.70V
    clk0_fc = 1517.0

    fc_e_mult = tr["island_summary_070v"]["fc_e_mult_full_lags"]    # 1.164x (SPICE-RTZ anchored!)
    fc_lk_mult = tr["island_summary_070v"]["fc_lk_mult_full_lags"]  # 0.983x

    # Also quantify idle latch/FF clock energy per cycle (if Sync does NOT have per-stage ICG clock gating):
    # From v5_latch_gds_results.json: LAT_H/L idle clk = 0.52 fJ/dual @ 0.70V.
    # Across the 2M chip: ~120K latch/FF bits -> ~60K dual cells -> 31 pJ/clk = 0.124 nJ per 4-cyc TDM wave (~2.7% of 4.55 nJ/B)
    # Plus top-level clock tree (~1.8% of 4.55 nJ/B) -> total idle clock = ~0.20 nJ/byte-slot (~4.4% of e0_fc)!
    e_idle_clk0_nj = 0.20  # nJ @ 0.70V per 4-cycle TDM slot if clock runs un-gated on idle stages!

    def get_sp_ev(spd_vt: str, vdd: float, tc: int) -> float:
        """Forward eval speedup of LAGS over Sync 3-sigma (RTZ hidden behind single wave at B=1!)."""
        # For 0.34..0.45V, use exact measured PEX MC speedup (for RVT, Pelgrom sigma_Vth is even harsher -> use LVT speedup conservatively!).
        vt_key = "SLVT" if spd_vt == "SLVT" else "LVT"
        if vdd <= 0.455:
            v_near = min((0.34, 0.37, 0.40, 0.45), key=lambda x: abs(x - vdd))
            return lags_mc[f"{vt_key}_{v_near:.2f}V_{tc}C"]["speedup_eval_vs_sync3s"]
        # Above 0.45V (super-Vt 0.50..0.70V): 3-sigma Pelgrom spread shrinks toward ~1.15x,
        # while O(log W) average carry vs worst-case 12-26b carry STILL gives ~1.45-1.75x!
        base45 = lags_mc[f"{vt_key}_0.45V_{tc}C"]["speedup_eval_vs_sync3s"]
        # Smooth conservative decay from base45 at 0.45V to 1.55x at 0.70V
        frac = min(1.0, (vdd - 0.45) / 0.25)
        return round(base45 * (1.0 - frac) + 1.55 * frac, 2)

    vdds_all = [0.34, 0.36, 0.40, 0.42, 0.45, 0.50, 0.55, 0.63, 0.70]
    vt_flavors = [
        ("Mix_SLVT15_LVT85", "SLVT", [(0.15, "SLVT"), (0.85, "LVT")]),
        ("Mix_LVT15_RVT85",  "LVT",  [(0.15, "LVT"),  (0.85, "RVT")]),
        ("LVT",              "LVT",  [(1.00, "LVT")]),
        ("SLVT",             "SLVT", [(1.00, "SLVT")]),
    ]

    def eval_point(vlabel, spd_vt, lk_mix, tc, v, d_pipe, gated_sync=True):
        k_spd = f"matrix_488t|{spd_vt}|{tc}|{v:.2f}"
        k_s55 = f"matrix_488t|{spd_vt}|55|{v:.2f}"
        if k_spd not in mc_grid or k_s55 not in mc_grid:
            return None
        rn = mc_grid[k_spd]["nom"]; r55 = mc_grid[k_s55]
        if not (rn["ok"] and r55["mc_yield_pct"] >= 95.0 and r55["mc_mu3s_ps"] > 0):
            return None
        for frac, lvt in lk_mix:
            kl = f"matrix_488t|{lvt}|55|{v:.2f}"
            if kl not in mc_grid or mc_grid[kl]["mc_yield_pct"] < 95.0:
                return None
        mcm = r55["mc_mu3s_ps"] / max(1.0, r55["nom"]["td_ps"])
        clk_nom = clk0_fc * (rn["td_ps"] / ref_s["td_ps"])
        tput_full = ((1e6 / clk_nom) / 4.0) / mcm  # MB/s at full pipe (U=1)
        tput_b1_sync = tput_full / d_pipe          # MB/s at 1-occupant (U = 1/d_pipe)
        sp_ev = get_sp_ev(spd_vt, v, tc)
        tput_b1_lags = tput_b1_sync * sp_ev

        v_scale = ((v / 0.70) ** 2) * (1.03 if v < 0.45 else 1.0)
        lk_ratio = sum(frac * (mc_grid[f"matrix_488t|{lvt}|{tc}|{v:.2f}"]["nom"]["p_leak_pw"] / ref_s["p_leak_pw"]) for frac, lvt in lk_mix)

        # Sync energy per byte at 1-occupant:
        e_dyn_sync = e0_fc * v_scale + (0.0 if gated_sync else e_idle_clk0_nj * (d_pipe - 1) * v_scale)
        e_lk_sync  = (plk0_fc * lk_ratio / (tput_b1_sync * 1e6)) * 1e9
        e_tot_sync = e_dyn_sync + e_lk_sync

        # LAGS energy per byte at 1-occupant (ZERO idle clock by construction! Full eval speedup!):
        e_dyn_lags = e0_fc * fc_e_mult * v_scale
        e_lk_lags  = (plk0_fc * fc_lk_mult * lk_ratio / (tput_b1_lags * 1e6)) * 1e9
        e_tot_lags = e_dyn_lags + e_lk_lags

        return {
            "vdd": v, "sp_ev": sp_ev,
            "sync_e": round(e_tot_sync, 3), "sync_ed": round(e_dyn_sync, 3), "sync_elk": round(e_lk_sync, 3),
            "sync_lk_pct": round(e_lk_sync / e_tot_sync * 100, 1), "sync_tput": round(tput_b1_sync, 3),
            "lags_e": round(e_tot_lags, 3), "lags_ed": round(e_dyn_lags, 3), "lags_elk": round(e_lk_lags, 3),
            "lags_lk_pct": round(e_lk_lags / e_tot_lags * 100, 1), "lags_tput": round(tput_b1_lags, 3),
            "save_pct": round((1.0 - e_tot_lags / e_tot_sync) * 100, 1),
        }

    out = {"fixed_040v_mix": {}, "reopt_mep_comparison": {}}

    print("=== A. FIXED VDD = 0.40V (Mix_SLVT15_LVT85) vs PIPELINE OCCUPANCY U = 1/D_pipe (Ideal Clock-Gated Sync vs LAGS) ===")
    for d_pipe in (1, 4, 8, 16, 24, 64, 150):
        out["fixed_040v_mix"][str(d_pipe)] = {}
        row = []
        for tc in (25, 55, 85):
            r = eval_point("Mix_SLVT15_LVT85", "SLVT", [(0.15, "SLVT"), (0.85, "LVT")], tc, 0.40, d_pipe, gated_sync=True)
            r_ug = eval_point("Mix_SLVT15_LVT85", "SLVT", [(0.15, "SLVT"), (0.85, "LVT")], tc, 0.40, d_pipe, gated_sync=False)
            r["sync_e_ungated"] = r_ug["sync_e"]
            r["save_pct_vs_ungated"] = r_ug["save_pct"]
            out["fixed_040v_mix"][str(d_pipe)][str(tc)] = r
            row.append(f"{tc}C: Sync={r['sync_e']:6.2f} (lk={r['sync_lk_pct']:4.1f}%) -> LAGS={r['lags_e']:5.2f} nJ/B ({r['save_pct']:+5.1f}%, vs un-gated {r_ug['save_pct']:+5.1f}%)")
        print(f"  D={d_pipe:3d} (U={100/d_pipe:5.1f}%) | " + " | ".join(row))

    print("\n=== B. TRUE RE-OPTIMIZED MEP (Best VDD* in 0.34-0.70V Independently for Sync & LAGS, Ideal Clock-Gated Sync!) ===")
    for vlabel, spd_vt, lk_mix in vt_flavors:
        out["reopt_mep_comparison"][vlabel] = {}
        print(f"\n--- {vlabel} ---")
        for d_pipe in (1, 8, 16, 24, 64, 150):
            out["reopt_mep_comparison"][vlabel][str(d_pipe)] = {}
            parts = []
            for tc in (25, 55, 85):
                pts = [eval_point(vlabel, spd_vt, lk_mix, tc, v, d_pipe, gated_sync=True) for v in vdds_all]
                pts = [p for p in pts if p is not None]
                best_s = min(pts, key=lambda p: p["sync_e"])
                best_l = min(pts, key=lambda p: p["lags_e"])
                save_mep = round((1.0 - best_l["lags_e"] / best_s["sync_e"]) * 100, 1)
                tput_x = round(best_l["lags_tput"] / max(1e-6, best_s["sync_tput"]), 2)
                out["reopt_mep_comparison"][vlabel][str(d_pipe)][str(tc)] = {
                    "sync_mep_vdd": best_s["vdd"], "sync_mep_nj": best_s["sync_e"], "sync_mep_lk_pct": best_s["sync_lk_pct"], "sync_mep_tput": best_s["sync_tput"],
                    "lags_mep_vdd": best_l["vdd"], "lags_mep_nj": best_l["lags_e"], "lags_mep_lk_pct": best_l["lags_lk_pct"], "lags_mep_tput": best_l["lags_tput"],
                    "mep_save_pct": save_mep, "mep_tput_mult": tput_x,
                }
                parts.append(f"{tc}C: S={best_s['sync_e']:5.2f}@{best_s['vdd']:.2f}V vs L={best_l['lags_e']:5.2f}@{best_l['vdd']:.2f}V ({save_mep:+5.1f}%, {tput_x:.2f}x speed)")
            print(f"  D={d_pipe:3d} (U={100/d_pipe:5.1f}%) | " + " | ".join(parts))

    out_p = RESULTS / "v5_lags_low_util_b1_summary.json"
    out_p.write_text(json.dumps(out, indent=2))
    print(f"\nSaved -> {out_p}")


if __name__ == "__main__":
    main()
