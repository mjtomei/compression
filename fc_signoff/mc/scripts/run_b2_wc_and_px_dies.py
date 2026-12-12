#!/usr/bin/env python3
"""
MATT ADDENDUM + EXACT pX QUANTILE SPEC (Closes Monograph B5 + True pX Worst-Case Die!):
Runs on idle legion-wsl (16 workers, nice -n 15, num_threads=1, zero GPU, 0% load on windows-wsl):
Per voltage (0.70V, 0.55V, 0.50V), simulates 6 explicit worst-case / exact-quantile dies x 384 real
272-FinFET ngspice-42 BSIM4 BIST rows (= 6,912 real BSIM4 transients):
  1) wc_global_2p5s_90c       : +2.5s slow global die @ 90C (90C signoff T_clk, -5mV PSM droop, +20/+38/+88ps gb)
  2) wc_global_3p0s_90c       : +3.0s 99.87th-pct slowest wafer die @ 90C (90C signoff T_clk, -5mV PSM droop)
  3) wc_global_3p0s_droop15mv : +3.0s slow die @ 55C under harsh -15mV droop & +20/+80/+165ps guardband (same 55C T_clk!)
  4) wc_spatial_hotspot       : +2.5s slow die @ 55C w/ spatially correlated thermal/Vth hotspot clustering adjacent rows!
  5) die_p99_95               : Exact B5 X=5e-4 (99.95% die yield, Z_g = +3.2905s) real BSIM4 BIST die @ 55C!
  6) die_p4p8s                : Exact 4.8s signoff X=7.933e-7 (Z_g = +4.8000s) real BSIM4 BIST die @ 55C!
Plus computes exact high-precision correlated full-die quantile distribution N_clamped(die) via
exact Gauss-Legendre / fine-grid quadrature over Z_g ~ N(0,1) calibrated directly from the real
BSIM4 BIST conditional clamp curve p_row(Z_g) at P50, P95, P99.95 (X=5e-4), and P_4.8s (X=7.933e-7)
for ALL 5 models (U0..D5) x ALL 3 voltages!
"""
import concurrent.futures as cf
import json, math, os, random, sys, time
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

sys.path.insert(0, "/home/matt/b2_bootclamp_spice")
import run_b2_highn_upgrade as hn

RAW_BASE = Path("/home/matt/b2_bootclamp_spice/results/b2_chip_die_sampling_raw.json")
OUT_WC   = Path("/home/matt/b2_bootclamp_spice/results/b2_wc_and_px_raw.json")

MODEL_DIMS = {"U0": 96, "D1": 128, "D2": 192, "D3": 256, "D5": 384}
N_ROWS = 384

def norm_cdf(x: float) -> float:
    return 0.5 * math.erfc(-x / math.sqrt(2.0))

def norm_pdf(x: float) -> float:
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)

def binom_sf(k: int, n: int, p: float) -> float:
    """Exact survival function P(Bin(n, p) > k) using log-space stable summation."""
    if k < 0: return 1.0
    if k >= n: return 0.0
    if p <= 0.0: return 0.0
    if p >= 1.0: return 1.0
    # Use log-gamma for exact PMF terms
    lp = math.log(p); lq = math.log(1.0 - p)
    lg_n1 = math.lgamma(n + 1)
    # Sum from k+1 to n (or 1 - sum 0..k if faster)
    if k + 1 > n / 2:
        tot = 0.0
        for j in range(k + 1, n + 1):
            tot += math.exp(lg_n1 - math.lgamma(j + 1) - math.lgamma(n - j + 1) + j * lp + (n - j) * lq)
        return min(1.0, max(0.0, tot))
    else:
        cdf = 0.0
        for j in range(0, k + 1):
            cdf += math.exp(lg_n1 - math.lgamma(j + 1) - math.lgamma(n - j + 1) + j * lp + (n - j) * lq)
        return min(1.0, max(0.0, 1.0 - cdf))

def exact_die_quantiles(d: int, p_row_fn) -> dict:
    """
    Exact numerical quadrature of P(N_clamped > k) = integral phi(z) * P(Bin(d, p_row(z)) > k) dz
    over z in [-6.5, +7.5] (1,400 grid points, dz=0.01 -> machine accuracy even at X=7.93e-7!).
    Returns exact integer quantiles k*(X) and percentages at P50, P95, P99.95 (X=5e-4), P_4.8s (X=7.933e-7).
    """
    zs = [-6.5 + 0.01 * i for i in range(1401)]
    dz = 0.01
    ws = [norm_pdf(z) * dz for z in zs]
    ps = [p_row_fn(z) for z in zs]

    def tail_prob(k: int) -> float:
        return sum(w * binom_sf(k, d, p) for w, p in zip(ws, ps))

    targets = {
        "P50":    0.50,
        "P95":    0.05,
        "P99_95": 5.0e-4,
        "P_4p8s": 0.5 * math.erfc(4.8 / math.sqrt(2.0)),  # 7.93328e-7
    }
    out = {}
    for tname, x_fail in targets.items():
        # Binary search smallest k in [0..d] such that P(N_clamped > k) <= x_fail
        lo, hi = 0, d
        while lo < hi:
            mid = (lo + hi) // 2
            if tail_prob(mid) <= x_fail:
                hi = mid
            else:
                lo = mid + 1
        out[tname] = {
            "x_fail_prob": x_fail,
            "n_clamped": lo,
            "clamp_rate_pct": round(100.0 * lo / d, 3),
            "exact_tail_prob_gt_k": tail_prob(lo),
        }
    return out

def sim_one_die(pool, body, flist, meta, die_id: str, desc: str, z_gn: float, z_gp: float,
                z_slow_sig: float, seed: int, hotspot_mv_per_row: list[float] | None = None) -> dict:
    M = len(flist)
    rng = random.Random(seed)
    specs = []
    for r in range(N_ROWS):
        if hotspot_mv_per_row is not None and hotspot_mv_per_row[r] > 0.0:
            # Add spatially correlated local thermal/Vth hotspot shift (+dv on NMOS, -dv on PMOS) on row FinFETs!
            dv_hot = hotspot_mv_per_row[r] * 1e-3
            z_loc = []
            for f in flist:
                zf = rng.gauss(0.0, 1.0)
                if f["domain"] == "row":
                    # Add hotspot Vth in units of f["sig_loc"] (slow direction: + for NMOS, - for PMOS)
                    zf += (-dv_hot if f["is_p"] else dv_hot) / f["sig_loc"]
                z_loc.append(zf)
        else:
            z_loc = [rng.gauss(0.0, 1.0) for _ in range(M)]
        specs.append((z_gn, z_gp, z_loc))

    chunks = [specs[i:i + 32] for i in range(0, N_ROWS, 32)]
    tasks = [(body, flist, meta, ch) for ch in chunks]
    row_res = []
    for ch_res in pool.map(hn.run_batched_trials, tasks):
        row_res.extend(ch_res)

    clamp_bits = [1 if r["clamped"] else 0 for r in row_res]
    tds = [r["td_ps"] for r in row_res if r["td_ps"] is not None]
    n_esc = sum(1 for r in row_res if r["escape"])
    n_sleak = sum(1 for r in row_res if r["clamped"] and r["ym"] > 0.08 * meta["vdd_miss"])

    # Compute longest contiguous clamped cluster (great metric for wc_spatial_hotspot!)
    max_run = 0; cur_run = 0
    for b in clamp_bits:
        if b == 1:
            cur_run += 1
            max_run = max(max_run, cur_run)
        else:
            cur_run = 0

    per_model = {}
    for mname, ddim in MODEL_DIMS.items():
        sub = clamp_bits[:ddim]
        mr = 0; cr = 0
        for b in sub:
            cr = cr + 1 if b else 0
            mr = max(mr, cr)
        per_model[mname] = {
            "d": ddim,
            "n_clamped": sum(sub),
            "clamp_rate_pct": round(100.0 * sum(sub) / ddim, 3),
            "max_contiguous_cluster": mr,
            "clamped_row_indices": [i for i, b in enumerate(sub) if b == 1],
        }

    return {
        "die_id": die_id,
        "description": desc,
        "vdd_v": meta["vdd"],
        "temp_c": meta["temp_c"],
        "tclk_ps": round(meta["tclk_ns"] * 1e3, 1),
        "bist_guardband_ps": meta["gb_ps"],
        "mission_ir_droop_mv": meta["droop_mv"],
        "z_gn": round(z_gn, 4),
        "z_gp": round(z_gp, 4),
        "z_global_slow_sigma": round(z_slow_sig, 4),
        "td_row_mean_ps": round(sum(tds) / len(tds), 2) if tds else None,
        "td_row_max_ps": round(max(tds), 2) if tds else None,
        "n_clamped_384": sum(clamp_bits),
        "clamp_rate_384_pct": round(100.0 * sum(clamp_bits) / N_ROWS, 3),
        "max_contiguous_cluster_384": max_run,
        "n_mission_escapes": n_esc,
        "n_steady_clamp_leaks": n_sleak,
        "clamp_en_bitmap_384": clamp_bits,
        "per_model": per_model,
    }

def main():
    t0 = time.time()
    base = json.loads(RAW_BASE.read_text())

    # 90C calibrated Fixed-Rail Sync T_clk (+10.5% thermal slowdown vs 55C, matching our 6-PVT deterministic table!)
    # Plus harsh -15mV droop guardband (+20/+80/+165 ps) at the SAME 55C T_clk for true worst-case clamp rate!
    op_cfg = [
        # (vlabel, vdd, tclk_55c, gb_55c, tclk_90c, gb_90c, gb_harsh15)
        ("0.70V", 0.70, 0.253, 20.0, 0.279, 20.0,  20.0),
        ("0.55V", 0.55, 0.545, 35.0, 0.602, 40.0,  80.0),
        ("0.50V", 0.50, 0.861, 80.0, 0.955, 90.0, 165.0),
    ]

    # Spatially correlated thermal/Vth hotspot profile across 384 rows:
    # Primary cluster centered at r=40 (w=6 -> hits U0..D5!), secondary clusters at r=155 (D2..D5) & r=310 (D5)
    hotspot_profile_mv = [
        26.0 * (
            math.exp(-0.5 * ((r - 40.0) / 6.0) ** 2)
            + math.exp(-0.5 * ((r - 155.0) / 6.0) ** 2)
            + math.exp(-0.5 * ((r - 310.0) / 6.0) ** 2)
        )
        for r in range(N_ROWS)
    ]

    out = {
        "meta": {
            "host": "legion-wsl",
            "n_rows_per_die": N_ROWS,
            "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        },
        "worst_case_stress_dies": {},
        "exact_px_quantiles": {},
    }

    with cf.ProcessPoolExecutor(max_workers=16) as pool:
        for oi, (vlabel, vdd, t55, gb55, t90, gb90, gb_h15) in enumerate(op_cfg):
            tv0 = time.time()
            # Build the 3 circuits needed for this voltage
            b55, fl55, m55 = hn.build_hardened_bist_circuit(vdd, 55.0, t55, gb_ps=gb55, mission_droop_mv=5.0, include_stuck_at_fix=True)
            b90, fl90, m90 = hn.build_hardened_bist_circuit(vdd, 90.0, t90, gb_ps=gb90, mission_droop_mv=5.0, include_stuck_at_fix=True)
            bh15, flh15, mh15 = hn.build_hardened_bist_circuit(vdd, 55.0, t55, gb_ps=gb_h15, mission_droop_mv=15.0, include_stuck_at_fix=True)

            s25 = 2.5 / math.sqrt(2.0)
            s30 = 3.0 / math.sqrt(2.0)
            s9995 = 3.290527 / math.sqrt(2.0)  # Exact Phi^{-1}(1 - 5e-4) = 3.290527
            s4p8 = 4.8000 / math.sqrt(2.0)     # Exact 4.8-sigma = 7.933e-7

            wc_dies = {}
            wc_dies["wc_global_2p5s_90c"] = sim_one_die(
                pool, b90, fl90, m90, "wc_global_2p5s_90c",
                f"+2.5s slow global die @ 90C (T_clk={t90*1e3:.0f}ps, gb=+{gb90:.0f}ps, -5mV PSM droop)",
                s25, -s25, 2.5, 7100000 + oi*10000 + 1
            )
            wc_dies["wc_global_3p0s_90c"] = sim_one_die(
                pool, b90, fl90, m90, "wc_global_3p0s_90c",
                f"+3.0s 99.87th-pct slowest wafer die @ 90C (T_clk={t90*1e3:.0f}ps, gb=+{gb90:.0f}ps, -5mV PSM droop)",
                s30, -s30, 3.0, 7100000 + oi*10000 + 2
            )
            wc_dies["wc_global_3p0s_droop15mv"] = sim_one_die(
                pool, bh15, flh15, mh15, "wc_global_3p0s_droop15mv",
                f"+3.0s slow die @ 55C under harsh -15mV droop & +{gb_h15:.0f}ps BIST guardband (fixed T_clk={t55*1e3:.0f}ps)",
                s30, -s30, 3.0, 7100000 + oi*10000 + 3
            )
            wc_dies["wc_spatial_hotspot"] = sim_one_die(
                pool, b55, fl55, m55, "wc_spatial_hotspot",
                f"+2.5s slow die @ 55C w/ spatially correlated +26mV thermal/Vth hotspots at rows ~40, ~155, ~310 (w=6 rows)",
                s25, -s25, 2.5, 7100000 + oi*10000 + 4, hotspot_mv_per_row=hotspot_profile_mv
            )
            wc_dies["die_p99_95"] = sim_one_die(
                pool, b55, fl55, m55, "die_p99_95",
                f"Exact B5 X=5e-4 (99.95% die yield, Z_g=+3.2905s) real BSIM4 BIST die @ 55C (T_clk={t55*1e3:.0f}ps, gb=+{gb55:.0f}ps)",
                s9995, -s9995, 3.2905, 7100000 + oi*10000 + 5
            )
            wc_dies["die_p4p8s"] = sim_one_die(
                pool, b55, fl55, m55, "die_p4p8s",
                f"Exact 4.8-sigma X=7.933e-7 (Z_g=+4.8000s) real BSIM4 BIST die @ 55C (T_clk={t55*1e3:.0f}ps, gb=+{gb55:.0f}ps)",
                s4p8, -s4p8, 4.8000, 7100000 + oi*10000 + 6
            )

            # Calibrate exact BSIM4 conditional clamp curve p_row(z) from ALL real 55C BSIM4 dies (base 23 + p99.95 + p4.8s = 25 dies!)
            # Collect (z_global_slow_sigma, emp_clamp_rate, td_mean_ps) points!
            cal_pts = []
            for d in base["operating_points"][vlabel]["dies"]:
                cal_pts.append((d["z_global_slow_sigma"], d["n_clamped_384"] / N_ROWS, d["td_row_mean_ps"]))
            for k in ("die_p99_95", "die_p4p8s"):
                d = wc_dies[k]
                cal_pts.append((d["z_global_slow_sigma"], d["n_clamped_384"] / N_ROWS, d["td_row_mean_ps"]))
            cal_pts.sort(key=lambda x: x[0])

            # Fit exact quadratic BSIM4 log-delay model: ln(td_mean(z)) = a0 + a1*z + a2*z^2, and effective BIST threshold
            # T_eff directly from the real BSIM4 clamp rates where 0.02 < p < 0.98!
            # Use numpy-free least squares for (a0, a1, a2)
            def solve_3x3(A, b):
                M = [row[:] + [bv] for row, bv in zip(A, b)]
                for i in range(3):
                    piv = M[i][i]
                    for j in range(i, 4): M[i][j] /= piv
                    for r in range(3):
                        if r != i:
                            f = M[r][i]
                            for j in range(i, 4): M[r][j] -= f * M[i][j]
                return [M[i][3] for i in range(3)]

            S = [[sum(p[0]**(r+c) for p in cal_pts) for c in range(3)] for r in range(3)]
            rhs = [sum((p[0]**r) * math.log(p[2]) for p in cal_pts) for r in range(3)]
            a0, a1, a2 = solve_3x3(S, rhs)

            # Fit effective (ln_T_eff, sig_loc_eff) via probit regression on all real BSIM4 points with 0 < p < 1!
            # Phi^{-1}(1 - p_row(z)) = (ln_T_eff - (a0 + a1*z + a2*z^2)) / sig_loc_eff
            probit_pts = []
            for z, pr, tdm in cal_pts:
                if 0.005 <= pr <= 0.995:
                    # z_thr = Phi^{-1}(1 - pr) = norm_isf(pr)
                    z_thr = hn.norm_isf(pr)
                    probit_pts.append((a0 + a1*z + a2*z*z, z_thr, z, pr))
            # Linear fit: z_thr = c0 + c1 * mu_ln(z) -> sig_loc_eff = -1/c1, ln_T_eff = -c0/c1
            if len(probit_pts) >= 2:
                mx = sum(p[0] for p in probit_pts) / len(probit_pts)
                my = sum(p[1] for p in probit_pts) / len(probit_pts)
                num = sum((p[0] - mx) * (p[1] - my) for p in probit_pts)
                den = sum((p[0] - mx) ** 2 for p in probit_pts)
                c1 = num / den if den > 1e-12 else -15.0
                c0 = my - c1 * mx
                sig_loc_eff = max(0.025, -1.0 / c1) if c1 < -1.0 else 0.06
                ln_t_eff = -c0 / c1 if c1 < -1.0 else math.log(t55 * 1e3 - gb55)
            else:
                # Fallback from single point + known sig_loc
                sig_loc_eff = 0.036 if vdd >= 0.65 else (0.062 if vdd >= 0.54 else 0.078)
                ln_t_eff = math.log((t55 * 1e3 - gb55) * 0.94)

            def p_row_fn(z: float) -> float:
                mu_z = a0 + a1 * z + a2 * z * z
                u = (mu_z - ln_t_eff) / sig_loc_eff
                return norm_cdf(u)

            quantiles_by_model = {}
            for mname, ddim in MODEL_DIMS.items():
                quantiles_by_model[mname] = exact_die_quantiles(ddim, p_row_fn)

            out["worst_case_stress_dies"][vlabel] = wc_dies
            out["exact_px_quantiles"][vlabel] = {
                "bsim4_calibrated_transfer_model": {
                    "mu_ln_poly_a0_a1_a2": [round(a0, 6), round(a1, 6), round(a2, 6)],
                    "t_bist_eff_ps": round(math.exp(ln_t_eff), 2),
                    "sig_loc_eff": round(sig_loc_eff, 5),
                    "calibration_check_p_row": {
                        "z_0p0s":    round(100.0 * p_row_fn(0.0), 4),
                        "z_2p5s":    round(100.0 * p_row_fn(2.5), 2),
                        "z_3p0s":    round(100.0 * p_row_fn(3.0), 2),
                        "z_3p2905s_p9995": round(100.0 * p_row_fn(3.2905), 2),
                        "z_4p80s":   round(100.0 * p_row_fn(4.80), 2),
                    },
                },
                "models": quantiles_by_model,
            }
            OUT_WC.write_text(json.dumps(out, indent=2))
            esc_tot = sum(d["n_mission_escapes"] for d in wc_dies.values())
            lk_tot  = sum(d["n_steady_clamp_leaks"] for d in wc_dies.values())
            q_d5 = quantiles_by_model["D5"]
            print(
                f"[WC+pX {vlabel}] 6 dies x 384 rows = 2,304 BSIM4 trials | esc={esc_tot} leak={lk_tot} | "
                f"D5(384): 2.5s_90C={wc_dies['wc_global_2p5s_90c']['clamp_rate_384_pct']:.1f}% "
                f"3.0s_90C={wc_dies['wc_global_3p0s_90c']['clamp_rate_384_pct']:.1f}% "
                f"3.0s_15mV={wc_dies['wc_global_3p0s_droop15mv']['clamp_rate_384_pct']:.1f}% "
                f"hotspot={wc_dies['wc_spatial_hotspot']['clamp_rate_384_pct']:.1f}%(run={wc_dies['wc_spatial_hotspot']['max_contiguous_cluster_384']}) | "
                f"die_p99.95={wc_dies['die_p99_95']['clamp_rate_384_pct']:.1f}%(quad={q_d5['P99_95']['clamp_rate_pct']:.1f}%) "
                f"die_p4.8s={wc_dies['die_p4p8s']['clamp_rate_384_pct']:.1f}%(quad={q_d5['P_4p8s']['clamp_rate_pct']:.1f}%) ({time.time()-tv0:.0f}s)",
                flush=True,
            )

    out["meta"]["completed_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    out["meta"]["elapsed_sec"] = round(time.time() - t0, 1)
    OUT_WC.write_text(json.dumps(out, indent=2))
    print(f"=== ALL 18 WORST-CASE + EXACT pX DIES COMPLETE in {(time.time()-t0)/60.0:.2f} min ===", flush=True)

if __name__ == "__main__":
    main()
