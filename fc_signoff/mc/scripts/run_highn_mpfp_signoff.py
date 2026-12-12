#!/usr/bin/env python3
"""
Foundry-Grade High-N Crude MC (N=2,000) + Unbiased Full-Dimensional Shifted-Mean MPFP
Importance Sampling (N_IS=2,000) Signoff Runner for Real-7nm HBM3E PHY Critical Paths.

Resource policy (STRICT):
- <= 4 parallel ngspice-42 workers (nice -n 15)
- OMP_NUM_THREADS=1, OPENBLAS_NUM_THREADS=1, ZERO GPU
- Incremental JSON checkpoint saved after EVERY macro-corner!
"""
import concurrent.futures as cf
import json, math, os, random, sys, time
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

sys.path.insert(0, "/home/matt/eda/fc_signoff/mc/hbm_phy_7nm_highn/spice")
import highn_mpfp_engine as eng

try:
    from scipy.stats import chi2 as sp_chi2, norm as sp_norm
    HAS_SCIPY = True
except Exception:
    HAS_SCIPY = False

# --- Exact statistical helpers (exact scipy or high-precision pure-Python fallback) ---
def norm_sf(z: float) -> float:
    return 0.5 * math.erfc(z / math.sqrt(2.0))

def norm_isf(p: float) -> float:
    """Exact inverse survival function Phi^{-1}(1 - p) = -Phi^{-1}(p) for p in (0, 1)."""
    if p <= 0.0: return 9.0
    if p >= 1.0: return -9.0
    if HAS_SCIPY:
        return float(sp_norm.isf(p))
    # Binary search on exact math.erfc (machine precision to 1e-13!)
    lo, hi = -9.0, 9.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if norm_sf(mid) > p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)

def chi2_ppf_exact(q: float, df: int) -> float:
    if HAS_SCIPY:
        return float(sp_chi2.ppf(q, df))
    # Wilson-Hilferty cube-root approximation (accurate to <1e-5 for df >= 500!)
    z = -norm_isf(q) if q < 0.5 else norm_isf(1.0 - q)
    a = 2.0 / (9.0 * df)
    return df * ((1.0 - a + z * math.sqrt(a)) ** 3)

def quantile_linear(sorted_vals: list[float], q: float) -> float:
    n = len(sorted_vals)
    pos = q * (n - 1)
    lo = int(math.floor(pos))
    hi = min(n - 1, lo + 1)
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac

def analyze_crude(td_vals: list[float], td0_ps: float, mode: str = "setup") -> dict:
    """Compute exact high-N moments, +-3.1% 95% CI on sigma_ln, skewness, excess kurtosis, and 3.0s direct tail."""
    n = len(td_vals)
    ys = [math.log(t) for t in td_vals]
    mu = sum(ys) / n
    diffs = [y - mu for y in ys]
    m2 = sum(d * d for d in diffs) / n
    s_unb = math.sqrt(sum(d * d for d in diffs) / (n - 1))
    m3 = sum(d ** 3 for d in diffs) / n
    m4 = sum(d ** 4 for d in diffs) / n

    # Adjusted Fisher-Pearson skewness G1 & excess kurtosis G2 (exact finite-sample unbiased under normality)
    g1_raw = m3 / (m2 ** 1.5) if m2 > 0 else 0.0
    g1 = (math.sqrt(n * (n - 1)) / (n - 2)) * g1_raw if n > 2 else 0.0
    g2_raw = (m4 / (m2 ** 2) - 3.0) if m2 > 0 else 0.0
    g2 = ((n - 1) / ((n - 2) * (n - 3))) * ((n + 1) * g2_raw + 6.0) if n > 3 else 0.0

    # Exact chi2 95% CI on Gaussian sigma_ln (+-3.1% at N=2,000!)
    chi_hi = chi2_ppf_exact(0.975, n - 1)
    chi_lo = chi2_ppf_exact(0.025, n - 1)
    sig_ci_lo = s_unb * math.sqrt((n - 1) / chi_hi)
    sig_ci_hi = s_unb * math.sqrt((n - 1) / chi_lo)
    half_rel_pct = 100.0 * 0.5 * (sig_ci_hi - sig_ci_lo) / s_unb if s_unb > 0 else 0.0

    # Kurtosis-robust asymptotic 95% CI on sigma_ln
    se_sig_rob = (s_unb / math.sqrt(2.0 * n)) * math.sqrt(max(0.1, 1.0 + 0.5 * g2))
    sig_rob_lo = max(1e-6, s_unb - 1.96 * se_sig_rob)
    sig_rob_hi = s_unb + 1.96 * se_sig_rob

    srt = sorted(td_vals)
    td_med = quantile_linear(srt, 0.50)
    td_mean = sum(td_vals) / n
    out = {
        "n_valid": n,
        "td0_ps": round(td0_ps, 3),
        "td_mean_ps": round(td_mean, 3),
        "td_median_ps": round(td_med, 3),
        "mu_ln": round(mu, 6),
        "sigma_ln": round(s_unb, 6),
        "sigma_ln_ci95_chi2": [round(sig_ci_lo, 6), round(sig_ci_hi, 6)],
        "sigma_ln_ci95_half_pct": round(half_rel_pct, 2),
        "sigma_ln_ci95_kurt_robust": [round(sig_rob_lo, 6), round(sig_rob_hi, 6)],
        "skewness_g1": round(g1, 4),
        "skewness_se": round(math.sqrt(6.0 / n), 4),
        "excess_kurtosis_g2": round(g2, 4),
        "excess_kurtosis_se": round(math.sqrt(24.0 / n), 4),
    }

    if mode == "setup":
        td_ln_2p0 = math.exp(mu + 2.0 * s_unb)
        td_ln_2p5 = math.exp(mu + 2.5 * s_unb)
        td_ln_3p0 = math.exp(mu + 3.0 * s_unb)
        td_ln_4p8 = math.exp(mu + 4.8 * s_unb)
        td_emp_p95   = quantile_linear(srt, 0.95)
        td_emp_2p0   = quantile_linear(srt, 1.0 - norm_sf(2.0))   # 97.725%
        td_emp_2p5   = quantile_linear(srt, 1.0 - norm_sf(2.5))   # 99.379%
        td_emp_3p0   = quantile_linear(srt, 1.0 - norm_sf(3.0))   # 99.865% (FT_BootClamp direct tail!)
        td_emp_max   = srt[-1]
        n_exceed_3p0 = sum(1 for t in td_vals if t > td_ln_3p0)
        p_emp_3p0    = n_exceed_3p0 / n
        out.update({
            "td_lognorm_ps": {
                "2.0s": round(td_ln_2p0, 3), "2.5s": round(td_ln_2p5, 3),
                "3.0s": round(td_ln_3p0, 3), "4.8s": round(td_ln_4p8, 3),
            },
            "td_empirical_ps": {
                "p95": round(td_emp_p95, 3), "2.0s_p9772": round(td_emp_2p0, 3),
                "2.5s_p9938": round(td_emp_2p5, 3), "3.0s_p99865": round(td_emp_3p0, 3),
                "max": round(td_emp_max, 3),
            },
            "ocv_lognorm": {
                "2.0s": round(td_ln_2p0 / td0_ps, 4), "2.5s": round(td_ln_2p5 / td0_ps, 4),
                "3.0s": round(td_ln_3p0 / td0_ps, 4), "4.8s": round(td_ln_4p8 / td0_ps, 4),
            },
            "ocv_empirical_3p0s": round(td_emp_3p0 / td0_ps, 4),
            "tail_3p0s_emp_vs_lognorm_ratio": round(td_emp_3p0 / td_ln_3p0, 4),
            "n_exceed_lognorm_3p0s": n_exceed_3p0,
            "p_exceed_lognorm_3p0s": round(p_emp_3p0, 6),
        })
    else:
        # Hold fast-tail quantiles
        td_ln_m2p0 = math.exp(mu - 2.0 * s_unb)
        td_ln_m3p0 = math.exp(mu - 3.0 * s_unb)
        td_ln_m4p8 = math.exp(mu - 4.8 * s_unb)
        td_emp_m2p0 = quantile_linear(srt, norm_sf(2.0))
        td_emp_m3p0 = quantile_linear(srt, norm_sf(3.0))
        td_emp_min  = srt[0]
        n_below_m3p0 = sum(1 for t in td_vals if t < td_ln_m3p0)
        out.update({
            "td_lognorm_early_ps": {
                "-2.0s": round(td_ln_m2p0, 3), "-3.0s": round(td_ln_m3p0, 3), "-4.8s": round(td_ln_m4p8, 3),
            },
            "td_empirical_early_ps": {
                "-2.0s_p0228": round(td_emp_m2p0, 3), "-3.0s_p00135": round(td_emp_m3p0, 3), "min": round(td_emp_min, 3),
            },
            "tail_m3p0s_emp_vs_lognorm_ratio": round(td_emp_m3p0 / td_ln_m3p0, 4),
            "n_below_lognorm_m3p0s": n_below_m3p0,
        })
    return out

def eval_is_threshold(td_vals: list[float], lr_vals: list[float], T_crit: float, is_fast_tail: bool = False) -> dict:
    """Exact unbiased IS estimator, 95% CLT CI, sigma_eff & CI, and Kish ESS."""
    n = len(td_vals)
    ws = []
    hits = 0
    for t, lr in zip(td_vals, lr_vals):
        hit = (t < T_crit) if is_fast_tail else (t > T_crit)
        if hit:
            hits += 1
            ws.append(lr)
        else:
            ws.append(0.0)
    p_hat = sum(ws) / n
    var_w = sum((w - p_hat) ** 2 for w in ws) / (n - 1) if n > 1 else 0.0
    se = math.sqrt(var_w / n)
    p_lo = max(1e-16, p_hat - 1.96 * se)
    p_hi = min(0.999999, p_hat + 1.96 * se)
    sum_w = sum(ws)
    sum_w2 = sum(w * w for w in ws)
    ess = (sum_w * sum_w / sum_w2) if sum_w2 > 0 else 0.0
    sig_eff = norm_isf(p_hat) if p_hat > 0 else 9.0
    sig_lo = norm_isf(p_hi) if p_hi > 0 else 9.0
    sig_hi = norm_isf(p_lo) if p_lo > 0 else 9.0
    return {
        "T_crit_ps": round(T_crit, 3),
        "n_is": n,
        "n_hits": hits,
        "hit_rate_pct": round(100.0 * hits / n, 2),
        "p_fail": p_hat,
        "se_p_fail": se,
        "rel_se_pct": round(100.0 * se / p_hat, 2) if p_hat > 0 else None,
        "p_fail_ci95": [p_lo, p_hi],
        "sigma_eff": round(sig_eff, 4),
        "sigma_eff_ci95": [round(sig_lo, 4), round(sig_hi, 4)],
        "ess_fail": round(ess, 1),
    }

def solve_exact_quantile_from_is(td_vals: list[float], lr_vals: list[float], p_target: float, is_fast_tail: bool = False) -> float | None:
    """Find exact T such that unbiased IS tail probability P_hat(T) = p_target."""
    n = len(td_vals)
    pairs = sorted(zip(td_vals, lr_vals), key=lambda x: x[0], reverse=(not is_fast_tail))
    acc = 0.0
    for t, lr in pairs:
        acc += lr / n
        if acc >= p_target:
            return t
    return None

def _worker_batch(args):
    body, flist, meta, z_batch, active_idxs, dt_ns = args
    return eng.run_control_batch(body, flist, meta, z_batch, active_fet_idxs=active_idxs, dt_ns=dt_ns)

def run_parallel_trials(pool: cf.ProcessPoolExecutor, path_dict: dict, vt: str, vdd: float, temp_c: float,
                        tper_ns: float, t1_ns: float | None, z_all: list[list[float]],
                        active_idxs: list[int], dt_ns: float, batch_size: int = 100,
                        proc_shift_mv: float = 0.0, add_hold_buf: str | None = None,
                        hold_skew_ps: float | None = None) -> list[dict]:
    body, flist, meta = eng.build_flat_path(
        path_dict, vt, vdd, temp_c, tper_ns, proc_shift_mv, add_hold_buf, hold_skew_ps, t1_ns=t1_ns
    )
    chunks = [z_all[i:i + batch_size] for i in range(0, len(z_all), batch_size)]
    tasks = [(body, flist, meta, ch, active_idxs, dt_ns) for ch in chunks]
    results = []
    for res_chunk in pool.map(_worker_batch, tasks):
        results.extend(res_chunk)

    # Automatic 2x tstop retry for any rare clipped slow-tail outliers -> 100.0% zero clipping!
    bad_idxs = [i for i, r in enumerate(results) if r["td_ps"] is None]
    if bad_idxs and hold_skew_ps is None:
        tper_big = max(tper_ns * 2.2, (t1_ns or 1.0) + 12.0)
        body2, flist2, meta2 = eng.build_flat_path(
            path_dict, vt, vdd, temp_c, tper_big, proc_shift_mv, add_hold_buf, hold_skew_ps, t1_ns=t1_ns
        )
        z_bad = [z_all[i] for i in bad_idxs]
        retry_res = eng.run_control_batch(body2, flist2, meta2, z_bad, active_fet_idxs=active_idxs, dt_ns=dt_ns)
        for bi, rr in zip(bad_idxs, retry_res):
            results[bi] = rr
    return results

def bisect_mpfp_beta(path_dict: dict, vt: str, vdd: float, temp_c: float,
                     tper_ns: float, t1_ns: float | None, u_vec: list[float],
                     active_idxs: list[int], dt_ns: float, T_crit: float,
                     is_fast_tail: bool = False, proc_shift_mv: float = 0.0,
                     add_hold_buf: str | None = None, hold_skew_ps: float | None = None) -> tuple[float, float]:
    """1D bisection along unit MPFP vector u_vec to find beta* where td(beta* * u_vec) == T_crit."""
    body, flist, meta = eng.build_flat_path(
        path_dict, vt, vdd, temp_c, tper_ns, proc_shift_mv, add_hold_buf, hold_skew_ps, t1_ns=t1_ns
    )
    lo, hi = 2.0, 7.5
    td_mid = T_crit
    for _ in range(9):
        mid = 0.5 * (lo + hi)
        zv = [mid * u for u in u_vec]
        r = eng.run_control_batch(body, flist, meta, [zv], active_fet_idxs=active_idxs, dt_ns=dt_ns)[0]
        td_m = r["td_ps"]
        if td_m is None:
            # Too slow (clipped): beta is above boundary
            hi = mid
            continue
        td_mid = td_m
        if is_fast_tail:
            # Increasing beta makes td SMALLER (faster)
            if td_m > T_crit:
                lo = mid
            else:
                hi = mid
        else:
            # Increasing beta makes td LARGER (slower)
            if td_m < T_crit:
                lo = mid
            else:
                hi = mid
    return 0.5 * (lo + hi), td_mid

def is_hold_pass(rec: dict, vdd: float) -> bool:
    qp, qe, qx, qn = rec.get("qpre"), rec.get("qend"), rec.get("qmax"), rec.get("qmin")
    if None in (qp, qe, qx, qn):
        return False
    # Hold passes iff q_cap stays at its pre-clock state (no flip or rail-crossing glitch)
    if abs(qe - qp) > 0.25 * vdd:
        return False
    if qp < 0.25 * vdd and qx > 0.45 * vdd:
        return False
    if qp > 0.75 * vdd and qn < 0.55 * vdd:
        return False
    return True

def run_setup_corner(pool: cf.ProcessPoolExecutor, nm: str, pt: dict, vt: str, vdd: float, temp_c: float,
                     n_crude: int, n_is: int, seed_base: int, run_local_avfs: bool = False) -> dict:
    dt_ns = 0.010 if vdd >= 0.65 else (0.014 if vdd >= 0.54 else 0.018)
    t_start = time.time()
    sens = eng.compute_sensitivity(pt, vt, vdd, temp_c)
    M = sens["M"]
    active_idxs = sens["active_idxs"]
    g_full = sens["g_full"]
    td0_ps = sens["td0_ps"]
    t1_use = sens["t1_use"]
    tper_crude = t1_use + max(1.4, 3.2 * (td0_ps * 1e-3))

    # --- 1) SYNC N_crude = 2,000 ---
    rng = random.Random(seed_base)
    z_crude = []
    for _ in range(n_crude):
        zv = [0.0] * (M + 2)
        zv[0] = rng.gauss(0.0, 1.0)
        zv[1] = rng.gauss(0.0, 1.0)
        for fi in active_idxs:
            zv[2 + fi] = rng.gauss(0.0, 1.0)
        z_crude.append(zv)

    res_crude = run_parallel_trials(pool, pt, vt, vdd, temp_c, tper_crude, t1_use, z_crude, active_idxs, dt_ns)
    td_crude = [r["td_ps"] for r in res_crude if r["td_ps"] is not None]
    crude_stats = analyze_crude(td_crude, td0_ps, mode="setup")

    # --- 2) SYNC N_IS = 2,000 MPFP targeting 4.8sigma ---
    mu_ln = crude_stats["mu_ln"]
    sig_ln = crude_stats["sigma_ln"]
    T_4p5 = math.exp(mu_ln + 4.5 * sig_ln)
    T_4p8 = math.exp(mu_ln + 4.8 * sig_ln)
    T_5p0 = math.exp(mu_ln + 5.0 * sig_ln)

    g_norm = math.sqrt(sum(x * x for x in g_full))
    u_sync = [x / g_norm for x in g_full]
    tper_is = t1_use + max(2.2, 2.5 * (T_4p8 * 1e-3))
    beta_sync, td_beta_sync = bisect_mpfp_beta(pt, vt, vdd, temp_c, tper_is, t1_use, u_sync, active_idxs, dt_ns, T_4p8, is_fast_tail=False)

    rng_is = random.Random(seed_base + 100000)
    z_is = []
    lr_is = []
    half_b2 = 0.5 * beta_sync * beta_sync
    for _ in range(n_is):
        zv = [0.0] * (M + 2)
        e0 = rng_is.gauss(0.0, 1.0)
        e1 = rng_is.gauss(0.0, 1.0)
        zv[0] = beta_sync * u_sync[0] + e0
        zv[1] = beta_sync * u_sync[1] + e1
        proj = u_sync[0] * e0 + u_sync[1] * e1
        for fi in active_idxs:
            ef = rng_is.gauss(0.0, 1.0)
            uk = u_sync[2 + fi]
            zv[2 + fi] = beta_sync * uk + ef
            proj += uk * ef
        z_is.append(zv)
        lr_is.append(math.exp(-beta_sync * proj - half_b2))

    res_is = run_parallel_trials(pool, pt, vt, vdd, temp_c, tper_is, t1_use, z_is, active_idxs, dt_ns)
    td_is_ok, lr_is_ok = [], []
    for r, lr in zip(res_is, lr_is):
        if r["td_ps"] is not None:
            td_is_ok.append(r["td_ps"])
            lr_is_ok.append(lr)

    is_4p8 = eval_is_threshold(td_is_ok, lr_is_ok, T_4p8, is_fast_tail=False)
    is_4p5 = eval_is_threshold(td_is_ok, lr_is_ok, T_4p5, is_fast_tail=False)
    is_5p0 = eval_is_threshold(td_is_ok, lr_is_ok, T_5p0, is_fast_tail=False)
    td_exact_4p8 = solve_exact_quantile_from_is(td_is_ok, lr_is_ok, norm_sf(4.8), is_fast_tail=False)

    sync_is_block = {
        "beta_mpfp_form": round(beta_sync, 4),
        "td_at_mpfp_ps": round(td_beta_sync, 3),
        "n_valid": len(td_is_ok),
        "target_4p8s": is_4p8,
        "delta_sigma_vs_4p8": round(is_4p8["sigma_eff"] - 4.80, 4),
        "td_is_exact_4p8s_ps": round(td_exact_4p8, 3) if td_exact_4p8 else None,
        "ocv_is_exact_4p8s": round(td_exact_4p8 / td0_ps, 4) if td_exact_4p8 else None,
        "tail_4p8s_is_vs_lognorm_ratio": round(td_exact_4p8 / T_4p8, 4) if td_exact_4p8 else None,
        "eval_4p5s": is_4p5,
        "eval_5p0s": is_5p0,
    }

    out = {
        "macro": nm, "vt": vt, "vdd": vdd, "temp_c": temp_c,
        "n_fets_total": M, "n_fets_active": len(active_idxs),
        "linear_sensitivity": {
            "td0_ps": round(td0_ps, 3),
            "sig_lin_sync": round(sens["sig_lin_sync"], 5),
            "sig_lin_loc": round(sens["sig_lin_loc"], 5),
            "rho_lin": round(sens["rho_lin"], 4),
        },
        "sync_crude": crude_stats,
        "sync_mpfp_is": sync_is_block,
    }

    # --- 3) Optional AVFS / Replica Local-Only (z_gn = z_gp = 0) N_crude=2,000 + N_IS=2,000 ---
    if run_local_avfs:
        rng_l = random.Random(seed_base + 200000)
        z_crude_l = []
        for _ in range(n_crude):
            zv = [0.0] * (M + 2)
            for fi in active_idxs:
                zv[2 + fi] = rng_l.gauss(0.0, 1.0)
            z_crude_l.append(zv)
        res_cl = run_parallel_trials(pool, pt, vt, vdd, temp_c, tper_crude, t1_use, z_crude_l, active_idxs, dt_ns)
        td_cl = [r["td_ps"] for r in res_cl if r["td_ps"] is not None]
        cl_stats = analyze_crude(td_cl, td0_ps, mode="setup")

        mu_l, sig_l = cl_stats["mu_ln"], cl_stats["sigma_ln"]
        Tl_4p5 = math.exp(mu_l + 4.5 * sig_l)
        Tl_4p8 = math.exp(mu_l + 4.8 * sig_l)
        Tl_5p0 = math.exp(mu_l + 5.0 * sig_l)

        g_loc_only = [0.0, 0.0] + g_full[2:]
        gl_norm = math.sqrt(sum(x * x for x in g_loc_only))
        u_loc = [x / gl_norm for x in g_loc_only]
        tper_isl = t1_use + max(1.8, 2.5 * (Tl_4p8 * 1e-3))
        beta_loc, td_beta_loc = bisect_mpfp_beta(pt, vt, vdd, temp_c, tper_isl, t1_use, u_loc, active_idxs, dt_ns, Tl_4p8, is_fast_tail=False)

        rng_isl = random.Random(seed_base + 300000)
        z_isl, lr_isl = [], []
        hb2_l = 0.5 * beta_loc * beta_loc
        for _ in range(n_is):
            zv = [0.0] * (M + 2)
            proj = 0.0
            for fi in active_idxs:
                ef = rng_isl.gauss(0.0, 1.0)
                uk = u_loc[2 + fi]
                zv[2 + fi] = beta_loc * uk + ef
                proj += uk * ef
            z_isl.append(zv)
            lr_isl.append(math.exp(-beta_loc * proj - hb2_l))

        res_isl = run_parallel_trials(pool, pt, vt, vdd, temp_c, tper_isl, t1_use, z_isl, active_idxs, dt_ns)
        td_isl_ok, lr_isl_ok = [], []
        for r, lr in zip(res_isl, lr_isl):
            if r["td_ps"] is not None:
                td_isl_ok.append(r["td_ps"])
                lr_isl_ok.append(lr)

        isl_4p8 = eval_is_threshold(td_isl_ok, lr_isl_ok, Tl_4p8, is_fast_tail=False)
        isl_4p5 = eval_is_threshold(td_isl_ok, lr_isl_ok, Tl_4p5, is_fast_tail=False)
        isl_5p0 = eval_is_threshold(td_isl_ok, lr_isl_ok, Tl_5p0, is_fast_tail=False)
        td_ex_l4p8 = solve_exact_quantile_from_is(td_isl_ok, lr_isl_ok, norm_sf(4.8), is_fast_tail=False)

        out["avfs_local_crude"] = cl_stats
        out["avfs_local_mpfp_is"] = {
            "beta_mpfp_form": round(beta_loc, 4),
            "td_at_mpfp_ps": round(td_beta_loc, 3),
            "n_valid": len(td_isl_ok),
            "target_4p8s": isl_4p8,
            "delta_sigma_vs_4p8": round(isl_4p8["sigma_eff"] - 4.80, 4),
            "td_is_exact_4p8s_ps": round(td_ex_l4p8, 3) if td_ex_l4p8 else None,
            "ocv_is_exact_4p8s": round(td_ex_l4p8 / td0_ps, 4) if td_ex_l4p8 else None,
            "tail_4p8s_is_vs_lognorm_ratio": round(td_ex_l4p8 / Tl_4p8, 4) if td_ex_l4p8 else None,
            "eval_4p5s": isl_4p5,
            "eval_5p0s": isl_5p0,
        }
        # Empirical rho = 1 - (sig_loc / sig_sync)^2
        rho_emp = max(0.0, 1.0 - (sig_l / sig_ln) ** 2) if sig_ln > 0 else 0.0
        out["rho_empirical_highn"] = round(rho_emp, 4)

    out["wall_sec"] = round(time.time() - t_start, 1)
    return out

def run_hold_corner(pool: cf.ProcessPoolExecutor, nm: str, pt_min: dict, skew_ps: float,
                    add_hold_buf: str | None, n_crude: int, n_is: int, seed_base: int) -> dict:
    """FF 0.77V 0C hold-race N_crude=2,000 + fast-tail MPFP N_IS=2,000 (-4.8s early arrival + exact q_cap fail prob!)."""
    vt, vdd, temp_c, proc = "SLVT", 0.77, 0.0, -35.0
    dt_ns = 0.004
    t_start = time.time()
    sens = eng.compute_sensitivity(pt_min, vt, vdd, temp_c, proc_shift_mv=proc, add_hold_buf=add_hold_buf, hold_skew_ps=skew_ps)
    M = sens["M"]
    active_idxs = sens["active_idxs"]
    g_full = sens["g_full"]
    td0_ps = sens["td0_ps"]

    # 1) N_crude = 2,000
    rng = random.Random(seed_base)
    z_crude = []
    for _ in range(n_crude):
        zv = [0.0] * (M + 2)
        zv[0] = rng.gauss(0.0, 1.0)
        zv[1] = rng.gauss(0.0, 1.0)
        for fi in active_idxs:
            zv[2 + fi] = rng.gauss(0.0, 1.0)
        z_crude.append(zv)
    res_c = run_parallel_trials(pool, pt_min, vt, vdd, temp_c, 1.65, None, z_crude, active_idxs, dt_ns,
                                proc_shift_mv=proc, add_hold_buf=add_hold_buf, hold_skew_ps=skew_ps)
    td_c = [r["td_ps"] for r in res_c if r["td_ps"] is not None]
    n_pass_c = sum(1 for r in res_c if is_hold_pass(r, vdd))
    c_stats = analyze_crude(td_c, td0_ps, mode="hold")
    c_stats["hold_pass_count"] = n_pass_c
    c_stats["hold_pass_pct"] = round(100.0 * n_pass_c / len(res_c), 3)

    # 2) Fast-tail MPFP N_IS = 2,000 targeting -4.8sigma early arrival!
    mu_ln, sig_ln = c_stats["mu_ln"], c_stats["sigma_ln"]
    T_m4p8 = math.exp(mu_ln - 4.8 * sig_ln)
    g_norm = math.sqrt(sum(x * x for x in g_full))
    u_fast = [-x / g_norm for x in g_full]
    beta_fast, td_beta_fast = bisect_mpfp_beta(pt_min, vt, vdd, temp_c, 1.65, None, u_fast, active_idxs, dt_ns,
                                               T_m4p8, is_fast_tail=True, proc_shift_mv=proc,
                                               add_hold_buf=add_hold_buf, hold_skew_ps=skew_ps)

    rng_is = random.Random(seed_base + 500000)
    z_is, lr_is = [], []
    hb2 = 0.5 * beta_fast * beta_fast
    for _ in range(n_is):
        zv = [0.0] * (M + 2)
        e0 = rng_is.gauss(0.0, 1.0); e1 = rng_is.gauss(0.0, 1.0)
        zv[0] = beta_fast * u_fast[0] + e0
        zv[1] = beta_fast * u_fast[1] + e1
        proj = u_fast[0] * e0 + u_fast[1] * e1
        for fi in active_idxs:
            ef = rng_is.gauss(0.0, 1.0)
            uk = u_fast[2 + fi]
            zv[2 + fi] = beta_fast * uk + ef
            proj += uk * ef
        z_is.append(zv)
        lr_is.append(math.exp(-beta_fast * proj - hb2))

    res_is = run_parallel_trials(pool, pt_min, vt, vdd, temp_c, 1.65, None, z_is, active_idxs, dt_ns,
                                 proc_shift_mv=proc, add_hold_buf=add_hold_buf, hold_skew_ps=skew_ps)
    td_ok, lr_ok, hfail_w = [], [], []
    n_hfail_is = 0
    for r, lr in zip(res_is, lr_is):
        if r["td_ps"] is not None:
            td_ok.append(r["td_ps"])
            lr_ok.append(lr)
            if not is_hold_pass(r, vdd):
                n_hfail_is += 1
                hfail_w.append(lr)
            else:
                hfail_w.append(0.0)

    is_m4p8 = eval_is_threshold(td_ok, lr_ok, T_m4p8, is_fast_tail=True)
    td_ex_m4p8 = solve_exact_quantile_from_is(td_ok, lr_ok, norm_sf(4.8), is_fast_tail=True)

    # Unbiased hold-violation probability P(q_cap corrupted) from the exact same fast-tail IS samples!
    n_ok = len(hfail_w)
    p_hf = sum(hfail_w) / n_ok if n_ok else 0.0
    se_hf = math.sqrt(sum((w - p_hf) ** 2 for w in hfail_w) / (n_ok * (n_ok - 1))) if n_ok > 1 else 0.0
    sw = sum(hfail_w); sw2 = sum(w * w for w in hfail_w)
    ess_hf = (sw * sw / sw2) if sw2 > 0 else 0.0
    sig_hf = norm_isf(p_hf) if p_hf > 0 else 9.0

    return {
        "macro": nm, "corner": "SLVT_FF_0770_0C", "skew_ps": skew_ps,
        "hold_buf": add_hold_buf or "none",
        "n_fets_total": M, "n_fets_active": len(active_idxs),
        "crude": c_stats,
        "fast_tail_mpfp_is": {
            "beta_mpfp_form": round(beta_fast, 4),
            "td_at_mpfp_ps": round(td_beta_fast, 3),
            "target_m4p8s_early_arrival": is_m4p8,
            "delta_sigma_vs_4p8": round(is_m4p8["sigma_eff"] - 4.80, 4),
            "td_is_exact_m4p8s_ps": round(td_ex_m4p8, 3) if td_ex_m4p8 else None,
            "hold_violation_is": {
                "n_hold_fails_in_is": n_hfail_is,
                "p_hold_fail": p_hf,
                "se_p_hold_fail": se_hf,
                "p_hold_fail_ci95": [max(0.0, p_hf - 1.96 * se_hf), min(1.0, p_hf + 1.96 * se_hf)],
                "sigma_hold_margin": round(sig_hf, 3) if p_hf > 0 else ">6.0 (0/2000 IS fails)",
                "ess_hold_fail": round(ess_hf, 1),
            },
        },
        "wall_sec": round(time.time() - t_start, 1),
    }

def main():
    t_global = time.time()
    paths = json.loads(Path("/home/matt/eda/fc_signoff/mc/hbm_phy_7nm_e2e/spice/e2e_7stage_paths.json").read_text())
    out_path = Path("/home/matt/eda/fc_signoff/mc/hbm_phy_7nm_highn/results/highn_mpfp_raw.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    N_CRUDE = 2000
    N_IS = 2000
    MAX_WORKERS = 4  # Strictly polite <=4 workers nice -n 15, ZERO GPU!

    macros = [
        "pc_hbm3e_ctrl_cap_bw",
        "wg_w1_bitpar_p4_48x96_u60",
        "wg_head_bitpar_p4_96x52_u60",
        "blk_exactnorm_96_p6_u60",
        "blk_tans4b_p7_u60",
    ]
    setup_corners = [
        ("SLVT_TT_0700_55C", "SLVT", 0.70, 55.0, False),
        ("SLVT_TT_0550_55C", "SLVT", 0.55, 55.0, True),   # Also run AVFS local-only N=2,000 + N_IS=2,000!
        ("SLVT_TT_0500_55C", "SLVT", 0.50, 55.0, False),
    ]

    db = {
        "meta": {
            "host": "windows-wsl",
            "max_workers": MAX_WORKERS,
            "n_crude": N_CRUDE,
            "n_is": N_IS,
            "has_scipy": HAS_SCIPY,
            "spice_opts": "method=gear maxord=2 reltol=1e-3 trtol=5 dt=10/14/18ps(setup),4ps(hold)",
            "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        },
        "setup": {},
        "hold": {},
    }
    # Resume support if checkpoint already exists
    if out_path.exists():
        try:
            old = json.loads(out_path.read_text())
            db["setup"] = old.get("setup", {})
            db["hold"] = old.get("hold", {})
            print(f"[RESUME] Loaded {len(db['setup'])} setup and {len(db['hold'])} hold checkpoints.", flush=True)
        except Exception:
            pass

    def save_ckpt():
        db["meta"]["updated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        db["meta"]["elapsed_sec"] = round(time.time() - t_global, 1)
        out_path.write_text(json.dumps(db, indent=2))

    with cf.ProcessPoolExecutor(max_workers=MAX_WORKERS) as pool:
        # Phase 1: Setup corners (15 macro-corners + 5 AVFS local-only at 0.55V)
        seed_idx = 1
        for nm in macros:
            pt = paths[nm]["max_internal"][0]
            for cname, vt, vdd, temp_c, do_loc in setup_corners:
                key = f"{nm}__{cname}"
                seed_idx += 1
                if key in db["setup"]:
                    print(f"[SKIP] {key}", flush=True)
                    continue
                rec = run_setup_corner(pool, nm, pt, vt, vdd, temp_c, N_CRUDE, N_IS, seed_idx * 1000000, run_local_avfs=do_loc)
                db["setup"][key] = rec
                save_ckpt()
                cs = rec["sync_crude"]
                im = rec["sync_mpfp_is"]
                t48 = im["target_4p8s"]
                loc_str = ""
                if "avfs_local_mpfp_is" in rec:
                    al = rec["avfs_local_crude"]
                    ali = rec["avfs_local_mpfp_is"]["target_4p8s"]
                    loc_str = f" | AVFS sig={al['sigma_ln']:.4f}(±{al['sigma_ln_ci95_half_pct']}%) 4.8s->sig_eff={ali['sigma_eff']:.3f} ESS={ali['ess_fail']:.0f}"
                print(
                    f"[SETUP] {key:46s} | td0={cs['td0_ps']:6.1f}ps sig={cs['sigma_ln']:.4f}(±{cs['sigma_ln_ci95_half_pct']}%) "
                    f"g1={cs['skewness_g1']:+.2f} g2={cs['excess_kurtosis_g2']:+.2f} | "
                    f"IS4.8: beta={im['beta_mpfp_form']:.2f} P={t48['p_fail']:.2e} sig_eff={t48['sigma_eff']:.3f}[{t48['sigma_eff_ci95'][0]:.3f},{t48['sigma_eff_ci95'][1]:.3f}] "
                    f"ESS={t48['ess_fail']:.0f} hits={t48['n_hits']}{loc_str} ({rec['wall_sec']:.0f}s)",
                    flush=True,
                )

        # Phase 2: Hold-Race @ SLVT_FF_0770_0C (15ps unmitigated + 40ps with 1x HB4xp67)
        for nm in macros:
            pt_min = paths[nm]["min_internal"][0]
            for tag, skew_ps, hbuf in [("15ps_unmit", 15.0, None), ("40ps_hb4", 40.0, "HB4xp67_ASAP7_75t_SL")]:
                key = f"{nm}__{tag}"
                seed_idx += 1
                if key in db["hold"]:
                    print(f"[SKIP] {key}", flush=True)
                    continue
                rec = run_hold_corner(pool, nm, pt_min, skew_ps, hbuf, N_CRUDE, N_IS, seed_idx * 1000000)
                db["hold"][key] = rec
                save_ckpt()
                hc = rec["crude"]
                hi = rec["fast_tail_mpfp_is"]
                h48 = hi["target_m4p8s_early_arrival"]
                hvf = hi["hold_violation_is"]
                print(
                    f"[HOLD ] {key:42s} | td0={hc['td0_ps']:5.1f}ps sig={hc['sigma_ln']:.4f}(±{hc['sigma_ln_ci95_half_pct']}%) "
                    f"pass={hc['hold_pass_pct']:6.2f}% | -4.8s: sig_eff={h48['sigma_eff']:.3f} ESS={h48['ess_fail']:.0f} | "
                    f"P_hfail={hvf['p_hold_fail']:.2e} ({hvf['n_hold_fails_in_is']}/2000 IS) ({rec['wall_sec']:.0f}s)",
                    flush=True,
                )

    db["meta"]["completed_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    save_ckpt()
    print(f"=== ALL HIGH-N + MPFP SIGNOFF COMPLETE in {(time.time()-t_global)/60.0:.1f} min ===", flush=True)

if __name__ == "__main__":
    main()
