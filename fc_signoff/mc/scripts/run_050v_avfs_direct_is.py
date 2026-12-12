#!/usr/bin/env python3
"""
Direct 0.50V AVFS Local-Only (z_gn = z_gp = 0, SLVT_TT_0500_55C) High-N (N_crude=2,000) +
Refined Nonlinear Full-Dimensional MPFP Importance Sampling (N_IS=2,000) across ALL 6 critical macros!
Total: 24,000 real ngspice-42 BSIM4 trials on idle legion-wsl (16 workers, num_threads=1, nice -n 15, zero GPU).
"""
import concurrent.futures as cf
import json, math, os, random, sys, time
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

SPICE_DIR = Path("/home/matt/highn_050v_avfs/work/home/matt/eda/fc_signoff/mc/hbm_phy_7nm_highn/spice")
E2E_PATHS = Path("/home/matt/highn_050v_avfs/work/home/matt/eda/fc_signoff/mc/hbm_phy_7nm_e2e/spice/e2e_7stage_paths.json")
DC_PATHS  = SPICE_DIR / "dramcache_paths.json"
OUT_RAW   = Path("/home/matt/highn_050v_avfs/results_050v_avfs_raw.json")

sys.path.insert(0, str(SPICE_DIR))
import highn_mpfp_engine as eng
import run_highn_mpfp_signoff as runner

def refine_mpfp_direction(pool: cf.ProcessPoolExecutor, pt: dict, vt: str, vdd: float, temp_c: float,
                          tper_is: float, t1_use: float, active_idxs: list[int], dt_ns: float,
                          u0: list[float], beta0: float, T_4p8: float, M: int) -> tuple[list[float], float, float, float]:
    """
    1-step nonlinear MPFP refinement (iHLRF): evaluate exact finite-difference local gradient at
    mu0 = beta0 * u0 right on the 4.8s failure boundary, update u1 = g_at_mu0 / ||g_at_mu0||,
    and bisect beta1 so td(beta1 * u1) == T_4p8. Strictly fixed before IS draws -> 100% unbiased,
    and boosts Kish ESS dramatically by aligning with true nonlinear failure-surface normal!
    """
    body, flist, meta = eng.build_flat_path(pt, vt, vdd, temp_c, tper_is, t1_ns=t1_use)
    mu0 = [beta0 * x for x in u0]
    z_grad = [mu0]
    delta = 0.25
    for fi in active_idxs:
        zp = list(mu0)
        # Step in slowing direction (+delta for NMOS, -delta for PMOS)
        zp[2 + fi] += (-delta if flist[fi]["is_p"] else delta)
        z_grad.append(zp)

    res = runner.run_parallel_trials(pool, pt, vt, vdd, temp_c, tper_is, t1_use, z_grad, active_idxs, dt_ns, batch_size=25)
    td_base = res[0]["td_ps"]
    if not td_base:
        return u0, beta0, beta0, 1.0

    g1 = [0.0] * (M + 2)
    for k, fi in enumerate(active_idxs):
        tp = res[1 + k]["td_ps"]
        if tp and tp > 0:
            dln = math.log(tp / td_base) / delta
            g1[2 + fi] = (-dln if flist[fi]["is_p"] else dln)
    gn = math.sqrt(sum(x * x for x in g1))
    if gn <= 1e-12:
        return u0, beta0, beta0, 1.0

    u1 = [x / gn for x in g1]
    cos_sim = sum(a * b for a, b in zip(u0, u1))
    beta1, td_b1 = runner.bisect_mpfp_beta(pt, vt, vdd, temp_c, tper_is, t1_use, u1, active_idxs, dt_ns, T_4p8, is_fast_tail=False)
    # Use refined (u1, beta1) iff it finds an equally close or closer (smaller beta) MPFP!
    if beta1 <= beta0 + 0.05:
        return u1, beta1, td_b1, cos_sim
    return u0, beta0, td_base, cos_sim

def run_one_macro_050v_avfs(pool: cf.ProcessPoolExecutor, nm: str, pt: dict, n_crude: int, n_is: int, seed_base: int) -> dict:
    vt, vdd, temp_c, dt_ns = "SLVT", 0.50, 55.0, 0.018
    t_start = time.time()

    sens = eng.compute_sensitivity(pt, vt, vdd, temp_c)
    M = sens["M"]
    active_idxs = sens["active_idxs"]
    g_full = sens["g_full"]
    td0_ps = sens["td0_ps"]
    t1_use = sens["t1_use"]
    tper_crude = t1_use + max(1.6, 2.8 * (td0_ps * 1e-3))

    # 1) Direct 0.50V AVFS Local-Only (z_gn = z_gp = 0) N_crude = 2,000
    rng_l = random.Random(seed_base)
    z_crude_l = []
    for _ in range(n_crude):
        zv = [0.0] * (M + 2)
        for fi in active_idxs:
            zv[2 + fi] = rng_l.gauss(0.0, 1.0)
        z_crude_l.append(zv)

    res_cl = runner.run_parallel_trials(pool, pt, vt, vdd, temp_c, tper_crude, t1_use, z_crude_l, active_idxs, dt_ns, batch_size=50)
    td_cl = [r["td_ps"] for r in res_cl if r["td_ps"] is not None]
    cl_stats = runner.analyze_crude(td_cl, td0_ps, mode="setup")

    # 2) Direct 0.50V AVFS Local-Only N_IS = 2,000 targeting 4.8sigma (with 1-step nonlinear MPFP refinement!)
    mu_l, sig_l = cl_stats["mu_ln"], cl_stats["sigma_ln"]
    Tl_3p0 = math.exp(mu_l + 3.0 * sig_l)
    Tl_4p5 = math.exp(mu_l + 4.5 * sig_l)
    Tl_4p8 = math.exp(mu_l + 4.8 * sig_l)
    Tl_5p0 = math.exp(mu_l + 5.0 * sig_l)

    g_loc_only = [0.0, 0.0] + g_full[2:]
    gl_norm = math.sqrt(sum(x * x for x in g_loc_only))
    u0 = [x / gl_norm for x in g_loc_only]
    tper_is = t1_use + max(2.2, 2.8 * (Tl_4p8 * 1e-3))
    beta0, td_b0 = runner.bisect_mpfp_beta(pt, vt, vdd, temp_c, tper_is, t1_use, u0, active_idxs, dt_ns, Tl_4p8, is_fast_tail=False)
    u_star, beta_star, td_b_star, cos_u0_u1 = refine_mpfp_direction(
        pool, pt, vt, vdd, temp_c, tper_is, t1_use, active_idxs, dt_ns, u0, beta0, Tl_4p8, M
    )

    rng_isl = random.Random(seed_base + 300000)
    z_isl, lr_isl = [], []
    hb2 = 0.5 * beta_star * beta_star
    for _ in range(n_is):
        zv = [0.0] * (M + 2)
        proj = 0.0
        for fi in active_idxs:
            ef = rng_isl.gauss(0.0, 1.0)
            uk = u_star[2 + fi]
            zv[2 + fi] = beta_star * uk + ef
            proj += uk * ef
        z_isl.append(zv)
        lr_isl.append(math.exp(-beta_star * proj - hb2))

    res_isl = runner.run_parallel_trials(pool, pt, vt, vdd, temp_c, tper_is, t1_use, z_isl, active_idxs, dt_ns, batch_size=50)
    td_ok, lr_ok = [], []
    for r, lr in zip(res_isl, lr_isl):
        if r["td_ps"] is not None:
            td_ok.append(r["td_ps"])
            lr_ok.append(lr)

    isl_4p8 = runner.eval_is_threshold(td_ok, lr_ok, Tl_4p8, is_fast_tail=False)
    isl_4p5 = runner.eval_is_threshold(td_ok, lr_ok, Tl_4p5, is_fast_tail=False)
    isl_5p0 = runner.eval_is_threshold(td_ok, lr_ok, Tl_5p0, is_fast_tail=False)
    td_ex_4p8 = runner.solve_exact_quantile_from_is(td_ok, lr_ok, runner.norm_sf(4.8), is_fast_tail=False)
    td_ex_4p5 = runner.solve_exact_quantile_from_is(td_ok, lr_ok, runner.norm_sf(4.5), is_fast_tail=False)
    td_ex_5p0 = runner.solve_exact_quantile_from_is(td_ok, lr_ok, runner.norm_sf(5.0), is_fast_tail=False)

    return {
        "macro": nm,
        "corner": "SLVT_TT_0500_55C",
        "mode": "AVFS_Local_Only (z_gn=0, z_gp=0)",
        "vt": vt, "vdd": vdd, "temp_c": temp_c,
        "n_fets_total": M, "n_fets_active": len(active_idxs),
        "linear_sensitivity": {
            "td0_ps": round(td0_ps, 3),
            "sig_lin_sync": round(sens["sig_lin_sync"], 5),
            "sig_lin_loc": round(sens["sig_lin_loc"], 5),
            "rho_lin": round(sens["rho_lin"], 4),
        },
        "avfs_local_crude": cl_stats,
        "avfs_local_mpfp_is": {
            "beta_origin_grad": round(beta0, 4),
            "beta_mpfp_form_refined": round(beta_star, 4),
            "cos_sim_u0_u_refined": round(cos_u0_u1, 4),
            "td_at_mpfp_ps": round(td_b_star, 3),
            "n_valid": len(td_ok),
            "target_4p8s": isl_4p8,
            "delta_sigma_vs_4p8": round(isl_4p8["sigma_eff"] - 4.80, 4),
            "td_is_exact_4p8s_ps": round(td_ex_4p8, 3) if td_ex_4p8 else None,
            "ocv_is_exact_4p8s": round(td_ex_4p8 / td0_ps, 4) if td_ex_4p8 else None,
            "tail_4p8s_is_vs_lognorm_ratio": round(td_ex_4p8 / Tl_4p8, 4) if td_ex_4p8 else None,
            "ocv_is_exact_4p5s": round(td_ex_4p5 / td0_ps, 4) if td_ex_4p5 else None,
            "ocv_is_exact_5p0s": round(td_ex_5p0 / td0_ps, 4) if td_ex_5p0 else None,
            "eval_4p5s": isl_4p5,
            "eval_5p0s": isl_5p0,
        },
        "wall_sec": round(time.time() - t_start, 1),
    }

def main():
    t0 = time.time()
    paths = json.loads(E2E_PATHS.read_text())
    paths.update(json.loads(DC_PATHS.read_text()))

    macros = [
        "pc_hbm3e_ctrl_cap_bw",
        "pc_hbm3e_ctrl_dramcache",
        "wg_w1_bitpar_p4_48x96_u60",
        "wg_head_bitpar_p4_96x52_u60",
        "blk_exactnorm_96_p6_u60",
        "blk_tans4b_p7_u60",
    ]
    MAX_WORKERS = 16
    N_CRUDE, N_IS = 2000, 2000

    db = {
        "meta": {
            "host": "legion-wsl",
            "max_workers": MAX_WORKERS,
            "n_crude": N_CRUDE,
            "n_is": N_IS,
            "has_scipy": runner.HAS_SCIPY,
            "spice_opts": "method=gear maxord=2 reltol=1e-3 trtol=5 dt=18ps num_threads=1 (identical to highn_is_signoff 0.50V)",
            "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        },
        "avfs_050v_direct": {},
    }

    with cf.ProcessPoolExecutor(max_workers=MAX_WORKERS) as pool:
        for idx, nm in enumerate(macros, start=1):
            pt = paths[nm]["max_internal"][0]
            rec = run_one_macro_050v_avfs(pool, nm, pt, N_CRUDE, N_IS, seed_base=70000000 + idx * 1000000)
            db["avfs_050v_direct"][nm] = rec
            db["meta"]["updated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            db["meta"]["elapsed_sec"] = round(time.time() - t0, 1)
            OUT_RAW.write_text(json.dumps(db, indent=2))
            al = rec["avfs_local_crude"]; ai = rec["avfs_local_mpfp_is"]; t48 = ai["target_4p8s"]
            print(
                f"[0.50V AVFS] {nm:28s} | td0={al['td0_ps']:6.1f}ps sig_loc={al['sigma_ln']:.4f}(±{al['sigma_ln_ci95_half_pct']}%) "
                f"g1={al['skewness_g1']:+.2f} g2={al['excess_kurtosis_g2']:+.2f} | "
                f"beta={ai['beta_origin_grad']:.2f}->{ai['beta_mpfp_form_refined']:.2f} (cos={ai['cos_sim_u0_u_refined']:.3f}) | "
                f"P={t48['p_fail']:.2e} sig_eff={t48['sigma_eff']:.3f}[{t48['sigma_eff_ci95'][0]:.3f},{t48['sigma_eff_ci95'][1]:.3f}] "
                f"ESS={t48['ess_fail']:.0f} hits={t48['n_hits']}/{ai['n_valid']} | "
                f"OCV4.8 LN={al['ocv_lognorm']['4.8s']:.4f}x -> IS={ai['ocv_is_exact_4p8s']:.4f}x (x{ai['tail_4p8s_is_vs_lognorm_ratio']:.4f}) ({rec['wall_sec']:.0f}s)",
                flush=True,
            )

    db["meta"]["completed_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    db["meta"]["elapsed_sec"] = round(time.time() - t0, 1)
    OUT_RAW.write_text(json.dumps(db, indent=2))
    print(f"=== ALL 6 0.50V AVFS DIRECT HIGH-N + MPFP COMPLETE in {(time.time()-t0)/60.0:.2f} min ===", flush=True)

if __name__ == "__main__":
    main()
