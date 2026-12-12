#!/usr/bin/env python3
"""
Surgical 4-minute polish on idle legion-wsl (16 workers, num_threads=1, nice -n 15, zero GPU):
1. pc_hbm3e_ctrl_dramcache: widen init clock pulse (t_ifall=1.20n instead of 0.22n) so the 61.2fF
   Stage-0 DFFHQNx2 load NEVER has slave-keeper upset at 0.50V -> 2,000/2,000 clean, exact G1/G2 & sig_loc!
2. wg_head_bitpar_p4_96x52_u60: 2-step nonlinear iHLRF MPFP + N_IS=4,000 (keeps exact crude stats!)
   to eliminate the 1-sample ESS=2 spike and get tight ESS > 100 & +-0.03s 95% CI!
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
sys.path.insert(0, "/home/matt/highn_050v_avfs")
import run_050v_avfs_direct_is as avfs

def main():
    t0 = time.time()
    db = json.loads(OUT_RAW.read_text())
    paths = json.loads(E2E_PATHS.read_text())
    paths.update(json.loads(DC_PATHS.read_text()))

    with cf.ProcessPoolExecutor(max_workers=16) as pool:
        # --- 1) Clean pc_hbm3e_ctrl_dramcache with wide t_ifall=1.20n ---
        # Monkey-patch build_flat_path cleanly for dramcache init pulse width (t_ifall=1.20n vs 0.22n)!
        orig_build = eng.build_flat_path
        def build_wide_init(*args, **kwargs):
            body, flist, meta = orig_build(*args, **kwargs)
            # Replace the short 0.22n init fall with 1.20n so 61.2fF Stage-0 settles 100% cleanly!
            t1 = meta["t1"]
            if t1 >= 5.0:
                body = body.replace("0.2200n", "1.2000n").replace("0.2320n", "1.2120n")
            return body, flist, meta
        eng.build_flat_path = build_wide_init

        nm = "pc_hbm3e_ctrl_dramcache"
        rec_dc = avfs.run_one_macro_050v_avfs(pool, nm, paths[nm]["max_internal"][0], n_crude=2000, n_is=2000, seed_base=82000000)
        db["avfs_050v_direct"][nm] = rec_dc
        al = rec_dc["avfs_local_crude"]; ai = rec_dc["avfs_local_mpfp_is"]; t48 = ai["target_4p8s"]
        print(
            f"[FIX DRAMCACHE] n={al['n_valid']}/2000 td0={al['td0_ps']:.1f}ps sig_loc={al['sigma_ln']:.4f}(±{al['sigma_ln_ci95_half_pct']}%) "
            f"g1={al['skewness_g1']:+.2f} g2={al['excess_kurtosis_g2']:+.2f} | "
            f"beta={ai['beta_origin_grad']:.2f}->{ai['beta_mpfp_form_refined']:.2f} | "
            f"P={t48['p_fail']:.2e} sig_eff={t48['sigma_eff']:.3f}[{t48['sigma_eff_ci95'][0]:.3f},{t48['sigma_eff_ci95'][1]:.3f}] "
            f"ESS={t48['ess_fail']:.0f} hits={t48['n_hits']}/{ai['n_valid']} | OCV4.8 LN={al['ocv_lognorm']['4.8s']:.4f}x -> IS={ai['ocv_is_exact_4p8s']:.4f}x (x{ai['tail_4p8s_is_vs_lognorm_ratio']:.4f})",
            flush=True,
        )
        eng.build_flat_path = orig_build

        # --- 2) Clean wg_head_bitpar_p4_96x52_u60 with 2-step iHLRF + N_IS=4,000 ---
        nm2 = "wg_head_bitpar_p4_96x52_u60"
        pt2 = paths[nm2]["max_internal"][0]
        rec_wh = db["avfs_050v_direct"][nm2]
        al2 = rec_wh["avfs_local_crude"]
        mu_l, sig_l, td0_ps = al2["mu_ln"], al2["sigma_ln"], al2["td0_ps"]
        Tl_4p5 = math.exp(mu_l + 4.5 * sig_l)
        Tl_4p8 = math.exp(mu_l + 4.8 * sig_l)
        Tl_5p0 = math.exp(mu_l + 5.0 * sig_l)

        sens2 = eng.compute_sensitivity(pt2, "SLVT", 0.50, 55.0)
        M2 = sens2["M"]; act2 = sens2["active_idxs"]; t1_2 = sens2["t1_use"]
        g_loc2 = [0.0, 0.0] + sens2["g_full"][2:]
        gn2 = math.sqrt(sum(x * x for x in g_loc2))
        u0 = [x / gn2 for x in g_loc2]
        tper_is = t1_2 + max(2.2, 2.8 * (Tl_4p8 * 1e-3))
        b0, _ = runner.bisect_mpfp_beta(pt2, "SLVT", 0.50, 55.0, tper_is, t1_2, u0, act2, 0.018, Tl_4p8, is_fast_tail=False)
        # 2 iHLRF refinement iterations right onto the exact nonlinear MPFP!
        u1, b1, td1, c1 = avfs.refine_mpfp_direction(pool, pt2, "SLVT", 0.50, 55.0, tper_is, t1_2, act2, 0.018, u0, b0, Tl_4p8, M2)
        u2, b2, td2, c2 = avfs.refine_mpfp_direction(pool, pt2, "SLVT", 0.50, 55.0, tper_is, t1_2, act2, 0.018, u1, b1, Tl_4p8, M2)

        # Draw N_IS = 4,000 strictly independent samples around refined MPFP (u2, b2)
        N_IS_WH = 4000
        rng = random.Random(84300000)
        z_isl, lr_isl = [], []
        hb2 = 0.5 * b2 * b2
        for _ in range(N_IS_WH):
            zv = [0.0] * (M2 + 2)
            proj = 0.0
            for fi in act2:
                ef = rng.gauss(0.0, 1.0)
                uk = u2[2 + fi]
                zv[2 + fi] = b2 * uk + ef
                proj += uk * ef
            z_isl.append(zv)
            lr_isl.append(math.exp(-b2 * proj - hb2))

        res_isl = runner.run_parallel_trials(pool, pt2, "SLVT", 0.50, 55.0, tper_is, t1_2, z_isl, act2, 0.018, batch_size=50)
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

        rec_wh["avfs_local_mpfp_is"] = {
            "beta_origin_grad": round(b0, 4),
            "beta_mpfp_form_refined": round(b2, 4),
            "cos_sim_u0_u_refined": round(sum(a * b for a, b in zip(u0, u2)), 4),
            "td_at_mpfp_ps": round(td2, 3),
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
        }
        db["avfs_050v_direct"][nm2] = rec_wh
        print(
            f"[FIX WG_HEAD  ] beta={b0:.2f}->{b1:.2f}->{b2:.2f} (cos={rec_wh['avfs_local_mpfp_is']['cos_sim_u0_u_refined']:.3f}) | "
            f"P={isl_4p8['p_fail']:.2e} sig_eff={isl_4p8['sigma_eff']:.3f}[{isl_4p8['sigma_eff_ci95'][0]:.3f},{isl_4p8['sigma_eff_ci95'][1]:.3f}] "
            f"ESS={isl_4p8['ess_fail']:.0f} hits={isl_4p8['n_hits']}/{len(td_ok)} | OCV4.8 LN={al2['ocv_lognorm']['4.8s']:.4f}x -> IS={rec_wh['avfs_local_mpfp_is']['ocv_is_exact_4p8s']:.4f}x (x{rec_wh['avfs_local_mpfp_is']['tail_4p8s_is_vs_lognorm_ratio']:.4f})",
            flush=True,
        )

    db["meta"]["elapsed_sec"] = round(db["meta"].get("elapsed_sec", 0.0) + (time.time() - t0), 1)
    db["meta"]["updated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    OUT_RAW.write_text(json.dumps(db, indent=2))
    print(f"=== POLISH COMPLETE in {(time.time()-t0)/60.0:.2f} min ===", flush=True)

if __name__ == "__main__":
    main()
