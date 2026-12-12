#!/usr/bin/env python3
"""Append newly frozen 0-DRC pc_hbm3e_ctrl_dramcache into highn_mpfp_raw.json (<=4 workers nice -n 15)."""
import concurrent.futures as cf
import json, os, sys, time
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

sys.path.insert(0, "/home/matt/eda/fc_signoff/mc/hbm_phy_7nm_highn/spice")
import run_highn_mpfp_signoff as runner

def main():
    t0 = time.time()
    dc_paths = json.loads(Path("/home/matt/eda/fc_signoff/mc/hbm_phy_7nm_highn/spice/dramcache_paths.json").read_text())
    out_path = Path("/home/matt/eda/fc_signoff/mc/hbm_phy_7nm_highn/results/highn_mpfp_raw.json")
    db = json.loads(out_path.read_text())

    nm = "pc_hbm3e_ctrl_dramcache"
    pt_max = dc_paths[nm]["max_internal"][0]
    pt_min = dc_paths[nm]["min_internal"][0]
    N_CRUDE, N_IS = 2000, 2000

    setup_corners = [
        ("SLVT_TT_0700_55C", "SLVT", 0.70, 55.0, False),
        ("SLVT_TT_0550_55C", "SLVT", 0.55, 55.0, True),
        ("SLVT_TT_0500_55C", "SLVT", 0.50, 55.0, False),
    ]

    with cf.ProcessPoolExecutor(max_workers=4) as pool:
        seed_idx = 50
        for cname, vt, vdd, temp_c, do_loc in setup_corners:
            key = f"{nm}__{cname}"
            seed_idx += 1
            if key in db["setup"]:
                print(f"[SKIP] {key}", flush=True)
                continue
            rec = runner.run_setup_corner(pool, nm, pt_max, vt, vdd, temp_c, N_CRUDE, N_IS, seed_idx * 1000000, run_local_avfs=do_loc)
            db["setup"][key] = rec
            db["meta"]["updated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            out_path.write_text(json.dumps(db, indent=2))
            cs = rec["sync_crude"]; im = rec["sync_mpfp_is"]; t48 = im["target_4p8s"]
            loc_str = ""
            if "avfs_local_mpfp_is" in rec:
                al = rec["avfs_local_crude"]; ali = rec["avfs_local_mpfp_is"]["target_4p8s"]
                loc_str = f" | AVFS sig={al['sigma_ln']:.4f}(±{al['sigma_ln_ci95_half_pct']}%) 4.8s->sig_eff={ali['sigma_eff']:.3f} ESS={ali['ess_fail']:.0f}"
            print(
                f"[SETUP] {key:46s} | td0={cs['td0_ps']:6.1f}ps sig={cs['sigma_ln']:.4f}(±{cs['sigma_ln_ci95_half_pct']}%) "
                f"g1={cs['skewness_g1']:+.2f} g2={cs['excess_kurtosis_g2']:+.2f} | "
                f"IS4.8: beta={im['beta_mpfp_form']:.2f} P={t48['p_fail']:.2e} sig_eff={t48['sigma_eff']:.3f}[{t48['sigma_eff_ci95'][0]:.3f},{t48['sigma_eff_ci95'][1]:.3f}] "
                f"ESS={t48['ess_fail']:.0f} hits={t48['n_hits']}{loc_str} ({rec['wall_sec']:.0f}s)",
                flush=True,
            )

        for tag, skew_ps, hbuf in [("15ps_unmit", 15.0, None), ("40ps_hb4", 40.0, "HB4xp67_ASAP7_75t_SL")]:
            key = f"{nm}__{tag}"
            seed_idx += 1
            if key in db["hold"]:
                print(f"[SKIP] {key}", flush=True)
                continue
            rec = runner.run_hold_corner(pool, nm, pt_min, skew_ps, hbuf, N_CRUDE, N_IS, seed_idx * 1000000)
            db["hold"][key] = rec
            db["meta"]["updated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            out_path.write_text(json.dumps(db, indent=2))
            hc = rec["crude"]; hi = rec["fast_tail_mpfp_is"]; h48 = hi["target_m4p8s_early_arrival"]; hvf = hi["hold_violation_is"]
            print(
                f"[HOLD ] {key:42s} | td0={hc['td0_ps']:5.1f}ps sig={hc['sigma_ln']:.4f}(±{hc['sigma_ln_ci95_half_pct']}%) "
                f"pass={hc['hold_pass_pct']:6.2f}% | -4.8s: sig_eff={h48['sigma_eff']:.3f} ESS={h48['ess_fail']:.0f} | "
                f"P_hfail={hvf['p_hold_fail']:.2e} ({hvf['n_hold_fails_in_is']}/2000 IS) ({rec['wall_sec']:.0f}s)",
                flush=True,
            )

    db["meta"]["completed_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    db["meta"]["dramcache_append_sec"] = round(time.time() - t0, 1)
    out_path.write_text(json.dumps(db, indent=2))
    print(f"=== DRAMCACHE APPEND COMPLETE in {(time.time()-t0)/60.0:.1f} min ===", flush=True)

if __name__ == "__main__":
    main()
