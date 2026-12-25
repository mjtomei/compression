#!/usr/bin/env python3
"""
ECO11 OPT-2 Rev-3 MIXED_LVT_SLVT 4.8-sigma Synchronous MPFP Importance Sampling (Sync IS)
for pc_hbm3e_ctrl_rev3 (routed_v sha256=597958a96647).

Audits ALL THREE critical paths in true per-stage physical MIXED_LVT_SLVT BSIM4 v4.8.2:
  1. MIXED_TT_0700_55C (worst 0.70V path)
  2. MIXED_TT_0500_55C_OVERALL (worst overall 0.50V path)
  3. MIXED_TT_0500_55C_WORST_LVT (worst 0.50V path touching ANY _ASAP7_75t_L cell)
Reports conservative sta_050v_4p8s_sync_ghz = min(OVERALL, WORST_LVT)!
"""
import concurrent.futures as cf
import json
import os
import sys
import time
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

MC_DIR = Path("/home/matt/eda/fc_signoff/a7_rev3/out/pc_hbm3e_ctrl_rev3/mc_4p8s")
sys.path.insert(0, str(MC_DIR))
import run_ctrl_rev3_4p8s_sync_is as mod


def main():
    t0 = time.time()
    spef = Path("/home/matt/eda/hetero_pr/hbm_phy_7nm_io_bank/ctrl_dramcache_rev3/pc_hbm3e_ctrl_rev3/pc_hbm3e_ctrl_rev3.spef")
    pt_070 = mod.parse_sta_path_report(MC_DIR / "paths_070v_eco11.rpt", "=== MAX_070V ===")
    pt_050 = mod.parse_sta_path_report(MC_DIR / "paths_050v_eco11.rpt", "=== MAX_050V ===")
    pt_050_lvt = mod.parse_sta_path_report(MC_DIR / "paths_050v_eco11.rpt", "=== MAX_050V_LVT_ANY ===")
    mod.enrich_with_spef_rc([pt_070, pt_050, pt_050_lvt], spef)
    (MC_DIR / "ctrl_rev3_eco11_paths.json").write_text(json.dumps({
        "070v": pt_070, "050v_overall": pt_050, "050v_worst_lvt": pt_050_lvt
    }, indent=2))

    for tag, p in [("0.70V", pt_070), ("0.50V_ALL", pt_050), ("0.50V_LVT", pt_050_lvt)]:
        print(f"[ECO11 PATH {tag:9s}] {p['startpoint']}->{p['endpoint']} | {p['n_comb_stages']} comb | {p['n_slvt_stages']} SL / {p['n_lvt_stages']} L | STA T_min={p['sta_t_min_ps']}ps ({p['sta_fmax_ghz']} GHz)", flush=True)

    N_CRUDE, N_IS = 2000, 2000
    out_doc = {
        "name": "pc_hbm3e_ctrl_rev3",
        "rev3_drop_tag": "ECO11_OPT2",
        "routed_v_sha256": "597958a96647b8badc16ef5a9d7681a6a49cb9d7125b958a7b80361a905b95f4",
        "spef_sha256": "3f3fa1f42cbfaaa557a3a4b28b4ab4cda744f0368d34fba5db6b693b26840eb7",
        "timing_vt": "MIXED_LVT_SLVT",
        "synthetic_vt_remap": False,
        "methodology": "BSIM4 v4.8.2 ngspice-42 true per-stage MIXED_LVT_SLVT N_crude=2000 + Unbiased Full-Dimensional Shifted-Mean MPFP Importance Sampling N_IS=2000 (sigma_Vth_g=15mV, sigma_loc=28mV/sqrt(n_fins))",
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "corners": {},
    }

    jobs = [
        ("MIXED_TT_0700_55C", pt_070, 0.70, 55.0, pt_070["sta_fmax_ghz"], 1.000, 94000000),
        ("MIXED_TT_0500_55C_OVERALL", pt_050, 0.50, 55.0, pt_050["sta_fmax_ghz"], 0.500, 95000000),
        ("MIXED_TT_0500_55C_WORST_LVT", pt_050_lvt, 0.50, 55.0, pt_050_lvt["sta_fmax_ghz"], 0.500, 96000000),
    ]

    with cf.ProcessPoolExecutor(max_workers=4) as pool:
        for cname, pt, vdd, temp_c, sta_tt_ghz, spec_min_ghz, seed_base in jobs:
            rec = mod.runner.run_setup_corner(pool, f"pc_hbm3e_ctrl_rev3_{cname}", pt, "MIXED_LVT_SLVT", vdd, temp_c, N_CRUDE, N_IS, seed_base, run_local_avfs=False)
            cs = rec["sync_crude"]
            im = rec["sync_mpfp_is"]
            t48 = im["target_4p8s"]
            ocv_4p8s = im["ocv_is_exact_4p8s"] or cs["ocv_lognorm"]["4.8s"]
            fmax_4p8s_ghz = round(sta_tt_ghz / ocv_4p8s, 4)
            t_4p8s_ps = round((1000.0 / sta_tt_ghz) * ocv_4p8s, 2)
            passed = fmax_4p8s_ghz >= spec_min_ghz
            out_doc["corners"][cname] = {
                "vdd_v": vdd,
                "temp_c": temp_c,
                "path_summary": {
                    "startpoint": pt["startpoint"],
                    "endpoint": pt["endpoint"],
                    "n_comb_stages": pt["n_comb_stages"],
                    "n_slvt_stages": pt["n_slvt_stages"],
                    "n_lvt_stages": pt["n_lvt_stages"],
                    "sta_tt_fmax_ghz": sta_tt_ghz,
                    "sta_t_min_ps": pt["sta_t_min_ps"],
                },
                "ocv_is_exact_4p8s": round(ocv_4p8s, 4),
                "ocv_lognorm_4p8s": cs["ocv_lognorm"]["4.8s"],
                "t_4p8s_sync_ps": t_4p8s_ps,
                "fmax_4p8s_sync_ghz": fmax_4p8s_ghz,
                "spec_min_ghz": spec_min_ghz,
                "pass_spec": passed,
                "raw_mc_is": rec,
            }
            print(
                f"[ECO11 4.8s IS] {cname:28s}: td0={cs['td0_ps']:.1f}ps sig={cs['sigma_ln']:.4f}(±{cs['sigma_ln_ci95_half_pct']}%) | "
                f"IS4.8: beta={im['beta_mpfp_form']:.2f} P={t48['p_fail']:.2e} sig_eff={t48['sigma_eff']:.3f} ESS={t48['ess_fail']:.0f} hits={t48['n_hits']}/{im['n_valid']} | "
                f"OCV4.8={ocv_4p8s:.4f}x -> Fmax_4.8s={fmax_4p8s_ghz:.4f} GHz (spec >= {spec_min_ghz:.3f} GHz: {'PASS' if passed else 'FAIL'}) ({rec['wall_sec']:.0f}s)",
                flush=True,
            )

    f070 = out_doc["corners"]["MIXED_TT_0700_55C"]["fmax_4p8s_sync_ghz"]
    f050_all = out_doc["corners"]["MIXED_TT_0500_55C_OVERALL"]["fmax_4p8s_sync_ghz"]
    f050_lvt = out_doc["corners"]["MIXED_TT_0500_55C_WORST_LVT"]["fmax_4p8s_sync_ghz"]
    out_doc["sta_070v_4p8s_sync_ghz"] = f070
    out_doc["sta_050v_4p8s_sync_ghz"] = round(min(f050_all, f050_lvt), 4)
    out_doc["sta_050v_4p8s_overall_slvt_ghz"] = f050_all
    out_doc["sta_050v_4p8s_worst_lvt_ghz"] = f050_lvt
    out_doc["completed_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    out_doc["elapsed_sec"] = round(time.time() - t0, 1)
    out_path = MC_DIR / "ctrl_rev3_eco11_4p8s_sync_is.json"
    out_path.write_text(json.dumps(out_doc, indent=2) + "\n")
    print(f"SAVED -> {out_path} in {out_doc['elapsed_sec']}s | 070V={f070} GHz | 050V_min={out_doc['sta_050v_4p8s_sync_ghz']} GHz (all={f050_all}, lvt={f050_lvt})", flush=True)


if __name__ == "__main__":
    main()
