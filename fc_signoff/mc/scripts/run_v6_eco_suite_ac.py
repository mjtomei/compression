#!/usr/bin/env python3
"""v6-ECO Suite A+C: High-Sigma 4.8-sigma MC + Shifted-Mean Tail IS + Ultra-Deep Sub-Vt (0.20-0.28V)
+ Variable Process Mismatch Severity (0.50x..1.50x) across ALL 9 Frozen v6-ECO Hardened Blocks.

Polite resource cap: ProcessPoolExecutor(max_workers=6), OMP_NUM_THREADS=1, nice -n 15, ZERO GPU.
"""
import concurrent.futures
import json
import math
import random
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, "/home/matt/eda/fc_signoff/mc/v6_eco/spice")
from path_stitcher_v6 import stitch_path_netlist, run_ngspice, VT_CAL

PATHS_JSON = Path("/home/matt/eda/fc_signoff/mc/v6_eco/spice/block_spef_paths_v6_eco.json")
OUT_JSON   = Path("/home/matt/eda/fc_signoff/mc/v6_eco/results/v6_eco_suite_ac.json")
OUT_JSON.parent.mkdir(parents=True, exist_ok=True)

BLOCKS = [
    "w1_v6_eco_32x288",
    "w2_v6_eco_chunk32_skip",
    "outp_v6_eco_72x128",
    "head_v6_eco_32x288",
    "blk_row_rescale_lags_v6_eco",
    "blk_rmsnorm_lags_v6_eco",
    "blk_conv_mingru_lags_v6_eco",
    "blk_relu2_lags_v6_eco",
    "blk_copy_gate_tdm4_lags_v6_eco",
]

GLOBAL_PATHS = json.loads(PATHS_JSON.read_text())


def guess_tper_ns(block: str, vt: str, vdd: float, temp_c: float) -> float:
    p0 = GLOBAL_PATHS[block]["max_internal"][0]
    sta_ns = sum(s["cell_delay_ps"] + s["wire_delay_ps"] for s in p0["stages"]) / 1000.0
    ov = vdd - VT_CAL[vt]["vth_n"]
    if ov >= 0.45:
        scale = 1.5
    elif ov >= 0.35:
        scale = 3.2
    elif ov >= 0.28:
        scale = 10.0
    else:
        scale = 16.0 * (10.0 ** max(0.0, (0.24 - ov) / 0.072))
    t_fac = 1.5 if temp_c <= 25.0 else (0.85 if temp_c >= 85.0 else 1.0)
    return max(5.0, min(5.0e6, sta_ns * scale * t_fac * 6.0))


def eval_trial(args):
    block, path_idx, vt, vdd, temp_c, tper_ns, seed, is_mode, proc_shift_mv, sigma_mult = args
    p = GLOBAL_PATHS[block]["max_internal"][min(path_idx, len(GLOBAL_PATHS[block]["max_internal"]) - 1)]
    rng = random.Random(seed) if seed is not None else None
    sig_g = 0.015 * sigma_mult
    sig_l = 0.028 * sigma_mult
    if seed is None:
        dv_gn = 0.0; dv_gp = 0.0; z_gn = 0.0; z_gp = 0.0
    elif is_mode == "ss_tail":
        mu_z = 3.0
        z_gn = rng.gauss(mu_z, 1.0)
        z_gp = rng.gauss(-mu_z, 1.0)
        dv_gn = z_gn * sig_g
        dv_gp = z_gp * sig_g
    else:
        z_gn = rng.gauss(0.0, 1.0)
        z_gp = rng.gauss(0.0, 1.0)
        dv_gn = z_gn * sig_g
        dv_gp = z_gp * sig_g

    net, meta = stitch_path_netlist(
        p, vt, vdd, temp_c, tper_ns,
        rng=rng, dv_gn=dv_gn, dv_gp=dv_gp,
        sigma_loc=sig_l, proc_shift_mv=proc_shift_mv,
        measure_both_edges=False,
    )
    try:
        m = run_ngspice(net, timeout_s=45)
    except Exception:
        return {"ok": False, "td_ns": -1.0, "w": 1.0, "fail_type": "timeout"}

    td1 = m.get("td_e1", -1.0) * 1e9
    v1 = m.get("v_e1", -1.0)
    v_eff = meta["v_eff"]
    rail_ok = (v1 > 0.80 * v_eff) if meta["cur_pol"] == 1 else (v1 < 0.20 * v_eff)
    if meta["has_q"]:
        vq1 = m.get("v_q1", -1.0)
        rail_ok = rail_ok and ((vq1 > 0.80 * v_eff) if meta["cur_pol"] == 1 else (vq1 < 0.20 * v_eff))
    ok = (td1 > 0.0) and rail_ok

    if is_mode == "ss_tail":
        mu_z = 3.0
        log_w = -mu_z * z_gn + mu_z * z_gp + mu_z * mu_z
        w = math.exp(max(-50.0, min(50.0, log_w)))
    else:
        w = 1.0
    return {"ok": ok, "td_ns": td1 if ok else -1.0, "w": w, "fail_type": ("pass" if ok else ("rail_collapse" if not rail_ok else "no_edge"))}


def fit_stats(delays_ns: list[float], td_nom: float) -> dict:
    if len(delays_ns) < 5:
        return {
            "n_valid": len(delays_ns), "delay_nom_ns": round(td_nom, 4),
            "delay_mean_ns": -1.0, "delay_std_ns": -1.0, "sigma_ln": -1.0,
            "delay_p01_ns": -1.0, "delay_p99_ns": -1.0,
            "delay_1p5sigma_ns": -1.0, "delay_2p0sigma_ns": -1.0, "delay_2p5sigma_ns": -1.0,
            "delay_3sigma_ns": -1.0, "delay_4p8sigma_ns": -1.0, "delay_5sigma_ns": -1.0,
            "ocv_late_3s": -1.0, "ocv_late_4p8s": -1.0,
        }
    ds = sorted(delays_ns)
    n = len(ds)
    lns = [math.log(max(1e-6, d)) for d in ds]
    mu_ln = statistics.mean(lns)
    sd_ln = statistics.stdev(lns)
    mu = statistics.mean(ds)
    sd = statistics.stdev(ds)
    d15 = math.exp(mu_ln + 1.5 * sd_ln)
    d20 = math.exp(mu_ln + 2.0 * sd_ln)
    d25 = math.exp(mu_ln + 2.5 * sd_ln)
    d30 = math.exp(mu_ln + 3.0 * sd_ln)
    d48 = math.exp(mu_ln + 4.8 * sd_ln)
    d50 = math.exp(mu_ln + 5.0 * sd_ln)
    return {
        "n_valid": n,
        "delay_nom_ns": round(td_nom if td_nom > 0 else mu, 4),
        "delay_mean_ns": round(mu, 4),
        "delay_std_ns": round(sd, 4),
        "cv_pct": round(100.0 * sd / max(1e-9, mu), 2),
        "mu_ln": round(mu_ln, 5),
        "sigma_ln": round(sd_ln, 5),
        "delay_p01_ns": round(ds[max(0, int(0.01 * n))], 4),
        "delay_p99_ns": round(ds[min(n - 1, int(0.99 * n))], 4),
        "delay_1p5sigma_ns": round(d15, 4),
        "delay_2p0sigma_ns": round(d20, 4),
        "delay_2p5sigma_ns": round(d25, 4),
        "delay_3sigma_ns": round(d30, 4),
        "delay_4p8sigma_ns": round(d48, 4),
        "delay_5sigma_ns": round(d50, 4),
        "ocv_late_2s": round(d20 / mu, 4),
        "ocv_late_3s": round(d30 / mu, 4),
        "ocv_late_4p8s": round(d48 / mu, 4),
    }


def main():
    t0 = time.perf_counter()
    CORNERS = [
        ("RVT_TT_0700_25C",  "RVT",  0.70, 25.0,   0.0, 160, 60),
        ("RVT_SS_0630_85C",  "RVT",  0.63, 85.0,  35.0, 100,  0),
        ("RVT_FF_0770_0C",   "RVT",  0.77,  0.0, -35.0, 100,  0),
        ("RVT_TT_0450_55C",  "RVT",  0.45, 55.0,   0.0, 160, 60),
        ("RVT_SS_0450_85C",  "RVT",  0.45, 85.0,  35.0, 100,  0),
        ("LVT_TT_0450_55C",  "LVT",  0.45, 55.0,   0.0, 160, 60),
        ("LVT_TT_0400_55C",  "LVT",  0.40, 55.0,   0.0, 200, 80),
        ("LVT_TT_0340_55C",  "LVT",  0.34, 55.0,   0.0, 200, 80),
        ("LVT_TT_0300_55C",  "LVT",  0.30, 55.0,   0.0, 100, 60),
        ("SLVT_TT_0400_55C", "SLVT", 0.40, 55.0,   0.0, 160, 60),
        ("SLVT_TT_0340_55C", "SLVT", 0.34, 55.0,   0.0, 200, 80),
        ("SLVT_TT_0300_55C", "SLVT", 0.30, 55.0,   0.0, 100, 60),
    ]
    DEEP_CORNERS = [
        ("LVT_TT_0280_55C",  "LVT",  0.28, 55.0),
        ("LVT_TT_0260_55C",  "LVT",  0.26, 55.0),
        ("LVT_TT_0240_55C",  "LVT",  0.24, 55.0),
        ("SLVT_TT_0280_55C", "SLVT", 0.28, 55.0),
        ("SLVT_TT_0260_55C", "SLVT", 0.26, 55.0),
        ("SLVT_TT_0240_55C", "SLVT", 0.24, 55.0),
        ("SLVT_TT_0220_55C", "SLVT", 0.22, 55.0),
        ("SLVT_TT_0200_55C", "SLVT", 0.20, 55.0),
    ]
    SIG_SWEEPS = [
        ("LVT_TT_0400_55C",  "LVT",  0.40, 55.0, [0.50, 0.75, 1.25, 1.50]),
        ("SLVT_TT_0340_55C", "SLVT", 0.34, 55.0, [0.50, 0.75, 1.25, 1.50]),
    ]

    results = {
        "meta": {"n_workers": 6, "blocks": BLOCKS, "version": "v6_eco"},
        "macros": {b: {} for b in BLOCKS},
        "deep_subvt_fault_curve": {b: {} for b in BLOCKS},
        "variable_sigma_scale": {b: {} for b in BLOCKS},
    }

    with concurrent.futures.ProcessPoolExecutor(max_workers=6) as ex:
        print("=== v6-ECO PART 1: HIGH-SIGMA 4.8-SIGMA SIGNOFF GRID (9 BLOCKS x 12 CORNERS, <=6 WORKERS) ===", flush=True)
        for c_idx, (tag, vt, vdd, tc, pshift, n_dir, n_is) in enumerate(CORNERS):
            tc0 = time.perf_counter()
            print(f"\n--- Corner [{c_idx+1}/{len(CORNERS)}] {tag} (N={n_dir}, IS={n_is}) ---", flush=True)
            nom_jobs = [(b, 0, vt, vdd, tc, guess_tper_ns(b, vt, vdd, tc), None, "nom", pshift, 1.0) for b in BLOCKS]
            nom_res = dict(zip(BLOCKS, ex.map(eval_trial, nom_jobs)))
            for b_idx, b in enumerate(BLOCKS):
                nr = nom_res[b]
                if nr["ok"] and nr["td_ns"] > 0:
                    mult = 15.0 if vdd <= 0.34 else (10.0 if vdd <= 0.45 else 4.5)
                    tper_mc = max(5.0, nr["td_ns"] * mult)
                    tper_is = max(8.0, nr["td_ns"] * (mult * 3.5 if vdd <= 0.45 else 8.0))
                else:
                    tper_mc = guess_tper_ns(b, vt, vdd, tc)
                    tper_is = tper_mc * 2.5

                dir_jobs = [
                    (b, (0 if i < int(0.6 * n_dir) else (1 + (i % 4))), vt, vdd, tc, tper_mc, 110000 + c_idx * 10000 + b_idx * 1000 + i, "direct", pshift, 1.0)
                    for i in range(n_dir)
                ]
                dir_out = list(ex.map(eval_trial, dir_jobs))
                ok_dir = [r for r in dir_out if r["ok"]]
                st = fit_stats([r["td_ns"] for r in ok_dir], nr["td_ns"] if nr["ok"] else -1.0)
                st["direct_n"] = n_dir
                st["direct_pass"] = len(ok_dir)
                st["direct_yield_pct"] = round(100.0 * len(ok_dir) / max(1, n_dir), 2)
                st["n_rail_collapse"] = sum(1 for r in dir_out if r.get("fail_type") == "rail_collapse")

                if n_is > 0:
                    is_jobs = [(b, 0, vt, vdd, tc, tper_is, 510000 + c_idx * 10000 + b_idx * 1000 + i, "ss_tail", pshift, 1.0) for i in range(n_is)]
                    is_out = list(ex.map(eval_trial, is_jobs))
                    is_fails = [r for r in is_out if not r["ok"]]
                    is_ok = [r for r in is_out if r["ok"]]
                    p_fail_is = sum(r["w"] for r in is_fails) / max(1, n_is)
                    is_p90 = sorted([r["td_ns"] for r in is_ok])[int(0.9 * len(is_ok))] if len(is_ok) >= 5 else -1.0
                    st["is_n"] = n_is
                    st["is_pass"] = len(is_ok)
                    st["is_p_fail"] = float(f"{p_fail_is:.3e}")
                    st["is_anchor_5sigma_ns"] = round(is_p90, 4)
                    st["delay_5sigma_signoff_ns"] = round(max(st["delay_5sigma_ns"], is_p90), 4) if (is_p90 > 0 and st["delay_5sigma_ns"] > 0) else st["delay_5sigma_ns"]
                    pr = len(ok_dir) / max(1, n_dir)
                    st["macro_p_fail_eff"] = float(f"{(max(1.0 - pr, p_fail_is) if pr < 1.0 else p_fail_is):.3e}")
                else:
                    st["is_n"] = 0
                    st["delay_5sigma_signoff_ns"] = st["delay_5sigma_ns"]
                    st["macro_p_fail_eff"] = float(f"{(1.0 - len(ok_dir) / max(1, n_dir)):.3e}")

                results["macros"][b][tag] = st
                print(
                    f"  {b:32s} | Y={st['direct_yield_pct']:6.2f}% (pf={st['macro_p_fail_eff']:.1e}) | "
                    f"mu={st['delay_mean_ns']:7.2f}ns 3s={st['delay_3sigma_ns']:7.2f}ns 5s={st['delay_5sigma_signoff_ns']:7.2f}ns | "
                    f"OCV(2s={st.get('ocv_late_2s',-1):.2f}, 3s={st['ocv_late_3s']:.2f})",
                    flush=True,
                )
            OUT_JSON.write_text(json.dumps(results, indent=2))
            print(f"  -> {tag} done in {time.perf_counter()-tc0:.1f}s (tot {time.perf_counter()-t0:.1f}s)", flush=True)

        print("\n=== v6-ECO PART 2: ULTRA-DEEP SUB-VT FAULT CURVE (0.20-0.28V @ 55C, N=100, 9 BLOCKS) ===", flush=True)
        for c_idx, (tag, vt, vdd, tc) in enumerate(DEEP_CORNERS):
            tc0 = time.perf_counter()
            nom_jobs = [(b, 0, vt, vdd, tc, guess_tper_ns(b, vt, vdd, tc), None, "nom", 0.0, 1.0) for b in BLOCKS]
            nom_res = dict(zip(BLOCKS, ex.map(eval_trial, nom_jobs)))
            for b_idx, b in enumerate(BLOCKS):
                nr = nom_res[b]
                tper = max(20.0, nr["td_ns"] * 18.0) if (nr["ok"] and nr["td_ns"] > 0) else guess_tper_ns(b, vt, vdd, tc)
                jobs = [(b, 0, vt, vdd, tc, tper, 710000 + c_idx * 5000 + b_idx * 500 + i, "direct", 0.0, 1.0) for i in range(100)]
                res = list(ex.map(eval_trial, jobs))
                ok_r = [r for r in res if r["ok"]]
                st = fit_stats([r["td_ns"] for r in ok_r], nr["td_ns"] if nr["ok"] else -1.0)
                st["n"] = 100; st["n_pass"] = len(ok_r)
                st["yield_pct"] = round(float(len(ok_r)), 2)
                st["p_hard_fail"] = round(1.0 - len(ok_r) / 100.0, 4)
                st["n_rail_collapse"] = sum(1 for r in res if r.get("fail_type") == "rail_collapse")
                results["deep_subvt_fault_curve"][b][tag] = st
                print(f"  [DEEP {tag:16s} {b:32s}] Y={st['yield_pct']:5.1f}% (rc={st['n_rail_collapse']:2d}) | mu={st['delay_mean_ns']:9.1f}ns sig_ln={st['sigma_ln']:.3f}", flush=True)
            OUT_JSON.write_text(json.dumps(results, indent=2))
            print(f"  -> {tag} done in {time.perf_counter()-tc0:.1f}s (tot {time.perf_counter()-t0:.1f}s)", flush=True)

        print("\n=== v6-ECO PART 3: VARIABLE PROCESS MISMATCH SEVERITY (0.50x..1.50x, N=100, 9 BLOCKS) ===", flush=True)
        for c_idx, (tag, vt, vdd, tc, mults) in enumerate(SIG_SWEEPS):
            nom_jobs = [(b, 0, vt, vdd, tc, guess_tper_ns(b, vt, vdd, tc), None, "nom", 0.0, 1.0) for b in BLOCKS]
            nom_res = dict(zip(BLOCKS, ex.map(eval_trial, nom_jobs)))
            for sm in mults:
                skey = f"{tag}_sig{sm:.2f}x"
                for b_idx, b in enumerate(BLOCKS):
                    nr = nom_res[b]
                    tper = max(15.0, nr["td_ns"] * (14.0 if sm <= 1.0 else 28.0)) if (nr["ok"] and nr["td_ns"] > 0) else guess_tper_ns(b, vt, vdd, tc) * 2.0
                    jobs = [(b, 0, vt, vdd, tc, tper, 810000 + c_idx * 20000 + int(sm * 100) * 100 + b_idx * 200 + i, "direct", 0.0, sm) for i in range(100)]
                    res = list(ex.map(eval_trial, jobs))
                    ok_r = [r for r in res if r["ok"]]
                    st = fit_stats([r["td_ns"] for r in ok_r], nr["td_ns"] if nr["ok"] else -1.0)
                    st["yield_pct"] = round(float(len(ok_r)), 2)
                    st["sigma_mult"] = sm
                    st["sigma_g_mv"] = round(15.0 * sm, 2)
                    st["sigma_loc_1f_mv"] = round(28.0 * sm, 2)
                    results["variable_sigma_scale"][b][skey] = st
                    print(f"  [SIG {skey:26s} {b:32s}] Y={st['yield_pct']:5.1f}% | sig_ln={st['sigma_ln']:.3f} | OCV(2s={st.get('ocv_late_2s',-1):.2f}x, 3s={st['ocv_late_3s']:.2f}x)", flush=True)
                OUT_JSON.write_text(json.dumps(results, indent=2))

    results["meta"]["wall_s"] = round(time.perf_counter() - t0, 1)
    OUT_JSON.write_text(json.dumps(results, indent=2))
    print(f"\nv6-ECO SUITE A+C COMPLETE in {results['meta']['wall_s']}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
