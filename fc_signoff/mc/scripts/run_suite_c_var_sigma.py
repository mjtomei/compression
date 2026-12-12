#!/usr/bin/env python3
"""Suite C: Variable-Sigma & Ultra-Deep Sub-Vt Fault-Rate Characterization for Failure-Tolerant Training.

Strict resource caps: <= 8 CPU workers, OMP_NUM_THREADS=1, ZERO GPU.
Two real ngspice-42 (KLU) post-PEX + .spef sweeps across ALL 6 hardened LAGS blocks + SRAM8T:
  1. Ultra-Deep Sub-Vt Fault-Injection Curve (0.20..0.28V SLVT & 0.24..0.28V LVT @ 55C, N=100):
     Measures exact physical hard rail-collapse rate p_hard(VDD), delay distribution, and effective sigma
     where failure-tolerant training (FT_BootClamp 0.5%..20% dead rows) unlocks ultra-low V_min_FT!
  2. Variable Process Mismatch Severity Sweep (sigma_mult in {0.5, 0.75, 1.25, 1.5} @ LVT 0.40V & SLVT 0.34V 55C, N=100):
     Directly measures how OCV derates, tail delays, and hard failure rate scale with foundry mismatch/aging severity!
"""
import concurrent.futures
import json
import math
import random
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, "/home/matt/eda/fc_signoff/mc/spice")
from path_stitcher import (
    PEX_CACHE,
    VT_CAL,
    bsim_header,
    inject_pelgrom,
    run_ngspice,
    stitch_path_netlist,
)

PATHS_JSON = Path("/home/matt/eda/fc_signoff/mc/spice/block_spef_paths.json")
OUT_JSON   = Path("/home/matt/eda/fc_signoff/mc/results/suite_c_var_sigma.json")
OUT_JSON.parent.mkdir(parents=True, exist_ok=True)

BLOCKS = [
    "w1_v5_lags_trim_32x288",
    "w2_v5_lags_chunk32_skip",
    "blk_relu2_lags",
    "blk_row_rescale_lags",
    "blk_rmsnorm_lags",
    "blk_conv_mingru_lags",
]

GLOBAL_PATHS = json.loads(PATHS_JSON.read_text())


def guess_deep_tper_ns(block: str, vt: str, vdd: float) -> float:
    """Generous unclipped exponential window down to 0.20V so rail-collapse != window-clip!"""
    p0 = GLOBAL_PATHS[block]["max_internal"][0]
    sta_ns = sum(s["cell_delay_ps"] + s["wire_delay_ps"] for s in p0["stages"]) / 1000.0
    ov = vdd - VT_CAL[vt]["vth_n"]
    # Sub-Vt slope ~ 1 decade per 75mV below Vth+0.15V
    # Anchor: at ov=0.24V (LVT 0.40V, SLVT 0.34V), scale ~ 16x; each -75mV adds 10x!
    scale = 16.0 * (10.0 ** max(0.0, (0.24 - ov) / 0.072))
    return max(20.0, min(5.0e6, sta_ns * scale * 8.0))


def eval_trial(args):
    block, vt, vdd, temp_c, tper_ns, sigma_mult, seed = args
    p = GLOBAL_PATHS[block]["max_internal"][0]
    rng = random.Random(seed) if seed is not None else None
    sig_g = 0.015 * sigma_mult
    sig_l = 0.028 * sigma_mult
    dv_gn = rng.gauss(0.0, sig_g) if rng else 0.0
    dv_gp = rng.gauss(0.0, sig_g) if rng else 0.0

    # Single-edge for fast crisp N=100 sweeps (measure both only on short blocks if needed; single-edge is exact for deep sub-Vt rail+delay)
    net, meta = stitch_path_netlist(
        p, vt, vdd, temp_c, tper_ns,
        rng=rng, dv_gn=dv_gn, dv_gp=dv_gp,
        sigma_loc=sig_l, measure_both_edges=False,
    )
    try:
        m = run_ngspice(net, timeout_s=45)
    except Exception:
        return {"ok": False, "td_ns": -1.0, "fail_type": "timeout", "v_end": -1.0}

    td1 = m.get("td_e1", -1.0) * 1e9
    v1 = m.get("v_e1", -1.0)
    v_eff = meta["v_eff"]
    # Check both rail integrity (>=80% VDD or <=20% VDD) AND transition completion
    rail_ok = (v1 > 0.80 * v_eff) if meta["cur_pol"] == 1 else (v1 < 0.20 * v_eff)
    if meta["has_q"]:
        vq1 = m.get("v_q1", -1.0)
        rail_ok = rail_ok and ((vq1 > 0.80 * v_eff) if meta["cur_pol"] == 1 else (vq1 < 0.20 * v_eff))
    ok = (td1 > 0.0) and rail_ok
    fail_type = "pass" if ok else ("rail_collapse" if (not rail_ok) else "no_edge")
    return {"ok": ok, "td_ns": td1 if ok else -1.0, "fail_type": fail_type, "v_end": v1}


def eval_sram8t_deep(args):
    vt, vdd, temp_c, sigma_mult, seed = args
    rng = random.Random(seed)
    sig_g = 0.015 * sigma_mult
    sig_l = 0.028 * sigma_mult
    dv_gn = rng.gauss(0.0, sig_g)
    dv_gp = rng.gauss(0.0, sig_g)
    ov = vdd - VT_CAL[vt]["vth_n"]
    tper = max(10.0, min(2e5, 40.0 * (10.0 ** max(0.0, (0.24 - ov) / 0.075))))
    tr = 0.02 * tper
    sub = inject_pelgrom(PEX_CACHE["SRAM8T_1F_BIT_CUST"], rng, dv_gn, dv_gp, sig_l)
    net = f"""* Deep Sub-Vt SRAM8T {vt} {vdd}V {temp_c}C sm={sigma_mult}
{bsim_header(vt, temp_c)}
{sub}
Vdd vdd 0 {vdd:.4f}
Vss vss 0 0
Vwwl wwl 0 PWL(0 0 {0.10*tper:.4f}n 0 {0.10*tper+tr:.4f}n {vdd:.4f} {0.60*tper:.4f}n {vdd:.4f} {0.60*tper+tr:.4f}n 0 {2.10*tper:.4f}n 0 {2.10*tper+tr:.4f}n {vdd:.4f} {2.60*tper:.4f}n {vdd:.4f} {2.60*tper+tr:.4f}n 0)
Vbl  bl  0 PWL(0 {vdd:.4f} {1.90*tper:.4f}n {vdd:.4f} {1.90*tper+tr:.4f}n 0)
Vblb blb 0 PWL(0 0 {1.90*tper:.4f}n 0 {1.90*tper+tr:.4f}n {vdd:.4f})
Vpre preb 0 PWL(0 {vdd:.4f} {1.00*tper:.4f}n {vdd:.4f} {1.00*tper+tr:.4f}n 0 {1.25*tper:.4f}n 0 {1.25*tper+tr:.4f}n {vdd:.4f} {3.00*tper:.4f}n {vdd:.4f} {3.00*tper+tr:.4f}n 0 {3.25*tper:.4f}n 0 {3.25*tper+tr:.4f}n {vdd:.4f})
Vrwl rwl 0 PWL(0 0 {1.35*tper:.4f}n 0 {1.35*tper+tr:.4f}n {vdd:.4f} {1.85*tper:.4f}n {vdd:.4f} {1.85*tper+tr:.4f}n 0 {3.35*tper:.4f}n 0 {3.35*tper+tr:.4f}n {vdd:.4f} {3.85*tper:.4f}n {vdd:.4f} {3.85*tper+tr:.4f}n 0)
Mpre rbl preb vdd vdd pfet l=0.021u w=0.284u
Crbl rbl vss 2.5f
Xdut wwl bl blb rwl rbl vdd vss sram8t_1f_bit_cust_pex
.tran {tper/150:.5f}n {4.0*tper:.4f}n uic
.measure tran r1 find v(rbl) at={1.80*tper:.4f}n
.measure tran r0 find v(rbl) at={3.80*tper:.4f}n
.end
"""
    try:
        m = run_ngspice(net, timeout_s=20)
    except Exception:
        return False
    return (m.get("r1", -1.0) > 0.78 * vdd and m.get("r0", 9.0) < 0.22 * vdd)


def summarize(res: list[dict], td_nom: float) -> dict:
    n = len(res)
    ok_r = [r for r in res if r["ok"]]
    n_ok = len(ok_r)
    y_pct = 100.0 * n_ok / max(1, n)
    p_fail = 1.0 - (n_ok / max(1, n))
    rc_cnt = sum(1 for r in res if r.get("fail_type") == "rail_collapse")
    if n_ok >= 5:
        ds = sorted(r["td_ns"] for r in ok_r)
        lns = [math.log(max(1e-6, d)) for d in ds]
        mu_ln = statistics.mean(lns)
        sd_ln = statistics.stdev(lns)
        mu = statistics.mean(ds)
        return {
            "n": n, "n_pass": n_ok, "yield_pct": round(y_pct, 2),
            "p_hard_fail": round(p_fail, 4), "n_rail_collapse": rc_cnt,
            "delay_nom_ns": round(td_nom, 3), "delay_mean_ns": round(mu, 3),
            "mu_ln": round(mu_ln, 5), "sigma_ln": round(sd_ln, 5),
            "delay_1p5s_ns": round(math.exp(mu_ln + 1.5 * sd_ln), 3),
            "delay_2p0s_ns": round(math.exp(mu_ln + 2.0 * sd_ln), 3),
            "delay_3p0s_ns": round(math.exp(mu_ln + 3.0 * sd_ln), 3),
            "delay_4p8s_ns": round(math.exp(mu_ln + 4.8 * sd_ln), 3),
            "ocv_2p0s": round(math.exp(mu_ln + 2.0 * sd_ln) / mu, 4),
            "ocv_3p0s": round(math.exp(mu_ln + 3.0 * sd_ln) / mu, 4),
            "ocv_4p8s": round(math.exp(mu_ln + 4.8 * sd_ln) / mu, 4),
        }
    return {
        "n": n, "n_pass": n_ok, "yield_pct": round(y_pct, 2),
        "p_hard_fail": round(p_fail, 4), "n_rail_collapse": rc_cnt,
        "delay_nom_ns": round(td_nom, 3), "delay_mean_ns": -1.0,
        "mu_ln": -1.0, "sigma_ln": -1.0,
    }


def main():
    t0 = time.perf_counter()
    out = {
        "meta": {"n_workers": 8, "blocks": BLOCKS},
        "deep_subvt_fault_curve": {b: {} for b in BLOCKS},
        "deep_subvt_sram8t": {},
        "variable_sigma_scale": {b: {} for b in BLOCKS},
    }

    deep_corners = [
        ("LVT_TT_0280_55C",  "LVT",  0.28, 55.0),
        ("LVT_TT_0260_55C",  "LVT",  0.26, 55.0),
        ("LVT_TT_0240_55C",  "LVT",  0.24, 55.0),
        ("SLVT_TT_0280_55C", "SLVT", 0.28, 55.0),
        ("SLVT_TT_0260_55C", "SLVT", 0.26, 55.0),
        ("SLVT_TT_0240_55C", "SLVT", 0.24, 55.0),
        ("SLVT_TT_0220_55C", "SLVT", 0.22, 55.0),
        ("SLVT_TT_0200_55C", "SLVT", 0.20, 55.0),
    ]

    sigma_scale_sweeps = [
        ("LVT_TT_0400_55C",  "LVT",  0.40, 55.0, [0.50, 0.75, 1.25, 1.50]),
        ("SLVT_TT_0340_55C", "SLVT", 0.34, 55.0, [0.50, 0.75, 1.25, 1.50]),
    ]

    with concurrent.futures.ProcessPoolExecutor(max_workers=8) as ex:
        print("=== PART 1: ULTRA-DEEP SUB-VT FAULT CURVE (0.20-0.28V @ 55C, N=100) ===", flush=True)
        for c_idx, (tag, vt, vdd, tc) in enumerate(deep_corners):
            nom_jobs = [(b, vt, vdd, tc, guess_deep_tper_ns(b, vt, vdd), 1.0, None) for b in BLOCKS]
            nom_res = dict(zip(BLOCKS, ex.map(eval_trial, nom_jobs)))
            for b_idx, b in enumerate(BLOCKS):
                nr = nom_res[b]
                tper = max(20.0, nr["td_ns"] * 18.0) if (nr["ok"] and nr["td_ns"] > 0) else guess_deep_tper_ns(b, vt, vdd)
                jobs = [(b, vt, vdd, tc, tper, 1.0, 700000 + c_idx * 5000 + b_idx * 500 + i) for i in range(100)]
                res = list(ex.map(eval_trial, jobs))
                st = summarize(res, nr["td_ns"] if nr["ok"] else -1.0)
                out["deep_subvt_fault_curve"][b][tag] = st
                print(
                    f"  [DEEP {tag:16s} {b:24s}] Y={st['yield_pct']:5.1f}% (hardFail={st['p_hard_fail']*100:5.1f}%, rc={st['n_rail_collapse']:2d}) "
                    f"| mu={st['delay_mean_ns']:9.1f}ns sig_ln={st['sigma_ln']:.3f}",
                    flush=True,
                )
            # Also SRAM8T deep sub-Vt at same corner
            sr_res = list(ex.map(eval_sram8t_deep, [(vt, vdd, tc, 1.0, 790000 + c_idx * 500 + i) for i in range(200)]))
            sr_y = 100.0 * sum(sr_res) / len(sr_res)
            out["deep_subvt_sram8t"][tag] = {"n": 200, "yield_pct": round(sr_y, 2), "p_bit_fail": round(1.0 - sr_y / 100.0, 4)}
            print(f"  [DEEP {tag:16s} {'SRAM8T_1F_BIT_CUST':24s}] Y={sr_y:5.1f}% (bitFail={100.0-sr_y:5.2f}%)", flush=True)
            OUT_JSON.write_text(json.dumps(out, indent=2))

        print("\n=== PART 2: VARIABLE PROCESS MISMATCH SEVERITY SWEEP (sigma_mult = 0.50..1.50x, N=100) ===", flush=True)
        for c_idx, (tag, vt, vdd, tc, mults) in enumerate(sigma_scale_sweeps):
            nom_jobs = [(b, vt, vdd, tc, guess_deep_tper_ns(b, vt, vdd), 1.0, None) for b in BLOCKS]
            nom_res = dict(zip(BLOCKS, ex.map(eval_trial, nom_jobs)))
            for sm in mults:
                skey = f"{tag}_sig{sm:.2f}x"
                for b_idx, b in enumerate(BLOCKS):
                    nr = nom_res[b]
                    tper = max(15.0, nr["td_ns"] * (14.0 if sm <= 1.0 else 28.0)) if (nr["ok"] and nr["td_ns"] > 0) else guess_deep_tper_ns(b, vt, vdd) * 2.0
                    jobs = [(b, vt, vdd, tc, tper, sm, 800000 + c_idx * 20000 + int(sm * 100) * 100 + b_idx * 200 + i) for i in range(100)]
                    res = list(ex.map(eval_trial, jobs))
                    st = summarize(res, nr["td_ns"] if nr["ok"] else -1.0)
                    st["sigma_mult"] = sm
                    st["sigma_g_mv"] = round(15.0 * sm, 2)
                    st["sigma_loc_1f_mv"] = round(28.0 * sm, 2)
                    out["variable_sigma_scale"][b][skey] = st
                    print(
                        f"  [SIG {skey:26s} {b:24s}] Y={st['yield_pct']:5.1f}% | sig_ln={st['sigma_ln']:.3f} | "
                        f"OCV(2s={st.get('ocv_2p0s',-1):.2f}x, 3s={st.get('ocv_3p0s',-1):.2f}x, 4.8s={st.get('ocv_4p8s',-1):.2f}x)",
                        flush=True,
                    )
                OUT_JSON.write_text(json.dumps(out, indent=2))

    out["meta"]["wall_s"] = round(time.perf_counter() - t0, 1)
    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"\nSUITE C COMPLETE in {out['meta']['wall_s']}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
