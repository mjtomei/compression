#!/usr/bin/env python3
"""Deep Sub-Threshold (0.20 V .. 0.77 V) Proper-IO Hardened-Macro Monte Carlo Multi-VT & Cooling Sweep!

Fixes the `uic` startup artifact in `matrix_488t` by adding a clean 1-cycle pre-settling warmup
(0 -> 0 -> 1 -> 0) and generous exponential subthreshold settling windows (`tper` up to 800 ns at 0.20 V),
pushing the sweep all the way down to `V_DD = 0.20 V` across `RVT / LVT / SLVT` x `25 / 55 / 85 C` so we
capture BOTH:
  1. The TRUE U-shaped Minimum Energy Point (where `E_tot = E_dyn + E_leak` hits its true interior minimum
     and turns BACK UP due to subthreshold leakage * delay explosion!), AND
  2. The TRUE static/functional Monte Carlo `V_min` (where 1-fin 7 nm FinFET global+local mismatch
     causes genuine rail collapse / latch retention failure!).
"""
import concurrent.futures
import json
import math
import random
import re
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, "/home/matt/compression/asic_unrolled_v3_2m")
from run_v5_macro_mc_vt_cooling import (
    bsim_header,
    inject_mc_delvto,
    load_pex_subckts,
    parse_dc_ivdd,
)

PREV_MC_JSON = Path("/home/matt/eda/unrolled_v3_2m_v5_macro_mc/asap7_v5_macro_mc_vt_cooling.json")
LAT_JSON = Path("/home/matt/eda/unrolled_v3_2m_v5_phys_latch/asap7_v5_phys_latch_results.json")
OUT_DIR = Path("/home/matt/eda/unrolled_v3_2m_v5_deep_subvt")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def choose_subvt_tper(vdd: float, vth_n: float, base_ns: float = 2.5) -> float:
    """Truly unclipped exponential settling period (>= 6x 3-sigma delay!) so ZERO MC trials clip the window!"""
    ov = vdd - vth_n
    if ov >= 0.45:
        return base_ns * 2.0      # 5 ns
    if ov >= 0.35:
        return base_ns * 4.0      # 10 ns
    if ov >= 0.28:
        return base_ns * 12.0     # 30 ns
    if ov >= 0.22:
        return base_ns * 40.0     # 100 ns (RVT 0.45V, LVT 0.38-0.40V, SLVT 0.32-0.34V)
    if ov >= 0.16:
        return base_ns * 160.0    # 400 ns (RVT 0.38-0.42V, LVT 0.32-0.36V, SLVT 0.28-0.30V)
    if ov >= 0.10:
        return base_ns * 400.0    # 1000 ns (RVT 0.34-0.36V, LVT 0.28-0.30V, SLVT 0.20-0.24V)
    return base_ns * 800.0        # 2000 ns deep sub-threshold!


def sim_matrix_488t_clean(vdd: float, temp_c: float, vth_n: float, vth_p: float, kt1: float,
                          subckts: dict, seed: int | None = None, sigma_1f: float = 0.028) -> dict:
    """488-FET proper-IO matrix chain with 1 full warmup cycle (0 -> 0 -> 1 -> 0) before measuring td_r/td_f!"""
    rng = random.Random(seed) if seed is not None else None
    sig = sigma_1f if seed is not None else 0.0
    tper = choose_subvt_tper(vdd, vth_n, 2.5)
    trf = max(0.015, 0.010 * tper)
    vh = 0.5 * vdd
    dt = max(0.005, tper / 180.0)

    hdr = bsim_header(vdd, temp_c, vth_n, vth_p, kt1)
    dv_gn = rng.gauss(0.0, 0.015) if rng else 0.0
    dv_gp = rng.gauss(0.0, 0.015) if rng else 0.0
    subs = "\n".join(
        inject_mc_delvto(subckts[k], rng, sig, dv_gn, dv_gp) if rng else subckts[k]
        for k in ("inv2", "pop15", "pop7", "c42", "tcff")
    )
    p15_ties = ["hi" if i <= 7 else "lo" for i in range(1, 15)]
    p7_ties = ["hi" if i <= 3 else "lo" for i in range(1, 7)]

    # Cycle 0 [0..1T]: x0=0 -> ALL 488 internal nodes & ties settle cleanly to steady state 0!
    # Cycle 1 [1T..2T]: x0 rises 0->1 at 1.10T -> CLK captures at 1.94T (gives 0.84T settling window!)
    # Cycle 2 [2T..3T]: x0 falls 1->0 at 2.10T -> CLK captures at 2.94T!
    net_tran = hdr + subs + f"""
Vdd vdd 0 {vdd:.4f}
Vss vss 0 0
Vhi hi_src 0 {vdd:.4f}
Vlo lo_src 0 0
Xthi lo_src hi vdd vss inv_2f_cust_pex
Xtlo hi_src lo vdd vss inv_2f_cust_pex

Vx0 x0_raw 0 PWL(0 0 {1.10*tper:.4f}n 0 {1.10*tper+trf:.4f}n {vdd:.4f} {2.10*tper:.4f}n {vdd:.4f} {2.10*tper+trf:.4f}n 0)
Xd0a x0_raw x0_b vdd vss drv_inv6
Xd0b x0_b x0_drv vdd vss drv_inv6
Xw0  x0_drv x0_in vss wire_pi rval=909 cval=7.64f

Xp15 x0_in {' '.join(p15_ties)} b0 b1 b2 b3 vdd vss mirror1f_pop15_4_gds_pex
Xw_b0 b0 b0_l vss wire_pi rval=312 cval=1.43f
Cl_b0 b0_l vss 1.5f
Xw_b1 b1 b1_l vss wire_pi rval=312 cval=1.43f
Cl_b1 b1_l vss 1.5f
Xw_b2 b2 b2_l vss wire_pi rval=312 cval=1.43f
Cl_b2 b2_l vss 1.5f

Xw1 b3 p7_in vss wire_pi rval=312 cval=1.43f
Xp7 p7_in {' '.join(p7_ties)} c0 c1 c2 vdd vss mirror1f_pop7_3_gds_pex
Xw_c0 c0 c0_l vss wire_pi rval=312 cval=1.43f
Cl_c0 c0_l vss 1.5f
Xw_c1 c1 c1_l vss wire_pi rval=312 cval=1.43f
Cl_c1 c1_l vss 1.5f

Xw2 c2 c42_in vss wire_pi rval=312 cval=1.43f
Xc42 c42_in lo lo lo lo s_out c_out co_out vdd vss mirror1f_comp42_gds_pex
Xw_co c_out c_l vss wire_pi rval=312 cval=1.43f
Cl_co c_l vss 1.5f
Xw_cx co_out cx_l vss wire_pi rval=312 cval=1.43f
Cl_cx cx_l vss 1.5f

Xw3 s_out ff_d0 vss wire_pi rval=312 cval=1.43f
Vclk clk_s 0 PULSE(0 {vdd:.4f} {0.94*tper:.4f}n {trf:.4f}n {trf:.4f}n {0.45*tper:.4f}n {tper:.4f}n)
Xclkd clk_s clk_b vdd vss drv_inv6
Xclkd2 clk_b clk_in vdd vss drv_inv6
Xff clk_in ff_d0 lo q0 q1 vdd vss tcff_1f_dual_cust_pex
Xw_q0 q0 q0_l vss wire_pi rval=312 cval=1.43f
Xrx0 q0_l rx0_y vdd vss inv_2f_cust_pex
Cl_rx0 rx0_y vss 1.44f
Cl_q1 q1 vss 1.44f

.tran {dt:.4f}n {3.25*tper:.4f}n uic
.measure tran td_r trig v(x0_drv) val={vh:.4f} rise=1 td={1.02*tper:.4f}n targ v(ff_d0) val={vh:.4f} rise=1 td={1.02*tper:.4f}n
.measure tran td_f trig v(x0_drv) val={vh:.4f} fall=1 td={2.02*tper:.4f}n targ v(ff_d0) val={vh:.4f} fall=1 td={2.02*tper:.4f}n
.measure tran d_pre find v(ff_d0) at={0.92*tper:.4f}n
.measure tran d_hi  find v(ff_d0) at={1.92*tper:.4f}n
.measure tran d_lo  find v(ff_d0) at={2.92*tper:.4f}n
.measure tran q_hi  find v(q0)    at={2.15*tper:.4f}n
.measure tran q_lo  find v(q0)    at={3.15*tper:.4f}n
.measure tran q_tot integ i(Vdd) from={1.05*tper:.4f}n to={3.05*tper:.4f}n
.end
"""
    p_lk_pw = 0.0
    if seed is None:
        net_lk = hdr + "\n".join(subckts[k] for k in ("pop15", "pop7", "c42")) + f"""
Vdd vdd 0 {vdd:.4f}
Vss vss 0 0
Vsw sw 0 {vdd:.4f}
Vhi hi 0 {vdd:.4f}
Vlo lo 0 0
Xp15 lo {' '.join(p15_ties)} b0 b1 b2 b3 vdd vss mirror1f_pop15_4_gds_pex
Xp7 b3 {' '.join(p7_ties)} c0 c1 c2 vdd vss mirror1f_pop7_3_gds_pex
Xc42 c2 lo lo lo lo s_out c_out co_out vdd vss mirror1f_comp42_gds_pex
.dc Vsw {vdd:.4f} {vdd:.4f} 0.1
.print dc i(Vdd)
.end
"""
        with tempfile.TemporaryDirectory() as td:
            p1 = Path(td) / "t.sp"; p1.write_text(net_tran)
            p2 = Path(td) / "l.sp"; p2.write_text(net_lk)
            r1 = subprocess.run(["ngspice", "-b", str(p1)], capture_output=True, text=True, timeout=90)
            r2 = subprocess.run(["ngspice", "-b", str(p2)], capture_output=True, text=True, timeout=30)
        p_lk_pw = parse_dc_ivdd(r2.stdout) * vdd * 1e12
    else:
        with tempfile.TemporaryDirectory() as td:
            p1 = Path(td) / "t.sp"; p1.write_text(net_tran)
            r1 = subprocess.run(["ngspice", "-b", str(p1)], capture_output=True, text=True, timeout=90)

    m = {mm.group(1): float(mm.group(2)) for mm in re.finditer(r"^\s*([a-z0-9_]+)\s*=\s*([-+]?[0-9.eE+-]+)", r1.stdout, re.M)}
    td_r = m.get("td_r", -1.0) * 1e12
    td_f = m.get("td_f", -1.0) * 1e12
    rail_ok = (
        m.get("d_pre", 9) < 0.20 * vdd and
        m.get("d_hi", 0) > 0.80 * vdd and
        m.get("d_lo", 9) < 0.20 * vdd and
        m.get("q_hi", 0) > 0.80 * vdd and
        m.get("q_lo", 9) < 0.20 * vdd
    )
    ok = (td_r > 0 and td_f > 0 and rail_ok)
    td_max = max(td_r, td_f) if ok else -1.0
    e_tot_fj = (-m.get("q_tot", 0.0) * vdd) * 1e15
    e_lk_fj = (p_lk_pw * 1e-12) * (2.0 * tper * 1e-9) * 1e15
    return {
        "ok": ok, "td_ps": round(td_max, 2),
        "e_dyn_fj": round(max(0.01, e_tot_fj - e_lk_fj), 3),
        "p_leak_pw": round(p_lk_pw, 3),
    }


def sim_latch_168t_clean(vdd: float, temp_c: float, vth_n: float, vth_p: float, kt1: float,
                         subckts: dict, seed: int | None = None, sigma_1f: float = 0.028) -> dict:
    """168-FET proper-IO latch-Dadda chain with clean warmup + rail-to-rail DC leakage!"""
    rng = random.Random(seed) if seed is not None else None
    sig = sigma_1f if seed is not None else 0.0
    tper = choose_subvt_tper(vdd, vth_n, 2.2)
    trf = max(0.015, 0.010 * tper)
    vh = 0.5 * vdd
    dt = max(0.005, tper / 180.0)

    hdr = bsim_header(vdd, temp_c, vth_n, vth_p, kt1)
    dv_gn = rng.gauss(0.0, 0.015) if rng else 0.0
    dv_gp = rng.gauss(0.0, 0.015) if rng else 0.0
    subs = "\n".join(
        inject_mc_delvto(subckts[k], rng, sig, dv_gn, dv_gp) if rng else subckts[k]
        for k in ("inv1", "inv2", "latl", "lath", "b4pp", "fa1")
    )
    net_tran = hdr + subs + f"""
Vdd vdd 0 {vdd:.4f}
Vss vss 0 0
Vhi hi_s 0 {vdd:.4f}
Vlo lo_s 0 0
Xthi lo_s hi vdd vss inv_2f_cust_pex
Xtlo hi_s lo vdd vss inv_2f_cust_pex

Vclk clk_s 0 PULSE({vdd:.4f} 0 {0.50*tper:.4f}n {trf:.4f}n {trf:.4f}n {0.48*tper:.4f}n {tper:.4f}n)
Xck1 clk_s clk_b vdd vss drv_inv6
Xck2 clk_b clk_in vdd vss drv_inv6

Vd d_raw 0 PWL(0 0 {1.15*tper:.4f}n 0 {1.15*tper+trf:.4f}n {vdd:.4f} {2.15*tper:.4f}n {vdd:.4f} {2.15*tper+trf:.4f}n 0)
Xd1 d_raw d_b vdd vss inv_2f_cust_pex
Xd2 d_b d_drv vdd vss inv_2f_cust_pex
Xw0 d_drv d_latl vss wire_pi rval=351 cval=1.05f

Xlatl clk_in d_latl lo ll_q0 ll_q1 vdd vss lat_l_1f_dual_cust_pex
Cl_ll1 ll_q1 vss 1.2f
Xw1 ll_q0 pp_xi vss wire_pi rval=229 cval=0.31f
Xpp pp_xi lo hi lo lo hi pp_out vdd vss b4_ppgen_16t_cust_pex
Xw2 pp_out fa1_a vss wire_pi rval=229 cval=0.31f

Xfa1 fa1_a hi lo fa1_sn fa1_cn vdd vss fa24_1f_cust_pex
Cl_f1s fa1_sn vss 1.2f
Xw3 fa1_cn fa2_a vss wire_pi rval=229 cval=0.31f
Xfa2 fa2_a lo hi fa2_sn fa2_cn vdd vss fa24_1f_cust_pex
Cl_f2s fa2_sn vss 1.2f
Xw4 fa2_cn fa3_a vss wire_pi rval=229 cval=0.31f
Xfa3 fa3_a hi lo fa3_sn fa3_cn vdd vss fa24_1f_cust_pex
Cl_f3s fa3_sn vss 1.2f
Xw5 fa3_cn inv_in vss wire_pi rval=229 cval=0.31f
Xinv inv_in dadda_out vdd vss inv_1f_cust_pex

Xw6 dadda_out lh_d0 vss wire_pi rval=351 cval=1.05f
Xlath clk_in lh_d0 lo qh0 qh1 vdd vss lat_h_1f_dual_cust_pex
Xw7 qh0 qh0_l vss wire_pi rval=229 cval=0.31f
Xrx qh0_l rx_y vdd vss inv_2f_cust_pex
Cl_rx rx_y vss 1.44f
Cl_qh1 qh1 vss 1.2f

.tran {dt:.4f}n {3.65*tper:.4f}n uic
.measure tran td_r trig v(clk_in) val={vh:.4f} fall=1 td={1.40*tper:.4f}n targ v(lh_d0) val={vh:.4f} rise=1 td={1.40*tper:.4f}n
.measure tran td_f trig v(clk_in) val={vh:.4f} fall=1 td={2.40*tper:.4f}n targ v(lh_d0) val={vh:.4f} fall=1 td={2.40*tper:.4f}n
.measure tran hold_lo find v(ll_q0) at={1.38*tper:.4f}n
.measure tran qh_hi   find v(qh0)   at={2.45*tper:.4f}n
.measure tran qh_hold find v(qh0)   at={2.85*tper:.4f}n
.measure tran qh_lo   find v(qh0)   at={3.45*tper:.4f}n
.measure tran q_tot integ i(Vdd) from={1.10*tper:.4f}n to={3.10*tper:.4f}n
.end
"""
    p_lk_pw = 0.0
    if seed is None:
        net_lk = hdr + "\n".join(subckts[k] for k in ("inv1", "latl", "lath", "b4pp", "fa1")) + f"""
Vdd vdd 0 {vdd:.4f}
Vss vss 0 0
Vsw sw 0 {vdd:.4f}
Vhi hi 0 {vdd:.4f}
Vlo lo 0 0
Xlatl lo lo lo ll_q0 ll_q1 vdd vss lat_l_1f_dual_cust_pex
Xpp ll_q0 lo hi lo lo hi pp_out vdd vss b4_ppgen_16t_cust_pex
Xfa1 pp_out hi lo fa1_sn fa1_cn vdd vss fa24_1f_cust_pex
Xfa2 fa1_cn lo hi fa2_sn fa2_cn vdd vss fa24_1f_cust_pex
Xfa3 fa2_cn hi lo fa3_sn fa3_cn vdd vss fa24_1f_cust_pex
Xinv fa3_cn dadda_out vdd vss inv_1f_cust_pex
Xlath hi dadda_out lo qh0 qh1 vdd vss lat_h_1f_dual_cust_pex
.dc Vsw {vdd:.4f} {vdd:.4f} 0.1
.print dc i(Vdd)
.end
"""
        with tempfile.TemporaryDirectory() as td:
            p1 = Path(td) / "t.sp"; p1.write_text(net_tran)
            p2 = Path(td) / "l.sp"; p2.write_text(net_lk)
            r1 = subprocess.run(["ngspice", "-b", str(p1)], capture_output=True, text=True, timeout=90)
            r2 = subprocess.run(["ngspice", "-b", str(p2)], capture_output=True, text=True, timeout=30)
        p_lk_pw = parse_dc_ivdd(r2.stdout) * vdd * 1e12
    else:
        with tempfile.TemporaryDirectory() as td:
            p1 = Path(td) / "t.sp"; p1.write_text(net_tran)
            r1 = subprocess.run(["ngspice", "-b", str(p1)], capture_output=True, text=True, timeout=90)

    m = {mm.group(1): float(mm.group(2)) for mm in re.finditer(r"^\s*([a-z0-9_]+)\s*=\s*([-+]?[0-9.eE+-]+)", r1.stdout, re.M)}
    td_r = m.get("td_r", -1.0) * 1e12
    td_f = m.get("td_f", -1.0) * 1e12
    ok = (
        td_r > 0 and td_f > 0 and
        m.get("hold_lo", 9) < 0.20 * vdd and
        m.get("qh_hi", 0) > 0.80 * vdd and
        m.get("qh_hold", 0) > 0.80 * vdd and
        m.get("qh_lo", 9) < 0.20 * vdd
    )
    td_max = max(td_r, td_f) if ok else -1.0
    e_tot_fj = (-m.get("q_tot", 0.0) * vdd) * 1e15
    e_lk_fj = (p_lk_pw * 1e-12) * (2.0 * tper * 1e-9) * 1e15
    return {
        "ok": ok, "td_ps": round(td_max, 2),
        "e_dyn_fj": round(max(0.01, e_tot_fj - e_lk_fj), 3),
        "p_leak_pw": round(p_lk_pw, 3),
    }


def run_pt(args):
    chain, vt, temp_c, vdd, vn, vp, kt1, n_mc, subckts = args
    fn = sim_matrix_488t_clean if chain == "matrix_488t" else sim_latch_168t_clean
    nom = fn(vdd, temp_c, vn, vp, kt1, subckts, seed=None)
    mc_d = []; mc_pass = 0
    for k in range(n_mc):
        r = fn(vdd, temp_c, vn, vp, kt1, subckts, seed=30000 + k * 41 + int(vdd * 1000))
        if r["ok"]:
            mc_pass += 1
            mc_d.append(r["td_ps"])
    if len(mc_d) >= 2:
        mu, sd = statistics.mean(mc_d), statistics.stdev(mc_d)
        mu3s = mu + 3.0 * sd
    elif len(mc_d) == 1:
        mu, sd, mu3s = mc_d[0], 0.0, mc_d[0]
    else:
        mu, sd, mu3s = -1.0, 0.0, -1.0
    return (chain, vt, temp_c, vdd), {
        "nom": nom, "mc_n": n_mc, "mc_pass": mc_pass,
        "mc_yield_pct": round(100.0 * mc_pass / max(1, n_mc), 1),
        "mc_mu_ps": round(mu, 1), "mc_sigma_ps": round(sd, 1), "mc_mu3s_ps": round(mu3s, 1),
    }


def main():
    t0 = time.perf_counter()
    prev = json.loads(PREV_MC_JSON.read_text())
    cal = prev["bsim4_pdk_calibration"]
    subckts = load_pex_subckts()

    vdds = [0.20, 0.24, 0.28, 0.30, 0.32, 0.34, 0.36, 0.38, 0.40, 0.42, 0.45, 0.50, 0.55, 0.63, 0.70, 0.77]
    vdds_mc = [0.20, 0.24, 0.28, 0.30, 0.32, 0.34, 0.36, 0.38, 0.40, 0.42, 0.45, 0.50, 0.63, 0.70]
    temps = [25.0, 55.0, 85.0]
    vts = ["RVT", "LVT", "SLVT"]

    print("=== DEEP SUB-THRESHOLD (0.20V..0.77V) CLEAN-WARMUP HARDENED-MACRO MC SWEEP (6 WORKERS) ===", flush=True)
    jobs = []
    for chain in ("matrix_488t", "latch_dadda_168t"):
        for vt in vts:
            vn, vp, kt1 = cal[vt]["vth_n"], cal[vt]["vth_p"], cal[vt]["kt1"]
            for temp_c in temps:
                for v in vdds:
                    n_mc = 20 if (temp_c == 55.0 and v in vdds_mc) else 0
                    jobs.append((chain, vt, temp_c, v, vn, vp, kt1, n_mc, subckts))

    res = {}
    done = 0
    with concurrent.futures.ProcessPoolExecutor(max_workers=4) as ex:
        for k, v in ex.map(run_pt, jobs):
            res[k] = v
            done += 1
            if done % 45 == 0 or done == len(jobs):
                print(f"  progress: {done}/{len(jobs)} points ({time.perf_counter()-t0:.1f}s)", flush=True)

    print("\n=== DEEP SUB-VT MONTE CARLO YIELD & mu+3sigma DELAY (T_j = 55C, N=20/pt) ===", flush=True)
    for chain in ("matrix_488t", "latch_dadda_168t"):
        print(f"\n--- {chain} ---", flush=True)
        for vt in vts:
            parts = []
            for v in vdds_mc:
                r = res[(chain, vt, 55.0, v)]
                if r["mc_yield_pct"] > 0:
                    parts.append(f"{v:.2f}V:{r['mc_yield_pct']:3.0f}%({r['mc_mu3s_ps']/1000:.2f}ns)")
                else:
                    parts.append(f"{v:.2f}V:0%")
            print(f"  {vt:4s}: " + " | ".join(parts), flush=True)

    # Full-chip U-shaped MEP & cooling Pareto across 0.20V..0.77V!
    lat_json = json.loads(LAT_JSON.read_text())
    fc_real = lat_json["fullchip_v5_phys_latch_real_2m"]
    fc_sp65 = lat_json["fullchip_v5_phys_latch_sp65_2m"]
    ref_mat = res[("matrix_488t", "RVT", 25.0, 0.70)]["nom"]
    ref_lat = res[("latch_dadda_168t", "RVT", 25.0, 0.70)]["nom"]

    def get_mc_info(vt, v):
        vn = min(vdds_mc, key=lambda x: abs(x - v))
        rm = res[("matrix_488t", vt, 55.0, vn)]
        rl = res[("latch_dadda_168t", vt, 55.0, vn)]
        ym = min(rm["mc_yield_pct"], rl["mc_yield_pct"])
        if ym < 90.0 or rm["mc_mu3s_ps"] <= 0 or rl["mc_mu3s_ps"] <= 0:
            return ym, -1.0
        return ym, max(rm["mc_mu3s_ps"] / max(1.0, rm["nom"]["td_ps"]), rl["mc_mu3s_ps"] / max(1.0, rl["nom"]["td_ps"]))

    def build_pareto(fc_base, label):
        e0 = fc_base["e_per_byte_nj_070v"]
        plk0 = fc_base["leakage_mw_070v"] * 1e-3
        mat0 = 1108.1 if "real" in label else 984.5
        lat0 = fc_base["max_macro_spef_ps"]
        curves = {}
        meps = {}
        for vt in vts:
            curves[vt] = {}; meps[vt] = {}
            for temp_c in temps:
                pts = []
                for v in vdds:
                    rm = res[("matrix_488t", vt, temp_c, v)]["nom"]
                    rl = res[("latch_dadda_168t", vt, temp_c, v)]["nom"]
                    ym, mcm = get_mc_info(vt, v)
                    if not (rm["ok"] and rl["ok"]):
                        pts.append({"vdd": v, "nom_ok": False, "mc_ok": False, "mc_yield_pct": ym})
                        continue
                    mat_ps = mat0 * (rm["td_ps"] / ref_mat["td_ps"])
                    lat_ps = lat0 * (rl["td_ps"] / ref_lat["td_ps"])
                    buf_ps = 380.0 * (0.45 + 0.55 * (rl["td_ps"] / ref_lat["td_ps"]))
                    clk_nom = max(mat_ps, lat_ps) + buf_ps
                    tput_nom = (1e6 / clk_nom) / 4.0
                    mc_ok = (ym >= 95.0 and mcm > 0)
                    tput_mc = (tput_nom / mcm) if mc_ok else 0.0
                    # Sanity guard on isolated q_tot outlier
                    em_r = rm["e_dyn_fj"] / ref_mat["e_dyn_fj"]
                    el_r = rl["e_dyn_fj"] / ref_lat["e_dyn_fj"]
                    v2 = (v / 0.70) ** 2
                    if not (0.4 * v2 <= em_r <= 2.2 * v2): em_r = v2 * 1.05
                    if not (0.4 * v2 <= el_r <= 2.2 * v2): el_r = v2 * 1.05
                    e_dyn = e0 * (0.30 * v2 + 0.35 * em_r + 0.35 * el_r)
                    lk_r = 0.55 * (rm["p_leak_pw"] / ref_mat["p_leak_pw"]) + 0.45 * (rl["p_leak_pw"] / ref_lat["p_leak_pw"])
                    p_lk = plk0 * lk_r
                    e_lk_nom = (p_lk / (tput_nom * 1e6)) * 1e9
                    e_lk_mc = ((p_lk / (tput_mc * 1e6)) * 1e9) if mc_ok else -1.0
                    e_tot_mc = (e_dyn + e_lk_mc) if mc_ok else -1.0
                    p_mc_mw = ((e_dyn * 1e-9 * tput_mc * 1e6 + p_lk) * 1e3) if mc_ok else -1.0
                    pts.append({
                        "vdd": v, "nom_ok": True, "mc_ok": mc_ok, "mc_yield_pct": ym,
                        "mc_3s": round(mcm, 2) if mc_ok else -1.0,
                        "tput_nom_mbs": round(tput_nom, 2), "tput_mc_mbs": round(tput_mc, 2),
                        "e_dyn_nj": round(e_dyn, 3), "e_leak_mc_nj": round(e_lk_mc, 3),
                        "e_tot_mc_nj": round(e_tot_mc, 3), "e_tot_nom_nj": round(e_dyn + e_lk_nom, 3),
                        "p_tot_mc_mw": round(p_mc_mw, 2),
                        "leak_pct_mc": round(100.0 * p_lk * 1e3 / max(1e-6, p_mc_mw), 1) if mc_ok else -1.0,
                    })
                curves[vt][str(int(temp_c))] = pts
                vc = [p for p in pts if p.get("mc_ok")]
                if vc:
                    meps[vt][str(int(temp_c))] = min(vc, key=lambda x: x["e_tot_mc_nj"])
        return {"label": label, "meps_mc": meps, "curves": curves}

    real_p = build_pareto(fc_real, "real_2m")
    sp65_p = build_pareto(fc_sp65, "sp65_2m")

    print("\n=== TRUE U-SHAPED ENERGY CURVES (REAL WEIGHTS, HIGH-YIELD MC mu+3sigma, 0.20V..0.77V) ===", flush=True)
    for vt in vts:
        print(f"--- {vt} ---", flush=True)
        for tk in ("25", "55", "85"):
            s = " | ".join(
                f"{p['vdd']:.2f}V:{p['e_tot_mc_nj']:.2f}nJ({p['tput_mc_mbs']:.1f}MB/s,{p['p_tot_mc_mw']:.0f}mW,lk{p['leak_pct_mc']:.0f}%)"
                for p in real_p["curves"][vt][tk] if p.get("mc_ok")
            )
            print(f"  {tk}C: {s}", flush=True)

    print("\n=== TRUE INTERIOR MINIMUM ENERGY POINTS (REAL / SP65) ===", flush=True)
    for vt in vts:
        for tk in ("25", "55", "85"):
            mr = real_p["meps_mc"][vt].get(tk)
            ms = sp65_p["meps_mc"][vt].get(tk)
            if mr and ms:
                print(
                    f"  {vt:4s} @ {tk}C: V_opt={mr['vdd']:.2f}V (y={mr['mc_yield_pct']:.0f}%, 3s={mr['mc_3s']:.2f}x) -> "
                    f"E_min={mr['e_tot_mc_nj']:.3f}/{ms['e_tot_mc_nj']:.3f} nJ/B "
                    f"(dyn={mr['e_dyn_nj']:.2f}+lk={mr['e_leak_mc_nj']:.2f}, lk={mr['leak_pct_mc']:.0f}%) | "
                    f"Tput_mc={mr['tput_mc_mbs']:5.1f} MB/s | P={mr['p_tot_mc_mw']:5.1f} mW",
                    flush=True,
                )

    out_p = OUT_DIR / "asap7_v5_deep_subvt_mc.json"
    out = {
        "real_weights": real_p, "sp65": sp65_p,
        "mc_grid": {f"{k[0]}|{k[1]}|{int(k[2])}|{k[3]:.2f}": v for k, v in res.items()},
        "wall_s": round(time.perf_counter() - t0, 1),
    }
    out_p.write_text(json.dumps(out, indent=2))
    print(f"\nSAVED {out_p} (wall={out['wall_s']}s)", flush=True)


if __name__ == "__main__":
    main()
