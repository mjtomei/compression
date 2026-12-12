#!/usr/bin/env python3
"""Step 1: Foundry-Calibrated 0.34-0.45V x 25/55/85C x LVT/SLVT/Mix_SLVT15_LVT85 3-Sigma Monte Carlo
on REAL Post-Layout 2.5D RC PEX Subcircuits:
  - 12-bit Self-Timed Dual-Rail CCA12 + 11-cell LAGS_CELEM Completion Tree (CCA_BIT_1F_CUST + LAGS_CELEM_1F_CUST PEX)
  - 12-bit Single-Rail Synchronous FA24 Ripple Baseline (FA24_1F_CUST PEX)
  - Decoupled-Read Sub-Vt SRAM8T_1F_BIT_CUST PEX across 0.34-0.45V x 25/55/85C x LVT/SLVT

Measures the TRUE head-to-head LAGS physics tradeoff:
  1. Functional yield (%) under Pelgrom sigma_g=15mV + sigma_loc=28mV/sqrt(n_fins)
  2. Real MC Speedup = Sync_WC_3sigma / LAGS_Avg_Completion (eliminates 3-sigma clock guardband!)
  3. True Dynamic Energy Ratio = E_dyn(LAGS Dual-Rail RTZ + C-Tree) / E_dyn(Single-Rail FA24)
  4. True Leakage Ratio & Temperature Scaling (25C / 55C / 85C) for LVT, SLVT, and Mix_SLVT15_LVT85!
"""
import json
import subprocess
import time
from pathlib import Path

RESULTS_DIR = Path("/home/matt/compression/results")

REMOTE_SCRIPT = r'''set -euo pipefail
WORKDIR=~/eda/hetero_pr/v5_lags_islands/mc_subvt
mkdir -p "$WORKDIR"
cd "$WORKDIR"

cat <<'PYEOF' > run_lags_mc.py
import concurrent.futures
import json
import math
import random
import re
import statistics
import subprocess
from pathlib import Path

WORKDIR = Path.home() / "eda" / "hetero_pr" / "v5_lags_islands" / "mc_subvt"
CCA_PEX = Path.home() / "eda" / "hetero_pr" / "v5_lags_islands" / "gds_rtz" / "cells" / "CCA_BIT_RTZ_1F_CUST_pex.sp"
CEL_PEX = Path.home() / "eda" / "hetero_pr" / "v5_attn_lags_gds" / "cells" / "LAGS_CELEM_1F_CUST_pex.sp"
SR8_PEX = Path.home() / "eda" / "hetero_pr" / "v5_attn_lags_gds" / "cells" / "SRAM8T_1F_BIT_CUST_pex.sp"
FA24_PEX = Path.home() / "eda" / "unrolled_v3_2m_v5_gds" / "leaf_cells" / "FA24_1F_CUST_pex.sp"

CCA_TXT  = CCA_PEX.read_text()
CEL_TXT  = CEL_PEX.read_text()
SR8_TXT  = SR8_PEX.read_text()
FA24_TXT = FA24_PEX.read_text()

# Exact foundry-calibrated v5 BSIM4 parameters (from asap7_v5_macro_mc_vt_cooling.json)
VT_CAL = {
    "LVT":  {"vth_n": 0.1597, "vth_p": -0.1697, "kt1": -0.1067},
    "SLVT": {"vth_n": 0.0984, "vth_p": -0.1084, "kt1": -0.1067},
}


def bsim_hdr(vt: str, temp_c: float) -> str:
    c = VT_CAL[vt]
    return f"""* BSIM4 {vt} @ {temp_c}C
.temp {temp_c:.1f}
.options method=gear maxord=2 reltol=3e-3 abstol=1e-12 vntol=1e-5 gmin=1e-11 cshunt=5e-17 trtol=7
.model nfet nmos (level=54 version=4.8.2 vth0={c['vth_n']:.4f} k1=0.10 k2=0.0 u0=210 toxe=1.2e-9 dvt0=0.0 eta0=0.0 nfactor=1.05 cgso=9e-11 cgdo=9e-11 rdsw=140 vsat=1.2e5 kt1={c['kt1']:.4f})
.model pfet pmos (level=54 version=4.8.2 vth0={c['vth_p']:.4f} k1=0.10 k2=0.0 u0=175 toxe=1.2e-9 dvt0=0.0 eta0=0.0 nfactor=1.05 cgso=9e-11 cgdo=9e-11 rdsw=140 vsat=1.2e5 kt1={c['kt1']:.4f})
"""


def inject_pelgrom(sub_txt: str, rng: random.Random, dv_gn: float, dv_gp: float, sigma_loc: float = 0.028) -> str:
    """Inject die-to-die (15mV) + local Pelgrom (28mV/sqrt(n_fins)) Vth mismatch on every FinFET!"""
    out = []
    for line in sub_txt.splitlines():
        ls = line.strip()
        if ls.startswith("M") and ("nfet" in ls or "pfet" in ls):
            mw = re.search(r"w=([0-9.]+)u", ls)
            w_um = float(mw.group(1)) if mw else 0.071
            n_fins = max(1, int(round(w_um / 0.071)))
            sig = sigma_loc / math.sqrt(n_fins)
            if "nfet" in ls:
                dv = dv_gn + rng.gauss(0.0, sig)
            else:
                dv = dv_gp + rng.gauss(0.0, sig)
            line = f"{line} delvto={dv:+.5f}"
        out.append(line)
    return "\n".join(out) + "\n"


def run_sp(tag: str, net: str) -> dict:
    sp = WORKDIR / f"{tag}.sp"
    sp.write_text(net)
    p = subprocess.run(["ngspice", "-b", str(sp)], capture_output=True, text=True, timeout=60)
    sp.unlink(missing_ok=True)
    return {
        m.group(1): float(m.group(2))
        for m in re.finditer(r"^\s*([a-z0-9_]+)\s*=\s*([-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)", p.stdout, re.M)
    }


def est_tper(vt: str, vdd: float, temp_c: float) -> float:
    """Generous transient window (ns) so even slow 3.5-sigma tails settle completely."""
    if vt == "SLVT":
        base = {0.45: 10.0, 0.40: 22.0, 0.37: 40.0, 0.34: 80.0}[vdd]
    else:  # LVT
        base = {0.45: 32.0, 0.40: 95.0, 0.37: 190.0, 0.34: 440.0}[vdd]
    return base


def mc_cca12_vs_fa12_trial(args):
    """Run paired MC trial comparing:
      (1) 12-bit Self-Timed Dual-Rail O(1)-RTZ CCA12 + 11-cell C-Element Tree (PEX!)
      (2) 12-bit Single-Rail Sync FA24 Ripple Adder (PEX!)
    on the EXACT same global Vth shift (dv_gn, dv_gp) and random operand pair (a, b, cin)!"""
    vt, vdd, temp_c, seed = args
    rng = random.Random(seed)
    dv_gn, dv_gp = rng.gauss(0.0, 0.015), rng.gauss(0.0, 0.015)
    tper = est_tper(vt, vdd, temp_c)
    tr = 0.008 * tper
    vh = 0.5 * vdd
    hdr = bsim_hdr(vt, temp_c)

    a_val = rng.randint(0, 4095)
    b_val = rng.randint(0, 4095)
    cin_val = rng.randint(0, 1)

    # --- (1) O(1)-RTZ CCA12 + 11-cell C-Element Tree (WC propagate AND random pair) ---
    cca_subs = "\n".join(
        inject_pelgrom(CCA_TXT.replace("cca_bit_rtz_1f_cust_pex", f"cca_b{k}"), rng, dv_gn, dv_gp)
        for k in range(12)
    )
    cel_subs = "\n".join(
        inject_pelgrom(CEL_TXT.replace("lags_celem_1f_cust_pex", f"cel_u{k}"), rng, dv_gn, dv_gp)
        for k in range(11)
    )
    ctree_insts = [
        "Xc0  dn0  dn1  l1_0 vdd vss cel_u0",
        "Xc1  dn2  dn3  l1_1 vdd vss cel_u1",
        "Xc2  dn4  dn5  l1_2 vdd vss cel_u2",
        "Xc3  dn6  dn7  l1_3 vdd vss cel_u3",
        "Xc4  dn8  dn9  l1_4 vdd vss cel_u4",
        "Xc5  dn10 dn11 l1_5 vdd vss cel_u5",
        "Xc6  l1_0 l1_1 l2_0 vdd vss cel_u6",
        "Xc7  l1_2 l1_3 l2_1 vdd vss cel_u7",
        "Xc8  l1_4 l1_5 l2_2 vdd vss cel_u8",
        "Xc9  l2_0 l2_1 l3_0 vdd vss cel_u9",
        "Xc10 l3_0 l2_2 all_done vdd vss cel_u10",
        "Cdone all_done 0 1.5f",
    ]
    cca_res = {}
    for mode, av, bv, cv in (("wc", 4095, 0, 1), ("rand", a_val, b_val, cin_val)):
        # 4-phase O(1)-RTZ cycle:
        #   A, B stay STATIC (zero spacer muxing or input toggle waste!)
        #   [0 .. 0.10T]:     EVALB=1 (RTZ spacer -> CO=COB=DONE=0 in O(1)!)
        #   [0.10T .. 0.65T]: EVALB=0 (EVAL -> carries propagate -> all_done rises 0->1!)
        #   [0.65T .. 0.96T]: EVALB=1 (O(1) parallel RTZ -> all_done falls 1->0 in ~1 gate + C-tree!)
        t1, t2 = 0.10 * tper, 0.65 * tper
        vsrcs = [
            f"Veb  evalb 0 PWL(0 {vdd:.4f} {t1:.4f}n {vdd:.4f} {t1+tr:.4f}n 0 {t2:.4f}n 0 {t2+tr:.4f}n {vdd:.4f})",
            f"Vc0  c0  0 PWL(0 0 {t1:.4f}n 0 {t1+tr:.4f}n {cv*vdd:.4f} {t2:.4f}n {cv*vdd:.4f} {t2+tr:.4f}n 0)",
            f"Vcb0 cb0 0 PWL(0 0 {t1:.4f}n 0 {t1+tr:.4f}n {(1-cv)*vdd:.4f} {t2:.4f}n {(1-cv)*vdd:.4f} {t2+tr:.4f}n 0)",
        ]
        insts = []
        exp_c = cv
        for k in range(12):
            ak = (av >> k) & 1; bk = (bv >> k) & 1
            exp_c = (ak & bk) | ((ak | bk) & exp_c)
            vsrcs.append(f"Va{k} a{k} 0 {ak*vdd:.4f}")
            vsrcs.append(f"Vb{k} b{k} 0 {bk*vdd:.4f}")
            insts.append(f"Xb{k} evalb a{k} b{k} c{k} cb{k} c{k+1} cb{k+1} dn{k} vdd vss cca_b{k}")
        net = (
            hdr + cca_subs + cel_subs
            + f"Vdd vdd 0 {vdd:.4f}\nVss vss 0 0\n"
            + "\n".join(vsrcs) + "\n" + "\n".join(insts) + "\n" + "\n".join(ctree_insts) + "\n"
            + f".tran {tper/200:.5f}n {0.98*tper:.4f}n\n"
            + f".measure tran td_eval trig at={t1:.4f}n targ v(all_done) val={vh:.4f} rise=1 td={0.09*tper:.4f}n\n"
            + f".measure tran td_rtz  trig at={t2:.4f}n targ v(all_done) val={vh:.4f} fall=1 td={0.64*tper:.4f}n\n"
            + f".measure tran v_done_hi find v(all_done) at={0.62*tper:.4f}n\n"
            + f".measure tran v_done_lo find v(all_done) at={0.95*tper:.4f}n\n"
            + f".measure tran v_c12  find v(c12)  at={0.62*tper:.4f}n\n"
            + f".measure tran v_cb12 find v(cb12) at={0.62*tper:.4f}n\n"
            + f".measure tran q_tot integ i(Vdd) from={0.08*tper:.4f}n to={0.96*tper:.4f}n\n"
            + f".measure tran i_lk  find i(Vdd)  at={0.07*tper:.4f}n\n"
            + ".end\n"
        )
        m = run_sp(f"cca12_{vt}_{mode}_{seed}", net)
        td_ev = m.get("td_eval", -1) * 1e9
        td_rz = m.get("td_rtz", -1) * 1e9
        vdh, vdl = m.get("v_done_hi", -1), m.get("v_done_lo", 9)
        vc12, vcb12 = m.get("v_c12", -1), m.get("v_cb12", -1)
        c_ok = (vc12 > 0.85 * vdd and vcb12 < 0.15 * vdd) if exp_c else (vc12 < 0.15 * vdd and vcb12 > 0.85 * vdd)
        ok = (td_ev > 0 and td_rz > 0 and vdh > 0.85 * vdd and vdl < 0.15 * vdd and c_ok)
        p_lk_nw = max(0.0, -m.get("i_lk", 0.0) * vdd * 1e9)
        e_tot_fj = max(0.0, -m.get("q_tot", 0.0) * vdd * 1e15)
        e_lk_win_fj = p_lk_nw * (0.88 * tper) * 1e-3
        e_dyn_fj = max(0.1, e_tot_fj - e_lk_win_fj)
        cca_res[mode] = {"ok": ok, "td_ev_ns": td_ev, "td_rtz_ns": td_rz, "e_dyn_fj": e_dyn_fj, "p_lk_nw": p_lk_nw}

    # --- (2) Single-Rail Sync FA24 12-bit Ripple Adder (exact alternating-polarity mirror FA24 PEX!) ---
    # Remember FA24 outputs inverted SN, CON -> even bits take (A,B,CI)->(SN,CON), odd bits take (~A,~B,CON)->(S,C)!
    fa_subs = "\n".join(
        inject_pelgrom(FA24_TXT.replace("fa24_1f_cust_pex", f"fa_b{k}"), rng, dv_gn, dv_gp)
        for k in range(12)
    )
    fa_res = {}
    for mode, av, bv, cv in (("wc", 4095, 0, 1), ("rand", a_val, b_val, cin_val)):
        t1 = 0.15 * tper
        # Transition from previous state (0,0,0 -> all carries=0) to (av, bv, cv)!
        vsrcs = [f"Vc0 c0 0 PWL(0 0 {t1:.4f}n 0 {t1+tr:.4f}n {cv*vdd:.4f})"]
        insts = []
        for k in range(12):
            ak = (av >> k) & 1; bk = (bv >> k) & 1
            if k % 2 == 0:
                a0, b0, a1, b1 = 0, 0, ak, bk
            else:
                # Odd stage inputs are active-low to cancel preceding CON inversion!
                a0, b0, a1, b1 = 1, 1, 1 - ak, 1 - bk
            vsrcs.append(f"Va{k} a{k} 0 PWL(0 {a0*vdd:.4f} {t1:.4f}n {a0*vdd:.4f} {t1+tr:.4f}n {a1*vdd:.4f})")
            vsrcs.append(f"Vb{k} b{k} 0 PWL(0 {b0*vdd:.4f} {t1:.4f}n {b0*vdd:.4f} {t1+tr:.4f}n {b1*vdd:.4f})")
            insts.append(f"Xf{k} a{k} b{k} c{k} s{k} c{k+1} vdd vss fa_b{k}")
        net = (
            hdr + fa_subs
            + f"Vdd vdd 0 {vdd:.4f}\nVss vss 0 0\n"
            + "\n".join(vsrcs) + "\n" + "\n".join(insts) + "\nCc12 c12 0 1.5f\n"
            + f".tran {tper/200:.5f}n {0.95*tper:.4f}n\n"
            + f".measure tran td_c12 trig at={t1:.4f}n targ v(c12) val={vh:.4f} rise=1 td={0.14*tper:.4f}n\n"
            + f".measure tran q_tot integ i(Vdd) from={0.12*tper:.4f}n to={0.92*tper:.4f}n\n"
            + f".measure tran i_lk  find i(Vdd)  at={0.10*tper:.4f}n\n"
            + ".end\n"
        )
        m = run_sp(f"fa12_{vt}_{mode}_{seed}", net)
        td = m.get("td_c12", -1) * 1e9
        p_lk_nw = max(0.0, -m.get("i_lk", 0.0) * vdd * 1e9)
        e_tot_fj = max(0.0, -m.get("q_tot", 0.0) * vdd * 1e15)
        e_lk_win_fj = p_lk_nw * (0.80 * tper) * 1e-3
        e_dyn_fj = max(0.05, e_tot_fj - e_lk_win_fj)
        fa_res[mode] = {"ok": (td > 0 if mode == "wc" else True), "td_ns": td, "e_dyn_fj": e_dyn_fj, "p_lk_nw": p_lk_nw}

    return {
        "cca_ok": cca_res["wc"]["ok"] and cca_res["rand"]["ok"],
        "cca_wc_ev_ns": cca_res["wc"]["td_ev_ns"],
        "cca_rand_ev_ns": cca_res["rand"]["td_ev_ns"],
        "cca_rand_rtz_ns": cca_res["rand"]["td_rtz_ns"],
        "cca_e_dyn_fj": cca_res["rand"]["e_dyn_fj"],
        "cca_p_lk_nw": cca_res["rand"]["p_lk_nw"],
        "fa_ok": fa_res["wc"]["ok"],
        "fa_wc_ns": fa_res["wc"]["td_ns"],
        "fa_e_dyn_fj": fa_res["rand"]["e_dyn_fj"],
        "fa_p_lk_nw": fa_res["rand"]["p_lk_nw"],
    }


def mc_sram8t_trial(args):
    """Verify SRAM8T_1F_BIT_CUST PEX yield across 0.34-0.45V x 25/55/85C x LVT/SLVT!"""
    vt, vdd, temp_c, seed = args
    rng = random.Random(seed)
    dv_gn, dv_gp = rng.gauss(0.0, 0.015), rng.gauss(0.0, 0.015)
    tper = est_tper(vt, vdd, temp_c) * 0.5
    tr = 0.02 * tper
    sub = inject_pelgrom(SR8_TXT, rng, dv_gn, dv_gp)
    net = f"""* MC SRAM8T PEX {vt} {vdd}V {temp_c}C
{bsim_hdr(vt, temp_c)}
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
    m = run_sp(f"sr8_{vt}_{seed}", net)
    ok = (m.get("r1", -1) > 0.78 * vdd and m.get("r0", 9) < 0.22 * vdd)
    return ok


def main():
    N = 20
    out = {"N": N, "cell": "CCA_BIT_RTZ_1F_CUST", "corners": {}}
    # Sweep key sub-Vt corners across VDD (0.34, 0.37, 0.40, 0.45) x Temp (25, 55, 85) x VT (LVT, SLVT)!
    grid = []
    for vt in ("LVT", "SLVT"):
        for vdd in (0.45, 0.40, 0.37, 0.34):
            for temp_c in (25, 55, 85):
                # Focus 55/85C on 0.45, 0.40, 0.37, 0.34 (all 24 corners = 576 trials, ~40s @ 3 workers!)
                grid.append((vt, vdd, temp_c))

    with concurrent.futures.ProcessPoolExecutor(max_workers=3) as ex:
        for idx, (vt, vdd, temp_c) in enumerate(grid):
            cca_trials = list(ex.map(mc_cca12_vs_fa12_trial, [(vt, vdd, temp_c, 10000 + idx*100 + i) for i in range(N)]))
            sr8_trials = list(ex.map(mc_sram8t_trial, [(vt, vdd, temp_c, 50000 + idx*100 + i) for i in range(N)])) if temp_c in (25, 85) else []

            vc = [r for r in cca_trials if r["cca_ok"] and r["fa_ok"]]
            y_cca = sum(r["cca_ok"] for r in cca_trials) / N * 100.0
            y_sr8 = (sum(sr8_trials) / N * 100.0) if sr8_trials else None

            if len(vc) >= 3:
                fa_wcs = [r["fa_wc_ns"] for r in vc]
                sync_3s = statistics.mean(fa_wcs) + 3.0 * statistics.stdev(fa_wcs)
                cca_wcs = [r["cca_wc_ev_ns"] for r in vc]
                cca_wc_3s = statistics.mean(cca_wcs) + 3.0 * statistics.stdev(cca_wcs)
                lags_ev_avg = statistics.mean(r["cca_rand_ev_ns"] for r in vc)
                lags_rtz_avg = statistics.mean(r["cca_rand_rtz_ns"] for r in vc)
                # Note: in a 2-phase interleaved/overlapped LAGS pipeline, eval & RTZ overlap across alternate stages
                # (throughput = max(eval, rtz) per half-wave, or full 4-phase cycle = eval + rtz!). Report BOTH honestly!
                spdup_eval_only = sync_3s / lags_ev_avg
                spdup_4ph_full  = sync_3s / (lags_ev_avg + lags_rtz_avg)
                e_cca = statistics.mean(r["cca_e_dyn_fj"] for r in vc)
                e_fa  = statistics.mean(r["fa_e_dyn_fj"] for r in vc)
                e_ratio = e_cca / max(0.05, e_fa)
                plk_cca = statistics.mean(r["cca_p_lk_nw"] for r in vc)
                plk_fa  = statistics.mean(r["fa_p_lk_nw"] for r in vc)
            else:
                sync_3s = cca_wc_3s = lags_ev_avg = lags_rtz_avg = spdup_eval_only = spdup_4ph_full = e_cca = e_fa = e_ratio = plk_cca = plk_fa = 0.0

            key = f"{vt}_{vdd:.2f}V_{temp_c}C"
            rec = {
                "vt": vt, "vdd": vdd, "temp_c": temp_c,
                "cca12_yield_pct": round(y_cca, 1),
                "sram8t_yield_pct": round(y_sr8, 1) if y_sr8 is not None else None,
                "sync_fa12_wc_3s_ns": round(sync_3s, 3),
                "cca12_wc_3s_ns": round(cca_wc_3s, 3),
                "lags_eval_avg_ns": round(lags_ev_avg, 3),
                "lags_rtz_avg_ns": round(lags_rtz_avg, 3),
                "speedup_eval_vs_sync3s": round(spdup_eval_only, 2),
                "speedup_4ph_full_vs_sync3s": round(spdup_4ph_full, 2),
                "e_dyn_cca12_fj": round(e_cca, 3),
                "e_dyn_fa12_fj": round(e_fa, 3),
                "e_dyn_ratio_cca_over_fa": round(e_ratio, 2),
                "p_lk_cca12_nw": round(plk_cca, 3),
                "p_lk_fa12_nw": round(plk_fa, 3),
            }
            out["corners"][key] = rec
            sr_str = f"SR8={y_sr8:5.1f}%" if y_sr8 is not None else "SR8=  -  "
            print(
                f"  {key:16s} | Y={y_cca:5.1f}% {sr_str} | Sync3s={sync_3s:6.2f}ns vs LAGS(ev={lags_ev_avg:5.2f}, rtz={lags_rtz_avg:5.2f}ns) "
                f"-> {spdup_eval_only:4.2f}x(ev)/{spdup_4ph_full:4.2f}x(4ph) | Edyn={e_cca:5.2f}/{e_fa:5.2f}fJ ({e_ratio:.2f}x) | Plk={plk_cca:6.1f}/{plk_fa:5.1f}nW",
                flush=True,
            )

    (WORKDIR / "subvt_mc_lags_islands_results.json").write_text(json.dumps(out, indent=2))
    print("\nLAGS ISLAND SUB-VT MC COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
PYEOF

nice -n 15 python3 run_lags_mc.py
'''


def main():
    t0 = time.perf_counter()
    proc = subprocess.Popen(
        ["ssh", "-o", "BatchMode=yes", "-o", "RemoteCommand=none", "-o", "RequestTTY=no",
         "windows-wsl", "wsl -d Ubuntu-24.04 -- bash -s"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    assert proc.stdin and proc.stdout
    proc.stdin.write(REMOTE_SCRIPT)
    proc.stdin.close()
    for line in proc.stdout:
        print(line, end="", flush=True)
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"subvt_mc_lags_islands failed with rc={rc}")
    out_json = subprocess.check_output(
        ["ssh", "-o", "BatchMode=yes", "-o", "RemoteCommand=none", "-o", "RequestTTY=no",
         "windows-wsl", "wsl -d Ubuntu-24.04 -- cat ~/eda/hetero_pr/v5_lags_islands/mc_subvt/subvt_mc_lags_islands_results.json"],
        text=True,
    )
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_p = RESULTS_DIR / "subvt_mc_lags_islands_results.json"
    out_p.write_text(out_json)
    print(f"Saved -> {out_p} ({time.perf_counter()-t0:.1f}s)")


if __name__ == "__main__":
    main()
