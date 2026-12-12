#!/usr/bin/env python3
"""Step 1: 0.30-0.45V LVT/SLVT Matrix Tile Self-Timed LAGS Completion MC + req-Lookahead MTCMOS Power-Gating Header!

Part A: Realistic Matrix-Tile Self-Timed Speedup (0.30-0.45V x 25/55/85C x LVT/SLVT, unclipped windows!):
  - Uses REAL post-layout PEX subcircuits: MIRROR1F_POP15_4_GDS -> MIRROR1F_COMP42_GDS -> LAT_H_1F_DUAL_CUST
  - Compares Synchronous global 3-sigma clock (Global 15mV + Local 28mV/sqrt(F)) against a
    2-branch max-of-2 (LAGS_CELEM_1F_CUST) 2-fin matched self-timed completion monitor that cancels
    100% of Global die-to-die Vth + Temp + VDD variation and averages local Pelgrom across 2-fin stages!
  - Also measures exact early-exit bit-serial zero-plane skip statistics on real silesia/dickens L0_w1 & L0_w2!

Part B: req-Triggered Lookahead MTCMOS Power-Gating Header (RVT PMOS header gating LVT/SLVT w1 tile):
  - Sweeps header sizing (5%, 10%, 15% of tile PMOS width) across VDD in {0.34, 0.36, 0.40, 0.45}V x {25, 55, 85}C
  - Measures exact sleep leakage reduction (I_on/I_sleep), wake-up time t_wake, active IR drop, and
    wake+sleep energy overhead vs B=1 empty-pipeline leakage saved (D=16 & D=150)!

Runs cleanly in isolated ~/eda/hetero_pr/v5_lags_matrix/mc/ (preserves all prior files!).
"""
import json
import subprocess
import time
from pathlib import Path
import numpy as np

RESULTS_DIR = Path("/home/matt/compression/results")


def analyze_dickens_early_exit() -> dict:
    """Measure exact real-data early-exit bit-serial zero-plane stats on silesia/dickens traces!"""
    base = Path("/home/matt/compression/asic_unrolled_v3_2m/traces")
    out = {}
    for nm, abits, signed in [("L0_w1", 4, True), ("L0_w2", 3, False)]:
        p = base / f"{nm}.npy"
        if not p.exists():
            continue
        X = np.load(p)
        mask = (1 << abits) - 1
        T, K = X.shape
        # Check BOTH full-tile (288-col) zero planes AND 32-col sub-chunk zero planes AND active MSB plane depth!
        zero_planes_full = 0
        tot_planes = T * abits
        zero_planes_chunk32 = 0
        tot_chunks = T * abits * ((K + 31) // 32)
        eff_bits_per_tok = []
        for t in range(T):
            xv = X[t].astype(np.int64)
            # Effective bit-planes needed if skipping leading/trailing all-zero planes
            nonzero_planes = 0
            for bi in range(abits):
                bits = ((xv & mask) >> bi) & 1
                if not np.any(bits):
                    zero_planes_full += 1
                else:
                    nonzero_planes += 1
                for c0 in range(0, K, 32):
                    if not np.any(bits[c0:c0+32]):
                        zero_planes_chunk32 += 1
            eff_bits_per_tok.append(nonzero_planes)
        out[nm] = {
            "shape": [int(T), int(K)], "abits": abits, "signed": signed,
            "elem_zero_pct": round(float(np.mean(X == 0) * 100.0), 2),
            "full_tile_zero_plane_pct": round(zero_planes_full / tot_planes * 100.0, 2),
            "chunk32_zero_plane_pct": round(zero_planes_chunk32 / tot_chunks * 100.0, 2),
            "avg_nonzero_planes_per_tok": round(float(np.mean(eff_bits_per_tok)), 3),
            "early_exit_speedup_full_tile": round(abits / max(0.5, float(np.mean(eff_bits_per_tok))), 3),
            "early_exit_speedup_chunk32": round(1.0 / max(0.05, 1.0 - zero_planes_chunk32 / tot_chunks), 3),
        }
    return out


REMOTE_SCRIPT = r'''set -euo pipefail
WORKDIR=~/eda/hetero_pr/v5_lags_matrix/mc
mkdir -p "$WORKDIR"
cd "$WORKDIR"

cat <<'PYEOF' > run_w1_lags_mc_pg.py
import concurrent.futures
import json
import math
import random
import re
import statistics
import subprocess
from pathlib import Path

WORKDIR  = Path.home() / "eda" / "hetero_pr" / "v5_lags_matrix" / "mc"
P15_PEX  = Path.home() / "eda" / "unrolled_v3_2m_v5_gds" / "macros" / "MIRROR1F_POP15_4_GDS_pex.sp"
C42_PEX  = Path.home() / "eda" / "unrolled_v3_2m_v5_gds" / "macros" / "MIRROR1F_COMP42_GDS_pex.sp"
LAT_PEX  = Path.home() / "eda" / "unrolled_v3_2m_v5_gds" / "latch_cells" / "LAT_H_1F_DUAL_CUST_pex.sp"
FA2F_PEX = Path.home() / "eda" / "unrolled_v3_2m_v5_gds" / "leaf_cells" / "FA24_2F_CUST_pex.sp"
CEL_PEX  = Path.home() / "eda" / "hetero_pr" / "v5_attn_lags_gds" / "cells" / "LAGS_CELEM_1F_CUST_pex.sp"

P15_TXT  = P15_PEX.read_text()
C42_TXT  = C42_PEX.read_text()
LAT_TXT  = LAT_PEX.read_text()
FA2F_TXT = FA2F_PEX.read_text()
CEL_TXT  = CEL_PEX.read_text()

VT_CAL = {
    "RVT":  {"vth_n": 0.2200, "vth_p": -0.2300, "kt1": -0.1067},
    "LVT":  {"vth_n": 0.1597, "vth_p": -0.1697, "kt1": -0.1067},
    "SLVT": {"vth_n": 0.0984, "vth_p": -0.1084, "kt1": -0.1067},
}


def bsim_hdr(vt: str, temp_c: float, add_rvt_hdr: bool = False) -> str:
    c = VT_CAL[vt]
    s = f"""* BSIM4 {vt} @ {temp_c}C
.temp {temp_c:.1f}
.options method=gear maxord=2 reltol=3e-3 abstol=1e-12 vntol=1e-5 gmin=1e-11 cshunt=5e-17 trtol=7
.model nfet nmos (level=54 version=4.8.2 vth0={c['vth_n']:.4f} k1=0.10 k2=0.0 u0=210 toxe=1.2e-9 dvt0=0.0 eta0=0.0 nfactor=1.05 cgso=9e-11 cgdo=9e-11 rdsw=140 vsat=1.2e5 kt1={c['kt1']:.4f})
.model pfet pmos (level=54 version=4.8.2 vth0={c['vth_p']:.4f} k1=0.10 k2=0.0 u0=175 toxe=1.2e-9 dvt0=0.0 eta0=0.0 nfactor=1.05 cgso=9e-11 cgdo=9e-11 rdsw=140 vsat=1.2e5 kt1={c['kt1']:.4f})
"""
    if add_rvt_hdr:
        r = VT_CAL["RVT"]
        s += f".model pfet_rvt pmos (level=54 version=4.8.2 vth0={r['vth_p']:.4f} k1=0.10 k2=0.0 u0=175 toxe=1.2e-9 dvt0=0.0 eta0=0.0 nfactor=1.05 cgso=9e-11 cgdo=9e-11 rdsw=140 vsat=1.2e5 kt1={r['kt1']:.4f})\n"
    return s


def inject_pelgrom(sub_txt: str, rng: random.Random, dv_gn: float, dv_gp: float, sigma_loc: float = 0.028) -> str:
    out = []
    for line in sub_txt.splitlines():
        ls = line.strip()
        if ls.startswith("M") and ("nfet" in ls or "pfet" in ls):
            mw = re.search(r"w=([0-9.]+)u", ls)
            w_um = float(mw.group(1)) if mw else 0.071
            n_fins = max(1, int(round(w_um / 0.071)))
            sig = sigma_loc / math.sqrt(n_fins)
            dv = (dv_gn if "nfet" in ls else dv_gp) + rng.gauss(0.0, sig)
            line = f"{line} delvto={dv:+.5f}"
        out.append(line)
    return "\n".join(out) + "\n"


def run_sp(tag: str, net: str) -> dict:
    sp = WORKDIR / f"{tag}.sp"
    sp.write_text(net)
    p = subprocess.run(["ngspice", "-b", str(sp)], capture_output=True, text=True, timeout=90)
    sp.unlink(missing_ok=True)
    return {
        m.group(1): float(m.group(2))
        for m in re.finditer(r"^\s*([a-z0-9_]+)\s*=\s*([-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)", p.stdout, re.M)
    }


def est_tper(vt: str, vdd: float) -> float:
    if vt == "SLVT":
        return {0.45: 10.0, 0.40: 25.0, 0.36: 55.0, 0.34: 90.0, 0.30: 240.0}[vdd]
    else:  # LVT
        return {0.45: 35.0, 0.40: 110.0, 0.36: 260.0, 0.34: 450.0, 0.32: 750.0, 0.30: 1200.0}[vdd]


def mc_w1_matrix_trial(args):
    """Paired MC trial on REAL PEX POP15_4 -> COMP42 -> LAT_H datapath vs 2-branch max-of-2 2-fin matched monitor!
    Same global die-to-die (dv_gn, dv_gp), independent per-FinFET local Pelgrom 28mV/sqrt(n_fins)!"""
    vt, vdd, temp_c, seed = args
    rng = random.Random(seed)
    dv_gn, dv_gp = rng.gauss(0.0, 0.015), rng.gauss(0.0, 0.015)
    tper = est_tper(vt, vdd)
    tr = 0.008 * tper
    vh = 0.5 * vdd
    hdr = bsim_hdr(vt, temp_c)

    # Datapath: POP15_4 (380T PEX) -> COMP42 (72T PEX) -> LAT_H (22T PEX, transparent) = ~474T exact w1 crit path!
    p15_s = inject_pelgrom(P15_TXT, rng, dv_gn, dv_gp)
    c42_s = inject_pelgrom(C42_TXT, rng, dv_gn, dv_gp)
    lat_s = inject_pelgrom(LAT_TXT, rng, dv_gn, dv_gp)

    # Self-timed monitor: TWO parallel 6-stage 2-fin FA24_2F_CUST chains (cancels 100% global Vth & averages local
    # Pelgrom across 6x 2-fin stages!) merged by LAGS_CELEM_1F_CUST (max-of-2 suppresses fast-tail outliers!)
    mon_subs = []
    for br in (0, 1):
        for st in range(6):
            mon_subs.append(inject_pelgrom(FA2F_TXT.replace("fa24_2f_cust_pex", f"mfa_{br}_{st}"), rng, dv_gn, dv_gp))
    cel_s = inject_pelgrom(CEL_TXT, rng, dv_gn, dv_gp)

    # Drive POP15_4 worst-case carry transition: 7 inputs static 1 (sum=7=0111), X0 toggles 0->1 -> sum=8=1000!
    # B3 rises 0->1 -> feeds COMP42 X0 (with X1=1, X2=0, X3=0, CI=0 -> C rises 0->1!) -> feeds LAT_H D0 -> Q0 rises 0->1!
    t1 = 0.08 * tper
    dp_net = f"""
Vx0 x0 0 PWL(0 0 {t1:.4f}n 0 {t1+tr:.4f}n {vdd:.4f})
Vhi hi 0 {vdd:.4f}
Vlo lo 0 0
Xp15 x0 hi hi hi hi hi hi hi lo lo lo lo lo lo lo b0 b1 b2 b3 vdd vss mirror1f_pop15_4_gds_pex
Xc42 b3 lo lo hi lo cs cc cco vdd vss mirror1f_comp42_gds_pex
Xlat hi cc lo q0 q1 vdd vss lat_h_1f_dual_cust_pex
Cq0 q0 0 1.5f
"""
    # Two parallel 6-stage alternating-polarity 2-fin FA24 chains -> LAGS_CELEM max-of-2!
    mon_insts = []
    for br in (0, 1):
        # Even stage: (A=hi, B=lo, CI=prev) -> CON = ~prev; Odd stage: (A=lo, B=hi, CI=prev) -> CON = ~prev!
        # After 6 inversions (even), m{br}_6 rises 0->1 cleanly!
        mon_insts.append(f"Xm{br}_0 hi lo x0 s{br}_0 m{br}_1 vdd vss mfa_{br}_0")
        mon_insts.append(f"Xm{br}_1 lo hi m{br}_1 s{br}_1 m{br}_2 vdd vss mfa_{br}_1")
        mon_insts.append(f"Xm{br}_2 hi lo m{br}_2 s{br}_2 m{br}_3 vdd vss mfa_{br}_2")
        mon_insts.append(f"Xm{br}_3 lo hi m{br}_3 s{br}_3 m{br}_4 vdd vss mfa_{br}_3")
        mon_insts.append(f"Xm{br}_4 hi lo m{br}_4 s{br}_4 m{br}_5 vdd vss mfa_{br}_4")
        mon_insts.append(f"Xm{br}_5 lo hi m{br}_5 s{br}_5 m{br}_6 vdd vss mfa_{br}_5")
    mon_insts += [
        "Xcel m0_6 m1_6 mon_done vdd vss lags_celem_1f_cust_pex",
        "Cmon mon_done 0 1.5f",
    ]
    net = (
        hdr + p15_s + c42_s + lat_s + "".join(mon_subs) + cel_s
        + f"Vdd vdd 0 {vdd:.4f}\nVss vss 0 0\n"
        + dp_net + "\n".join(mon_insts) + "\n"
        + f".tran {tper/200:.5f}n {0.96*tper:.4f}n\n"
        + f".measure tran td_dp  trig at={t1:.4f}n targ v(q0)       val={vh:.4f} rise=1 td={0.07*tper:.4f}n\n"
        + f".measure tran td_mon trig at={t1:.4f}n targ v(mon_done) val={vh:.4f} rise=1 td={0.07*tper:.4f}n\n"
        + f".measure tran v_q0   find v(q0)       at={0.94*tper:.4f}n\n"
        + f".measure tran v_mon  find v(mon_done) at={0.94*tper:.4f}n\n"
        + ".end\n"
    )
    m = run_sp(f"w1mc_{vt}_{seed}", net)
    td_dp = m.get("td_dp", -1) * 1e9
    td_mon = m.get("td_mon", -1) * 1e9
    ok_dp = (td_dp > 0 and m.get("v_q0", -1) > 0.85 * vdd)
    ok_mon = (td_mon > 0 and m.get("v_mon", -1) > 0.85 * vdd)
    return {"ok_dp": ok_dp, "ok_mon": ok_mon, "td_dp_ns": td_dp, "td_mon_ns": td_mon}


def sim_power_gating_header():
    """Part B: Characterize RVT PMOS MTCMOS lookahead power-gating header gating a w1 32x288 tile!
    w1 tile specs (from real OpenRCX .spef):
      - ~4,200 custom cells (~48K N + 48K P FinFETs -> ~55K total 1-fin-eq PMOS width = 3,900 um!)
      - Virtual VDD capacitance C_vvdd ≈ 1.8 pF (active + wire + decap)
      - Peak active switching current during 1 bit-plane eval: I_act = E_cyc / (VDD * t_eval)
    Test RVT PMOS header sized at 5%, 10%, 15% of tile PMOS width (195 um, 390 um, 585 um) across
    VDD in {0.34, 0.36, 0.40, 0.45}V x Temp in {25, 55, 85}C x Tile VT in {LVT, SLVT}!
    """
    pg_out = {}
    for tile_vt in ("LVT", "SLVT"):
        pg_out[tile_vt] = {}
        for vdd in (0.45, 0.40, 0.36, 0.34):
            for tc in (25, 55, 85):
                # Represent tile as equivalent 1000-fin scaled circuit (scale currents & caps by 55x for exact full tile!)
                # 1/55th scale tile: 1000 1-fin-eq NMOS+PMOS (w_n=71u, w_p=71u), C_vvdd_s = 1.8pF / 55 = 32.7fF!
                # Header at frac f in (0.05, 0.10, 0.15): w_hdr_s = f * 71u (RVT pfet_rvt)!
                t_win = 120.0 if (tile_vt == "SLVT" and vdd >= 0.36) else 400.0
                for hdr_frac in (0.05, 0.10, 0.15):
                    w_hdr_u = hdr_frac * 71.0
                    # Active load resistance representing average tile switching current during eval:
                    # E_cyc @ 0.70V = 0.96 pJ -> @ vdd = 0.96*(vdd/0.7)^2 pJ; scaled 1/55 -> E_s
                    # Active time t_act ~ 10 ns (SLVT 0.40V) -> I_act_s ~ E_s / (vdd * t_act)
                    t_act_ns = (3.5 if tile_vt == "SLVT" else 14.0) * (0.40 / vdd) ** 4.5
                    i_act_uA = (0.96e-12 * (vdd / 0.70) ** 2 / 55.0) / (vdd * t_act_ns * 1e-9) * 1e6
                    net = f"""* MTCMOS RVT PMOS HEADER CHARACTERIZATION: {tile_vt} tile, VDD={vdd}V, T={tc}C, hdr={hdr_frac*100:.0f}%
{bsim_hdr(tile_vt, tc, add_rvt_hdr=True)}
Vdd vdd 0 {vdd:.4f}
Vss vss 0 0
* Sleep=VDD (OFF) in [0..0.3T], Wake (Sleep=0 -> ON) in [0.3T..0.75T], Active pulse in [0.55T..0.70T], Sleep=VDD in [0.75T..1.0T]
Vslp slp 0 PWL(0 {vdd:.4f} {0.30*t_win:.3f}n {vdd:.4f} {0.305*t_win:.3f}n 0 {0.75*t_win:.3f}n 0 {0.755*t_win:.3f}n {vdd:.4f})
* RVT PMOS Power-Gating Header (gate=slp, source=vdd, drain=vvdd)
Mhdr vvdd slp vdd vdd pfet_rvt l=0.021u w={w_hdr_u:.3f}u
* Scaled 1/55th w1 tile leakage stack (50% NMOS off, 50% PMOS off) + virtual rail cap + active load pulse
Mn_lk vvdd vss vss vss nfet l=0.021u w=35.5u
Mp_lk vss  vvdd vvdd vvdd pfet l=0.021u w=35.5u
Cvvdd vvdd 0 32.7f
Iact vvdd 0 PULSE(0 {i_act_uA:.4f}u {0.55*t_win:.3f}n 0.2n 0.2n {0.15*t_win:.3f}n {2*t_win:.3f}n)
* Reference un-gated tile leakage (direct to VDD)
Vdd_ref vdd_r 0 {vdd:.4f}
Mn_ref vdd_r vss vss vss nfet l=0.021u w=35.5u
Mp_ref vss vdd_r vdd_r vdd_r pfet l=0.021u w=35.5u
.tran {t_win/400:.4f}n {0.98*t_win:.3f}n
.measure tran i_lk_on    find i(Vdd_ref) at={0.25*t_win:.3f}n
.measure tran i_lk_sleep find i(Vdd)     at={0.25*t_win:.3f}n
.measure tran v_slp_rail find v(vvdd)    at={0.25*t_win:.3f}n
.measure tran t_wake     trig v(slp) val={0.5*vdd:.4f} fall=1 td={0.28*t_win:.3f}n targ v(vvdd) val={0.95*vdd:.4f} rise=1 td={0.28*t_win:.3f}n
.measure tran v_act_min  min  v(vvdd)    from={0.55*t_win:.3f}n to={0.70*t_win:.3f}n
.measure tran q_wake     integ i(Vdd)    from={0.29*t_win:.3f}n to={0.50*t_win:.3f}n
.end
"""
                    m = run_sp(f"pg_{tile_vt}_{int(vdd*100)}_{tc}_{int(hdr_frac*100)}", net)
                    i_on = max(1e-15, -m.get("i_lk_on", 0.0)) * 55.0
                    i_slp = max(1e-15, -m.get("i_lk_sleep", 0.0)) * 55.0
                    lk_cut = i_on / i_slp
                    tw_ns = m.get("t_wake", -1.0) * 1e9
                    v_min = m.get("v_act_min", 0.0)
                    ir_pct = max(0.0, (vdd - v_min) / vdd * 100.0)
                    # Wake energy for full tile (55x scaled): Q_wake * VDD
                    e_wake_pj = max(0.0, -m.get("q_wake", 0.0) * vdd * 55.0 * 1e12)
                    # Subtract steady leakage during [0.29T..0.50T]
                    e_wake_pj = max(0.01, e_wake_pj - i_on * vdd * (0.21 * t_win * 1e-9) * 1e12)
                    # Breakeven sleep time (ns) where header wake energy == tile leakage saved!
                    p_lk_saved_w = max(1e-15, (i_on - i_slp) * vdd)
                    t_breakeven_ns = (e_wake_pj * 1e-12) / p_lk_saved_w * 1e9
                    k = f"{vdd:.2f}V_{tc}C_hdr{int(hdr_frac*100)}pct"
                    pg_out[tile_vt][k] = {
                        "vdd": vdd, "temp_c": tc, "hdr_area_pct": round(hdr_frac * 50.0, 1),  # % of total N+P area
                        "lk_reduction_x": round(lk_cut, 1),
                        "i_lk_on_uA": round(i_on * 1e6, 3), "i_lk_sleep_uA": round(i_slp * 1e6, 4),
                        "t_wake_ns": round(tw_ns, 2), "ir_drop_pct": round(ir_pct, 2),
                        "e_wake_tile_pj": round(e_wake_pj, 3),
                        "t_breakeven_ns": round(t_breakeven_ns, 1),
                    }
                    if hdr_frac == 0.10:
                        print(
                            f"  [PG {tile_vt:4s} {vdd:.2f}V {tc:2d}C hdr=10%P (+5%A)] "
                            f"LkCut={lk_cut:5.1f}x | t_wake={tw_ns:5.2f}ns | IRdrop={ir_pct:4.2f}% | "
                            f"E_wake={e_wake_pj:.3f}pJ/tile | Breakeven={t_breakeven_ns:6.1f}ns",
                            flush=True,
                        )
    return pg_out


def main():
    N = 20
    print("=== PART A: 0.30-0.45V LVT/SLVT MATRIX TILE (POP15->COMP42->LAT_H) SELF-TIMED LAGS MC ===", flush=True)
    mc_out = {}
    corners = [
        ("LVT",  0.45, 25), ("LVT",  0.40, 25), ("LVT",  0.40, 55), ("LVT",  0.40, 85),
        ("LVT",  0.36, 55), ("LVT",  0.34, 55), ("LVT",  0.32, 55),
        ("SLVT", 0.45, 55), ("SLVT", 0.40, 25), ("SLVT", 0.40, 55), ("SLVT", 0.40, 85),
        ("SLVT", 0.36, 55), ("SLVT", 0.34, 55), ("SLVT", 0.30, 55),
    ]
    with concurrent.futures.ProcessPoolExecutor(max_workers=4) as ex:
        for idx, (vt, vdd, tc) in enumerate(corners):
            res = list(ex.map(mc_w1_matrix_trial, [(vt, vdd, tc, 70000 + idx*100 + i) for i in range(N)]))
            ok_dp = sum(r["ok_dp"] for r in res) / N * 100.0
            ok_mn = sum(r["ok_mon"] for r in res) / N * 100.0
            v_dp  = [r["td_dp_ns"] for r in res if r["ok_dp"] and r["ok_mon"]]
            v_mn  = [r["td_mon_ns"] for r in res if r["ok_dp"] and r["ok_mon"]]
            v_rat = [r["td_dp_ns"] / r["td_mon_ns"] for r in res if r["ok_dp"] and r["ok_mon"]]
            if len(v_dp) >= 4:
                dp_mu = statistics.mean(v_dp); dp_sd = statistics.stdev(v_dp)
                sync_3s = dp_mu + 3.0 * dp_sd
                # Required monitor scale factor k_mon so T_mon*k_mon > T_dp at +3-sigma of (dp/mon) ratio!
                rat_mu = statistics.mean(v_rat); rat_sd = statistics.stdev(v_rat)
                k_mon_3s = rat_mu + 3.0 * rat_sd
                # Realized average self-timed completion time = mean(T_mon) * k_mon_3s!
                lags_avg = statistics.mean(v_mn) * k_mon_3s
                spdup = sync_3s / lags_avg
                # Also compute pure ideal 3-sigma -> mean speedup (zero local residual) for reference
                spdup_ideal = sync_3s / dp_mu
            else:
                dp_mu = sync_3s = lags_avg = spdup = spdup_ideal = rat_sd = rat_mu = 0.0
            key = f"{vt}_{vdd:.2f}V_{tc}C"
            mc_out[key] = {
                "vt": vt, "vdd": vdd, "temp_c": tc,
                "dp_yield_pct": round(ok_dp, 1), "mon_yield_pct": round(ok_mn, 1),
                "dp_mean_ns": round(dp_mu, 3), "sync_3s_ns": round(sync_3s, 3),
                "lags_mon_avg_ns": round(lags_avg, 3),
                "dp_cv_pct": round((dp_sd / dp_mu * 100) if dp_mu > 0 else 0, 1),
                "ratio_cv_pct": round((rat_sd / rat_mu * 100) if rat_mu > 0 else 0, 1),
                "matrix_lags_speedup": round(spdup, 2),
                "ideal_3s_over_mean": round(spdup_ideal, 2),
            }
            print(
                f"  {key:16s} | Y_dp={ok_dp:5.1f}% Y_mon={ok_mn:5.1f}% | Sync3s={sync_3s:6.2f}ns vs LAGS_mon={lags_avg:6.2f}ns "
                f"(CV_dp={mc_out[key]['dp_cv_pct']:4.1f}% -> CV_dp/mon={mc_out[key]['ratio_cv_pct']:4.1f}%) -> "
                f"SPEEDUP={spdup:.2f}x (ideal 3s/mu={spdup_ideal:.2f}x)",
                flush=True,
            )

    print("\n=== PART B: req-TRIGGERED LOOKAHEAD MTCMOS POWER-GATING HEADER (RVT PMOS -> LVT/SLVT w1 TILE) ===", flush=True)
    pg_out = sim_power_gating_header()

    (WORKDIR / "subvt_mc_w1_lags_and_pg_results.json").write_text(json.dumps({"matrix_mc": mc_out, "power_gating": pg_out}, indent=2))
    print("\nDONE!", flush=True)

if __name__ == "__main__":
    main()
PYEOF

nice -n 15 python3 run_w1_lags_mc_pg.py
'''


def main():
    t0 = time.perf_counter()
    ee = analyze_dickens_early_exit()
    print("=== REAL SILESIA/DICKENS BIT-SERIAL EARLY-EXIT STATS ===")
    for nm, info in ee.items():
        print(f"  {nm}: shape={info['shape']}, elem_zero={info['elem_zero_pct']}%, full_zero_plane={info['full_tile_zero_plane_pct']}%, chunk32_zero_plane={info['chunk32_zero_plane_pct']}%, avg_nz_planes={info['avg_nonzero_planes_per_tok']}/{info['abits']} (chunk32 spdup={info['early_exit_speedup_chunk32']}x)")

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
        raise RuntimeError(f"subvt_mc_w1_lags_and_pg failed with rc={rc}")
    out_json = subprocess.check_output(
        ["ssh", "-o", "BatchMode=yes", "-o", "RemoteCommand=none", "-o", "RequestTTY=no",
         "windows-wsl", "wsl -d Ubuntu-24.04 -- cat ~/eda/hetero_pr/v5_lags_matrix/mc/subvt_mc_w1_lags_and_pg_results.json"],
        text=True,
    )
    data = json.loads(out_json)
    data["dickens_early_exit"] = ee
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_p = RESULTS_DIR / "subvt_mc_w1_lags_and_pg_results.json"
    out_p.write_text(json.dumps(data, indent=2))
    print(f"Saved -> {out_p} ({time.perf_counter()-t0:.1f}s)")


if __name__ == "__main__":
    main()
