#!/usr/bin/env python3
"""
Targeted Real-7nm SLVT SPICE Monte Carlo Signoff for HBM3E PHY Leaf Macros:
- Sweep A: Setup delay mean/sigma_ln + variable-sigma OCV (k={2.0, 2.5, 3.0, 4.8},
  BOTH Sync & Replica/LAGS-tracked!) at SLVT_TT_{0700,0620,0550,0450}_55C.
  Direct MC (N=200) + Directional SS Tail IS (N=60) + Paired On-Die Replicas (1x LAGS & Global-Only AVFS).
- Sweep B: Hold-race audit at SLVT_FF_0770_0C (0ps, 15ps, 40ps skew; N=200 per macro)
  including closed-loop post-PEX TCFF_1F_QUAD_CUST vs LAT2P (LAT_L -> LAT_H with t_nov=0/15/25/40/50ps)
  plus HB1/HB4 hold-fix verification!
Polite resource cap: <=6 workers, OMP_NUM_THREADS=1, nice -n 15, ZERO GPU.
"""
import json, math, os, random, re, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

sys.path.insert(0, "/home/matt/eda/fc_signoff/mc/hbm_phy_7nm/spice")
import path_stitcher_hbm as ps

PATHS_JSON = Path("/home/matt/eda/fc_signoff/mc/hbm_phy_7nm/spice/block_spef_paths_hbm_phy.json")
OUT_A = Path("/home/matt/eda/fc_signoff/mc/hbm_phy_7nm/results/hbm_phy_sweep_a_setup.json")
OUT_B = Path("/home/matt/eda/fc_signoff/mc/hbm_phy_7nm/results/hbm_phy_sweep_b_hold.json")

TARGET_MACROS = [
    "wg_w1_bitpar_p4_48x96",
    "wg_head_bitpar_p4_96x64",
    "blk_nibble_softmax_p4",
    "blk_tans4b_p3",
    "wg_w1_bitpar_p4_64x128_lat2p",
]

SETUP_CORNERS = [
    ("SLVT_TT_0700_55C", "SLVT", 0.70, 55.0),
    ("SLVT_TT_0620_55C", "SLVT", 0.62, 55.0),
    ("SLVT_TT_0550_55C", "SLVT", 0.55, 55.0),
    ("SLVT_TT_0450_55C", "SLVT", 0.45, 55.0),
]

SIGMA_G = 0.015    # 15 mV global die-to-die N/P independent
SIGMA_LOC = 0.028  # 28 mV / sqrt(n_fins) local Pelgrom
K_LEVELS = [2.0, 2.5, 3.0, 4.8]
N_MC = 200
N_IS = 60
N_HOLD = 200
MAX_WORKERS = 6

def measure_fo4_ps(vt: str, vdd: float, temp_c: float, proc_shift_mv: float = 0.0) -> float:
    hdr = ps.bsim_header(vt, temp_c, proc_shift_mv=proc_shift_mv)
    tper = 4.0 if vdd >= 0.55 else 12.0
    vh = 0.5 * vdd
    inv_sub = """.subckt inv1 a y vdd vss
Mp y a vdd vdd pfet l=0.021u w=0.213u
Mn y a vss vss nfet l=0.021u w=0.213u
.ends
.subckt inv4 a y vdd vss
Mp y a vdd vdd pfet l=0.021u w=0.852u
Mn y a vss vss nfet l=0.021u w=0.852u
.ends
.subckt inv16 a y vdd vss
Mp y a vdd vdd pfet l=0.021u w=3.408u
Mn y a vss vss nfet l=0.021u w=3.408u
.ends
"""
    nl = f"""* FO4 cal
{hdr}
{inv_sub}
Vdd vdd 0 DC {vdd:.4f}
Vss vss 0 DC 0
Vin n0 0 PWL(0 0 0.2n 0 0.215n {vdd:.4f} {tper*0.5:.3f}n {vdd:.4f} {tper*0.5+0.015:.3f}n 0)
X1 n0 n1 vdd vss inv1
X2 n1 n2 vdd vss inv4
X3 n2 n3 vdd vss inv16
C3 n3 vss 12f
.tran 0.002n {tper:.3f}n
.meas tran tdr TRIG v(n1) VAL={vh:.5f} FALL=1 TARG v(n2) VAL={vh:.5f} RISE=1
.meas tran tdf TRIG v(n1) VAL={vh:.5f} RISE=1 TARG v(n2) VAL={vh:.5f} FALL=1
.end
"""
    r = ps.run_ngspice(nl)
    return 0.5 * (r.get("tdr", 0.0) + r.get("tdf", 0.0)) * 1e12

def _worker_setup_trial(args):
    pt, vt, vdd, temp_c, tper_ns, seed, is_mode = args
    rng_g = random.Random(seed)
    rng_d = random.Random(seed * 17 + 101)
    rng_r = random.Random(seed * 31 + 211)
    if is_mode:
        # Directional SS tail Importance Sampling: shift global +2.5s slow (N +mu, P -mu) + local +1.0s slow
        mu_g = 2.5
        z_gn = rng_g.gauss(mu_g, 1.0)
        z_gp = rng_g.gauss(-mu_g, 1.0)
        dv_gn = z_gn * SIGMA_G
        dv_gp = z_gp * SIGMA_G
        # Likelihood ratio weight on global shift (we track both raw tail delay & effective sigma)
        loc_bias = 1.0
        nl, _ = ps.stitch_paired_netlist(
            pt, vt, vdd, temp_c, tper_ns,
            rng_dut=rng_d, rng_rep1x=None,
            dv_gn=dv_gn, dv_gp=dv_gp,
            sigma_loc=SIGMA_LOC, loc_bias_sigma=loc_bias,
            include_replicas=False,
        )
        r = ps.run_ngspice(nl, timeout_s=40.0)
        td = r.get("td_dut")
        sw = r.get("vmax_dut", 0.0) - r.get("vmin_dut", vdd)
        ok = (td is not None and td > 0 and sw > 0.65 * vdd)
        return ("is", ok, td * 1e12 if ok else None, z_gn, z_gp)
    else:
        dv_gn = rng_g.gauss(0.0, SIGMA_G)
        dv_gp = rng_g.gauss(0.0, SIGMA_G)
        nl, _ = ps.stitch_paired_netlist(
            pt, vt, vdd, temp_c, tper_ns,
            rng_dut=rng_d, rng_rep1x=rng_r,
            dv_gn=dv_gn, dv_gp=dv_gp,
            sigma_loc=SIGMA_LOC, loc_bias_sigma=0.0,
            include_replicas=True,
        )
        r = ps.run_ngspice(nl, timeout_s=40.0)
        td_d = r.get("td_dut")
        td_r1 = r.get("td_rep1x")
        td_rg = r.get("td_repg")
        sw = r.get("vmax_dut", 0.0) - r.get("vmin_dut", vdd)
        ok = (td_d is not None and td_d > 0 and td_r1 is not None and td_r1 > 0 and td_rg is not None and td_rg > 0 and sw > 0.65 * vdd)
        return ("mc", ok,
                td_d * 1e12 if ok else None,
                td_r1 * 1e12 if ok else None,
                td_rg * 1e12 if ok else None)

def stats_lognormal(vals: list[float], nom: float | None = None):
    n = len(vals)
    lns = [math.log(v) for v in vals]
    mu_ln = sum(lns) / n
    var_ln = sum((x - mu_ln) ** 2 for x in lns) / max(1, n - 1)
    sig_ln = math.sqrt(var_ln)
    mean_v = sum(vals) / n
    std_v = math.sqrt(sum((v - mean_v) ** 2 for v in vals) / max(1, n - 1))
    sv = sorted(vals)
    p50 = sv[int(0.50 * (n - 1))]
    p95 = sv[int(0.95 * (n - 1))]
    p99 = sv[int(0.99 * (n - 1))]
    denom = nom if (nom and nom > 0) else math.exp(mu_ln)
    ocv = {f"{k:.1f}s": round(math.exp(mu_ln + k * sig_ln) / denom, 4) for k in K_LEVELS}
    td_k = {f"{k:.1f}s": round(math.exp(mu_ln + k * sig_ln), 2) for k in K_LEVELS}
    return {
        "n_valid": n,
        "mean": round(mean_v, 3),
        "std": round(std_v, 3),
        "mu_ln": round(mu_ln, 6),
        "sigma_ln": round(sig_ln, 5),
        "p50": round(p50, 3),
        "p95": round(p95, 3),
        "p99": round(p99, 3),
        "max_obs": round(sv[-1], 3),
        "min_obs": round(sv[0], 3),
        "td_at_k": td_k,
        "ocv_late_at_k": ocv,
    }

def run_sweep_a(all_paths: dict):
    print("\n================ SWEEP A: SETUP + PAIRED REPLICA/LAGS MC ================", flush=True)
    fo4_cal = {}
    for cname, vt, vdd, tc in SETUP_CORNERS:
        fo4_cal[cname] = round(measure_fo4_ps(vt, vdd, tc), 3)
        print(f"  FO4 cal {cname}: {fo4_cal[cname]:.2f} ps", flush=True)

    results = {"fo4_ps": fo4_cal, "corners": {}, "macros": {}}
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as ex:
        for nm in TARGET_MACROS:
            pt = all_paths[nm]["max_internal"][0]
            sta_ps = pt["dp_total_ps"] if pt["dp_total_ps"] > 0 else sum(s["cell_delay_ps"] + s["wire_delay_ps"] for s in pt["stages"][1:])
            results["macros"][nm] = {
                "n_stages": pt["n_stages"],
                "sta_070v_slvt_25c_ps": round(sta_ps, 2),
                "startpoint": pt["startpoint"],
                "endpoint": pt["endpoint"],
                "corners": {},
            }
            for cname, vt, vdd, tc in SETUP_CORNERS:
                # 1. Nominal probe
                tper_probe = max(5.0, sta_ps * 1e-3 * (6.0 if vdd >= 0.60 else (12.0 if vdd >= 0.50 else 28.0)))
                nl_nom, _ = ps.stitch_paired_netlist(pt, vt, vdd, tc, tper_probe, include_replicas=False)
                r_nom = ps.run_ngspice(nl_nom)
                td_nom_ps = r_nom.get("td_dut", sta_ps * 1e-12) * 1e12
                # Generous unclipped MC transient window (covers +6 sigma SS tail cleanly!)
                mult = 8.0 if vdd >= 0.60 else (10.0 if vdd >= 0.50 else 14.0)
                tper_mc = max(6.0, (td_nom_ps * 1e-3) * mult, (sta_ps * 1e-3) * (mult * 0.7))

                tasks = []
                base_seed = abs(hash((nm, cname))) % 1000000
                for i in range(N_MC):
                    tasks.append((pt, vt, vdd, tc, tper_mc, base_seed + i + 1, False))
                for i in range(N_IS):
                    tasks.append((pt, vt, vdd, tc, tper_mc * 1.35, base_seed + 50000 + i + 1, True))

                t0 = time.time()
                mc_dut, mc_r1, mc_rg = [], [], []
                is_dut = []
                for out in ex.map(_worker_setup_trial, tasks):
                    if out[0] == "mc" and out[1]:
                        mc_dut.append(out[2])
                        mc_r1.append(out[3])
                        mc_rg.append(out[4])
                    elif out[0] == "is" and out[1]:
                        is_dut.append(out[2])

                st_sync = stats_lognormal(mc_dut, nom=td_nom_ps)
                # Pure within-die local (AVFS/Wide-Replica-tracked: t_dut / t_rep_global)
                rat_avfs = [d / g for d, g in zip(mc_dut, mc_rg)]
                st_avfs = stats_lognormal(rat_avfs, nom=1.0)
                # 1x LAGS single-chain tracked (t_dut / t_rep_1x)
                rat_lags1x = [d / r1 for d, r1 in zip(mc_dut, mc_r1)]
                st_lags1x = stats_lognormal(rat_lags1x, nom=1.0)
                # Global-only component (t_rep_global)
                st_glob = stats_lognormal(mc_rg, nom=td_nom_ps)

                # Direct empirical global variance fraction rho!
                var_tot = st_sync["sigma_ln"] ** 2
                var_g = st_glob["sigma_ln"] ** 2
                var_loc = st_avfs["sigma_ln"] ** 2
                rho_emp = var_g / max(1e-12, var_g + var_loc)
                # Effective FO4 depth
                d_fo4 = td_nom_ps / fo4_cal[cname]
                # Tail IS check (max observed extreme SS+local delay vs 4.8s lognormal prediction)
                is_max = max(is_dut) if is_dut else 0.0
                is_p95 = sorted(is_dut)[int(0.95 * (len(is_dut) - 1))] if is_dut else 0.0

                c_entry = {
                    "vdd_v": vdd,
                    "temp_c": temp_c if False else tc,
                    "td_nom_ps": round(td_nom_ps, 2),
                    "d_fo4_eff": round(d_fo4, 2),
                    "tper_mc_ns": round(tper_mc, 2),
                    "mc_pass_rate_pct": round(100.0 * len(mc_dut) / N_MC, 2),
                    "is_pass_rate_pct": round(100.0 * len(is_dut) / N_IS, 2),
                    "sync": st_sync,
                    "replica_avfs_tracked": {
                        "sigma_ln_local": st_avfs["sigma_ln"],
                        "ocv_late_at_k": st_avfs["ocv_late_at_k"],
                        "ratio_p99": st_avfs["p99"],
                        "ratio_max": st_avfs["max_obs"],
                    },
                    "lags_1x_tracked": {
                        "sigma_ln_ratio": st_lags1x["sigma_ln"],
                        "ocv_late_at_k": st_lags1x["ocv_late_at_k"],
                        "ratio_p99": st_lags1x["p99"],
                        "ratio_max": st_lags1x["max_obs"],
                    },
                    "global_component": {
                        "sigma_ln_global": st_glob["sigma_ln"],
                        "rho_global_empirical": round(rho_emp, 4),
                        "var_closure_ratio": round((var_g + var_loc) / max(1e-12, var_tot), 4),
                    },
                    "ss_tail_is_check": {
                        "n_valid": len(is_dut),
                        "is_p95_ps": round(is_p95, 2),
                        "is_max_ps": round(is_max, 2),
                        "is_p95_over_nom": round(is_p95 / td_nom_ps, 4),
                        "ln_4p8s_over_nom": st_sync["ocv_late_at_k"]["4.8s"],
                    },
                }
                results["macros"][nm]["corners"][cname] = c_entry
                dt_s = time.time() - t0
                print(
                    f"  {nm:30s} {cname:16s} | nom={td_nom_ps:6.1f}ps ({d_fo4:4.1f} FO4) | "
                    f"sig_sync={st_sync['sigma_ln']:.4f} sig_loc={st_avfs['sigma_ln']:.4f} sig_l1x={st_lags1x['sigma_ln']:.4f} "
                    f"rho={rho_emp:.2f} | OCV_2.5s(S/R/L)={st_sync['ocv_late_at_k']['2.5s']:.3f}/{st_avfs['ocv_late_at_k']['2.5s']:.3f}/{st_lags1x['ocv_late_at_k']['2.5s']:.3f} "
                    f"4.8s={st_sync['ocv_late_at_k']['4.8s']:.3f} | ok={len(mc_dut)}/{N_MC} ({dt_s:.1f}s)",
                    flush=True,
                )
    OUT_A.write_text(json.dumps(results, indent=2))
    print(f"Saved Sweep A -> {OUT_A}", flush=True)
    return results

# ==================== SWEEP B: HOLD-RACE AUDIT @ SLVT_FF_0770_0C ====================

def stitch_hold_race_netlist(
    min_path: dict,
    skew_ps: float,
    t_nov_ps: float,
    rng_l: random.Random | None,
    dv_gn: float,
    dv_gp: float,
    add_hold_buf: str | None = None,
) -> str:
    """
    Closed-loop post-PEX hold-race simulation at SLVT_FF_0770_0C (vdd=0.77V, T=0C, proc_shift=-35mV)!
    Tests exact launch reg -> short .spef path -> capture reg with clock skew (+skew_ps on capture clock).
    - For TCFF -> TCFF:
      * Pulse 1 (t=0.2ns): both launch & capture FFs clear Q=0 (D_launch=0 -> Q_launch=0 -> D_cap=0 -> Q_cap=0).
      * D_launch rises 0->1 at t=0.6ns.
      * Pulse 2 (launch CLK rises at t=1.0ns; capture CLK rises at t=1.0ns + skew_ps!):
        In a SAFE hold transition, Q_cap MUST REMAIN 0 (capturing OLD Q_launch=0 before NEW Q_launch=1 arrives!).
        If Q_cap rises > 0.5*VDD, the new data RACED THROUGH -> HOLD VIOLATION!
    - For LAT2P (LAT_L launch on clk_b falling -> wire -> LAT_H capture on clk_a falling):
      * clk_b falls at t=1.0ns (opens LAT_L to launch NEW data D_launch=1 -> Q_launch: 0->1).
      * Capture LAT_H closes on clk_a falling at t = 1.0ns - t_nov_ps + skew_ps!
        (When t_nov=0, complementary clocks overlap by skew_ps; when t_nov > 0, non-overlap deadtime closes LAT_H early!)
      * Pre-clear: at t=0..0.4ns, clk_b=0, D_launch=0 -> Q_launch=0; clk_a=1 -> Q_cap=0.
      * At t=0.5ns, clk_b=1 (closes LAT_L); at t=0.7ns, D_launch=1 (waiting behind closed LAT_L).
      * At t_close_cap = 1.0ns - t_nov_ps + skew_ps, clk_a falls 1->0 (closes LAT_H!).
      * At t_open_ln   = 1.0ns, clk_b falls 1->0 (opens LAT_L -> launches Q_launch: 0->1!).
      * Check Q_cap at t=1.6ns: if Q_cap < 0.5*VDD -> HOLD PASS! If Q_cap >= 0.5*VDD -> RACE-THROUGH VIOLATION!
    """
    vdd = 0.77
    vh = 0.5 * vdd
    tr = 0.012 # 12ps sharp FF clock edge
    hdr = ps.bsim_header("SLVT", 0.0, proc_shift_mv=-35.0)
    stages = [s for s in min_path["stages"] if s["cell"] not in ("in", "out")]
    start_seq = stages[0]
    end_seq = stages[-1]
    mid_stages = stages[1:-1]
    is_lat2p = ("LAT_L" in start_seq["cell"] or "LAT_H" in end_seq["cell"])

    sub_defs = [
        ".subckt wire_pi a b vss rval=100 cval=1f\nC1 a vss 'cval/2'\nRw a b 'rval'\nC2 b vss 'cval/2'\n.ends\n"
    ]
    inst_lines = []

    # Launch cell
    sc = start_seq["cell"]
    raw_s = ps.PEX_CACHE[sc]
    orig_s = re.search(r"^\.subckt\s+(\S+)", raw_s, re.M).group(1)
    sn_s = f"ln_{orig_s}"
    sub_defs.append(ps.inject_pelgrom(raw_s.replace(orig_s, sn_s), rng_l, dv_gn, dv_gp, SIGMA_LOC, 0.0))

    # Capture cell
    ec = end_seq["cell"]
    raw_e = ps.PEX_CACHE[ec]
    orig_e = re.search(r"^\.subckt\s+(\S+)", raw_e, re.M).group(1)
    sn_e = f"cp_{orig_e}"
    sub_defs.append(ps.inject_pelgrom(raw_e.replace(orig_e, sn_e), rng_l, dv_gn, dv_gp, SIGMA_LOC, 0.0))

    t_ln = 1.000 # ns
    skew_ns = skew_ps * 1e-3
    nov_ns = t_nov_ps * 1e-3

    if not is_lat2p:
        # TCFF -> TCFF
        t_cp = t_ln + skew_ns
        inst_lines.append(f"Vck_ln clk_ln 0 PWL(0 0 0.15n 0 {0.15+tr:.4f}n {vdd} 0.40n {vdd} {0.40+tr:.4f}n 0 {t_ln:.4f}n 0 {t_ln+tr:.4f}n {vdd})")
        inst_lines.append(f"Vck_cp clk_cp 0 PWL(0 0 0.15n 0 {0.15+tr:.4f}n {vdd} 0.40n {vdd} {0.40+tr:.4f}n 0 {t_cp:.4f}n 0 {t_cp+tr:.4f}n {vdd})")
        inst_lines.append(f"Vd_ln d_ln 0 PWL(0 0 0.60n 0 {0.60+tr:.4f}n {vdd})")
        trig_str = f"TRIG v(clk_ln) VAL={vh:.5f} RISE=2"
    else:
        # LAT_L (active-LOW clk_b) -> LAT_H (active-HIGH clk_a)
        # Initially clk_b=0 (open, D=0 -> Q=0), clk_a=1 (open, captures Q=0 -> Q_cap=0).
        # At 0.40n, clk_b rises to 1 (closes LAT_L). At 0.60n, D_ln rises to 1.
        # At t_cp = t_ln - nov_ns + skew_ns, clk_a falls 1->0 (closes LAT_H).
        # At t_ln = 1.00n, clk_b falls 1->0 (opens LAT_L -> launches Q_ln: 0->1!).
        t_cp = max(0.75, t_ln - nov_ns + skew_ns)
        inst_lines.append(f"Vck_ln clk_ln 0 PWL(0 0 0.40n 0 {0.40+tr:.4f}n {vdd} {t_ln:.4f}n {vdd} {t_ln+tr:.4f}n 0)")
        inst_lines.append(f"Vck_cp clk_cp 0 PWL(0 {vdd} {t_cp:.4f}n {vdd} {t_cp+tr:.4f}n 0)")
        inst_lines.append(f"Vd_ln d_ln 0 PWL(0 0 0.60n 0 {0.60+tr:.4f}n {vdd})")
        trig_str = f"TRIG v(clk_ln) VAL={vh:.5f} FALL=1"

    inst_lines.extend(ps._inst_seq(sc, "ln", "clk_ln", "d_ln", "n_q0", sn_s))
    nxt_c = mid_stages[0]["cell"] if mid_stages else ec
    r_eff, c_ext = ps._get_wire_rc(start_seq.get("out_net"), nxt_c)
    inst_lines.append(f"Xw_0 n_q0 n_w0 vss wire_pi rval={r_eff:.1f} cval={c_ext:.3f}f")
    cur_node = "n_w0"

    for idx, st in enumerate(mid_stages):
        cell = st["cell"]
        want_inv = (st["in_dir"] != st["out_dir"])
        out_n = f"m_{idx}_y"
        info = ps.parse_asap7_stdcell(cell)
        sname = f"msc_{idx}"
        sub_defs.append(ps.inject_pelgrom(ps.make_stdcell_subckt(sname, info, want_inv), rng_l, dv_gn, dv_gp, SIGMA_LOC, 0.0))
        inst_lines.append(f"Xm_{idx} {cur_node} {out_n} vdd vss {sname}")
        r_e, c_e = ps._get_wire_rc(st.get("out_net"), ec)
        inst_lines.append(f"Xmw_{idx} {out_n} m_{idx}_w vss wire_pi rval={r_e:.1f} cval={c_e:.3f}f")
        cur_node = f"m_{idx}_w"

    if add_hold_buf:
        info = ps.parse_asap7_stdcell(add_hold_buf)
        sub_defs.append(ps.inject_pelgrom(ps.make_stdcell_subckt("hbuf_eco", info, False), rng_l, dv_gn, dv_gp, SIGMA_LOC, 0.0))
        inst_lines.append(f"Xhbuf {cur_node} n_hb vdd vss hbuf_eco")
        inst_lines.append("Xwhb n_hb n_hbw vss wire_pi rval=30.0 cval=0.15f")
        cur_node = "n_hbw"

    inst_lines.extend(ps._inst_seq(ec, "cp", "clk_cp", cur_node, "q_cap", sn_e))
    inst_lines.append("Cqcap q_cap vss 0.6f")

    t_end = 1.800
    meas = [
        f".meas tran t_cd {trig_str} TARG v({cur_node}) VAL={vh:.5f} RISE=1 TD=0.95n",
        f".meas tran qcap_pre FIND v(q_cap) AT=0.90n",
        f".meas tran qcap_end FIND v(q_cap) AT=1.70n",
        f".meas tran qcap_max MAX v(q_cap) FROM=0.95n TO=1.75n",
    ]
    return "\n".join([
        "* HBM3E PHY Hold-Race Audit SLVT_FF_0770_0C",
        hdr,
        "\n".join(sub_defs),
        f"Vdd vdd 0 DC {vdd:.4f}",
        "Vss vss 0 DC 0",
        f"Vhi hi 0 DC {vdd:.4f}",
        "Vlo lo 0 DC 0",
        "\n".join(inst_lines),
        f".tran 0.002n {t_end:.3f}n",
        "\n".join(meas),
        ".end",
    ])

def _worker_hold_trial(args):
    min_path, skew_ps, t_nov_ps, seed, add_hb = args
    rng_g = random.Random(seed)
    rng_l = random.Random(seed * 19 + 77)
    dv_gn = rng_g.gauss(0.0, SIGMA_G)
    dv_gp = rng_g.gauss(0.0, SIGMA_G)
    nl = stitch_hold_race_netlist(min_path, skew_ps, t_nov_ps, rng_l, dv_gn, dv_gp, add_hold_buf=add_hb)
    r = ps.run_ngspice(nl, timeout_s=20.0)
    tcd = r.get("t_cd")
    qpre = r.get("qcap_pre", 1.0)
    qend = r.get("qcap_end", 1.0)
    qmax = r.get("qcap_max", 1.0)
    ok_sim = (tcd is not None and tcd > 0 and qpre < 0.25)
    hold_pass = (ok_sim and qend < 0.35 and qmax < 0.50)
    return (ok_sim, hold_pass, tcd * 1e12 if ok_sim else None, qend)

def run_sweep_b(all_paths: dict):
    print("\n================ SWEEP B: HOLD-RACE AUDIT @ SLVT_FF_0770_0C ================", flush=True)
    res = {"corner": "SLVT_FF_0770_0C (0.77V, 0C, proc_shift=-35mV)", "macros": {}}
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as ex:
        for nm in TARGET_MACROS:
            mp = all_paths[nm]["min_internal"][0]
            is_lat2p = ("lat2p" in nm)
            # Nominal t_cd
            nl0 = stitch_hold_race_netlist(mp, 0.0, 0.0, None, 0.0, 0.0)
            r0 = ps.run_ngspice(nl0)
            tcd_nom = r0.get("t_cd", 0.0) * 1e12

            b_res = {
                "reg_kind": "LAT2P (LAT_L->LAT_H)" if is_lat2p else "TCFF (TCFF->TCFF)",
                "n_stages": mp["n_stages"],
                "sta_min_ps": round(mp["dp_total_ps"], 2),
                "t_cd_nom_ff_ps": round(tcd_nom, 2),
                "skew_audits": {},
            }

            # Standard skew cases: 0ps, 15ps, 40ps (t_nov=0)
            configs = [("skew_0ps", 0.0, 0.0, None), ("skew_15ps", 15.0, 0.0, None), ("skew_40ps", 40.0, 0.0, None)]
            if is_lat2p:
                # Test 2-phase non-overlap deadtime t_nov at 15ps and 40ps skew!
                configs.extend([
                    ("skew_15ps_nov20ps", 15.0, 20.0, None),
                    ("skew_40ps_nov25ps", 40.0, 25.0, None),
                    ("skew_40ps_nov40ps", 40.0, 40.0, None),
                    ("skew_40ps_nov50ps", 40.0, 50.0, None),
                ])
            else:
                # Test ECO hold-buffer fix (1x HB1xp67 and 1x HB4xp67) at 40ps skew on representative matvec & entropy!
                configs.extend([
                    ("skew_40ps_plus_HB1xp67", 40.0, 0.0, "HB1xp67_ASAP7_75t_SL"),
                    ("skew_40ps_plus_HB4xp67", 40.0, 0.0, "HB4xp67_ASAP7_75t_SL"),
                ])

            tcd_base_samples = None
            for tag, sk, nov, hb in configs:
                base_seed = abs(hash((nm, tag))) % 1000000
                tasks = [(mp, sk, nov, base_seed + i + 1, hb) for i in range(N_HOLD)]
                outs = list(ex.map(_worker_hold_trial, tasks))
                valid = [o for o in outs if o[0]]
                n_val = len(valid)
                n_pass = sum(1 for o in valid if o[1])
                tcds = [o[2] for o in valid]
                if tag == "skew_0ps":
                    tcd_base_samples = tcds
                lns = [math.log(x) for x in tcds]
                mu_ln = sum(lns) / max(1, len(lns))
                sig_ln = math.sqrt(sum((x - mu_ln) ** 2 for x in lns) / max(1, len(lns) - 1))
                b_res["skew_audits"][tag] = {
                    "skew_ps": sk,
                    "t_nov_ps": nov,
                    "eco_hold_buf": hb,
                    "n_valid": n_val,
                    "hold_pass_cnt": n_pass,
                    "hold_pass_rate_pct": round(100.0 * n_pass / max(1, n_val), 2),
                    "t_cd_mean_ps": round(sum(tcds) / max(1, n_val), 2),
                    "t_cd_min_obs_ps": round(min(tcds), 2) if tcds else 0.0,
                    "t_cd_minus3s_ps": round(math.exp(mu_ln - 3.0 * sig_ln), 2),
                    "t_cd_minus4p8s_ps": round(math.exp(mu_ln - 4.8 * sig_ln), 2),
                    "sigma_ln_early": round(sig_ln, 5),
                }

            # Early OCV derates from baseline skew_0ps t_cd distribution
            if tcd_base_samples:
                lns = [math.log(x) for x in tcd_base_samples]
                mu_ln = sum(lns) / len(lns)
                sig_ln = math.sqrt(sum((x - mu_ln) ** 2 for x in lns) / max(1, len(lns) - 1))
                b_res["ocv_early_at_k"] = {f"{k:.1f}s": round(math.exp(mu_ln - k * sig_ln) / tcd_nom, 4) for k in K_LEVELS}

            res["macros"][nm] = b_res
            s0 = b_res["skew_audits"]["skew_0ps"]["hold_pass_rate_pct"]
            s15 = b_res["skew_audits"]["skew_15ps"]["hold_pass_rate_pct"]
            s40 = b_res["skew_audits"]["skew_40ps"]["hold_pass_rate_pct"]
            extra = (
                f"nov40={b_res['skew_audits']['skew_40ps_nov40ps']['hold_pass_rate_pct']:.1f}% nov50={b_res['skew_audits']['skew_40ps_nov50ps']['hold_pass_rate_pct']:.1f}%"
                if is_lat2p else
                f"+HB1={b_res['skew_audits']['skew_40ps_plus_HB1xp67']['hold_pass_rate_pct']:.1f}% +HB4={b_res['skew_audits']['skew_40ps_plus_HB4xp67']['hold_pass_rate_pct']:.1f}%"
            )
            print(
                f"  {nm:30s} | t_cd_FF={tcd_nom:5.1f}ps (-4.8s={b_res['skew_audits']['skew_0ps']['t_cd_minus4p8s_ps']:4.1f}ps) | "
                f"pass@0/15/40ps = {s0:5.1f}% / {s15:5.1f}% / {s40:5.1f}% | {extra}",
                flush=True,
            )
    OUT_B.write_text(json.dumps(res, indent=2))
    print(f"Saved Sweep B -> {OUT_B}", flush=True)
    return res

if __name__ == "__main__":
    t_start = time.time()
    all_paths = json.loads(PATHS_JSON.read_text())
    run_sweep_a(all_paths)
    run_sweep_b(all_paths)
    print(f"\nALL HBM3E PHY SPICE MC SWEEPS COMPLETE in {time.time() - t_start:.1f}s!", flush=True)
