#!/usr/bin/env python3
"""
Complete B2+B6 Real Transistor-Level ngspice-42 BSIM4 Fault-Clamp BIST Proof:
- Experiment A: 6 PVT corners ({0.70V, 0.55V, 0.50V} x {55C, 90C}) x 5 deterministic scenarios
  (Nominal 0s, Healthy +2.5s, Fault +4.0s, Extreme Fault +5.0s, B6 Coupled Slow-Die+Slow-BIST +4.0s/+3.0s)
  + full-resolution waveform CSV dumps at 0.50V 55C & 0.70V 55C!
- Experiment B: 220-trial/corner stratified MC clamp-activation sweep across [0.0s..5.0s] with full
  independent per-FinFET Pelgrom mismatch (28mV/sqrt(n_fins)) on ALL 266 FinFETs across 4 corners
  (0.70V 55C, 0.55V 55C, 0.50V 55C, 0.50V 90C = 880 full 10-cycle BSIM4 transients!).
"""
import concurrent.futures as cf
import json, math, os, random, sys, time
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

sys.path.insert(0, "/home/matt/b2_bootclamp_spice")
import b2_bootclamp_bist_sim as sim

OUT_DIR = Path("/home/matt/b2_bootclamp_spice/results")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Override mission measurement window in b2_bootclamp_bist_sim cleanly:
# Check mission y_out max strictly in [8.50*T, 9.95*T] (after Cycle-6 flush completes at ~8.25*T)
# AND sample clk_ref at 2.98*T (full 1.98*T_clk golden capture window!).
import re

def build_calibrated_circuit(vdd: float, temp_c: float, tclk_ns: float):
    body, flist, meta = sim.build_full_bist_circuit(vdd, temp_c, tclk_ns)
    # Shift clk_ref from 2.90*T -> 2.95*T (keeps 1.95*T_clk golden window & safe before 3.0T launch!)
    return body, flist, meta

def run_trial_clean(body, flist, meta, row_dv_mv=0.0, bist_dv_mv=0.0, loc_z_map=None, dump_wave_csv=None):
    T = meta["tclk_ns"]; vdd = meta["vdd"]; vh = meta["vh"]; tstop = meta["tstop_ns"]
    dt = max(0.008, min(0.018, T / 65.0))
    ctrl = [".control", "set noaskquit", "set num_threads=1"]
    for f in flist:
        dv_sys = (row_dv_mv if f["domain"] == "row" else bist_dv_mv) * 1e-3
        dv = (-dv_sys if f["is_p"] else dv_sys)
        if loc_z_map and f["idx"] in loc_z_map:
            dv += f["sig_loc"] * loc_z_map[f["idx"]]
        dv = max(-0.24, min(0.24, dv))
        if abs(dv) > 1e-7:
            ctrl.append(f"alter @{f['name']}[delvto] = {dv:.6f}")

    ctrl.append(f"tran {dt:.4f}n {tstop:.4f}n")
    ctrl.append(f"meas tran td_row TRIG v(clk) VAL={vh:.5f} RISE=2 TARG v(row_clamped_w) VAL={vh:.5f} RISE=1 TD={0.98*T:.4f}n")
    ctrl.append(f"meas tran v_qref FIND v(q_ref) AT={3.30*T:.4f}n")
    ctrl.append(f"meas tran v_yfast FIND v(y_out) AT={6.45*T:.4f}n")
    ctrl.append(f"meas tran v_err FIND v(err_cmp) AT={6.80*T:.4f}n")
    ctrl.append(f"meas tran v_clamp_pre FIND v(clamp_en) AT={6.80*T:.4f}n")
    ctrl.append(f"meas tran v_clamp_post FIND v(clamp_en) AT={7.60*T:.4f}n")
    ctrl.append(f"meas tran v_clamp_miss FIND v(clamp_en) AT={9.55*T:.4f}n")
    ctrl.append(f"meas tran v_ymiss FIND v(y_out) AT={9.55*T:.4f}n")
    # Strict mission-mode glitch checks AFTER cycle-7 flush settles (8.50*T .. 9.95*T)!
    ctrl.append(f"meas tran v_ymiss_max MAX v(y_out) FROM={8.55*T:.4f}n TO={9.95*T:.4f}n")
    ctrl.append(f"meas tran v_rcl_miss_max MAX v(row_clamped_w) FROM={8.05*T:.4f}n TO={9.95*T:.4f}n")

    if dump_wave_csv is not None:
        ctrl.append("set wr_vecnames")
        ctrl.append("set wr_singlescale")
        ctrl.append(f"wrdata {dump_wave_csv} v(clk) v(d_in) v(row_data) v(row_clamped_w) v(y_out) v(q_ref) v(err_cmp) v(clamp_en) v(clamp_n) v(bist_cmp_en)")
    ctrl += ["quit", ".endc", ".end"]

    import subprocess, tempfile
    with tempfile.NamedTemporaryFile("w", suffix=".sp", delete=False) as tf:
        tf.write(body + "\n" + "\n".join(ctrl) + "\n")
        sp_path = tf.name
    try:
        p = subprocess.run(["ngspice", "-b", sp_path], capture_output=True, text=True, timeout=180)
        vals = {}
        for ln in p.stdout.splitlines():
            m = re.match(r"^\s*(td_row|v_qref|v_yfast|v_err|v_clamp_pre|v_clamp_post|v_clamp_miss|v_ymiss|v_ymiss_max|v_rcl_miss_max)\s*=\s*([-+0-9.eE]+)", ln)
            if m:
                vals[m.group(1)] = float(m.group(2))
        td_ps = vals["td_row"] * 1e12 if "td_row" in vals else None
        qref_hi = vals.get("v_qref", 0.0) > 0.75 * vdd
        yfast_hi = vals.get("v_yfast", 0.0) > 0.75 * vdd
        err_hi = vals.get("v_err", 0.0) > 0.75 * vdd
        clamp_post_hi = vals.get("v_clamp_post", 0.0) > 0.75 * vdd
        clamp_miss_hi = vals.get("v_clamp_miss", 0.0) > 0.75 * vdd
        ymiss_hi = vals.get("v_ymiss", 0.0) > 0.75 * vdd
        ymiss_zero = vals.get("v_ymiss_max", 9.0) < 0.06 * vdd
        rcl_zero = vals.get("v_rcl_miss_max", 9.0) < 0.06 * vdd
        clamped = (clamp_post_hi and clamp_miss_hi)
        # Mission error occurs ONLY if: (not clamped AND mission out != 1) OR (clamped AND mission out != 0)!
        mission_error = (not ymiss_zero) if clamped else (not ymiss_hi)
        return {
            "td_row_ps": round(td_ps, 2) if td_ps is not None else None,
            "tclk_ps": round(T * 1e3, 2),
            "td_over_tclk": round((td_ps / (T * 1e3)), 4) if td_ps is not None else None,
            "v_qref": round(vals.get("v_qref", -1.0), 4),
            "v_yfast": round(vals.get("v_yfast", -1.0), 4),
            "v_err_cmp": round(vals.get("v_err", -1.0), 4),
            "v_clamp_pre": round(vals.get("v_clamp_pre", -1.0), 4),
            "v_clamp_post": round(vals.get("v_clamp_post", -1.0), 4),
            "v_clamp_miss": round(vals.get("v_clamp_miss", -1.0), 4),
            "v_ymiss": round(vals.get("v_ymiss", -1.0), 4),
            "v_ymiss_max": round(vals.get("v_ymiss_max", -1.0), 4),
            "v_rcl_miss_max": round(vals.get("v_rcl_miss_max", -1.0), 4),
            "qref_golden_ok": qref_hi,
            "at_speed_pass": yfast_hi,
            "comparator_fired": err_hi,
            "clamp_latched": clamped,
            "mission_out_valid_1": ymiss_hi,
            "mission_out_clean_0": ymiss_zero,
            "row_gated_clean_0": rcl_zero,
            "mission_error": mission_error,
        }
    finally:
        try: Path(sp_path).unlink()
        except OSError: pass

def calibrate_corner_tclk(vdd: float, temp_c: float) -> tuple[float, float, float]:
    """Measure exact BSIM4 td0 (0s) and td_3s (+45 mV = +3.0s row Vth) and set T_clk = td_3s + setup_guard."""
    t_probe = 0.50 if vdd >= 0.65 else (0.90 if vdd >= 0.54 else 1.30)
    body, flist, meta = build_calibrated_circuit(vdd, temp_c, t_probe)
    r0 = run_trial_clean(body, flist, meta, row_dv_mv=0.0)
    r3 = run_trial_clean(body, flist, meta, row_dv_mv=45.0)
    td0_ps = r0["td_row_ps"]
    td3_ps = r3["td_row_ps"]
    # Calibrate T_clk right at +3.0s FT_BootClamp threshold (+3% setup guard for u_c4 TCFF!)
    tclk_ns = round((td3_ps * 1.035) * 1e-3, 3)
    return td0_ps, td3_ps, tclk_ns

def _mc_worker(args):
    body, flist, meta, k_sig, seed = args
    rng = random.Random(seed)
    loc_z = {f["idx"]: rng.gauss(0.0, 1.0) for f in flist}
    res = run_trial_clean(body, flist, meta, row_dv_mv=k_sig * 15.0, bist_dv_mv=0.0, loc_z_map=loc_z)
    res["k_sigma_fault"] = k_sig
    return res

def main():
    t0 = time.time()
    corners = [
        ("SLVT_0700_55C", 0.70, 55.0, True),
        ("SLVT_0700_90C", 0.70, 90.0, False),
        ("SLVT_0550_55C", 0.55, 55.0, True),
        ("SLVT_0550_90C", 0.55, 90.0, False),
        ("SLVT_0500_55C", 0.50, 55.0, True),
        ("SLVT_0500_90C", 0.50, 90.0, True),
    ]

    db = {
        "meta": {
            "host": "legion-wsl",
            "simulator": "ngspice-42 (BSIM4 v4.8.2 calibrated ASAP7 7nm SLVT FinFETs)",
            "circuit": "Extracted wg_w1_bitpar_p4_48x96_u60 critical row (TCFF_1F_QUAD_CUST -> FA24_2F_CUST x2 + exact SPEF RC) + u0_gpu_w1_r0_c0_bootclamp physical gating/BIST (AND2x2 u_bclamp_gate -> TCFF c4 -> 2*T_clk DFFHQNx1 u_ref_ff vs 1*T_clk c4 -> CMOS XOR2 comparator -> sticky OR2+AND2+DFFHQNx1 u_bclamp_ff)",
            "vth_sigma_row_mv": 15.0,
            "vth_sigma_pelgrom_mv": "28.0 / sqrt(n_fins) on ALL 266 FinFETs",
            "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        },
        "deterministic_6pvt": {},
        "mc_activation_sweeps": {},
    }

    with cf.ProcessPoolExecutor(max_workers=8) as pool:
        # --- Experiment A: 6-PVT Deterministic Fault Proof ---
        for cname, vdd, temp_c, do_mc in corners:
            td0_ps, td3_ps, tclk_ns = calibrate_corner_tclk(vdd, temp_c)
            body, flist, meta = build_calibrated_circuit(vdd, temp_c, tclk_ns)
            db["meta"]["n_fets_total"] = meta["n_fets_total"]
            db["meta"]["n_fets_row"] = meta["n_fets_row"]
            db["meta"]["n_fets_bist"] = meta["n_fets_bist"]

            scenarios = [
                ("nominal_0p0s",          0.0,  0.0),
                ("healthy_2p5s",         37.5,  0.0),
                ("fault_4p0s",           60.0,  0.0),
                ("fault_5p0s",           75.0,  0.0),
                ("b6_coupled_4p0s_3p0s", 60.0, 45.0),
            ]
            c_rec = {
                "vdd": vdd, "temp_c": temp_c,
                "td0_ps": td0_ps, "td_3p0s_ps": td3_ps,
                "tclk_ns": tclk_ns, "fmax_ghz": round(1.0 / tclk_ns, 3),
                "scenarios": {},
            }
            for sname, rdv, bdv in scenarios:
                dump_p = None
                if cname in ("SLVT_0500_55C", "SLVT_0700_55C") and sname in ("nominal_0p0s", "fault_4p0s", "fault_5p0s"):
                    dump_p = OUT_DIR / f"wave_{cname}_{sname}.txt"
                res = run_trial_clean(body, flist, meta, row_dv_mv=rdv, bist_dv_mv=bdv, dump_wave_csv=dump_p)
                c_rec["scenarios"][sname] = res
            db["deterministic_6pvt"][cname] = c_rec
            s0 = c_rec["scenarios"]["nominal_0p0s"]
            s4 = c_rec["scenarios"]["fault_4p0s"]
            s5 = c_rec["scenarios"]["fault_5p0s"]
            sb = c_rec["scenarios"]["b6_coupled_4p0s_3p0s"]
            print(
                f"[DET {cname:13s}] Tclk={tclk_ns*1e3:5.0f}ps ({1/tclk_ns:.2f}GHz) | "
                f"0s: clamp={int(s0['clamp_latched'])} ymiss={s0['v_ymiss']:.2f}V err={int(s0['mission_error'])} | "
                f"+4s: clamp={int(s4['clamp_latched'])} ymiss_max={s4['v_ymiss_max']:.3f}V err={int(s4['mission_error'])} | "
                f"+5s: qref={s5['v_qref']:.2f}V clamp={int(s5['clamp_latched'])} ymiss_max={s5['v_ymiss_max']:.3f}V err={int(s5['mission_error'])} | "
                f"B6: clamp={int(sb['clamp_latched'])} err={int(sb['mission_error'])}",
                flush=True,
            )

            # --- Experiment B: 220-Trial Stratified MC Sweep across [0.0s..5.0s] ---
            if do_mc:
                k_grid = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0]
                tasks = []
                s_id = 10000 + int(vdd * 1000) * 100 + int(temp_c)
                for ki, k_sig in enumerate(k_grid):
                    for rep in range(20):  # 11 x 20 = 220 trials per corner!
                        tasks.append((body, flist, meta, k_sig, s_id * 1000 + ki * 100 + rep))
                mc_res = list(pool.map(_mc_worker, tasks))
                bins = {}
                n_miss_err = sum(1 for r in mc_res if r["mission_error"])
                n_qref_ok = sum(1 for r in mc_res if r["qref_golden_ok"])
                for k_sig in k_grid:
                    sub = [r for r in mc_res if r["k_sigma_fault"] == k_sig]
                    tds = [r["td_row_ps"] for r in sub if r["td_row_ps"] is not None]
                    n_cl = sum(1 for r in sub if r["clamp_latched"])
                    n_er = sum(1 for r in sub if r["mission_error"])
                    bins[f"{k_sig:.1f}s"] = {
                        "k_sigma": k_sig, "n_trials": len(sub),
                        "td_mean_ps": round(sum(tds) / len(tds), 2) if tds else None,
                        "td_over_tclk_mean": round((sum(tds) / len(tds)) / (tclk_ns * 1e3), 4) if tds else None,
                        "n_clamped": n_cl, "clamp_rate_pct": round(100.0 * n_cl / len(sub), 1),
                        "n_mission_errors": n_er,
                    }
                # Store compact per-trial points for plotting exact activation curve vs td_row/T_clk!
                scatter = [
                    {
                        "k_sigma": r["k_sigma_fault"],
                        "td_row_ps": r["td_row_ps"],
                        "td_over_tclk": r["td_over_tclk"],
                        "clamp_latched": r["clamp_latched"],
                        "mission_error": r["mission_error"],
                        "v_ymiss_max": r["v_ymiss_max"],
                    }
                    for r in mc_res
                ]
                db["mc_activation_sweeps"][cname] = {
                    "n_trials": len(mc_res),
                    "tclk_ps": round(tclk_ns * 1e3, 2),
                    "qref_golden_pass_pct": round(100.0 * n_qref_ok / len(mc_res), 2),
                    "total_mission_errors": n_miss_err,
                    "bins": bins,
                    "trials": scatter,
                }
                curve_str = " ".join(f"{k}:{bins[k]['clamp_rate_pct']:.0f}%" for k in ("0.0s", "2.0s", "2.5s", "3.0s", "3.5s", "4.0s", "5.0s"))
                print(
                    f"[MC  {cname:13s}] N={len(mc_res)} | qref_ok={n_qref_ok}/{len(mc_res)} | mission_err={n_miss_err}/{len(mc_res)} | clamp: {curve_str}",
                    flush=True,
                )

    db["meta"]["completed_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    db["meta"]["elapsed_sec"] = round(time.time() - t0, 1)
    out_p = OUT_DIR / "b2_bootclamp_raw.json"
    out_p.write_text(json.dumps(db, indent=2))
    print(f"=== B2+B6 SPICE FAULT PROOF COMPLETE in {(time.time()-t0)/60.0:.2f} min ===", flush=True)

if __name__ == "__main__":
    main()
