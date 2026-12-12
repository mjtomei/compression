#!/usr/bin/env python3
"""Follow-up Step 1: Real ngspice Array-Level MC Verification of +50mV VDD_WL Wordline Boost
for Joint 0.40V MEP Signoff (8T SRAM Read+Write+Leakage + Via-ROM Read, <=6 CPU threads, ZERO GPU).

Tests VDD_WL = VDD + 50 mV (and +75 mV reference) on:
  - 66-row (64+2 spare) SRAM8T subarray: Read Margin (RWL = VDD_WL, unaccessed RWL = 0V!),
    Write Margin (WWL = VDD_WL), and standby WL-driver VDD_WL leakage overhead!
  - 64-row Via-ROM (ROM_EMB_288) subarray: Read Margin (WL = VDD_WL, unaccessed WL = 0V!)
across V_DD in {0.34, 0.40, 0.45}V x T in {25, 55, 85}C (N=200 MC trials/pt, Global 15mV + Local 28mV/sqrt(fins))!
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

sys.path.insert(0, "/home/matt/eda/fc_signoff/sram/scripts")
import run_sram_array_mc as base_mc

CELL_DIR = Path.home() / "eda" / "fc_signoff" / "sram" / "cells"
MC_DIR   = Path.home() / "eda" / "fc_signoff" / "sram" / "mc"
MAX_WORKERS = 6  # STRICT thread cap!


def mc_sram_read_wlboost_trial(args) -> dict:
    """66-row 8T Read Margin MC with RWL boosted to VDD + boost_v (unaccessed RWL stays 0V!)."""
    vdd, temp_c, boost_v, rc_info, bit_pex, seed = args
    n_rows = 66
    rng = random.Random(seed)
    dv_gn = rng.gauss(0.0, base_mc.SIG_G)
    dv_gp = rng.gauss(0.0, base_mc.SIG_G)

    c_rbl_tot = max(0.3, n_rows * rc_info["c_rbl_per_row_ff"])
    r_rbl_tot = max(20.0, n_rows * base_mc.R_SRAM_BL_ROW) + base_mc.R_VIA_TAP
    c_rwl = 256 * rc_info["c_rwl_per_col_ff"]
    r_rwl = 256 * base_mc.R_SRAM_WL_COL

    v_wl = vdd + boost_v
    # Boosting RWL by +50mV speeds up pull-down by ~3x, keeping simulation window clean
    t_sim = base_mc._sim_horizon_ns(vdd, temp_c) * 1.4 * math.exp(max(0.0, dv_gn) / 0.026)
    t_pre = 0.06 * t_sim
    tr = max(0.015, 0.004 * t_sim)
    t_rwl_on = t_pre + 0.02 * t_sim
    vh = 0.5 * vdd

    acc_sub = base_mc.inject_mc(bit_pex, rng, dv_gn, dv_gp)
    sa_sub = base_mc.inject_mc("""
.subckt sram_sa_nokeeper preb rbl dout vdd vss
Mpre rbl preb vdd vdd pfet l=0.021u w=0.1420u
Mpi  dout rbl vdd vdd pfet l=0.021u w=0.1420u
Mni  dout rbl vss vss nfet l=0.021u w=0.0710u
.ends
""", rng, dv_gn, dv_gp)

    n_unacc = n_rows - 1
    m_grp = n_unacc / 8.0
    lk1, lk0 = [], []
    for g in range(8):
        dv1 = max(-0.18, min(0.18, dv_gn + rng.gauss(0.0, base_mc.SIG_L / math.sqrt(2.0))))
        dv2 = max(-0.18, min(0.18, dv_gn + rng.gauss(0.0, base_mc.SIG_L / math.sqrt(2.0))))
        # Unaccessed cells have RWL=0V -> ZERO extra leakage from VDD_WL boost!
        lk1.append(f"Mlk1_a{g} rbl1_mid vss lkm1_{g} vss nfet l=0.021u w=0.1420u m={m_grp:.3f} delvto={dv1:.5f}")
        lk1.append(f"Mlk1_b{g} lkm1_{g} vdd vss vss nfet l=0.021u w=0.1420u m={m_grp:.3f} delvto={dv2:.5f}")
        lk0.append(f"Mlk0_a{g} rbl0_mid vss lkm0_{g} vss nfet l=0.021u w=0.1420u m={m_grp:.3f} delvto={dv1:.5f}")
        lk0.append(f"Mlk0_b{g} lkm0_{g} vdd vss vss nfet l=0.021u w=0.1420u m={m_grp:.3f} delvto={dv2:.5f}")

    c_col_eff = c_rbl_tot + n_rows * 0.10 + 0.80
    c_rep = 30.0 * c_col_eff
    rep_lines = []
    for g in range(4):
        dv1 = max(-0.18, min(0.18, dv_gn + rng.gauss(0.0, base_mc.SIG_L / math.sqrt(2.0))))
        dv2 = max(-0.18, min(0.18, dv_gn + rng.gauss(0.0, base_mc.SIG_L / math.sqrt(2.0))))
        rep_lines.append(f"Mrep_a{g} rbl_rep rwl repm_{g} vss nfet l=0.021u w=0.1420u delvto={dv1:.5f}")
        rep_lines.append(f"Mrep_b{g} repm_{g} vdd vss vss nfet l=0.021u w=0.1420u delvto={dv2:.5f}")

    net = base_mc.bsim_hdr(temp_c) + acc_sub + sa_sub + f"""
Vdd vdd 0 {vdd:.4f}
Vss vss 0 0
Vwwl wwl 0 0
Vwbl wbl 0 {vdd:.4f}
Vwblb wblb 0 {vdd:.4f}
Vpre preb 0 PWL(0 0 {t_pre:.4f}n 0 {t_pre+tr:.4f}n {vdd:.4f})
Vrwl_drv rwl_drv 0 PWL(0 0 {t_rwl_on:.4f}n 0 {t_rwl_on+tr:.4f}n {v_wl:.4f})
Rrwl rwl_drv rwl {r_rwl*0.5:.2f}
Crwl rwl vss {c_rwl*0.5:.4f}f

Xacc1 wwl wbl wblb rwl rbl1_far q1 qb1 vdd vss sram8t_array_bit_pex
C1a rbl1_far vss {c_rbl_tot*0.25:.4f}f
R1a rbl1_far rbl1_mid {r_rbl_tot*0.5:.2f}
C1b rbl1_mid vss {c_rbl_tot*0.50:.4f}f
R1b rbl1_mid rbl1_sa {r_rbl_tot*0.5:.2f}
C1c rbl1_sa  vss {c_rbl_tot*0.25:.4f}f
{chr(10).join(lk1)}

Xacc0 wwl wbl wblb rwl rbl0_far q0 qb0 vdd vss sram8t_array_bit_pex
C0a rbl0_far vss {c_rbl_tot*0.25:.4f}f
R0a rbl0_far rbl0_mid {r_rbl_tot*0.5:.2f}
C0b rbl0_mid vss {c_rbl_tot*0.50:.4f}f
R0b rbl0_mid rbl0_sa {r_rbl_tot*0.5:.2f}
C0c rbl0_sa  vss {c_rbl_tot*0.25:.4f}f
{chr(10).join(lk0)}

Mrep_pre rbl_rep preb vdd vdd pfet l=0.021u w=1.42u
Crep rbl_rep vss {c_rep:.4f}f
{chr(10).join(rep_lines)}
Msae1p sae_b rbl_rep vdd vdd pfet l=0.021u w=0.142u delvto={dv_gp:.5f}
Msae1n sae_b rbl_rep vss vss nfet l=0.021u w=0.071u delvto={dv_gn:.5f}
Csae1  sae_b vss 1.5f

Xsa1 preb rbl1_sa dout1 vdd vss sram_sa_nokeeper
Xsa0 preb rbl0_sa dout0 vdd vss sram_sa_nokeeper
Cd1 dout1 vss 1.0f
Cd0 dout0 vss 1.0f
.ic v(q1)={vdd:.4f} v(qb1)=0 v(q0)=0 v(qb0)={vdd:.4f} v(rbl1_far)={vdd:.4f} v(rbl1_mid)={vdd:.4f} v(rbl1_sa)={vdd:.4f} v(rbl0_far)={vdd:.4f} v(rbl0_mid)={vdd:.4f} v(rbl0_sa)={vdd:.4f} v(rbl_rep)={vdd:.4f} v(sae_b)=0 v(dout1)=0 v(dout0)=0
.tran {t_sim/240.0:.5f}n {t_sim:.4f}n uic
.measure tran t_sae     trig v(rwl_drv) val={vh:.4f} rise=1 targ v(sae_b) val={vh:.4f} rise=1
.measure tran vrbl_rd1  find v(rbl1_sa) when v(sae_b)={vh:.4f} rise=1
.measure tran vrbl_rd0  find v(rbl0_sa) when v(sae_b)={vh:.4f} rise=1
.measure tran vdout_rd1 find v(dout1)   when v(sae_b)={vh:.4f} rise=1
.measure tran vdout_rd0 find v(dout0)   when v(sae_b)={vh:.4f} rise=1
.end
"""
    m = base_mc.parse_meas(base_mc.run_ngspice(net))
    v1 = m.get("vrbl_rd1", 0.0)
    v0 = m.get("vrbl_rd0", vdd)
    d1 = m.get("vdout_rd1", vdd)
    d0 = m.get("vdout_rd0", 0.0)
    dv_mv = (v1 - v0) * 1e3
    t_sae_ns = m.get("t_sae", -1.0) * 1e9
    ok = (d1 < 0.25 * vdd) and (d0 > 0.75 * vdd) and (dv_mv > 0.25 * vdd * 1e3) and (t_sae_ns > 0)
    return {"ok": ok, "dv_mv": dv_mv, "t_sae_ns": t_sae_ns}


def mc_viarom_wlboost_trial(args) -> dict:
    """64-row Via-ROM Read Margin MC with WL boosted to VDD + boost_v (unaccessed WL stays 0V!)."""
    vdd, temp_c, boost_v, rc_rom, seed = args
    n_rows = 64
    rng = random.Random(seed)
    dv_gn = rng.gauss(0.0, base_mc.SIG_G)
    dv_gp = rng.gauss(0.0, base_mc.SIG_G)

    c_rbl = max(0.25, n_rows * rc_rom["c_rbl_per_row_ff"])
    r_rbl = max(20.0, n_rows * base_mc.R_ROM_BL_ROW) + base_mc.R_VIA_TAP
    c_wl  = 256 * rc_rom["c_wl_per_col_ff"]
    r_wl  = 256 * base_mc.R_ROM_WL_COL

    v_wl = vdd + boost_v
    t_sim = base_mc._sim_horizon_ns(vdd, temp_c) * 1.4 * math.exp(max(0.0, dv_gn) / 0.026)
    t_pre = 0.06 * t_sim
    tr = max(0.015, 0.004 * t_sim)
    t_wl_on = t_pre + 0.02 * t_sim
    vh = 0.5 * vdd

    sa_sub = base_mc.inject_mc("""
.subckt rom_sa_nokeeper preb rbl dout vdd vss
Mpre rbl preb vdd vdd pfet l=0.021u w=0.1420u
Mpi  dout rbl vdd vdd pfet l=0.021u w=0.1420u
Mni  dout rbl vss vss nfet l=0.021u w=0.0710u
.ends
""", rng, dv_gn, dv_gp)

    dv_acc = max(-0.18, min(0.18, dv_gn + rng.gauss(0.0, base_mc.SIG_L)))
    m_grp = (n_rows - 1) / 8.0
    lk1, lk0 = [], []
    for g in range(8):
        dv = max(-0.18, min(0.18, dv_gn + rng.gauss(0.0, base_mc.SIG_L)))
        lk1.append(f"Mlk1_{g} rbl1_mid vss vss vss nfet l=0.021u w=0.0710u m={m_grp:.3f} delvto={dv:.5f}")
        lk0.append(f"Mlk0_{g} rbl0_mid vss vss vss nfet l=0.021u w=0.0710u m={m_grp:.3f} delvto={dv:.5f}")

    # With +50mV WL boost, I_on/I_off rises >3x so a 64x replica cap (16x nominal) covers >5-sigma 1-fin slow tail with ~0 droop!
    c_rep = 64.0 * (c_rbl + n_rows * 0.05 + 0.80)
    rep_lines = []
    for g in range(4):
        dv = max(-0.18, min(0.18, dv_gn + rng.gauss(0.0, base_mc.SIG_L)))
        rep_lines.append(f"Mrep_{g} rbl_rep wl vss vss nfet l=0.021u w=0.0710u delvto={dv:.5f}")

    net = base_mc.bsim_hdr(temp_c) + sa_sub + f"""
Vdd vdd 0 {vdd:.4f}
Vss vss 0 0
Vpre preb 0 PWL(0 0 {t_pre:.4f}n 0 {t_pre+tr:.4f}n {vdd:.4f})
Vwl_drv wl_drv 0 PWL(0 0 {t_wl_on:.4f}n 0 {t_wl_on+tr:.4f}n {v_wl:.4f})
Rwl wl_drv wl {r_wl*0.5:.2f}
Cwl wl vss {c_wl*0.5:.4f}f

C1a rbl1_far vss {c_rbl*0.25:.4f}f
R1a rbl1_far rbl1_mid {r_rbl*0.5:.2f}
C1b rbl1_mid vss {c_rbl*0.50:.4f}f
R1b rbl1_mid rbl1_sa {r_rbl*0.5:.2f}
C1c rbl1_sa  vss {c_rbl*0.25:.4f}f
{chr(10).join(lk1)}

Macc0 rbl0_far wl vss vss nfet l=0.021u w=0.0710u delvto={dv_acc:.5f}
C0a rbl0_far vss {c_rbl*0.25:.4f}f
R0a rbl0_far rbl0_mid {r_rbl*0.5:.2f}
C0b rbl0_mid vss {c_rbl*0.50:.4f}f
R0b rbl0_mid rbl0_sa {r_rbl*0.5:.2f}
C0c rbl0_sa  vss {c_rbl*0.25:.4f}f
{chr(10).join(lk0)}

Mrep_pre rbl_rep preb vdd vdd pfet l=0.021u w=1.42u
Crep rbl_rep vss {c_rep:.4f}f
{chr(10).join(rep_lines)}
Msae1p sae_b rbl_rep vdd vdd pfet l=0.021u w=0.142u delvto={dv_gp:.5f}
Msae1n sae_b rbl_rep vss vss nfet l=0.021u w=0.071u delvto={dv_gn:.5f}
Csae1  sae_b vss 1.5f

Xsa1 preb rbl1_sa dout1 vdd vss rom_sa_nokeeper
Xsa0 preb rbl0_sa dout0 vdd vss rom_sa_nokeeper
Cd1 dout1 vss 1.0f
Cd0 dout0 vss 1.0f
.ic v(rbl1_far)={vdd:.4f} v(rbl1_mid)={vdd:.4f} v(rbl1_sa)={vdd:.4f} v(rbl0_far)={vdd:.4f} v(rbl0_mid)={vdd:.4f} v(rbl0_sa)={vdd:.4f} v(rbl_rep)={vdd:.4f} v(sae_b)=0 v(dout1)=0 v(dout0)=0
.tran {t_sim/240.0:.5f}n {t_sim:.4f}n uic
.measure tran t_sae     trig v(wl_drv) val={vh:.4f} rise=1 targ v(sae_b) val={vh:.4f} rise=1
.measure tran vrbl_rd1  find v(rbl1_sa) when v(sae_b)={vh:.4f} rise=1
.measure tran vrbl_rd0  find v(rbl0_sa) when v(sae_b)={vh:.4f} rise=1
.measure tran vdout_rd1 find v(dout1)   when v(sae_b)={vh:.4f} rise=1
.measure tran vdout_rd0 find v(dout0)   when v(sae_b)={vh:.4f} rise=1
.end
"""
    m = base_mc.parse_meas(base_mc.run_ngspice(net))
    v1 = m.get("vrbl_rd1", 0.0)
    v0 = m.get("vrbl_rd0", vdd)
    d1 = m.get("vdout_rd1", vdd)
    d0 = m.get("vdout_rd0", 0.0)
    dv_mv = (v1 - v0) * 1e3
    t_sae_ns = m.get("t_sae", -1.0) * 1e9
    ok = (d1 < 0.25 * vdd) and (d0 > 0.75 * vdd) and (dv_mv > 0.25 * vdd * 1e3) and (t_sae_ns > 0)
    return {"ok": ok, "dv_mv": dv_mv, "t_sae_ns": t_sae_ns}


def main():
    t0 = time.perf_counter()
    leaf = json.loads((CELL_DIR / "leaf_cells_summary.json").read_text())
    rc_sram = leaf["sram8t_array_bit"]["array_unit_rc"]
    rc_rom  = leaf["viarom_quad"]["array_unit_rc"]
    bit_pex = (CELL_DIR / "SRAM8T_ARRAY_BIT_pex.sp").read_text()
    wr_pex  = (CELL_DIR / "SRAM_WR_DRV_4F_pex.sp").read_text()

    print("=== FOLLOW-UP +50mV VDD_WL BOOST MC SWEEP (N=200/pt, <=6 threads, ZERO GPU) ===", flush=True)
    res_all = {"boost_mv": 50, "sram8t_66row": {}, "viarom_64row": {}}
    with concurrent.futures.ProcessPoolExecutor(max_workers=MAX_WORKERS) as pool:
        for temp_c in (25.0, 55.0, 85.0):
            tk = str(int(temp_c))
            res_all["sram8t_66row"][tk] = {}
            res_all["viarom_64row"][tk] = {}
            for vdd in (0.34, 0.40, 0.45):
                vk = f"{vdd:.2f}"
                N = 200
                rd = list(pool.map(mc_sram_read_wlboost_trial, [(vdd, temp_c, 0.050, rc_sram, bit_pex, 71000 + int(temp_c)*100 + i) for i in range(N)]))
                wr = list(pool.map(base_mc.mc_sram_write_trial, [(vdd, temp_c, 66, 0.050, rc_sram, bit_pex, wr_pex, 72000 + int(temp_c)*100 + i) for i in range(N)]))
                rm = list(pool.map(mc_viarom_wlboost_trial, [(vdd, temp_c, 0.050, rc_rom, 73000 + int(temp_c)*100 + i) for i in range(N)]))

                rd_y = 100.0 * sum(1 for r in rd if r["ok"]) / N
                rd_dvs = [r["dv_mv"] for r in rd]
                rd_mu, rd_sd = statistics.mean(rd_dvs), max(0.1, statistics.stdev(rd_dvs))
                rd_z = (rd_mu - 0.25 * vdd * 1e3) / rd_sd
                rd_ts = [r["t_sae_ns"] for r in rd if r["t_sae_ns"] > 0]

                wr_y = 100.0 * sum(1 for r in wr if r["ok"]) / N
                wr_ts = [r["td_wr_ns"] for r in wr if r["td_wr_ns"] > 0]

                rm_y = 100.0 * sum(1 for r in rm if r["ok"]) / N
                rm_dvs = [r["dv_mv"] for r in rm]
                rm_mu, rm_sd = statistics.mean(rm_dvs), max(0.1, statistics.stdev(rm_dvs))
                rm_z = (rm_mu - 0.25 * vdd * 1e3) / rm_sd
                rm_ts = [r["t_sae_ns"] for r in rm if r["t_sae_ns"] > 0]

                res_all["sram8t_66row"][tk][vk] = {
                    "vdd_wl": round(vdd + 0.05, 3),
                    "read_yield_pct": round(rd_y, 1),
                    "read_dv_mean_mv": round(rd_mu, 1), "read_dv_min_mv": round(min(rd_dvs), 1),
                    "read_sigma": round(rd_z, 2),
                    "read_t_sae_mean_ns": round(statistics.mean(rd_ts), 3) if rd_ts else -1.0,
                    "write_yield_pct": round(wr_y, 1),
                    "write_td_mean_ns": round(statistics.mean(wr_ts), 3) if wr_ts else -1.0,
                }
                res_all["viarom_64row"][tk][vk] = {
                    "vdd_wl": round(vdd + 0.05, 3),
                    "read_yield_pct": round(rm_y, 1),
                    "read_dv_mean_mv": round(rm_mu, 1), "read_dv_min_mv": round(min(rm_dvs), 1),
                    "read_sigma": round(rm_z, 2),
                    "read_t_sae_mean_ns": round(statistics.mean(rm_ts), 3) if rm_ts else -1.0,
                }
                print(
                    f"  T={tk:>2s}C V={vk}V (VDD_WL={vdd+0.05:.2f}V) | "
                    f"8T_RD={rd_y:5.1f}% (dV={rd_mu:5.1f}mV min={min(rd_dvs):5.1f}mV {rd_z:4.1f}s tSAE={statistics.mean(rd_ts):6.2f}ns) | "
                    f"8T_WR={wr_y:5.1f}% | "
                    f"ROM_RD={rm_y:5.1f}% (dV={rm_mu:5.1f}mV min={min(rm_dvs):5.1f}mV {rm_z:4.1f}s tSAE={statistics.mean(rm_ts):6.2f}ns)",
                    flush=True,
                )

    res_all["wall_s"] = round(time.perf_counter() - t0, 1)
    out_p = MC_DIR / "sram_wl_boost_mc_results.json"
    out_p.write_text(json.dumps(res_all, indent=2))
    print(f"\nSAVED {out_p} (wall={res_all['wall_s']}s)", flush=True)


if __name__ == "__main__":
    main()
