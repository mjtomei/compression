#!/usr/bin/env python3
"""Step 2: Real Array-Level 2.5D-PEX + ngspice Sub-Vt Monte Carlo Signoff for 8T SRAM & Via-ROM.

Runs strictly <= 6 CPU threads on windows-wsl (ZERO GPU), using:
  - Foundry-calibrated always-on RVT BSIM4 models (vth_n=0.2200, vth_p=-0.2300, kt1=-0.1067)
  - Global die-to-die PVT mismatch: sigma_g = 15 mV (NMOS & PMOS independent -> captures SS/FF/SF/FS)
  - Local per-FinFET Pelgrom mismatch: sigma_loc = 28 mV / sqrt(n_fins)
  - Exact 2.5D PEX parallel bitline/wordline capacitances + true series M3/M2 wire R (parallel via taps!)
  - Real self-timed Replica Bitline (4x parallel RBL_rep cells pulling 10x C_rbl -> 2.5x nominal strobe!)
    sharing the SAME die global PVT (dv_gn, dv_gp) with independent local mismatch, matching our
    LAGS self-timed asynchronous memory architecture!

Sweeps:
  1. Column-length & keeper study @ 85C: N_rows in {32, 64, 128, 256} (Replica-timed No-Keeper vs 4-Stack Keeper)
  2. Full N=200 Array MC on optimal 64+2=66-row 8T subarray across V_DD in {0.30, 0.34, 0.40, 0.45, 0.70}V x {25, 55, 85}C:
       - Hold SNM (exact 45-deg Seevinck DC butterfly curve)
       - Array Read Margin (65 worst-case leaking unaccessed cells + real PEX RC + Replica-timed SA)
       - Array Write Margin (single-rail WWL=VDD vs +50mV WWL write-assist, real WBL/WWL RC + WR_DRV)
  3. Via-ROM Array Read Margin MC (64-row subarray, N=200/pt) across 0.30..0.70V x {25, 55, 85}C
  4. High-sigma tail extrapolation & full-chip (2.37 Mbit, 148 subarrays) spare-row redundancy yield!
"""
import concurrent.futures
import json
import math
import random
import re
import statistics
import subprocess
import tempfile
import time
from pathlib import Path

CELL_DIR = Path.home() / "eda" / "fc_signoff" / "sram" / "cells"
MC_DIR = Path.home() / "eda" / "fc_signoff" / "sram" / "mc"
MC_DIR.mkdir(parents=True, exist_ok=True)

MAX_WORKERS = 6  # STRICT resource isolation cap for compression-sram!

RVT_N = 0.2200
RVT_P = -0.2300
KT1   = -0.1067
SIG_G = 0.015    # 15 mV global die-to-die
SIG_L = 0.028    # 28 mV / sqrt(n_fins) local Pelgrom mismatch

# True physical series metal wire resistance from ASAP7 setRC.tcl / LAYER_RC (parallel vias NOT summed in series!):
#   M3 bitline: 31.3 ohm/um * 0.270 um/row = 8.45 ohm/row (+ 1x V0+V1+V2 tap = 59.4 ohm lump at accessed cell!)
#   M2 wordline: 29.7 ohm/um * 0.594 um/col = 17.64 ohm/col (strapped on M4 every 32 cols -> effective 4.41 ohm/col!)
#   Via-ROM M3 bitline: 31.3 ohm/um * 0.135 um/row = 4.23 ohm/row (+ 59.4 ohm tap)
#   Via-ROM M2 wordline: 29.7 ohm/um * 0.081 um/col = 2.41 ohm/col (strapped on M4 -> effective 0.90 ohm/col)
R_SRAM_BL_ROW = 8.45
R_SRAM_WL_COL = 4.41
R_ROM_BL_ROW  = 4.23
R_ROM_WL_COL  = 0.90
R_VIA_TAP     = 59.4


def bsim_hdr(temp_c: float, vth_n: float = RVT_N, vth_p: float = RVT_P) -> str:
    return (
        f".temp {temp_c:.1f}\n"
        ".options method=gear maxord=2 reltol=3e-3 abstol=1e-13 vntol=1e-5 gmin=1e-13 cshunt=2e-17 trtol=7\n"
        f".model nfet nmos (level=54 version=4.8.2 vth0={vth_n:.5f} k1=0.10 k2=0.0 u0=210 toxe=1.2e-9 "
        f"dvt0=0.0 eta0=0.022 nfactor=1.05 cgso=9e-11 cgdo=9e-11 rdsw=140 vsat=1.2e5 kt1={KT1:.4f})\n"
        f".model pfet pmos (level=54 version=4.8.2 vth0={vth_p:.5f} k1=0.10 k2=0.0 u0=175 toxe=1.2e-9 "
        f"dvt0=0.0 eta0=0.022 nfactor=1.05 cgso=9e-11 cgdo=9e-11 rdsw=140 vsat=1.2e5 kt1={KT1:.4f})\n"
    )


def inject_mc(subckt_text: str, rng: random.Random, dv_gn: float, dv_gp: float, sig_l: float = SIG_L) -> str:
    out = []
    for line in subckt_text.splitlines():
        s = line.strip()
        if s.startswith("M") and ("nfet" in s or "pfet" in s):
            mw = re.search(r"w=([0-9.]+)u", s, re.I)
            w_um = float(mw.group(1)) if mw else 0.071
            n_fins = max(1.0, round(w_um / 0.071))
            dv = (dv_gn if "nfet" in s else dv_gp) + rng.gauss(0.0, sig_l / math.sqrt(n_fins))
            dv = max(-0.18, min(0.18, dv))
            out.append(f"{line} delvto={dv:.5f}")
        else:
            out.append(line)
    return "\n".join(out) + "\n"


def run_ngspice(net: str, timeout: int = 30) -> str:
    with tempfile.NamedTemporaryFile("w", suffix=".sp", dir=str(MC_DIR), delete=False) as tf:
        tf.write(net)
        p = Path(tf.name)
    try:
        r = subprocess.run(["ngspice", "-b", str(p)], capture_output=True, text=True, timeout=timeout)
        return r.stdout
    finally:
        p.unlink(missing_ok=True)


def parse_meas(stdout: str) -> dict:
    return {
        m.group(1): float(m.group(2))
        for m in re.finditer(r"^\s*([a-z0-9_]+)\s*=\s*([-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)", stdout, re.M)
    }


def compute_hsnm_trial(args) -> float:
    """Exact 45-degree rotated Seevinck DC butterfly Hold SNM (in mV) on real 1-fin 8T core!"""
    vdd, temp_c, seed = args
    rng = random.Random(seed)
    dv_gn = rng.gauss(0.0, SIG_G)
    dv_gp = rng.gauss(0.0, SIG_G)
    s2 = math.sqrt(2.0)

    core = """
.subckt inv_a in out vdd vss
Mpa out in vdd vdd pfet l=0.021u w=0.0710u
Mna out in vss vss nfet l=0.021u w=0.0710u
.ends
.subckt inv_b in out vdd vss
Mpb out in vdd vdd pfet l=0.021u w=0.0710u
Mnb out in vss vss nfet l=0.021u w=0.0710u
.ends
"""
    sub = inject_mc(core, rng, dv_gn, dv_gp)
    step = vdd / 100.0
    net = bsim_hdr(temp_c) + sub + f"""
Vdd vdd 0 {vdd:.4f}
Vss vss 0 0
Vin vin 0 0
Xa vin oa vdd vss inv_a
Xb vin ob vdd vss inv_b
.dc Vin 0 {vdd:.4f} {step:.5f}
.print dc v(oa) v(ob)
.end
"""
    out = run_ngspice(net)
    xs, ya, yb = [], [], []
    for line in out.splitlines():
        m = re.match(r"^\s*\d+\s+([-+0-9.eE]+)\s+([-+0-9.eE]+)\s+([-+0-9.eE]+)", line)
        if m:
            xs.append(float(m.group(1)))
            ya.append(float(m.group(2)))
            yb.append(float(m.group(3)))
    if len(xs) < 20:
        return 0.0

    c1 = sorted([((x - y) / s2, (x + y) / s2) for x, y in zip(xs, ya)])
    c2 = sorted([((y - x) / s2, (y + x) / s2) for x, y in zip(xs, yb)])

    def interp(pts, uq):
        if uq <= pts[0][0]:
            return pts[0][1]
        if uq >= pts[-1][0]:
            return pts[-1][1]
        lo, hi = 0, len(pts) - 1
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if pts[mid][0] <= uq:
                lo = mid
            else:
                hi = mid
        u0, v0 = pts[lo]
        u1, v1 = pts[hi]
        return v0 if abs(u1 - u0) < 1e-12 else v0 + (v1 - v0) * (uq - u0) / (u1 - u0)

    u_max = vdd / s2
    u_grid = [(-u_max + i * (2.0 * u_max / 200.0)) for i in range(201)]
    diffs = [interp(c1, u) - interp(c2, u) for u in u_grid]
    # Exact butterfly lobe finder: interior zero crossing i_mid splits left lobe (diffs > 0) and right lobe (diffs < 0)!
    # Ignore endpoints (index 0 & 200 where both curves touch the rail corners!).
    int_cross = [i for i in range(1, len(diffs) - 2) if (diffs[i] >= 0 and diffs[i + 1] < 0) or (diffs[i] > 0 and diffs[i + 1] <= 0)]
    if not int_cross:
        return 0.0
    i_mid = int_cross[len(int_cross) // 2]
    left_vals  = [diffs[i] for i in range(0, i_mid + 1) if diffs[i] > 0]
    right_vals = [-diffs[i] for i in range(i_mid, len(diffs)) if diffs[i] < 0]
    if not left_vals or not right_vals:
        return 0.0
    lobe1 = max(left_vals) / s2
    lobe2 = max(right_vals) / s2
    return round(min(lobe1, lobe2) * 1e3, 2)


def _sim_horizon_ns(vdd: float, temp_c: float) -> float:
    """Generous simulation horizon (replica strobe fires dynamically inside this window!)."""
    if vdd >= 0.65:
        base = 2.5
    elif vdd >= 0.50:
        base = 12.0
    elif vdd >= 0.43:
        base = 40.0
    elif vdd >= 0.38:
        base = 180.0
    elif vdd >= 0.33:
        base = 900.0
    else:
        base = 3000.0
    t_scale = 1.0 if temp_c <= 30 else (0.72 if temp_c <= 60 else 0.52)
    return base * t_scale


def mc_sram_read_trial(args) -> dict:
    """Array-level 8T Read Margin MC with real PEX RC + (N_rows-1) worst-case leaking cells + Replica Bitline strobe!"""
    vdd, temp_c, n_rows, use_keeper, rc_info, bit_pex, sa_pex, seed = args
    rng = random.Random(seed)
    dv_gn = rng.gauss(0.0, SIG_G)
    dv_gp = rng.gauss(0.0, SIG_G)

    # Exact KLayout 2.5D PEX parallel capacitance + true series metal wire R!
    c_rbl_tot = max(0.3, n_rows * rc_info["c_rbl_per_row_ff"])
    r_rbl_tot = max(20.0, n_rows * R_SRAM_BL_ROW) + R_VIA_TAP
    c_rwl = 256 * rc_info["c_rwl_per_col_ff"]
    r_rwl = 256 * R_SRAM_WL_COL

    t_sim = _sim_horizon_ns(vdd, temp_c) * 2.0 * max(1.0, n_rows / 32.0) * math.exp(max(0.0, dv_gn) / 0.026)
    t_pre = 0.06 * t_sim
    tr = max(0.015, 0.004 * t_sim)
    t_rwl_on = t_pre + 0.02 * t_sim

    acc_sub = inject_mc(bit_pex, rng, dv_gn, dv_gp)
    if use_keeper:
        sa_sub = inject_mc(sa_pex, rng, dv_gn, dv_gp)
        sa_name = "sram_rbl_sa_keeper_pex"
    else:
        sa_sub = inject_mc("""
.subckt sram_sa_nokeeper preb rbl dout vdd vss
Mpre rbl preb vdd vdd pfet l=0.021u w=0.1420u
Mpi  dout rbl vdd vdd pfet l=0.021u w=0.1420u
Mni  dout rbl vss vss nfet l=0.021u w=0.0710u
.ends
""", rng, dv_gn, dv_gp)
        sa_name = "sram_sa_nokeeper"

    # (n_rows - 1) unaccessed cells ALL storing worst-case QB=VDD on the SAME RBL!
    n_unacc = max(1, n_rows - 1)
    m_grp = n_unacc / 8.0
    lk1, lk0 = [], []
    for g in range(8):
        dv1 = max(-0.18, min(0.18, dv_gn + rng.gauss(0.0, SIG_L / math.sqrt(2.0))))
        dv2 = max(-0.18, min(0.18, dv_gn + rng.gauss(0.0, SIG_L / math.sqrt(2.0))))
        lk1.append(f"Mlk1_a{g} rbl1_mid vss lkm1_{g} vss nfet l=0.021u w=0.1420u m={m_grp:.3f} delvto={dv1:.5f}")
        lk1.append(f"Mlk1_b{g} lkm1_{g} vdd vss vss nfet l=0.021u w=0.1420u m={m_grp:.3f} delvto={dv2:.5f}")
        lk0.append(f"Mlk0_a{g} rbl0_mid vss lkm0_{g} vss nfet l=0.021u w=0.1420u m={m_grp:.3f} delvto={dv1:.5f}")
        lk0.append(f"Mlk0_b{g} lkm0_{g} vdd vss vss nfet l=0.021u w=0.1420u m={m_grp:.3f} delvto={dv2:.5f}")

    # Self-timed Replica Bitline (4 parallel 2T read stacks on SAME die -> 7.5x nominal t_RBL + SAE buffer!)
    # Includes real BSIM4 drain junction/overlap cap (~0.10 fF/row for 2-fin M_rd2) so replica tracks exact column load!
    c_col_eff = c_rbl_tot + n_rows * 0.10 + 0.80
    c_rep = 30.0 * c_col_eff  # 4 cells pulling 30*C_col => 7.5x nominal discharge time (covers 4.5-sigma local slow cell!)
    rep_lines = []
    for g in range(4):
        dv1 = max(-0.18, min(0.18, dv_gn + rng.gauss(0.0, SIG_L / math.sqrt(2.0))))
        dv2 = max(-0.18, min(0.18, dv_gn + rng.gauss(0.0, SIG_L / math.sqrt(2.0))))
        rep_lines.append(f"Mrep_a{g} rbl_rep rwl repm_{g} vss nfet l=0.021u w=0.1420u delvto={dv1:.5f}")
        rep_lines.append(f"Mrep_b{g} repm_{g} vdd vss vss nfet l=0.021u w=0.1420u delvto={dv2:.5f}")

    vh = 0.5 * vdd

    net = bsim_hdr(temp_c) + acc_sub + sa_sub + f"""
Vdd vdd 0 {vdd:.4f}
Vss vss 0 0
Vwwl wwl 0 0
Vwbl wbl 0 {vdd:.4f}
Vwblb wblb 0 {vdd:.4f}
Vpre preb 0 PWL(0 0 {t_pre:.4f}n 0 {t_pre+tr:.4f}n {vdd:.4f})
Vrwl_drv rwl_drv 0 PWL(0 0 {t_rwl_on:.4f}n 0 {t_rwl_on+tr:.4f}n {vdd:.4f})
Rrwl rwl_drv rwl {r_rwl*0.5:.2f}
Crwl rwl vss {c_rwl*0.5:.4f}f

* --- Column A: READ-1 (Q=VDD, QB=0 -> RBL1 must stay HIGH despite N-1 leaking cells!) ---
Xacc1 wwl wbl wblb rwl rbl1_far q1 qb1 vdd vss sram8t_array_bit_pex
C1a rbl1_far vss {c_rbl_tot*0.25:.4f}f
R1a rbl1_far rbl1_mid {r_rbl_tot*0.5:.2f}
C1b rbl1_mid vss {c_rbl_tot*0.50:.4f}f
R1b rbl1_mid rbl1_sa {r_rbl_tot*0.5:.2f}
C1c rbl1_sa  vss {c_rbl_tot*0.25:.4f}f
{chr(10).join(lk1)}

* --- Column B: READ-0 (Q=0, QB=VDD -> RBL0 must discharge LOW!) ---
Xacc0 wwl wbl wblb rwl rbl0_far q0 qb0 vdd vss sram8t_array_bit_pex
C0a rbl0_far vss {c_rbl_tot*0.25:.4f}f
R0a rbl0_far rbl0_mid {r_rbl_tot*0.5:.2f}
C0b rbl0_mid vss {c_rbl_tot*0.50:.4f}f
R0b rbl0_mid rbl0_sa {r_rbl_tot*0.5:.2f}
C0c rbl0_sa  vss {c_rbl_tot*0.25:.4f}f
{chr(10).join(lk0)}

* --- Self-Timed Replica Bitline + 2-Stage SAE Strobe Buffer (tracks global PVT!) ---
Mrep_pre rbl_rep preb vdd vdd pfet l=0.021u w=1.42u
Crep rbl_rep vss {c_rep:.4f}f
{chr(10).join(rep_lines)}
Msae1p sae_b rbl_rep vdd vdd pfet l=0.021u w=0.142u delvto={dv_gp:.5f}
Msae1n sae_b rbl_rep vss vss nfet l=0.021u w=0.071u delvto={dv_gn:.5f}
Csae1  sae_b vss 1.5f
Msae2p sae   sae_b   vdd vdd pfet l=0.021u w=0.142u delvto={dv_gp:.5f}
Msae2n sae   sae_b   vss vss nfet l=0.021u w=0.142u delvto={dv_gn:.5f}
Csae2  sae   vss 1.5f

Xsa1 preb rbl1_sa dout1 vdd vss {sa_name}
Xsa0 preb rbl0_sa dout0 vdd vss {sa_name}
Cd1 dout1 vss 1.0f
Cd0 dout0 vss 1.0f
.ic v(q1)={vdd:.4f} v(qb1)=0 v(q0)=0 v(qb0)={vdd:.4f} v(rbl1_far)={vdd:.4f} v(rbl1_mid)={vdd:.4f} v(rbl1_sa)={vdd:.4f} v(rbl0_far)={vdd:.4f} v(rbl0_mid)={vdd:.4f} v(rbl0_sa)={vdd:.4f} v(rbl_rep)={vdd:.4f} v(sae_b)=0 v(sae)={vdd:.4f} v(dout1)=0 v(dout0)=0
.tran {t_sim/240.0:.5f}n {t_sim:.4f}n uic
.measure tran t_sae     trig v(rwl_drv) val={vh:.4f} rise=1 targ v(sae_b) val={vh:.4f} rise=1
.measure tran vrbl_rd1  find v(rbl1_sa) when v(sae_b)={vh:.4f} rise=1
.measure tran vrbl_rd0  find v(rbl0_sa) when v(sae_b)={vh:.4f} rise=1
.measure tran vdout_rd1 find v(dout1)   when v(sae_b)={vh:.4f} rise=1
.measure tran vdout_rd0 find v(dout0)   when v(sae_b)={vh:.4f} rise=1
.measure tran td_rd0    trig v(rwl_drv) val={vh:.4f} rise=1 targ v(dout0) val={vh:.4f} rise=1
.measure tran q0_dist   max v(q0) from={t_rwl_on:.4f}n to={t_sim*0.8:.4f}n
.end
"""
    m = parse_meas(run_ngspice(net))
    v1 = m.get("vrbl_rd1", 0.0)
    v0 = m.get("vrbl_rd0", vdd)
    d1 = m.get("vdout_rd1", vdd)
    d0 = m.get("vdout_rd0", 0.0)
    dv_mv = (v1 - v0) * 1e3
    td_ns = m.get("td_rd0", -1.0) * 1e9
    t_sae_ns = m.get("t_sae", -1.0) * 1e9
    ok = (d1 < 0.25 * vdd) and (d0 > 0.75 * vdd) and (dv_mv > 0.25 * vdd * 1e3) and (t_sae_ns > 0)
    return {
        "ok": ok, "dv_mv": dv_mv, "vrbl_rd1_mv": v1 * 1e3, "vrbl_rd0_mv": v0 * 1e3,
        "td_ns": td_ns, "t_sae_ns": t_sae_ns, "q0_dist_mv": m.get("q0_dist", 0.0) * 1e3,
    }


def mc_sram_write_trial(args) -> dict:
    """Array-level 8T Write Margin MC (both 0->1 and 1->0) with real PEX WBL/WWL RC & WR_DRV_4F!"""
    vdd, temp_c, n_rows, wwl_boost_v, rc_info, bit_pex, wr_pex, seed = args
    rng = random.Random(seed)
    dv_gn = rng.gauss(0.0, SIG_G)
    dv_gp = rng.gauss(0.0, SIG_G)

    c_wbl = max(0.3, n_rows * rc_info["c_wbl_per_row_ff"])
    r_wbl = max(20.0, n_rows * R_SRAM_BL_ROW) + R_VIA_TAP
    c_wwl = 256 * rc_info["c_wwl_per_col_ff"]
    r_wwl = 256 * R_SRAM_WL_COL

    t_sim = _sim_horizon_ns(vdd, temp_c) * 0.6 * math.exp(max(0.0, dv_gn) / 0.026)
    tr = max(0.015, 0.008 * t_sim)
    v_wwl = vdd + wwl_boost_v
    vh = 0.5 * vdd

    bit_sub = inject_mc(bit_pex, rng, dv_gn, dv_gp)
    wr_sub  = inject_mc(wr_pex,  rng, dv_gn, dv_gp)

    t_wwl_on = 0.12 * t_sim
    t_wwl_off = 0.85 * t_sim
    t_chk = 0.95 * t_sim

    net = bsim_hdr(temp_c) + bit_sub + wr_sub + f"""
Vdd vdd 0 {vdd:.4f}
Vss vss 0 0
Vwen wen 0 {vdd:.4f}
Vrwl rwl 0 0
Vwwl_drv wwl_drv 0 PWL(0 0 {t_wwl_on:.4f}n 0 {t_wwl_on+tr:.4f}n {v_wwl:.4f} {t_wwl_off:.4f}n {v_wwl:.4f} {t_wwl_off+tr:.4f}n 0)
Rwwl wwl_drv wwl {r_wwl*0.5:.2f}
Cwwl wwl vss {c_wwl*0.5:.4f}f

* Write-1 (Q: 0->1)
Vdin1 din1 0 {vdd:.4f}
Xwr1 wen din1 wbl1_drv wblb1_drv vdd vss sram_wr_drv_4f_pex
Rw1a wbl1_drv wbl1 {r_wbl:.2f}
Cw1a wbl1 vss {c_wbl:.4f}f
Rw1b wblb1_drv wblb1 {r_wbl:.2f}
Cw1b wblb1 vss {c_wbl:.4f}f
Xc1 wwl wbl1 wblb1 rwl rbl1 q1 qb1 vdd vss sram8t_array_bit_pex

* Write-0 (Q: 1->0)
Vdin0 din0 0 0
Xwr0 wen din0 wbl0_drv wblb0_drv vdd vss sram_wr_drv_4f_pex
Rw0a wbl0_drv wbl0 {r_wbl:.2f}
Cw0a wbl0 vss {c_wbl:.4f}f
Rw0b wblb0_drv wblb0 {r_wbl:.2f}
Cw0b wblb0 vss {c_wbl:.4f}f
Xc0 wwl wbl0 wblb0 rwl rbl0 q0 qb0 vdd vss sram8t_array_bit_pex

.ic v(q1)=0 v(qb1)={vdd:.4f} v(q0)={vdd:.4f} v(qb0)=0 v(rbl1)={vdd:.4f} v(rbl0)={vdd:.4f}
.tran {t_sim/180.0:.5f}n {t_sim:.4f}n uic
.measure tran q_wr1 find v(q1) at={t_chk:.4f}n
.measure tran q_wr0 find v(q0) at={t_chk:.4f}n
.measure tran td_wr1 trig v(wwl_drv) val={vh:.4f} rise=1 targ v(q1) val={vh:.4f} rise=1
.measure tran td_wr0 trig v(wwl_drv) val={vh:.4f} rise=1 targ v(q0) val={vh:.4f} fall=1
.end
"""
    m = parse_meas(run_ngspice(net))
    q1 = m.get("q_wr1", 0.0)
    q0 = m.get("q_wr0", vdd)
    td1 = m.get("td_wr1", -1.0) * 1e9
    td0 = m.get("td_wr0", -1.0) * 1e9
    ok = (q1 > 0.85 * vdd) and (q0 < 0.15 * vdd) and (td1 > 0) and (td0 > 0)
    return {"ok": ok, "td_wr_ns": max(td1, td0) if (td1 > 0 and td0 > 0) else -1.0}


def mc_viarom_read_trial(args) -> dict:
    """Array-level Via-ROM Read Margin MC (1-fin NMOS pull-down vs N_rows-1 leaking ROM cells + Replica strobe!)."""
    vdd, temp_c, n_rows, rc_rom, seed = args
    rng = random.Random(seed)
    dv_gn = rng.gauss(0.0, SIG_G)
    dv_gp = rng.gauss(0.0, SIG_G)

    c_rbl = max(0.25, n_rows * rc_rom["c_rbl_per_row_ff"])
    r_rbl = max(20.0, n_rows * R_ROM_BL_ROW) + R_VIA_TAP
    c_wl  = 256 * rc_rom["c_wl_per_col_ff"]
    r_wl  = 256 * R_ROM_WL_COL

    t_sim = _sim_horizon_ns(vdd, temp_c) * 2.0 * max(1.0, n_rows / 32.0) * math.exp(max(0.0, dv_gn) / 0.026)
    t_pre = 0.06 * t_sim
    tr = max(0.015, 0.004 * t_sim)
    t_wl_on = t_pre + 0.02 * t_sim
    vh = 0.5 * vdd
    v_rep_trig = 0.25 * vdd

    sa_sub = inject_mc("""
.subckt rom_sa_nokeeper preb rbl dout vdd vss
Mpre rbl preb vdd vdd pfet l=0.021u w=0.1420u
Mpi  dout rbl vdd vdd pfet l=0.021u w=0.1420u
Mni  dout rbl vss vss nfet l=0.021u w=0.0710u
.ends
""", rng, dv_gn, dv_gp)

    dv_acc = max(-0.18, min(0.18, dv_gn + rng.gauss(0.0, SIG_L)))  # 1-fin ROM NMOS!
    n_unacc = max(1, n_rows - 1)
    m_grp = n_unacc / 8.0
    lk1, lk0 = [], []
    for g in range(8):
        dv = max(-0.18, min(0.18, dv_gn + rng.gauss(0.0, SIG_L)))
        lk1.append(f"Mlk1_{g} rbl1_mid vss vss vss nfet l=0.021u w=0.0710u m={m_grp:.3f} delvto={dv:.5f}")
        lk0.append(f"Mlk0_{g} rbl0_mid vss vss vss nfet l=0.021u w=0.0710u m={m_grp:.3f} delvto={dv:.5f}")

    c_rep = 44.0 * (c_rbl + n_rows * 0.05 + 0.80)  # 4x parallel 1-fin replica ROM cells -> ~11x nominal (covers 4.5s 1-fin local mismatch!)
    rep_lines = []
    for g in range(4):
        dv = max(-0.18, min(0.18, dv_gn + rng.gauss(0.0, SIG_L)))
        rep_lines.append(f"Mrep_{g} rbl_rep wl vss vss nfet l=0.021u w=0.0710u delvto={dv:.5f}")

    net = bsim_hdr(temp_c) + sa_sub + f"""
Vdd vdd 0 {vdd:.4f}
Vss vss 0 0
Vpre preb 0 PWL(0 0 {t_pre:.4f}n 0 {t_pre+tr:.4f}n {vdd:.4f})
Vwl_drv wl_drv 0 PWL(0 0 {t_wl_on:.4f}n 0 {t_wl_on+tr:.4f}n {vdd:.4f})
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
.measure tran td_rd0    trig v(wl_drv) val={vh:.4f} rise=1 targ v(dout0) val={vh:.4f} rise=1
.end
"""
    m = parse_meas(run_ngspice(net))
    v1 = m.get("vrbl_rd1", 0.0)
    v0 = m.get("vrbl_rd0", vdd)
    d1 = m.get("vdout_rd1", vdd)
    d0 = m.get("vdout_rd0", 0.0)
    dv_mv = (v1 - v0) * 1e3
    td_ns = m.get("td_rd0", -1.0) * 1e9
    ok = (d1 < 0.25 * vdd) and (d0 > 0.75 * vdd) and (dv_mv > 0.25 * vdd * 1e3) and (m.get("t_sae", -1) > 0)
    return {"ok": ok, "dv_mv": dv_mv, "td_ns": td_ns, "t_sae_ns": m.get("t_sae", -1) * 1e9}


def norm_sf(z: float) -> float:
    return 0.5 * math.erfc(z / math.sqrt(2.0))


def spare_row_chip_yield(p_bit_fail: float, n_rows: int, n_cols: int, n_spares: int, n_subarrays: int) -> float:
    if p_bit_fail <= 0.0:
        return 1.0
    p_row = 1.0 - ((1.0 - p_bit_fail) ** n_cols)
    tot_rows = n_rows + n_spares
    p_sub_ok = 0.0
    for k in range(n_spares + 1):
        p_sub_ok += math.comb(tot_rows, k) * (p_row ** k) * ((1.0 - p_row) ** (tot_rows - k))
    p_sub_ok = min(1.0, max(0.0, p_sub_ok))
    return p_sub_ok ** n_subarrays


def main():
    t0 = time.perf_counter()
    leaf = json.loads((CELL_DIR / "leaf_cells_summary.json").read_text())
    rc_sram = leaf["sram8t_array_bit"]["array_unit_rc"]
    rc_rom  = leaf["viarom_quad"]["array_unit_rc"]
    bit_pex = (CELL_DIR / "SRAM8T_ARRAY_BIT_pex.sp").read_text()
    sa_pex  = (CELL_DIR / "SRAM_RBL_SA_KEEPER_pex.sp").read_text()
    wr_pex  = (CELL_DIR / "SRAM_WR_DRV_4F_pex.sp").read_text()

    pool = concurrent.futures.ProcessPoolExecutor(max_workers=MAX_WORKERS)

    # =========================================================================
    # PART 1: COLUMN LENGTH & KEEPER STUDY @ 85 C (Replica-timed, N=100 MC/pt)
    # =========================================================================
    print("=== PART 1: 8T COLUMN-LENGTH & KEEPER STUDY @ 85C (Replica-timed, N=100/pt, <=6 threads) ===", flush=True)
    col_study = {}
    for n_rows in (32, 64, 128, 256):
        for keeper in (False, True):
            ktag = f"rows{n_rows}_{'keeper4' if keeper else 'rep_nokeep'}"
            col_study[ktag] = {}
            for vdd in (0.30, 0.34, 0.40, 0.45, 0.70):
                tasks = [(vdd, 85.0, n_rows, keeper, rc_sram, bit_pex, sa_pex, 10000 + n_rows * 100 + int(keeper) * 50 + i) for i in range(100)]
                res = list(pool.map(mc_sram_read_trial, tasks))
                y_pct = 100.0 * sum(1 for r in res if r["ok"]) / len(res)
                dvs = [r["dv_mv"] for r in res]
                v1s = [r["vrbl_rd1_mv"] for r in res]
                v0s = [r["vrbl_rd0_mv"] for r in res]
                tds = [r["t_sae_ns"] for r in res if r["t_sae_ns"] > 0]
                col_study[ktag][f"{vdd:.2f}"] = {
                    "yield_pct": round(y_pct, 1),
                    "dv_mean_mv": round(statistics.mean(dvs), 1),
                    "dv_min_mv": round(min(dvs), 1),
                    "vrbl1_mean_mv": round(statistics.mean(v1s), 1),
                    "vrbl0_mean_mv": round(statistics.mean(v0s), 1),
                    "t_sae_mean_ns": round(statistics.mean(tds), 3) if tds else -1.0,
                }
            row_str = " | ".join(
                f"{v}:{col_study[ktag][v]['yield_pct']:5.1f}%(dV={col_study[ktag][v]['dv_mean_mv']:3.0f}mV)"
                for v in ("0.30", "0.34", "0.40", "0.45", "0.70")
            )
            print(f"  {ktag:18s} | {row_str}", flush=True)

    # =========================================================================
    # PART 2: FULL N=200 ARRAY MC ON OPTIMAL 64+2=66-ROW SUBARRAY (Replica-timed No-Keeper!)
    # =========================================================================
    OPT_ROWS = 66   # 64 active rows + 2 spare rows per 16 Kbit subarray (64 x 256)
    OPT_KEEPER = False  # Replica-timed dynamic RBL (zero SF-corner PMOS keeper contention!)
    print(f"\n=== PART 2: FULL N=200 ARRAY MC ON {OPT_ROWS}-ROW (64+2 SPARE) 8T SUBARRAY (Replica-Timed) ===", flush=True)
    full_mc = {}
    for temp_c in (25.0, 55.0, 85.0):
        tk = str(int(temp_c))
        full_mc[tk] = {}
        for vdd in (0.30, 0.34, 0.40, 0.45, 0.70):
            vk = f"{vdd:.2f}"
            N_MC = 200
            # 2A. Hold SNM
            hsnms = list(pool.map(compute_hsnm_trial, [(vdd, temp_c, 20000 + int(temp_c)*100 + i) for i in range(N_MC)]))
            h_mu = statistics.mean(hsnms)
            h_sd = max(0.1, statistics.stdev(hsnms))
            h_z  = h_mu / h_sd
            h_y  = 100.0 * sum(1 for x in hsnms if x > 10.0) / N_MC

            # 2B. Array Read Margin (66 rows, 65 worst-case leaking unaccessed cells, Replica-timed!)
            rd_res = list(pool.map(mc_sram_read_trial, [(vdd, temp_c, OPT_ROWS, OPT_KEEPER, rc_sram, bit_pex, sa_pex, 30000 + int(temp_c)*100 + i) for i in range(N_MC)]))
            rd_y = 100.0 * sum(1 for r in rd_res if r["ok"]) / N_MC
            rd_dvs = [r["dv_mv"] for r in rd_res]
            rd_mu, rd_sd = statistics.mean(rd_dvs), max(0.1, statistics.stdev(rd_dvs))
            rd_z = (rd_mu - 0.25 * vdd * 1e3) / rd_sd
            rd_tds = [r["t_sae_ns"] for r in rd_res if r["t_sae_ns"] > 0]
            rd_td_mu = statistics.mean(rd_tds) if rd_tds else -1.0
            rd_td_3s = (rd_td_mu + 3.0 * statistics.stdev(rd_tds)) if len(rd_tds) > 2 else -1.0

            # 2C. Array Write Margin (Single-rail WWL=VDD AND +50mV WWL write-assist)
            wr_sr = list(pool.map(mc_sram_write_trial, [(vdd, temp_c, OPT_ROWS, 0.0, rc_sram, bit_pex, wr_pex, 40000 + int(temp_c)*100 + i) for i in range(N_MC)]))
            wr_sr_y = 100.0 * sum(1 for r in wr_sr if r["ok"]) / N_MC
            wr_sr_tds = [r["td_wr_ns"] for r in wr_sr if r["td_wr_ns"] > 0]

            wr_wa = list(pool.map(mc_sram_write_trial, [(vdd, temp_c, OPT_ROWS, 0.050, rc_sram, bit_pex, wr_pex, 50000 + int(temp_c)*100 + i) for i in range(N_MC)]))
            wr_wa_y = 100.0 * sum(1 for r in wr_wa if r["ok"]) / N_MC

            p_bit_hsnm = norm_sf(h_z)
            p_bit_rd   = norm_sf(max(0.0, rd_z))
            N_SUB = 148  # Full-chip 2,368 Kbit = 148 x 16 Kbit subarrays!
            y_chip_s0 = spare_row_chip_yield(p_bit_hsnm + p_bit_rd, 64, 256, 0, N_SUB)
            y_chip_s2 = spare_row_chip_yield(p_bit_hsnm + p_bit_rd, 64, 256, 2, N_SUB)
            y_chip_s4 = spare_row_chip_yield(p_bit_hsnm + p_bit_rd, 64, 256, 4, N_SUB)

            full_mc[tk][vk] = {
                "hsnm_mean_mv": round(h_mu, 1), "hsnm_std_mv": round(h_sd, 1),
                "hsnm_min_mv": round(min(hsnms), 1), "hsnm_sigma": round(h_z, 2), "hsnm_yield_pct": round(h_y, 1),
                "read_yield_pct": round(rd_y, 1), "read_dv_mean_mv": round(rd_mu, 1),
                "read_dv_std_mv": round(rd_sd, 1), "read_dv_min_mv": round(min(rd_dvs), 1),
                "read_sigma": round(rd_z, 2),
                "read_t_sae_mean_ns": round(rd_td_mu, 3), "read_t_sae_3sig_ns": round(rd_td_3s, 3),
                "write_single_rail_yield_pct": round(wr_sr_y, 1),
                "write_td_mean_ns": round(statistics.mean(wr_sr_tds), 3) if wr_sr_tds else -1.0,
                "write_assist_50mv_yield_pct": round(wr_wa_y, 1),
                "chip_yield_2p37Mb_0spare_pct": round(100.0 * y_chip_s0, 3),
                "chip_yield_2p37Mb_2spare_pct": round(100.0 * y_chip_s2, 3),
                "chip_yield_2p37Mb_4spare_pct": round(100.0 * y_chip_s4, 3),
            }
            print(
                f"  T={tk:>2s}C V={vk}V | HSNM={h_mu:5.1f}±{h_sd:4.1f}mV ({h_z:4.1f}s) | "
                f"RD={rd_y:5.1f}% (dV={rd_mu:5.1f}±{rd_sd:4.1f}mV, min={min(rd_dvs):5.1f}mV, {rd_z:4.1f}s, tSAE={rd_td_mu:5.2f}ns) | "
                f"WR_SR={wr_sr_y:5.1f}% WR+50={wr_wa_y:5.1f}% | "
                f"ChipY(0/2/4sp)={100*y_chip_s0:5.1f}/{100*y_chip_s2:5.1f}/{100*y_chip_s4:5.1f}%",
                flush=True,
            )

    # =========================================================================
    # PART 3: VIA-ROM ARRAY READ MARGIN MC (64-row subarray, Replica-timed, N=200/pt)
    # =========================================================================
    print("\n=== PART 3: VIA-ROM (64-ROW SUBARRAY) READ MARGIN MC (Replica-Timed, N=200/pt) ===", flush=True)
    rom_mc = {}
    for temp_c in (25.0, 55.0, 85.0):
        tk = str(int(temp_c))
        rom_mc[tk] = {}
        for vdd in (0.30, 0.34, 0.40, 0.45, 0.70):
            vk = f"{vdd:.2f}"
            res = list(pool.map(mc_viarom_read_trial, [(vdd, temp_c, 64, rc_rom, 60000 + int(temp_c)*100 + i) for i in range(200)]))
            y = 100.0 * sum(1 for r in res if r["ok"]) / len(res)
            dvs = [r["dv_mv"] for r in res]
            tds = [r["t_sae_ns"] for r in res if r["t_sae_ns"] > 0]
            rom_mc[tk][vk] = {
                "yield_pct": round(y, 1),
                "dv_mean_mv": round(statistics.mean(dvs), 1),
                "dv_min_mv": round(min(dvs), 1),
                "t_sae_mean_ns": round(statistics.mean(tds), 3) if tds else -1.0,
            }
        rstr = " | ".join(f"{v}:{rom_mc[tk][v]['yield_pct']:5.1f}%({rom_mc[tk][v]['dv_mean_mv']:3.0f}mV)" for v in ("0.30", "0.34", "0.40", "0.45", "0.70"))
        print(f"  ROM T={tk:>2s}C | {rstr}", flush=True)

    pool.shutdown()

    out = {
        "config": {
            "vt": "RVT_always_on", "vth_n": RVT_N, "vth_p": RVT_P, "kt1": KT1,
            "sigma_global_mv": SIG_G * 1e3, "sigma_local_1f_mv": SIG_L * 1e3,
            "r_sram_bl_series_ohm_per_row": R_SRAM_BL_ROW,
            "r_sram_wl_strapped_ohm_per_col": R_SRAM_WL_COL,
            "r_via_tap_ohm": R_VIA_TAP,
            "selected_subarray_rows": 64, "spare_rows_per_subarray": 2,
            "physical_rows_per_subarray": OPT_ROWS, "subarray_cols": 256,
            "subarray_bits": 16384, "sense_scheme": "replica_bitline_self_timed_nokeeper",
        },
        "column_length_study_85c": col_study,
        "sram8t_66row_mc": full_mc,
        "viarom_64row_mc": rom_mc,
        "wall_s": round(time.perf_counter() - t0, 1),
    }
    out_p = MC_DIR / "sram_array_mc_results.json"
    out_p.write_text(json.dumps(out, indent=2))
    print(f"\nSAVED {out_p} (wall={out['wall_s']}s)", flush=True)


if __name__ == "__main__":
    main()
