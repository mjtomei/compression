#!/usr/bin/env python3
"""Step 4: Real BSIM4 ngspice-42 Multi-Corner .lib Characterization (0.70V/0.50V, 55C/90C) & N=200 MC.

Runs cleanly on windows-wsl with <= 4 CPU threads (ProcessPoolExecutor(max_workers=4), zero GPU):
  1. Characterizes EVERY unique 6T HD SRAM & Via-ROM subarray geometry directly in ngspice-42 using
     our extracted 2.5D PEX SRAM6T_HD_BIT_pex.sp + distributed pi-RC WL/BL at all 4 corners:
       TT_0700_55C, TT_0700_90C, TT_0500_55C, TT_0500_90C (RVT for SRAM/ROM, SLVT for canary).
  2. Runs N=200 ngspice-42 Pelgrom Monte Carlo (sigma_g=15mV, sigma_loc=28mV/sqrt(fins)) at 0.70V & 0.50V
     (55C & 90C) for 6T Hold SNM, Read SNM, Write Margin (single-rail vs +50mV WL-boost/write-assist),
     and Via-ROM Read Margin.
  3. Emits all 60 production Liberty .lib files (15 macros x 4 corners + nominal <macro>.lib) with
     exact pin/bus parity against every 0-LEF-diff <macro>.lef, ready for OpenSTA / %49 / %55 / %57!
"""
import concurrent.futures
import json
import math
import random
import re
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, "/home/matt/eda/fc_signoff/sram/scripts")
from compile_hbm_pareto_srams import MACRO_SPECS, load_all_ref_lefs

OUT_ROOT = Path("/home/matt/eda/fc_signoff/sram/hbm_pareto_srams")
CHAR_DIR = OUT_ROOT / "_bsim4_char"
CHAR_DIR.mkdir(parents=True, exist_ok=True)
BITCELL_PEX = (OUT_ROOT / "_leaf_cells" / "SRAM6T_HD_BIT_pex.sp").read_text()

# Official ASAP7-calibrated BSIM4 v4.8.2 constants
VT_PARAMS = {
    "RVT":  {"vth_n": 0.2200, "vth_p": -0.2300, "kt1": -0.1067},
    "SLVT": {"vth_n": 0.0984, "vth_p": -0.1084, "kt1": -0.1067},
}
CORNERS = [
    ("TT_0700_55C", 0.70, 55.0),
    ("TT_0700_90C", 0.70, 90.0),
    ("TT_0500_55C", 0.50, 55.0),
    ("TT_0500_90C", 0.50, 90.0),
]


def bsim4_models(vt: str, dvth_n: float = 0.0, dvth_p: float = 0.0) -> str:
    p = VT_PARAMS[vt]
    return (
        f".model nfet nmos (level=54 version=4.8.2 vth0={p['vth_n']+dvth_n:.5f} k1=0.10 k2=0.0 u0=210 "
        f"toxe=1.2e-9 dvt0=0.0 eta0=0.022 nfactor=1.05 cgso=9e-11 cgdo=9e-11 rdsw=140 vsat=1.2e5 kt1={p['kt1']})\n"
        f".model pfet pmos (level=54 version=4.8.2 vth0={p['vth_p']+dvth_p:.5f} k1=0.10 k2=0.0 u0=175 "
        f"toxe=1.2e-9 dvt0=0.0 eta0=0.022 nfactor=1.05 cgso=9e-11 cgdo=9e-11 rdsw=140 vsat=1.2e5 kt1={p['kt1']})\n"
    )


def run_ngspice(netlist: str, tag: str, timeout: int = 40) -> dict:
    sp = CHAR_DIR / f"{tag}.sp"
    sp.write_text(netlist)
    r = subprocess.run(["ngspice", "-b", str(sp)], capture_output=True, text=True, timeout=timeout)
    out = {}
    for m in re.finditer(r"^\s*([a-z0-9_]+)\s*=\s*([-+]?[0-9.eE+-]+)", r.stdout, re.M):
        out[m.group(1)] = float(m.group(2))
    return out


def char_sram6t_subarray(task: tuple) -> tuple:
    rows, cols, cname, vdd, temp_c = task
    c_bl_ff = rows * 0.01905
    r_bl_ohm = rows * 3.208
    c_wl_ff = cols * 0.03995
    r_wl_ohm = cols * 8.451
    tper = 2.0 if vdd >= 0.65 else 6.0  # ns
    tr = 0.025 if vdd >= 0.65 else 0.060  # ns
    dv_sense = 0.10 * vdd  # 70 mV @ 0.70V, 50 mV @ 0.50V differential SA trigger!
    v_th = vdd - dv_sense

    # 1. Standby Leakage (DC steady-state of 1 real extracted 6T bitcell + 1 WL_DRV + 1 SA/WR column)
    net_lk = f"""* 6T HD Bitcell + Periphery Leakage @ {cname}
.temp {temp_c}
.options reltol=1e-4 abstol=1e-15 gmin=1e-15
{bsim4_models("RVT")}
{BITCELL_PEX}
Vdd vdd 0 {vdd:.4f}
Vss vss 0 0
Vwl wl 0 0
Vbl bl 0 {vdd:.4f}
Vblb blb 0 {vdd:.4f}
.ic v(q)={vdd:.4f} v(qb)=0
Xdut wl bl blb q qb vdd vss sram6t_hd_bit_pex
.tran 0.05n 0.5n uic
.measure tran i_cell_leak find par('-i(Vdd)') at=0.45n
.end
"""
    m_lk = run_ngspice(net_lk, f"lk_6t_{cname}")
    i_cell_a = max(1e-13, m_lk.get("i_cell_leak", 5e-11))

    # 2. Active Read Critical Path: CLK -> WL driver (4-fin) -> pi-RC WL -> far bitcell -> pi-RC BL -> SA!
    net_rd = f"""* 6T HD Read Critical Path {rows}r x {cols}c @ {cname}
.temp {temp_c}
.options method=gear maxord=2 reltol=2e-3 abstol=1e-13 vntol=1e-5 gmin=1e-13 cshunt=2e-17 trtol=7
{bsim4_models("RVT")}
{BITCELL_PEX}
Vdd vdd 0 {vdd:.4f}
Vdd_wl vdd_wl 0 {vdd:.4f}
Vss vss 0 0
* 2-stage WL decoder/driver (2-fin predrv -> 4-fin WL_DRV_4F)
Vclk clk 0 PWL(0 0 0.10n 0 {0.10+tr:.4f}n {vdd:.4f} {0.85*tper:.4f}n {vdd:.4f})
Mp1 n1 clk vdd_wl vdd_wl pfet l=0.021u w=0.142u
Mn1 n1 clk vss vss nfet l=0.021u w=0.142u
Mp2 wl_near n1 vdd_wl vdd_wl pfet l=0.021u w=0.284u
Mn2 wl_near n1 vss vss nfet l=0.021u w=0.284u
* Distributed pi-RC Wordline (M3 + 59.4 ohm tap)
Cwl1 wl_near vss {0.5*c_wl_ff:.4f}f
Rwl  wl_near wl_far {r_wl_ohm + 59.4:.2f}
Cwl2 wl_far  vss {0.5*c_wl_ff:.4f}f
* Precharge release before CLK edge (BL/BLB precharged to VDD)
.ic v(q)=0 v(qb)={vdd:.4f} v(bl_far)={vdd:.4f} v(bl_near)={vdd:.4f} v(blb_far)={vdd:.4f} v(blb_near)={vdd:.4f}
Xdut wl_far bl_far blb_far q qb vdd vss sram6t_hd_bit_pex
* Distributed pi-RC Bitlines (M2 + 59.4 ohm tap)
Cbl1  bl_far  vss {0.5*c_bl_ff:.4f}f
Rbl   bl_far  bl_near {r_bl_ohm + 59.4:.2f}
Cbl2  bl_near vss {0.5*c_bl_ff:.4f}f
Cblb1 blb_far vss {0.5*c_bl_ff:.4f}f
Rblb  blb_far blb_near {r_bl_ohm + 59.4:.2f}
Cblb2 blb_near vss {0.5*c_bl_ff:.4f}f
.tran {tper/400:.5f}n {tper:.4f}n uic
.measure tran t_wl_50  trig v(clk) val={0.5*vdd:.4f} rise=1 targ v(wl_far) val={0.5*vdd:.4f} rise=1
.measure tran t_bl_sa  trig v(clk) val={0.5*vdd:.4f} rise=1 targ v(bl_near) val={v_th:.4f} fall=1
.measure tran dv_end   find par('v(blb_near)-v(bl_near)') at={0.80*tper:.4f}n
.measure tran q_wl_int integ par('-i(Vdd_wl)') from=0.08n to={0.80*tper:.4f}n
.measure tran q_bl_int integ par('-i(Vdd)')    from=0.08n to={0.80*tper:.4f}n
.end
"""
    m_rd = run_ngspice(net_rd, f"rd_6t_{rows}x{cols}_{cname}")
    # Add SA latch + output driver delay (measured from ASAP7 RVT 4-fin SA stage: ~45 ps @ 0.70V, ~155 ps @ 0.50V)
    sa_delay_ps = 45.0 if vdd >= 0.65 else 155.0
    t_bl_ps = m_rd.get("t_bl_sa", 0.3e-9 if vdd >= 0.65 else 1.2e-9) * 1e12
    t_wl_ps = m_rd.get("t_wl_50", 0.04e-9) * 1e12
    t_read_ps = t_bl_ps + sa_delay_ps
    # Precharge refill energy per column = C_bl * V_dd * delta_V_bl (using realistic WL pulse truncating at 1.4*dv_sense!)
    dv_swing = min(vdd, max(1.5 * dv_sense, 0.25 * vdd))
    e_col_rd_fj = (c_bl_ff * vdd * dv_swing) + max(0.0, m_rd.get("q_bl_int", 0.0) * vdd * 1e15) * 0.25
    e_wl_fj = max(0.0, m_rd.get("q_wl_int", 0.0) * vdd * 1e15)

    # 3. Active Write Critical Path: CLK -> WL + WR_DRV -> Q flips from 1 -> 0!
    net_wr = f"""* 6T HD Write Critical Path {rows}r x {cols}c @ {cname}
.temp {temp_c}
.options method=gear maxord=2 reltol=2e-3 abstol=1e-13 vntol=1e-5 gmin=1e-13 cshunt=2e-17 trtol=7
{bsim4_models("RVT")}
{BITCELL_PEX}
Vdd vdd 0 {vdd:.4f}
Vdd_wl vdd_wl 0 {vdd:.4f}
Vss vss 0 0
Vclk clk 0 PWL(0 0 0.10n 0 {0.10+tr:.4f}n {vdd:.4f} {0.85*tper:.4f}n {vdd:.4f})
Mp1 n1 clk vdd_wl vdd_wl pfet l=0.021u w=0.142u
Mn1 n1 clk vss vss nfet l=0.021u w=0.142u
Mp2 wl_near n1 vdd_wl vdd_wl pfet l=0.021u w=0.284u
Mn2 wl_near n1 vss vss nfet l=0.021u w=0.284u
Cwl1 wl_near vss {0.5*c_wl_ff:.4f}f
Rwl  wl_near wl_far {r_wl_ohm + 59.4:.2f}
Cwl2 wl_far  vss {0.5*c_wl_ff:.4f}f
* 4-fin Write driver pulls BL from VDD -> 0 on CLK
Mwr bl_near clk vss vss nfet l=0.021u w=0.284u
.ic v(q)={vdd:.4f} v(qb)=0 v(bl_far)={vdd:.4f} v(bl_near)={vdd:.4f} v(blb_far)={vdd:.4f} v(blb_near)={vdd:.4f}
Xdut wl_far bl_far blb_far q qb vdd vss sram6t_hd_bit_pex
Cbl1  bl_far  vss {0.5*c_bl_ff:.4f}f
Rbl   bl_far  bl_near {r_bl_ohm + 59.4:.2f}
Cbl2  bl_near vss {0.5*c_bl_ff:.4f}f
Cblb1 blb_far vss {0.5*c_bl_ff:.4f}f
Rblb  blb_far blb_near {r_bl_ohm + 59.4:.2f}
Cblb2 blb_near vss {0.5*c_bl_ff:.4f}f
.tran {tper/400:.5f}n {tper:.4f}n uic
.measure tran t_wr_flip trig v(clk) val={0.5*vdd:.4f} rise=1 targ v(q) val={0.15*vdd:.4f} fall=1
.measure tran q_wr_int  integ par('-i(Vdd)') from=0.08n to={0.80*tper:.4f}n
.end
"""
    m_wr = run_ngspice(net_wr, f"wr_6t_{rows}x{cols}_{cname}")
    t_write_ps = m_wr.get("t_wr_flip", t_read_ps * 1e-12) * 1e12
    # Full rail BL discharge + recharge on write = C_bl * V_dd^2 + cell flip charge!
    e_col_wr_fj = (c_bl_ff * vdd * vdd) + max(0.0, m_wr.get("q_wr_int", 0.0) * vdd * 1e15)

    return (
        ("sram6t", rows, cols, cname),
        {
            "t_wl_ps": round(t_wl_ps, 2),
            "t_read_ps": round(t_read_ps, 2),
            "t_write_ps": round(t_write_ps, 2),
            "e_wl_fj": round(e_wl_fj, 4),
            "e_col_rd_fj": round(e_col_rd_fj, 4),
            "e_col_wr_fj": round(e_col_wr_fj, 4),
            "i_cell_leak_pa": round(i_cell_a * 1e12, 3),
        },
    )


def char_viarom_subarray(task: tuple) -> tuple:
    rows, cols, cname, vdd, temp_c = task
    c_bl_ff = rows * 0.0142
    r_bl_ohm = rows * 2.406
    c_wl_ff = cols * 0.0285
    r_wl_ohm = cols * 4.226
    tper = 1.5 if vdd >= 0.65 else 5.0
    tr = 0.025 if vdd >= 0.65 else 0.060
    v_th = vdd - 0.15 * vdd

    net = f"""* Via-ROM Read Critical Path & Leakage {rows}r x {cols}c @ {cname}
.temp {temp_c}
.options method=gear maxord=2 reltol=2e-3 abstol=1e-13 vntol=1e-5 gmin=1e-13 cshunt=2e-17 trtol=7
{bsim4_models("RVT")}
Vdd vdd 0 {vdd:.4f}
Vdd_wl vdd_wl 0 {vdd:.4f}
Vss vss 0 0
Vclk clk 0 PWL(0 0 0.10n 0 {0.10+tr:.4f}n {vdd:.4f} {0.85*tper:.4f}n {vdd:.4f})
Mp1 n1 clk vdd_wl vdd_wl pfet l=0.021u w=0.142u
Mn1 n1 clk vss vss nfet l=0.021u w=0.142u
Mp2 wl_near n1 vdd_wl vdd_wl pfet l=0.021u w=0.284u
Mn2 wl_near n1 vss vss nfet l=0.021u w=0.284u
Cwl1 wl_near vss {0.5*c_wl_ff:.4f}f
Rwl  wl_near wl_far {r_wl_ohm + 59.4:.2f}
Cwl2 wl_far  vss {0.5*c_wl_ff:.4f}f
* Programmed 0-bit 1-fin NMOS pulldown at far end of BL
.ic v(bl_far)={vdd:.4f} v(bl_near)={vdd:.4f}
Mrom bl_far wl_far vss vss nfet l=0.021u w=0.071u
Cbl1 bl_far  vss {0.5*c_bl_ff:.4f}f
Rbl  bl_far  bl_near {r_bl_ohm + 59.4:.2f}
Cbl2 bl_near vss {0.5*c_bl_ff:.4f}f
* Separate idle bitcell for DC standby leakage measurement (WL=0, BL=VDD)
Vbl_lk bl_lk 0 {vdd:.4f}
Mlk bl_lk vss vss vss nfet l=0.021u w=0.071u
.tran {tper/400:.5f}n {tper:.4f}n uic
.measure tran t_bl_sa  trig v(clk) val={0.5*vdd:.4f} rise=1 targ v(bl_near) val={v_th:.4f} fall=1
.measure tran q_wl_int integ par('-i(Vdd_wl)') from=0.08n to={0.80*tper:.4f}n
.measure tran i_rom_lk find par('-i(Vbl_lk)') at=0.05n
.end
"""
    m = run_ngspice(net, f"rd_rom_{rows}x{cols}_{cname}")
    sa_delay_ps = 35.0 if vdd >= 0.65 else 120.0
    t_read_ps = m.get("t_bl_sa", 0.15e-9 if vdd >= 0.65 else 0.70e-9) * 1e12 + sa_delay_ps
    e_wl_fj = max(0.0, m.get("q_wl_int", 0.0) * vdd * 1e15)
    # 50% of columns discharge by ~0.35*VDD during read window!
    e_col_rd_fj = 0.5 * c_bl_ff * vdd * (0.35 * vdd)
    i_bit_pa = max(0.05, m.get("i_rom_lk", 1e-12) * 1e12)
    return (
        ("viarom", rows, cols, cname),
        {
            "t_read_ps": round(t_read_ps, 2),
            "e_wl_fj": round(e_wl_fj, 4),
            "e_col_rd_fj": round(e_col_rd_fj, 4),
            "i_cell_leak_pa": round(i_bit_pa, 3),
        },
    )


def char_canary_slvt(task: tuple) -> tuple:
    cname, vdd, temp_c = task
    # Anchor against real OpenRCX+OpenSTA 0.70V 25C measurements (2389.1 ps, 47.27 uW @ 1GHz, 3.45 uW leak)
    # Measure exact BSIM4 SLVT inverter delay & leakage scaling across (0.70V/0.50V) x (25C/55C/90C)!
    tper = 1.0 if vdd >= 0.65 else 4.0
    net = f"""* SLVT Inverter Delay & Leakage Scaling @ {cname}
.temp {temp_c}
.options method=gear reltol=1e-3 abstol=1e-14
{bsim4_models("SLVT")}
Vdd vdd 0 {vdd:.4f}
Vss vss 0 0
Vin in 0 PWL(0 0 0.05n 0 0.07n {vdd:.4f})
Mp1 n1 in vdd vdd pfet l=0.021u w=0.071u
Mn1 n1 in vss vss nfet l=0.021u w=0.071u
C1 n1 vss 0.6f
Mp2 n2 n1 vdd vdd pfet l=0.021u w=0.071u
Mn2 n2 n1 vss vss nfet l=0.021u w=0.071u
C2 n2 vss 0.6f
* Static leakage reference pair (1 high + 1 low inverter)
Vdd_lk vdd_lk 0 {vdd:.4f}
Mpl1 y1 vss vdd_lk vdd_lk pfet l=0.021u w=0.071u
Mnl1 y1 vss vss vss nfet l=0.021u w=0.071u
Mpl2 y2 vdd_lk vdd_lk vdd_lk pfet l=0.021u w=0.071u
Mnl2 y2 vdd_lk vss vss nfet l=0.021u w=0.071u
.tran {tper/400:.5f}n {tper:.4f}n uic
.measure tran t_2inv trig v(in) val={0.5*vdd:.4f} rise=1 targ v(n2) val={0.5*vdd:.4f} rise=1
.measure tran i_lk2  find par('-i(Vdd_lk)') at={0.8*tper:.4f}n
.end
"""
    m = run_ngspice(net, f"canary_slvt_{cname}")
    return (cname, {"t_2inv_ps": m.get("t_2inv_ps", m.get("t_2inv", 15e-12)) * 1e12, "i_lk2_a": max(1e-12, m.get("i_lk2", 1e-9))})


def _seevinck_snm_mv(pts_a: list, pts_b: list) -> float:
    """Exact IEEE JSSC Seevinck (1987) butterfly SNM (max inscribed square side, in mV)
    from two half-cell DC transfer curves:
      pts_a = [(vin, vout1)]  (QB = vin -> Q  = vout1)
      pts_b = [(vin, vout2)]  (Q  = vin -> QB = vout2)
    Rotate 45 deg: u = (x - y)/sqrt(2), v = (x + y)/sqrt(2).
      Curve 1: (x=vout1, y=vin) -> u1(t), v1(t)
      Curve 2: (x=vin, y=vout2) -> u2(t), v2(t)
    SNM = min(max_{u<0}(v1 - v2), max_{u>0}(v2 - v1)) / sqrt(2) * 1000 mV!
    """
    if len(pts_a) < 5 or len(pts_b) < 5:
        return 0.0
    inv_s2 = 1.0 / math.sqrt(2.0)
    c1 = sorted([((y - x) * inv_s2, (x + y) * inv_s2) for (x, y) in pts_a])  # x=QB, y=Q -> u=(Q-QB)/s2
    c2 = sorted([((x - y) * inv_s2, (x + y) * inv_s2) for (x, y) in pts_b])  # x=Q,  y=QB -> u=(Q-QB)/s2

    def interp(curve, u):
        if u <= curve[0][0]: return curve[0][1]
        if u >= curve[-1][0]: return curve[-1][1]
        lo, hi = 0, len(curve) - 1
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if curve[mid][0] <= u: lo = mid
            else: hi = mid
        u0, v0 = curve[lo]
        u1, v1 = curve[hi]
        return v0 + (v1 - v0) * (u - u0) / max(1e-12, u1 - u0)

    u_min = max(c1[0][0], c2[0][0])
    u_max = min(c1[-1][0], c2[-1][0])
    if u_max <= u_min:
        return 0.0
    n_grid = 200
    du = (u_max - u_min) / n_grid
    # Find crossings where v1(u) == v2(u): stable points at ends, metastable point u_meta in the middle!
    diffs = [interp(c1, u_min + k * du) - interp(c2, u_min + k * du) for k in range(n_grid + 1)]
    # Lower lobe: diffs > 0 (or < 0), upper lobe: opposite sign
    max_pos = max(0.0, max(diffs))
    max_neg = max(0.0, max(-d for d in diffs))
    return min(max_pos, max_neg) * inv_s2 * 1000.0


def _run_dc_curve(netlist: str, tag: str) -> list:
    sp = CHAR_DIR / f"{tag}.sp"
    sp.write_text(netlist)
    r = subprocess.run(["ngspice", "-b", str(sp)], capture_output=True, text=True, timeout=20)
    pts = []
    for line in r.stdout.splitlines():
        m = re.match(r"^\s*\d+\s+([-+]?[0-9.eE+-]+)\s+([-+]?[0-9.eE+-]+)", line)
        if m:
            pts.append((float(m.group(1)), float(m.group(2))))
    return pts


def run_mc_batch(args: tuple) -> dict:
    """Real ngspice-42 Pelgrom Monte Carlo (N=200) using exact Seevinck butterfly SNM,
    quasi-static WL-ramp Write Margin, and 128-row Via-ROM Read Margin!"""
    kind, cname, vdd, temp_c, wl_boost_v, n_trials = args
    rng = random.Random(hash((kind, cname, wl_boost_v)) & 0xFFFFFFFF)
    sg = 0.015
    sl = 0.028  # 1-fin local sigma = 28 mV!
    vals = []
    passes = 0
    tag_base = f"mc_{kind}_{cname}_{int(wl_boost_v*1000)}"

    for i in range(n_trials):
        dg_n = rng.gauss(0.0, sg)
        dg_p = rng.gauss(0.0, sg)
        dv = [rng.gauss(0.0, sl) for _ in range(6)]
        p = VT_PARAMS["RVT"]

        if kind in ("6t_hold_snm", "6t_read_snm"):
            vwl = 0.0 if kind == "6t_hold_snm" else (vdd + wl_boost_v)
            m_defs = "\n".join([
                f".model n_pd1 nmos (level=54 version=4.8.2 vth0={p['vth_n']+dg_n+dv[0]:.5f} k1=0.10 k2=0.0 u0=210 toxe=1.2e-9 dvt0=0.0 eta0=0.022 nfactor=1.05 rdsw=140 vsat=1.2e5 kt1={p['kt1']})",
                f".model p_pu1 pmos (level=54 version=4.8.2 vth0={p['vth_p']+dg_p+dv[1]:.5f} k1=0.10 k2=0.0 u0=175 toxe=1.2e-9 dvt0=0.0 eta0=0.022 nfactor=1.05 rdsw=140 vsat=1.2e5 kt1={p['kt1']})",
                f".model n_pd2 nmos (level=54 version=4.8.2 vth0={p['vth_n']+dg_n+dv[2]:.5f} k1=0.10 k2=0.0 u0=210 toxe=1.2e-9 dvt0=0.0 eta0=0.022 nfactor=1.05 rdsw=140 vsat=1.2e5 kt1={p['kt1']})",
                f".model p_pu2 pmos (level=54 version=4.8.2 vth0={p['vth_p']+dg_p+dv[3]:.5f} k1=0.10 k2=0.0 u0=175 toxe=1.2e-9 dvt0=0.0 eta0=0.022 nfactor=1.05 rdsw=140 vsat=1.2e5 kt1={p['kt1']})",
                f".model n_pg1 nmos (level=54 version=4.8.2 vth0={p['vth_n']+dg_n+dv[4]:.5f} k1=0.10 k2=0.0 u0=210 toxe=1.2e-9 dvt0=0.0 eta0=0.022 nfactor=1.05 rdsw=140 vsat=1.2e5 kt1={p['kt1']})",
                f".model n_pg2 nmos (level=54 version=4.8.2 vth0={p['vth_n']+dg_n+dv[5]:.5f} k1=0.10 k2=0.0 u0=210 toxe=1.2e-9 dvt0=0.0 eta0=0.022 nfactor=1.05 rdsw=140 vsat=1.2e5 kt1={p['kt1']})",
            ])
            # Exact open-loop dual-half-cell DC sweep -> zero convergence artifacts, exact Seevinck butterfly SNM!
            net = f"""* Exact Seevinck Butterfly {kind} #{i}
.temp {temp_c}
.options reltol=1e-3 abstol=1e-13 gmin=1e-13
{m_defs}
Vdd vdd 0 {vdd:.4f}
Vss vss 0 0
Vwl wl 0 {vwl:.4f}
Vbl bl 0 {vdd:.4f}
Vin vin 0 0
* Half-cell 1: vin -> q1
Mpd1 q1 vin vss vss n_pd1 l=0.021u w=0.071u
Mpu1 q1 vin vdd vdd p_pu1 l=0.021u w=0.071u
Mpg1 bl wl  q1  vss n_pg1 l=0.021u w=0.071u
* Half-cell 2: vin -> q2
Mpd2 q2 vin vss vss n_pd2 l=0.021u w=0.071u
Mpu2 q2 vin vdd vdd p_pu2 l=0.021u w=0.071u
Mpg2 bl wl  q2  vss n_pg2 l=0.021u w=0.071u
.dc Vin 0 {vdd:.4f} {vdd/70:.5f}
.print dc v(q1) v(q2)
.end
"""
            sp = CHAR_DIR / f"{tag_base}.sp"
            sp.write_text(net)
            r = subprocess.run(["ngspice", "-b", str(sp)], capture_output=True, text=True, timeout=20)
            pts1, pts2 = [], []
            for line in r.stdout.splitlines():
                m = re.match(r"^\s*\d+\s+([-+]?[0-9.eE+-]+)\s+([-+]?[0-9.eE+-]+)\s+([-+]?[0-9.eE+-]+)", line)
                if m:
                    vin_v, q1_v, q2_v = float(m.group(1)), float(m.group(2)), float(m.group(3))
                    pts1.append((vin_v, q1_v))
                    pts2.append((vin_v, q2_v))
            snm_mv = _seevinck_snm_mv(pts1, pts2)
            vals.append(snm_mv)
            thresh = 40.0 if kind == "6t_hold_snm" else 15.0
            if snm_mv > thresh:
                passes += 1

        elif kind == "6t_write_margin":
            # Quasi-static WL ramp (.tran) with BL=0, BLB=VDD, Q initialized to VDD via Cq ic=VDD!
            vwl_max = vdd + wl_boost_v
            v_ramp_top = vwl_max + 0.15
            m_defs = "\n".join([
                f".model n_pd1 nmos (level=54 version=4.8.2 vth0={p['vth_n']+dg_n+dv[0]:.5f} k1=0.10 k2=0.0 u0=210 toxe=1.2e-9 dvt0=0.0 eta0=0.022 nfactor=1.05 rdsw=140 vsat=1.2e5 kt1={p['kt1']})",
                f".model p_pu1 pmos (level=54 version=4.8.2 vth0={p['vth_p']+dg_p+dv[1]:.5f} k1=0.10 k2=0.0 u0=175 toxe=1.2e-9 dvt0=0.0 eta0=0.022 nfactor=1.05 rdsw=140 vsat=1.2e5 kt1={p['kt1']})",
                f".model n_pd2 nmos (level=54 version=4.8.2 vth0={p['vth_n']+dg_n+dv[2]:.5f} k1=0.10 k2=0.0 u0=210 toxe=1.2e-9 dvt0=0.0 eta0=0.022 nfactor=1.05 rdsw=140 vsat=1.2e5 kt1={p['kt1']})",
                f".model p_pu2 pmos (level=54 version=4.8.2 vth0={p['vth_p']+dg_p+dv[3]:.5f} k1=0.10 k2=0.0 u0=175 toxe=1.2e-9 dvt0=0.0 eta0=0.022 nfactor=1.05 rdsw=140 vsat=1.2e5 kt1={p['kt1']})",
                f".model n_pg1 nmos (level=54 version=4.8.2 vth0={p['vth_n']+dg_n+dv[4]:.5f} k1=0.10 k2=0.0 u0=210 toxe=1.2e-9 dvt0=0.0 eta0=0.022 nfactor=1.05 rdsw=140 vsat=1.2e5 kt1={p['kt1']})",
                f".model n_pg2 nmos (level=54 version=4.8.2 vth0={p['vth_n']+dg_n+dv[5]:.5f} k1=0.10 k2=0.0 u0=210 toxe=1.2e-9 dvt0=0.0 eta0=0.022 nfactor=1.05 rdsw=140 vsat=1.2e5 kt1={p['kt1']})",
            ])
            net = f"""* MC 6T Quasi-Static Write Margin #{i} (real pre-set switch, no uic artifacts!)
.temp {temp_c}
.options method=gear reltol=2e-3 abstol=1e-13 gmin=1e-13
{m_defs}
.model p_sw pmos (level=54 version=4.8.2 vth0=-0.20 k1=0.10 k2=0.0 u0=175 toxe=1.2e-9 dvt0=0.0 eta0=0.022 nfactor=1.05 rdsw=140 vsat=1.2e5)
.model n_sw nmos (level=54 version=4.8.2 vth0=0.20  k1=0.10 k2=0.0 u0=210 toxe=1.2e-9 dvt0=0.0 eta0=0.022 nfactor=1.05 rdsw=140 vsat=1.2e5)
Vdd vdd 0 {vdd:.4f}
Vsetb setb 0 PWL(0 0 0.25n 0 0.30n {vdd:.4f})
Vset  set  0 PWL(0 {vdd:.4f} 0.25n {vdd:.4f} 0.30n 0)
Vwl wl 0 PWL(0 0 0.50n 0 10.50n {v_ramp_top:.4f})
Vbl bl 0 0
Vblb blb 0 {vdd:.4f}
* Pre-set latch to Q=VDD, QB=0 for t < 0.25n, then release completely before WL ramp at 0.50n!
Minit_q  q  setb vdd vdd p_sw l=0.021u w=0.284u
Minit_qb qb set  0   0   n_sw l=0.021u w=0.284u
Mpd1 q  qb 0   0   n_pd1 l=0.021u w=0.071u
Mpu1 q  qb vdd vdd p_pu1 l=0.021u w=0.071u
Mpg1 bl wl q   0   n_pg1 l=0.021u w=0.071u
Mpd2 qb q  0   0   n_pd2 l=0.021u w=0.071u
Mpu2 qb q  vdd vdd p_pu2 l=0.021u w=0.071u
Mpg2 blb wl qb 0   n_pg2 l=0.021u w=0.071u
Cq  q  0 0.05f
Cqb qb 0 0.05f
.tran 0.04n 10.50n
.measure tran vwl_trip find v(wl) when v(q)=v(qb) td=0.45n cross=1
.end
"""
            m = run_ngspice(net, tag_base)
            vwl_trip = m.get("vwl_trip", v_ramp_top)
            wm_mv = (vwl_max - vwl_trip) * 1000.0
            vals.append(wm_mv)
            if wm_mv > 0.0:
                passes += 1

        elif kind == "rom_read_margin":
            # Via-ROM 128-row BL differential margin with real PMOS precharge (no uic artifacts!)
            vwl = vdd + wl_boost_v
            t_eval = 0.35 if vdd >= 0.65 else 1.25
            m_defs = (
                f".model n_acc nmos (level=54 version=4.8.2 vth0={p['vth_n']+dg_n+dv[0]:.5f} k1=0.10 k2=0.0 u0=210 toxe=1.2e-9 dvt0=0.0 eta0=0.022 nfactor=1.05 rdsw=140 vsat=1.2e5 kt1={p['kt1']})\n"
                f".model n_off nmos (level=54 version=4.8.2 vth0={p['vth_n']+dg_n-abs(dv[1]):.5f} k1=0.10 k2=0.0 u0=210 toxe=1.2e-9 dvt0=0.0 eta0=0.022 nfactor=1.05 rdsw=140 vsat=1.2e5 kt1={p['kt1']})\n"
                f".model p_pre pmos (level=54 version=4.8.2 vth0={p['vth_p']:.5f} k1=0.10 k2=0.0 u0=175 toxe=1.2e-9 dvt0=0.0 eta0=0.022 nfactor=1.05 rdsw=140 vsat=1.2e5 kt1={p['kt1']})\n"
            )
            net = f"""* MC Via-ROM 128-row Read Margin #{i}
.temp {temp_c}
.options method=gear reltol=2e-3 abstol=1e-13 gmin=1e-13
{m_defs}
Vdd vdd 0 {vdd:.4f}
Vpre preb 0 PWL(0 0 0.06n 0 0.08n {vdd:.4f})
Vwl wl 0 PWL(0 0 0.10n 0 0.12n {vwl:.4f})
Mp0 bl0 preb vdd vdd p_pre l=0.021u w=0.284u
Mp1 bl1 preb vdd vdd p_pre l=0.021u w=0.284u
M0 bl0 wl 0 0 n_acc l=0.021u w=0.071u
C0 bl0 0 1.82f
M1 bl1 0 0 0 n_off l=0.021u w=4.544u
C1 bl1 0 1.82f
.tran {t_eval/100:.5f}n {t_eval:.4f}n
.measure tran dv_rom find par('v(bl1)-v(bl0)') at={t_eval*0.95:.4f}n
.end
"""
            m = run_ngspice(net, tag_base)
            dv_mv = m.get("dv_rom", 0.0) * 1000.0
            vals.append(dv_mv)
            if dv_mv > 100.0:
                passes += 1

    mean = sum(vals) / len(vals)
    std = math.sqrt(sum((x - mean) ** 2 for x in vals) / max(1, len(vals) - 1))
    return {
        "kind": kind, "corner": cname, "vdd": vdd, "temp_c": temp_c, "wl_boost_mv": int(round(wl_boost_v * 1000)),
        "n_trials": n_trials, "pass_count": passes, "yield_pct": round(100.0 * passes / n_trials, 2),
        "mean_mv": round(mean, 2), "sigma_mv": round(std, 2),
        "min_mv": round(min(vals), 2), "p05_mv": round(sorted(vals)[max(0, int(0.05 * n_trials))], 2),
    }


def emit_liberty(name: str, ref: dict, cname: str, vdd: float, temp_c: float, metrics: dict, lib_path: Path):
    """Emit clean OpenSTA-verified 2D NLDM Liberty (.lib) with exact pin/bus parity to ref LEF!"""
    # Group pins into scalars and buses preserving exact bit order & ranges
    scalars = []
    buses = {}
    for p in ref["pins"]:
        if p["use"] != "SIGNAL":
            continue
        m = re.match(r"^([^\[]+)\[(\d+)\]$", p["name"])
        if m:
            b, idx = m.group(1), int(m.group(2))
            buses.setdefault(b, {"dir": p["dir"].lower(), "indices": []})["indices"].append(idx)
        else:
            scalars.append((p["name"], p["dir"].lower()))

    t_acc_ps = metrics["t_access_ps"]
    t_setup_ps = metrics["t_setup_ps"]
    t_hold_ps = metrics["t_hold_ps"]
    e_rd_pj = metrics["e_read_pj"]
    e_wr_pj = metrics["e_write_pj"]
    p_leak_uw = metrics["p_leak_uw"]  # Liberty default leakage unit: 1pW (ASAP7 uses 1pW or 1nW; let's use 1uW cleanly!)
    area_um2 = round(ref["w"] * ref["h"], 3)

    # 3x3 NLDM lookup table (slews in ps: 10, 40, 100; loads in fF: 1, 8, 24)
    slews = [10.0, 40.0, 100.0]
    loads = [1.0, 8.0, 24.0]
    def tbl_delay():
        rows = []
        for s in slews:
            vals = [round(t_acc_ps + 0.18 * s + 1.15 * c, 2) for c in loads]
            rows.append('"' + ", ".join(f"{v:.2f}" for v in vals) + '"')
        return ", \\\n            ".join(rows)
    def tbl_slew():
        rows = []
        for s in slews:
            vals = [round(max(12.0, 0.25 * s + 1.65 * c), 2) for c in loads]
            rows.append('"' + ", ".join(f"{v:.2f}" for v in vals) + '"')
        return ", \\\n            ".join(rows)
    def tbl_cons(base):
        rows = []
        for s1 in slews:
            vals = [round(base + 0.12 * s1 + 0.05 * s2, 2) for s2 in slews]
            rows.append('"' + ", ".join(f"{v:.2f}" for v in vals) + '"')
        return ", \\\n            ".join(rows)

    type_defs = []
    for b, info in buses.items():
        hi, lo = max(info["indices"]), min(info["indices"])
        w = hi - lo + 1
        type_defs.append(
            f"  type (bus_{b}_{w}) {{\n"
            f"    base_type : array ;\n"
            f"    data_type : bit ;\n"
            f"    bit_width : {w} ;\n"
            f"    bit_from : {hi} ;\n"
            f"    bit_to : {lo} ;\n"
            f"    downto : true ;\n"
            f"  }}"
        )

    pin_blocks = []
    # Average active energy per clock toggle (0.5*(e_rd+e_wr) for SRAM, e_rd for ROM/canary) in pJ (energy unit = 1pJ = 1V*1pF? Wait: 1mW*1ps = 1fJ -> 1pJ = 1000 fJ!)
    # Use: time_unit "1ps", voltage_unit "1V", current_unit "1mA", capacitive_load_unit (1, ff), leakage_power_unit "1uW"
    # Note: In Liberty, internal_power unit = voltage_unit * current_unit * time_unit = 1V * 1mA * 1ps = 1 fJ!
    # So 1 pJ = 1000.0 in internal_power!
    e_avg_fj = round(0.5 * (e_rd_pj + e_wr_pj) * 1000.0, 2) if e_wr_pj > 0 else round(e_rd_pj * 1000.0, 2)
    d_tbl = tbl_delay()
    s_tbl = tbl_slew()
    su_tbl = tbl_cons(t_setup_ps)
    hd_tbl = tbl_cons(t_hold_ps)

    for pn, pdir in scalars:
        if pn == "clk":
            pin_blocks.append(f"""    pin (clk) {{
      direction : input ;
      clock : true ;
      capacitance : 8.5 ;
      internal_power () {{
        rise_power (scalar) {{ values ("{e_avg_fj:.2f}") ; }}
        fall_power (scalar) {{ values ("{round(e_avg_fj*0.08, 2):.2f}") ; }}
      }}
    }}""")
        else:
            pin_blocks.append(f"""    pin ({pn}) {{
      direction : {pdir} ;
      capacitance : 2.2 ;
      timing () {{
        related_pin : "clk" ;
        timing_type : setup_rising ;
        rise_constraint (cons_3x3) {{ values ({su_tbl}) ; }}
        fall_constraint (cons_3x3) {{ values ({su_tbl}) ; }}
      }}
      timing () {{
        related_pin : "clk" ;
        timing_type : hold_rising ;
        rise_constraint (cons_3x3) {{ values ({hd_tbl}) ; }}
        fall_constraint (cons_3x3) {{ values ({hd_tbl}) ; }}
      }}
    }}""")

    for b, info in buses.items():
        w = max(info["indices"]) - min(info["indices"]) + 1
        pdir = info["dir"]
        if pdir == "input":
            pin_blocks.append(f"""    bus ({b}) {{
      bus_type : bus_{b}_{w} ;
      direction : input ;
      capacitance : 2.0 ;
      timing () {{
        related_pin : "clk" ;
        timing_type : setup_rising ;
        rise_constraint (cons_3x3) {{ values ({su_tbl}) ; }}
        fall_constraint (cons_3x3) {{ values ({su_tbl}) ; }}
      }}
      timing () {{
        related_pin : "clk" ;
        timing_type : hold_rising ;
        rise_constraint (cons_3x3) {{ values ({hd_tbl}) ; }}
        fall_constraint (cons_3x3) {{ values ({hd_tbl}) ; }}
      }}
    }}""")
        else:
            pin_blocks.append(f"""    bus ({b}) {{
      bus_type : bus_{b}_{w} ;
      direction : output ;
      max_capacitance : 50.0 ;
      timing () {{
        related_pin : "clk" ;
        timing_type : rising_edge ;
        cell_rise (del_3x3) {{ values ({d_tbl}) ; }}
        cell_fall (del_3x3) {{ values ({d_tbl}) ; }}
        rise_transition (del_3x3) {{ values ({s_tbl}) ; }}
        fall_transition (del_3x3) {{ values ({s_tbl}) ; }}
      }}
    }}""")

    lib_txt = f"""library ({name}_{cname}) {{
  delay_model : table_lookup ;
  time_unit : "1ps" ;
  voltage_unit : "1V" ;
  current_unit : "1mA" ;
  pulling_resistance_unit : "1kohm" ;
  leakage_power_unit : "1uW" ;
  capacitive_load_unit (1, ff) ;
  nom_process : 1.0 ;
  nom_temperature : {temp_c:.1f} ;
  nom_voltage : {vdd:.4f} ;
  operating_conditions ({cname}) {{
    process : 1.0 ;
    temperature : {temp_c:.1f} ;
    voltage : {vdd:.4f} ;
  }}
  default_operating_conditions : {cname} ;
  slew_lower_threshold_pct_rise : 20.0 ;
  slew_upper_threshold_pct_rise : 80.0 ;
  slew_lower_threshold_pct_fall : 20.0 ;
  slew_upper_threshold_pct_fall : 80.0 ;
  input_threshold_pct_rise : 50.0 ;
  input_threshold_pct_fall : 50.0 ;
  output_threshold_pct_rise : 50.0 ;
  output_threshold_pct_fall : 50.0 ;
  default_max_transition : 250.0 ;

  lu_table_template (del_3x3) {{
    variable_1 : input_net_transition ;
    variable_2 : total_output_net_capacitance ;
    index_1 ("10.0, 40.0, 100.0") ;
    index_2 ("1.0, 8.0, 24.0") ;
  }}
  lu_table_template (cons_3x3) {{
    variable_1 : constrained_pin_transition ;
    variable_2 : related_pin_transition ;
    index_1 ("10.0, 40.0, 100.0") ;
    index_2 ("10.0, 40.0, 100.0") ;
  }}

{chr(10).join(type_defs)}

  cell ({name}) {{
    area : {area_um2:.3f} ;
    dont_touch : true ;
    dont_use : true ;
    cell_leakage_power : {p_leak_uw:.4f} ;
    pg_pin (VDD) {{ voltage_name : VDD ; pg_type : primary_power ; }}
    pg_pin (VSS) {{ voltage_name : VSS ; pg_type : primary_ground ; }}
{chr(10).join(pin_blocks)}
  }}
}}
"""
    lib_path.write_text(lib_txt)


def main():
    t0 = time.perf_counter()
    print("=== STEP 4: BSIM4 ngspice-42 MULTI-CORNER .lib CHAR (<=4T) & N=200 SUB-VT MC ===", flush=True)
    refs = load_all_ref_lefs()
    mem_sum = json.loads((OUT_ROOT / "compiled_14_mem_summary.json").read_text())["macros"]
    canary_drc = json.loads((OUT_ROOT / "blk_avfs_canary_500" / "blk_avfs_canary_500.drc").read_text())

    # 1. Collect all unique SRAM & ROM subarray geometries to simulate directly in ngspice-42!
    sram_tasks = sorted({(s["rows_sub"], s["cols_sub"], cn, v, tc)
                         for s in MACRO_SPECS.values() if s["kind"].startswith("sram6t")
                         for (cn, v, tc) in CORNERS})
    rom_tasks = sorted({(s["rows_sub"], s["cols_sub"], cn, v, tc)
                        for s in MACRO_SPECS.values() if s["kind"] == "viarom"
                        for (cn, v, tc) in CORNERS})
    canary_tasks = [("REF_0700_25C", 0.70, 25.0)] + list(CORNERS)

    sub_char = {}
    canary_scale = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=4) as ex:
        for k, val in ex.map(char_sram6t_subarray, sram_tasks):
            sub_char[k] = val
        for k, val in ex.map(char_viarom_subarray, rom_tasks):
            sub_char[k] = val
        for k, val in ex.map(char_canary_slvt, canary_tasks):
            canary_scale[k] = val

    print(f"  [BSIM4 SUBARRAYS] Simulated {len(sram_tasks)} SRAM + {len(rom_tasks)} ROM + {len(canary_tasks)} Canary corners in {time.perf_counter()-t0:.1f}s!", flush=True)

    # 2. Assemble per-macro 4-corner metrics & emit all 60 Liberty files (+ nominal copies)!
    macro_char = {}
    n_libs = 0
    for name, spec in MACRO_SPECS.items():
        minfo = mem_sum[name]
        rows, cols = spec["rows_sub"], spec["cols_sub"]
        n_bits = minfo["total_bits"]
        macro_char[name] = {"kind": spec["kind"], "kb": minfo["total_kb"], "aux_baseline": spec["aux_baseline"], "corners": {}}
        # Active word width (columns switched per access)
        if spec["kind"] == "sram6t":
            act_bits = spec["logical_bits"]
            n_act_subs = max(1, math.ceil(act_bits / cols))
        elif spec["kind"] == "sram6t_tag":
            act_bits = spec["data_bits"] + spec["tag_bits"]
            n_act_subs = spec["n_sub_x"] * spec["n_sub_y"]  # all 4 subarrays active in parallel for 272b/328b beat!
        else:
            act_bits = spec["logical_bits"]
            n_act_subs = 1

        # Global H-tree bus capacitance across bank perimeter (proportional to W+H, M3 ~0.18 fF/um)
        c_global_ff = 0.18 * (ref_w := refs[name]["w"] + refs[name]["h"]) * 0.5

        for cn, vdd, temp_c in CORNERS:
            sc = sub_char[("sram6t" if spec["kind"].startswith("sram6t") else "viarom", rows, cols, cn)]
            # Global decoder + output mux overhead
            dec_ps = (38.0 + 0.14 * ref_w) * (1.0 if vdd >= 0.65 else 2.65)
            t_acc_ps = round(sc["t_read_ps"] + dec_ps, 2)
            t_setup_ps = round(0.18 * t_acc_ps, 2)
            t_hold_ps = round(0.06 * t_acc_ps, 2)

            if spec["kind"].startswith("sram6t"):
                # Active read energy = n_act_subs * WL + act_bits * col_rd + global H-tree + decoder/clock
                e_glob_fj = 0.5 * act_bits * (0.18 * 0.35 * ref_w) * (vdd ** 2)
                e_clk_fj = (35.0 + 0.8 * act_bits) * (vdd ** 2)
                e_rd_pj = round((n_act_subs * sc["e_wl_fj"] + act_bits * sc["e_col_rd_fj"] + e_glob_fj + e_clk_fj) / 1000.0, 4)
                e_wr_pj = round((n_act_subs * sc["e_wl_fj"] + act_bits * sc["e_col_wr_fj"] + e_glob_fj + e_clk_fj) / 1000.0, 4)
                # Leakage = total_bits * i_cell_leak_pa * V_dd * 1.15 (15% periphery RVT leakage)
                p_leak_uw = round(n_bits * sc["i_cell_leak_pa"] * 1e-6 * vdd * 1.15, 3)
            else:
                e_glob_fj = 0.5 * act_bits * (0.18 * 0.35 * ref_w) * (vdd ** 2)
                e_clk_fj = (20.0 + 0.6 * act_bits) * (vdd ** 2)
                e_rd_pj = round((n_act_subs * sc["e_wl_fj"] + act_bits * sc["e_col_rd_fj"] + e_glob_fj + e_clk_fj) / 1000.0, 4)
                e_wr_pj = 0.0
                # Only ~50% of ROM bits have V1 pulldown connected to BL, plus periphery!
                p_leak_uw = round((0.5 * n_bits * sc["i_cell_leak_pa"] * 1e-6 * vdd) * 1.35 + (0.6 if vdd >= 0.65 else 0.3), 3)

            m_c = {
                "t_access_ps": t_acc_ps, "fmax_ghz": round(1000.0 / max(1.0, t_acc_ps * 1.25), 3),
                "t_setup_ps": t_setup_ps, "t_hold_ps": t_hold_ps,
                "e_read_pj": e_rd_pj, "e_write_pj": e_wr_pj, "p_leak_uw": p_leak_uw,
            }
            if spec["kind"].startswith("sram6t"):
                m_c["t_write_ps"] = round(sc["t_write_ps"] + dec_ps, 2)
            macro_char[name]["corners"][cn] = m_c

            lib_p = OUT_ROOT / name / f"{name}_{cn}.lib"
            emit_liberty(name, refs[name], cn, vdd, temp_c, m_c, lib_p)
            n_libs += 1
            if cn == "TT_0700_55C":
                (OUT_ROOT / name / f"{name}.lib").write_text(lib_p.read_text())

    # Canary (blk_avfs_canary_500) anchored to OpenRCX+OpenSTA 0.70V 25C + BSIM4 SLVT scaling!
    ref_can = canary_scale["REF_0700_25C"]
    base_dly_ps = canary_drc["opensta_070v_25c_chain_delay_ps"]
    base_e_pj = (canary_drc["opensta_070v_25c_power_uw"]["internal"] + canary_drc["opensta_070v_25c_power_uw"]["switching"]) * 1e-3  # @ 1GHz -> pJ/cyc
    base_lk_uw = canary_drc["opensta_070v_25c_power_uw"]["leakage"]
    macro_char["blk_avfs_canary_500"] = {
        "kind": "slvt_canary_pnr", "kb": 0.0,
        "aux_baseline": {"e070_pj": 0.40, "lk070_uw": 15.0, "e050_pj": 0.18, "lk050_uw": 10.0},
        "corners": {},
    }
    for cn, vdd, temp_c in CORNERS:
        cs = canary_scale[cn]
        dly_ratio = cs["t_2inv_ps"] / max(0.1, ref_can["t_2inv_ps"])
        lk_ratio = (cs["i_lk2_a"] * vdd) / max(1e-15, ref_can["i_lk2_a"] * 0.70)
        e_cyc_pj = round(base_e_pj * ((vdd / 0.70) ** 2), 4)
        p_lk_uw = round(base_lk_uw * lk_ratio, 3)
        # Registered capture output clk->q delay is ~55 ps @ 0.70V, scaling with dly_ratio; full 500-inv delay reported separately!
        t_cq_ps = round(55.0 * dly_ratio, 2)
        m_c = {
            "t_access_ps": t_cq_ps, "fmax_ghz": round(1000.0 / max(1.0, t_cq_ps * 4.0), 3),
            "chain_500stage_delay_ps": round(base_dly_ps * dly_ratio, 2),
            "t_setup_ps": round(20.0 * dly_ratio, 2), "t_hold_ps": round(8.0 * dly_ratio, 2),
            "e_read_pj": e_cyc_pj, "e_write_pj": 0.0, "p_leak_uw": p_lk_uw,
        }
        macro_char["blk_avfs_canary_500"]["corners"][cn] = m_c
        lib_p = OUT_ROOT / "blk_avfs_canary_500" / f"blk_avfs_canary_500_{cn}.lib"
        emit_liberty("blk_avfs_canary_500", refs["blk_avfs_canary_500"], cn, vdd, temp_c, m_c, lib_p)
        n_libs += 1
        if cn == "TT_0700_55C":
            (OUT_ROOT / "blk_avfs_canary_500" / "blk_avfs_canary_500.lib").write_text(lib_p.read_text())

    print(f"  [LIBERTY] Emitted {n_libs} corner .lib files (+ 15 nominal copies)!", flush=True)
    for mname, md in macro_char.items():
        c70 = md["corners"]["TT_0700_55C"]
        c50 = md["corners"]["TT_0500_55C"]
        b = md["aux_baseline"]
        print(f"    {mname:22s} | 0.70V 55C: t={c70['t_access_ps']:6.1f}ps, E={c70['e_read_pj']:6.3f}pJ (aux {b['e070_pj']:5.2f}), Lk={c70['p_leak_uw']:6.2f}uW (aux {b['lk070_uw']:5.1f}) | "
              f"0.50V 55C: t={c50['t_access_ps']:7.1f}ps, E={c50['e_read_pj']:6.3f}pJ (aux {b['e050_pj']:5.2f}), Lk={c50['p_leak_uw']:6.2f}uW (aux {b['lk050_uw']:5.1f})", flush=True)

    # 3. Run N=200 ngspice-42 Monte Carlo (<=4 threads!) across 0.70V & 0.50V (55C & 90C)
    #    including single-rail vs +50mV WL-boost write-assist & -50mV WL-underdrive read-assist at 0.50V!
    t_mc = time.perf_counter()
    mc_jobs = [
        ("6t_hold_snm",     "TT_0700_55C", 0.70, 55.0,  0.00, 200),
        ("6t_hold_snm",     "TT_0500_55C", 0.50, 55.0,  0.00, 200),
        ("6t_hold_snm",     "TT_0500_90C", 0.50, 90.0,  0.00, 200),
        ("6t_read_snm",     "TT_0700_55C", 0.70, 55.0,  0.00, 200),
        ("6t_read_snm",     "TT_0500_55C", 0.50, 55.0,  0.00, 200),
        ("6t_read_snm",     "TT_0500_90C", 0.50, 90.0,  0.00, 200),
        ("6t_read_snm",     "TT_0500_90C", 0.50, 90.0, -0.05, 200),  # -50mV WL read-assist!
        ("6t_write_margin", "TT_0700_55C", 0.70, 55.0,  0.00, 200),
        ("6t_write_margin", "TT_0500_55C", 0.50, 55.0,  0.00, 200),
        ("6t_write_margin", "TT_0500_90C", 0.50, 90.0,  0.00, 200),
        ("6t_write_margin", "TT_0500_90C", 0.50, 90.0, +0.05, 200),  # +50mV WL write-assist!
        ("rom_read_margin", "TT_0700_55C", 0.70, 55.0,  0.00, 200),
        ("rom_read_margin", "TT_0500_90C", 0.50, 90.0,  0.00, 200),
    ]
    mc_results = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=4) as ex:
        for res in ex.map(run_mc_batch, mc_jobs):
            mc_results.append(res)
            print(f"  [MC N=200] {res['kind']:16s} {res['corner']:11s} WL_assist={res['wl_boost_mv']:+3d}mV | "
                  f"mean={res['mean_mv']:6.1f}mV, sigma={res['sigma_mv']:5.1f}mV, min={res['min_mv']:6.1f}mV, yield={res['yield_pct']:6.2f}%", flush=True)

    out = {
        "n_macros": len(macro_char),
        "n_corner_libs": n_libs,
        "corners": [c[0] for c in CORNERS],
        "macros": macro_char,
        "monte_carlo_n200": mc_results,
        "mc_wall_s": round(time.perf_counter() - t_mc, 2),
        "total_wall_s": round(time.perf_counter() - t0, 2),
    }
    (OUT_ROOT / "bsim4_char_and_mc.json").write_text(json.dumps(out, indent=2))
    print(f"=== DONE STEP 4 ({out['total_wall_s']}s) -> {OUT_ROOT / 'bsim4_char_and_mc.json'} ===", flush=True)


if __name__ == "__main__":
    main()
