#!/usr/bin/env python3
"""Characterize the 4 new v6 custom cells + refreshed on-track SRAM8T across ALL 21 PVT corners
and merge them cleanly into all 21 /home/matt/eda/fc_signoff/cells/lib/v5_custom_cells_<VT>_<CORNER>.lib files!

New v6 cells:
  - LAT_H_1F_QUAD_CUST   (4-bit active-HIGH 1-fin latch, LOADS_1F, max_cap 23.04fF)
  - LAT_L_1F_QUAD_CUST   (4-bit active-LOW  1-fin latch, LOADS_1F, max_cap 23.04fF)
  - TCFF_1F_QUAD_CUST    (4-bit rising-edge 1-fin FF,    LOADS_1F, max_cap 23.04fF)
  - PG_HDR_16F_LVT_CUST  (16-fin LVT PMOS header switch, ALWAYS characterized with LVT BSIM4!)
Refreshed:
  - SRAM8T_1F_BIT_CUST   (on-track DRT-0073-clean GDS with verified WWL=0 BL-Q isolation!)
"""
import concurrent.futures
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, "/home/matt/eda/fc_signoff/cells/scripts")
import char_17_cells as ch


def char_quad_ff(cname: str, subckt: str, mp: dict, vdd: float, temp_c: float,
                 slews: list[float], loads: list[float], fo4_ps: float, cin_3d: float) -> dict:
    sub_name = f"{cname.lower()}_pex"
    hdr = ch.bsim_deck_hdr(mp, temp_c) + subckt
    vh, v10, v90 = 0.5 * vdd, 0.1 * vdd, 0.9 * vdd
    in_pins = ["CLK", "D0", "D1", "D2", "D3"]
    out_pins = ["Q0", "Q1", "Q2", "Q3"]

    caps = ch.measure_input_caps(subckt, sub_name, mp, vdd, temp_c, in_pins, out_pins, cin_3d,
                                 {p: 0 for p in in_pins}, slews[1], subset_pins=["CLK", "D0", "D3"])
    # Map symmetric D1, D2 to average of D0, D3
    d_avg = tuple(round(0.5*(caps["D0"][k]+caps["D3"][k]), 4) for k in range(3))
    caps["D1"] = d_avg
    caps["D2"] = d_avg

    # Settled .tran leakage (all 4 bits Q=0 then Q=1)
    tper_lk = max(4.0, 40.0 * fo4_ps * 1e-3)
    clk_lk = (
        f"0 0 {ch.pwl_edge(0.15*tper_lk, slews[1], 0, vdd)} {ch.pwl_edge(0.35*tper_lk, slews[1], vdd, 0)} "
        f"{ch.pwl_edge(1.15*tper_lk, slews[1], 0, vdd)} {ch.pwl_edge(1.35*tper_lk, slews[1], vdd, 0)}"
    )
    d_lk = f"0 0 {ch.pwl_edge(0.95*tper_lk, slews[1], 0, vdd)}"
    net_lk = ch.bsim_deck_hdr(mp, temp_c, reltol=2e-4) + subckt + f"""
Vdd vdd 0 {vdd:.4f}
Vss vss 0 0
Vclk clk 0 PWL({clk_lk})
Vd   d   0 PWL({d_lk})
Xdut clk d d d d q0 q1 q2 q3 vdd vss {sub_name}
Cl0 q0 vss 1.44f
Cl1 q1 vss 1.44f
Cl2 q2 vss 1.44f
Cl3 q3 vss 1.44f
.tran {tper_lk/180:.5f}n {2.2*tper_lk:.5f}n uic
.measure tran i0 avg i(Vdd) from={0.72*tper_lk:.5f}n to={0.90*tper_lk:.5f}n
.measure tran i1 avg i(Vdd) from={1.85*tper_lk:.5f}n to={2.15*tper_lk:.5f}n
.end
"""
    mlk, _ = ch.run_ng(net_lk)
    leak_pw = max(1.0, 0.5 * (abs(mlk.get("i0", 0.0)) + abs(mlk.get("i1", 0.0))) * vdd * 1e12)

    # Idle CLK passive power across 5 slews
    clk_pwr_r, clk_pwr_f = [], []
    for slw in slews:
        t_h = max(1.2, (16.0 * fo4_ps + 4.5 * slw) * 1e-3)
        net_ic = hdr + f"""
Vdd vdd 0 {vdd:.4f}
Vss vss 0 0
Vlo lo 0 0
Vclk clk 0 PWL(0 0 {ch.pwl_edge(0.2*t_h, slw, 0, vdd)} {ch.pwl_edge(0.6*t_h, slw, vdd, 0)} {ch.pwl_edge(1.2*t_h, slw, 0, vdd)} {ch.pwl_edge(1.8*t_h, slw, vdd, 0)})
Xdut clk lo lo lo lo q0 q1 q2 q3 vdd vss {sub_name}
Cl0 q0 vss 1.44f
Cl1 q1 vss 1.44f
Cl2 q2 vss 1.44f
Cl3 q3 vss 1.44f
.tran {t_h/140:.5f}n {2.4*t_h:.5f}n uic
.measure tran qr integ i(Vdd) from={1.12*t_h:.5f}n to={1.72*t_h:.5f}n
.measure tran qf integ i(Vdd) from={1.72*t_h:.5f}n to={2.35*t_h:.5f}n
.end
"""
        mic, _ = ch.run_ng(net_ic)
        elkr = leak_pw * 1e-12 * (0.60 * t_h * 1e-9) * 1e15
        elkf = leak_pw * 1e-12 * (0.63 * t_h * 1e-9) * 1e15
        clk_pwr_r.append(round(max(0.01, -mic.get("qr", 0.0) * vdd * 1e15 - elkr), 5))
        clk_pwr_f.append(round(max(0.01, -mic.get("qf", 0.0) * vdd * 1e15 - elkf), 5))

    # CLK -> Q0 5x5 sweep (5 parallel loads per slew)
    dr, df = [[None]*5 for _ in range(5)], [[None]*5 for _ in range(5)]
    sr, sf = [[None]*5 for _ in range(5)], [[None]*5 for _ in range(5)]
    pr, pf = [[None]*5 for _ in range(5)], [[None]*5 for _ in range(5)]
    for si, slw in enumerate(slews):
        tper = max(1.8, (22.0 * fo4_ps + 4.5 * slw) * 1e-3)
        clk_pwl = (
            f"0 0 {ch.pwl_edge(0.35*tper, slw, 0, vdd)} {ch.pwl_edge(0.80*tper, slw, vdd, 0)} "
            f"{ch.pwl_edge(1.35*tper, slw, 0, vdd)} {ch.pwl_edge(1.80*tper, slw, vdd, 0)} "
            f"{ch.pwl_edge(2.35*tper, slw, 0, vdd)} {ch.pwl_edge(2.80*tper, slw, vdd, 0)}"
        )
        d_pwl = f"0 0 {ch.pwl_edge(0.92*tper, slews[1], 0, vdd)} {ch.pwl_edge(1.92*tper, slews[1], vdd, 0)}"
        lines = [hdr, "Vss vss 0 0", "Vlo lo 0 0", f"Vclk clk 0 PWL({clk_pwl})", f"Vd d 0 PWL({d_pwl})"]
        meas = []
        for ci, cl in enumerate(loads):
            lines.append(f"Vdd_{ci} vdd_{ci} 0 {vdd:.4f}")
            lines.append(f"X{ci} clk d lo lo lo q0_{ci} q1_{ci} q2_{ci} q3_{ci} vdd_{ci} vss {sub_name}")
            lines.append(f"Cl0_{ci} q0_{ci} vss {cl:.3f}f")
            lines.append(f"Cl1_{ci} q1_{ci} vss 1.44f")
            lines.append(f"Cl2_{ci} q2_{ci} vss 1.44f")
            lines.append(f"Cl3_{ci} q3_{ci} vss 1.44f")
            meas += [
                f".measure tran dr_{ci} trig v(clk) val={vh:.4f} rise=1 td={1.25*tper:.5f}n targ v(q0_{ci}) val={vh:.4f} rise=1 td={1.25*tper:.5f}n",
                f".measure tran sr_{ci} trig v(q0_{ci}) val={v10:.4f} rise=1 td={1.25*tper:.5f}n targ v(q0_{ci}) val={v90:.4f} rise=1 td={1.25*tper:.5f}n",
                f".measure tran df_{ci} trig v(clk) val={vh:.4f} rise=1 td={2.25*tper:.5f}n targ v(q0_{ci}) val={vh:.4f} fall=1 td={2.25*tper:.5f}n",
                f".measure tran sf_{ci} trig v(q0_{ci}) val={v90:.4f} fall=1 td={2.25*tper:.5f}n targ v(q0_{ci}) val={v10:.4f} fall=1 td={2.25*tper:.5f}n",
                f".measure tran qr_{ci} integ i(Vdd_{ci}) from={1.28*tper:.5f}n to={1.78*tper:.5f}n",
                f".measure tran qf_{ci} integ i(Vdd_{ci}) from={2.28*tper:.5f}n to={2.78*tper:.5f}n",
            ]
        lines.append(f".tran {tper/170:.5f}n {3.15*tper:.5f}n uic")
        lines.extend(meas)
        lines.append(".end\n")
        m, _ = ch.run_ng("\n".join(lines))
        e_lk_w = leak_pw * 1e-12 * (0.50 * tper * 1e-9) * 1e15
        for ci, cl in enumerate(loads):
            if f"dr_{ci}" in m: dr[si][ci] = m[f"dr_{ci}"] * 1e12
            if f"df_{ci}" in m: df[si][ci] = m[f"df_{ci}"] * 1e12
            if f"sr_{ci}" in m: sr[si][ci] = m[f"sr_{ci}"] * 1e12
            if f"sf_{ci}" in m: sf[si][ci] = m[f"sf_{ci}"] * 1e12
            if f"qr_{ci}" in m: pr[si][ci] = max(0.01, (-m[f"qr_{ci}"] * vdd * 1e15) - cl * (vdd ** 2) - e_lk_w - clk_pwr_r[si])
            if f"qf_{ci}" in m: pf[si][ci] = max(0.01, (-m[f"qf_{ci}"] * vdd * 1e15) - e_lk_w - clk_pwr_r[si])

    arc_cq = {
        "cell_rise": ch.sanitize_5x5(dr, floor=2.0), "cell_fall": ch.sanitize_5x5(df, floor=2.0),
        "rise_transition": ch.sanitize_5x5(sr, floor=2.0), "fall_transition": ch.sanitize_5x5(sf, floor=2.0),
        "rise_power": ch.sanitize_power_5x5(pr), "fall_power": ch.sanitize_power_5x5(pf),
    }

    # Binary-search setup & hold
    tcq_nom = 0.5 * (arc_cq["cell_rise"][1][1] + arc_cq["cell_fall"][1][1])
    tper_su = max(2.2, (26.0 * fo4_ps + 4.5 * slews[1]) * 1e-3)

    def test_su(su_ps: float, rising_d: bool) -> bool:
        t_c50 = 1.50 * tper_su
        t_c0 = t_c50 - 0.50 * slews[1] * 1e-3
        t_d0 = (t_c50 - su_ps * 1e-3) - 0.50 * slews[1] * 1e-3
        d_w = (f"0 0 {ch.pwl_edge(max(0.5*tper_su, t_d0), slews[1], 0, vdd)}" if rising_d
               else f"0 {vdd:.4f} {ch.pwl_edge(max(0.5*tper_su, t_d0), slews[1], vdd, 0)}")
        clk_w = (f"0 0 {ch.pwl_edge(0.25*tper_su, slews[1], 0, vdd)} {ch.pwl_edge(0.65*tper_su, slews[1], vdd, 0)} "
                 f"{ch.pwl_edge(t_c0, slews[1], 0, vdd)} {ch.pwl_edge(t_c0 + 0.45*tper_su, slews[1], vdd, 0)}")
        edge_q = "rise=1" if rising_d else "fall=1"
        net = hdr + f"""
Vdd vdd 0 {vdd:.4f}
Vss vss 0 0
Vlo lo 0 0
Vclk clk 0 PWL({clk_w})
Vd d 0 PWL({d_w})
Xdut clk d lo lo lo q0 q1 q2 q3 vdd vss {sub_name}
Cl0 q0 vss 1.44f
Cl1 q1 vss 1.44f
Cl2 q2 vss 1.44f
Cl3 q3 vss 1.44f
.tran {tper_su/220:.5f}n {2.25*tper_su:.5f}n uic
.measure tran tcq trig v(clk) val={vh:.4f} rise=1 td={t_c0 - 0.05*tper_su:.5f}n targ v(q0) val={vh:.4f} {edge_q} td={t_c0 - 0.05*tper_su:.5f}n
.measure tran qend find v(q0) at={2.15*tper_su:.5f}n
.end
"""
        m, _ = ch.run_ng(net)
        qend = m.get("qend", -1.0)
        ok_r = (qend > 0.85 * vdd) if rising_d else (qend < 0.15 * vdd)
        return ok_r and (0 < m.get("tcq", 1e9) * 1e12 <= 1.25 * tcq_nom)

    su_vals = []
    for rf in (True, False):
        lo_s, hi_s = -0.5 * fo4_ps, max(60.0, 5.5 * fo4_ps)
        if not test_su(hi_s, rf): hi_s *= 2.0
        for _ in range(8):
            mid = 0.5 * (lo_s + hi_s)
            if test_su(mid, rf): hi_s = mid
            else: lo_s = mid
        su_vals.append(max(2.0, round(hi_s, 1)))

    def test_hd(hd_ps: float, rising_d: bool) -> bool:
        t_c50 = 1.50 * tper_su
        t_c0 = t_c50 - 0.50 * slews[1] * 1e-3
        t_d0 = (t_c50 + hd_ps * 1e-3) - 0.50 * slews[1] * 1e-3
        d_w = (f"0 0 {ch.pwl_edge(max(0.8*tper_su, t_d0), slews[1], 0, vdd)}" if rising_d
               else f"0 {vdd:.4f} {ch.pwl_edge(max(0.8*tper_su, t_d0), slews[1], vdd, 0)}")
        clk_w = (f"0 0 {ch.pwl_edge(0.25*tper_su, slews[1], 0, vdd)} {ch.pwl_edge(0.65*tper_su, slews[1], vdd, 0)} "
                 f"{ch.pwl_edge(t_c0, slews[1], 0, vdd)} {ch.pwl_edge(t_c0 + 0.45*tper_su, slews[1], vdd, 0)}")
        net = hdr + f"""
Vdd vdd 0 {vdd:.4f}
Vss vss 0 0
Vlo lo 0 0
Vclk clk 0 PWL({clk_w})
Vd d 0 PWL({d_w})
Xdut clk d lo lo lo q0 q1 q2 q3 vdd vss {sub_name}
Cl0 q0 vss 1.44f
Cl1 q1 vss 1.44f
Cl2 q2 vss 1.44f
Cl3 q3 vss 1.44f
.tran {tper_su/220:.5f}n {2.25*tper_su:.5f}n uic
.measure tran qend find v(q0) at={2.15*tper_su:.5f}n
.end
"""
        m, _ = ch.run_ng(net)
        qend = m.get("qend", -1.0)
        return (qend < 0.15 * vdd) if rising_d else (qend > 0.85 * vdd)

    hd_vals = []
    for rf in (True, False):
        lo_h, hi_h = -0.3 * fo4_ps, 2.5 * fo4_ps
        for _ in range(7):
            mid = 0.5 * (lo_h + hi_h)
            if test_hd(mid, rf): hi_h = mid
            else: lo_h = mid
        hd_vals.append(round(max(-10.0, hi_h), 1))

    def mkc(base: float, is_h: bool):
        s0 = slews[1]
        return [[round(max(0.5 if not is_h else -0.5 * fo4_ps,
                           base + (0.18*(sc-s0) - 0.10*(sd-s0) if is_h else 0.22*(sd-s0) - 0.12*(sc-s0))), 2)
                 for sc in slews] for sd in slews]

    mpw = [round(max(1.2 * fo4_ps, 0.85 * tcq_nom * 0.65 + 0.35 * s), 2) for s in slews]
    return {
        "caps": caps, "leak_pw": round(leak_pw, 3), "clk_pwr_r": clk_pwr_r, "clk_pwr_f": clk_pwr_f,
        "arc_cq": arc_cq, "setup_r": mkc(su_vals[0], False), "setup_f": mkc(su_vals[1], False),
        "hold_r": mkc(hd_vals[0], True), "hold_f": mkc(hd_vals[1], True), "mpw": mpw,
    }


def char_quad_latch(cname: str, active_high: bool, subckt: str, mp: dict, vdd: float, temp_c: float,
                    slews: list[float], loads: list[float], fo4_ps: float, cin_3d: float) -> dict:
    sub_name = f"{cname.lower()}_pex"
    hdr = ch.bsim_deck_hdr(mp, temp_c) + subckt
    vh, v10, v90 = 0.5 * vdd, 0.1 * vdd, 0.9 * vdd
    in_pins = ["CLK", "D0", "D1", "D2", "D3"]
    out_pins = ["Q0", "Q1", "Q2", "Q3"]

    caps = ch.measure_input_caps(subckt, sub_name, mp, vdd, temp_c, in_pins, out_pins, cin_3d,
                                 {"CLK": (1 if active_high else 0), "D0": 0, "D1": 0, "D2": 0, "D3": 0},
                                 slews[1], subset_pins=["CLK", "D0", "D3"])
    d_avg = tuple(round(0.5*(caps["D0"][k]+caps["D3"][k]), 4) for k in range(3))
    caps["D1"] = d_avg
    caps["D2"] = d_avg

    tper_lk = max(4.0, 40.0 * fo4_ps * 1e-3)
    c_op, c_cl = (vdd, 0.0) if active_high else (0.0, vdd)
    clk_lk = (
        f"0 {c_cl:.4f} {ch.pwl_edge(0.15*tper_lk, slews[1], c_cl, c_op)} {ch.pwl_edge(0.35*tper_lk, slews[1], c_op, c_cl)} "
        f"{ch.pwl_edge(1.15*tper_lk, slews[1], c_cl, c_op)} {ch.pwl_edge(1.35*tper_lk, slews[1], c_op, c_cl)}"
    )
    d_lk = f"0 0 {ch.pwl_edge(0.95*tper_lk, slews[1], 0, vdd)}"
    net_lk = ch.bsim_deck_hdr(mp, temp_c, reltol=2e-4) + subckt + f"""
Vdd vdd 0 {vdd:.4f}
Vss vss 0 0
Vclk clk 0 PWL({clk_lk})
Vd   d   0 PWL({d_lk})
Xdut clk d d d d q0 q1 q2 q3 vdd vss {sub_name}
Cl0 q0 vss 1.44f
Cl1 q1 vss 1.44f
Cl2 q2 vss 1.44f
Cl3 q3 vss 1.44f
.tran {tper_lk/180:.5f}n {2.2*tper_lk:.5f}n uic
.measure tran i0 avg i(Vdd) from={0.72*tper_lk:.5f}n to={0.90*tper_lk:.5f}n
.measure tran i1 avg i(Vdd) from={1.85*tper_lk:.5f}n to={2.15*tper_lk:.5f}n
.end
"""
    mlk, _ = ch.run_ng(net_lk)
    leak_pw = max(1.0, 0.5 * (abs(mlk.get("i0", 0.0)) + abs(mlk.get("i1", 0.0))) * vdd * 1e12)

    clk_pwr_r, clk_pwr_f = [], []
    for slw in slews:
        t_h = max(1.2, (16.0 * fo4_ps + 4.5 * slw) * 1e-3)
        net_ic = hdr + f"""
Vdd vdd 0 {vdd:.4f}
Vss vss 0 0
Vlo lo 0 0
Vclk clk 0 PWL(0 0 {ch.pwl_edge(0.2*t_h, slw, 0, vdd)} {ch.pwl_edge(0.6*t_h, slw, vdd, 0)} {ch.pwl_edge(1.2*t_h, slw, 0, vdd)} {ch.pwl_edge(1.8*t_h, slw, vdd, 0)})
Xdut clk lo lo lo lo q0 q1 q2 q3 vdd vss {sub_name}
Cl0 q0 vss 1.44f
Cl1 q1 vss 1.44f
Cl2 q2 vss 1.44f
Cl3 q3 vss 1.44f
.tran {t_h/140:.5f}n {2.4*t_h:.5f}n uic
.measure tran qr integ i(Vdd) from={1.12*t_h:.5f}n to={1.72*t_h:.5f}n
.measure tran qf integ i(Vdd) from={1.72*t_h:.5f}n to={2.35*t_h:.5f}n
.end
"""
        mic, _ = ch.run_ng(net_ic)
        elkr = leak_pw * 1e-12 * (0.60 * t_h * 1e-9) * 1e15
        elkf = leak_pw * 1e-12 * (0.63 * t_h * 1e-9) * 1e15
        clk_pwr_r.append(round(max(0.01, -mic.get("qr", 0.0) * vdd * 1e15 - elkr), 5))
        clk_pwr_f.append(round(max(0.01, -mic.get("qf", 0.0) * vdd * 1e15 - elkf), 5))

    arc_dq = ch.char_comb_arc_5x5(
        subckt, sub_name, mp, vdd, temp_c, in_pins, out_pins,
        toggle_pin="D0", fixed_in={"CLK": (1 if active_high else 0), "D1": 0, "D2": 0, "D3": 0},
        meas_out="Q0", out_is_inverting=False,
        slews=slews, loads=loads, fo4_ps=fo4_ps, leak_pw=leak_pw, batch_loads=True
    )

    dr, df = [[None]*5 for _ in range(5)], [[None]*5 for _ in range(5)]
    sr, sf = [[None]*5 for _ in range(5)], [[None]*5 for _ in range(5)]
    pr, pf = [[None]*5 for _ in range(5)], [[None]*5 for _ in range(5)]
    open_dir = "rise=1" if active_high else "fall=1"
    for si, slw in enumerate(slews):
        tper = max(1.8, (20.0 * fo4_ps + 4.5 * slw) * 1e-3)
        clk_pwl = (
            f"0 {c_cl:.4f} {ch.pwl_edge(0.35*tper, slw, c_cl, c_op)} {ch.pwl_edge(0.80*tper, slw, c_op, c_cl)} "
            f"{ch.pwl_edge(1.35*tper, slw, c_cl, c_op)} {ch.pwl_edge(1.80*tper, slw, c_op, c_cl)} "
            f"{ch.pwl_edge(2.35*tper, slw, c_cl, c_op)} {ch.pwl_edge(2.80*tper, slw, c_op, c_cl)}"
        )
        d_pwl = f"0 0 {ch.pwl_edge(0.95*tper, slews[1], 0, vdd)} {ch.pwl_edge(1.95*tper, slews[1], vdd, 0)}"
        lines = [hdr, "Vss vss 0 0", "Vlo lo 0 0", f"Vclk clk 0 PWL({clk_pwl})", f"Vd d 0 PWL({d_pwl})"]
        meas = []
        for ci, cl in enumerate(loads):
            lines.append(f"Vdd_{ci} vdd_{ci} 0 {vdd:.4f}")
            lines.append(f"X{ci} clk d lo lo lo q0_{ci} q1_{ci} q2_{ci} q3_{ci} vdd_{ci} vss {sub_name}")
            lines.append(f"Cl0_{ci} q0_{ci} vss {cl:.3f}f")
            lines.append(f"Cl1_{ci} q1_{ci} vss 1.44f")
            lines.append(f"Cl2_{ci} q2_{ci} vss 1.44f")
            lines.append(f"Cl3_{ci} q3_{ci} vss 1.44f")
            meas += [
                f".measure tran dr_{ci} trig v(clk) val={vh:.4f} {open_dir} td={1.25*tper:.5f}n targ v(q0_{ci}) val={vh:.4f} rise=1 td={1.25*tper:.5f}n",
                f".measure tran sr_{ci} trig v(q0_{ci}) val={v10:.4f} rise=1 td={1.25*tper:.5f}n targ v(q0_{ci}) val={v90:.4f} rise=1 td={1.25*tper:.5f}n",
                f".measure tran df_{ci} trig v(clk) val={vh:.4f} {open_dir} td={2.25*tper:.5f}n targ v(q0_{ci}) val={vh:.4f} fall=1 td={2.25*tper:.5f}n",
                f".measure tran sf_{ci} trig v(q0_{ci}) val={v90:.4f} fall=1 td={2.25*tper:.5f}n targ v(q0_{ci}) val={v10:.4f} fall=1 td={2.25*tper:.5f}n",
                f".measure tran qr_{ci} integ i(Vdd_{ci}) from={1.28*tper:.5f}n to={1.78*tper:.5f}n",
                f".measure tran qf_{ci} integ i(Vdd_{ci}) from={2.28*tper:.5f}n to={2.78*tper:.5f}n",
            ]
        lines.append(f".tran {tper/170:.5f}n {3.15*tper:.5f}n uic")
        lines.extend(meas)
        lines.append(".end\n")
        m, _ = ch.run_ng("\n".join(lines))
        e_lk_w = leak_pw * 1e-12 * (0.50 * tper * 1e-9) * 1e15
        e_clk_open = clk_pwr_r[si] if active_high else clk_pwr_f[si]
        for ci, cl in enumerate(loads):
            if f"dr_{ci}" in m: dr[si][ci] = m[f"dr_{ci}"] * 1e12
            if f"df_{ci}" in m: df[si][ci] = m[f"df_{ci}"] * 1e12
            if f"sr_{ci}" in m: sr[si][ci] = m[f"sr_{ci}"] * 1e12
            if f"sf_{ci}" in m: sf[si][ci] = m[f"sf_{ci}"] * 1e12
            if f"qr_{ci}" in m: pr[si][ci] = max(0.01, (-m[f"qr_{ci}"] * vdd * 1e15) - cl * (vdd ** 2) - e_lk_w - e_clk_open)
            if f"qf_{ci}" in m: pf[si][ci] = max(0.01, (-m[f"qf_{ci}"] * vdd * 1e15) - e_lk_w - e_clk_open)

    arc_cq = {
        "cell_rise": ch.sanitize_5x5(dr, floor=2.0), "cell_fall": ch.sanitize_5x5(df, floor=2.0),
        "rise_transition": ch.sanitize_5x5(sr, floor=2.0), "fall_transition": ch.sanitize_5x5(sf, floor=2.0),
        "rise_power": ch.sanitize_power_5x5(pr), "fall_power": ch.sanitize_power_5x5(pf),
    }

    tdq_nom = 0.5 * (arc_dq["cell_rise"][1][1] + arc_dq["cell_fall"][1][1])
    tper_su = max(2.2, (24.0 * fo4_ps + 4.5 * slews[1]) * 1e-3)

    def test_su(su_ps: float, rising_d: bool) -> bool:
        t_c50 = 1.50 * tper_su
        t_c_cl = t_c50 - 0.50 * slews[1] * 1e-3
        t_d0 = (t_c50 - su_ps * 1e-3) - 0.50 * slews[1] * 1e-3
        clk_w = f"0 {c_op:.4f} {ch.pwl_edge(t_c_cl, slews[1], c_op, c_cl)}"
        d_w = (f"0 0 {ch.pwl_edge(max(0.2*tper_su, t_d0), slews[1], 0, vdd)}" if rising_d
               else f"0 {vdd:.4f} {ch.pwl_edge(max(0.2*tper_su, t_d0), slews[1], vdd, 0)}")
        net = hdr + f"""
Vdd vdd 0 {vdd:.4f}
Vss vss 0 0
Vlo lo 0 0
Vclk clk 0 PWL({clk_w})
Vd d 0 PWL({d_w})
Xdut clk d lo lo lo q0 q1 q2 q3 vdd vss {sub_name}
Cl0 q0 vss 1.44f
Cl1 q1 vss 1.44f
Cl2 q2 vss 1.44f
Cl3 q3 vss 1.44f
.tran {tper_su/200:.5f}n {2.2*tper_su:.5f}n uic
.measure tran qend find v(q0) at={2.1*tper_su:.5f}n
.end
"""
        m, _ = ch.run_ng(net)
        qend = m.get("qend", -1.0)
        return (qend > 0.85 * vdd) if rising_d else (qend < 0.15 * vdd)

    su_vals = []
    for rf in (True, False):
        lo_s, hi_s = -0.3 * fo4_ps, 4.5 * fo4_ps
        for _ in range(8):
            mid = 0.5 * (lo_s + hi_s)
            if test_su(mid, rf): hi_s = mid
            else: lo_s = mid
        su_vals.append(max(2.0, round(hi_s, 1)))

    def test_hd(hd_ps: float, rising_d: bool) -> bool:
        t_c50 = 1.50 * tper_su
        t_c_cl = t_c50 - 0.50 * slews[1] * 1e-3
        t_d0 = (t_c50 + hd_ps * 1e-3) - 0.50 * slews[1] * 1e-3
        clk_w = f"0 {c_op:.4f} {ch.pwl_edge(t_c_cl, slews[1], c_op, c_cl)}"
        d_w = (f"0 0 {ch.pwl_edge(max(0.6*tper_su, t_d0), slews[1], 0, vdd)}" if rising_d
               else f"0 {vdd:.4f} {ch.pwl_edge(max(0.6*tper_su, t_d0), slews[1], vdd, 0)}")
        net = hdr + f"""
Vdd vdd 0 {vdd:.4f}
Vss vss 0 0
Vlo lo 0 0
Vclk clk 0 PWL({clk_w})
Vd d 0 PWL({d_w})
Xdut clk d lo lo lo q0 q1 q2 q3 vdd vss {sub_name}
Cl0 q0 vss 1.44f
Cl1 q1 vss 1.44f
Cl2 q2 vss 1.44f
Cl3 q3 vss 1.44f
.tran {tper_su/200:.5f}n {2.2*tper_su:.5f}n uic
.measure tran qend find v(q0) at={2.1*tper_su:.5f}n
.end
"""
        m, _ = ch.run_ng(net)
        qend = m.get("qend", -1.0)
        return (qend < 0.15 * vdd) if rising_d else (qend > 0.85 * vdd)

    hd_vals = []
    for rf in (True, False):
        lo_h, hi_h = -0.3 * fo4_ps, 2.0 * fo4_ps
        for _ in range(7):
            mid = 0.5 * (lo_h + hi_h)
            if test_hd(mid, rf): hi_h = mid
            else: lo_h = mid
        hd_vals.append(round(max(-8.0, hi_h), 1))

    def mkc(base: float, is_h: bool):
        s0 = slews[1]
        return [[round(max(0.5 if not is_h else -0.4 * fo4_ps,
                           base + (0.16*(sc-s0) - 0.08*(sd-s0) if is_h else 0.20*(sd-s0) - 0.10*(sc-s0))), 2)
                 for sc in slews] for sd in slews]

    mpw = [round(max(1.1 * fo4_ps, 0.70 * tdq_nom + 0.30 * s), 2) for s in slews]
    return {
        "caps": caps, "leak_pw": round(leak_pw, 3), "clk_pwr_r": clk_pwr_r, "clk_pwr_f": clk_pwr_f,
        "arc_cq": arc_cq, "arc_dq": arc_dq, "setup_r": mkc(su_vals[0], False), "setup_f": mkc(su_vals[1], False),
        "hold_r": mkc(hd_vals[0], True), "hold_f": mkc(hd_vals[1], True), "mpw": mpw,
    }


def char_pg_lvt_cell(subckt: str, mp_lvt: dict, vdd: float, temp_c: float,
                     slews: list[float], fo4_ps: float, cin_3d: float) -> dict:
    """Characterize PG_HDR_16F_LVT_CUST (ALWAYS LVT PMOS header!) gating 5.24fF VVDD."""
    sub_name = "pg_hdr_16f_lvt_cust_pex"
    hdr = ch.bsim_deck_hdr(mp_lvt, temp_c) + subckt
    t_h = max(1.0, 12.0 * slews[1] * 1e-3)
    net_c = hdr + f"""
Vdd vdd 0 {vdd:.4f}
Vss vss 0 0
Vslp slp 0 PWL(0 0 {ch.pwl_edge(0.2*t_h, slews[1], 0, vdd)} {ch.pwl_edge(1.2*t_h, slews[1], vdd, 0)})
Xhdr slp vvdd vdd vss {sub_name}
Cvv vvdd vss 5.24f
.tran {t_h/150:.5f}n {2.2*t_h:.5f}n uic
.measure tran qr integ i(Vslp) from={0.1*t_h:.5f}n to={1.0*t_h:.5f}n
.measure tran qf integ i(Vslp) from={1.1*t_h:.5f}n to={2.1*t_h:.5f}n
.end
"""
    mc, _ = ch.run_ng(net_c)
    cr = max(0.2, abs(mc.get("qr", 0.0)) / vdd * 1e15 * cin_3d)
    cf = max(0.2, abs(mc.get("qf", 0.0)) / vdd * 1e15 * cin_3d)
    cap_slp = (round(0.5*(cr+cf), 4), round(cr, 4), round(cf, 4))

    net_lk = hdr + f"""
Vdd_off vdd_off 0 {vdd:.4f}
Vdd_on  vdd_on  0 {vdd:.4f}
Vss vss 0 0
Vsw sw 0 {vdd:.4f}
Vhi hi 0 {vdd:.4f}
Vlo lo 0 0
Xoff hi vss   vdd_off vss {sub_name}
Xon  lo vv_on vdd_on  vss {sub_name}
Rld  vv_on vss 1e12
.dc Vsw {vdd:.4f} {vdd:.4f} 0.1
.print dc i(Vdd_off) i(Vdd_on)
.end
"""
    _, out_lk = ch.run_ng(net_lk)
    lk_off, lk_on = 500.0, 50.0
    for line in out_lk.splitlines():
        if re.match(r"^\s*0\s+[-+0-9.eE]+\s+[-+0-9.eE]+\s+[-+0-9.eE]+", line):
            p = line.split()
            lk_off = max(0.1, abs(float(p[2])) * vdd * 1e12)
            lk_on  = max(0.1, abs(float(p[3])) * vdd * 1e12)
            break

    p_sleep, p_wake = [], []
    t_win = max(4.0, (40.0 * fo4_ps + 5.0 * slews[-1]) * 1e-3)
    for slw in slews:
        net_sw = hdr + f"""
Vdd vdd 0 {vdd:.4f}
Vss vss 0 0
Vslp slp 0 PWL(0 {vdd:.4f} {ch.pwl_edge(0.15*t_win, slw, vdd, 0)} {ch.pwl_edge(0.65*t_win, slw, 0, vdd)})
Xhdr slp vvdd vdd vss {sub_name}
Cvv vvdd vss 5.24f
Rbleed vvdd vss 1e8
.ic v(vvdd)=0
.tran {t_win/220:.5f}n {1.10*t_win:.5f}n uic
.measure tran q_wk integ i(Vdd) from={0.12*t_win:.5f}n to={0.60*t_win:.5f}n
.measure tran q_sl integ i(Vdd) from={0.62*t_win:.5f}n to={1.08*t_win:.5f}n
.end
"""
        msw, _ = ch.run_ng(net_sw)
        p_wake.append(round(max(0.1, -msw.get("q_wk", 0.0) * vdd * 1e15), 5))
        p_sleep.append(round(max(0.02, -msw.get("q_sl", 0.0) * vdd * 1e15), 5))

    return {
        "cap_sleep": cap_slp, "lk_sleep_pw": round(lk_off, 3), "lk_active_pw": round(lk_on, 3),
        "lk_avg_pw": round(0.5*(lk_off+lk_on), 3), "p_rise_sleep": p_sleep, "p_fall_wake": p_wake,
    }


def fmt_quad_ff_lib(cname: str, area: float, ff: dict) -> str:
    c_clk = ff["caps"]["CLK"]
    lines = [
        f"  cell ({cname}) {{",
        f"    area : {area:.5f};",
        "    dont_touch : true;",
        '    pg_pin (VDD) { direction : input; pg_type : primary_power; voltage_name : "VDD"; }',
        '    pg_pin (VSS) { direction : input; pg_type : primary_ground; voltage_name : "VSS"; }',
        f"    leakage_power () {{ value : {ff['leak_pw']:.3f}; related_pg_pin : VDD; }}",
        '    ff (IQ, IQN) { clocked_on : "CLK"; next_state : "D0"; }',
        "    pin (CLK) {",
        "      direction : input; clock : true; related_power_pin : VDD; related_ground_pin : VSS;",
        f"      capacitance : {c_clk[0]:.4f}; rise_capacitance : {c_clk[1]:.4f}; fall_capacitance : {c_clk[2]:.4f};",
        "      timing () {",
        '        related_pin : "CLK"; timing_type : min_pulse_width;',
        f"        rise_constraint (mpw_5) {{ {ch.fmt_vec_5(ff['mpw'])} }}",
        f"        fall_constraint (mpw_5) {{ {ch.fmt_vec_5(ff['mpw'])} }}",
        "      }",
        "      internal_power () {",
        "        related_pg_pin : VDD;",
        f"        rise_power (passive_power_5) {{ {ch.fmt_vec_5(ff['clk_pwr_r'])} }}",
        f"        fall_power (passive_power_5) {{ {ch.fmt_vec_5(ff['clk_pwr_f'])} }}",
        "      }",
        "    }",
    ]
    for b in range(4):
        cp = ff["caps"][f"D{b}"]
        lines += [
            f"    pin (D{b}) {{",
            "      direction : input; related_power_pin : VDD; related_ground_pin : VSS;",
            f"      capacitance : {cp[0]:.4f}; rise_capacitance : {cp[1]:.4f}; fall_capacitance : {cp[2]:.4f};",
            "      timing () {",
            '        related_pin : "CLK"; timing_type : setup_rising;',
            f"        rise_constraint (constraint_5x5) {{ {ch.fmt_tbl_5x5(ff['setup_r'])} }}",
            f"        fall_constraint (constraint_5x5) {{ {ch.fmt_tbl_5x5(ff['setup_f'])} }}",
            "      }",
            "      timing () {",
            '        related_pin : "CLK"; timing_type : hold_rising;',
            f"        rise_constraint (constraint_5x5) {{ {ch.fmt_tbl_5x5(ff['hold_r'])} }}",
            f"        fall_constraint (constraint_5x5) {{ {ch.fmt_tbl_5x5(ff['hold_f'])} }}",
            "      }",
            "    }",
        ]
    arc = ff["arc_cq"]
    for b in range(4):
        lines += [
            f"    pin (Q{b}) {{",
            '      direction : output; function : "IQ"; power_down_function : "(!VDD) + (VSS)";',
            "      related_power_pin : VDD; related_ground_pin : VSS; max_capacitance : 23.04;",
            "      timing () {",
            '        related_pin : "CLK"; timing_type : rising_edge; timing_sense : non_unate;',
            f"        cell_rise (delay_5x5_1f) {{ {ch.fmt_tbl_5x5(arc['cell_rise'])} }}",
            f"        cell_fall (delay_5x5_1f) {{ {ch.fmt_tbl_5x5(arc['cell_fall'])} }}",
            f"        rise_transition (delay_5x5_1f) {{ {ch.fmt_tbl_5x5(arc['rise_transition'])} }}",
            f"        fall_transition (delay_5x5_1f) {{ {ch.fmt_tbl_5x5(arc['fall_transition'])} }}",
            "      }",
            "      internal_power () {",
            '        related_pin : "CLK"; related_pg_pin : VDD;',
            f"        rise_power (power_5x5_1f) {{ {ch.fmt_tbl_5x5(arc['rise_power'])} }}",
            f"        fall_power (power_5x5_1f) {{ {ch.fmt_tbl_5x5(arc['fall_power'])} }}",
            "      }",
            "    }",
        ]
    lines.append("  }\n")
    return "\n".join(lines)


def fmt_quad_latch_lib(cname: str, active_high: bool, area: float, lt: dict) -> str:
    en_expr = "CLK" if active_high else "!CLK"
    open_edge = "rising_edge" if active_high else "falling_edge"
    su_t = "setup_falling" if active_high else "setup_rising"
    hd_t = "hold_falling" if active_high else "hold_rising"
    c_clk = lt["caps"]["CLK"]
    lines = [
        f"  cell ({cname}) {{",
        f"    area : {area:.5f};",
        "    dont_touch : true;",
        '    pg_pin (VDD) { direction : input; pg_type : primary_power; voltage_name : "VDD"; }',
        '    pg_pin (VSS) { direction : input; pg_type : primary_ground; voltage_name : "VSS"; }',
        f"    leakage_power () {{ value : {lt['leak_pw']:.3f}; related_pg_pin : VDD; }}",
        f'    latch (IQ, IQN) {{ data_in : "D0"; enable : "{en_expr}"; }}',
        "    pin (CLK) {",
        "      direction : input; clock : true; related_power_pin : VDD; related_ground_pin : VSS;",
        f"      capacitance : {c_clk[0]:.4f}; rise_capacitance : {c_clk[1]:.4f}; fall_capacitance : {c_clk[2]:.4f};",
        "      timing () {",
        '        related_pin : "CLK"; timing_type : min_pulse_width;',
        f"        rise_constraint (mpw_5) {{ {ch.fmt_vec_5(lt['mpw'])} }}",
        f"        fall_constraint (mpw_5) {{ {ch.fmt_vec_5(lt['mpw'])} }}",
        "      }",
        "      internal_power () {",
        "        related_pg_pin : VDD;",
        f"        rise_power (passive_power_5) {{ {ch.fmt_vec_5(lt['clk_pwr_r'])} }}",
        f"        fall_power (passive_power_5) {{ {ch.fmt_vec_5(lt['clk_pwr_f'])} }}",
        "      }",
        "    }",
    ]
    for b in range(4):
        cp = lt["caps"][f"D{b}"]
        lines += [
            f"    pin (D{b}) {{",
            "      direction : input; related_power_pin : VDD; related_ground_pin : VSS;",
            f"      capacitance : {cp[0]:.4f}; rise_capacitance : {cp[1]:.4f}; fall_capacitance : {cp[2]:.4f};",
            "      timing () {",
            f'        related_pin : "CLK"; timing_type : {su_t};',
            f"        rise_constraint (constraint_5x5) {{ {ch.fmt_tbl_5x5(lt['setup_r'])} }}",
            f"        fall_constraint (constraint_5x5) {{ {ch.fmt_tbl_5x5(lt['setup_f'])} }}",
            "      }",
            "      timing () {",
            f'        related_pin : "CLK"; timing_type : {hd_t};',
            f"        rise_constraint (constraint_5x5) {{ {ch.fmt_tbl_5x5(lt['hold_r'])} }}",
            f"        fall_constraint (constraint_5x5) {{ {ch.fmt_tbl_5x5(lt['hold_f'])} }}",
            "      }",
            "    }",
        ]
    acq, adq = lt["arc_cq"], lt["arc_dq"]
    for b in range(4):
        lines += [
            f"    pin (Q{b}) {{",
            '      direction : output; function : "IQ"; power_down_function : "(!VDD) + (VSS)";',
            "      related_power_pin : VDD; related_ground_pin : VSS; max_capacitance : 23.04;",
            "      timing () {",
            f'        related_pin : "CLK"; timing_type : {open_edge}; timing_sense : non_unate;',
            f"        cell_rise (delay_5x5_1f) {{ {ch.fmt_tbl_5x5(acq['cell_rise'])} }}",
            f"        cell_fall (delay_5x5_1f) {{ {ch.fmt_tbl_5x5(acq['cell_fall'])} }}",
            f"        rise_transition (delay_5x5_1f) {{ {ch.fmt_tbl_5x5(acq['rise_transition'])} }}",
            f"        fall_transition (delay_5x5_1f) {{ {ch.fmt_tbl_5x5(acq['fall_transition'])} }}",
            "      }",
            "      timing () {",
            f'        related_pin : "D{b}"; timing_type : combinational; timing_sense : positive_unate;',
            f"        cell_rise (delay_5x5_1f) {{ {ch.fmt_tbl_5x5(adq['cell_rise'])} }}",
            f"        cell_fall (delay_5x5_1f) {{ {ch.fmt_tbl_5x5(adq['cell_fall'])} }}",
            f"        rise_transition (delay_5x5_1f) {{ {ch.fmt_tbl_5x5(adq['rise_transition'])} }}",
            f"        fall_transition (delay_5x5_1f) {{ {ch.fmt_tbl_5x5(adq['fall_transition'])} }}",
            "      }",
            "      internal_power () {",
            f'        related_pin : "D{b}"; related_pg_pin : VDD;',
            f"        rise_power (power_5x5_1f) {{ {ch.fmt_tbl_5x5(adq['rise_power'])} }}",
            f"        fall_power (power_5x5_1f) {{ {ch.fmt_tbl_5x5(adq['fall_power'])} }}",
            "      }",
            "    }",
        ]
    lines.append("  }\n")
    return "\n".join(lines)


def fmt_pg_lvt_lib(area: float, pg: dict) -> str:
    cs = pg["cap_sleep"]
    return f"""  cell (PG_HDR_16F_LVT_CUST) {{
    area : {area:.5f};
    dont_touch : true;
    switch_cell_type : fine_grain;
    pg_pin (VDD) {{ direction : input; pg_type : primary_power; voltage_name : "VDD"; }}
    pg_pin (VSS) {{ direction : input; pg_type : primary_ground; voltage_name : "VSS"; }}
    pg_pin (VVDD) {{
      direction : output;
      pg_type : internal_power;
      voltage_name : "VDD";
      switch_function : "!SLEEP";
      pg_function : "VDD";
    }}
    leakage_power () {{ value : {pg['lk_sleep_pw']:.3f}; when : "SLEEP"; related_pg_pin : VDD; }}
    leakage_power () {{ value : {pg['lk_active_pw']:.3f}; when : "!SLEEP"; related_pg_pin : VDD; }}
    leakage_power () {{ value : {pg['lk_avg_pw']:.3f}; related_pg_pin : VDD; }}
    pin (SLEEP) {{
      direction : input;
      switch_pin : true;
      related_power_pin : VDD;
      related_ground_pin : VSS;
      capacitance : {cs[0]:.4f};
      rise_capacitance : {cs[1]:.4f};
      fall_capacitance : {cs[2]:.4f};
      internal_power () {{
        related_pg_pin : VDD;
        rise_power (passive_power_5) {{ {ch.fmt_vec_5(pg['p_rise_sleep'])} }}
        fall_power (passive_power_5) {{ {ch.fmt_vec_5(pg['p_fall_wake'])} }}
      }}
    }}
  }}
"""


def update_one_corner(args):
    key, info, cal, aud, raw_subs = args
    t0 = time.perf_counter()
    vt, proc, vdd, tc = info["vt"], info["proc"], info["vdd"], info["temp_c"]
    slews, fo4_ps = info["slew_axis_ps"], info["fo4_inv2f_ps"]
    mp = cal["corners"][vt][proc]
    mp_lvt = cal["corners"]["LVT"][proc]
    cin_3d = cal["unified_params"].get("cin_3d_factor", 1.45)

    subs = {cn: ch.prep_subckt(raw, mp["c_pex_scale"], mp["c_gate_fin_ff"]) for cn, raw in raw_subs.items()}

    # 1. Refresh on-track SRAM8T_1F_BIT_CUST
    sr = ch.char_sram8t_cell(subs["SRAM8T_1F_BIT_CUST"], mp, vdd, tc, slews, ch.LOADS_2F, fo4_ps, cin_3d)
    sram_blk = ch.emit_comb_cell(
        "SRAM8T_1F_BIT_CUST", aud["SRAM8T_1F_BIT_CUST"]["area_um2"], sr["leak_pw"], [],
        ["WWL", "BL", "BLB", "RWL"], sr["caps"],
        [("RBL", "", "", [("RWL", "negative_unate", sr["arc_rwl"])])], True
    )

    # 2. Characterize 4 new v6 custom cells
    q_lh = char_quad_latch("LAT_H_1F_QUAD_CUST", True,  subs["LAT_H_1F_QUAD_CUST"], mp, vdd, tc, slews, ch.LOADS_1F, fo4_ps, cin_3d)
    q_ll = char_quad_latch("LAT_L_1F_QUAD_CUST", False, subs["LAT_L_1F_QUAD_CUST"], mp, vdd, tc, slews, ch.LOADS_1F, fo4_ps, cin_3d)
    q_ff = char_quad_ff("TCFF_1F_QUAD_CUST", subs["TCFF_1F_QUAD_CUST"], mp, vdd, tc, slews, ch.LOADS_1F, fo4_ps, cin_3d)
    pg_l = char_pg_lvt_cell(subs["PG_HDR_16F_LVT_CUST"], mp_lvt, vdd, tc, slews, fo4_ps, cin_3d)

    new_blks = (
        fmt_quad_latch_lib("LAT_H_1F_QUAD_CUST", True,  aud["LAT_H_1F_QUAD_CUST"]["area_um2"], q_lh) + "\n" +
        fmt_quad_latch_lib("LAT_L_1F_QUAD_CUST", False, aud["LAT_L_1F_QUAD_CUST"]["area_um2"], q_ll) + "\n" +
        fmt_quad_ff_lib("TCFF_1F_QUAD_CUST",            aud["TCFF_1F_QUAD_CUST"]["area_um2"],  q_ff) + "\n" +
        fmt_pg_lvt_lib(aud["PG_HDR_16F_LVT_CUST"]["area_um2"], pg_l)
    )

    # Patch existing .lib cleanly (idempotent: strip any prior copies of the 4 new cells + replace SRAM8T)
    lp = Path(info["lib_path"])
    txt = lp.read_text()
    # Replace SRAM8T block
    i = txt.find("  cell (SRAM8T_1F_BIT_CUST)")
    j = txt.find("  cell (PG_HDR_16F_CUST)", i)
    assert i > 0 and j > i
    txt = txt[:i] + sram_blk + "\n" + txt[j:]

    # Remove any prior v6 cell blocks if re-running
    for old_c in ("LAT_H_1F_QUAD_CUST", "LAT_L_1F_QUAD_CUST", "TCFF_1F_QUAD_CUST", "PG_HDR_16F_LVT_CUST"):
        idx = txt.find(f"  cell ({old_c})")
        if idx > 0:
            txt = txt[:idx].rstrip() + "\n}\n"
            break

    # Insert 4 new v6 cells right before final closing "}"
    last_brace = txt.rfind("}")
    txt = txt[:last_brace].rstrip() + "\n\n" + new_blks + "}\n"
    lp.write_text(txt)

    metrics = {
        "SRAM8T_1F_BIT_CUST": {"td_rd_nom_ps": sr["arc_rwl"]["cell_fall"][1][1], "leak_pw": sr["leak_pw"], "bl_cap_ff": sr["caps"]["BL"][0]},
        "LAT_H_1F_QUAD_CUST": {"tcq_nom_ps": round(0.5*(q_lh["arc_cq"]["cell_rise"][1][1]+q_lh["arc_cq"]["cell_fall"][1][1]), 2),
                               "tdq_nom_ps": round(0.5*(q_lh["arc_dq"]["cell_rise"][1][1]+q_lh["arc_dq"]["cell_fall"][1][1]), 2),
                               "setup_nom_ps": q_lh["setup_r"][1][1], "leak_pw": q_lh["leak_pw"]},
        "LAT_L_1F_QUAD_CUST": {"tcq_nom_ps": round(0.5*(q_ll["arc_cq"]["cell_rise"][1][1]+q_ll["arc_cq"]["cell_fall"][1][1]), 2),
                               "tdq_nom_ps": round(0.5*(q_ll["arc_dq"]["cell_rise"][1][1]+q_ll["arc_dq"]["cell_fall"][1][1]), 2),
                               "setup_nom_ps": q_ll["setup_r"][1][1], "leak_pw": q_ll["leak_pw"]},
        "TCFF_1F_QUAD_CUST":  {"tcq_nom_ps": round(0.5*(q_ff["arc_cq"]["cell_rise"][1][1]+q_ff["arc_cq"]["cell_fall"][1][1]), 2),
                               "setup_nom_ps": q_ff["setup_r"][1][1], "hold_nom_ps": q_ff["hold_r"][1][1], "leak_pw": q_ff["leak_pw"]},
        "PG_HDR_16F_LVT_CUST": {"e_wake_nom_fj": pg_l["p_fall_wake"][1], "lk_sleep_pw": pg_l["lk_sleep_pw"], "cap_sleep_ff": pg_l["cap_sleep"][0]},
    }
    print(f"  [21-CELL OK] {key:18s} | LATQ_H={metrics['LAT_H_1F_QUAD_CUST']['tcq_nom_ps']:6.1f}ps | "
          f"TCFFQ={metrics['TCFF_1F_QUAD_CUST']['tcq_nom_ps']:6.1f}ps | PG_LVT_lk={metrics['PG_HDR_16F_LVT_CUST']['lk_sleep_pw']:7.1f}pW | "
          f"{time.perf_counter()-t0:.1f}s", flush=True)
    return key, metrics


def main():
    t0 = time.perf_counter()
    cal = json.loads(ch.CAL_PATH.read_text())
    aud = json.loads(ch.AUD_PATH.read_text())
    csum = json.loads((ch.ROOT_DIR / "char_summary.json").read_text())
    raw_subs = {
        cn: (ch.PEX_DIR / f"{cn}_pex.sp").read_text()
        for cn in ("SRAM8T_1F_BIT_CUST", "LAT_H_1F_QUAD_CUST", "LAT_L_1F_QUAD_CUST", "TCFF_1F_QUAD_CUST", "PG_HDR_16F_LVT_CUST")
    }

    jobs = [(k, v, cal, aud, raw_subs) for k, v in sorted(csum.items())]
    with concurrent.futures.ProcessPoolExecutor(max_workers=8) as ex:
        for key, met in ex.map(update_one_corner, jobs):
            csum[key]["cells"].update(met)

    (ch.ROOT_DIR / "char_summary.json").write_text(json.dumps(csum, indent=2))
    print(f"\nUpdated all {len(jobs)} PVT corners to 21 custom cells in {time.perf_counter()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
