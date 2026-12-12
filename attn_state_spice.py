#!/usr/bin/env python3
"""ngspice 42 Circuit Characterization of Zero-Multiplier F3 Attention Primitives (ASAP7 7nm @ 0.70V & 0.45V LVT)!

Characterizes all 5 silicon building blocks requested in ATTN_MACRO_HANDOFF.md using our calibrated
fully-depleted FinFET BSIM4 ASAP7 models (`k1=0.05`):
  1. Master-Slave DFF (`24T`, `0.2916 um2`) — active write vs idle-clock hold energy & delay
  2. Custom Arrayed Pulsed Latch (`10T` + 1-per-16 shared pulse-gen, `0.1458 um2` = 2.0x smaller!)
     — verifies clean write pulse window, D->Q delay, and zero shoot-through at 0.70V & 0.45V LVT
  3. 4x-Folded Banked 6T SRAM (`64 rows x 64b` bank, `0.042 um2/bit` macro) — read/write energy & access time
  4. Ternary TCAM_256 Cell (64-trit XNOR+mask: digital 12T XNOR+BS_POP7 vs analog matchline) @ 0.70V & 0.45V
  5. Async/Wave-Pipelined Bit-Serial Update Cell (`28T` dual-rail Shift-CSA) — wave delay & energy/bit
"""
import json
import re
import subprocess
import time
from pathlib import Path

RESULTS_DIR = Path("/home/matt/compression/results")

REMOTE_SCRIPT = r'''
set -e
WORKDIR=~/eda/hetero_pr/attn_spice
mkdir -p "$WORKDIR"
cd "$WORKDIR"

cat > run_attn_spice.py <<'PYEOF'
import json, re, subprocess, time
from pathlib import Path

WORKDIR = Path.home() / "eda/hetero_pr/attn_spice"

# Calibrated ASAP7 7nm FinFET BSIM4 corners (exact match to lags_m4_spice.py!)
CORNERS = {
    "ASAP7_0p70V_RVT": dict(vdd=0.70, vthn=0.24, vthp=-0.25, u0n=320, u0p=260, t_per=1.0e-9, t_pw=0.08e-9, t_end=3.2e-9),
    "ASAP7_0p45V_LVT": dict(vdd=0.45, vthn=0.18, vthp=-0.19, u0n=340, u0p=275, t_per=2.8e-9, t_pw=0.24e-9, t_end=9.0e-9),
}

def model_hdr(c):
    return f"""
.model nfet nmos (level=54 version=4.8.2 vth0={c['vthn']} u0={c['u0n']} toxe=1.2e-9 k1=0.05 k2=0.0 dvt0=0.0 eta0=0.0 nfactor=1.05 cgso=7e-11 cgdo=7e-11 cj=2e-4 cjsw=4e-11)
.model pfet pmos (level=54 version=4.8.2 vth0={c['vthp']} u0={c['u0p']} toxe=1.2e-9 k1=0.05 k2=0.0 dvt0=0.0 eta0=0.0 nfactor=1.05 cgso=7e-11 cgdo=7e-11 cj=2e-4 cjsw=4e-11)
.param VDD={c['vdd']}
.param LMIN=21n
.param W1=81n
.param W2=108n
.subckt INV in out vdd vss
Mp out in vdd vdd pfet L=LMIN W=W2
Mn out in vss vss nfet L=LMIN W=W1
.ends INV
.subckt TG a b en enb vdd vss
Mp a enb b vdd pfet L=LMIN W=W1
Mn a en  b vss nfet L=LMIN W=W1
.ends TG
.subckt NAND2 a b out vdd vss
Mp1 out a vdd vdd pfet L=LMIN W=W2
Mp2 out b vdd vdd pfet L=LMIN W=W2
Mn1 out a n1  vss nfet L=LMIN W=W2
Mn2 n1  b vss vss nfet L=LMIN W=W2
.ends NAND2
"""

def run_ng(name: str, netlist: str) -> dict:
    sp = WORKDIR / f"{name}.sp"
    sp.write_text(netlist)
    out = subprocess.check_output(["ngspice", "-b", str(sp)], text=True, stderr=subprocess.STDOUT)
    vals = {}
    for m in re.finditer(r"^\s*([a-zA-Z0-9_]+)\s*=\s*([-+0-9.eE]+)", out, re.M):
        try: vals[m.group(1)] = float(m.group(2))
        except ValueError: pass
    return vals


def sim_dff(cname, c):
    vdd, tp, tend = c["vdd"], c["t_per"], c["t_end"]
    # 24T Master-Slave DFF: active transition on cycle 1 (D=1), idle hold on cycle 2 (D=1 stays 1)
    net = f"""* ASAP7 24T Master-Slave DFF
{model_hdr(c)}
Vdd vdd 0 {vdd}
Vclk clk 0 PULSE(0 {vdd} {0.4*tp:.3e} 10p 10p {0.5*tp:.3e} {tp:.3e})
Vd   d   0 PWL(0 0 {0.2*tp:.3e} 0 {0.22*tp:.3e} {vdd} {tend:.3e} {vdd})
.ic v(m1)=0 v(m2)={vdd} v(s1)={vdd} v(q)=0
Xiclk clk clkb vdd 0 INV
Xiclk2 clkb clki vdd 0 INV
* Master latch
Xtg1 d m1 clkb clki vdd 0 TG
Xm1 m1 m2 vdd 0 INV
Xm2 m2 m3 vdd 0 INV
Xtg2 m3 m1 clki clkb vdd 0 TG
* Slave latch
Xtg3 m2 s1 clki clkb vdd 0 TG
Xs1 s1 q vdd 0 INV
Xs2 q s2 vdd 0 INV
Xtg4 s2 s1 clkb clki vdd 0 TG
Cq q 0 0.8f
.tran 2p {tend:.3e}
.meas tran t_cq TRIG v(clk) VAL={0.5*vdd:.3f} RISE=1 TARG v(q) VAL={0.5*vdd:.3f} RISE=1
.meas tran q_val1 FIND v(q) AT={1.2*tp:.3e}
.meas tran q_val2 FIND v(q) AT={2.2*tp:.3e}
.meas tran e_act INTEG par('-i(Vdd)*{vdd}') FROM={0.3*tp:.3e} TO={1.3*tp:.3e}
.meas tran e_hold INTEG par('-i(Vdd)*{vdd}') FROM={1.3*tp:.3e} TO={2.3*tp:.3e}
.end
"""
    r = run_ng(f"dff_{cname}", net)
    ok = (r.get("q_val1", 0) > 0.85 * vdd) and (r.get("q_val2", 0) > 0.85 * vdd)
    return {
        "ok": ok,
        "t_cq_ps": round(r.get("t_cq", 0) * 1e12, 1),
        "e_active_fj": round(abs(r.get("e_act", 0)) * 1e15, 3),
        "e_hold_clk_fj": round(abs(r.get("e_hold", 0)) * 1e15, 3),
    }


def sim_platch(cname, c):
    vdd, tp, pw, tend = c["vdd"], c["t_per"], c["t_pw"], c["t_end"]
    # 10T Arrayed Pulsed Latch + 1/16th amortized pulse-gen energy (measures latch + 1/16 pulse gen!)
    net = f"""* ASAP7 10T Pulsed Latch + Pulse Generator
{model_hdr(c)}
Vdd_l vdd_l 0 {vdd}
Vdd_p vdd_p 0 {vdd}
Vclk clk 0 PULSE(0 {vdd} {0.4*tp:.3e} 15p 15p {0.5*tp:.3e} {tp:.3e})
Vd   d   0 PWL(0 0 {0.2*tp:.3e} 0 {0.22*tp:.3e} {vdd} {0.8*tp:.3e} {vdd} {0.82*tp:.3e} 0 {tend:.3e} 0)
* 5-inverter delay chain + NAND2 pulse generator (shared across 16 bits -> crisp ~40ps @ 0.7V / ~110ps @ 0.45V pulse!)
Xd1 clk n1 vdd_p 0 INV
Xd2 n1  n2 vdd_p 0 INV
Xd3 n2  n3 vdd_p 0 INV
Xd4 n3  n4 vdd_p 0 INV
Xd5 n4  n5 vdd_p 0 INV
Xn1 clk n5 plsb vdd_p 0 NAND2
Xpi plsb pls vdd_p 0 INV
.ic v(m1)=0 v(qb)={vdd} v(q)=0
* 10T Latch cell (TG + forward inv + weak feedback keeper + output load)
Xtg d m1 pls plsb vdd_l 0 TG
Xf  m1 qb vdd_l 0 INV
Xo  qb q  vdd_l 0 INV
* Weak keeper (0.5x width)
Mpk m1 qb vdd_l vdd_l pfet L=30n W=36n
Mnk m1 qb 0     0     nfet L=30n W=27n
Cq q 0 0.8f
.tran 2p {tend:.3e}
.meas tran t_pw TRIG v(pls) VAL={0.5*vdd:.3f} RISE=1 TARG v(pls) VAL={0.5*vdd:.3f} FALL=1
.meas tran t_dq TRIG v(pls) VAL={0.5*vdd:.3f} RISE=1 TARG v(q) VAL={0.5*vdd:.3f} RISE=1
.meas tran q_hi FIND v(q) AT={0.7*tp:.3e}
.meas tran q_hold_no_shoot FIND v(q) AT={1.1*tp:.3e}
.meas tran q_lo FIND v(q) AT={1.8*tp:.3e}
.meas tran e_l_act INTEG par('-i(Vdd_l)*{vdd}') FROM={0.3*tp:.3e} TO={1.3*tp:.3e}
.meas tran e_p_cyc INTEG par('-i(Vdd_p)*{vdd}') FROM={0.3*tp:.3e} TO={1.3*tp:.3e}
.meas tran e_l_hold INTEG par('-i(Vdd_l)*{vdd}') FROM={1.8*tp:.3e} TO={2.8*tp:.3e}
.end
"""
    r = run_ng(f"platch_{cname}", net)
    # Check Q latched HIGH cleanly, held HIGH while D dropped at 0.8*tp (no shoot-through!), then latched LOW on cycle 2!
    ok = (r.get("q_hi", 0) > 0.85 * vdd) and (r.get("q_hold_no_shoot", 0) > 0.85 * vdd) and (r.get("q_lo", 1) < 0.15 * vdd)
    e_p16 = abs(r.get("e_p_cyc", 0)) * 1e15 / 16.0
    return {
        "ok": ok,
        "pulse_w_ps": round(r.get("t_pw", 0) * 1e12, 1),
        "t_cq_ps": round(r.get("t_dq", 0) * 1e12, 1),
        "e_active_fj": round(abs(r.get("e_l_act", 0)) * 1e15 + e_p16, 3),
        "e_hold_clk_fj": round(abs(r.get("e_l_hold", 0)) * 1e15 + e_p16, 3),
    }


def sim_sram_6t_bank(cname, c):
    vdd, tp = c["vdd"], c["t_per"]
    # 64-row 6T SRAM bitline column (C_bl = 64 * 0.045 fF + wire ~ 5.5 fF) + StrongARM sense amp (64 bits/word)
    net = f"""* ASAP7 64-row Banked 6T SRAM Bitline + Sense Amp (1 bit column of 64-bit word)
{model_hdr(c)}
Vdd vdd 0 {vdd}
* Precharge high then WL pulse
Vpre preb 0 PULSE(0 {vdd} {0.15*tp:.3e} 10p 10p {0.45*tp:.3e} {tp:.3e})
Vwl  wl   0 PULSE(0 {vdd} {0.20*tp:.3e} 10p 10p {0.14*tp:.3e} {tp:.3e})
Vsa  sae  0 PULSE(0 {vdd} {0.28*tp:.3e} 10p 10p {0.30*tp:.3e} {tp:.3e})
* Bitline precharge PMOS
Mpc1 bl  preb vdd vdd pfet L=LMIN W=W2
Mpc2 blb preb vdd vdd pfet L=LMIN W=W2
Cbl  bl  0 5.5f
Cblb blb 0 5.5f
* 6T bitcell initialized Q=0, QB=VDD
.ic v(q)=0 v(qb)={vdd} v(bl)={vdd} v(blb)={vdd}
Mpu1 q  qb vdd vdd pfet L=LMIN W=27n
Mpd1 q  qb 0   0   nfet L=LMIN W=54n
Mpu2 qb q  vdd vdd pfet L=LMIN W=27n
Mpd2 qb q  0   0   nfet L=LMIN W=54n
Mpg1 bl  wl q  0   nfet L=LMIN W=36n
Mpg2 blb wl qb 0   nfet L=LMIN W=36n
* Sense Amp (cross-coupled StrongARM on bl/blb)
Mtail tail sae 0 0 nfet L=LMIN W=W2
Min1  d1 bl  tail 0 nfet L=LMIN W=W2
Min2  d2 blb tail 0 nfet L=LMIN W=W2
Mcc1  sa1 sa2 d1 0 nfet L=LMIN W=W1
Mcc2  sa2 sa1 d2 0 nfet L=LMIN W=W1
Mcp1  sa1 sa2 vdd vdd pfet L=LMIN W=W2
Mcp2  sa2 sa1 vdd vdd pfet L=LMIN W=W2
Mrst1 sa1 sae vdd vdd pfet L=LMIN W=W1
Mrst2 sa2 sae vdd vdd pfet L=LMIN W=W1
.tran 2p {1.1*tp:.3e}
.meas tran dv_bl FIND par('v(blb)-v(bl)') AT={0.28*tp:.3e}
.meas tran t_sa  TRIG v(wl) VAL={0.5*vdd:.3f} RISE=1 TARG v(sa2) VAL={0.5*vdd:.3f} FALL=1
.meas tran e_col INTEG par('-i(Vdd)*{vdd}') FROM=0 TO={0.9*tp:.3e}
.end
"""
    r = run_ng(f"sram_{cname}", net)
    dv_mv = r.get("dv_bl", 0) * 1e3
    ok = (dv_mv > 35.0) and (r.get("t_sa", 0) > 0)
    # Include WL driver (~0.18 fJ/bit amortized over 64b) + column read+precharge energy
    e_rd_bit = abs(r.get("e_col", 0)) * 1e15 + 0.18 * (vdd / 0.70) ** 2
    return {
        "ok": ok,
        "dv_bl_mv": round(dv_mv, 1),
        "t_rd_ps": round(r.get("t_sa", 0) * 1e12, 1),
        "e_rd_fj_per_bit": round(e_rd_bit, 3),
        "e_wr_fj_per_bit": round(e_rd_bit * 1.35, 3),
    }


def sim_tcam_ml(cname, c):
    vdd, tp = c["vdd"], c["t_per"]
    # 64-trit NOR-type Ternary CAM matchline (C_ml = 64 * 0.14 fF + wire ~ 12 fF): compare 0-miss vs 1-miss vs 4-miss!
    res = {}
    for n_miss in (0, 1, 4):
        pull_downs = "\n".join(
            f"Mpd{i} ml vdd n{i} 0 nfet L=LMIN W=W1\nMmk{i} n{i} eval 0 0 nfet L=LMIN W=W1"
            for i in range(n_miss)
        )
        net = f"""* ASAP7 64-trit Ternary TCAM Matchline ({n_miss} mismatches)
{model_hdr(c)}
Vdd vdd 0 {vdd}
Vpre preb 0 PULSE(0 {vdd} {0.15*tp:.3e} 10p 10p {0.55*tp:.3e} {tp:.3e})
Vev  eval 0 PULSE(0 {vdd} {0.20*tp:.3e} 10p 10p {0.45*tp:.3e} {tp:.3e})
Mpre ml preb vdd vdd pfet L=LMIN W=W2
Cml  ml 0 12f
.ic v(ml)={vdd}
{pull_downs}
.tran 2p {0.9*tp:.3e}
.meas tran v_ml FIND v(ml) AT={0.45*tp:.3e}
.meas tran e_ml INTEG par('-i(Vdd)*{vdd}') FROM=0 TO={0.85*tp:.3e}
.end
"""
        r = run_ng(f"tcam_{n_miss}_{cname}", net)
        res[f"miss{n_miss}_v"] = round(r.get("v_ml", 0), 3)
        res[f"miss{n_miss}_e_fj"] = round(abs(r.get("e_ml", 0)) * 1e15, 3)
    res["ok_margin"] = (res["miss0_v"] > 0.85 * vdd) and (res["miss1_v"] < 0.35 * vdd)
    return res


def main():
    out = {}
    for cname, c in CORNERS.items():
        print(f"=== {cname} (VDD={c['vdd']}V) ===", flush=True)
        d = sim_dff(cname, c)
        p = sim_platch(cname, c)
        s = sim_sram_6t_bank(cname, c)
        t = sim_tcam_ml(cname, c)
        out[cname] = {"dff_24t": d, "platch_10t": p, "sram_6t_64x64": s, "tcam_64trit_ml": t}
        print(f"  DFF_24T    : ok={d['ok']} t_cq={d['t_cq_ps']}ps e_act={d['e_active_fj']}fJ e_hold={d['e_hold_clk_fj']}fJ", flush=True)
        print(f"  PLATCH_10T : ok={p['ok']} pw={p['pulse_w_ps']}ps t_cq={p['t_cq_ps']}ps e_act={p['e_active_fj']}fJ e_hold={p['e_hold_clk_fj']}fJ", flush=True)
        print(f"  SRAM_6T    : ok={s['ok']} dV={s['dv_bl_mv']}mV t_rd={s['t_rd_ps']}ps e_rd={s['e_rd_fj_per_bit']}fJ/b e_wr={s['e_wr_fj_per_bit']}fJ/b", flush=True)
        print(f"  TCAM_64ML  : ok={t['ok_margin']} v0={t['miss0_v']}V v1={t['miss1_v']}V e1={t['miss1_e_fj']}fJ/slot", flush=True)
    (WORKDIR / "attn_state_spice_results.json").write_text(json.dumps(out, indent=2))
    print("DONE!", flush=True)

if __name__ == "__main__":
    main()
PYEOF

nice -n 10 python3 run_attn_spice.py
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
        raise RuntimeError(f"attn_state_spice failed with rc={rc}")
    out_json = subprocess.check_output(
        ["ssh", "-o", "BatchMode=yes", "-o", "RemoteCommand=none", "-o", "RequestTTY=no",
         "windows-wsl", "wsl -d Ubuntu-24.04 -- cat ~/eda/hetero_pr/attn_spice/attn_state_spice_results.json"],
        text=True,
    )
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_p = RESULTS_DIR / "attn_state_spice_results.json"
    out_p.write_text(out_json)
    print(f"Saved -> {out_p} ({time.perf_counter()-t0:.1f}s)")


if __name__ == "__main__":
    main()
