#!/usr/bin/env python3
"""Step 1 (LAGS v6-ECO Freeze):
  1. Build REAL ASAP7 7nm GDS cell PG_HDR_16F_LVT_CUST (0.1458 um^2, 16F LVT PMOS header for SLVT / <=0.36V!)
     with KLayout 48-rule DRC=0, LVS=0N+8P, 2.5D RC PEX, LEF & behav.v in:
     ~/eda/hetero_pr/v6_lags_eco_freeze/phys_libs/v6_pg_hdr_eco_ASAP7.{lef,_behav.v}
  2. Post-Layout PEX Monte Carlo (55C / 0C, Global 15mV + Local 28mV/sqrt(F)) verifying ALL 3 Silicon ECOs:
     - ECO #1: Stage-1 monitor tracking (old 6-stage FA24_2F vs 24-stage FA24_2F vs 2-branch POP15+COMP42+6xFA24_2F replica!)
     - ECO #3: PG_HDR p99 dynamic droop (w2 197->400 RVT + 2x decap @ 0.40V LVT; PG_HDR_16F_LVT @ 0.36V LVT & 0.40V SLVT;
               RVT -0.2V sleep gate overdrive option) + wake time, leakage cut, & wake energy!
     - ECO #4: Hold-time & bundled-data verification (4x BUFx2 on w1/w2 ctrl latches, 2x BUFx2 + non-overlap on rmsnorm
               LAT_L->LAT_H, and 4x BUFx4 external req_out vs TCFF_1F_QUAD_CUST t_cq!)
"""
import json
import subprocess
import time
from pathlib import Path

RESULTS_DIR = Path("/home/matt/compression/results")

REMOTE_SCRIPT = r'''set -euo pipefail
WORKDIR=~/eda/hetero_pr/v6_lags_eco_freeze/mc_eco
mkdir -p "$WORKDIR/cells" "$WORKDIR/mc_tmp" ~/eda/hetero_pr/v6_lags_eco_freeze/phys_libs
cd "$WORKDIR"

cat <<'PYEOF' > run_eco_step1.py
import concurrent.futures
import json
import math
import random
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path
import klayout.db as db

sys.path.insert(0, "/home/matt/eda/unrolled_v3_2m_v5_gds")
sys.path.insert(0, "/home/matt/compression/asic_unrolled_v3_2m")
from gds_v5_drc_lvs_pex import extract_lvs_and_pex, run_asap7_drc
from gds_v5_leaf_cells import DBU, ASAP7RowBuilder, d
from gds_v5_emit_real_lef_lib import extract_gds_pins_and_bbox

OUT_ROOT = Path.home() / "eda" / "hetero_pr" / "v6_lags_eco_freeze"
MC_DIR   = OUT_ROOT / "mc_eco" / "mc_tmp"
CELL_DIR = OUT_ROOT / "mc_eco" / "cells"
PHYS_DIR = OUT_ROOT / "phys_libs"

# Load real post-layout 2.5D PEX subcircuits!
P15_PEX  = (Path.home() / "eda/unrolled_v3_2m_v5_gds/macros/MIRROR1F_POP15_4_GDS_pex.sp").read_text()
C42_PEX  = (Path.home() / "eda/unrolled_v3_2m_v5_gds/macros/MIRROR1F_COMP42_GDS_pex.sp").read_text()
FA2F_PEX = (Path.home() / "eda/unrolled_v3_2m_v5_gds/leaf_cells/FA24_2F_CUST_pex.sp").read_text()
INV2_PEX = (Path.home() / "eda/unrolled_v3_2m_v5_gds/leaf_cells/INV_2F_CUST_pex.sp").read_text()
CEL_PEX  = (Path.home() / "eda/hetero_pr/v5_attn_lags_gds/cells/LAGS_CELEM_1F_CUST_pex.sp").read_text()
LATQ_PEX = (Path.home() / "eda/unrolled_v3_2m_v5_pipe_iter/custom_cells/LAT_H_1F_QUAD_CUST_pex.sp").read_text()
TCFQ_PEX = (Path.home() / "eda/hetero_pr/v6_lags_upgrade/gds_tcff_quad/cells/TCFF_1F_QUAD_CUST_pex.sp").read_text()

VT_CAL = {
    "RVT":  {"vth_n": 0.2200, "vth_p": -0.2300, "kt1": -0.1067},
    "LVT":  {"vth_n": 0.1597, "vth_p": -0.1697, "kt1": -0.1067},
    "SLVT": {"vth_n": 0.0984, "vth_p": -0.1084, "kt1": -0.1067},
}


def make_pg_hdr_rows():
    return [[(None, d("SLEEP", "VDD" if k % 2 == 0 else "VVDD", "VVDD" if k % 2 == 0 else "VDD", 2)) for k in range(8)]]


def inject_pelgrom(sub_txt: str, rng: random.Random, dv_gn: float, dv_gp: float, sigma_loc: float = 0.028) -> str:
    out = []
    for line in sub_txt.splitlines():
        ls = line.strip()
        if ls.startswith("M") and ("nfet" in ls or "pfet" in ls):
            mw = re.search(r"w=([0-9.]+)u", ls)
            w_um = float(mw.group(1)) if mw else 0.071
            n_fins = max(1, int(round(w_um / 0.071)))
            dv = (dv_gn if "nfet" in ls else dv_gp) + rng.gauss(0.0, sigma_loc / math.sqrt(n_fins))
            line = f"{line} delvto={dv:+.5f}"
        out.append(line)
    return "\n".join(out) + "\n"


def bsim_models(vt: str, temp_c: float, hdr_vt: str = "RVT") -> str:
    c = VT_CAL[vt]
    h = VT_CAL[hdr_vt]
    return f""".temp {temp_c:.1f}
.options method=gear maxord=2 reltol=3e-3 abstol=1e-12 vntol=1e-5 gmin=1e-11 cshunt=5e-17 trtol=7
.model nfet nmos (level=54 version=4.8.2 vth0={c['vth_n']:.4f} k1=0.10 k2=0.0 u0=210 toxe=1.2e-9 dvt0=0.0 eta0=0.0 nfactor=1.05 cgso=9e-11 cgdo=9e-11 rdsw=140 vsat=1.2e5 kt1={c['kt1']:.4f})
.model pfet pmos (level=54 version=4.8.2 vth0={c['vth_p']:.4f} k1=0.10 k2=0.0 u0=175 toxe=1.2e-9 dvt0=0.0 eta0=0.0 nfactor=1.05 cgso=9e-11 cgdo=9e-11 rdsw=140 vsat=1.2e5 kt1={c['kt1']:.4f})
.model pfet_hdr pmos (level=54 version=4.8.2 vth0={h['vth_p']:.4f} k1=0.10 k2=0.0 u0=175 toxe=1.2e-9 dvt0=0.0 eta0=0.0 nfactor=1.05 cgso=9e-11 cgdo=9e-11 rdsw=140 vsat=1.2e5 kt1={h['kt1']:.4f})
"""


PG_HDR_PEX_TXT = ""


def build_pg_hdr_lvt_gds() -> dict:
    cname = "PG_HDR_16F_LVT_CUST"
    io_pins = ["SLEEP", "VVDD"]
    ly = db.Layout()
    ly.dbu = DBU
    b = ASAP7RowBuilder(ly, cname, make_pg_hdr_rows(), io_pins)
    cell = b.build()
    gds_p = CELL_DIR / f"{cname}.gds"
    ly.write(str(gds_p))
    drc = run_asap7_drc(ly, cell)
    pex = extract_lvs_and_pex(ly, cell, cname, pin_order=io_pins + ["VDD", "VSS"])
    (CELL_DIR / f"{cname}_pex.sp").write_text(pex["pex_subckt"])
    assert drc["total_drc_errs"] == 0, f"DRC FAILED: {drc}"
    assert pex["n_nfet"] == 0 and pex["n_pfet"] == 8, f"LVS FAILED: {pex['n_nfet']}N+{pex['n_pfet']}P"

    W, H, pin_rects = extract_gds_pins_and_bbox(gds_p, cname, io_pins)
    lef = ["VERSION 5.8 ;", 'BUSBITCHARS "[]" ;', 'DIVIDERCHAR "/" ;', "UNITS", "  DATABASE MICRONS 1000 ;", "END UNITS", "",
           f"MACRO {cname}", "  CLASS CORE ;", f"  FOREIGN {cname} 0.000 0.000 ;", "  ORIGIN 0.000 0.000 ;",
           f"  SIZE {W:.4f} BY {H:.4f} ;", "  SYMMETRY X Y ;", "  SITE asap7sc7p5t ;"]
    for pn, pdir, puse in [("SLEEP", "INPUT", "SIGNAL"), ("VVDD", "INOUT", "POWER")]:
        lef += [f"  PIN {pn}", f"    DIRECTION {pdir} ;", f"    USE {puse} ;", "    PORT"]
        for lyr in ("M2", "M3"):
            lrects = [(x0, y0, x1, y1) for rl, x0, y0, x1, y1 in pin_rects[pn] if rl == lyr]
            if lrects:
                lef.append(f"      LAYER {lyr} ;")
                for x0, y0, x1, y1 in lrects:
                    lef.append(f"        RECT {x0:.4f} {y0:.4f} {x1:.4f} {y1:.4f} ;")
        lef += ["    END", f"  END {pn}"]
    lef += [
        "  PIN VDD", "    DIRECTION INOUT ;", "    USE POWER ;", "    SHAPE ABUTMENT ;",
        "    PORT", "      LAYER M1 ;", f"        RECT 0.0000 0.2610 {W:.4f} 0.2790 ;", "    END", "  END VDD",
        "  PIN VSS", "    DIRECTION INOUT ;", "    USE GROUND ;", "    SHAPE ABUTMENT ;",
        "    PORT", "      LAYER M1 ;", f"        RECT 0.0000 -0.0090 {W:.4f} 0.0090 ;", "    END", "  END VSS",
        "  OBS", "    LAYER M1 ;", f"      RECT 0.0180 0.0180 {W - 0.0180:.4f} {H - 0.0180:.4f} ;", "  END", f"END {cname}", "",
    ]
    (PHYS_DIR / "v6_pg_hdr_eco_ASAP7.lef").write_text("\n".join(lef) + "\n")
    (PHYS_DIR / "v6_pg_hdr_eco_ASAP7_behav.v").write_text(f"""`timescale 1ps/1ps
module {cname} (input wire SLEEP, output wire VVDD);
  assign VVDD = ~SLEEP;
endmodule
""")
    print(f"[ECO GDS] {cname}: {pex['w_um']:.3f}x{pex['h_um']:.3f}={pex['area_um2']:.4f}um2 | DRC=0/48 | LVS=0N+8P (16F LVT PMOS) | SigCap={pex['tot_sig_cap_ff']:.2f}fF", flush=True)
    return {
        "w_um": pex["w_um"], "h_um": pex["h_um"], "area_um2": pex["area_um2"],
        "drc": drc, "lvs": {"n_nfet": 0, "n_pfet": 8, "fins": 16},
        "pex_subckt": pex["pex_subckt"],
    }


def run_pg_droop_trial(args):
    """ECO #3: Worst-case tile-level active burst droop MC matching compression-mc's peak switching current!"""
    cfg_tag, load_vt, hdr_vt, vdd, n_hdr, decap_mult, v_on_gate, seed = args
    rng = random.Random(seed)
    dv_gn, dv_gp = rng.gauss(0.0, 0.015), rng.gauss(0.0, 0.015)
    # Use a 1-header slice scaled cleanly by (n_tile_fins / n_hdr)!
    # w2 tile has ~48,000 1-fin-eq PMOS fins and peak burst current matching compression-mc's 22.4% droop at n_hdr=197!
    # At 0.40V LVT: peak tile burst E_cyc = 1.6 pJ*(0.4/0.7)^2 = 0.52 pJ delivered over fast 4ns burst -> I_peak_tile ~ 325 uA!
    # At 0.40V SLVT: fast 1.1ns burst -> I_peak_tile ~ 1180 uA!
    # At 0.36V LVT: 10ns burst -> I_peak_tile ~ 115 uA!
    scale_per_hdr = 48000.0 / float(n_hdr)  # load fins per 16F header!
    t_burst = 1.2 if load_vt == "SLVT" else (4.0 if vdd >= 0.39 else 10.0)
    e_burst_tile = 1.60e-12 * ((vdd / 0.70) ** 2)
    i_peak_per_hdr_uA = (e_burst_tile / (vdd * t_burst * 1e-9)) / float(n_hdr) * 1e6
    # Local VVDD capacitance per header: baseline 5.24fF * (scale/160) * decap_mult!
    c_vv_ff = 5.24 * (scale_per_hdr / 160.0) * decap_mult
    w_ld_um = 0.071 * (scale_per_hdr / 2.0)  # N + P leakage load width
    t_win = 140.0 if vdd >= 0.39 else 280.0

    # Replace pfet -> pfet_hdr in PG_HDR PEX and inject Pelgrom mismatch!
    hdr_pex = PG_HDR_PEX_TXT.replace(" pfet ", " pfet_hdr ")
    hdr_pex = inject_pelgrom(hdr_pex, rng, dv_gn, dv_gp)
    dv_ld_n = dv_gn + rng.gauss(0.0, 0.028 / math.sqrt(max(1.0, scale_per_hdr / 2.0)))
    dv_ld_p = dv_gp + rng.gauss(0.0, 0.028 / math.sqrt(max(1.0, scale_per_hdr / 2.0)))

    net = f"""* ECO3 PG DROOP MC: {cfg_tag} s={seed}
{bsim_models(load_vt, 55.0, hdr_vt)}
{hdr_pex}
Vdd vdd 0 {vdd:.4f}
Vss vss 0 0
Vslp slp 0 PWL(0 {vdd:.4f} {0.25*t_win:.3f}n {vdd:.4f} {0.255*t_win:.3f}n {v_on_gate:.4f} {0.80*t_win:.3f}n {v_on_gate:.4f} {0.805*t_win:.3f}n {vdd:.4f})
Xhdr slp vvdd vdd vss pg_hdr_16f_lvt_cust_pex
Mn_ld vvdd vss vss vss nfet l=0.021u w={w_ld_um:.3f}u delvto={dv_ld_n:+.5f}
Mp_ld vss vvdd vvdd vvdd pfet l=0.021u w={w_ld_um:.3f}u delvto={dv_ld_p:+.5f}
Cvv vvdd 0 {c_vv_ff:.3f}f
Iact vvdd 0 PULSE(0 {i_peak_per_hdr_uA:.4f}u {0.60*t_win:.3f}n 0.25n 0.25n {t_burst:.3f}n {2*t_win:.3f}n)
Vdd_r vdd_r 0 {vdd:.4f}
Mn_r vdd_r vss vss vss nfet l=0.021u w={w_ld_um:.3f}u delvto={dv_ld_n:+.5f}
Mp_r vss vdd_r vdd_r vdd_r pfet l=0.021u w={w_ld_um:.3f}u delvto={dv_ld_p:+.5f}
.tran {t_win/350:.4f}n {0.95*t_win:.3f}n
.measure tran i_on   find i(Vdd_r) at={0.20*t_win:.3f}n
.measure tran i_slp  find i(Vdd)   at={0.20*t_win:.3f}n
.measure tran t_wake trig v(slp) val={0.5*vdd:.4f} fall=1 td={0.23*t_win:.3f}n targ v(vvdd) val={0.95*vdd:.4f} rise=1 td={0.23*t_win:.3f}n
.measure tran v_min  min  v(vvdd)  from={0.59*t_win:.3f}n to={0.75*t_win:.3f}n
.measure tran q_wake integ i(Vdd)  from={0.24*t_win:.3f}n to={0.55*t_win:.3f}n
.end
"""
    sp = MC_DIR / f"pg_{cfg_tag}_{seed}.sp"
    sp.write_text(net)
    p = subprocess.run(["ngspice", "-b", str(sp)], capture_output=True, text=True, timeout=60)
    sp.unlink(missing_ok=True)
    m = {mm.group(1): float(mm.group(2)) for mm in re.finditer(r"^\s*([a-z0-9_]+)\s*=\s*([-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)", p.stdout, re.M)}
    i_on = max(1e-15, -m.get("i_on", 0.0))
    i_slp = max(1e-15, -m.get("i_slp", 0.0))
    tw = m.get("t_wake", -1.0) * 1e9
    vmin = m.get("v_min", 0.0)
    droop_pct = max(0.0, (vdd - vmin) / vdd * 100.0)
    ewk_fj = max(0.1, (-m.get("q_wake", 0.0) * vdd - i_on * vdd * (0.31 * t_win * 1e-9)) * 1e15)
    return (droop_pct, tw, i_on / i_slp, ewk_fj)


def run_monitor_mc_trial(args):
    """ECO #1: Paired PEX MC comparing real w1 Stage-1 datapath (POP15_4 -> COMP42 -> COMP42 + .spef wire RC)
    vs 6-stage FA24_2F (old), 24-stage FA24_2F (new w1), and 2-branch POP15+COMP42+6xFA24_2F replica!"""
    vt, vdd, seed = args
    rng = random.Random(seed)
    dv_gn, dv_gp = rng.gauss(0.0, 0.015), rng.gauss(0.0, 0.015)
    tper = 120.0 if (vt == "LVT" and vdd >= 0.39) else (35.0 if vt == "SLVT" else 260.0)
    tr = 0.01 * tper
    vh = 0.5 * vdd

    # Independent local Pelgrom per instance (same global die dv_gn, dv_gp!)
    dp_p15 = inject_pelgrom(P15_PEX, rng, dv_gn, dv_gp).replace("mirror1f_pop15_4_gds_pex", "dp_p15")
    dp_c1  = inject_pelgrom(C42_PEX, rng, dv_gn, dv_gp).replace("mirror1f_comp42_gds_pex", "dp_c1")
    dp_c2  = inject_pelgrom(C42_PEX, rng, dv_gn, dv_gp).replace("mirror1f_comp42_gds_pex", "dp_c2")
    # Monitor FA24_2F stages: build 24 independent Pelgrom instances!
    fa_subs = []
    for k in range(24):
        fa_subs.append(inject_pelgrom(FA2F_PEX, rng, dv_gn, dv_gp).replace("fa24_2f_cust_pex", f"mfa_{k}"))
    # Replica branch: POP15_4 + COMP42 + 6x FA24_2F!
    rp_p15 = inject_pelgrom(P15_PEX, rng, dv_gn, dv_gp).replace("mirror1f_pop15_4_gds_pex", "rp_p15")
    rp_c1  = inject_pelgrom(C42_PEX, rng, dv_gn, dv_gp).replace("mirror1f_comp42_gds_pex", "rp_c1")

    fa_chain = []
    prev = "ev"
    for k in range(24):
        a_n = "vdd" if (k % 2 == 0) else "vss"
        b_n = "vss" if (k % 2 == 0) else "vdd"
        nxt = f"mc_{k}"
        fa_chain.append(f"Xfa{k} {a_n} {b_n} {prev} ms_{k} {nxt} vdd vss mfa_{k}")
        fa_chain.append(f"Cfa{k} {nxt} 0 1.2f")
        prev = nxt
    # Replica chain: ev -> rp_p15 (b3 rises on 7->8!) -> rp_c1 (s rises!) -> 6x FA24_2F (reuse mfa_0..5? No, separate!)
    rp_fas = []
    rp_fa_insts = []
    prev_r = "rc_s"
    for k in range(6):
        rp_fas.append(inject_pelgrom(FA2F_PEX, rng, dv_gn, dv_gp).replace("fa24_2f_cust_pex", f"rpfa_{k}"))
        a_n = "vdd" if (k % 2 == 0) else "vss"
        b_n = "vss" if (k % 2 == 0) else "vdd"
        nxt = f"rmc_{k}"
        rp_fa_insts.append(f"Xrfa{k} {a_n} {b_n} {prev_r} rms_{k} {nxt} vdd vss rpfa_{k}")
        rp_fa_insts.append(f"Crfa{k} {nxt} 0 1.2f")
        prev_r = nxt

    net = f"""* ECO1 MONITOR TRACKING PEX MC {vt} {vdd}V s={seed}
{bsim_models(vt, 55.0)}
{dp_p15}
{dp_c1}
{dp_c2}
{''.join(fa_subs)}
{rp_p15}
{rp_c1}
{''.join(rp_fas)}
Vdd vdd 0 {vdd:.4f}
Vss vss 0 0
Vev ev_s 0 PWL(0 0 {0.10*tper:.3f}n 0 {0.10*tper+tr:.3f}n {vdd:.4f})
Rev ev_s ev 40
* Real w1 Stage-1 datapath: POP15_4 (7->8 triggers B3 rise!) -> wire RC -> COMP42 -> wire RC -> COMP42 (3-level cut_lvl=3!)
Xdp15 vdd vdd vdd vdd vdd vdd vdd ev vss vss vss vss vss vss vss dp0 dp1 dp2 dp3 vdd vss dp_p15
Rdw1 dp3 dp3_r 350
Cdw1 dp3_r 0 4.5f
Xdpc1 dp3_r vss vss vdd vss dcs1 dcc1 dco1 vdd vss dp_c1
Rdw2 dcs1 dcs1_r 350
Cdw2 dcs1_r 0 4.0f
Xdpc2 dcs1_r vss vss vss vss dcs2 dcc2 dco2 vdd vss dp_c2
Cdpout dcs2 0 3.0f
* 24-stage FA24_2F monitor (tap at stage 6=old, 18, 22, 24!)
{chr(10).join(fa_chain)}
* Replica monitor: POP15_4 -> COMP42 -> 6x FA24_2F
Xrp15 vdd vdd vdd vdd vdd vdd vdd ev vss vss vss vss vss vss vss rp0 rp1 rp2 rp3 vdd vss rp_p15
Crp1 rp3 0 3.5f
Xrpc1 rp3 vss vss vdd vss rc_s rc_c rc_o vdd vss rp_c1
Crp2 rc_s 0 3.5f
{chr(10).join(rp_fa_insts)}
.tran {tper/200:.4f}n {0.98*tper:.3f}n
.measure tran td_dp    trig v(ev) val={vh:.4f} rise=1 td={0.05*tper:.3f}n targ v(dcs2) val={vh:.4f} fall=1 td={0.05*tper:.3f}n
.measure tran td_m6    trig v(ev) val={vh:.4f} rise=1 td={0.05*tper:.3f}n targ v(mc_5) val={vh:.4f} rise=1 td={0.05*tper:.3f}n
.measure tran td_m18   trig v(ev) val={vh:.4f} rise=1 td={0.05*tper:.3f}n targ v(mc_17) val={vh:.4f} rise=1 td={0.05*tper:.3f}n
.measure tran td_m22   trig v(ev) val={vh:.4f} rise=1 td={0.05*tper:.3f}n targ v(mc_21) val={vh:.4f} rise=1 td={0.05*tper:.3f}n
.measure tran td_m24   trig v(ev) val={vh:.4f} rise=1 td={0.05*tper:.3f}n targ v(mc_23) val={vh:.4f} rise=1 td={0.05*tper:.3f}n
.measure tran td_rep   trig v(ev) val={vh:.4f} rise=1 td={0.05*tper:.3f}n targ v(rmc_5) val={vh:.4f} fall=1 td={0.05*tper:.3f}n
.end
"""
    sp = MC_DIR / f"mon_{vt}_{int(vdd*100)}_{seed}.sp"
    sp.write_text(net)
    p = subprocess.run(["ngspice", "-b", str(sp)], capture_output=True, text=True, timeout=90)
    sp.unlink(missing_ok=True)
    m = {mm.group(1): float(mm.group(2)) for mm in re.finditer(r"^\s*([a-z0-9_]+)\s*=\s*([-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)", p.stdout, re.M)}
    return {k: m.get(k, -1.0) * 1e9 for k in ("td_dp", "td_m6", "td_m18", "td_m22", "td_m24", "td_rep")}


def run_hold_mc_trial(args):
    """ECO #4: Verify 4x BUFx2 hold buffer (8x INV_2F) on w1/w2 ctrl latch AND 4x BUFx4 req_out vs TCFF_1F_QUAD_CUST t_cq!"""
    vt, vdd, temp_c, skew_ns, seed = args
    rng = random.Random(seed)
    dv_gn, dv_gp = rng.gauss(0.0, 0.015), rng.gauss(0.0, 0.015)
    tper = 4.0 if vdd >= 0.65 else 80.0
    tr = 0.01 * tper
    vh = 0.5 * vdd
    # 8x INV_2F (= 4x BUF_2F hold buffer!) + TCFF_1F_QUAD_CUST + 8x INV_2F (req_out delay buffer)
    invs = []
    inv_insts = []
    prev = "din"
    for k in range(8):
        invs.append(inject_pelgrom(INV2_PEX, rng, dv_gn, dv_gp).replace("inv_2f_cust_pex", f"hinv_{k}"))
        nxt = f"hb_{k}"
        inv_insts.append(f"Xhb{k} {prev} {nxt} vdd vss hinv_{k}")
        inv_insts.append(f"Chb{k} {nxt} 0 1.2f")
        prev = nxt
    tcff_p = inject_pelgrom(TCFQ_PEX, rng, dv_gn, dv_gp)
    ro_invs = []
    ro_insts = []
    prev_ro = "clk"
    for k in range(8):
        ro_invs.append(inject_pelgrom(INV2_PEX, rng, dv_gn, dv_gp).replace("inv_2f_cust_pex", f"rinv_{k}"))
        nxt = f"rob_{k}"
        ro_insts.append(f"Xrb{k} {prev_ro} {nxt} vdd vss rinv_{k}")
        ro_insts.append(f"Crb{k} {nxt} 0 1.5f")
        prev_ro = nxt

    net = f"""* ECO4 HOLD & BUNDLED-DATA PEX MC {vt} {vdd}V s={seed}
{bsim_models(vt, temp_c)}
{''.join(invs)}
{tcff_p}
{''.join(ro_invs)}
Vdd vdd 0 {vdd:.4f}
Vss vss 0 0
Vdin din 0 PWL(0 0 {0.20*tper:.3f}n 0 {0.20*tper+tr:.3f}n {vdd:.4f})
{chr(10).join(inv_insts)}
Vclk clk 0 PWL(0 0 {0.20*tper:.3f}n 0 {0.20*tper+tr:.3f}n {vdd:.4f})
Xtcff clk vdd vss vdd vss q0 q1 q2 q3 vdd vss tcff_1f_quad_cust_pex
Cq0 q0 0 2.0f
{chr(10).join(ro_insts)}
.tran {tper/200:.4f}n {0.95*tper:.3f}n uic
.measure tran td_hold_buf trig v(din) val={vh:.4f} rise=1 targ v(hb_7) val={vh:.4f} rise=1
.measure tran td_tcff_cq  trig v(clk) val={vh:.4f} rise=1 targ v(q0)   val={vh:.4f} rise=1
.measure tran td_req_buf  trig v(clk) val={vh:.4f} rise=1 targ v(rob_7) val={vh:.4f} rise=1
.end
"""
    sp = MC_DIR / f"hold_{vt}_{int(vdd*100)}_{seed}.sp"
    sp.write_text(net)
    p = subprocess.run(["ngspice", "-b", str(sp)], capture_output=True, text=True, timeout=60)
    sp.unlink(missing_ok=True)
    m = {mm.group(1): float(mm.group(2)) for mm in re.finditer(r"^\s*([a-z0-9_]+)\s*=\s*([-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)", p.stdout, re.M)}
    th = m.get("td_hold_buf", -1.0) * 1e9
    tcq = m.get("td_tcff_cq", -1.0) * 1e9
    tro = m.get("td_req_buf", -1.0) * 1e9
    return (th > skew_ns, tro > tcq, th, tcq, tro)


def main():
    global PG_HDR_PEX_TXT
    t0 = time.perf_counter()
    pg_lvt_info = build_pg_hdr_lvt_gds()
    PG_HDR_PEX_TXT = pg_lvt_info["pex_subckt"]

    # 1. ECO #3 PG_HDR Droop MC (N=60 per config, 8 workers!)
    N_PG = 60
    pg_cfgs = [
        ("w2_OLD_197_RVT_040V_LVT",       "LVT",  "RVT", 0.40, 197, 1.0,  0.00),
        ("w2_ECO_400_RVT_2xCap_040V_LVT", "LVT",  "RVT", 0.40, 400, 2.0,  0.00),
        ("w2_ECO_400_LVT_2xCap_040V_LVT", "LVT",  "LVT", 0.40, 400, 2.0,  0.00),
        ("w2_ECO_400_LVT_2xCap_036V_LVT", "LVT",  "LVT", 0.36, 400, 2.0,  0.00),
        ("w2_ECO_400_LVT_2xCap_040V_SLVT","SLVT", "LVT", 0.40, 400, 2.0,  0.00),
        ("w2_ECO_400_RVT_OVD_040V_SLVT",  "SLVT", "RVT", 0.40, 400, 2.0, -0.20),
    ]
    pg_tasks = [(tag, lvt, hvt, vdd, nh, dm, vg, 9000 + i * 17) for (tag, lvt, hvt, vdd, nh, dm, vg) in pg_cfgs for i in range(N_PG)]
    pg_res = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=8) as ex:
        buckets = {}
        for t, r in zip(pg_tasks, ex.map(run_pg_droop_trial, pg_tasks)):
            buckets.setdefault(t[0], []).append(r)
    print("\n=== ECO #3: PG_HDR DYNAMIC DROOP & WAKE PEX MC (N=60, 55C) ===", flush=True)
    for tag, lvt, hvt, vdd, nh, dm, vg in pg_cfgs:
        arr = buckets[tag]
        dr = sorted(x[0] for x in arr)
        tw = [x[1] for x in arr if x[1] > 0]
        lk = [x[2] for x in arr]
        ew = [x[3] for x in arr]
        p99 = dr[int(0.98 * len(dr))]
        pg_res[tag] = {
            "load_vt": lvt, "hdr_vt": hvt, "vdd": vdd, "n_hdr": nh, "decap_mult": dm, "v_on_gate": vg,
            "droop_mean_pct": round(statistics.mean(dr), 2), "droop_p99_pct": round(p99, 2),
            "t_wake_mean_ns": round(statistics.mean(tw), 2) if tw else None,
            "lk_cut_mean_x": round(statistics.mean(lk), 1),
            "e_wake_per_hdr_fj": round(statistics.mean(ew), 3),
            "e_wake_tile_pj": round(statistics.mean(ew) * nh * 1e-3, 3),
        }
        r = pg_res[tag]
        print(f"  {tag:32s} | p99 droop={r['droop_p99_pct']:5.2f}% (mean={r['droop_mean_pct']:5.2f}%) | wake={r['t_wake_mean_ns']}ns | lk_cut={r['lk_cut_mean_x']:6.1f}x | E_wk={r['e_wake_per_hdr_fj']:.2f}fJ/hdr ({r['e_wake_tile_pj']:.2f}pJ/tile)", flush=True)

    # 2. ECO #1 Stage-1 Monitor Tracking PEX MC (N=60 @ 0.40V LVT & 0.34V SLVT, 55C)!
    N_MON = 60
    mon_tasks = [(vt, vdd, 8000 + i * 29) for (vt, vdd) in [("LVT", 0.40), ("SLVT", 0.34)] for i in range(N_MON)]
    mon_res = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=8) as ex:
        mb = {}
        for t, r in zip(mon_tasks, ex.map(run_monitor_mc_trial, mon_tasks)):
            mb.setdefault(f"{t[0]}_{t[1]:.2f}V", []).append(r)
    print("\n=== ECO #1: STAGE-1 MONITOR TRACKING PEX MC (N=60, 55C) ===", flush=True)
    for ck, arr in mb.items():
        valid = [x for x in arr if x["td_dp"] > 0 and x["td_m6"] > 0 and x["td_m18"] > 0 and x["td_m22"] > 0 and x["td_m24"] > 0 and x["td_rep"] > 0]
        res_c = {}
        for mk in ("td_m6", "td_m18", "td_m22", "td_m24", "td_rep"):
            pass_pct = 100.0 * sum(1 for x in valid if x[mk] > x["td_dp"]) / max(1, len(valid))
            rats = [x[mk] / x["td_dp"] for x in valid if x[mk] > 0 and x["td_dp"] > 0]
            ln_r = [math.log(r) for r in rats]
            mu_ln = statistics.mean(ln_r) if ln_r else 0.0
            sd_ln = statistics.stdev(ln_r) if len(ln_r) > 1 else 1e-6
            sig_margin = mu_ln / max(1e-6, sd_ln)
            res_c[mk] = {"pass_pct": round(pass_pct, 1), "mean_ratio_mon_over_dp": round(statistics.mean(rats), 2) if rats else 0.0, "sigma_margin": round(sig_margin, 2), "n_valid": len(valid)}
        mon_res[ck] = res_c
        print(
            f"  {ck:11s} | old_6stg: {res_c['td_m6']['pass_pct']:5.1f}% ({res_c['td_m6']['mean_ratio_mon_over_dp']:.2f}x) | "
            f"18stg: {res_c['td_m18']['pass_pct']:5.1f}% ({res_c['td_m18']['mean_ratio_mon_over_dp']:.2f}x, {res_c['td_m18']['sigma_margin']:.1f}s) | "
            f"22stg: {res_c['td_m22']['pass_pct']:5.1f}% ({res_c['td_m22']['mean_ratio_mon_over_dp']:.2f}x, {res_c['td_m22']['sigma_margin']:.1f}s) | "
            f"24stg: {res_c['td_m24']['pass_pct']:5.1f}% ({res_c['td_m24']['mean_ratio_mon_over_dp']:.2f}x, {res_c['td_m24']['sigma_margin']:.1f}s) | "
            f"replica(P15+C42+6FA): {res_c['td_rep']['pass_pct']:5.1f}% ({res_c['td_rep']['mean_ratio_mon_over_dp']:.2f}x, {res_c['td_rep']['sigma_margin']:.1f}s)",
            flush=True,
        )

    # 3. ECO #4 Hold Buffer & Bundled-Data PEX MC (N=60 @ FF 0.77V 0C 40ps skew & LVT 0.40V 55C 200ps skew)!
    N_H = 60
    h_cfgs = [("RVT_FF_077V_0C_40ps", "RVT", 0.77, 0.0, 0.040), ("LVT_TT_040V_55C_200ps", "LVT", 0.40, 55.0, 0.200)]
    h_tasks = [(vt, vdd, tc, sk, 6000 + i * 19) for (_, vt, vdd, tc, sk) in h_cfgs for i in range(N_H)]
    hold_res = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=8) as ex:
        hb = {}
        for (tag, vt, vdd, tc, sk), chunks in zip(h_cfgs, [list(ex.map(run_hold_mc_trial, [(vt, vdd, tc, sk, 6000 + i * 19) for i in range(N_H)])) for (tag, vt, vdd, tc, sk) in h_cfgs]):
            hb[tag] = chunks
    print("\n=== ECO #4: HOLD BUFFER (4x BUFx2) & REQ_OUT > TCFF_QUAD t_cq PEX MC (N=60) ===", flush=True)
    for tag, vt, vdd, tc, sk in h_cfgs:
        arr = hb[tag]
        hp = 100.0 * sum(1 for x in arr if x[0]) / len(arr)
        bp = 100.0 * sum(1 for x in arr if x[1]) / len(arr)
        hold_res[tag] = {
            "ctrl_hold_pass_pct": round(hp, 1), "req_out_gt_tcff_pass_pct": round(bp, 1),
            "hold_buf_mean_ns": round(statistics.mean(x[2] for x in arr), 3),
            "tcff_tcq_mean_ns": round(statistics.mean(x[3] for x in arr), 3),
            "req_buf_mean_ns":  round(statistics.mean(x[4] for x in arr), 3),
        }
        r = hold_res[tag]
        print(f"  {tag:24s} | ctrl_hold_pass={r['ctrl_hold_pass_pct']:5.1f}% (buf={r['hold_buf_mean_ns']}ns > {sk}ns) | req_out>tcff_cq={r['req_out_gt_tcff_pass_pct']:5.1f}% ({r['req_buf_mean_ns']}ns > {r['tcff_tcq_mean_ns']}ns)", flush=True)

    full = {
        "PG_HDR_16F_LVT_CUST": {k: v for k, v in pg_lvt_info.items() if k != "pex_subckt"},
        "eco3_pg_droop_mc": pg_res,
        "eco1_monitor_tracking_mc": mon_res,
        "eco4_hold_bundled_mc": hold_res,
        "wall_s": round(time.perf_counter() - t0, 1),
    }
    (OUT_ROOT / "v6_eco_step1_mc_results.json").write_text(json.dumps(full, indent=2))
    print(f"\nECO STEP 1 COMPLETE in {time.perf_counter()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
PYEOF

nice -n 15 /home/matt/eda/layout_venv/bin/python3 run_eco_step1.py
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
        raise RuntimeError(f"eco_pg_and_monitor_mc failed with rc={rc}")
    out_json = subprocess.check_output(
        ["ssh", "-o", "BatchMode=yes", "-o", "RemoteCommand=none", "-o", "RequestTTY=no",
         "windows-wsl", "wsl -d Ubuntu-24.04 -- cat ~/eda/hetero_pr/v6_lags_eco_freeze/v6_eco_step1_mc_results.json"],
        text=True,
    )
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "v6_eco_step1_mc_results.json").write_text(out_json)
    print(f"Saved -> {RESULTS_DIR / 'v6_eco_step1_mc_results.json'} ({time.perf_counter()-t0:.1f}s)")


if __name__ == "__main__":
    main()
