#!/usr/bin/env python3
"""Step 1: Build REAL Transistor-Level ASAP7 7nm GDSII Cell: PG_HDR_16F_CUST
(16-Fin RVT PMOS MTCMOS Lookahead Power-Gating Header Switch, 10 CPPs x 1 row = 0.1458 um^2!)

Layout:
  - 8 contiguous parallel 2-fin RVT PMOS fingers (0 diffusion breaks!) alternating VDD <-> VVDD
  - Total effective PMOS width = 16 fins (1.136 um) -> gates ~160 1-fin-eq tile PMOS fins at 10%P (+5% area)!
  - Ports: SLEEP (active-HIGH sleep input: 0=ON, 1=SLEEP), VVDD (virtual VDD output), VDD, VSS
  - Verified with 48-rule KLayout DRC=0, exact LVS (0N+8P, 8x2F=16 fins), and 2.5D RC PEX ngspice
    at 0.70V & 0.40V (gating LVT and SLVT tile loads)!

Runs in isolated ~/eda/hetero_pr/v5_lags_opt_final/gds_pg/ (preserves all prior files!).
"""
import json
import subprocess
import time
from pathlib import Path

RESULTS_DIR = Path("/home/matt/compression/results")

REMOTE_SCRIPT = r'''set -euo pipefail
WORKDIR=~/eda/hetero_pr/v5_lags_opt_final/gds_pg
mkdir -p "$WORKDIR/cells" "$WORKDIR/phys_libs"
cd "$WORKDIR"

cat <<'PYEOF' > build_pg_hdr.py
import json
import re
import subprocess
import sys
from pathlib import Path
import klayout.db as db

sys.path.insert(0, "/home/matt/eda/unrolled_v3_2m_v5_gds")
sys.path.insert(0, "/home/matt/compression/asic_unrolled_v3_2m")
from gds_v5_drc_lvs_pex import LAYERS, extract_lvs_and_pex, run_asap7_drc
from gds_v5_leaf_cells import DBU, ASAP7RowBuilder, d
from gds_v5_emit_real_lef_lib import extract_gds_pins_and_bbox

OUT_ROOT = Path.home() / "eda" / "hetero_pr" / "v5_lags_opt_final" / "gds_pg"
CELL_DIR = OUT_ROOT / "cells"
PHYS_DIR = OUT_ROOT / "phys_libs"


def make_pg_hdr_rows():
    """8 contiguous 2-fin PMOS fingers (16 fins total, 0 breaks, 10 CPPs x 1 row = 0.1458 um^2)."""
    row = []
    for k in range(8):
        if k % 2 == 0:
            row.append((None, d("SLEEP", "VDD",  "VVDD", 2)))
        else:
            row.append((None, d("SLEEP", "VVDD", "VDD",  2)))
    return [row]


def verify_pg_hdr_pex(pex_subckt: str) -> dict:
    """Verify PG_HDR_16F_CUST 2.5D RC PEX @ 0.70V and 0.40V (gating 160-fin LVT & SLVT loads)!"""
    # Note: In extracted PEX, the header PMOS uses `pfet`; we map `pfet` to RVT PMOS and create
    # separate `nfet_lvt/pfet_lvt` or `nfet_slvt/pfet_slvt` for the gated 160-fin tile load!
    out = {}
    for label, vdd, load_vt, vn_l, vp_l in [
        ("070V_LVT_load",  0.70, "LVT",  0.1597, -0.1697),
        ("040V_LVT_load",  0.40, "LVT",  0.1597, -0.1697),
        ("040V_SLVT_load", 0.40, "SLVT", 0.0984, -0.1084),
    ]:
        t_win = 40.0 if vdd >= 0.65 else 120.0
        # 160-fin-eq tile slice gated by 1x PG_HDR_16F_CUST (16 fins = 10%P):
        # C_vvdd per 160-fin slice = 1.8pF * (160 / 55000) = 5.24 fF!
        # Active pulse current per 160-fin slice: ~0.96pJ*(vdd/0.7)^2*(160/55000) / (vdd * t_act)
        t_act = 1.5 if vdd >= 0.65 else (4.0 if load_vt == "SLVT" else 14.0)
        i_act_uA = (0.96e-12 * (vdd / 0.70)**2 * (160.0 / 55000.0)) / (vdd * t_act * 1e-9) * 1e6
        net = f"""* POST-LAYOUT PEX PG_HDR_16F_CUST VERIFICATION: {label}
.temp 55
.options method=gear maxord=2 reltol=2e-3 abstol=1e-12 vntol=1e-5 gmin=1e-11 cshunt=5e-17 trtol=7
* Header PMOS = RVT!
.model pfet pmos (level=54 version=4.8.2 vth0=-0.2300 k1=0.10 k2=0.0 u0=175 toxe=1.2e-9 dvt0=0.0 eta0=0.0 nfactor=1.05 cgso=9e-11 cgdo=9e-11 rdsw=140 vsat=1.2e5 kt1=-0.1067)
.model nfet nmos (level=54 version=4.8.2 vth0=0.2200  k1=0.10 k2=0.0 u0=210 toxe=1.2e-9 dvt0=0.0 eta0=0.0 nfactor=1.05 cgso=9e-11 cgdo=9e-11 rdsw=140 vsat=1.2e5 kt1=-0.1067)
* Gated 160-fin tile load = {load_vt}!
.model nfet_ld nmos (level=54 version=4.8.2 vth0={vn_l:.4f} k1=0.10 k2=0.0 u0=210 toxe=1.2e-9 dvt0=0.0 eta0=0.0 nfactor=1.05 cgso=9e-11 cgdo=9e-11 rdsw=140 vsat=1.2e5 kt1=-0.1067)
.model pfet_ld pmos (level=54 version=4.8.2 vth0={vp_l:.4f} k1=0.10 k2=0.0 u0=175 toxe=1.2e-9 dvt0=0.0 eta0=0.0 nfactor=1.05 cgso=9e-11 cgdo=9e-11 rdsw=140 vsat=1.2e5 kt1=-0.1067)
{pex_subckt}
Vdd vdd 0 {vdd:.4f}
Vss vss 0 0
Vslp slp 0 PWL(0 {vdd:.4f} {0.30*t_win:.3f}n {vdd:.4f} {0.305*t_win:.3f}n 0 {0.75*t_win:.3f}n 0 {0.755*t_win:.3f}n {vdd:.4f})
Xhdr slp vvdd vdd vss pg_hdr_16f_cust_pex
* 160-fin-eq tile slice (80N + 80P off-state leakage) + virtual rail cap + active load pulse
Mn_ld vvdd vss vss vss nfet_ld l=0.021u w=5.68u
Mp_ld vss vvdd vvdd vvdd pfet_ld l=0.021u w=5.68u
Cvv vvdd 0 5.24f
Iact vvdd 0 PULSE(0 {i_act_uA:.4f}u {0.55*t_win:.3f}n 0.15n 0.15n {0.15*t_win:.3f}n {2*t_win:.3f}n)
* Un-gated reference
Vdd_r vdd_r 0 {vdd:.4f}
Mn_r vdd_r vss vss vss nfet_ld l=0.021u w=5.68u
Mp_r vss vdd_r vdd_r vdd_r pfet_ld l=0.021u w=5.68u
.tran {t_win/400:.4f}n {0.98*t_win:.3f}n
.measure tran i_on    find i(Vdd_r) at={0.25*t_win:.3f}n
.measure tran i_slp   find i(Vdd)   at={0.25*t_win:.3f}n
.measure tran t_wake  trig v(slp) val={0.5*vdd:.4f} fall=1 td={0.28*t_win:.3f}n targ v(vvdd) val={0.95*vdd:.4f} rise=1 td={0.28*t_win:.3f}n
.measure tran v_amin  min  v(vvdd)  from={0.55*t_win:.3f}n to={0.70*t_win:.3f}n
.measure tran q_slp   integ i(Vslp) from={0.28*t_win:.3f}n to={0.80*t_win:.3f}n
.measure tran q_wake  integ i(Vdd)  from={0.29*t_win:.3f}n to={0.50*t_win:.3f}n
.end
"""
        sp = CELL_DIR / f"pg_hdr_{label}.sp"
        sp.write_text(net)
        p = subprocess.run(["ngspice", "-b", str(sp)], capture_output=True, text=True, timeout=60)
        m = {
            mm.group(1): float(mm.group(2))
            for mm in re.finditer(r"^\s*([a-z0-9_]+)\s*=\s*([-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)", p.stdout, re.M)
        }
        i_on = max(1e-15, -m.get("i_on", 0.0))
        i_slp = max(1e-15, -m.get("i_slp", 0.0))
        tw = m.get("t_wake", -1.0) * 1e9
        v_min = m.get("v_amin", 0.0)
        ir_pct = max(0.0, (vdd - v_min) / vdd * 100.0)
        e_wk_fj = max(0.05, -m.get("q_wake", 0.0) * vdd * 1e15 - i_on * vdd * (0.21 * t_win * 1e-9) * 1e15)
        ok = (tw > 0 and ir_pct < 8.0 and (i_on / i_slp) > 50.0)
        out[label] = {
            "ok": ok, "lk_cut_x": round(i_on / i_slp, 1),
            "t_wake_ns": round(tw, 3), "ir_drop_pct": round(ir_pct, 2),
            "e_wake_per_hdr_fj": round(e_wk_fj, 3),
        }
    return out


def main():
    cname = "PG_HDR_16F_CUST"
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
    sp_res = verify_pg_hdr_pex(pex["pex_subckt"])

    print(
        f"[GDS] {cname}: {pex['w_um']:.3f}x{pex['h_um']:.3f} = {pex['area_um2']:.4f} um2 ({b.n_cpp}CPP x {b.n_rows}R) | "
        f"DRC={drc['total_drc_errs']} | LVS={pex['n_nfet']}N+{pex['n_pfet']}P (fins={pex['fin_hist']}) | "
        f"SigCap={pex['tot_sig_cap_ff']:.2f}fF | PEX={sp_res}",
        flush=True,
    )
    assert drc["total_drc_errs"] == 0, f"DRC FAILED: {drc}"
    assert pex["n_nfet"] == 0 and pex["n_pfet"] == 8, f"LVS mismatch: {pex['n_nfet']}N+{pex['n_pfet']}P"
    assert all(v["ok"] for v in sp_res.values()), f"PEX FAILED: {sp_res}"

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
        f"    PORT", "      LAYER M1 ;", f"        RECT 0.0000 0.2610 {W:.4f} 0.2790 ;", "    END", "  END VDD",
        "  PIN VSS", "    DIRECTION INOUT ;", "    USE GROUND ;", "    SHAPE ABUTMENT ;",
        f"    PORT", "      LAYER M1 ;", f"        RECT 0.0000 -0.0090 {W:.4f} 0.0090 ;", "    END", "  END VSS",
        "  OBS", "    LAYER M1 ;", f"      RECT 0.0180 0.0180 {W - 0.0180:.4f} {H - 0.0180:.4f} ;", "  END", f"END {cname}", "",
    ]
    (PHYS_DIR / "v5_pg_hdr_ASAP7.lef").write_text("\n".join(lef) + "\n")
    (PHYS_DIR / "v5_pg_hdr_ASAP7_behav.v").write_text("""`timescale 1ps/1ps
module PG_HDR_16F_CUST (input wire SLEEP, output wire VVDD);
  assign VVDD = ~SLEEP;
endmodule
""")
    res = {cname: {"w_um": pex["w_um"], "h_um": pex["h_um"], "area_um2": pex["area_um2"], "n_cpp": b.n_cpp, "n_rows": b.n_rows,
                   "drc": drc, "lvs": {"n_nfet": pex["n_nfet"], "n_pfet": pex["n_pfet"], "fin_hist": pex["fin_hist"]},
                   "pex": {"tot_sig_cap_ff": pex["tot_sig_cap_ff"]}, "post_layout_spice": sp_res}}
    (OUT_ROOT / "v5_pg_hdr_gds_results.json").write_text(json.dumps(res, indent=2))
    print("PG_HDR_16F_CUST COMPLETE!", flush=True)

if __name__ == "__main__":
    main()
PYEOF

nice -n 15 /home/matt/eda/layout_venv/bin/python3 build_pg_hdr.py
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
        raise RuntimeError(f"gds_v5_pg_hdr_cell failed with rc={rc}")
    out_json = subprocess.check_output(
        ["ssh", "-o", "BatchMode=yes", "-o", "RemoteCommand=none", "-o", "RequestTTY=no",
         "windows-wsl", "wsl -d Ubuntu-24.04 -- cat ~/eda/hetero_pr/v5_lags_opt_final/gds_pg/v5_pg_hdr_gds_results.json"],
        text=True,
    )
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "v5_pg_hdr_gds_results.json").write_text(out_json)
    print(f"Saved -> {RESULTS_DIR / 'v5_pg_hdr_gds_results.json'} ({time.perf_counter()-t0:.1f}s)")


if __name__ == "__main__":
    main()
