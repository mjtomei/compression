#!/usr/bin/env python3
"""Build REAL Transistor-Level ASAP7 7nm GDSII Cell: CCA_BIT_RTZ_1F_CUST
(38-FinFET O(1)-Parallel-RTZ Self-Timed Dual-Rail Carry-Completion Adder Bit-Slice!)

Upgrades CCA_BIT_1F_CUST (+4 FinFETs, +1 CPP = 0.4666 um^2) by replacing the CO/COB output
inverters with 2-fin NOR2(nco, EVALB) and NOR2(ncb, EVALB):
  - EVALB=1 (RTZ): CO=0, COB=0, DONE=0 in O(1) (1 gate delay across ALL bits in parallel —
    eliminates the O(N) 12-bit RTZ carry ripple AND eliminates A/B spacer muxes & switching!)
  - EVALB=0 (Eval): CO = MAJ3(A, B, CI), COB = MAJ3(~A, ~B, CIB), DONE = CO | COB!

Runs in isolated ~/eda/hetero_pr/v5_lags_islands/gds_rtz/ (preserves all prior files!).
"""
import json
import subprocess
import time
from pathlib import Path

RESULTS_DIR = Path("/home/matt/compression/results")

REMOTE_SCRIPT = r'''set -euo pipefail
WORKDIR=~/eda/hetero_pr/v5_lags_islands/gds_rtz
mkdir -p "$WORKDIR/cells" "$WORKDIR/phys_libs"
cd "$WORKDIR"

cat <<'PYEOF' > build_cca_rtz.py
import json
import re
import subprocess
import sys
from pathlib import Path
import klayout.db as db

sys.path.insert(0, "/home/matt/eda/unrolled_v3_2m_v5_gds")
sys.path.insert(0, "/home/matt/compression/asic_unrolled_v3_2m")
from gds_v5_drc_lvs_pex import LAYERS, extract_lvs_and_pex, run_asap7_drc
from gds_v5_leaf_cells import DBU, ASAP7RowBuilder, d, make_inv_cols
from gds_v5_emit_real_lef_lib import extract_gds_pins_and_bbox

OUT_ROOT = Path.home() / "eda" / "hetero_pr" / "v5_lags_islands" / "gds_rtz"
CELL_DIR = OUT_ROOT / "cells"
PHYS_DIR = OUT_ROOT / "phys_libs"
LVT_N, LVT_P, KT1 = 0.1597, -0.1697, -0.1067


def make_maj3_cols(a, b, c, zn, pfx=""):
    n1, n2, p1, p2 = f"{pfx}n1", f"{pfx}n2", f"{pfx}p1", f"{pfx}p2"
    return [
        (d(a, "VSS", n1,   1), d(a, "VDD", p1,   1)),
        (d(b, n1,    zn,   1), d(b, p1,    zn,   1)),
        (d(c, zn,    n2,   1), d(c, zn,    p2,   1)),
        (d(a, n2,   "VSS", 1), d(a, p2,   "VDD", 1)),
        (d(b, "VSS", n2,   1), d(b, "VDD", p2,   1)),
    ]


def make_nor2_cols(a, b, zn, fins=1, pfx=""):
    p1 = f"{pfx}p1"
    return [
        (d(a, "VSS", zn,   fins), d(a, "VDD", p1, fins)),
        (d(b, zn,   "VSS", fins), d(b, p1,    zn, fins)),
    ]


def make_cca_rtz_rows():
    """38-FinFET (19N+19P) O(1)-RTZ CCA Bit-Slice (16 CPPs x 2 rows = 0.4666 um^2)."""
    row0 = (
        make_inv_cols("A", "ab", 1)
        + [(None, None)]
        + make_maj3_cols("A", "B", "CI", "nco", "co_")
        + [(None, None)]
        + make_nor2_cols("nco", "EVALB", "CO", fins=2, pfx="nco_")
        + [(None, None)]
        + make_nor2_cols("CO", "COB", "ndn", fins=1, pfx="dn_")
        + [(None, None)]
    )
    row1 = (
        make_inv_cols("B", "bb", 1)
        + [(None, None)]
        + make_maj3_cols("ab", "bb", "CIB", "ncb", "cb_")
        + [(None, None)]
        + make_nor2_cols("ncb", "EVALB", "COB", fins=2, pfx="ncb_")
        + [(None, None), (None, None), (None, None)]
        + make_inv_cols("ndn", "DONE", 2)
    )
    return [row0, row1]


def verify_cca_rtz_pex(pex_subckt: str) -> dict:
    # Verify EVALB=1 (RTZ forces CO=0, COB=0, DONE=0 even for A=1,B=1,CI=1!) AND all 12 EVALB=0 states!
    # (evalb, a, b, ci, cib, eco, ecob, edn)
    vecs = [
        (1, 1, 1, 1, 0, 0, 0, 0),
        (1, 0, 0, 0, 1, 0, 0, 0),
    ]
    for ci, cib in [(0,0), (1,0), (0,1)]:
        for a in (0, 1):
            for b in (0, 1):
                co = (a & b) | ((a | b) & ci)
                cob = ((1-a) & (1-b)) | (((1-a) | (1-b)) & cib)
                vecs.append((0, a, b, ci, cib, co, cob, co | cob))
    # Append clean Eval (0->1) and O(1) RTZ (1->0) delay cycles at end:
    # i_ev-1: evalb=1, a=0, b=1, ci=1, cib=0 -> co=0, dn=0
    # i_ev:   evalb=0, a=0, b=1, ci=1, cib=0 -> co=1, dn=1 (measures td_ev!)
    # i_rtz:  evalb=1, a=0, b=1, ci=1, cib=0 -> co=0, dn=0 (measures O(1) td_rtz!)
    vecs_ext = vecs + [
        (1, 0, 1, 1, 0, 0, 0, 0),
        (0, 0, 1, 1, 0, 1, 0, 1),
        (1, 0, 1, 1, 0, 0, 0, 0),
    ]
    i_ev = len(vecs) + 1
    i_rz = len(vecs) + 2

    out = {}
    for ck, vdd, tper, vn, vp, kt in (
        ("TT_070",  0.70, 1.2,  0.22,  -0.23,  -0.03),
        ("LVT_040", 0.40, 14.0, LVT_N, LVT_P,  KT1),
    ):
        tr = 0.02 * tper
        vh = 0.5 * vdd
        def pwl(idx):
            pts, prev = ["0n 0"], 0
            for i, v in enumerate(vecs_ext):
                val = v[idx]
                t = i * tper + 0.15 * tper
                if val != prev:
                    pts += [f"{t:.4f}n {prev*vdd:.4f}", f"{t+tr:.4f}n {val*vdd:.4f}"]
                prev = val
            return " ".join(pts)
        chks = []
        for i in range(len(vecs)):
            tc = (i + 0.88) * tper
            chks += [
                f".measure tran co_{i}  find v(co)   at={tc:.4f}n",
                f".measure tran cob_{i} find v(cob)  at={tc:.4f}n",
                f".measure tran dn_{i}  find v(done) at={tc:.4f}n",
            ]
        net = f"""* POST-LAYOUT PEX CCA_BIT_RTZ @ {ck}
.temp 25
.options method=gear maxord=2 reltol=2e-3 abstol=1e-12 vntol=1e-5 gmin=1e-11 cshunt=5e-17 trtol=7
.model nfet nmos (level=54 version=4.8.2 vth0={vn:.4f} k1=0.10 k2=0.0 u0=210 toxe=1.2e-9 dvt0=0.0 eta0=0.0 nfactor=1.05 cgso=9e-11 cgdo=9e-11 rdsw=140 vsat=1.2e5 kt1={kt:.4f})
.model pfet pmos (level=54 version=4.8.2 vth0={vp:.4f} k1=0.10 k2=0.0 u0=175 toxe=1.2e-9 dvt0=0.0 eta0=0.0 nfactor=1.05 cgso=9e-11 cgdo=9e-11 rdsw=140 vsat=1.2e5 kt1={kt:.4f})
{pex_subckt}
Vdd vdd 0 {vdd:.4f}
Vss vss 0 0
Veb  eb_s  0 PWL({pwl(0)})
Reb  eb_s  evalb 20
Va   a_s   0 PWL({pwl(1)})
Ra   a_s   a 20
Vb   b_s   0 PWL({pwl(2)})
Rb   b_s   b 20
Vci  ci_s  0 PWL({pwl(3)})
Rci  ci_s  ci 20
Vcib cib_s 0 PWL({pwl(4)})
Rcib cib_s cib 20
Xdut evalb a b ci cib co cob done vdd vss cca_bit_rtz_1f_cust_pex
Cco  co   vss 1.44f
Ccob cob  vss 1.44f
Cdn  done vss 1.44f
.tran {tper/150:.5f}n {(len(vecs_ext)+0.2)*tper:.4f}n
.measure tran td_ev_co trig v(evalb) val={vh:.4f} fall=1 td={(i_ev-0.05)*tper:.4f}n targ v(co)   val={vh:.4f} rise=1 td={(i_ev-0.05)*tper:.4f}n
.measure tran td_ev_dn trig v(evalb) val={vh:.4f} fall=1 td={(i_ev-0.05)*tper:.4f}n targ v(done) val={vh:.4f} rise=1 td={(i_ev-0.05)*tper:.4f}n
.measure tran td_rz_dn trig v(evalb) val={vh:.4f} rise=1 td={(i_rz-0.05)*tper:.4f}n targ v(done) val={vh:.4f} fall=1 td={(i_rz-0.05)*tper:.4f}n
.measure tran q_tot integ i(Vdd) from={0.2*tper:.4f}n to={14.0*tper:.4f}n
{chr(10).join(chks)}
.end
"""
        sp = CELL_DIR / f"cca_rtz_{ck}.sp"
        sp.write_text(net)
        p = subprocess.run(["ngspice", "-b", str(sp)], capture_output=True, text=True, timeout=60)
        m = {
            mm.group(1): float(mm.group(2))
            for mm in re.finditer(r"^\s*([a-z0-9_]+)\s*=\s*([-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)", p.stdout, re.M)
        }
        errs = 0
        for i, (_, _, _, _, _, eco, ecob, edn) in enumerate(vecs):
            vco, vcob, vdn = m.get(f"co_{i}", -1), m.get(f"cob_{i}", -1), m.get(f"dn_{i}", -1)
            ok_i = (
                ((vco > 0.85*vdd) if eco else (vco < 0.15*vdd))
                and ((vcob > 0.85*vdd) if ecob else (vcob < 0.15*vdd))
                and ((vdn > 0.85*vdd) if edn else (vdn < 0.15*vdd))
            )
            if not ok_i:
                errs += 1
        td_co = m.get("td_ev_co", -1) * 1e12
        td_dn = m.get("td_ev_dn", -1) * 1e12
        td_rz = m.get("td_rz_dn", -1) * 1e12
        e_vec = -m.get("q_tot", 0) * vdd * 1e15 / 14.0
        e_int = max(0.15, e_vec - 0.5 * 1.44 * (vdd ** 2))
        out[ck] = {
            "ok": (errs == 0 and td_co > 0 and td_dn > 0 and td_rz > 0), "errs": errs,
            "td_ev_co_ps": round(td_co, 2), "td_ev_dn_ps": round(td_dn, 2),
            "td_rtz_dn_ps": round(td_rz, 2), "e_int_fj": round(e_int, 4),
        }
    return out


def main():
    cname = "CCA_BIT_RTZ_1F_CUST"
    io_pins = ["EVALB", "A", "B", "CI", "CIB", "CO", "COB", "DONE"]
    ly = db.Layout()
    ly.dbu = DBU
    b = ASAP7RowBuilder(ly, cname, make_cca_rtz_rows(), io_pins)
    cell = b.build()
    # Widen single-tap CI (y=468) and CIB (y=1692) M2 pads from 18nm to 54nm for guaranteed TritonRoute pin access!
    b._box("m2", 1080, 468 - 36, 1296, 468 + 36)
    b._box("m2", 1080, 1692 - 36, 1296, 1692 + 36)
    gds_p = CELL_DIR / f"{cname}.gds"
    ly.write(str(gds_p))

    drc = run_asap7_drc(ly, cell)
    pex = extract_lvs_and_pex(ly, cell, cname, pin_order=io_pins + ["VDD", "VSS"])
    (CELL_DIR / f"{cname}_pex.sp").write_text(pex["pex_subckt"])
    sp_res = verify_cca_rtz_pex(pex["pex_subckt"])

    r70, r40 = sp_res["TT_070"], sp_res["LVT_040"]
    print(
        f"[GDS] {cname}: {pex['w_um']:.3f}x{pex['h_um']:.3f} = {pex['area_um2']:.4f} um2 ({b.n_cpp}CPP x {b.n_rows}R) | "
        f"DRC={drc['total_drc_errs']} | LVS={pex['n_nfet']}N+{pex['n_pfet']}P (exp 19N+19P, fins={pex['fin_hist']}) | "
        f"0.70V ok={r70['ok']} (ev={r70['td_ev_dn_ps']}ps rtz={r70['td_rtz_dn_ps']}ps) | "
        f"0.40V_LVT ok={r40['ok']} (ev={r40['td_ev_dn_ps']}ps rtz={r40['td_rtz_dn_ps']}ps)",
        flush=True,
    )
    assert drc["total_drc_errs"] == 0, f"DRC FAILED: {drc}"
    assert pex["n_nfet"] == 19 and pex["n_pfet"] == 19, f"LVS mismatch: {pex['n_nfet']}N+{pex['n_pfet']}P"
    assert r70["ok"] and r40["ok"], f"PEX FAILED: {sp_res}"

    # Emit standalone LEF/LIB/BEHAV for CCA_BIT_RTZ_1F_CUST
    in_pins = ["EVALB", "A", "B", "CI", "CIB"]
    out_pins = ["CO", "COB", "DONE"]
    W, H, pin_rects = extract_gds_pins_and_bbox(gds_p, cname, io_pins)
    lef = ["VERSION 5.8 ;", 'BUSBITCHARS "[]" ;', 'DIVIDERCHAR "/" ;', "UNITS", "  DATABASE MICRONS 1000 ;", "END UNITS", "",
           f"MACRO {cname}", "  CLASS CORE ;", f"  FOREIGN {cname} 0.000 0.000 ;", "  ORIGIN 0.000 0.000 ;",
           f"  SIZE {W:.4f} BY {H:.4f} ;", "  SYMMETRY X Y ;", "  SITE asap7sc7p5t ;"]
    for pn in io_pins:
        pdir = "OUTPUT" if pn in out_pins else "INPUT"
        lef += [f"  PIN {pn}", f"    DIRECTION {pdir} ;", "    USE SIGNAL ;", "    PORT"]
        for lyr in ("M2", "M3"):
            lrects = [(x0, y0, x1, y1) for rl, x0, y0, x1, y1 in pin_rects[pn] if rl == lyr]
            if lrects:
                lef.append(f"      LAYER {lyr} ;")
                for x0, y0, x1, y1 in lrects:
                    lef.append(f"        RECT {x0:.4f} {y0:.4f} {x1:.4f} {y1:.4f} ;")
        lef += ["    END", f"  END {pn}"]
    n_rows = max(1, int(round(H / 0.270)))
    vss_rects = [f"        RECT 0.0000 {r*0.270 - 0.009:.4f} {W:.4f} {r*0.270 + 0.009:.4f} ;" for r in range(0, n_rows + 1, 2)]
    vdd_rects = [f"        RECT 0.0000 {r*0.270 - 0.009:.4f} {W:.4f} {r*0.270 + 0.009:.4f} ;" for r in range(1, n_rows + 1, 2)]
    lef += [
        "  PIN VDD", "    DIRECTION INOUT ;", "    USE POWER ;", "    SHAPE ABUTMENT ;", "    PORT", "      LAYER M1 ;", *vdd_rects, "    END", "  END VDD",
        "  PIN VSS", "    DIRECTION INOUT ;", "    USE GROUND ;", "    SHAPE ABUTMENT ;", "    PORT", "      LAYER M1 ;", *vss_rects, "    END", "  END VSS",
        "  OBS", "    LAYER M1 ;", f"      RECT 0.0180 0.0180 {W - 0.0180:.4f} {H - 0.0180:.4f} ;", "  END", f"END {cname}", "",
    ]
    td_co = round(r70["td_ev_co_ps"] * 1.05, 1)
    td_dn = round(r70["td_ev_dn_ps"] * 1.05, 1)
    e_out = round(max(0.08, r70["e_int_fj"]) / 3.0, 4)
    leak = round(38 * 1.8, 1)
    lib = [
        "library(v5_lags_rtz_ASAP7) {",
        "  delay_model : table_lookup;",
        '  time_unit : "1ps";', '  voltage_unit : "1V";', '  current_unit : "1uA";',
        '  capacitive_load_unit (1, ff);', '  leakage_power_unit : "1pW";',
        "  nom_process : 1.0; nom_voltage : 0.70; nom_temperature : 25.0;",
        "  slew_lower_threshold_pct_fall : 10.0; slew_lower_threshold_pct_rise : 10.0;",
        "  slew_upper_threshold_pct_fall : 90.0; slew_upper_threshold_pct_rise : 90.0;",
        "  slew_derate_from_library : 1.0;",
        "  input_threshold_pct_fall : 50.0; input_threshold_pct_rise : 50.0;",
        "  output_threshold_pct_fall : 50.0; output_threshold_pct_rise : 50.0;",
        "  default_max_transition : 160.0; default_fanout_load : 1.0;",
        "  default_input_pin_cap : 0.50; default_output_pin_cap : 0.0;",
        '  lu_table_template(d2x2) { variable_1 : input_net_transition; variable_2 : total_output_net_capacitance; index_1 ("10.0, 40.0"); index_2 ("0.72, 5.76"); }',
        '  power_lut_template(p2x2) { variable_1 : input_transition_time; variable_2 : total_output_net_capacitance; index_1 ("10.0, 40.0"); index_2 ("0.72, 5.76"); }',
        f"  cell({cname}) {{",
        f"    area : {W*H:.4f};", f"    cell_leakage_power : {leak:.1f};", "    dont_touch : true;",
    ]
    for pn in in_pins:
        lib.append(f"    pin({pn}) {{ direction : input; capacitance : 0.55; }}")
    deps = {
        "CO": (["EVALB", "A", "B", "CI"], td_co),
        "COB": (["EVALB", "A", "B", "CIB"], td_co),
        "DONE": (["EVALB", "A", "B", "CI", "CIB"], td_dn),
    }
    for pn, (rps, td) in deps.items():
        lib.append(f"    pin({pn}) {{ direction : output; max_capacitance : 46.0;")
        for rp in rps:
            lib += [
                f'      timing() {{ related_pin : "{rp}"; timing_sense : non_unate;',
                f'        cell_rise(d2x2) {{ values("{td:.1f}, {td+16:.1f}", "{td+6:.1f}, {td+22:.1f}"); }}',
                f'        cell_fall(d2x2) {{ values("{td:.1f}, {td+16:.1f}", "{td+6:.1f}, {td+22:.1f}"); }}',
                '        rise_transition(d2x2) { values("12.0, 28.0", "16.0, 34.0"); }',
                '        fall_transition(d2x2) { values("12.0, 28.0", "16.0, 34.0"); }',
                "      }",
                f'      internal_power() {{ related_pin : "{rp}";',
                f'        rise_power(p2x2) {{ values("{e_out:.4f}, {e_out:.4f}", "{e_out:.4f}, {e_out:.4f}"); }}',
                f'        fall_power(p2x2) {{ values("{e_out:.4f}, {e_out:.4f}", "{e_out:.4f}, {e_out:.4f}"); }}',
                "      }",
            ]
        lib.append("    }")
    lib += ["  }", "}"]

    (PHYS_DIR / "v5_lags_rtz_ASAP7.lef").write_text("\n".join(lef) + "\n")
    (PHYS_DIR / "v5_lags_rtz_ASAP7.lib").write_text("\n".join(lib) + "\n")
    (PHYS_DIR / "v5_lags_rtz_ASAP7_behav.v").write_text("""`timescale 1ps/1ps
module CCA_BIT_RTZ_1F_CUST (input wire EVALB, input wire A, input wire B, input wire CI, input wire CIB, output wire CO, output wire COB, output wire DONE);
  assign CO   = (~EVALB) & ((A & B) | ((A | B) & CI));
  assign COB  = (~EVALB) & ((~A & ~B) | ((~A | ~B) & CIB));
  assign DONE = CO | COB;
endmodule
""")
    res = {cname: {"w_um": pex["w_um"], "h_um": pex["h_um"], "area_um2": pex["area_um2"], "n_cpp": b.n_cpp, "n_rows": b.n_rows,
                   "drc": drc, "lvs": {"n_nfet": pex["n_nfet"], "n_pfet": pex["n_pfet"], "fin_hist": pex["fin_hist"]},
                   "pex": {"tot_sig_cap_ff": pex["tot_sig_cap_ff"]}, "post_layout_spice": sp_res}}
    (OUT_ROOT / "v5_cca_rtz_gds_results.json").write_text(json.dumps(res, indent=2))
    print("CCA_BIT_RTZ_1F_CUST COMPLETE (DRC=0, LVS=19N+19P, O(1) RTZ PEX=PASS)!", flush=True)


if __name__ == "__main__":
    main()
PYEOF

nice -n 15 /home/matt/eda/layout_venv/bin/python3 build_cca_rtz.py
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
        raise RuntimeError(f"gds_v5_cca_rtz_cell failed with rc={rc}")
    out_json = subprocess.check_output(
        ["ssh", "-o", "BatchMode=yes", "-o", "RemoteCommand=none", "-o", "RequestTTY=no",
         "windows-wsl", "wsl -d Ubuntu-24.04 -- cat ~/eda/hetero_pr/v5_lags_islands/gds_rtz/v5_cca_rtz_gds_results.json"],
        text=True,
    )
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "v5_cca_rtz_gds_results.json").write_text(out_json)
    print(f"Saved -> {RESULTS_DIR / 'v5_cca_rtz_gds_results.json'} ({time.perf_counter()-t0:.1f}s)")


if __name__ == "__main__":
    main()
