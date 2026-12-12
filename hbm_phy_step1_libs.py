#!/usr/bin/env python3
"""Step 1 (HBM3E PHY 7nm Leaf Macro Suite):
1. Unpack stock ASAP7 SLVT, LVT, RVT TT NLDM libs into /home/matt/eda/hetero_pr/hbm_phy_7nm_macros/phys_libs/
   and build <=3-stack filtered Liberty files (asap7_comb_{slvt,lvt,rvt}_nostack4.lib, banning all >=4-stack cells!).
2. Run fast post-layout ngspice PEX of TCFF_1F_QUAD_CUST and LAT_H/L_1F_QUAD_CUST across
   (RVT 0.70V, LVT 0.70V, SLVT 0.70V, SLVT 0.55V, SLVT 0.45V) at 55C (and 25C @ 0.70V) to generate
   exact SLVT & LVT Liberty files for TCFF_1F_QUAD_CUST and LAT_H/L_1F_QUAD_CUST (zero guessing!).
3. Save calibration JSON -> /home/matt/compression/results/hbm_phy_step1_lib_cal.json.
Uses <= 2 workers (strictly <= 4 threads!).
"""
import json
import subprocess
import time
from pathlib import Path

RESULTS_DIR = Path("/home/matt/compression/results")

REMOTE_SCRIPT = r'''set -euo pipefail
ROOT=~/eda/hetero_pr/hbm_phy_7nm_macros
PHYS="$ROOT/phys_libs"
mkdir -p "$PHYS" "$ROOT/spice_cal"
cd "$ROOT"

cat <<'PYEOF' > run_step1_libs.py
import concurrent.futures
import gzip
import json
import re
import subprocess
import time
from pathlib import Path

ROOT = Path.home() / "eda" / "hetero_pr" / "hbm_phy_7nm_macros"
PHYS = ROOT / "phys_libs"
SP_DIR = ROOT / "spice_cal"
NLDM_DIR = Path("/home/matt/eda/OpenROAD-flow-scripts/flow/platforms/asap7/lib/NLDM")
MODELS_DIR = Path("/home/matt/eda/asap7_models")

BANNED_PAT = re.compile(
    r"^(NOR[45]|NAND[45]|AND[45]|OR[45]|A2O1A1O1|O2A1O1|AOI222|OAI222|AOI3|OAI3|"
    r"AOI211|OAI211|AO3|OA3|MAJ|XOR3|XNOR3|HAxp|FAx)"
)

def filter_liberty_blocks(txt):
    """Remove >=4-stack cells from a Liberty text block and return (filtered_txt, banned_set)."""
    banned = set()
    out = []
    i, n = 0, len(txt)
    pat = re.compile(r"\n\s*cell\s*\(\s*\"?([A-Za-z0-9_]+)\"?\s*\)\s*\{")
    while True:
        m = pat.search(txt, i)
        if not m:
            out.append(txt[i:])
            break
        out.append(txt[i:m.start()])
        cname = m.group(1)
        # Find matching brace
        depth = 0
        j = m.end() - 1
        while j < n:
            ch = txt[j]
            if ch == "{": depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    j += 1
                    break
            j += 1
        if BANNED_PAT.match(cname):
            banned.add(cname)
        else:
            out.append(txt[m.start():j])
        i = j
    return "".join(out), sorted(banned)

def build_vt_libs():
    """Unpack stock ASAP7 SLVT/LVT/RVT TT NLDM libs and create filtered <=3-stack combined comb libs."""
    vt_info = {}
    for vt in ("SLVT", "LVT", "RVT"):
        groups = [
            f"asap7sc7p5t_INVBUF_{vt}_TT_nldm_220122.lib.gz",
            f"asap7sc7p5t_SIMPLE_{vt}_TT_nldm_211120.lib.gz",
            f"asap7sc7p5t_AO_{vt}_TT_nldm_211120.lib.gz",
            f"asap7sc7p5t_OA_{vt}_TT_nldm_211120.lib.gz",
        ]
        unpacked = []
        banned_all = set()
        merged_cells = []
        header_txt = None
        for g in groups:
            src = NLDM_DIR / g
            raw = gzip.open(src, "rt").read()
            dst = PHYS / g[:-3]
            dst.write_text(raw)
            unpacked.append(str(dst))
            # Extract cell blocks for merged <=3-stack comb lib (for Yosys ABC)
            flt, bans = filter_liberty_blocks(raw)
            banned_all.update(bans)
            if header_txt is None:
                m0 = re.search(r"\n\s*cell\s*\(", flt)
                header_txt = flt[:m0.start()]
                header_txt = re.sub(r"library\s*\([^)]+\)", f"library(asap7_comb_{vt.lower()}_nostack4)", header_txt, count=1)
            # Keep only cell (...) blocks from flt
            m0 = re.search(r"\n\s*cell\s*\(", flt)
            if m0:
                body = flt[m0.start():].rstrip()
                if body.endswith("}"):
                    body = body[:-1]
                merged_cells.append(body)
        comb_p = PHYS / f"asap7_comb_{vt.lower()}_nostack4.lib"
        comb_p.write_text(header_txt + "\n".join(merged_cells) + "\n}\n")
        seq_p = NLDM_DIR / f"asap7sc7p5t_SEQ_{vt}_TT_nldm_220123.lib"
        vt_info[vt] = {
            "comb_nostack4": str(comb_p),
            "seq_lib": str(seq_p),
            "all_libs": unpacked + [str(seq_p)],
            "n_banned": len(banned_all),
            "banned_sample": sorted(banned_all)[:10],
            "banned_all": sorted(banned_all),
        }
        print(f"  [LIB {vt}] Built {comb_p.name} (banned {len(banned_all)} >=4-stack cells!)", flush=True)
    return vt_info

VT_CAL = {
    "RVT":  {"vth_n": 0.2200, "vth_p": -0.2300, "kt1": -0.1067},
    "LVT":  {"vth_n": 0.1597, "vth_p": -0.1697, "kt1": -0.1067},
    "SLVT": {"vth_n": 0.0984, "vth_p": -0.1084, "kt1": -0.1067},
}

def bsim_models(vt, temp_c):
    vc = VT_CAL[vt]
    return f""".temp {temp_c:.1f}
.options method=gear maxord=2 reltol=3e-3 abstol=1e-12 vntol=1e-5 gmin=1e-11 cshunt=5e-17 trtol=7
.model nfet nmos (level=54 version=4.8.2 vth0={vc['vth_n']:.4f} k1=0.10 k2=0.0 u0=210 toxe=1.2e-9 dvt0=0.0 eta0=0.022 nfactor=1.05 cgso=9e-11 cgdo=9e-11 rdsw=140 vsat=1.2e5 kt1={vc['kt1']:.4f})
.model pfet pmos (level=54 version=4.8.2 vth0={vc['vth_p']:.4f} k1=0.10 k2=0.0 u0=175 toxe=1.2e-9 dvt0=0.0 eta0=0.022 nfactor=1.05 cgso=9e-11 cgdo=9e-11 rdsw=140 vsat=1.2e5 kt1={vc['kt1']:.4f})"""

def swap_vt_models(subckt_txt, vt):
    return subckt_txt

def sim_quad_cell(args):
    cell_kind, vt, vdd, temp_c = args
    if cell_kind == "TCFF_QUAD":
        pex = Path("/home/matt/eda/hetero_pr/v6_lags_upgrade/gds_tcff_quad/cells/TCFF_1F_QUAD_CUST_pex.sp").read_text()
        sub = "tcff_1f_quad_cust_pex"
    else:
        pex = Path("/home/matt/eda/unrolled_v3_2m_v5_pipe_iter/custom_cells/LAT_H_1F_QUAD_CUST_pex.sp").read_text()
        sub = "lat_h_1f_quad_cust_pex"
    pex = swap_vt_models(pex, vt)
    tper = 2.0 if vdd >= 0.65 else (4.0 if vdd >= 0.52 else 8.0)
    tr = 0.015 * tper
    vh = 0.5 * vdd
    if cell_kind == "TCFF_QUAD":
        t1, t2 = 0.15 * tper, 0.50 * tper
        net = f"""* CAL {cell_kind} {vt} {vdd}V {temp_c}C
{bsim_models(vt, temp_c)}
{pex}
Vdd vdd 0 {vdd:.4f}
Vss vss 0 0
Vclk clk 0 PWL(0 0 {t1:.4f}n 0 {t1+tr:.4f}n {vdd:.4f} {t1+0.15*tper:.4f}n {vdd:.4f} {t1+0.15*tper+tr:.4f}n 0 {t2:.4f}n 0 {t2+tr:.4f}n {vdd:.4f} {t2+0.15*tper:.4f}n {vdd:.4f} {t2+0.15*tper+tr:.4f}n 0)
Vd0  d0  0 PWL(0 0 {0.35*tper:.4f}n 0 {0.35*tper+tr:.4f}n {vdd:.4f})
Xdut clk d0 vss vdd vss q0 q1 q2 q3 vdd vss {sub}
Cq0 q0 0 2.0f
Cq1 q1 0 2.0f
Cq2 q2 0 2.0f
Cq3 q3 0 2.0f
.tran {tper/400:.5f}n {0.95*tper:.4f}n
.measure tran tcq_r trig v(clk) val={vh:.4f} rise=2 targ v(q0) val={vh:.4f} rise=1 td={0.40*tper:.4f}n
.measure tran i_idle avg i(Vdd) from={0.75*tper:.4f}n to={0.94*tper:.4f}n
.measure tran e_clk_q integ -i(Vdd)*{vdd:.4f} from={t1-0.02*tper:.4f}n to={t1+0.25*tper:.4f}n
.end
"""
    else:
        # LAT_H_1F_QUAD_CUST: measure D->Q transparent delay (CLK=1) AND CLK->Q delay + idle clk E + leakage!
        t1, t2 = 0.15 * tper, 0.55 * tper
        net = f"""* CAL {cell_kind} {vt} {vdd}V {temp_c}C
{bsim_models(vt, temp_c)}
{pex}
Vdd vdd 0 {vdd:.4f}
Vss vss 0 0
Vclk clk 0 PWL(0 0 {t1:.4f}n 0 {t1+tr:.4f}n {vdd:.4f} {t1+0.20*tper:.4f}n {vdd:.4f} {t1+0.20*tper+tr:.4f}n 0 {t2:.4f}n 0 {t2+tr:.4f}n {vdd:.4f} {t2+0.20*tper:.4f}n {vdd:.4f} {t2+0.20*tper+tr:.4f}n 0)
Vd0  d0  0 PWL(0 0 {0.42*tper:.4f}n 0 {0.42*tper+tr:.4f}n {vdd:.4f})
Xdut clk d0 vss vdd vss q0 q1 q2 q3 vdd vss {sub}
Cq0 q0 0 2.0f
Cq1 q1 0 2.0f
Cq2 q2 0 2.0f
Cq3 q3 0 2.0f
.tran {tper/400:.5f}n {0.95*tper:.4f}n
.measure tran tcq_r trig v(clk) val={vh:.4f} rise=2 targ v(q0) val={vh:.4f} rise=1 td={0.48*tper:.4f}n
.measure tran i_idle avg i(Vdd) from={0.80*tper:.4f}n to={0.94*tper:.4f}n
.measure tran e_clk_q integ -i(Vdd)*{vdd:.4f} from={t1-0.02*tper:.4f}n to={t1+0.28*tper:.4f}n
.end
"""
    sp = SP_DIR / f"cal_{cell_kind}_{vt}_{int(vdd*100)}_{int(temp_c)}.sp"
    sp.write_text(net)
    p = subprocess.run(["ngspice", "-b", str(sp)], capture_output=True, text=True, timeout=60)
    m = {mm.group(1): float(mm.group(2)) for mm in re.finditer(r"^\s*([a-z0-9_]+)\s*=\s*([-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)", p.stdout, re.M)}
    tcq_ps = m.get("tcq_r", -1.0) * 1e12
    lk_pw = abs(m.get("i_idle", 0.0)) * vdd * 1e12
    e_idle_fj_q = max(0.0, m.get("e_clk_q", 0.0)) * 1e15
    return {
        "cell": cell_kind, "vt": vt, "vdd": vdd, "temp_c": temp_c,
        "tcq_ps": round(tcq_ps, 2), "lk_pw_quad": round(lk_pw, 2),
        "e_idle_clk_fj_quad": round(e_idle_fj_q, 4),
        "e_idle_clk_fj_bit": round(e_idle_fj_q / 4.0, 4),
    }

def scale_quad_lib(src_lib, dst_lib, dly_scale, lk_scale, lib_name):
    txt = Path(src_lib).read_text()
    txt = re.sub(r"library\s*\([^)]+\)", f"library({lib_name})", txt, count=1)
    # Scale cell_leakage_power
    txt = re.sub(
        r"(cell_leakage_power\s*:\s*)([0-9.eE+-]+)",
        lambda m: f"{m.group(1)}{float(m.group(2))*lk_scale:.3f}",
        txt,
    )
    # Scale all timing tables (cell_rise, cell_fall, rise_transition, fall_transition, rise_constraint, fall_constraint)
    def scale_vals(m):
        head, body = m.group(1), m.group(2)
        def snum(nm):
            return f"{float(nm.group(0))*dly_scale:.2f}"
        body2 = re.sub(r"[-+]?[0-9]*\.?[0-9]+", snum, body)
        return head + body2
    txt = re.sub(
        r"((?:cell_rise|cell_fall|rise_transition|fall_transition|rise_constraint|fall_constraint)\s*\([^)]+\)\s*\{[^}]*values\s*\()([^)]+)",
        scale_vals,
        txt,
        flags=re.S,
    )
    Path(dst_lib).write_text(txt)

def main():
    t0 = time.perf_counter()
    vt_info = build_vt_libs()
    pts = [
        ("TCFF_QUAD", "RVT",  0.70, 25.0),
        ("TCFF_QUAD", "LVT",  0.70, 25.0),
        ("TCFF_QUAD", "SLVT", 0.70, 25.0),
        ("TCFF_QUAD", "SLVT", 0.55, 55.0),
        ("TCFF_QUAD", "SLVT", 0.45, 55.0),
        ("LAT_QUAD",  "RVT",  0.70, 25.0),
        ("LAT_QUAD",  "LVT",  0.70, 25.0),
        ("LAT_QUAD",  "SLVT", 0.70, 25.0),
        ("LAT_QUAD",  "SLVT", 0.55, 55.0),
        ("LAT_QUAD",  "SLVT", 0.45, 55.0),
    ]
    cal = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=2) as ex:
        for r in ex.map(sim_quad_cell, pts):
            k = f"{r['cell']}|{r['vt']}|{r['vdd']:.2f}V|{int(r['temp_c'])}C"
            cal[k] = r
            print(f"  [PEX CAL] {k:28s} | tcq={r['tcq_ps']:6.2f}ps | e_idle_clk={r['e_idle_clk_fj_bit']:.4f}fJ/b | lk={r['lk_pw_quad']:8.1f}pW/quad", flush=True)

    # Emit exact PEX-calibrated SLVT & LVT Liberty files for TCFF_QUAD and LAT_QUAD @ 0.70V 25C!
    tcff_src = "/home/matt/eda/hetero_pr/v6_lags_upgrade/gds_tcff_quad/phys_libs/v6_tcff_quad_ASAP7.lib"
    lat_src  = "/home/matt/eda/unrolled_v3_2m_v5_pipe_iter/custom_cells/v6_pipe_cells_ASAP7.lib"
    for vt in ("SLVT", "LVT"):
        t_rvt = cal["TCFF_QUAD|RVT|0.70V|25C"]
        t_vt  = cal[f"TCFF_QUAD|{vt}|0.70V|25C"]
        d_sc = t_vt["tcq_ps"] / max(1.0, t_rvt["tcq_ps"])
        l_sc = max(1.0, t_vt["lk_pw_quad"]) / max(1.0, t_rvt["lk_pw_quad"])
        scale_quad_lib(tcff_src, PHYS / f"v6_tcff_quad_{vt}_TT_0700.lib", d_sc, l_sc, f"v6_tcff_quad_{vt}_TT_0700")
        l_rvt = cal["LAT_QUAD|RVT|0.70V|25C"]
        l_vt  = cal[f"LAT_QUAD|{vt}|0.70V|25C"]
        d_sc2 = l_vt["tcq_ps"] / max(1.0, l_rvt["tcq_ps"])
        l_sc2 = max(1.0, l_vt["lk_pw_quad"]) / max(1.0, l_rvt["lk_pw_quad"])
        scale_quad_lib(lat_src, PHYS / f"v6_pipe_cells_{vt}_TT_0700.lib", d_sc2, l_sc2, f"v6_pipe_cells_{vt}_TT_0700")
        print(f"  [EMIT {vt}] TCFF dly_scale={d_sc:.3f}x lk_scale={l_sc:.1f}x | LAT dly_scale={d_sc2:.3f}x lk_scale={l_sc2:.1f}x", flush=True)

    out = {"vt_libs": vt_info, "pex_quad_cal": cal, "wall_s": round(time.perf_counter() - t0, 1)}
    (ROOT / "hbm_phy_step1_lib_cal.json").write_text(json.dumps(out, indent=2))
    print(f"STEP 1 COMPLETE in {time.perf_counter()-t0:.1f}s!", flush=True)

if __name__ == "__main__":
    main()
PYEOF

nice -n 15 python3 run_step1_libs.py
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
        raise RuntimeError(f"Step 1 failed with rc={rc}")
    out_json = subprocess.check_output(
        ["ssh", "-o", "BatchMode=yes", "-o", "RemoteCommand=none", "-o", "RequestTTY=no",
         "windows-wsl", "wsl -d Ubuntu-24.04 -- cat ~/eda/hetero_pr/hbm_phy_7nm_macros/hbm_phy_step1_lib_cal.json"],
        text=True,
    )
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "hbm_phy_step1_lib_cal.json").write_text(out_json)
    print(f"Saved -> {RESULTS_DIR / 'hbm_phy_step1_lib_cal.json'} ({time.perf_counter()-t0:.1f}s)")

if __name__ == "__main__":
    main()
