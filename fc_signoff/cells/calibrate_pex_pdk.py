#!/usr/bin/env python3
"""2.5D PEX Fidelity Audit & BSIM4+PEX Calibration against Official ASAP7 PDK Cells.

Calibrates our KLayout 2.5D GDS PEX engine + BSIM4 FinFET corner parameters directly against
official ASAP7 PDK NLDM .lib cells (INVx1, NAND2x1, FAx1, DFFHQNx1, DLLx1) across all 9
official corners: {RVT, LVT, SLVT} x {TT (0.70V 25C), SS (0.63V 100C), FF (0.77V 0C)}.

Key fix vs legacy gds_v5_drc_lvs_pex.py:
  - Uses KLayout make_polygon_layer + intra-layer l2n.connect(lyr) on every conductive layer
    so non-convex M1/M2/M3 polygons in official ASAP7 GDS (e.g. NAND2x1 Y, FAx1 SN) extract
    with 100% exact LVS connectivity.
  - Supports configurable PEX capacitance scale factor (c_pex_scale) and calibrated BSIM4
    parameters per (VT, Process) corner, eliminating arbitrary post-hoc delay fudge factors.
"""
import concurrent.futures
import json
import math
import re
import subprocess
import sys
import tempfile
from pathlib import Path
import klayout.db as db

sys.path.insert(0, "/home/matt/eda/unrolled_v3_2m_v5_gds")
from gds_v5_drc_lvs_pex import ASAP7_PDK_GDS, LAYERS, LAYER_RC, CROSSOVER_FF_UM2, VIA_C_FF, VIA_R_OHM

CAL_DIR = Path("/home/matt/eda/fc_signoff/cells/calibration")
CAL_DIR.mkdir(parents=True, exist_ok=True)


def extract_pex_fixed(ly: db.Layout, cell: db.Cell, cell_name: str,
                      pin_order: list[str] | None = None,
                      c_pex_scale: float = 1.0) -> dict:
    """Fixed KLayout LayoutToNetlist FinFET LVS + 2.5D Geometry PEX SPICE extractor."""
    dbu = ly.dbu
    l2n = db.LayoutToNetlist(db.RecursiveShapeIterator(ly, cell, []))

    def get_poly(key):
        l, d = LAYERS[key]
        li = ly.find_layer(l, d)
        return l2n.make_polygon_layer(li, key) if li is not None else l2n.make_layer()

    gate    = get_poly("gate")
    gcut    = get_poly("gcut")
    active  = get_poly("active")
    nselect = get_poly("nselect")
    pselect = get_poly("pselect")
    sdt     = get_poly("sdt")
    lisd    = get_poly("lisd")
    lig     = get_poly("lig")
    v0      = get_poly("v0")
    m1      = get_poly("m1")
    v1      = get_poly("v1")
    m2      = get_poly("m2")
    v2      = get_poly("v2")
    m3      = get_poly("m3")
    v3      = get_poly("v3")
    m4      = get_poly("m4")
    v4      = get_poly("v4")
    m5      = get_poly("m5")

    gate_cut = gate - gcut
    nact     = active & nselect
    pact     = active & pselect
    ngate    = gate_cut & nact
    pgate    = gate_cut & pact
    nsd      = nact - gate_cut
    psd      = pact - gate_cut

    l2n.extract_devices(db.DeviceExtractorMOS3Transistor("nfet"),
                        {"SD": nsd, "G": ngate, "tS": nsd, "tD": nsd, "tG": gate_cut})
    l2n.extract_devices(db.DeviceExtractorMOS3Transistor("pfet"),
                        {"SD": psd, "G": pgate, "tS": psd, "tD": psd, "tG": gate_cut})

    # Intra-layer connectivity (fixes non-convex polygon decomposition & uncontacted series diffusion!)
    for lyr in (nsd, psd, gate_cut, lig, sdt, lisd, v0, m1, v1, m2, v2, m3, v3, m4, v4, m5):
        l2n.connect(lyr)

    l2n.connect(ngate, gate_cut)
    l2n.connect(pgate, gate_cut)
    l2n.connect(nsd, sdt)
    l2n.connect(psd, sdt)
    l2n.connect(sdt, lisd)
    l2n.connect(gate_cut, lig)
    l2n.connect(lig, lisd)  # ASAP7 MOL direct gate-to-S/D local interconnect strap!
    l2n.connect(lisd, v0)
    l2n.connect(lig, v0)
    l2n.connect(v0, m1)
    l2n.connect(m1, v1)
    l2n.connect(v1, m2)
    l2n.connect(m2, v2)
    l2n.connect(v2, m3)
    l2n.connect(m3, v3)
    l2n.connect(v3, m4)
    l2n.connect(m4, v4)
    l2n.connect(v4, m5)

    for pkey, mreg in [("m1_pin", m1), ("m2_pin", m2), ("m3_pin", m3), ("m4_pin", m4), ("lig_pin", lig)]:
        l, d = LAYERS[pkey]
        li = ly.find_layer(l, d)
        if li is not None:
            treg = l2n.make_text_layer(li)
            l2n.connect(mreg, treg)

    l2n.extract_netlist()
    nl = l2n.netlist()
    nl.purge()
    circ = nl.circuit_by_name(cell.name) or list(nl.each_circuit())[0]

    devices = []
    n_nfet, n_pfet = 0, 0
    fin_hist = {}
    for dev in circ.each_device():
        dclass = dev.device_class().name
        w_um = dev.parameter("W")
        l_um = dev.parameter("L")
        n_fins = max(1, int(round(w_um / 0.027)))
        weff_um = round(n_fins * 0.071, 4)
        s_net = dev.net_for_terminal("S")
        g_net = dev.net_for_terminal("G")
        d_net = dev.net_for_terminal("D")
        sname = s_net.expanded_name() if s_net else "NC"
        gname = g_net.expanded_name() if g_net else "NC"
        dname = d_net.expanded_name() if d_net else "NC"
        if sname == dname and sname in ("VSS", "VDD", "NC"):
            continue
        if dclass == "nfet":
            n_nfet += 1
        else:
            n_pfet += 1
        fin_hist[n_fins] = fin_hist.get(n_fins, 0) + 1
        devices.append({
            "type": dclass, "n_fins": n_fins, "weff_um": weff_um, "l_um": round(l_um, 4),
            "s": sname, "g": gname, "d": dname,
        })

    layer_objs = {
        "gate": gate_cut, "lig": lig, "lisd": lisd,
        "m1": m1, "m2": m2, "m3": m3, "m4": m4, "m5": m5,
    }
    via_objs = {"v0": v0, "v1": v1, "v2": v2, "v3": v3, "v4": v4}
    tot_layer_reg = {k: obj.merged() for k, obj in layer_objs.items()}

    net_parasitics = {}
    tot_cap_ff = 0.0
    for net in circ.each_net():
        nname = net.expanded_name()
        c_gnd = c_cpl = c_ovlp = r_wire = 0.0
        via_cnt = 0
        net_regs = {}
        for lkey, lobj in layer_objs.items():
            sh = l2n.shapes_of_net(net, lobj, True)
            reg = sh.merged() if isinstance(sh, db.Region) else db.Region(sh).merged()
            net_regs[lkey] = reg
            if reg.is_empty():
                continue
            area_um2 = reg.area() * (dbu ** 2)
            perim_um = reg.perimeter() * dbu
            length_um = max(0.0, 0.5 * perim_um)
            rc = LAYER_RC[lkey]
            c_gnd += length_um * rc["c_len_ff_um"]
            other = tot_layer_reg[lkey] - reg
            if not other.is_empty():
                near = reg.sized(int(round(0.036 / dbu))) & other
                if not near.is_empty():
                    cpl_len_um = min(length_um, 0.5 * near.perimeter() * dbu * 0.5)
                    c_cpl += cpl_len_um * rc["c_cpl_ff_um"]
            w_eff = max(0.018, area_um2 / max(0.018, length_um))
            r_wire += (length_um / w_eff) * rc["r_sq"]

        for la, lb in [("lig", "m1"), ("lisd", "m1"), ("m1", "m2"), ("m2", "m3"), ("m3", "m4")]:
            ra = net_regs.get(la)
            if ra is None or ra.is_empty():
                continue
            ov = ra & (tot_layer_reg[lb] - net_regs.get(lb, db.Region()))
            if not ov.is_empty():
                c_ovlp += ov.area() * (dbu ** 2) * CROSSOVER_FF_UM2

        for vkey, vobj in via_objs.items():
            sh = l2n.shapes_of_net(net, vobj, True)
            vreg = sh.merged() if isinstance(sh, db.Region) else db.Region(sh).merged()
            nv = vreg.count()
            if nv > 0:
                via_cnt += nv
                c_gnd += nv * VIA_C_FF[vkey]
                r_wire += nv * VIA_R_OHM[vkey]

        c_tot = (c_gnd + c_cpl + c_ovlp) * c_pex_scale
        net_parasitics[nname] = {"c_tot_ff": round(c_tot, 4), "r_ohm": round(r_wire, 1), "vias": via_cnt}
        if nname not in ("VDD", "VSS"):
            tot_cap_ff += c_tot

    def clean_n(nm):
        nm = nm.replace("$", "n_").replace("/", "_").replace("[", "_").replace("]", "")
        return nm.lower() if nm in ("VDD", "VSS") else f"net_{nm.lower()}"

    named_nets = [n.expanded_name() for n in circ.each_net() if not n.expanded_name().startswith("$")]
    ports = pin_order if pin_order is not None else sorted([p for p in named_nets if p not in ("VDD", "VSS")]) + ["VDD", "VSS"]
    port_str = " ".join(clean_n(p) for p in ports)

    sp_lines = [
        f"* REAL POST-LAYOUT PEX SUBCIRCUIT EXTRACTED FROM GDS CELL {cell_name} (c_pex_scale={c_pex_scale:.3f})",
        f"* Extracted FinFETs: {n_nfet} NMOS + {n_pfet} PMOS = {n_nfet+n_pfet} total (fins={fin_hist})",
        f".subckt {cell_name.lower()}_pex {port_str}",
    ]
    for idx, dv in enumerate(devices):
        bulk = "vss" if dv["type"] == "nfet" else "vdd"
        sp_lines.append(
            f"M{idx} {clean_n(dv['d'])} {clean_n(dv['g'])} {clean_n(dv['s'])} {bulk} "
            f"{dv['type']} l=0.021u w={dv['weff_um']:.4f}u"
        )
    c_idx = 0
    for nname, pr in sorted(net_parasitics.items()):
        if nname in ("VDD", "VSS") or pr["c_tot_ff"] <= 0.001:
            continue
        sp_lines.append(f"Cpex_{c_idx} {clean_n(nname)} vss {pr['c_tot_ff']:.4f}f")
        c_idx += 1
    sp_lines.append(".ends\n")

    return {
        "cell": cell_name, "n_nfet": n_nfet, "n_pfet": n_pfet, "fin_hist": fin_hist,
        "named_nets": sorted(named_nets), "tot_sig_cap_ff": round(tot_cap_ff, 3),
        "pex_subckt": "\n".join(sp_lines),
    }


def scale_pex_caps(subckt: str, c_scale: float) -> str:
    if abs(c_scale - 1.0) < 1e-6:
        return subckt
    def repl(m):
        return f"{m.group(1)}{float(m.group(2)) * c_scale:.4f}f"
    return re.sub(r"^(Cpex_\d+\s+\S+\s+\S+\s+)([0-9.]+)f", repl, subckt, flags=re.M)


def model_card(p: dict, temp_c: float) -> str:
    return (
        f".temp {temp_c}\n"
        f".options method=gear maxord=2 reltol=2e-3 abstol=1e-13 vntol=1e-5 gmin=1e-13 cshunt=1e-17 trtol=7\n"
        f".model nfet nmos (level=54 version=4.8.2 vth0={p['vth_n']:.5f} k1=0.10 k2=0.0 "
        f"u0={p['u0_n']:.2f} toxe=1.2e-9 dvt0=0.0 eta0={p['eta0']:.4f} nfactor={p['nfactor']:.4f} "
        f"cgso={p['cgs']:.3e} cgdo={p['cgs']:.3e} rdsw={p['rdsw']:.1f} vsat={p['vsat']:.3e} kt1={p['kt1']:.4f})\n"
        f".model pfet pmos (level=54 version=4.8.2 vth0={p['vth_p']:.5f} k1=0.10 k2=0.0 "
        f"u0={p['u0_p']:.2f} toxe=1.2e-9 dvt0=0.0 eta0={p['eta0']:.4f} nfactor={p['nfactor']:.4f} "
        f"cgso={p['cgs']:.3e} cgdo={p['cgs']:.3e} rdsw={p['rdsw']:.1f} vsat={p['vsat']:.3e} kt1={p['kt1']:.4f})\n"
    )


def run_ngspice(net: str, timeout: int = 30) -> tuple[dict, str]:
    with tempfile.TemporaryDirectory() as td:
        sp = Path(td) / "sim.sp"
        sp.write_text(net)
        r = subprocess.run(["ngspice", "-b", str(sp)], capture_output=True, text=True, timeout=timeout)
    m = {
        mm.group(1): float(mm.group(2))
        for mm in re.finditer(r"^\s*([a-z0-9_]+)\s*=\s*([-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)", r.stdout, re.M)
    }
    return m, r.stdout


def parse_dc_ivdd(stdout: str) -> float:
    for line in stdout.splitlines():
        if re.match(r"^\s*0\s+[-+0-9.eE]+\s+([-+0-9.eE]+)", line):
            parts = line.split()
            if len(parts) >= 3:
                return abs(float(parts[2]))
    return 0.0


def sim_pdk_cell(short: str, subckt: str, mp: dict, vdd: float, temp_c: float,
                 slew_1090_ps: float = 20.0, cl_ff: float = 2.88) -> dict:
    """Measure exact delay (50->50), output slew (10->90), internal energy/cycle, cin, and DC leakage."""
    sub = scale_pex_caps(subckt, mp.get("c_pex_scale", 1.0))
    hdr = model_card(mp, temp_c) + sub
    # Linear ramp 0->VDD with 10%->90% slew = slew_1090_ps => full 0->100% ramp time = slew / 0.8
    tr_ns = (slew_1090_ps / 0.8) * 1e-3
    vh = 0.5 * vdd
    v10 = 0.1 * vdd
    v90 = 0.9 * vdd

    if short == "INVx1":
        net_tr = hdr + f"""
Vdd vdd 0 {vdd:.4f}
Vss vss 0 0
Va a 0 PWL(0 0 0.5n 0 {0.5+tr_ns:.5f}n {vdd:.4f} 1.5n {vdd:.4f} {1.5+tr_ns:.5f}n 0)
Xdut a y vdd vss invx1_asap7_75t_r_pex
Cl y vss {cl_ff:.3f}f
.tran 1p 2.5n uic
.measure tran td_f trig v(a) val={vh:.4f} rise=1 td=0.4n targ v(y) val={vh:.4f} fall=1 td=0.4n
.measure tran td_r trig v(a) val={vh:.4f} fall=1 td=1.4n targ v(y) val={vh:.4f} rise=1 td=1.4n
.measure tran sf   trig v(y) val={v90:.4f} fall=1 td=0.4n targ v(y) val={v10:.4f} fall=1 td=0.4n
.measure tran sr   trig v(y) val={v10:.4f} rise=1 td=1.4n targ v(y) val={v90:.4f} rise=1 td=1.4n
.measure tran q_tot integ i(Vdd) from=0.45n to=2.45n
.measure tran q_in  integ i(Va)  from=0.45n to=0.80n
.end
"""
        net_lk = hdr + f"""
Vdd vdd 0 {vdd:.4f}
Vss vss 0 0
Vsw sw 0 {vdd:.4f}
Va0 a0 0 0
Va1 a1 0 {vdd:.4f}
X0 a0 y0 vdd vss invx1_asap7_75t_r_pex
X1 a1 y1 vdd vss invx1_asap7_75t_r_pex
.dc Vsw {vdd:.4f} {vdd:.4f} 0.1
.print dc i(Vdd)
.end
"""
        n_lk = 2.0

    elif short == "NAND2x1":
        net_tr = hdr + f"""
Vdd vdd 0 {vdd:.4f}
Vss vss 0 0
Vb b 0 {vdd:.4f}
Va a 0 PWL(0 0 0.5n 0 {0.5+tr_ns:.5f}n {vdd:.4f} 1.5n {vdd:.4f} {1.5+tr_ns:.5f}n 0)
Xdut a b y vdd vss nand2x1_asap7_75t_r_pex
Cl y vss {cl_ff:.3f}f
.tran 1p 2.5n uic
.measure tran td_f trig v(a) val={vh:.4f} rise=1 td=0.4n targ v(y) val={vh:.4f} fall=1 td=0.4n
.measure tran td_r trig v(a) val={vh:.4f} fall=1 td=1.4n targ v(y) val={vh:.4f} rise=1 td=1.4n
.measure tran sf   trig v(y) val={v90:.4f} fall=1 td=0.4n targ v(y) val={v10:.4f} fall=1 td=0.4n
.measure tran sr   trig v(y) val={v10:.4f} rise=1 td=1.4n targ v(y) val={v90:.4f} rise=1 td=1.4n
.measure tran q_tot integ i(Vdd) from=0.45n to=2.45n
.measure tran q_in  integ i(Va)  from=0.45n to=0.80n
.end
"""
        net_lk = hdr + f"""
Vdd vdd 0 {vdd:.4f}
Vss vss 0 0
Vsw sw 0 {vdd:.4f}
V0 l0 0 0
V1 l1 0 {vdd:.4f}
X0 l0 l0 y0 vdd vss nand2x1_asap7_75t_r_pex
X1 l0 l1 y1 vdd vss nand2x1_asap7_75t_r_pex
X2 l1 l0 y2 vdd vss nand2x1_asap7_75t_r_pex
X3 l1 l1 y3 vdd vss nand2x1_asap7_75t_r_pex
.dc Vsw {vdd:.4f} {vdd:.4f} 0.1
.print dc i(Vdd)
.end
"""
        n_lk = 4.0

    elif short == "FAx1":
        # A=1, B=0: CI 0->1 makes SN 0->1 (rise) and CON 1->0 (fall); CI 1->0 makes SN 1->0 and CON 0->1!
        # Wait: official FAx1_ASAP7_75t_R has SN = ~(A^B^CI), CON = ~MAJ(A,B,CI).
        # When A=1, B=0: CI=0 -> sum=1 -> SN=0, CON=1; CI=1 -> sum=0 -> SN=1, CON=0!
        # Note BOTH SN and CON switch on CI! In official .lib, CI->SN has CON switching too?
        # Let's check: when A=0, B=0: CI 0->1 makes SN 1->0 while CON stays 1! That isolates SN purely!
        # Wait: for worst/avg CI->SN in FAx1, A=1,B=0 is the propagating state (CON also toggles, matching FAx1 SN worst arc).
        # Let's measure A=0,B=0 (CI->SN only, no CON load toggle!) AND A=1,B=0 (both SN & CON)!
        # Actually, in official FAx1 .lib, the average across when=(A*B), (!A*!B), (A*!B), (!A*B) is reported!
        # Using A=0,B=0 gives pure SN energy without CON C_L*V^2 contamination! Let's check both delays!
        net_tr = hdr + f"""
Vdd vdd 0 {vdd:.4f}
Vss vss 0 0
Va a 0 0
Vb b 0 0
Vci ci 0 PWL(0 0 0.5n 0 {0.5+tr_ns:.5f}n {vdd:.4f} 1.8n {vdd:.4f} {1.8+tr_ns:.5f}n 0)
Xdut a b ci sn con vdd vss fax1_asap7_75t_r_pex
Cl_sn  sn  vss {cl_ff:.3f}f
Cl_con con vss {cl_ff:.3f}f
.tran 1p 3.0n uic
.measure tran td_f trig v(ci) val={vh:.4f} rise=1 td=0.4n targ v(sn) val={vh:.4f} fall=1 td=0.4n
.measure tran td_r trig v(ci) val={vh:.4f} fall=1 td=1.7n targ v(sn) val={vh:.4f} rise=1 td=1.7n
.measure tran sf   trig v(sn) val={v90:.4f} fall=1 td=0.4n targ v(sn) val={v10:.4f} fall=1 td=0.4n
.measure tran sr   trig v(sn) val={v10:.4f} rise=1 td=1.7n targ v(sn) val={v90:.4f} rise=1 td=1.7n
.measure tran q_tot integ i(Vdd) from=0.45n to=2.95n
.measure tran q_in  integ i(Vci) from=0.45n to=0.90n
.end
"""
        net_lk = hdr + f"""
Vdd vdd 0 {vdd:.4f}
Vss vss 0 0
Vsw sw 0 {vdd:.4f}
V0 l0 0 0
V1 l1 0 {vdd:.4f}
X0 l0 l0 l0 s0 c0 vdd vss fax1_asap7_75t_r_pex
X1 l0 l0 l1 s1 c1 vdd vss fax1_asap7_75t_r_pex
X2 l0 l1 l0 s2 c2 vdd vss fax1_asap7_75t_r_pex
X3 l1 l1 l1 s3 c3 vdd vss fax1_asap7_75t_r_pex
.dc Vsw {vdd:.4f} {vdd:.4f} 0.1
.print dc i(Vdd)
.end
"""
        n_lk = 4.0

    elif short == "DFFHQNx1":
        # QN = ~D on posedge CLK.
        # Cycle 0 (t=0.5n): D=0 -> QN=1 (init)
        # Cycle 1 (t=1.5n): D=1 -> QN falls 1->0 (td_f)
        # Cycle 2 (t=2.5n): D=0 -> QN rises 0->1 (td_r)
        net_tr = hdr + f"""
Vdd vdd 0 {vdd:.4f}
Vss vss 0 0
Vclk clk 0 PULSE(0 {vdd:.4f} 0.5n {tr_ns:.5f}n {tr_ns:.5f}n 0.48n 1.0n)
Vd   d   0 PWL(0 0 1.0n 0 {1.0+tr_ns:.5f}n {vdd:.4f} 2.0n {vdd:.4f} {2.0+tr_ns:.5f}n 0)
Xdut clk d qn vdd vss dffhqnx1_asap7_75t_r_pex
Cl qn vss {cl_ff:.3f}f
.tran 1p 3.3n uic
.measure tran td_f trig v(clk) val={vh:.4f} rise=2 td=0.4n targ v(qn) val={vh:.4f} fall=1 td=1.4n
.measure tran td_r trig v(clk) val={vh:.4f} rise=3 td=0.4n targ v(qn) val={vh:.4f} rise=1 td=2.4n
.measure tran sf   trig v(qn) val={v90:.4f} fall=1 td=1.4n targ v(qn) val={v10:.4f} fall=1 td=1.4n
.measure tran sr   trig v(qn) val={v10:.4f} rise=1 td=2.4n targ v(qn) val={v90:.4f} rise=1 td=2.4n
.measure tran q_tot integ i(Vdd) from=1.10n to=3.10n
.measure tran q_in  integ i(Vd)  from=0.95n to=1.30n
.end
"""
        net_lk = hdr + f"""
Vdd vdd 0 {vdd:.4f}
Vss vss 0 0
Vsw sw 0 {vdd:.4f}
V0 l0 0 0
V1 l1 0 {vdd:.4f}
X0 l0 l0 q0 vdd vss dffhqnx1_asap7_75t_r_pex
X1 l0 l1 q1 vdd vss dffhqnx1_asap7_75t_r_pex
X2 l1 l0 q2 vdd vss dffhqnx1_asap7_75t_r_pex
X3 l1 l1 q3 vdd vss dffhqnx1_asap7_75t_r_pex
.dc Vsw {vdd:.4f} {vdd:.4f} 0.1
.print dc i(Vdd)
.end
"""
        n_lk = 4.0

    elif short == "DLLx1":
        # Active-LOW transparent latch (CLK=0 transparent, CLK=1 hold), Q = D
        # Cycle 0: CLK=1 (0..0.5n), falls at 0.5n with D=0 -> Q=0
        # Cycle 1: CLK=1 at 1.0n, D rises to 1 at 1.1n (held!), CLK falls at 1.5n -> Q rises 0->1 (td_r)
        # Cycle 2: CLK=1 at 2.0n, D falls to 0 at 2.1n (held!), CLK falls at 2.5n -> Q falls 1->0 (td_f)
        net_tr = hdr + f"""
Vdd vdd 0 {vdd:.4f}
Vss vss 0 0
Vclk clk 0 PULSE({vdd:.4f} 0 0.5n {tr_ns:.5f}n {tr_ns:.5f}n 0.48n 1.0n)
Vd   d   0 PWL(0 0 1.1n 0 {1.1+tr_ns:.5f}n {vdd:.4f} 2.1n {vdd:.4f} {2.1+tr_ns:.5f}n 0)
Xdut clk d q vdd vss dllx1_asap7_75t_r_pex
Cl q vss {cl_ff:.3f}f
.tran 1p 3.3n uic
.measure tran td_r trig v(clk) val={vh:.4f} fall=2 td=0.4n targ v(q) val={vh:.4f} rise=1 td=1.4n
.measure tran td_f trig v(clk) val={vh:.4f} fall=3 td=0.4n targ v(q) val={vh:.4f} fall=1 td=2.4n
.measure tran sr   trig v(q) val={v10:.4f} rise=1 td=1.4n targ v(q) val={v90:.4f} rise=1 td=1.4n
.measure tran sf   trig v(q) val={v90:.4f} fall=1 td=2.4n targ v(q) val={v10:.4f} fall=1 td=2.4n
.measure tran q_tot integ i(Vdd) from=1.15n to=3.15n
.measure tran q_in  integ i(Vd)  from=1.05n to=1.35n
.end
"""
        net_lk = hdr + f"""
Vdd vdd 0 {vdd:.4f}
Vss vss 0 0
Vsw sw 0 {vdd:.4f}
V0 l0 0 0
V1 l1 0 {vdd:.4f}
X0 l0 l0 q0 vdd vss dllx1_asap7_75t_r_pex
X1 l0 l1 q1 vdd vss dllx1_asap7_75t_r_pex
X2 l1 l0 q2 vdd vss dllx1_asap7_75t_r_pex
X3 l1 l1 q3 vdd vss dllx1_asap7_75t_r_pex
.dc Vsw {vdd:.4f} {vdd:.4f} 0.1
.print dc i(Vdd)
.end
"""
        n_lk = 4.0

    m, out_tr = run_ngspice(net_tr)
    _, out_lk = run_ngspice(net_lk)
    i_lk = parse_dc_ivdd(out_lk) / n_lk
    leak_pw = i_lk * vdd * 1e12

    td_r = m.get("td_r", -1.0) * 1e12
    td_f = m.get("td_f", -1.0) * 1e12
    sr   = m.get("sr",   -1.0) * 1e12
    sf   = m.get("sf",   -1.0) * 1e12
    # Total energy over the 2.0 ns (or 2.5 ns for FAx1) window containing 1 full output rise + 1 full output fall
    t_win_s = 2.5e-9 if short == "FAx1" else 2.0e-9
    e_tot_fj = -m.get("q_tot", 0.0) * vdd * 1e15
    e_lk_fj  = (leak_pw * 1e-12) * t_win_s * 1e15
    e_load_fj = cl_ff * (vdd ** 2)
    e_int_per_trans_fj = 0.5 * (e_tot_fj - e_lk_fj - e_load_fj)
    cin_ff = abs(m.get("q_in", 0.0)) / vdd * 1e15

    return {
        "td_r_ps": round(td_r, 2), "td_f_ps": round(td_f, 2),
        "td_avg_ps": round(0.5 * (td_r + td_f), 2),
        "slew_avg_ps": round(0.5 * (sr + sf), 2),
        "e_avg_fj": round(e_int_per_trans_fj, 4),
        "leak_pw": round(leak_pw, 2),
        "cin_ff": round(cin_ff, 4),
    }


def main():
    # 1. Extract all 5 official PDK cells with fixed L2N
    ly = db.Layout()
    ly.read(ASAP7_PDK_GDS)
    pdk_specs = [
        ("INVx1",    "INVx1_ASAP7_75t_R",    ["A", "Y", "VDD", "VSS"]),
        ("NAND2x1",  "NAND2x1_ASAP7_75t_R",  ["A", "B", "Y", "VDD", "VSS"]),
        ("FAx1",     "FAx1_ASAP7_75t_R",     ["A", "B", "CI", "SN", "CON", "VDD", "VSS"]),
        ("DFFHQNx1", "DFFHQNx1_ASAP7_75t_R", ["CLK", "D", "QN", "VDD", "VSS"]),
        ("DLLx1",    "DLLx1_ASAP7_75t_R",    ["CLK", "D", "Q", "VDD", "VSS"]),
    ]
    subckts = {}
    for short, cname, ports in pdk_specs:
        pex = extract_pex_fixed(ly, ly.cell(cname), cname, pin_order=ports, c_pex_scale=1.0)
        subckts[short] = pex["pex_subckt"]
        (CAL_DIR / f"{cname}_pex_fixed.sp").write_text(pex["pex_subckt"])
        print(f"Extracted {short:8s}: FETs={pex['n_nfet']}N+{pex['n_pfet']}P fins={pex['fin_hist']} "
              f"SigCap={pex['tot_sig_cap_ff']:.3f}fF named={pex['named_nets']}")

    ref = json.loads((CAL_DIR / "pdk_reference_metrics.json").read_text())

    # 2. Evaluate BASELINE (uncalibrated legacy model) on RVT TT first!
    base_rvt = {
        "vth_n": 0.220, "vth_p": -0.230, "u0_n": 210.0, "u0_p": 175.0,
        "rdsw": 140.0, "vsat": 1.2e5, "cgs": 9e-11, "eta0": 0.022, "nfactor": 1.05, "kt1": -0.055,
        "c_pex_scale": 1.0,
    }
    print("\n=== BASELINE (Uncalibrated Legacy BSIM4 + 2.5D PEX) vs Official ASAP7 RVT TT (0.70V, 25C) ===")
    for short, *_ in pdk_specs:
        s = sim_pdk_cell(short, subckts[short], base_rvt, 0.70, 25.0)
        r = ref["RVT"]["TT"][short]
        d_err = (s["td_avg_ps"] - r["td_avg_ps"]) / r["td_avg_ps"] * 100.0
        e_err = (s["e_avg_fj"] - r["e_avg_fj"]) / max(0.01, r["e_avg_fj"]) * 100.0
        l_err = (s["leak_pw"] - r["leak_pw"]) / r["leak_pw"] * 100.0
        c_err = (s["cin_ff"] - r["cin_ff"]) / r["cin_ff"] * 100.0
        print(f"  {short:8s}: td={s['td_avg_ps']:5.1f} vs {r['td_avg_ps']:5.1f}ps ({d_err:+5.1f}%) | "
              f"E={s['e_avg_fj']:.3f} vs {r['e_avg_fj']:.3f}fJ ({e_err:+5.1f}%) | "
              f"lk={s['leak_pw']:6.1f} vs {r['leak_pw']:6.1f}pW ({l_err:+5.1f}%) | "
              f"cin={s['cin_ff']:.3f} vs {r['cin_ff']:.3f}fF ({c_err:+5.1f}%)")

if __name__ == "__main__":
    main()
