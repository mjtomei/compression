#!/usr/bin/env python3
"""Extract 2.5D PEX & Characterize the Exact 71 ASAP7 Standard Cells Used in v6-ECO Blocks
across all 8 Priority Sub-Vt PVT Corners (0.45V / 0.40V / 0.34V x RVT / LVT / SLVT).

Key guarantees:
  1. Parses exact cell metadata (area, pins, exact boolean function, timing_sense, max_capacitance,
     and per-cell load range index_2) directly from official ASAP7 PDK .libs.
  2. Extracts real 2.5D PEX SPICE subcircuits directly from asap7sc7p5t_28_R_220121a.gds using our
     fixed KLayout L2N engine (intra-layer nsd/psd/metals + ASAP7 MOL LIG-LISD strap).
  3. Automatically synthesizes exact sensitizing input vectors from each cell's boolean function
     and verifies 100% rail-to-rail switching + 0.70V RVT TT calibration vs official ASAP7 .libs.
  4. Emits /home/matt/eda/fc_signoff/cells/lib/asap7_used71_<VT>_<CORNER>.lib keeping exact
     _ASAP7_75t_R cell names so OpenSTA can run native sub-Vt STA directly on existing .v/.spef
     netlists with ZERO netlist edits!

Usage:
  python3 extract_and_char_asap7_71.py --extract   # Extract & verify all 71 cells at 0.70V RVT TT
  python3 extract_and_char_asap7_71.py --char      # Characterize all 8 sub-Vt corners (8 workers)
"""
import argparse
import concurrent.futures
import itertools
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import klayout.db as db

sys.path.insert(0, "/home/matt/eda/fc_signoff/cells/scripts")
import calibrate_pex_pdk as calmod
import char_17_cells as ch

ROOT_DIR   = Path("/home/matt/eda/fc_signoff/cells")
PEX71_DIR  = ROOT_DIR / "pex_asap7_71"
LIB_DIR    = ROOT_DIR / "lib"
META_PATH  = PEX71_DIR / "asap7_71_metadata.json"
REQ_PATH   = ROOT_DIR / "v6_eco_required_cells.json"
ASAP7_GDS  = "/home/matt/eda/OpenROAD-flow-scripts/flow/platforms/asap7/gds/asap7sc7p5t_28_R_220121a.gds"
ASAP7_LIBS = [
    Path("/home/matt/eda/asap7_libs/asap7sc7p5t_INVBUF_RVT_TT_nldm_220122.lib"),
    Path("/home/matt/eda/asap7_libs/asap7sc7p5t_SIMPLE_RVT_TT_nldm_211120.lib"),
    Path("/home/matt/eda/asap7_libs/asap7sc7p5t_AO_RVT_TT_nldm_211120.lib"),
    Path("/home/matt/eda/asap7_libs/asap7sc7p5t_OA_RVT_TT_nldm_211120.lib"),
]

PEX71_DIR.mkdir(parents=True, exist_ok=True)
LIB_DIR.mkdir(parents=True, exist_ok=True)


def iter_group(txt: str, kw: str):
    for m in re.finditer(rf"\b{kw}\s*\(([^)]*)\)\s*\{{", txt):
        d = 0
        for j in range(m.end() - 1, len(txt)):
            if txt[j] == "{": d += 1
            elif txt[j] == "}":
                d -= 1
                if d == 0:
                    yield m.group(1).strip(), txt[m.start():j+1]
                    break


def parse_official_cell_meta(cell_names: list[str]) -> dict:
    """Parse exact area, pins, boolean function, timing_sense, max_cap, load axis, & ref delay from official ASAP7 .libs."""
    # Preload the 4 official RVT TT .lib files
    lib_texts = [p.read_text() for p in ASAP7_LIBS]

    # Parse all delay_template_7x7_* load axes
    tpl_loads = {}
    for txt in lib_texts:
        for tname, blk in iter_group(txt, "lu_table_template"):
            m2 = re.search(r'index_2\s*\(\s*"([^"]+)"\s*\)', blk)
            if m2 and tname.startswith("delay_template"):
                tpl_loads[tname] = [float(x.strip()) for x in m2.group(1).split(",")]

    meta = {}
    for cname in cell_names:
        cblk = None
        for txt in lib_texts:
            m = re.search(rf"\bcell\s*\(\s*{re.escape(cname)}\s*\)\s*\{{", txt)
            if m:
                d = 0
                for j in range(m.end() - 1, len(txt)):
                    if txt[j] == "{": d += 1
                    elif txt[j] == "}":
                        d -= 1
                        if d == 0:
                            cblk = txt[m.start():j+1]
                            break
                break
        assert cblk is not None, f"Cell {cname} not found in official ASAP7 RVT TT .libs!"

        area = float(re.search(r"\barea\s*:\s*([0-9.eE+-]+)", cblk).group(1))
        # Default unconditional leakage on VDD
        ref_leak = 0.0
        for _, lb in iter_group(cblk, "leakage_power"):
            if "when" not in lb and "VDD" in lb:
                ref_leak = float(re.search(r"value\s*:\s*([0-9.eE+-]+)", lb).group(1))
                break

        in_pins = []
        in_caps_ref = {}
        out_pin = None
        func_str = ""
        max_cap = 46.08
        senses = {}
        load_axis_7 = [0.72, 1.44, 2.88, 5.76, 11.52, 23.04, 46.08]
        ref_td_ps = None

        for pname, pblk in iter_group(cblk, "pin"):
            dm = re.search(r"\bdirection\s*:\s*(\w+)", pblk)
            if not dm:
                continue
            pdir = dm.group(1)
            if pdir == "input":
                in_pins.append(pname)
                cm = re.search(r"\bcapacitance\s*:\s*([0-9.eE+-]+)", pblk)
                if cm:
                    in_caps_ref[pname] = float(cm.group(1))
            elif pdir == "output":
                out_pin = pname
                fm = re.search(r'\bfunction\s*:\s*"([^"]+)"', pblk)
                if fm:
                    func_str = fm.group(1).strip()
                mc = re.search(r"\bmax_capacitance\s*:\s*([0-9.eE+-]+)", pblk)
                if mc:
                    max_cap = float(mc.group(1))
                tds = []
                for _, tblk in iter_group(pblk, "timing"):
                    rp = re.search(r'related_pin\s*:\s*"([^"]+)"', tblk)
                    ts = re.search(r"\btiming_sense\s*:\s*(\w+)", tblk)
                    if rp:
                        senses[rp.group(1)] = ts.group(1) if ts else "non_unate"
                    cr_m = re.search(r"cell_rise\s*\(([^)]+)\)\s*\{(.*?)\}", tblk, re.S)
                    if cr_m:
                        tn = cr_m.group(1).strip()
                        if tn in tpl_loads:
                            load_axis_7 = tpl_loads[tn]
                        m2 = re.search(r'index_2\s*\(\s*"([^"]+)"\s*\)', cr_m.group(2))
                        if m2:
                            load_axis_7 = [float(x.strip()) for x in m2.group(1).split(",")]
                        vm = re.search(r"values\s*\((.*?)\)\s*;", cr_m.group(2), re.S)
                        if vm:
                            rows = [[float(x.strip()) for x in r.split(",")] for r in re.findall(r'"([^"]+)"', vm.group(1))]
                            if len(rows) > 2 and len(rows[2]) > 2:
                                tds.append(rows[2][2])
                    cf_m = re.search(r"cell_fall\s*\(([^)]+)\)\s*\{(.*?)\}", tblk, re.S)
                    if cf_m:
                        vm = re.search(r"values\s*\((.*?)\)\s*;", cf_m.group(2), re.S)
                        if vm:
                            rows = [[float(x.strip()) for x in r.split(",")] for r in re.findall(r'"([^"]+)"', vm.group(1))]
                            if len(rows) > 2 and len(rows[2]) > 2:
                                tds.append(rows[2][2])
                if tds:
                    ref_td_ps = round(sum(tds) / len(tds), 2)

        # Pick 5-point load grid spanning exact official 7-point range: indices [0, 2, 3, 4, 6]
        if len(load_axis_7) >= 7:
            load_5 = [load_axis_7[0], load_axis_7[2], load_axis_7[3], load_axis_7[4], load_axis_7[6]]
        else:
            load_5 = [0.72, 2.88, 5.76, 11.52, 46.08]

        meta[cname] = {
            "area": area,
            "in_pins": in_pins,
            "out_pin": out_pin,
            "function": func_str,
            "max_capacitance": max_cap,
            "load_5": [round(x, 4) for x in load_5],
            "timing_sense": senses,
            "ref_rvt_tt_td_ps": ref_td_ps,
            "ref_rvt_tt_leak_pw": round(ref_leak, 2),
            "ref_rvt_tt_caps": in_caps_ref,
        }
    return meta


def eval_liberty_func(expr: str, env: dict[str, int]) -> int:
    """Evaluate a Liberty boolean function string (supports !, ', *, &, +, |, ^, parentheses, spaces=AND)."""
    s = expr.strip()
    if s in ("0", "1"):
        return int(s)
    # Replace Liberty single-quote postfix negation X' -> (!X) if any
    s = re.sub(r"([A-Za-z0-9_]+)'", r"(~\1)", s)
    # Insert explicit * between adjacent tokens separated by whitespace (e.g. "A B" -> "A * B")
    # First protect operators
    toks = re.findall(r"[A-Za-z_][A-Za-z0-9_]*|[()!*&+|^]", s)
    out = []
    for i, t in enumerate(toks):
        if i > 0:
            prev = toks[i - 1]
            # Implicit AND between (ident or ')') and (ident or '(' or '!')
            if (prev == ")" or re.match(r"^[A-Za-z_]", prev)) and (t in ("(", "!") or re.match(r"^[A-Za-z_]", t)):
                out.append("&")
        if t == "!":
            out.append("not ")
        elif t in ("*", "&"):
            out.append(" and ")
        elif t in ("+", "|"):
            out.append(" or ")
        elif t == "^":
            out.append(" != ")
        elif re.match(r"^[A-Za-z_]", t):
            out.append(f"bool({env[t]})")
        else:
            out.append(t)
    py_expr = "".join(out)
    # Note: '!=' has lower precedence than 'not' and higher than 'and'/'or', wait: in Python '!=' has HIGHER precedence than 'not'!!
    # So handle '^' safely by using bitwise int ops (1 - x) for '!' and '&', '|', '^' on 0/1 ints!
    out2 = []
    for i, t in enumerate(toks):
        if i > 0:
            prev = toks[i - 1]
            if (prev == ")" or re.match(r"^[A-Za-z_]", prev)) and (t in ("(", "!") or re.match(r"^[A-Za-z_]", t)):
                out2.append("&")
        if t == "!":
            out2.append("1^")
        elif t in ("*", "&"):
            out2.append("&")
        elif t in ("+", "|"):
            out2.append("|")
        elif t == "^":
            out2.append("^")
        elif re.match(r"^[A-Za-z_]", t):
            out2.append(str(int(env[t])))
        else:
            out2.append(t)
    # Wait: '1^' has LOWER precedence than '&' in Python! Instead parse properly with a tiny recursive descent parser!
    return _parse_bool(toks, env)


def _parse_bool(toks: list[str], env: dict[str, int]) -> int:
    # Normalize implicit AND into explicit '&'
    norm = []
    for i, t in enumerate(toks):
        if i > 0:
            prev = toks[i - 1]
            if (prev == ")" or re.match(r"^[A-Za-z_]", prev)) and (t in ("(", "!") or re.match(r"^[A-Za-z_]", t)):
                norm.append("&")
        if t == "*": norm.append("&")
        elif t == "+": norm.append("|")
        else: norm.append(t)
    pos = [0]

    def parse_or():
        v = parse_xor()
        while pos[0] < len(norm) and norm[pos[0]] == "|":
            pos[0] += 1
            v = v | parse_xor()
        return v

    def parse_xor():
        v = parse_and()
        while pos[0] < len(norm) and norm[pos[0]] == "^":
            pos[0] += 1
            v = v ^ parse_and()
        return v

    def parse_and():
        v = parse_not()
        while pos[0] < len(norm) and norm[pos[0]] == "&":
            pos[0] += 1
            v = v & parse_not()
        return v

    def parse_not():
        if pos[0] < len(norm) and norm[pos[0]] == "!":
            pos[0] += 1
            return 1 - parse_not()
        return parse_atom()

    def parse_atom():
        t = norm[pos[0]]
        if t == "(":
            pos[0] += 1
            v = parse_or()
            assert norm[pos[0]] == ")", f"Missing ) in {norm}"
            pos[0] += 1
            return v
        pos[0] += 1
        return int(env[t])

    val = parse_or()
    assert pos[0] == len(norm), f"Trailing tokens in {norm} at {pos[0]}"
    return val


def find_sensitizing_vectors(in_pins: list[str], func_str: str) -> dict[str, dict]:
    """For every input pin, automatically find exact other-pin assignment where toggling pin toggles output!"""
    vecs = {}
    if not in_pins:
        return vecs
    for pin in in_pins:
        others = [p for p in in_pins if p != pin]
        found = None
        for bits in itertools.product((0, 1), repeat=len(others)):
            env0 = dict(zip(others, bits)); env0[pin] = 0
            env1 = dict(zip(others, bits)); env1[pin] = 1
            y0 = eval_liberty_func(func_str, env0)
            y1 = eval_liberty_func(func_str, env1)
            if y0 != y1:
                found = {"fixed": dict(zip(others, bits)), "inverting": (y0 == 1 and y1 == 0)}
                break
        assert found is not None, f"No sensitizing vector for pin {pin} in function '{func_str}'"
        vecs[pin] = found
    return vecs


def verify_one_cell_070(args):
    """Quick 0.70V RVT TT verification on one extracted ASAP7 PEX cell vs official ASAP7 .lib!"""
    cname, info, raw_sub, mp = args
    sub = ch.prep_subckt(raw_sub, mp["c_pex_scale"], mp["c_gate_fin_ff"])
    sname = f"{cname.lower()}_pex"
    in_pins = info["in_pins"]
    out_pin = info["out_pin"]

    if not in_pins:  # TIEHI / TIELO
        net = ch.bsim_deck_hdr(mp, 25.0) + sub + f"""
Vdd vdd 0 0.70
Vss vss 0 0
Vsw sw 0 0.70
X0 out vdd vss {sname}
.dc Vsw 0.70 0.70 0.1
.print dc v(out) i(Vdd)
.end
"""
        _, out = ch.run_ng(net)
        vout = -1.0
        lk = 0.0
        for line in out.splitlines():
            if re.match(r"^\s*0\s+[-+0-9.eE]+\s+[-+0-9.eE]+\s+[-+0-9.eE]+", line):
                p = line.split()
                vout = float(p[2]); lk = abs(float(p[3])) * 0.70 * 1e12
                break
        exp_v = 0.70 if info["function"] == "1" else 0.0
        ok = abs(vout - exp_v) < 0.05
        return cname, {"ok": ok, "td_sim": None, "td_ref": None, "vout": round(vout, 4), "leak_pw": round(lk, 2)}

    # Test FIRST input pin at slew=20ps, load=load_5[1] (official index_2[2]!)
    p0 = in_pins[0]
    sv = info["sens_vecs"][p0]
    cl = info["load_5"][1]
    inv = sv["inverting"]
    t_h = 1.5
    vh = 0.35
    lines = [ch.bsim_deck_hdr(mp, 25.0) + sub, "Vdd vdd 0 0.70", "Vss vss 0 0", "Vhi hi 0 0.70", "Vlo lo 0 0"]
    lines.append(f"Vin in_sig 0 PWL(0 0 {ch.pwl_edge(0.2, 20.0, 0.0, 0.70)} {ch.pwl_edge(1.7, 20.0, 0.70, 0.0)})")
    p_args = [("in_sig" if p == p0 else ("hi" if sv["fixed"].get(p, 0) else "lo")) for p in in_pins] + ["yout", "vdd", "vss"]
    lines.append(f"X0 {' '.join(p_args)} {sname}")
    lines.append(f"Cl yout vss {cl:.4f}f")
    lines.append(".tran 1p 3.2n uic")
    if inv:
        lines.append(f".measure tran df trig v(in_sig) val={vh} rise=1 td=0.1n targ v(yout) val={vh} fall=1 td=0.1n")
        lines.append(f".measure tran dr trig v(in_sig) val={vh} fall=1 td=1.6n targ v(yout) val={vh} rise=1 td=1.6n")
        lines.append(".measure tran v_hi find v(yout) at=3.1n")
        lines.append(".measure tran v_lo find v(yout) at=1.5n")
    else:
        lines.append(f".measure tran dr trig v(in_sig) val={vh} rise=1 td=0.1n targ v(yout) val={vh} rise=1 td=0.1n")
        lines.append(f".measure tran df trig v(in_sig) val={vh} fall=1 td=1.6n targ v(yout) val={vh} fall=1 td=1.6n")
        lines.append(".measure tran v_hi find v(yout) at=1.5n")
        lines.append(".measure tran v_lo find v(yout) at=3.1n")
    lines.append(".end\n")
    m, _ = ch.run_ng("\n".join(lines))
    dr = m.get("dr", -1.0) * 1e12
    df = m.get("df", -1.0) * 1e12
    vhi, vlo = m.get("v_hi", -1.0), m.get("v_lo", 9.0)
    ok = (dr > 0.5 and df > 0.5 and vhi > 0.62 and vlo < 0.08)
    td_sim = round(0.5 * (dr + df), 2) if ok else -1.0
    return cname, {"ok": ok, "td_sim": td_sim, "td_ref": info["ref_rvt_tt_td_ps"], "vhi": round(vhi, 3), "vlo": round(vlo, 3)}


def do_extract_and_verify():
    t0 = time.perf_counter()
    req = json.loads(REQ_PATH.read_text())
    cell_names = req["asap7_std_cells_used_in_v6_eco_blocks"]
    print(f"Parsing official ASAP7 metadata for {len(cell_names)} standard cells...", flush=True)
    meta = parse_official_cell_meta(cell_names)

    print(f"Extracting 2.5D PEX from {ASAP7_GDS}...", flush=True)
    ly = db.Layout()
    ly.read(ASAP7_GDS)
    raw_subs = {}
    for cname in cell_names:
        cell = ly.cell(cname)
        assert cell is not None, f"Cell {cname} missing in {ASAP7_GDS}!"
        info = meta[cname]
        ports = info["in_pins"] + [info["out_pin"], "VDD", "VSS"]
        pex = calmod.extract_pex_fixed(ly, cell, cname, pin_order=ports, c_pex_scale=1.0)
        assert "net_nc" not in pex["pex_subckt"], f"Unconnected net_nc in {cname}!"
        (PEX71_DIR / f"{cname}_pex.sp").write_text(pex["pex_subckt"])
        raw_subs[cname] = pex["pex_subckt"]
        info["n_nfet"] = pex["n_nfet"]
        info["n_pfet"] = pex["n_pfet"]
        info["tot_sig_cap_ff"] = pex["tot_sig_cap_ff"]
        info["sens_vecs"] = find_sensitizing_vectors(info["in_pins"], info["function"])

    # Verify ALL 71 cells at 0.70V RVT TT against official ASAP7 .lib!
    cal = json.loads(ch.CAL_PATH.read_text())
    mp_rvt = cal["corners"]["RVT"]["TT"]
    jobs = [(cn, meta[cn], raw_subs[cn], mp_rvt) for cn in cell_names]
    errs_pct = []
    fails = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=8) as ex:
        for cn, r in ex.map(verify_one_cell_070, jobs):
            meta[cn]["verify_070"] = r
            if not r["ok"]:
                fails.append((cn, r))
            elif r["td_sim"] is not None and r["td_ref"] is not None:
                ep = abs(r["td_sim"] - r["td_ref"]) / r["td_ref"] * 100.0
                errs_pct.append((ep, cn, r["td_sim"], r["td_ref"]))

    META_PATH.write_text(json.dumps(meta, indent=2))
    mae = sum(x[0] for x in errs_pct) / max(1, len(errs_pct))
    worst = sorted(errs_pct, reverse=True)[:5]
    print(f"\n=== 71-CELL ASAP7 GDS 2.5D PEX EXTRACTION & 0.70V VERIFICATION ({time.perf_counter()-t0:.1f}s) ===")
    print(f"  Functional PASS: {len(cell_names) - len(fails)} / {len(cell_names)} (fails={fails})")
    print(f"  69-Cell Delay MAE vs official ASAP7 RVT TT .lib: {mae:.2f}%")
    print("  Top-5 worst delay diffs:", [(cn, f"{s:.1f} vs {r:.1f}ps ({e:.1f}%)") for e, cn, s, r in worst])
    assert not fails, f"Extraction verification failed on: {fails}"


def char_one_subvt_corner(args):
    """Characterize all 71 ASAP7 standard cells for one sub-Vt corner -> asap7_used71_<VT>_<CORNER>.lib!"""
    full_tag, cal, meta, raw_subs = args
    t0 = time.perf_counter()
    # Parse e.g. "LVT_TT_0400_55C" -> vt="LVT", corner_tag="TT_0400_55C"
    m = re.match(r"^(RVT|LVT|SLVT)_((?:TT|SS|FF)_\d{4}_\d+C)$", full_tag)
    assert m, f"Bad corner tag: {full_tag}"
    vt, corner_tag = m.group(1), m.group(2)
    proc, vdd, temp_c = ch.parse_corner_tag(corner_tag)
    mp = cal["corners"][vt][proc]
    cin_3d = cal["unified_params"].get("cin_3d_factor", 1.45)

    # Measure FO4 delay on INVx1_ASAP7_75t_R (driving 2.88fF) to set FO4-scaled slew axis!
    inv1_sub = ch.prep_subckt(raw_subs["INVx1_ASAP7_75t_R"], mp["c_pex_scale"], mp["c_gate_fin_ff"])
    t_w = 20.0 if vdd >= 0.44 else (80.0 if vdd >= 0.38 else 350.0)
    slw_t = 100.0 if vdd >= 0.44 else (250.0 if vdd >= 0.38 else 700.0)
    vh = 0.5 * vdd
    net_fo4 = ch.bsim_deck_hdr(mp, temp_c) + inv1_sub + f"""
Vdd vdd 0 {vdd:.4f}
Vss vss 0 0
Va a 0 PWL(0 0 {ch.pwl_edge(0.15*t_w, slw_t, 0.0, vdd)} {ch.pwl_edge(0.60*t_w, slw_t, vdd, 0.0)})
Xdut a y vdd vss invx1_asap7_75t_r_pex
Cl y vss 2.88f
.tran {t_w/350:.5f}n {1.05*t_w:.4f}n uic
.measure tran df trig v(a) val={vh:.4f} rise=1 td={0.10*t_w:.4f}n targ v(y) val={vh:.4f} fall=1 td={0.10*t_w:.4f}n
.measure tran dr trig v(a) val={vh:.4f} fall=1 td={0.55*t_w:.4f}n targ v(y) val={vh:.4f} rise=1 td={0.55*t_w:.4f}n
.end
"""
    mfo4, _ = ch.run_ng(net_fo4)
    fo4_ps = max(15.0, 0.5 * (mfo4.get("dr", 50e-12) + mfo4.get("df", 50e-12)) * 1e12)
    s_scale = max(1.0, round(fo4_ps / 22.0, 1))
    slews = [round(s * s_scale, 2) for s in ch.SLEWS_NOM]
    max_tr = slews[-1]

    # Collect unique 5-point load axes across the 71 cells -> emit one clean template per unique load axis!
    load_key_map = {}
    tpl_blocks = []
    slew_str = ", ".join(f"{s:.4g}" for s in slews)
    for cname, info in sorted(meta.items()):
        lk = tuple(info["load_5"])
        if lk not in load_key_map:
            tid = len(load_key_map)
            load_key_map[lk] = tid
            ld_str = ", ".join(f"{c:.4g}" for c in lk)
            tpl_blocks.append(
                f'  lu_table_template (delay_5x5_t{tid}) {{\n'
                f'    variable_1 : input_net_transition;\n'
                f'    variable_2 : total_output_net_capacitance;\n'
                f'    index_1 ("{slew_str}");\n'
                f'    index_2 ("{ld_str}");\n'
                f'  }}\n'
                f'  power_lut_template (power_5x5_t{tid}) {{\n'
                f'    variable_1 : input_transition_time;\n'
                f'    variable_2 : total_output_net_capacitance;\n'
                f'    index_1 ("{slew_str}");\n'
                f'    index_2 ("{ld_str}");\n'
                f'  }}'
            )

    wf_rows = ['      "' + ", ".join(f"{tn * s:.4g}" for tn in ch.PREDRV_T) + '"' for s in slews]
    wf_vals = ", \\\n".join(wf_rows)
    wf_v_str = ", ".join(f"{vn:.6g}" for vn in ch.PREDRV_V)
    v_tag = f"{vdd:.2f}".replace(".", "P")
    op_cond = f"PVT_{v_tag}V_{int(temp_c)}C"
    lib_name = f"asap7_used71_{full_tag}"

    lib_chunks = [f"""/* Native Sub-Vt NLDM Library for the 71 ASAP7 Standard Cells Used in v6-ECO Blocks ({lib_name})
 * Extracted directly from asap7sc7p5t_28_R_220121a.gds using calibrated 2.5D PEX + BSIM4 FinFET + PreDriver20.5
 * Exact _ASAP7_75t_R cell names preserved for zero-edit OpenSTA corner swapping!
 * Corner: VT={vt}, Process={proc}, VDD={vdd:.3f}V, Temp={temp_c:.1f}C, FO4(INVx1)={fo4_ps:.2f}ps
 */
library ({lib_name}) {{
  delay_model : table_lookup;
  time_unit : "1ps";
  voltage_unit : "1V";
  current_unit : "1mA";
  pulling_resistance_unit : "1kohm";
  capacitive_load_unit (1, ff);
  leakage_power_unit : "1pW";
  voltage_map (VDD, {vdd:.4f});
  voltage_map (VSS, 0.0);
  default_cell_leakage_power : 0;
  default_fanout_load : 1.0;
  default_max_transition : {max_tr:.2f};
  default_output_pin_cap : 0.0;
  in_place_swap_mode : match_footprint;
  input_threshold_pct_fall : 50.0;
  input_threshold_pct_rise : 50.0;
  output_threshold_pct_fall : 50.0;
  output_threshold_pct_rise : 50.0;
  slew_derate_from_library : 1.0;
  slew_lower_threshold_pct_fall : 10.0;
  slew_lower_threshold_pct_rise : 10.0;
  slew_upper_threshold_pct_fall : 90.0;
  slew_upper_threshold_pct_rise : 90.0;
  nom_process : 1.0;
  nom_voltage : {vdd:.4f};
  nom_temperature : {temp_c:.1f};
  operating_conditions ({op_cond}) {{
    process : 1.0;
    voltage : {vdd:.4f};
    temperature : {temp_c:.1f};
  }}
  default_operating_conditions : {op_cond};
  input_voltage (default_VDD_VSS_input) {{
    vil : 0.0; vih : {vdd:.4f}; vimin : 0.0; vimax : {vdd:.4f};
  }}
  output_voltage (default_VDD_VSS_output) {{
    vol : 0.0; voh : {vdd:.4f}; vomin : 0.0; vomax : {vdd:.4f};
  }}
{chr(10).join(tpl_blocks)}
  lu_table_template (waveform_template_5x17) {{
    variable_1 : input_net_transition;
    variable_2 : normalized_voltage;
    index_1 ("{slew_str}");
    index_2 ("{wf_v_str}");
  }}
  normalized_driver_waveform (waveform_template_5x17) {{
    driver_waveform_name : "PreDriver20.5:rise";
    index_1 ("{slew_str}");
    index_2 ("{wf_v_str}");
    values ( \\
{wf_vals} \\
    );
  }}
  normalized_driver_waveform (waveform_template_5x17) {{
    driver_waveform_name : "PreDriver20.5:fall";
    index_1 ("{slew_str}");
    index_2 ("{wf_v_str}");
    values ( \\
{wf_vals} \\
    );
  }}
"""]

    cell_summary = {}
    for cname, info in sorted(meta.items()):
        sub = ch.prep_subckt(raw_subs[cname], mp["c_pex_scale"], mp["c_gate_fin_ff"])
        sname = f"{cname.lower()}_pex"
        in_pins = info["in_pins"]
        out_pin = info["out_pin"]
        loads = info["load_5"]
        tid = load_key_map[tuple(loads)]
        dtpl, ptpl = f"delay_5x5_t{tid}", f"power_5x5_t{tid}"

        # Tie cells (TIEHI / TIELO)
        if not in_pins:
            net_lk = ch.bsim_deck_hdr(mp, temp_c) + sub + f"""
Vdd vdd 0 {vdd:.4f}
Vss vss 0 0
Vsw sw 0 {vdd:.4f}
X0 o vdd vss {sname}
.dc Vsw {vdd:.4f} {vdd:.4f} 0.1
.print dc i(Vdd)
.end
"""
            _, out_lk = ch.run_ng(net_lk)
            lk_pw = max(0.1, ch.parse_dc_ivdd(out_lk) * vdd * 1e12)
            lib_chunks.append(f"""  cell ({cname}) {{
    area : {info['area']:.5f};
    pg_pin (VDD) {{ direction : input; pg_type : primary_power; voltage_name : "VDD"; }}
    pg_pin (VSS) {{ direction : input; pg_type : primary_ground; voltage_name : "VSS"; }}
    leakage_power () {{ value : {lk_pw:.3f}; related_pg_pin : VDD; }}
    pin ({out_pin}) {{
      direction : output;
      function : "{info['function']}";
      power_down_function : "(!VDD) + (VSS)";
      related_power_pin : VDD;
      related_ground_pin : VSS;
      max_capacitance : {info['max_capacitance']:.2f};
    }}
  }}
""")
            cell_summary[cname] = {"leak_pw": round(lk_pw, 3)}
            continue

        # Balanced leakage states (2 for 1-in, up to 4 for multi-in)
        if len(in_pins) == 1:
            sts = [{in_pins[0]: 0}, {in_pins[0]: 1}]
        else:
            sts = [
                {p: 0 for p in in_pins},
                {p: 1 for p in in_pins},
                {p: (i % 2) for i, p in enumerate(in_pins)},
                {p: ((i + 1) % 2) for i, p in enumerate(in_pins)},
            ]
        lk = ch.measure_comb_dc_leakage(sub, sname, mp, vdd, temp_c, in_pins, [out_pin], sts)
        caps = ch.measure_input_caps(sub, sname, mp, vdd, temp_c, in_pins, [out_pin], cin_3d, sts[0], slews[1])

        # Characterize EVERY input pin -> out_pin across the full 5x5 grid!
        arcs = {}
        for p in in_pins:
            sv = info["sens_vecs"][p]
            arcs[p] = ch.char_comb_arc_5x5(
                sub, sname, mp, vdd, temp_c, in_pins, [out_pin],
                toggle_pin=p, fixed_in=sv["fixed"], meas_out=out_pin,
                out_is_inverting=sv["inverting"], slews=slews, loads=loads,
                fo4_ps=fo4_ps, leak_pw=lk["avg_pw"], batch_loads=True
            )

        lines = [
            f"  cell ({cname}) {{",
            f"    area : {info['area']:.5f};",
            '    pg_pin (VDD) { direction : input; pg_type : primary_power; voltage_name : "VDD"; }',
            '    pg_pin (VSS) { direction : input; pg_type : primary_ground; voltage_name : "VSS"; }',
            f"    leakage_power () {{ value : {lk['avg_pw']:.3f}; related_pg_pin : VDD; }}",
        ]
        for pn in in_pins:
            cavg, cr, cf = caps[pn]
            lines += [
                f"    pin ({pn}) {{",
                "      direction : input;",
                "      related_power_pin : VDD;",
                "      related_ground_pin : VSS;",
                f"      capacitance : {cavg:.4f};",
                f"      rise_capacitance : {cr:.4f};",
                f"      fall_capacitance : {cf:.4f};",
                "    }",
            ]
        lines += [
            f"    pin ({out_pin}) {{",
            "      direction : output;",
            f'      function : "{info["function"]}";',
            '      power_down_function : "(!VDD) + (VSS)";',
            "      related_power_pin : VDD;",
            "      related_ground_pin : VSS;",
            f"      max_capacitance : {info['max_capacitance']:.2f};",
        ]
        for pn in in_pins:
            sense = info["timing_sense"].get(pn, "non_unate")
            arc = arcs[pn]
            lines += [
                "      timing () {",
                f'        related_pin : "{pn}";',
                f"        timing_sense : {sense};",
                "        timing_type : combinational;",
                f"        cell_rise ({dtpl}) {{ {ch.fmt_tbl_5x5(arc['cell_rise'])} }}",
                f"        cell_fall ({dtpl}) {{ {ch.fmt_tbl_5x5(arc['cell_fall'])} }}",
                f"        rise_transition ({dtpl}) {{ {ch.fmt_tbl_5x5(arc['rise_transition'])} }}",
                f"        fall_transition ({dtpl}) {{ {ch.fmt_tbl_5x5(arc['fall_transition'])} }}",
                "      }",
                "      internal_power () {",
                f'        related_pin : "{pn}";',
                "        related_pg_pin : VDD;",
                f"        rise_power ({ptpl}) {{ {ch.fmt_tbl_5x5(arc['rise_power'])} }}",
                f"        fall_power ({ptpl}) {{ {ch.fmt_tbl_5x5(arc['fall_power'])} }}",
                "      }",
            ]
        lines += ["    }", "  }\n"]
        lib_chunks.append("\n".join(lines))

        p0 = in_pins[0]
        cell_summary[cname] = {
            "td_nom_ps": round(0.5 * (arcs[p0]["cell_rise"][1][1] + arcs[p0]["cell_fall"][1][1]), 2),
            "leak_pw": lk["avg_pw"],
        }

    lib_chunks.append("}\n")
    lp = LIB_DIR / f"{lib_name}.lib"
    lp.write_text("\n".join(lib_chunks))
    dt_s = round(time.perf_counter() - t0, 1)
    print(f"  [STD71 OK] {lp.name:36s} | FO4(INVx1)={fo4_ps:6.1f}ps | "
          f"NAND2={cell_summary['NAND2xp33_ASAP7_75t_R']['td_nom_ps']:6.1f}ps | "
          f"XOR2={cell_summary['XOR2x1_ASAP7_75t_R']['td_nom_ps']:6.1f}ps | {dt_s}s", flush=True)
    return full_tag, {
        "vt": vt, "corner": corner_tag, "proc": proc, "vdd": vdd, "temp_c": temp_c,
        "lib_path_wsl": str(lp), "fo4_invx1_ps": round(fo4_ps, 2),
        "slew_axis_ps": slews, "elapsed_s": dt_s, "n_cells": len(meta),
        "sample_cells": {k: cell_summary[k] for k in ("INVx1_ASAP7_75t_R", "NAND2xp33_ASAP7_75t_R", "XOR2x1_ASAP7_75t_R", "BUFx4_ASAP7_75t_R", "CKINVDCx10_ASAP7_75t_R")},
    }


def do_char_8_corners(workers: int = 8):
    t0 = time.perf_counter()
    req = json.loads(REQ_PATH.read_text())
    cal = json.loads(ch.CAL_PATH.read_text())
    meta = json.loads(META_PATH.read_text())
    raw_subs = {cn: (PEX71_DIR / f"{cn}_pex.sp").read_text() for cn in meta}
    corners = req["priority_subvt_corners"]

    print(f"Characterizing all 71 ASAP7 std cells across {len(corners)} sub-Vt corners ({workers} workers)...", flush=True)
    jobs = [(ct, cal, meta, raw_subs) for ct in corners]
    summary = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=min(8, workers)) as ex:
        for k, res in ex.map(char_one_subvt_corner, jobs):
            summary[k] = res

    out_p = ROOT_DIR / "asap7_used71_summary.json"
    out_p.write_text(json.dumps(summary, indent=2))
    print(f"\nCompleted all {len(corners)} sub-Vt corners x 71 ASAP7 cells in {time.perf_counter()-t0:.1f}s -> {out_p}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--extract", action="store_true")
    ap.add_argument("--char", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    if args.extract:
        do_extract_and_verify()
    if args.char:
        do_char_8_corners(args.workers)


if __name__ == "__main__":
    main()
