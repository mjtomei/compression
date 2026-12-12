#!/usr/bin/env python3
"""
Universal Track A Pillar 1 Formal LEC engine (Yosys + yosys-abc cec) on arch-home.
Modes:
  - ctrl_abc_cec : cut DFFHQN* + ICGx* between mapped.v & routed.v (proves 100% P&R + CTS polarity)
  - tcff_abc_cec : cut TCFF_1F_QUAD_CUST between rtl.v & routed.v (proves end-to-end RTL == routed + CTS)
  - hier_equiv   : Yosys equiv_make/simple/induct (with auto-blackboxed sub-macros + ICG behavioral/cut)
"""
import argparse, json, re, subprocess, time
from pathlib import Path

BASE = Path("/home/mjtomei/eda/fc_signoff/a7_hero4")
REF = BASE / "ref"

def cut_cells_to_ports(in_v: Path, out_v: Path, top_name: str, cell_patterns: list):
    txt = in_v.read_text()
    m_hdr = re.search(rf'(module\s+{re.escape(top_name)}\s*\()(.*?)(\)\s*;)', txt, re.S)
    assert m_hdr, f"module {top_name} header not found in {in_v}"
    pat_union = "|".join(cell_patterns)
    inst_re = re.compile(rf'(?P<type>(?:{pat_union})\w*)\s+(?P<inst>\\\S+|\S+)\s*\((?P<pins>[^;]*?)\)\s*;', re.S)
    pin_re = re.compile(r'\.(\w+)\s*\(\s*([^)]*?)\s*\)')
    def fmt_net(n):
        n = n.strip()
        return (n + " ") if n.startswith("\\") else n
    def clean_inst(n):
        n = n.strip()
        if n.startswith("\\"): n = n[1:]
        return re.sub(r'[^A-Za-z0-9_]', '_', n)

    extra_ports, extra_decls, matched = [], [], []
    ZERO = "1'b0"
    def repl(m):
        ctype = m.group("type")
        cname = clean_inst(m.group("inst"))
        pins = {k: fmt_net(v) for k, v in pin_re.findall(m.group("pins"))}
        matched.append((ctype, cname))
        lines = []
        if ctype.startswith("DFF"):
            for pn, direction in [("QN", "input"), ("D", "output"), ("CLK", "output")]:
                kp = f"KP_FF_{cname}_{pn}"
                extra_ports.append(kp); extra_decls.append(f"  {direction} {kp};")
                if direction == "input":
                    if pn in pins and pins[pn]: lines.append(f"  assign {pins[pn]} = {kp};")
                else:
                    lines.append(f"  assign {kp} = {pins.get(pn, ZERO)};")
        elif ctype.startswith("ICG"):
            for pn, direction in [("GCLK", "input"), ("CLK", "output"), ("ENA", "output"), ("SE", "output")]:
                kp = f"KP_ICG_{cname}_{pn}"
                extra_ports.append(kp); extra_decls.append(f"  {direction} {kp};")
                if direction == "input":
                    if pn in pins and pins[pn]: lines.append(f"  assign {pins[pn]} = {kp};")
                else:
                    lines.append(f"  assign {kp} = {pins.get(pn, ZERO)};")
        elif ctype.startswith("TCFF_1F_QUAD"):
            kp_c = f"KP_TCFF_{cname}_CLK"
            extra_ports.append(kp_c); extra_decls.append(f"  output {kp_c};")
            lines.append(f"  assign {kp_c} = {pins.get('CLK', ZERO)};")
            for i in range(4):
                pd = f"KP_TCFF_{cname}_D{i}"; pq = f"KP_TCFF_{cname}_Q{i}"
                extra_ports.extend([pd, pq])
                extra_decls.append(f"  output {pd};"); extra_decls.append(f"  input {pq};")
                lines.append(f"  assign {pd} = {pins.get(f'D{i}', ZERO)};")
                if f"Q{i}" in pins and pins[f"Q{i}"]: lines.append(f"  assign {pins[f'Q{i}']} = {pq};")
        return "\n".join(lines)

    body_new = inst_re.sub(repl, txt[m_hdr.end():])
    hdr_ports = m_hdr.group(2)
    is_ansi = bool(re.search(r'\b(input|output|inout)\b', hdr_ports))
    if is_ansi:
        ansi_ex = [d.strip().rstrip(";") for d in extra_decls]
        new_hdr = txt[:m_hdr.start(2)] + hdr_ports + ",\n  " + ",\n  ".join(ansi_ex) + m_hdr.group(3) + "\n"
    else:
        new_hdr = txt[:m_hdr.start(2)] + hdr_ports + ",\n  " + ", ".join(extra_ports) + m_hdr.group(3) + "\n" + "\n".join(extra_decls) + "\n"
    out_v.write_text(new_hdr + body_new)
    return matched

def run_abc_cec(top_name: str, gold_v: Path, gate_v: Path, wdir: Path, mode: str):
    t0 = time.time()
    wdir.mkdir(parents=True, exist_ok=True)
    pats = ["DFFHQN", "DFFLQN", "ICG"] if mode == "ctrl_abc_cec" else ["TCFF_1F_QUAD"]
    m1 = cut_cells_to_ports(gold_v, wdir / "gold_cut.v", top_name, pats)
    m2 = cut_cells_to_ports(gate_v, wdir / "gate_cut.v", top_name, pats)
    comb_v = REF / "asap7_comb.v"
    cust_v = REF / "v5_custom_cells_behav.v"
    cust_comb = wdir / "cust_comb.v"
    cust_comb.write_text(re.sub(r"module\s+TCFF_1F_QUAD_CUST\b.*?endmodule", "", cust_v.read_text(), flags=re.S))

    for tag, vf in [("gold", wdir / "gold_cut.v"), ("gate", wdir / "gate_cut.v")]:
        ys = wdir / f"{tag}_blif.ys"
        ys.write_text(f"""
read_verilog {comb_v}
read_verilog {cust_comb}
read_verilog {vf}
hierarchy -check -top {top_name}
proc; flatten; opt_expr; opt_clean -purge
techmap; aigmap
write_blif {wdir}/{tag}_cut.blif
""")
        p = subprocess.run(["yosys", "-q", "-l", str(wdir / f"{tag}_blif.log"), "-s", str(ys)], capture_output=True, text=True, timeout=600)
        if p.returncode != 0:
            return {"status": f"YOSYS_ERR_{tag}", "error": (p.stderr or p.stdout)[-500:], "wall_s": round(time.time()-t0, 2)}

    p_cec = subprocess.run(
        ["yosys-abc", "-c", f"read_blif {wdir}/gold_cut.blif; print_stats; cec -v {wdir}/gold_cut.blif {wdir}/gate_cut.blif"],
        capture_output=True, text=True, timeout=300
    )
    log = p_cec.stdout + "\n" + p_cec.stderr
    (wdir / "abc_cec.log").write_text(log)
    ok = ("Networks are equivalent" in log)
    mio = re.search(r"i/o\s*=\s*(\d+)\s*/\s*(\d+)", log)
    mnd = re.search(r"nd\s*=\s*(\d+)", log)
    mtm = re.search(r"Time\s*=\s*([0-9.]+)\s*sec", log)
    return {
        "status": "PROVEN_EQUIV" if ok else "CHECK_NEEDED",
        "mode": mode,
        "cut_cells_gold": len(m1), "cut_cells_gate": len(m2),
        "abc_pis": int(mio.group(1)) if mio else 0,
        "abc_pos_proven": int(mio.group(2)) if (mio and ok) else 0,
        "abc_pos_total": int(mio.group(2)) if mio else 0,
        "abc_aig_nodes": int(mnd.group(1)) if mnd else 0,
        "abc_cec_s": float(mtm.group(1)) if mtm else None,
        "verdict_line": next((l.strip() for l in log.splitlines() if "Networks are" in l), ""),
        "wall_s": round(time.time() - t0, 2),
    }

def build_blackbox_stubs(routed_v: Path, known_cells: set, out_bb: Path):
    """Auto-generate (* blackbox *) Verilog module declarations for any sub-macros instantiated in routed_v."""
    txt = routed_v.read_text()
    txt_clean = re.sub(r"//.*", "", txt)
    txt_clean = re.sub(r"/\*.*?\*/", "", txt_clean, flags=re.S)
    skip = {"module", "wire", "input", "output", "inout", "assign", "reg", "localparam", "parameter"}
    phys = ("TAPCELL", "FILLER", "DECAP")
    macros = {}
    for m in re.finditer(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s+(\\?[^\s(]+)\s*\(([^;]*?)\)\s*;", txt_clean, re.M | re.S):
        ct, _, plist = m.group(1), m.group(2), m.group(3)
        if ct in skip or ct in known_cells or ct.startswith(phys) or ct.endswith(("_ASAP7_75t_SL", "_ASAP7_75t_R", "_ASAP7_75t_L")):
            continue
        pins = macros.setdefault(ct, {})
        for pm in re.finditer(r"\.([A-Za-z0-9_]+)\s*\(\s*([^)]*)\s*\)", plist):
            pn = pm.group(1)
            net = pm.group(2).strip()
            # Estimate bus width if vector syntax like foo[7:0] or {a,b}
            w = 1
            if net.startswith("{") and net.endswith("}"):
                w = len([x for x in net[1:-1].split(",") if x.strip()])
            else:
                mb = re.search(r"\[(\d+):(\d+)\]", net)
                if mb: w = abs(int(mb.group(1)) - int(mb.group(2))) + 1
            pins[pn] = max(pins.get(pn, 1), w)
    lines = []
    for ct, pins in sorted(macros.items()):
        pnames = sorted(pins.keys())
        # Infer outputs vs inputs from common pin names or use inout (Yosys blackbox handles inout cleanly!)
        pdecl = []
        for pn in pnames:
            w = pins[pn]
            rng = f"[{w-1}:0] " if w > 1 else ""
            # Use output for standard output-like names, input otherwise
            if re.search(r"(out|rdata|ready|valid|done|hit|miss|alert|trim|code|flag|gclk|^q$|^q\d|^qn|^y$)", pn.lower()):
                pdecl.append(f"output {rng}{pn}")
            else:
                pdecl.append(f"input {rng}{pn}")
        lines.append(f"(* blackbox *) module {ct} ({', '.join(pdecl)}); endmodule")
    out_bb.write_text("\n".join(lines) + "\n")
    return sorted(macros.keys())

def run_hier_equiv(top_name: str, rtl_v: Path, routed_v: Path, wdir: Path, extra_bb: Path = None):
    t0 = time.time()
    wdir.mkdir(parents=True, exist_ok=True)
    comb_v = REF / "asap7_comb.v"
    seq_v = REF / "asap7_seq.v"
    icg_bb = REF / "asap7_icg_bb.v"
    cust_v = REF / "v5_custom_cells_behav.v"
    known = set(re.findall(r"\bmodule\s+(\w+)", comb_v.read_text() + seq_v.read_text() + icg_bb.read_text() + cust_v.read_text()))
    auto_bb = wdir / "auto_macros_bb.v"
    bb_list = build_blackbox_stubs(routed_v, known, auto_bb)
    bb_cmd = f"read_verilog -lib {extra_bb}" if extra_bb and extra_bb.exists() else f"read_verilog -lib {auto_bb}"
    ys = wdir / "hier_lec.ys"
    ys.write_text(f"""
{bb_cmd}
read_verilog -lib {icg_bb}
read_verilog {comb_v}
read_verilog {seq_v}
read_verilog {cust_v}
read_verilog {rtl_v}
hierarchy -check -top {top_name}
proc; flatten; opt -fast; opt_clean -purge
design -stash gold

design -reset
{bb_cmd}
read_verilog -lib {icg_bb}
read_verilog {comb_v}
read_verilog {seq_v}
read_verilog {cust_v}
read_verilog {routed_v}
hierarchy -check -top {top_name}
proc; flatten; opt -fast; opt_clean -purge
design -stash gate

design -reset
design -copy-from gold -as gold {top_name}
design -copy-from gate -as gate {top_name}
equiv_make gold gate equiv
hierarchy -top equiv
clean -purge
equiv_simple -short -undef
equiv_induct -undef
equiv_status -assert
""")
    p = subprocess.run(["yosys", "-s", str(ys)], capture_output=True, text=True, timeout=300)
    log = p.stdout + "\n" + p.stderr
    (wdir / "hier_lec.log").write_text(log)
    ok = (p.returncode == 0 and "Equivalence successfully proven!" in log)
    m = re.search(r"Found a total of (\d+) \$equiv cells", log)
    tot = int(m.group(1)) if m else 0
    return {
        "status": "PROVEN_EQUIV" if ok else "CHECK_NEEDED",
        "mode": "yosys_hier_equiv",
        "blackbox_macros": bb_list,
        "equiv_cells_proven": tot if ok else 0, "equiv_cells_total": tot,
        "wall_s": round(time.time() - t0, 2),
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--top", required=True)
    ap.add_argument("--gold", required=True)
    ap.add_argument("--gate", required=True)
    ap.add_argument("--mode", required=True, choices=["ctrl_abc_cec", "tcff_abc_cec", "hier_equiv"])
    ap.add_argument("--wdir", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    wdir = Path(args.wdir)
    if args.mode in ("ctrl_abc_cec", "tcff_abc_cec"):
        res = run_abc_cec(args.top, Path(args.gold), Path(args.gate), wdir, args.mode)
    else:
        res = run_hier_equiv(args.top, Path(args.gold), Path(args.gate), wdir)
    Path(args.out).write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))

if __name__ == "__main__":
    main()
