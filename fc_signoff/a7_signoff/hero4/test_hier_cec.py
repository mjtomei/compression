import json, re, subprocess, time
from pathlib import Path

def parse_lib_macros(lib_paths):
    """Parse exact cell -> {pin: (dir, width)} from Liberty .lib files (supports pin & bus)."""
    macros = {}
    for lp in lib_paths:
        txt = Path(lp).read_text(errors="ignore")
        # Parse type(...) bus bit_widths
        bus_widths = {}
        for tm in re.finditer(r'type\s*\(\s*"?(\w+)"?\s*\)\s*\{([^}]*)\}', txt, re.S):
            bw = re.search(r'bit_width\s*:\s*(\d+)', tm.group(2))
            if bw: bus_widths[tm.group(1)] = int(bw.group(1))
        # Find each cell (...) { ... }
        for cm in re.finditer(r'\bcell\s*\(\s*"?([A-Za-z0-9_]+)"?\s*\)\s*\{', txt):
            cname = cm.group(1)
            i = cm.end() - 1; depth = 0
            while i < len(txt):
                if txt[i] == "{": depth += 1
                elif txt[i] == "}":
                    depth -= 1
                    if depth == 0:
                        blk = txt[cm.end():i]
                        break
                i += 1
            pins = {}
            def iter_blocks(text, kw):
                for m in re.finditer(rf'\b{kw}\s*\(\s*"?([A-Za-z0-9_\[\]]+)"?\s*\)\s*\{{', text):
                    j = m.end() - 1; dp = 0
                    while j < len(text):
                        if text[j] == "{": dp += 1
                        elif text[j] == "}":
                            dp -= 1
                            if dp == 0:
                                yield m.group(1), text[m.end():j]
                                break
                        j += 1
            for bn, bb in iter_blocks(blk, "bus"):
                bt = re.search(r'bus_type\s*:\s*"?(\w+)"?', bb)
                dr = re.search(r'direction\s*:\s*"?(\w+)"?', bb)
                w = bus_widths.get(bt.group(1), 1) if bt else 1
                d = dr.group(1) if dr else "input"
                if d in ("input", "output", "inout"):
                    pins[bn] = (d, w)
            for pn, pb in iter_blocks(blk, "pin"):
                dr = re.search(r'direction\s*:\s*"?(\w+)"?', pb)
                if not dr: continue
                d = dr.group(1)
                if d not in ("input", "output", "inout"): continue
                mb = re.match(r'^(\w+)\[(\d+)\]$', pn)
                if mb:
                    bn, idx = mb.group(1), int(mb.group(2))
                    prev_d, prev_w = pins.get(bn, (d, 0))
                    pins[bn] = (prev_d, max(prev_w, idx + 1))
                elif pn not in pins:
                    pins[pn] = (d, 1)
            if pins:
                macros[cname] = pins
    return macros

def run_hier_abc_cec(top_name, gold_v, gate_v, macro_libs, wdir):
    t0 = time.time()
    wdir = Path(wdir); wdir.mkdir(parents=True, exist_ok=True)
    ref = Path("/home/mjtomei/eda/fc_signoff/a7_hero4/ref")
    comb_v = ref / "asap7_comb.v"
    cust_v = ref / "v5_custom_cells_behav.v"
    macros = parse_lib_macros(macro_libs)
    # Add ICGx1..6 and DFFHQN/LQN as cut-points too!
    for suf in ("_ASAP7_75t_SL", "_ASAP7_75t_R", "_ASAP7_75t_L"):
        for x in range(1, 7):
            macros[f"ICGx{x}{suf}"] = {"CLK": ("input", 1), "ENA": ("input", 1), "SE": ("input", 1), "GCLK": ("output", 1)}
        for x in (1, 2, 3):
            macros[f"DFFHQNx{x}{suf}"] = {"CLK": ("input", 1), "D": ("input", 1), "QN": ("output", 1)}
            macros[f"DFFLQNx{x}{suf}"] = {"CLK": ("input", 1), "D": ("input", 1), "QN": ("output", 1)}
            macros[f"DFFASRHQNx{x}{suf}"] = {"CLK": ("input", 1), "D": ("input", 1), "RESETN": ("input", 1), "SETN": ("input", 1), "QN": ("output", 1)}
    macros["TCFF_1F_QUAD_CUST"] = {"CLK": ("input", 1), "D0": ("input", 1), "D1": ("input", 1), "D2": ("input", 1), "D3": ("input", 1), "Q0": ("output", 1), "Q1": ("output", 1), "Q2": ("output", 1), "Q3": ("output", 1)}

    # Use Yosys to flatten sub-modules (e.g. pc_codec_lane_arbiter), keep macros as blackboxes,
    # then emit clean flat Verilog and cut every blackbox instance into matched PIs/POs!
    bb_lines = []
    for cname, pins in sorted(macros.items()):
        pdecls = []
        for pn, (dr, w) in sorted(pins.items()):
            rng = f"[{w-1}:0] " if w > 1 else ""
            pdecls.append(f"{dr} {rng}{pn}")
        bb_lines.append(f"(* blackbox *) module {cname} ({', '.join(pdecls)}); endmodule")
    bb_v = wdir / "macros_bb.v"
    bb_v.write_text("\n".join(bb_lines) + "\n")

    cust_comb = wdir / "cust_comb.v"
    cust_comb.write_text(re.sub(r"module\s+TCFF_1F_QUAD_CUST\b.*?endmodule", "", cust_v.read_text(), flags=re.S))

    for tag, vf in [("gold", gold_v), ("gate", gate_v)]:
        ys = wdir / f"{tag}_prep.ys"
        ys.write_text(f"""
read_verilog -lib {bb_v}
read_verilog {comb_v}
read_verilog {cust_comb}
read_verilog {vf}
hierarchy -check -top {top_name}
proc; flatten; opt_expr; opt_clean -purge
write_verilog -noattr {wdir}/{tag}_flat.v
""")
        p = subprocess.run(["yosys", "-q", "-l", str(wdir / f"{tag}_prep.log"), "-s", str(ys)], capture_output=True, text=True, timeout=300)
        assert p.returncode == 0, f"Yosys prep failed for {tag}: {(p.stderr or p.stdout)[-400:]}"

        # Now cut all macro instances in flat.v into top-level PIs/POs!
        ftxt = (wdir / f"{tag}_flat.v").read_text()
        m_hdr = re.search(rf'(module\s+{re.escape(top_name)}\s*\()(.*?)(\)\s*;)', ftxt, re.S)
        assert m_hdr
        cut_names = set(macros.keys())
        inst_re = re.compile(r'^\s*([A-Za-z_][A-Za-z0-9_]*)\s+(\\\S+|\S+)\s*\(([^;]*?)\)\s*;', re.M | re.S)
        pin_re = re.compile(r'\.(\w+)\s*\(\s*([^)]*?)\s*\)')
        extra_ports, extra_decls = [], []
        def clean_inst(n):
            n = n.strip()
            if n.startswith("\\"): n = n[1:]
            return re.sub(r'[^A-Za-z0-9_]', '_', n)
        def fmt_net(n):
            n = n.strip()
            return (n + " ") if n.startswith("\\") else n
        def repl(m):
            ct = m.group(1)
            if ct not in cut_names: return m.group(0)
            ci = clean_inst(m.group(2))
            pconns = {k: fmt_net(v) for k, v in pin_re.findall(m.group(3))}
            lines = []
            for pn, (dr, w) in sorted(macros[ct].items()):
                if pn not in pconns or not pconns[pn]: continue
                net = pconns[pn]
                kp = f"KP_{ci}_{pn}"
                rng = f"[{w-1}:0] " if w > 1 else ""
                extra_ports.append(kp)
                if dr == "output":
                    # Macro output becomes a PI driving the net!
                    extra_decls.append(f"  input {rng}{kp};")
                    lines.append(f"  assign {net} = {kp};")
                else:
                    # Macro input becomes a PO observing the net!
                    extra_decls.append(f"  output {rng}{kp};")
                    lines.append(f"  assign {kp} = {net};")
            return "\n".join(lines)
        body_new = inst_re.sub(repl, ftxt[m_hdr.end():])
        new_v = ftxt[:m_hdr.start(2)] + m_hdr.group(2) + ", " + ", ".join(extra_ports) + m_hdr.group(3) + "\n" + "\n".join(extra_decls) + "\n" + body_new
        (wdir / f"{tag}_cut.v").write_text(new_v)

        ys2 = wdir / f"{tag}_blif.ys"
        ys2.write_text(f"""
read_verilog {wdir}/{tag}_cut.v
hierarchy -check -top {top_name}
opt_expr; opt_clean -purge
techmap; aigmap
write_blif {wdir}/{tag}_cut.blif
""")
        p2 = subprocess.run(["yosys", "-q", "-l", str(wdir / f"{tag}_blif.log"), "-s", str(ys2)], capture_output=True, text=True, timeout=300)
        assert p2.returncode == 0, f"Yosys blif failed for {tag}: {(p2.stderr or p2.stdout)[-400:]}"

    p_cec = subprocess.run(
        ["yosys-abc", "-c", f"read_blif {wdir}/gold_cut.blif; print_stats; cec -v {wdir}/gold_cut.blif {wdir}/gate_cut.blif"],
        capture_output=True, text=True, timeout=180
    )
    log = p_cec.stdout + "\n" + p_cec.stderr
    (wdir / "abc_cec.log").write_text(log)
    ok = ("Networks are equivalent" in log)
    mio = re.search(r"i/o\s*=\s*(\d+)\s*/\s*(\d+)", log)
    mtm = re.search(r"Time\s*=\s*([0-9.]+)\s*sec", log)
    print(f"[HIER_ABC_CEC {'PROVEN_EQUIV' if ok else 'FAIL'}] {top_name} | i/o={mio.group(1) if mio else 0}/{mio.group(2) if mio else 0} | cec_s={mtm.group(1) if mtm else '?'} | wall={time.time()-t0:.2f}s")
    if not ok:
        print(log[-600:])

if __name__ == "__main__":
    import glob
    S = "/home/mjtomei/eda/fc_signoff/a7_hero4/smoke_u0_lane"
    libs = [f"{S}/u0_k2_1l_lane_tile_8t_icg_macros_070v.lib"] + sorted(glob.glob("/home/mjtomei/eda/fc_signoff/sram/hbm_pareto_srams*/*/*070*.lib")) + sorted(glob.glob("/home/mjtomei/eda/fc_signoff/sram/hbm_pareto_srams*/*/*TT*.lib"))
    run_hier_abc_cec(
        "u0_k2_1l_lane_tile_8t_icg",
        f"{S}/u0_k2_1l_lane_tile_8t_icg/u0_k2_1l_lane_tile_8t_icg_rtl.v",
        f"{S}/u0_k2_1l_lane_tile_8t_icg/u0_k2_1l_lane_tile_8t_icg_routed.v",
        libs,
        f"{S}/lec_cec"
    )
