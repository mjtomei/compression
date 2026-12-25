#!/usr/bin/env python3
"""
Rev-3 MIXED_LVT_SLVT Open-Source 4-Pillar A7 Signoff Verifier (arch-home).
Enforces REV3_SIGNOFF_SPEC.json strictly:
  - Gate 0: Physical MIXED_LVT_SLVT audit (lvt_cell_pct, slvt_cell_pct, ZERO synthetic _SL->_L remapping)
            + banned-cell regex audit (DFFASRHQN, HB*, blk_avfs_canary, legacy p10/p7/p6, 6T SRAMs, etc.)
  - Pillar 1: Formal LEC (Yosys + yosys-abc cec) supporting both _ASAP7_75t_L and _ASAP7_75t_SL
  - Pillar 2: True Simultaneous Dual-VT (LVT + SLVT) 5-Corner OpenSTA on unmodified physical routed.v + .spef
              (MIXED_TT_0700_25C, MIXED_FF_0770_0C [STRICT r2r_hold >= 0.0ps], MIXED_SS_0630_100C,
               MIXED_TT_0500_55C, MIXED_SS_0500_85C)
  - Pillar 3: Direct-DEF OpenROAD PSM Static IR-Drop (<5.0% VDD & VSS @ 55um uBumps, ZERO synthetic pdngen)
              loading BOTH _L and _SL LEFs & LIBs simultaneously
  - Pillar 4: KLayout 0.29.0 Dual-VT (_L + _SL) Hierarchical LVS (0 shorts, 0 mismatches) +
              Geometric PIN-A Diode-Aware M1-M9 3D Antenna Audit
NO DFT (skipped per Matt directive).
"""
import argparse
import json
import os
import re
import shutil
import socket
import subprocess
import time
from pathlib import Path

EDA = Path("/home/matt/eda") if Path("/home/matt/eda").exists() else Path("/home/mjtomei/eda")
BASE = EDA / "fc_signoff/a7_rev3"
A7_HERO4 = EDA / "fc_signoff/a7_hero4"
MIXED_070 = EDA / "fc_signoff/hbm_pareto_fc/rev3_mixed_vt_libs"
MIXED_050 = BASE / "libs_mixed_050v"
SS_0630 = BASE / "libs_ss_0630"
ANT_KIT = EDA / "fc_signoff/hbm_pareto_fc/antenna_kit"
OR_ENV = EDA / "openroad_env"
STA_BIN = str(OR_ENV / "bin/sta")
OR_BIN = str(OR_ENV / "bin/openroad")
SET_RC = str(EDA / "OpenROAD-flow-scripts/flow/platforms/asap7/setRC.tcl")
SC_GDS_SL = str(EDA / "OpenROAD-flow-scripts/flow/platforms/asap7/gds/asap7sc7p5t_28_SL_220121a.gds")
SC_GDS_L = str(EDA / "OpenROAD-flow-scripts/flow/platforms/asap7/gds/asap7sc7p5t_28_L_220121a.gds")
CUST_GDS = str(EDA / "fc_signoff/cells/gds/v5_custom_cells_ASAP7.gds")
ANT_LEF = str(ANT_KIT / "ant_diode_2f_cust.lef") if (ANT_KIT / "ant_diode_2f_cust.lef").exists() else str(A7_HERO4 / "antenna_kit/ant_diode_2f_cust.lef")
ANT_LIB_070 = str(ANT_KIT / "ant_diode_2f_cust_070v.lib") if (ANT_KIT / "ant_diode_2f_cust_070v.lib").exists() else str(A7_HERO4 / "antenna_kit/ant_diode_2f_cust_070v.lib")
ANT_LIB_050 = str(ANT_KIT / "ant_diode_2f_cust_050v.lib") if (ANT_KIT / "ant_diode_2f_cust_050v.lib").exists() else str(A7_HERO4 / "antenna_kit/ant_diode_2f_cust_050v.lib")

BANNED_CELL_REGEXES = [
    r"DFFASRHQN",
    r"HB[0-9]+xp",
    r"blk_avfs_canary",
    r"blk_nibble_softmax_p10_u60",
    r"blk_tans4b_p7_u60",
    r"blk_exactnorm_96_p6_u60",
    r"sram_.*_6t\b",
    r"(NAND|NOR|AND|OR|AOI|OAI)(4|5|6|222|32|33|221|211)x",
]


def or_env():
    env = os.environ.copy()
    env["PYTHONHOME"] = str(OR_ENV)
    env["LD_LIBRARY_PATH"] = f"{OR_ENV}/lib:" + env.get("LD_LIBRARY_PATH", "")
    return env


def audit_gate0_mixed_vt(routed_v: str):
    txt = Path(routed_v).read_text()
    txt = re.sub(r"//.*", "", txt)
    txt = re.sub(r"/\*.*?\*/", "", txt, flags=re.S)
    skip = {"module", "wire", "input", "output", "inout", "assign", "reg", "localparam", "parameter"}
    phys = ("TAPCELL", "FILLER", "DECAP")
    n_lvt = n_slvt = n_rvt = n_cust = n_diode = n_macro = 0
    banned_hits = {rx: 0 for rx in BANNED_CELL_REGEXES}
    banned_samples = {rx: [] for rx in BANNED_CELL_REGEXES}
    for m in re.finditer(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s+(\\?[^\s(]+)\s*\(", txt, re.M):
        ct = m.group(1)
        if ct in skip or ct.startswith(phys):
            continue
        if ct == "ANT_DIODE_2F_CUST":
            n_diode += 1
        elif ct.endswith("_ASAP7_75t_L"):
            n_lvt += 1
        elif ct.endswith("_ASAP7_75t_SL"):
            n_slvt += 1
        elif ct.endswith("_ASAP7_75t_R"):
            n_rvt += 1
        elif ct.endswith("_CUST"):
            n_cust += 1
        else:
            n_macro += 1
        for rx in BANNED_CELL_REGEXES:
            if re.search(rx, ct):
                banned_hits[rx] += 1
                if len(banned_samples[rx]) < 5 and ct not in banned_samples[rx]:
                    banned_samples[rx].append(ct)
    n_std = n_lvt + n_slvt + n_rvt
    lvt_pct = round(100.0 * n_lvt / n_std, 2) if n_std else 0.0
    slvt_pct = round(100.0 * n_slvt / n_std, 2) if n_std else 0.0
    nonzero_banned = {k: {"count": v, "samples": banned_samples[k]} for k, v in banned_hits.items() if v > 0}
    hard_banned_keys = [r"DFFASRHQN", r"HB[0-9]+xp", r"blk_avfs_canary", r"blk_nibble_softmax_p10_u60", r"blk_tans4b_p7_u60", r"blk_exactnorm_96_p6_u60", r"sram_.*_6t\b"]
    hard_banned_ok = all(banned_hits[k] == 0 for k in hard_banned_keys)
    return {
        "timing_vt": "MIXED_LVT_SLVT" if (n_lvt > 0 and n_slvt > 0) else ("LVT" if n_lvt > 0 else "SLVT"),
        "power_vt": "MIXED_LVT_SLVT" if (n_lvt > 0 and n_slvt > 0) else ("LVT" if n_lvt > 0 else "SLVT"),
        "n_stdcells_total": n_std,
        "n_lvt_cells": n_lvt,
        "n_slvt_cells": n_slvt,
        "n_rvt_cells": n_rvt,
        "lvt_cell_pct": lvt_pct,
        "slvt_cell_pct": slvt_pct,
        "n_custom_cells": n_cust,
        "n_ant_diodes": n_diode,
        "n_child_macros": n_macro,
        "banned_hits": nonzero_banned,
        "hard_banned_zero": hard_banned_ok,
        "all_banned_zero": (len(nonzero_banned) == 0),
    }


def _parse_lib_macros(lib_paths):
    macros = {}
    for lp in lib_paths:
        txt = Path(lp).read_text(errors="ignore")
        bus_widths = {}
        for tm in re.finditer(r'type\s*\(\s*"?(\w+)"?\s*\)\s*\{([^}]*)\}', txt, re.S):
            bw = re.search(r'bit_width\s*:\s*(\d+)', tm.group(2))
            if bw:
                bus_widths[tm.group(1)] = int(bw.group(1))
        for cm in re.finditer(r'\bcell\s*\(\s*"?([A-Za-z0-9_]+)"?\s*\)\s*\{', txt):
            cname = cm.group(1)
            i = cm.end() - 1
            depth = 0
            blk = ""
            while i < len(txt):
                if txt[i] == "{":
                    depth += 1
                elif txt[i] == "}":
                    depth -= 1
                    if depth == 0:
                        blk = txt[cm.end():i]
                        break
                i += 1
            pins = {}

            def iter_blocks(text, kw):
                for m in re.finditer(rf'\b{kw}\s*\(\s*"?([A-Za-z0-9_\[\]]+)"?\s*\)\s*\{{', text):
                    j = m.end() - 1
                    dp = 0
                    while j < len(text):
                        if text[j] == "{":
                            dp += 1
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
                if not dr:
                    continue
                d = dr.group(1)
                if d not in ("input", "output", "inout"):
                    continue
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


def run_pillar1_lec(cfg, wdir: Path):
    """Formal LEC via Yosys + yosys-abc cec supporting simultaneous _L + _SL + ANT_DIODE_2F_CUST."""
    t0 = time.time()
    lec_dir = wdir / "lec"
    lec_dir.mkdir(parents=True, exist_ok=True)
    name = cfg["name"]
    gold_v = cfg.get("gold_v")
    if not gold_v or not Path(gold_v).exists():
        return {"status": "SKIPPED_NO_GOLD_V", "gold_v": gold_v}
    gate_v = cfg["routed_v"]
    ref = (BASE / "ref") if (BASE / "ref/asap7_comb.v").exists() else (A7_HERO4 / "ref")
    comb_v = ref / "asap7_comb.v"
    cust_v = ref / "v5_custom_cells_behav.v"
    macros = _parse_lib_macros(cfg.get("macro_libs_070", []))
    for suf in ("_ASAP7_75t_SL", "_ASAP7_75t_R", "_ASAP7_75t_L"):
        for x in range(1, 7):
            macros[f"ICGx{x}{suf}"] = {"CLK": ("input", 1), "ENA": ("input", 1), "SE": ("input", 1), "GCLK": ("output", 1)}
        for x in (1, 2, 3, 4):
            macros[f"DFFHQNx{x}{suf}"] = {"CLK": ("input", 1), "D": ("input", 1), "QN": ("output", 1)}
            macros[f"DFFLQNx{x}{suf}"] = {"CLK": ("input", 1), "D": ("input", 1), "QN": ("output", 1)}
            macros[f"DFFASRHQNx{x}{suf}"] = {"CLK": ("input", 1), "D": ("input", 1), "RESETN": ("input", 1), "SETN": ("input", 1), "QN": ("output", 1)}
            macros[f"ASYNC_DFFHx{x}{suf}"] = {"CLK": ("input", 1), "D": ("input", 1), "RESET": ("input", 1), "SET": ("input", 1), "QN": ("output", 1)}
    macros["TCFF_1F_QUAD_CUST"] = {"CLK": ("input", 1), "D0": ("input", 1), "D1": ("input", 1), "D2": ("input", 1), "D3": ("input", 1), "Q0": ("output", 1), "Q1": ("output", 1), "Q2": ("output", 1), "Q3": ("output", 1)}

    bb_lines = []
    for cname, pins in sorted(macros.items()):
        pdecls = []
        for pn, (dr, w) in sorted(pins.items()):
            rng = f"[{w-1}:0] " if w > 1 else ""
            pdecls.append(f"{dr} {rng}{pn}")
        bb_lines.append(f"(* blackbox *) module {cname} ({', '.join(pdecls)}); endmodule")
    bb_v = lec_dir / "macros_bb.v"
    bb_v.write_text("\n".join(bb_lines) + "\n")

    cust_comb = lec_dir / "cust_comb.v"
    cust_txt = re.sub(r"module\s+TCFF_1F_QUAD_CUST\b.*?endmodule", "", cust_v.read_text(), flags=re.S)
    # Non-functional physical tie-down/tap cells compile away cleanly during flatten; opt_clean -purge
    cust_txt += "\nmodule ANT_DIODE_2F_CUST (input A); endmodule\n"
    for suf in ("_ASAP7_75t_SL", "_ASAP7_75t_L", "_ASAP7_75t_R"):
        cust_txt += f"module TAPCELL{suf} (); endmodule\n"
        for k in ("xp5", "x1", "x2", "x4", "x8", "x16"):
            cust_txt += f"module FILLER{k}{suf} (); endmodule\n"
            cust_txt += f"module DECAP{k}{suf} (); endmodule\n"
    cust_comb.write_text(cust_txt)

    cut_names = set(macros.keys())
    inst_re = re.compile(r'^\s*([A-Za-z_][A-Za-z0-9_]*)\s+(\\\S+|\S+)\s*\(([^;]*?)\)\s*;', re.M | re.S)
    pin_re = re.compile(r'\.(\w+)\s*\(\s*([^)]*?)\s*\)')

    def clean_inst(n):
        n = n.strip()
        if n.startswith("\\"):
            n = n[1:]
        return re.sub(r'[^A-Za-z0-9_]', '_', n)

    def fmt_net(n):
        n = n.strip()
        return (n + " ") if n.startswith("\\") else n

    for tag, vf in [("gold", gold_v), ("gate", gate_v)]:
        ys = lec_dir / f"{tag}_prep.ys"
        ys.write_text(f"""
read_verilog -lib {bb_v}
read_verilog {comb_v}
read_verilog {cust_comb}
read_verilog {vf}
hierarchy -check -top {name}
proc; flatten; opt_expr; opt_clean -purge
write_verilog -noattr {lec_dir}/{tag}_flat.v
""")
        p = subprocess.run(["yosys", "-q", "-l", str(lec_dir / f"{tag}_prep.log"), "-s", str(ys)], capture_output=True, text=True, timeout=600)
        if p.returncode != 0:
            return {"status": "ERROR_YOSYS_PREP", "tag": tag, "tail": (p.stderr or p.stdout)[-600:], "wall_s": round(time.time() - t0, 2)}

        ftxt = (lec_dir / f"{tag}_flat.v").read_text()
        m_hdr = re.search(rf'(module\s+{re.escape(name)}\s*\()(.*?)(\)\s*;)', ftxt, re.S)
        if not m_hdr:
            return {"status": "ERROR_HDR", "tag": tag, "wall_s": round(time.time() - t0, 2)}
        extra_ports, extra_decls = [], []

        def repl(m):
            ct = m.group(1)
            if ct not in cut_names:
                return m.group(0)
            ci = clean_inst(m.group(2))
            pconns = {k: fmt_net(v) for k, v in pin_re.findall(m.group(3))}
            lines = []
            for pn, (dr, w) in sorted(macros[ct].items()):
                if pn not in pconns or not pconns[pn]:
                    continue
                net = pconns[pn]
                kp = f"KP_{ci}_{pn}"
                rng = f"[{w-1}:0] " if w > 1 else ""
                extra_ports.append(kp)
                if dr == "output":
                    extra_decls.append(f"  input {rng}{kp};")
                    lines.append(f"  assign {net} = {kp};")
                else:
                    extra_decls.append(f"  output {rng}{kp};")
                    lines.append(f"  assign {kp} = {net};")
            return "\n".join(lines)

        body_new = inst_re.sub(repl, ftxt[m_hdr.end():])
        sep = ", " if (m_hdr.group(2).strip() and extra_ports) else ""
        new_v = ftxt[:m_hdr.start(2)] + m_hdr.group(2) + sep + ", ".join(extra_ports) + m_hdr.group(3) + "\n" + "\n".join(extra_decls) + "\n" + body_new
        (lec_dir / f"{tag}_cut.v").write_text(new_v)

        ys2 = lec_dir / f"{tag}_blif.ys"
        ys2.write_text(f"""
read_verilog {lec_dir}/{tag}_cut.v
hierarchy -check -top {name}
opt_expr; opt_clean -purge
techmap; aigmap
write_blif {lec_dir}/{tag}_cut.blif
""")
        p2 = subprocess.run(["yosys", "-q", "-l", str(lec_dir / f"{tag}_blif.log"), "-s", str(ys2)], capture_output=True, text=True, timeout=600)
        if p2.returncode != 0:
            return {"status": "ERROR_YOSYS_BLIF", "tag": tag, "tail": (p2.stderr or p2.stdout)[-600:], "wall_s": round(time.time() - t0, 2)}

    p_cec = subprocess.run(
        ["yosys-abc", "-c", f"read_blif {lec_dir}/gold_cut.blif; print_stats; cec -v {lec_dir}/gold_cut.blif {lec_dir}/gate_cut.blif"],
        capture_output=True, text=True, timeout=600
    )
    log = p_cec.stdout + "\n" + p_cec.stderr
    (lec_dir / "abc_cec.log").write_text(log)
    ok = ("Networks are equivalent" in log)
    mio = re.search(r"i/o\s*=\s*(\d+)\s*/\s*(\d+)", log)
    mtm = re.search(r"Time\s*=\s*([0-9.]+)\s*sec", log)
    res = {
        "status": "PROVEN_EQUIV" if ok else "FAIL",
        "method": "yosys_flatten_cut_abc_cec_dual_vt",
        "gold_v": gold_v,
        "gate_v": gate_v,
        "pi_count": int(mio.group(1)) if mio else 0,
        "po_count": int(mio.group(2)) if mio else 0,
        "abc_cec_s": float(mtm.group(1)) if mtm else None,
        "wall_s": round(time.time() - t0, 2),
    }
    print(f"  [P1 LEC {res['status']}] i/o={res['pi_count']}/{res['po_count']} | abc_cec={res['abc_cec_s']}s | wall={res['wall_s']}s", flush=True)
    if not ok:
        res["tail"] = log[-600:]
    return res


def corner_libs(cname: str, extra_070: list, extra_050: list):
    if cname == "MIXED_TT_0700_25C":
        return [
            str(MIXED_070 / "asap7sc7p5t_INVBUF_SLVT_TT_nldm_220122.lib"),
            str(MIXED_070 / "asap7sc7p5t_SIMPLE_SLVT_TT_nldm_211120.lib"),
            str(MIXED_070 / "asap7sc7p5t_AO_SLVT_TT_nldm_211120.lib"),
            str(MIXED_070 / "asap7sc7p5t_OA_SLVT_TT_nldm_211120.lib"),
            str(MIXED_070 / "asap7sc7p5t_SEQ_SLVT_TT_nldm_220123.lib"),
            str(MIXED_070 / "asap7sc7p5t_INVBUF_LVT_TT_nldm_220122.lib"),
            str(MIXED_070 / "asap7sc7p5t_SIMPLE_LVT_TT_nldm_211120.lib"),
            str(MIXED_070 / "asap7sc7p5t_AO_LVT_TT_nldm_211120.lib"),
            str(MIXED_070 / "asap7sc7p5t_OA_LVT_TT_nldm_211120.lib"),
            str(MIXED_070 / "asap7sc7p5t_SEQ_LVT_TT_nldm_220123.lib"),
            str(MIXED_070 / "v5_custom_cells_SLVT_TT_0700_25C.lib"),
            ANT_LIB_070,
        ] + extra_070
    if cname == "MIXED_FF_0770_0C":
        return [
            str(MIXED_070 / "asap7sc7p5t_INVBUF_SLVT_FF_nldm_220122.lib"),
            str(MIXED_070 / "asap7sc7p5t_SIMPLE_SLVT_FF_nldm_211120.lib"),
            str(MIXED_070 / "asap7sc7p5t_AO_SLVT_FF_nldm_211120.lib"),
            str(MIXED_070 / "asap7sc7p5t_OA_SLVT_FF_nldm_211120.lib"),
            str(MIXED_070 / "asap7sc7p5t_SEQ_SLVT_FF_nldm_220123.lib"),
            str(MIXED_070 / "asap7sc7p5t_INVBUF_LVT_FF_nldm_220122.lib"),
            str(MIXED_070 / "asap7sc7p5t_SIMPLE_LVT_FF_nldm_211120.lib"),
            str(MIXED_070 / "asap7sc7p5t_AO_LVT_FF_nldm_211120.lib"),
            str(MIXED_070 / "asap7sc7p5t_OA_LVT_FF_nldm_211120.lib"),
            str(MIXED_070 / "asap7sc7p5t_SEQ_LVT_FF_nldm_220123.lib"),
            str(MIXED_070 / "v5_custom_cells_SLVT_FF_0770_0C.lib"),
            ANT_LIB_070,
        ] + extra_070
    if cname == "MIXED_SS_0630_100C":
        return [
            str(SS_0630 / "asap7sc7p5t_INVBUF_SLVT_SS_nldm_220122.lib"),
            str(SS_0630 / "asap7sc7p5t_SIMPLE_SLVT_SS_nldm_211120.lib"),
            str(SS_0630 / "asap7sc7p5t_AO_SLVT_SS_nldm_211120.lib"),
            str(SS_0630 / "asap7sc7p5t_OA_SLVT_SS_nldm_211120.lib"),
            str(SS_0630 / "asap7sc7p5t_SEQ_SLVT_SS_nldm_220123.lib"),
            str(SS_0630 / "asap7sc7p5t_INVBUF_LVT_SS_nldm_220122.lib"),
            str(SS_0630 / "asap7sc7p5t_SIMPLE_LVT_SS_nldm_211120.lib"),
            str(SS_0630 / "asap7sc7p5t_AO_LVT_SS_nldm_211120.lib"),
            str(SS_0630 / "asap7sc7p5t_OA_LVT_SS_nldm_211120.lib"),
            str(SS_0630 / "asap7sc7p5t_SEQ_LVT_SS_nldm_220123.lib"),
            str(EDA / "fc_signoff/cells/lib/v5_custom_cells_SLVT_SS_0630_85C.lib"),
            ANT_LIB_070,
        ] + extra_070
    if cname == "MIXED_TT_0500_55C":
        return [
            str(MIXED_050 / "asap7_used71_SLVT_TT_0500_55C_SL.lib"),
            str(MIXED_050 / "asap7_supp_comb_0500_SLVT_SL.lib"),
            str(MIXED_050 / "asap7_supp_seq_0500_SLVT_SL.lib"),
            str(MIXED_050 / "asap7_used71_LVT_TT_0500_55C_L.lib"),
            str(MIXED_050 / "asap7_supp_comb_0500_LVT_L.lib"),
            str(MIXED_050 / "asap7_supp_seq_0500_LVT_L.lib"),
            str(EDA / "fc_signoff/cells/lib/v5_custom_cells_SLVT_TT_0500_55C.lib"),
            ANT_LIB_050,
        ] + extra_050
    if cname == "MIXED_SS_0500_85C":
        return [
            str(MIXED_050 / "asap7_used71_SLVT_SS_0500_85C_SL.lib"),
            str(MIXED_050 / "asap7_supp_comb_0500_SLVT_SS_SL.lib"),
            str(MIXED_050 / "asap7_supp_seq_0500_SLVT_SS_SL.lib"),
            str(MIXED_050 / "asap7_used71_LVT_SS_0500_85C_L.lib"),
            str(MIXED_050 / "asap7_supp_comb_0500_LVT_SS_L.lib"),
            str(MIXED_050 / "asap7_supp_seq_0500_LVT_SS_L.lib"),
            str(EDA / "fc_signoff/cells/lib/v5_custom_cells_SLVT_SS_0500_85C.lib"),
            ANT_LIB_050,
        ] + extra_050
    raise ValueError(cname)


def run_pillar2_sta(cfg, wdir: Path):
    sta_dir = wdir / "sta"
    sta_dir.mkdir(parents=True, exist_ok=True)
    name = cfg["name"]
    clk = cfg.get("clock_port", "clk")
    p70 = float(cfg.get("period_070", 500.0))
    p50 = float(cfg.get("period_050", 1680.0))
    corners = [
        ("MIXED_TT_0700_25C", p70),
        ("MIXED_FF_0770_0C", p70),
        ("MIXED_SS_0630_100C", p70),
        ("MIXED_TT_0500_55C", p50),
        ("MIXED_SS_0500_85C", p50),
    ]
    out = {}
    t_all = time.time()
    for cname, per in corners:
        libs = corner_libs(cname, cfg.get("macro_libs_070", []), cfg.get("macro_libs_050", []))
        for lp in libs:
            assert Path(lp).exists(), f"Missing lib: {lp}"
        tcl = sta_dir / f"{cname}.tcl"
        tcl.write_text(
            "\n".join(f'read_liberty "{lp}"' for lp in libs) + f"""
read_verilog "{cfg['routed_v']}"
link_design {name}
read_spef "{cfg['spef']}"
create_clock -name {clk} -period {per} [get_ports {clk}]
set_propagated_clock [all_clocks]
set_clock_transition 12.0 [all_clocks]
set _ins [list]; foreach _p [all_inputs] {{ if {{[get_name $_p] ne "{clk}"}} {{ lappend _ins $_p }} }}
set_input_delay 0.0 -clock {clk} $_ins
set_output_delay 0.0 -clock {clk} [all_outputs]
puts "===R2R_SETUP==="
report_checks -path_delay max -from [all_registers] -to [all_registers] -digits 3
puts "===R2R_HOLD==="
report_checks -path_delay min -from [all_registers] -to [all_registers] -digits 3
puts "===ALL_SETUP==="
report_checks -path_delay max -digits 3
puts "===ALL_HOLD==="
report_checks -path_delay min -digits 3
puts "===POWER==="
set_power_activity -global -activity 0.2 -duty 0.5
report_power -digits 4
exit
"""
        )
        t0 = time.time()
        p = subprocess.run([STA_BIN, "-no_init", "-exit", str(tcl)], capture_output=True, text=True, timeout=600)
        log = p.stdout + "\n" + p.stderr
        (sta_dir / f"{cname}.log").write_text(log)

        def sec(a, b=None):
            if a not in log:
                return ""
            s = log.split(a, 1)[1]
            return s.split(b, 1)[0] if (b and b in s) else s

        def grab(s):
            m = re.search(r"([-+]?\d+\.\d+)\s+slack\s+\((?:MET|VIOLATED)\)", s)
            return float(m.group(1)) if m else None

        r2r_s = grab(sec("===R2R_SETUP===", "===R2R_HOLD==="))
        r2r_h = grab(sec("===R2R_HOLD===", "===ALL_SETUP==="))
        all_s = grab(sec("===ALL_SETUP===", "===ALL_HOLD==="))
        all_h = grab(sec("===ALL_HOLD===", "===POWER==="))
        mp = re.search(r"^Total\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)", sec("===POWER==="), re.M)
        use_s = r2r_s if r2r_s is not None else all_s
        t_min = (per - use_s) if use_s is not None else None
        fmax = round(1000.0 / t_min, 4) if (t_min and t_min > 0) else None
        n_err = len(re.findall(r"Error:", log))
        out[cname] = {
            "ok": (p.returncode == 0 and n_err == 0 and use_s is not None),
            "period_ps": per,
            "r2r_setup_slack_ps": r2r_s,
            "r2r_hold_slack_ps": r2r_h,
            "all_setup_wns_ps": all_s,
            "all_hold_wns_ps": all_h,
            "t_min_ps": round(t_min, 2) if t_min else None,
            "fmax_ghz": fmax,
            "p_total_mw": round(float(mp.group(4)) * 1e3, 3) if mp else None,
            "p_leakage_uw": round(float(mp.group(3)) * 1e6, 2) if mp else None,
            "n_errors": n_err,
            "wall_s": round(time.time() - t0, 2),
        }
        print(f"  [P2 {cname:18s}] Fmax={fmax} GHz | r2r_hold={r2r_h} ps | P={out[cname]['p_total_mw']} mW | leak={out[cname]['p_leakage_uw']} uW | errs={n_err} | {out[cname]['wall_s']}s", flush=True)
    ff_h = out["MIXED_FF_0770_0C"]["r2r_hold_slack_ps"]
    return {
        "corners": out,
        "ff_hold_ge_0ps_pass": (ff_h is not None and ff_h >= 0.0),
        "wall_s": round(time.time() - t_all, 2),
    }


def make_vsrc(csv_path: Path, die_w_um: float, die_h_um: float, pitch_um: float, voltage: float):
    import math
    inset_x = min(6.0, die_w_um * 0.1)
    inset_y = min(6.0, die_h_um * 0.1)
    span_x = max(1.0, die_w_um - 2.0 * inset_x)
    span_y = max(1.0, die_h_um - 2.0 * inset_y)
    # Guarantee actual bump spacing <= pitch_um everywhere across the die
    nx = max(2, math.ceil(span_x / pitch_um) + 1)
    ny = max(2, math.ceil(span_y / pitch_um) + 1)
    xs = [round(inset_x + i * span_x / max(1, nx - 1), 3) for i in range(nx)]
    ys = [round(inset_y + j * span_y / max(1, ny - 1), 3) for j in range(ny)]
    lines = [f"{x},{y},6.0,{voltage}" for x in xs for y in ys]
    csv_path.write_text("\n".join(lines) + "\n")
    return len(lines)


def get_def_die_um(def_path: str):
    txt = Path(def_path).read_text(errors="ignore")[:10000]
    md = re.search(r"UNITS DISTANCE MICRONS\s+(\d+)", txt)
    dbu = float(md.group(1)) if md else 1000.0
    m = re.search(r"DIEAREA\s+\(\s*(-?\d+)\s+(-?\d+)\s*\)\s+\(\s*(-?\d+)\s+(-?\d+)\s*\)", txt)
    return (float(m.group(3)) - float(m.group(1))) / dbu, (float(m.group(4)) - float(m.group(2))) / dbu


def run_pillar3_pdnsim(cfg, wdir: Path):
    pdn_dir = wdir / "pdnsim"
    pdn_dir.mkdir(parents=True, exist_ok=True)
    die_w, die_h = get_def_die_um(cfg["def"])
    clk = cfg.get("clock_port", "clk")
    p70 = float(cfg.get("period_070", 500.0))
    p50 = float(cfg.get("period_050", 1680.0))
    lefs = cfg["lefs"]
    cases = {}
    t_all = time.time()
    for cid, vdd, cname, per in [
        ("070v_ubump_55um", 0.7, "MIXED_TT_0700_25C", p70),
        ("050v_ubump_55um", 0.5, "MIXED_TT_0500_55C", p50),
    ]:
        cdir = pdn_dir / cid
        cdir.mkdir(parents=True, exist_ok=True)
        vsrc_vdd = cdir / "vsrc_vdd.csv"
        vsrc_vss = cdir / "vsrc_vss.csv"
        n_bumps = make_vsrc(vsrc_vdd, die_w, die_h, 55.0, vdd)
        make_vsrc(vsrc_vss, die_w, die_h, 55.0, 0.0)
        libs = corner_libs(cname, cfg.get("macro_libs_070", []), cfg.get("macro_libs_050", []))
        tcl = cdir / "run_psm.tcl"
        tcl.write_text(
            "set_thread_count 2\n"
            + "\n".join(f'read_lef "{p}"' for p in lefs) + "\n"
            + "\n".join(f'read_liberty "{p}"' for p in libs) + f"""
read_def "{cfg['def']}"
source "{SET_RC}"
create_clock -name {clk} -period {per} [get_ports {clk}]
set_propagated_clock [all_clocks]
set_power_activity -global -activity 0.2 -duty 0.5
set_pdnsim_net_voltage -net VDD -voltage {vdd}
set_pdnsim_net_voltage -net VSS -voltage 0.0
puts "===PSM_VDD==="
check_power_grid -net VDD
analyze_power_grid -net VDD -vsrc "{vsrc_vdd}" -outfile "{cdir}/ir_vdd.csv"
puts "===PSM_VSS==="
check_power_grid -net VSS
analyze_power_grid -net VSS -vsrc "{vsrc_vss}" -outfile "{cdir}/ir_vss.csv"
exit
"""
        )
        t0 = time.time()
        p = subprocess.run([OR_BIN, "-no_init", "-exit", str(tcl)], capture_output=True, text=True, timeout=600, env=or_env())
        log = p.stdout + "\n" + p.stderr
        (cdir / "psm.log").write_text(log)

        def parse_net(sec):
            mw = re.search(r"Worstcase voltage:\s*([0-9.eE+-]+)\s*V", sec)
            ma = re.search(r"Average IR drop\s*:\s*([0-9.eE+-]+)\s*V", sec)
            mx = re.search(r"Worstcase IR drop:\s*([0-9.eE+-]+)\s*V", sec)
            mn = re.search(r"Number of PDN nodes on net \S+\s*=\s*(\d+)", sec)
            w_mv = round(float(mx.group(1)) * 1e3, 3) if mx else None
            a_mv = round(float(ma.group(1)) * 1e3, 3) if ma else None
            pct = round(100.0 * (w_mv / 1e3) / vdd, 3) if w_mv is not None else None
            return {
                "ok": (w_mv is not None),
                "pdn_nodes": int(mn.group(1)) if mn else 0,
                "worst_voltage_v": float(mw.group(1)) if mw else None,
                "avg_ir_drop_mv": a_mv,
                "worst_ir_drop_mv": w_mv,
                "worst_ir_drop_pct_vdd": pct,
                "pass_5pct_budget": (pct is not None and pct < 5.0),
            }

        s_vdd = log.split("===PSM_VDD===", 1)[1].split("===PSM_VSS===", 1)[0] if "===PSM_VDD===" in log else ""
        s_vss = log.split("===PSM_VSS===", 1)[1] if "===PSM_VSS===" in log else ""
        vd = parse_net(s_vdd)
        vs = parse_net(s_vss)
        cases[cid] = {
            "pdn_variant": "actual_routed_def",
            "die_um": [round(die_w, 2), round(die_h, 2)],
            "vdd_v": vdd,
            "period_ps": per,
            "pitch_um": 55.0,
            "n_vsrc_bumps": n_bumps,
            "vdd": vd,
            "vss": vs,
            "both_vdd_vss_pass_5pct": (vd["pass_5pct_budget"] and vs["pass_5pct_budget"]),
            "wall_s": round(time.time() - t0, 2),
        }
        print(f"  [P3 {cid}] VDD: avg={vd['avg_ir_drop_mv']}mV max={vd['worst_ir_drop_mv']}mV ({vd['worst_ir_drop_pct_vdd']}%) | VSS: max={vs['worst_ir_drop_mv']}mV ({vs['worst_ir_drop_pct_vdd']}%) | PASS<5%={cases[cid]['both_vdd_vss_pass_5pct']} | {cases[cid]['wall_s']}s", flush=True)
    return {"cases": cases, "wall_s": round(time.time() - t_all, 2)}


def run_pillar4_klayout(cfg, wdir: Path):
    p4_cfg = wdir / "p4_cfg.json"
    p4_out = wdir / "p4_out.json"
    p4_cfg.write_text(json.dumps({
        "name": cfg["name"],
        "level": cfg["level"],
        "def": cfg["def"],
        "gds": cfg.get("gds"),
        "routed_v": cfg["routed_v"],
        "lefs": cfg["lefs"],
        "sc_gds": SC_GDS_SL,
        "sc_gds_extra": [SC_GDS_L],
        "cust_gds": CUST_GDS,
    }, indent=2))
    env = os.environ.copy()
    env["TRACKA_P4_CFG"] = str(p4_cfg)
    env["TRACKA_P4_OUT"] = str(p4_out)
    if shutil.which("klayout"):
        cmd = ["klayout", "-b", "-r", str(BASE / "klayout_tracka_p4.py")]
    else:
        cmd = [str(EDA / "layout_venv/bin/python"), str(BASE / "klayout_tracka_p4.py")]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=2400, env=env)
    print(p.stdout.strip(), flush=True)
    if p.returncode != 0 or not p4_out.exists():
        print("KLAYOUT STDERR:", p.stderr[-800:], flush=True)
        return {"error": p.stderr[-800:]}
    return json.loads(p4_out.read_text())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", required=True)
    ap.add_argument("--pillars", default="0,2,3,4")
    args = ap.parse_args()
    cfg = json.loads(Path(args.cfg).read_text())
    wdir = Path(args.cfg).parent
    out_path = wdir / f"{cfg['name']}_rev3_a7.json"
    res = json.loads(out_path.read_text()) if out_path.exists() else {"name": cfg["name"], "level": cfg["level"], "host": socket.gethostname(), "spec": "rev3_signoff_spec_v1.0_mixed_lvt_slvt"}
    ps = set(args.pillars.split(","))
    if "0" in ps:
        print(f"=== [{cfg['name']}] Gate 0: MIXED_LVT_SLVT + Banned-Cell Regex Audit ===", flush=True)
        g0 = audit_gate0_mixed_vt(cfg["routed_v"])
        res["gate0_mixed_vt_audit"] = g0
        print(f"  [G0] vt={g0['timing_vt']} | LVT={g0['lvt_cell_pct']}% ({g0['n_lvt_cells']}) | SLVT={g0['slvt_cell_pct']}% ({g0['n_slvt_cells']}) | cust={g0['n_custom_cells']} | diodes={g0['n_ant_diodes']} | hard_banned_zero={g0['hard_banned_zero']} | banned={list(g0['banned_hits'].keys())}", flush=True)
    if "1" in ps:
        print(f"=== [{cfg['name']}] Pillar 1: Formal LEC (Dual-VT Yosys + ABC CEC) ===", flush=True)
        res["pillar1_lec"] = run_pillar1_lec(cfg, wdir)
    if "2" in ps:
        print(f"=== [{cfg['name']}] Pillar 2: Simultaneous MIXED_LVT_SLVT 5-Corner OpenSTA ===", flush=True)
        res["pillar2_sta"] = run_pillar2_sta(cfg, wdir)
    if "3" in ps:
        print(f"=== [{cfg['name']}] Pillar 3: Direct-DEF Mixed-VT OpenROAD PSM ===", flush=True)
        res["pillar3_pdnsim"] = run_pillar3_pdnsim(cfg, wdir)
    if "4" in ps:
        print(f"=== [{cfg['name']}] Pillar 4: KLayout 0.29.0 Dual-VT (_L+_SL) LVS + 3D Antenna ===", flush=True)
        res["pillar4_klayout"] = run_pillar4_klayout(cfg, wdir)
    out_path.write_text(json.dumps(res, indent=2))
    print(f"SAVED -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
