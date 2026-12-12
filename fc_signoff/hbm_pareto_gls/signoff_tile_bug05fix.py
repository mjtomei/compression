#!/usr/bin/env python3
"""Fast 3-corner (0.70V @ 2.00 GHz, 0.50V @ 0.595 GHz, FF Hold) + Clock-RC/Skew SDF-GLS
Signoff Runner for %437's Drop-In BUG-05 Tile CTS ECOs (#3..#6: d1_lane, d2_lane, mv48x, d3_lane).
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

from normalize_opensta_sdf import normalize_sdf

GLS = Path("/home/matt/compression/fc_signoff/hbm_pareto_gls")
NET = GLS / "netlists"
SDF = GLS / "tiles_banks_sdf"
LIB = GLS / "lib" / "asap7_slvt_sdf_gls.v"
MEM = GLS / "lib" / "sram_rom_sdf_models.v"
IV = "/home/matt/.local/oss-cad-suite/bin/iverilog"
VV = "/home/matt/.local/oss-cad-suite/bin/vvp"

TILE_SPECS = {
    "d1_lane": {
        "module": "d1_k2_2l_bitpar_lane_tile",
        "remote_dir": "/home/matt/eda/fc_signoff/hbm_pareto_fc/d1_k2_2l_bp/d1_k2_2l_bitpar_lane_tile",
    },
    "d2_lane": {
        "module": "d2_dense_1l_bitpar_lane_tile",
        "remote_dir": "/home/matt/eda/fc_signoff/hbm_pareto_fc/d2_dense_1l_bp/d2_dense_1l_bitpar_lane_tile",
    },
    "mv48x": {
        "module": "bitpar_matvec_48x_tile",
        "remote_dir": "/home/matt/eda/fc_signoff/hbm_pareto_fc/d5_dense_1l_bp/bitpar_matvec_48x_tile",
    },
    "d3_lane": {
        "module": "d3_dense_1l_bitpar_lane_tile",
        "remote_dir": "/home/matt/eda/fc_signoff/hbm_pareto_fc/d3_dense_1l_bp/d3_dense_1l_bitpar_lane_tile",
    },
    "d5_lane": {
        "module": "d5_dense_1l_bitpar_lane_tile",
        "remote_dir": "/home/matt/eda/fc_signoff/hbm_pareto_fc/d5_dense_1l_bp/d5_dense_1l_bitpar_lane_tile",
    },
}


def strip_non_asap7_cells(sdf_in: Path, sdf_out: Path) -> int:
    txt = sdf_in.read_text()
    first = txt.find(" (CELL\n")
    if first < 0:
        sdf_out.write_text(txt)
        return 0
    hdr = txt[:first]
    blocks = re.split(r"(?=^ \(CELL\b)", txt[first:], flags=re.M)
    kept = [hdr.rstrip()]
    n = 0
    for b in blocks:
        if not b.strip() or "(CELLTYPE" not in b:
            continue
        m = re.search(r'\(CELLTYPE\s+"([^"]+)"\)', b)
        if m and "_ASAP7_" in m.group(1):
            kept.append(b.rstrip())
            n += 1
    kept.append(")")
    sdf_out.write_text("\n".join(kept) + "\n")
    return n


def audit_clk_rc(sdf_p: Path) -> tuple[float, float, list[tuple[float, str, str]]]:
    ics = re.findall(r"\(INTERCONNECT\s+(\S+)\s+(\S+)\s+\(([0-9.\-]+):", sdf_p.read_text())
    max_all = max((float(v) for _, _, v in ics), default=0.0)
    clk_ics = sorted(
        [(float(v), a, b) for a, b, v in ics if "clk" in a.lower() or "clk" in b.lower() or "htree" in a.lower()],
        reverse=True,
    )
    max_clk = clk_ics[0][0] if clk_ics else 0.0
    return max_all, max_clk, clk_ics[:8]


def generate_macro_stubs(net_txt: str) -> tuple[str, list[str]]:
    """Auto-generate 4-state explicit-1'bx-booting behavioral stubs for all non-ASAP7 sub-macros
    (Pass-1 macros, matvec tiles, etc.) NOT already in sram_rom_sdf_models.v, and return all clocked sub-instance names!"""
    existing_mem = set(re.findall(r"^\s*module\s+(\w+)", MEM.read_text(), re.M))
    sub_insts = []
    macro_ports: dict[str, dict[str, int]] = {}
    for m in re.finditer(r"^\s*([a-z][a-z0-9_]*)\s+([a-zA-Z_]\w*)\s*\(([^;]+)\);", net_txt, re.M):
        mtype, miname, conns = m.groups()
        if mtype in ("module", "wire", "reg", "input", "output", "inout", "assign"):
            continue
        if "_ASAP7_" in mtype:
            continue
        pins = {}
        for pm in re.finditer(r"\.(\w+)\(([^)]+)\)", conns):
            pn, expr = pm.group(1), pm.group(2).strip()
            if expr.startswith("{") and expr.endswith("}"):
                w = expr.count(",") + 1
            else:
                w = 1
            pins[pn] = max(pins.get(pn, 1), w)
        if "clk" in pins:
            sub_insts.append(miname)
        if mtype not in existing_mem:
            if mtype not in macro_ports:
                macro_ports[mtype] = pins
            else:
                for k, v in pins.items():
                    macro_ports[mtype][k] = max(macro_ports[mtype].get(k, 1), v)

    stubs = []
    for mtype, pins in macro_ports.items():
        p_decls = []
        in_vecs = []
        out_vecs = []
        for pn, w in sorted(pins.items()):
            rng = f"[{w-1}:0] " if w > 1 else ""
            is_in = pn in ("clk", "rst_n", "mode_dec", "stream_id", "lane_en", "mode_enc", "in_bits") or (pn.endswith("_in") and pn != "need_in")
            is_out = (not is_in) and (any(k in pn for k in ("out", "rdata", "code", "y_")) or pn in ("y", "q", "out", "valid_out", "need_in"))
            if not is_out:
                p_decls.append(f"    input {rng}{pn}")
                if pn not in ("clk", "rst_n"):
                    in_vecs.append(pn)
            else:
                p_decls.append(f"    output reg {rng}{pn}")
                out_vecs.append((pn, w))
        init_lines = "\n".join(f"        {pn} = {w}'hx;" for pn, w in out_vecs)
        rst_lines = "\n".join(f"            {pn} <= {w}'h0;" for pn, w in out_vecs)
        mix = " ^ ".join(f"(^{x})" for x in in_vecs) if in_vecs else "1'b0"
        upd_lines = "\n".join(f"            {pn} <= {{{w}{{({mix})}}}} ^ {w}'hA5;" for pn, w in out_vecs)
        has_rst = "rst_n" in pins
        if has_rst:
            body = f"    always @(posedge clk or negedge rst_n) begin\n        if (!rst_n) begin\n{rst_lines}\n        end else begin\n{upd_lines}\n        end\n    end"
        else:
            body = f"    always @(posedge clk) begin\n{upd_lines}\n    end"
        stubs.append(f"module {mtype} (\n" + ",\n".join(p_decls) + f"\n);\n    initial begin\n{init_lines}\n    end\n{body}\nendmodule\n")
    return "\n".join(stubs), sub_insts


def signoff_tile(key: str, skip_remote: bool = False) -> None:
    sp = TILE_SPECS[key]
    mod = sp["module"]
    rdir = sp["remote_dir"]
    print(f"\n================ BUG-05 Tile ECO Signoff: {mod} ================", flush=True)
    if not skip_remote:
        subprocess.run(
            [
                "python3", "-u", str(GLS / "gen_remote_sdf.py"),
                "--per70-ps", "500", "--per50-ps", "1680",
                mod, f"{rdir}/{mod}_routed.v", f"{rdir}/{mod}.spef",
            ],
            check=True,
        )
    max_all, max_clk, top_clks = audit_clk_rc(SDF / f"{mod}_070v_tt.sdf")
    print(f"  3D .spef OpenSTA 0.70V TT: max_all_IC={max_all:.2f}ps, max_clk_IC={max_clk:.2f}ps", flush=True)
    for v, a, b in top_clks[:5]:
        print(f"    {v:7.2f} ps : {a} -> {b}", flush=True)

    net_p = NET / f"{mod}_routed.v"
    net_txt = net_p.read_text()
    std_tot = len(re.findall(r"^\s*[A-Za-z0-9_]+_ASAP7_75t_SL\s+", net_txt, re.M))
    ties = len(re.findall(r"^\s*TIE(?:HI|LO)x1_ASAP7_75t_SL\s+", net_txt, re.M))
    active_cells = std_tot - ties

    # Extract top module ports
    m_hdr = re.search(rf"module\s+{mod}\s*\(([^;]+)\);", net_txt, re.S)
    port_decls = []
    for dm in re.finditer(r"^\s*(input|output)\s+(?:\[(\d+):(\d+)\]\s+)?(\w+)\s*;", net_txt, re.M):
        d, hi, lo, nm = dm.groups()
        w = (int(hi) - int(lo) + 1) if hi else 1
        port_decls.append((d, w, nm))

    stubs_v, sub_insts = generate_macro_stubs(net_txt)
    probe_insts = sub_insts[:32]

    out = {
        "module": mod, "revision": "BUG-05_FIXED_CTS_0DRC",
        "timing_active_stdcells": active_cells,
        "max_all_ic_070v_ps": round(max_all, 2), "max_clk_ic_070v_ps": round(max_clk, 2),
        "clocked_submacros_probed": len(probe_insts), "corners": {},
    }

    for tag, tmode, fq in [("070v_tt", "typ", 2.000), ("050v_tt", "typ", 0.595), ("ff_hold", "min", 2.000)]:
        raw_sdf = SDF / f"{mod}_{tag}.sdf"
        folded = SDF / f"{mod}_{tag}_folded.sdf"
        clean = SDF / f"{mod}_{tag}_stdonly.sdf"
        normalize_sdf(raw_sdf, folded, fold_interconnect=True)
        n_ann = strip_non_asap7_cells(folded, clean)
        T = 1.0 / fq

        tb_decls = []
        dut_conns = []
        in_drives = []
        out_names = []
        has_rst = False
        for d, w, nm in port_decls:
            rng = f"[{w-1}:0] " if w > 1 else ""
            if d == "input":
                if nm == "clk":
                    tb_decls.append("    reg clk = 0;")
                elif nm == "rst_n":
                    has_rst = True
                    tb_decls.append("    reg rst_n = 0;")
                else:
                    tb_decls.append(f"    reg {rng}{nm} = {w}'h0;")
                    if nm == "lane_en":
                        in_drives.append("            lane_en = 1'b1;")
                    elif nm == "mode_enc":
                        in_drives.append("            mode_enc = (k >= 6) ? 1'b1 : 1'b0;")
                    else:
                        in_drives.append(f"            {nm} = {{{((w+15)//16)}{{k[15:0] ^ 16'h5A3C}}}};" if w > 16 else f"            {nm} = (k[{min(w-1,15)}:0] ^ {w}'h5);")
            else:
                tb_decls.append(f"    wire {rng}{nm};")
                out_names.append(nm)
            dut_conns.append(f".{nm}({nm})")

        n_pr = len(probe_insts)
        fork_lines = "\n".join(f"            begin @(posedge dut.{nm}.clk); a[{i}] = ($realtime - t0)*1000.0; end" for i, nm in enumerate(probe_insts))
        out_x_expr = " || ".join(f"(^{nm} === 1'bx || ^{nm} === 1'bz)" for nm in out_names)
        t0_x_expr = " || ".join(f"(^{nm} === 1'bx)" for nm in out_names)
        rst_rel = "@(negedge clk); rst_n = 1'b1;" if has_rst else ""

        tb_p = Path(f"/tmp/tb_eco_{key}_{tag}.v")
        bp = Path(f"/tmp/sim_eco_{key}_{tag}")
        tb_p.write_text(f"""`timescale 1ns/1ps
{stubs_v}

module tb;
{chr(10).join(tb_decls)}
    always #({T/2:.4f}) clk = ~clk;
    {mod} dut({", ".join(dut_conns)});
    real t0, a[0:{max(0, n_pr-1)}], mn, mx;
    integer i, k, xerr = 0;
    reg t0_x = 0;
    initial begin
        $sdf_annotate("{clean}", dut);
        #0.02;
        if ({t0_x_expr}) t0_x = 1'b1;
        repeat (8) @(posedge clk);
        @(posedge clk); t0 = $realtime;
        fork
{fork_lines}
        join
        mn = a[0]; mx = a[0];
        for (i = 1; i < {n_pr}; i = i + 1) begin if (a[i] < mn) mn = a[i]; if (a[i] > mx) mx = a[i]; end
        {rst_rel}
        for (k = 0; k < 60; k = k + 1) begin
            @(negedge clk);
{chr(10).join(in_drives)}
            @(posedge clk); #0.05;
            if (k >= 25) begin
                if ({out_x_expr}) xerr = xerr + 1;
            end
        end
        $display("TILE_ECO_SUMMARY tag={tag} t0_x=%0d min=%.2f max=%.2f skew=%.2f xerr=%0d", t0_x, mn, mx, mx-mn, xerr);
        $finish;
    end
endmodule
""")
        subprocess.run([IV, "-g2012", "-gspecify", f"-T{tmode}", "-o", str(bp), str(LIB), str(MEM), str(net_p), str(tb_p)], check=True, capture_output=True)
        p = subprocess.run([VV, str(bp)], capture_output=True, text=True, timeout=120)
        s = p.stdout + "\n" + p.stderr
        sdf_err = len(re.findall(r"SDF ERROR:", s))
        sv = len(re.findall(r"Timing violation: \$setup", s))
        hv = len(re.findall(r"Timing violation: \$hold", s))
        m = re.search(r"TILE_ECO_SUMMARY tag=\S+ t0_x=(\d+) min=([0-9.]+) max=([0-9.]+) skew=([0-9.]+) xerr=(\d+)", s)
        r = {
            "freq_ghz": fq, "tmode": tmode, "sdf_cells": n_ann, "sdf_errors": sdf_err,
            "t0_xboot": bool(int(m.group(1))) if m else False,
            "clk_min_ps": float(m.group(2)) if m else -1.0,
            "clk_max_ps": float(m.group(3)) if m else -1.0,
            "clk_skew_ps": float(m.group(4)) if m else -1.0,
            "xprop_violations": int(m.group(5)) if m else -1,
            "setup_viols": sv, "hold_viols": hv,
        }
        r["status"] = "PASS" if (sdf_err == 0 and r["t0_xboot"] and r["xprop_violations"] == 0 and sv == 0 and hv == 0 and r["clk_skew_ps"] < 300.0) else "FAIL"
        out["corners"][tag] = r
        print(f"  [{key}:{tag:8s}] {r['status']} cells={n_ann}/{active_cells} sdfErr={sdf_err} arr={r['clk_min_ps']:.1f}..{r['clk_max_ps']:.1f}ps skew={r['clk_skew_ps']:.1f}ps V={sv}/{hv} xerr={r['xprop_violations']}", flush=True)

    out_p = GLS / f"{mod}_bug05fix_sdf_gls.json"
    out_p.write_text(json.dumps(out, indent=2))
    print(f"Wrote {out_p}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-remote", action="store_true")
    ap.add_argument("tiles", nargs="+", choices=list(TILE_SPECS.keys()))
    args = ap.parse_args()
    for t in args.tiles:
        signoff_tile(t, skip_remote=args.skip_remote)
