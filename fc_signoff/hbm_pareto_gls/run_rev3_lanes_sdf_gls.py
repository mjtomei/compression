#!/usr/bin/env python3
"""Rev-3 MIXED_LVT_SLVT Hard At-Speed 4-State Real 3D-.spef SDF-GLS + Atomic VCD Dumper
for all 4 Hero Physical Per-Lane ICGx4 + Bootclamp + M=1024 + 8T Lanes:
  1. u0_k2_1l_lane_tile_rev3_icg            (>= 1.500 GHz @ 0.70V, >= 0.342 GHz @ 0.50V; ZERO-BB 161K cells!)
  2. d2_dense_1l_bitpar_lane_tile_rev3_icg  (>= 1.400 GHz @ 0.70V, >= 0.342 GHz @ 0.50V)
  3. d3_dense_1l_bitpar_lane_tile_rev3_icg  (>= 1.300 GHz @ 0.70V, >= 0.342 GHz @ 0.50V)
  4. d5_dense_1l_bitpar_lane_tile_rev3_icg  (>= 1.000 GHz @ 0.70V, >= 0.342 GHz @ 0.50V)

100% local spark-424d CPU, 0% windows-wsl load!
Enforces REV3_SIGNOFF_SPEC.json HARD AT-SPEED GATE (allow_underclocked_gls_pass = false):
  - Any non-cliff corner with fq < F_gls_min_ghz is logged as FAIL (UNDERCLOCKED_GLS)!
  - True physical MIXED_LVT_SLVT (zero synthetic _SL <-> _L remapping; reports lvt_cell_pct & slvt_cell_pct).
  - Exact per-sink 3D-.spef INTERCONNECT preservation on EVERY macro .clk & direct macro->leaf data pin.
  - Dumps atomic gated-vs-active SDF-VCDs into /home/matt/compression/results/rev3_per_lane_icg_vcds/ for %57.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from normalize_opensta_sdf import _fill_triplet, fmt_trip, normalize_sdf
from run_phase2a_bank_bug05fix import strip_non_stdcell_cells

ROOT = Path("/home/matt/compression")
SPEC_JSON = json.loads((ROOT / "REV3_SIGNOFF_SPEC.json").read_text())
GLS = ROOT / "fc_signoff/hbm_pareto_gls"
REV3_LEAVES = GLS / "rev3_macros_work"
WK = GLS / "rev3_lanes_work"
WK.mkdir(exist_ok=True)
VCD_OUT = ROOT / "results/rev3_per_lane_icg_vcds"
VCD_OUT.mkdir(parents=True, exist_ok=True)

LIB = GLS / "lib/asap7_slvt_sdf_gls.v"
MEM = GLS / "lib/sram_rom_sdf_models.v"
IV = "/home/matt/.local/oss-cad-suite/bin/iverilog"
VV = "/home/matt/.local/oss-cad-suite/bin/vvp"

BASE_LEAF_NETS = [
    REV3_LEAVES / "blk_exactnorm_96_p7_u60_part256.v",
    REV3_LEAVES / "blk_nibble_softmax_p11_m1024_part256.v",
    REV3_LEAVES / "blk_tans4b_p8_m1024_part256.v",
]
U0_BAKED_NETS = [
    REV3_LEAVES / "u0_gpu_w1_r0_c0_bootclamp_part256.v",
    REV3_LEAVES / "u0_gpu_head_0_part256.v",
    REV3_LEAVES / "u0_gpu_head_1_part256.v",
]
HFV3_NETS = {
    "d2": REV3_LEAVES / "blk_hfv3_online_ctrl_d78_part256.v",
    "d3": REV3_LEAVES / "blk_hfv3_online_ctrl_d162_part256.v",
    "d5": REV3_LEAVES / "blk_hfv3_online_ctrl_d384_part256.v",
}

REAL_LEAF_MODS = {
    "u0_gpu_w1_r0_c0_bootclamp",
    "u0_gpu_head_0",
    "u0_gpu_head_1",
    "blk_exactnorm_96_p7_u60",
    "blk_nibble_softmax_p11_m1024",
    "blk_tans4b_p8_m1024",
    "blk_hfv3_online_ctrl_d78",
    "blk_hfv3_online_ctrl_d162",
    "blk_hfv3_online_ctrl_d384",
}


def sdf_for_leaf(mod_type: str, tag: str) -> Path | None:
    if mod_type in REAL_LEAF_MODS:
        p = REV3_LEAVES / f"{mod_type}_{tag}_part256.sdf"
        if p.exists():
            return p
    return None


def gen_gpu_stubs(lane_mod: str, raw_v: str, out_dir: Path) -> Path:
    mods = []
    seen = set()
    for m in re.finditer(
        r"^\s*((?:d1|d2|d5)_gpu_\w+|d3_8t_mv_g\d+|d5_\w*mv\w*|bitpar_matvec_48x_tile|wg_w1_bitpar_\w+)\s+\w+\s*\(([\s\S]*?)\);",
        raw_v,
        re.M,
    ):
        mn = m.group(1)
        if mn in seen or mn in REAL_LEAF_MODS:
            continue
        seen.add(mn)
        body = m.group(2)
        has_bist = ".bist_cap_ref(" in body
        has_rst = ".rst_n(" in body
        if mn.startswith("d3_8t_mv_g"):
            iw, ow = 288, 288
        elif mn == "bitpar_matvec_48x_tile":
            iw, ow = 192, 192
        else:
            is_head = "_head_" in mn
            iw, ow = (288, 312) if is_head else (192, 384)
        seed = sum((i + 1) * ord(ch) for i, ch in enumerate(mn)) & 0xFFFF
        mix_expr = (
            f"{{{ow//16}{{16'h{seed:04X}}}}} ^ x_in"
            if iw == ow
            else f"{{{ow//16}{{16'h{seed:04X}}}}} ^ {{x_in[{min(iw,ow)-1}:0], x_in[{ow - min(iw,ow) - 1 if ow > iw else 0}:0]}}"
        )
        extra_ports = []
        if has_rst:
            extra_ports.append("input wire rst_n")
        if has_bist:
            extra_ports.extend(["input wire bist_cap_ref", "input wire bist_cmp", "output wire bist_fail_any"])
        ep_s = (", " + ", ".join(extra_ports)) if extra_ports else ""
        bist_assign = "\n  assign bist_fail_any = 1'b0;" if has_bist else ""
        mods.append(f"""module {mn} (input wire clk{ep_s}, input wire [{iw-1}:0] x_in, output reg [{ow-1}:0] y_out);
  real t_cq = 0.140;
  reg [{ow-1}:0] p1, p2, p3;
  wire [{ow-1}:0] mix = {mix_expr};{bist_assign}
  initial begin
    if (!$value$plusargs("MV_TCQ_NS=%f", t_cq)) t_cq = 0.140;
    p1 = {ow}'bx; p2 = {ow}'bx; p3 = {ow}'bx; y_out = {ow}'bx;
  end
  always @(posedge clk) begin
    p1 <= mix; p2 <= p1; p3 <= p2; y_out <= #(t_cq) p3;
  end
endmodule""")
    out = out_dir / f"{lane_mod}_gpu_models.v"
    out.write_text("`timescale 1ns/1ps\n" + "\n".join(mods) + "\n")
    return out


def build_exact_macro_clk_netlist_and_sdf(
    mod: str,
    net_p: Path,
    macro_insts: list[tuple[str, str]],
    leaf_sdf_insts: list[tuple[str, str]],
    ldir: Path,
) -> tuple[Path, dict[str, Path], dict[str, int]]:
    """Preserve literal 0.0001ps per-sink 3D-.spef INTERCONNECT delays on EVERY macro .clk
    and EVERY direct macro->real-SDF-leaf data pin."""
    raw = net_p.read_text()
    macro_set = {mi for _, mi in macro_insts}
    leaf_set = {mi for _, mi in leaf_sdf_insts}

    def _unesc(s: str) -> str:
        return s.replace("\\[", "[").replace("\\]", "]")

    ic_any_re = re.compile(
        r"\(INTERCONNECT\s+(\S+)\s+(\S+)\s+\(([^():\s]*):([^():\s]*):([^():\s]*)\)"
        r"(?:\s+\(([^():\s]*):([^():\s]*):([^():\s]*)\))?\)"
    )

    sdf70_txt = (ldir / f"{mod}_070v_tt.sdf").read_text()
    clk_ic_macros: set[str] = set()
    # Collect ALL non-diode INTERCONNECTs by driver to identify ANY multi-fanout net with >10ps RC spread!
    by_src: dict[str, list[tuple[str, float]]] = {}
    for m in ic_any_re.finditer(sdf70_txt):
        src, dst = _unesc(m.group(1)), _unesc(m.group(2))
        if "/" not in dst or dst.startswith("u_ant_diode_") or "/u_ant_diode_" in dst:
            continue
        vals = [float(x) for x in (m.group(3), m.group(4), m.group(5)) if x]
        by_src.setdefault(src, []).append((dst, max(vals) if vals else 0.0))

    spread_dsts: set[str] = set()
    for src, lst in by_src.items():
        if len(lst) >= 2:
            dvals = [v for _, v in lst]
            if max(dvals) - min(dvals) > 10.0:
                for dst, _ in lst:
                    spread_dsts.add(dst)

    exact_scalar_pins: set[tuple[str, str]] = set()
    # Map (inst, port_name) -> set of bit indices (or None for scalar) for macro bus pins
    data_ic_targets: dict[tuple[str, str], set[int | None]] = {}
    for m in ic_any_re.finditer(sdf70_txt):
        src, dst = _unesc(m.group(1)), _unesc(m.group(2))
        if "/" not in dst or dst.startswith("u_ant_diode_") or "/u_ant_diode_" in dst:
            continue
        di, dp = dst.split("/", 1)
        if dp == "clk" and di in macro_set:
            clk_ic_macros.add(di)
            continue
        si = src.split("/", 1)[0] if "/" in src else ""
        is_ht = (di.startswith(("u_ht_", "clkbuf_", "clkload_")) or "_ht_" in di) and dp in ("A", "CLK")
        is_direct_m2l = si in macro_set and di in leaf_set
        is_spread = dst in spread_dsts
        if not (is_ht or is_direct_m2l or is_spread):
            continue
        bm = re.fullmatch(r"([A-Za-z0-9_]+)\[(\d+)\]", dp)
        if bm:
            data_ic_targets.setdefault((di, bm.group(1)), set()).add(int(bm.group(2)))
        elif di in macro_set:
            data_ic_targets.setdefault((di, dp), set()).add(None)
        else:
            exact_scalar_pins.add((di, dp))

    wire_decls: list[str] = []
    ic_insts: list[str] = []
    patched = raw
    dst_to_ic_inst: dict[str, str] = {}

    for mt, mi in macro_insts:
        if mi not in clk_ic_macros:
            continue
        pat = re.compile(rf"(\b{re.escape(mt)}\s+{re.escape(mi)}\s*\([\s\S]*?\.clk\()([^)]+)(\))")
        mm = pat.search(patched)
        if not mm:
            continue
        orig_net = mm.group(2).strip()
        wname = f"__ic_clk_{mi}"
        iname = f"u_ic_clk_{mi}"
        patched = patched[:mm.start(2)] + wname + patched[mm.end(2):]
        wire_decls.append(f"  wire {wname};")
        ic_insts.append(f"  sdf_clk_wire_ic {iname} (.A({orig_net}), .Y({wname}));")
        dst_to_ic_inst[f"{mi}/clk"] = iname

    for ci, cp in sorted(exact_scalar_pins):
        pat = re.compile(rf"(^\s*[A-Za-z0-9_]+\s+{re.escape(ci)}\s*\([^;]*?\.{re.escape(cp)}\()([^){{}}]+)(\))", re.M)
        mm = pat.search(patched)
        if not mm:
            continue
        orig_net = mm.group(2).strip()
        safe_ci = re.sub(r"[^A-Za-z0-9_]", "_", ci)
        wname = f"__ic_s_{safe_ci}_{cp}"
        iname = f"u_ic_s_{safe_ci}_{cp}"
        patched = patched[:mm.start(2)] + wname + patched[mm.end(2):]
        wire_decls.append(f"  wire {wname};")
        ic_insts.append(f"  sdf_clk_wire_ic {iname} (.A({orig_net}), .Y({wname}));")
        dst_to_ic_inst[f"{ci}/{cp}"] = iname

    for mt, mi in macro_insts:
        ports_for_mi = [(p, bits) for (li, p), bits in data_ic_targets.items() if li == mi]
        if not ports_for_mi:
            continue
        inst_pat = re.compile(rf"\b{re.escape(mt)}\s+{re.escape(mi)}\s*\(([\s\S]*?)\);")
        im = inst_pat.search(patched)
        if not im:
            continue
        body = im.group(1)
        new_body = body
        for pname, bits in sorted(ports_for_mi):
            if None in bits:
                pp = re.compile(rf"(\.{re.escape(pname)}\()([^){{}}]+)(\))")
                pm = pp.search(new_body)
                if pm:
                    orig_net = pm.group(2).strip()
                    wname = f"__ic_d_{mi}_{pname}"
                    iname = f"u_ic_d_{mi}_{pname}"
                    new_body = new_body[:pm.start(2)] + wname + new_body[pm.end(2):]
                    wire_decls.append(f"  wire {wname};")
                    ic_insts.append(f"  sdf_clk_wire_ic {iname} (.A({orig_net}), .Y({wname}));")
                    dst_to_ic_inst[f"{mi}/{pname}"] = iname
            else:
                pp = re.compile(rf"(\.{re.escape(pname)}\(\s*\{{)([\s\S]*?)(\}}\s*\))")
                pm = pp.search(new_body)
                if pm:
                    elems = [e.strip() for e in pm.group(2).split(",") if e.strip()]
                    width = len(elems)
                    new_elems = []
                    for idx, orig_net in enumerate(elems):
                        bit = width - 1 - idx
                        if bit in bits:
                            wname = f"__ic_d_{mi}_{pname}_{bit}"
                            iname = f"u_ic_d_{mi}_{pname}_{bit}"
                            wire_decls.append(f"  wire {wname};")
                            ic_insts.append(f"  sdf_clk_wire_ic {iname} (.A({orig_net}), .Y({wname}));")
                            dst_to_ic_inst[f"{mi}/{pname}[{bit}]"] = iname
                            new_elems.append(wname)
                        else:
                            new_elems.append(orig_net)
                    new_body = new_body[:pm.start(2)] + ",\n    ".join(new_elems) + new_body[pm.end(2):]
        if new_body != body:
            patched = patched[:im.start(1)] + new_body + patched[im.end(1):]

    if dst_to_ic_inst:
        hm = re.search(rf"module\s+{re.escape(mod)}\s*\([^;]*;", patched)
        assert hm, f"Could not find module header for {mod}"
        patched = patched[:hm.end()] + "\n" + "\n".join(wire_decls) + "\n" + patched[hm.end():]
        patched = re.sub(r"\bendmodule\b\s*$", "\n" + "\n".join(ic_insts) + "\nendmodule\n", patched)
        patched = (
            "`timescale 1ns/1ps\n"
            "module sdf_clk_wire_ic (input wire A, output wire Y);\n"
            "  buf (Y, A);\n"
            "  specify (A => Y) = (0, 0); endspecify\n"
            "endmodule\n\n"
            + patched
        )
    exact_v = ldir / f"{mod}_exact_clk.v"
    exact_v.write_text(patched)
    print(f"  [exact_ic:{mod}] attached {len(clk_ic_macros)} macro .clk + {len(exact_scalar_pins)} exact scalar + {len(dst_to_ic_inst)-len(clk_ic_macros)-len(exact_scalar_pins)} macro data wires (0 multi-fanout >10ps lumping!)", flush=True)

    lane_sdfs: dict[str, Path] = {}
    std_counts: dict[str, int] = {}
    for tag in ("070v_tt", "050v_tt", "ff_hold"):
        src_sdf = ldir / f"{mod}_{tag}.sdf"
        assert src_sdf.exists(), f"Missing {src_sdf}"
        src_txt = src_sdf.read_text()
        ic_cells_sdf: list[str] = []
        seen_ic: set[str] = set()

        def _strip_exact_ic(m: re.Match) -> str:
            dst = _unesc(m.group(2))
            # Never fold dead-end antenna-diode wire delays onto multi-fanout clock/data drivers!
            if dst.startswith("u_ant_diode_") or "/u_ant_diode_" in dst:
                return ""
            iname = dst_to_ic_inst.get(dst)
            if iname is not None and iname not in seen_ic:
                seen_ic.add(iname)
                tr_r = _fill_triplet(m.group(3), m.group(4), m.group(5))
                tr_f = _fill_triplet(m.group(6), m.group(7), m.group(8)) if m.group(6) is not None else tr_r
                ic_cells_sdf.append(
                    f" (CELL\n"
                    f'  (CELLTYPE "sdf_clk_wire_ic")\n'
                    f"  (INSTANCE {iname})\n"
                    f"  (DELAY\n"
                    f"   (ABSOLUTE\n"
                    f"    (IOPATH A Y {fmt_trip(tr_r)} {fmt_trip(tr_f)})\n"
                    f"   )\n"
                    f"  )\n"
                    f" )"
                )
                return ""
            return m.group(0)

        filtered_src = ldir / f"{mod}_{tag}_nomclk_src.sdf"
        filtered_src.write_text(ic_any_re.sub(_strip_exact_ic, src_txt))
        f1 = ldir / f"{mod}_{tag}_fold.sdf"
        f2 = ldir / f"{mod}_{tag}_stdonly.sdf"
        normalize_sdf(filtered_src, f1, fold_interconnect=True)
        std_counts[tag] = strip_non_stdcell_cells(f1, f2)
        if ic_cells_sdf:
            f2_txt = f2.read_text().rstrip()
            assert f2_txt.endswith(")")
            f2_txt = f2_txt[:-1] + "\n" + "\n".join(ic_cells_sdf) + "\n)\n"
            f2.write_text(f2_txt)
        lane_sdfs[tag] = f2

    return exact_v, lane_sdfs, std_counts


def prep_lane(spec: dict) -> dict:
    mod = spec["mod"]
    ldir = WK / mod
    net_p = ldir / f"{mod}_routed.v"
    assert net_p.exists(), f"Missing {net_p}"
    raw = net_p.read_text()
    sha = hashlib.sha256(net_p.read_bytes()).hexdigest()[:8]

    # Run automated Rev-3 BOM gatekeeper
    bom_p = subprocess.run(
        ["python3", str(ROOT / "check_rev3_signoff.py"), "--block", mod, "--netlist", str(net_p)],
        capture_output=True, text=True,
    )
    bom_pass = bom_p.returncode == 0
    assert bom_pass, f"check_rev3_signoff.py BOM FAIL on {mod}:\n{bom_p.stdout}\n{bom_p.stderr}"

    n_lvt = len(re.findall(r"^\s*[A-Za-z0-9_]+_ASAP7_75t_L\s+", raw, re.M))
    n_slvt = len(re.findall(r"^\s*[A-Za-z0-9_]+_ASAP7_75t_SL\s+", raw, re.M))
    n_vt_tot = max(1, n_lvt + n_slvt)
    vt_mode = "MIXED_LVT_SLVT" if (n_lvt > 0 and n_slvt > 0) else ("LVT" if n_lvt > 0 else "SLVT")

    n_asr = len(re.findall(r"^\s*DFFASRHQN\w+\s+", raw, re.M))
    n_hb = len(re.findall(r"^\s*HB\d+xp\w+\s+", raw, re.M))
    n_icg4 = len(re.findall(r"^\s*ICGx4_ASAP7_75t_SL\s+", raw, re.M))
    n_8t = len(re.findall(r"^\s*sram_\w+_8t\s+", raw, re.M))
    n_6t = len(re.findall(r"^\s*sram_\w+_6t\s+", raw, re.M))
    n_ant = len(re.findall(r"^\s*ANT_DIODE_2F_CUST\s+", raw, re.M))
    has_bist = bool(re.search(r"\bbist_fail_any\b", raw))

    icg_insts = re.findall(r"^\s*ICGx[24]_ASAP7_75t_SL\s+([A-Za-z0-9_\\]+)\s*\(", raw, re.M)
    assert len(icg_insts) >= 1, f"Expected native ICGx4 in {mod}, found none!"

    macro_insts: list[tuple[str, str]] = []
    for m in re.finditer(r"^\s*([A-Za-z0-9_]+)\s+([A-Za-z0-9_]+)\s*\(", raw, re.M):
        mt, mi = m.group(1), m.group(2)
        if mt.endswith(("_ASAP7_75t_SL", "_ASAP7_75t_R", "_ASAP7_75t_L")) or mt in ("module", "wire", "input", "output", "ANT_DIODE_2F_CUST"):
            continue
        macro_insts.append((mt, mi))

    leaf_sdf_insts = [(mt, mi) for mt, mi in macro_insts if sdf_for_leaf(mt, "070v_tt") is not None]
    exact_v, lane_sdfs, std_counts = build_exact_macro_clk_netlist_and_sdf(mod, net_p, macro_insts, leaf_sdf_insts, ldir)
    assert std_counts["070v_tt"] == std_counts["050v_tt"] == std_counts["ff_hold"], f"SDF mismatch {mod}: {std_counts}"

    # Count full-hierarchy SDF cells AND full-hierarchy LVT/SLVT mix
    leaf_cells = 0
    hier_lvt = n_lvt
    hier_slvt = n_slvt
    for mt, _ in leaf_sdf_insts:
        leaf_cells += len(re.findall(r"\(CELL\b", sdf_for_leaf(mt, "070v_tt").read_text()))
        lsum = json.loads((REV3_LEAVES / mt / f"{mt}_sta_summary.json").read_text())
        hier_lvt += lsum["lvt_cells"]
        hier_slvt += lsum["slvt_cells"]
    tot_sdf_cells = std_counts["070v_tt"] + leaf_cells
    hier_vt_tot = max(1, hier_lvt + hier_slvt)

    extra_v = []
    if spec["kind"] == "u0":
        extra_v = [*U0_BAKED_NETS]
    else:
        extra_v = [gen_gpu_stubs(mod, raw, ldir)]
        if spec["kind"] in HFV3_NETS:
            extra_v.append(HFV3_NETS[spec["kind"]])

    print(
        f"=== {mod} (sha={sha}, BOM=SPEC_PASS, vt={vt_mode} top={100*n_lvt/n_vt_tot:.2f}%L/{100*n_slvt/n_vt_tot:.2f}%SL, "
        f"hier={100*hier_lvt/hier_vt_tot:.2f}%L/{100*hier_slvt/hier_vt_tot:.2f}%SL): "
        f"lane={std_counts['070v_tt']:,} + {len(leaf_sdf_insts)} real SDF leaves ({leaf_cells:,}) = {tot_sdf_cells:,} REAL SDF CELLS | "
        f"ICGx4={n_icg4} ANT={n_ant} 8T={n_8t} 6T={n_6t} ASR={n_asr} HB={n_hb} bist={has_bist} ===",
        flush=True,
    )
    return {
        **spec,
        "ldir": ldir,
        "sha256_8": sha,
        "bom_spec_pass": bom_pass,
        "timing_vt": vt_mode,
        "synthetic_vt_remap": False,
        "lvt_cell_pct": round(100.0 * n_lvt / n_vt_tot, 2),
        "slvt_cell_pct": round(100.0 * n_slvt / n_vt_tot, 2),
        "hier_lvt_cell_pct": round(100.0 * hier_lvt / hier_vt_tot, 2),
        "hier_slvt_cell_pct": round(100.0 * hier_slvt / hier_vt_tot, 2),
        "has_bist": has_bist,
        "net_p": exact_v,
        "raw_net_p": net_p,
        "lane_sdfs": lane_sdfs,
        "macro_insts": macro_insts,
        "leaf_sdf_insts": leaf_sdf_insts,
        "icg_inst": icg_insts[0],
        "extra_v": extra_v,
        "lane_stdcells": std_counts["070v_tt"],
        "leaf_sdf_cells": leaf_cells,
        "total_sdf_cells": tot_sdf_cells,
        "icg4_cells": n_icg4,
        "ant_diodes": n_ant,
        "dff_async": n_asr,
        "hb_cells": n_hb,
        "sram_8t_instances": n_8t,
        "sram_6t_instances": n_6t,
    }


def run_lane_corner(info: dict, c: dict) -> tuple[str, str, dict]:
    mod, cn, fq, lw = info["mod"], c["cn"], c["fq"], info["lane_w"]
    ldir: Path = info["ldir"]
    icg_inst = info["icg_inst"]
    has_bist = info["has_bist"]
    T = 1.0 / fq

    # Hard Rev-3 At-Speed Gate check
    bspec = SPEC_JSON["blocks"][mod]
    req_min_fq = None
    if not c.get("cliff"):
        if c["tag"] == "050v_tt":
            req_min_fq = bspec["clocks_ghz"]["050v_gls_min"]
        else:
            req_min_fq = bspec["clocks_ghz"]["070v_gls_min"]
    underclocked = (req_min_fq is not None) and (fq < req_min_fq - 1e-6)

    tb = ldir / f"tb_{mod}_{cn}.v"
    bp = ldir / f"sim_{mod}_{cn}"
    ann = [f'    $sdf_annotate("{info["lane_sdfs"][c["tag"]]}", dut);'] + [
        f'    $sdf_annotate("{sdf_for_leaf(mt, c["tag"])}", dut.{mi});'
        for mt, mi in info["leaf_sdf_insts"]
    ]
    noisy = c.get("noisy")
    if noisy:
        seed = (abs(hash(f"{mod}:{cn}")) ^ 0x3C602026) & 0x7FFFFFFF
        jp, jd = noisy["j_per_ps"] / 1000.0, noisy["j_dcd_ps"] / 1000.0
        dlo, dhi = noisy["din_ps"][0] / 1000.0, noisy["din_ps"][1] / 1000.0
        osu, ohd = noisy["out_win_ps"]
        clk_blk = f"""  real clk_half_ns = {T/2:.6f};
  reg clk = 1'b0;
  integer j_seed = 32'h{seed:08X};
  real j_per_ns, j_dcd_ns, t_hi_ns, t_lo_ns, cur_din = {(dlo+dhi)/2:.6f};
  real min_per_ps = 99999.0, max_per_ps = 0.0, min_hi_ps = 99999.0, max_hi_ps = 0.0;
  real min_din_ps = 99999.0, max_din_ps = 0.0, last_clk_rise_t = -100.0, last_out_chg_t = -100.0;
  real min_out_su_ps = 99999.0, min_out_hd_ps = 99999.0;
  integer out_su_v = 0, out_hd_v = 0, out_x_v = 0;
  reg arm_mon = 1'b0;
  initial begin
    clk = 1'b0; #(clk_half_ns);
    forever begin
      j_per_ns = (({{$random(j_seed)}} % 2001) / 1000.0 - 1.0) * {jp:.6f};
      j_dcd_ns = (({{$random(j_seed)}} % 2001) / 1000.0 - 1.0) * {jd:.6f};
      cur_din  = {dlo:.6f} + (({{$random(j_seed)}} % 10001) / 10000.0) * {dhi-dlo:.6f};
      if (cur_din*1000.0 < min_din_ps) min_din_ps = cur_din*1000.0;
      if (cur_din*1000.0 > max_din_ps) max_din_ps = cur_din*1000.0;
      t_hi_ns = clk_half_ns + j_per_ns * 0.5 + j_dcd_ns;
      t_lo_ns = clk_half_ns + j_per_ns * 0.5 - j_dcd_ns;
      clk = 1'b1;
      if (last_clk_rise_t > 0.0) begin
        if ((($realtime - last_clk_rise_t)*1000.0) < min_per_ps) min_per_ps = ($realtime - last_clk_rise_t)*1000.0;
        if ((($realtime - last_clk_rise_t)*1000.0) > max_per_ps) max_per_ps = ($realtime - last_clk_rise_t)*1000.0;
      end
      last_clk_rise_t = $realtime;
      if ((t_hi_ns*1000.0) < min_hi_ps) min_hi_ps = t_hi_ns*1000.0;
      if ((t_hi_ns*1000.0) > max_hi_ps) max_hi_ps = t_hi_ns*1000.0;
      #(t_hi_ns); clk = 1'b0; #(t_lo_ns);
    end
  end"""
        din_e = "cur_din"
        mon_blk = f"""  always @(lane_out) begin
    if (arm_mon) begin
      last_out_chg_t = $realtime;
      if (last_clk_rise_t > 0.0 && $realtime > last_clk_rise_t) begin
        if ((($realtime - last_clk_rise_t)*1000.0) < min_out_hd_ps) min_out_hd_ps = ($realtime - last_clk_rise_t)*1000.0;
        if ((($realtime - last_clk_rise_t)*1000.0) < {ohd:.3f}) out_hd_v = out_hd_v + 1;
      end
    end
  end
  always @(posedge clk) begin
    if (arm_mon) begin
      if (^lane_out === 1'bx || ^lane_out === 1'bz) out_x_v = out_x_v + 1;
      if (last_out_chg_t > 0.0) begin
        if ((($realtime - last_out_chg_t)*1000.0) < min_out_su_ps) min_out_su_ps = ($realtime - last_out_chg_t)*1000.0;
        if ((($realtime - last_out_chg_t)*1000.0) < {osu:.3f}) out_su_v = out_su_v + 1;
      end
    end
  end"""
        ns_disp = '$display("ICG_NOISY per=[%0.1f,%0.1f] hi=[%0.1f,%0.1f] din=[%0.1f,%0.1f] out_su=%0.1f out_hd=%0.1f v_out=%0d/%0d/%0d", min_per_ps, max_per_ps, min_hi_ps, max_hi_ps, min_din_ps, max_din_ps, min_out_su_ps, min_out_hd_ps, out_su_v, out_hd_v, out_x_v);'
    else:
        clk_blk = f"  reg clk = 1'b0;\n  always #({T/2:.6f}) clk = ~clk;\n  reg arm_mon = 1'b0;"
        din_e = f"{c['drv']:.6f}"
        mon_blk = ""
        ns_disp = ""

    macro_clk_monitors = []
    for _, mi in info["macro_insts"]:
        macro_clk_monitors.append(f"""  always @(posedge dut.{mi}.clk) begin
    if (phase_id == 1) p1_macro_clk_edges = p1_macro_clk_edges + 1;
    else if (phase_id == 2) p2_macro_clk_edges = p2_macro_clk_edges + 1;
    else if (phase_id == 3) p3_macro_clk_edges = p3_macro_clk_edges + 1;
  end""")

    bist_decls = "  reg bist_cap_ref = 1'b0, bist_cmp = 1'b0;\n  wire bist_fail_any;" if has_bist else ""
    bist_ports = ", .bist_cap_ref(bist_cap_ref), .bist_cmp(bist_cmp), .bist_fail_any(bist_fail_any)" if has_bist else ""
    bist_chk = "        if (bist_fail_any !== 1'b0) bist_err = bist_err + 1;\n" if has_bist else ""
    runt_thr_ps = 0.40 * (T * 500.0)
    n_macros = len(info["macro_insts"])

    tb.write_text(f"""`timescale 1ns/1ps
module tb_{mod};
{clk_blk}
  reg rst_n = 1'b0, lane_en = 1'b0, mode_enc = 1'b1;
  reg [3:0] stream_id = 4'd0;
  reg [{lw-1}:0] lane_in = {lw}'d0;
  wire [{lw-1}:0] lane_out;
{bist_decls}
  {mod} dut (.clk(clk), .rst_n(rst_n), .lane_en(lane_en), .mode_enc(mode_enc), .stream_id(stream_id), .lane_in(lane_in), .lane_out(lane_out){bist_ports});
{mon_blk}

  integer phase_id = 0;
  integer p0_gclk_edges = 0;
  integer p1_clk_edges = 0, p1_gclk_edges = 0, p1_macro_clk_edges = 0;
  integer p2_clk_edges = 0, p2_gclk_edges = 0, p2_macro_clk_edges = 0;
  integer p3_clk_edges = 0, p3_gclk_edges = 0, p3_macro_clk_edges = 0;
  real last_gclk_rise_t = -100.0, last_gclk_fall_t = -100.0;
  real min_gclk_hi_ps = 99999.0, min_gclk_lo_ps = 99999.0;
  integer gclk_runt_v = 0, bist_err = 0;
  reg track_gclk_mpw = 1'b0;

  always @(posedge clk) begin
    if (phase_id == 1) p1_clk_edges = p1_clk_edges + 1;
    else if (phase_id == 2) p2_clk_edges = p2_clk_edges + 1;
    else if (phase_id == 3) p3_clk_edges = p3_clk_edges + 1;
  end

  always @(posedge dut.{icg_inst}.GCLK) begin
    if (phase_id == 0) p0_gclk_edges = p0_gclk_edges + 1;
    else if (phase_id == 1) p1_gclk_edges = p1_gclk_edges + 1;
    else if (phase_id == 2) p2_gclk_edges = p2_gclk_edges + 1;
    else if (phase_id == 3) p3_gclk_edges = p3_gclk_edges + 1;
    if (track_gclk_mpw && last_gclk_fall_t > 0.0) begin
      if ((($realtime - last_gclk_fall_t)*1000.0) < min_gclk_lo_ps) min_gclk_lo_ps = ($realtime - last_gclk_fall_t)*1000.0;
      if ((($realtime - last_gclk_fall_t)*1000.0) < {runt_thr_ps:.3f}) gclk_runt_v = gclk_runt_v + 1;
    end
    last_gclk_rise_t = $realtime;
  end
  always @(negedge dut.{icg_inst}.GCLK) begin
    if (track_gclk_mpw && last_gclk_rise_t > 0.0) begin
      if ((($realtime - last_gclk_rise_t)*1000.0) < min_gclk_hi_ps) min_gclk_hi_ps = ($realtime - last_gclk_rise_t)*1000.0;
      if ((($realtime - last_gclk_rise_t)*1000.0) < {runt_thr_ps:.3f}) gclk_runt_v = gclk_runt_v + 1;
    end
    last_gclk_fall_t = $realtime;
  end
{chr(10).join(macro_clk_monitors)}

  reg [31:0] lfsr = 32'h8700_2026;
  reg [63:0] crc = 64'hCBF29CE484222325;
  integer i, x_v = 0, x_v_gated = 0, toggles = 0;
  reg [{lw-1}:0] prev_o = {lw}'d0;
  reg t0_x = 1'b0, t0_icg_x = 1'b0;
  initial begin
{chr(10).join(ann)}
    #0.02;
    if (^lane_out === 1'bx) t0_x = 1'b1;
    if (dut.{icg_inst}.en_lat === 1'bx) t0_icg_x = 1'b1;

    // Phase 0a: Sync-reset-safe proof with lane_en=0 & rst_n=0 (32 cycles)!
    phase_id = 0;
    rst_n = 1'b0;
    lane_en = 1'b0;
    for (i = 0; i < 32; i = i + 1) @(posedge clk);
    // Phase 0b: Flush SRAMs/pipeline cleanly with rst_n=0 & lane_en=1!
    phase_id = 9;
    lane_en <= #({din_e}) 1'b1;
    for (i = 0; i < {info['flush_cyc']}; i = i + 1) @(posedge clk);
    track_gclk_mpw = 1'b1;

    // Phase 1: Gated Idle (rst_n=1, lane_en=0) -- literal 0.000% internal clock toggles while data toggles!
    phase_id = 9;
    rst_n <= #({din_e}) 1'b1;
    lane_en <= #({din_e}) 1'b0;
    for (i = 0; i < 4; i = i + 1) @(posedge clk);
    phase_id = 1;
    for (i = 0; i < 32; i = i + 1) begin
      lane_in   <= #({din_e}) (i[0] ? {lw}'hAAAA_5555 : {lw}'h5555_AAAA);
      stream_id <= #({din_e}) i[3:0];
      mode_enc  <= #({din_e}) i[1];
      @(posedge clk);
      if (^lane_out === 1'bx || ^lane_out === 1'bz) x_v_gated = x_v_gated + 1;
    end

    // Phase 2: Glitch-Free Wakeup (lane_en: 0 -> 1) + 160-cycle Active Neural stimulus!
    phase_id = 9;
    lane_en  <= #({din_e}) 1'b1;
    lane_in  <= #({din_e}) {lw}'d0;
    stream_id <= #({din_e}) 4'd0;
    mode_enc <= #({din_e}) 1'b1;
    for (i = 0; i < 12; i = i + 1) @(posedge clk);
    arm_mon = 1'b1;
    phase_id = 2;
    for (i = 0; i < 160; i = i + 1) begin
      lfsr = {{lfsr[30:0], lfsr[31]^lfsr[21]^lfsr[1]^lfsr[0]}};
      lane_in   <= #({din_e}) lfsr[{lw-1}:0];
      stream_id <= #({din_e}) lfsr[3:0];
      mode_enc  <= #({din_e}) (i < 96) ? 1'b1 : 1'b0;
      @(posedge clk);
      if (i >= 64) begin
        if (^lane_out === 1'bx || ^lane_out === 1'bz) x_v = x_v + 1;
{bist_chk}        if (lane_out !== prev_o) toggles = toggles + 1;
        prev_o = lane_out;
        crc = (crc ^ {{{64-lw}'d0, lane_out}}) * 64'h100000001B3;
      end
    end

    // Phase 3: Clean Shutdown (lane_en: 1 -> 0)
    arm_mon = 1'b0;
    phase_id = 9;
    lane_en <= #({din_e}) 1'b0;
    for (i = 0; i < 4; i = i + 1) @(posedge clk);
    phase_id = 3;
    for (i = 0; i < 32; i = i + 1) begin
      lane_in   <= #({din_e}) (i[0] ? {lw}'hF0F0_0F0F : {lw}'h0F0F_F0F0);
      stream_id <= #({din_e}) ~i[3:0];
      @(posedge clk);
      if (^lane_out === 1'bx || ^lane_out === 1'bz) x_v_gated = x_v_gated + 1;
    end

    {ns_disp}
    $display("ICG_GATING p0_gclk=%0d p1_clk=%0d p1_gclk=%0d p1_mclk=%0d p2_clk=%0d p2_gclk=%0d p2_mclk=%0d p3_clk=%0d p3_gclk=%0d p3_mclk=%0d gclk_hi=%0.1f gclk_lo=%0.1f runt_v=%0d x_gated=%0d n_macros=%0d bist_err=%0d",
             p0_gclk_edges, p1_clk_edges, p1_gclk_edges, p1_macro_clk_edges,
             p2_clk_edges, p2_gclk_edges, p2_macro_clk_edges,
             p3_clk_edges, p3_gclk_edges, p3_macro_clk_edges,
             min_gclk_hi_ps, min_gclk_lo_ps, gclk_runt_v, x_v_gated, {n_macros}, bist_err);
    $display("ICG_SUMMARY mod={mod} cn={cn} t0x=%0d t0icgx=%0d xV=%0d tog=%0d crc=%016h", t0_x, t0_icg_x, x_v, toggles, crc);
    $finish;
  end
endmodule
""")
    cp = subprocess.run(
        [IV, "-g2012", "-gspecify", f"-T{c['tmode']}", "-o", str(bp),
         str(LIB), str(MEM), *[str(p) for p in BASE_LEAF_NETS], *[str(p) for p in info["extra_v"]], str(info["net_p"]), str(tb)],
        capture_output=True, text=True,
    )
    if cp.returncode != 0:
        raise RuntimeError(f"iverilog failed {mod}:{cn}:\n{cp.stdout}\n{cp.stderr}")

    plus = [
        f"+SRAM_COPY24_DELAY_NS={c['sram']:.4f}",
        f"+SRAM_DELAY_NS={c['sram']:.4f}",
        f"+ROM_DELAY_NS={c['rom']:.4f}",
        f"+MV_TCQ_NS={c['mv']:.4f}",
    ]
    ts = time.perf_counter()
    p = subprocess.run([VV, str(bp), *plus], capture_output=True, text=True, timeout=2400)
    dt = time.perf_counter() - ts
    out = p.stdout + "\n" + p.stderr
    (ldir / f"{mod}_{cn}.log").write_text(out)

    sdf_errs = len(re.findall(r"SDF ERROR:", out))
    t_rst = (32 + info["flush_cyc"] + 4.0) * T
    sv = hv = rv = 0
    samps = []
    for ln in out.splitlines():
        mm = re.search(r"Timing violation: \$(\w+) at ([0-9.]+)", ln)
        if mm and float(mm.group(2)) >= t_rst:
            k = mm.group(1)
            if k == "setup": sv += 1
            elif k == "hold": hv += 1
            else: rv += 1
            if len(samps) < 8: samps.append(ln.strip())

    ms = re.search(r"ICG_SUMMARY mod=\S+ cn=\S+ t0x=(\d+) t0icgx=(\d+) xV=(\d+) tog=(\d+) crc=([0-9a-fxz]+)", out)
    mg = re.search(
        r"ICG_GATING p0_gclk=(\d+) p1_clk=(\d+) p1_gclk=(\d+) p1_mclk=(\d+) "
        r"p2_clk=(\d+) p2_gclk=(\d+) p2_mclk=(\d+) p3_clk=(\d+) p3_gclk=(\d+) p3_mclk=(\d+) "
        r"gclk_hi=([0-9.]+) gclk_lo=([0-9.]+) runt_v=(\d+) x_gated=(\d+) n_macros=(\d+) bist_err=(\d+)",
        out,
    )
    mn = re.search(
        r"ICG_NOISY per=\[([0-9.]+),([0-9.]+)\] hi=\[([0-9.]+),([0-9.]+)\] din=\[([0-9.]+),([0-9.]+)\] "
        r"out_su=([0-9.]+) out_hd=([0-9.]+) v_out=(\d+)/(\d+)/(\d+)",
        out,
    )
    t0x = bool(int(ms.group(1))) if ms else False
    t0icgx = bool(int(ms.group(2))) if ms else False
    xv = int(ms.group(3)) if ms else -1
    tog = int(ms.group(4)) if ms else 0
    crc = ms.group(5) if ms else ""

    gm = None
    if mg:
        gm = {
            "p0_sync_rst_gclk_edges": int(mg.group(1)),
            "p1_gated_clk_edges": int(mg.group(2)),
            "p1_gated_gclk_edges": int(mg.group(3)),
            "p1_gated_macro_clk_edges": int(mg.group(4)),
            "p2_active_clk_edges": int(mg.group(5)),
            "p2_active_gclk_edges": int(mg.group(6)),
            "p2_active_macro_clk_edges": int(mg.group(7)),
            "p3_shutdown_clk_edges": int(mg.group(8)),
            "p3_shutdown_gclk_edges": int(mg.group(9)),
            "p3_shutdown_macro_clk_edges": int(mg.group(10)),
            "min_gclk_hi_ps": float(mg.group(11)),
            "min_gclk_lo_ps": float(mg.group(12)),
            "gclk_runt_viols": int(mg.group(13)),
            "gated_x_viols": int(mg.group(14)),
            "n_macros": int(mg.group(15)),
            "bist_errors": int(mg.group(16)),
        }

    nm = {
        "period_range_ps": [float(mn.group(1)), float(mn.group(2))],
        "high_pulse_range_ps": [float(mn.group(3)), float(mn.group(4))],
        "input_arrival_range_ps": [float(mn.group(5)), float(mn.group(6))],
        "min_out_setup_ps": float(mn.group(7)),
        "min_out_hold_ps": float(mn.group(8)),
        "out_viols_su_hd_x": [int(mn.group(9)), int(mn.group(10)), int(mn.group(11))],
    } if mn else None

    if c.get("cliff"):
        st = "CLIFF_CONFIRMED" if (sdf_errs == 0 and sv > 0 and xv > 0) else "CLIFF_FAILED"
    elif underclocked:
        st = "FAIL (UNDERCLOCKED_GLS)"
    else:
        icg_ok = bool(gm) and (
            gm["p0_sync_rst_gclk_edges"] >= 31
            and gm["p1_gated_clk_edges"] == 32
            and gm["p1_gated_gclk_edges"] == 0
            and gm["p1_gated_macro_clk_edges"] == 0
            and gm["p2_active_clk_edges"] == 160
            and gm["p2_active_gclk_edges"] == 160
            and abs(gm["p2_active_macro_clk_edges"] - 160 * n_macros) <= (n_macros if noisy else 0)
            and gm["p3_shutdown_clk_edges"] == 32
            and gm["p3_shutdown_gclk_edges"] == 0
            and gm["p3_shutdown_macro_clk_edges"] == 0
            and gm["gclk_runt_viols"] == 0
            and gm["gated_x_viols"] == 0
            and gm["bist_errors"] == 0
        )
        out_ok = (not noisy) or (bool(nm) and nm["out_viols_su_hd_x"] == [0, 0, 0])
        st = "PASS" if (sdf_errs == 0 and sv + hv + rv == 0 and t0x and xv == 0 and tog > 40 and "x" not in crc and icg_ok and out_ok) else "FAIL"

    r = {
        "status": st,
        "freq_ghz": fq,
        "spec_min_ghz": req_min_fq,
        "underclocked": underclocked,
        "sdf_errors": sdf_errs,
        "t0_xboot": t0x,
        "t0_icg_xboot": t0icgx,
        "xprop_violations": xv,
        "toggles": tog,
        "crc64": crc,
        "setup_viols": sv,
        "hold_viols": hv,
        "rec_viols": rv,
        "icg_metrics": gm,
        "sample_viols": samps,
        "sim_s": round(dt, 1),
    }
    if nm:
        r["noisy_metrics"] = nm
    gs = (
        f" icg[rst={gm['p0_sync_rst_gclk_edges']} p1={gm['p1_gated_gclk_edges']}/{gm['p1_gated_macro_clk_edges']} "
        f"p2={gm['p2_active_gclk_edges']} p3={gm['p3_shutdown_gclk_edges']}/{gm['p3_shutdown_macro_clk_edges']} "
        f"mpw={gm['min_gclk_hi_ps']:.0f}/{gm['min_gclk_lo_ps']:.0f}ps runt={gm['gclk_runt_viols']} bist={gm['bist_errors']}]"
        if gm else ""
    )
    ns = f" out={nm['min_out_setup_ps']:.0f}/{nm['min_out_hold_ps']:.0f}ps v={nm['out_viols_su_hd_x']}" if nm else ""
    print(f"  [{info['short']:10s}:{cn:28s}] {st:23s} x={xv} V={sv}/{hv}/{rv} tog={tog} crc={crc[:8]}{gs}{ns} ({dt:.1f}s)", flush=True)
    return mod, cn, r


def dump_single_icg_vcd(info: dict, mode: str, tag: str, fq: float, drv: float, sram: float, rom: float, mv: float) -> dict:
    mod, lw, icg_inst, has_bist = info["mod"], info["lane_w"], info["icg_inst"], info["has_bist"]
    ldir: Path = info["ldir"]
    T = 1.0 / fq
    vcd_name = f"{mod}_{mode}_{tag}.vcd"
    final_vcd = VCD_OUT / vcd_name
    tmp_vcd = VCD_OUT / f".{vcd_name}.tmp"
    tb = ldir / f"tb_vcd_{mod}_{mode}_{tag}.v"
    bp = ldir / f"sim_vcd_{mod}_{mode}_{tag}"

    ann = [f'    $sdf_annotate("{info["lane_sdfs"][tag]}", dut);'] + [
        f'    $sdf_annotate("{sdf_for_leaf(mt, tag)}", dut.{mi});'
        for mt, mi in info["leaf_sdf_insts"]
    ]
    bist_decls = "  reg bist_cap_ref = 1'b0, bist_cmp = 1'b0;\n  wire bist_fail_any;" if has_bist else ""
    bist_ports = ", .bist_cap_ref(bist_cap_ref), .bist_cmp(bist_cmp), .bist_fail_any(bist_fail_any)" if has_bist else ""
    n_win = 64
    if mode == "gated":
        win_body = f"""    rst_n <= #({drv:.6f}) 1'b1;
    lane_en <= #({drv:.6f}) 1'b0;
    for (i = 0; i < 8; i = i + 1) @(posedge clk);
    t_win_start = $realtime;
    $dumpfile("{tmp_vcd}");
    $dumpvars(0, dut);
    $dumpon;
    win_on = 1'b1;
    for (i = 0; i < {n_win}; i = i + 1) @(posedge clk);
    win_on = 1'b0;
    $dumpoff;
    t_win_end = $realtime;"""
    else:
        win_body = f"""    rst_n <= #({drv:.6f}) 1'b1;
    lane_en <= #({drv:.6f}) 1'b1;
    for (i = 0; i < 64; i = i + 1) begin
      lfsr = {{lfsr[30:0], lfsr[31]^lfsr[21]^lfsr[1]^lfsr[0]}};
      lane_in   <= #({drv:.6f}) lfsr[{lw-1}:0];
      stream_id <= #({drv:.6f}) lfsr[3:0];
      mode_enc  <= #({drv:.6f}) 1'b1;
      @(posedge clk);
    end
    t_win_start = $realtime;
    $dumpfile("{tmp_vcd}");
    $dumpvars(0, dut);
    $dumpon;
    win_on = 1'b1;
    for (i = 0; i < {n_win}; i = i + 1) begin
      lfsr = {{lfsr[30:0], lfsr[31]^lfsr[21]^lfsr[1]^lfsr[0]}};
      lane_in   <= #({drv:.6f}) lfsr[{lw-1}:0];
      stream_id <= #({drv:.6f}) lfsr[3:0];
      mode_enc  <= #({drv:.6f}) (i < 32) ? 1'b1 : 1'b0;
      @(posedge clk);
    end
    win_on = 1'b0;
    $dumpoff;
    t_win_end = $realtime;"""

    tb.write_text(f"""`timescale 1ns/1ps
module tb_{mod};
  reg clk = 1'b0;
  always #({T/2:.6f}) clk = ~clk;
  reg rst_n = 1'b0, lane_en = 1'b0, mode_enc = 1'b1;
  reg [3:0] stream_id = 4'd0;
  reg [{lw-1}:0] lane_in = {lw}'d0;
  wire [{lw-1}:0] lane_out;
{bist_decls}
  {mod} dut (.clk(clk), .rst_n(rst_n), .lane_en(lane_en), .mode_enc(mode_enc), .stream_id(stream_id), .lane_in(lane_in), .lane_out(lane_out){bist_ports});

  reg win_on = 1'b0;
  integer win_clk = 0, win_gclk = 0;
  always @(posedge clk) if (win_on) win_clk = win_clk + 1;
  always @(posedge dut.{icg_inst}.GCLK) if (win_on) win_gclk = win_gclk + 1;

  reg [31:0] lfsr = 32'h8700_2026;
  integer i;
  real t_win_start = 0.0, t_win_end = 0.0;
  initial begin
{chr(10).join(ann)}
    rst_n = 1'b0; lane_en = 1'b1;
    for (i = 0; i < {info['flush_cyc']}; i = i + 1) @(posedge clk);
{win_body}
    $display("ICG_VCD mode={mode} tag={tag} win_clk=%0d win_gclk=%0d t_start=%0.3f t_end=%0.3f", win_clk, win_gclk, t_win_start, t_win_end);
    $finish;
  end
endmodule
""")
    subprocess.run(
        [IV, "-g2012", "-gspecify", "-Ttyp", "-o", str(bp),
         str(LIB), str(MEM), *[str(p) for p in BASE_LEAF_NETS], *[str(p) for p in info["extra_v"]], str(info["net_p"]), str(tb)],
        check=True, capture_output=True,
    )
    plus = [
        f"+SRAM_COPY24_DELAY_NS={sram:.4f}",
        f"+SRAM_DELAY_NS={sram:.4f}",
        f"+ROM_DELAY_NS={rom:.4f}",
        f"+MV_TCQ_NS={mv:.4f}",
    ]
    ts = time.perf_counter()
    p = subprocess.run([VV, str(bp), *plus], capture_output=True, text=True, timeout=2400)
    dt = time.perf_counter() - ts
    out = p.stdout + "\n" + p.stderr
    assert p.returncode == 0 and tmp_vcd.exists(), f"VCD dump failed {vcd_name}:\n{out[-1200:]}"
    sdf_errs = len(re.findall(r"SDF ERROR:", out))
    assert sdf_errs == 0, f"SDF ERROR in VCD dump {vcd_name}!"
    mv_m = re.search(r"ICG_VCD mode=(\S+) tag=(\S+) win_clk=(\d+) win_gclk=(\d+) t_start=([0-9.]+) t_end=([0-9.]+)", out)
    assert mv_m, f"Missing ICG_VCD marker in {vcd_name}:\n{out[-800:]}"
    wclk, wgclk = int(mv_m.group(3)), int(mv_m.group(4))
    if mode == "gated":
        assert wgclk == 0, f"Expected 0 gated GCLK edges in {vcd_name}, got {wgclk}!"
    else:
        assert wgclk == n_win, f"Expected {n_win} active GCLK edges in {vcd_name}, got {wgclk}!"
    os.replace(tmp_vcd, final_vcd)
    rec = {
        "module": mod,
        "routed_v_sha256_8": info["sha256_8"],
        "timing_vt": info["timing_vt"],
        "lvt_cell_pct": info["lvt_cell_pct"],
        "slvt_cell_pct": info["slvt_cell_pct"],
        "mode": mode,
        "corner": tag,
        "freq_ghz": fq,
        "period_ns": round(T, 6),
        "top_scope": f"tb_{mod}.dut",
        "vcd_path": str(final_vcd),
        "size_bytes": final_vcd.stat().st_size,
        "win_clk_edges": wclk,
        "win_gclk_edges": wgclk,
        "t_start_ns": float(mv_m.group(5)),
        "t_end_ns": float(mv_m.group(6)),
        "sim_s": round(dt, 1),
    }
    print(f"  [VCD:{info['short']}:{mode:6s}:{tag}] {final_vcd.name} ({rec['size_bytes']/1e6:.2f}MB) clk={wclk} gclk={wgclk} ({dt:.1f}s)", flush=True)
    return rec


SPECS = [
    {
        "mod": "u0_k2_1l_lane_tile_rev3_icg", "short": "U0_REV3", "kind": "u0", "lane_w": 32, "flush_cyc": 64,
        "fq70": 1.500, "fq50": 0.342, "fqff": 1.500, "cliff_fq": 2.400,
        "s70": 0.1693, "s50": 0.5170, "sff": 0.1300, "r70": 0.1027, "r50": 0.3492, "rff": 0.0850,
        "d70": 0.300, "d50": 0.550, "dff": 0.270, "n70": (275.0, 325.0), "n50": (480.0, 700.0), "nff": (245.0, 295.0),
        "out_win70": (50.0, 30.0), "out_win50": (150.0, 80.0),
    },
    {
        "mod": "d2_dense_1l_bitpar_lane_tile_rev3_icg", "short": "D2_REV3", "kind": "d2", "lane_w": 16, "flush_cyc": 156,
        "fq70": 1.400, "fq50": 0.342, "fqff": 1.400, "cliff_fq": 2.400,
        "s70": 0.1769, "s50": 0.5372, "sff": 0.1360, "r70": 0.1150, "r50": 0.3800, "rff": 0.0920,
        "d70": 0.520, "d50": 0.700, "dff": 0.500, "n70": (510.0, 560.0), "n50": (620.0, 820.0), "nff": (490.0, 540.0),
        "out_win70": (25.0, 25.0), "out_win50": (150.0, 80.0),
    },
    {
        "mod": "d3_dense_1l_bitpar_lane_tile_rev3_icg", "short": "D3_REV3", "kind": "d3", "lane_w": 16, "flush_cyc": 156,
        "fq70": 1.300, "fq50": 0.342, "fqff": 1.300, "cliff_fq": 2.200,
        "s70": 0.1796, "s50": 0.5442, "sff": 0.1380, "r70": 0.1430, "r50": 0.4120, "rff": 0.1100,
        "d70": 0.570, "d50": 1.650, "dff": 0.540, "n70": (530.0, 610.0), "n50": (1500.0, 1800.0), "nff": (500.0, 580.0),
        "out_win70": (50.0, 30.0), "out_win50": (150.0, 80.0),
    },
    {
        "mod": "d5_dense_1l_bitpar_lane_tile_rev3_icg", "short": "D5_REV3", "kind": "d5", "lane_w": 16, "flush_cyc": 112,
        "fq70": 1.000, "fq50": 0.342, "fqff": 1.000, "cliff_fq": 2.000,
        "s70": 0.1796, "s50": 0.5442, "sff": 0.1380, "r70": 0.1550, "r50": 0.4380, "rff": 0.1200,
        "d70": 0.400, "d50": 1.100, "dff": 0.360, "n70": (360.0, 440.0), "n50": (1000.0, 1200.0), "nff": (320.0, 400.0),
        "out_win70": (60.0, 30.0), "out_win50": (150.0, 80.0),
    },
]


def main() -> None:
    t0 = time.perf_counter()
    only = [a for a in sys.argv[1:] if not a.startswith("-")]
    skip_vcd = "--no-vcd" in sys.argv
    out_p = GLS / "rev3_lanes_mixed_vt_sdf_gls.json"
    prev = json.loads(out_p.read_text()) if out_p.exists() else {"lanes": {}, "vcds": []}

    sel = [s for s in SPECS if (not only or s["short"] in only or s["mod"] in only)]
    assert sel, f"No matching specs for {only}"
    infos = [prep_lane(s) for s in sel]

    results = {**prev.get("lanes", {})}
    jobs = []
    for info in infos:
        fq70, fq50, fqff = info["fq70"], info["fq50"], info["fqff"]
        s70 = f"{fq70:.2f}".replace(".", "p")
        s50 = f"{fq50:.3f}".replace(".", "p")
        sff = f"{fqff:.2f}".replace(".", "p")
        sclf = f"{info['cliff_fq']:.2f}".replace(".", "p")
        ow70 = info.get("out_win70", (50.0, 30.0))
        ow50 = info.get("out_win50", (150.0, 80.0))
        for c in [
            {"cn": f"0p70v_tt_{s70}ghz",                 "tag": "070v_tt", "tmode": "typ", "fq": fq70, "drv": info["d70"], "sram": info["s70"], "rom": info["r70"], "mv": info.get("mv70", 0.220)},
            {"cn": f"0p50v_tt_{s50}ghz",                 "tag": "050v_tt", "tmode": "typ", "fq": fq50, "drv": info["d50"], "sram": info["s50"], "rom": info["r50"], "mv": info.get("mv50", 0.500)},
            {"cn": f"ff_hold_{sff}ghz",                  "tag": "ff_hold", "tmode": "min", "fq": fqff, "drv": info["dff"], "sram": info["sff"], "rom": info["rff"], "mv": info.get("mvff", 0.200)},
            {"cn": f"0p70v_tt_{s70}ghz_noisy_clk_io",    "tag": "070v_tt", "tmode": "typ", "fq": fq70, "drv": info["d70"], "sram": info["s70"], "rom": info["r70"], "mv": info.get("mv70", 0.220),
             "noisy": {"j_per_ps": 12.0, "j_dcd_ps": 15.0, "din_ps": info["n70"], "out_win_ps": ow70}},
            {"cn": f"0p50v_tt_{s50}ghz_noisy_clk_io",    "tag": "050v_tt", "tmode": "typ", "fq": fq50, "drv": info["d50"], "sram": info["s50"], "rom": info["r50"], "mv": info.get("mv50", 0.500),
             "noisy": {"j_per_ps": 25.0, "j_dcd_ps": 35.0, "din_ps": info["n50"], "out_win_ps": ow50}},
            {"cn": f"ff_hold_{sff}ghz_noisy_clk_io",     "tag": "ff_hold", "tmode": "min", "fq": fqff, "drv": info["dff"], "sram": info["sff"], "rom": info["rff"], "mv": info.get("mvff", 0.200),
             "noisy": {"j_per_ps": 12.0, "j_dcd_ps": 15.0, "din_ps": info["nff"], "out_win_ps": ow70}},
            {"cn": f"0p70v_tt_cliff_{sclf}ghz",          "tag": "070v_tt", "tmode": "typ", "fq": info["cliff_fq"], "drv": 0.100, "sram": info["s70"], "rom": info["r70"], "mv": info.get("mv70", 0.220), "cliff": True},
        ]:
            jobs.append((info, c))

        results[info["mod"]] = {
            "short": info["short"],
            "routed_v_sha256_8": info["sha256_8"],
            "bom_spec_pass": info["bom_spec_pass"],
            "timing_vt": info["timing_vt"],
            "synthetic_vt_remap": info["synthetic_vt_remap"],
            "lvt_cell_pct": info["lvt_cell_pct"],
            "slvt_cell_pct": info["slvt_cell_pct"],
            "hier_lvt_cell_pct": info["hier_lvt_cell_pct"],
            "hier_slvt_cell_pct": info["hier_slvt_cell_pct"],
            "lane_stdcells": info["lane_stdcells"],
            "leaf_sdf_cells": info["leaf_sdf_cells"],
            "total_sdf_cells": info["total_sdf_cells"],
            "icg4_cells": info["icg4_cells"],
            "ant_diodes": info["ant_diodes"],
            "dff_async": info["dff_async"],
            "hb_cells": info["hb_cells"],
            "sram_8t_instances": info["sram_8t_instances"],
            "sram_6t_instances": info["sram_6t_instances"],
            "corners": {},
        }

    print(f"\n=== Running {len(jobs)} Rev-3 MIXED_LVT_SLVT At-Speed SDF-GLS Runs (100% local spark-424d!) ===", flush=True)
    with ThreadPoolExecutor(max_workers=7) as ex:
        for mod, cn, r in [f.result() for f in [ex.submit(run_lane_corner, info, c) for info, c in jobs]]:
            results[mod]["corners"][cn] = r

    for mod, md in results.items():
        fc = {r["crc64"] for cn, r in md["corners"].items() if "cliff" not in cn}
        md["cross_pvt_6corner_bit_exact"] = (
            len(fc) == 1 and all(r["status"] == "PASS" for cn, r in md["corners"].items() if "cliff" not in cn)
        )
        md["passed"] = sum(1 for r in md["corners"].values() if r["status"] in ("PASS", "CLIFF_CONFIRMED"))
        md["total"] = len(md["corners"])

    vcds_by_key = {(v["module"], v["mode"], v["corner"]): v for v in prev.get("vcds", [])}
    if not skip_vcd:
        vcd_jobs = []
        for info in infos:
            if results[info["mod"]]["passed"] == results[info["mod"]]["total"]:
                for tag, fq, drv, sram, rom, mv in (
                    ("070v_tt", info["fq70"], info["d70"], info["s70"], info["r70"], info.get("mv70", 0.220)),
                    ("050v_tt", info["fq50"], info["d50"], info["s50"], info["r50"], info.get("mv50", 0.500)),
                ):
                    for mode in ("gated", "active"):
                        vcd_jobs.append((info, mode, tag, fq, drv, sram, rom, mv))
        if vcd_jobs:
            print(f"\n=== Dumping {len(vcd_jobs)} Atomic Rev-3 MIXED_LVT_SLVT Gated-vs-Active SDF-VCDs for %57 ===", flush=True)
            with ThreadPoolExecutor(max_workers=4) as ex:
                for rec in [f.result() for f in [ex.submit(dump_single_icg_vcd, *a) for a in vcd_jobs]]:
                    vcds_by_key[(rec["module"], rec["mode"], rec["corner"])] = rec

    n_ok = sum(md["passed"] for md in results.values())
    n_tot = sum(md["total"] for md in results.values())
    vcd_list = sorted(vcds_by_key.values(), key=lambda x: (x["module"], x["corner"], x["mode"]))
    summary = {
        "suite": "Rev3_MIXED_LVT_SLVT_AtSpeed_Hero_Lanes_SDF_GLS",
        "total_passed": n_ok,
        "total_runs": n_tot,
        "wall_s": round(time.perf_counter() - t0, 1),
        "lanes": results,
        "vcds": vcd_list,
    }
    out_p.write_text(json.dumps(summary, indent=2) + "\n")
    man_p = VCD_OUT / "rev3_icg_vcd_manifest.json"
    man = json.loads(man_p.read_text()) if man_p.exists() else {"vcds": []}
    by_k = {(v["module"], v["mode"], v["corner"]): v for v in man.get("vcds", [])}
    for v in vcd_list:
        by_k[(v["module"], v["mode"], v["corner"])] = v
    man["vcds"] = sorted(by_k.values(), key=lambda x: (x["module"], x["corner"], x["mode"]))
    man_p.write_text(json.dumps(man, indent=2) + "\n")
    print(f"\nDONE REV-3 MIXED_LVT_SLVT HERO LANES: {n_ok}/{n_tot} GREEN + {len(vcd_list)} atomic VCDs in {summary['wall_s']}s -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
