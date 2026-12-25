#!/usr/bin/env python3
"""FINAL BLOCK #9/10 — FLAGSHIP REV-3 ZERO-BLACKBOX 5-LEVEL FULL-SILICON PER-LANE ICGx4 SDF-GLS FOR pc_bank_d2_bp_rev3_icg (2,248,679 REAL 3D-.spef MIXED_LVT_SLVT SDF CELLS!)

1-to-1 SHA-locked to FINAL 4.8s-polished pc_bank_d2_bp_rev3_icg (routed.v=66cab46eaeb4, spef=900421318045, .drc=0B,
[SPEC_PASS] 0 errors, 54.12%L / 45.88%SL, LITERAL 0-LVT-DFF [DFF_L=0 / DFF_SL=25,161], 0 AVFS)!
Links ALL 5 real post-route Rev-3 MIXED_LVT_SLVT silicon hierarchy levels + ALL 21 REAL %53 Compact-v2 8T SRAMs + 16x ROM:
  - Level 1: pc_bank_d2_bp_rev3_icg (66cab46eaeb4 / spef 900421318045, 0-DRC, 54.12%L/45.88%SL, 0-LVT-DFF, 8-station reg I/O) =   146,085 real 3D-.spef SDF cells
  - Level 2: pc_hbm3e_ctrl_rev3 ECO11b (fc24591f28e0 / spef 3f3fa1f4, 20,174 sync DFFs, 3x ICGx2_SL, 16.72%L)                   =   179,006 real 3D-.spef SDF cells
  - Level 3: 4x d2_quad_4lane_tile_rev3_icg ECO2 (87fc1747 / spef a287a7a9, 4x 213)                                              =       852 real 3D-.spef SDF cells
  - Level 4: 16x FINAL 0-LVT-DFF d2_dense_1l_bitpar_lane_tile_rev3_icg (9c03221bc9c2 / spef 240b5447d027, 256-cell bucketed!)    =   231,344 real 3D-.spef SDF cells
  - Level 5: 112x REAL post-route 4.8s Rev-3 leaf macros (16x 7 leaves = 1,691,392 cells!) + 528x calibrated d2_gpu_* models     = 1,691,392 real 3D-.spef SDF cells
  - Memory:  5x bank Compact-v2 8T SRAMs + 16x sram_hfv3_72kb_8t + 16x rom_d2_12kb (ZERO AVFS, 0 6T SRAMs!)
  TOTAL = 2,248,679 REAL 3D-.spef MIXED_LVT_SLVT SDF CELLS (100% physical VT lock, synthetic_vt_remap=False, 0% windows-wsl compute)!

Universal 2-Binary Architecture (-Ttyp + -Tmin with runtime +plusargs + 256-cell bucketed D2 lanes):
  - Compiles ONLY 2 binaries ONCE (~56 GiB peak RAM, >60 GiB free!) for ALL 7 corners + ALL 6 atomic bank VCDs!
  - 256-cell bucketed D2 lanes give 240x faster $sdf_annotate across all 16 lanes (~5s vs 20m)!
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from normalize_opensta_sdf import normalize_sdf
from run_pc_bank_u0_rev2_zero_blackbox import split_sdf_by_bucket
from scope_partition_netlist import partition_flat_netlist, remap_sdf_instances

GLS = Path("/home/matt/compression/fc_signoff/hbm_pareto_gls")
CW = GLS / "ctrl_rev3_work"
QUAD_DIR = GLS / "rev3_quad_work/d2_quad_4lane_tile_rev3_icg"
LANE_DIR = GLS / "rev3_lanes_work/d2_dense_1l_bitpar_lane_tile_rev3_icg"
REV3_LEAVES = GLS / "rev3_macros_work"
WK = GLS / "rev3_bank_d2_final_work"
WK.mkdir(exist_ok=True)
VCD_OUT = Path("/home/matt/compression/results/rev3_per_lane_icg_vcds")
VCD_OUT.mkdir(parents=True, exist_ok=True)

LIB = GLS / "lib" / "asap7_slvt_sdf_gls.v"
MEM = GLS / "lib" / "sram_rom_sdf_models.v"
CTRL_P = CW / "pc_hbm3e_ctrl_rev3_part256.v"
QUAD_V = QUAD_DIR / "d2_quad_4lane_tile_rev3_icg_exact_clk.v"
LANE_EXACT_V = LANE_DIR / "d2_dense_1l_bitpar_lane_tile_rev3_icg_exact_clk.v"
GPU_V = LANE_DIR / "d2_dense_1l_bitpar_lane_tile_rev3_icg_gpu_models.v"
IV = "/home/matt/.local/oss-cad-suite/bin/iverilog"
VV = "/home/matt/.local/oss-cad-suite/bin/vvp"

F_MIN_070 = 1.000
F_MIN_050 = 0.342
F_MIN_FF = 1.000

REV3_D2_LEAF_MODS = [
    "blk_hfv3_online_ctrl_d78",
    "blk_exactnorm_96_p7_u60",
    "blk_nibble_softmax_p11_m1024",
    "blk_tans4b_p8_m1024",
]
REV3_D2_LEAF_NETS = [REV3_LEAVES / f"{m}_part256.v" for m in REV3_D2_LEAF_MODS]
D2_LEAF_INST_MAP = {
    "u_hfv3_ctrl": "blk_hfv3_online_ctrl_d78",
    "u_en_0": "blk_exactnorm_96_p7_u60",
    "u_en_1": "blk_exactnorm_96_p7_u60",
    "u_sm_0": "blk_nibble_softmax_p11_m1024",
    "u_sm_1": "blk_nibble_softmax_p11_m1024",
    "u_tans_0": "blk_tans4b_p8_m1024",
    "u_tans_1": "blk_tans4b_p8_m1024",
}

BANK_MACROS = {
    "u_ctrl", "u_mtc_sram", "u_dbc0_sram", "u_dbc1_sram", "u_mbpf_sram", "u_buf_sram",
    *(f"u_lane_{i}" for i in range(4)),
}


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def strip_bank_macros_sdf(sdf_in: Path, sdf_out: Path) -> int:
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
        if not m:
            continue
        ct = m.group(1)
        if "_ASAP7_" in ct or ct == "sdf_clk_wire_ic":
            b_clean = b.rstrip()
            while b_clean.count(")") > b_clean.count("(") and b_clean.endswith(")"):
                b_clean = b_clean[:-1].rstrip()
            kept.append(b_clean)
            n += 1
    kept.append(")")
    out = "\n".join(kept) + "\n"
    assert out.count("(") == out.count(")"), f"Unbalanced parens in {sdf_out}"
    sdf_out.write_text(out)
    return n


def prep_bucketed_d2_lane() -> tuple[Path, Path, dict[str, tuple[Path, list[str]]], int]:
    """256-cell bucket-partition d2_dense_1l_bitpar_lane_tile_rev3_icg (18,802 cells -> 74 buckets = 240x faster $sdf_annotate across 16 lanes!).
    Keeps u_lane_icg (ICGx4_ASAP7_75t_SL) + all 42 macros at lane top level so dut.u_lane_{q}.u_l{j}.u_lane_icg.GCLK is 100% preserved!"""
    ic_mod_v = WK / "sdf_clk_wire_ic.v"
    ic_mod_v.write_text(
        "`timescale 1ns/1ps\n"
        "module sdf_clk_wire_ic (input wire A, output wire Y);\n"
        "  buf (Y, A);\n"
        "  specify (A => Y) = (0, 0); endspecify\n"
        "endmodule\n"
    )
    lane_part_v = WK / "d2_lane_rev3_part256.v"
    meta_p = WK / "d2_lane_part256_meta.json"
    lane_sha = sha256_file(LANE_EXACT_V)
    if lane_part_v.exists() and meta_p.exists():
        m = json.loads(meta_p.read_text())
        if m.get("lane_sha") == lane_sha:
            bmeta = {t: (WK / f"d2_lane_buckets_{t}", m["buckets"][t]) for t in ("070v_tt", "050v_tt", "ff_hold")}
            return ic_mod_v, lane_part_v, bmeta, int(m["n_lane_std"])

    raw_lane = LANE_EXACT_V.read_text()
    # Strip module sdf_clk_wire_ic from lane_exact_v before partitioning
    noic_txt = re.sub(r"`timescale[^\n]*\n?", "", raw_lane)
    noic_txt = re.sub(r"module\s+sdf_clk_wire_ic\b[\s\S]*?endmodule\s*", "", noic_txt, count=1)
    lane_noic_v = WK / "d2_lane_rev3_noic.v"
    lane_noic_v.write_text(noic_txt)

    # Discover all non-ASAP7 sub-macros inside D2 lane + keep ICGx4_ASAP7_75t_SL at lane top!
    skip_mods = {"ICGx4_ASAP7_75t_SL"}
    for m in re.finditer(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s+\S+\s*\(", noic_txt, re.M):
        ct = m.group(1)
        if "_ASAP7_" not in ct and ct not in ("module", "sdf_clk_wire_ic"):
            skip_mods.add(ct)

    inst_map = partition_flat_netlist(lane_noic_v, lane_part_v, bucket_size=256, skip_modules=skip_mods)
    bmeta: dict[str, tuple[Path, list[str]]] = {}
    buckets_json: dict[str, list[str]] = {}
    counts: dict[str, int] = {}
    for tag in ("070v_tt", "050v_tt", "ff_hold"):
        src_sdf = LANE_DIR / f"d2_dense_1l_bitpar_lane_tile_rev3_icg_{tag}_stdonly.sdf"
        remapped = WK / f"d2_lane_{tag}_part256.sdf"
        remap_sdf_instances(src_sdf, remapped, inst_map)
        bdir = WK / f"d2_lane_buckets_{tag}"
        if bdir.exists():
            shutil.rmtree(bdir)
        _, bs, nc = split_sdf_by_bucket(remapped, bdir, None)
        bmeta[tag] = (bdir, bs)
        buckets_json[tag] = bs
        counts[tag] = nc
    assert counts["070v_tt"] == counts["050v_tt"] == counts["ff_hold"], f"D2 lane SDF mismatch: {counts}"
    n_lane_std = len(re.findall(r'\(CELLTYPE\s+"[^"]*_ASAP7_[^"]*"\)', (WK / "d2_lane_070v_tt_part256.sdf").read_text()))
    meta_p.write_text(json.dumps({"lane_sha": lane_sha, "n_lane_std": n_lane_std, "buckets": buckets_json}, indent=2) + "\n")
    print(f"  [D2_LANE_PART256] Bucketed {n_lane_std:,} D2 lane stdcells + wire ICs into {len(buckets_json['070v_tt'])} buckets (240x faster 16-lane $sdf_annotate!)", flush=True)
    return ic_mod_v, lane_part_v, bmeta, n_lane_std


def build_exact_bank_netlist_and_sdfs(raw_v: Path) -> tuple[Path, dict[str, Path], int]:
    exact_v = WK / "pc_bank_d2_bp_rev3_icg_exact.v"
    src_sdfs = {t: WK / f"bank_{t}_exact_src.sdf" for t in ("070v_tt", "050v_tt", "ff_hold")}
    meta_p = WK / "bank_exact_ic_meta.json"
    raw_sha = sha256_file(raw_v)
    if exact_v.exists() and meta_p.exists() and all(p.exists() for p in src_sdfs.values()):
        m = json.loads(meta_p.read_text())
        if m.get("raw_sha256") == raw_sha:
            return exact_v, src_sdfs, int(m["n_ic_cells"])

    def _unesc_sdf(s: str) -> str:
        return re.sub(r"\\(.)", r"\1", s)

    ic_re = re.compile(
        r"\(INTERCONNECT\s+(\S+)\s+(\S+)\s+\(([^():\s]*):([^():\s]*):([^():\s]*)\)"
        r"(?:\s+\(([^():\s]*):([^():\s]*):([^():\s]*)\))?\)"
    )

    sdf70 = (WK / "pc_bank_d2_bp_rev3_icg_070v_tt.sdf").read_text()
    by_src: dict[str, list[tuple[str, float]]] = {}
    for m in ic_re.finditer(sdf70):
        s_raw, d_raw = m.group(1), m.group(2)
        v = float(m.group(4) or m.group(3) or m.group(5) or 0.0)
        by_src.setdefault(s_raw, []).append((d_raw, v))

    wrap_srcs: set[str] = set()
    for s_raw, arr in by_src.items():
        s_un = _unesc_sdf(s_raw)
        if "/" not in s_un:
            wrap_srcs.add(s_raw)
        elif s_un.split("/")[0] in BANK_MACROS:
            wrap_srcs.add(s_raw)
        elif len(arr) > 1:
            vs = [x[1] for x in arr]
            if (max(vs) - min(vs)) > 10.0:
                wrap_srcs.add(s_raw)

    targets_by_inst: dict[str, dict[str, dict[int | None, tuple[str, str]]]] = {}
    for s_raw in wrap_srcs:
        for d_raw, _ in by_src[s_raw]:
            d_un = _unesc_sdf(d_raw)
            if "/" not in d_un:
                continue
            inst_un, pin_un = d_un.rsplit("/", 1)
            mb = re.match(r"^([^\[]+)\[(\d+)\]$", pin_un)
            pname, bidx = (mb.group(1), int(mb.group(2))) if mb else (pin_un, None)
            targets_by_inst.setdefault(inst_un, {}).setdefault(pname, {})[bidx] = (s_raw, d_raw)

    vtxt = raw_v.read_text()
    inst_re = re.compile(
        r"^(\s*)([A-Za-z_][A-Za-z0-9_]*)\s+(\\[^\s]+|[A-Za-z_][A-Za-z0-9_$]*)\s*\(([\s\S]*?)\)\s*;",
        re.M,
    )
    new_wires: list[str] = []
    new_insts: list[str] = []
    ic_map: dict[tuple[str, str], str] = {}
    ic_idx = 0

    def _rewrite_inst(m: re.Match) -> str:
        nonlocal ic_idx
        ind, mtype, iname_raw, body = m.group(1), m.group(2), m.group(3), m.group(4)
        if mtype in ("module", "endmodule"):
            return m.group(0)
        iname_un = iname_raw[1:] if iname_raw.startswith("\\") else iname_raw
        t_pins = targets_by_inst.get(iname_un)
        if not t_pins:
            return m.group(0)

        def _rewrite_port(pm: re.Match) -> str:
            nonlocal ic_idx
            pname, expr = pm.group(1), pm.group(2)
            p_entries = t_pins.get(pname)
            if not p_entries:
                return pm.group(0)
            es = expr.strip()
            if None in p_entries:
                s_raw, d_raw = p_entries[None]
                if not es or es.startswith("1'b"):
                    return pm.group(0)
                ic_name, w_name = f"u_bic_{ic_idx}", f"w_bic_{ic_idx}"
                ic_idx += 1
                ic_map[(s_raw, d_raw)] = ic_name
                new_wires.append(f" wire {w_name};")
                new_insts.append(f" sdf_clk_wire_ic {ic_name} (.A( {es} ), .Y({w_name}));")
                return f".{pname}({w_name})"
            if es.startswith("{") and es.endswith("}"):
                items = [x.strip() for x in es[1:-1].split(",")]
                nb = len(items)
                changed = False
                for bit_idx, (s_raw, d_raw) in p_entries.items():
                    pos = nb - 1 - bit_idx
                    if 0 <= pos < nb and items[pos] and not items[pos].startswith("1'b"):
                        ic_name, w_name = f"u_bic_{ic_idx}", f"w_bic_{ic_idx}"
                        ic_idx += 1
                        ic_map[(s_raw, d_raw)] = ic_name
                        new_wires.append(f" wire {w_name};")
                        new_insts.append(f" sdf_clk_wire_ic {ic_name} (.A( {items[pos]} ), .Y({w_name}));")
                        items[pos] = w_name
                        changed = True
                if changed:
                    return f".{pname}({{{', '.join(items)}}})"
            return pm.group(0)

        new_body = re.sub(r"\.([A-Za-z_][A-Za-z0-9_]*)\s*\(([^()]*)\)", _rewrite_port, body)
        return f"{ind}{mtype} {iname_raw} ({new_body});"

    out_v = inst_re.sub(_rewrite_inst, vtxt)
    m_hdr = re.search(r"^\s*module\s+pc_bank_d2_bp_rev3_icg\b[\s\S]*?\)\s*;", out_v, re.M)
    assert m_hdr is not None
    em_pos = out_v.rfind("endmodule")
    assert em_pos > m_hdr.end()
    exact_v.write_text(out_v[:m_hdr.end()] + "\n" + "\n".join(new_wires) + "\n" + out_v[m_hdr.end():em_pos] + "\n" + "\n".join(new_insts) + "\n" + out_v[em_pos:])

    wrapped_pairs = set(ic_map.keys())
    for tag in ("070v_tt", "050v_tt", "ff_hold"):
        raw_sdf = (WK / f"pc_bank_d2_bp_rev3_icg_{tag}.sdf").read_text()
        ic_cells: list[str] = []

        def _strip_or_keep(m: re.Match) -> str:
            key = (m.group(1), m.group(2))
            if key not in wrapped_pairs:
                return m.group(0)
            cname = ic_map[key]
            r_tr = f"({m.group(3)}:{m.group(4)}:{m.group(5)})"
            f_tr = f"({m.group(6)}:{m.group(7)}:{m.group(8)})" if m.group(6) is not None else r_tr
            ic_cells.append(
                f' (CELL\n  (CELLTYPE "sdf_clk_wire_ic")\n  (INSTANCE {cname})\n'
                f'  (DELAY\n   (ABSOLUTE\n    (IOPATH A Y {r_tr} {f_tr})\n   )\n  )\n )'
            )
            return ""

        stripped = ic_re.sub(_strip_or_keep, raw_sdf)
        r_end = stripped.rfind(")")
        out_sdf = stripped[:r_end].rstrip() + "\n" + "\n".join(ic_cells) + "\n)\n"
        assert out_sdf.count("(") == out_sdf.count(")"), f"Unbalanced parens in exact_src {tag}"
        src_sdfs[tag].write_text(out_sdf)

    meta_p.write_text(json.dumps({"raw_sha256": raw_sha, "n_ic_cells": ic_idx}, indent=2) + "\n")
    print(f"  [EXACT_WIRE_IC] Wrapped {ic_idx:,} exact per-sink 3D-.spef wires across all 3 corners!", flush=True)
    return exact_v, src_sdfs, ic_idx


def prep_rev3_d2_quads_include(tag: str, lane_bmeta: tuple[Path, list[str]]) -> Path:
    inc_p = WK / f"annotate_all4rev3quads_{tag}.vh"
    quad_sdf = QUAD_DIR / f"d2_quad_4lane_tile_rev3_icg_{tag}_stdonly.sdf"
    assert quad_sdf.exists(), f"Missing {quad_sdf}"
    lbdir, lbs = lane_bmeta

    leaf_meta: dict[str, tuple[Path, list[str]]] = {}
    for mod in REV3_D2_LEAF_MODS:
        sp = REV3_LEAVES / f"{mod}_{tag}_part256.sdf"
        assert sp.exists(), f"Missing {sp}"
        bdir = WK / "leaf_buckets" / sp.stem
        _, bs, _ = split_sdf_by_bucket(sp, bdir, None)
        leaf_meta[mod] = (bdir, bs)

    lines = []
    for q in range(4):
        lines.append(f'        $sdf_annotate("{quad_sdf}", dut.u_lane_{q});')
        for j in range(4):
            for lb in lbs:
                if lb == "__TOP__":
                    lines.append(f'        $sdf_annotate("{lbdir / "top_misc.sdf"}", dut.u_lane_{q}.u_l{j});')
                else:
                    lines.append(f'        $sdf_annotate("{lbdir / f"{lb}.sdf"}", dut.u_lane_{q}.u_l{j}.{lb});')
            for inst, mod in D2_LEAF_INST_MAP.items():
                bdir, bs = leaf_meta[mod]
                for b in bs:
                    if b == "__TOP__":
                        lines.append(f'        $sdf_annotate("{bdir / "top_misc.sdf"}", dut.u_lane_{q}.u_l{j}.{inst});')
                    else:
                        lines.append(f'        $sdf_annotate("{bdir / f"{b}.sdf"}", dut.u_lane_{q}.u_l{j}.{inst}.{b});')
    inc_p.write_text("\n".join(lines) + "\n")
    return inc_p


def prep_bank_d2_rev3_icg() -> dict:
    raw_v = WK / "pc_bank_d2_bp_rev3_icg_routed.v"
    spef_p = WK / "pc_bank_d2_bp_rev3_icg.spef"
    drc_p = WK / "pc_bank_d2_bp_rev3_icg.drc"
    assert raw_v.exists() and spef_p.exists() and drc_p.exists()
    assert drc_p.stat().st_size == 0, f"Non-zero DRC: {drc_p.stat().st_size}B"

    cp = subprocess.run(
        ["python3", "/home/matt/compression/check_rev3_signoff.py", "--block", "pc_bank_d2_bp_rev3_icg", "--netlist", str(raw_v)],
        capture_output=True, text=True, check=True,
    )
    assert "[SPEC_PASS]" in cp.stdout, f"Spec check failed:\n{cp.stdout}\n{cp.stderr}"

    vtxt = raw_v.read_text()
    asap7 = re.findall(r"^\s*([A-Za-z0-9_]+_ASAP7_75t_(?:L|SL))\s+\S+\s*\(", vtxt, re.M)
    n_l = sum(1 for c in asap7 if c.endswith("_L"))
    n_sl = sum(1 for c in asap7 if c.endswith("_SL"))
    n_dff_l = sum(1 for c in asap7 if c.startswith("DFF") and c.endswith("_L"))
    n_dff_sl = sum(1 for c in asap7 if c.startswith("DFF") and c.endswith("_SL"))

    ic_mod_v, lane_part_v, lane_bmeta, n_lane = prep_bucketed_d2_lane()
    exact_v, src_sdfs, n_ic = build_exact_bank_netlist_and_sdfs(raw_v)
    part_v = WK / "pc_bank_d2_bp_rev3_icg_part256.v"
    meta_part = WK / "bank_part256_meta.json"
    raw_sha = sha256_file(raw_v)
    skip = {
        "pc_hbm3e_ctrl_rev3", "d2_quad_4lane_tile_rev3_icg",
        "sram_mtc_16kb_8t", "sram_dbc_16kb_8t", "sram_beatbuf_8kb_8t", "sram_mbpf_512b_8t",
    }
    incs: dict[str, Path] = {}
    counts: dict[str, int] = {}
    need_build = True
    if part_v.exists() and meta_part.exists() and all((WK / f"annotate_bank_{t}.vh").exists() for t in ("070v_tt", "050v_tt", "ff_hold")):
        if json.loads(meta_part.read_text()).get("raw_sha256") == raw_sha:
            need_build = False

    if need_build:
        inst_map = partition_flat_netlist(exact_v, part_v, bucket_size=256, skip_modules=skip)
        for tag in ("070v_tt", "050v_tt", "ff_hold"):
            f1 = WK / f"bank_{tag}_fold.sdf"
            f2 = WK / f"bank_{tag}_stdonly.sdf"
            f3 = WK / f"bank_{tag}_part256.sdf"
            normalize_sdf(src_sdfs[tag], f1, fold_interconnect=True)
            strip_bank_macros_sdf(f1, f2)
            remap_sdf_instances(f2, f3, inst_map)
            bdir = WK / f"bank_{tag}"
            if bdir.exists():
                shutil.rmtree(bdir)
            inc_p, _, nc = split_sdf_by_bucket(f3, bdir, "dut")
            incs[tag] = inc_p
            counts[tag] = nc
        meta_part.write_text(json.dumps({"raw_sha256": raw_sha, "counts": counts}, indent=2) + "\n")
    else:
        for tag in ("070v_tt", "050v_tt", "ff_hold"):
            incs[tag] = WK / f"annotate_bank_{tag}.vh"
            counts[tag] = len(re.findall(r"\(CELL\b", (WK / f"bank_{tag}_part256.sdf").read_text()))

    assert counts["070v_tt"] == counts["050v_tt"] == counts["ff_hold"], f"Bank SDF 3-corner mismatch: {counts}"
    quad_incs = {tag: prep_rev3_d2_quads_include(tag, lane_bmeta[tag]) for tag in ("070v_tt", "050v_tt", "ff_hold")}

    n_bank_std = len(re.findall(r'\(CELLTYPE\s+"[^"]*_ASAP7_[^"]*"\)', (WK / "bank_070v_tt_part256.sdf").read_text()))
    n_ctrl = len(re.findall(r"\(CELL\b", (CW / "ctrl_rev3_070v_tt_part256.sdf").read_text()))
    n_quad = len(re.findall(r'\(CELLTYPE\s+"[^"]*_ASAP7_[^"]*"\)', (QUAD_DIR / "d2_quad_4lane_tile_rev3_icg_070v_tt_stdonly.sdf").read_text()))
    return {
        "ic_mod_v": ic_mod_v,
        "lane_v": lane_part_v,
        "bank_v": part_v,
        "bank_incs": incs,
        "quad_incs": quad_incs,
        "routed_sha256": raw_sha,
        "spef_sha256": sha256_file(spef_p),
        "n_bank_std": n_bank_std,
        "n_bank_ic": n_ic,
        "n_ctrl": n_ctrl,
        "n_quad": n_quad,
        "n_lane": n_lane,
        "top_lvt_cells": n_l,
        "top_slvt_cells": n_sl,
        "top_lvt_pct": round(100.0 * n_l / (n_l + n_sl), 2),
        "top_slvt_pct": round(100.0 * n_sl / (n_l + n_sl), 2),
        "dff_l": n_dff_l,
        "dff_sl": n_dff_sl,
    }


def write_universal_tb(tb_p: Path, tmode: str, prep: dict) -> None:
    """Universal runtime-configurable TB:
      - tmode=='typ': supports +SDF_TAG=0 (070v_tt) & +SDF_TAG=1 (050v_tt), clean/noisy/cliff, & +VCD_MODE=0..3!
      - tmode=='min': supports +SDF_TAG=2 (ff_hold), clean & noisy!
    Compiles ONCE per tmode -> 2 binaries total for all 13 runs!"""
    if tmode == "typ":
        sdf_blk = f"""        if (sdf_tag == 0) begin
            `include "{prep['bank_incs']['070v_tt']}"
            `include "{CW / 'annotate_070v_tt_dut_u_ctrl.vh'}"
            `include "{prep['quad_incs']['070v_tt']}"
        end else begin
            `include "{prep['bank_incs']['050v_tt']}"
            `include "{CW / 'annotate_050v_tt_dut_u_ctrl.vh'}"
            `include "{prep['quad_incs']['050v_tt']}"
        end"""
    else:
        sdf_blk = f"""        `include "{prep['bank_incs']['ff_hold']}"
        `include "{CW / 'annotate_ff_hold_dut_u_ctrl.vh'}"
        `include "{prep['quad_incs']['ff_hold']}" """

    gclk_mons = []
    for q in range(4):
        for j in range(4):
            k = q * 4 + j
            gclk_mons.append(f"""    always @(posedge dut.u_lane_{q}.u_l{j}.u_lane_icg.GCLK) begin
        if (phase_id == 1) b1_gclk[{k}] = b1_gclk[{k}] + 1;
        else if (phase_id == 2) b2_gclk[{k}] = b2_gclk[{k}] + 1;
        else if (phase_id == 29) post_b2_gclk[{k}] = post_b2_gclk[{k}] + 1;
        else if (phase_id == 3) b3_gclk[{k}] = b3_gclk[{k}] + 1;
        else if (phase_id == 4) b4_gclk[{k}] = b4_gclk[{k}] + 1;
        else if (phase_id == 5) b5_gclk[{k}] = b5_gclk[{k}] + 1;
        else if (phase_id == 77) vcd_gclk[{k}] = vcd_gclk[{k}] + 1;
    end""")
    gclk_fmt = ",".join("%0d" for _ in range(16))
    gclk_args = ", ".join(f"vcd_gclk[{k}]" for k in range(16))

    tb_p.write_text(f"""`timescale 1ns/1ps
module tb_pc_bank_d2_bp_rev3_icg;
    integer sdf_tag = 0, is_noisy = 0, vcd_mode = 0;
    real clk_half_ns = 0.500000, t_drv_n_ns = 0.350000, t_drv_s_ns = 0.350000, t_rst_ns = 0.350000;
    real j_per_amp = 0.010, j_dcd_amp = 0.010, dn_min = 0.300, dn_max = 0.410, ds_min = 0.300, ds_max = 0.410, rjit_amp = 0.020;
    real out_su_lim = 50.0, out_hd_lim = 20.0;
    integer j_seed = 32'h3D227010;
    reg [2047:0] vcd_fname = 0;

    reg clk = 1'b0, rst_n = 1'b0;
    reg [31:0] io_seed [0:5];
    real j_per_ns, j_dcd_ns, t_hi_ns, t_lo_ns;
    real min_per_ps = 99999.0, max_per_ps = 0.0, min_hi_ps = 99999.0, max_hi_ps = 0.0;
    real last_clk_rise_t = -100.0, last_tbclk_rise_t = -100.0, last_out_chg_t = -100.0;
    real min_din_n_ps = 99999.0, max_din_n_ps = 0.0, min_din_s_ps = 99999.0, max_din_s_ps = 0.0;
    real min_out_su_ps = 99999.0, min_out_hd_ps = 99999.0;
    integer out_su_v = 0, out_hd_v = 0, out_x_v = 0;
    real d_g0 = 0.350, d_g1 = 0.350, d_g2 = 0.350, d_g3 = 0.350, d_g4 = 0.350, d_g5 = 0.350;

    function real d_io(input integer grp, input integer is_s);
        reg [31:0] nxt; real u, d;
        begin
            nxt = io_seed[grp] * 32'd1664525 + 32'd1013904223;
            io_seed[grp] = nxt;
            u = (nxt[30:15] % 10001) / 10000.0;
            if (is_s) begin
                d = ds_min + u * (ds_max - ds_min);
                if ((d*1000.0) < min_din_s_ps) min_din_s_ps = d*1000.0;
                if ((d*1000.0) > max_din_s_ps) max_din_s_ps = d*1000.0;
            end else begin
                d = dn_min + u * (dn_max - dn_min);
                if ((d*1000.0) < min_din_n_ps) min_din_n_ps = d*1000.0;
                if ((d*1000.0) > max_din_n_ps) max_din_n_ps = d*1000.0;
            end
            d_io = d;
        end
    endfunction

    initial begin
        if ($value$plusargs("SDF_TAG=%d", sdf_tag)) ;
        if ($value$plusargs("IS_NOISY=%d", is_noisy)) ;
        if ($value$plusargs("VCD_MODE=%d", vcd_mode)) ;
        if ($value$plusargs("CLK_HALF_NS=%f", clk_half_ns)) ;
        if ($value$plusargs("DRV_N_NS=%f", t_drv_n_ns)) ;
        if ($value$plusargs("DRV_S_NS=%f", t_drv_s_ns)) ;
        if ($value$plusargs("RST_NS=%f", t_rst_ns)) ;
        if ($value$plusargs("J_SEED=%h", j_seed)) ;
        if ($value$plusargs("J_PER_NS=%f", j_per_amp)) ;
        if ($value$plusargs("J_DCD_NS=%f", j_dcd_amp)) ;
        if ($value$plusargs("DN_MIN=%f", dn_min)) ;
        if ($value$plusargs("DN_MAX=%f", dn_max)) ;
        if ($value$plusargs("DS_MIN=%f", ds_min)) ;
        if ($value$plusargs("DS_MAX=%f", ds_max)) ;
        if ($value$plusargs("RJIT_NS=%f", rjit_amp)) ;
        if ($value$plusargs("OUT_SU_PS=%f", out_su_lim)) ;
        if ($value$plusargs("OUT_HD_PS=%f", out_hd_lim)) ;
        if ($value$plusargs("VCD_FILE=%s", vcd_fname)) ;
        d_g0 = t_drv_n_ns; d_g1 = t_drv_n_ns; d_g2 = t_drv_n_ns;
        d_g3 = t_drv_s_ns; d_g4 = t_drv_s_ns; d_g5 = t_drv_n_ns;
        io_seed[0]=j_seed^32'h11111111; io_seed[1]=j_seed^32'h22222222;
        io_seed[2]=j_seed^32'h33333333; io_seed[3]=j_seed^32'h44444444;
        io_seed[4]=j_seed^32'h55555555; io_seed[5]=j_seed^32'h66666666;
        clk = 1'b0; #(clk_half_ns);
        forever begin
            if (is_noisy) begin
                j_per_ns = (({{$random(j_seed)}} % 2001) / 1000.0 - 1.0) * j_per_amp;
                j_dcd_ns = (({{$random(j_seed)}} % 2001) / 1000.0 - 1.0) * j_dcd_amp;
                t_hi_ns = clk_half_ns + j_per_ns * 0.5 + j_dcd_ns;
                t_lo_ns = clk_half_ns + j_per_ns * 0.5 - j_dcd_ns;
            end else begin
                t_hi_ns = clk_half_ns;
                t_lo_ns = clk_half_ns;
            end
            clk = 1'b1;
            if (is_noisy) begin
                if (last_clk_rise_t > 0.0) begin
                    if ((($realtime - last_clk_rise_t)*1000.0) < min_per_ps) min_per_ps = ($realtime - last_clk_rise_t)*1000.0;
                    if ((($realtime - last_clk_rise_t)*1000.0) > max_per_ps) max_per_ps = ($realtime - last_clk_rise_t)*1000.0;
                end
                last_clk_rise_t = $realtime;
                if ((t_hi_ns*1000.0) < min_hi_ps) min_hi_ps = t_hi_ns*1000.0;
                if ((t_hi_ns*1000.0) > max_hi_ps) max_hi_ps = t_hi_ns*1000.0;
            end
            #(t_hi_ns); clk = 1'b0; #(t_lo_ns);
        end
    end

    reg         bist_cap_ref = 1'b0, bist_cmp = 1'b0;
    wire        bist_fail_any;
    reg         cfg_quorum_ovr = 1'b0, cfg_is_leader_pc = 1'b0;
    reg  [1:0]  cfg_quorum_mode = 2'b00;
    wire [1:0]  stat_local_vote;

    reg         host_req_valid = 1'b0, host_req_wr = 1'b0, host_req_user_ovr = 1'b0, host_req_is_zero = 1'b0;
    reg  [5:0]  host_req_id = 6'd0;
    reg  [20:0] host_req_blk_addr = 21'd0;
    reg  [4:0]  host_req_chunk_id = 5'd0;
    reg  [2:0]  host_req_subline = 3'd0;
    reg  [15:0] host_req_ext_tag = 16'd0;
    reg  [1:0]  host_req_user_mode = 2'd0;
    reg  [7:0]  host_req_pt_bursts = 8'd4;
    reg  [5:0]  host_inflight_rd_cnt = 6'd8;
    reg         host_wdata_valid = 1'b0, host_rdata_ready = 1'b1;
    reg  [255:0] host_wdata = 256'd0;
    wire        host_req_ready, host_wdata_ready, host_rdata_valid, host_rdata_last;
    wire [255:0] host_rdata;
    wire [5:0]  host_rdata_id, host_resp_id;
    wire        host_resp_valid, host_resp_wr, host_resp_passthrough, host_resp_bypass;
    wire        host_resp_tier_b, host_resp_mtc_hit, host_resp_inplace, host_resp_dc_hit;
    wire        host_resp_dbc_hit, host_resp_bk_bypass, host_resp_zero_hit, host_resp_cwf;
    wire        host_resp_coalesced, host_resp_lazy_comp, host_resp_incomp_evict;
    wire [1:0]  host_resp_mode;
    wire [7:0]  host_resp_bursts;
    wire [2:0]  host_resp_hit_type;

    wire        hbm_cmd_valid, hbm_cmd_wr, hbm_cmd_is_tag, hbm_wdata_valid, hbm_wdata_last, hbm_rdata_ready;
    wire [24:0] hbm_cmd_addr; wire [7:0] hbm_cmd_bursts; wire [5:0] hbm_cmd_id;
    wire [255:0] hbm_wdata;
    reg         hbm_cmd_ready = 1'b1, hbm_wdata_ready = 1'b1, hbm_rdata_valid = 1'b0;
    reg  [255:0] hbm_rdata = 256'd0;
    reg  [5:0]  hbm_rdata_id = 6'd0;
    reg         hbm_inline_tag_hit = 1'b1, hbm_inline_dirty = 1'b0;

    wire        bk_cmd_valid, bk_cmd_wr, bk_cmd_bypass, bk_cmd_cwf, bk_cmd_drain;
    wire [31:0] bk_cmd_addr; wire [4:0] bk_cmd_bursts, bk_cmd_id;
    wire        bk_wdata_valid, bk_wdata_last, bk_rdata_ready;
    wire [255:0] bk_wdata;
    reg         bk_cmd_ready = 1'b1, bk_wdata_ready = 1'b1, bk_rdata_valid = 1'b0, bk_rdata_last = 1'b0;
    reg  [255:0] bk_rdata = 256'd0;
    reg  [4:0]  bk_rdata_id = 5'd0;

    reg         cfg_dramcache_en = 1'b0, cfg_gpu_flat_mode = 1'b0, cfg_passthrough_all = 1'b0;
    reg  [24:0] cfg_btt_base_burst = 25'h00_1000;
    reg  [13:0] cfg_slab_base_id = 14'h0004;
    reg  [5:0]  cfg_roofline_win = 6'd8;
    reg  [7:0]  cfg_hbm_bw_inv_q8 = 8'd26;
    reg  [9:0]  cfg_bk_bw_inv_q8 = 10'd64;
    reg  [7:0]  cfg_psel_hyst = 8'd0;
    reg  [2:0]  cfg_rf_db_shift = 3'd0;
    reg  [15:0] cfg_dwell_thresh = 16'd8;
    reg  [7:0]  cfg_drain_walk_max = 8'd2;
    reg  [16:0] cfg_mbpf_age_thresh = 17'd8191;
    reg  [9:0]  cfg_gpu_win = 10'd16;
    reg  [6:0]  cfg_gpu_warmup_fills = 7'd8;
    reg         csr_we = 1'b0, csr_valid = 1'b0, csr_tier_b = 1'b1, csr_chunk_we = 1'b0, csr_chunk_pin = 1'b0;
    reg  [2:0]  csr_idx = 3'd0;
    reg  [20:0] csr_base = 21'd0, csr_mask = 21'd0;
    reg  [1:0]  csr_mode = 2'b01, csr_chunk_mode = 2'b01;
    reg  [4:0]  csr_chunk_id = 5'd0;
    reg         compact_2to1_req = 1'b0;
    reg  [3:0]  compact_2to1_cls = 4'd0;
    reg  [13:0] compact_src_slab = 14'd0, compact_dst_slab = 14'd0;
    reg  [10:0] compact_src_off = 11'd0, compact_dst_off = 11'd0;
    wire        compact_req, compact_2to1_done, compact_interlock_active, stat_gpu_active_pt;
    wire [13:0] compact_slab_id;
    wire [1:0]  stat_target_mode;

    pc_bank_d2_bp_rev3_icg dut (
        .clk(clk), .rst_n(rst_n),
        .bist_cap_ref(bist_cap_ref), .bist_cmp(bist_cmp), .bist_fail_any(bist_fail_any),
        .host_req_valid(host_req_valid), .host_req_ready(host_req_ready), .host_req_id(host_req_id),
        .host_req_wr(host_req_wr), .host_req_blk_addr(host_req_blk_addr), .host_req_chunk_id(host_req_chunk_id),
        .host_req_subline(host_req_subline), .host_req_ext_tag(host_req_ext_tag), .host_req_is_zero(host_req_is_zero),
        .host_req_user_ovr(host_req_user_ovr), .host_req_user_mode(host_req_user_mode), .host_req_pt_bursts(host_req_pt_bursts),
        .host_inflight_rd_cnt(host_inflight_rd_cnt),
        .host_wdata_valid(host_wdata_valid), .host_wdata_ready(host_wdata_ready), .host_wdata(host_wdata),
        .host_rdata_valid(host_rdata_valid), .host_rdata_ready(host_rdata_ready), .host_rdata(host_rdata),
        .host_rdata_last(host_rdata_last), .host_rdata_id(host_rdata_id),
        .host_resp_valid(host_resp_valid), .host_resp_id(host_resp_id), .host_resp_wr(host_resp_wr),
        .host_resp_mode(host_resp_mode), .host_resp_passthrough(host_resp_passthrough), .host_resp_bypass(host_resp_bypass),
        .host_resp_bursts(host_resp_bursts), .host_resp_tier_b(host_resp_tier_b), .host_resp_mtc_hit(host_resp_mtc_hit),
        .host_resp_inplace(host_resp_inplace), .host_resp_dc_hit(host_resp_dc_hit), .host_resp_dbc_hit(host_resp_dbc_hit),
        .host_resp_bk_bypass(host_resp_bk_bypass), .host_resp_zero_hit(host_resp_zero_hit), .host_resp_cwf(host_resp_cwf),
        .host_resp_coalesced(host_resp_coalesced), .host_resp_lazy_comp(host_resp_lazy_comp),
        .host_resp_incomp_evict(host_resp_incomp_evict), .host_resp_hit_type(host_resp_hit_type),
        .hbm_cmd_valid(hbm_cmd_valid), .hbm_cmd_ready(hbm_cmd_ready), .hbm_cmd_wr(hbm_cmd_wr),
        .hbm_cmd_addr(hbm_cmd_addr), .hbm_cmd_bursts(hbm_cmd_bursts), .hbm_cmd_id(hbm_cmd_id), .hbm_cmd_is_tag(hbm_cmd_is_tag),
        .hbm_wdata_valid(hbm_wdata_valid), .hbm_wdata_ready(hbm_wdata_ready), .hbm_wdata(hbm_wdata), .hbm_wdata_last(hbm_wdata_last),
        .hbm_rdata_valid(hbm_rdata_valid), .hbm_rdata_ready(hbm_rdata_ready), .hbm_rdata(hbm_rdata), .hbm_rdata_id(hbm_rdata_id),
        .hbm_inline_tag_hit(hbm_inline_tag_hit), .hbm_inline_dirty(hbm_inline_dirty),
        .bk_cmd_valid(bk_cmd_valid), .bk_cmd_ready(bk_cmd_ready), .bk_cmd_wr(bk_cmd_wr),
        .bk_cmd_addr(bk_cmd_addr), .bk_cmd_bursts(bk_cmd_bursts), .bk_cmd_id(bk_cmd_id),
        .bk_cmd_bypass(bk_cmd_bypass), .bk_cmd_cwf(bk_cmd_cwf), .bk_cmd_drain(bk_cmd_drain),
        .bk_wdata_valid(bk_wdata_valid), .bk_wdata_ready(bk_wdata_ready), .bk_wdata(bk_wdata), .bk_wdata_last(bk_wdata_last),
        .bk_rdata_valid(bk_rdata_valid), .bk_rdata_ready(bk_rdata_ready), .bk_rdata(bk_rdata),
        .bk_rdata_id(bk_rdata_id), .bk_rdata_last(bk_rdata_last),
        .cfg_dramcache_en(cfg_dramcache_en), .cfg_gpu_flat_mode(cfg_gpu_flat_mode), .cfg_passthrough_all(cfg_passthrough_all),
        .cfg_btt_base_burst(cfg_btt_base_burst), .cfg_slab_base_id(cfg_slab_base_id),
        .cfg_roofline_win(cfg_roofline_win), .cfg_hbm_bw_inv_q8(cfg_hbm_bw_inv_q8), .cfg_bk_bw_inv_q8(cfg_bk_bw_inv_q8),
        .cfg_psel_hyst(cfg_psel_hyst), .cfg_rf_db_shift(cfg_rf_db_shift), .cfg_dwell_thresh(cfg_dwell_thresh),
        .cfg_drain_walk_max(cfg_drain_walk_max), .cfg_mbpf_age_thresh(cfg_mbpf_age_thresh),
        .cfg_gpu_win(cfg_gpu_win), .cfg_gpu_warmup_fills(cfg_gpu_warmup_fills),
        .cfg_quorum_ovr(cfg_quorum_ovr), .cfg_quorum_mode(cfg_quorum_mode),
        .cfg_is_leader_pc(cfg_is_leader_pc), .stat_local_vote(stat_local_vote),
        .csr_we(csr_we), .csr_idx(csr_idx), .csr_base(csr_base), .csr_mask(csr_mask),
        .csr_mode(csr_mode), .csr_tier_b(csr_tier_b), .csr_valid(csr_valid),
        .csr_chunk_we(csr_chunk_we), .csr_chunk_id(csr_chunk_id), .csr_chunk_mode(csr_chunk_mode), .csr_chunk_pin(csr_chunk_pin),
        .compact_req(compact_req), .compact_slab_id(compact_slab_id),
        .compact_2to1_req(compact_2to1_req), .compact_2to1_cls(compact_2to1_cls),
        .compact_src_slab(compact_src_slab), .compact_src_off(compact_src_off),
        .compact_dst_slab(compact_dst_slab), .compact_dst_off(compact_dst_off),
        .compact_2to1_done(compact_2to1_done), .compact_interlock_active(compact_interlock_active),
        .stat_gpu_active_pt(stat_gpu_active_pt), .stat_target_mode(stat_target_mode)
    );

    wire tb_clk   = dut.clk_b_eq_st7[44];
    wire tb_clk_s = dut.clk_b_sa_eq[30];
    reg xprop_arm = 1'b0, in_pt = 1'b0, in_neural = 1'b0;

    always @(negedge tb_clk) begin
        if (is_noisy) begin
            d_g0=d_io(0,0); d_g1=d_io(1,0); d_g2=d_io(2,0);
            d_g3=d_io(3,1); d_g4=d_io(4,1); d_g5=d_io(5,0);
        end
    end
    wire [37:0] mon_outs = {{
        host_req_ready, host_wdata_ready, host_rdata_valid, host_rdata_last, ^host_rdata,
        host_resp_valid, host_resp_wr, host_resp_mode, host_resp_passthrough, host_resp_bypass,
        host_resp_dbc_hit, host_resp_mtc_hit, host_resp_zero_hit, host_resp_inplace,
        hbm_cmd_valid, hbm_cmd_wr, ^hbm_cmd_addr, ^hbm_cmd_bursts, hbm_wdata_valid, hbm_wdata_last, ^hbm_wdata,
        hbm_rdata_ready, bk_cmd_valid, bk_cmd_wr, bk_wdata_valid, bk_rdata_ready, bist_fail_any, compact_req,
        stat_gpu_active_pt, stat_target_mode, stat_local_vote, ^host_resp_id, ^hbm_cmd_id, ^bk_cmd_id, host_resp_cwf
    }};
    always @(mon_outs) begin
        if (is_noisy && xprop_arm && rst_n === 1'b1) begin
            last_out_chg_t = $realtime;
            if (last_tbclk_rise_t > 0.0 && $realtime > last_tbclk_rise_t) begin
                if ((($realtime - last_tbclk_rise_t)*1000.0) < min_out_hd_ps) min_out_hd_ps = ($realtime - last_tbclk_rise_t)*1000.0;
                if ((($realtime - last_tbclk_rise_t)*1000.0) < out_hd_lim) out_hd_v = out_hd_v + 1;
            end
        end
    end
    always @(posedge tb_clk) begin
        if (is_noisy && xprop_arm && rst_n === 1'b1) begin
            if (^mon_outs === 1'bx || ^mon_outs === 1'bz) out_x_v = out_x_v + 1;
            if (last_out_chg_t > 0.0) begin
                if ((($realtime - last_out_chg_t)*1000.0) < min_out_su_ps) min_out_su_ps = ($realtime - last_out_chg_t)*1000.0;
                if ((($realtime - last_out_chg_t)*1000.0) < out_su_lim) out_su_v = out_su_v + 1;
            end
        end
        last_tbclk_rise_t = $realtime;
    end

    integer phase_id = 0;
    integer b1_gclk [0:15], b2_gclk [0:15], post_b2_gclk [0:15], b3_gclk [0:15], b4_gclk [0:15], b5_gclk [0:15], vcd_gclk [0:15];
    integer b1_gclk_sum = 0, b2_gclk_min = 0, b2_gclk_max = 0, post_b2_sum = 0, b4_gclk_sum = 0, b5_gclk_sum = 0;
    real t_vcd_s = 0.0, t_vcd_e = 0.0;
{chr(10).join(gclk_mons)}

    integer xprop_viols = 0, lane_x_viols = 0, pt_clken_viols = 0, cyc_cnt = 0;
    reg [255:0] prev_lane_out = 256'd0;
    integer lane_toggles [0:15];
    reg [63:0] neural_wr_crc = 64'hCBF29CE484222325, neural_rd_crc = 64'hCBF29CE484222325;
    wire [255:0] real_lanes = dut.codec_out_data;

    wire ctrl_x = ^{{host_req_ready, host_wdata_ready, host_rdata_valid, host_rdata_last,
                    host_resp_valid, hbm_cmd_valid, hbm_wdata_valid, hbm_rdata_ready,
                    bk_cmd_valid, bk_wdata_valid, bk_rdata_ready, bist_fail_any, compact_req, stat_local_vote}};

    integer li;
    always @(posedge tb_clk) begin
        cyc_cnt <= cyc_cnt + 1;
        if (xprop_arm && rst_n === 1'b1) begin
            if (ctrl_x === 1'bx || ctrl_x === 1'bz) xprop_viols = xprop_viols + 1;
            if (^real_lanes === 1'bx || ^real_lanes === 1'bz) begin
                if (lane_x_viols < 5) $display("LANE_X_AT cyc=%0d t=%0.3f real_lanes=%h", cyc_cnt, $realtime, real_lanes);
                lane_x_viols = lane_x_viols + 1;
            end
            for (li = 0; li < 16; li = li + 1) begin
                if (real_lanes[li*16 +: 16] !== prev_lane_out[li*16 +: 16])
                    lane_toggles[li] = lane_toggles[li] + 1;
            end
            prev_lane_out <= real_lanes;
            if (in_pt && dut.u_ctrl.codec_clk_en !== 1'b0)
                pt_clken_viols = pt_clken_viols + 1;
        end
    end

    reg [5:0]   resp_log_id  [0:63];
    reg         resp_log_pt  [0:63];
    reg         resp_log_dbc [0:63];
    reg         resp_log_inp [0:63];
    reg [7:0]   resp_log_b   [0:63];
    integer     resp_log_cnt = 0;
    reg [255:0] rd_cap [0:63];
    integer     rd_cap_cnt = 0;
    integer     dbc_par_rd_cnt = 0, dbc_par_wr_cnt = 0;

    always @(posedge tb_clk) begin
        if (!rst_n) begin
            dbc_par_rd_cnt <= 0; dbc_par_wr_cnt <= 0;
        end else begin
            if (dut.dbc0_sram_ce && dut.dbc1_sram_ce && !dut.dbc0_sram_we && !dut.dbc1_sram_we)
                dbc_par_rd_cnt <= dbc_par_rd_cnt + 1;
            if (dut.dbc0_sram_ce && dut.dbc1_sram_ce && dut.dbc0_sram_we && dut.dbc1_sram_we)
                dbc_par_wr_cnt <= dbc_par_wr_cnt + 1;
            if (host_rdata_valid && host_rdata_ready) begin
                if (rd_cap_cnt < 64) rd_cap[rd_cap_cnt] = host_rdata;
                rd_cap_cnt = rd_cap_cnt + 1;
                if (in_neural)
                    neural_rd_crc = (neural_rd_crc ^ host_rdata[63:0] ^ host_rdata[127:64] ^ host_rdata[191:128] ^ host_rdata[255:192]) * 64'h100000001B3;
            end
            if (host_resp_valid) begin
                if (resp_log_cnt < 64) begin
                    resp_log_id[resp_log_cnt]  = host_resp_id;
                    resp_log_pt[resp_log_cnt]  = host_resp_passthrough;
                    resp_log_dbc[resp_log_cnt] = host_resp_dbc_hit;
                    resp_log_inp[resp_log_cnt] = host_resp_inplace;
                    resp_log_b[resp_log_cnt]   = host_resp_bursts;
                end
                resp_log_cnt = resp_log_cnt + 1;
            end
        end
    end

    reg [255:0] hbm_mem [0:65535];
    reg [24:0]  hbm_q_addr [0:63];
    reg [7:0]   hbm_q_rem  [0:63];
    reg [5:0]   hbm_q_id   [0:63];
    reg [5:0]   hbm_q_hd = 6'd0, hbm_q_tl = 6'd0;
    wire        hbm_q_empty = (hbm_q_hd == hbm_q_tl);
    reg         hbm_wr_act = 1'b0;
    reg [24:0]  hbm_wr_addr_q = 25'd0, last_hbm_wr_addr = 25'd0;
    reg [7:0]   hbm_wr_rem_q = 8'd0, last_hbm_wr_bursts = 8'd0;
    function [15:0] hbm_slot(input [24:0] a); begin hbm_slot = a[15:0] ^ {{a[24:16], 7'd0}}; end endfunction

    always @(posedge tb_clk_s) begin
        if (!rst_n) begin
            hbm_q_hd <= 6'd0; hbm_q_tl <= 6'd0; hbm_wr_act <= 1'b0;
            hbm_cmd_ready <= #(d_g3) 1'b1; hbm_wdata_ready <= #(d_g3) 1'b1;
            hbm_rdata_valid <= #(d_g4) 1'b0; hbm_rdata <= #(d_g4) 256'd0; hbm_rdata_id <= #(d_g4) 6'd0;
            last_hbm_wr_addr <= 25'd0; last_hbm_wr_bursts <= 8'd0;
        end else begin
            if (hbm_cmd_valid && hbm_cmd_ready) begin
                if (hbm_cmd_wr) begin
                    hbm_wr_act <= 1'b1; hbm_wr_addr_q <= hbm_cmd_addr; hbm_wr_rem_q <= hbm_cmd_bursts;
                    last_hbm_wr_addr <= hbm_cmd_addr; last_hbm_wr_bursts <= hbm_cmd_bursts;
                end else begin
                    hbm_q_addr[hbm_q_tl] <= hbm_cmd_addr; hbm_q_rem[hbm_q_tl] <= hbm_cmd_bursts;
                    hbm_q_id[hbm_q_tl] <= hbm_cmd_id; hbm_q_tl <= hbm_q_tl + 6'd1;
                end
            end
            if (hbm_wdata_valid && hbm_wdata_ready) begin
                hbm_mem[hbm_slot(hbm_wr_addr_q)] <= hbm_wdata;
                if (in_neural)
                    neural_wr_crc <= (neural_wr_crc ^ hbm_wdata[63:0] ^ hbm_wdata[127:64] ^ hbm_wdata[191:128] ^ hbm_wdata[255:192]) * 64'h100000001B3;
                hbm_wr_addr_q <= hbm_wr_addr_q + 25'd1;
                if (hbm_wr_rem_q <= 8'd1) hbm_wr_act <= 1'b0; else hbm_wr_rem_q <= hbm_wr_rem_q - 8'd1;
            end
            if (!hbm_rdata_valid || hbm_rdata_ready) begin
                if (!hbm_q_empty) begin
                    hbm_rdata_valid <= #(d_g4) 1'b1;
                    hbm_rdata       <= #(d_g4) hbm_mem[hbm_slot(hbm_q_addr[hbm_q_hd])];
                    hbm_rdata_id    <= #(d_g4) hbm_q_id[hbm_q_hd];
                    if (hbm_q_rem[hbm_q_hd] <= 8'd1) hbm_q_hd <= hbm_q_hd + 6'd1;
                    else begin hbm_q_addr[hbm_q_hd] <= hbm_q_addr[hbm_q_hd] + 25'd1; hbm_q_rem[hbm_q_hd] <= hbm_q_rem[hbm_q_hd] - 8'd1; end
                end else hbm_rdata_valid <= #(d_g4) 1'b0;
            end
        end
    end

    reg [255:0] bk_mem [0:4095];
    reg [31:0]  bk_wr_addr_q = 32'd0, bk_slot_v = 32'd0;
    reg [31:0]  bk_slot_addr [0:31];
    reg [4:0]   bk_slot_rem  [0:31];
    reg [8:0]   bk_slot_dly  [0:31];
    reg [8:0]   cfg_bk_lat = 9'd4;
    integer bi; reg bk_found; reg [4:0] bk_pick;

    always @(posedge tb_clk) begin
        if (!rst_n) begin
            bk_slot_v <= 32'd0; bk_cmd_ready <= #(d_g5) 1'b1; bk_wdata_ready <= #(d_g5) 1'b1;
            bk_rdata_valid <= #(d_g5) 1'b0; bk_rdata <= #(d_g5) 256'd0; bk_rdata_id <= #(d_g5) 5'd0; bk_rdata_last <= #(d_g5) 1'b0;
        end else begin
            for (bi = 0; bi < 32; bi = bi + 1)
                if (bk_slot_v[bi] && bk_slot_dly[bi] > 9'd0) bk_slot_dly[bi] <= bk_slot_dly[bi] - 9'd1;
            if (bk_cmd_valid && bk_cmd_ready) begin
                if (bk_cmd_wr) bk_wr_addr_q <= bk_cmd_addr;
                else begin
                    bk_slot_v[bk_cmd_id] <= 1'b1; bk_slot_addr[bk_cmd_id] <= bk_cmd_addr;
                    bk_slot_rem[bk_cmd_id] <= bk_cmd_bursts; bk_slot_dly[bk_cmd_id] <= cfg_bk_lat;
                end
            end
            if (bk_wdata_valid && bk_wdata_ready) begin
                bk_mem[bk_wr_addr_q[11:0]] <= bk_wdata; bk_wr_addr_q <= bk_wr_addr_q + 32'd1;
            end
            if (!bk_rdata_valid || bk_rdata_ready) begin
                bk_found = 1'b0; bk_pick = 5'd0;
                for (bi = 31; bi >= 0; bi = bi - 1)
                    if (bk_slot_v[bi] && bk_slot_dly[bi] == 9'd0) begin bk_found = 1'b1; bk_pick = bi[4:0]; end
                if (bk_found) begin
                    bk_rdata_valid <= #(d_g5) 1'b1; bk_rdata <= #(d_g5) bk_mem[bk_slot_addr[bk_pick][11:0]];
                    bk_rdata_id <= #(d_g5) bk_pick; bk_rdata_last <= #(d_g5) (bk_slot_rem[bk_pick] <= 5'd1);
                    if (bk_slot_rem[bk_pick] <= 5'd1) bk_slot_v[bk_pick] <= 1'b0;
                    else begin bk_slot_addr[bk_pick] <= bk_slot_addr[bk_pick] + 32'd1; bk_slot_rem[bk_pick] <= bk_slot_rem[bk_pick] - 5'd1; end
                end else begin bk_rdata_valid <= #(d_g5) 1'b0; bk_rdata_last <= #(d_g5) 1'b0; end
            end
        end
    end

    function [255:0] pack_q4_desc(input [1:0] wstate, input [13:0] slab, input [10:0] off, input [4:0] subb);
        reg [255:0] d;
        begin
            d = 256'd0; d[7:0] = 8'hFF; d[17:16] = wstate;
            d[45:32] = slab; d[56:46] = off; d[84:80] = subb;
            pack_q4_desc = d;
        end
    endfunction

    integer tot_errs = 0, passed = 0, t0_x_ok = 0, deadlock_hit = 0;

    task push_req(
        input [5:0] rid, input wr, input [20:0] blk, input [4:0] ch, input [2:0] subl,
        input is_z, input uovr, input [1:0] umode, input [7:0] ptb,
        input integer n_wbeats, input [255:0] seed
    );
        integer b, guard;
        begin
            host_req_valid <= #(d_g0) 1'b1; host_req_id <= #(d_g0) rid; host_req_wr <= #(d_g0) wr;
            host_req_blk_addr <= #(d_g0) blk; host_req_chunk_id <= #(d_g0) ch; host_req_subline <= #(d_g0) subl;
            host_req_ext_tag <= #(d_g0) 16'd0; host_req_is_zero <= #(d_g0) is_z;
            host_req_user_ovr <= #(d_g0) uovr; host_req_user_mode <= #(d_g0) umode; host_req_pt_bursts <= #(d_g0) ptb;
            guard = 0;
            @(posedge tb_clk);
            while (!host_req_ready && guard < 1000) begin @(posedge tb_clk); guard = guard + 1; end
            host_req_valid <= #(d_g0) 1'b0;
            if (wr && n_wbeats > 0) begin
                b = 0; guard = 0;
                while (b < n_wbeats && guard < 2000) begin
                    host_wdata_valid <= #(d_g1) 1'b1; host_wdata <= #(d_g1) (seed + b);
                    @(posedge tb_clk);
                    if (host_wdata_ready) b = b + 1;
                    guard = guard + 1;
                end
                host_wdata_valid <= #(d_g1) 1'b0;
            end
        end
    endtask

    task wait_resps(input integer target, input integer max_c, inout integer errs);
        integer k;
        begin
            k = 0;
            while (resp_log_cnt < target && k < max_c) begin @(posedge tb_clk); k = k + 1; end
            if (resp_log_cnt < target) begin errs = errs + 1; deadlock_hit = 1; end
        end
    endtask

    integer e, hi, min_toggles, qb_ok, sp_rd, sp_wr;
    reg [24:0] h_addr, d_addr;
    reg [14:0] hash15;
    reg [7:0]  enc_b;

    initial begin
        #0.001; // Let plusargs parse before SDF annotation!
        for (li = 0; li < 16; li = li + 1) begin
            lane_toggles[li] = 0; b1_gclk[li] = 0; b2_gclk[li] = 0; post_b2_gclk[li] = 0;
            b3_gclk[li] = 0; b4_gclk[li] = 0; b5_gclk[li] = 0; vcd_gclk[li] = 0;
        end
        for (hi = 0; hi < 65536; hi = hi + 1) hbm_mem[hi] = 256'd0;
        for (hi = 0; hi < 4096; hi = hi + 1) bk_mem[hi] = 256'hBACC_0000_0000_0000 + hi;
{sdf_blk}
        #0.05;
        if (host_req_ready === 1'bx && hbm_cmd_valid === 1'bx && ^real_lanes === 1'bx) begin
            t0_x_ok = 1;
            $display("[PASS] T0_XBOOT: 2.249M-cell 5-level ZERO-BLACKBOX pc_bank_d2_bp_rev3_icg boots at explicit 1'bx!"); $fflush;
        end
        // Sync-reset-safe 185-cycle flush (D2 pipeline=156 cyc + 8-station u_pio/u_cpipe; u_lane_icg ENA=lane_en|~rst_n clocks all 16 lanes cleanly out of 1'bx!)
        rst_n = 1'b0; repeat (185) @(posedge tb_clk);
        if (is_noisy) #(t_rst_ns + (({{$random(j_seed)}} % 2001)/1000.0 - 1.0)*rjit_amp);
        else #(t_rst_ns);
        rst_n = 1'b1;
        repeat (20) @(posedge tb_clk);
        xprop_arm = 1'b1;
        e = 0;

        if (vcd_mode == 1) begin
            cfg_passthrough_all <= #(d_g2) 1'b1;
            repeat (16) @(posedge tb_clk);
            $dumpfile(vcd_fname);
            $dumpvars(2, dut);
            $dumpon;
            t_vcd_s = $realtime; phase_id = 77;
            resp_log_cnt = 0; rd_cap_cnt = 0;
            push_req(6'd1, 1'b1, 21'h000100, 5'd2, 3'd0, 1'b0, 1'b0, 2'b00, 8'd4, 4, 256'hABCD_0000);
            wait_resps(1, 350, e);
            push_req(6'd2, 1'b0, 21'h000100, 5'd2, 3'd0, 1'b0, 1'b0, 2'b00, 8'd4, 0, 256'd0);
            wait_resps(2, 350, e);
            repeat (16) @(posedge tb_clk);
            phase_id = 0; t_vcd_e = $realtime;
            $dumpoff;
            $display("BANK_ICG_VCD mode=pt_0of16 gclk=[{gclk_fmt}] t_start=%0.3f t_end=%0.3f errs=%0d", {gclk_args}, t_vcd_s, t_vcd_e, e);
            $finish;
        end else if (vcd_mode == 2) begin
            cfg_passthrough_all <= #(d_g2) 1'b1;
            repeat (16) @(posedge tb_clk);
            force dut.l0_en_lo_q[0] = 1'b1;
            repeat (20) @(posedge tb_clk);
            $dumpfile(vcd_fname);
            $dumpvars(2, dut);
            $dumpon;
            t_vcd_s = $realtime; phase_id = 77;
            for (hi = 0; hi < 48; hi = hi + 1) begin
                force dut.l0_in_lo_q[15:0] = (16'hA5A5 ^ (hi * 16'h0103));
                @(posedge tb_clk);
            end
            phase_id = 0; t_vcd_e = $realtime;
            $dumpoff;
            release dut.l0_in_lo_q[15:0];
            release dut.l0_en_lo_q[0];
            $display("BANK_ICG_VCD mode=mask_1of16 gclk=[{gclk_fmt}] t_start=%0.3f t_end=%0.3f errs=%0d", {gclk_args}, t_vcd_s, t_vcd_e, e);
            $finish;
        end else if (vcd_mode == 3) begin
            cfg_passthrough_all <= #(d_g2) 1'b0;
            repeat (16) @(posedge tb_clk);
            $dumpfile(vcd_fname);
            $dumpvars(2, dut);
            $dumpon;
            t_vcd_s = $realtime; phase_id = 77;
            resp_log_cnt = 0; rd_cap_cnt = 0;
            push_req(6'd3, 1'b1, 21'h000041, 5'd2, 3'd0, 1'b0, 1'b1, 2'b01, 8'd0, 16, 256'h512B_0000);
            wait_resps(1, 700, e);
            push_req(6'd6, 1'b0, 21'h000041, 5'd2, 3'd0, 1'b0, 1'b1, 2'b01, 8'd0, 0, 256'd0);
            wait_resps(2, 700, e);
            phase_id = 0; t_vcd_e = $realtime;
            $dumpoff;
            $display("BANK_ICG_VCD mode=neural_16of16 gclk=[{gclk_fmt}] t_start=%0.3f t_end=%0.3f errs=%0d", {gclk_args}, t_vcd_s, t_vcd_e, e);
            $finish;
        end

        // B1: Raw Pass-Through bit-exact + strict 0.000% codec_clk_en + LITERAL 0/0 GCLK edges on ALL 16/16 lanes!
        e = 0; in_pt = 1'b1;
        cfg_passthrough_all <= #(d_g2) 1'b1;
        repeat (16) @(posedge tb_clk);
        phase_id = 1;
        resp_log_cnt = 0; rd_cap_cnt = 0;
        push_req(6'd1, 1'b1, 21'h000100, 5'd2, 3'd0, 1'b0, 1'b0, 2'b00, 8'd4, 4, 256'hABCD_0000);
        wait_resps(1, 350, e);
        push_req(6'd2, 1'b0, 21'h000100, 5'd2, 3'd0, 1'b0, 1'b0, 2'b00, 8'd4, 0, 256'd0);
        wait_resps(2, 350, e);
        phase_id = 0;
        if (!resp_log_pt[1] || rd_cap_cnt != 4 || rd_cap[0] !== 256'hABCD_0000 || rd_cap[3] !== 256'hABCD_0003) e = e + 1;
        b1_gclk_sum = 0; for (li = 0; li < 16; li = li + 1) b1_gclk_sum = b1_gclk_sum + b1_gclk[li];
        in_pt = 1'b0; cfg_passthrough_all <= #(d_g2) 1'b0;
        repeat (16) @(posedge tb_clk);
        if (e == 0 && pt_clken_viols == 0 && b1_gclk_sum == 0) begin passed = passed + 1; $display("[PASS] B1_PT: bit-exact 4-beat PT + 0.000%% codec_clk_en + LITERAL 0 GCLK edges across all 16/16 ICGx4 lanes!"); $fflush; end
        else begin tot_errs = tot_errs + e + pt_clken_viols + b1_gclk_sum; $display("[FAIL] B1_PT e=%0d pt_cg=%0d b1_gclk=%0d cap=%0d", e, pt_clken_viols, b1_gclk_sum, rd_cap_cnt); $fflush; end

        // B2: 512B Real GPU-Baked Neural Encode & Decode through ALL 16 D2 lanes
        e = 0; in_neural = 1'b1; phase_id = 2; resp_log_cnt = 0; rd_cap_cnt = 0;
        push_req(6'd3, 1'b1, 21'h000041, 5'd2, 3'd0, 1'b0, 1'b1, 2'b01, 8'd0, 16, 256'h512B_0000);
        wait_resps(1, 700, e);
        enc_b = last_hbm_wr_bursts;
        push_req(6'd4, 1'b1, 21'h000041, 5'd2, 3'd0, 1'b0, 1'b1, 2'b01, 8'd0, 16, 256'h512C_0000);
        wait_resps(2, 700, e);
        push_req(6'd5, 1'b1, 21'h000042, 5'd2, 3'd0, 1'b0, 1'b1, 2'b01, 8'd0, 16, 256'h4096_0000);
        wait_resps(3, 700, e);
        push_req(6'd6, 1'b0, 21'h000041, 5'd2, 3'd0, 1'b0, 1'b1, 2'b01, 8'd0, 0, 256'd0);
        wait_resps(4, 700, e);
        push_req(6'd7, 1'b0, 21'h000042, 5'd2, 3'd0, 1'b0, 1'b1, 2'b01, 8'd0, 0, 256'd0);
        wait_resps(5, 700, e);
        in_neural = 1'b0; phase_id = 0;
        repeat (40) @(posedge tb_clk);
        phase_id = 29;
        repeat (16) @(posedge tb_clk);
        phase_id = 0;
        b2_gclk_min = b2_gclk[0]; b2_gclk_max = b2_gclk[0];
        post_b2_sum = 0;
        for (li = 0; li < 16; li = li + 1) begin
            if (b2_gclk[li] < b2_gclk_min) b2_gclk_min = b2_gclk[li];
            if (b2_gclk[li] > b2_gclk_max) b2_gclk_max = b2_gclk[li];
            post_b2_sum = post_b2_sum + post_b2_gclk[li];
        end
        if (!resp_log_inp[1] || rd_cap_cnt != 4 || enc_b == 8'd0 || b2_gclk_min == 0 || post_b2_sum != 0) e = e + 1;
        if (e == 0) begin passed = passed + 1; $display("[PASS] B2_NEURAL_16LANE: 512B 16-lane D2 GPU-baked enc/dec (bursts=%0d, inp=%b, gclk=[%0d..%0d], post_idle=%0d)", enc_b, resp_log_inp[1], b2_gclk_min, b2_gclk_max, post_b2_sum); $fflush; end
        else begin tot_errs = tot_errs + e; $display("[FAIL] B2_NEURAL_16LANE e=%0d inp=%b bursts=%0d rd_cap=%0d b2_gclk=[%0d..%0d] post=%0d", e, resp_log_inp[1], enc_b, rd_cap_cnt, b2_gclk_min, b2_gclk_max, post_b2_sum); $fflush; end

        // B3: Unified Rev-3 CPU DRAM-Cache
        e = 0; phase_id = 3; cfg_dramcache_en <= #(d_g2) 1'b1; cfg_gpu_flat_mode <= #(d_g2) 1'b0;
        repeat (16) @(posedge tb_clk);
        h_addr = cfg_btt_base_burst + {{7'd0, 3'd2, 8'h41, 7'd0}};
        hash15 = ({{4'd0, 11'd0}}) ^ {{5'd2, 10'd0}};
        hbm_mem[hbm_slot(h_addr)] = {{240'd0, 1'b1, hash15}};
        d_addr = cfg_btt_base_burst + {{7'd0, 3'd2, 8'h41, 7'd4}};
        hbm_mem[hbm_slot(d_addr)] = pack_q4_desc(2'b10, 14'h0010, 11'h020, (enc_b != 8'd0) ? enc_b[4:0] : 5'd9);
        for (hi = 0; hi < 16; hi = hi + 1)
            hbm_mem[hbm_slot({{14'h0010, 11'h020}} + hi)] = 256'hC0DE_0000_0000_0000 + hi;
        sp_rd = dbc_par_rd_cnt; sp_wr = dbc_par_wr_cnt; resp_log_cnt = 0; rd_cap_cnt = 0;
        push_req(6'd13, 1'b0, 21'h000208, 5'd2, 3'd0, 1'b0, 1'b0, 2'b01, 8'd0, 0, 256'd0);
        wait_resps(1, 800, e);
        repeat (32) @(posedge tb_clk);
        push_req(6'd14, 1'b0, 21'h000208, 5'd2, 3'd0, 1'b0, 1'b0, 2'b01, 8'd0, 0, 256'd0);
        wait_resps(2, 350, e);
        push_req(6'd15, 1'b1, 21'h000208, 5'd2, 3'd1, 1'b0, 1'b0, 2'b01, 8'd0, 2, 256'hCAFE_1111_0000);
        wait_resps(3, 350, e);
        rd_cap_cnt = 0;
        push_req(6'd16, 1'b0, 21'h000208, 5'd2, 3'd1, 1'b0, 1'b0, 2'b01, 8'd0, 0, 256'd0);
        wait_resps(4, 350, e);
        phase_id = 0;
        if (!resp_log_dbc[1] || !resp_log_dbc[2] || !resp_log_dbc[3] ||
            (dbc_par_wr_cnt - sp_wr) < 9 || (dbc_par_rd_cnt - sp_rd) < 2 ||
            rd_cap[0] !== 256'hCAFE_1111_0000 || rd_cap[1] !== 256'hCAFE_1111_0001) e = e + 1;
        if (e == 0) begin passed = passed + 1; $display("[PASS] B3_CPU_DBC_8T: 4B+1B + 16-lane decode + 2-bank 8T DBC (par_wr=%0d par_rd=%0d)", dbc_par_wr_cnt-sp_wr, dbc_par_rd_cnt-sp_rd); $fflush; end
        else begin tot_errs = tot_errs + e; $display("[FAIL] B3_CPU_DBC_8T e=%0d dbc=%b%b%b pwr=%0d prd=%0d", e, resp_log_dbc[1], resp_log_dbc[2], resp_log_dbc[3], dbc_par_wr_cnt-sp_wr, dbc_par_rd_cnt-sp_rd); $fflush; end

        // B4: Non-Blocking Hit-Under-Miss (HUM) OoO [2,3,4,1] + LITERAL 0 GCLK edges across all 16/16 lanes!
        e = 0; cfg_bk_lat = 9'd28; resp_log_cnt = 0;
        repeat (16) @(posedge tb_clk);
        phase_id = 4;
        push_req(6'd1, 1'b0, 21'h000300, 5'd2, 3'd0, 1'b0, 1'b0, 2'b01, 8'd0, 0, 256'd0);
        @(posedge tb_clk);
        push_req(6'd2, 1'b0, 21'h000208, 5'd2, 3'd1, 1'b0, 1'b0, 2'b01, 8'd0, 0, 256'd0);
        @(posedge tb_clk);
        push_req(6'd3, 1'b0, 21'h000310, 5'd2, 3'd0, 1'b1, 1'b0, 2'b01, 8'd0, 0, 256'd0);
        @(posedge tb_clk);
        push_req(6'd4, 1'b0, 21'h000010, 5'd0, 3'd0, 1'b0, 1'b0, 2'b00, 8'd2, 0, 256'd0);
        wait_resps(4, 400, e);
        phase_id = 0;
        b4_gclk_sum = 0; for (li = 0; li < 16; li = li + 1) b4_gclk_sum = b4_gclk_sum + b4_gclk[li];
        if (!(resp_log_id[0]==6'd2 && resp_log_id[1]==6'd3 && resp_log_id[2]==6'd4 && resp_log_id[3]==6'd1) || b4_gclk_sum != 0) e = e + 1;
        if (e == 0) begin passed = passed + 1; $display("[PASS] B4_HUM_OOO: Non-Blocking HUM OoO [%0d,%0d,%0d,%0d] + 0 GCLK edges", resp_log_id[0], resp_log_id[1], resp_log_id[2], resp_log_id[3]); $fflush; end
        else begin tot_errs = tot_errs + e; $display("[FAIL] B4_HUM_OOO e=%0d got=[%0d,%0d,%0d,%0d] b4_gclk=%0d", e, resp_log_id[0], resp_log_id[1], resp_log_id[2], resp_log_id[3], b4_gclk_sum); $fflush; end

        // B5: Rev-3 4-Pin Global Stack Quorum + BootClamp BIST (ZERO AVFS!) + LITERAL 0 GCLK edges across all 16/16 lanes!
        qb_ok = 1; phase_id = 5;
        cfg_is_leader_pc <= #(d_g2) 1'b0;
        cfg_quorum_ovr   <= #(d_g2) 1'b1;
        cfg_quorum_mode  <= #(d_g2) 2'b10;
        bist_cap_ref     <= #(d_g2) 1'b1;
        repeat (4) @(posedge tb_clk);
        bist_cap_ref     <= #(d_g2) 1'b0;
        bist_cmp         <= #(d_g2) 1'b1;
        repeat (24) @(posedge tb_clk);
        if (stat_local_vote !== stat_target_mode || (^stat_local_vote === 1'bx)) qb_ok = 0;
        if (dut.stat_chunk_modes[5:2] !== 4'b1010) qb_ok = 0;
        if (bist_fail_any !== 1'b0) qb_ok = 0;
        cfg_quorum_mode  <= #(d_g2) 2'b01;
        repeat (24) @(posedge tb_clk);
        if (dut.stat_chunk_modes[5:2] !== 4'b0101) qb_ok = 0;
        cfg_quorum_ovr   <= #(d_g2) 1'b0;
        bist_cmp         <= #(d_g2) 1'b0;
        repeat (20) @(posedge tb_clk);
        if (bist_fail_any !== 1'b0) qb_ok = 0;
        phase_id = 0;
        b5_gclk_sum = 0; for (li = 0; li < 16; li = li + 1) b5_gclk_sum = b5_gclk_sum + b5_gclk[li];
        if (qb_ok && b5_gclk_sum == 0) begin passed = passed + 1; $display("[PASS] B5_REV3_QUORUM_BIST: 4-pin Quorum ch1/2 2'b10<->2'b01 + vote=%b + BootClamp BIST fail=0 (0 AVFS!) + 0 GCLK edges", stat_local_vote); $fflush; end
        else begin tot_errs = tot_errs + 1; $display("[FAIL] B5_REV3_QUORUM_BIST ok=%0d target=%b vote=%b ch12=%b bfail=%b b5_gclk=%0d", qb_ok, stat_target_mode, stat_local_vote, dut.stat_chunk_modes[5:2], bist_fail_any, b5_gclk_sum); $fflush; end

        min_toggles = lane_toggles[0];
        for (li = 1; li < 16; li = li + 1) if (lane_toggles[li] < min_toggles) min_toggles = lane_toggles[li];

        if (is_noisy)
            $display("ZBB_NOISY_METRICS per=[%0.1f,%0.1f] hi=[%0.1f,%0.1f] dinN=[%0.1f,%0.1f] dinS=[%0.1f,%0.1f] out_su=%0.1f out_hd=%0.1f v_out=%0d/%0d/%0d",
                     min_per_ps, max_per_ps, min_hi_ps, max_hi_ps, min_din_n_ps, max_din_n_ps, min_din_s_ps, max_din_s_ps, min_out_su_ps, min_out_hd_ps, out_su_v, out_hd_v, out_x_v);
        $display("BANK_ICG_GCLK b1_pt=%0d b2_min=%0d b2_max=%0d post_b2=%0d b3_0=%0d b4_hum=%0d b5_qb=%0d",
                 b1_gclk_sum, b2_gclk_min, b2_gclk_max, post_b2_sum, b3_gclk[0], b4_gclk_sum, b5_gclk_sum);
        $display("ZBB_SUMMARY t0_x=%0d pass=%0d/5 errs=%0d xprop=%0d lane_x=%0d pt_clken=%0d dead=%0d min_tog=%0d wr_crc=%016h rd_crc=%016h cycles=%0d",
                 t0_x_ok, passed, tot_errs, xprop_viols, lane_x_viols, pt_clken_viols, deadlock_hit, min_toggles, neural_wr_crc, neural_rd_crc, cyc_cnt);
        $finish;
    end
endmodule
""")


def compile_universal_bins(prep: dict, need_modes: tuple[str, ...] = ("typ", "min")) -> dict[str, Path]:
    bins: dict[str, Path] = {}
    meta_p = WK / "univ_bins_meta.json"
    sha_sig = f"{prep['routed_sha256']}:{sha256_file(prep['lane_v'])}:rst185"
    meta = json.loads(meta_p.read_text()) if meta_p.exists() else {}
    to_build = []
    for tm in need_modes:
        bp = WK / f"sim_d2_rev3_univ_{tm}"
        if bp.exists() and meta.get(f"sig_{tm}") == sha_sig:
            bins[tm] = bp
        else:
            to_build.append(tm)
    if not to_build:
        return bins

    def _build(tm: str) -> tuple[str, Path]:
        tb = WK / f"tb_zbb_d2_rev3_univ_{tm}.v"
        bp = WK / f"sim_d2_rev3_univ_{tm}"
        write_universal_tb(tb, tm, prep)
        ts = time.perf_counter()
        subprocess.run(
            [IV, "-g2012", "-gspecify", "-DUSE_SRAM_8T", f"-T{tm}", "-o", str(bp),
             str(LIB), str(MEM), str(prep["ic_mod_v"]), *[str(p) for p in REV3_D2_LEAF_NETS],
             str(GPU_V), str(prep["lane_v"]), str(QUAD_V), str(CTRL_P), str(prep["bank_v"]), str(tb)],
            check=True, capture_output=True,
        )
        print(f"  [COMPILE] Built universal {bp.name} (-T{tm}, {bp.stat().st_size/1e9:.2f}GB) in {time.perf_counter()-ts:.1f}s", flush=True)
        return tm, bp

    # ONLY 2 parallel compiles max (~56 GiB peak, >60 GiB free!)
    with ThreadPoolExecutor(max_workers=2) as ex:
        for tm, bp in [f.result() for f in [ex.submit(_build, m) for m in to_build]]:
            bins[tm] = bp
            meta[f"sig_{tm}"] = sha_sig
    meta_p.write_text(json.dumps(meta, indent=2) + "\n")
    return bins


def main() -> None:
    t0 = time.perf_counter()
    prep_only = "--prep-only" in sys.argv
    dump_vcds = "--dump-vcds" in sys.argv
    vcd_only = "--vcd-only" in sys.argv
    sel = [a for a in sys.argv[1:] if not a.startswith("-")]

    prep = prep_bank_d2_rev3_icg()
    leaf_counts = {
        "blk_hfv3_online_ctrl_d78": 5798,
        "blk_exactnorm_96_p7_u60": 24964,
        "blk_nibble_softmax_p11_m1024": 19668,
        "blk_tans4b_p8_m1024": 5325,
    }
    leaf_sum = (
        leaf_counts["blk_hfv3_online_ctrl_d78"]
        + 2 * leaf_counts["blk_exactnorm_96_p7_u60"]
        + 2 * leaf_counts["blk_nibble_softmax_p11_m1024"]
        + 2 * leaf_counts["blk_tans4b_p8_m1024"]
    )
    tot_cells = prep["n_bank_std"] + prep["n_ctrl"] + 4 * prep["n_quad"] + 16 * (prep["n_lane"] + leaf_sum)
    print("=== FINAL BLOCK #9/10 REV-3 ZERO-BLACKBOX 5-LEVEL PER-LANE ICGx4 pc_bank_d2_bp_rev3_icg ===", flush=True)
    print(f"  SHA={prep['routed_sha256'][:12]} ({prep['top_lvt_pct']}%L/{prep['top_slvt_pct']}%SL, DFF_L={prep['dff_l']}/DFF_SL={prep['dff_sl']}) | TOTAL={tot_cells:,} REAL 3D-.spef MIXED_LVT_SLVT SDF CELLS!", flush=True)
    if prep_only:
        print(f"  [PREP_ONLY] Done in {time.perf_counter()-t0:.1f}s!", flush=True)
        return

    bins = compile_universal_bins(prep, ("typ",) if (sel and all("ff_hold" not in s for s in sel)) else ("typ", "min"))

    tag_id = {"070v_tt": 0, "050v_tt": 1, "ff_hold": 2}
    corners = [
        {"cn": "0p70v_tt_1p00ghz",              "tag": "070v_tt", "tmode": "typ", "fq": 1.000, "fmin": F_MIN_070,
         "drv_n": 0.350, "drv_s": 0.350, "rst": 0.350,
         "mtc": 0.1494, "dbc": 0.1486, "mbpf": 0.1071, "hfv3": 0.1769, "rom": 0.1150},
        {"cn": "0p50v_tt_0p342ghz",             "tag": "050v_tt", "tmode": "typ", "fq": 0.342, "fmin": F_MIN_050,
         "drv_n": 0.650, "drv_s": 0.650, "rst": 0.700,
         "mtc": 0.4648, "dbc": 0.4624, "mbpf": 0.3434, "hfv3": 0.5372, "rom": 0.3800},
        {"cn": "ff_hold_1p00ghz",               "tag": "ff_hold", "tmode": "min", "fq": 1.000, "fmin": F_MIN_FF,
         "drv_n": 0.350, "drv_s": 0.350, "rst": 0.350,
         "mtc": 0.1150, "dbc": 0.1145, "mbpf": 0.0830, "hfv3": 0.1360, "rom": 0.0920},
        {"cn": "0p70v_tt_1p00ghz_noisy_clk_io", "tag": "070v_tt", "tmode": "typ", "fq": 1.000, "fmin": F_MIN_070,
         "drv_n": 0.350, "drv_s": 0.350, "rst": 0.350,
         "mtc": 0.1494, "dbc": 0.1486, "mbpf": 0.1071, "hfv3": 0.1769, "rom": 0.1150,
         "noisy": {"seed": 0x3D227010, "j_per_ps": 10.0, "j_dcd_ps": 10.0, "din_north_ps": (300.0, 410.0), "din_south_ps": (300.0, 410.0), "rst_jit_ps": 20.0, "out_win_ps": (50.0, 20.0)}},
        {"cn": "0p50v_tt_0p342ghz_noisy_clk_io","tag": "050v_tt", "tmode": "typ", "fq": 0.342, "fmin": F_MIN_050,
         "drv_n": 0.650, "drv_s": 0.650, "rst": 0.700,
         "mtc": 0.4648, "dbc": 0.4624, "mbpf": 0.3434, "hfv3": 0.5372, "rom": 0.3800,
         "noisy": {"seed": 0x3D225034, "j_per_ps": 25.0, "j_dcd_ps": 35.0, "din_north_ps": (550.0, 750.0), "din_south_ps": (550.0, 750.0), "rst_jit_ps": 40.0, "out_win_ps": (100.0, 40.0)}},
        {"cn": "ff_hold_1p00ghz_noisy_clk_io",  "tag": "ff_hold", "tmode": "min", "fq": 1.000, "fmin": F_MIN_FF,
         "drv_n": 0.350, "drv_s": 0.350, "rst": 0.350,
         "mtc": 0.1150, "dbc": 0.1145, "mbpf": 0.0830, "hfv3": 0.1360, "rom": 0.0920,
         "noisy": {"seed": 0x3D22FF10, "j_per_ps": 10.0, "j_dcd_ps": 10.0, "din_north_ps": (300.0, 410.0), "din_south_ps": (300.0, 410.0), "rst_jit_ps": 20.0, "out_win_ps": (50.0, 20.0)}},
        {"cn": "0p70v_tt_cliff_2p00ghz",        "tag": "070v_tt", "tmode": "typ", "fq": 2.000, "fmin": F_MIN_070,
         "drv_n": 0.200, "drv_s": 0.200, "rst": 0.250,
         "mtc": 0.1494, "dbc": 0.1486, "mbpf": 0.1071, "hfv3": 0.1769, "rom": 0.1150, "is_cliff": True},
    ]

    def mk_plusargs(c: dict, vcd_mode: int = 0, vcd_file: str = "") -> list[str]:
        T = 1.0 / c["fq"]
        args = [
            f"+SDF_TAG={tag_id[c['tag']]}",
            f"+CLK_HALF_NS={T/2:.6f}",
            f"+DRV_N_NS={c['drv_n']:.6f}",
            f"+DRV_S_NS={c['drv_s']:.6f}",
            f"+RST_NS={c['rst']:.6f}",
            f"+VCD_MODE={vcd_mode}",
            f"+SRAM_MTC16_DELAY_NS={c['mtc']:.4f}",
            f"+SRAM_DBC16_DELAY_NS={c['dbc']:.4f}",
            f"+SRAM_MBPF_DELAY_NS={c['mbpf']:.4f}",
            f"+SRAM_DELAY_NS={c['hfv3']:.4f}",
            f"+ROM_DELAY_NS={c['rom']:.4f}",
        ]
        if vcd_file:
            args.append(f"+VCD_FILE={vcd_file}")
        if c.get("noisy") and vcd_mode == 0:
            ns = c["noisy"]
            args += [
                "+IS_NOISY=1",
                f"+J_SEED={ns['seed']:08X}",
                f"+J_PER_NS={ns['j_per_ps']/1000.0:.6f}",
                f"+J_DCD_NS={ns['j_dcd_ps']/1000.0:.6f}",
                f"+DN_MIN={ns['din_north_ps'][0]/1000.0:.6f}",
                f"+DN_MAX={ns['din_north_ps'][1]/1000.0:.6f}",
                f"+DS_MIN={ns['din_south_ps'][0]/1000.0:.6f}",
                f"+DS_MAX={ns['din_south_ps'][1]/1000.0:.6f}",
                f"+RJIT_NS={ns['rst_jit_ps']/1000.0:.6f}",
                f"+OUT_SU_PS={ns['out_win_ps'][0]:.3f}",
                f"+OUT_HD_PS={ns['out_win_ps'][1]:.3f}",
            ]
        else:
            args.append("+IS_NOISY=0")
        return args

    out_p = GLS / "pc_bank_d2_bp_rev3_icg_zero_blackbox_5level_sdf_gls.json"
    existing = json.loads(out_p.read_text()) if out_p.exists() else {}
    res_corners = existing.get("corners", {}) if (sel or vcd_only) else {}

    if not vcd_only:
        run_list = [c for c in corners if c["cn"] in sel] if sel else corners

        def run_c(c: dict) -> tuple[str, dict]:
            cn = c["cn"]
            bp = bins[c["tmode"]]
            ts = time.perf_counter()
            sim_to = 300 if c.get("is_cliff") else 2400
            timed_out = False
            try:
                p = subprocess.run([VV, str(bp), *mk_plusargs(c)], capture_output=True, text=True, timeout=sim_to)
                out = p.stdout + "\n" + p.stderr
            except subprocess.TimeoutExpired as e:
                timed_out = True
                out = (e.stdout.decode() if isinstance(e.stdout, bytes) else (e.stdout or "")) + "\n" + (e.stderr.decode() if isinstance(e.stderr, bytes) else (e.stderr or ""))
                out += "\n[CLIFF_TIMEOUT_FSM_COLLAPSE]\n"
            dt = time.perf_counter() - ts
            (WK / f"zbb_d2_rev3_{cn}.log").write_text(out)

            sdf_errs = len(re.findall(r"SDF ERROR:", out))
            t_rst = 195.0 * (1.0 / c["fq"])
            sv = hv = rv = 0
            samps = []
            for ln in out.splitlines():
                m = re.search(r"Timing violation: \$(\w+) at ([0-9.]+)", ln)
                if m and float(m.group(2)) >= t_rst:
                    k = m.group(1)
                    if k == "setup": sv += 1
                    elif k == "hold": hv += 1
                    else: rv += 1
                    if len(samps) < 12: samps.append(ln.strip())
            ms = re.search(r"ZBB_SUMMARY t0_x=(\d+) pass=(\d+)/5 errs=(\d+) xprop=(\d+) lane_x=(\d+) pt_clken=(\d+) dead=(\d+) min_tog=(\d+) wr_crc=([0-9a-fxz]+) rd_crc=([0-9a-fxz]+) cycles=(\d+)", out)
            mg = re.search(r"BANK_ICG_GCLK b1_pt=(\d+) b2_min=(\d+) b2_max=(\d+) post_b2=(\d+) b3_0=(\d+) b4_hum=(\d+) b5_qb=(\d+)", out)
            mn = re.search(r"ZBB_NOISY_METRICS per=\[([0-9.]+),([0-9.]+)\] hi=\[([0-9.]+),([0-9.]+)\] dinN=\[([0-9.]+),([0-9.]+)\] dinS=\[([0-9.]+),([0-9.]+)\] out_su=([0-9.]+) out_hd=([0-9.]+) v_out=(\d+)/(\d+)/(\d+)", out)
            gm = {
                "b1_pt_gclk_sum": int(mg.group(1)),
                "b2_neural_gclk_min": int(mg.group(2)),
                "b2_neural_gclk_max": int(mg.group(3)),
                "post_b2_idle_gclk_sum": int(mg.group(4)),
                "b3_dbc_lane0_gclk": int(mg.group(5)),
                "b4_hum_gclk_sum": int(mg.group(6)),
                "b5_qb_gclk_sum": int(mg.group(7)),
            } if mg else None
            r = {
                "corner": cn, "freq_ghz": c["fq"], "f_gls_min_ghz": c["fmin"], "sdf_errors": sdf_errs, "wall_s": round(dt, 1),
                "setup_viols": sv, "hold_viols": hv, "rec_viols": rv, "sample_viols": samps,
                "t0_xboot": bool(int(ms.group(1))) if ms else False,
                "passed_subtests": int(ms.group(2)) if ms else 0,
                "errors": int(ms.group(3)) if ms else -1,
                "xprop_violations": int(ms.group(4)) if ms else -1,
                "lane_x_violations": int(ms.group(5)) if ms else -1,
                "pt_clken_violations": int(ms.group(6)) if ms else -1,
                "deadlock": bool(int(ms.group(7))) if ms else True,
                "min_lane_toggles": int(ms.group(8)) if ms else 0,
                "neural_wr_crc64": ms.group(9) if ms else "",
                "neural_rd_crc64": ms.group(10) if ms else "",
                "sim_cycles": int(ms.group(11)) if ms else 0,
                "bank_icg_gclk": gm,
                "timed_out": timed_out,
            }
            if mn:
                r["noisy_metrics"] = {
                    "period_range_ps": [float(mn.group(1)), float(mn.group(2))],
                    "high_pulse_range_ps": [float(mn.group(3)), float(mn.group(4))],
                    "input_arrival_north_ps": [float(mn.group(5)), float(mn.group(6))],
                    "input_arrival_south_ps": [float(mn.group(7)), float(mn.group(8))],
                    "min_out_setup_ps": float(mn.group(9)), "min_out_hold_ps": float(mn.group(10)),
                    "out_viols_su_hd_x": [int(mn.group(11)), int(mn.group(12)), int(mn.group(13))],
                }
            if c.get("is_cliff"):
                r["status"] = "CLIFF_CONFIRMED" if (sdf_errs == 0 and (sv > 0 or r["errors"] != 0 or r["passed_subtests"] < 5 or timed_out)) else "CLIFF_FAILED"
            elif c["fq"] < c["fmin"] - 1e-6:
                r["status"] = "FAIL (UNDERCLOCKED_GLS)"
            else:
                out_ok = (not c.get("noisy")) or (bool(mn) and int(mn.group(11)) == 0 and int(mn.group(12)) == 0 and int(mn.group(13)) == 0)
                icg_ok = bool(gm) and (
                    gm["b1_pt_gclk_sum"] == 0 and gm["b2_neural_gclk_min"] > 0
                    and gm["post_b2_idle_gclk_sum"] == 0 and gm["b4_hum_gclk_sum"] == 0 and gm["b5_qb_gclk_sum"] == 0
                )
                r["status"] = "PASS" if (
                    sdf_errs == 0 and sv + hv + rv == 0 and r["t0_xboot"] and r["passed_subtests"] == 5
                    and r["errors"] == 0 and r["xprop_violations"] == 0 and r["lane_x_violations"] == 0
                    and r["pt_clken_violations"] == 0 and not r["deadlock"] and r["min_lane_toggles"] > 0
                    and icg_ok and out_ok
                    and "x" not in r["neural_wr_crc64"] and "x" not in r["neural_rd_crc64"]
                ) else "FAIL"
            gs = f" gclk[pt={gm['b1_pt_gclk_sum']} b2={gm['b2_neural_gclk_min']}..{gm['b2_neural_gclk_max']} post={gm['post_b2_idle_gclk_sum']} hum={gm['b4_hum_gclk_sum']} qb={gm['b5_qb_gclk_sum']}]" if gm else ""
            ns = f" out={r['noisy_metrics']['min_out_setup_ps']:.0f}/{r['noisy_metrics']['min_out_hold_ps']:.0f}ps v={r['noisy_metrics']['out_viols_su_hd_x']}" if "noisy_metrics" in r else ""
            print(f"  [ZBB-D2-REV3:{cn:31s}] {r['status']:15s} pass={r['passed_subtests']}/5 x={r['xprop_violations']}/{r['lane_x_violations']} V={sv}/{hv}/{rv} crc={r['neural_wr_crc64'][:8]}/{r['neural_rd_crc64'][:8]}{gs}{ns} ({dt:.1f}s)", flush=True)
            return cn, r

        # vvp uses ~19 GiB each -> max_workers=3 uses ~57 GiB RAM (>60 GiB free!)
        with ThreadPoolExecutor(max_workers=3) as ex:
            for cn, cr in [f.result() for f in [ex.submit(run_c, c) for c in run_list]]:
                res_corners[cn] = cr

    vcd_recs = existing.get("vcds", [])
    if dump_vcds or vcd_only:
        print("\n=== Dumping 6 Atomic Rev-3 D2 Bank SDF-VCDs (0/16 PT, 1/16 Mask, 16/16 Neural x 0.70V@1.00G & 0.50V@0.342G) for %57 ===", flush=True)
        vcd_jobs = [(c, mode, mid) for c in (corners[0], corners[1]) for mode, mid in (("pt_0of16", 1), ("mask_1of16", 2), ("neural_16of16", 3))]

        def run_vcd(job: tuple[dict, str, int]) -> dict:
            c, mode, mid = job
            tag = c["tag"]
            vname = f"pc_bank_d2_bp_rev3_icg_{mode}_{tag}.vcd"
            final_v = VCD_OUT / vname
            tmp_v = VCD_OUT / f".{vname}.tmp"
            ts = time.perf_counter()
            p = subprocess.run([VV, str(bins["typ"]), *mk_plusargs(c, vcd_mode=mid, vcd_file=str(tmp_v))], capture_output=True, text=True, timeout=2400)
            dt = time.perf_counter() - ts
            out = p.stdout + "\n" + p.stderr
            assert p.returncode == 0 and tmp_v.exists(), f"VCD failed {vname}:\n{out[-1200:]}"
            assert len(re.findall(r"SDF ERROR:", out)) == 0, f"SDF ERROR in {vname}!"
            mm = re.search(r"BANK_ICG_VCD mode=(\S+) gclk=\[([^\]]+)\] t_start=([0-9.]+) t_end=([0-9.]+) errs=(\d+)", out)
            assert mm and int(mm.group(5)) == 0, f"Bad VCD marker in {vname}:\n{out[-800:]}"
            gclks = [int(x) for x in mm.group(2).split(",")]
            if mode == "pt_0of16":
                assert sum(gclks) == 0, f"Expected 0 GCLKs in pt_0of16, got {gclks}"
            elif mode == "mask_1of16":
                assert gclks[0] > 0 and sum(gclks[1:]) == 0, f"Expected ONLY lane 0 active in mask_1of16, got {gclks}"
            else:
                assert all(g > 0 for g in gclks), f"Expected all 16/16 lanes active in neural_16of16, got {gclks}"
            os.replace(tmp_v, final_v)
            rec = {
                "module": "pc_bank_d2_bp_rev3_icg",
                "routed_v_sha256": prep["routed_sha256"],
                "spef_sha256": prep["spef_sha256"],
                "timing_vt": "MIXED_LVT_SLVT",
                "synthetic_vt_remap": False,
                "mode": mode,
                "corner": tag,
                "freq_ghz": c["fq"],
                "period_ns": round(1.0 / c["fq"], 6),
                "top_scope": "tb_pc_bank_d2_bp_rev3_icg.dut",
                "vcd_path": str(final_v),
                "size_bytes": final_v.stat().st_size,
                "lane_gclk_edges": gclks,
                "t_start_ns": float(mm.group(3)),
                "t_end_ns": float(mm.group(4)),
                "sim_s": round(dt, 1),
            }
            print(f"  [REV3_D2_BANK_VCD:{mode:13s}:{tag}] {vname} ({rec['size_bytes']/1e6:.2f}MB) gclk={gclks} ({dt:.1f}s)", flush=True)
            return rec

        with ThreadPoolExecutor(max_workers=3) as ex:
            vcd_recs = [f.result() for f in [ex.submit(run_vcd, j) for j in vcd_jobs]]

        man_p = VCD_OUT / "rev3_icg_vcd_manifest.json"
        man = json.loads(man_p.read_text()) if man_p.exists() else {"vcds": []}
        by_k = {(v["module"], v["mode"], v["corner"]): v for v in man.get("vcds", [])}
        for v in vcd_recs:
            by_k[(v["module"], v["mode"], v["corner"])] = v
        man["vcds"] = sorted(by_k.values(), key=lambda x: (x["module"], x["corner"], x["mode"]))
        man_p.write_text(json.dumps(man, indent=2) + "\n")

    non_cliff = [c for k, c in res_corners.items() if "cliff" not in k and c.get("neural_wr_crc64")]
    wr_crcs = {c["neural_wr_crc64"] for c in non_cliff}
    rd_crcs = {c["neural_rd_crc64"] for c in non_cliff}
    res = {
        "module": "pc_bank_d2_bp_rev3_icg",
        "mode": "ZERO_BLACKBOX_5LEVEL_FULL_SILICON_REV3_MIXED_LVT_SLVT_PER_LANE_ICGX4",
        "routed_v_sha256": prep["routed_sha256"],
        "spef_sha256": prep["spef_sha256"],
        "timing_vt": "MIXED_LVT_SLVT",
        "synthetic_vt_remap": False,
        "avfs_present": False,
        "lvt_cell_pct": prep["top_lvt_pct"],
        "slvt_cell_pct": prep["top_slvt_pct"],
        "top_lvt_cells": prep["top_lvt_cells"],
        "top_slvt_cells": prep["top_slvt_cells"],
        "dff_l": prep["dff_l"],
        "dff_sl": prep["dff_sl"],
        "f_gls_min_ghz": {"070v_tt": F_MIN_070, "050v_tt": F_MIN_050, "ff_hold": F_MIN_FF},
        "hierarchy_sdf_cells": {
            "L1_pc_bank_d2_bp_rev3_icg": prep["n_bank_std"],
            "L1_exact_wire_ic_wrappers": prep["n_bank_ic"],
            "L2_pc_hbm3e_ctrl_rev3_eco11b": prep["n_ctrl"],
            "L3_4x_d2_quad_4lane_tile_rev3_icg": 4 * prep["n_quad"],
            "L4_16x_d2_dense_1l_bitpar_lane_tile_rev3_icg": 16 * prep["n_lane"],
            "L5_112x_real_rev3_leaf_macros": 16 * leaf_sum,
            "total_sdf_cells": tot_cells,
        },
        "corners": res_corners,
        "vcds": vcd_recs,
        "cross_pvt_neural_crc_bit_exact": (len(wr_crcs) == 1 and len(rd_crcs) == 1 and len(non_cliff) > 0),
        "total_passed": sum(1 for c in res_corners.values() if c["status"] in ("PASS", "CLIFF_CONFIRMED")),
        "total_corners": len(res_corners),
        "wall_s": round(time.perf_counter() - t0, 1),
    }
    out_p.write_text(json.dumps(res, indent=2) + "\n")
    print(f"\nDONE FINAL BLOCK #9/10 REV-3 ZERO-BLACKBOX 5-LEVEL pc_bank_d2_bp_rev3_icg ({tot_cells:,} SDF cells): {res['total_passed']}/{res['total_corners']} GREEN, cross_PVT_neural_CRC_exact={res['cross_pvt_neural_crc_bit_exact']} in {res['wall_s']}s -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
