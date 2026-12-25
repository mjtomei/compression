#!/usr/bin/env python3
"""FLAGSHIP REV-3 ZERO-BLACKBOX 4-LEVEL FULL-SILICON PER-LANE ICGx4 SDF-GLS FOR pc_bank_u0_rev3_icg (1,566,061 REAL 3D-.spef MIXED_LVT_SLVT SDF CELLS!)

Links ALL 4 real post-route Rev-3 MIXED_LVT_SLVT silicon hierarchy levels + ALL 13 REAL %53 Compact-v2 8T SRAMs + 8x ROM (ZERO AVFS, 0-LVT-DFF!):
  - Level 1: pc_bank_u0_rev3_icg (8c385b4c / spef 19e35470, 0-DRC, 62.24%L/37.76%SL, 0-LVT-DFF, 5-station reg I/O) =    97,239 real 3D-.spef SDF cells
  - Level 2: pc_hbm3e_ctrl_rev3 ECO11b (fc24591f28e0 / spef 3f3fa1f4, 20,174 sync DFFs, 3x ICGx2_SL, 16.72%L)      =   179,006 real 3D-.spef SDF cells
  - Level 3+4: 8x u0_k2_1l_lane_tile_rev3_icg (f7d744c4 / spef ca245c40, 0-LVT-DFF, 96x real Rev-3 leaf macros)    = 1,289,816 real 3D-.spef SDF cells
  - Level 5: ALL 13 REAL %53 Compact-v2 8T BSIM4 SRAMs + 8x rom_lean_4p75kb (ZERO AVFS, 0 6T SRAMs!)
  TOTAL = 1,566,061 REAL 3D-.spef MIXED_LVT_SLVT SDF CELLS (100% physical VT lock, synthetic_vt_remap=False, 0% windows-wsl compute)!

Hard Rev-3 At-Speed Gates (allow_underclocked_gls_pass: false):
  - 0.70V TT >= 1.000 GHz (clean + noisy_clk_io)
  - 0.50V TT >= 0.342 GHz (clean + noisy_clk_io)
  - 0.77V FF >= 1.000 GHz (clean + noisy_clk_io)
  - Live overclock cliff @ 0.70V 2.000 GHz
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

from normalize_opensta_sdf import normalize_sdf
from run_pc_bank_u0_rev2_zero_blackbox import split_sdf_by_bucket
from scope_partition_netlist import partition_flat_netlist, remap_sdf_instances

GLS = Path("/home/matt/compression/fc_signoff/hbm_pareto_gls")
CW = GLS / "ctrl_rev3_work"
LANE_DIR = GLS / "rev3_lanes_work/u0_k2_1l_lane_tile_rev3_icg"
REV3_LEAVES = GLS / "rev3_macros_work"
WK = GLS / "u0_rev3_icg_zero_blackbox_work"
WK.mkdir(exist_ok=True)
VCD_OUT = Path("/home/matt/compression/results/rev3_per_lane_icg_vcds")
VCD_OUT.mkdir(parents=True, exist_ok=True)

LIB = GLS / "lib" / "asap7_slvt_sdf_gls.v"
MEM = GLS / "lib" / "sram_rom_sdf_models.v"
CTRL_P = CW / "pc_hbm3e_ctrl_rev3_part256.v"
LANE_V = LANE_DIR / "u0_k2_1l_lane_tile_rev3_icg_exact_clk.v"
IV = "/home/matt/.local/oss-cad-suite/bin/iverilog"
VV = "/home/matt/.local/oss-cad-suite/bin/vvp"

F_MIN_070 = 1.000
F_MIN_050 = 0.342
F_MIN_FF = 1.000

REV3_LEAF_MODS = [
    "u0_gpu_w1_r0_c0_bootclamp",
    "u0_gpu_head_0",
    "u0_gpu_head_1",
    "blk_exactnorm_96_p7_u60",
    "blk_nibble_softmax_p11_m1024",
    "blk_tans4b_p8_m1024",
]
REV3_LEAF_NETS = [REV3_LEAVES / f"{m}_part256.v" for m in REV3_LEAF_MODS]
U0_LEAF_INST_MAP = {
    "u_w1": "u0_gpu_w1_r0_c0_bootclamp",
    "u_head0": "u0_gpu_head_0",
    "u_head1": "u0_gpu_head_1",
    "u_exactnorm": "blk_exactnorm_96_p7_u60",
    "u_sm0": "blk_nibble_softmax_p11_m1024",
    "u_sm1": "blk_nibble_softmax_p11_m1024",
    "u_sm2": "blk_nibble_softmax_p11_m1024",
    "u_sm3": "blk_nibble_softmax_p11_m1024",
    "u_tans0": "blk_tans4b_p8_m1024",
    "u_tans1": "blk_tans4b_p8_m1024",
    "u_tans2": "blk_tans4b_p8_m1024",
    "u_tans3": "blk_tans4b_p8_m1024",
}

BANK_MACROS = {
    "u_ctrl", "u_mtc_sram", "u_dbc0_sram", "u_dbc1_sram", "u_mbpf_sram", "u_buf_sram",
    *(f"u_lane_{i}" for i in range(8)),
}


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def strip_bank_macros_sdf(sdf_in: Path, sdf_out: Path) -> int:
    """Keep ALL _ASAP7_ stdcells + sdf_clk_wire_ic cells, drop macro CELL blocks, assert balanced parens."""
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
            # Strip trailing file-closing ')' if this happened to be the last block in sdf_in
            while b_clean.count(")") > b_clean.count("(") and b_clean.endswith(")"):
                b_clean = b_clean[:-1].rstrip()
            kept.append(b_clean)
            n += 1
    kept.append(")")
    out = "\n".join(kept) + "\n"
    assert out.count("(") == out.count(")"), f"Unbalanced parens in {sdf_out}: ({out.count('(')} vs ){out.count(')')}"
    sdf_out.write_text(out)
    return n


def build_exact_bank_netlist_and_sdfs(raw_v: Path) -> tuple[Path, dict[str, Path], int]:
    """Preserve literal 0.0001ps per-sink 3D-.spef wire delays via sdf_clk_wire_ic on:
      (1) ALL macro-output INTERCONNECTs (u_ctrl, 5x 8T SRAMs, 8x U0 lanes -> macro or stdcell),
      (2) ALL primary-input INTERCONNECTs (PORT -> dst),
      (3) ALL multi-sink stdcell INTERCONNECTs whose driver has >10.0ps RC spread across sinks!
    Everything else is single-sink / <=10ps-spread stdcell->stdcell and folds cleanly onto its driver IOPATH."""
    exact_v = WK / "pc_bank_u0_rev3_icg_exact.v"
    src_sdfs = {t: WK / f"bank_{t}_exact_src.sdf" for t in ("070v_tt", "050v_tt", "ff_hold")}
    meta_p = WK / "bank_exact_ic_meta.json"
    if exact_v.exists() and meta_p.exists() and all(p.exists() for p in src_sdfs.values()):
        m = json.loads(meta_p.read_text())
        if m.get("raw_sha256") == sha256_file(raw_v):
            return exact_v, src_sdfs, int(m["n_ic_cells"])

    def _unesc_sdf(s: str) -> str:
        return re.sub(r"\\(.)", r"\1", s)

    ic_re = re.compile(
        r"\(INTERCONNECT\s+(\S+)\s+(\S+)\s+\(([^():\s]*):([^():\s]*):([^():\s]*)\)"
        r"(?:\s+\(([^():\s]*):([^():\s]*):([^():\s]*)\))?\)"
    )

    # Step 1: Identify exact set of (src_raw, dst_raw) INTERCONNECTs to wrap from 070v_tt SDF
    sdf70 = (WK / "pc_bank_u0_rev3_icg_070v_tt.sdf").read_text()
    by_src: dict[str, list[tuple[str, float]]] = {}
    for m in ic_re.finditer(sdf70):
        s_raw, d_raw = m.group(1), m.group(2)
        v = float(m.group(4) or m.group(3) or m.group(5) or 0.0)
        by_src.setdefault(s_raw, []).append((d_raw, v))

    wrap_srcs: set[str] = set()
    for s_raw, arr in by_src.items():
        s_un = _unesc_sdf(s_raw)
        if "/" not in s_un:
            wrap_srcs.add(s_raw)  # Primary input wire
        elif s_un.split("/")[0] in BANK_MACROS:
            wrap_srcs.add(s_raw)  # Macro output wire
        elif len(arr) > 1:
            vs = [x[1] for x in arr]
            if (max(vs) - min(vs)) > 10.0:
                wrap_srcs.add(s_raw)  # Multi-sink stdcell wire with >10ps RC spread

    # Build sink lookup: (inst_unesc, port_name, bit_idx_or_None) -> (s_raw, d_raw)
    # Note: a sink pin has only ONE driver!
    sink_targets: dict[tuple[str, str, int | None], tuple[str, str]] = {}
    for s_raw in wrap_srcs:
        for d_raw, _ in by_src[s_raw]:
            d_un = _unesc_sdf(d_raw)
            if "/" not in d_un:
                continue  # Primary output port (handled by TB monitor / no sink cell)
            inst_un, pin_un = d_un.rsplit("/", 1)
            mb = re.match(r"^([^\[]+)\[(\d+)\]$", pin_un)
            if mb:
                key = (inst_un, mb.group(1), int(mb.group(2)))
            else:
                key = (inst_un, pin_un, None)
            sink_targets[key] = (s_raw, d_raw)

    # Step 2: Parse & rewrite raw_v sink connections, collecting exact wrapper cell names
    vtxt = raw_v.read_text()
    # Parse each instance statement inside module pc_bank_u0_rev3_icg
    inst_re = re.compile(
        r"^(\s*)([A-Za-z_][A-Za-z0-9_]*)\s+(\\[^\s]+|[A-Za-z_][A-Za-z0-9_$]*)\s*\(([\s\S]*?)\)\s*;",
        re.M,
    )
    # Collect vector port ranges from macro definitions or infer LSB=0 from OpenROAD write_verilog (MSB..0 order)
    # OpenROAD ALWAYS writes multi-bit ports in descending MSB..0 order: .port({b[N-1], ..., b[0]}).
    # We double check bit index by matching length N -> bit_idx = (N - 1 - pos).
    new_wires: list[str] = []
    new_insts: list[str] = []
    ic_map: dict[tuple[str, str], str] = {}  # (s_raw, d_raw) -> u_ic_<N>
    ic_idx = 0

    def _rewrite_inst(m: re.Match) -> str:
        nonlocal ic_idx
        ind, mtype, iname_raw, body = m.group(1), m.group(2), m.group(3), m.group(4)
        if mtype in ("module", "endmodule"):
            return m.group(0)
        iname_un = iname_raw[1:] if iname_raw.startswith("\\") else iname_raw
        # Quick check if this instance has any sink pin in sink_targets
        # Pre-index would be faster; let's check via outer dict
        t_pins = targets_by_inst.get(iname_un)
        if not t_pins:
            return m.group(0)

        # Rewrite .port(expr) entries inside body
        def _rewrite_port(pm: re.Match) -> str:
            nonlocal ic_idx
            pname = pm.group(1)
            expr = pm.group(2)
            p_entries = t_pins.get(pname)
            if not p_entries:
                return pm.group(0)
            es = expr.strip()
            if None in p_entries:
                s_raw, d_raw = p_entries[None]
                if not es or es.startswith("1'b"):
                    return pm.group(0)
                ic_name = f"u_bic_{ic_idx}"
                w_name = f"w_bic_{ic_idx}"
                ic_idx += 1
                ic_map[(s_raw, d_raw)] = ic_name
                new_wires.append(f" wire {w_name};")
                new_insts.append(f" sdf_clk_wire_ic {ic_name} (.A({es}), .Y({w_name}));")
                return f".{pname}({w_name})"
            # Vector port: .{pname}({bN-1, ..., b0})
            if es.startswith("{") and es.endswith("}"):
                items = [x.strip() for x in es[1:-1].split(",")]
                nb = len(items)
                changed = False
                for bit_idx, (s_raw, d_raw) in p_entries.items():
                    pos = nb - 1 - bit_idx
                    if 0 <= pos < nb:
                        old_sig = items[pos]
                        if not old_sig or old_sig.startswith("1'b"):
                            continue
                        ic_name = f"u_bic_{ic_idx}"
                        w_name = f"w_bic_{ic_idx}"
                        ic_idx += 1
                        ic_map[(s_raw, d_raw)] = ic_name
                        new_wires.append(f" wire {w_name};")
                        new_insts.append(f" sdf_clk_wire_ic {ic_name} (.A({old_sig}), .Y({w_name}));")
                        items[pos] = w_name
                        changed = True
                if changed:
                    return f".{pname}({{{', '.join(items)}}})"
            return pm.group(0)

        new_body = re.sub(r"\.([A-Za-z_][A-Za-z0-9_]*)\s*\(([^()]*)\)", _rewrite_port, body)
        return f"{ind}{mtype} {iname_raw} ({new_body});"

    targets_by_inst: dict[str, dict[str, dict[int | None, tuple[str, str]]]] = {}
    for (inst_un, pname, bidx), sd in sink_targets.items():
        targets_by_inst.setdefault(inst_un, {}).setdefault(pname, {})[bidx] = sd

    out_v = inst_re.sub(_rewrite_inst, vtxt)
    # Declare ALL w_bic_* wires BEFORE any cell/macro instances (right after module header / existing wires!)
    m_hdr = re.search(r"^\s*module\s+pc_bank_u0_rev3_icg\b[\s\S]*?\)\s*;", out_v, re.M)
    assert m_hdr is not None
    hdr_end = m_hdr.end()
    em_pos = out_v.rfind("endmodule")
    assert em_pos > hdr_end
    wire_decl = "\n" + "\n".join(new_wires) + "\n"
    inst_decl = "\n" + "\n".join(new_insts) + "\n"
    exact_v.write_text(out_v[:hdr_end] + wire_decl + out_v[hdr_end:em_pos] + inst_decl + out_v[em_pos:])

    # Step 3: Build per-corner exact_src SDFs (strip wrapped INTERCONNECTs, add sdf_clk_wire_ic CELLs!)
    wrapped_pairs = set(ic_map.keys())
    for tag in ("070v_tt", "050v_tt", "ff_hold"):
        raw_sdf = (WK / f"pc_bank_u0_rev3_icg_{tag}.sdf").read_text()
        ic_cells: list[str] = []

        def _strip_or_keep(m: re.Match) -> str:
            key = (m.group(1), m.group(2))
            if key not in wrapped_pairs:
                return m.group(0)
            cname = ic_map[key]
            r_tr = f"({m.group(3)}:{m.group(4)}:{m.group(5)})"
            if m.group(6) is not None:
                f_tr = f"({m.group(6)}:{m.group(7)}:{m.group(8)})"
            else:
                f_tr = r_tr
            ic_cells.append(
                f' (CELL\n  (CELLTYPE "sdf_clk_wire_ic")\n  (INSTANCE {cname})\n'
                f'  (DELAY\n   (ABSOLUTE\n    (IOPATH A Y {r_tr} {f_tr})\n   )\n  )\n )'
            )
            return ""

        stripped = ic_re.sub(_strip_or_keep, raw_sdf)
        # Insert ic_cells right before final closing ')'
        r_end = stripped.rfind(")")
        assert r_end > 0
        out_sdf = stripped[:r_end].rstrip() + "\n" + "\n".join(ic_cells) + "\n)\n"
        assert out_sdf.count("(") == out_sdf.count(")"), f"Unbalanced parens in exact_src {tag}"
        src_sdfs[tag].write_text(out_sdf)

    meta_p.write_text(json.dumps({
        "raw_sha256": sha256_file(raw_v),
        "n_wrap_srcs": len(wrap_srcs),
        "n_sink_targets": len(sink_targets),
        "n_ic_cells": ic_idx,
    }, indent=2) + "\n")
    print(f"  [EXACT_WIRE_IC] Wrapped {ic_idx:,} exact per-sink 3D-.spef wires (macro-out + PI + >10ps multi-sink stdcell) across all 3 corners!", flush=True)
    return exact_v, src_sdfs, ic_idx


def prep_rev3_u0_lanes_include(tag: str) -> Path:
    """Annotate all 8x final 0-LVT-DFF u0_k2_1l_lane_tile_rev3_icg (f7d744c4) + all 96x final 4.8s Rev-3 leaf macros!"""
    inc_p = WK / f"annotate_all8rev3lanes_{tag}.vh"
    if inc_p.exists():
        return inc_p
    lane_sdf = LANE_DIR / f"u0_k2_1l_lane_tile_rev3_icg_{tag}_stdonly.sdf"
    assert lane_sdf.exists(), f"Missing {lane_sdf}"

    leaf_meta: dict[str, tuple[Path, list[str]]] = {}
    for mod in REV3_LEAF_MODS:
        sp = REV3_LEAVES / f"{mod}_{tag}_part256.sdf"
        assert sp.exists(), f"Missing {sp}"
        bdir = WK / "leaf_buckets" / sp.stem
        _, bs, _ = split_sdf_by_bucket(sp, bdir, None)
        leaf_meta[mod] = (bdir, bs)

    lines = []
    for i in range(8):
        lines.append(f'        $sdf_annotate("{lane_sdf}", dut.u_lane_{i});')
        for inst, mod in U0_LEAF_INST_MAP.items():
            bdir, bs = leaf_meta[mod]
            for b in bs:
                if b == "__TOP__":
                    lines.append(f'        $sdf_annotate("{bdir / "top_misc.sdf"}", dut.u_lane_{i}.{inst});')
                else:
                    lines.append(f'        $sdf_annotate("{bdir / f"{b}.sdf"}", dut.u_lane_{i}.{inst}.{b});')
    inc_p.write_text("\n".join(lines) + "\n")
    return inc_p


def prep_bank_u0_rev3_icg() -> dict:
    raw_v = WK / "pc_bank_u0_rev3_icg_routed.v"
    spef_p = WK / "pc_bank_u0_rev3_icg.spef"
    drc_p = WK / "pc_bank_u0_rev3_icg.drc"
    assert raw_v.exists() and spef_p.exists() and drc_p.exists()
    assert drc_p.stat().st_size == 0, f"Non-zero DRC: {drc_p.stat().st_size}B"

    # Independent check_rev3_signoff.py verification
    cp = subprocess.run(
        ["python3", "/home/matt/compression/check_rev3_signoff.py", "--block", "pc_bank_u0_rev3_icg", "--netlist", str(raw_v)],
        capture_output=True, text=True, check=True,
    )
    assert "[SPEC_PASS]" in cp.stdout, f"Spec check failed:\n{cp.stdout}\n{cp.stderr}"

    # Exact physical MIXED_LVT_SLVT VT breakdown
    vtxt = raw_v.read_text()
    asap7 = re.findall(r"^\s*([A-Za-z0-9_]+_ASAP7_75t_(?:L|SL))\s+\S+\s*\(", vtxt, re.M)
    n_l = sum(1 for c in asap7 if c.endswith("_L"))
    n_sl = sum(1 for c in asap7 if c.endswith("_SL"))
    n_dff_l = sum(1 for c in asap7 if c.startswith("DFF") and c.endswith("_L"))
    n_dff_sl = sum(1 for c in asap7 if c.startswith("DFF") and c.endswith("_SL"))

    exact_v, src_sdfs, n_ic = build_exact_bank_netlist_and_sdfs(raw_v)
    part_v = WK / "pc_bank_u0_rev3_icg_part256.v"
    skip = {
        "pc_hbm3e_ctrl_rev3", "u0_k2_1l_lane_tile_rev3_icg",
        "sram_mtc_16kb_8t", "sram_dbc_16kb_8t", "sram_beatbuf_8kb_8t", "sram_mbpf_512b_8t",
    }
    incs: dict[str, Path] = {}
    counts: dict[str, int] = {}
    need_build = (not part_v.exists()) or any(not (WK / f"annotate_bank_{t}.vh").exists() for t in ("070v_tt", "050v_tt", "ff_hold"))
    if need_build:
        inst_map = partition_flat_netlist(exact_v, part_v, bucket_size=256, skip_modules=skip)
        for tag in ("070v_tt", "050v_tt", "ff_hold"):
            f1 = WK / f"bank_{tag}_fold.sdf"
            f2 = WK / f"bank_{tag}_stdonly.sdf"
            f3 = WK / f"bank_{tag}_part256.sdf"
            normalize_sdf(src_sdfs[tag], f1, fold_interconnect=True)
            strip_bank_macros_sdf(f1, f2)
            remap_sdf_instances(f2, f3, inst_map)
            inc_p, _, nc = split_sdf_by_bucket(f3, WK / f"bank_{tag}", "dut")
            incs[tag] = inc_p
            counts[tag] = nc
    else:
        for tag in ("070v_tt", "050v_tt", "ff_hold"):
            incs[tag] = WK / f"annotate_bank_{tag}.vh"
            counts[tag] = len(re.findall(r"\(CELL\b", (WK / f"bank_{tag}_part256.sdf").read_text()))

    assert counts["070v_tt"] == counts["050v_tt"] == counts["ff_hold"], f"Bank SDF 3-corner mismatch: {counts}"
    n_bank_std = len(re.findall(r'\(CELLTYPE\s+"[^"]*_ASAP7_[^"]*"\)', (WK / "bank_070v_tt_part256.sdf").read_text()))
    n_ctrl = len(re.findall(r"\(CELL\b", (CW / "ctrl_rev3_070v_tt_part256.sdf").read_text()))
    n_lane = len(re.findall(r'\(CELLTYPE\s+"[^"]*_ASAP7_[^"]*"\)', (LANE_DIR / "u0_k2_1l_lane_tile_rev3_icg_070v_tt.sdf").read_text()))
    return {
        "bank_v": part_v,
        "bank_incs": incs,
        "routed_sha256": sha256_file(raw_v),
        "spef_sha256": sha256_file(spef_p),
        "n_bank_std": n_bank_std,
        "n_bank_ic": n_ic,
        "n_bank_total_annot": counts["070v_tt"],
        "n_ctrl": n_ctrl,
        "n_lane": n_lane,
        "top_lvt_cells": n_l,
        "top_slvt_cells": n_sl,
        "top_lvt_pct": round(100.0 * n_l / (n_l + n_sl), 2),
        "top_slvt_pct": round(100.0 * n_sl / (n_l + n_sl), 2),
        "dff_l": n_dff_l,
        "dff_sl": n_dff_sl,
    }


def write_tb(tb_p: Path, tag: str, bank_inc: Path, cfg: dict, vcd_cfg: dict | None = None) -> None:
    T = 1.0 / cfg["fq"]
    ctrl_inc = CW / f"annotate_{tag}_dut_u_ctrl.vh"
    lanes_inc = prep_rev3_u0_lanes_include(tag)
    ann_lines = [
        f'        `include "{bank_inc}"',
        f'        `include "{ctrl_inc}"',
        f'        `include "{lanes_inc}"',
    ]

    noisy = cfg.get("noisy")
    if noisy:
        seed = noisy["seed"]
        jp, jd = noisy["j_per_ps"] / 1000.0, noisy["j_dcd_ps"] / 1000.0
        dn_min, dn_max = noisy["din_north_ps"][0] / 1000.0, noisy["din_north_ps"][1] / 1000.0
        ds_min, ds_max = noisy["din_south_ps"][0] / 1000.0, noisy["din_south_ps"][1] / 1000.0
        rjit = noisy["rst_jit_ps"] / 1000.0
        osu, ohd = noisy["out_win_ps"]
        clk_gen = f"""
    integer j_seed = 32'h{seed:08X};
    reg [31:0] io_seed [0:5];
    real j_per_ns, j_dcd_ns, t_hi_ns, t_lo_ns;
    real min_per_ps = 99999.0, max_per_ps = 0.0, min_hi_ps = 99999.0, max_hi_ps = 0.0;
    real last_clk_rise_t = -100.0, last_tbclk_rise_t = -100.0, last_out_chg_t = -100.0;
    real min_din_n_ps = 99999.0, max_din_n_ps = 0.0, min_din_s_ps = 99999.0, max_din_s_ps = 0.0;
    real min_out_su_ps = 99999.0, min_out_hd_ps = 99999.0;
    integer out_su_v = 0, out_hd_v = 0, out_x_v = 0;
    real d_g0 = {dn_min:.6f}, d_g1 = {dn_min:.6f}, d_g2 = {dn_min:.6f}, d_g3 = {ds_min:.6f}, d_g4 = {ds_min:.6f}, d_g5 = {dn_min:.6f};
    initial begin
        io_seed[0]=32'h{seed^0x11111111:08X}; io_seed[1]=32'h{seed^0x22222222:08X};
        io_seed[2]=32'h{seed^0x33333333:08X}; io_seed[3]=32'h{seed^0x44444444:08X};
        io_seed[4]=32'h{seed^0x55555555:08X}; io_seed[5]=32'h{seed^0x66666666:08X};
        clk = 1'b0; #(clk_half_ns);
        forever begin
            j_per_ns = (({{$random(j_seed)}} % 2001) / 1000.0 - 1.0) * {jp:.6f};
            j_dcd_ns = (({{$random(j_seed)}} % 2001) / 1000.0 - 1.0) * {jd:.6f};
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
    end
    function real d_io(input integer grp, input integer is_s);
        reg [31:0] nxt; real u, d;
        begin
            nxt = io_seed[grp] * 32'd1664525 + 32'd1013904223;
            io_seed[grp] = nxt;
            u = (nxt[30:15] % 10001) / 10000.0;
            if (is_s) begin
                d = {ds_min:.6f} + u * {ds_max - ds_min:.6f};
                if ((d*1000.0) < min_din_s_ps) min_din_s_ps = d*1000.0;
                if ((d*1000.0) > max_din_s_ps) max_din_s_ps = d*1000.0;
            end else begin
                d = {dn_min:.6f} + u * {dn_max - dn_min:.6f};
                if ((d*1000.0) < min_din_n_ps) min_din_n_ps = d*1000.0;
                if ((d*1000.0) > max_din_n_ps) max_din_n_ps = d*1000.0;
            end
            d_io = d;
        end
    endfunction
"""
        noisy_mon = f"""
    always @(negedge tb_clk) begin
        d_g0=d_io(0,0); d_g1=d_io(1,0); d_g2=d_io(2,0);
        d_g3=d_io(3,1); d_g4=d_io(4,1); d_g5=d_io(5,0);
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
        if (xprop_arm && rst_n === 1'b1) begin
            last_out_chg_t = $realtime;
            if (last_tbclk_rise_t > 0.0 && $realtime > last_tbclk_rise_t) begin
                if ((($realtime - last_tbclk_rise_t)*1000.0) < min_out_hd_ps) min_out_hd_ps = ($realtime - last_tbclk_rise_t)*1000.0;
                if ((($realtime - last_tbclk_rise_t)*1000.0) < {ohd:.3f}) out_hd_v = out_hd_v + 1;
            end
        end
    end
    always @(posedge tb_clk) begin
        if (xprop_arm && rst_n === 1'b1) begin
            if (^mon_outs === 1'bx || ^mon_outs === 1'bz) out_x_v = out_x_v + 1;
            if (last_out_chg_t > 0.0) begin
                if ((($realtime - last_out_chg_t)*1000.0) < min_out_su_ps) min_out_su_ps = ($realtime - last_out_chg_t)*1000.0;
                if ((($realtime - last_out_chg_t)*1000.0) < {osu:.3f}) out_su_v = out_su_v + 1;
            end
        end
        last_tbclk_rise_t = $realtime;
    end
"""
        dg0, dg1, dg2, dg3, dg4, dg5 = "d_g0", "d_g1", "d_g2", "d_g3", "d_g4", "d_g5"
        rst_stmt = f"#({cfg['rst']:.4f} + (({{$random(j_seed)}} % 2001)/1000.0 - 1.0)*{rjit:.6f}); rst_n = 1'b1;"
        noisy_disp = '$display("ZBB_NOISY_METRICS per=[%0.1f,%0.1f] hi=[%0.1f,%0.1f] dinN=[%0.1f,%0.1f] dinS=[%0.1f,%0.1f] out_su=%0.1f out_hd=%0.1f v_out=%0d/%0d/%0d", min_per_ps, max_per_ps, min_hi_ps, max_hi_ps, min_din_n_ps, max_din_n_ps, min_din_s_ps, max_din_s_ps, min_out_su_ps, min_out_hd_ps, out_su_v, out_hd_v, out_x_v);'
    else:
        clk_gen = "    always #(clk_half_ns) clk = ~clk;"
        noisy_mon = ""
        dg0 = dg1 = dg2 = dg5 = "t_drv_n_ns"
        dg3 = dg4 = "t_drv_s_ns"
        rst_stmt = f"#({cfg['rst']:.4f}); rst_n = 1'b1;"
        noisy_disp = ""

    gclk_mons = []
    for k in range(8):
        gclk_mons.append(f"""    always @(posedge dut.u_lane_{k}.u_lane_icg.GCLK) begin
        if (phase_id == 1) b1_gclk[{k}] = b1_gclk[{k}] + 1;
        else if (phase_id == 2) b2_gclk[{k}] = b2_gclk[{k}] + 1;
        else if (phase_id == 29) post_b2_gclk[{k}] = post_b2_gclk[{k}] + 1;
        else if (phase_id == 3) b3_gclk[{k}] = b3_gclk[{k}] + 1;
        else if (phase_id == 4) b4_gclk[{k}] = b4_gclk[{k}] + 1;
        else if (phase_id == 5) b5_gclk[{k}] = b5_gclk[{k}] + 1;
        else if (phase_id == 77) vcd_gclk[{k}] = vcd_gclk[{k}] + 1;
    end""")

    if vcd_cfg is not None:
        vmode = vcd_cfg["mode"]
        vpath = vcd_cfg["tmp_vcd"]
        if vmode == "pt_0of8":
            main_body = f"""        // VCD Window: 0/8 lanes active (Auto-Passthrough traffic, all 8 ICGx4 gated OFF!)
        cfg_passthrough_all <= #({dg2}) 1'b1;
        repeat (12) @(posedge tb_clk);
        $dumpfile("{vpath}");
        $dumpvars(2, dut);
        $dumpon;
        t_vcd_s = $realtime; phase_id = 77;
        resp_log_cnt = 0; rd_cap_cnt = 0;
        push_req(6'd1, 1'b1, 21'h000100, 5'd2, 3'd0, 1'b0, 1'b0, 2'b00, 8'd4, 4, 256'hABCD_0000);
        wait_resps(1, 250, e);
        push_req(6'd2, 1'b0, 21'h000100, 5'd2, 3'd0, 1'b0, 1'b0, 2'b00, 8'd4, 0, 256'd0);
        wait_resps(2, 250, e);
        repeat (16) @(posedge tb_clk);
        phase_id = 0; t_vcd_e = $realtime;
        $dumpoff;"""
        elif vmode == "mask_1of8":
            main_body = f"""        // VCD Window: 1/8 single-lane active (l0_en_q=1, lanes 1..7 gated OFF!)
        cfg_passthrough_all <= #({dg2}) 1'b1;
        repeat (12) @(posedge tb_clk);
        force dut.l0_en_q = 1'b1;
        repeat (20) @(posedge tb_clk);
        $dumpfile("{vpath}");
        $dumpvars(2, dut);
        $dumpon;
        t_vcd_s = $realtime; phase_id = 77;
        for (hi = 0; hi < 48; hi = hi + 1) begin
            force dut.codec_in_data = {{224'd0, (32'hA5A5_0000 ^ (hi * 32'h0101_0307))}};
            @(posedge tb_clk);
        end
        phase_id = 0; t_vcd_e = $realtime;
        $dumpoff;
        release dut.codec_in_data;
        release dut.l0_en_q;"""
        else:
            main_body = f"""        // VCD Window: 8/8 full neural active (512B real GPU-baked encode/decode across all 8 lanes!)
        cfg_passthrough_all <= #({dg2}) 1'b0;
        repeat (12) @(posedge tb_clk);
        $dumpfile("{vpath}");
        $dumpvars(2, dut);
        $dumpon;
        t_vcd_s = $realtime; phase_id = 77;
        resp_log_cnt = 0; rd_cap_cnt = 0;
        push_req(6'd3, 1'b1, 21'h000041, 5'd2, 3'd0, 1'b0, 1'b1, 2'b01, 8'd0, 16, 256'h512B_0000);
        wait_resps(1, 600, e);
        push_req(6'd6, 1'b0, 21'h000041, 5'd2, 3'd0, 1'b0, 1'b1, 2'b01, 8'd0, 0, 256'd0);
        wait_resps(2, 600, e);
        phase_id = 0; t_vcd_e = $realtime;
        $dumpoff;"""
        end_body = f"""        $display("BANK_ICG_VCD mode={vmode} gclk=[%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d] t_start=%0.3f t_end=%0.3f errs=%0d",
                 vcd_gclk[0], vcd_gclk[1], vcd_gclk[2], vcd_gclk[3], vcd_gclk[4], vcd_gclk[5], vcd_gclk[6], vcd_gclk[7], t_vcd_s, t_vcd_e, e);
        $finish;"""
    else:
        main_body = f"""        // B1: Raw Pass-Through bit-exact + strict 0.000% codec_clk_en + LITERAL 0/0 GCLK edges on ALL 8/8 lanes!
        e = 0; in_pt = 1'b1;
        cfg_passthrough_all <= #({dg2}) 1'b1;
        repeat (12) @(posedge tb_clk);
        phase_id = 1;
        resp_log_cnt = 0; rd_cap_cnt = 0;
        push_req(6'd1, 1'b1, 21'h000100, 5'd2, 3'd0, 1'b0, 1'b0, 2'b00, 8'd4, 4, 256'hABCD_0000);
        wait_resps(1, 300, e);
        push_req(6'd2, 1'b0, 21'h000100, 5'd2, 3'd0, 1'b0, 1'b0, 2'b00, 8'd4, 0, 256'd0);
        wait_resps(2, 300, e);
        phase_id = 0;
        if (!resp_log_pt[1] || rd_cap_cnt != 4 || rd_cap[0] !== 256'hABCD_0000 || rd_cap[3] !== 256'hABCD_0003) e = e + 1;
        b1_gclk_sum = b1_gclk[0]+b1_gclk[1]+b1_gclk[2]+b1_gclk[3]+b1_gclk[4]+b1_gclk[5]+b1_gclk[6]+b1_gclk[7];
        in_pt = 1'b0; cfg_passthrough_all <= #({dg2}) 1'b0;
        repeat (12) @(posedge tb_clk);
        if (e == 0 && pt_clken_viols == 0 && b1_gclk_sum == 0) begin passed = passed + 1; $display("[PASS] B1_PT: bit-exact 4-beat PT + 0.000%% codec_clk_en + LITERAL 0 GCLK edges across all 8/8 ICGx4 lanes!"); $fflush; end
        else begin tot_errs = tot_errs + e + pt_clken_viols + b1_gclk_sum; $display("[FAIL] B1_PT e=%0d pt_cg=%0d b1_gclk=%0d cap=%0d", e, pt_clken_viols, b1_gclk_sum, rd_cap_cnt); $fflush; end

        // B2: 512B Real GPU-Baked Neural Encode & Decode through ALL 8 u_lane_0..7_rev3_icg (glitch-free wakeup + clean shutdown!)
        e = 0; in_neural = 1'b1; phase_id = 2; resp_log_cnt = 0; rd_cap_cnt = 0;
        push_req(6'd3, 1'b1, 21'h000041, 5'd2, 3'd0, 1'b0, 1'b1, 2'b01, 8'd0, 16, 256'h512B_0000);
        wait_resps(1, 600, e);
        enc_b = last_hbm_wr_bursts;
        push_req(6'd4, 1'b1, 21'h000041, 5'd2, 3'd0, 1'b0, 1'b1, 2'b01, 8'd0, 16, 256'h512C_0000);
        wait_resps(2, 600, e);
        push_req(6'd5, 1'b1, 21'h000042, 5'd2, 3'd0, 1'b0, 1'b1, 2'b01, 8'd0, 16, 256'h4096_0000);
        wait_resps(3, 600, e);
        push_req(6'd6, 1'b0, 21'h000041, 5'd2, 3'd0, 1'b0, 1'b1, 2'b01, 8'd0, 0, 256'd0);
        wait_resps(4, 600, e);
        push_req(6'd7, 1'b0, 21'h000042, 5'd2, 3'd0, 1'b0, 1'b1, 2'b01, 8'd0, 0, 256'd0);
        wait_resps(5, 600, e);
        in_neural = 1'b0; phase_id = 0;
        // Wait 28 idle cycles (clears 5-station pipeline + 6-cycle cpipe_l7 tail) -> verify ALL 8/8 lanes shut back down to 0 GCLK edges!
        repeat (28) @(posedge tb_clk);
        phase_id = 29;
        repeat (16) @(posedge tb_clk);
        phase_id = 0;
        b2_gclk_min = b2_gclk[0]; b2_gclk_max = b2_gclk[0];
        post_b2_sum = 0;
        for (li = 0; li < 8; li = li + 1) begin
            if (b2_gclk[li] < b2_gclk_min) b2_gclk_min = b2_gclk[li];
            if (b2_gclk[li] > b2_gclk_max) b2_gclk_max = b2_gclk[li];
            post_b2_sum = post_b2_sum + post_b2_gclk[li];
        end
        if (!resp_log_inp[1] || rd_cap_cnt != 4 || enc_b == 8'd0 || b2_gclk_min == 0 || post_b2_sum != 0) e = e + 1;
        if (e == 0) begin passed = passed + 1; $display("[PASS] B2_NEURAL_8LANE: 512B 8-lane GPU-baked enc/dec (bursts=%0d, inp=%b, gclk=[%0d..%0d], post_idle=%0d)", enc_b, resp_log_inp[1], b2_gclk_min, b2_gclk_max, post_b2_sum); $fflush; end
        else begin tot_errs = tot_errs + e; $display("[FAIL] B2_NEURAL_8LANE e=%0d inp=%b bursts=%0d rd_cap=%0d b2_gclk=[%0d..%0d] post=%0d", e, resp_log_inp[1], enc_b, rd_cap_cnt, b2_gclk_min, b2_gclk_max, post_b2_sum); $fflush; end

        // B3: Unified Rev-3 CPU DRAM-Cache (4B+1B Tag Probe + Real 8-Lane WAY_COMP Decode + 2-Bank 8T DBC Fill + 64B R/W Hit!)
        e = 0; phase_id = 3; cfg_dramcache_en <= #({dg2}) 1'b1; cfg_gpu_flat_mode <= #({dg2}) 1'b0;
        repeat (12) @(posedge tb_clk);
        h_addr = cfg_btt_base_burst + {{7'd0, 3'd2, 8'h41, 7'd0}};
        hash15 = ({{4'd0, 11'd0}}) ^ {{5'd2, 10'd0}};
        hbm_mem[hbm_slot(h_addr)] = {{240'd0, 1'b1, hash15}};
        d_addr = cfg_btt_base_burst + {{7'd0, 3'd2, 8'h41, 7'd4}};
        hbm_mem[hbm_slot(d_addr)] = pack_q4_desc(2'b10, 14'h0010, 11'h020, (enc_b != 8'd0) ? enc_b[4:0] : 5'd9);
        for (hi = 0; hi < 16; hi = hi + 1)
            hbm_mem[hbm_slot({{14'h0010, 11'h020}} + hi)] = 256'hC0DE_0000_0000_0000 + hi;
        sp_rd = dbc_par_rd_cnt; sp_wr = dbc_par_wr_cnt; resp_log_cnt = 0; rd_cap_cnt = 0;
        push_req(6'd13, 1'b0, 21'h000208, 5'd2, 3'd0, 1'b0, 1'b0, 2'b01, 8'd0, 0, 256'd0);
        wait_resps(1, 700, e);
        repeat (32) @(posedge tb_clk);
        push_req(6'd14, 1'b0, 21'h000208, 5'd2, 3'd0, 1'b0, 1'b0, 2'b01, 8'd0, 0, 256'd0);
        wait_resps(2, 300, e);
        push_req(6'd15, 1'b1, 21'h000208, 5'd2, 3'd1, 1'b0, 1'b0, 2'b01, 8'd0, 2, 256'hCAFE_1111_0000);
        wait_resps(3, 300, e);
        rd_cap_cnt = 0;
        push_req(6'd16, 1'b0, 21'h000208, 5'd2, 3'd1, 1'b0, 1'b0, 2'b01, 8'd0, 0, 256'd0);
        wait_resps(4, 300, e);
        phase_id = 0;
        if (!resp_log_dbc[1] || !resp_log_dbc[2] || !resp_log_dbc[3] ||
            (dbc_par_wr_cnt - sp_wr) < 9 || (dbc_par_rd_cnt - sp_rd) < 2 ||
            rd_cap[0] !== 256'hCAFE_1111_0000 || rd_cap[1] !== 256'hCAFE_1111_0001) e = e + 1;
        if (e == 0) begin passed = passed + 1; $display("[PASS] B3_CPU_DBC_8T: 4B+1B + 8-lane decode + 2-bank 8T DBC (par_wr=%0d par_rd=%0d)", dbc_par_wr_cnt-sp_wr, dbc_par_rd_cnt-sp_rd); $fflush; end
        else begin tot_errs = tot_errs + e; $display("[FAIL] B3_CPU_DBC_8T e=%0d dbc=%b%b%b pwr=%0d prd=%0d", e, resp_log_dbc[1], resp_log_dbc[2], resp_log_dbc[3], dbc_par_wr_cnt-sp_wr, dbc_par_rd_cnt-sp_rd); $fflush; end

        // B4: Non-Blocking Hit-Under-Miss (HUM) OoO [2,3,4,1] + LITERAL 0 GCLK edges across all 8/8 lanes!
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
        wait_resps(4, 350, e);
        phase_id = 0;
        b4_gclk_sum = b4_gclk[0]+b4_gclk[1]+b4_gclk[2]+b4_gclk[3]+b4_gclk[4]+b4_gclk[5]+b4_gclk[6]+b4_gclk[7];
        if (!(resp_log_id[0]==6'd2 && resp_log_id[1]==6'd3 && resp_log_id[2]==6'd4 && resp_log_id[3]==6'd1) || b4_gclk_sum != 0) e = e + 1;
        if (e == 0) begin passed = passed + 1; $display("[PASS] B4_HUM_OOO: Non-Blocking HUM OoO [%0d,%0d,%0d,%0d] + 0 GCLK edges", resp_log_id[0], resp_log_id[1], resp_log_id[2], resp_log_id[3]); $fflush; end
        else begin tot_errs = tot_errs + e; $display("[FAIL] B4_HUM_OOO e=%0d got=[%0d,%0d,%0d,%0d] b4_gclk=%0d", e, resp_log_id[0], resp_log_id[1], resp_log_id[2], resp_log_id[3], b4_gclk_sum); $fflush; end

        // B5: Rev-3 4-Pin Global Stack Quorum + BootClamp BIST (ZERO AVFS!) + LITERAL 0 GCLK edges!
        qb_ok = 1; phase_id = 5;
        cfg_is_leader_pc <= #({dg2}) 1'b0;
        cfg_quorum_ovr   <= #({dg2}) 1'b1;
        cfg_quorum_mode  <= #({dg2}) 2'b10;
        bist_cap_ref     <= #({dg2}) 1'b1;
        repeat (4) @(posedge tb_clk);
        bist_cap_ref     <= #({dg2}) 1'b0;
        bist_cmp         <= #({dg2}) 1'b1;
        repeat (16) @(posedge tb_clk);
        if (stat_local_vote !== stat_target_mode || (^stat_local_vote === 1'bx)) qb_ok = 0;
        if (dut.stat_chunk_modes[5:2] !== 4'b1010) qb_ok = 0;
        if (bist_fail_any !== 1'b0) qb_ok = 0;
        cfg_quorum_mode  <= #({dg2}) 2'b01;
        repeat (16) @(posedge tb_clk);
        if (dut.stat_chunk_modes[5:2] !== 4'b0101) qb_ok = 0;
        cfg_quorum_ovr   <= #({dg2}) 1'b0;
        bist_cmp         <= #({dg2}) 1'b0;
        repeat (14) @(posedge tb_clk);
        if (bist_fail_any !== 1'b0) qb_ok = 0;
        phase_id = 0;
        b5_gclk_sum = b5_gclk[0]+b5_gclk[1]+b5_gclk[2]+b5_gclk[3]+b5_gclk[4]+b5_gclk[5]+b5_gclk[6]+b5_gclk[7];
        if (qb_ok && b5_gclk_sum == 0) begin passed = passed + 1; $display("[PASS] B5_REV3_QUORUM_BIST: 4-pin Quorum ch1/2 2'b10<->2'b01 + vote=%b + BootClamp BIST fail=0 (0 AVFS!) + 0 GCLK edges", stat_local_vote); $fflush; end
        else begin tot_errs = tot_errs + 1; $display("[FAIL] B5_REV3_QUORUM_BIST ok=%0d target=%b vote=%b ch12=%b bfail=%b b5_gclk=%0d", qb_ok, stat_target_mode, stat_local_vote, dut.stat_chunk_modes[5:2], bist_fail_any, b5_gclk_sum); $fflush; end"""
        end_body = f"""        min_toggles = lane_toggles[0];
        for (li = 1; li < 8; li = li + 1) if (lane_toggles[li] < min_toggles) min_toggles = lane_toggles[li];

        {noisy_disp}
        $display("BANK_ICG_GCLK b1_pt=%0d b2_min=%0d b2_max=%0d post_b2=%0d b3_0=%0d b4_hum=%0d b5_qb=%0d",
                 b1_gclk_sum, b2_gclk_min, b2_gclk_max, post_b2_sum, b3_gclk[0], b4_gclk_sum, b5_gclk_sum);
        $display("ZBB_SUMMARY t0_x=%0d pass=%0d/5 errs=%0d xprop=%0d lane_x=%0d pt_clken=%0d dead=%0d min_tog=%0d wr_crc=%016h rd_crc=%016h cycles=%0d",
                 t0_x_ok, passed, tot_errs, xprop_viols, lane_x_viols, pt_clken_viols, deadlock_hit, min_toggles, neural_wr_crc, neural_rd_crc, cyc_cnt);
        $finish;"""

    tb_p.write_text(f"""`timescale 1ns/1ps
module tb_pc_bank_u0_rev3_icg;
    real clk_half_ns = {T/2:.6f};
    real t_drv_n_ns  = {cfg['drv_n']:.6f};
    real t_drv_s_ns  = {cfg['drv_s']:.6f};
    reg clk = 1'b0, rst_n = 1'b0;
{clk_gen}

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

    pc_bank_u0_rev3_icg dut (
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

    wire tb_clk = dut.clk_t7;
    wire tb_clk_s = dut.clk_ctrl;
    reg xprop_arm = 1'b0, in_pt = 1'b0, in_neural = 1'b0;
{noisy_mon}
    integer phase_id = 0;
    integer b1_gclk [0:7], b2_gclk [0:7], post_b2_gclk [0:7], b3_gclk [0:7], b4_gclk [0:7], b5_gclk [0:7], vcd_gclk [0:7];
    integer b1_gclk_sum = 0, b2_gclk_min = 0, b2_gclk_max = 0, post_b2_sum = 0, b4_gclk_sum = 0, b5_gclk_sum = 0;
    real t_vcd_s = 0.0, t_vcd_e = 0.0;
{chr(10).join(gclk_mons)}

    integer xprop_viols = 0, lane_x_viols = 0, pt_clken_viols = 0, cyc_cnt = 0;
    reg [255:0] prev_lane_out = 256'd0;
    integer lane_toggles [0:7];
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
            if (^real_lanes === 1'bx || ^real_lanes === 1'bz) lane_x_viols = lane_x_viols + 1;
            for (li = 0; li < 8; li = li + 1) begin
                if (real_lanes[li*32 +: 32] !== prev_lane_out[li*32 +: 32])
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
            hbm_cmd_ready <= #({dg3}) 1'b1; hbm_wdata_ready <= #({dg3}) 1'b1;
            hbm_rdata_valid <= #({dg4}) 1'b0; hbm_rdata <= #({dg4}) 256'd0; hbm_rdata_id <= #({dg4}) 6'd0;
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
                    hbm_rdata_valid <= #({dg4}) 1'b1;
                    hbm_rdata       <= #({dg4}) hbm_mem[hbm_slot(hbm_q_addr[hbm_q_hd])];
                    hbm_rdata_id    <= #({dg4}) hbm_q_id[hbm_q_hd];
                    if (hbm_q_rem[hbm_q_hd] <= 8'd1) hbm_q_hd <= hbm_q_hd + 6'd1;
                    else begin hbm_q_addr[hbm_q_hd] <= hbm_q_addr[hbm_q_hd] + 25'd1; hbm_q_rem[hbm_q_hd] <= hbm_q_rem[hbm_q_hd] - 8'd1; end
                end else hbm_rdata_valid <= #({dg4}) 1'b0;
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
            bk_slot_v <= 32'd0; bk_cmd_ready <= #({dg5}) 1'b1; bk_wdata_ready <= #({dg5}) 1'b1;
            bk_rdata_valid <= #({dg5}) 1'b0; bk_rdata <= #({dg5}) 256'd0; bk_rdata_id <= #({dg5}) 5'd0; bk_rdata_last <= #({dg5}) 1'b0;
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
                    bk_rdata_valid <= #({dg5}) 1'b1; bk_rdata <= #({dg5}) bk_mem[bk_slot_addr[bk_pick][11:0]];
                    bk_rdata_id <= #({dg5}) bk_pick; bk_rdata_last <= #({dg5}) (bk_slot_rem[bk_pick] <= 5'd1);
                    if (bk_slot_rem[bk_pick] <= 5'd1) bk_slot_v[bk_pick] <= 1'b0;
                    else begin bk_slot_addr[bk_pick] <= bk_slot_addr[bk_pick] + 32'd1; bk_slot_rem[bk_pick] <= bk_slot_rem[bk_pick] - 5'd1; end
                end else begin bk_rdata_valid <= #({dg5}) 1'b0; bk_rdata_last <= #({dg5}) 1'b0; end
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
            host_req_valid <= #({dg0}) 1'b1; host_req_id <= #({dg0}) rid; host_req_wr <= #({dg0}) wr;
            host_req_blk_addr <= #({dg0}) blk; host_req_chunk_id <= #({dg0}) ch; host_req_subline <= #({dg0}) subl;
            host_req_ext_tag <= #({dg0}) 16'd0; host_req_is_zero <= #({dg0}) is_z;
            host_req_user_ovr <= #({dg0}) uovr; host_req_user_mode <= #({dg0}) umode; host_req_pt_bursts <= #({dg0}) ptb;
            guard = 0;
            @(posedge tb_clk);
            while (!host_req_ready && guard < 1000) begin @(posedge tb_clk); guard = guard + 1; end
            host_req_valid <= #({dg0}) 1'b0;
            if (wr && n_wbeats > 0) begin
                b = 0; guard = 0;
                while (b < n_wbeats && guard < 2000) begin
                    host_wdata_valid <= #({dg1}) 1'b1; host_wdata <= #({dg1}) (seed + b);
                    @(posedge tb_clk);
                    if (host_wdata_ready) b = b + 1;
                    guard = guard + 1;
                end
                host_wdata_valid <= #({dg1}) 1'b0;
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
        for (li = 0; li < 8; li = li + 1) begin
            lane_toggles[li] = 0; b1_gclk[li] = 0; b2_gclk[li] = 0; post_b2_gclk[li] = 0;
            b3_gclk[li] = 0; b4_gclk[li] = 0; b5_gclk[li] = 0; vcd_gclk[li] = 0;
        end
        for (hi = 0; hi < 65536; hi = hi + 1) hbm_mem[hi] = 256'd0;
        for (hi = 0; hi < 4096; hi = hi + 1) bk_mem[hi] = 256'hBACC_0000_0000_0000 + hi;
{chr(10).join(ann_lines)}
        #0.05;
        if (host_req_ready === 1'bx && hbm_cmd_valid === 1'bx && ^real_lanes === 1'bx) begin
            t0_x_ok = 1;
            $display("[PASS] T0_XBOOT: 1.566M-cell 4-level ZERO-BLACKBOX pc_bank_u0_rev3_icg boots at explicit 1'bx!"); $fflush;
        end
        // Sync-reset-safe 48-cycle flush across all 5 North stations + u_ctrl + 8x U0 lanes!
        rst_n = 1'b0; repeat (48) @(posedge tb_clk);
        {rst_stmt}
        repeat (16) @(posedge tb_clk);
        xprop_arm = 1'b1;
        e = 0;

{main_body}

{end_body}
    end
endmodule
""")


def main() -> None:
    t0 = time.perf_counter()
    dump_vcds = "--dump-vcds" in sys.argv
    vcd_only = "--vcd-only" in sys.argv
    sel = [a for a in sys.argv[1:] if not a.startswith("-")]

    prep = prep_bank_u0_rev3_icg()
    # Exact Rev-3 4.8s leaf cell counts (from rev3_leaves_mixed_vt_sdf_gls.json)
    leaf_counts = {
        "u0_gpu_w1_r0_c0_bootclamp": 16040,
        "u0_gpu_head_0": 7363,
        "u0_gpu_head_1": 7500,
        "blk_exactnorm_96_p7_u60": 24964,
        "blk_nibble_softmax_p11_m1024": 19668,
        "blk_tans4b_p8_m1024": 5325,
    }
    leaf_sum = (
        leaf_counts["u0_gpu_w1_r0_c0_bootclamp"]
        + leaf_counts["u0_gpu_head_0"]
        + leaf_counts["u0_gpu_head_1"]
        + leaf_counts["blk_exactnorm_96_p7_u60"]
        + 4 * leaf_counts["blk_nibble_softmax_p11_m1024"]
        + 4 * leaf_counts["blk_tans4b_p8_m1024"]
    )
    tot_cells = prep["n_bank_std"] + prep["n_ctrl"] + 8 * (prep["n_lane"] + leaf_sum)
    print("=== FLAGSHIP REV-3 ZERO-BLACKBOX 4-LEVEL PER-LANE ICGx4 pc_bank_u0_rev3_icg ===", flush=True)
    print(f"  L1 bank ({prep['n_bank_std']:,} std + {prep['n_bank_ic']:,} exact-IC) + L2 ECO11b ctrl ({prep['n_ctrl']:,}) + L3 8x U0 ({8*prep['n_lane']:,}) + L4 96x Rev-3 leaves ({8*leaf_sum:,}) = {tot_cells:,} REAL 3D-.spef MIXED_LVT_SLVT SDF CELLS!", flush=True)

    # Exact calibrated Rev-3 at-speed corners (>=1.000G @ 0.70V/FF, >=0.342G @ 0.50V)
    # Note: North I/O sampled/driven synchronously on dut.clk_t7 (~200-350ps ahead of st4); South HBM I/O on dut.clk_ctrl (~250ps ahead of south)!
    corners = [
        {"cn": "0p70v_tt_1p00ghz",              "tag": "070v_tt", "tmode": "typ", "fq": 1.000, "fmin": F_MIN_070,
         "drv_n": 0.450, "drv_s": 0.420, "rst": 0.450,
         "mtc": 0.1494, "dbc": 0.1486, "mbpf": 0.1071, "buf": 0.1397, "c24": 0.1693, "rom": 0.1027},
        {"cn": "0p50v_tt_0p342ghz",             "tag": "050v_tt", "tmode": "typ", "fq": 0.342, "fmin": F_MIN_050,
         "drv_n": 0.600, "drv_s": 0.650, "rst": 0.700,
         "mtc": 0.4648, "dbc": 0.4624, "mbpf": 0.3434, "buf": 0.4384, "c24": 0.5389, "rom": 0.3492},
        {"cn": "ff_hold_1p00ghz",               "tag": "ff_hold", "tmode": "min", "fq": 1.000, "fmin": F_MIN_FF,
         "drv_n": 0.450, "drv_s": 0.420, "rst": 0.450,
         "mtc": 0.1150, "dbc": 0.1145, "mbpf": 0.0830, "buf": 0.1080, "c24": 0.1320, "rom": 0.0850},
        {"cn": "0p70v_tt_1p00ghz_noisy_clk_io", "tag": "070v_tt", "tmode": "typ", "fq": 1.000, "fmin": F_MIN_070,
         "drv_n": 0.450, "drv_s": 0.420, "rst": 0.450,
         "mtc": 0.1494, "dbc": 0.1486, "mbpf": 0.1071, "buf": 0.1397, "c24": 0.1693, "rom": 0.1027,
         "noisy": {"seed": 0x3C627010, "j_per_ps": 10.0, "j_dcd_ps": 10.0, "din_north_ps": (390.0, 510.0), "din_south_ps": (370.0, 470.0), "rst_jit_ps": 20.0, "out_win_ps": (50.0, 20.0)}},
        {"cn": "0p50v_tt_0p342ghz_noisy_clk_io","tag": "050v_tt", "tmode": "typ", "fq": 0.342, "fmin": F_MIN_050,
         "drv_n": 0.600, "drv_s": 0.650, "rst": 0.700,
         "mtc": 0.4648, "dbc": 0.4624, "mbpf": 0.3434, "buf": 0.4384, "c24": 0.5389, "rom": 0.3492,
         "noisy": {"seed": 0x3C625034, "j_per_ps": 25.0, "j_dcd_ps": 35.0, "din_north_ps": (520.0, 680.0), "din_south_ps": (580.0, 760.0), "rst_jit_ps": 40.0, "out_win_ps": (100.0, 40.0)}},
        {"cn": "ff_hold_1p00ghz_noisy_clk_io",  "tag": "ff_hold", "tmode": "min", "fq": 1.000, "fmin": F_MIN_FF,
         "drv_n": 0.450, "drv_s": 0.420, "rst": 0.450,
         "mtc": 0.1150, "dbc": 0.1145, "mbpf": 0.0830, "buf": 0.1080, "c24": 0.1320, "rom": 0.0850,
         "noisy": {"seed": 0x3C62FF10, "j_per_ps": 10.0, "j_dcd_ps": 10.0, "din_north_ps": (390.0, 510.0), "din_south_ps": (370.0, 470.0), "rst_jit_ps": 20.0, "out_win_ps": (50.0, 20.0)}},
        {"cn": "0p70v_tt_cliff_2p00ghz",        "tag": "070v_tt", "tmode": "typ", "fq": 2.000, "fmin": F_MIN_070,
         "drv_n": 0.200, "drv_s": 0.200, "rst": 0.250,
         "mtc": 0.1494, "dbc": 0.1486, "mbpf": 0.1071, "buf": 0.1397, "c24": 0.1693, "rom": 0.1027, "is_cliff": True},
    ]

    out_p = GLS / "pc_bank_u0_rev3_icg_zero_blackbox_4level_sdf_gls.json"
    existing = json.loads(out_p.read_text()) if out_p.exists() else {}
    res_corners = existing.get("corners", {}) if (sel or vcd_only) else {}

    if not vcd_only:
        run_list = [c for c in corners if c["cn"] in sel] if sel else corners

        def run_c(c: dict) -> tuple[str, dict]:
            cn = c["cn"]
            tb = WK / f"tb_zbb_rev3_{cn}.v"
            bp = WK / f"sim_zbb_rev3_{cn}"
            write_tb(tb, c["tag"], prep["bank_incs"][c["tag"]], c)
            ts = time.perf_counter()
            subprocess.run(
                [IV, "-g2012", "-gspecify", "-DUSE_SRAM_8T", f"-T{c['tmode']}", "-o", str(bp),
                 str(LIB), str(MEM), *[str(p) for p in REV3_LEAF_NETS], str(LANE_V), str(CTRL_P), str(prep["bank_v"]), str(tb)],
                check=True, capture_output=True,
            )
            plusargs = [
                f"+SRAM_MTC16_DELAY_NS={c['mtc']:.4f}",
                f"+SRAM_DBC16_DELAY_NS={c['dbc']:.4f}",
                f"+SRAM_MBPF_DELAY_NS={c['mbpf']:.4f}",
                f"+SRAM_DELAY_NS={c['buf']:.4f}",
                f"+SRAM_COPY24_DELAY_NS={c['c24']:.4f}",
                f"+ROM_DELAY_NS={c['rom']:.4f}",
            ]
            sim_to = 300 if c.get("is_cliff") else 2400
            timed_out = False
            try:
                p = subprocess.run([VV, str(bp), *plusargs], capture_output=True, text=True, timeout=sim_to)
                out = p.stdout + "\n" + p.stderr
            except subprocess.TimeoutExpired as e:
                timed_out = True
                out = (e.stdout.decode() if isinstance(e.stdout, bytes) else (e.stdout or "")) + "\n" + (e.stderr.decode() if isinstance(e.stderr, bytes) else (e.stderr or ""))
                out += "\n[CLIFF_TIMEOUT_FSM_COLLAPSE]\n"
            dt = time.perf_counter() - ts
            (WK / f"zbb_rev3_{cn}.log").write_text(out)

            sdf_errs = len(re.findall(r"SDF ERROR:", out))
            t_rst = 60.0 * (1.0 / c["fq"])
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
            print(f"  [ZBB-REV3:{cn:31s}] {r['status']:15s} pass={r['passed_subtests']}/5 x={r['xprop_violations']}/{r['lane_x_violations']} V={sv}/{hv}/{rv} crc={r['neural_wr_crc64'][:8]}/{r['neural_rd_crc64'][:8]}{gs}{ns} ({dt:.1f}s)", flush=True)
            return cn, r

        with ThreadPoolExecutor(max_workers=3) as ex:
            for cn, cr in [f.result() for f in [ex.submit(run_c, c) for c in run_list]]:
                res_corners[cn] = cr

    vcd_recs = existing.get("vcds", [])
    if dump_vcds or vcd_only:
        print("\n=== Dumping 6 Atomic Rev-3 Bank SDF-VCDs (0/8 PT, 1/8 Mask, 8/8 Neural x 0.70V@1.00G & 0.50V@0.342G) for %57 ===", flush=True)
        vcd_jobs = [(c, mode) for c in (corners[0], corners[1]) for mode in ("pt_0of8", "mask_1of8", "neural_8of8")]

        def run_vcd(job: tuple[dict, str]) -> dict:
            c, mode = job
            tag = c["tag"]
            vname = f"pc_bank_u0_rev3_icg_{mode}_{tag}.vcd"
            final_v = VCD_OUT / vname
            tmp_v = VCD_OUT / f".{vname}.tmp"
            tb = WK / f"tb_vcd_rev3_{mode}_{tag}.v"
            bp = WK / f"sim_vcd_rev3_{mode}_{tag}"
            write_tb(tb, tag, prep["bank_incs"][tag], c, vcd_cfg={"mode": mode, "tmp_vcd": str(tmp_v)})
            ts = time.perf_counter()
            subprocess.run(
                [IV, "-g2012", "-gspecify", "-DUSE_SRAM_8T", "-Ttyp", "-o", str(bp),
                 str(LIB), str(MEM), *[str(p) for p in REV3_LEAF_NETS], str(LANE_V), str(CTRL_P), str(prep["bank_v"]), str(tb)],
                check=True, capture_output=True,
            )
            plusargs = [
                f"+SRAM_MTC16_DELAY_NS={c['mtc']:.4f}", f"+SRAM_DBC16_DELAY_NS={c['dbc']:.4f}",
                f"+SRAM_MBPF_DELAY_NS={c['mbpf']:.4f}", f"+SRAM_DELAY_NS={c['buf']:.4f}",
                f"+SRAM_COPY24_DELAY_NS={c['c24']:.4f}", f"+ROM_DELAY_NS={c['rom']:.4f}",
            ]
            p = subprocess.run([VV, str(bp), *plusargs], capture_output=True, text=True, timeout=2400)
            dt = time.perf_counter() - ts
            out = p.stdout + "\n" + p.stderr
            assert p.returncode == 0 and tmp_v.exists(), f"VCD failed {vname}:\n{out[-1200:]}"
            assert len(re.findall(r"SDF ERROR:", out)) == 0, f"SDF ERROR in {vname}!"
            mm = re.search(r"BANK_ICG_VCD mode=(\S+) gclk=\[([^\]]+)\] t_start=([0-9.]+) t_end=([0-9.]+) errs=(\d+)", out)
            assert mm and int(mm.group(5)) == 0, f"Bad VCD marker in {vname}:\n{out[-800:]}"
            gclks = [int(x) for x in mm.group(2).split(",")]
            if mode == "pt_0of8":
                assert sum(gclks) == 0, f"Expected 0 GCLKs in pt_0of8, got {gclks}"
            elif mode == "mask_1of8":
                assert gclks[0] > 0 and sum(gclks[1:]) == 0, f"Expected ONLY lane 0 active in mask_1of8, got {gclks}"
            else:
                assert all(g > 0 for g in gclks), f"Expected all 8/8 lanes active in neural_8of8, got {gclks}"
            os.replace(tmp_v, final_v)
            rec = {
                "module": "pc_bank_u0_rev3_icg",
                "routed_v_sha256": prep["routed_sha256"],
                "spef_sha256": prep["spef_sha256"],
                "timing_vt": "MIXED_LVT_SLVT",
                "synthetic_vt_remap": False,
                "mode": mode,
                "corner": tag,
                "freq_ghz": c["fq"],
                "period_ns": round(1.0 / c["fq"], 6),
                "top_scope": "tb_pc_bank_u0_rev3_icg.dut",
                "vcd_path": str(final_v),
                "size_bytes": final_v.stat().st_size,
                "lane_gclk_edges": gclks,
                "t_start_ns": float(mm.group(3)),
                "t_end_ns": float(mm.group(4)),
                "sim_s": round(dt, 1),
            }
            print(f"  [REV3_BANK_VCD:{mode:11s}:{tag}] {vname} ({rec['size_bytes']/1e6:.2f}MB) gclk={gclks} ({dt:.1f}s)", flush=True)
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
        "module": "pc_bank_u0_rev3_icg",
        "mode": "ZERO_BLACKBOX_4LEVEL_FULL_SILICON_REV3_MIXED_LVT_SLVT_PER_LANE_ICGX4",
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
            "L1_pc_bank_u0_rev3_icg": prep["n_bank_std"],
            "L1_exact_wire_ic_wrappers": prep["n_bank_ic"],
            "L2_pc_hbm3e_ctrl_rev3_eco11b": prep["n_ctrl"],
            "L3_8x_u0_k2_1l_lane_tile_rev3_icg": 8 * prep["n_lane"],
            "L4_96x_real_rev3_leaf_macros": 8 * leaf_sum,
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
    print(f"\nDONE FLAGSHIP REV-3 ZERO-BLACKBOX 4-LEVEL pc_bank_u0_rev3_icg ({tot_cells:,} SDF cells): {res['total_passed']}/{res['total_corners']} GREEN, cross_PVT_neural_CRC_exact={res['cross_pvt_neural_crc_bit_exact']} in {res['wall_s']}s -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
