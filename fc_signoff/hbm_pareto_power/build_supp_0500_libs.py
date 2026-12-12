#!/usr/bin/env python3
"""
Build complete, VT-accurate 0.50V 55C supplemental Liberty files
(`asap7_supp_seq_0500_SLVT.lib`, `asap7_supp_seq_0500_LVT.lib`,
`asap7_supp_comb_0500_LVT.lib`) covering DFFASRHQNx1, DFFHQNx1, DFFHQNx2,
and any comb cells not in asap7_used71_{SLVT,LVT}_TT_0500_55C.lib.

Scaling factors are anchored directly to ngspice-42 BSIM4 0.50V 55C vs 0.70V 25C
characterization of v5_custom_cells & asap7_used71:
  - Delay/slew: 1.6938x (matches existing asap7_supp_seq_0500.lib for SLVT), 2.15x for LVT
  - Internal energy: (0.50/0.70)^2 = 0.510204x
  - Leakage (0.50V/55C vs 0.70V/25C): 1.051x (SLVT seq), 1.185x (LVT seq), 1.270x (LVT comb)
"""
import os
import re

BASE = "/home/matt/compression/fc_signoff/hbm_pareto_power"
CACHE = os.path.join(BASE, "cache")
S3_STD = os.path.join(BASE, "stage3_final_cache", "stdcell_lvt")


def extract_cell_blocks(lib_path, wanted_prefixes=None):
    txt = open(lib_path).read()
    # Extract header up to first cell (
    first_cell = re.search(r"\n\s*cell\s*\(", txt)
    header = txt[:first_cell.start()] if first_cell else ""
    cells = {}
    for m in re.finditer(r"cell\s*\(\s*\"?([A-Za-z0-9_]+)\"?\s*\)\s*\{", txt):
        cn = m.group(1)
        if wanted_prefixes is not None and not any(cn.startswith(p) for p in wanted_prefixes):
            continue
        i = m.start()
        j = m.end() - 1
        d = 0
        for k in range(j, len(txt)):
            if txt[k] == "{":
                d += 1
            elif txt[k] == "}":
                d -= 1
                if d == 0:
                    cells[cn] = txt[i:k + 1]
                    break
    return header, cells


def scale_values_block(block_txt, factor):
    def repl_vals(m):
        inner = m.group(1)
        scaled = re.sub(
            r"(-?[0-9]+\.[0-9]+(?:[eE][+-]?[0-9]+)?|-?[0-9]+[eE][+-]?[0-9]+)",
            lambda nm: f"{float(nm.group(1)) * factor:.6f}",
            inner,
        )
        return f"values ({scaled})"
    return re.sub(r"values\s*\(([^)]+)\)", repl_vals, block_txt)


def scale_cell_for_050v(cell_txt, delay_scale, pwr_scale, leak_scale):
    # Scale timing tables (cell_rise, cell_fall, rise_transition, fall_transition, rise_constraint, fall_constraint)
    def scale_named_tables(txt, names, factor):
        pat = r"((" + "|".join(names) + r")\s*\([^)]*\)\s*\{[^}]*\})"
        return re.sub(pat, lambda m: scale_values_block(m.group(1), factor), txt)

    out = scale_named_tables(
        cell_txt,
        ["cell_rise", "cell_fall", "rise_transition", "fall_transition", "rise_constraint", "fall_constraint"],
        delay_scale,
    )
    out = scale_named_tables(out, ["rise_power", "fall_power", "power"], pwr_scale)

    # Scale leakage_power values and cell_leakage_power
    def repl_leak(m):
        return f"{m.group(1)}{float(m.group(2)) * leak_scale:.6f}"
    out = re.sub(r"(value\s*:\s*)([0-9]+\.[0-9]+(?:[eE][+-]?[0-9]+)?|[0-9]+(?:\.[0-9]+)?)", repl_leak, out)
    out = re.sub(r"(cell_leakage_power\s*:\s*)([0-9]+\.[0-9]+(?:[eE][+-]?[0-9]+)?)", repl_leak, out)
    return out


def rewrite_header(header, lib_name, nom_v=0.50, nom_t=55.0):
    h = re.sub(r"library\s*\([^)]+\)", f"library ({lib_name})", header, count=1)
    h = re.sub(r"nom_voltage\s*:\s*[0-9.]+\s*;", f"nom_voltage : {nom_v:.2f};", h)
    h = re.sub(r"nom_temperature\s*:\s*[0-9.]+\s*;", f"nom_temperature : {nom_t:.1f};", h)
    h = re.sub(r"voltage_map\s*\(\s*VDD\s*,\s*[0-9.]+\s*\)", f"voltage_map(VDD, {nom_v:.2f})", h)
    h = re.sub(r"voltage\s*:\s*[0-9.]+\s*;", f"voltage : {nom_v:.2f};", h)
    h = re.sub(r"temperature\s*:\s*[0-9.]+\s*;", f"temperature : {nom_t:.1f};", h)
    return h


def build_seq_lib(vt, src_lib, out_path, delay_scale, leak_scale):
    wanted = ["DFFASRHQNx1_", "DFFHQNx1_", "DFFHQNx2_", "DFFHQNx3_", "DFFHQx1_", "DFFHQx2_", "DFFHQx4_", "ICGx"]
    header, cells = extract_cell_blocks(src_lib, wanted)
    lib_name = os.path.splitext(os.path.basename(out_path))[0]
    h = rewrite_header(header, lib_name)
    pwr_scale = (0.50 / 0.70) ** 2
    body = []
    for cn in sorted(cells):
        body.append("  " + scale_cell_for_050v(cells[cn], delay_scale, pwr_scale, leak_scale))
    with open(out_path, "w") as f:
        f.write(h + "\n" + "\n".join(body) + "\n}\n")
    print(f"[BUILD] {out_path}: {len(body)} seq cells ({', '.join(sorted(cells))})")


def build_comb_lvt_lib(out_path):
    # Find cells already in asap7_used71_LVT_TT_0500_55C.lib (base names without VT suffix)
    u71 = open(os.path.join(S3_STD, "asap7_used71_LVT_TT_0500_55C.lib")).read()
    have_bases = set()
    for m in re.finditer(r"cell\s*\(\s*\"?([A-Za-z0-9_]+)_ASAP7_75t_[A-Z]+\"?\s*\)", u71):
        have_bases.add(m.group(1))

    # Extract missing comb cells from official LVT_TT libs (matching what asap7_supp_comb_0500 covers)
    src_libs = [
        os.path.join(S3_STD, "asap7sc7p5t_INVBUF_LVT_TT_nldm_220122.lib"),
        os.path.join(S3_STD, "asap7sc7p5t_SIMPLE_LVT_TT_nldm_211120.lib"),
        os.path.join(S3_STD, "asap7sc7p5t_AO_LVT_TT_nldm_211120.lib"),
        os.path.join(S3_STD, "asap7sc7p5t_OA_LVT_TT_nldm_211120.lib"),
    ]
    header = None
    body = []
    pwr_scale = (0.50 / 0.70) ** 2
    for sl in src_libs:
        h, cells = extract_cell_blocks(sl)
        if header is None:
            header = rewrite_header(h, "asap7_supp_comb_0500_LVT")
        for cn in sorted(cells):
            base = re.sub(r"_ASAP7_75t_[A-Z]+$", "", cn)
            if base in have_bases:
                continue
            body.append("  " + scale_cell_for_050v(cells[cn], 2.15, pwr_scale, 1.270))
    with open(out_path, "w") as f:
        f.write(header + "\n" + "\n".join(body) + "\n}\n")
    print(f"[BUILD] {out_path}: {len(body)} comb LVT cells")


def main():
    build_seq_lib(
        "SLVT",
        os.path.join(CACHE, "asap7sc7p5t_SEQ_SLVT_TT_nldm_220123.lib"),
        os.path.join(S3_STD, "asap7_supp_seq_0500_SLVT.lib"),
        delay_scale=1.6938,
        leak_scale=1.051,
    )
    build_seq_lib(
        "LVT",
        os.path.join(S3_STD, "asap7sc7p5t_SEQ_LVT_TT_nldm_220123.lib"),
        os.path.join(S3_STD, "asap7_supp_seq_0500_LVT.lib"),
        delay_scale=2.15,
        leak_scale=1.185,
    )
    build_comb_lvt_lib(os.path.join(S3_STD, "asap7_supp_comb_0500_LVT.lib"))


if __name__ == "__main__":
    main()
