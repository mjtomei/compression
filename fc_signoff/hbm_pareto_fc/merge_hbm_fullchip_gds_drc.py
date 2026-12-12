#!/usr/bin/env python3
"""Full-Chip Hierarchical KLayout DEF -> GDSII Merge, BEOL DRC Audit & Visual Layout PNG Renders.

Runs on windows-wsl (/home/matt/eda/layout_venv/bin/python3, 1 thread):
  1. Streams Level-1 Lane Tile DEF, Level-2 1-PC Bank DEFs, and Level-3 Full-Chip 32-PC 11.0 mm DEFs
     into KLayout with official ASAP7 layer map (asap7.lyt) and ld.read_lef_with_def = False.
  2. Merges real ASAP7 SLVT standard-cell GDS geometries (asap7sc7p5t_28_SL_220121a.gds) AND
     hierarchically embeds the real routed Level-1 Lane Tile GDS & Level-2 1-PC Bank GDS directly
     into the Level-3 32-PC full-chip GDSII (true multi-level hierarchical GDSII!).
  3. Runs full top-level BEOL DRC (M4-M9 min width/spacing + V4-V8 containment) & metal density audit.
  4. Renders high-resolution visual layout PNGs (full 11.0 mm 32-PC chip overview + 1-PC 344 um bank +
     1-lane Pass 1 u60 tile) pulled back to /home/matt/compression/fc_signoff/hbm_pareto_fc/renders/.
"""
import argparse
import base64
import json
import subprocess
import time
from pathlib import Path

LOCAL_DIR = Path("/home/matt/compression/fc_signoff/hbm_pareto_fc")
RENDER_DIR = LOCAL_DIR / "renders"

REMOTE_KLAYOUT_PY = r'''#!/usr/bin/env python3
import argparse
import json
import math
import time
from pathlib import Path
import klayout.db as db

ASAP7_DIR = Path("/home/matt/eda/OpenROAD-flow-scripts/flow/platforms/asap7")
TECH_LEF  = ASAP7_DIR / "lef/asap7_tech_1x_201209.lef"
SC_LEF_SL = ASAP7_DIR / "lef/asap7sc7p5t_28_SL_1x_220121a.lef"
SC_GDS_SL = ASAP7_DIR / "gds/asap7sc7p5t_28_SL_220121a.gds"
FC_ROOT   = Path("/home/matt/eda/fc_signoff/hbm_pareto_fc")

LYR_MAP_STR = (
    "BOUNDARY : 100/0; DIEAREA : 235/0; COMP : 101/0; "
    "M1 : 19/0; M1.PIN : 19/251; M1.LABEL : 19/2; "
    "V1 : 21/0; M2 : 20/0; M2.PIN : 20/251; M2.LABEL : 20/2; "
    "V2 : 25/0; M3 : 30/0; M3.PIN : 30/251; M3.LABEL : 30/2; "
    "V3 : 35/0; M4 : 40/0; M4.PIN : 40/251; M4.LABEL : 40/2; "
    "V4 : 45/0; M5 : 50/0; M5.PIN : 50/251; M5.LABEL : 50/2; "
    "V5 : 55/0; M6 : 60/0; M6.PIN : 60/251; M6.LABEL : 60/2; "
    "V6 : 65/0; M7 : 70/0; M7.PIN : 70/251; M7.LABEL : 70/2; "
    "V7 : 75/0; M8 : 80/0; M8.PIN : 80/251; M8.LABEL : 80/2; "
    "V8 : 85/0; M9 : 90/0; M9.PIN : 90/251; M9.LABEL : 90/2; "
    "V9 : 95/0; Pad : 96/0"
)


def make_load_opts(lef_files):
    opts = db.LoadLayoutOptions()
    ld = opts.lefdef_config
    ld.lef_files = [str(p) for p in lef_files]
    ld.read_lef_with_def = False
    ld.dbu = 0.00025  # ASAP7 4 dbu = 1 nm
    ld.produce_cell_outlines = True
    ld.cell_outline_layer = "BOUNDARY"
    ld.produce_net_names = True
    ld.produce_inst_names = True
    ld.produce_pin_names = True
    ld.produce_obstructions = False
    ld.produce_routing = True
    ld.produce_via_geometry = True

    lmap = db.LayerMap()
    for lidx, entry in enumerate(LYR_MAP_STR.split(";")):
        entry = entry.strip()
        if not entry:
            continue
        name, ldspec = [x.strip() for x in entry.split(":")]
        lnum, dnum = [int(x) for x in ldspec.split("/")]
        lmap.map(db.LayerInfo(name), lidx, db.LayerInfo(lnum, dnum))
    ld.layer_map = lmap
    return opts


def merge_subcells(ly: db.Layout, top_cell, src_layouts: list):
    merged = 0
    for c in list(ly.each_cell()):
        if c.name == top_cell.name:
            continue
        for sly in src_layouts:
            src_c = sly.cell(c.name)
            if src_c is not None:
                c.clear()
                c.copy_tree(src_c)
                merged += 1
                break
    return merged


def run_beol_drc(ly: db.Layout, top_cell, max_depth: int = 1):
    dbu = ly.dbu
    def nm(v): return int(round(v / (dbu * 1000.0)))
    def reg(lnum, dnum=0):
        li = ly.find_layer(lnum, dnum)
        if li is None:
            return db.Region()
        it = top_cell.begin_shapes_rec(li)
        it.max_depth = max_depth
        return db.Region(it).merged()

    die_reg = reg(235, 0)
    die_area_um2 = die_reg.area() * (dbu ** 2) if not die_reg.is_empty() else (top_cell.bbox().area() * (dbu ** 2))

    # Official ASAP7 min width / min space rules for M4-M9 (nm)
    beol_rules = [
        ("M4", 40, 24.0, 24.0),
        ("M5", 50, 24.0, 24.0),
        ("M6", 60, 32.0, 32.0),
        ("M7", 70, 32.0, 32.0),
        ("M8", 80, 40.0, 40.0),
        ("M9", 90, 40.0, 40.0),
    ]
    drc, density, regs = {}, {}, {}
    for name, lnum, min_w, min_s in beol_rules:
        r = reg(lnum, 0)
        regs[name] = r
        drc[f"{name}_minW_{int(min_w)}nm"] = int(r.width_check(nm(min_w)).count())
        drc[f"{name}_minS_{int(min_s)}nm"] = int(r.space_check(nm(min_s)).count())
        density[name] = round(100.0 * (r.area() * (dbu ** 2)) / max(1.0, die_area_um2), 2)

    for vname, vl, bot, top in [("V4", 45, "M4", "M5"), ("V5", 55, "M5", "M6"), ("V6", 65, "M6", "M7"), ("V7", 75, "M7", "M8"), ("V8", 85, "M8", "M9")]:
        vr = reg(vl, 0)
        if vr.is_empty():
            drc[f"{vname}_containment"] = 0
            continue
        bad = (vr - regs[bot]) + (vr - regs[top])
        drc[f"{vname}_containment"] = int(bad.count())

    return {
        "die_area_mm2": round(die_area_um2 / 1e6, 4),
        "total_beol_drc_errs": int(sum(drc.values())),
        "drc_breakdown": drc,
        "metal_density_pct": density,
    }


def extract_layout_boxes(def_path: Path):
    """Extract exact die bbox and macro instance placements from a routed DEF for clean PNG rendering."""
    import re
    txt = def_path.read_text()
    m_u = re.search(r"UNITS DISTANCE MICRONS (\d+)", txt)
    dbu = float(m_u.group(1)) if m_u else 1000.0
    m_d = re.search(r"DIEAREA\s+\(\s*([0-9.-]+)\s+([0-9.-]+)\s*\)\s+\(\s*([0-9.-]+)\s+([0-9.-]+)\s*\)", txt)
    die = [float(m_d.group(i)) / dbu for i in range(1, 5)] if m_d else [0, 0, 1, 1]
    insts = []
    if "COMPONENTS " in txt:
        comp = txt.split("COMPONENTS ", 1)[1].split("END COMPONENTS", 1)[0]
        for m in re.finditer(r"-\s+(\S+)\s+(\S+).*?(?:FIXED|PLACED)\s+\(\s*([0-9.-]+)\s+([0-9.-]+)\s*\)\s+(\S+)", comp, re.S):
            iname, mname, x, y, ori = m.group(1), m.group(2), float(m.group(3))/dbu, float(m.group(4))/dbu, m.group(5)
            if not mname.endswith("_ASAP7_75t_SL") and not mname.endswith("_ASAP7_75t_R"):
                insts.append({"inst": iname, "macro": mname, "x": round(x, 3), "y": round(y, 3), "orient": ori})
    return {"die_um": die, "macros": insts}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--design", default="u0_k2_1l")
    ap.add_argument("--variant", default="cap_bw", choices=["cap_bw", "dramcache", "rev2", "rev2_icg"])
    args = ap.parse_args()

    t0 = time.perf_counter()
    wroot = FC_ROOT / args.design
    pr_fname = (
        f"{args.design}_{args.variant}_fullchip_pr_results.json" if args.variant in ("rev2", "rev2_icg", "dramcache")
        else f"{args.design}_fullchip_pr_results.json"
    )
    pr = json.loads((wroot / pr_fname).read_text())
    clean_lefs = wroot / "clean_lefs"
    gds_dir = wroot / (f"gds_{args.variant}" if args.variant != "cap_bw" else "gds")
    gds_dir.mkdir(parents=True, exist_ok=True)

    sc_ly = db.Layout()
    sc_ly.read(str(SC_GDS_SL))

    # Stream %50's real hardened controller GDS/DEF macros (cap_bw + dramcache + rev2 -> ZERO black boxes!)
    ctrl_lys = []
    for cname, cdir in (
        ("pc_hbm3e_ctrl_cap_bw",    Path("/home/matt/eda/hetero_pr/hbm_phy_7nm_io_bank/ctrl_both/pc_hbm3e_ctrl_cap_bw")),
        ("pc_hbm3e_ctrl_dramcache", Path("/home/matt/eda/hetero_pr/hbm_phy_7nm_io_bank/ctrl_dramcache/pc_hbm3e_ctrl_dramcache")),
        ("pc_hbm3e_ctrl_rev2",      Path("/home/matt/eda/hetero_pr/hbm_phy_7nm_io_bank/ctrl_dramcache_rev2/pc_hbm3e_ctrl_rev2")),
    ):
        if (cdir / f"{cname}.gds").exists():
            cly = db.Layout()
            cly.read(str(cdir / f"{cname}.gds"))
            ctrl_lys.append(cly)
            print(f"[GDS CTRL] Embedded {cname}.gds ({cly.cells()} cells)", flush=True)
        elif (cdir / f"{cname}.def").exists():
            cly = db.Layout()
            cly.read(str(cdir / f"{cname}.def"), make_load_opts([TECH_LEF, SC_LEF_SL]))
            merge_subcells(cly, cly.top_cell(), [sc_ly])
            ctrl_lys.append(cly)
            print(f"[GDS CTRL] Embedded {cname}.def ({cly.cells()} cells)", flush=True)

    # Stream %50's hardened N-way bank-interleaving glue macros (.gds) for Regime-2 Stage-3 embedding!
    nway_root = Path("/home/matt/eda/hetero_pr/hbm_phy_7nm_io_bank/nway_glue")
    nway_lys = []
    for nw in ("pc_hbm3e_nway_glue_n2", "pc_hbm3e_nway_glue_n3", "pc_hbm3e_nway_glue_n4", "pc_hbm3e_nway_glue_n6"):
        ng = nway_root / nw / f"{nw}.gds"
        if ng.exists():
            nly = db.Layout()
            nly.read(str(ng))
            nway_lys.append(nly)
            print(f"[GDS NWAY] Loaded {nw}.gds ({nly.cells()} cells)", flush=True)

    # Stream %53's real transistor-level compiled AUX SRAM/ROM/AVFS .gds blocks (6T + 8T B11-closed!) + ANT_DIODE_2F_CUST.gds!
    aux_gds_lys = []
    ant_diode_lef = FC_ROOT / "antenna_kit/ant_diode_2f_cust.lef"
    ant_diode_gds = FC_ROOT / "antenna_kit/ant_diode_2f_cust.gds"
    if ant_diode_gds.exists():
        adly = db.Layout()
        adly.read(str(ant_diode_gds))
        aux_gds_lys.append(adly)
        print(f"[GDS ANT-DIODE] Loaded {ant_diode_gds.name} ({adly.cells()} cells)", flush=True)
    for aux_dir in (
        Path("/home/matt/eda/fc_signoff/sram/hbm_pareto_srams_8t"),
        Path("/home/matt/eda/fc_signoff/sram/hbm_pareto_srams"),
        Path("/home/matt/eda/fc_signoff/aux_sram_gds"),
    ):
        if aux_dir.exists():
            for ag in sorted(aux_dir.rglob("*.gds")):
                if "_leaf_cells" in ag.parts:
                    continue
                aly = db.Layout()
                aly.read(str(ag))
                aux_gds_lys.append(aly)
                print(f"[GDS AUX-SRAM] Loaded {ag.name} ({aly.cells()} cells)", flush=True)

    # Stream %8's real BUG-03-fixed Pass-1 leaf macros (.gds preferred, .def fallback) for full transistor-level hierarchy!
    p1_root = Path("/home/matt/eda/hetero_pr/hbm_phy_7nm_macros_v2/pass1/blocks")
    leaf_names = [
        "wg_w1_bitpar_p4_48x96_u60",
        "wg_head_bitpar_p4_96x52_u60",
        "blk_exactnorm_96_p6_u60",
        "blk_nibble_softmax_p10_u60",
        "blk_tans4b_p7_u60",
    ]
    leaf_lys = []
    for lname in leaf_names:
        g_p = p1_root / lname / f"{lname}.gds"
        d_p = p1_root / lname / f"{lname}.def"
        if g_p.exists():
            ly_m = db.Layout()
            ly_m.read(str(g_p))
            leaf_lys.append(ly_m)
            print(f"[GDS LEAF] Loaded BUG-03-clean {lname}.gds ({ly_m.cells()} cells)", flush=True)
        elif d_p.exists():
            ly_m = db.Layout()
            ly_m.read(str(d_p), make_load_opts([TECH_LEF, SC_LEF_SL]))
            merge_subcells(ly_m, ly_m.top_cell(), [sc_ly])
            leaf_lys.append(ly_m)
            print(f"[GDS LEAF] Streamed {lname}.def ({ly_m.cells()} cells)", flush=True)

    # Optional Wave-baked unique GPU-weight macros (0-LEF-diff exact drop-in substitution by instance name!)
    import re
    wave_map = {"u0_k2_1l": "u0", "d1_k2_2l_bp": "d1", "d2_dense_1l_bp": "d2", "d3_dense_1l_bp": "d3", "d5_dense_1l_bp": "d5"}
    baked_root = Path("/home/matt/eda/hetero_pr/hbm_phy_7nm_macros_v2_baked") / wave_map.get(args.design, "")
    baked_manifest_p = baked_root / "wave_manifest.json"
    baked_w1, baked_head, baked_lefs, baked_lys = [], [], [], []
    if baked_manifest_p.exists():
        bman = json.loads(baked_manifest_p.read_text())
        def _nat_key(s): return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", s)]
        for bname in sorted(bman.keys(), key=_nat_key):
            bdir = baked_root / bname
            bgds = bdir / f"{bname}.gds"
            blef = bdir / f"{bname}.lef"
            if bgds.exists() and blef.exists():
                bly = db.Layout()
                bly.read(str(bgds))
                baked_lys.append(bly)
                baked_lefs.append(blef)
                tmpl = bman[bname].get("template", "")
                if tmpl == "w1" or "_w1_" in bname or "_w2_" in bname:
                    baked_w1.append(bname)
                elif tmpl == "head" or "_head_" in bname:
                    baked_head.append(bname)
        print(f"[GDS BAKED] Loaded {len(baked_lys)} unique GPU-weight-baked macros from {baked_root} (w1={len(baked_w1)}, head={len(baked_head)})", flush=True)

    def _subst_def_masters(def_src: Path, def_dst: Path, inst_to_master: dict):
        txt = def_src.read_text()
        if not inst_to_master or "COMPONENTS " not in txt:
            def_dst.write_text(txt)
            return 0
        pre, rest = txt.split("COMPONENTS ", 1)
        comp, post = rest.split("END COMPONENTS", 1)
        n_sub = 0
        def _rep(m):
            nonlocal n_sub
            iname, mname = m.group(1), m.group(2)
            if iname in inst_to_master:
                n_sub += 1
                return f"- {iname} {inst_to_master[iname]}"
            return m.group(0)
        comp2 = re.sub(r"-\s+(\S+)\s+(\S+)", _rep, comp)
        def_dst.write_text(pre + "COMPONENTS " + comp2 + "END COMPONENTS" + post)
        return n_sub

    wroot_8t = FC_ROOT / f"{args.design}_8t"
    # Optional intermediate matvec super-tiles (6T bitpar_matvec_*_tile OR 8T d3_8t_mv_g* baked groups!)
    lef_by_stem = {}
    for ldir in (clean_lefs, wroot_8t / "clean_lefs"):
        if ldir.exists():
            for lf in sorted(ldir.glob("*.lef")):
                if lf.stem.endswith("_aux") or lf.stem.startswith("_"):
                    continue
                lef_by_stem[lf.stem] = lf
    for lf in baked_lefs:
        lef_by_stem.setdefault(lf.stem, lf)
    if ant_diode_lef.exists():
        lef_by_stem.setdefault(ant_diode_lef.stem, ant_diode_lef)
    # Deduplicate by MACRO name so KLayout never hits Duplicate MACRO!
    seen_macros = set()
    all_clean_lefs = []
    for lf in lef_by_stem.values():
        mnames = re.findall(r"^\s*MACRO\s+(\S+)", lf.read_text(errors="ignore"), re.M)
        if mnames and any(m in seen_macros for m in mnames):
            continue
        seen_macros.update(mnames)
        all_clean_lefs.append(lf)
    baked_name_set = {p.stem for p in baked_lefs}
    mv_lys = []
    mv_slice_lefs = []
    mv_defs = sorted(wroot.glob("bitpar_matvec_*_tile/bitpar_matvec_*_tile.def"))
    if wroot_8t.exists():
        mv_defs += sorted(wroot_8t.glob("d3_8t_mv_g*/d3_8t_mv_g*.def"))
        mv_defs += sorted(wroot_8t.glob("d5_8t_mv_g*/d5_8t_mv_g*.def"))
    mv_baked_used = set()
    for mv_def in mv_defs:
        mv_ly = db.Layout()
        mv_ly.read(str(mv_def), make_load_opts([TECH_LEF, SC_LEF_SL] + all_clean_lefs))
        merge_subcells(mv_ly, mv_ly.top_cell(), baked_lys + leaf_lys + [sc_ly])
        for c in mv_ly.each_cell():
            if c.name in baked_name_set:
                mv_baked_used.add(c.name)
        mv_lys.append(mv_ly)
        print(f"[GDS MATVEC] Embedded {mv_def.stem} ({mv_ly.cells()} cells)", flush=True)

    # 1) Level-1 Lane Tile DEF -> GDS (hierarchically embeds unique GPU-weight-baked macros + mv_lys + BUG-03-clean leaf_lys + sc_ly!)
    l1 = pr["level1_lane_tile"]
    l1_name = l1["name"]
    l1_def_src = Path(l1["artifacts"]["def"])
    l1_def_use = l1_def_src
    used_baked = []
    if baked_w1 or baked_head:
        l1_txt = l1_def_src.read_text()
        comp_txt = l1_txt.split("COMPONENTS ", 1)[1].split("END COMPONENTS", 1)[0] if "COMPONENTS " in l1_txt else ""
        w1_insts = sorted(re.findall(r"-\s+(\S+)\s+wg_w1_bitpar_p4_48x96_u60\b", comp_txt), key=_nat_key)
        hd_insts = sorted(re.findall(r"-\s+(\S+)\s+wg_head_bitpar_p4_96x52_u60\b", comp_txt), key=_nat_key)
        mv_insts = sorted(re.findall(r"-\s+(\S+)\s+(bitpar_matvec_(?:12|48)x_tile)\b", comp_txt), key=lambda x: _nat_key(x[0]))
        inst_map = {}
        for idx, iname in enumerate(w1_insts):
            if idx < len(baked_w1):
                inst_map[iname] = baked_w1[idx]; used_baked.append(baked_w1[idx])
        for idx, iname in enumerate(hd_insts):
            if idx < len(baked_head):
                inst_map[iname] = baked_head[idx]; used_baked.append(baked_head[idx])
        # If w1 macros live inside matvec_12x / matvec_48x super-tiles, create unique per-slice matvec master cells!
        if mv_insts and baked_w1:
            w1_cursor = 0
            for midx, (miname, mmaster) in enumerate(mv_insts):
                mv_def_src = wroot / mmaster / f"{mmaster}.def"
                mv_lef_src = clean_lefs / f"{mmaster}.lef"
                if not mv_def_src.exists() or not mv_lef_src.exists():
                    continue
                mv_txt = mv_def_src.read_text()
                mcomp = mv_txt.split("COMPONENTS ", 1)[1].split("END COMPONENTS", 1)[0] if "COMPONENTS " in mv_txt else ""
                sub_w1 = sorted(re.findall(r"-\s+(\S+)\s+wg_w1_bitpar_p4_48x96_u60\b", mcomp), key=_nat_key)
                if not sub_w1:
                    continue
                sub_map = {}
                for sname in sub_w1:
                    if w1_cursor < len(baked_w1):
                        sub_map[sname] = baked_w1[w1_cursor]; used_baked.append(baked_w1[w1_cursor]); w1_cursor += 1
                if sub_map:
                    slice_master = f"{mmaster}_s{midx}"
                    s_def = gds_dir / f"_{slice_master}.def"
                    s_lef = gds_dir / f"_{slice_master}.lef"
                    _subst_def_masters(mv_def_src, s_def, sub_map)
                    s_def.write_text(re.sub(rf"DESIGN\s+{re.escape(mmaster)}\s*;", f"DESIGN {slice_master} ;", s_def.read_text(), count=1))
                    s_lef.write_text(mv_lef_src.read_text().replace(f"MACRO {mmaster}", f"MACRO {slice_master}").replace(f"END {mmaster}", f"END {slice_master}"))
                    s_ly = db.Layout()
                    s_ly.read(str(s_def), make_load_opts([TECH_LEF, SC_LEF_SL] + all_clean_lefs))
                    merge_subcells(s_ly, s_ly.top_cell(), baked_lys + leaf_lys + [sc_ly])
                    mv_lys.append(s_ly)
                    mv_slice_lefs.append(s_lef)
                    inst_map[miname] = slice_master
        if inst_map:
            l1_def_use = gds_dir / f"_{l1_name}_baked.def"
            n_sw = _subst_def_masters(l1_def_src, l1_def_use, inst_map)
            print(f"[GDS BAKED] Substituted {n_sw} lane instances -> {len(set(used_baked))} unique GPU-weight-baked macros!", flush=True)

    l1_ly = db.Layout()
    l1_ly.read(str(l1_def_use), make_load_opts([TECH_LEF, SC_LEF_SL] + all_clean_lefs + mv_slice_lefs))
    l1_top = l1_ly.top_cell()
    l1_sc = merge_subcells(l1_ly, l1_top, baked_lys + mv_lys + leaf_lys + aux_gds_lys + [sc_ly])
    for c in l1_ly.each_cell():
        if c.name in baked_name_set:
            used_baked.append(c.name)
    used_baked.extend(sorted(mv_baked_used))
    l1_gds = gds_dir / f"{l1_name}.gds"
    l1_ly.write(str(l1_gds))
    l1_drc = run_beol_drc(l1_ly, l1_top, max_depth=0)
    l1_bb = sorted(c.name for c in l1_ly.each_cell() if c.is_empty() and c.name != l1_top.name)
    print(f"[GDS L1] {l1_name}: {l1_gds.stat().st_size/1e6:.2f} MB | BEOL DRC={l1_drc['total_beol_drc_errs']} | baked={len(set(used_baked))} | blackbox={len(l1_bb)}", flush=True)

    # 2) Level-2 1-PC Banks & Level-3 Full-Chip 32-PC Dies
    out = {
        "design_id": args.design,
        "unique_baked_macros_embedded": len(set(used_baked)),
        "baked_macro_names": sorted(set(used_baked)),
        "level1_lane_tile": {
            "gds_path_wsl": str(l1_gds),
            "gds_size_mb": round(l1_gds.stat().st_size / (1024 * 1024), 2),
            "merged_stdcells": l1_sc,
            **l1_drc,
            "layout_geom": extract_layout_boxes(Path(l1["artifacts"]["def"])),
        },
        "level2_pc_banks": {},
        "level3_fullchip_32pc": {},
    }

    # Grab macro bounding box sizes from clean_lefs for exact rendering
    macro_sizes = {}
    for lf in all_clean_lefs:
        txt = lf.read_text()
        for m in re.finditer(r"MACRO\s+(\S+).*?SIZE\s+([0-9.]+)\s+BY\s+([0-9.]+)", txt, re.S):
            macro_sizes[m.group(1)] = [float(m.group(2)), float(m.group(3))]
    out["macro_sizes_um"] = macro_sizes

    # Optional Dual/Quad-Lane Tile (6T or 8T: d2_quad_4lane_tile[_8t] / d3_dual_2lane_tile[_8t] / d5_dual_2lane_tile[_8t])
    extra_tile_lys = []
    for search_root in (wroot, wroot_8t):
        if not search_root.exists():
            continue
        for pat in ("*_quad_4lane_tile*/*_quad_4lane_tile*.def", "*_dual_2lane_tile*/*_dual_2lane_tile*.def"):
            for q_def in sorted(search_root.glob(pat)):
                q_ly = db.Layout()
                q_ly.read(str(q_def), make_load_opts([TECH_LEF, SC_LEF_SL] + all_clean_lefs))
                merge_subcells(q_ly, q_ly.top_cell(), [l1_ly] + aux_gds_lys + [sc_ly])
                extra_tile_lys.append(q_ly)
                print(f"[GDS SUBTILE] Embedded {q_def.stem} ({q_ly.cells()} cells)", flush=True)

    for var, binfo in pr["level2_pc_banks"].items():
        bname = binfo["bank_name"]
        b_ly = db.Layout()
        b_ly.read(binfo["def"], make_load_opts([TECH_LEF, SC_LEF_SL] + all_clean_lefs))
        b_top = b_ly.top_cell()
        b_srcs = extra_tile_lys + [l1_ly] + ctrl_lys + nway_lys + aux_gds_lys + [sc_ly]
        b_m = merge_subcells(b_ly, b_top, b_srcs)
        b_gds = gds_dir / f"{bname}.gds"
        b_ly.write(str(b_gds))
        b_drc = run_beol_drc(b_ly, b_top, max_depth=0)
        out["level2_pc_banks"][var] = {
            "gds_path_wsl": str(b_gds),
            "gds_size_mb": round(b_gds.stat().st_size / (1024 * 1024), 2),
            "merged_subcells": b_m,
            **b_drc,
            "layout_geom": extract_layout_boxes(Path(binfo["def"])),
        }
        print(f"[GDS L2] {bname}: {b_gds.stat().st_size/1e6:.2f} MB | BEOL DRC={b_drc['total_beol_drc_errs']}", flush=True)

        # Level-3 Full-Chip 32-PC 11.0 mm Die (hierarchically embeds b_ly + l1_ly + sc_ly!)
        if var in pr["level3_fullchip_32pc"]:
            fcinfo = pr["level3_fullchip_32pc"][var]
            fcname = fcinfo["top_module"]
            t_fc = time.perf_counter()
            fc_ly = db.Layout()
            _fc_lefs = [TECH_LEF, SC_LEF_SL, Path(fcinfo["artifacts"]["bank_lef"])] + ([ant_diode_lef] if ant_diode_lef.exists() else [])
            fc_ly.read(fcinfo["artifacts"]["def"], make_load_opts(_fc_lefs))
            fc_top = fc_ly.top_cell()
            fc_m = merge_subcells(fc_ly, fc_top, [b_ly] + nway_lys + aux_gds_lys + [sc_ly])
            fc_gds = gds_dir / f"{fcname}.gds"
            fc_ly.write(str(fc_gds))
            fc_drc = run_beol_drc(fc_ly, fc_top, max_depth=0)
            fc_bb = sorted(c.name for c in fc_ly.each_cell() if c.is_empty() and c.name != fc_top.name)
            out["level3_fullchip_32pc"][var] = {
                "top_cell": fc_top.name,
                "gds_path_wsl": str(fc_gds),
                "gds_size_mb": round(fc_gds.stat().st_size / (1024 * 1024), 2),
                "n_cells_in_gds": fc_ly.cells(),
                "merged_subcells": fc_m,
                "blackbox_cells": fc_bb,
                **fc_drc,
                "wall_s": round(time.perf_counter() - t_fc, 2),
                "layout_geom": extract_layout_boxes(Path(fcinfo["artifacts"]["def"])),
            }
            print(
                f"[GDS L3] {fcname}: {fc_gds.stat().st_size/1e6:.2f} MB | cells={fc_ly.cells()} | blackbox={len(fc_bb)} | "
                f"BEOL DRC={fc_drc['total_beol_drc_errs']} | density={fc_drc['metal_density_pct']} ({round(time.perf_counter()-t_fc,1)}s)",
                flush=True,
            )

    out["total_wall_s"] = round(time.perf_counter() - t0, 2)
    res_p = gds_dir / f"{args.design}_gds_drc_results.json"
    res_p.write_text(json.dumps(out, indent=2) + "\n")
    print(f"=== KLAYOUT HIERARCHICAL GDSII + BEOL DRC COMPLETE ({out['total_wall_s']}s) -> {res_p} ===", flush=True)


if __name__ == "__main__":
    main()
'''


def render_pngs(design_id: str, gds_json: dict, pr_json: dict):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches

    RENDER_DIR.mkdir(parents=True, exist_ok=True)
    sizes = gds_json["macro_sizes_um"]

    # Color palette by macro family
    def color_for(mname: str):
        if "sram_copy" in mname: return "#3b82f6"
        if "sram_hfv3" in mname or "sram_rec" in mname: return "#0ea5e9"
        if "rom_" in mname: return "#06b6d4"
        if "matvec" in mname or "w1" in mname: return "#ef4444"
        if "w2" in mname: return "#dc2626"
        if "exactnorm" in mname: return "#f97316"
        if "head" in mname: return "#eab308"
        if "softmax" in mname: return "#22c55e"
        if "tans" in mname: return "#a855f7"
        if "ctrl" in mname: return "#ec4899"
        if "sram_mtc" in mname or "sram_ltag" in mname: return "#14b8a6"
        if "sram_dbc" in mname: return "#0d9488"
        if "sram_mbpf" in mname: return "#2dd4bf"
        if "beatbuf" in mname: return "#6366f1"
        if "avfs" in mname: return "#f43f5e"
        if "quad" in mname or "dual" in mname or "lane_tile" in mname: return "#2563eb"
        if "pc_bank" in mname: return "#1d4ed8"
        return "#64748b"

    # 1. Level-1 Lane Tile PNG
    l1g = gds_json["level1_lane_tile"]["layout_geom"]
    x0, y0, x1, y1 = l1g["die_um"]
    fig, ax = plt.subplots(figsize=(10, 6.2), dpi=180)
    ax.set_facecolor("#0f172a")
    fig.patch.set_facecolor("#0f172a")
    ax.add_patch(patches.Rectangle((x0, y0), x1-x0, y1-y0, lw=2, ec="#94a3b8", fc="#1e293b"))
    for m in l1g["macros"]:
        w, h = sizes.get(m["macro"], [20.0, 20.0])
        c = color_for(m["macro"])
        ax.add_patch(patches.Rectangle((m["x"], m["y"]), w, h, lw=1.2, ec="#f8fafc", fc=c, alpha=0.85))
        lbl = m["inst"].replace("u_", "")
        ax.text(m["x"] + w/2, m["y"] + h/2, f"{lbl}\n{w:.0f}x{h:.0f}um", color="white",
                ha="center", va="center", fontsize=7.5, fontweight="bold")
    l1_m = pr_json["level1_lane_tile"]["metrics"]
    ax.set_xlim(-8, x1 + 8)
    ax.set_ylim(-8, y1 + 8)
    ax.set_aspect("equal")
    ax.set_xlabel("X (um) — Pitch-Matched inside 343.872 um HBM3E PC Shoreline", color="#e2e8f0")
    ax.set_ylabel("Y (um)", color="#e2e8f0")
    ax.tick_params(colors="#cbd5e1")
    ax.set_title(
        f"{design_id.upper()} Level-1 Lane Tile ({pr_json['level1_lane_tile']['name']}, {pr_json['level1_lane_tile'].get('n_macros', len(l1g['macros']))} Hardened Macros)\n"
        f"{x1:.1f} x {y1:.1f} um | DRC={l1_m['tritonroute_drc']} | M2-M7 WL={l1_m['wirelength_um']/1e3:.1f} mm | C_spef={l1_m['spef_cap_pf']:.2f} pF",
        color="#f8fafc", fontsize=10, fontweight="bold",
    )
    l1_suf = "_8t" if pr_json["level1_lane_tile"]["name"].endswith("_8t") else ""
    p1 = RENDER_DIR / f"{design_id}_level1_lane_tile{l1_suf}.png"
    plt.tight_layout()
    plt.savefig(p1, dpi=180)
    plt.close(fig)

    # 2. Level-2 1-PC Bank(s)
    avail_vars = [v for v in ("rev2", "dramcache", "cap_bw", "bw_only") if v in gds_json["level2_pc_banks"]]
    fig, axes = plt.subplots(1, len(avail_vars), figsize=(6.2 * len(avail_vars), 11), dpi=180)
    if len(avail_vars) == 1:
        axes = [axes]
    fig.patch.set_facecolor("#0f172a")
    title_map = {
        "bw_only": "Design A: Bandwidth-Only\n(pc_bank_u0_bw_only, 2KB LTag)",
        "cap_bw": f"{design_id.upper()} Unified Design B + Pass-Through\n(Capacity+BW, 9.1KB 4-Way MTC, 00=PT/01=512B/10=4KB)",
        "dramcache": f"{design_id.upper()} Unified DRAM-Cache Controller\n(16KB MTC + 16KB DBC + 512B MBPF + 8KB BeatBuf + Backing Store)",
        "rev2": f"{design_id.upper()} Unified Rev-2 CPU+GPU Controller\n(16KB MTC + 2x16KB 512b DBC + 512B MBPF + 8KB BeatBuf + N_MSHR/VBQ/ICG)",
    }
    for ax, var in zip(axes, avail_vars):
        ax.set_facecolor("#0f172a")
        bg = gds_json["level2_pc_banks"][var]["layout_geom"]
        bm = pr_json["level2_pc_banks"][var]["metrics"]
        bx0, by0, bx1, by1 = bg["die_um"]
        ax.add_patch(patches.Rectangle((bx0, by0), bx1-bx0, by1-by0, lw=2, ec="#94a3b8", fc="#1e293b"))
        for m in bg["macros"]:
            w, h = sizes.get(m["macro"], [20.0, 20.0])
            c = color_for(m["macro"])
            ax.add_patch(patches.Rectangle((m["x"], m["y"]), w, h, lw=1.0, ec="#f8fafc", fc=c, alpha=0.85))
            lbl = m["inst"].replace("u_", "")
            ax.text(m["x"] + w/2, m["y"] + h/2, lbl, color="white", ha="center", va="center", fontsize=7.5, fontweight="bold")
        ax.set_xlim(-15, bx1 + 15)
        ax.set_ylim(-25, by1 + 25)
        ax.set_aspect("equal")
        ax.tick_params(colors="#cbd5e1", labelsize=8)
        ax.set_xlabel(f"X = {bx1:.3f} um (1/32 HBM3E PC)", color="#e2e8f0", fontsize=8.5)
        ax.set_title(
            f"{title_map[var]}\n{bx1:.1f}x{by1:.1f}um ({bx1*by1/1e6:.3f}mm2) | DRC={bm['tritonroute_drc']} | C={bm['spef_cap_pf']:.1f}pF",
            color="#f8fafc", fontsize=9, fontweight="bold",
        )
    vtag = "rev2_icg" if "_icg" in str(pr_json.get("level2_pc_banks", {}).get("rev2", {}).get("bank_name", "")) else ("rev2" if "rev2" in avail_vars else ("dramcache" if "dramcache" in avail_vars else "cap_bw"))
    p2 = RENDER_DIR / f"{design_id}_level2_pc_bank_{vtag}.png"
    plt.tight_layout()
    plt.savefig(p2, dpi=180)
    plt.close(fig)

    # 3. Level-3 Full-Chip 32-PC 11.0 mm HBM3E Shoreline 1 TB/s Overview
    fc_vars = [v for v in ("rev2", "dramcache", "cap_bw", "bw_only") if v in gds_json["level3_fullchip_32pc"]]
    fig, axes = plt.subplots(len(fc_vars), 1, figsize=(15, 3.6 * len(fc_vars)), dpi=180)
    if len(fc_vars) == 1:
        axes = [axes]
    fig.patch.set_facecolor("#0f172a")
    lbl_map = {
        "bw_only": "Design A (Bandwidth-Only)",
        "cap_bw": "Unified Design B (Capacity+Bandwidth + 2b Pass-Through)",
        "dramcache": "Unified 4-Mode CPU DRAM-Cache + GPU Compression (16KB MTC + 16KB DBC + 512B MBPF)",
        "rev2": "Unified Rev-2 CPU+GPU Non-Blocking 512B Controller (16KB MTC + 32KB 2-Bank DBC + MSHR/VBQ/ICG)",
    }
    for ax, var in zip(axes, fc_vars):
        lbl_t = lbl_map[var]
        ax.set_facecolor("#0f172a")
        fcg = gds_json["level3_fullchip_32pc"][var]["layout_geom"]
        fci = pr_json["level3_fullchip_32pc"][var]
        gd = gds_json["level3_fullchip_32pc"][var]
        fx0, fy0, fx1, fy1 = fcg["die_um"]
        ax.add_patch(patches.Rectangle((fx0/1e3, fy0/1e3), (fx1-fx0)/1e3, (fy1-fy0)/1e3, lw=1.8, ec="#38bdf8", fc="#1e293b"))
        for idx, m in enumerate(fcg["macros"]):
            w, h = sizes.get(m["macro"], [343.872, 1700.0])
            fc_col = "#2563eb" if (idx % 2 == 0) else "#0284c7"
            if var == "cap_bw":
                fc_col = "#7c3aed" if (idx % 2 == 0) else "#4f46e5"
            ax.add_patch(patches.Rectangle((m["x"]/1e3, m["y"]/1e3), w/1e3, h/1e3, lw=0.7, ec="#e2e8f0", fc=fc_col, alpha=0.88))
            ax.add_patch(patches.Rectangle((m["x"]/1e3, m["y"]/1e3), w/1e3, 0.085, lw=0, fc="#ec4899", alpha=0.85))
            if idx % 2 == 0:
                ax.text((m["x"]+w/2)/1e3, (m["y"]+h/2)/1e3, f"PC{idx}", color="white", ha="center", va="center", fontsize=6.5, fontweight="bold")
        ir070 = fci["psm_ir_drop"]["070v_peak_vdd"].get("worst_ir_drop_mv")
        e070 = fci["multicorner_system_rollup"]["SLVT_0700_TT"]["e_total_pj_bit"]
        ax.set_xlim(-0.15, fx1/1e3 + 0.15)
        ax.set_ylim(-0.12, fy1/1e3 + 0.12)
        ax.set_aspect("equal")
        ax.tick_params(colors="#cbd5e1", labelsize=8)
        ax.set_ylabel("Y (mm)", color="#e2e8f0", fontsize=8.5)
        ax.set_title(
            f"{design_id.upper()} Full-Chip 32-PC 1 TB/s {lbl_t}: {fci['die_w_mm']:.3f} x {fci['die_h_mm']:.3f} mm ({fci['die_area_mm2']:.2f} mm2) | "
            f"DRT DRC={fci['top_metrics']['tritonroute_drc']} | BEOL DRC={gd['total_beol_drc_errs']} | "
            f"IR@0.70V={ir070} mV | {e070:.3f} pJ/b | GDS={gd['gds_size_mb']} MB",
            color="#f8fafc", fontsize=9.5, fontweight="bold",
        )
    axes[-1].set_xlabel("X (mm) — Exact 11.004 mm JEDEC HBM3E 32-Pseudo-Channel Shoreline (South: HBM3E PHY | North: Host/NoC AXI4 + CSR Spine)", color="#e2e8f0", fontsize=9)
    f_suf = "_rev2_icg" if "_icg" in str(pr_json.get("level3_fullchip_32pc", {}).get("rev2", {}).get("top_module", "")) else ("_rev2" if "rev2" in fc_vars else ("_dramcache" if "dramcache" in fc_vars else ""))
    p3 = RENDER_DIR / f"{design_id}_level3_fullchip_32pc_11mm{f_suf}.png"
    plt.tight_layout()
    plt.savefig(p3, dpi=180)
    plt.close(fig)
    return [str(p1), str(p2), str(p3)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--design", default="u0_k2_1l")
    ap.add_argument("--variant", default="cap_bw", choices=["cap_bw", "dramcache", "rev2", "rev2_icg"])
    args = ap.parse_args()

    t0 = time.perf_counter()
    b64 = base64.b64encode(REMOTE_KLAYOUT_PY.encode()).decode()
    gdir_name = f"gds_{args.variant}" if args.variant != "cap_bw" else "gds"
    cmd = f"""set -euo pipefail
mkdir -p /home/matt/eda/fc_signoff/hbm_pareto_fc/{args.design}/{gdir_name}
cat <<'B64EOF' | base64 -d > /home/matt/eda/fc_signoff/hbm_pareto_fc/{args.design}/{gdir_name}/run_klayout_merge.py
{b64}
B64EOF
/home/matt/eda/layout_venv/bin/python3 -u /home/matt/eda/fc_signoff/hbm_pareto_fc/{args.design}/{gdir_name}/run_klayout_merge.py --design {args.design} --variant {args.variant}
"""
    proc = subprocess.Popen(["ssh", "windows-wsl"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    assert proc.stdin and proc.stdout
    proc.stdin.write(cmd)
    proc.stdin.close()
    for line in proc.stdout:
        print(line, end="", flush=True)
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"KLayout merge failed rc={rc}")

    p_cat = subprocess.run(
        ["ssh", "windows-wsl"],
        input=f"cat /home/matt/eda/fc_signoff/hbm_pareto_fc/{args.design}/{gdir_name}/{args.design}_gds_drc_results.json\n",
        text=True, capture_output=True, check=True,
    )
    gds_j = json.loads(p_cat.stdout)
    pr_local = f"{args.design}_{args.variant}_fullchip_pr_results.json" if args.variant != "cap_bw" else f"{args.design}_fullchip_pr_results.json"
    pr_j = json.loads((LOCAL_DIR / pr_local).read_text())
    pngs = render_pngs(args.design, gds_j, pr_j)
    gds_j["render_pngs"] = pngs
    gds_j["host_wall_s"] = round(time.perf_counter() - t0, 2)
    out_j = LOCAL_DIR / (f"{args.design}_{args.variant}_gds_drc_results.json" if args.variant != "cap_bw" else f"{args.design}_gds_drc_results.json")
    # Strip bulky layout_geom before saving concise JSON
    compact = json.loads(json.dumps(gds_j))
    compact["level1_lane_tile"].pop("layout_geom", None)
    for k in compact["level2_pc_banks"]: compact["level2_pc_banks"][k].pop("layout_geom", None)
    for k in compact["level3_fullchip_32pc"]: compact["level3_fullchip_32pc"][k].pop("layout_geom", None)
    compact.pop("macro_sizes_um", None)
    out_j.write_text(json.dumps(compact, indent=2) + "\n")
    print(f"[LOCAL] Saved KLayout GDS/DRC JSON -> {out_j} & rendered PNGs: {pngs}", flush=True)


if __name__ == "__main__":
    main()
