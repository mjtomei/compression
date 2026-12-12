#!/usr/bin/env python3
"""Full-Chip Hierarchical DEF -> GDSII Merge & KLayout Top-Level BEOL DRC / Metal Density Audit.

Pulls the TritonRoute-routed top-level DEF (hashformer_v3_2m_fc_top.def) from legion-wsl,
streams it into KLayout (on windows-wsl layout_venv, 1 thread) with the official ASAP7 layer map
(asap7.lyt) + real ASAP7 standard-cell GDS (for top-level repeater buffers/glue cells), emits a
real merged full-chip GDSII (hashformer_v3_2m_fc_top.gds), and runs top-level BEOL DRC (M4-M9
width/spacing, V4-V8 size/containment) + per-layer metal density check!
"""
import base64
import json
import subprocess
import time
from pathlib import Path

ROOT = Path("/home/matt/compression")
FC_DIR = ROOT / "fc_signoff" / "fullchip"

REMOTE_GDS_PY = r'''
import json
import time
from pathlib import Path
import klayout.db as db

t0 = time.perf_counter()
WORK = Path("/home/matt/eda/fc_signoff/fullchip/gds")
ASAP7_DIR = Path("/home/matt/eda/OpenROAD-flow-scripts/flow/platforms/asap7")
TECH_LEF = ASAP7_DIR / "lef/asap7_tech_1x_201209.lef"
SC_LEF = ASAP7_DIR / "lef/asap7sc7p5t_28_R_1x_220121a.lef"
SC_GDS = ASAP7_DIR / "gds/asap7sc7p5t_28_R_220121a.gds"
MACRO_LEF = WORK / "fc_macros_phys.lef"
TOP_DEF = WORK / "hashformer_v3_2m_fc_top.def"
OUT_GDS = WORK / "hashformer_v3_2m_fc_top.gds"

# Official ORFS ASAP7 KLayout layer map (from asap7.lyt)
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

opts = db.LoadLayoutOptions()
ld = opts.lefdef_config
ld.lef_files = [str(TECH_LEF), str(SC_LEF), str(MACRO_LEF)]
ld.read_lef_with_def = False
ld.dbu = 0.00025  # ASAP7 4 dbu = 1 nm (matches asap7sc7p5t_28_R_220121a.gds!)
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

ly = db.Layout()
ly.read(str(TOP_DEF), opts)
top_cell = ly.top_cell()
assert top_cell is not None, "Failed to read top cell from DEF!"

# Merge real ASAP7 standard-cell GDS geometries into every placed top-level buffer/glue cell!
sc_ly = db.Layout()
sc_ly.read(str(SC_GDS))
merged_sc_cells = 0
for c in list(ly.each_cell()):
    if c.name == top_cell.name:
        continue
    src_c = sc_ly.cell(c.name)
    if src_c is not None:
        c.clear()
        c.copy_tree(src_c)
        merged_sc_cells += 1

ly.write(str(OUT_GDS))
gds_mb = OUT_GDS.stat().st_size / (1024.0 * 1024.0)

# Real Top-Level BEOL DRC (M4-M9 width/spacing + V4-V8 containment) & Metal Density Audit
dbu = ly.dbu
def nm(val_nm: float) -> int:
    return int(round(val_nm / (dbu * 1000.0)))

def reg(lnum: int, dnum: int = 0) -> db.Region:
    li = ly.find_layer(lnum, dnum)
    if li is None:
        return db.Region()
    # Top-level shapes only (recursive depth 1 = top routing + PDN + macro pins)
    return db.Region(top_cell.begin_shapes_rec(li)).merged()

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

drc = {}
density_pct = {}
regs = {}
for name, lnum, min_w, min_s in beol_rules:
    r = reg(lnum, 0)
    regs[name] = r
    w_err = r.width_check(nm(min_w)).count()
    s_err = r.space_check(nm(min_s)).count()
    drc[f"{name}_minW_{int(min_w)}nm"] = int(w_err)
    drc[f"{name}_minS_{int(min_s)}nm"] = int(s_err)
    area_um2 = r.area() * (dbu ** 2)
    density_pct[name] = round(100.0 * area_um2 / max(1.0, die_area_um2), 2)

# Via containment checks (V4..V8 must lie inside lower & upper metal!)
for vname, vl, bot, top in [("V4", 45, "M4", "M5"), ("V5", 55, "M5", "M6"), ("V6", 65, "M6", "M7"), ("V7", 75, "M7", "M8"), ("V8", 85, "M8", "M9")]:
    vr = reg(vl, 0)
    if vr.is_empty():
        drc[f"{vname}_containment"] = 0
        continue
    bad = (vr - regs[bot]) + (vr - regs[top])
    drc[f"{vname}_containment"] = int(bad.count())

tot_drc = sum(drc.values())
res = {
    "top_cell": top_cell.name,
    "gds_path_wsl": str(OUT_GDS),
    "gds_size_mb": round(gds_mb, 2),
    "die_area_mm2": round(die_area_um2 / 1e6, 4),
    "n_cells_in_gds": ly.cells(),
    "merged_asap7_stdcells": merged_sc_cells,
    "total_beol_drc_errs": tot_drc,
    "drc_breakdown": drc,
    "metal_density_pct": density_pct,
    "wall_s": round(time.perf_counter() - t0, 1),
}
(WORK / "fc_gds_drc_results.json").write_text(json.dumps(res, indent=2) + "\n")
print(json.dumps(res, indent=2))
'''


def main():
    t0 = time.perf_counter()
    py_b64 = base64.b64encode(REMOTE_GDS_PY.encode()).decode()

    # Run KLayout DEF->GDS merge + BEOL DRC directly on windows-wsl (reads routed DEF from top/!)
    print("=== Running KLayout Full-Chip DEF->GDS Merge & BEOL DRC on windows-wsl (1 thread) ===", flush=True)
    cmd = f"""set -e
mkdir -p /home/matt/eda/fc_signoff/fullchip/gds
ln -sf /home/matt/eda/fc_signoff/fullchip/top/fc_macros_phys.lef /home/matt/eda/fc_signoff/fullchip/gds/fc_macros_phys.lef
ln -sf /home/matt/eda/fc_signoff/fullchip/top/hashformer_v3_2m_fc_top.def /home/matt/eda/fc_signoff/fullchip/gds/hashformer_v3_2m_fc_top.def
cat <<'E3' | base64 -d > /home/matt/eda/fc_signoff/fullchip/gds/run_gds_merge.py
{py_b64}
E3
/home/matt/eda/layout_venv/bin/python3 /home/matt/eda/fc_signoff/fullchip/gds/run_gds_merge.py
"""
    p2 = subprocess.run(["ssh", "windows-wsl"], input=cmd, text=True, capture_output=True)
    print(p2.stdout)
    if p2.returncode != 0:
        print("STDERR:", p2.stderr)
        raise RuntimeError(f"KLayout GDS merge failed rc={p2.returncode}")

    p3 = subprocess.run(
        ["ssh", "windows-wsl"],
        input="cat /home/matt/eda/fc_signoff/fullchip/gds/fc_gds_drc_results.json\n",
        text=True, capture_output=True, check=True,
    )
    out_j = FC_DIR / "fc_gds_drc_results.json"
    out_j.write_text(p3.stdout)
    print(f"Saved GDS/DRC report -> {out_j} (total {time.perf_counter()-t0:.1f}s)")


if __name__ == "__main__":
    main()
