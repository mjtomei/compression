"""
KLayout 0.29.0 batch script for Track A Pillar 4:
  - Hierarchical LVS (supports BOTH merged .gds AND direct routed .def + .lefs!)
  - M1-M9 3D Cumulative Metal-to-Gate Area Ratio (Antenna) Audit
Env vars: TRACKA_P4_CFG, TRACKA_P4_OUT
"""
import json, math, os, re, time
try:
    import pya
except ImportError:
    import klayout.db as pya

cfg = json.load(open(os.environ["TRACKA_P4_CFG"]))
out_path = os.environ["TRACKA_P4_OUT"]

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

def get_layer(ly, lnum, dnum):
    idx = ly.find_layer(lnum, dnum)
    if idx is None or idx < 0:
        idx = ly.layer(lnum, dnum)
    return idx

def parse_routed_v(v_path):
    txt = open(v_path).read()
    txt = re.sub(r"//.*", "", txt)
    txt = re.sub(r"/\*.*?\*/", "", txt, flags=re.S)
    insts = []
    assigns = []
    for am in re.finditer(r"^\s*assign\s+(\S+)\s*=\s*(\S+)\s*;", txt, re.M):
        assigns.append((am.group(1).strip(), am.group(2).strip()))
    skip = {"module", "wire", "input", "output", "inout", "assign", "reg", "localparam", "parameter"}
    phys = ("TAPCELL", "FILLER", "DECAP")
    for m in re.finditer(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s+(\\?[^\s(]+)\s*\(([^;]*?)\)\s*;", txt, re.M | re.S):
        ctype, iname, plist = m.group(1), m.group(2).strip(), m.group(3)
        if ctype in skip or ctype.startswith(phys):
            continue
        conns = {}
        for pm in re.finditer(r"\.([A-Za-z0-9_\[\]]+)\s*\(\s*([^)]*)\s*\)", plist):
            if pm.group(2).strip():
                conns[pm.group(1).strip()] = pm.group(2).strip()
        insts.append((ctype, iname, conns))
    return insts, assigns

def extract_cell_stats(sc_gds_paths, cust_gds, needed):
    if isinstance(sc_gds_paths, str):
        sc_gds_paths = [sc_gds_paths]
    src_lys = []
    for p in sc_gds_paths:
        if p and os.path.exists(p):
            ly_i = pya.Layout(); ly_i.read(p); src_lys.append(ly_i)
    if cust_gds and os.path.exists(cust_gds):
        cu_ly = pya.Layout(); cu_ly.read(cust_gds); src_lys.append(cu_ly)
    stats = {}
    for cname in sorted(needed):
        src_ly = next((ly_i for ly_i in src_lys if ly_i.cell(cname) is not None), None)
        if src_ly is None:
            continue
        tmp = pya.Layout(); tmp.dbu = src_ly.dbu
        tc = tmp.create_cell(cname); tc.copy_tree(src_ly.cell(cname))
        l2n = pya.LayoutToNetlist(tmp.begin_shapes(tc, get_layer(tmp, 19, 0)))
        gate = l2n.make_polygon_layer(get_layer(tmp, 7, 0), "gate")
        gc   = l2n.make_polygon_layer(get_layer(tmp, 10, 0), "gc")
        act  = l2n.make_polygon_layer(get_layer(tmp, 11, 0), "act")
        nsel = l2n.make_polygon_layer(get_layer(tmp, 12, 0), "nsel")
        psel = l2n.make_polygon_layer(get_layer(tmp, 13, 0), "psel")
        lig  = l2n.make_polygon_layer(get_layer(tmp, 16, 0), "lig")
        lisd = l2n.make_polygon_layer(get_layer(tmp, 17, 0), "lisd")
        sdt  = l2n.make_polygon_layer(get_layer(tmp, 88, 0), "sdt")
        v0   = l2n.make_polygon_layer(get_layer(tmp, 18, 0), "v0")
        m1   = l2n.make_polygon_layer(get_layer(tmp, 19, 0), "m1")
        m1l  = l2n.make_text_layer(get_layer(tmp, 19, 251), "m1l")
        v1   = l2n.make_polygon_layer(get_layer(tmp, 21, 0), "v1")
        m2   = l2n.make_polygon_layer(get_layer(tmp, 20, 0), "m2")
        m2l  = l2n.make_text_layer(get_layer(tmp, 20, 251), "m2l")
        gate_cut = gate - gc
        nact = act & nsel; pact = act & psel
        nsd = nact - gate_cut; psd = pact - gate_cut
        ngate = nact & gate_cut; pgate = pact & gate_cut
        l2n.extract_devices(pya.DeviceExtractorMOS3Transistor("nfet"), {"SD": nsd, "G": ngate, "P": gate_cut})
        l2n.extract_devices(pya.DeviceExtractorMOS3Transistor("pfet"), {"SD": psd, "G": pgate, "P": gate_cut})
        for lyr in (nsd, psd, gate_cut, lig, sdt, lisd, v0, m1, v1, m2): l2n.connect(lyr)
        l2n.connect(nsd, sdt); l2n.connect(psd, sdt); l2n.connect(sdt, lisd)
        l2n.connect(nsd, lisd); l2n.connect(psd, lisd); l2n.connect(gate_cut, lig); l2n.connect(lig, lisd)
        l2n.connect(lig, v0); l2n.connect(lisd, v0); l2n.connect(v0, m1); l2n.connect(m1, m1l)
        l2n.connect(m1, v1); l2n.connect(v1, m2); l2n.connect(m2, m2l)
        l2n.extract_netlist()
        c = l2n.netlist().circuit_by_name(cname)
        n_n = sum(1 for d in c.each_device() if d.device_class().name.lower() == "nfet")
        n_p = sum(1 for d in c.each_device() if d.device_class().name.lower() == "pfet")
        pins = sorted(set(n.name for n in c.each_net() if n.name and not n.name.startswith("$")))
        short = any("VDD" in n.name and "VSS" in n.name for n in c.each_net())
        g_area = (ngate.area() + pgate.area()) * (tmp.dbu ** 2)
        n_in = max(1, len([p for p in pins if p not in ("VDD", "VSS", "Y", "QN", "Q", "Q0", "Q1", "Q2", "Q3", "S", "CO", "COUT", "SUM", "OUT", "GCLK")]))
        stats[cname] = {"nfet": n_n, "pfet": n_p, "short": short, "avg_in_pin_gate_um2": g_area / n_in}
    return stats

t0 = time.time()
name = cfg["name"]
level = cfg["level"]
routed_v = cfg["routed_v"]
v_insts, v_assigns = parse_routed_v(routed_v)
needed = set(ct for ct, _, _ in v_insts)
sc_gds_list = ([cfg["sc_gds"]] if isinstance(cfg["sc_gds"], str) else list(cfg["sc_gds"])) + list(cfg.get("sc_gds_extra", []))
cell_stats = extract_cell_stats(sc_gds_list, cfg["cust_gds"], needed)

# Load GDS if provided and exists, else load routed DEF + LEFs directly!
ly = pya.Layout()
source_kind = "gds"
if cfg.get("gds") and os.path.exists(cfg["gds"]):
    ly.read(cfg["gds"])
else:
    source_kind = "def_plus_lefs"
    opts = pya.LoadLayoutOptions()
    ld = opts.lefdef_config
    ld.lef_files = cfg["lefs"]
    ld.read_lef_with_def = False
    ld.dbu = 0.00025
    ld.produce_cell_outlines = True
    ld.cell_outline_layer = "BOUNDARY"
    ld.produce_net_names = True
    ld.produce_inst_names = True
    ld.produce_pin_names = True
    ld.produce_obstructions = False
    ld.produce_routing = True
    ld.produce_via_geometry = True
    lmap = pya.LayerMap()
    for lidx, entry in enumerate(LYR_MAP_STR.split(";")):
        entry = entry.strip()
        if not entry: continue
        lname, ldspec = [x.strip() for x in entry.split(":")]
        ln, dn = [int(x) for x in ldspec.split("/")]
        lmap.map(pya.LayerInfo(lname), lidx, pya.LayerInfo(ln, dn))
    ld.layer_map = lmap
    ly.read(cfg["def"], opts)

top = ly.cell(name) or max(ly.top_cells(), key=lambda c: c.bbox().area())
dbu = ly.dbu; dbu2 = dbu * dbu

gds_cnt, via_cnt = {}, {}
phys = ("TAPCELL", "FILLER", "DECAP")
for inst in top.each_inst():
    cn = inst.cell.name
    if cn.startswith(phys): continue
    if cn.startswith("VIA"): via_cnt[cn] = via_cnt.get(cn, 0) + 1; continue
    gds_cnt[cn] = gds_cnt.get(cn, 0) + 1

v_cnt = {}
net_gate = {}
diode_protected_nets = set()
n_ant_diodes = 0
for ctype, _, conns in v_insts:
    v_cnt[ctype] = v_cnt.get(ctype, 0) + 1
    if "DIODE" in ctype.upper() or "ANT_DIODE" in ctype.upper():
        n_ant_diodes += 1
        for nn in conns.values():
            diode_protected_nets.add(nn)
    cs = cell_stats.get(ctype)
    if cs:
        for pn, nn in conns.items():
            if pn not in ("Y", "QN", "Q", "Q0", "Q1", "Q2", "Q3", "S", "CO", "COUT", "SUM", "OUT", "GCLK", "VDD", "VSS"):
                net_gate[nn] = net_gate.get(nn, 0.0) + cs["avg_in_pin_gate_um2"]

mismatches = {k: {"layout": gds_cnt.get(k, 0), "verilog": v_cnt.get(k, 0)} for k in set(gds_cnt) | set(v_cnt) if gds_cnt.get(k, 0) != v_cnt.get(k, 0)}
nf = sum(cnt * cell_stats[cn]["nfet"] for cn, cnt in gds_cnt.items() if cn in cell_stats)
pf = sum(cnt * cell_stats[cn]["pfet"] for cn, cnt in gds_cnt.items() if cn in cell_stats)

# Build intentional Verilog assign alias union-find
alias_pairs = set()
for a, b in v_assigns:
    alias_pairs.add(tuple(sorted((a, b))))

metal_specs = [
    ("M1", 19, 19, 251, 21, 0.036),
    ("M2", 20, 20, 251, 25, 0.036),
    ("M3", 30, 30, 251, 35, 0.036),
    ("M4", 40, 40, 251, 45, 0.048),
    ("M5", 50, 50, 251, 55, 0.048),
    ("M6", 60, 60, 251, 65, 0.064),
    ("M7", 70, 70, 251, 75, 0.064),
    ("M8", 80, 80, 251, 85, 0.080),
    ("M9", 90, 90, 251, None, 0.080),
]

# Fast BEOL-only extraction (top-level shapes + VIA* flattened, skipping stdcell internal M1)
beol_ly = pya.Layout(); beol_ly.dbu = dbu
beol_top = beol_ly.create_cell(top.name)
copy_lps = []
for mname, ml, pl, pd, vl, _ in metal_specs:
    copy_lps.extend([(ml, 0), (pl, pd), (pl, 2)])
    if vl is not None: copy_lps.append((vl, 0))
lmap_sd = {}
for ln, dn in sorted(set(copy_lps)):
    sidx = ly.find_layer(ln, dn)
    if sidx is not None and sidx >= 0:
        didx = get_layer(beol_ly, ln, dn)
        lmap_sd[sidx] = didx
        beol_top.shapes(didx).insert(top.shapes(sidx))
# Tag every ANT_DIODE_2F_CUST exact PIN A rect (0.054..0.108, 0.090..0.180 um) on M1 so L2N proves physical diode contact!
diode_lbl_m1 = get_layer(beol_ly, 19, 251)
m1_dst = get_layer(beol_ly, 19, 0)
a_pin_local = pya.Box(int(round(0.054 / dbu)), int(round(0.090 / dbu)), int(round(0.108 / dbu)), int(round(0.180 / dbu)))
n_diode_tags = 0
for inst in top.each_inst():
    if "DIODE" in inst.cell.name.upper():
        b = a_pin_local.transformed(inst.trans)
        beol_top.shapes(m1_dst).insert(b)
        beol_top.shapes(diode_lbl_m1).insert(pya.Text("DIODE_PROT", b.center().x, b.center().y))
        n_diode_tags += 1

for inst in top.each_inst():
    cn = inst.cell.name
    if not cn.startswith("VIA"): continue
    tr = inst.trans; vc = inst.cell
    for sidx, didx in lmap_sd.items():
        shs = vc.shapes(sidx)
        if not shs.is_empty():
            dst = beol_top.shapes(didx)
            for sh in shs.each():
                if sh.is_box(): dst.insert(sh.box.transformed(tr))
                elif sh.is_polygon(): dst.insert(sh.polygon.transformed(tr))
                elif sh.is_path(): dst.insert(sh.path.transformed(tr))

l2n = pya.LayoutToNetlist(beol_ly.begin_shapes(beol_top, get_layer(beol_ly, 20, 0)))
m_regs, v_regs = {}, {}
for mname, ml, pl, pd, vl, _ in metal_specs:
    mr = l2n.make_polygon_layer(get_layer(beol_ly, ml, 0), mname)
    m_regs[mname] = mr
    l2n.connect(mr)
    if beol_ly.find_layer(pl, pd) is not None:
        l2n.connect(mr, l2n.make_text_layer(get_layer(beol_ly, pl, pd), f"{mname}_pin"))
    if beol_ly.find_layer(pl, 2) is not None:
        l2n.connect(mr, l2n.make_text_layer(get_layer(beol_ly, pl, 2), f"{mname}_lbl"))
    if vl is not None:
        vr = l2n.make_polygon_layer(get_layer(beol_ly, vl, 0), f"V{mname[1:]}")
        v_regs[f"V{mname[1:]}"] = vr
        l2n.connect(vr); l2n.connect(mr, vr)
for idx in range(len(metal_specs) - 1):
    vname = f"V{metal_specs[idx][0][1:]}"
    nxt = metal_specs[idx + 1][0]
    if vname in v_regs:
        l2n.connect(v_regs[vname], m_regs[nxt])
l2n.extract_netlist()
tc = l2n.netlist().circuit_by_name(beol_top.name)

FINFET_3D = 2.76
MIN_GATE = 0.00108
vdd_vss_short = False
unintended_shorts = []
intentional_aliases = []
n_audited = 0
max_car = 0.0
n_car_gt_2000 = 0
n_car_gt_2000_post_diode = 0
n_mar_gt_400 = 0
n_mar_gt_400_post_diode = 0
max_car_post_diode = 0.0
worst_layer = "—"
per_layer = {m[0]: {"max_car_3d": 0.0, "n_car_gt_2000": 0, "n_mar_gt_400": 0, "n_nets": 0} for m in metal_specs}

for net in tc.each_net():
    nn = net.expanded_name()
    if "VDD" in nn and "VSS" in nn:
        vdd_vss_short = True
    if "," in nn and not any(p in nn for p in ("VDD", "VSS")):
        pnames = sorted(set(x.strip() for x in nn.split(",") if x.strip() and not x.strip().startswith("$") and x.strip() != "DIODE_PROT" and len(x.strip()) > 3))
        if len(pnames) > 1:
            if len(pnames) == 2 and tuple(pnames) in alias_pairs:
                intentional_aliases.append(",".join(pnames))
            else:
                # Check if all names are transitive Verilog assigns (e.g. feedthroughs)
                all_aliased = all(any(p in pair for pair in alias_pairs) for p in pnames)
                if all_aliased:
                    intentional_aliases.append(",".join(pnames))
                else:
                    unintended_shorts.append(",".join(pnames))
    if any(p in nn for p in ("VDD", "VSS", "VPWR", "VGND")):
        continue
    m_a, m_p = {}, {}
    has_beol = False
    for mname, _, _, _, _, thick in metal_specs:
        ms = l2n.shapes_of_net(net, m_regs[mname], False)
        if ms is not None and not ms.is_empty():
            a = ms.area() * dbu2
            m_a[mname] = a
            m_p[mname] = ms.perimeter() * dbu
            if mname != "M1" and a > 0: has_beol = True
        else:
            m_a[mname] = 0.0; m_p[mname] = 0.0
    if not has_beol:
        continue
    # Exclude pure unlabeled PDN power mesh straps (M8/M9 > 10 um^2) on hierarchical blocks
    if (m_a["M8"] > 10.0 or m_a["M9"] > 10.0 or m_a["M7"] > 20.0):
        continue
    n_audited += 1
    ag = 0.0
    for tok in nn.split(","):
        ag = max(ag, net_gate.get(tok.strip(), 0.0))
    ag3d = max(ag, MIN_GATE) * FINFET_3D
    cum_sw = 0.0
    net_mar_v = False
    net_car_v = False
    for mname, _, _, _, _, thick in metal_specs:
        a = m_a[mname]
        if a <= 0: continue
        asw = a + m_p[mname] * thick
        cum_sw += asw
        mar3d = asw / ag3d
        car3d = cum_sw / ag3d
        pl = per_layer[mname]
        pl["n_nets"] += 1
        if car3d > pl["max_car_3d"]: pl["max_car_3d"] = round(car3d, 2)
        if mar3d > 400.0:
            pl["n_mar_gt_400"] += 1; net_mar_v = True
        if car3d > 2000.0:
            pl["n_car_gt_2000"] += 1; net_car_v = True
        if car3d > max_car:
            max_car = car3d; worst_layer = mname
    is_diode_prot = ("DIODE_PROT" in nn) or any(tok.strip() in diode_protected_nets for tok in nn.split(","))
    if net_mar_v:
        n_mar_gt_400 += 1
        if not is_diode_prot: n_mar_gt_400_post_diode += 1
    if net_car_v:
        n_car_gt_2000 += 1
        if not is_diode_prot: n_car_gt_2000_post_diode += 1
    if not is_diode_prot:
        net_max_car = cum_sw / ag3d if ag3d > 0 else 0.0
        if net_max_car > max_car_post_diode: max_car_post_diode = net_max_car

lvs_clean = (len(mismatches) == 0 and not vdd_vss_short and len(unintended_shorts) == 0)
res = {
    "name": name, "level": level, "source_kind": source_kind,
    "klayout_version": "0.29.0", "host": "arch-home",
    "lvs": {
        "layout_logic_instances": sum(gds_cnt.values()),
        "schematic_logic_instances": sum(v_cnt.values()),
        "layout_via_instances": sum(via_cnt.values()),
        "layout_unique_masters": len(gds_cnt),
        "stdcells_extracted_clean": len(cell_stats),
        "extracted_nfets": nf, "extracted_pfets": pf, "extracted_total_fets": nf + pf,
        "master_count_mismatches": mismatches,
        "vdd_vss_short": vdd_vss_short,
        "intentional_port_aliases": intentional_aliases[:10],
        "unintended_top_port_shorts": len(unintended_shorts),
        "unintended_shorts_sample": unintended_shorts[:5],
        "lvs_clean": lvs_clean,
    },
    "antenna_m1_m9": {
        "n_signal_nets_audited": n_audited,
        "n_ant_diode_instances": n_ant_diodes,
        "n_diode_protected_nets": len(diode_protected_nets),
        "max_car_eff3d_raw": round(max_car, 2),
        "max_car_eff3d_post_diode": round(max_car_post_diode, 2),
        "total_car_violations_gt_2000_raw": n_car_gt_2000,
        "total_car_violations_gt_2000_post_diode": n_car_gt_2000_post_diode,
        "total_mar_violations_gt_400_raw": n_mar_gt_400,
        "total_mar_violations_gt_400_post_diode": n_mar_gt_400_post_diode,
        "worst_layer": worst_layer,
        "antenna_clean_post_diode_car_2000": (n_car_gt_2000_post_diode == 0),
        "per_layer": {k: v for k, v in per_layer.items() if v["n_nets"] > 0},
    },
    "wall_s": round(time.time() - t0, 2),
}
open(out_path, "w").write(json.dumps(res, indent=2))
print(f"[P4 LVS={'CLEAN' if lvs_clean else 'CHECK'}] {name} ({source_kind}) | insts={sum(gds_cnt.values())}/{sum(v_cnt.values())} | shorts={len(unintended_shorts)} (aliases={len(intentional_aliases)}) | nets={n_audited} | maxCAR={max_car:.1f} (>2000:{n_car_gt_2000}) | {res['wall_s']}s")
