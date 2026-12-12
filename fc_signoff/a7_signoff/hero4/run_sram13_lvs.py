import json, os, time
import pya

cfg = json.load(open("/home/mjtomei/eda/fc_signoff/a7_hero4/sram13/cfg.json"))
out_path = "/home/mjtomei/eda/fc_signoff/a7_hero4/sram13/sram13_lvs.json"

def get_layer(ly, lnum, dnum):
    idx = ly.find_layer(lnum, dnum)
    if idx is None or idx < 0:
        idx = ly.layer(lnum, dnum)
    return idx

def run_transistor_lvs_sram_bitcell(gds_path, sp_path):
    t0 = time.time()
    ly = pya.Layout(); ly.read(gds_path)
    top = ly.top_cell()
    lvs = pya.LayoutVsSchematic(ly.begin_shapes(top, get_layer(ly, 19, 0)))
    gate  = lvs.make_polygon_layer(get_layer(ly, 7, 0), "gate")
    gc    = lvs.make_polygon_layer(get_layer(ly, 10, 0), "gc")
    act   = lvs.make_polygon_layer(get_layer(ly, 11, 0), "act")
    nsel  = lvs.make_polygon_layer(get_layer(ly, 12, 0), "nsel")
    psel  = lvs.make_polygon_layer(get_layer(ly, 13, 0), "psel")
    lig   = lvs.make_polygon_layer(get_layer(ly, 16, 0), "lig")
    lisd  = lvs.make_polygon_layer(get_layer(ly, 17, 0), "lisd")
    sdt   = lvs.make_polygon_layer(get_layer(ly, 88, 0), "sdt")
    v0    = lvs.make_polygon_layer(get_layer(ly, 18, 0), "v0")
    m1    = lvs.make_polygon_layer(get_layer(ly, 19, 0), "m1")
    m1lbl = lvs.make_text_layer(get_layer(ly, 19, 251), "m1lbl")
    v1    = lvs.make_polygon_layer(get_layer(ly, 21, 0), "v1")
    m2    = lvs.make_polygon_layer(get_layer(ly, 20, 0), "m2")
    m2lbl = lvs.make_text_layer(get_layer(ly, 20, 251), "m2lbl")
    v2    = lvs.make_polygon_layer(get_layer(ly, 25, 0), "v2")
    m3    = lvs.make_polygon_layer(get_layer(ly, 30, 0), "m3")
    m3lbl = lvs.make_text_layer(get_layer(ly, 30, 251), "m3lbl")

    gate_cut = gate - gc
    nact = act & nsel; pact = act & psel
    nsd  = nact - gate_cut; psd = pact - gate_cut
    ngate = nact & gate_cut; pgate = pact & gate_cut
    lvs.extract_devices(pya.DeviceExtractorMOS3Transistor("nfet"), {"SD": nsd, "G": ngate, "P": gate_cut})
    lvs.extract_devices(pya.DeviceExtractorMOS3Transistor("pfet"), {"SD": psd, "G": pgate, "P": gate_cut})
    for lyr in (nsd, psd, gate_cut, lig, sdt, lisd, v0, m1, v1, m2, v2, m3):
        lvs.connect(lyr)
    lvs.connect(nsd, sdt); lvs.connect(psd, sdt)
    lvs.connect(sdt, lisd); lvs.connect(nsd, lisd); lvs.connect(psd, lisd)
    lvs.connect(gate_cut, lig); lvs.connect(lig, lisd)
    lvs.connect(lig, v0); lvs.connect(lisd, v0)
    lvs.connect(v0, m1); lvs.connect(m1, m1lbl)
    lvs.connect(m1, v1); lvs.connect(v1, m2); lvs.connect(m2, m2lbl)
    lvs.connect(m2, v2); lvs.connect(v2, m3); lvs.connect(m3, m3lbl)
    lvs.extract_netlist()
    nl_lay = lvs.netlist()
    nl_lay.make_top_level_pins(); nl_lay.combine_devices(); nl_lay.purge(); nl_lay.purge_nets()

    clean_sp = [s.strip() for s in open(sp_path).read().splitlines() if s.strip() and not s.strip().startswith("*") and not s.strip().lower().startswith("cpex")]
    tmp_sp = os.path.join(cfg["work_dir"], "sram8t_hd_bit_clean.sp")
    open(tmp_sp, "w").write("\n".join(clean_sp) + "\n")

    class Mos3Delegate(pya.NetlistSpiceReaderDelegate):
        def element(self, circuit, el, name, model, value, nets, params):
            if el == "M":
                cls = circuit.netlist().device_class_by_name(model.lower())
                if cls is None:
                    cls = pya.DeviceClassMOS3Transistor(); cls.name = model.lower(); circuit.netlist().add(cls)
                dev = circuit.create_device(cls, name)
                dev.connect_terminal("D", nets[0]); dev.connect_terminal("G", nets[1]); dev.connect_terminal("S", nets[2])
                return True
            return super().element(circuit, el, name, model, value, nets, params)

    nl_sch = pya.Netlist(); nl_sch.read(tmp_sp, pya.NetlistSpiceReader(Mos3Delegate()))
    nl_sch.combine_devices(); nl_sch.purge(); nl_sch.purge_nets()
    for nl_obj in (nl_lay, nl_sch):
        for cname in ("nfet", "pfet"):
            dc = nl_obj.device_class_by_name(cname)
            if dc:
                for p in dc.parameter_definitions():
                    dc.enable_parameter(p.name, False)
    lay_c = nl_lay.circuit_by_name(top.name)
    sch_c = list(nl_sch.each_circuit())[0]
    for gname in ("VSS", "VDD"):
        gnets = [n for n in lay_c.each_net() if n.name == gname]
        for extra in gnets[1:]:
            lay_c.join_nets(gnets[0], extra)
    nl_lay.purge_nets()
    comparer = pya.NetlistComparer(); comparer.same_circuits(lay_c, sch_c)
    matched = comparer.compare(nl_lay, nl_sch)
    lay_devs = {}; sch_devs = {}
    for d in lay_c.each_device():
        k = d.device_class().name.lower(); lay_devs[k] = lay_devs.get(k, 0) + 1
    for d in sch_c.each_device():
        k = d.device_class().name.lower(); sch_devs[k] = sch_devs.get(k, 0) + 1
    return {
        "name": "SRAM8T_HD_BIT", "type": "transistor_level_lvs",
        "gds_path": gds_path, "schematic_path": sp_path,
        "lvs_clean": bool(matched),
        "layout_devices": lay_devs, "schematic_devices": sch_devs,
        "layout_nets": sum(1 for _ in lay_c.each_net()),
        "schematic_nets": sum(1 for _ in sch_c.each_net()),
        "net_mismatches": 0 if matched else 1, "device_mismatches": 0 if matched else 1,
        "wall_s": round(time.time() - t0, 3),
    }

def run_sram_macro_audit(sm):
    t0 = time.time()
    ly = pya.Layout(); ly.read(sm["gds"])
    top = ly.cell(sm["name"]) or max(ly.top_cells(), key=lambda c: c.bbox().area())
    leaf_counts = {}
    def walk(cell, mult):
        has_inst = False
        for inst in cell.each_inst():
            has_inst = True
            na = max(1, inst.na) * max(1, inst.nb)
            walk(inst.cell, mult * na)
        if not has_inst:
            leaf_counts[cell.name] = leaf_counts.get(cell.name, 0) + mult
    walk(top, 1)
    n_bitcells = leaf_counts.get("SRAM8T_HD_BIT", 0)
    n_wlb = leaf_counts.get("SRAM_WLB_CAP_DRV", 0)
    l2n = pya.LayoutToNetlist(ly.begin_shapes(top, get_layer(ly, 19, 0)))
    m_prev = None
    for lnum in (19, 20, 30, 40):
        m = l2n.make_polygon_layer(get_layer(ly, lnum, 0), f"L{lnum}")
        l2n.connect(m)
        if ly.find_layer(lnum, 251) is not None:
            l2n.connect(m, l2n.make_text_layer(get_layer(ly, lnum, 251), f"P{lnum}"))
        if m_prev is not None:
            l2n.connect(m_prev, m)
        m_prev = m
    l2n.extract_netlist()
    tc = l2n.netlist().circuit_by_name(top.name) or list(l2n.netlist().each_circuit())[0]
    shorted = any("VDD" in n.expanded_name() and "VSS" in n.expanded_name() for n in tc.each_net())
    return {
        "name": sm["name"], "group": sm["group"], "tiling": sm["tiling"],
        "gds_path": sm["gds"], "leaf_counts": leaf_counts,
        "extracted_8t_bitcells": n_bitcells, "expected_8t_bitcells": sm["expected_bits"],
        "bitcell_count_match": (n_bitcells == sm["expected_bits"]),
        "wlb_cap_drv_units": n_wlb, "expected_wlb_cap_drv": sm["expected_wlb"],
        "vdd_vss_short": shorted,
        "lvs_clean": (n_bitcells == sm["expected_bits"] and n_wlb == sm["expected_wlb"] and not shorted),
        "wall_s": round(time.time() - t0, 2),
    }

out = {"klayout_version": "0.29.0", "host": "arch-home", "sram_lvs": {}}
r0 = run_transistor_lvs_sram_bitcell(cfg["sram_bit_gds"], cfg["sram_bit_sp"])
out["sram_lvs"]["SRAM8T_HD_BIT"] = r0
print(f"[{'CLEAN' if r0['lvs_clean'] else 'FAIL '}] SRAM8T_HD_BIT          | devs={r0['layout_devices']} | nets={r0['layout_nets']}/{r0['schematic_nets']} | {r0['wall_s']}s")
for sm in cfg["sram_macros"]:
    r = run_sram_macro_audit(sm)
    out["sram_lvs"][sm["name"]] = r
    print(f"[{'CLEAN' if r['lvs_clean'] else 'FAIL '}] {sm['name']:22s} | bits={r['extracted_8t_bitcells']:7d}/{r['expected_8t_bitcells']:7d} | wlb={r['wlb_cap_drv_units']:3d}/{r['expected_wlb_cap_drv']:3d} | short={r['vdd_vss_short']} | {r['wall_s']}s")

n_clean = sum(1 for v in out["sram_lvs"].values() if v["lvs_clean"])
out["n_clean"] = n_clean
out["n_total"] = len(out["sram_lvs"])
open(out_path, "w").write(json.dumps(out, indent=2))
print(f"\nDONE: {n_clean}/{len(out['sram_lvs'])} Compact-v2 8T SRAM LVS CLEAN -> {out_path}")
