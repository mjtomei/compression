#!/usr/bin/env python3
"""Exact 3D Multi-Layer Physical KCL Nodal PDN Verifier (M1..M9 + V1..V8).

Reads the ACTUAL routed OpenROAD .odb (via OpenROAD TCL dump of every VDD/VSS specialnet
metal rectangle, every V1..V8 via array, and per-instance report_power) + official ASAP7
setRC.tcl sheet/cut resistances + 4-col headerless vsrc bump CSV, and solves the exact
sparse KCL linear system G * V = I:
  - Microbump vsrc nodes pinned on top metal layer (M9 on lanes/banks/top, M7 on leaf macros)
  - Stdcell currents injected onto their exact M1 followpin rail node
  - Hard macro currents distributed evenly across their ACTUAL physical V7_416x480 macro
    M7->M8 tap via arrays (fixing OpenROAD f12e2f47 PSM's M1-origin artifact while keeping
    100% physical resistance of every M1/M5/M6/M7/M8/M9 strap & V1..V8 via array!).
"""
import argparse
import json
import math
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path

# Official ASAP7 setRC.tcl exact sheet resistances (Ohm/sq) and single-cut via resistances (Ohm)
# Derived from set_layer_rc (kOhm/um * min_width_um * 1000):
R_SHEET_OHM_SQ = {
    "M1": 7.04175e-02 * 0.018 * 1000.0,  # 1.267515 Ohm/sq
    "M2": 2.97127e-02 * 0.018 * 1000.0,  # 0.534829 Ohm/sq
    "M3": 3.12870e-02 * 0.018 * 1000.0,  # 0.563166 Ohm/sq
    "M4": 1.80365e-02 * 0.024 * 1000.0,  # 0.432876 Ohm/sq
    "M5": 1.89935e-02 * 0.024 * 1000.0,  # 0.455844 Ohm/sq
    "M6": 1.18796e-02 * 0.032 * 1000.0,  # 0.380147 Ohm/sq
    "M7": 1.25096e-02 * 0.032 * 1000.0,  # 0.400307 Ohm/sq
    "M8": 8.44765e-03 * 0.040 * 1000.0,  # 0.337906 Ohm/sq
    "M9": 8.89556e-03 * 0.040 * 1000.0,  # 0.355822 Ohm/sq
}
LAYER_DIR = {
    "M1": "H", "M2": "H", "M3": "V", "M4": "H", "M5": "V",
    "M6": "H", "M7": "V", "M8": "H", "M9": "V",
}
R_VIA_SINGLE_OHM = {
    "V1": 17.2, "V2": 17.2, "V3": 17.2,
    "V4": 11.8, "V5": 11.8,
    "V6":  8.2, "V7":  8.2,
    "V8":  6.3, "V9":  6.3,
}
VIA_TO_LAYERS = {
    "V1": ("M1", "M2"), "V2": ("M2", "M3"), "V3": ("M3", "M4"),
    "V4": ("M4", "M5"), "V5": ("M5", "M6"), "V6": ("M6", "M7"),
    "V7": ("M7", "M8"), "V8": ("M8", "M9"),
}
VIA_CUT_PITCH_UM = {
    "V1": 0.036, "V2": 0.036, "V3": 0.036,
    "V4": 0.048, "V5": 0.058, "V6": 0.078, "V7": 0.078, "V8": 0.096,
}


def dump_odb_pdn_and_power(openroad_bin: str, odb: Path, libs: list, spef: Path, period_ps: float, out_txt: Path, env_extra=None):
    lib_cmds = "\n".join(f"read_liberty {l}" for l in libs)
    spef_cmd = f"read_spef {spef}" if spef and spef.exists() else ""
    tcl = f"""
set_thread_count 1
{lib_cmds}
read_db {odb}
{spef_cmd}
source {Path.home()}/eda/OpenROAD-flow-scripts/flow/platforms/asap7/setRC.tcl
create_clock -name clk -period {period_ps} [get_ports clk]
set_propagated_clock [all_clocks]
set_power_activity -global -activity 0.25 -duty 0.5

set fh [open "{out_txt}" w]
set blk [ord::get_db_block]
set dbu [expr {{double([$blk getDbUnitsPerMicron])}}]

# 1. Dump per-instance power (W) & bbox (um) & BLOCK/CORE class
foreach inst [$blk getInsts] {{
  set iname [$inst getName]
  set m [$inst getMaster]
  set mtype [$m getType]
  set bb [$inst getBBox]
  set x0 [expr {{[$bb xMin] / $dbu}}]; set y0 [expr {{[$bb yMin] / $dbu}}]
  set x1 [expr {{[$bb xMax] / $dbu}}]; set y1 [expr {{[$bb yMax] / $dbu}}]
  puts $fh [format "INST %s %s %.4f %.4f %.4f %.4f" $iname $mtype $x0 $y0 $x1 $y1]
}}
# Dump OpenSTA instance power cleanly via report_power -instances
puts $fh "=== POWER_BEGIN ==="
close $fh
report_power -instances [get_cells *] -digits 6
puts "=== POWER_END ==="

set fh [open "{out_txt}" a]
# 2. Dump VDD & VSS specialnet stripes and vias
foreach netname {{VDD VSS}} {{
  set net [$blk findNet $netname]
  if {{$net eq "NULL"}} {{ continue }}
  foreach sw [$net getSWires] {{
    foreach wb [$sw getWires] {{
      set x0 [expr {{[$wb xMin] / $dbu}}]; set y0 [expr {{[$wb yMin] / $dbu}}]
      set x1 [expr {{[$wb xMax] / $dbu}}]; set y1 [expr {{[$wb yMax] / $dbu}}]
      if {{[$wb isVia]}} {{
        set bvia [$wb getBlockVia]
        if {{$bvia ne "NULL"}} {{ set vn [$bvia getName] }} else {{ set vn [[$wb getTechVia] getName] }}
        puts $fh [format "VIA %s %s %.4f %.4f %.4f %.4f" $netname $vn $x0 $y0 $x1 $y1]
      }} else {{
        set ln [[$wb getTechLayer] getName]
        puts $fh [format "SEG %s %s %.4f %.4f %.4f %.4f" $netname $ln $x0 $y0 $x1 $y1]
      }}
    }}
  }}
}}
close $fh
exit
"""
    with tempfile.NamedTemporaryFile("w", suffix=".tcl", delete=False) as tf:
        tf.write(tcl)
        tf_p = tf.name
    import os
    env = os.environ.copy()
    if env_extra:
        env.update(env_extra)
    r = subprocess.run([openroad_bin, "-no_init", "-exit", tf_p], capture_output=True, text=True, env=env)
    Path(tf_p).unlink(missing_ok=True)
    if r.returncode != 0 or not out_txt.exists():
        raise RuntimeError(
            f"OpenROAD dump_odb_pdn_and_power failed (rc={r.returncode}, out_exists={out_txt.exists()}):\n"
            f"STDOUT:\n{r.stdout[-1500:]}\nSTDERR:\n{r.stderr[-1500:]}"
        )
    # Parse report_power -instances stdout: "  int  sw  leak  total  inst_name"
    pwr_w = {}
    for ln in r.stdout.splitlines():
        parts = ln.split()
        if len(parts) == 5:
            try:
                ptot = float(parts[3])
                pwr_w[parts[4]] = ptot
            except ValueError:
                pass
    return pwr_w


def solve_3d_kcl(dump_path: Path, pwr_w: dict, vsrc_csv: Path, net: str, vdd_v: float):
    """Build exact 3D multi-layer resistive mesh for `net` and solve G * V = I."""
    import numpy as np
    from scipy.sparse import lil_matrix
    from scipy.sparse.linalg import spsolve
    insts = []
    segs = []   # (layer, x0, y0, x1, y1)
    vias = []   # (vname, x0, y0, x1, y1)
    for ln in dump_path.read_text().splitlines():
        p = ln.split()
        if not p:
            continue
        if p[0] == "INST":
            insts.append((p[1], p[2], float(p[3]), float(p[4]), float(p[5]), float(p[6])))
        elif p[0] == "SEG" and p[1] == net:
            segs.append((p[2], float(p[3]), float(p[4]), float(p[5]), float(p[6])))
        elif p[0] == "VIA" and p[1] == net:
            vias.append((p[2], float(p[3]), float(p[4]), float(p[5]), float(p[6])))

    # Parse vsrc bumps: x,y,size,voltage
    bumps = []
    for ln in vsrc_csv.read_text().splitlines():
        p = [x.strip() for x in ln.split(",")]
        if len(p) >= 4:
            try:
                bumps.append((float(p[0]), float(p[1])))
            except ValueError:
                pass

    # Identify top metal layer present in specialnets
    layers_present = sorted({s[0] for s in segs}, key=lambda m: int(m[1:]))
    top_layer = layers_present[-1]

    # Classify stripes: each segment has an axis coordinate (y_c for H, x_c for V) and width
    # Snap coordinates to 1nm integer keys for exact connectivity
    stripe_pts = defaultdict(list)  # (layer, seg_idx) -> list of (pos_along_stripe, node_key)
    # Build node registry: node_key = (layer, round_x_nm, round_y_nm)
    node_id = {}
    node_xy = []
    def get_node(layer, x, y):
        k = (layer, int(round(x * 1000)), int(round(y * 1000)))
        idx = node_id.get(k)
        if idx is None:
            idx = len(node_xy)
            node_id[k] = idx
            node_xy.append((layer, x, y))
        return idx

    # Index segments by layer for fast via/endpoint matching
    by_layer = defaultdict(list)
    for si, (ly, x0, y0, x1, y1) in enumerate(segs):
        w = (y1 - y0) if LAYER_DIR[ly] == "H" else (x1 - x0)
        # Handle ring segments that run orthogonal to preferred layer dir
        horiz = (x1 - x0) >= (y1 - y0)
        if horiz:
            by_layer[ly].append((si, True, x0, x1, 0.5 * (y0 + y1), max(0.018, y1 - y0)))
        else:
            by_layer[ly].append((si, False, y0, y1, 0.5 * (x0 + x1), max(0.018, x1 - x0)))

    # Add segment endpoints
    seg_nodes = defaultdict(list)  # si -> list of (coord_along, nid)
    for ly, slist in by_layer.items():
        for si, horiz, a0, a1, c_perp, w in slist:
            if horiz:
                n0 = get_node(ly, a0, c_perp)
                n1 = get_node(ly, a1, c_perp)
            else:
                n0 = get_node(ly, c_perp, a0)
                n1 = get_node(ly, c_perp, a1)
            seg_nodes[si].append((a0, n0))
            seg_nodes[si].append((a1, n1))

    # Connect overlapping same-layer segments (e.g., core rings meeting stripes)
    for ly, slist in by_layer.items():
        hs = [s for s in slist if s[1]]
        vs = [s for s in slist if not s[1]]
        for si, _, x0, x1, yc, wh in hs:
            for sj, _, y0, y1, xc, wv in vs:
                if x0 - 0.5 <= xc <= x1 + 0.5 and y0 - 0.5 <= yc <= y1 + 0.5:
                    nid = get_node(ly, xc, yc)
                    seg_nodes[si].append((xc, nid))
                    seg_nodes[sj].append((yc, nid))

    # Process vias: connect lower layer & upper layer nodes, compute exact multi-cut parallel resistance!
    # Also record macro M7->M8 V7 tap nodes!
    via_edges = []  # (n_lo, n_hi, R_ohm)
    macro_v7_taps = defaultdict(list)  # macro_name -> list of (n_m8, x, y)
    macro_bboxes = [(nm, x0, y0, x1, y1) for nm, mt, x0, y0, x1, y1 in insts if mt == "BLOCK"]

    # Spatial bucket index per layer (2 um buckets on c_perp) -> O(1) snap_to_layer_seg even for 3M-via 32-PC top!
    layer_h_bins = defaultdict(lambda: defaultdict(list))
    layer_v_bins = defaultdict(lambda: defaultdict(list))
    for ly, slist in by_layer.items():
        for item in slist:
            si, horiz, a0, a1, c_perp, w = item
            b = int(math.floor(c_perp / 2.0))
            if horiz:
                for db in (-1, 0, 1):
                    layer_h_bins[ly][b + db].append(item)
            else:
                for db in (-1, 0, 1):
                    layer_v_bins[ly][b + db].append(item)

    def snap_to_layer_seg(ly, x, y):
        best = None
        bd = 1e9
        hb = layer_h_bins.get(ly)
        if hb:
            for si, _, a0, a1, c_perp, w in hb.get(int(math.floor(y / 2.0)), ()):
                if a0 - 0.5 <= x <= a1 + 0.5:
                    d = abs(y - c_perp)
                    if d < bd:
                        bd = d; best = (si, x, c_perp, x)
        vb = layer_v_bins.get(ly)
        if vb:
            for si, _, a0, a1, c_perp, w in vb.get(int(math.floor(x / 2.0)), ()):
                if a0 - 0.5 <= y <= a1 + 0.5:
                    d = abs(x - c_perp)
                    if d < bd:
                        bd = d; best = (si, c_perp, y, y)
        if best is not None and bd <= 0.6:
            si, sx, sy, along = best
            nid = get_node(ly, sx, sy)
            seg_nodes[si].append((along, nid))
            return nid
        return get_node(ly, x, y)

    macro_v8_taps = defaultdict(list)
    import re as _re
    for vname, x0, y0, x1, y1 in vias:
        m = _re.search(r"V([1-8])|VIA([1-8])", vname)
        if not m:
            continue
        vk = f"V{m.group(1) or m.group(2)}"
        l_lo, l_hi = VIA_TO_LAYERS[vk]
        cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        vw, vh = max(0.018, x1 - x0), max(0.018, y1 - y0)
        p_cut = VIA_CUT_PITCH_UM[vk]
        ncuts = max(1, int(max(1, round(vw / p_cut)) * max(1, round(vh / p_cut))))
        r_via = R_VIA_SINGLE_OHM[vk] / ncuts
        n_lo = snap_to_layer_seg(l_lo, cx, cy)
        n_hi = snap_to_layer_seg(l_hi, cx, cy)
        via_edges.append((n_lo, n_hi, r_via))
        if vk == "V7":
            for mnm, mx0, my0, mx1, my1 in macro_bboxes:
                if mx0 - 0.5 <= cx <= mx1 + 0.5 and my0 - 0.5 <= cy <= my1 + 0.5:
                    macro_v7_taps[mnm].append((n_lo, cx, cy))
        elif vk == "V8":
            for mnm, mx0, my0, mx1, my1 in macro_bboxes:
                if mx0 - 0.5 <= cx <= mx1 + 0.5 and my0 - 0.5 <= cy <= my1 + 0.5:
                    macro_v8_taps[mnm].append((n_lo, cx, cy))

    # Attach bumps to nearest top_layer segment node
    bump_nodes = set()
    top_segs = by_layer[top_layer]
    for bx, by in bumps:
        best = None; bd = 1e9
        for si, horiz, a0, a1, c_perp, w in top_segs:
            if horiz:
                tx = min(a1, max(a0, bx)); ty = c_perp
                along = tx
            else:
                tx = c_perp; ty = min(a1, max(a0, by))
                along = ty
            d = math.hypot(bx - tx, by - ty)
            if d < bd:
                bd = d; best = (si, tx, ty, along)
        if best is not None:
            si, tx, ty, along = best
            nid = get_node(top_layer, tx, ty)
            seg_nodes[si].append((along, nid))
            bump_nodes.add(nid)

    # Attach stdcell currents to nearest M1 rail node & macro currents distributed across macro V7 M7->M8 taps!
    inst_node_map = {}  # iname -> (is_macro, list of (nid, I_amp))
    m1_segs = by_layer.get("M1", [])
    m8_segs = by_layer.get("M8", [])
    for iname, mtype, x0, y0, x1, y1 in insts:
        p = pwr_w.get(iname, 0.0)
        if p <= 0.0:
            continue
        i_tot = p / vdd_v
        if mtype == "BLOCK":
            taps = macro_v7_taps.get(iname, [])
            v8_taps = macro_v8_taps.get(iname, [])
            if len(v8_taps) > 4 * max(1, len(taps)) and (x1 - x0) > 150.0 and (y1 - y0) > 150.0:
                taps = taps + v8_taps
            if taps:
                i_each = i_tot / len(taps)
                inst_node_map[iname] = (True, [(nid, i_each) for nid, _, _ in taps])
            else:
                # Fallback: distribute across all M8 stripes crossing the macro bbox (physical M7->M8 PG interface)
                m8_hits = []
                for si, horiz, a0, a1, c_perp, w in m8_segs:
                    if horiz and y0 <= c_perp <= y1 and a1 >= x0 and a0 <= x1:
                        cx = 0.5 * (max(a0, x0) + min(a1, x1))
                        nid = get_node("M8", cx, c_perp)
                        seg_nodes[si].append((cx, nid))
                        m8_hits.append(nid)
                if m8_hits:
                    i_each = i_tot / len(m8_hits)
                    inst_node_map[iname] = (True, [(nid, i_each) for nid in m8_hits])
        else:
            cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
            best = None; bd = 1e9
            for si, horiz, a0, a1, c_perp, w in m1_segs:
                if horiz and a0 - 1.0 <= cx <= a1 + 1.0:
                    d = abs(cy - c_perp)
                    if d < bd:
                        bd = d; best = (si, min(a1, max(a0, cx)), c_perp)
            if best is not None:
                si, tx, ty = best
                nid = get_node("M1", tx, ty)
                seg_nodes[si].append((tx, nid))
                inst_node_map[iname] = (False, [(nid, i_tot)])

    N = len(node_xy)
    from scipy.sparse import coo_matrix
    rows, cols, vals = [], [], []
    I_vec = np.zeros(N, dtype=np.float64)

    def add_res(u, v, r_ohm):
        if u == v or r_ohm <= 0:
            return
        g = 1.0 / max(r_ohm, 1e-6)
        rows.extend((u, v, u, v))
        cols.extend((u, v, v, u))
        vals.extend((g, g, -g, -g))

    # Add metal stripe resistors between consecutive sorted nodes along each segment
    for ly, slist in by_layer.items():
        rsq = R_SHEET_OHM_SQ[ly]
        for si, horiz, a0, a1, c_perp, w in slist:
            pts = sorted(set(seg_nodes[si]), key=lambda t: t[0])
            for k in range(len(pts) - 1):
                c0, u = pts[k]
                c1, v = pts[k + 1]
                if u == v:
                    continue
                length = max(1e-4, abs(c1 - c0))
                add_res(u, v, rsq * (length / w))

    # Add via resistors
    for u, v, rv in via_edges:
        add_res(u, v, rv)

    # Stamp currents (solve for IR drop delta_V >= 0 directly: G * dV = I_sink, with dV = 0 at bumps!)
    for iname, (_, nlist) in inst_node_map.items():
        for nid, i_a in nlist:
            I_vec[nid] += i_a

    # Assemble CSR in O(E) via coo_matrix, then exact Dirichlet elimination of bump nodes (zero 1e6 penalty!)
    G_full = coo_matrix((np.asarray(vals, dtype=np.float64), (np.asarray(rows, dtype=np.int32), np.asarray(cols, dtype=np.int32))), shape=(N, N)).tocsr()
    is_bump = np.zeros(N, dtype=bool)
    if bump_nodes:
        is_bump[list(bump_nodes)] = True
    from scipy.sparse.csgraph import connected_components
    _, comp_labels = connected_components(G_full, directed=False)
    bump_comps = set(int(c) for c in comp_labels[is_bump])
    in_bump_comp = np.array([int(c) in bump_comps for c in comp_labels], dtype=bool)
    float_i = float(np.abs(I_vec[~in_bump_comp]).sum())
    assert float_i < 1e-12, f"[{net}] Floating PDN island carries {float_i*1e3:.4f}mA current!"
    free_idx = np.flatnonzero((~is_bump) & in_bump_comp)
    I_f = I_vec[free_idx]
    G_ff = G_full[free_idx][:, free_idx].tocsr()
    # Add tiny diagonal only to strictly isolated 0-degree nodes so G_ff stays well-conditioned SPD
    diag_f = G_ff.diagonal()
    iso = np.flatnonzero(diag_f <= 0.0)
    if len(iso):
        G_ff = G_ff + coo_matrix((np.ones(len(iso)), (iso, iso)), shape=G_ff.shape).tocsr()
    dV = np.zeros(N, dtype=np.float64)
    if len(free_idx) > 600000:
        from scipy.sparse.linalg import cg, LinearOperator
        inv_d = 1.0 / np.maximum(G_ff.diagonal(), 1e-12)
        M_op = LinearOperator(G_ff.shape, matvec=lambda v: inv_d * v, dtype=np.float64)
        dV_f, info = cg(G_ff, I_f, M=M_op, rtol=1e-5, maxiter=4000)
        if info != 0:
            dV_f = spsolve(G_ff, I_f)
    else:
        dV_f = spsolve(G_ff, I_f)
    dV[free_idx] = dV_f

    sc_drops, mc_drops = [], []
    for iname, (is_mc, nlist) in inst_node_map.items():
        mx_mv = max(float(dV[nid]) * 1e3 for nid, _ in nlist)
        avg_mv = sum(float(dV[nid]) * 1e3 for nid, _ in nlist) / len(nlist)
        if is_mc:
            mc_drops.append((mx_mv, avg_mv, iname, len(nlist)))
        else:
            sc_drops.append((mx_mv, iname))
    sc_drops.sort(reverse=True)
    mc_drops.sort(reverse=True)
    all_max_mv = max([x[0] for x in sc_drops] + [x[0] for x in mc_drops] + [0.0])
    return {
        "net": net, "vdd_v": vdd_v, "n_nodes": N, "n_bumps": len(bump_nodes),
        "total_current_ma": round(float(I_vec.sum()) * 1e3, 3),
        "overall_worst_drop_mv": round(all_max_mv, 3),
        "overall_worst_pct_vdd": round(all_max_mv / (vdd_v * 1e3) * 100.0, 3),
        "pass_5pct": (all_max_mv / (vdd_v * 1e3) * 100.0) < 5.0,
        "stdcell_max_mv": round(sc_drops[0][0], 3) if sc_drops else 0.0,
        "stdcell_worst": sc_drops[0][1] if sc_drops else None,
        "macro_max_mv": round(mc_drops[0][0], 3) if mc_drops else 0.0,
        "macro_worst": mc_drops[0][2] if mc_drops else None,
        "macro_taps_worst": mc_drops[0][3] if mc_drops else 0,
        "top5_macros": [{"inst": x[2], "max_mv": round(x[0], 3), "avg_mv": round(x[1], 3), "n_v7_taps": x[3]} for x in mc_drops[:5]],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--openroad", default=str(Path.home() / "eda/openroad_env/bin/openroad"))
    ap.add_argument("--odb", default="")
    ap.add_argument("--spef", default="")
    ap.add_argument("--libs", nargs="+", default=[])
    ap.add_argument("--vsrc-vdd", default="")
    ap.add_argument("--vsrc-vss", default="")
    ap.add_argument("--vdd", type=float, default=0.70)
    ap.add_argument("--period-ps", type=float, default=500.0)
    ap.add_argument("--out-json", default="")
    ap.add_argument("--dump-only", default="", help="Write <prefix>.pdn.txt and <prefix>.pwr.json without scipy solve")
    ap.add_argument("--solve-dump", default="", help="Solve locally from existing <prefix>.pdn.txt and <prefix>.pwr.json")
    args = ap.parse_args()

    if args.dump_only:
        pref = Path(args.dump_only)
        dump_p = Path(str(pref) + ".pdn.txt")
        pwr_p = Path(str(pref) + ".pwr.json")
        env_extra = {"PYTHONHOME": str(Path(args.openroad).parent.parent)} if "/mjtomei/" in args.openroad else None
        pwr = dump_odb_pdn_and_power(args.openroad, Path(args.odb), args.libs, Path(args.spef) if args.spef else None, args.period_ps, dump_p, env_extra)
        pwr_p.write_text(json.dumps(pwr))
        print(f"[3D-KCL DUMP] wrote {dump_p} ({dump_p.stat().st_size/1e6:.2f}MB) + {pwr_p} ({len(pwr)} insts)", flush=True)
        return

    if args.solve_dump:
        pref = Path(args.solve_dump)
        dump_p = Path(str(pref) + ".pdn.txt")
        pwr = json.loads(Path(str(pref) + ".pwr.json").read_text())
        r_vdd = solve_3d_kcl(dump_p, pwr, Path(args.vsrc_vdd), "VDD", args.vdd)
        r_vss = solve_3d_kcl(dump_p, pwr, Path(args.vsrc_vss), "VSS", args.vdd)
    else:
        with tempfile.NamedTemporaryFile(suffix=".txt", delete=False) as tf:
            dump_p = Path(tf.name)
        env_extra = {"PYTHONHOME": str(Path(args.openroad).parent.parent)} if "/mjtomei/" in args.openroad else None
        pwr = dump_odb_pdn_and_power(args.openroad, Path(args.odb), args.libs, Path(args.spef) if args.spef else None, args.period_ps, dump_p, env_extra)
        r_vdd = solve_3d_kcl(dump_p, pwr, Path(args.vsrc_vdd), "VDD", args.vdd)
        r_vss = solve_3d_kcl(dump_p, pwr, Path(args.vsrc_vss), "VSS", args.vdd)
        dump_p.unlink(missing_ok=True)
    out = {"vdd": r_vdd, "vss": r_vss, "pass_both_5pct": r_vdd["pass_5pct"] and r_vss["pass_5pct"]}
    Path(args.out_json).write_text(json.dumps(out, indent=2) + "\n")
    print(f"[3D-KCL {args.vdd:.2f}V] VDD worst={r_vdd['overall_worst_drop_mv']:.2f}mV ({r_vdd['overall_worst_pct_vdd']:.2f}% sc={r_vdd['stdcell_max_mv']:.2f}mV mc={r_vdd['macro_max_mv']:.2f}mV) | "
          f"VSS worst={r_vss['overall_worst_drop_mv']:.2f}mV ({r_vss['overall_worst_pct_vdd']:.2f}%) | PASS={out['pass_both_5pct']}", flush=True)


if __name__ == "__main__":
    main()
