# -*- coding: utf-8 -*-
"""Explorer building blocks: the node record and the layout renderer.

Layout views draw placement geometry exactly as recorded in src/facts/layout_data.json
(coordinates issued to the place-and-route tool by the build scripts). Nothing is
drawn that the data does not hold: a level with no placement renders as a notice.
"""
import html
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[2]
LAYOUT = json.loads((ROOT / "src" / "facts" / "layout_data.json").read_text())

DPS = {
    "nc1": {"name": "NC-1", "key": "U0_K2_1L", "color": "nc1"},
    "nc2": {"name": "NC-2", "key": "D1_K2_2L_6KB", "color": "nc2"},
    "nc3": {"name": "NC-3", "key": "D2_Dense_1L_HFV3", "color": "nc3"},
    "nc4": {"name": "NC-4", "key": "D3_Dense_1L_d162", "color": "nc4"},
    "nc5": {"name": "NC-5", "key": "D5_Dense_1L_d384", "color": "nc5"},
}
VOLTS = ["070", "055", "050", "045"]
VNAMES = {"070": "0.70 V", "055": "0.55 V", "050": "0.50 V", "045": "0.45 V"}
LEVEL_NAME = {"ml": "ML architecture", "cir": "Circuits", "uarch": "Microarchitecture", "arch": "Computer architecture", "meth": "Overview"}


def esc(s):
    return html.escape(str(s), quote=True)


class Node:
    """One place in the explorer. Every field that holds prose is HTML."""

    def __init__(self, id, title, level, parent=None, crumb=None, lede="", plain="", math="", logic="", circuit="",
                 notes="", diagram=None, layout=None, mono=None, facts=None, dp_dependent=False, v_dependent=False,
                 stage_extra=""):
        self.id, self.title, self.level, self.parent = id, title, level, parent
        self.crumb = crumb or title
        self.lede, self.plain, self.math, self.logic, self.circuit, self.notes = lede, plain, math, logic, circuit, notes
        self.diagram = diagram      # None | Dg | {dp-list-string: Dg}
        self.layout = layout        # None | callable(dp) -> html
        self.mono = mono            # monograph section id (or list of (id, label))
        self.facts = facts or []    # rows: (label, fill-path) or (label, fill-path, note)
        self.dp_dependent, self.v_dependent = dp_dependent, v_dependent
        self.stage_extra = stage_extra


# ---------------------------------------------------------------- layout
CAT_STYLE = {
    "hier": ("accent", "Lane, tile or bank (click to enter)"),
    "logic": ("s1", "Hardened logic macro"),
    "mem": ("s2", "Memory: area model, not a hardened layout"),
    "ctrl": ("mute", "Controller and support blocks"),
}


def category(type_name):
    t = type_name.lower()
    if t.startswith("sram") or t.startswith("rom"):
        return "mem"
    if t.startswith("pc_hbm3e_ctrl") or t.startswith("blk_avfs"):
        return "ctrl"
    if "lane_tile" in t or t.startswith("pc_bank") or "quad_4lane" in t or "dual_2lane" in t:
        return "hier"
    return "logic"


SHORT = {
    "wg_w1_bitpar_p4_48x96_u60": "matvec 48×96", "wg_head_bitpar_p4_96x52_u60": "head 96×52",
    "blk_exactnorm_96_p6_u60": "ExactNorm", "blk_nibble_softmax_p10_u60": "softmax", "blk_tans4b_p7_u60": "coder",
    "pc_hbm3e_ctrl_cap_bw": "controller", "sram_mtc_9kb_6t": "MTC", "sram_beatbuf_8kb_6t": "beat buffer",
    "blk_avfs_canary_500": "canary", "bitpar_matvec_12x_tile": "12× matvec tile", "bitpar_matvec_48x_tile": "48× matvec tile",
}
LONG = {
    "wg_w1_bitpar_p4_48x96_u60": "Ternary matrix-vector macro, 48 inputs × 96 outputs, bit-parallel, 4 pipeline stages",
    "wg_head_bitpar_p4_96x52_u60": "Ternary head macro, 96 inputs × 52 outputs, bit-parallel, 4 pipeline stages",
    "blk_exactnorm_96_p6_u60": "ExactNorm (RMS normaliser) macro, 96 channels, 6 pipeline stages",
    "blk_nibble_softmax_p10_u60": "Nibble softmax macro (16-way), 10 pipeline stages",
    "blk_tans4b_p7_u60": "Entropy coder macro (range-ANS step, 16 interleaved states), 7 pipeline stages",
    "pc_hbm3e_ctrl_cap_bw": "Pseudo-channel controller (capacity and bandwidth), hardened block",
    "sram_mtc_9kb_6t": "Metadata translation cache SRAM, 9 kb (abstract area model)",
    "sram_beatbuf_8kb_6t": "Beat buffer SRAM, 8 kb (abstract area model)",
    "blk_avfs_canary_500": "Replica canary placeholder (abstract; no circuit behind it)",
    "bitpar_matvec_12x_tile": "Super-tile: 4 × 3 array of 48×96 matvec macros, hardened",
    "bitpar_matvec_48x_tile": "Super-tile: four stacked 12× tiles (48 matvec macros), hardened",
}


def short_name(t):
    if t in SHORT:
        return SHORT[t]
    tl = t.lower()
    if tl.startswith("sram_copy"):
        return "copy SRAM"
    if tl.startswith("sram_hfv3"):
        return "hash + state SRAM"
    if tl.startswith("sram_rec"):
        return "hash + state SRAM"
    if tl.startswith("rom"):
        return "ROM"
    if "lane_tile" in tl:
        return "lane"
    if tl.startswith("pc_bank"):
        return "bank"
    if "quad_4lane" in tl:
        return "4-lane tile"
    if "dual_2lane" in tl:
        return "2-lane tile"
    return t


def long_name(t):
    if t in LONG:
        return LONG[t]
    tl = t.lower()
    kb = ""
    import re
    m = re.search(r"_(\d+)p?(\d*)kb", tl)
    if m:
        kb = f", {m.group(1)}{'.' + m.group(2) if m.group(2) else ''} kb"
    if tl.startswith("sram_copy"):
        return f"Direct-copy SRAM{kb} (abstract area model)"
    if tl.startswith("sram_hfv3") or tl.startswith("sram_rec"):
        return f"Hash-attention and recurrent-state SRAM{kb} (abstract area model)"
    if tl.startswith("rom"):
        return f"Embedding and look-up ROM{kb} (abstract area model)"
    if "lane_tile" in tl:
        return "One codec lane"
    if tl.startswith("pc_bank"):
        return "One pseudo-channel bank"
    if "quad_4lane" in tl:
        return "Tile of four lanes"
    if "dual_2lane" in tl:
        return "Tile of two lanes"
    return t


def _fmt_um(v):
    return f"{v / 1000:.3f} mm" if v >= 2000 else f"{v:g} µm"


def layout_svg(level, resolve, label, max_w=860, max_h=560, selected=None):
    """Draw one placement level. resolve(type) -> explorer hash target or None."""
    W, H = level["outline_um"]
    insts = level.get("instances") or []
    rot = H > 1.25 * W
    Wd, Hd = (H, W) if rot else (W, H)
    sc = min(max_w / Wd, max_h / Hd)
    if Hd * sc < 64:
        sc = min(64 / Hd, 2400 / Wd)
    pw, ph = Wd * sc, Hd * sc
    ml, mt, mr, mb = 34, 26, 12, 34
    VW, VH = pw + ml + mr, ph + mt + mb
    total = W * H
    o = [f'<rect class="lay-die" x="{ml:.1f}" y="{mt:.1f}" width="{pw:.1f}" height="{ph:.1f}"/>']
    cats_used = []
    for i in insts:
        x, y, w, h = i["x"], i["y"], i["w"], i["h"]
        if rot:   # 90 degrees clockwise: layout up -> display right
            dx, dy, dw, dh = y * sc, x * sc, h * sc, w * sc
        else:
            dx, dy, dw, dh = x * sc, (H - y - h) * sc, w * sc, h * sc
        cat = category(i["type"])
        if cat not in cats_used:
            cats_used.append(cat)
        color = CAT_STYLE[cat][0]
        share = w * h / total * 100
        tip = (f'{i["name"]}\n{long_name(i["type"])}\n{w:g} × {h:g} µm · {share:.1f}% of this outline'
               f'\nat ({x:g}, {y:g}) µm')
        target = resolve(i["type"])
        hatch = (f'<rect x="{ml + dx:.1f}" y="{mt + dy:.1f}" width="{dw:.1f}" height="{dh:.1f}" fill="url(#h-lay)" '
                 f'pointer-events="none"/>') if cat == "mem" else ""
        body = (f'<rect class="lay-rect f-{color}" x="{ml + dx:.1f}" y="{mt + dy:.1f}" width="{max(1.0, dw):.1f}" height="{max(1.0, dh):.1f}"/>'
                + hatch)
        lab = short_name(i["type"])
        fs = 11 if min(dw, dh) > 26 else 9.5
        if dw >= len(lab) * fs * 0.5 + 8 and dh >= fs + 6:
            body += (f'<text class="lay-t on-{color}" x="{ml + dx + dw / 2:.1f}" y="{mt + dy + dh / 2 + fs * 0.35:.1f}" '
                     f'font-size="{fs:g}" text-anchor="middle">{esc(lab)}</text>')
        elif dh >= len(lab) * fs * 0.5 + 8 and dw >= fs + 6:
            cx, cy = ml + dx + dw / 2, mt + dy + dh / 2
            body += (f'<text class="lay-t on-{color}" transform="translate({cx + fs * 0.35:.1f},{cy:.1f}) rotate(-90)" '
                     f'font-size="{fs:g}" text-anchor="middle">{esc(lab)}</text>')
        sel = " sel" if selected and i["type"] == selected else ""
        if target:
            o.append(f'<g class="nav{sel}" data-go="{esc(target)}" data-view="layout" tabindex="0" role="link" '
                     f'aria-label="{esc(long_name(i["type"]))}: open" data-tip="{esc(tip)}">{body}</g>')
        else:
            o.append(f'<g class="{sel.strip()}" data-tip="{esc(tip)}" tabindex="0" role="img" aria-label="{esc(tip)}">{body}</g>')
    # dimensions
    top_len, side_len = (H, W) if rot else (W, H)
    o.append(f'<path class="dim" d="M{ml:.1f},{mt - 12:.1f}v8M{ml + pw:.1f},{mt - 12:.1f}v8M{ml:.1f},{mt - 8:.1f}H{ml + pw:.1f}"/>')
    o.append(f'<text x="{ml + pw / 2:.1f}" y="{mt - 12:.1f}" font-size="10.5" text-anchor="middle" class="t-m t-2 halo">{_fmt_um(top_len)}</text>')
    o.append(f'<path class="dim" d="M{ml - 12:.1f},{mt:.1f}h8M{ml - 12:.1f},{mt + ph:.1f}h8M{ml - 8:.1f},{mt:.1f}V{mt + ph:.1f}"/>')
    o.append(f'<text transform="translate({ml - 13:.1f},{mt + ph / 2:.1f}) rotate(-90)" font-size="10.5" text-anchor="middle" class="t-m t-2 halo">{_fmt_um(side_len)}</text>')
    # scale bar
    target_px = 90
    um = target_px / sc
    nice = min([1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000], key=lambda v: abs(v - um))
    o.append(f'<path class="k-ink" style="fill:none;stroke-width:2" d="M{ml:.1f},{mt + ph + 16:.1f}h{nice * sc:.1f}"/>')
    o.append(f'<text x="{ml + nice * sc + 6:.1f}" y="{mt + ph + 20:.1f}" font-size="10.5" class="t-m t-2">{_fmt_um(nice)}</text>')
    if rot:
        o.append(f'<text x="{ml + pw:.1f}" y="{mt + ph + 20:.1f}" font-size="10.5" text-anchor="end" class="t-2">drawn rotated 90° clockwise</text>')
    mw = f' style="min-width:{min(VW, 560):.0f}px"'
    svg = (f'<svg viewBox="0 0 {VW:.1f} {VH:.1f}" width="{VW:.0f}" height="{VH:.0f}" role="img" class="dg" '
           f'aria-label="{esc(label)}"{mw}>' + "".join(o) + "</svg>")
    leg = "".join(f'<li><i class="b-{CAT_STYLE[c][0]}"></i>{CAT_STYLE[c][1]}</li>' for c in ("hier", "logic", "mem", "ctrl") if c in cats_used)
    return (f'<ul class="legend">{leg}</ul>' if leg else "") + svg


def provenance(level):
    """One honest line under a layout: where the coordinates came from and what state the block is in."""
    kind = level.get("kind")
    der = {"script_literal": "coordinates are literals in the placement script",
           "script_formula": "coordinates recomputed from the placement script's arithmetic",
           "report": "dimensions from a report"}.get(level.get("derivation"), "")
    conf = {"verified": "matches a closed run", "script_unconfirmed": "current script; no closed run confirms this exact geometry"}.get(level.get("confidence"), "")
    bits = [b for b in (der, conf) if b]
    status = level.get("status")
    s = f'<p class="prov"><b>Geometry</b> {esc("; ".join(bits))}.</p>' if bits else ""
    if status:
        s += f'<p class="prov"><b>Status</b> {esc(clean_status(status))}</p>'
    return s


# Reader-facing status of each placed level, written from the layout record's own status field. The raw fields
# carry host names, process ids and working notes that do not belong on the page.
STATUS = {
    ("U0_K2_1L", "lane"): "Placed and routed with no design-rule violations. Static timing at 0.70 V and 2.00 GHz gives +64 ps of setup slack and "
                          "−98 ps of hold slack, with nominal port delays and no interface constraints. The one clean simulation with "
                          "back-annotated timing (0.50 V, 0.595 GHz) used the macros as they stood before their clock trees were rebuilt, with the "
                          "delays of their clock buffers set to zero. The lane has not been simulated with the repaired macros.",
    ("U0_K2_1L", "bank"): "Placed and routed with no design-rule violations. Simulation with back-annotated timing passes at 0.50 V and 0.342 GHz "
                          "and at 0.70 V and 0.40 GHz when the test bench takes its clock from inside the bank; with the stimulus timed from the "
                          "bank's clock pin it deadlocks. At 0.70 V and 1.20 GHz it passes 1 of 5 subtests. The lanes are stubs in these runs. "
                          "No layout-versus-schematic check was run.",
    ("U0_K2_1L", "chip"): "Placed. Detailed routing was started and did not close, so there is no routed netlist, timing or voltage-drop result "
                          "at this level.",
    ("D1_K2_2L_6KB", "lane"): "Placed and routed with no design-rule violations. The clock tree was rebuilt after the unbuffered-clock bug "
                              "(skew between the clock pins of its macros 1,075 ps to 98 ps). Timing simulation after the rebuild covers the "
                              "lane's own 3,717 cells, with macros as stubs. With real macros, before the repairs, the lane had 389 setup and "
                              "4,472 hold violations at 0.70 V and 2.00 GHz; that run was not repeated.",
    ("D1_K2_2L_6KB", "bank"): "Routed with no design-rule violations before the clock repair. The bank was routed again after it, and no "
                              "violation count is confirmed for that version. One timing simulation of it ran to its end (0.50 V, 0.342 GHz) "
                              "and failed, passing 1 of 5 subtests; the others were stopped at a time limit. No layout-versus-schematic check was run.",
    ("D1_K2_2L_6KB", "chip"): "Not placed or routed. The outline is what the placement script would produce.",
    ("D2_Dense_1L_HFV3", "lane"): "Placed and routed with no design-rule violations; clock tree rebuilt (skew between the clock pins of its macros "
                                  "1,256 ps to 77 ps). Timing simulation after the rebuild covers the lane's own 3,764 cells, with macros as stubs. "
                                  "With real macros, before the repairs, the lane had 359 setup and 4,382 hold violations; that run was not repeated.",
    ("D2_Dense_1L_HFV3", "tile"): "Four-lane tile placed and routed with no design-rule violations; clock rebuilt (lane-to-lane skew 5.6 ns to 82 ps). "
                                  "Timing simulation covers the tile's own 62 cells, with the lanes as stubs.",
    ("D2_Dense_1L_HFV3", "bank"): "Not closed: detailed routing was in its first iteration when this record was taken.",
    ("D2_Dense_1L_HFV3", "chip"): "Not started. The outline is what the placement script would produce, about 11.6 × 9.6 mm.",
    ("D3_Dense_1L_d162", "lane"): "Placed and routed with no design-rule violations. After the clock rebuild the clock still reaches the lane's ROM "
                                  "1,246 ps after the pin, and skew inside the lane is 539 to 730 ps, more than the 500 ps period of a 2.00 GHz clock. "
                                  "Timing simulation of the lane's own 8,108 cells, with macros as stubs, passes at 1.20 GHz only.",
    ("D3_Dense_1L_d162", "tile"): "Two-lane tile placed and routed with no design-rule violations. The positions of the lanes inside it were not "
                                  "recorded, so the interior is not drawn.",
    ("D3_Dense_1L_d162", "bank"): "Not started. As planned it would be 733 µm wide, 2.13 times the pseudo-channel pitch.",
    ("D3_Dense_1L_d162", "chip"): "Not started. The outline is what the placement script would produce, about 23.5 × 18.6 mm.",
    ("D5_Dense_1L_d384", "lane"): "Placed. Detailed routing did not close.",
    ("D5_Dense_1L_d384", "tile"): "Not built.",
    ("D5_Dense_1L_d384", "bank"): "Not started; it needs a two-lane tile, which needs the lane to close first.",
    ("D5_Dense_1L_d384", "chip"): "Not started. The plan for this design point is a two-channel die, not a 32-channel one.",
}
_RAW_STATUS = {}
for (_k, _lvl), _text in STATUS.items():
    _raw = (LAYOUT.get(_k, {}).get(_lvl) or {}).get("status")
    if _raw:
        _RAW_STATUS[_raw] = _text


def clean_status(s):
    """The curated status for a known layout record; otherwise the raw line with host names, process ids and session
    references dropped."""
    import re
    if s in _RAW_STATUS:
        return _RAW_STATUS[s]
    s = re.sub(r"\s*\((?:windows-wsl|legion-wsl|arch-home)[^)]*\)", "", s)
    s = re.sub(r"\s+on (?:windows-wsl|legion-wsl|arch-home)(?: \(PID \d+\))?", "", s)
    s = re.sub(r"(?:windows-wsl|legion-wsl|arch-home) task-\d+:\s*", "", s)
    s = re.sub(r"\s*\(pane [^)]*\)", "", s)
    s = re.sub(r"\s*per HBM_[A-Z_]+REPORT\.md", "", s)
    s = re.sub(r"\(transcript chunk[^)]*\)", "", s)
    return s.strip()


# ---------------------------------------------------------------- helpers for content files
def area_shares(dp, level="lane", container=None):
    """Share of a placement outline covered by each instance type, from the recorded geometry.

    Returns {type: {"n": count, "um2": summed footprint, "pct": percent of the outline}} plus the key
    "_outline" -> {"um2": outline area}. level is 'lane', 'tile', 'bank' or 'chip'; pass container=<macro type>
    to measure inside a super-tile from the design point's macros dict instead. Returns {} if no placement exists.
    """
    D = LAYOUT[DPS[dp]["key"]]
    L = D["macros"].get(container) if container else D.get(level)
    if not L or not L.get("outline_um") or not L.get("instances"):
        return {}
    W, H = L["outline_um"]
    out = {"_outline": {"um2": W * H}}
    for i in L["instances"]:
        r = out.setdefault(i["type"], {"n": 0, "um2": 0.0})
        r["n"] += 1
        r["um2"] += i["w"] * i["h"]
    for t, r in out.items():
        if t != "_outline":
            r["pct"] = round(100 * r["um2"] / (W * H), 1)
    return out


def subfig(title, dg_or_html, note=""):
    """A titled secondary figure for Node.stage_extra (use for a second diagram, e.g. the transistor level)."""
    body = dg_or_html.svg(mode="explorer") if hasattr(dg_or_html, "svg") else dg_or_html
    n = f"<p>{note}</p>" if note else ""
    return f'<div class="subfig"><h3>{title}</h3>{n}<div class="canvas">{body}</div></div>'


def badge(kind):
    """Provenance badge: 'meas' (measured from a routed or simulated artefact), 'model' (modelled), 'none' (does not exist)."""
    label = {"meas": "measured", "model": "modelled", "none": "not built"}[kind]
    return f'<span class="badge {kind}">{label}</span>'
