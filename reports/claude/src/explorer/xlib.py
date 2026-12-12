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
    "mem": ("s2", "Memory outline of the earlier layout (the blocks now built use compiled 8T macros)"),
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
    "wg_w1_bitpar_p4_48x96_u60": "matrix 48×96", "wg_head_bitpar_p4_96x52_u60": "head 96×52",
    "blk_exactnorm_96_p6_u60": "ExactNorm", "blk_nibble_softmax_p10_u60": "softmax", "blk_tans4b_p7_u60": "coder",
    "pc_hbm3e_ctrl_cap_bw": "controller", "sram_mtc_9kb_6t": "MTC", "sram_beatbuf_8kb_6t": "beat buffer",
    "blk_avfs_canary_500": "replica (earlier)", "bitpar_matvec_12x_tile": "12× matrix tile", "bitpar_matvec_48x_tile": "48× matrix stack",
}
LONG = {
    "wg_w1_bitpar_p4_48x96_u60": "Ternary matrix-vector macro, 48 inputs × 96 outputs, bit-parallel, 4 pipeline stages",
    "wg_head_bitpar_p4_96x52_u60": "Ternary head macro, 96 inputs × 52 outputs, bit-parallel, 4 pipeline stages",
    "blk_exactnorm_96_p6_u60": "ExactNorm (RMS normaliser) macro, 96 channels, 6 pipeline stages",
    "blk_nibble_softmax_p10_u60": "Nibble softmax macro (16-way), 10 pipeline stages",
    "blk_tans4b_p7_u60": "Entropy coder macro (range-ANS step, 16 interleaved states), 7 pipeline stages",
    "pc_hbm3e_ctrl_cap_bw": "First controller, hardened block (earlier layout; the bank now built holds the second controller)",
    "sram_mtc_9kb_6t": "Translation-cache memory, 9 KB (6T outline of the earlier layout; now a compiled 8T macro)",
    "sram_beatbuf_8kb_6t": "Beat-buffer memory, 8 KB (6T outline of the earlier layout; now a compiled 8T macro)",
    "blk_avfs_canary_500": "Replica delay line of the earlier scheme (no replica sets the clock in the fixed-clock design)",
    "bitpar_matvec_12x_tile": "Matrix tile: 4 × 3 array of 48×96 matrix-vector macros, hardened",
    "bitpar_matvec_48x_tile": "Matrix stack: four stacked matrix tiles (48 matrix-vector macros), hardened",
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
        kb = f", {m.group(1)}{'.' + m.group(2) if m.group(2) else ''} KB"
    if tl.startswith("sram_copy"):
        return f"Direct-copy memory{kb} (6T outline of the earlier layout; now a compiled 8T macro)"
    if tl.startswith("sram_hfv3") or tl.startswith("sram_rec"):
        return f"Hash-attention and recurrent-state memory{kb} (6T outline of the earlier layout; now a compiled 8T macro)"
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
        tip = (f'{long_name(i["type"])}\n{w:g} × {h:g} µm · {share:.1f}% of this outline'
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
    ("U0_K2_1L", "lane"): "The drawing is the earlier placement, 324.0 × 198.72 µm. The lane now built is 324.0 × 207.4 µm, 0.0672 mm², "
                          "clock-gated, with a compiled 8T copy memory and matrix-vector macros generated from the trained weights. It is placed "
                          "and routed with no design-rule violations. Gate-level timing simulation of an encode-then-decode round trip passes at "
                          "1.00 GHz at 0.70 V and at 0.342 GHz at 0.50 V, and fails from 2.80 GHz. It was not simulated at the 1.745 GHz lane "
                          "clock of the yield model. The routed lane holds the 64ths coder and no clamp logic.",
    ("U0_K2_1L", "bank"): "The drawing is the earlier placement, 343.872 × 1,848.96 µm, with the first controller. The bank now built is "
                          "343.1 × 2,445.1 µm, 0.8389 mm²: eight clock-gated lanes, the second controller and its 8T memories, placed and routed "
                          "with no design-rule violations. Gate-level timing simulation passes 7 of 7 runs at 0.22 GHz at 0.70 V and 0.18 GHz at "
                          "0.50 V (0.25 and 0.20 GHz for the version without clock gating). The limit is the host round trip through the bank, "
                          "3.88 ns with no pipeline register; the bank fails at 1.00 GHz. No layout-versus-schematic result is reported for a bank.",
    ("U0_K2_1L", "chip"): "The drawing is the earlier placement, 11.014 × 1.901 mm. The top level now built is 11.014 × 2.540 mm, 27.98 mm², with "
                          "256 lanes, eight per pseudo-channel, placed and routed with no design-rule violations. A version without clock gating "
                          "is 27.69 mm² and has one back-end violation. Timing simulation passes at 0.580 GHz at 0.70 V and 0.275 GHz at 0.50 V "
                          "with about 4,140 real top-level cells; the 32 banks are behavioural timing models in that run. The yield model asks "
                          "for nine lanes per pseudo-channel at 0.70 V, and no block with nine exists.",
    ("D1_K2_2L_6KB", "lane"): "The drawing is the earlier placement, 324.0 × 501.12 µm. The lane now built is 324.0 × 570.2 µm, 0.1848 mm², with a "
                              "compiled 8T copy memory and weight-generated matrix-vector macros, placed and routed with no design-rule "
                              "violations. It has no clock-gated version. Gate-level timing simulation passes 7 of 7 runs. The routed lane holds "
                              "the 64ths coder and no clamp logic.",
    ("D1_K2_2L_6KB", "bank"): "The drawing is the earlier floorplan, 343.872 × 4,466.88 µm. The bank now built is 343.1 × 5,348.2 µm, 1.8350 mm²: "
                              "eight lanes without clock gating and the second controller, placed and routed with no design-rule violations. "
                              "Gate-level timing simulation passes at 0.050 GHz at 0.70 V and 0.045 GHz at 0.50 V; the host round trip through "
                              "the bank is 18.1 ns. In that simulation the 144 matrix-vector macros are zero-delay models, not routed netlists.",
    ("D1_K2_2L_6KB", "chip"): "Not built. The outline drawn is the earlier planned floorplan; nothing is placed.",
    ("D2_Dense_1L_HFV3", "lane"): "The drawing is the earlier placement, 324.0 × 561.6 µm. The lane now built is 324.0 × 898.6 µm, 0.2911 mm², "
                                  "clock-gated, with compiled 8T memories and weight-generated matrix-vector macros, placed and routed with no "
                                  "design-rule violations. Gate-level timing simulation passes at 1.00 GHz at 0.70 V and 0.342 GHz at 0.50 V, "
                                  "bit-exact over six corners. Static timing of the routed lane gives 1.056 GHz at the typical corner, below the "
                                  "1.511 GHz lane clock of the yield model; the two figures are not reconciled.",
    ("D2_Dense_1L_HFV3", "tile"): "The drawing is the earlier placement, 336.96 × 2,298.24 µm. The four-lane tile now built is 337.0 × 3,637.4 µm, "
                                  "1.2257 mm², placed and routed with no design-rule violations. Timing simulation passes with clean clocks; with "
                                  "clock and input noise added it passes at 0.65 GHz.",
    ("D2_Dense_1L_HFV3", "bank"): "The drawing is the earlier floorplan, 361.152 × 9,573.12 µm. The bank now built is 897.8 × 7,888.3 µm, "
                                  "7.0821 mm²: sixteen clock-gated lanes and the second controller, placed and routed with no design-rule "
                                  "violations. It is 2.6 pseudo-channel pitches wide. Gate-level timing simulation passes 5 of 7 runs, at 0.030 GHz "
                                  "at 0.70 V. At 0.50 V and 0.025 GHz it fails with five hold violations of 4 to 6 ps on two bits; the repair was "
                                  "not applied. The 544 matrix-vector macros are models in that simulation.",
    ("D2_Dense_1L_HFV3", "chip"): "Not built. The outline drawn is the earlier planned floorplan; nothing is placed.",
    ("D3_Dense_1L_d162", "lane"): "The drawing is the earlier placement, 340.416 × 2,229.12 µm. The lane now built is 340.4 × 2,963.5 µm, "
                                  "1.0088 mm², clock-gated, placed and routed with no design-rule violations. Gate-level timing simulation passes at "
                                  "1.00 GHz with clean clocks. With clock and input noise it passes only at 0.5, 0.3 and 0.4 GHz at the three "
                                  "corners and is not bit-exact across corners. Clock skew inside the lane is 641 ps.",
    ("D3_Dense_1L_d162", "tile"): "The two-lane tile now built is 708.1 × 2,989.4 µm, 2.1168 mm², placed and routed with no design-rule violations. "
                                  "Timing simulation passes with clean clocks; with clock and input noise it passes at 0.275 to 0.35 GHz. The "
                                  "positions of the two lanes inside the tile are not available, so the interior is not drawn.",
    ("D3_Dense_1L_d162", "bank"): "Not built. The earlier plan was a bank 733 µm wide, 2.13 times the pseudo-channel pitch.",
    ("D3_Dense_1L_d162", "chip"): "Not built. The outline is the earlier planned floorplan, about 23.5 × 18.6 mm; nothing is placed.",
    ("D5_Dense_1L_d384", "lane"): "The drawing is the earlier placement, 701.568 × 3,456.0 µm, which did not close routing. The lane now built is "
                                  "708.1 × 3,628.8 µm, 2.5695 mm², placed and routed with no design-rule violations. It is 2.06 pseudo-channel "
                                  "pitches wide. Gate-level timing simulation passes at 0.50 GHz at 0.70 V with clean clocks; with clock and input "
                                  "noise it passes at 0.25 to 0.35 GHz and is not bit-exact across corners. Clock skew inside the lane is 1,849 ps, "
                                  "more than the 698 ps period of the 1.432 GHz lane clock of the yield model.",
    ("D5_Dense_1L_d384", "tile"): "Not built.",
    ("D5_Dense_1L_d384", "bank"): "Not built.",
    ("D5_Dense_1L_d384", "chip"): "Not built.",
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


# ---------------------------------------------------------------- the design in force (fixed supply, one clock, boot-time clamp)
# Roll-up per design point and supply voltage: lane clock from the yield model, lanes and controllers per pseudo-channel,
# area of the 32-channel chip and power with every lane active. All modelled. 0.45 V was not evaluated under the fixed clock.
SWEEP_VOLTS = ["070", "055", "050"]
SWEEP_NCTRL = {"070": 3, "055": 6, "050": 8}
# controllers and their 8T memories, share of the chip area, mm² (7 nm, projected 3 nm)
SWEEP_CTRL_AREA = {"070": (6.72, 2.10), "055": (12.63, 3.94), "050": (16.57, 5.17)}
# dp -> v -> (lane clock with clamp GHz, lane clock without clamp GHz, lanes with clamp, lanes without clamp,
#             7 nm mm², 3 nm with clamp mm², 3 nm without clamp mm², saving %)
SWEEP_ROLL = {
    "nc1": {"070": (1.745, 1.599, 9, 10, 28.2, 8.8, 9.5, 7.4), "055": (0.786, 0.659, 20, 24, 60.4, 18.8, 21.7, 13.2),
            "050": (0.431, 0.347, 37, 45, 104.8, 32.7, 38.5, 14.9)},
    "nc2": {"070": (1.438, 1.361, 11, 12, 68.9, 21.5, 22.9, 6.2), "055": (0.667, 0.559, 24, 28, 148.3, 46.3, 52.5, 11.9),
            "050": (0.385, 0.293, 41, 54, 248.3, 77.5, 98.8, 21.6)},
    "nc3": {"070": (1.511, 1.420, 21, 23, 178.1, 55.6, 59.5, 6.5), "055": (0.701, 0.582, 45, 54, 380.0, 118.5, 138.6, 14.5),
            "050": (0.405, 0.303, 78, 103, 653.3, 203.8, 262.0, 22.2)},
    "nc4": {"070": (1.427, 1.333, 22, 24, 557.6, 174.0, 185.0, 6.0), "055": (0.662, 0.545, 48, 58, 1214.5, 378.9, 446.0, 15.0),
            "050": (0.383, 0.283, 82, 111, 2069.8, 645.8, 851.2, 24.1)},
    "nc5": {"070": (1.432, 1.329, 22, 24, 1629.7, 508.5, 538.6, 5.6), "055": (0.664, 0.540, 48, 58, 3553.7, 1108.8, 1300.4, 14.7),
            "050": (0.384, 0.279, 82, 112, 6065.9, 1892.6, 2508.8, 24.6)},
}
# dp -> v -> (7 nm W, 7 nm pJ/bit, 3 nm W, 3 nm pJ/bit): 1 TB/s, every lane active, GPU data, LVT cells, 90 °C
SWEEP_POWER = {
    "nc1": {"070": (41.29, 5.13, 22.74, 2.83), "055": (24.87, 3.09, 13.72, 1.71), "050": (21.58, 2.64, 11.92, 1.46)},
    "nc2": {"070": (154.86, 19.12, 85.28, 10.53), "055": (95.03, 11.59, 52.39, 6.39), "050": (79.22, 9.79, 43.74, 5.41)},
    "nc3": {"070": (513.64, 63.22, 282.73, 34.80), "055": (300.29, 37.17, 165.42, 20.48), "050": (246.69, 30.50, 136.05, 16.82)},
    "nc4": {"070": (1720.39, 214.06, 947.06, 117.84), "055": (1068.15, 131.29, 588.49, 72.33), "050": (884.49, 110.16, 487.88, 60.76)},
    "nc5": {"070": (6402.25, 793.77, 3524.46, 436.98), "055": (3945.31, 483.18, 2173.84, 266.23), "050": (3245.32, 402.81, 1790.43, 222.23)},
}
# routed lane tile at 7 nm: (width µm, height µm, mm², clock-gated?, lane area the roll-up implies mm²)
SWEEP_LANE = {"nc1": (324.0, 207.4, 0.0672, True, 0.0746), "nc2": (324.0, 570.2, 0.1848, False, 0.1766),
              "nc3": (324.0, 898.6, 0.2911, True, 0.2551), "nc4": (340.4, 2963.5, 1.0088, True, 0.7825),
              "nc5": (708.1, 3628.8, 2.5695, None, 2.3054)}
# routed multi-lane blocks at 7 nm: (what, width µm, height µm, mm², lanes inside, note)
SWEEP_BANK = {"nc1": (343.1, 2445.1, 0.8389, 8, "clock-gated; a version without clock gating also exists"),
              "nc2": (343.1, 5348.2, 1.8350, 8, "no clock gating"),
              "nc3": (897.8, 7888.3, 7.0821, 16, "clock-gated; 2.6 pseudo-channel pitches wide")}
SWEEP_TILE = {"nc3": (337.0, 3637.4, 1.2257, 4), "nc4": (708.1, 2989.4, 2.1168, 2)}
SWEEP_TOP = {"nc1": (11.014, 2.540, 27.98, 256)}
for _dp, _rows in SWEEP_ROLL.items():       # the lane count is the rate balance at the yield-model clock
    import math as _m
    _k = 2 if _dp in ("nc1", "nc2") else 1
    for _v, _r in _rows.items():
        assert _m.ceil(31.25 / (_k * _r[0])) == _r[2], (_dp, _v)

# Compression with the hardware arithmetic, bits per byte, workloads seen in training, no clamping, bit-exact software evaluation.
# (corpus, block) -> dp -> (float + arithmetic coder, integer tables + arithmetic coder, 64ths, 256ths, 1024ths)
SWEEP_CODER = {
    ("cpu", "512"): {"nc1": (3.6849, 3.7226, 4.0558, 3.8019, 3.7639), "nc2": (3.3968, 3.4125, 3.7986, 3.4903, 3.4493),
                     "nc3": (2.8836, 2.8839, 3.3635, 2.9938, 2.9333), "nc4": (2.5800, 2.5805, 3.1116, 2.7003, 2.6326),
                     "nc5": (2.3997, 2.3999, 2.9595, 2.5285, 2.4546)},
    ("gpu", "512"): {"nc1": (5.8758, 5.8978, 6.1511, 5.9468, 5.9348), "nc2": (5.7248, 5.7356, 6.0129, 5.7989, 5.7765),
                     "nc3": (5.3299, 5.3301, 5.7019, 5.4076, 5.3761), "nc4": (5.1847, 5.1847, 5.5785, 5.2691, 5.2327),
                     "nc5": (5.0922, 5.0922, 5.4997, 5.1787, 5.1412)},
    ("cpu", "4k"): {"nc1": (3.5372, 3.5713, 3.9028, 3.6377, 3.5893), "nc2": (3.2315, 3.2449, 3.6298, 3.3105, 3.2583),
                    "nc3": (2.7499, 2.7502, 3.2283, 2.8511, 2.7781), "nc4": (2.4568, 2.4573, 2.9862, 2.5676, 2.4875),
                    "nc5": (2.2913, 2.2917, 2.8454, 2.4093, 2.3237)},
    ("gpu", "4k"): {"nc1": (5.8035, 5.8255, 6.0702, 5.8622, 5.8405), "nc2": (5.6460, 5.6568, 5.9262, 5.7081, 5.6756),
                    "nc3": (5.2267, 5.2267, 5.5919, 5.2939, 5.2510), "nc4": (5.0821, 5.0821, 5.4676, 5.1557, 5.1082),
                    "nc5": (4.9959, 4.9959, 5.3956, 5.0714, 5.0226)},
}
# Held-out estimate, 512 B: the floating-point result between workloads plus the coder cost measured on one fold. (64ths, 256ths, 1024ths)
SWEEP_CODER_HELD = {
    "cpu": {"nc1": (4.6848, 4.5048, 4.5005), "nc2": (4.6290, 4.4357, 4.4400), "nc3": (4.2304, 3.9907, 3.9774),
            "nc4": (4.1680, 3.9417, 3.9414), "nc5": (4.2311, 4.0006, 3.9990)},
    "gpu": {"nc1": (6.5489, 6.3926, 6.3879), "nc2": (6.5138, 6.3693, 6.3660), "nc3": (6.2176, 5.9591, 5.9370),
            "nc4": (6.1989, 5.9444, 5.9286), "nc5": (6.2585, 6.0122, 5.9921)},
}
# 512 B, 1024ths coder, models fine-tuned for clamping: (no rows clamped, 99.95th-percentile chip) bits per byte
SWEEP_CLAMP_BPB = {
    "cpu": {"nc1": (3.7419, 3.7553), "nc2": (3.4279, 3.4354), "nc3": (2.8867, 2.9183), "nc4": (2.5854, 2.6082), "nc5": (2.4060, 2.4367)},
    "gpu": {"nc1": (5.9095, 5.9166), "nc2": (5.7461, 5.7591), "nc3": (5.3462, 5.3659), "nc4": (5.2019, 5.2173), "nc5": (5.1103, 5.1222)},
}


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
