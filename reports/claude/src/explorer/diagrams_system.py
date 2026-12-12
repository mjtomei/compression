# -*- coding: utf-8 -*-
"""Diagrams for the explorer's system group: placements, chip, bank, tile, controller and its blocks.

Everything drawn dashed (class "ghost") is modelled, abstract or not built. Numbers printed inside a
diagram are interface constants, RTL field widths, or values quoted in the panel text with their provenance.
"""
from lib.diagram import Dg, esc, gate, block


# ---------------------------------------------------------------- helpers
def ann_text(d, x, y, key, anchor="start"):
    """A live annotation that is not tied to a box (filled by the explorer; empty in the monograph)."""
    a = "" if anchor == "start" else f' text-anchor="{anchor}"'
    d.raw(f'<text x="{x:g}" y="{y:g}" font-size="10.5"{a} class="t-m ann" data-ann="{key}"></text>', "front")


def nav_rect(d, x, y, w, h, node, label, caption=None, cls="box2"):
    """A clickable container (a tile around its lanes). data-go is handled by both pages."""
    cap = (f'<text x="{x + 7:g}" y="{y + 12:g}" font-size="10" class="t-m t-2 cap">{esc(caption.upper())}</text>'
           if caption else "")
    d.raw(f'<g class="nav" data-go="{node}" tabindex="0" role="link" aria-label="Open {esc(label)}">'
          f'<rect x="{x:g}" y="{y:g}" width="{w:g}" height="{h:g}" class="{cls}"/>{cap}</g>', "back")


def pin_label(d, x, y, head, sub=None, anchor="start"):
    d.text(x, y, head.upper(), "t-m cap", anchor, 10.5)
    if sub:
        d.text(x, y + 13, sub, "t-2", anchor, 11)


def cell(d, x, y, w, h, text, cls="box2", tcls="", fs=11, style=""):
    """A plain rectangle with one centred line of text (bit fields, memory words, bursts)."""
    st = f' style="{style}"' if style else ""
    d.raw(f'<rect x="{x:g}" y="{y:g}" width="{w:g}" height="{h:g}" class="{cls}"{st}/>')
    if text:
        d.text(x + w / 2, y + h / 2 + fs * 0.35, text, tcls, "middle", fs)


def legend_line(d, x, y, cls, label, w=26):
    d.raw(f'<path d="M{x:g},{y:g}h{w:g}" class="{cls}"/>', "front")
    d.text(x + w + 6, y + 4, label, "t-2", "start", 11)
    return x + w + 6 + len(label) * 5.6 + 18


def heading(d, x, y, s):
    d.text(x, y, s, "t-b", "start", 13)


# ---------------------------------------------------------------- system: three placements
def system():
    d = Dg(900, 520, "The three placements, with the hardened codec blocks separated from the parts outside them. The compute die and the I/O chiplet support both regimes; the base die supports the capacity regime only.", min_w=760)
    bh, gh = 42, 74

    def band(i, title):
        y0 = 6 + i * 164
        heading(d, 10, y0 + 13, title)
        return y0 + 24, y0 + 24 + 22, y0 + 118          # group y, box y, caption y

    # A: on the compute die (Both Regime 1 & 2)
    gy, by, cy = band(0, "A. On the compute die, behind the HBM3E PHY: both regimes")
    d.group(10, gy, 536, gh, "Compute die")
    d.group(624, gy, 266, gh, "HBM3E stack")
    d.box("a_host", 20, by, 106, bh, "Host", "mode policy", cls="ghost")
    d.box("a_dbc", 142, by, 108, bh, "Block cache", "4 MB · 5 ns hit", cls="ghost")
    d.box("a_codec", 268, by, 152, bh, "Codec", "lanes + controller", cls="hot", node="chip")
    d.box("a_phy", 442, by, 94, bh, "HBM PHY", "16 mm²/stk", cls="box2")
    d.box("a_base", 636, by, 96, bh, "Base die", "passive", cls="box2")
    d.box("a_dram", 764, by, 114, bh, "DRAM", "36 GB stack", cls="box2")
    d.edge("a_host.r", "a_dbc.l", arrow="both")
    d.edge("a_dbc.r", "a_codec.l", "512b", arrow="both")
    d.edge("a_codec.r", "a_phy.l", cls="hotln", arrow="both")
    d.edge("a_phy.r", "a_base.l", "interposer", cls="hotln", arrow="both")
    d.edge("a_base.r", "a_dram.l", "TSVs", cls="hotln", arrow="both")
    d.text(10, cy, "NC-1 per stack at 0.70 V: 28.2 mm² in the 7 nm roll-up (27.98 mm² routed, with eight lanes per pseudo-channel), a projected 8.8 mm² at 3 nm.", "t-2", "start", 11)
    d.text(10, cy + 15, "No die-to-die link. The PHY and every wire beyond it carry compressed data, so both regimes are possible.", "t-2", "start", 11)

    # B: in the base die (Strictly Regime 1 ONLY!)
    gy, by, cy = band(1, "B. In the HBM4 logic base die: capacity regime only")
    d.group(10, gy, 294, gh, "Host, unchanged")
    d.group(398, gy, 492, gh, "HBM4 stack: logic base die (121 mm²) and DRAM")
    d.box("b_host", 20, by, 134, bh, "Host", "no change", cls="ghost")
    d.box("b_phy", 180, by, 112, bh, "Host HBM PHY", "raw 1.0× pins", cls="box2")
    d.box("b_bphy", 408, by, 98, bh, "Base PHY", "1.0× raw", cls="box2")
    d.box("b_dbc", 522, by, 84, bh, "Block cache", "in base die", cls="ghost")
    d.box("b_codec", 622, by, 132, bh, "Codec", "lanes + controller", cls="hot", node="chip")
    d.box("b_dram", 782, by, 98, bh, "DRAM", "<85 °C cap", cls="box2")
    d.edge("b_host.r", "b_phy.l", arrow="both")
    d.edge("b_phy.r", "b_bphy.l", "1.0× raw pins", arrow="both")
    d.edge("b_bphy.r", "b_dbc.l", arrow="both")
    d.edge("b_dbc.r", "b_codec.l", arrow="both")
    d.edge("b_codec.r", "b_dram.l", "TSVs", cls="hotln", arrow="both")
    d.text(10, cy, "No area on the compute die. The power study allowed 15 W under the DRAM dies; only NC-1 stays inside that. External pins carry raw data at 1.0×.", "t-2", "start", 11)
    d.text(10, cy + 15, "This placement can add capacity. It cannot raise pin bandwidth, because the interposer still carries raw data.", "t-2", "start", 11)

    # C: in an I/O chiplet (Both Regime 1 & 2, NET -80 mm2 FREED!)
    gy, by, cy = band(2, "C. In I/O chiplets at a projected 3 nm: both regimes")
    d.group(10, gy, 166, gh, "Compute die")
    d.group(256, gy, 302, gh, "I/O chiplet, projected 3 nm")
    d.group(624, gy, 266, gh, "HBM3E stack")
    d.box("c_host", 18, by, 148, bh, "Host", "die-to-die PHY", cls="ghost")
    d.box("c_dbc", 266, by, 76, bh, "Block cache", "4 MB", cls="ghost")
    d.box("c_codec", 356, by, 114, bh, "Codec", "lanes + controller", cls="hot", node="chip")
    d.box("c_phy", 482, by, 66, bh, "HBM PHY", "off-die", cls="box2")
    d.box("c_base", 636, by, 96, bh, "Base die", "passive", cls="box2")
    d.box("c_dram", 764, by, 114, bh, "DRAM", "36 GB stack", cls="box2")
    d.edge("c_host.r", "c_dbc.l", "die-to-die link", arrow="both")
    d.edge("c_dbc.r", "c_codec.l", arrow="both")
    d.edge("c_codec.r", "c_phy.l", cls="hotln", arrow="both")
    d.edge("c_phy.r", "c_base.l", "interposer", cls="hotln", arrow="both")
    d.edge("c_base.r", "c_dram.l", "TSVs", cls="hotln", arrow="both")
    d.text(10, cy, "Two chiplets of 297 mm² for six stacks (139 mm² in the capacity regime); link 4 ns per round trip and 0.50 pJ/bit. About 80 mm² returns to the GPU die.", "t-2", "start", 11)
    d.text(10, cy + 15, "There is area here for a larger design point, but NC-3 to NC-5 draw hundreds to thousands of watts at 1 TB/s, which is outside any package.", "t-2", "start", 11)

    x = legend_line(d, 10, 504, "hotln", "compressed bursts")
    x = legend_line(d, x, 504, "wire", "raw / uncompressed")
    d.raw(f'<rect x="{x:g}" y="497" width="22" height="14" class="hot"/>', "front")
    d.text(x + 28, 508, "hardened blocks (click to open)", "t-2", "start", 11)
    x2 = x + 210
    d.raw(f'<rect x="{x2:g}" y="497" width="22" height="14" class="ghost"/>', "front")
    d.text(x2 + 28, 508, "outside the hardened blocks, modelled only", "t-2", "start", 11)
    return d


# ---------------------------------------------------------------- chip: banks along the shoreline
def chip(n=32, built=True, note=None, dim=None):
    if n == 32:
        what = "" if built else " Banks drawn dashed are not closed or not built for this design point."
        d = Dg(880, 262, "Thirty-two pseudo-channel banks side by side along the HBM shoreline, host interfaces on the north edge and "
                         "HBM pins on the south edge." + what, min_w=760)
        d.box("host", 24, 12, 832, 32, "Host side: one 256-bit beat interface per pseudo-channel (north edge of each bank)", cls="box2", bold=False, fs=11.5)
        d.text(24, 62, (note or "Pseudo-channel banks 0 to 31, one column each").upper(), "t-m t-2 cap", "start", 10.5)
        for i in range(32):
            d.box(f"b{i}", 24 + i * 26, 70, 24, 86, str(i), cls="box" if built else "ghost", node="bank", fs=10, bold=False,
                  tip=f"Bank {i}: one controller and its codec lanes for pseudo-channel {i}. Click to open.")
        d.raw('<path d="M24,164v6h50v-6" class="dim"/>', "front")
        d.text(49, 182, "1 channel", "t-2", "middle", 10.5)
        d.box("shore", 24, 192, 832, 32, "HBM3E shoreline: 16 channels × 2 pseudo-channels, each 32 DQ + 4 ECC/DMI pins at 9.6 Gb/s (south edge)", cls="box2", bold=False, fs=11.5)
        d.dim(24, 246, 856, 246, dim or "32 × 343.872 µm = 11.004 mm nominal shoreline")
        return d
    d = Dg(880, 262, "An earlier plan for NC-5: a die with two pseudo-channel banks, a 64 GB/s point. No NC-5 bank or top level is built.", min_w=760)
    d.box("host", 24, 12, 832, 32, "Host side: one 256-bit beat interface per pseudo-channel", cls="box2", bold=False, fs=11.5)
    d.text(24, 62, "TWO PSEUDO-CHANNEL BANKS (EARLIER PLAN, NOT BUILT)", "t-m t-2 cap", "start", 10.5)
    for i in range(2):
        d.box(f"b{i}", 232 + i * 216, 70, 200, 86, f"Bank {i}", "not built; the routed lane is 708.1 µm wide", cls="ghost", node="bank")
    d.box("shore", 24, 192, 832, 32, "Two pseudo-channels, each 32 DQ + 4 ECC/DMI pins at 9.6 Gb/s", cls="box2", bold=False, fs=11.5)
    return d


# ---------------------------------------------------------------- bank: one pseudo-channel
def bank(n_lanes=8, per_tile=1, tile_word="", state="routed"):
    """n_lanes lanes, grouped per_tile to a tile (1 = lanes placed directly).
    state: routed (bank placed and routed) | tiles (tiles routed, bank not closed) | planned (bank planned) | unbuilt."""
    rows = 1 if n_lanes == 8 else 2
    lanes_h = 92 if rows == 1 else 162
    tiles = f"{n_lanes} in {n_lanes // per_tile} {tile_word} tiles" if per_tile > 1 else f"{n_lanes}"
    cap = {"routed": f"Codec lanes: {tiles}, as in the routed bank",
           "planned": f"Codec lanes: {tiles} (earlier plan; one tile is routed, no bank is built)",
           "unbuilt": f"Codec lanes: {tiles} (earlier plan; the lane is routed, no tile or bank is built)"}[state]
    d = Dg(880, lanes_h + 296, f"One pseudo-channel bank: a controller with its 8T memories, and {n_lanes} codec lanes "
                                f"that it feeds one block at a time. {cap}.", min_w=760)
    ghost_lanes = False                      # every design point has a routed lane
    ghost_tiles = state == "unbuilt"
    d.group(10, 10, 860, lanes_h, cap)
    ann_text(d, 862, 25, "lanes", "end")
    lw, lh, pitch = 96, 40 if rows == 1 else 34, 105
    for i in range(n_lanes):
        r, c = divmod(i, 8)
        d.box(f"lane{i}", 24 + c * pitch, (38 if rows == 1 else 48) + r * 66, lw, lh, f"Lane {i}",
              cls="ghost" if ghost_lanes else "box", node="lane", bold=False, fs=12)
    if per_tile > 1:
        for t in range(n_lanes // per_tile):
            r, c = divmod(t * per_tile, 8)
            w = per_tile * lw + (per_tile - 1) * (pitch - lw) + 8
            nav_rect(d, 24 + c * pitch - 4, 32 + r * 66, w, 56, "tile", f"{tile_word} tile {t}", f"{tile_word} tile {t}",
                     cls="ghost" if ghost_tiles else "box2")
    ly = 10 + lanes_h
    cy = ly + 80
    # lanes <-> bank glue (lane arbiter) <-> controller
    d.box("glue", 340, ly + 16, 200, 48, "Bank glue", "lane arbiter, clock tree, repeaters", fs=12, ann=True)
    d.wire([(440, ly + 16), (440, ly)], arrow="both")
    d.wire([(440, cy), (440, ly + 64)], arrow="both")
    d.text(552, ly + 34, "the arbiter hands one block to one lane at a time;", "t-2", "start", 11)
    d.text(552, ly + 48, "raw beats one way, compressed beats the other", "t-2", "start", 11)
    d.wire([(320, cy), (320, ly)], cls="wire2", arrow="end", dash=True)
    d.text(312, ly + 44, "codec clock enable", "t-2", "end", 11)
    # controller row
    d.box("hostbus", 24, cy + 20, 160, 56, "Host bus", "256-bit beats, 32 B each", cls="box2")
    d.box("ctrl", 300, cy, 280, 96, "Controller", "mode resolver · translation · allocator · cache mode · pass-through mux", node="controller", ann=True)
    d.box("hbm", 696, cy + 20, 160, 56, "HBM pseudo-channel", "32 DQ + 4 ECC/DMI, 9.6 Gb/s per pin", cls="box2")
    d.edge("hostbus.r", "ctrl.l", "raw", arrow="both")
    d.edge("ctrl.r", "hbm.l", "compressed", cls="hotln", arrow="both")
    # the controller's memories: compiled 8T macros
    my = cy + 128
    d.box("mtc", 292, my, 140, 58, "Translation cache", "8T macro, 16 KB", cls="mem", shape="mem", node="mtc", ann=True)
    d.box("buf", 448, my, 140, 58, "Beat buffer", "8T macro, 8 KB", cls="mem", shape="mem", node="beat-buffer", ann=True)
    d.box("dbc", 640, my, 150, 58, "Data-block cache", "two 8T macros, 16 KB each", cls="mem", shape="mem", node="hbm-cache", ann=True)
    d.wire([(362, cy + 96), (362, my)], arrow="both")
    d.wire([(518, cy + 96), (518, my)], arrow="both")
    d.wire([(715, my), (715, cy + 112), (560, cy + 112), (560, cy + 96)], arrow="both")
    d.text(722, cy + 108, "cache mode only", "t-2", "start", 11)
    # the three paths, in words
    for i, (head, txt) in enumerate((("Write", "host → lane encodes → HBM"), ("Read", "HBM → lane decodes → host"),
                                     ("Pass-through", "mux only, lanes idle"))):
        d.text(24, my + 16 + i * 18, head.upper(), "t-m cap", "start", 10.5)
        d.text(118, my + 16 + i * 18, txt, "t-2", "start", 11)
    return d


# ---------------------------------------------------------------- tile: lanes grouped for the bank
def tile_quad():
    d = Dg(880, 330, "A four-lane tile: four identical lanes stacked, a clock spine on the west edge that feeds every lane through "
                     "a buffered tree, and each lane's own pins brought out to the tile edge.", min_w=720)
    d.group(130, 12, 620, 268, "Four-lane tile: placed and routed")
    pin_label(d, 10, 144, "Clock", "one input")
    d.wire([(72, 148), (150, 148)], arrow=None)
    g = gate(d, "buf", 150, 135, 1)
    d.wire([g["o"], (205, 148)])
    d.wire([(205, 62), (205, 242)])
    d.dot(205, 148)
    d.text(167, 180, "4 trunk", "t-2", "middle", 11)
    d.text(167, 193, "buffers", "t-2", "middle", 11)
    d.text(600, 30, "4 branch buffers per lane", "t-2", "end", 11)
    for i in range(4):
        y = 40 + i * 60
        c = y + 22
        d.box(f"l{i}", 290, y, 300, 44, f"Lane {i}", "a complete codec pipeline", node="lane")
        gb = gate(d, "buf", 222, c - 13, 1)
        d.wire([(205, c), (222, c)])
        if i not in (0, 3):
            d.dot(205, c)
        d.wire([gb["o"], (290, c)], arrow="end")
        d.wire([(590, c), (750, c)], arrow="both")
    for j, ln in enumerate(("136 pins to", "the bank", "(earlier tile)")):
        d.text(764, 110 + j * 14, ln, "t-2", "start", 11)
    d.text(10, 302, "The tile now built is 337.0 × 3,637.4 µm. The cell and pin counts drawn are those of the earlier tile, which added 62 cells to the four", "t-2", "start", 11.5)
    d.text(10, 317, "lanes, 20 of them the clock tree.", "t-2", "start", 11.5)
    return d


def tile_dual():
    d = Dg(880, 214, "A two-lane tile: two identical lanes side by side with their pins brought out; the tile has no cells of its own.", min_w=720)
    d.group(130, 12, 620, 150, "Two-lane tile: placed and routed, no standard cells of its own")
    d.box("l0", 150, 44, 280, 62, "Lane 0", "a complete codec pipeline", node="lane")
    d.box("l1", 450, 44, 280, 62, "Lane 1", "a complete codec pipeline", node="lane")
    d.wire([(290, 106), (290, 162)], arrow="both")
    d.wire([(590, 106), (590, 162)], arrow="both")
    d.text(440, 138, "lane pins on the tile edge", "t-2", "middle", 11, halo=True)
    d.text(10, 186, "Outline 708.1 × 2,989.4 µm. The positions of the two lanes inside the tile are not available, so the interior is not drawn", "t-2", "start", 11.5)
    d.text(10, 201, "and the Layout tab shows the outline only.", "t-2", "start", 11.5)
    return d


# ---------------------------------------------------------------- controller
def controller():
    d = Dg(880, 478, "Inside the pseudo-channel controller: a data plane (buffer control, codec dispatch, pass-through mux), a mode "
                     "resolver, and a translation plane (address split, cache control, slab allocator), with the state sequence of "
                     "one write, one read and one pass-through transfer.", min_w=760)
    X1, X2, X3, X4, W, Hb = 118, 292, 466, 640, 150, 46
    rA, rB, rC, rD, rE = 12, 98, 162, 226, 302
    d.group(100, 76, 702, 210, "Controller, placed and routed")
    # row A: outside the macro
    d.box("bufsram", X2, rA, W, Hb, "Beat buffer", "256 × 256 b, 8T macro", cls="mem", shape="mem", node="beat-buffer")
    d.box("lanes", X3, rA, W, Hb, "Codec lanes", "encode or decode", cls="box2", node="lane")
    d.box("cachem", X4, rA, W, Hb, "Cache mode", "added logic, own page", cls="box2", node="hbm-cache")
    # row B: data plane
    d.box("bufctl", X2, rB, W, Hb, "Buffer control", "raw copy, codec output", node="beat-buffer")
    d.box("disp", X3, rB, W, Hb, "Codec dispatch", "lane and stream pointers")
    d.box("mux", X4, rB, W, Hb, "Pass-through mux", "and one-entry skid", node="tri-mode")
    pin_label(d, 10, rB + 14, "Host data", "256-bit beats")
    d.wire([(92, rB + 23), (X2, rB + 23)], arrow="both")
    d.edge("bufctl.r", "disp.l", arrow="both")
    d.edge("disp.r", "mux.l", arrow="both")
    d.wire([(X4 + W, rB + 23), (874, rB + 23)], cls="hotln", arrow="both")
    d.text(874, rB + 14, "HBM DATA", "t-m cap", "end", 10.5)
    d.edge("bufctl.t", "bufsram.b", arrow="both")
    d.edge("disp.t", "lanes.b", arrow="both")
    # row C: mode
    d.box("rmt", X1, rC, W, Hb, "Region table", "8 base/mask entries", node="tri-mode")
    d.box("res", X2, rC, W, Hb, "Mode resolver", "off · 512 B · 4 KB", cls="hot", node="tri-mode")
    d.edge("rmt.r", "res.l")
    d.wire([(X2 + W, rC + 23), (X4 + W / 2, rC + 23), (X4 + W / 2, rB + Hb)], arrow="end")
    d.text(X3 + 24, rC + 17, "mode for this request", "t-2", "start", 11)
    # row D: translation
    d.box("addr", X1, rD, W, Hb, "Address split", "table line, set, tag", node="btt")
    d.box("cc", X2, rD, W, Hb, "Cache control", "4-way compare, PLRU", node="mtc")
    d.box("slab", X3, rD, W, Hb, "Slab allocator", "bump pointer or in place", node="slab-allocator")
    d.box("dead", X4, rD, W, Hb, "Dead-burst counter", "12 bits", node="slab-allocator")
    d.edge("addr.r", "cc.l")
    d.edge("cc.r", "slab.l")
    d.edge("slab.r", "dead.l")
    d.wire([(X4 + W, rD + 23), (874, rD + 23)], arrow="end")
    d.text(874, rD + 14, "COMPACTION", "t-m cap", "end", 10.5)
    d.text(874, rD + 40, "REQUEST", "t-m cap", "end", 10.5)
    # host request fork
    pin_label(d, 10, rC + 52, "Host request", "address, R/W")
    d.wire([(96, rC + 57), (108, rC + 57), (108, rC + 23), (X1, rC + 23)], arrow="end")
    d.wire([(108, rC + 57), (108, rD + 23), (X1, rD + 23)], arrow="end")
    d.dot(108, rC + 57)
    # row E: stores behind the translation plane, and the command output
    d.box("btt", X1, rE, W, Hb, "Translation table", "stored in the DRAM", cls="box2", node="btt")
    d.box("mtcsram", X2, rE, W, Hb, "Translation cache", "8T macro", cls="mem", shape="mem", node="mtc")
    d.edge("cc.b", "mtcsram.t", arrow="both")
    d.edge("btt.r", "mtcsram.l")
    d.wire([(X3 + W / 2, rD + Hb), (X3 + W / 2, rE + 23), (874, rE + 23)], arrow="end")
    d.text(874, rE + 14, "HBM COMMAND", "t-m cap", "end", 10.5)
    d.text(874, rE + 39, "address, burst count", "t-2", "end", 11)

    def strip(y, head, states, hot=()):
        d.text(10, y + 17, head.upper(), "t-m cap", "start", 10.5)
        x = 120
        for i, s in enumerate(states):
            w = 84 if len(s) < 15 else 176
            cell(d, x, y, w, 26, s, "hot" if i in hot else "box", "", 11)
            if i < len(states) - 1:
                d.wire([(x + w, y + 13), (x + w + 8, y + 13)], arrow="end")
            x += w + 8
        return x
    strip(372, "One write", ["Idle", "Cache lookup", "Ingress", "Codec wait", "Allocate", "Table update", "HBM write", "Complete"], hot=(3,))
    strip(406, "One read", ["Idle", "Cache lookup", "HBM command", "Stream in", "Codec out", "Complete"], hot=(3, 4))
    x = strip(440, "Pass-through", ["Idle", "Stream through the mux"])
    d.text(x + 4, 457, "one registered stage in RTL; lanes and both memories stay idle", "t-2", "start", 11)
    d.raw('<rect x="700" y="413" width="18" height="12" class="hot"/>', "front")
    d.text(724, 423, "a lane is working", "t-2", "start", 11)
    return d


# ---------------------------------------------------------------- block translation table
def btt():
    d = Dg(880, 432, "How a host block address reaches a 32-bit descriptor: the address splits into a tag, a cache set and a slot; "
                     "one table line holds eight descriptors; a descriptor names a slab, an offset and a length.", min_w=760)
    X0, B = 250, 26
    heading(d, 10, 20, "1. The host block address (21 bits, in 512 B units) picks a table line and a slot in it")

    def fields(y, parts, bitw, x0=X0):
        x = x0
        for text, bits, cls in parts:
            w = bits * bitw
            cell(d, x, y, w, 30, text, cls, "t-m" if cls != "ghost" else "t-m t-2", 10.5)
            x += w
    pin_label(d, 10, 54, "512 B mode", "a descriptor per address")
    fields(40, [("tag [20:9]", 12, "box"), ("set [8:3]", 6, "box"), ("slot [2:0]", 3, "hot")], B)
    pin_label(d, 10, 98, "4 KB mode", "a descriptor per 8 addresses")
    fields(84, [("tag [20:12]", 9, "box"), ("set [11:6]", 6, "box"), ("slot [5:3]", 3, "hot"), ("in block", 3, "ghost")], B)
    d.text(X0, 132, "tag and set together are the line number; the set alone picks one of 64 cache sets", "t-2", "start", 11)
    d.text(X0, 35, "bit 20", "t-2 t-m", "start", 10)
    d.text(X0 + 546, 35, "bit 0", "t-2 t-m", "end", 10)

    heading(d, 10, 168, "2. One table line is one 32 B burst in the DRAM and holds eight descriptors")
    pin_label(d, 10, 198, "Table line", "256 bits, cached per line")
    for i in range(8):
        cell(d, X0 + i * 68, 184, 68, 30, f"slot {i}", "hot" if i == 5 else "box", "t-m", 10.5)
    d.raw(f'<path d="M{X0 + 5 * 68},214L{X0},268M{X0 + 6 * 68},214L{X0 + 544},268" class="wire2" stroke-dasharray="3 3"/>')

    heading(d, 10, 250, "3. One descriptor, 32 bits")
    pin_label(d, 10, 286, "Descriptor", "where the block lives")
    bw = 17
    fields(268, [("slab id [31:18]", 14, "box"), ("offset [17:7]", 11, "box"), ("length [6:0]", 7, "box")], bw)
    xs = [X0, X0 + 14 * bw, X0 + 25 * bw]
    notes = [("which 64 KB slab:", "16,384 per pseudo-channel,", "1 GB in all"),
             ("where it starts in the slab,", "in 32 B bursts: 0 to 2,047", ""),
             ("0 = empty", "1 to 126 = bursts used", "127 = stored raw")]
    for x, lines in zip(xs, notes):
        for j, ln in enumerate(lines):
            if ln:
                d.text(x + 4, 316 + j * 14, ln, "t-2", "start", 11)
    d.text(10, 378, "Table line address in the DRAM = table base + {mode bit, line number}. The table takes 1.0 MB per pseudo-channel in 4 KB mode (0.098% of 1 GB)", "t-2", "start", 11.5)
    d.text(10, 393, "and 8.0 MB in 512 B mode (0.781%). A 512 B block may use 1 to 15 bursts, a 4 KB block 1 to 126; anything larger is stored raw.", "t-2", "start", 11.5)
    d.text(10, 418, "Field positions and widths are those of the controller RTL.", "t-2", "start", 11.5)
    return d


# ---------------------------------------------------------------- metadata translation cache
def mtc():
    d = Dg(880, 414, "Gate-level view of a cache lookup: the set index reads one tag word of four entries; each entry is compared with "
                     "the request and gated by its valid bit; any match is a hit, and the matching way addresses the data array, "
                     "whose 256-bit line is narrowed to one 32-bit descriptor.", min_w=780)
    # tag array and the selected word
    d.text(62, 50, "set [5:0]", "t-m", "middle", 10.5)
    d.wire([(62, 56), (62, 78)], arrow="end")
    d.box("tags", 10, 78, 104, 96, "Tag array", "64 × 72 b (first controller)", cls="ghost", shape="mem")
    d.wire([(114, 126), (132, 126)], arrow="end")
    d.group(132, 22, 166, 280, "Selected tag word")
    d.text(326, 16, "request: mode, tag [14:0]", "t-m", "start", 10.5)
    d.wire([(318, 10), (318, 255.5)])
    hit = []
    for i in range(4):
        y = 44 + i * 62
        d.box(f"w{i}", 140, y, 150, 40, f"Way {i}", "valid · dirty · mode · tag", cls="box2", fs=12)
        b = block(d, 340, y + 4.5, 44, 28, "=", pins_l=("_a", "_b"), pins_r=("_o",))
        d.wire([(290, b["_a"][1]), b["_a"]])
        d.wire([(318, b["_b"][1]), b["_b"]])
        d.dot(318, b["_b"][1])
        g = gate(d, "and", 410, y + 12, 2)
        d.wire([b["_o"], (398, b["_o"][1]), (398, g["i0"][1]), g["i0"]])
        d.wire([(290, y + 37), (404, y + 37), (404, g["i1"][1]), g["i1"]])
        hit.append(g["o"])
    d.text(132, 320, "upper wire of each way: mode and tag", "t-2", "start", 10.5)
    d.text(132, 334, "lower wire: valid bit", "t-2", "start", 10.5)
    # any-hit OR and the way encoder
    go = gate(d, "or", 500, 124, 4)
    for i, (ox, oy) in enumerate(hit):
        jx = 484 if i in (0, 3) else 470
        d.wire([(ox, oy), (jx, oy), (jx, go[f"i{i}"][1]), go[f"i{i}"]])
        d.dot(456, oy)
    d.wire([(456, hit[0][1]), (456, 335), (480, 335)], cls="bus")
    e = block(d, 480, 320, 64, 30, "4 → 2", pins_l=("_i",), pins_r=("_o",))
    d.text(512, 366, "which way matched", "t-2", "middle", 10.5)
    oy = go["o"][1]
    d.wire([go["o"], (600, oy)], arrow="end")
    d.text(586, oy - 6, "hit", "t-m", "middle", 10.5)
    d.text(608, oy - 2, "no hit: fetch the line with one", "t-2", "start", 11)
    d.text(608, oy + 12, "32 B read, replacing an empty", "t-2", "start", 11)
    d.text(608, oy + 26, "way or the one the tree marks", "t-2", "start", 11)
    # replacement state
    d.box("plru", 620, 40, 190, 46, "Replacement tree", "3 bits per set, 192 flops")
    d.wire([(562, oy), (562, 63), (620, 63)], arrow="end")
    d.dot(562, oy)
    # data array and slot mux
    d.box("data", 640, 290, 120, 90, "Data array", "256 × 256 b (first controller)", cls="ghost", shape="mem")
    d.wire([e["_o"], (640, 335)], arrow="end")
    d.text(592, 329, "{set, way}", "t-m", "middle", 10.5)
    m = block(d, 792, 310, 44, 50, "mux", pins_l=("_i",), pins_r=("_o",), pins_t=("_s",))
    d.wire([(760, 335), m["_i"]], cls="bus")
    d.text(776, 327, "256", "t-m t-2", "middle", 9.5)
    d.wire([(814, 286), m["_s"]], arrow="end")
    d.text(814, 280, "slot [2:0]", "t-m", "middle", 10.5)
    d.wire([m["_o"], (874, 335)], arrow="end")
    d.text(856, 327, "32", "t-m t-2", "middle", 9.5)
    d.text(876, 376, "descriptor", "t-2", "end", 11)
    d.text(10, 400, "Dashed: the two arrays as the first controller's RTL defines them. The controller now built keeps its translation cache in a compiled 16 KB 8T macro.", "t-2", "start", 11.5)
    return d


# ---------------------------------------------------------------- beat buffer
def beat_buffer():
    d = Dg(880, 346, "The beat buffer on a write: incoming raw beats go to a lane and, as a copy, into the upper half of the memory; "
                     "the lane's compressed beats go into the lower half; a comparator on the compressed length chooses which half "
                     "is sent to the HBM.", min_w=760)
    pin_label(d, 10, 96, "Host beats", "the raw block")
    d.wire([(92, 100), (350, 100)], arrow="end")
    d.dot(195, 100)
    d.text(272, 94, "raw copy", "t-2", "middle", 11, halo=True)
    d.wire([(195, 100), (195, 195)], arrow="end")
    d.box("lane", 120, 195, 150, 50, "Codec lane", "encodes the block", node="lane")
    d.wire([(270, 220), (350, 220)], cls="hotln", arrow="end")
    d.group(342, 22, 196, 268, "Beat buffer memory")
    d.box("up", 350, 46, 180, 110, "Upper half", "words 128 to 255: the raw block, up to 128 beats (4 KB)", cls="mem", shape="mem")
    d.box("lo", 350, 166, 180, 110, "Lower half", "words 0 to 127: the lane's output, the compressed beats", cls="mem", shape="mem")
    c = block(d, 610, 46, 122, 40, "length > limit", pins_t=("_len", "_max"), pins_b=("_o",))
    d.wire([(c["_len"][0], 30), c["_len"]], arrow="end")
    d.wire([(c["_max"][0], 30), c["_max"]], arrow="end")
    d.text(c["_len"][0] + 4, 24, "compressed bursts", "t-2", "end", 11)
    d.text(c["_max"][0] + 8, 24, "limit, 126 or 15", "t-2", "start", 11)
    m = block(d, 646, 150, 50, 110, "mux", pins_l=("raw", "packed"), pins_r=("_o",), pins_t=("_s",))
    d.wire([c["_o"], m["_s"]], arrow="end")
    d.text(c["_o"][0] + 8, 122, "store raw", "t-2", "start", 11)
    d.wire([(530, 100), (566, 100), (566, m["raw"][1]), m["raw"]], arrow="end")
    d.wire([(530, m["packed"][1]), m["packed"]], cls="hotln", arrow="end")
    d.box("skid", 730, 180, 76, 50, "Skid", "one entry")
    d.wire([m["_o"], (730, 205)], arrow="end")
    d.wire([(806, 205), (874, 205)], cls="hotln", arrow="end")
    d.text(874, 196, "HBM WRITE", "t-m cap", "end", 10.5)
    d.text(10, 312, "Each word is one 256-bit beat. The limit is 126 bursts for a 4 KB block and 15 for a 512 B block. Above it, the controller sends the raw copy", "t-2", "start", 11.5)
    d.text(10, 327, "and writes length code 127 (stored raw). The memory is a compiled 8T macro; the comparator, mux and skid are in the placed and routed controller.", "t-2", "start", 11.5)
    return d


# ---------------------------------------------------------------- slab allocator
def slab():
    d = Dg(880, 452, "Top: one 64 KB slab as the RTL fills it, front to back with a bump pointer, overwriting in place when a rewrite "
                     "still fits and counting abandoned bursts as dead. Bottom: the simulated alternative, slabs of fixed-size slots, "
                     "which is not in the RTL.", min_w=780)
    heading(d, 10, 20, "As built in the RTL: one open slab, filled front to back")
    d.text(40, 44, "burst 0", "t-2 t-m", "start", 10)
    d.text(840, 44, "burst 2,047", "t-2 t-m", "end", 10)
    d.text(440, 44, "one 64 KB slab = 2,048 bursts of 32 B (widths not to scale)", "t-2", "middle", 11)
    y, h = 52, 40
    segs = [("A", 90, "box"), ("B′", 70, "box"), ("", 22, "dead"), ("C", 84, "dead"), ("D", 86, "box"), ("C′", 98, "hot"), ("free", 350, "free")]
    x = 40
    pos = {}
    for name, w, kind in segs:
        if kind == "dead":
            d.raw(f'<rect x="{x:g}" y="{y:g}" width="{w:g}" height="{h:g}" class="ghost" style="fill:url(#h-cir);fill-opacity:.55"/>')
            if name:
                d.text(x + w / 2, y + 25, name, "t-2", "middle", 12, halo=True)
        elif kind == "free":
            cell(d, x, y, w, h, "free", "box2", "t-2", 11.5)
        else:
            cell(d, x, y, w, h, name, kind, "t-b", 12)
        pos[name or "gap"] = (x, w)
        x += w
    px = pos["free"][0]
    d.wire([(px, 128), (px, y + h + 2)], cls="hotln", arrow="end")
    d.text(px + 8, 126, "bump pointer: the next free burst", "t-acc", "start", 11.5)
    # callouts
    bx, bw = pos["B′"]
    d.raw(f'<path d="M{bx:g},{y + h + 5}v6h{bw + 22:g}v-6" class="dim"/>', "front")
    d.text(40, 122, "B was rewritten and still fits:", "t-2", "start", 11)
    d.text(40, 136, "B′ goes over the old copy and the", "t-2", "start", 11)
    d.text(40, 150, "leftover bursts are counted dead.", "t-2", "start", 11)
    cx, cw = pos["C"]
    d.raw(f'<path d="M{cx + cw / 2:g},{y + h + 2}V{y + h + 16}H{pos["C′"][0] + 49:g}V{y + h + 3}" class="wire2" marker-end="url(#ah2)"/>', "front")
    d.text(250, 150, "C was rewritten and grew: C′ is appended at the pointer", "t-2", "start", 11)
    d.text(250, 164, "and the whole old copy is counted dead.", "t-2", "start", 11)
    # dead counter -> compaction
    d.box("cnt", 40, 186, 170, 44, "Dead-burst counter", "12 bits, one slab", fs=12)
    c = block(d, 250, 190, 92, 36, "≥ 1,024", pins_l=("_i",), pins_r=("_o",))
    d.wire([(210, 208), c["_i"]], arrow="end")
    d.wire([c["_o"], (398, 208)], arrow="end")
    d.box("req", 398, 186, 150, 44, "Compaction request", "an alert, with the slab id", fs=12)
    d.box("eng", 610, 186, 230, 44, "Relocation engine", "would move live blocks: not in the RTL", cls="ghost", fs=12)
    d.wire([(548, 208), (610, 208)], cls="wire2", arrow="end", dash=True)
    d.text(40, 250, "1,024 dead bursts is half a slab. When the next block does not fit behind the pointer, the allocator moves on to the next slab id.", "t-2", "start", 11.5)

    heading(d, 10, 286, "Simulated alternative, not in the RTL: each slab holds slots of one size")
    rows = [("8-burst slots", 256, 25), ("68-burst slots", 30, 26), ("128-burst slots", 16, 50)]
    tails = ("freed slots are reused", "a 67-burst block wastes 1 burst", "a raw 4 KB block fits exactly")
    for r, (name, n, sw) in enumerate(rows):
        yy = 300 + r * 40
        d.text(40, yy + 20, name, "t-2", "start", 11.5)
        for i in range(int(520 // sw)):
            filled = (i * 7 + r * 3) % 5 not in (1, 4)
            d.raw(f'<rect x="{150 + i * sw:g}" y="{yy:g}" width="{sw:g}" height="28" class="ghost"'
                  + (' style="fill:var(--wash)"' if filled else "") + "/>")
        d.text(682, yy + 12, f"{n} slots per slab", "t-2", "start", 11)
        d.text(682, yy + 26, tails[r], "t-2", "start", 11)
    d.text(40, 436, "32 slot sizes, 4 to 128 bursts in steps of 4. A rewrite that changes size frees its old slot for the next block of that size.", "t-2", "start", 11.5)
    return d


# ---------------------------------------------------------------- Tri-Mode
def tri_mode():
    d = Dg(880, 446, "The three modes as three read paths. Pass-through adds one registered stage in RTL simulation and uses no lane. The 512 B and 4 KB "
                     "modes look up the block, read its compressed bursts and decode them in a lane before the host sees data.", min_w=780)
    bh = 44
    X = [10, 136, 276, 436, 586, 766]
    Wd = [96, 110, 130, 120, 150, 104]

    def band(i, title):
        y0 = 6 + i * 146
        heading(d, 10, y0 + 13, title)
        return y0 + 26, y0 + 92

    # 00
    by, cy = band(0, "Mode 00 · Pass-through")
    d.box("p_req", X[0], by, Wd[0], bh, "Host request", cls="box2")
    d.box("p_res", X[1], by, Wd[1], bh, "Mode resolver", "says 00", node="controller")
    d.box("p_hbm", X[3], by, Wd[3], bh, "HBM read", "the raw bursts", cls="box2")
    d.box("p_mux", X[4], by, Wd[4], bh, "Pass-through mux", "one registered stage (RTL)", cls="hot", node="controller")
    d.box("p_out", X[5], by, Wd[5], bh, "Host data", cls="box2")
    d.edge("p_req.r", "p_res.l")
    d.edge("p_res.r", "p_hbm.l", "no table lookup")
    d.edge("p_hbm.r", "p_mux.l")
    d.edge("p_mux.r", "p_out.l")
    d.text(10, cy, "Cost: one controller cycle on top of the HBM access. Return: none; the block is stored as it arrived.", "t-2", "start", 11.5)
    d.text(10, cy + 15, "Lanes, translation cache and beat buffer stay idle and the codec clock enable is held low.", "t-2", "start", 11.5)
    # 01
    by, cy = band(1, "Mode 01 · 512 B blocks")
    d.box("s_req", X[0], by, Wd[0], bh, "Host request", cls="box2")
    d.box("s_res", X[1], by, Wd[1], bh, "Mode resolver", "says 01", node="controller")
    d.box("s_look", X[2], by, Wd[2], bh, "Table lookup", "cache, else one read", node="mtc")
    d.box("s_hbm", X[3], by, Wd[3], bh, "HBM read", "1 to 15 bursts", cls="box2")
    d.box("s_lane", X[4], by, Wd[4], bh, "One lane decodes", "512 bytes, in order", cls="hot", node="lane")
    d.box("s_out", X[5], by, Wd[5], bh, "Host data", cls="box2")
    for a, b in (("s_req", "s_res"), ("s_res", "s_look"), ("s_look", "s_hbm"), ("s_lane", "s_out")):
        d.edge(a + ".r", b + ".l")
    d.edge("s_hbm.r", "s_lane.l", cls="hotln")
    d.text(10, cy, "Cost: 512 bytes pass through one lane, one or two per clock, plus the pipeline depth. Return: most of the 4 KB ratio.", "t-2", "start", 11.5)
    d.text(10, cy + 15, "A block that did not shrink below 16 bursts was stored raw and goes straight to the host.", "t-2", "start", 11.5)
    # 10
    by, cy = band(2, "Mode 10 · 4 KB blocks")
    d.box("k_req", X[0], by, Wd[0], bh, "Host request", cls="box2")
    d.box("k_res", X[1], by, Wd[1], bh, "Mode resolver", "says 10", node="controller")
    d.box("k_look", X[2], by, Wd[2], bh, "Table lookup", "cache, else one read", node="mtc")
    d.box("k_hbm", X[3], by, Wd[3], bh, "HBM read", "1 to 126 bursts", cls="box2")
    d.box("k_lane", X[4], by, Wd[4], bh, "One lane decodes", "4,096 bytes, in order", cls="hot", node="lane")
    d.box("k_out", X[5], by, Wd[5], bh, "Host data", cls="box2")
    for a, b in (("k_req", "k_res"), ("k_res", "k_look"), ("k_look", "k_hbm"), ("k_lane", "k_out")):
        d.edge(a + ".r", b + ".l")
    d.edge("k_hbm.r", "k_lane.l", cls="hotln")
    d.text(10, cy, "Cost: eight times the 512 B wait on one lane. Return: the highest ratio, a table one eighth the size, eight times the cache reach.", "t-2", "start", 11.5)
    d.text(10, cy + 15, "The latency model also cuts the block into eight 512 B pieces decoded on eight lanes at once.", "t-2", "start", 11.5)
    x = legend_line(d, 10, 432, "hotln", "compressed data")
    d.raw(f'<rect x="{x:g}" y="425" width="22" height="14" class="hot"/>', "front")
    d.text(x + 28, 436, "where the added time is spent", "t-2", "start", 11)
    return d


def tri_mode_time():
    """Read latency of the three modes for NC-1 at 0.70 V, from the banking latency model (not a measurement)."""
    d = Dg(880, 246, "Modelled read latency of NC-1 at 0.70 V by mode: pass-through 35.8 ns, a 512 B block 170.8 ns, a 4 KB block on "
                     "one lane 1,057.4 ns, a 4 KB block cut into eight pieces on eight lanes 170.8 ns. The codec term dominates.", min_w=720)
    x0, sc = 214, 0.56
    rows = [("Pass-through", [(35.0, "mute"), (0.83, "ink")], "35.8 ns"),
            ("512 B block", [(35.0, "mute"), (1.67, "ink"), (134.1, "accent")], "170.8 ns"),
            ("4 KB block, one lane", [(35.0, "mute"), (1.67, "ink"), (1020.8, "accent")], "1,057.4 ns"),
            ("4 KB as eight 512 B pieces", [(35.0, "mute"), (1.67, "ink"), (134.1, "accent")], "170.8 ns")]
    for t in range(0, 1001, 250):
        gx = x0 + t * sc
        d.raw(f'<path d="M{gx:g},22V190" class="grid"/>', "back")
        d.text(gx, 204, f"{t:,}" + (" ns" if t == 1000 else ""), "t-2 t-m", "middle", 10.5)
    for i, (name, parts, total) in enumerate(rows):
        y = 30 + i * 40
        d.text(x0 - 10, y + 17, name, "", "end", 12)
        x = x0
        for val, col in parts:
            w = max(val * sc, 1.5)
            d.raw(f'<rect x="{x:g}" y="{y:g}" width="{w:g}" height="26" class="f-{col}"/>')
            x += w
        d.text(x + 8, y + 17, total, "t-b", "start", 12)
    lx = x0
    for col, lab in (("mute", "HBM access, assumed 35.0 ns"), ("ink", "controller: 1 cycle, or a 2-cycle cache lookup"), ("accent", "codec lane")):
        d.raw(f'<rect x="{lx:g}" y="222" width="12" height="12" class="f-{col}"/>')
        d.text(lx + 18, 232, lab, "t-2", "start", 11)
        lx += 18 + len(lab) * 5.5 + 22
    return d


# ---------------------------------------------------------------- N-way interleaving
def interleave(n, lanes, f_ctrl, rate, total, volt, built):
    """One pseudo-channel served by n controllers. Solid = exists as layout, dashed = RTL and arithmetic only."""
    pitch, top = (54 if n <= 3 else 46), 58
    d = Dg(880, top + n * pitch + 74,
           f"At {volt} the roll-up serves one pseudo-channel with {n} controllers that share {lanes} lanes. The routed bank holds one "
           "controller; the others are drawn dashed.", min_w=760)
    mid = top + n * pitch / 2 - 5
    th = n * pitch - 10
    heading(d, 10, 20, f"{volt}: {n} controllers per pseudo-channel in the roll-up, each clocked at {f_ctrl} GHz")
    d.text(10, 38, "each controller owns a share of the pseudo-channel's 16 DRAM banks; a request is steered by its block address",
           "t-2", "start", 11.5)
    d.box("host", 10, mid - 25, 104, 50, "Host port", "256-bit beats", cls="box2")
    d.box("dmx", 146, top, 84, th, "Demux and response arbiter", "RTL only", cls="ghost", fs=12)
    d.edge("host.r", "dmx.l", arrow="both")
    d.box("hbm", 722, top, 148, th, "HBM pseudo-channel", "16 DRAM banks", cls="box2", fs=12)
    for i in range(n):
        y = top + i * pitch
        d.group(262, y, 428, pitch - 10)
        d.box(f"c{i}", 270, y + 5, 190, pitch - 20, f"Controller {i}", cls="box" if i == 0 else "ghost", node="controller", fs=12)
        d.box(f"l{i}", 500, y + 5, 182, pitch - 20, "its share of the lanes", cls="ghost", node="lane", fs=12, bold=False)
        d.edge(f"c{i}.r", f"l{i}.l", arrow="both")
        d.wire([(230, y + pitch / 2 - 5), (262, y + pitch / 2 - 5)], arrow="both")
        d.wire([(690, y + pitch / 2 - 5), (722, y + pitch / 2 - 5)], cls="hotln", arrow="both")
    yb = top + n * pitch + 14
    d.text(10, yb, f"One controller at this clock moves {rate} GB/s, so {n} move {total} GB/s against the 31.25 GB/s the pseudo-channel needs. "
                   f"The yield model gives {lanes} lanes.", "t-2", "start", 11.5)
    d.text(10, yb + 15, f"Solid: placed and routed. Dashed: arithmetic and RTL only. The routed bank holds one controller{built}; no bank with "
                        f"{n} controllers was laid out.", "t-2", "start", 11.5)
    d.text(10, yb + 30, "The clock is the one fixed before the controller's last repair; the repaired netlist is 7% to 9% slower and the count "
                        "was not recomputed.", "t-2", "start", 11.5)
    return d


# controller clock with yield margin (GHz), from the netlist before its last repair; rate = 32 B × clock; total = n × rate
NWAY = {"070": dict(n=3, f_ctrl="0.4535", rate="14.5", total="43.5", volt="0.70 V"),
        "055": dict(n=6, f_ctrl="0.1961", rate="6.3", total="37.7", volt="0.55 V"),
        "050": dict(n=8, f_ctrl="0.1419", rate="4.5", total="36.3", volt="0.50 V")}
NWAY_LANES = {"nc1": {"070": 9, "055": 20, "050": 37}, "nc2": {"070": 11, "055": 24, "050": 41},
              "nc3": {"070": 21, "055": 45, "050": 78}, "nc4": {"070": 22, "055": 48, "050": 82},
              "nc5": {"070": 22, "055": 48, "050": 82}}
NWAY_BUILT = {"nc1": " and 8 lanes", "nc2": " and 8 lanes", "nc3": " and 16 lanes", "nc4": " (NC-1 to NC-3 only)", "nc5": " (NC-1 to NC-3 only)"}


def interleave_for(v, dp):
    return interleave(lanes=NWAY_LANES[dp][v], built=NWAY_BUILT[dp], **NWAY[v])


def _cache_paths():
    """The cache read and write paths drawn for Chapter 5, reused here."""
    import importlib.util
    import pathlib
    f = pathlib.Path(__file__).resolve().parent.parent / "diagrams_arch.py"
    spec = importlib.util.spec_from_file_location("diagrams_arch_shared", f)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.cache_paths()


def build():
    out = {
        "x-system": system(),
        "x-chip": chip(32, True, "Pseudo-channel banks 0 to 31 (routed top level, eight lanes per bank; the yield model asks for nine)",
                       "32 × 343.872 µm = 11.004 mm of shoreline; the routed die is 11.014 mm wide"),
        "x-chip-nc2": chip(32, True, "Pseudo-channel banks 0 to 31 (the bank is routed; no top level is built)"),
        "x-chip-nc3": chip(32, True, "Pseudo-channel banks 0 to 31 (the bank is routed; no top level is built)",
                           "the routed bank is 897.8 µm wide: 32 × 897.8 µm = 28.73 mm, 2.6 times the 11.004 mm shoreline"),
        "x-chip-nc4": chip(32, False, "Pseudo-channel banks 0 to 31 (no bank is built)",
                           "earlier plan: 32 × 732.672 µm = 23.446 mm, 2.13 times the 11.004 mm shoreline"),
        "x-chip-2": chip(2),
        "x-bank": bank(8, 1, "", "routed"),
        "x-bank-quad": bank(16, 4, "four-lane", "routed"),
        "x-bank-dual": bank(16, 2, "two-lane", "planned"),
        "x-bank-dual-unbuilt": bank(16, 2, "two-lane", "unbuilt"),
        "x-tile-quad": tile_quad(),
        "x-tile-dual": tile_dual(),
        "x-controller": controller(),
        "x-btt": btt(),
        "x-mtc": mtc(),
        "x-beat-buffer": beat_buffer(),
        "x-slab": slab(),
        "x-hbm-cache": _cache_paths(),
        "x-tri-mode": tri_mode(),
        "x-tri-mode-time": tri_mode_time(),
        "x-interleave": interleave_for("050", "nc1"),
    }
    for v in NWAY:
        for dp in NWAY_LANES:
            out[f"x-interleave-{v}-{dp}"] = interleave_for(v, dp)
    return out
