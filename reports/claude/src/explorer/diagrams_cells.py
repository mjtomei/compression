# -*- coding: utf-8 -*-
"""Diagrams for the explorer's circuits group: matrix-vector macro, compressor tree, cells, memories, power gate, variation.

Transistor-level schematics are drawn from the column netlists of the cell generators (one nMOS and one pMOS
per layout column). Device names give the layout column: P3 is the pMOS of column 3. Every schematic counts
the devices it draws and build() checks the count against the netlist.
Everything drawn dashed (class "ghost") is modelled, abstract or not built.
"""
from lib.diagram import Dg, gate, mos, rail, esc

GF = 11.5      # gate-label size in transistor schematics


# ---------------------------------------------------------------- helpers
def _count(d, n=1):
    d.ntx = getattr(d, "ntx", 0) + n


def tx(d, kind, cx, y, g=None, name=None, flip=False):
    """A vertical-channel transistor whose source/drain line is at x = cx. g = net on the gate, name = device id."""
    p = mos(d, kind, cx + (4 if flip else -4), y, label=name, flip=flip)
    gx, gy = p["g"]
    if g:
        d.text(gx + (4 if flip else -4), gy + 4, g, "t-m", "start" if flip else "end", GF)
    _count(d)
    return p


def supply(d, cx, y, name, below=False, half=12):
    """A local supply symbol: a short bar with its name."""
    d.raw(f'<path d="M{cx - half:g},{y:g}H{cx + half:g}" class="k-ink" style="fill:none;stroke-width:1.6"/>')
    d.text(cx, y + (13 if below else -5), name, "t-m t-2", "middle", 10)


def inverter(d, cx, y_mid, pn=None, nn=None, dy=50, vdd_y=None, vss_y=None, local=True, jo=38):
    """pMOS over nMOS with joined gates. Returns the gate-join point and the output point, both at y_mid."""
    yp, yn = y_mid - dy, y_mid + dy
    tx(d, "p", cx, yp, None, pn)
    tx(d, "n", cx, yn, None, nn)
    gx = cx - jo
    d.wire([(cx - 23, yp), (gx, yp), (gx, yn), (cx - 23, yn)])
    d.wire([(cx, yp + 14), (cx, yn - 14)])
    if local:
        vdd_y = yp - 28 if vdd_y is None else vdd_y
        vss_y = yn + 28 if vss_y is None else vss_y
        supply(d, cx, vdd_y, "VDD")
        supply(d, cx, vss_y, "VSS", below=True)
    d.wire([(cx, vdd_y), (cx, yp - 14)])
    d.wire([(cx, yn + 14), (cx, vss_y)])
    return (gx, y_mid), (cx, y_mid)


def tgate(d, x, y, n_gate, p_gate, names=None):
    """A transmission gate between (x-18, y) and (x+18, y): a pMOS (drawn above) and an nMOS (below) in parallel."""
    s = ""
    for kind, sg in (("p", -1), ("n", 1)):
        py, gy = y + 10 * sg, y + 15 * sg
        s += f'<path d="M{x - 11:g},{py:g}H{x + 11:g}" class="sym" style="fill:none;stroke-width:1.6"/>'
        s += f'<path d="M{x - 9:g},{gy:g}H{x + 9:g}" class="sym" style="fill:none"/>'
        if kind == "p":
            s += f'<circle cx="{x:g}" cy="{gy + 3.5 * sg:g}" r="3" class="sym"/>'
            s += f'<path d="M{x:g},{gy + 6.5 * sg:g}V{y + 30 * sg:g}" class="sym" style="fill:none"/>'
        else:
            s += f'<path d="M{x:g},{gy:g}V{y + 30 * sg:g}" class="sym" style="fill:none"/>'
    s += (f'<path d="M{x - 18:g},{y:g}H{x - 8:g}M{x - 8:g},{y - 10:g}V{y + 10:g}M{x + 8:g},{y - 10:g}V{y + 10:g}'
          f'M{x + 8:g},{y:g}H{x + 18:g}" class="sym" style="fill:none"/>')
    d.raw(s)
    d.text(x, y - 34, p_gate, "t-m", "middle", GF)
    d.text(x, y + 42, n_gate, "t-m", "middle", GF)
    if names:
        d.text(x + 15, y - 13, names[0], "t-m t-2", "start", 9.5)
        d.text(x + 15, y + 20, names[1], "t-m t-2", "start", 9.5)
    _count(d, 2)
    return {"l": (x - 18, y), "r": (x + 18, y)}


def passn(d, x, y, name=None):
    """A horizontal-channel nMOS pass device between (x-18, y) and (x+18, y), gate terminal above at (x, y-30)."""
    s = (f'<path d="M{x - 11:g},{y - 10:g}H{x + 11:g}" class="sym" style="fill:none;stroke-width:1.6"/>'
         f'<path d="M{x - 9:g},{y - 15:g}H{x + 9:g}" class="sym" style="fill:none"/>'
         f'<path d="M{x:g},{y - 15:g}V{y - 30:g}" class="sym" style="fill:none"/>'
         f'<path d="M{x - 18:g},{y:g}H{x - 8:g}V{y - 10:g}M{x + 8:g},{y - 10:g}V{y:g}H{x + 18:g}" class="sym" style="fill:none"/>')
    d.raw(s)
    if name:
        d.text(x, y + 14, name, "t-m t-2", "middle", 9.5)
    _count(d)
    return {"l": (x - 18, y), "r": (x + 18, y), "g": (x, y - 30)}


def hwire(d, x1, x2, y, hops=(), cls="wire"):
    """A horizontal wire that bridges over each vertical wire it crosses without connecting."""
    a, b = min(x1, x2), max(x1, x2)
    p = f"M{a:g},{y:g}"
    for hx in sorted(hops):
        p += f"H{hx - 4:g}a4,4 0 0 1 8,0"
    d.raw(f'<path d="{p}H{b:g}" class="{cls}"/>')


def term(d, x, y, name, side="r", bold=True):
    """An open-circle terminal with a net name."""
    d.raw(f'<circle cx="{x:g}" cy="{y:g}" r="3" class="sym"/>', "front")
    cls = "t-m t-b" if bold else "t-m"
    if side == "r":
        d.text(x + 7, y + 4, name, cls, "start", 11.5)
    elif side == "l":
        d.text(x - 7, y + 4, name, cls, "end", 11.5)
    elif side == "t":
        d.text(x, y - 8, name, cls, "middle", 11.5)
    else:
        d.text(x, y + 16, name, cls, "middle", 11.5)


def net(d, x, y, name, anchor="start"):
    d.text(x, y, name, "t-m t-2", anchor, 9.5)


def cap(d, x, y, s, anchor="middle"):
    d.text(x, y, s.upper(), "t-m t-2 cap", anchor, 10.5)


def ann_text(d, x, y, key, anchor="middle"):
    """A live annotation not tied to a box (filled by the explorer; empty in the monograph)."""
    a = "" if anchor == "start" else f' text-anchor="{anchor}"'
    d.raw(f'<text x="{x:g}" y="{y:g}" font-size="10.5"{a} class="t-m ann" data-ann="{key}"></text>', "front")


def nav_bar(d, id, x, y, w, h, node, label, clk=True):
    """A narrow clickable register bar with a clock notch at its foot."""
    notch = f'<path d="M{x + w / 2 - 5:g},{y + h:g}l5,-7l5,7" class="sym" style="fill:none"/>' if clk else ""
    d.raw(f'<g class="nav" data-go="{node}" data-box="{id}" tabindex="0" role="link" aria-label="Open {esc(label)}">'
          f'<rect x="{x:g}" y="{y:g}" width="{w:g}" height="{h:g}" class="box"/>{notch}</g>')
    d.boxes[id] = (x, y, w, h)


def legend_line(d, x, y, cls, label, w=26, dash=False):
    ds = ' stroke-dasharray="4 3"' if dash else ""
    d.raw(f'<path d="M{x:g},{y:g}h{w:g}" class="{cls}"{ds}/>', "front")
    d.text(x + w + 6, y + 4, label, "t-2", "start", 11)


# ---------------------------------------------------------------- inverter (2T)
def cell_inverter():
    d = Dg(640, 268, "CMOS inverter at transistor level, and its two states: with the input at 0 the pMOS conducts and "
                     "connects the output to VDD; with the input at 1 the nMOS conducts and connects it to VSS.", min_w=520)

    def one(x0, title, a=None):
        cx, ym = x0 + 96, 136
        gi, out = inverter(d, cx, ym, "P1" if a is None else None, "N1" if a is None else None)
        d.wire([(x0 + 40, ym), gi])
        d.dot(*gi)
        d.wire([out, (cx + 44, ym)])
        d.dot(*out)
        if a is None:
            term(d, x0 + 37, ym, "A", "l")
            term(d, cx + 47, ym, "Y", "r")
        else:
            d.text(x0 + 34, ym + 4, f"A = {a}", "t-m", "end", 11.5)
            d.text(cx + 50, ym + 4, f"Y = {1 - a}", "t-m t-b", "start", 11.5)
            # conducting path
            if a == 0:
                d.wire([(cx, ym - 78), (cx, ym), (cx + 44, ym)], cls="hotln", layer="front")
                d.text(cx + 12, ym - 44, "on", "t-acc", "start", 11)
                d.text(cx + 12, ym + 56, "off", "t-2", "start", 11)
            else:
                d.wire([(cx, ym + 78), (cx, ym), (cx + 44, ym)], cls="hotln", layer="front")
                d.text(cx + 12, ym - 44, "off", "t-2", "start", 11)
                d.text(cx + 12, ym + 56, "on", "t-acc", "start", 11)
        cap(d, x0 + 100, 256, title)

    one(0, "the cell: 2 transistors")
    d.ntx_cell = d.ntx
    one(215, "input 0: pull-up conducts", 0)
    one(430, "input 1: pull-down conducts", 1)
    return d


# ---------------------------------------------------------------- mirror full adder (24T)
def full_adder_tx():
    d = Dg(770, 474, "Mirror full adder at transistor level, 24 transistors. Carry stage, 10 transistors: A and B in parallel, "
                     "in series with CI, beside a series pair A and B, between each supply rail and the inverted carry CON. "
                     "Sum stage, 14 transistors: A, B and CI in parallel, in series with a device gated by CON, beside a series "
                     "stack A, B, CI, between each rail and the inverted sum SN. The pull-up and pull-down networks have the same shape.",
           min_w=640)
    VD, VS, OUT = 40, 430, 235
    rail(d, 64, 730, VD, "VDD")
    rail(d, 64, 730, VS, "VSS")

    def half(kind, s):
        # s = +1 for the pull-up network (rail above), -1 for the pull-down (rail below)
        Y = lambda y: OUT - s * (OUT - y)                    # mirror a pull-up coordinate
        yr = VD if s > 0 else VS
        pre = "P" if kind == "p" else "N"

        def dev(cx, y, g, col):
            tx(d, kind, cx, Y(y), g, f"{pre}{col}")
            return Y(y - 14), Y(y + 14)                      # rail-side and output-side terminal

        def par_ser(xs, gates, cols, x_ser, g_ser, col_ser, node, node_x):
            for cx, g, col in zip(xs, gates, cols):
                a, b = dev(cx, 80, g, col)
                d.wire([(cx, yr), (cx, a)])
                d.wire([(cx, b), (cx, Y(112))])
            d.wire([(xs[0], Y(112)), (xs[-1], Y(112))])
            a, b = dev(x_ser, 162, g_ser, col_ser)
            d.wire([(x_ser, Y(112)), (x_ser, a)])
            d.wire([(x_ser, b), (x_ser, OUT)])
            d.dot(x_ser, Y(112))
            net(d, node_x, Y(112) + (-4 if s > 0 else 11), node)

        def stack(cx, ys, gates, cols, nodes):
            prev = yr
            for i, (y, g, col) in enumerate(zip(ys, gates, cols)):
                a, b = dev(cx, y, g, col)
                d.wire([(cx, prev), (cx, a)])
                if i:
                    net(d, cx + 5, (prev + a) / 2 + 3.5, nodes[i - 1])
                prev = b
            d.wire([(cx, prev), (cx, OUT)])

        # carry stage: (A | B) in series with CI, beside the series pair A - B
        par_ser([110, 180], ["A", "B"], [2, 1], 145, "CI", 3, "n1" if s > 0 else "n3", 185)
        stack(270, [80, 162], ["A", "B"], [5, 4], ["n2" if s > 0 else "n4"])
        # sum stage: (A | B | CI) in series with the CON device, beside the stack A - B - CI
        par_ser([430, 500, 570], ["A", "B", "CI"], [6, 7, 8], 500, None, 9, "p1" if s > 0 else "q1", 575)
        stack(660, [80, 134, 188], ["A", "B", "CI"], [12, 11, 10], ["p2", "p3"] if s > 0 else ["q2", "q3"])

    half("p", 1)
    half("n", -1)
    # the two output nodes
    d.wire([(145, OUT), (440, OUT)])
    d.wire([(477, 162), (440, 162), (440, 2 * OUT - 162), (477, 2 * OUT - 162)])
    for x in (145, 270, 350, 440):
        d.dot(x, OUT)
    d.wire([(350, OUT), (350, OUT + 24)])
    term(d, 350, OUT + 27, "CON", "b")
    d.wire([(500, OUT), (700, OUT)])
    for x in (500, 660):
        d.dot(x, OUT)
    term(d, 703, OUT, "SN", "r")
    cap(d, 190, 458, "carry stage: 10 transistors")
    cap(d, 560, 458, "sum stage: 14 transistors")
    return d


def full_adder_gates():
    d = Dg(600, 236, "Gate-level view of the mirror full adder as two AND-OR-INVERT gates. "
                     "CON is the complement of (A or B) and CI, or A and B. SN is the complement of (A or B or CI) and CON, or A and B and CI.",
           min_w=480)

    def inp(p, name):
        d.wire([(p[0] - 16, p[1]), p])
        d.text(p[0] - 20, p[1] + 4, name, "t-m", "end", 11)

    # carry
    o1 = gate(d, "or", 150, 24, 2)
    inp(o1["i0"], "A"); inp(o1["i1"], "B")
    a1 = gate(d, "and", 230, 28, 2)
    d.wire([o1["o"], (210, o1["o"][1]), (210, a1["i0"][1]), a1["i0"]])
    inp(a1["i1"], "CI")
    a2 = gate(d, "and", 230, 70, 2)
    inp(a2["i0"], "A"); inp(a2["i1"], "B")
    n1 = gate(d, "nor", 330, 48, 2)
    d.wire([a1["o"], (300, a1["o"][1]), (300, n1["i0"][1]), n1["i0"]])
    d.wire([a2["o"], (300, a2["o"][1]), (300, n1["i1"][1]), n1["i1"]])
    d.wire([n1["o"], (470, n1["o"][1])])
    term(d, 473, n1["o"][1], "CON", "r")
    d.text(530, n1["o"][1] + 4, "= NOT carry", "t-2", "start", 11)
    # sum
    o2 = gate(d, "or", 150, 136, 3)
    inp(o2["i0"], "A"); inp(o2["i1"], "B"); inp(o2["i2"], "CI")
    a3 = gate(d, "and", 230, 142, 2)
    d.wire([o2["o"], (212, o2["o"][1]), (212, a3["i1"][1]), a3["i1"]])
    a4 = gate(d, "and", 230, 186, 3)
    inp(a4["i0"], "A"); inp(a4["i1"], "B"); inp(a4["i2"], "CI")
    n2 = gate(d, "nor", 330, 164, 2)
    d.wire([a3["o"], (300, a3["o"][1]), (300, n2["i0"][1]), n2["i0"]])
    d.wire([a4["o"], (300, a4["o"][1]), (300, n2["i1"][1]), n2["i1"]])
    d.wire([n2["o"], (470, n2["o"][1])])
    term(d, 473, n2["o"][1], "SN", "r")
    d.text(522, n2["o"][1] + 4, "= NOT sum", "t-2", "start", 11)
    # CON feeds the sum gate
    yc = n1["o"][1]
    d.wire([(420, yc), (420, 116), (196, 116), (196, a3["i0"][1]), a3["i0"]])
    d.dot(420, yc)
    d.text(308, 111, "CON reused by the sum stage", "t-2", "middle", 11)
    return d


# ---------------------------------------------------------------- flip-flop bit (16T + shared clock inverter)
def flop_tx():
    d = Dg(820, 430, "One bit of the transmission-gate flip-flop at transistor level, 16 transistors, with the clock inverter that "
                     "the bits of a cell share. D passes a transmission gate into the master latch, an inverter with a clocked "
                     "tristate feedback inverter, then a second transmission gate into the slave latch of the same form, whose "
                     "inverter drives Q.", min_w=700)
    Y0 = 215

    def tristate(cx, data, top_clk, bot_clk, cols):
        """A clocked feedback inverter drawn as a four-transistor stack; its output is the middle of the stack."""
        supply(d, cx, 67, "VDD")
        supply(d, cx, 363, "VSS", below=True)
        tx(d, "p", cx, 95, None, f"P{cols[1]}", flip=True)
        tx(d, "p", cx, 150, top_clk, f"P{cols[0]}", flip=True)
        tx(d, "n", cx, 280, bot_clk, f"N{cols[0]}", flip=True)
        tx(d, "n", cx, 335, None, f"N{cols[1]}", flip=True)
        d.wire([(cx, 67), (cx, 81)]); d.wire([(cx, 109), (cx, 136)])
        d.wire([(cx, 164), (cx, 266)])
        d.wire([(cx, 294), (cx, 321)]); d.wire([(cx, 349), (cx, 363)])
        return (cx + 23, 95), (cx + 23, 335)

    # master
    term(d, 38, Y0, "D", "l")
    t1 = tgate(d, 84, Y0, "CLKB", "CLK", ("P1", "N1"))
    d.wire([(41, Y0), t1["l"]])
    g1, g2 = tristate(172, "m2", "CLKB", "CLK", (2, 3))
    gi, out = inverter(d, 282, Y0, "P4", "N4", dy=65)
    d.wire([t1["r"], gi])
    d.dot(172, Y0); d.dot(*gi)
    net(d, 122, Y0 - 6, "m1")
    # m2: forward to the second transmission gate, back to the data devices of the feedback inverter
    t2 = tgate(d, 376, Y0, "CLK", "CLKB", ("P5", "N5"))
    d.wire([out, t2["l"]])
    d.wire([(314, 95), (314, 335)])
    d.wire([(314, 95), g1]); d.wire([(314, 335), g2])
    d.dot(*out); d.dot(314, Y0)
    net(d, 332, Y0 - 6, "m2")
    # slave
    g3, g4 = tristate(462, "q", "CLK", "CLKB", (6, 7))
    gi2, out2 = inverter(d, 572, Y0, "P8", "N8", dy=65)
    d.wire([t2["r"], gi2])
    d.dot(462, Y0); d.dot(*gi2)
    net(d, 414, Y0 - 6, "s1")
    d.wire([out2, (642, Y0)])
    d.wire([(604, 95), (604, 335)])
    d.wire([(604, 95), g3]); d.wire([(604, 335), g4])
    d.dot(*out2); d.dot(604, Y0)
    term(d, 645, Y0, "Q", "r")
    d.ntx_bit = d.ntx
    # shared clock inverter
    d.group(676, 96, 138, 252, "One per cell")
    gi3, out3 = inverter(d, 760, Y0, "PC", "NC", dy=50, vdd_y=137, vss_y=293)
    d.wire([(690, Y0), gi3]); d.dot(*gi3)
    d.text(688, Y0 - 7, "CLK", "t-m t-b", "start", 11)
    d.wire([out3, (800, Y0)]); d.dot(*out3)
    d.text(808, Y0 - 7, "CLKB", "t-m t-b", "end", 11)
    cap(d, 190, 408, "master latch: transparent while CLK = 0")
    cap(d, 490, 408, "slave latch: transparent while CLK = 1")
    cap(d, 748, 408, "clock inverter")
    return d


def flop_gates():
    d = Dg(700, 214, "Gate-level view of the flip-flop bit: transmission gate, master inverter with a tristate feedback inverter, "
                     "transmission gate, slave inverter with a tristate feedback inverter.", min_w=560)
    Y0 = 78

    def tg(x, on):
        d.raw(f'<path d="M{x:g},{Y0 - 11:g}L{x + 24:g},{Y0 + 11:g}V{Y0 - 11:g}L{x:g},{Y0 + 11:g}Z" class="sym"/>')
        d.text(x + 12, Y0 - 18, "pass", "t-2", "middle", 10.5)
        d.text(x + 12, Y0 - 30, on, "t-m", "middle", 10.5)
        return (x, Y0), (x + 24, Y0)

    def back_inv(x, en):
        """Feedback tristate inverter pointing left; returns input (right) and output (left) points."""
        y = Y0 + 62
        d.raw(f'<path d="M{x + 34:g},{y - 13:g}L{x:g},{y:g}L{x + 34:g},{y + 13:g}Z" class="sym"/>'
              f'<circle cx="{x - 3.5:g}" cy="{y:g}" r="3.5" class="sym"/>'
              f'<path d="M{x + 17:g},{y + 7:g}V{y + 22:g}" class="sym" style="fill:none"/>')
        d.text(x + 17, y + 34, en, "t-m", "middle", 10.5)
        return (x + 34, y), (x - 7, y)

    term(d, 34, Y0, "D", "l")
    a, b = tg(70, "CLK = 0")
    d.wire([(37, Y0), a])
    i1 = gate(d, "inv", 190, Y0 - 13, 1)
    d.wire([b, i1["i0"]])
    a2, b2 = tg(320, "CLK = 1")
    d.wire([i1["o"], a2])
    i2 = gate(d, "inv", 440, Y0 - 13, 1)
    d.wire([b2, i2["i0"]])
    d.wire([i2["o"], (620, Y0)])
    term(d, 623, Y0, "Q", "r")
    # feedback loops
    fi, fo = back_inv(196, "on while CLK = 1")
    d.wire([(262, Y0), (262, fi[1]), fi]); d.dot(262, Y0)
    d.wire([fo, (140, fo[1]), (140, Y0)]); d.dot(140, Y0)
    fi2, fo2 = back_inv(446, "on while CLK = 0")
    d.wire([(520, Y0), (520, fi2[1]), fi2]); d.dot(520, Y0)
    d.wire([fo2, (390, fo2[1]), (390, Y0)]); d.dot(390, Y0)
    net(d, 150, Y0 - 6, "m1"); net(d, 270, Y0 - 6, "m2"); net(d, 398, Y0 - 6, "s1")
    cap(d, 200, 204, "master latch")
    cap(d, 452, 204, "slave latch")
    return d


# ---------------------------------------------------------------- 8T SRAM bit
def sram8t_tx():
    d = Dg(760, 388, "8T SRAM bit cell at transistor level: two cross-coupled inverters hold Q and QB; two nMOS write-access "
                     "devices gated by the write word line connect them to the write bit lines BL and BLB; a separate two-transistor "
                     "read stack, gated by QB and by the read word line, pulls the read bit line RBL low without touching the "
                     "storage nodes.", min_w=640)
    YA, WL, VS = 222, 56, 332
    # word line and bit lines
    d.wire([(84, WL), (566, WL)])
    d.text(78, WL + 4, "WWL", "t-m t-b", "end", 11.5)
    for x, nm in ((120, "BL"), (600, "BLB")):
        d.wire([(x, 118), (x, 262)])
        d.text(x, 110, nm, "t-m t-b", "middle", 11.5)
    rail(d, 250, 716, VS, "VSS")
    # storage inverters
    for cx, flip, pn, nn in ((280, True, "P2", "N2"), (440, False, "P1", "N1")):
        supply(d, cx, 122, "VDD")
        tx(d, "p", cx, 152, None, pn, flip=flip)
        tx(d, "n", cx, 290, None, nn, flip=flip)
        d.wire([(cx, 122), (cx, 138)]); d.wire([(cx, 166), (cx, 276)]); d.wire([(cx, 304), (cx, VS)])
        gx, jx = (cx + 23, cx + 50) if flip else (cx - 23, cx - 50)
        d.wire([(gx, 152), (jx, 152), (jx, 290), (gx, 290)])
    # cross-coupling: Q drives the right inverter's gates, QB the left inverter's
    hwire(d, 280, 390, 200, hops=[330])
    hwire(d, 330, 440, 244, hops=[390])
    for p in ((280, 200), (390, 200), (440, 244), (330, 244)):
        d.dot(*p)
    d.text(271, 196, "Q", "t-m t-b", "end", 12.5)
    d.text(449, 262, "QB", "t-m t-b", "start", 12.5)
    # write access
    a1 = passn(d, 200, YA, "N4")
    d.wire([(120, YA), a1["l"]]); d.wire([a1["r"], (280, YA)])
    d.wire([a1["g"], (200, WL)])
    a2 = passn(d, 532, YA, "N6")
    d.wire([(440, YA), a2["l"]]); d.wire([a2["r"], (600, YA)])
    d.wire([a2["g"], (532, WL)])
    for p in ((120, YA), (280, YA), (200, WL), (440, YA), (600, YA), (532, WL)):
        d.dot(*p)
    # read stack
    tx(d, "n", 672, 196, "RWL", "N9")
    tx(d, "n", 672, 280, None, "N8")
    d.wire([(672, 118), (672, 182)]); d.text(672, 110, "RBL", "t-m t-b", "middle", 11.5)
    d.wire([(672, 210), (672, 266)]); d.wire([(672, 294), (672, VS)])
    net(d, 677, 242, "rdm")
    d.wire([(484, YA), (484, 280), (649, 280)])
    d.dot(484, YA)
    d.group(614, 150, 104, 162, None, cls="grp")
    cap(d, 330, 372, "storage and write: 6 transistors")
    cap(d, 660, 372, "read stack: 2 transistors")
    return d


# ---------------------------------------------------------------- Booth partial-product generator (16T)
def ppgen_tx():
    d = Dg(640, 408, "Radix-4 Booth partial-product generator at transistor level, 16 transistors: an AND-OR-INVERT gate of eight "
                     "transistors computes mb, an inverter makes m, two transmission gates select m or mb according to NEG, and an "
                     "output inverter drives PP.", min_w=560)
    YM = 198
    rail(d, 104, 218, 48, "VDD")
    rail(d, 104, 218, 350, "VSS")
    # pull-up: (XI | ONE) in series with (TWO | XM1)
    for cx, g1, c1, g2, c2 in ((124, "XI", 1, "TWO", 3), (204, "ONE", 2, "XM1", 4)):
        tx(d, "p", cx, 84, g1, f"P{c1}")
        tx(d, "p", cx, 150, g2, f"P{c2}")
        d.wire([(cx, 48), (cx, 70)]); d.wire([(cx, 98), (cx, 136)]); d.wire([(cx, 164), (cx, YM)])
    d.wire([(124, 117), (204, 117)]); d.dot(124, 117); d.dot(204, 117)
    net(d, 164, 113, "p1", "middle")
    # pull-down: (ONE - XI) beside (TWO - XM1)
    for cx, g1, c1, g2, c2, nn in ((124, "ONE", 2, "XI", 1, "n1"), (204, "TWO", 3, "XM1", 4, "n2")):
        tx(d, "n", cx, 246, g1, f"N{c1}")
        tx(d, "n", cx, 310, g2, f"N{c2}")
        d.wire([(cx, YM), (cx, 232)]); d.wire([(cx, 260), (cx, 296)]); d.wire([(cx, 324), (cx, 350)])
        net(d, cx + 5, 281, nn)
    d.dot(124, YM); d.dot(204, YM)
    net(d, 226, YM - 6, "mb")
    # inverter mb -> m
    gi, out = inverter(d, 336, YM, "P6", "N6", dy=50)
    d.wire([(124, YM), gi])
    # select: NEG = 1 passes m, NEG = 0 passes mb
    t7 = tgate(d, 412, YM, "NEG", "NEGB", ("P7", "N7"))
    d.wire([out, t7["l"]]); d.dot(*out)
    net(d, 362, YM - 6, "m")
    t8 = tgate(d, 412, 318, "NEGB", "NEG", ("P8", "N8"))
    d.wire([(256, YM), (256, 318), t8["l"]]); d.dot(256, YM)
    d.wire([t8["r"], (468, 318), (468, YM)])
    # output inverter
    gi2, out2 = inverter(d, 548, YM, "P10", "N10", dy=50)
    d.wire([t7["r"], gi2]); d.dot(468, YM)
    net(d, 478, YM - 6, "pb")
    d.wire([out2, (600, YM)]); d.dot(*out2)
    term(d, 603, YM, "PP", "r")
    cap(d, 160, 394, "and-or-invert: 8")
    cap(d, 322, 394, "inverter: 2")
    cap(d, 420, 394, "select: 4")
    cap(d, 538, 394, "output: 2")
    return d


def ppgen_gates():
    d = Dg(520, 150, "Gate-level view of the Booth partial-product generator: ONE and XI, or TWO and XM1, exclusive-or NEG.", min_w=420)

    def inp(p, name):
        d.wire([(p[0] - 18, p[1]), p])
        d.text(p[0] - 22, p[1] + 4, name, "t-m", "end", 11)

    a1 = gate(d, "and", 110, 20, 2)
    inp(a1["i0"], "ONE"); inp(a1["i1"], "XI")
    a2 = gate(d, "and", 110, 70, 2)
    inp(a2["i0"], "TWO"); inp(a2["i1"], "XM1")
    o = gate(d, "or", 210, 45, 2)
    d.wire([a1["o"], (180, a1["o"][1]), (180, o["i0"][1]), o["i0"]])
    d.wire([a2["o"], (180, a2["o"][1]), (180, o["i1"][1]), o["i1"]])
    x = gate(d, "xor", 320, 51, 2)
    d.wire([o["o"], (290, o["o"][1]), (290, x["i0"][1]), x["i0"]])
    d.wire([(280, 116), (300, 116), (300, x["i1"][1]), x["i1"]])
    d.text(276, 120, "NEG", "t-m", "end", 11)
    d.wire([x["o"], (430, x["o"][1])])
    term(d, 433, x["o"][1], "PP", "r")
    return d


# ---------------------------------------------------------------- power-gate header (8 pMOS)
def power_gate_tx():
    d = Dg(720, 330, "Power-gate header: eight pMOS fingers in parallel between the always-on supply VDD and the switched supply VVDD, "
                     "all gated by SLEEP. The gated logic sits between VVDD and VSS.", min_w=600)
    rail(d, 84, 668, 44, "VDD")
    rail(d, 84, 668, 168, "VVDD")
    rail(d, 84, 668, 300, "VSS")
    xs = [128 + 70 * i for i in range(8)]
    for i, cx in enumerate(xs):
        tx(d, "p", cx, 92, None, f"P{i + 1}")
        d.wire([(cx, 44), (cx, 78)]); d.wire([(cx, 106), (cx, 168)])
        d.wire([(cx - 23, 92), (cx - 23, 132)])
        d.dot(cx - 23, 132)
    hwire(d, 48, xs[-1] - 23, 132, hops=xs[:-1])
    d.text(44, 128, "SLEEP", "t-m t-b", "start", 11.5)
    d.box("load", 250, 204, 244, 60, "Gated logic", "a 160-fin load in the cell test", cls="ghost", fs=12)
    d.wire([(372, 168), (372, 204)]); d.wire([(372, 264), (372, 300)])
    d.dot(372, 168)
    d.text(668, 190, "8 fingers, 2 fins each", "t-2", "end", 11)
    return d


# ---------------------------------------------------------------- compressors built from full adders
def fa_box(d, id, x, y, sub, ins, outs, w=104, h=96):
    d.box(id, x, y, w, h, "Full adder", sub, node="cell-full-adder", fs=12)
    pins = {}
    for i, nm in enumerate(ins):
        py = y + h * (i + 0.5) / len(ins)
        pins[f"i{i}"] = (x, py)
        d.text(x + 5, py + 3.5, nm, "t-m t-2", "start", 9.5)
    for i, nm in enumerate(outs):
        py = y + h * (i + 0.5) / len(outs)
        pins[f"o{i}"] = (x + w, py)
        d.text(x + w - 5, py + 3.5, nm, "t-m t-2", "end", 9.5)
    return pins


def comp42():
    d = Dg(680, 204, "4:2 compressor built from two mirror full adders and three inverters, 54 transistors. The first adder takes "
                     "X0, X1, X2; its inverted carry is inverted to give CO. Its inverted sum, with X3 and CI inverted, feeds the "
                     "second adder, whose outputs S and C therefore come out true.", min_w=560)
    f1 = fa_box(d, "fa1", 190, 16, "1 fin, 24 transistors", ["A", "B", "CI"], ["CON", "SN"])
    f2 = fa_box(d, "fa2", 440, 72, "2 fins, 24 transistors", ["A", "B", "CI"], ["SN", "CON"])
    for i, nm in enumerate(("X0", "X1", "X2")):
        p = f1[f"i{i}"]
        d.wire([(60, p[1]), p]); d.text(54, p[1] + 4, nm, "t-m t-b", "end", 11.5)
    # CO
    iv = gate(d, "inv", 340, f1["o0"][1] - 13, 1, label="2F")
    d.wire([f1["o0"], iv["i0"]])
    d.wire([iv["o"], (606, iv["o"][1])]); term(d, 609, iv["o"][1], "CO", "r")
    net(d, 316, f1["o0"][1] - 5, "con1", "middle")
    # s1n
    d.wire([f1["o1"], f2["i0"]])
    net(d, 366, f1["o1"][1] - 5, "s1n", "middle")
    # X3, CI inverted
    for i, (nm, nn) in enumerate((("X3", "x3n"), ("CI", "cin"))):
        p = f2[f"i{i + 1}"]
        g = gate(d, "inv", 90, p[1] - 13, 1)
        d.wire([(60, p[1]), g["i0"]]); d.text(54, p[1] + 4, nm, "t-m t-b", "end", 11.5)
        d.wire([g["o"], p])
        net(d, 366, p[1] - 5, nn, "middle")
    d.wire([f2["o0"], (606, f2["o0"][1])]); term(d, 609, f2["o0"][1], "S", "r")
    d.wire([f2["o1"], (606, f2["o1"][1])]); term(d, 609, f2["o1"][1], "C", "r")
    d.text(668, f2["o0"][1] + 20, "weight 1", "t-2", "end", 10.5)
    d.text(668, f2["o1"][1] + 20, "weight 2", "t-2", "end", 10.5)
    d.text(668, iv["o"][1] + 20, "weight 2", "t-2", "end", 10.5)
    return d


def pop7():
    d = Dg(820, 276, "7:3 counter built from four mirror full adders and two inverters, 100 transistors. Two first-level adders "
                     "count X0 to X2 and X3 to X5. A third adds their two sum bits and X6 to give C0 and a carry. A fourth adds "
                     "the three carries to give C1 and C2.", min_w=680)
    fa = fa_box(d, "fa_a", 170, 16, "1 fin", ["A", "B", "CI"], ["CON", "SN"])
    fb = fa_box(d, "fa_b", 170, 164, "1 fin", ["A", "B", "CI"], ["SN", "CON"])
    fc = fa_box(d, "fa_c", 390, 90, "2 fins", ["A", "CI", "B"], ["SN", "CON"])
    fd = fa_box(d, "fa_d", 630, 90, "2 fins", ["A", "CI", "B"], ["SN", "CON"])
    for f, names in ((fa, ("X0", "X1", "X2")), (fb, ("X3", "X4", "X5"))):
        for i, nm in enumerate(names):
            p = f[f"i{i}"]
            d.wire([(60, p[1]), p]); d.text(54, p[1] + 4, nm, "t-m t-b", "end", 11.5)
    # X6 inverted, into the third adder between the two sums
    y6 = fc["i1"][1]
    g = gate(d, "inv", 90, y6 - 13, 1)
    d.wire([(60, y6), g["i0"]]); d.text(54, y6 + 4, "X6", "t-m t-b", "end", 11.5)
    d.wire([g["o"], fc["i1"]])
    net(d, 334, y6 - 5, "x6n", "middle")
    # sums into the third adder
    d.wire([fa["o1"], (330, fa["o1"][1]), (330, fc["i0"][1]), fc["i0"]])
    d.wire([fb["o0"], (330, fb["o0"][1]), (330, fc["i2"][1]), fc["i2"]])
    net(d, 302, fa["o1"][1] - 5, "san", "middle")
    net(d, 302, fb["o0"][1] + 12, "sbn", "middle")
    # carries around the third adder into the fourth
    d.wire([fa["o0"], (600, fa["o0"][1]), (600, fd["i0"][1]), fd["i0"]])
    d.wire([fb["o1"], (600, fb["o1"][1]), (600, fd["i2"][1]), fd["i2"]])
    net(d, 440, fa["o0"][1] - 5, "can", "middle")
    net(d, 440, fb["o1"][1] + 12, "cbn", "middle")
    # carry of the third adder, inverted
    yc = fd["i1"][1]
    g2 = gate(d, "inv", 530, yc - 13, 1, label="2F")
    d.wire([fc["o1"], (512, fc["o1"][1]), (512, yc), g2["i0"]])
    d.wire([g2["o"], fd["i1"]])
    net(d, 499, fc["o1"][1] + 13, "cc")
    net(d, 585, yc - 5, "ccn", "middle")
    # outputs
    d.wire([fc["o0"], (520, fc["o0"][1])]); term(d, 523, fc["o0"][1], "C0", "r")
    d.wire([fd["o0"], (766, fd["o0"][1])]); term(d, 769, fd["o0"][1], "C1", "r")
    d.wire([fd["o1"], (766, fd["o1"][1])]); term(d, 769, fd["o1"][1], "C2", "r")
    d.text(540, fc["o0"][1] - 12, "weight 1", "t-2", "start", 10.5)
    d.text(812, fd["o0"][1] - 12, "weight 2", "t-2", "end", 10.5)
    d.text(812, fd["o1"][1] + 20, "weight 4", "t-2", "end", 10.5)
    return d


# ---------------------------------------------------------------- compressor tree
ROW0 = {  # row 0 of the hardened 48 x 96 matrix: column heights, least significant column first (data bits, constant ones)
    "in": ([17, 17, 17, 17, 0, 0, 0, 0, 0, 0], [0] * 10),
    "s1": ([3, 6, 8, 8, 5, 2, 0, 0, 0, 0], [1, 1, 0, 0, 0, 0, 0, 1, 1, 1]),      # constant -125 = 1110000011
    "s2": ([2, 2, 3, 4, 5, 2, 1, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 1, 1, 1]),
    "s3": ([2, 2, 1, 1, 3, 2, 2, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 1, 1, 1]),
}


def popcount_tree():
    d = Dg(880, 306, "Column heights of one output row of the 48 by 96 matrix through the compressor tree. 68 selected input bits "
                     "in four columns become 32 bits in six columns after the 7:3 counters, 22 bits after the row constant and two "
                     "levels of full adders, and 16 bits in at most three rows after two more levels.", min_w=720)
    PW, CP, DY, BASE = 120, 12, 8.5, 222

    def panel(x0, key, title, sub):
        heights, const = ROW0[key]
        for c in range(10):
            cx = x0 + PW - CP / 2 - c * CP
            d.text(cx, BASE + 14, str(c), "t-m t-2", "middle", 9.5)
            for k in range(heights[c]):
                d.raw(f'<circle cx="{cx:g}" cy="{BASE - 5 - k * DY:g}" r="3" class="f-ink"/>')
            for k in range(const[c]):
                d.raw(f'<circle cx="{cx:g}" cy="{BASE - 5 - (heights[c] + k) * DY:g}" r="2.6" class="f-surface k-accent" style="stroke-width:1.6"/>')
        d.raw(f'<path d="M{x0:g},{BASE:g}H{x0 + PW:g}" class="axis"/>')
        d.text(x0 + PW / 2, BASE + 33, title, "t-b", "middle", 12)
        for i, ln in enumerate(sub.split("\n")):
            d.text(x0 + PW / 2, BASE + 48 + i * 13, ln, "t-2", "middle", 11)

    xs = [22, 262, 502, 742]
    panel(xs[0], "in", "68 input bits", "17 taps × 4 bit planes")
    panel(xs[1], "s1", "32 bits + 5 constant ones", "after stage 1")
    panel(xs[2], "s2", "22 bits", "after stage 2\n(19 registered, 3 constant)")
    panel(xs[3], "s3", "16 bits", "after stage 3: at most\n3 per column")
    d.raw('<circle cx="18" cy="14" r="3" class="f-ink"/>')
    d.text(27, 18, "one wire carrying a data bit", "t-2", "start", 11)
    d.raw('<circle cx="198" cy="14" r="2.6" class="f-surface k-accent" style="stroke-width:1.6"/>')
    d.text(207, 18, "a constant 1 from the row constant", "t-2", "start", 11)
    d.text(866, 18, "column number = binary weight, 0 on the right", "t-2", "end", 11)
    ops = [("op1", xs[0] + PW + 13, 94, "7:3 counters", "8 counters, 4 full adders", "cell-pop7"),
           ("op2", xs[1] + PW + 13, 94, "Full adders", "15, in two levels", "cell-full-adder"),
           ("op3", xs[2] + PW + 13, 94, "Full adders", "6, in two levels", "cell-full-adder")]
    for id, x, w, lab, sub, node in ops:
        d.box(id, x, 100, w, 74, lab, sub, node=node, fs=11.5)
        d.wire([(x - 12, 137), (x, 137)], arrow="end")
        d.wire([(x + w, 137), (x + w + 12, 137)], arrow="end")
    return d


def popcount_plane():
    d = Dg(640, 262, "Worked example for one bit plane of one row: 17 selected bits, 11 of them one. Two 7:3 counters see five and "
                     "four ones and output 101 and 100; a full adder sees two ones and, through the two inverters that follow it in stage 1, outputs 10. The eight output bits land in "
                     "columns b, b plus 1 and b plus 2 and still add up to 11.", min_w=560)
    bits = [1, 0, 1, 1, 0, 1, 1, 1, 1, 0, 0, 1, 0, 1, 0, 1, 1]
    CW = 24

    def cellrow(x0, y, vals, hot=False):
        for i, v in enumerate(vals):
            d.raw(f'<rect x="{x0 + i * CW:g}" y="{y:g}" width="{CW:g}" height="22" class="{"hot" if hot else "box2"}"/>')
            d.text(x0 + i * CW + CW / 2, y + 15.5, str(v), "t-m", "middle", 11.5)

    groups = [(30, bits[0:7], "five ones"), (30 + 7 * CW + 26, bits[7:14], "four ones"), (30 + 14 * CW + 52, bits[14:17], "two ones")]
    d.text(30, 18, "17 selected bits of bit plane b (true or inverted input bits, chosen by the weight signs)", "t-2", "start", 11.5)
    outs = []
    # the 7:3 counter delivers true outputs; the stage-1 full adder delivers inverted ones and an inverter follows each
    specs = [("c1", "7:3 counter", None, "cell-pop7", [1, 0, 1], "= 5"), ("c2", "7:3 counter", None, "cell-pop7", [1, 0, 0], "= 4"),
             ("c3", "Full adder", "then 2 inverters", "cell-full-adder", [1, 0], "= 2")]
    for (x0, vals, note), (id, lab, sub, node, res, eq) in zip(groups, specs):
        w = len(vals) * CW
        cellrow(x0, 28, vals)
        d.text(x0 + w / 2, 64, note, "t-2", "middle", 11)
        bw = max(w, 108)
        bx = x0 + (w - bw) / 2
        d.box(id, bx, 84, bw, 44, lab, sub, node=node, fs=12)
        d.wire([(x0 + w / 2, 68), (x0 + w / 2, 84)], arrow="end")
        rx = x0 + w / 2 - len(res) * CW / 2
        d.wire([(x0 + w / 2, 128), (x0 + w / 2, 150)], arrow="end")
        cellrow(rx, 152, res, hot=True)
        d.text(rx + len(res) * CW + 8, 168, eq, "t-m", "start", 11.5)
        for i in range(len(res)):
            wt = len(res) - 1 - i
            d.text(rx + i * CW + CW / 2, 188, "b" if wt == 0 else f"b+{wt}", "t-m t-2", "middle", 9.5)
        outs.append((rx, res))
    d.text(30, 222, "Column b receives 1, 0, 0. Column b+1 receives 0, 0, 1. Column b+2 receives 1, 1.", "", "start", 12)
    d.text(30, 240, "Check: 1·1 + 1·2 + 2·4 = 11, the number of ones among the 17 inputs.", "t-2", "start", 12)
    return d


# ---------------------------------------------------------------- ternary matrix-vector macro
def ternary_matvec(head=False):
    if head:
        K, M, IB, OB = 96, 52, 3, 6
        s1s, s2s, s3s = "780 counters", "1,212 full adders", "572 full adders"
        cuts = ["2,340 b", "1,257 b", "704 b", "312 b"]
        s4 = "10-bit adder, shift right 2, clamp to −32..31"
        taps, nbuf = "34 of 96", "82 buffers"
        lab = "Ternary head macro, 96 inputs of 3 bits to 52 outputs of 6 bits, in four pipeline stages"
    else:
        K, M, IB, OB = 48, 96, 4, 4
        s1s, s2s, s3s = "768 counters, 384 full adders", "1,585 full adders", "578 full adders"
        cuts = ["3,072 b", "1,790 b", "1,261 b", "384 b"]
        s4 = "10-bit adder, shift right 3, clamp to 0..7, square table"
        taps, nbuf = "17 of 48", "153 buffers"
        lab = "Ternary matrix-vector macro, 48 inputs of 4 bits to 96 outputs of 4 bits, in four pipeline stages"
    ann = not head
    d = Dg(890, 346, lab + ". Each output row taps the true or the inverted copy of the input bits whose weight is plus or minus one "
                           "and no wire where the weight is zero. Stage 1 counts each bit plane with 7:3 counters. Stage 2 adds a "
                           "row constant and reduces with full adders. Stage 3 reduces to three rows. Stage 4 adds, shifts and "
                           "clamps. A register follows every stage.", min_w=780)
    YT, H = 106, 120
    YC = YT + H / 2
    X = {"s1": (270, 116), "r1": (392, 22), "s2": (424, 120), "r2": (550, 22), "s3": (582, 108), "r3": (696, 22),
         "s4": (744, 98), "r4": (848, 22)}
    # --- weight taps, drawn for three sample inputs of one row
    cap(d, 12, 56, f"one output row taps {taps} inputs", "start")
    d.text(12, 73, f"x_in: {K} inputs × {IB} bits; bit plane b shown", "t-2", "start", 11)
    y = YT + 20
    d.text(12, y + 4, "a3[b]", "t-m", "start", 11.5)
    g = gate(d, "buf", 66, y - 13, 1)
    d.wire([(54, y), g["i0"]])
    d.wire([g["o"], (X["s1"][0], y)], arrow="end")
    d.text(118, y - 6, "weight +1: true bit", "t-2", "start", 11)
    y = YT + 60
    d.text(12, y + 4, "a7[b]", "t-m", "start", 11.5)
    d.raw(f'<g class="nav" data-go="cell-inverter" tabindex="0" role="link" aria-label="Open the inverter cell">'
          f'<rect x="60" y="{y - 17:g}" width="52" height="34" class="box2"/></g>', "back")
    g = gate(d, "inv", 66, y - 13, 1)
    d.wire([(54, y), g["i0"]])
    d.wire([(112, y), (X["s1"][0], y)], arrow="end")
    d.text(118, y - 6, "weight −1: inverted bit", "t-2", "start", 11)
    y = YT + 100
    d.text(12, y + 4, "a9[b]", "t-m", "start", 11.5)
    d.wire([(54, y), (96, y)], cls="wire2", dash=True)
    d.raw(f'<path d="M92,{y - 4:g}l8,8M100,{y - 4:g}l-8,8" class="wire2"/>')
    d.text(118, y + 4, "weight 0: no cell, no wire", "t-2", "start", 11)
    # --- pipeline
    d.group(262, YT - 38, 472, H + 52)
    d.box("tree", 270, 14, 196, 40, "Compressor tree", "how the columns are reduced", cls="hot", node="popcount-tree", fs=12)
    d.wire([(368, 54), (368, YT - 38)], cls="wire2")
    d.box("s1", X["s1"][0], YT, X["s1"][1], H, "Stage 1: 7:3 counters", s1s, node="cell-pop7", ann=ann, fs=12)
    d.box("s2", X["s2"][0], YT, X["s2"][1], H, "Stage 2: add row constant, full adders", s2s, node="cell-full-adder", ann=ann, fs=12)
    d.box("s3", X["s3"][0], YT, X["s3"][1], H, "Stage 3: full adders to 3 rows", s3s, node="cell-full-adder", ann=ann, fs=12)
    d.box("s4", X["s4"][0], YT, X["s4"][1], H, "Stage 4: final add", s4, ann=ann, fs=12)
    for i, r in enumerate(("r1", "r2", "r3", "r4")):
        x, w = X[r]
        nav_bar(d, r, x, YT, w, H, "cell-flop", f"flip-flops of register {i + 1}")
        d.text(x + w / 2, YT - 8, cuts[i], "t-m", "middle", 10.5)
        if ann:
            ann_text(d, x + w / 2, YT - 22, r)
    for a, b in (("s1", "r1"), ("r1", "s2"), ("s2", "r2"), ("r2", "s3"), ("s3", "r3"), ("r3", "s4"), ("s4", "r4")):
        xa = X[a][0] + X[a][1]
        d.wire([(xa, YC), (X[b][0], YC)], arrow="end" if X[b][0] - xa > 7 else None)
    d.text(886, YT - 44, f"y_out: {M} outputs × {OB} bits", "t-m", "end", 11)
    # --- clock tree
    d.box("clk", 270, 280, 116, 50, "Clock tree", nbuf, ann=ann, fs=12)
    xe = X["r4"][0] + X["r4"][1] / 2
    d.wire([(386, 305), (xe, 305), (xe, YT + H)], cls="wire2")
    for r in ("r1", "r2", "r3"):
        x, w = X[r]
        d.wire([(x + w / 2, 305), (x + w / 2, YT + H)], cls="wire2")
        d.dot(x + w / 2, 305, cls="f-ink2")
    d.text(420, 322, "clk to every register", "t-2", "start", 11)
    return d


# ---------------------------------------------------------------- hardened matrix arrays
def matvec_tile():
    d = Dg(760, 330, "The 12-macro tile: a four by three array of the 48 by 96 matrix-vector macro wired as one serial chain. "
                     "Each macro takes 192 bits and passes the lower 192 of its 384 output bits to the next.", min_w=620)
    d.group(40, 12, 680, 286, "Hardened tile")
    d.text(142, 26.5, "324.0 × 241.92 µm", "t-m t-2", "start", 10.5)
    xs, ys = [96, 246, 396, 546], [208, 124, 40]
    for i in range(12):
        r, c = divmod(i, 4)
        d.box(f"m{i}", xs[c], ys[r], 118, 58, f"Matrix macro {i}", "48 × 96", node="ternary-matvec", fs=12)
    for r in range(3):
        for c in range(3):
            i = r * 4 + c
            d.edge(f"m{i}.r", f"m{i + 1}.l")
        if r < 2:
            y1, y2 = ys[r] + 29, ys[r + 1] + 29
            ym = ys[r] - 13
            d.wire([(xs[3] + 118, y1), (690, y1), (690, ym), (70, ym), (70, y2), (xs[0], y2)], arrow="end")
    d.wire([(8, ys[0] + 29), (xs[0], ys[0] + 29)], arrow="end")
    d.text(6, ys[0] + 21, "x_in", "t-m", "start", 10.5)
    d.text(6, ys[0] + 46, "192 b", "t-m t-2", "start", 10)
    d.wire([(xs[3] + 118, ys[2] + 29), (754, ys[2] + 29)], arrow="end")
    d.text(754, ys[2] + 21, "y_out", "t-m", "end", 10.5)
    d.text(754, ys[2] + 46, "192 b", "t-m t-2", "end", 10)
    d.text(380, 316, "Plus 1,141 buffer cells between the macros (clock tree and repeaters).", "t-2", "middle", 11.5)
    ann_text(d, 708, 30, "chain", "end")
    return d


def matvec_stack():
    d = Dg(560, 330, "The 48-macro stack: four 12-macro tiles chained in series, with a ten-buffer clock tree added above them.",
           min_w=460)
    d.group(150, 10, 300, 300, "Hardened stack")
    d.text(258, 24.5, "333.5 × 1,019.5 µm", "t-m t-2", "start", 10.5)
    ys = [236, 168, 100, 32]
    for k in range(4):
        d.box(f"t{k}", 230, ys[k], 190, 52, f"12-macro tile {k}", "12 matrix macros, 48 × 96", node="matvec-tile", fs=12)
        if k:
            d.edge(f"t{k - 1}.t", f"t{k}.b")
    d.wire([(60, ys[0] + 26), (230, ys[0] + 26)], arrow="end")
    d.text(8, ys[0] + 22, "x_in", "t-m", "start", 10.5); d.text(8, ys[0] + 36, "192 b", "t-m t-2", "start", 10)
    d.wire([(420, ys[3] + 26), (500, ys[3] + 26)], arrow="end")
    d.text(552, ys[3] + 22, "y_out", "t-m", "end", 10.5); d.text(552, ys[3] + 36, "192 b", "t-m t-2", "end", 10)
    d.box("ht", 462, 150, 92, 60, "Clock tree", "10 buffers", fs=11.5)
    d.wire([(462, 180), (440, 180)], cls="wire2")
    d.wire([(440, ys[3] + 40), (440, ys[0] + 40)], cls="wire2")
    for k in range(4):
        d.wire([(440, ys[k] + 40), (420, ys[k] + 40)], cls="wire2", arrow="end")
    ann_text(d, 160, 300, "chain", "start")
    return d


# ---------------------------------------------------------------- variation: fixed clock and boot-time clamp
# Fixed lane clock per supply and design point, from the yield model (99.95% of chips). Tuple: lane clock with the clamp, GHz;
# typical-corner clock, GHz (arithmetic: the clock with the clamp times the model's variation factor 1.4026 / 1.652 / 2.0455);
# lane clock without the clamp, GHz; lanes per channel with / without the clamp; 32-channel area at 7 nm with the clamp, mm²;
# projected 3 nm area with / without the clamp, mm²; saving.
FIXED = {
    "070": {"nc1": (1.745, 2.448, 1.599, 9, 10, 28.2, 8.8, 9.5, "−7.4%"), "nc2": (1.438, 2.017, 1.361, 11, 12, 68.9, 21.5, 22.9, "−6.2%"),
            "nc3": (1.511, 2.120, 1.420, 21, 23, 178.1, 55.6, 59.5, "−6.5%"), "nc4": (1.427, 2.002, 1.333, 22, 24, 557.6, 174.0, 185.0, "−6.0%"),
            "nc5": (1.432, 2.009, 1.329, 22, 24, 1629.7, 508.5, 538.6, "−5.6%")},
    "055": {"nc1": (0.786, 1.298, 0.659, 20, 24, 60.4, 18.8, 21.7, "−13.2%"), "nc2": (0.667, 1.102, 0.559, 24, 28, 148.3, 46.3, 52.5, "−11.9%"),
            "nc3": (0.701, 1.159, 0.582, 45, 54, 380.0, 118.5, 138.6, "−14.5%"), "nc4": (0.662, 1.094, 0.545, 48, 58, 1214.5, 378.9, 446.0, "−15.0%"),
            "nc5": (0.664, 1.098, 0.540, 48, 58, 3553.7, 1108.8, 1300.4, "−14.7%")},
    "050": {"nc1": (0.431, 0.882, 0.347, 37, 45, 104.8, 32.7, 38.5, "−14.9%"), "nc2": (0.385, 0.788, 0.293, 41, 54, 248.3, 77.5, 98.8, "−21.6%"),
            "nc3": (0.405, 0.829, 0.303, 78, 103, 653.3, 203.8, 262.0, "−22.2%"), "nc4": (0.383, 0.782, 0.283, 82, 111, 2069.8, 645.8, 851.2, "−24.1%"),
            "nc5": (0.384, 0.785, 0.279, 82, 112, 6065.9, 1892.6, 2508.8, "−24.6%")},
}


def variation():
    d = Dg(880, 478, "The fixed-clock scheme with a boot-time self-test and clamp. Every chip runs from one fixed supply and one "
                     "synchronous clock. A yield model sets the clock period from two limits: the matrix rows, with the die-wide "
                     "part of variation covered at 3.29 sigma and the row-to-row part at 2.0 sigma, and the logic that cannot be "
                     "clamped, timed at 4.8 sigma. A matrix row slower than the clock allows is found at boot by comparing its "
                     "result at one clock period with its result at two, and a clamp latch then forces that row's output to zero "
                     "through AND gates. The self-test and clamp exist as one placed and routed pilot macro. The routed lanes, "
                     "banks and top hold matrix macros without the clamp, drawn dashed.", min_w=660)
    cap(d, 14, 22, "one fixed supply and one clock for every chip", "start")
    d.box("rows", 14, 32, 226, 66, "Matrix rows", "die-wide part of variation at 3.29σ, row-to-row part at 2.0σ, plus a guardband",
          cls="box2")
    d.box("other", 14, 110, 226, 66, "Logic that cannot be clamped", "softmax, coder, normaliser, controller: timed at 4.8σ",
          cls="box2")
    d.box("clk", 318, 60, 220, 88, "Fixed clock period", "the slower of the two limits, from a yield model for 99.95% of chips; "
          "no loop adjusts it", cls="hot")
    d.wire([(240, 65), (280, 65), (280, 90), (318, 90)], arrow="end")
    d.wire([(240, 143), (280, 143), (280, 118), (318, 118)], arrow="end")
    d.box("lanes", 722, 32, 144, 320, "Routed lanes, banks and top", "hold matrix macros without the self-test and clamp; "
          "integration is not built", cls="ghost", node="lane")
    d.wire([(538, 104), (722, 104)], arrow="end")
    d.text(630, 98, "clock", "t-2", "middle", 11)
    d.group(8, 200, 700, 152, "Pilot matrix macro with self-test and clamp: placed and routed")
    d.text(698, 217, "71.82 × 71.82 µm, 15,756 cells", "t-m t-2", "end", 10.5)
    d.box("row", 22, 224, 150, 52, "Matrix row", "one of 96 adder trees", node="ternary-matvec")
    d.box("gate", 212, 224, 140, 52, "AND gates", "4 per row, 384; hold a clamped row at 0")
    d.box("reg", 392, 224, 140, 52, "Output register", "4 bits per row", node="cell-flop")
    d.box("latch", 212, 290, 140, 52, "Clamp latch", "1 per row, 96; set at boot if the row is slow")
    d.box("cmp", 392, 290, 140, 52, "Self-test compare", "one period against two")
    d.box("ref", 566, 290, 132, 52, "Reference latches", "4 bits per row")
    d.edge("row.r", "gate.l")
    d.edge("gate.r", "reg.l")
    d.edge("reg.b", "cmp.t")
    d.edge("cmp.l", "latch.r")
    d.edge("latch.t", "gate.b")
    d.wire([(532, 250), (632, 250), (632, 290)], arrow="end")
    d.edge("ref.l", "cmp.r")
    d.wire([(708, 276), (722, 276)], cls="wire2", dash=True, arrow="end", marker="ah2")
    cap(d, 14, 378, "evidence", "start")
    d.box("gls", 14, 388, 276, 60, "Gate-level boot test", "routed pilot macro, three corners, 9 of 9 pass; one row clamps in "
          "each run", cls="box2")
    d.box("spice", 302, 388, 276, 60, "SPICE on one extracted row", "27,910 transients; guardbands of +20 and +35 ps give 0 "
          "escapes in 2,000", cls="box2")
    d.box("model", 590, 388, 276, 60, "Yield model and software", "clock periods, clamp fractions and compression cost are "
          "modelled or bit-exact software", cls="box2")
    legend_line(d, 14, 468, "wire", "built: placed and routed")
    legend_line(d, 250, 468, "wire2", "not built", dash=True)
    return d


def variation_margin(dp="nc1", v="070"):
    name = "NC-" + dp[2]
    vv = int(v) / 100
    f, nom, fnc = FIXED[v][dp][:3]
    d = Dg(760, 156, f"Lane clock period of {name} at {vv:.2f} volts under the fixed clock. In order: the typical corner with "
                     f"no margin, which is arithmetic from the yield model's variation factor; the fixed clock with the "
                     f"boot-time clamp; and the fixed clock at the same yield without the clamp.", min_w=600)
    rows = [("Typical corner, no margin (arithmetic)", nom, "box2"), ("Fixed clock with the clamp", f, "hot"),
            ("Fixed clock without the clamp", fnc, "box")]
    x0, wmax = 292, 300
    pmax = 1000 / fnc
    for i, (lab, fr, cls) in enumerate(rows):
        y = 16 + i * 36
        p = 1000 / fr
        w = wmax * p / pmax
        d.text(x0 - 10, y + 16, lab, "", "end", 12)
        d.raw(f'<rect x="{x0:g}" y="{y:g}" width="{w:g}" height="24" class="{cls}"/>')
        d.text(x0 + w + 8, y + 16, f"{p:,.0f} ps  ({fr:.3f} GHz)", "t-m", "start", 11)
    wn = wmax * (1000 / nom) / pmax
    d.raw(f'<path d="M{x0 + wn:g},10V{16 + 3 * 36:g}" class="wire2" stroke-dasharray="4 3"/>')
    d.text(x0, 146, f"{name} lane clock period at {vv:.2f} V, from the yield model for 99.95% of chips", "t-2", "start", 11)
    return d


# ---------------------------------------------------------------- export
def build():
    g = {
        "x-ternary-matvec": ternary_matvec(),
        "x-ternary-matvec-head": ternary_matvec(head=True),
        "x-popcount-tree": popcount_tree(),
        "x-popcount-plane": popcount_plane(),
        "x-cell-inverter": cell_inverter(),
        "x-cell-full-adder": full_adder_tx(),
        "x-cell-full-adder-gates": full_adder_gates(),
        "x-cell-flop": flop_tx(),
        "x-cell-flop-gates": flop_gates(),
        "x-cell-sram8t": sram8t_tx(),
        "x-cell-ppgen": ppgen_tx(),
        "x-cell-ppgen-gates": ppgen_gates(),
        "x-cell-power-gate": power_gate_tx(),
        "x-cell-compressor-42": comp42(),
        "x-cell-pop7": pop7(),
        "x-matvec-tile": matvec_tile(),
        "x-matvec-stack": matvec_stack(),
        "x-variation": variation(),
        "x-variation-margin": variation_margin("nc1", "070"),
    }
    for v in FIXED:
        for dp in FIXED[v]:
            g[f"x-variation-margin-{dp}-{v}"] = variation_margin(dp, v)
    # every transistor-level schematic must draw exactly the devices its netlist lists
    want = {"x-cell-full-adder": 24, "x-cell-sram8t": 8, "x-cell-ppgen": 16, "x-cell-power-gate": 8}
    for k, n in want.items():
        assert g[k].ntx == n, f"{k}: drew {g[k].ntx} transistors, netlist has {n}"
    assert g["x-cell-flop"].ntx_bit == 16 and g["x-cell-flop"].ntx == 18, "flop: 16 per bit plus the shared clock inverter"
    assert g["x-cell-inverter"].ntx_cell == 2
    return g
