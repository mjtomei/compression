# -*- coding: utf-8 -*-
"""Block diagrams and schematics as build-time SVG.

A Dg holds boxes, groups, wires, labels and schematic symbols placed on explicit
coordinates (1 unit = 1 CSS px at full width). The same Dg renders two ways:
  mode="page":     every box that names an explorer node becomes a link to it
  mode="explorer": the box becomes a navigation target and can carry a live
                   annotation strip (area share, power share, latency)
Arrowhead markers live once per document (see MARKERS).
"""
import html

FS = 12.5
CW = 0.5

MARKERS = ('<svg width="0" height="0" style="position:absolute" aria-hidden="true" focusable="false"><defs>'
           '<marker id="ah" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
           '<path d="M0,0.6L7.4,4L0,7.4Z" class="f-ink"/></marker>'
           '<marker id="ah2" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
           '<path d="M0,0.6L7.4,4L0,7.4Z" class="f-ink2"/></marker>'
           '<marker id="aha" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
           '<path d="M0,0.6L7.4,4L0,7.4Z" class="f-accent"/></marker>'
           '<pattern id="h-ml" width="4" height="4" patternUnits="userSpaceOnUse"><circle cx="2" cy="2" r=".8" class="f-ink2"/></pattern>'
           '<pattern id="h-cir" width="5" height="5" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><line x1="0" y1="0" x2="0" y2="5" class="k-ink2" stroke-width="1"/></pattern>'
           '<pattern id="h-uarch" width="5" height="5" patternUnits="userSpaceOnUse"><path d="M0,0H5M0,0V5" class="k-ink2" stroke-width="1" fill="none"/></pattern>'
           '<pattern id="h-arch" width="5" height="5" patternUnits="userSpaceOnUse"><line x1="0" y1="1" x2="5" y2="1" class="k-ink2" stroke-width="1.2"/></pattern>'
           '<pattern id="h-acc" width="5" height="5" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><line x1="0" y1="0" x2="0" y2="5" class="k-accent" stroke-width="1.2"/></pattern>'
           '<pattern id="h-lay" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><line x1="0" y1="0" x2="0" y2="6" class="k-surface" stroke-width="1.6" stroke-opacity=".5"/></pattern>'
           '</defs></svg>')


def esc(s):
    return html.escape(str(s), quote=True)


def tw(s, fs=FS):
    return len(str(s)) * fs * CW


def wrap(text, max_w, fs=FS):
    """Greedy word wrap to a pixel width; explicit \\n always breaks."""
    out = []
    for para in str(text).split("\n"):
        cur = ""
        for word in para.split(" "):
            trial = (cur + " " + word).strip()
            if tw(trial, fs) <= max_w or not cur:
                cur = trial
            else:
                out.append(cur)
                cur = word
        out.append(cur)
    return out


class Dg:
    def __init__(self, w, h, label, min_w=None):
        self.w, self.h, self.label, self.min_w = w, h, label, min_w
        self.back, self.mid, self.front = [], [], []
        self.boxes = {}

    # ------------------------------------------------------------ primitives
    def raw(self, s, layer="mid"):
        getattr(self, layer).append(("raw", s))

    def text(self, x, y, s, cls="", anchor="start", fs=FS, layer="front", halo=False):
        a = "" if anchor == "start" else f' text-anchor="{anchor}"'
        c = (cls + (" halo" if halo else "")).strip()
        c = f' class="{c}"' if c else ""
        lines = str(s).split("\n")
        for i, ln in enumerate(lines):
            getattr(self, layer).append(("raw", f'<text x="{x:.1f}" y="{y + i * (fs + 2.5):.1f}" font-size="{fs:g}"{a}{c}>{esc(ln)}</text>'))

    def group(self, x, y, w, h, label=None, cls="grp", hatch=None, label_pos="tl"):
        """A container outline with a small mono caption."""
        fill = f' style="fill:url(#{hatch});fill-opacity:.35"' if hatch else ""
        self.back.append(("raw", f'<rect x="{x:g}" y="{y:g}" width="{w:g}" height="{h:g}" class="{cls}"{fill}/>'))
        if label:
            lx, ly, anchor = (x + 8, y + 15, "start") if label_pos == "tl" else (x + w - 8, y + 15, "end")
            if label_pos == "bl":
                lx, ly, anchor = x + 8, y + h - 7, "start"
            self.back.append(("raw", f'<text x="{lx:g}" y="{ly:g}" font-size="10.5" class="t-m t-2 cap" text-anchor="{anchor}">{esc(label.upper())}</text>'))
        return self

    def box(self, id, x, y, w, h, label, sub=None, cls="box", node=None, ann=False, fs=FS, bold=True, tip=None, shape="rect"):
        """A block. node = explorer node id it opens; ann = reserve a live annotation strip (explorer only)."""
        self.boxes[id] = (x, y, w, h)
        self.mid.append(("box", dict(id=id, x=x, y=y, w=w, h=h, label=label, sub=sub, cls=cls, node=node, ann=ann,
                                     fs=fs, bold=bold, tip=tip, shape=shape)))
        return self

    def port(self, ref):
        """'id.r', 'id.l', 'id.t', 'id.b' with optional ':frac' along the side, or an (x, y) tuple."""
        if not isinstance(ref, str):
            return ref[0], ref[1], None
        name, side = ref.rsplit(".", 1)
        frac = 0.5
        if ":" in side:
            side, fr = side.split(":")
            frac = float(fr)
        x, y, w, h = self.boxes[name]
        if side == "r":
            return x + w, y + h * frac, "h"
        if side == "l":
            return x, y + h * frac, "h"
        if side == "t":
            return x + w * frac, y, "v"
        return x + w * frac, y + h, "v"

    def edge(self, a, b, label=None, cls="wire", arrow="end", mid=None, via=None, lp=None, lfs=11, marker=None, dash=False):
        """Orthogonal wire between two ports. mid overrides the bend coordinate; via gives explicit waypoints."""
        x1, y1, o1 = self.port(a)
        x2, y2, o2 = self.port(b)
        pts = [(x1, y1)]
        if via:
            pts += list(via)
        elif o1 == "h" and o2 == "h":
            if abs(y1 - y2) > 0.5:
                mx = mid if mid is not None else (x1 + x2) / 2
                pts += [(mx, y1), (mx, y2)]
        elif o1 == "v" and o2 == "v":
            if abs(x1 - x2) > 0.5:
                my = mid if mid is not None else (y1 + y2) / 2
                pts += [(x1, my), (x2, my)]
        elif o1 == "h" and o2 == "v":
            pts += [(x2, y1)]
        elif o1 == "v" and o2 == "h":
            pts += [(x1, y2)]
        elif o1 is None or o2 is None:
            pass
        pts.append((x2, y2))
        self.wire(pts, label=label, cls=cls, arrow=arrow, lp=lp, lfs=lfs, marker=marker, dash=dash)
        return self

    def wire(self, pts, label=None, cls="wire", arrow=None, lp=None, lfs=11, marker=None, dash=False, layer="mid"):
        d = "M" + "L".join(f"{x:.1f},{y:.1f}" for x, y in pts)
        mk = marker or {"wire": "ah", "wire2": "ah2", "hotln": "aha"}.get(cls.split()[0], "ah")
        m = ""
        if arrow in ("end", "both"):
            m += f' marker-end="url(#{mk})"'
        if arrow in ("start", "both"):
            m += f' marker-start="url(#{mk})"'
        ds = ' stroke-dasharray="4 3"' if dash else ""
        getattr(self, layer).append(("raw", f'<path d="{d}" class="{cls}"{m}{ds}/>'))
        if label:
            if lp is None:
                best, bl = None, -1
                for (xa, ya), (xb, yb) in zip(pts, pts[1:]):
                    ln = abs(xb - xa) + abs(yb - ya)
                    if ln > bl:
                        bl, best = ln, ((xa + xb) / 2, (ya + yb) / 2, abs(xb - xa) >= abs(yb - ya))
                lx, ly, horiz = best
                lp = (lx, ly - 5, "middle") if horiz else (lx + 5, ly + 4, "start")
            self.text(lp[0], lp[1], label, "t-2", lp[2] if len(lp) > 2 else "middle", lfs, halo=True)
        return self

    def dot(self, x, y, cls="f-ink"):
        self.front.append(("raw", f'<circle cx="{x:g}" cy="{y:g}" r="2.6" class="{cls}"/>'))
        return self

    def dim(self, x1, y1, x2, y2, label, off=0):
        """A dimension line with end ticks and a centred label."""
        horiz = abs(y1 - y2) < 0.5
        if horiz:
            self.raw(f'<path d="M{x1:g},{y1 - 4:g}v8M{x2:g},{y2 - 4:g}v8M{x1:g},{y1:g}H{x2:g}" class="dim"/>', "front")
            self.text((x1 + x2) / 2, y1 - 5 + off, label, "t-2 t-m", "middle", 10.5, halo=True)
        else:
            self.raw(f'<path d="M{x1 - 4:g},{y1:g}h8M{x2 - 4:g},{y2:g}h8M{x1:g},{y1:g}V{y2:g}" class="dim"/>', "front")
            self.front.append(("raw", f'<text transform="translate({x1 - 6 + off:g},{(y1 + y2) / 2:g}) rotate(-90)" text-anchor="middle" font-size="10.5" class="t-2 t-m halo">{esc(label)}</text>'))
        return self

    # ------------------------------------------------------------ rendering
    def _box(self, b, mode, page_prefix):
        x, y, w, h = b["x"], b["y"], b["w"], b["h"]
        cls = b["cls"]
        if b["shape"] == "round":
            shape = f'<rect x="{x:g}" y="{y:g}" width="{w:g}" height="{h:g}" rx="{min(h, w) / 2:g}" class="{cls}"/>'
        elif b["shape"] == "mem":   # memory array: box with a ruled left edge
            shape = (f'<rect x="{x:g}" y="{y:g}" width="{w:g}" height="{h:g}" class="{cls}"/>'
                     f'<path d="M{x + 6:g},{y:g}v{h:g}" class="k-ink" stroke-width="1" fill="none"/>')
        else:
            shape = f'<rect x="{x:g}" y="{y:g}" width="{w:g}" height="{h:g}" class="{cls}"/>'
        lines = wrap(b["label"], w - 12, b["fs"])
        subs = wrap(b["sub"], w - 10, b["fs"] - 1.5) if b["sub"] else []
        ann = b["ann"] and mode == "explorer"
        lh, sh = b["fs"] + 2.5, b["fs"] + 0.5
        total = len(lines) * lh + len(subs) * sh + (15 if ann else 0)
        ty = y + (h - total) / 2 + b["fs"] - 1
        t = []
        for ln in lines:
            t.append(f'<text x="{x + w / 2:.1f}" y="{ty:.1f}" font-size="{b["fs"]:g}" text-anchor="middle"'
                     f'{" class=t-b" if b["bold"] else ""}>{esc(ln)}</text>')
            ty += lh
        for ln in subs:
            t.append(f'<text x="{x + w / 2:.1f}" y="{ty - 1:.1f}" font-size="{b["fs"] - 1.5:g}" text-anchor="middle" class="t-2">{esc(ln)}</text>')
            ty += sh
        if ann:
            t.append(f'<text x="{x + w / 2:.1f}" y="{y + h - 6:.1f}" font-size="10.5" text-anchor="middle" class="t-m ann" data-ann="{esc(b["id"])}"></text>')
        inner = shape + "".join(t)
        tip = f' data-tip="{esc(b["tip"])}"' if b["tip"] else ""
        if b["node"]:
            if mode == "explorer":
                return (f'<g class="nav" data-go="{esc(b["node"])}" data-box="{esc(b["id"])}" tabindex="0" role="link" '
                        f'aria-label="Open {esc(b["label"])}"{tip}>{inner}</g>')
            return (f'<a class="nav" href="{page_prefix}#{esc(b["node"])}" data-x="{esc(b["node"])}" '
                    f'aria-label="{esc(b["label"])}: open in the explorer"{tip}>{inner}</a>')
        return f'<g data-box="{esc(b["id"])}"{tip}>{inner}</g>'

    def svg(self, mode="page", page_prefix="explorer.html"):
        out = []
        for layer in (self.back, self.mid, self.front):
            for kind, item in layer:
                out.append(item if kind == "raw" else self._box(item, mode, page_prefix))
        mw = f' style="min-width:{self.min_w}px"' if self.min_w else ""
        return (f'<svg viewBox="0 0 {self.w:g} {self.h:g}" width="{self.w:g}" height="{self.h:g}" role="img" '
                f'aria-label="{esc(self.label)}" class="dg"{mw}>' + "".join(out) + "</svg>")


# ---------------------------------------------------------------- schematic symbols
# Every symbol returns a dict of named pin coordinates so wires can attach to them.
def gate(d, kind, x, y, n_in=2, label=None, w=34, h=None, bubble=None):
    """Distinctive-shape logic gate with inputs on the left and the output on the right; (x, y) is the top-left."""
    h = h or max(26, 12 * n_in + 2)
    cy = y + h / 2
    neg = kind in ("nand", "nor", "xnor", "inv") if bubble is None else bubble
    base = {"nand": "and", "nor": "or", "xnor": "xor", "inv": "buf"}.get(kind, kind)
    if base == "and":
        p = f'M{x:g},{y:g}h{w - h / 2:g}a{h / 2:g},{h / 2:g} 0 0 1 0,{h:g}h{-(w - h / 2):g}Z'
    elif base in ("or", "xor"):
        p = (f'M{x:g},{y:g}q{w * 0.55:g},0 {w:g},{h / 2:g}q{-w * 0.45:g},{h / 2:g} {-w:g},{h / 2:g}'
             f'q{w * 0.22:g},{-h / 2:g} 0,{-h:g}Z')
    elif base == "buf":
        p = f'M{x:g},{y:g}L{x + w:g},{cy:g}L{x:g},{y + h:g}Z'
    else:
        p = f'M{x:g},{y:g}h{w:g}v{h:g}h{-w:g}Z'
    s = f'<path d="{p}" class="sym"/>'
    if base == "xor":
        s += f'<path d="M{x - 5:g},{y:g}q{w * 0.22:g},{h / 2:g} 0,{h:g}" class="sym" style="fill:none"/>'
    ox = x + w
    if neg:
        s += f'<circle cx="{x + w + 3.5:g}" cy="{cy:g}" r="3.5" class="sym"/>'
        ox = x + w + 7
    if label:
        s += f'<text x="{x + w * (0.42 if base != "buf" else 0.32):g}" y="{cy + 3.5:g}" font-size="9.5" text-anchor="middle" class="t-m">{esc(label)}</text>'
    d.raw(s)
    pins = {"o": (ox, cy)}
    inset = {"or": 0.13, "xor": 0.13}.get(base, 0.0) * w
    for i in range(n_in):
        py = y + h * (i + 0.5) / n_in if n_in > 1 else cy
        dx = inset * (1 - abs((py - cy) / (h / 2)) ** 2) if inset else 0
        pins[f"i{i}"] = (x + dx - (5 if base == "xor" else 0), py)
    return pins


def block(d, x, y, w, h, title, pins_l=(), pins_r=(), pins_t=(), pins_b=(), cls="sym", clk=None, sub=None):
    """A rectangular schematic symbol (adder cell, flop, mux, memory) with named pins on each side."""
    s = f'<rect x="{x:g}" y="{y:g}" width="{w:g}" height="{h:g}" class="{cls}"/>'
    s += f'<text x="{x + w / 2:g}" y="{y + h / 2 + (0 if sub else 4):g}" font-size="11" text-anchor="middle" class="t-b">{esc(title)}</text>'
    if sub:
        s += f'<text x="{x + w / 2:g}" y="{y + h / 2 + 13:g}" font-size="9.5" text-anchor="middle" class="t-2 t-m">{esc(sub)}</text>'
    pins = {}
    for side, names in (("l", pins_l), ("r", pins_r), ("t", pins_t), ("b", pins_b)):
        n = len(names)
        for i, nm in enumerate(names):
            f = (i + 0.5) / n
            if side == "l":
                px, py, tx, ty, a = x, y + h * f, x + 4, y + h * f + 3.5, "start"
            elif side == "r":
                px, py, tx, ty, a = x + w, y + h * f, x + w - 4, y + h * f + 3.5, "end"
            elif side == "t":
                px, py, tx, ty, a = x + w * f, y, x + w * f, y + 11, "middle"
            else:
                px, py, tx, ty, a = x + w * f, y + h, x + w * f, y + h - 4, "middle"
            if nm:
                pins[nm] = (px, py)
                if not nm.startswith("_"):
                    s += f'<text x="{tx:g}" y="{ty:g}" font-size="9.5" text-anchor="{a}" class="t-m t-2">{esc(nm)}</text>'
    if clk:
        cx, cyy = x, y + h * clk
        s += f'<path d="M{cx:g},{cyy - 5:g}l7,5l-7,5" class="sym" style="fill:none"/>'
        pins["clk"] = (cx, cyy)
    d.raw(s)
    return pins


def mos(d, kind, x, y, label=None, name=None, flip=False, w=1):
    """A MOSFET with a vertical channel. (x, y) is the centre of the channel; gate on the left (right if flip).
    Pins: g (gate), d (top for nMOS, bottom for pMOS is the convention used here: s toward its rail)."""
    sgn = -1 if flip else 1
    gx = x - sgn * 9          # gate plate
    px = x - sgn * 4          # channel plate
    s = f'<path d="M{px:g},{y - 9:g}V{y + 9:g}" class="sym" style="fill:none;stroke-width:1.6"/>'
    s += f'<path d="M{gx:g},{y - 8:g}V{y + 8:g}" class="sym" style="fill:none"/>'
    s += f'<path d="M{px:g},{y - 6:g}H{x + sgn * 4:g}V{y - 14:g}M{px:g},{y + 6:g}H{x + sgn * 4:g}V{y + 14:g}" class="sym" style="fill:none"/>'
    gate_x = gx - sgn * 10
    if kind == "p":
        s += f'<circle cx="{gx - sgn * 3.5:g}" cy="{y:g}" r="3" class="sym"/>'
        s += f'<path d="M{gx - sgn * 6.5:g},{y:g}H{gate_x:g}" class="sym" style="fill:none"/>'
    else:
        s += f'<path d="M{gx:g},{y:g}H{gate_x:g}" class="sym" style="fill:none"/>'
    if label:
        s += f'<text x="{x + sgn * 9:g}" y="{y + 3.5:g}" font-size="9.5" text-anchor="{"start" if sgn > 0 else "end"}" class="t-m t-2">{esc(label)}</text>'
    d.raw(s)
    top, bot = (x + sgn * 4, y - 14), (x + sgn * 4, y + 14)
    return {"g": (gate_x, y), "top": top, "bot": bot, "s": top if kind == "p" else bot, "d": bot if kind == "p" else top}


def rail(d, x1, x2, y, name, cls="k-ink"):
    d.raw(f'<path d="M{x1:g},{y:g}H{x2:g}" class="{cls}" style="fill:none;stroke-width:1.6"/>')
    d.text(x1 - 5, y + 4, name, "t-m t-2", "end", 10)


def pin(d, x, y, name, side="l", cls="t-m"):
    """A named terminal: a short stub with its net name."""
    if side == "l":
        d.text(x - 4, y + 3.5, name, cls, "end", 10.5)
    elif side == "r":
        d.text(x + 4, y + 3.5, name, cls, "start", 10.5)
    elif side == "t":
        d.text(x, y - 5, name, cls, "middle", 10.5)
    else:
        d.text(x, y + 13, name, cls, "middle", 10.5)
    return (x, y)
