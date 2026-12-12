# -*- coding: utf-8 -*-
"""Static SVG charts shared by the monograph and the explorer.

One visual system for every chart: thin marks, hairline solid grid, 2 px surface
gaps between touching fills, a 2 px surface ring on markers, a legend whenever
two or more series are drawn, selective direct labels, hover/focus read-outs via
data-tip, and a table view generated from the same spec that drew the marks.

Colours are token names (nc1..nc5, s1..s4, mute, accent, ink, good, warn, crit);
they resolve to CSS classes so light and dark themes swap in one place.
"""
import html
import math

FS = 12.5          # base font size in viewBox units (1 unit = 1 CSS px at full width)
CW = 0.5           # mean glyph width of the condensed UI face, in em
W_TEXT, W_WIDE = 608, 920


def esc(s):
    return html.escape(str(s), quote=True)


def tw(s, fs=FS):
    return len(str(s)) * fs * CW


def fnum(v, spec="{:g}"):
    if v is None:
        return "–"
    if isinstance(v, str):
        return v
    return spec.format(v).replace("-", "−")


class Scale:
    def __init__(self, d0, d1, r0, r1, log=False):
        self.d0, self.d1, self.r0, self.r1, self.log = d0, d1, r0, r1, log

    def __call__(self, v):
        if self.log:
            t = (math.log10(v) - math.log10(self.d0)) / (math.log10(self.d1) - math.log10(self.d0))
        else:
            t = (v - self.d0) / (self.d1 - self.d0) if self.d1 != self.d0 else 0.0
        return self.r0 + t * (self.r1 - self.r0)


def _nice_step(span, n):
    raw = span / max(n, 1)
    mag = 10 ** math.floor(math.log10(raw))
    for m in (1, 2, 2.5, 5, 10):
        if raw <= m * mag * 1.0000001:
            return m * mag
    return 10 * mag


def ticks_linear(lo, hi, n=5):
    step = _nice_step(hi - lo, n)
    v = math.ceil(lo / step - 1e-9) * step
    out = []
    while v <= hi + step * 1e-6:
        out.append(round(v, 10))
        v += step
    return out


def ticks_log(lo, hi):
    out = []
    e = math.floor(math.log10(lo))
    while 10 ** e <= hi * 1.0001:
        for m in (1, 2, 5):
            v = m * 10 ** e
            if lo * 0.999 <= v <= hi * 1.001:
                out.append(v)
        e += 1
    return out


def _axis(spec, values, pad=0.06, zero=False):
    """Resolve an axis spec against data: returns (lo, hi, ticks, log, fmt, label)."""
    spec = dict(spec or {})
    log = spec.get("scale") == "log"
    vals = [v for v in values if v is not None]
    lo = spec.get("min")
    hi = spec.get("max")
    if lo is None:
        lo = 0.0 if (zero and not log) else min(vals)
        if not zero and not log:
            lo -= (max(vals) - min(vals)) * pad
        if log:
            lo = min(vals) / 1.25
    if hi is None:
        hi = max(vals) * (1.25 if log else 1.0)
        if not log:
            hi += (max(vals) - (0 if zero else min(vals))) * pad
    ticks = spec.get("ticks") or (ticks_log(lo, hi) if log else ticks_linear(lo, hi, spec.get("n", 5)))
    if "min" not in spec and not log and ticks:
        lo = min(lo, ticks[0])
    if "max" not in spec and not log and ticks:
        step = ticks[1] - ticks[0] if len(ticks) > 1 else 1
        if hi > ticks[-1] + step * 1e-6:
            ticks.append(round(ticks[-1] + step, 10))
        hi = max(hi, ticks[-1])
    return lo, hi, ticks, log, spec.get("fmt", "{:g}"), spec.get("label", "")


class Svg:
    def __init__(self, w, h, label, min_w=None):
        self.w, self.h, self.label, self.min_w = w, h, label, min_w
        self.o = []

    def add(self, s):
        self.o.append(s)

    def text(self, x, y, s, cls="", anchor="start", fs=FS, extra=""):
        a = "" if anchor == "start" else f' text-anchor="{anchor}"'
        c = f' class="{cls}"' if cls else ""
        self.o.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{fs:g}"{a}{c}{extra}>{esc(s)}</text>')

    def line(self, x1, y1, x2, y2, cls):
        self.o.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" class="{cls}"/>')

    def out(self):
        mw = f' style="min-width:{self.min_w}px"' if self.min_w else ""
        return (f'<svg viewBox="0 0 {self.w:g} {self.h:g}" width="{self.w:g}" height="{self.h:g}" role="img" '
                f'aria-label="{esc(self.label)}"{mw}>' + "".join(self.o) + "</svg>")


def _mark(tip, inner, focus=True, go=None):
    """Wrap a mark and its enlarged hit area; hover and keyboard focus read the same tip."""
    t = f' tabindex="0"' if focus else ""
    g = f' data-go="{esc(go)}"' if go else ""
    return f'<g class="m" data-tip="{esc(tip)}" role="img" aria-label="{esc(tip)}"{t}{g}>{inner}</g>'


def legend(items):
    """items: [(name, color, kind)] with kind in rect|line|dot|sq."""
    if len(items) < 2:
        return ""
    li = []
    for name, color, kind in items:
        k = {"line": " line", "dot": " dot"}.get(kind, "")
        li.append(f'<li><i class="b-{color}{k}"></i>{esc(name)}</li>')
    return '<ul class="legend">' + "".join(li) + "</ul>"


def table_view(headers, rows, num_from=1):
    th = "".join(f'<th{" class=n" if i >= num_from else ""}>{esc(h)}</th>' for i, h in enumerate(headers))
    body = []
    for r in rows:
        tds = "".join((f"<th>{esc(c)}</th>" if i == 0 else f'<td{" class=n" if i >= num_from else ""}>{esc(c)}</td>')
                      for i, c in enumerate(r))
        body.append(f"<tr>{tds}</tr>")
    return ('<details class="tv"><summary>Data table</summary><div class="tbl"><div class="scroll"><table>'
            f"<thead><tr>{th}</tr></thead><tbody>{''.join(body)}</tbody></table></div></div></details>")


def _rbar_h(x0, x1, y, h, r=4):
    """Horizontal bar from baseline x0 to x1: square at the baseline, rounded at the data end."""
    if x1 < x0:
        x0, x1 = x1, x0
        r = min(r, (x1 - x0) / 2, h / 2)
        return (f"M{x1:.1f},{y:.1f}H{x0 + r:.1f}a{r:g},{r:g} 0 0 0 {-r:g},{r:g}V{y + h - r:.1f}"
                f"a{r:g},{r:g} 0 0 0 {r:g},{r:g}H{x1:.1f}Z")
    r = max(0.0, min(r, (x1 - x0) / 2, h / 2))
    return (f"M{x0:.1f},{y:.1f}H{x1 - r:.1f}a{r:g},{r:g} 0 0 1 {r:g},{r:g}V{y + h - r:.1f}"
            f"a{r:g},{r:g} 0 0 1 {-r:g},{r:g}H{x0:.1f}Z")


def _rbar_v(x, y0, y1, w, r=4):
    """Column from baseline y0 up (or down) to y1."""
    if y1 > y0:  # negative value, grows downward
        r = max(0.0, min(r, (y1 - y0) / 2, w / 2))
        return (f"M{x:.1f},{y0:.1f}V{y1 - r:.1f}a{r:g},{r:g} 0 0 0 {r:g},{r:g}H{x + w - r:.1f}"
                f"a{r:g},{r:g} 0 0 0 {r:g},{-r:g}V{y0:.1f}Z")
    r = max(0.0, min(r, (y0 - y1) / 2, w / 2))
    return (f"M{x:.1f},{y0:.1f}V{y1 + r:.1f}a{r:g},{r:g} 0 0 1 {r:g},{-r:g}H{x + w - r:.1f}"
            f"a{r:g},{r:g} 0 0 1 {r:g},{r:g}V{y0:.1f}Z")


def _refs_v(s, spec, sx, top, bottom):
    for ref in spec.get("ref", []) or []:
        x = sx(ref["value"])
        s.line(x, top - 4, x, bottom, "k-ink2 refln")
        if ref.get("label"):
            anchor = ref.get("anchor", "start")
            dx = 4 if anchor == "start" else -4
            s.text(x + dx, top + 6, ref["label"], "t-2", anchor, FS - 1.5)


# ---------------------------------------------------------------- horizontal bars
def hbar(spec):
    W = spec.get("w", W_TEXT)
    fmt = spec.get("fmt", "{:.2f}")
    unit = spec.get("unit", "")
    series = spec.get("series")
    rows = spec["rows"]
    n_s = len(series) if series else 1
    bar_h = spec.get("bar_h", 14 if n_s == 1 else 10)
    pitch = n_s * bar_h + (n_s - 1) * 2 + spec.get("row_gap", 10)
    vals = []
    for r in rows:
        if "head" in r:
            continue
        vals += r["values"] if series else [r["value"]]
    lo, hi, ticks, log, tfmt, xlabel = _axis(spec.get("x"), vals, zero=True)
    lab_w = spec.get("label_w") or max([tw(r.get("label", "")) + (tw(r["sub"], FS - 1.5) + 8 if r.get("sub") else 0)
                                        for r in rows if "head" not in r] + [40]) + 10
    val_w = max(tw(fnum(v, fmt) + unit) for v in vals if v is not None) + 10
    ml, mr, mt = lab_w, val_w + 6, 10
    mb = 24 + (16 if xlabel else 0)
    heights = [22 if "head" in r else pitch for r in rows]
    H = mt + sum(heights) + mb
    s = Svg(W, H, spec.get("aria", xlabel or "bar chart"), spec.get("min_w", 440))
    sx = Scale(lo, hi, ml, W - mr, log)
    plot_b = mt + sum(heights)
    for t in ticks:
        x = sx(t)
        s.line(x, mt, x, plot_b, "grid")
        s.text(x, plot_b + 15, fnum(t, tfmt), "t-2", "middle", FS - 1)
    if xlabel:
        s.text((ml + W - mr) / 2, H - 5, xlabel, "t-2", "middle", FS - 0.5)
    _refs_v(s, spec, sx, mt, plot_b)
    y = mt
    trows = []
    for r, hh in zip(rows, heights):
        if "head" in r:
            s.text(0, y + 15, r["head"].upper(), "t-2 t-m", "start", FS - 2.5, ' letter-spacing=".06em"')
            y += hh
            continue
        cy = y + pitch / 2
        s.text(ml - 10, cy + 4, r["label"], "t-b" if r.get("bold") else "", "end")
        if r.get("sub"):
            s.text(ml - 10 - tw(r["label"]) - 8, cy + 4, r["sub"], "t-2", "end", FS - 1.5)
        vs = r["values"] if series else [r["value"]]
        by = y + (pitch - (n_s * bar_h + (n_s - 1) * 2)) / 2
        for i, v in enumerate(vs):
            if v is None:
                by += bar_h + 2
                continue
            color = (series[i]["color"] if series else r.get("color", "mute"))
            x0, x1 = sx(max(lo, 0) if not log else lo), sx(v)
            name = f'{r["label"]} · {series[i]["name"]}' if series else r["label"]
            tip = r.get("tip") or f'{name}: {fnum(v, fmt)}{unit}'
            inner = (f'<rect class="hit" x="{ml:.1f}" y="{by - 1:.1f}" width="{W - mr - ml:.1f}" height="{bar_h + 2:g}"/>'
                     f'<path class="mk f-{color}" d="{_rbar_h(x0, x1, by, bar_h)}"/>')
            s.add(_mark(tip, inner, focus=len(vals) <= 30))
            if spec.get("labels", True):
                s.text(x1 + 5, by + bar_h / 2 + 4, fnum(v, fmt) + unit, "t-b" if r.get("bold") else "", "start",
                       FS - 0.5 if n_s == 1 else FS - 2)
            by += bar_h + 2
        trows.append([r["label"]] + [fnum(v, fmt) + unit for v in vs])
        y += hh
    s.line(sx(max(lo, 0) if not log else lo), mt, sx(max(lo, 0) if not log else lo), plot_b, "axis")
    leg = legend([(x["name"], x["color"], "rect") for x in series]) if series else ""
    heads = [spec.get("row_name", "")] + ([x["name"] for x in series] if series else [spec.get("value_name", xlabel or "Value")])
    return leg + s.out(), table_view(heads, trows)


# ---------------------------------------------------------------- grouped columns
def col(spec):
    W = spec.get("w", W_TEXT)
    H = spec.get("h", 270)
    fmt = spec.get("fmt", "{:.2f}")
    unit = spec.get("unit", "")
    cats, series = spec["cats"], spec["series"]
    vals = [v for sr in series for v in sr["values"] if v is not None]
    lo, hi, ticks, log, tfmt, ylabel = _axis(spec.get("y"), vals, zero=True)
    ml = max(tw(fnum(t, tfmt), FS - 1) for t in ticks) + 12 + (16 if ylabel else 0)
    band = (W - ml - 8) / len(cats)
    rot = max(tw(c, FS - 1) for c in cats) > band - 6
    longest = max(tw(c, FS - 1) for c in cats)
    mb = (longest * 0.64 + 16) if rot else 24
    refs = spec.get("ref", []) or []
    mt, mr = 14, max([8] + [tw(r.get("label", ""), FS - 1.5) + 12 for r in refs])
    band = (W - ml - mr) / len(cats)
    s = Svg(W, H + mb - 24, spec.get("aria", ylabel or "column chart"), spec.get("min_w", 440))
    Hh = H + mb - 24
    sy = Scale(lo, hi, Hh - mb, mt, log)
    for t in ticks:
        y = sy(t)
        s.line(ml, y, W - mr, y, "grid")
        s.text(ml - 6, y + 4, fnum(t, tfmt), "t-2", "end", FS - 1)
    if ylabel:
        s.add(f'<text transform="translate(11,{(mt + Hh - mb) / 2:.1f}) rotate(-90)" text-anchor="middle" '
              f'font-size="{FS - 0.5:g}" class="t-2">{esc(ylabel)}</text>')
    n_s = len(series)
    bw = max(3.0, min(24.0 if n_s == 1 else 16.0, (band - 10 - 2 * (n_s - 1)) / n_s))
    gw = n_s * bw + (n_s - 1) * 2
    base = sy(max(lo, 0) if not log else lo)
    label_mode = spec.get("labels", "all" if len(cats) * n_s <= 14 else "none")
    for ci, c in enumerate(cats):
        cx = ml + band * (ci + 0.5)
        x = cx - gw / 2
        tip_lines = [c] + [f'{sr["name"]}: {fnum(sr["values"][ci], fmt)}{unit}' for sr in series]
        inner = f'<rect class="hit" x="{ml + band * ci:.1f}" y="{mt}" width="{band:.1f}" height="{Hh - mb - mt:.1f}"/>'
        for sr in series:
            v = sr["values"][ci]
            if v is not None:
                inner += f'<path class="mk f-{sr["color"]}" d="{_rbar_v(x, base, sy(v), bw)}"/>'
            x += bw + 2
        s.add(_mark("\n".join(tip_lines), inner, focus=len(cats) <= 30))
        if label_mode == "all":
            x = cx - gw / 2
            for sr in series:
                v = sr["values"][ci]
                if v is not None:
                    s.text(x + bw / 2, min(sy(v), base) - 4, fnum(v, fmt), "", "middle", FS - 2.5)
                x += bw + 2
        if rot:
            s.add(f'<text transform="translate({cx + 3:.1f},{Hh - mb + 12:.1f}) rotate(-40)" text-anchor="end" '
                  f'font-size="{FS - 1:g}" class="t-2">{esc(c)}</text>')
        else:
            s.text(cx, Hh - mb + 15, c, "t-2", "middle", FS - 1)
    for ref in spec.get("ref", []) or []:
        y = sy(ref["value"])
        s.line(ml, y, W - mr + 4, y, "k-ink2 refln")
        if ref.get("label"):
            s.text(W - mr + 7, y + 4, ref["label"], "t-2", "start", FS - 1.5)
    s.line(ml, base, W - mr, base, "axis")
    leg = legend([(x["name"], x["color"], "rect") for x in series])
    trows = [[c] + [fnum(sr["values"][i], fmt) + unit for sr in series] for i, c in enumerate(cats)]
    return leg + s.out(), table_view([spec.get("cat_name", "")] + [x["name"] for x in series], trows)


# ---------------------------------------------------------------- lines
def _spread(items, min_gap, lo, hi):
    """items: list of [y, payload]; nudge apart so neighbours are >= min_gap, staying in [lo, hi]."""
    items = sorted(items, key=lambda t: t[0])
    for i in range(1, len(items)):
        if items[i][0] - items[i - 1][0] < min_gap:
            items[i][0] = items[i - 1][0] + min_gap
    over = items[-1][0] - hi if items else 0
    if over > 0:
        items[-1][0] -= over
        for i in range(len(items) - 2, -1, -1):
            if items[i + 1][0] - items[i][0] < min_gap:
                items[i][0] = items[i + 1][0] - min_gap
    return items


def line(spec):
    W = spec.get("w", W_TEXT)
    H = spec.get("h", 280)
    fmt = spec.get("fmt", "{:.2f}")
    unit = spec.get("unit", "")
    series = spec["series"]
    xs = spec.get("x", {})
    cats = xs.get("cats")
    pts = []
    for sr in series:
        if "values" in sr:
            sr["_p"] = [(i, v) for i, v in enumerate(sr["values"]) if v is not None]
        else:
            sr["_p"] = [(p[0], p[1]) for p in sr["points"] if p[1] is not None]
        pts += sr["_p"]
    ylo, yhi, yt, ylog, yfmt, ylabel = _axis(spec.get("y"), [p[1] for p in pts], zero=spec.get("zero", False))
    end_labels = spec.get("end_labels", True)
    mr = (max(tw(sr["name"]) for sr in series) + 16) if end_labels else 12
    ml = max(tw(fnum(t, yfmt), FS - 1) for t in yt) + 12 + (16 if ylabel else 0)
    mt, mb = 14, 26 + (16 if xs.get("label") else 0)
    s = Svg(W, H, spec.get("aria", ylabel or "line chart"), spec.get("min_w", 440))
    sy = Scale(ylo, yhi, H - mb, mt, ylog)
    if cats:
        pad = spec.get("x_pad", 18)
        sx = Scale(0, max(1, len(cats) - 1), ml + pad, W - mr - pad)
        xt = list(range(len(cats)))
        xl = cats
    else:
        xlo, xhi, xt, xlog, xfmt, _ = _axis(xs, [p[0] for p in pts])
        sx = Scale(xlo, xhi, ml, W - mr, xlog)
        xl = [fnum(t, xfmt) for t in xt]
    for t in yt:
        y = sy(t)
        s.line(ml, y, W - mr, y, "grid")
        s.text(ml - 6, y + 4, fnum(t, yfmt), "t-2", "end", FS - 1)
    for t, lab in zip(xt, xl):
        s.text(sx(t), H - mb + 16, lab, "t-2", "middle", FS - 1)
    s.line(ml, H - mb, W - mr, H - mb, "axis")
    if xs.get("label"):
        s.text((ml + W - mr) / 2, H - 5, xs["label"], "t-2", "middle", FS - 0.5)
    if ylabel:
        s.add(f'<text transform="translate(11,{(mt + H - mb) / 2:.1f}) rotate(-90)" text-anchor="middle" '
              f'font-size="{FS - 0.5:g}" class="t-2">{esc(ylabel)}</text>')
    for ref in spec.get("ref", []) or []:
        y = sy(ref["value"])
        s.line(ml, y, W - mr, y, "k-ink2 refln")
        if ref.get("label"):
            s.text(ml + 4, y - 4, ref["label"], "t-2", "start", FS - 1.5)
    for sr in series:
        d = " ".join(f'{"M" if i == 0 else "L"}{sx(x):.1f},{sy(y):.1f}' for i, (x, y) in enumerate(sr["_p"]))
        dash = (' stroke-dasharray="%s"' % (sr["dash"] if isinstance(sr["dash"], str) else "5 4")) if sr.get("dash") else ""
        s.add(f'<path class="ln k-{sr["color"]}" d="{d}"{dash}/>')
    for sr in series:
        for x, y in sr["_p"]:
            s.add(f'<circle class="f-{sr["color"]} ring" cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="4"/>')
    # one read-out per x position, listing every series there
    xset = sorted({p[0] for p in pts})
    for i, x in enumerate(xset):
        left = (sx(xset[i - 1]) + sx(x)) / 2 if i else ml
        right = (sx(x) + sx(xset[i + 1])) / 2 if i < len(xset) - 1 else W - mr
        head = (cats[x] if cats else fnum(x, xs.get("fmt", "{:g}"))) + (f' {xs["unit"]}' if xs.get("unit") else "")
        lines = [head]
        for sr in series:
            for px, py in sr["_p"]:
                if px == x:
                    lines.append(f'{sr["name"]}: {fnum(py, fmt)}{unit}')
        inner = (f'<rect class="hit" x="{left:.1f}" y="{mt}" width="{right - left:.1f}" height="{H - mb - mt:.1f}"/>'
                 f'<line class="xh" x1="{sx(x):.1f}" y1="{mt}" x2="{sx(x):.1f}" y2="{H - mb:.1f}"/>')
        s.add(_mark("\n".join(lines), inner, focus=len(xset) <= 30).replace('class="m"', 'class="m xcol"'))
    if end_labels:
        ends = [[sy(sr["_p"][-1][1]), sr] for sr in series if sr["_p"]]
        for y, sr in _spread(ends, 13, mt + 4, H - mb):
            x_end, y_end = sx(sr["_p"][-1][0]), sy(sr["_p"][-1][1])
            if abs(y - y_end) > 3:
                s.add(f'<path class="wire2" d="M{x_end + 6:.1f},{y_end:.1f}L{x_end + 11:.1f},{y:.1f}"/>')
            s.text(x_end + 13, y + 4, sr["name"], "", "start", FS - 0.5)
    leg = legend([(x["name"], x["color"], "line") for x in series])
    heads = [xs.get("label", "x")] + [x["name"] for x in series]
    trows = []
    for x in xset:
        row = [cats[x] if cats else fnum(x, xs.get("fmt", "{:g}"))]
        for sr in series:
            m = [py for px, py in sr["_p"] if px == x]
            row.append(fnum(m[0], fmt) + unit if m else "–")
        trows.append(row)
    return leg + s.out(), table_view(heads, trows)


# ---------------------------------------------------------------- scatter (Pareto)
_LP = {"r": (9, 4, "start"), "l": (-9, 4, "end"), "t": (0, -10, "middle"), "b": (0, 19, "middle"),
       "tr": (7, -8, "start"), "tl": (-7, -8, "end"), "br": (7, 16, "start"), "bl": (-7, 16, "end")}


def _shape(kind, x, y, cls, r=5):
    if kind == "sq":
        return f'<rect class="{cls} ring" x="{x - r + 0.5:.1f}" y="{y - r + 0.5:.1f}" width="{2 * r - 1:g}" height="{2 * r - 1:g}"/>'
    if kind == "di":
        return f'<path class="{cls} ring" d="M{x:.1f},{y - r - 1:.1f}l{r + 1:g},{r + 1:g}l{-r - 1:g},{r + 1:g}l{-r - 1:g},{-r - 1:g}Z"/>'
    if kind == "tri":
        return f'<path class="{cls} ring" d="M{x:.1f},{y - r - 1:.1f}l{r + 1:g},{2 * r:g}h{-2 * r - 2:g}Z"/>'
    return f'<circle class="{cls} ring" cx="{x:.1f}" cy="{y:.1f}" r="{r:g}"/>'


def scatter(spec):
    W = spec.get("w", W_TEXT)
    H = spec.get("h", 340)
    series = spec["series"]
    allp = [p for sr in series for p in sr["points"]]
    xlo, xhi, xt, xlog, xfmt, xlabel = _axis(spec.get("x"), [p["x"] for p in allp])
    ylo, yhi, yt, ylog, yfmt, ylabel = _axis(spec.get("y"), [p["y"] for p in allp])
    ml = max(tw(fnum(t, yfmt), FS - 1) for t in yt) + 12 + (16 if ylabel else 0)
    mr, mt, mb = spec.get("mr", 16), 14, 26 + (16 if xlabel else 0)
    s = Svg(W, H, spec.get("aria", f"{ylabel} against {xlabel}"), spec.get("min_w", 460))
    sx, sy = Scale(xlo, xhi, ml, W - mr, xlog), Scale(ylo, yhi, H - mb, mt, ylog)
    for t in yt:
        s.line(ml, sy(t), W - mr, sy(t), "grid")
        s.text(ml - 6, sy(t) + 4, fnum(t, yfmt), "t-2", "end", FS - 1)
    for t in xt:
        s.line(sx(t), mt, sx(t), H - mb, "grid")
        s.text(sx(t), H - mb + 16, fnum(t, xfmt), "t-2", "middle", FS - 1)
    s.line(ml, H - mb, W - mr, H - mb, "axis")
    s.line(ml, mt, ml, H - mb, "axis")
    if xlabel:
        s.text((ml + W - mr) / 2, H - 5, xlabel, "t-2", "middle", FS - 0.5)
    if ylabel:
        s.add(f'<text transform="translate(11,{(mt + H - mb) / 2:.1f}) rotate(-90)" text-anchor="middle" '
              f'font-size="{FS - 0.5:g}" class="t-2">{esc(ylabel)}</text>')
    for a in spec.get("annots", []) or []:
        if a["type"] == "rect":
            x0, x1, y0, y1 = sx(a["x0"]), sx(a["x1"]), sy(a["y1"]), sy(a["y0"])
            s.add(f'<rect x="{x0:.1f}" y="{y0:.1f}" width="{x1 - x0:.1f}" height="{y1 - y0:.1f}" class="zone"/>')
            if a.get("label"):
                for i, ln in enumerate(a["label"].split("\n")):
                    s.text(x0 + 8, y0 + 17 + i * 15, ln, "t-2" if i else "t-b", "start", FS)
        elif a["type"] == "text":
            for i, ln in enumerate(a["text"].split("\n")):
                s.text(sx(a["x"]), sy(a["y"]) + i * 15, ln, a.get("cls", "t-2"), a.get("anchor", "start"), FS - 0.5)
        elif a["type"] == "hline":
            s.line(ml, sy(a["y"]), W - mr, sy(a["y"]), "k-ink2 refln")
            lx = ml + (W - mr - ml) * a.get("lx", 1.0)
            s.text(lx - 3, sy(a["y"]) + (12 if a.get("below") else -4), a.get("label", ""), "t-2 halo", "end", FS - 1.5)
        elif a["type"] == "vline":
            s.line(sx(a["x"]), mt, sx(a["x"]), H - mb, "k-ink2 refln")
            anchor = a.get("anchor", "start")
            for i, ln in enumerate(a.get("label", "").split("\n")):
                s.text(sx(a["x"]) + (4 if anchor == "start" else -4), mt + 11 + a.get("dy", 0) + i * 13, ln,
                       "t-2 halo", anchor, FS - 1.5)
    for sr in series:
        if sr.get("connect"):
            p = sorted(sr["points"], key=lambda q: q["x"])
            d = " ".join(f'{"M" if i == 0 else "L"}{sx(q["x"]):.1f},{sy(q["y"]):.1f}' for i, q in enumerate(p))
            s.add(f'<path class="ln k-{sr.get("line_color", sr["color"])}" d="{d}" stroke-opacity=".55"/>')
    trows = []
    for sr in series:
        for p in sr["points"]:
            x, y = sx(p["x"]), sy(p["y"])
            color = p.get("color", sr["color"])
            tip = p.get("tip") or f'{p.get("label", sr["name"])}\n{xlabel}: {fnum(p["x"], xfmt)}\n{ylabel}: {fnum(p["y"], yfmt)}'
            inner = f'<circle class="hit" cx="{x:.1f}" cy="{y:.1f}" r="13"/>' + _shape(sr.get("shape", "o"), x, y, f"mk f-{color}")
            s.add(_mark(tip, inner, focus=len(allp) <= 30, go=p.get("go")))
            if p.get("label") and p.get("lp", "r") != "none":
                dx, dy, anchor = _LP[p.get("lp", "r")]
                s.text(x + dx, y + dy, p["label"], "t-b halo" if sr.get("bold") else "halo", anchor, FS - 0.5)
            trows.append([p.get("label", ""), sr["name"], fnum(p["x"], xfmt), fnum(p["y"], yfmt)])
    leg = legend([(x["name"], x.get("legend_color", x["color"]), {"sq": "rect"}.get(x.get("shape", "o"), "dot")) for x in series])
    return leg + s.out(), table_view(["Point", "Group", xlabel, ylabel], trows, num_from=2)


# ---------------------------------------------------------------- dumbbell (before -> after)
def dumbbell(spec):
    W = spec.get("w", W_TEXT)
    fmt = spec.get("fmt", "{:.2f}")
    unit = spec.get("unit", "")
    rows = spec["rows"]
    a_name, b_name = spec.get("a_name", "Before"), spec.get("b_name", "After")
    a_col, b_col = spec.get("a_color", "mute"), spec.get("b_color", "accent")
    vals = [v for r in rows for v in (r["a"], r["b"]) if v is not None]
    lo, hi, ticks, log, tfmt, xlabel = _axis(spec.get("x"), vals, zero=spec.get("zero", True))
    lab_w = max(tw(r["label"]) for r in rows) + 12
    pitch = spec.get("pitch", 30)
    ml, mr, mt = lab_w, 46, 10
    mb = 24 + (16 if xlabel else 0)
    H = mt + pitch * len(rows) + mb
    s = Svg(W, H, spec.get("aria", f"{a_name} to {b_name}"), spec.get("min_w", 440))
    sx = Scale(lo, hi, ml, W - mr, log)
    pb = mt + pitch * len(rows)
    for t in ticks:
        s.line(sx(t), mt, sx(t), pb, "grid")
        s.text(sx(t), pb + 15, fnum(t, tfmt), "t-2", "middle", FS - 1)
    if xlabel:
        s.text((ml + W - mr) / 2, H - 5, xlabel, "t-2", "middle", FS - 0.5)
    _refs_v(s, spec, sx, mt, pb)
    trows = []
    for i, r in enumerate(rows):
        cy = mt + pitch * (i + 0.5)
        s.text(ml - 12, cy + 4, r["label"], "", "end")
        xa, xb = sx(r["a"]), sx(r["b"])
        tip = r.get("tip") or f'{r["label"]}\n{a_name}: {fnum(r["a"], fmt)}{unit}\n{b_name}: {fnum(r["b"], fmt)}{unit}'
        inner = (f'<rect class="hit" x="{ml:.1f}" y="{cy - pitch / 2:.1f}" width="{W - mr - ml:.1f}" height="{pitch:g}"/>'
                 f'<line class="ln k-{b_col}" stroke-opacity=".45" x1="{xa:.1f}" y1="{cy:.1f}" x2="{xb:.1f}" y2="{cy:.1f}"/>'
                 f'<circle class="mk f-{a_col} ring" cx="{xa:.1f}" cy="{cy:.1f}" r="5"/>'
                 f'<circle class="mk f-{b_col} ring" cx="{xb:.1f}" cy="{cy:.1f}" r="5"/>')
        s.add(_mark(tip, inner, focus=len(rows) <= 30))
        right_is_b = xb >= xa
        s.text(xb + (9 if right_is_b else -9), cy + 4, fnum(r["b"], fmt) + unit, "t-b", "start" if right_is_b else "end", FS - 0.5)
        if abs(xb - xa) > tw(fnum(r["a"], fmt) + unit) + 26:
            s.text(xa + (-9 if right_is_b else 9), cy + 4, fnum(r["a"], fmt) + unit, "t-2", "end" if right_is_b else "start", FS - 0.5)
        trows.append([r["label"], fnum(r["a"], fmt) + unit, fnum(r["b"], fmt) + unit])
    leg = legend([(a_name, a_col, "dot"), (b_name, b_col, "dot")])
    return leg + s.out(), table_view([spec.get("row_name", ""), a_name, b_name], trows)


# ---------------------------------------------------------------- stacked horizontal bars
def stack(spec):
    W = spec.get("w", W_TEXT)
    fmt = spec.get("fmt", "{:.1f}")
    unit = spec.get("unit", "")
    series, rows = spec["series"], spec["rows"]
    norm = spec.get("normalize", False)
    totals = [sum(v or 0 for v in r["values"]) for r in rows]
    data = [[(v or 0) / t * 100 if norm and t else (v or 0) for v in r["values"]] for r, t in zip(rows, totals)]
    hi_data = 100 if norm else max(sum(d) for d in data)
    lo, hi, ticks, log, tfmt, xlabel = _axis(spec.get("x"), [0, hi_data], zero=True)
    lab_w = max(tw(r["label"]) for r in rows) + 12
    tot_w = (max(tw(fnum(t, spec.get("total_fmt", fmt)) + spec.get("total_unit", unit)) for t in totals) + 12) if spec.get("totals", not norm) else 8
    bar_h, pitch = spec.get("bar_h", 20), spec.get("pitch", 34)
    ml, mr, mt = lab_w, tot_w, 8
    mb = 24 + (16 if xlabel else 0)
    H = mt + pitch * len(rows) + mb
    s = Svg(W, H, spec.get("aria", xlabel or "stacked bar chart"), spec.get("min_w", 440))
    sx = Scale(lo, hi, ml, W - mr, False)
    pb = mt + pitch * len(rows)
    for t in ticks:
        s.line(sx(t), mt, sx(t), pb, "grid")
        s.text(sx(t), pb + 15, fnum(t, tfmt) + ("%" if norm else ""), "t-2", "middle", FS - 1)
    if xlabel:
        s.text((ml + W - mr) / 2, H - 5, xlabel, "t-2", "middle", FS - 0.5)
    trows = []
    for i, (r, d, tot) in enumerate(zip(rows, data, totals)):
        y = mt + pitch * i + (pitch - bar_h) / 2
        s.text(ml - 10, y + bar_h / 2 + 4, r["label"], "", "end")
        acc = 0.0
        for j, (sr, v) in enumerate(zip(series, d)):
            raw = r["values"][j]
            if not v:
                continue
            x0, x1 = sx(acc), sx(acc + v)
            acc += v
            wseg = x1 - x0 - 2
            if wseg <= 0.2:
                continue
            pct = f' ({v:.1f}%)' if norm else ""
            tip = f'{r["label"]} · {sr["name"]}: {fnum(raw, fmt)}{unit}{pct}'
            inner = f'<rect class="mk f-{sr["color"]}" x="{x0:.1f}" y="{y:.1f}" width="{wseg:.1f}" height="{bar_h:g}"/>'
            lab = (f'{v:.0f}%' if norm else fnum(raw, fmt))
            if wseg >= tw(lab, FS - 1.5) + 8:
                inner += (f'<text x="{x0 + 5:.1f}" y="{y + bar_h / 2 + 4:.1f}" font-size="{FS - 1.5:g}" '
                          f'class="on-{sr["color"]}">{esc(lab)}</text>')
            s.add(_mark(tip, inner, focus=len(rows) * len(series) <= 30))
        if spec.get("totals", not norm):
            s.text(sx(acc) + 6, y + bar_h / 2 + 4, fnum(tot, spec.get("total_fmt", fmt)) + spec.get("total_unit", unit), "t-b", "start", FS - 0.5)
        trows.append([r["label"]] + [fnum(v, fmt) + unit for v in r["values"]] + ([fnum(tot, spec.get("total_fmt", fmt)) + spec.get("total_unit", unit)]))
    s.line(sx(0), mt, sx(0), pb, "axis")
    leg = legend([(x["name"], x["color"], "rect") for x in series])
    return leg + s.out(), table_view([spec.get("row_name", "")] + [x["name"] for x in series] + ["Total"], trows)


# ---------------------------------------------------------------- heat grid (one hue, more is darker)
def heat(spec):
    W = spec.get("w", W_TEXT)
    fmt = spec.get("fmt", "{:.2f}")
    xc, yc, vals = spec["xcats"], spec["ycats"], spec["values"]
    flat = [v for row in vals for v in row if isinstance(v, (int, float))]
    lo, hi = spec.get("lo", min(flat)), spec.get("hi", max(flat))
    ml = max(tw(c) for c in yc) + 14
    mt = 26 + (16 if spec.get("xlabel") else 0)
    cw = (W - ml - 4) / len(xc)
    ch = spec.get("cell_h", 30)
    H = mt + ch * len(yc) + 6
    hue = spec.get("hue", "accent")
    s = Svg(W, H, spec.get("aria", "heat grid"), spec.get("min_w", 440))
    if spec.get("xlabel"):
        s.text(ml + (W - ml) / 2, 12, spec["xlabel"], "t-2", "middle", FS - 0.5)
    for j, c in enumerate(xc):
        s.text(ml + cw * (j + 0.5), mt - 8, c, "t-2", "middle", FS - 1)
    trows = []
    for i, r in enumerate(yc):
        y = mt + ch * i
        s.text(ml - 10, y + ch / 2 + 4, r, "", "end")
        for j, c in enumerate(xc):
            v = vals[i][j]
            x = ml + cw * j
            if isinstance(v, (int, float)):
                t = 0.0 if hi == lo else (v - lo) / (hi - lo)
                if spec.get("reverse"):
                    t = 1 - t
                op = 0.10 + 0.50 * max(0.0, min(1.0, t))
                tip = f'{r} · {c}: {fnum(v, fmt)}{spec.get("unit", "")}'
                inner = (f'<rect class="mk f-{hue}" fill-opacity="{op:.2f}" x="{x + 1:.1f}" y="{y + 1:.1f}" width="{cw - 2:.1f}" height="{ch - 2:g}"/>'
                         f'<text x="{x + cw / 2:.1f}" y="{y + ch / 2 + 4:.1f}" text-anchor="middle" font-size="{FS - 1:g}">{esc(fnum(v, fmt))}</text>')
                s.add(_mark(tip, inner, focus=len(flat) <= 30))
            else:
                s.add(f'<rect class="f-paper" x="{x + 1:.1f}" y="{y + 1:.1f}" width="{cw - 2:.1f}" height="{ch - 2:g}"/>')
                s.text(x + cw / 2, y + ch / 2 + 4, v if isinstance(v, str) else "–", "t-2", "middle", FS - 1)
        trows.append([r] + [fnum(v, fmt) if isinstance(v, (int, float)) else (v or "–") for v in vals[i]])
    return s.out(), table_view([spec.get("ylabel", "")] + xc, trows)


# ---------------------------------------------------------------- tall segmented bar (one whole, <= 6 parts)
def segbar(spec):
    W = spec.get("w", W_TEXT)
    parts = spec["parts"]
    fmt = spec.get("fmt", "{:.1f}")
    unit = spec.get("unit", "%")
    total = sum(p["value"] for p in parts)
    H = 28
    s = Svg(W, H, spec.get("aria", "share of the whole"), spec.get("min_w", 320))
    x = 0.0
    trows = []
    for p in parts:
        wseg = p["value"] / total * W
        lab = fnum(p["value"], fmt) + unit
        tip = f'{p["name"]}: {lab}' + (f' ({p["value"] / total * 100:.1f}% of the whole)' if unit != "%" else "")
        inner = f'<rect class="mk f-{p["color"]}" x="{x:.1f}" y="0" width="{max(0.5, wseg - 2):.1f}" height="28" rx="4"/>'
        if wseg - 2 >= tw(lab, FS) + 12:
            inner += f'<text x="{x + 7:.1f}" y="18.5" font-size="{FS:g}" class="on-{p["color"]} t-b">{esc(lab)}</text>'
        s.add(_mark(tip, inner))
        trows.append([p["name"], lab])
        x += wseg
    leg = legend([(p["name"], p["color"], "rect") for p in parts])
    return leg + s.out(), table_view(["Part", "Value"], trows)


KINDS = {"hbar": hbar, "col": col, "line": line, "scatter": scatter, "dumbbell": dumbbell,
         "stack": stack, "heat": heat, "segbar": segbar}


def render(spec):
    """Return the figure body (legend + svg + table view) for one chart spec."""
    body, table = KINDS[spec["type"]](spec)
    note = f'<p class="fig-note">{spec["note"]}</p>' if spec.get("note") else ""
    return f'<div class="fig-body">{body}{note}</div><div class="fig-tools">{table}</div>'


def html_table(spec):
    """A data table from a spec: columns [{label, num, sub}], rows [[...]] or {"group": "..."}; ours = row indexes."""
    cols = spec["columns"]
    th = "".join(f'<th{" class=n" if c.get("num") else ""}>{c["label"]}'
                 + (f'<small>{c["sub"]}</small>' if c.get("sub") else "") + "</th>" for c in cols)
    ours = set(spec.get("ours", []))
    body = []
    ri = 0
    for r in spec["rows"]:
        if isinstance(r, dict):
            body.append(f'<tr class="grp"><th colspan="{len(cols)}">{r["group"]}</th></tr>')
            continue
        tds = "".join((f"<th>{c}</th>" if i == 0 else f'<td{" class=n" if cols[i].get("num") else ""}>{c}</td>')
                      for i, c in enumerate(r))
        body.append(f'<tr{" class=ours" if ri in ours else ""}>{tds}</tr>')
        ri += 1
    foot = f'<p class="foot">{spec["foot"]}</p>' if spec.get("foot") else ""
    cls = f' class="{spec["cls"]}"' if spec.get("cls") else ""
    return (f'<div class="scroll"><table{cls}><thead><tr>{th}</tr></thead><tbody>{"".join(body)}</tbody></table></div>{foot}')
