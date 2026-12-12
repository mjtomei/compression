# -*- coding: utf-8 -*-
"""Circuits group of the explorer: the ternary matrix-vector macro, its compressor tree, the cells at gate and
transistor level, the 8T bit cell, the power-gate header, the hardened matrix arrays, and the fixed clock with its boot-time clamp.

Every number is from the circuit fact sheets (cells and macros; variation and SPICE), the signoff sheet's
stimulus-based power table, or src/facts/layout_data.json. Presentation arithmetic (shares, cycle times) is done
here from those values. Things that are modelled or not built are said to be so at the point of the claim.
"""
import re
from decimal import Decimal, ROUND_HALF_UP

from xlib import Node, DPS, LAYOUT, VOLTS, VNAMES, area_shares, subfig, badge
from xlayout import macro_view, footprint_table
import diagrams_cells as D

G = D.build()
W1, HEAD = "wg_w1_bitpar_p4_48x96_u60", "wg_head_bitpar_p4_96x52_u60"
TILE, STACK = "bitpar_matvec_12x_tile", "bitpar_matvec_48x_tile"
NB = " "
ALL = tuple(DPS)

# ---------------------------------------------------------------- small helpers
_UNITS = r"(?:V|GHz|ps|ns|pJ|fJ|nJ|µm|µW|nW|pW|mV|mm|KB|kbit|nm|°C|fF|pF|TB/s|GB/s|bits?|fins?)"


def P(s):
    """Prose post-processor: [[node|text]] links, {{meas|model|none}} badges, non-breaking unit spaces, µm² superscript."""
    s = re.sub(r"\[\[([a-z0-9-]+)\|([^\]]+)\]\]", r'<a href="#\1" data-go="\1">\2</a>', s)
    s = re.sub(r"\{\{(meas|model|none)\}\}", lambda m: badge(m.group(1)), s)
    s = re.sub(r"(?<=\d) (?=" + _UNITS + r"(?![A-Za-zµ]))", "&nbsp;", s)
    s = re.sub(r"(?<=\d) × (?=\d)", "&nbsp;×&nbsp;", s)
    return s.replace("µm²", "µm<sup>2</sup>")


def T(s):
    """Plain-text value for the facts table (set through textContent): non-breaking spaces before units."""
    s = re.sub(r"(?<=\d) × (?=\d)", NB + "×" + NB, s)
    return re.sub(r"(?<=\d) (?=" + _UNITS + r"(?![A-Za-zµ]))", NB, s)


def table(head, rows, style="", foot=""):
    """head: cells 'text' or ('text', 'n'); rows: [cells], (tr-attributes, [cells]) or a string (a group heading row);
    cell: 'text', ('text', class) or ('text', class, colspan)."""
    def cell(c, tag):
        txt, cls, span = (c, "", 1) if isinstance(c, str) else (tuple(c) + (1,))[:3]
        a = (f' class="{cls}"' if cls else "") + (f' colspan="{span}"' if span > 1 else "")
        return f"<{tag}{a}>{P(txt)}</{tag}>"
    th = "".join(cell(c, "th") for c in head)
    body = ""
    for r in rows:
        if isinstance(r, str):
            body += f'<tr class="base"><th colspan="{len(head)}" style="padding-top:.7rem">{P(r)}</th></tr>'
            continue
        attrs, cells = ("", r) if isinstance(r, list) else r
        body += f"<tr{' ' + attrs if attrs else ''}>" + cell(cells[0], "th") + "".join(cell(c, "td") for c in cells[1:]) + "</tr>"
    st = f' style="{style}"' if style else ""
    ft = f'<p class="hint">{P(foot)}</p>' if foot else ""
    return f'<div class="dp-table"{st}><table><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table></div>{ft}'


def tt(head, rows):
    """A truth table."""
    return ('<table class="tt"><thead><tr>' + "".join(f"<th>{h}</th>" for h in head) + "</tr></thead><tbody>"
            + "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows) + "</tbody></table>")


def sub(title, note, body):
    """A titled block of tables under the diagram."""
    return f'<div class="subfig"><h3>{title}</h3>{f"<p>{P(note)}</p>" if note else ""}{body}</div>'


def per_dp(fn):
    """Per-design-point content for stage_extra; design points with identical output share one block."""
    out = {}
    for dp in DPS:
        h = fn(dp)
        if h:
            out.setdefault(h, []).append(dp)
    return "".join(f'<div class="variant" data-dp="{" ".join(dps)}">{h}</div>' for h, dps in out.items())


def by_v(fn):
    return "".join(f'<div data-vshow="{v}">{fn(v)}</div>' for v in VOLTS)


def n(x, d=0):
    return f"{x:,.{d}f}"


def r1(x):
    """One decimal, rounded half up on the decimal value as tabulated (271.95 gives 272.0; as a binary float it prints 271.9)."""
    return f"{Decimal(str(x)).quantize(Decimal('0.1'), rounding=ROUND_HALF_UP):,}"


# ---------------------------------------------------------------- measured cell data (cells fact sheet, section 1)
# Early transistor model, SPICE on the extracted layout, typical corner, 25 °C, 1.44 fF load:
# (plain name, identifier, transistors, width µm, height µm, delay ps and energy fJ at 0.70 V, delay ps and energy fJ at 0.45 V)
EARLY = {
    "inv1": ("Inverter, 1 fin", "INV_1F_CUST", 2, 0.162, 0.27, 17.34, 0.8827, 133.32, 0.373),
    "inv2": ("Inverter, 2 fins", "INV_2F_CUST", 2, 0.162, 0.27, 12.15, 0.9764, 80.4, 0.4071),
    "fa1": ("Mirror full adder, 1 fin", "FA24_1F_CUST", 24, 0.756, 0.27, 86.33, 0.5329, 1928.03, 0.2424),
    "fa2": ("Mirror full adder, 2 fins", "FA24_2F_CUST", 24, 0.756, 0.27, 55.48, 0.6536, 1174.99, 0.2881),
    "ppgen": ("Partial-product generator", "B4_PPGEN_16T_CUST", 16, 0.648, 0.27, 114.98, 0.6048, 2725.46, 0.2552),
    "ffd": ("Flip-flop, 2 bits per cell", "TCFF_1F_DUAL_CUST", 34, 0.702, 0.54, 49.21, 1.1308, 1549.91, 0.4764),
    "ffq": ("Flip-flop, 4 bits per cell", "TCFF_1F_QUAD_CUST", 66, 1.134, 0.54, 47.84, 0.9763, 1380.88, 0.3885),
    "c42": ("4:2 compressor", "MIRROR1F_COMP42_GDS", 54, 0.918, 0.54, 226.22, 2.2486, 5950.51, 0.8861),
    "pop7": ("7:3 counter", "MIRROR1F_POP7_3_GDS", 100, 1.512, 0.54, 235.15, 3.9134, 5720.18, 1.5204),
    "pop15": ("15:4 counter", "MIRROR1F_POP15_4_GDS", 282, 2.322, 1.08, 402.49, 6.9632, 10098.61, 2.7621),
    "csa": ("Carry-save accumulator bit", "CSA_ACC_1F_TCFF_GDS", 76, 1.35, 0.54, 46.82, 2.5347, 1529.23, 1.0239),
}
# Timing library the macros were timed with: delay ps at 0.70 / 0.50 / 0.45 / 0.40 / 0.34 V, low-threshold (SLVT) devices,
# typical corner, nominal table point. None = not tabulated in the fact sheet.
LIB = {
    "inv1": ("Inverter, 1 fin", (19.18, 35.54, None, 75.89, 184.97)),
    "inv2": ("Inverter, 2 fins", (18.64, 34.68, 44.24, 74.38, 181.56)),
    "fa1": ("Full adder, 1 fin: carry-in to sum", (103.93, 185.61, None, 354.88, 761.66)),
    "fa2": ("Full adder, 2 fins: carry-in to sum", (98.11, 176.48, 222.33, 339.12, 717.22)),
    "pop7": ("7:3 counter: to C2", (113.23, 208.49, 271.95, 416.07, 865.75)),
    "c42": ("4:2 compressor: X0 to S", (133.55, 251.31, None, 494.53, 1014.43)),
    "pop15": ("15:4 counter", (203.12, 391.08, None, 784.79, 1606.35)),
    "ppgen": ("Partial-product generator: XI to PP", (49.80, 98.22, None, 205.19, 451.75)),
    "ffq": ("4-bit flop: clock to Q", (36.56, 68.88, 88.77, 138.34, 302.01)),
    "ffq_su": ("4-bit flop: setup", (15.1, 36.6, 49.7, 98.6, 267.3)),
    "ffd": ("2-bit flop: clock to Q", (26.71, 54.39, None, 115.51, 260.41)),
    "sram": ("8T cell: read", (37.47, 65.45, None, 126.61, 271.81)),
}
LIBV = {"070": 0, "050": 1, "045": 2}


def area(k):
    return EARLY[k][3] * EARLY[k][4]


def early_table(keys, extra_rows=(), per_bit=(), flop=False):
    rows = []
    for k in keys:
        nm, ident, ntx, w, h, d70, e70, d45, e45 = EARLY[k]
        u = " per bit" if k in per_bit else ""
        rows.append([nm, (str(ntx), "n"), (f"{w:g} × {h:g}", "n"), (f"{w * h:.3f}", "n"),
                     (f"{d70:,.1f} ps", "n"), (f"{e70:.2f} fJ{u}", "n"), (f"{d45:,.0f} ps", "n"), (f"{e45:.2f} fJ{u}", "n")])
    rows += list(extra_rows)
    return table(["Cell", ("Transistors", "n"), ("Footprint<small>µm</small>", "n"), ("Area<small>µm²</small>", "n"),
                  ("Delay<small>0.70 V</small>", "n"), ("Energy<small>0.70 V</small>", "n"), ("Delay<small>0.45 V</small>", "n"),
                  ("Energy<small>0.45 V</small>", "n")], rows,
                 foot="<b>Source</b> SPICE on the extracted layout with the early transistor model, typical corner, 25 °C, 1.44 fF load. "
                      "Energy is per switching cycle at the activity of the test."
                      + (" Delays are clock to output." if flop else ""))


def lib_table(keys):
    def c(k, i):
        v = LIB[k][1][i]
        return ("–" if v is None else r1(v), "n")
    rows = [('data-vrow="070"', ["0.70 V"] + [c(k, 0) for k in keys]),
            ('data-vrow="055"', ["0.55 V", ("no library corner at this supply", "", len(keys))]),
            ('data-vrow="050"', ["0.50 V"] + [c(k, 1) for k in keys]),
            ('data-vrow="045"', ["0.45 V"] + [c(k, 2) for k in keys]),
            ["0.40 V"] + [c(k, 3) for k in keys], ["0.34 V"] + [c(k, 4) for k in keys]]
    return table(["Supply"] + [(LIB[k][0] + "<small>ps</small>", "n") for k in keys], rows,
                 foot="<b>Source</b> the timing library the macros were timed with: SPICE on extracted layout with the calibrated transistor "
                      "model, low-threshold (SLVT) devices, typical corner, 25 °C at 0.70 V and 55 °C below, second slew and load point. "
                      "A dash means the value is not tabulated. These delays use a different model, load and timing arc from the table "
                      "above and are not comparable with it.")


def lib_fact(k, extra=None):
    name, v = LIB[k]
    f = {"070": f"{r1(v[0])} ps", "055": "no library corner at 0.55 V", "050": f"{r1(v[1])} ps",
         "045": f"{r1(v[2])} ps" if v[2] is not None else "not tabulated at 0.45 V"}
    return {kk: T(vv) for kk, vv in f.items()}


# ---------------------------------------------------------------- the two matrix-vector macros
DIE = {W1: 4996.8, HEAD: 3925.3}                       # µm², hardening record
CELLS = {W1: {"ffq": 1628, "pop7": 768, "fa2": 2547, "inv2": 1395, "all": 13352},
         HEAD: {"ffq": 1154, "pop7": 780, "fa2": 1784, "inv2": 326, "all": 7892}}
FIXED = D.FIXED     # fixed lane clock, lanes and areas per supply and design point, from the yield model (see diagrams_cells.py)
NOT_EVAL = "not evaluated under the fixed clock"


def lclk(dp, v):
    """Fixed lane clock with the clamp, GHz; None at 0.45 V, which the fixed-clock yield model does not cover."""
    return FIXED[v][dp][0] if v in FIXED else None
# Routed macros, typical corner, SLVT: (Fmax GHz ideal clock + uncertainty, Fmax GHz routed clock tree, pJ per cycle at the assumed
# activity, pJ per cycle on CPU-trace stimulus). None = no data.
MV = {
    W1: {"0.70 V": (2.889, 2.417, 12.22, 13.27), "0.50 V": (1.315, 1.366, 5.42, 6.45), "0.45 V": (0.759, None, 4.36, None),
         "0.40 V": (0.673, None, 3.37, None), "0.34 V": (0.338, None, 2.42, None)},
    HEAD: {"0.70 V": (2.671, 2.458, 4.84, 6.16), "0.50 V": (1.386, 1.433, 2.29, 3.06), "0.45 V": (0.791, None, 1.86, None),
           "0.40 V": (0.689, None, 1.45, None), "0.34 V": (0.359, None, 1.06, None)},
}


def share(macro, k):
    return 100 * CELLS[macro][k] * area(k) / DIE[macro]


def lane_use(dp):
    """Counts of the two macro types in a lane and their share of the lane outline, from the placement record."""
    S = area_shares(dp, "lane")
    w1 = S.get(W1, {}).get("n", 0) + 12 * S.get(TILE, {}).get("n", 0) + 48 * S.get(STACK, {}).get("n", 0)
    hd = S.get(HEAD, {}).get("n", 0)
    M = LAYOUT[DPS[dp]["key"]]["macros"]
    a = lambda t: M[t]["outline_um"][0] * M[t]["outline_um"][1]
    out = S["_outline"]["um2"]
    how = ""
    if S.get(TILE):
        how = f" in {S[TILE]['n']} tiles of 12"
    if S.get(STACK):
        how = f" in {S[STACK]['n']} stacks of 48"
    return w1, hd, 100 * w1 * a(W1) / out, 100 * hd * a(HEAD) / out, how


def mv_by_supply():
    def c(x, d):
        return ("–" if x is None else f"{x:.{d}f}", "n")
    rows = []
    for m, title in ((W1, "48 × 96 hidden-layer macro, energy at an assumed activity of 0.25"),
                     (HEAD, "Head macro, 96 × 52, energy at an assumed activity of 0.05")):
        rows.append(title)
        for vlab, vkey in (("0.70 V", "070"), ("0.55 V", "055"), ("0.50 V", "050"), ("0.45 V", "045"), ("0.40 V", None), ("0.34 V", None)):
            attrs = f'data-vrow="{vkey}"' if vkey else ""
            if vlab == "0.55 V":
                rows.append((attrs, [vlab, ("no library corner at this supply", "", 4)]))
                continue
            a = MV[m][vlab]
            rows.append((attrs, [vlab + (" *" if vlab == "0.45 V" else ""), c(a[0], 3), c(a[1], 3), c(a[2], 2), c(a[3], 2)]))
    head = ["Supply", ("Fastest clock<small>GHz, ideal clock</small>", "n"), ("Fastest clock<small>GHz, routed clock tree</small>", "n"),
            ("Energy per cycle<small>pJ, assumed activity</small>", "n"), ("Energy per cycle<small>pJ, CPU traces</small>", "n")]
    return table(head, rows, style="max-width:50rem",
                 foot="<b>Source</b> static timing on extracted wiring, typical corner, low-threshold (SLVT) cells, 25 °C at 0.70 V and "
                      "55 °C below. The ideal-clock figure adds an uncertainty of 22 ps or 5% of the stage, whichever is larger. The routed-clock "
                      "figure uses the real clock arrival times and no uncertainty allowance, so the two columns are not on the same basis. Trace "
                      "energies are from gate-level simulation with back-annotated delays at 2.00 GHz (0.70 V) and 0.595 GHz (0.50 V). Both are "
                      "above the fixed lane clock now in force for NC-1, 1.745 GHz and 0.431 GHz. "
                      "* Interpolated between the 0.50 V and 0.40 V results and anomalously slow; treat as suspect. "
                      "0.40 V and 0.34 V are library corners, not selectable operating points.")


def mv_area():
    rows = []
    for k, nm, go in (("ffq", "Flip-flop cells, 4 bits each", "cell-flop"), ("pop7", "7:3 counters", "cell-pop7"),
                      ("fa2", "Mirror full adders, 2 fins", "cell-full-adder"), ("inv2", "Inverters, 2 fins", "cell-inverter")):
        r = [f'<button type="button" class="lk" data-go="{go}">{nm}</button>']
        for m in (W1, HEAD):
            r += [(n(CELLS[m][k]), "n"), (n(CELLS[m][k] * area(k), 1), "n"), (f"{share(m, k):.1f}%", "n")]
        rows.append(r)
    r = ["Standard cells and routing space"]
    for m in (W1, HEAD):
        cust = sum(CELLS[m][k] * area(k) for k in ("ffq", "pop7", "fa2", "inv2"))
        ncust = sum(CELLS[m][k] for k in ("ffq", "pop7", "fa2", "inv2"))
        r += [(n(CELLS[m]["all"] - ncust), "n"), (n(DIE[m] - cust, 1), "n"), (f"{100 * (DIE[m] - cust) / DIE[m]:.1f}%", "n")]
    rows.append(r)
    rows.append(["Whole macro", (n(CELLS[W1]["all"]), "n"), (n(DIE[W1], 1), "n"), ("100%", "n"),
                 (n(CELLS[HEAD]["all"]), "n"), (n(DIE[HEAD], 1), "n"), ("100%", "n")])
    return table(["", ("48 × 96 macro<small>cells</small>", "n"), ("48 × 96 macro<small>µm²</small>", "n"), ("48 × 96 macro<small>share of die</small>", "n"),
                  ("Head macro<small>cells</small>", "n"), ("Head macro<small>µm²</small>", "n"), ("Head macro<small>share of die</small>", "n")], rows,
                 foot="<b>Source</b> cell counts from the routed netlists; area is count times the measured cell footprint, over the die "
                      "area from hardening (70.688 × 70.688 µm and 62.652 × 62.652 µm).")


# Reader-facing names for the cell families counted in the routed netlists; the layout data keys them by library cell name.
FAMILY = {
    "FA24_2F_CUST": "Mirror full adder, 2 fins (custom)", "TCFF_1F_QUAD_CUST": "Flip-flop cell, 4 bits (custom)",
    "INV_2F_CUST": "Inverter, 2 fins (custom)", "MIRROR1F_POP7_3_GDS": "7:3 counter (custom)",
    "BUF*": "Stock buffers", "INV*": "Stock inverters", "NOR2*": "Stock 2-input NOR gates", "NAND2*": "Stock 2-input NAND gates",
    "XNOR2*": "Stock 2-input XNOR gates", "XOR2*": "Stock 2-input XOR gates", "TIEHI*": "Stock tie-high cells",
    "HB*": "Stock hold buffers", "CKINVDC*": "Stock clock inverters", "clkbuf/clkload (CTS)": "Clock-tree buffers, counted above",
}


def census_table(dp, t):
    """Cell families of one routed macro under reader-facing names; '' when the layout data holds no count for it."""
    m = LAYOUT[DPS[dp]["key"]]["macros"].get(t)
    if not m or not m.get("cells_by_type"):
        return ""
    rows = [[FAMILY[k], (n(v), "n")] for k, v in m["cells_by_type"].items()]
    rows.append(["Total", (n(m["cells_total"]), "n")])
    return table(["Cell family in the routed netlist", ("Count", "n")], rows, style="max-width:26rem")


def mv_extra():
    foot = per_dp(lambda dp: footprint_table(dp, [W1, HEAD]) or "")
    census = per_dp(lambda dp: ('<div style="display:flex;flex-wrap:wrap;gap:1rem 1.6rem;align-items:flex-start">'
                                f'<div><p class="hint"><b>48 × 96 macro</b></p>{census_table(dp, W1)}</div>'
                                f'<div><p class="hint"><b>Head macro</b></p>{census_table(dp, HEAD)}</div></div>'))
    return (subfig("The output head macro", G["x-ternary-matvec-head"],
                   P("The same four stages on 96 unsigned three-bit inputs and 52 six-bit outputs. Every row connects 34 inputs, "
                     "and 78% of the connected weights are −1, so most inputs enter through the inverted driver."))
            + sub("Both macros at each supply voltage",
                  "One row per supply; 0.70, 0.50, 0.40 and 0.34 V are library corners. The row for the supply selected above is "
                  "highlighted. These are static operating points evaluated one at a time.", mv_by_supply())
            + sub("Where the area goes", "The four custom cells against everything else.", mv_area())
            + sub("Footprints in the lane placement", "The outlines the earlier lane placement uses, with routed cell counts.", foot)
            + sub("Cells in the routed netlists", "The larger cell families and the total, counted from the routed netlists. A stock "
                  "family groups every drive strength of that cell. Smaller families of AND, OR and compound gates are "
                  "not listed (1,824 cells in the 48 × 96 macro and 1,148 in the head macro), and the clock-tree row counts cells that "
                  "are already included in the rows above it.", census))


# ---------------------------------------------------------------- memories: compiled 8T macros
# (plain name, width µm, height µm, area µm², area against the 6T macro it replaces, design points whose lane holds it or "ctrl")
MEM8 = {
    "copy_24kb": ("Direct-copy memory, 24 KB", 298.08, 34.56, 10301.6, 1.16, "NC-1 lane"),
    "copy_36kb": ("Direct-copy memory, 36 KB", 288.0, 51.84, 14929.9, 1.25, "NC-2 lane"),
    "hfv3_72kb": ("Hash and state memory, 72 KB", 288.0, 99.36, 28615.7, 1.23, "NC-3 lane"),
    "copy_72kb": ("Direct-copy memory, 72 KB", 288.0, 99.36, 28615.7, 1.28, "NC-4 and NC-5 lanes"),
    "rec_80kb": ("Hash and state memory, 80 KB", 302.4, 103.68, 31352.8, 1.29, "NC-4 lane"),
    "rec_112kb": ("Hash and state memory, 112 KB", 302.4, 142.56, 43110.1, 1.28, "NC-5 lane"),
    "mtc_16kb": ("Translation cache, 16 KB", 129.6, 56.16, 7278.3, 1.24, "controller set"),
    "dbc_16kb": ("Data-block cache bank, 16 KB", 129.6, 54.0, 6998.4, 1.25, "controller set, two copies"),
    "beatbuf_8kb": ("Beat buffer, 8 KB", 69.12, 51.84, 3583.2, 1.20, "controller set"),
    "mbpf_512b": ("Small controller memory, 512 B (<code>mbpf_512b</code>)", 10.8, 25.92, 279.9, 1.20, "controller set"),
    "mtc_9kb": ("Translation cache, 9 KB", 75.6, 62.64, 4735.6, 1.38, "first controller"),
    "ltag_2kb": ("Tag memory, 2 KB (<code>ltag_2kb</code>)", 19.44, 54.0, 1049.8, 1.25, "bank group"),
}
LANE_MEM = {"nc1": ["copy_24kb"], "nc2": ["copy_36kb"], "nc3": ["hfv3_72kb"], "nc4": ["copy_72kb", "rec_80kb"],
            "nc5": ["copy_72kb", "rec_112kb"]}


def mem_macros():
    def row(k):
        nm, w, h, a, r, use = MEM8[k]
        return [nm, (f"{w:g} × {h:g}", "n"), (n(a, 1), "n"), (f"{r:.2f}×", "n"), use]
    rows = ["Lane memories"] + [row(k) for k in ("copy_24kb", "copy_36kb", "hfv3_72kb", "copy_72kb", "rec_80kb", "rec_112kb")]
    rows += ["Bank and controller memories"] + [row(k) for k in ("mtc_16kb", "dbc_16kb", "beatbuf_8kb", "mbpf_512b", "mtc_9kb", "ltag_2kb")]
    rows.append(["All 12 macros", ("", "n"), ("180,851.1", "n"), ("1.26×", "n"), ""])
    return table(["Compiled 8T macro", ("Outline<small>µm</small>", "n"), ("Area<small>µm²</small>", "n"),
                  ("Against the 6T macro<small>it replaces</small>", "n"), "Where it is used"], rows,
                 foot="<b>Source</b> the compiled macros of the 8T memory build, at 7 nm. The 12 macros total 180,851.1 µm², 1.262 times "
                      "the 143,304 µm² of the 6T macros they replace. The controller's set of five macros (one translation cache, two "
                      "data-block cache banks, the beat buffer and the 512 B macro) is 25,138.3 µm² per channel, 0.8044 mm² for 32 "
                      "channels and 1.24 times its 6T version. The reports give growth per macro and no single figure for a lane's "
                      "area before and after the change. The layout check of the memory macros reports 13 macros clean with "
                      "3,697,664 bit cells, and the memory build lists 12; the reports do not explain the thirteenth. The look-up "
                      "ROMs of the lanes are not part of this build.")


def mem_names(dp):
    return "; ".join(f"{MEM8[k][0][0].lower() + MEM8[k][0][1:]}, {n(MEM8[k][3], 1)} µm²" for k in LANE_MEM[dp]) + " (compiled 8T macros)"


SRAM_MARGIN = table(
    ["Margin", "Condition", ("Result", "n")],
    [["Read stability", "0.50 V, 90 °C", ("9.37σ", "n")],
     ["Read bit line", "", ("11.77σ", "n")],
     ["Write, with the word-line boost of +120 to 127 mV", "0.50 V, 55 °C", ("6.09σ", "n")],
     ["Write, with the boost", "0.50 V, 90 °C", ("6.27σ", "n")],
     ["Write, boost off", "0.70 V, 55 °C", ("5.91σ, 99.29% yield on 4 Mb", "n")],
     ["6T cell, read", "0.50 V", ("1.38σ", "n")],
     ["6T cell, write", "0.50 V", ("2.04σ", "n")],
     ["Speed", "0.50 V", ("at least 1.41 GHz", "n")],
     ["Speed", "0.70 V", ("at least 4.26 GHz", "n")],
     ["Leakage, the controller's five macros", "0.70 V, 90 °C", ("348.93 µW per channel", "n")],
     ["Leakage, the controller's five macros", "0.50 V, 90 °C", ("119.87 µW per channel", "n")]],
    style="max-width:46rem",
    foot="<b>Source</b> SPICE importance sampling with 120,000 trials on the custom cell. These are simulations of a cell drawn for "
         "this work in a predictive 7 nm kit. It is not a foundry cell and no silicon exists. The memory build's summary quotes 6.09σ "
         "as the smallest margin; its own write margin at 0.70 V and 55 °C with the boost off is 5.91σ.")

SRAM_BANKS = table(
    ["Hardened bank, older chip, older 8T cell", "Organisation", ("Size<small>µm</small>", "n"), ("µm² per kbit", "n"), ("Access<small>ps, 0.70 V</small>", "n"),
     ("Read / write<small>pJ, 0.70 V</small>", "n"), ("Access<small>ns, 0.45 V</small>", "n")],
    [["Hash table, 8 heads", "8 × 4,096 × 16 b = 512 kbit", ("318.816 × 349.92", "n"), ("217.89", "n"), ("529.03", "n"), ("1.464 / 0.997", "n"), ("11.85", "n")],
     ["Convolution and recurrent state", "6,144 × 64 b = 384 kbit", ("317.952 × 263.52", "n"), ("218.19", "n"), ("539.04", "n"), ("0.629 / 0.378", "n"), ("11.98", "n")],
     ["Copy table, 4 heads", "4 × 4,096 × 36 b = 576 kbit", ("479.088 × 263.52", "n"), ("219.18", "n"), ("559.63", "n"), ("1.811 / 1.215", "n"), ("12.37", "n")],
     ["Via-programmed ROM", "732.52 kbit, organised as 10,441 words of 72 b", ("144.288 × 99.36", "n"), ("19.57", "n"), ("335.68", "n"), ("0.401 / –", "n"), ("6.40", "n")]],
    foot="<b>Source</b> the memory build for the older language-model chip: laid out, design-rule clean, schematic-matched, typical corner, "
         "25 °C at 0.70 V and 55 °C at 0.45 V. Sub-arrays of 64 rows plus 2 spare by 256 columns with self-timed replica-bit-line sensing; "
         "memory devices are regular-threshold (RVT). None of these banks is placed in a codec lane. For the ROM, 10,441 × 72 b is "
         "751.75 kbit; the memory build gives 732.52 kbit as the capacity and does not explain the difference. The density uses 732.52 kbit.")

SRAM_MC = table(
    ["Supply", ("6T cell yield", "n"), ("6T read disturb<small>of supply</small>", "n"), ("8T cell yield", "n"), ("8T read disturb<small>of supply</small>", "n")],
    [('data-vrow="045"', ["0.45 V", ("100%", "n"), ("30.4%", "n"), ("100%", "n"), ("0.0%", "n")]),
     ["0.40 V", ("100%", "n"), ("31.1%", "n"), ("100%", "n"), ("0.0%", "n")],
     ["0.34 V", ("90%", "n"), ("33.1%", "n"), ("97.5%", "n"), ("0.3%", "n")],
     ["0.30 V", ("55%", "n"), ("35.2%", "n"), ("65%", "n"), ("3.7%", "n")]],
    style="max-width:44rem",
    foot="<b>Source</b> cell-level Monte Carlo, 40 samples per point, low-threshold (LVT) devices. Read disturb is the largest bump on the "
         "storage node during a read as a share of the supply, not a failure rate. Both cells here are those of the older chip's "
         "library: the 8T cell of 0.160 µm² and a 6T schematic. The compact 8T cell now in the codec memories has the margins "
         "of the table above.")

# ---------------------------------------------------------------- power gating (cells fact sheet, sections 1.10 and 2C)
PG_CELL = table(
    ["Condition", ("Leakage of the load falls by", "n"), ("Wake time", "n"), ("Supply drop when on", "n"), ("Wake energy per header", "n")],
    [('data-vrow="070"', ["0.70 V, low-threshold (LVT) load", ("142.6×", "n"), ("0.113 ns", "n"), ("0.2%", "n"), ("8.709 fJ", "n")]),
     ["0.40 V, LVT load", ("130.1×", "n"), ("1.927 ns", "n"), ("1.28%", "n"), ("2.759 fJ", "n")],
     ["0.40 V, SLVT load", ("1,060.3×", "n"), ("1.987 ns", "n"), ("5.25%", "n"), ("2.694 fJ", "n")]],
    style="max-width:50rem",
    foot="<b>Source</b> SPICE on the extracted regular-threshold (RVT) header driving a load of 160 fins of logic.")

PG_TILE = table(
    ["Headers per tile", "Header devices", "Decoupling", "Logic and supply", "Gate when on", ("Rail droop<small>mean / 99th percentile</small>", "n"),
     ("Wake time", "n"), ("Leakage falls by", "n")],
    [["197, as first built", "RVT", "1×", "LVT, 0.40 V", "0 V", ("13.79% / 26.0%", "n"), ("2.74 ns", "n"), ("211.5×", "n")],
     ["400", "RVT", "2×", "LVT, 0.40 V", "0 V", ("6.58% / 14.44%", "n"), ("1.79 ns", "n"), ("90.8×", "n")],
     ["400", "LVT", "2×", "LVT, 0.40 V", "0 V", ("1.27% / 2.44%", "n"), ("0.64 ns", "n"), ("19.6×", "n")],
     ["400", "LVT", "2×", "LVT, 0.36 V", "0 V", ("1.34% / 2.8%", "n"), ("1.44 ns", "n"), ("19.4×", "n")],
     ["400", "LVT", "2×", "SLVT, 0.40 V", "0 V", ("4.65% / 9.34%", "n"), ("0.64 ns", "n"), ("145.4×", "n")],
     ["400", "RVT", "2×", "SLVT, 0.40 V", "−0.20 V", ("0.61% / 0.78%", "n"), ("0.46 ns", "n"), ("736.3×", "n")]],
    foot="<b>Source</b> Monte Carlo on one matrix tile of the older language-model chip. It is a lumped model, one extracted header with its "
         "share of the tile's load, and not an extracted power grid. A later summary restates the last row as 0.84 to 1.63% droop with a "
         "1,550 to 1,850× leakage reduction; the two versions were not reconciled.")

# ---------------------------------------------------------------- variation: fixed clock and boot-time clamp
VKEY = {"0.70 V": "070", "0.55 V": "055", "0.50 V": "050", "0.45 V": "045"}
NCS = ("nc1", "nc2", "nc3", "nc4", "nc5")
# Share of matrix rows clamped on the chip at the 99.95th percentile, average over the chip, percent.
CLAMP_PCT = {"070": (3.1, 3.9, 3.1, 2.7, 2.1), "055": (3.1, 3.9, 3.1, 3.5, 3.4), "050": (2.1, 1.6, 1.0, 1.2, 1.8)}
# Bits per byte, 512 B blocks, 1024ths coder, models fine-tuned for clamping: (no rows clamped, chip at the 99.95th percentile).
BPB = {
    "CPU corpus, workloads seen in training": ((3.7419, 3.7553), (3.4279, 3.4354), (2.8867, 2.9183), (2.5854, 2.6082), (2.4060, 2.4367)),
    "CPU corpus, held out (estimate)": ((4.5005, 4.5002), (4.4400, 4.4375), (3.9774, 3.9729), (3.9414, 3.9493), (3.9990, 3.9952)),
    "GPU corpus, workloads seen in training": ((5.9095, 5.9166), (5.7461, 5.7591), (5.3462, 5.3659), (5.2019, 5.2173), (5.1103, 5.1222)),
    "GPU corpus, held out (estimate)": ((6.3879, 6.3856), (6.3660, 6.3963), (5.9370, 5.9451), (5.9286, 5.9443), (5.9921, 5.9997)),
}


def sgn(x, d=4):
    return ("+" if x >= 0 else "−") + f"{abs(x):.{d}f}"


def var_clock(dp):
    rows = []
    for v in VOLTS:
        if v not in FIXED:
            rows.append((f'data-vrow="{v}"', [VNAMES[v], (NOT_EVAL, "", 6)]))
            continue
        f, nom, fnc, ln, lnc, a7, a3, a3nc, save = FIXED[v][dp]
        rows.append((f'data-vrow="{v}"', [VNAMES[v], (f"{f:.3f}", "n"), (f"{fnc:.3f}", "n"), (f"{nom:.3f}", "n"), (f"{ln} / {lnc}", "n"),
                                           (f"{n(a3, 1)} / {n(a3nc, 1)}", "n"), (save, "n")]))
    return table(["Supply", ("Lane clock<small>GHz, with the clamp</small>", "n"), ("Lane clock<small>GHz, no clamp</small>", "n"),
                  ("Typical corner<small>GHz, arithmetic</small>", "n"), ("Lanes per channel<small>with / without the clamp</small>", "n"),
                  ("Chip, projected 3 nm<small>mm², with / without</small>", "n"), ("Area saved<small>by the clamp</small>", "n")], rows,
                 foot="<b>Source</b> the yield model, for 99.95% of chips of 32 channels at 1 TB/s. Both clocks meet the same yield "
                      "target; the clock without the clamp needs an effective margin of 5.19 to 5.82σ on the matrix rows. Areas "
                      "are roll-ups, lanes plus controllers and their memories, and the 3 nm figures are the 7 nm roll-up times "
                      "0.312. No block is built with these lane counts. The typical-corner clock is the clock with the clamp "
                      "times the model's variation factor and is arithmetic done here; the reports print only the clocks with "
                      "margin. At 0.55 V and 0.50 V the NC-1 clock is set by the softmax macro at 4.8σ, and in every other row "
                      "by the matrix rows.")


def var_fraction():
    rows = [(f'data-vrow="{v}"', [VNAMES[v]] + [(f"{x:.1f}%", "n") for x in CLAMP_PCT[v]]) for v in CLAMP_PCT]
    rows.append(('data-vrow="045"', ["0.45 V", (NOT_EVAL, "", 5)]))
    return table(["Supply"] + [(f"NC-{i}", "n") for i in range(1, 6)], rows, style="max-width:40rem",
                 foot="<b>Reading</b> share of matrix rows clamped, averaged over the chip, on the chip at the 99.95th percentile of "
                      "the yield model. A second model of the same date, which trades compression against area and yield, gives "
                      "2.27% for NC-5 at 0.50 V where this table gives 1.8%, with 5.21% in the worst lane.")


VAR_DIES = table(
    ["Chip", ("Rows clamped", "n"), ("CPU corpus, seen<small>bits per byte against no clamp</small>", "n"),
     ("GPU corpus, seen<small>bits per byte against no clamp</small>", "n")],
    [["Nominal, median and 95th percentile", ("0%", "n"), ("0", "n"), ("0", "n")],
     ["99.95th percentile, chip average", ("1.0 to 3.9%", "n"), ("+0.0075 to +0.0316", "n"), ("+0.0071 to +0.0197", "n")],
     ["99.95th percentile, worst single lane", ("7.8 to 11.5%", "n"), ("", "n"), ("", "n")],
     ["99.99th percentile, chip average", ("about 10%", "n"), ("+0.013 to +0.100", "n"), ("+0.028 to +0.089", "n")],
     ["Hot spot: 8 to 14 neighbouring rows", ("8.6 to 13.0%", "n"), ("+0.034 to +0.139", "n"), ("+0.013 to +0.086", "n")],
     ["Chip at 4.0σ", ("26 to 29%", "n"), ("+0.094 to +0.558", "n"), ("+0.093 to +0.390", "n")],
     ["Chip at 4.8σ", ("77%", "n"), ("NC-1: +0.619", "n"), ("", "n")]],
    style="max-width:52rem",
    foot="<b>Source</b> bit-exact software model of the hardware arithmetic, 512 B blocks, 1024ths coder, models fine-tuned for "
         "clamping; ranges are over the five design points. The worst single lane on the 99.95th-percentile chip clamps 11.46, "
         "10.16, 9.38, 8.59 and 7.81% of its rows for NC-1 to NC-5. The clamped rows are those of the yield model at the 0.55 V "
         "operating point (clock period 612 ps, guardband +35 ps), reused for all three supplies. Every case decodes without "
         "loss. An empty cell means the value is not quoted here.")


def var_cost():
    short = {"CPU corpus, workloads seen in training": "CPU, seen", "CPU corpus, held out (estimate)": "CPU, held out<small>estimate</small>",
             "GPU corpus, workloads seen in training": "GPU, seen", "GPU corpus, held out (estimate)": "GPU, held out<small>estimate</small>"}
    head = ["Design point"] + [(short[k], "n") for k in BPB]
    rows = []
    for i, dp in enumerate(NCS):
        rows.append((f'data-dp="{dp}"', [f"NC-{i + 1}"] + [(f"{BPB[k][i][0]:.4f} → {BPB[k][i][1]:.4f}<small>{sgn(BPB[k][i][1] - BPB[k][i][0])}</small>", "n")
                                                       for k in BPB]))
    return table(head, rows,
                 foot="<b>Source</b> bits per byte on 512 B blocks, with no rows clamped and then on the chip at the 99.95th percentile, "
                      "from the bit-exact software model of the hardware arithmetic with the 1024ths "
                      "coder and models fine-tuned for clamping. The differences are subtractions done here. The held-out rows are "
                      "estimates and not direct measurements: the floating-point result with each workload held out, plus the "
                      "coder's cost measured on one fold that holds out 5 CPU and 4 GPU workloads. Their differences are within "
                      "±0.03 and of both signs. On held-out CPU data NC-5 is worse than NC-3 and NC-4. Encoding then decoding "
                      "776,752 blocks of 512 B gave no mismatch. A further 1,247,232 blocks were round-tripped with randomly "
                      "chosen clamped rows, on NC-1, NC-4 and NC-5 only and with five seeds; real slow rows are not random, "
                      "because they follow the fan-in and the placement of a row.")


VAR_SPICE = table(
    ["Supply", "Self-test guardband", "Supply droop in use", ("Escapes<small>importance samples</small>", "n"), "Status"],
    [('data-vrow="070"', ["0.70 V", "none", "−15 mV", ("250 of 1,000", "n"), "simulated; shows the guardband is needed"]),
     ('data-vrow="070"', ["0.70 V", "+20 ps", "−15 mV", ("0 of 2,000 (below 2.40 × 10⁻⁶)", "n"), "simulated"]),
     ('data-vrow="055"', ["0.55 V", "none", "−15 mV", ("285 of 1,000", "n"), "simulated"]),
     ('data-vrow="055"', ["0.55 V", "+35 ps", "−5 mV", ("0 of 2,000 (below 1.06 × 10⁻⁶)", "n"), "simulated"]),
     ('data-vrow="055"', ["0.55 V", "+80 ps", "−15 mV", ("0 of 2,000", "n"), "simulated"]),
     ('data-vrow="050"', ["0.50 V", "none", "−15 mV", ("314 of 1,000", "n"), "simulated"]),
     ('data-vrow="050"', ["0.50 V", "+65 ps", "−5 mV", ("1 of 2,000 (4.80 × 10⁻⁵)", "n"), "simulated; one escape"]),
     ('data-vrow="050"', ["0.50 V", "+80 ps", "−5 mV", ("no run shown", "n"), "the value the yield model uses; a recommendation"]),
     ('data-vrow="050"', ["0.50 V", "+165 ps", "−15 mV", ("0 of 2,000", "n"), "simulated"]),
     ('data-vrow="045"', ["0.45 V", (NOT_EVAL, "", 4)])],
    foot="<b>Source</b> SPICE on one extracted matrix row with the self-test comparator and clamp latch, 266 to 272 FinFETs, "
         "27,910 transients in all. The self-test runs at the nominal supply with the clock shortened by the guardband; an escape "
         "is a row that passes the test and then fails in use under the droop. The 30 deterministic runs over six corners "
         "(three supplies at 55 and 90 °C) all pass, and a clamped row's output stays within 2 mV of zero. The row-to-row "
         "spread fitted from these runs is 0.0614, 0.1056 and 0.1410 in the logarithm of delay at 0.70, 0.55 and 0.50 V. The "
         "yield model's figure of no escape in 42,624 rows is a result of that sampled model. It is not a SPICE or gate-level "
         "result.")

VAR_PILOT = table(
    ["", ("Matrix macro without the clamp", "n"), ("Pilot macro with self-test and clamp", "n")],
    [["Outline", ("66.49 × 70.69 µm", "n"), ("71.82 × 71.82 µm", "n")],
     ["Cells", ("12,037", "n"), ("15,756", "n")],
     ["Standard-cell area", ("2,935.2 µm²", "n"), ("3,335.8 µm² (+400.6 µm²)", "n")],
     ["Fastest clock, 0.70 V, typical corner", ("2.354 GHz", "n"), ("2.792 GHz", "n")],
     ["Fastest clock, 0.50 V, typical corner", ("1.178 GHz", "n"), ("1.211 GHz", "n")],
     ["Energy per cycle, 0.70 V, assumed activity 0.25", ("11.95 pJ", "n"), ("13.53 pJ (+1.58 pJ)", "n")],
     ["Leakage, 0.70 V", ("196.2 µW", "n"), ("242.7 µW", "n")],
     ["Design-rule violations", ("0", "n"), ("0", "n")]],
    style="max-width:50rem",
    foot="<b>Source</b> the two placed and routed macros, both carrying the trained first-layer weights of NC-1 (96 rows of 48 "
         "inputs); static timing on extracted wiring. The pilot adds 96 clamp latches, 384 AND gates, 96 four-bit reference "
         "latches and 4 self-test pins, and tests all 96 rows in about 192 clock cycles. The added cells are 2.03% of the "
         "area of the NC-1 lane's macros and 0.62% of the routed lane. The power roll-up puts the clamp at +0.55 pJ per cycle "
         "at 0.70 V and 0.14 to 0.26 W for NC-1. The pilot is the only macro with the clamp; no routed lane, bank or top "
         "contains it.")

VAR_ONEMACRO = table(
    ["Rows clamped in the pilot macro's matrix", ("Share of 96 rows", "n"), ("29-file corpus, 4 KB<small>bits per byte</small>", "n"),
     ("GPU corpus<small>bits per byte</small>", "n")],
    [["No rows", ("0%", "n"), ("3.9831", "n"), ("6.6320", "n")],
     ["The slowest row", ("1.04%", "n"), ("3.9878 (+0.0047)", "n"), ("6.6298 (−0.0022)", "n")],
     ["The two slowest rows", ("2.08%", "n"), ("3.9881 (+0.0050)", "n"), ("6.6302 (−0.0018)", "n")],
     ["The four slowest rows", ("4.17%", "n"), ("3.9879 (+0.0048)", "n"), ("6.6296 (−0.0024)", "n")]],
    style="max-width:50rem",
    foot="<b>Source</b> an earlier test on NC-1 with a software arithmetic coder, clamping the rows that static timing of the "
         "routed pilot macro ranks slowest. The source labels the first corpus CPU29, which we read as the early 29-file general "
         "corpus; it is not the 21-workload CPU memory corpus of the other tables.")


def var_extra():
    def chart(dp):
        def one(v):
            if v not in FIXED:
                return f'<div class="notin"><strong>0.45 V</strong> was {NOT_EVAL}.</div>'
            key = "x-variation-margin" if (dp, v) == ("nc1", "070") else f"x-variation-margin-{dp}-{v}"
            return f'<div class="canvas">{G[key].svg(mode="explorer")}</div>'
        return by_v(one)
    return (sub("Clock period with and without the clamp", "For the design point and supply selected above; shorter is faster. The "
                "dashed line marks the typical corner with no margin.", per_dp(chart))
            + sub("Fixed lane clock, lanes and area by supply", "For the selected design point. The row for the selected supply is "
                  "highlighted. These are static operating points evaluated one at a time.", per_dp(var_clock))
            + sub("How many rows are clamped", "", var_fraction())
            + sub("Slower chips and what they cost", "", VAR_DIES)
            + sub("Compression with and without clamped rows", "The row for the selected design point is highlighted.", var_cost())
            + sub("Does a row that passes the self-test stay fast enough", "", VAR_SPICE)
            + sub("The pilot macro", "", VAR_PILOT)
            + sub("Clamping the slowest rows of the pilot macro", "", VAR_ONEMACRO))


# ---------------------------------------------------------------- hardened arrays
def fixed_status(types, status, unit):
    """macro_view with three reader-facing replacements: the status line; the geometry line; and the first line of each tooltip,
    which the layout data fills with an instance name ('<unit> <index>', the label of the architecture view, is shown in its place)."""
    base = macro_view(types)

    def f(dp):
        h = base(dp)
        if h is None:
            return None
        h = re.sub(r'<p class="prov"><b>Status</b>.*?</p>', lambda m: f'<p class="prov"><b>Status</b> {P(status)}</p>', h, flags=re.S)
        h = re.sub(r'<p class="prov"><b>Geometry</b>.*?</p>', '<p class="prov"><b>Geometry</b> the placement that was routed.</p>', h,
                   flags=re.S)
        return re.sub(r'(data-tip|aria-label)="u_[a-z0-9]+_(\d+)\n', lambda m: f'{m.group(1)}="{unit} {m.group(2)}\n', h)
    return f


TILE_STATUS = ("Placed and routed with no design-rule violations. The clock tree was rebuilt afterwards with all 385 pins kept in place "
               "(skew between the clock pins of its macros 294.9 ps to 28.35 ps, as reported by the layout run). Timing simulation after "
               "the repair covers the tile's own 1,141 cells, with the macros as stubs.")
STACK_STATUS = ("Placed and routed with no design-rule violations. A ten-buffer clock tree was added afterwards with all 385 pins kept in "
                "place (skew between the clock pins of its tiles 629.6 ps to 44.67 ps, as reported by the layout run). Timing simulation "
                "after the repair covers the stack's own 10 cells, with the tiles as stubs.")


def tile_geom(dp, container):
    S = area_shares(dp, container=container)
    if not S:
        return None
    t = [k for k in S if k != "_outline"][0]
    return S[t]["pct"], S[t]["pct"] / S[t]["n"], S[t]["n"]


# ================================================================ nodes
def nodes():
    N = []

    # ------------------------------------------------------------ ternary matrix-vector macro
    mv = Node(
        "ternary-matvec", "Ternary matrix-vector macro", "cir", parent="lane", crumb="Matrix macro",
        lede=P("One layer of the network as a block of adders. The ternary weights are fixed in the layout, so each output is a sum of "
               "selected input bits, and the macro holds no multiplier and no weight memory."),
        plain=P(r"""
<p>A layer of the predictor takes a vector of small integers, the activations, and produces a new vector. Each output is a weighted sum of
the inputs. In this codec every weight is −1, 0 or +1, so the weighted sum has three cases per input. A weight of +1 adds the input, −1
subtracts it, and 0 leaves it out.</p>
<p>With three inputs \(a = (3, -2, 5)\) and weights \((+1, 0, -1)\) the output is \(3 - 5 = -2\). The second input never reaches the adder.</p>
<p>The weights are known when the chip is designed, so the choice is made in the wiring. A weight of +1 connects the input's bits to the
adder tree. A weight of −1 connects the inverted bits and leaves a small correction, which is folded into one constant per output. A
weight of 0 has no wire and no cell. In the hardened 48 × 96 macro, 94 of the 96 outputs connect 17 of the 48 inputs and the other two
connect 16.</p>
<p>The sum is then divided by 8 with a shift, negative results become 0, results above 7 become 7, and a table of eight entries returns
the square of that value divided by 4. This is the layer's activation function. The macro is cut into four pipeline stages, so a new
input vector can enter on every clock cycle and each result appears four cycles later.</p>"""),
        math=P(r"""
<p>For output \(j\) of the 48 × 96 macro, with ternary weights \(\hat w_{ji} \in \{-1, 0, +1\}\) and signed four-bit activations
\(a_i \in \{-8, \dots, 7\}\):</p>
<div class="eqd">\[ s_j = \sum_{i=1}^{48} \hat w_{ji}\, a_i . \]</div>
<p>Write \(a = -8x_3 + 4x_2 + 2x_1 + x_0\) in two's complement and let \(\bar x = 1 - x\) be an inverted bit. Then</p>
<div class="eqd">\[ +a = 8\bar x_3 + 4x_2 + 2x_1 + x_0 - 8, \]\[ -a = 8x_3 + 4\bar x_2 + 2\bar x_1 + \bar x_0 - 7. \]</div>
<p>Each term is now four non-negative bits and a constant. With \(n^+_j\) weights of +1 and \(n^-_j\) weights of −1 in row \(j\), the
constants add up to \(c_j = -8n^+_j - 7n^-_j\), known at design time. The row sum is a count of ones in each binary column plus that
constant:</p>
<div class="eqd">\[ s_j = \sum_{b=0}^{3} 2^b\, P_{j,b} + c_j, \]\[ r_j = \min\!\big(7, \max(0, \lfloor s_j / 8 \rfloor)\big), \qquad y_j = \operatorname{round}\!\big(r_j^2 / 4\big), \]</div>
<p>where \(P_{j,b}\) is the number of ones among the selected bits of weight \(2^b\). Row 0 of the hardened matrix has \(n^+ = 6\) and
\(n^- = 11\), so \(c_0 = -48 - 77 = -125\), which is 1110000011 as a 10-bit two's-complement number.</p>
<p>The head macro takes unsigned three-bit inputs, so only the weights of −1 need a correction and \(c_j = -7n^-_j\). Its sum is shifted
right by 2 and limited to the signed six-bit range −32 to 31. These are the logits that go to the [[nibble-softmax|softmax]].</p>"""),
        logic=P(r"""
<p>The macro is 96 copies of one row structure, one per output, sharing the input drivers. Every input bit has a buffered true copy and
an inverted copy, with one driver for every 16 loads.</p>
<ol class="steps">
<li><b>Stage 1.</b> For each row and each of the four bit planes, the selected bits enter [[cell-pop7|7:3 counters]] seven at a time, and
two or three left over enter a [[cell-full-adder|full adder]]. A 17-input row uses two counters and one full adder per plane. Across the
macro that is 768 counters and 384 full adders, and their 3,072 output bits are registered.</li>
<li><b>Stage 2.</b> The row constant enters as fixed ones, and two levels of full adders shorten the columns: 1,585 full adders and
1,790 registered bits. After this stage the tallest column of every row still holds five bits, and five to seven in the head macro.</li>
<li><b>Stage 3.</b> More full-adder levels leave at most three bits per column: 578 full adders and 1,261 registered bits.</li>
<li><b>Stage 4.</b> A last three-to-two level and a 10-bit carry-propagate adder produce the sum. The shift, the clamp and the square
table follow, and the 384 output bits are registered.</li>
</ol>
<p>The [[popcount-tree|compressor tree]] node works one row through these stages. The full adder used here delivers inverted outputs,
and the generator tracks the polarity of every wire. It places an [[cell-inverter|inverter]] on both outputs of each stage-1 adder
(768 inverters), on the minority bits where an adder would otherwise receive true and inverted bits together (561), and on every bit
still inverted before the third register (621). That is 1,950 inverters for 2,547 adders.
Each register is a row of [[cell-flop|flip-flops]].</p>
<p>The macro is bit-parallel: all four bits of every activation are summed in one pass. Bit-serial macros, which push one bit plane per
cycle through a smaller tree, were hardened for other matrices. No matrix was built both ways. Across the macros that exist, bit-parallel
needs 4.6 to 10.2 times less area for the same throughput at 0.70 V and about 2.5 to 2.9 times less energy per weight, while bit-serial
is smaller per weight (0.40 to 0.76 against 0.79 to 1.08 µm² per weight).</p>"""),
        circuit=P(r"""
<p>The routed 48 × 96 macro holds 13,352 cells. Four custom cells carry the arithmetic and the pipeline: 2,547 mirror full adders, 768
7:3 counters, 1,395 inverters and 1,628 four-bit flip-flop cells holding 6,512 bits. Together they cover 44.1% of the 4,996.8 µm² die,
and the flip-flops alone cover 20.0%. The rest is stock ASAP7 standard cells, limited to gates with at most three transistors in series:
input drivers, repeaters, 587 of the 1,950 inverters in the tree, among them every inverter placed where polarities mix, the final
adder, the clamp and the square table.</p>
<p>The clock reaches the flip-flops through a synthesised tree of 153 buffers with 14.09 ps of skew at 0.70 V. The worst pipeline stage
takes 324.18 ps at 0.70 V and 724.28 ps at 0.50 V on extracted wiring. That gives 2.889 GHz and 1.315 GHz with an ideal clock and an
uncertainty allowance, or 2.417 GHz and 1.366 GHz with the routed clock tree and no allowance. The two pairs are not on the same
basis, which is why the routed-clock figure is the lower one at 0.70 V and the higher one at 0.50 V.</p>
<p>Energy per clock cycle is 12.22 pJ at 0.70 V and 5.42 pJ at 0.50 V for an assumed switching activity of 0.25. Driven by activations
recorded from CPU memory traces, the same routed macro uses 13.27 pJ per cycle at 0.70 V and 2.00 GHz, and the clock network takes 41.4%
of that. Per weight the macro costs 1.08 µm² and 2.65 fJ per cycle at 0.70 V.</p>
<p>The head macro has the same structure with 780 counters, 1,784 full adders and 1,154 flip-flop cells on a 3,925.3 µm² die. Its inputs
are mostly zero after the squaring activation, so it switches less: 4.84 pJ per cycle for an assumed activity of 0.05, and 6.16 pJ on the
CPU-trace stimulus at 0.70 V.</p>"""),
        notes=P(r"""
<p>{{meas}} Both macros are placed and routed in the ASAP7 7 nm predictive kit with no design-rule violations. Cell counts are from the
routed netlists. Stage delays, clock frequencies and the activity-based energies are from static timing analysis on extracted wiring at
the typical corner, at 25 °C for 0.70 V and 55 °C below. After the clock tree was rebuilt, gate-level simulation with back-annotated
delays ran 80 vectors at 2.00 GHz at the typical and the fast corner with no setup or hold violation and no mismatch against the
reference model. The first version of the macro had failed that test with 11,425 hold violations, caused by 82 ps of skew in a hand-built
clock tree and by register-to-register paths with no logic between them. The trace-driven energies are from the same kind of simulation
with recorded activations as stimulus.</p>
<p>{{meas}} A macro of this structure now exists for every slice of every matrix of the five models trained on the GPU corpus, each with
its own trained weights fixed in the wiring: 587 macros across NC-1 to NC-5, 412 of them for NC-5. Gate-level simulation checked them
bit for bit against the weight files, directly on 27 of 27 macros for NC-1 to NC-3 and on 42 of 42 in the six worst tiles of NC-5. The
NC-1 first-layer macro with trained weights has timing at five corners: 2.495 GHz at the typical corner, 1.786 GHz at the slow corner
at 0.63 V and 0.854 GHz at the slow corner at 0.50 V. Its routed netlist is proven equivalent to its RTL on 8,429 compare points, its
layout matches its schematic, and its supply drop at 0.70 V is reported as 4.60% and 3.89%. Its antenna check is not clean: nets
above the ratio limit went from 1,919 to 948. A variant of the same macro carries the boot-time self-test and clamp; it is the pilot
described under [[variation|variation]].</p>
<p>{{model}} No library corner exists at 0.55 V, so the macro has no timing or energy at that supply. The 0.45 V values are interpolated
between the 0.50 V and 0.40 V results and fall close to the 0.40 V values for a reason that was not established; treat them as suspect.
The lane clock and the latency in the annotations are the fixed clock of the selected design point at 0.70, 0.55 and 0.50 V, set by a
yield model for 99.95% of chips with the boot-time clamp; 0.45 V was not evaluated under the fixed clock. For NC-1 that clock is 1.745,
0.786 and 0.431 GHz. The simulations and trace energies quoted here ran at 2.00 GHz and 0.595 GHz, above those clocks. An earlier
scheme set the clock from a per-channel replica and gave 2.021, 0.879, 0.600 and 0.348 GHz; it is no longer the design.</p>
<p>The per-stage adder counts on the diagram were obtained by replaying the generator's reduction on the hardened weights; they sum to
the routed totals. An area annotation is a cell count times the measured cell footprint over the die. The 1,395 custom inverters, 1.2% of the die,
are not assigned to a stage; another 587 stock inverters in the tree are counted with the standard cells. The final-adder stage and
the clock tree are standard cells whose area was not reported separately. The
power annotation is the clock network's share of the macro's energy on CPU-trace stimulus in the NC-1 lane, and exists at 0.70 V and
0.50 V only.</p>
<p>The counts, shares and footprints on this page describe the 48 × 96 macro as first hardened and the earlier lane layouts, which
tile that macro as an area and timing stand-in for each design point's own matrices, with the first of the two output heads placed
twice. In that earlier NC-1 lane the wiring between macros packs bit fields to exercise area and timing, and each macro was checked
bit-exactly against its own reference model; that is not the same as the lane computing the trained network end to end. Three
footprints exist for the 48 × 96 macro: 70.688 × 70.688 µm from hardening, which the area figures here use; 65.075 × 70.688 µm
reported after the clock-tree repair; and 66.624 × 70.848 µm in the lane placement, which the footprint table shows. The head macro
differs in the same way, 62.652 against 62.784 µm square. The differences are unresolved. No silicon exists.</p>"""),
        diagram=G["x-ternary-matvec"],
        mono=[("cir-macros", "Hardened macros"), ("uarch-bitpar", "Bit-parallel versus bit-serial"), ("cir-ntv", "Near-threshold operating points")],
        facts=[("Copies in one lane", "ternary-matvec.inst.{dp}", "earlier lane layout"),
               ("Share of the lane outline", "ternary-matvec.share.{dp}", "footprints used in the earlier lane placement"),
               ("Fastest clock, 48 × 96 macro", "ternary-matvec.fmax.{v}", "typical corner, ideal clock plus uncertainty"),
               ("With the routed clock tree", "ternary-matvec.fprop.{v}", "real clock arrival times, no uncertainty allowance"),
               ("Energy per cycle, activity 0.25", "ternary-matvec.e.{v}"),
               ("Energy per cycle, CPU traces", "ternary-matvec.etrace.{v}", "activations of the NC-1 model"),
               ("Fixed lane clock", "ternary-matvec.clk.{dp}.{v}", "modelled: yield model for 99.95% of chips, with the boot-time clamp"),
               ("Four stages at the lane clock", "ternary-matvec.lat.{dp}.{v}", "at the fixed lane clock")],
        dp_dependent=True, v_dependent=True, stage_extra=mv_extra())
    N.append(mv)

    # ------------------------------------------------------------ compressor tree
    def crow(name, go, io, ntx, um2, n1, n2, status):
        nm = f'<button type="button" class="lk" data-go="{go}">{name}</button>' if go else name
        return [nm, (io, "n"), (f"{ntx}<small>{um2} µm²</small>", "n"), (n1, "n"), (n2, "n"), status]
    used = table(
        ["Counter cell", ("In → out<small>bits</small>", "n"), ("Transistors<small>cell area</small>", "n"),
         ("48 × 96 macro<small>cells</small>", "n"), ("Head macro<small>cells</small>", "n"), "Status"],
        [crow("Full adder, 2 fins", "cell-full-adder", "3 → 2", 24, "0.204", "2,547", "1,784",
              "used in stages 1 to 3 (stages 2 and 3 in the head macro)"),
         crow("7:3 counter", "cell-pop7", "7 → 3", 100, "0.816", "768", "780", "used in stage 1"),
         crow("Full adder, 1 fin", "", "3 → 2", 24, "0.204", "0", "0", "library only"),
         crow("4:2 compressor", "cell-compressor-42", "5 → 3", 54, "0.496", "0", "0", "library only"),
         crow("15:4 counter", "", "15 → 4", 282, "2.508", "0", "0", "library only"),
         crow("Carry-save accumulator bit", "", "3 → 2, registered", 76, "0.729", "0", "0", "library only")],
        foot="<b>Source</b> counts from the routed netlists; cell sizes from the extracted layouts. Library only means laid out and "
             "characterised for the older language-model chip, where the 15:4 counter and the 4:2 compressor were the main counters "
             "and the accumulator bit served the bit-serial tiles, and not instantiated in the routed codec macros. The 1-fin adder "
             "circuit also forms the first level inside the 7:3 counter.")
    N.append(Node(
        "popcount-tree", "Compressor tree", "cir", parent="ternary-matvec",
        lede=P("Adds a tall stack of bits by counting the ones in each binary column and passing the counts to the left, so that no carry "
               "travels far until the last adder."),
        plain=P(r"""
<p>Adding 17 numbers one after another would take 16 full-width additions, each waiting for its carries. A compressor tree does the whole
sum in one sweep. It treats the numbers as columns of bits. Every bit in a column has the same weight, so the order inside a column does
not matter and only the number of ones counts.</p>
<p>A counter cell takes several bits from one column and returns how many were 1, written in binary. A [[cell-full-adder|full adder]] is
the smallest counter. It takes three bits and returns two: a sum bit that stays in the column and a carry bit that moves one column to the
left. A [[cell-pop7|7:3 counter]] takes seven bits and returns three, spread over three columns. Each pass makes every column shorter.
When no column holds more than three bits, one ordinary adder finishes the sum.</p>
<p>The diagram follows row 0 of the hardened 48 × 96 matrix. It starts with 68 bits, 17 in each of four columns, and reaches 16 bits in
three passes. Each pass is one pipeline stage of the macro.</p>"""),
        math=P(r"""
<p>A column of weight \(2^b\) contributes \(2^b\) times its number of ones. A counter with \(n\) inputs and \(m\) outputs replaces \(n\)
bits \(x_1 \dots x_n\) of one column by bits \(c_0 \dots c_{m-1}\) with</p>
<div class="eqd">\[ \sum_{k=1}^{n} x_k = \sum_{t=0}^{m-1} 2^t c_t , \]</div>
<p>and places \(c_t\) in column \(b + t\). The total is unchanged and the number of bits falls by \(n - m\). The full adder is the case
\(n = 3\), \(m = 2\), and the 7:3 counter is \(n = 7\), \(m = 3\).</p>
<p>For one bit plane of a 17-input row, two 7:3 counters and one full adder turn 17 bits into 8. In the worked example under the diagram the
three cells see 5, 4 and 2 ones and return 101, 100 and 10. The four planes together leave 32 bits, in columns of height 3, 6, 8, 8, 5 and 2
from column 0 upward.</p>"""),
        logic=P(r"""
<p>A generator builds the tree from the weight matrix, one row at a time.</p>
<ol class="steps">
<li><b>Stage 1</b> works inside each bit plane. Seven selected bits at a time enter a 7:3 counter. Four to six left over share a counter
whose unused inputs are tied to 0, two or three go to a full adder, and a single bit passes through.</li>
<li><b>Stage 2</b> adds the row constant as fixed ones in the columns where its binary pattern has a 1, then applies two levels of
full adders. The generator would stop earlier if every column held at most four bits; with these weights no row gets there, and the
tallest column still holds five bits, as column 4 of row 0 does in the diagram. In the head macro it holds five to seven. The fixed
ones come from tie cells and are not registered.</li>
<li><b>Stage 3</b> applies full-adder levels until every column holds at most three bits, two levels in every row of this macro and
two or three in the head macro.</li>
<li><b>Stage 4</b> finishes outside the tree with one more three-to-two level and a 10-bit carry-propagate adder, both synthesised from
standard cells.</li>
</ol>
<p>The sum is kept to 10 bits, enough for 17 four-bit terms and the constant, and bits that would land in column 10 or above are dropped.
For row 0 the constant −125 is 1110000011, so fixed ones enter columns 0, 1, 7, 8 and 9.</p>"""),
        circuit=P(r"""
<p>In the routed 48 × 96 macro the tree is 768 7:3 counters, 2,547 full adders and 1,950 inverters. Of the inverters, 1,363 are the
custom 2-fin cell and 587 are stock inverters. The head macro has 780 counters, 1,784 adders and 811 inverters, 315 of them the custom
cell. Counters and adders take 12.5% and 10.4% of the die of the 48 × 96 macro, and its 1,395 custom inverters, 32 of them outside the
tree, take 1.2%. Every full adder in the routed netlists is the 2-fin variant. The generator names the 1-fin variant, and the two
share a footprint and pins, so the likely cause is the place-and-route resizer choosing the stronger cell; this was not confirmed.</p>
<p>The full adder is static CMOS with inverted outputs. It computes the same function on inverted inputs, with inverted results,
so a level fed with true bits hands inverted bits to the next level at no cost. The generator adds an inverter in three places: after
each stage-1 adder, where the three bits offered to an adder differ in polarity, and on every bit still inverted before the third
register.</p>
<p>In the timing library the macros were timed with, a 7:3 counter takes 113 ps and a full adder 98 ps at 0.70 V, and 208 ps and
176 ps at 0.50 V. The worst stage of the routed macro, with wires, register overhead and the final adder, is 324 ps at 0.70 V.</p>
<p>A 15:4 counter would cover a plane with fewer cells, and it was the main counter on the older chip. As one pipeline stage it took
170 ps at 0.70 V in the extracted-layout deck used for planning, 29.4 of that deck's 5.8 ps inverter delays against a planned stage of
22 to 25, so the design moved to 7:3 counters followed by a register. The same cell measures 402.5 ps in the cell characterisation
with the early model and 203.1 ps in the timing library; the three figures use different decks and loads and are not comparable. The
planned stage length was not kept. The worst stage of the routed macro is 324 ps.</p>"""),
        notes=P(r"""
<p>{{meas}} Cell counts are from the routed netlists. Cell delays are the timing library's nominal table point at the typical corner
with low-threshold devices.</p>
<p>{{model}} The column heights and the per-stage counts for row 0 were derived by replaying the generator's reduction rules on the
hardened weight file. Over all rows the result matches the routed counts (768 counters; 384 + 1,585 + 578 = 2,547 full adders) and the
register bits per cut (3,072, 1,790, 1,261 and 384).</p>
<p>The choice of four register cuts rests on an analytical sweep made before layout, which predicted 4.93 GHz at 0.70 V. The routed
macro reaches 2.889 GHz, and no routed version with a different number of cuts exists for this design.</p>"""),
        diagram=G["x-popcount-tree"], mono=[("cir-macros", "Hardened macros"), ("cir-cells", "Custom cells for a ternary datapath")],
        facts=[("Bits entering, row 0", "popcount-tree.in"), ("Bits registered after stages 1, 2 and 3, row 0", "popcount-tree.cuts"),
               ("7:3 counters, 48 × 96 macro", "popcount-tree.pop"), ("Full adders, 48 × 96 macro", "popcount-tree.fa"),
               ("7:3 counter delay", "popcount-tree.dpop.{v}", "characterised timing library"),
               ("Full adder delay", "popcount-tree.dfa.{v}", "characterised timing library")],
        v_dependent=True,
        stage_extra=(subfig("One bit plane, worked", G["x-popcount-plane"],
                            P("Seventeen selected bits of one bit plane, eleven of them 1. Two counters and one full adder return eight "
                              "bits that still add up to eleven. The full adder delivers its two bits inverted, and in stage 1 an inverter on each "
                              "restores them; the two inverters are named in its box and not drawn as gates."))
                     + sub("Counter cells in the library and in the final macros",
                           "Two of the six counter cells in the library are in the routed codec macros.", used))))

    # ------------------------------------------------------------ full adder
    fa_tt = tt(["A", "B", "CI", "ones", "carry", "sum", "CON", "SN"],
               [(0, 0, 0, 0, 0, 0, 1, 1), (0, 0, 1, 1, 0, 1, 1, 0), (0, 1, 0, 1, 0, 1, 1, 0), (0, 1, 1, 2, 1, 0, 0, 1),
                (1, 0, 0, 1, 0, 1, 1, 0), (1, 0, 1, 2, 1, 0, 0, 1), (1, 1, 0, 2, 1, 0, 0, 1), (1, 1, 1, 3, 1, 1, 0, 0)])
    N.append(Node(
        "cell-full-adder", "Mirror full adder", "cir", parent="popcount-tree", crumb="Full adder",
        lede=P("Adds three bits of equal weight and returns a two-bit count. This 24-transistor static CMOS cell is the unit from which the "
               "compressor tree is built."),
        plain=P(r"""
<p>A full adder has three inputs, A, B and CI, each 0 or 1, and counts how many of them are 1. The count is between 0 and 3, so it fits
in two bits. The low bit is called the sum and stays in the same binary column. The high bit is called the carry and belongs one column
to the left.</p>
<p>Inputs 1, 0, 1 hold two ones. Two is 10 in binary, so the carry is 1 and the sum is 0.</p>
<p>This cell delivers both results inverted: CON is the opposite of the carry and SN is the opposite of the sum. Leaving out the two
output inverters saves four transistors and one gate delay in each adder. The next level receives inverted bits, and a full
adder fed with three inverted bits returns the inverted count, so the polarity alternates from level to level and the arithmetic stays
correct. Where an adder would be offered bits of both polarities, or where a true bit is needed, an inverter is added back.</p>
<p>The circuit is the mirror adder found in textbooks, with the output inverters removed. What it made possible here is the abutted
[[cell-pop7|7:3 counter]] and a tree in which most adder outputs pass to the next level without an inverter. The 48 × 96 macro has
1,950 inverters in its tree for 2,547 adders, where adders with their own output inverters would carry 5,094.</p>"""),
        math=P(r"""
<div class="eqd">\[ A + B + C_I = 2\,\text{carry} + \text{sum} \]\[ \text{carry} = AB + C_I\,(A + B), \qquad \text{sum} = A \oplus B \oplus C_I \]</div>
<p>The first line is arithmetic. In the carry expression the + is a logical OR and a product is a logical AND. The cell computes the
inverted carry first and reuses it for the inverted sum, with \(\lnot\) for NOT:</p>
<div class="eqd">\[ \text{CON} = \lnot\big(AB + C_I\,(A + B)\big) \]\[ \text{SN} = \lnot\big(A\,B\,C_I + \text{CON}\cdot(A + B + C_I)\big) \]</div>
<p>Both functions are self-dual, which means that inverting all three inputs inverts the output. With a bar for an inverted input,
\(\operatorname{maj}(\bar A, \bar B, \bar C_I) = \lnot \operatorname{maj}(A, B, C_I)\) and
\(\bar A \oplus \bar B \oplus \bar C_I = \lnot\,(A \oplus B \oplus C_I)\), where maj is the majority of three bits. This is why a tree of these cells can alternate polarity
from level to level, with an inverter only where the bits offered to one adder do not share a polarity or where a true bit is needed,
and why the pull-up network of each stage can have the same shape as its pull-down network.</p>"""),
        logic=P(r"""
<p>At gate level the cell is two complex gates. The first is an AND-OR-invert gate that produces CON from A, B and CI. The second
produces SN from the same three inputs and CON. The sum is 1 when all three inputs are 1, or when the carry is 0 and at least one
input is 1.</p>""") + fa_tt + P(r"""
<p>The column "ones" is the number of inputs at 1. Carry and sum are its two binary digits, and CON and SN are their inverses.</p>"""),
        circuit=P(r"""
<p>The schematic is drawn from the cell generator's column netlist. A device name gives its layout column, so P3 and N3 share the third
gate line. Twelve columns hold 24 transistors on unbroken diffusion, 10 in the carry stage and 14 in the sum stage.</p>
<p>Each stage is a single complementary gate. In the carry stage the pull-down network connects CON to ground through CI in series with
A or B, or through A and B in series. The pull-up network has the same shape in pMOS devices. An ordinary CMOS gate needs the dual
network on the pull-up side, with series and parallel exchanged, and the majority function is its own dual, so the two networks can
mirror each other. The sum stage repeats the idea: A, B and CI in parallel, in series with a device driven by CON, beside a stack of
A, B and CI.</p>
<p>No path has more than three transistors in series, which keeps the cell usable at the low supplies, where cells with four or more
stacked devices were banned. The 1-fin and 2-fin variants share the netlist and the 0.756 × 0.27 µm footprint, 0.204 µm². The routed
macros use the 2-fin variant, 2,547 of them in the 48 × 96 macro.</p>
<p>On extracted layout the 2-fin cell switches in 55.5 ps for 0.65 fJ at 0.70 V and in 1.17 ns for 0.29 fJ at 0.45 V. In the timing
library the macros were timed with, its delay from carry-in to sum is 98.1 ps at 0.70 V, 176.5 ps at 0.50 V and 222.3 ps at 0.45 V.</p>
<p>The cell replaces the kit's 28-transistor full adder. In SPICE before layout the 1-fin cell used 0.356 fJ per addition, 1.67 times
less than the stock cell with 3-fin devices. On the older chip, stock adders placed one by one lost 66 to 75% of the matrix area to
routing and pin access, which is what abutting the adders inside larger cells removes.</p>"""),
        notes=P(r"""
<p>{{meas}} Both variants are laid out, pass the 48-rule design-rule deck and match their schematic. Delay and energy are SPICE on the
extracted layout. Two generations of transistor model were used, the early model behind the first table and the calibrated model
behind the library that timed the macros, and their numbers must not be mixed.</p>
<p>{{model}} The comparison with the stock adder is SPICE before layout. The library has no corner at 0.55 V. Its calibration against
five official ASAP7 cells gave a mean delay error of 7.6% and a mean leakage error of 57%, and leakage figures should be read with that
uncertainty.</p>"""),
        diagram=G["x-cell-full-adder"], mono=[("cir-cells", "Custom cells for a ternary datapath")],
        facts=[("Transistors", "cell-full-adder.tx"), ("Footprint", "cell-full-adder.fp"),
               ("In the 48 × 96 macro", "cell-full-adder.use"),
               ("Delay, carry-in to sum", "cell-full-adder.d.{v}", "characterised timing library, 2-fin"),
               ("Leakage", "cell-full-adder.lk")],
        v_dependent=True,
        stage_extra=(subfig("Gate level", G["x-cell-full-adder-gates"],
                            P("Two complex gates. The carry gate's inverted output CON is an input of the sum gate."))
                     + sub("Measured", "Both fin variants on extracted layout, then the delays the macros were timed with.",
                           early_table(["fa1", "fa2"]) + lib_table(["fa1", "fa2", "inv2"])))))

    # ------------------------------------------------------------ 4:2 compressor
    N.append(Node(
        "cell-compressor-42", "4:2 compressor", "cir", parent="popcount-tree",
        lede=P("Takes four bits of one column and a carry-in and returns a sum bit and two carries. It is built from two full adders, and "
               "it is in the cell library without being used in the final macros."),
        plain=P(r"""
<p>A 4:2 compressor shortens a column by two bits at a time. It takes four bits X0 to X3 of the same weight and a carry-in CI from the
compressor one column to the right. It returns a sum bit S in its own column and two bits, C and CO, for the next column.</p>
<p>CO depends only on X0, X1 and X2 and never on CI. A row of these cells can therefore hand carries sideways by one position without a
ripple along the row.</p>
<p>Take X = 1, 1, 0, 1 and CI = 1, five inputs with four ones. The first adder sees 1, 1, 0 and gives a sum of 0 and CO = 1. The second
sees that 0 with X3 = 1 and CI = 1 and gives S = 0 and C = 1. The outputs stand for 0 + 2 + 2 = 4.</p>"""),
        math=P(r"""
<div class="eqd">\[ X_0 + X_1 + X_2 + X_3 + C_I = S + 2\,(C + C_O) \]</div>
<div class="eqd">\[ s_1 = X_0 \oplus X_1 \oplus X_2, \qquad C_O = \operatorname{maj}(X_0, X_1, X_2) \]\[ S = s_1 \oplus X_3 \oplus C_I, \qquad C = \operatorname{maj}(s_1, X_3, C_I) \]</div>
<p>Here maj is the majority of three bits, 1 when at least two of them are 1, and \(s_1\) is the sum bit of the first adder.</p>"""),
        logic=P(r"""
<p>Two full adders in series. Each row of the table gives the two outputs of one adder for the number of ones among its three inputs.</p>""")
        + tt(["ones among X0, X1, X2", "CO", "s1", "", "ones among s1, X3, CI", "C", "S"],
             [(0, 0, 0, "", 0, 0, 0), (1, 0, 1, "", 1, 0, 1), (2, 1, 0, "", 2, 1, 0), (3, 1, 1, "", 3, 1, 1)])
        + P(r"""
<p>The first adder delivers its results inverted. X3 and CI are inverted to match, so the second adder sees three inverted bits and
returns S and C in true polarity. Only CO needs an inverter of its own. The diagram labels the inverted carry-in cin.</p>"""),
        circuit=P(r"""
<p>The transistor level of this cell is the composition drawn here: two copies of the [[cell-full-adder|24-transistor mirror adder]] and
three inverters, 2 × 24 + 3 × 2 = 54 transistors, in two rows of one 0.918 × 0.54 µm cell, 0.496 µm². The first adder and the two input
inverters use 1-fin devices; the second adder and the CO inverter, which drive the outputs, use 2-fin devices.</p>
<p>On extracted layout the cell takes 226 ps and 2.25 fJ per transition at 0.70 V, and 5.95 ns and 0.89 fJ at 0.45 V. In the timing
library the delay from X0 to S is 133.6 ps at 0.70 V and 251.3 ps at 0.50 V. The equivalent group of stock cells, two full adders and
three inverters, had 0.500 µm² of active area, 101.4 ps and 3.17 fJ in its own characterisation.</p>
<p>The cell belongs to the library built for the older language-model chip. The routed codec macros reduce their columns with 7:3
counters and full adders and contain no 4:2 compressor.</p>"""),
        notes=P(r"""
<p>{{meas}} Laid out, design-rule clean and schematic-matched; delay and energy by SPICE on the extracted layout. The stock-cell figures
come from a separate characterisation run and are not a like-for-like comparison. {{none}} Not instantiated in any routed macro of the
codec.</p>"""),
        diagram=G["x-cell-compressor-42"], mono=[("cir-cells", "Custom cells for a ternary datapath")],
        facts=[("Transistors", "cell-compressor-42.tx"), ("Footprint", "cell-compressor-42.fp"),
               ("In the final macros", "cell-compressor-42.use"),
               ("Delay, X0 to S", "cell-compressor-42.d.{v}", "characterised timing library")],
        v_dependent=True,
        stage_extra=sub("Measured", "On extracted layout, then in the characterised timing library.", early_table(["c42"]) + lib_table(["c42", "fa2"]))))

    # ------------------------------------------------------------ 7:3 counter
    N.append(Node(
        "cell-pop7", "7:3 counter", "cir", parent="popcount-tree",
        lede=P("Counts the ones among seven bits of equal weight and returns the count as a three-bit number. Four full adders and two "
               "inverters, abutted as one 100-transistor cell."),
        plain=P(r"""
<p>Seven wires of the same binary weight enter. The cell reports how many of them carry a 1, as a number from 0 to 7 on three outputs
C2, C1 and C0 with weights 4, 2 and 1. Seven bits have become three, and the total they stand for is unchanged.</p>
<p>Inputs 1 0 1 1 0 1 1 hold five ones, and the outputs read 101.</p>
<p>Inside, two full adders each count three of the inputs. A third adds their two sum bits and the seventh input, which gives C0. A
fourth adds the three carries, which gives C1 and C2.</p>"""),
        math=P(r"""
<div class="eqd">\[ \sum_{k=0}^{6} X_k = 4C_2 + 2C_1 + C_0 \]</div>
<p>With sum and carry bits \(s_a, c_a\) of the first adder, \(s_b, c_b\) of the second and the intermediate carry \(c_c\):</p>
<div class="eqd">\[ X_0 + X_1 + X_2 = s_a + 2c_a, \qquad X_3 + X_4 + X_5 = s_b + 2c_b, \]\[ s_a + s_b + X_6 = C_0 + 2c_c, \qquad c_a + c_b + c_c = C_1 + 2C_2 . \]</div>
<p>Adding the first two lines and \(X_6\), then applying the third and the fourth, gives
\(\sum_k X_k = C_0 + 2\,(c_a + c_b + c_c) = C_0 + 2C_1 + 4C_2\).</p>"""),
        logic=tt(["ones among X0 … X6", "C2", "C1", "C0"],
                 [(0, 0, 0, 0), (1, 0, 0, 1), (2, 0, 1, 0), (3, 0, 1, 1), (4, 1, 0, 0), (5, 1, 0, 1), (6, 1, 1, 0), (7, 1, 1, 1)])
        + P(r"""
<p>Any arrangement of the same number of ones gives the same outputs, so the 128 input combinations reduce to these eight rows.</p>
<p>The two first-level adders deliver inverted results (san, can, sbn, cbn in the diagram). X6 is inverted to match, so the third adder
sees three inverted bits and returns C0 and the carry cc in true polarity. cc is inverted once more so that the last adder also sees
three inverted bits and returns C1 and C2 true. Two inverters serve the whole cell.</p>"""),
        circuit=P(r"""
<p>The transistor level of this cell is the composition drawn here: four copies of the [[cell-full-adder|24-transistor mirror adder]]
and two inverters, 4 × 24 + 2 × 2 = 100 transistors, in two rows of one 1.512 × 0.54 µm cell, 0.816 µm². The two first-level adders and
the input inverter use 1-fin devices. The two adders that drive the outputs and the second inverter use 2-fin devices.</p>
<p>The adders are wired to each other inside the cell. The equivalent group of stock cells, four full adders and two inverters, had
0.875 µm² of active area, 147.7 ps and 5.75 fJ in its own characterisation; the custom cell measures 235 ps and 3.91 fJ at 0.70 V on
extracted layout, and 5.72 ns and 1.52 fJ at 0.45 V. In the timing library the macros were timed with, the delay to C2 is 113.2 ps at
0.70 V, 208.5 ps at 0.50 V and 272.0 ps at 0.45 V.</p>
<p>A 48 × 96 macro holds 768 of these cells, two for every row and bit plane, on 12.5% of its die. The head macro holds 780.</p>"""),
        notes=P(r"""
<p>{{meas}} Laid out, design-rule clean and schematic-matched; delay and energy by SPICE on the extracted layout; counts from the routed
netlists. The stock-cell group was characterised in a separate run with 3-fin devices, so the two sets of figures show the direction of
the trade, lower energy for a longer delay, and are not a controlled comparison.</p>
<p>Alternatives were simulated before layout and dropped: a transmission-gate version failed at 0.45 V, and a dual-rail domino version
used 20.4 fJ per cycle whatever the activity and failed four of five corners.</p>"""),
        diagram=G["x-cell-pop7"], mono=[("cir-cells", "Custom cells for a ternary datapath")],
        facts=[("Transistors", "cell-pop7.tx"), ("Footprint", "cell-pop7.fp"), ("In the 48 × 96 macro", "cell-pop7.use"),
               ("Delay to C2", "cell-pop7.d.{v}", "characterised timing library"), ("Leakage", "cell-pop7.lk")],
        v_dependent=True,
        stage_extra=sub("Measured", "On extracted layout, then in the characterised timing library. The 15:4 counter is shown for scale; it is "
                        "in the library and not in the final macros.", early_table(["pop7", "pop15"]) + lib_table(["pop7", "pop15", "fa2"]))))

    # ------------------------------------------------------------ flip-flop
    N.append(Node(
        "cell-flop", "Flip-flop", "cir", parent="ternary-matvec",
        lede=P("Stores one bit on each rising clock edge. A master-slave flip-flop made of two transmission-gate latches, 16 transistors "
               "per bit, with one clock inverter shared by the four bits of a cell."),
        plain=P(r"""
<p>A pipeline register holds the result of one stage steady while the next stage works on it. A flip-flop is one bit of such a register.
It looks at its input D only at the instant the clock rises and shows that value on its output Q until the next rising edge.</p>
<p>Inside are two latches in a row. A latch is a switch followed by a loop that holds a value. While the clock is low, the first latch,
the master, lets D through, and the second, the slave, is closed and holds the previous value on Q. When the clock rises the master
closes and keeps what it last saw, and the slave opens and passes that value to Q. D can change again without reaching Q, because the
master is now closed.</p>
<p>The macros use a cell that packs four such bits and one clock inverter. A 48 × 96 macro holds 1,628 of them, 6,512 bits, and they are
the largest single item of its area.</p>"""),
        logic=tt(["CLK", "D", "Q afterwards"], [("rising edge", 0, 0), ("rising edge", 1, 1), ("low, high or falling", "any", "unchanged")])
        + tt(["CLK", "input switch", "master loop", "middle switch", "slave loop", "Q shows"],
             [(0, "on", "open", "off", "closed", "stored value"), (1, "off", "closed", "on", "open", "value captured at the edge")])
        + P(r"""
<p>The second table lists the state of the four clocked elements in each clock phase. At any time one latch is transparent and the other
holds, so there is never a direct path from D to Q.</p>"""),
        circuit=P(r"""
<p>The schematic follows the generator's netlist for one bit. The data path is transmission gate, inverter, transmission gate, inverter:
D to m1 to m2 to s1 to Q. A transmission gate is an nMOS and a pMOS device in parallel, driven by opposite clock phases, so it passes
both logic levels fully.</p>
<p>Each latch closes its loop through a tristate inverter, a stack of four transistors whose middle two are clocked. The loop inverter is
switched off whenever the transmission gate into the same node is on. A storage node is therefore never driven from two sides at once,
and writing a new value needs no contest against the old one. That matters at low supply voltage, where a write that relies on one
device overpowering another is the first thing to fail.</p>
<p>One bit has 16 transistors. The four-bit cell has 4 × 16 and a two-transistor clock inverter, 66 in all, in 1.134 × 0.54 µm, which is
0.153 µm² per bit. Every device is 1-fin except the clock inverter.</p>
<p>In the timing library the macros were timed with, the clock-to-output delay is 36.6 ps and the setup time 15.1 ps at 0.70 V, 68.9 ps
and 36.6 ps at 0.50 V. On extracted layout with the early model the cell uses 0.98 fJ per bit for a transition and 0.33 fJ per bit per
cycle in the clock when the data is idle.</p>
<p>The design is a standard one. Its value here is size and clock load. The stock flip-flop with its inverter occupies 0.335 µm², so the
four-bit cell is 2.2 times smaller per bit, and before layout the two-bit version showed 4.4 times lower clock energy than the stock
cell. On the older chip, which used stock flip-flops, they took 25 to 34% of the matrix area and about 40% of its energy.</p>"""),
        notes=P(r"""
<p>{{meas}} Two-bit and four-bit cells are laid out, design-rule clean and schematic-matched, with SPICE on the extracted layout. The
final macros use the four-bit cell only. Its outputs are 1-fin, which makes it slower than the two-bit cell at the same load (36.6
against 26.7 ps clock-to-output at 0.70 V) for 19% less area per bit (0.153 against 0.190 µm²).</p>
<p>{{model}} The library gives a hold time of −5.2 ps at 0.70 V and exactly −10.0 ps at every lower supply. The uniform value looks
like the lower bound of the search and should not be read as a measurement. The comparison of energy with the stock cell is SPICE
before layout at an activity of 0.25.</p>
<p>Two alternatives were built and set aside. On a first-generation 64 × 128 matrix-vector macro, built both ways from the same netlist, two-phase
latches were 9.6% smaller and 13.7% lower in energy but ran at 1.43 GHz against 1.97 GHz and needed 50 to 80 ps per cycle of
non-overlap. In Monte Carlo that latch macro showed 1.17 to 1.31 times the local delay spread of a first-generation 48 × 96 flip-flop
macro, a different matrix. The Monte Carlo report lists the same latch macro at 2.56 GHz, and the two clock figures are not
reconciled. The final macros were not built with latches. Pulsed latches failed at the low-voltage corners. In Monte Carlo at the fast
corner a flop-to-flop path with no logic survives 15 ps of clock skew and fails at 40 ps unless one slow buffer is inserted. The
normaliser, softmax and entropy-coder macros were generated with such buffers. The two matrix-vector macros were not, failed timing
simulation, and received 19 and 26 in the clock-tree repair.</p>"""),
        diagram=G["x-cell-flop"], mono=[("cir-cells", "Custom cells for a ternary datapath"), ("cir-spice", "Transistor-level transient validation")],
        facts=[("Transistors", "cell-flop.tx"), ("Footprint", "cell-flop.fp"), ("In the 48 × 96 macro", "cell-flop.use"),
               ("Clock to output", "cell-flop.d.{v}", "characterised timing library"), ("Setup time", "cell-flop.su.{v}"),
               ("Leakage", "cell-flop.lk")],
        v_dependent=True,
        stage_extra=(subfig("Gate level", G["x-cell-flop-gates"],
                            P("Two latches in series. Each is a switch into a storage node and a loop that closes when the switch opens."))
                     + sub("Measured", "On extracted layout, then in the characterised timing library. Energy in the first table is per bit.",
                           early_table(["ffd", "ffq"], per_bit=("ffd", "ffq"), flop=True,
                                       extra_rows=[["The kit's stock flip-flop with an inverter",
                                                    ("–", "n"), ("–", "n"), ("0.335", "n"), ("64.3 ps", "n"), ("–", "n"), ("–", "n"), ("–", "n")]])
                           + lib_table(["ffq", "ffq_su", "ffd"])))))

    # ------------------------------------------------------------ inverter
    N.append(Node(
        "cell-inverter", "Inverter", "cir", parent="ternary-matvec",
        lede=P("Turns a 1 into a 0 and a 0 into a 1 with two transistors. In the matrix-vector macro, inverters supply the inverted input bits for "
               "weights of −1 and restore polarity inside the tree."),
        plain=P(r"""
<p>The inverter is the simplest CMOS gate and the place to learn how to read the transistor schematics in this explorer. It has one pMOS
transistor between the supply and the output and one nMOS transistor between the output and ground. Both gates are tied to the input.</p>
<p>An nMOS transistor conducts when its gate is high. A pMOS transistor, drawn with a small circle on its gate, conducts when its gate
is low. With the input at 0 the pMOS device connects the output to the supply and the nMOS device is off, so the output is 1. With the
input at 1 the roles swap and the output is 0. In either state one of the two is off, so no steady current flows from supply to
ground.</p>
<p>Every other cell here is the same idea with more transistors. A pull-up network of pMOS devices connects the output to the supply
for some input combinations, and a pull-down network of nMOS devices connects it to ground for all the others.</p>"""),
        logic=tt(["A", "Y"], [(0, 1), (1, 0)]),
        circuit=P(r"""
<p>Two variants share one 0.162 × 0.27 µm footprint, 0.044 µm², with 1-fin or 2-fin devices. The routed 48 × 96 macro holds 1,395 of the 2-fin
variant, 1,363 of them in the tree, and the head macro 326, of which 315 are in the tree. The tree also uses stock inverters, 587 and
496, which include every inverter placed where polarities mix. The inverted copies of the input bits come from stock inverters
of drive strength 8 at the macro inputs, one for every 16 loads.</p>
<p>The library's reference gate delay is measured on the 2-fin inverter: 18.64 ps at 0.70 V, 46.36 ps at 0.50 V, 57.78 ps at 0.45 V,
114.76 ps at 0.40 V and 319.72 ps at 0.34 V with low-threshold devices. At the nominal table point used in the table below, the cell's
own delay is 18.64, 34.68, 44.24, 74.38 and 181.56 ps.</p>
<p>The kit offers three threshold flavours. For the 1-fin inverter at 0.70 V and 25 °C, leakage is 1,392 pW with the lowest threshold
(SLVT), 195 pW with LVT and 15 pW with RVT, and the delays are 19.2, 22.2 and 26.9 ps. The codec macros are built with SLVT, which is
1.4 times faster than RVT for 93 times the leakage.</p>"""),
        notes=P(r"""
<p>{{meas}} Laid out, design-rule clean and schematic-matched; SPICE on the extracted layout. Counts are from the routed netlists.
{{model}} Against five official ASAP7 cells the library's leakage is off by 57% on average, so the leakage ratios between threshold
flavours are indicative.</p>"""),
        diagram=G["x-cell-inverter"], mono=[("cir-cells", "Custom cells for a ternary datapath")],
        facts=[("Transistors", "cell-inverter.tx"), ("Footprint", "cell-inverter.fp"), ("In the 48 × 96 macro", "cell-inverter.use"),
               ("Delay, 2-fin", "cell-inverter.d.{v}", "characterised timing library"), ("Leakage, 2-fin", "cell-inverter.lk")],
        v_dependent=True,
        stage_extra=sub("Measured", "On extracted layout, then in the characterised timing library.", early_table(["inv1", "inv2"]) + lib_table(["inv1", "inv2"]))))

    # ------------------------------------------------------------ Booth partial-product generator
    N.append(Node(
        "cell-ppgen", "Partial-product generator", "cir", parent="ternary-matvec", crumb="Partial-product cell",
        lede=P("Forms one bit of a partial product for a radix-4 Booth multiplier in 16 transistors. It was built for the multipliers of the "
               "older chip. The ternary matrix-vector macro has no multiplier and does not use it."),
        plain=P(r"""
<p>Multiplying two binary numbers means adding shifted copies of one of them. Booth's radix-4 method reads the multiplier two bits at a
time and asks, for each pair, for one of five multiples of the other number X: 0, +X, +2X, −X or −2X. That halves the number of rows to
add.</p>
<p>This cell produces one bit of such a row. Three control signals choose the multiple. ONE selects the bit XI itself. TWO selects the
next lower bit XM1, which is the same as doubling X. NEG inverts the result for the negative multiples. With neither ONE nor TWO the
selected value is 0.</p>
<p>With ONE = 1, TWO = 0, NEG = 1 and XI = 1 the selected bit is 1 and the output is its inverse, 0. The extra 1 that turns an inverted
number into its negative is added elsewhere in the multiplier.</p>
<p>The cell sits under the matrix-vector macro in this explorer as a contrast. A datapath with general weights would need a cell like this for every
bit of every product. With ternary weights the same choice is a wire to the true bit, a wire to the inverted bit, or nothing.</p>"""),
        math=P(r"""
<div class="eqd">\[ PP = \big( \text{ONE} \cdot X_i + \text{TWO} \cdot X_{i-1} \big) \oplus \text{NEG} \]</div>
<p>Here + is a logical OR and \(X_{i-1}\) is the pin XM1.</p>"""),
        logic=tt(["ONE", "TWO", "NEG", "PP"], [(0, 0, 0, 0), (1, 0, 0, "XI"), (0, 1, 0, "XM1"), (0, 0, 1, 1), (1, 0, 1, "NOT XI"), (0, 1, 1, "NOT XM1")])
        + P(r"""
<p>A Booth encoder never raises ONE and TWO together. The gate-level view is an AND-OR stage followed by an exclusive-OR with NEG.</p>"""),
        circuit=P(r"""
<p>The 16 transistors form four parts. An AND-OR-invert gate of 8 produces mb, the inverse of the selected bit. An inverter of 2 produces
m, its true value. Two transmission gates of 2 each pass m when NEG is 1 and mb when NEG is 0, which is the exclusive-OR, and an output
inverter of 2 with 2-fin devices drives PP. The inverse of NEG is supplied from outside the cell and shared along a multiplier row.</p>
<p>The cell is 0.648 × 0.27 µm, 0.175 µm². On extracted layout it takes 115 ps and 0.60 fJ at 0.70 V and 2.73 ns and 0.26 fJ at 0.45 V.
In the timing library the delay from XI to PP is 49.8 ps at 0.70 V and 98.2 ps at 0.50 V.</p>
<p>Against synthesised Booth logic it was estimated, from transistor counts, to shrink a 12-bit squarer from 25.0 to 12.71 µm² and a
12 × 12 multiplier from 50.0 to 23.91 µm².</p>
<p>No routed macro of the codec contains this cell. The matrix-vector macros scale by shifting. The 96 small multipliers in the
[[exactnorm|ExactNorm]] block are synthesised from standard cells.</p>"""),
        notes=P(r"""
<p>{{meas}} Laid out, design-rule clean and schematic-matched; SPICE on the extracted layout. {{model}} The area gains for the squarer
and the multiplier are estimates from transistor counts, not layouts. {{none}} Not instantiated in any routed macro of the codec.</p>"""),
        diagram=G["x-cell-ppgen"], mono=[("cir-cells", "Custom cells for a ternary datapath")],
        facts=[("Transistors", "cell-ppgen.tx"), ("Footprint", "cell-ppgen.fp"), ("In the final macros", "cell-ppgen.use"),
               ("Delay, XI to PP", "cell-ppgen.d.{v}", "characterised timing library")],
        v_dependent=True,
        stage_extra=(subfig("Gate level", G["x-cell-ppgen-gates"], P("Select with ONE and TWO, then invert with NEG."))
                     + sub("Measured", "On extracted layout, then in the characterised timing library.", early_table(["ppgen"]) + lib_table(["ppgen", "inv2"])))))

    # ------------------------------------------------------------ 8T SRAM bit cell
    N.append(Node(
        "cell-sram8t", "8T SRAM bit cell", "cir", parent="state-memory", crumb="8T bit cell",
        lede=P("A static memory cell of eight transistors. Six store and write the bit, and two more read it without touching the stored "
               "value. A compact version of this cell replaces the six-transistor cell in every memory of the codec lanes and of the "
               "controller."),
        plain=P(r"""
<p>A static RAM cell stores one bit in a loop of two inverters. Each inverter drives the other, so the loop has two stable states, Q = 1
with QB = 0 or the reverse, and holds either for as long as power is on.</p>
<p>To write, the write word line WWL turns on two access transistors that connect the loop to a pair of bit lines carrying the new value
and its inverse. The bit lines are driven hard enough to flip the loop.</p>
<p>The common six-transistor cell reads through the same two access transistors. That briefly connects the storage nodes to the bit
lines and disturbs them. This cell adds a separate read path. The stored value drives the gate of one transistor, and a second
transistor, switched by the read word line RWL, connects it to a read bit line RBL. The read bit line is charged high beforehand and
is pulled low or left high according to the stored value. The storage loop only drives a gate, so a read cannot upset it.</p>
<p>The codec memories were first laid out with a six-transistor cell. At 0.50 V that cell's margins were too small: 1.38σ for a read
and 2.04σ for a write. The memories were rebuilt with the eight-transistor cell, which costs 1.3 times the cell area and reaches 9.37σ
for a read and, with a boosted word line, 6.09σ for a write at the same supply.</p>"""),
        logic=tt(["Operation", "WWL", "RWL", "Bit lines", "Result"],
                 [("Hold", 0, 0, "any", "Q unchanged"), ("Write 1", 1, 0, "BL = 1, BLB = 0", "Q = 1"), ("Write 0", 1, 0, "BL = 0, BLB = 1", "Q = 0"),
                  ("Read", 0, 1, "RBL charged high", "RBL stays high or falls with the stored value")])
        + P(r"""
<p>Reading and writing use different word lines and different bit lines, so the two ports can be sized and timed separately. At low
supply the write word line is boosted above the supply by a capacitor, by 120 to 127 mV at 0.50 V, so that the access transistors can
overpower the loop. At 0.70 V the boost is off.</p>"""),
        circuit=P(r"""
<p>The cell in the codec memories is 0.108 × 0.351 µm, 0.037908 µm² per bit: two poly pitches wide and 13 fins tall. That is 1.300 times
the 0.02916 µm² of the six-transistor cell it replaces, and the same width, so a memory keeps its column pitch. The six devices of the
storage loop and the write access are regular-threshold (RVT), and the two devices of the read stack are low-threshold (LVT). It is a
custom cell drawn for this work and checked against a design-rule deck of 48 rules. It is not a foundry cell.</p>
<p>The margins come from SPICE importance sampling with 120,000 trials. At 0.50 V and 90 °C read stability is 9.37σ and the read bit
line 11.77σ. Writing at 0.50 V with the boost reaches 6.09σ at 55 °C and 6.27σ at 90 °C. At 0.70 V and 55 °C with the boost off the
write margin is 5.91σ, which is 99.29% yield on 4 Mb and the smallest margin in the table. The memories run at 1.41 GHz or more at
0.50 V and 4.26 GHz or more at 0.70 V, above every lane clock.</p>
<p>Twelve memory macros were compiled from the cell: six for the lanes and six for the bank and controller. They total 180,851.1 µm²,
1.262 times the six-transistor macros they replace. The lane macros are wide and short to match the lane tile: the 24 KB direct-copy
memory of NC-1 is 298.08 × 34.56 µm, 1.16 times its six-transistor version. The controller's five macros take 25,138.3 µm² per
channel, 1.24 times the six-transistor set, and leak 348.93 µW per channel at 0.70 V and 90 °C and 119.87 µW at 0.50 V. The routed lane
tiles and the controller memory set hold these macros.</p>
<p>The schematic above is drawn from the netlist of an older library cell with the same eight-device arrangement: 0.594 × 0.27 µm,
0.160 µm² per bit, built for the older language-model chip, with its read stack gated by QB. The compact cell gates its read stack
from Q. The older cell's banks and its 40-sample comparison with a six-transistor schematic are kept in the tables below as history.</p>"""),
        notes=P(r"""
<p>{{meas}} The compact cell and the twelve compiled macros are laid out. The macros match their schematics; the check reports 13
macros clean with 3,697,664 bit cells, where the memory build lists 12. The cell passes its 48-rule deck. Macro areas and outlines are
from the compiled layouts.</p>
<p>{{model}} Every margin, speed and leakage figure is SPICE on a custom cell in a predictive 7 nm kit, by importance sampling. No
silicon exists. The memory build's summary gives 6.09σ as the smallest margin, and its own 0.70 V write margin with the boost off is
5.91σ. The reports give the growth of each macro and no single figure for the growth of a lane.</p>
<p>The explorer's navigation marks this cell as a library cell that is not used in the placed blocks. That describes the older cell
of the schematic. The compiled macros of the compact cell are in the routed lane tiles and in the controller memory set. The Layout
tabs of the lane and bank pages draw the earlier layouts, whose memories are six-transistor outlines.</p>"""),
        diagram=G["x-cell-sram8t"], mono=[("cir-sram", "Memories"), ("cir-ntv", "Near-threshold operating points")],
        facts=[("Transistors", "cell-sram8t.tx"), ("Cell area", "cell-sram8t.fp"), ("Against the 6T cell", "cell-sram8t.bank"),
               ("Memories in this design point's lane", "cell-sram8t.mem.{dp}"),
               ("Speed", "cell-sram8t.d.{v}", "SPICE, compiled macros"),
               ("Write margin", "cell-sram8t.wm.{v}", "SPICE importance sampling")],
        dp_dependent=True, v_dependent=True,
        stage_extra=(sub("Margins of the compact cell", "", SRAM_MARGIN)
                     + sub("The twelve compiled macros", "", mem_macros())
                     + sub("Earlier comparison: six transistors against eight at low voltage", "", SRAM_MC)
                     + sub("The older cell: hardened banks of the older chip", "", SRAM_BANKS))))

    # ------------------------------------------------------------ power-gate header
    N.append(Node(
        "cell-power-gate", "Power-gate header", "cir", parent="lane", crumb="Power gate",
        lede=P("A row of pMOS switches between the supply and a block's local supply rail. Turning them off cuts the block's leakage while "
               "it has no work. The cell exists in the library, and no placed block of the codec uses it; idle lanes are clock-gated instead."),
        plain=P(r"""
<p>Transistors leak a small current even when they are not switching. In a pipeline that sits idle most of the time, that leakage can
exceed the energy spent on useful work. A power gate removes it by disconnecting the idle block from the supply.</p>
<p>The header cell is the switch. It sits between the real supply VDD and a local rail, the virtual supply VVDD, that feeds the block's
logic. A control signal SLEEP drives the gates of its pMOS transistors. With SLEEP low the transistors conduct and the block runs
normally. With SLEEP high they turn off, the virtual rail sinks, and only the leakage of the header itself remains.</p>
<p>Two costs come with it. While the block runs, all of its supply current flows through the switches, so the virtual rail sits a little
below VDD and dips further when the logic draws a burst. When the block wakes, the virtual rail has to be recharged, which takes time
and energy, so gating pays only for idle periods longer than a break-even time.</p>"""),
        logic=tt(["SLEEP", "Header", "Virtual rail", "Block"], [(0, "conducts", "close to VDD", "runs"), (1, "off", "sinks toward ground", "draws header leakage only")]),
        circuit=P(r"""
<p>The cell is eight pMOS fingers of 2 fins each on one diffusion strip that alternates between VDD and VVDD, with every gate on SLEEP
and no nMOS device. It measures 0.54 × 0.27 µm, 0.146 µm². Two versions share the geometry, the original with RVT devices and a later
one with LVT devices.</p>
<p>Tested on extracted layout with 160 fins of logic as its load, the RVT header cuts the leakage of an LVT load 142.6 times at 0.70 V,
wakes it in 0.113 ns and drops 0.2% of the supply when on. At 0.40 V the figures are 130.1 times, 1.93 ns and 1.28%.</p>
<p>At tile scale on the older chip the first sizing, 197 RVT headers per matrix tile, let the rail droop by 26.0% at the 99th percentile
at 0.40 V. Doubling the headers and the decoupling left 14.44%. Switching to LVT headers brought the droop to 2.44% and cut the leakage
reduction from 211.5 to 19.6 times. An RVT header whose gate is driven to −0.20 V when on holds SLVT logic to 0.78% droop with a
736-fold reduction, and needs a negative gate rail.</p>
<p>With the revised headers, sized at 410 per µW of a block's leakage and taking 1.2 to 1.97% of each macro, the break-even idle time
at 55 °C is 182.7 ns for LVT headers on LVT logic at 0.40 V. Gating then pays only when the block is busy less than 14.8% of the
time. For the overdriven RVT header on SLVT logic the break-even is 28.4 ns.</p>
<p>In the codec no placed block instantiates the header. The five compute macros have no enable and no power gate. Their
only control pin is the clock, and the entropy coder adds a reset, a mode pin and a stream number. An idle [[lane|lane]] is clock-gated
instead. Lane tiles with a clock gate are built for every design point except NC-2. On the routed NC-1 lane at 0.50 V, gating cuts
power from 11.51 mW to 0.551 mW, 95.2% less. For NC-3, NC-4 and NC-5 a gated lane draws 2.336, 8.449 and 34.002 mW against 72.59,
256.37 and 964.45 mW when active. What remains in a gated lane is mostly leakage, which a power gate would remove and a clock gate
does not.</p>"""),
        notes=P(r"""
<p>{{meas}} The header is laid out and design-rule clean, and the cell-level numbers are SPICE on the extracted layout.</p>
<p>{{model}} The tile-level droop and break-even figures belong to the older language-model chip. They come from a lumped model, one
extracted header with its share of a tile's load, and not from an extracted power grid. The system-level energy models of the codec
quote a 130.1-fold leakage reduction, which is the RVT header at 0.40 V with an LVT load.</p>
<p>{{none}} No header, sleep control or virtual rail exists in any placed block of the codec, and the codec macros use SLVT devices,
for which only the overdriven option kept the droop under 1% in the model. The clock-gating figures are activity-based power on
routed lane netlists at 0.50 V.</p>"""),
        diagram=G["x-cell-power-gate"], mono=[("cir-ntv", "Near-threshold operating points"), ("cir-cells", "Custom cells for a ternary datapath")],
        facts=[("Transistors", "cell-power-gate.tx"), ("Footprint", "cell-power-gate.fp"), ("In placed codec blocks", "cell-power-gate.use"),
               ("Leakage of the gated load falls by", "cell-power-gate.cut.{v}", "extracted cell, 160-fin LVT load"),
               ("Wake time", "cell-power-gate.wake.{v}")],
        v_dependent=True,
        stage_extra=(sub("The cell alone", "", PG_CELL) + sub("Headers on a tile of the older chip", "The trade between rail droop and "
                                                              "leakage reduction that led to the revised header.", PG_TILE))))

    # ------------------------------------------------------------ hardened arrays
    tile = Node(
        "matvec-tile", "12-macro matrix tile", "cir", parent="lane", crumb="12× tile",
        lede=P("Twelve copies of the 48 × 96 matrix-vector macro placed and routed as one block, so that a lane that needs 84 of them can be "
               "assembled from seven tiles."),
        plain=P(r"""
<p>NC-4 needs far more matrix capacity per lane than NC-1, and its lane layout holds 84 copies of the 48 × 96 macro. Twelve were first
hardened together as a tile, and the lane then places seven tiles. NC-5 stacks four tiles into a [[matvec-stack|block of 48]] and places
six of those.</p>
<p>Inside the tile the twelve macros are wired as a chain. The lower 192 output bits of each macro feed the 192 input bits of the next,
and the upper 192 are left unconnected. The chain does not compute NC-4's matrices. It gives the place-and-route tool a realistic number
of wires between neighbours, so that area, wire length and clock distribution can be measured.</p>"""),
        logic=P(r"""
<p>The ports are a clock, 192 input bits and 192 output bits, on 385 pins along the west edge. Each macro has four pipeline stages, so
the chain is 48 stages deep. Between the macros the tile adds 1,141 buffer cells for the clock tree and for signal repeaters, and no
other logic.</p>"""),
        circuit=P(r"""
<p>The tile is 324.0 × 241.92 µm. The macros sit in 4 columns and 3 rows at a pitch of 77.76 µm and cover 72.3% of the outline; the
rest is routing channel. Routed wire length is 409.5 mm with 66.82 pF of wire capacitance, and the tile holds 55.3 thousand ternary
weights.</p>
<p>The first routed version distributed the clock without a balanced tree, and its longest clock wire had 294.9 ps of delay. A rebuilt
clock tree, with every pin kept in place, cut that to 28.35 ps as reported by the layout run, or 53.50 ps as extracted for timing
simulation; the two were measured differently and disagree. After the repair the clock skew inside the tile is 3.0 ps at 0.70 V and 2.00 GHz.</p>"""),
        notes=P(r"""
<p>{{meas}} Placed and routed with no design-rule violations; the geometry shown is the placement that was routed.
Before the clock repair, one gate-level simulation of the tile used the macro netlists: 25 cycles at 0.50 V and 0.595 GHz with no setup
or hold violation. It is weak evidence. Delays were annotated on the twelve macros only, 142,512 cells, with the delays of each macro's
internal clock buffers set to zero, a diagnostic setting. The tile's own wiring, including its unbalanced clock, carried no annotated
delay, and the outputs never toggled. With its real delays the same macro netlist, simulated alone at that corner, failed with 1,330
hold and 56 setup violations. Overclocked on purpose to 1.85 GHz, the same set-up reported 921 setup and 170 hold violations and unknown
outputs in all 25 cycles, which shows the checks were live. After the repair the simulation annotates only the tile's own 1,141 cells,
with the macros as behavioural stubs, and passes at three corners with 32, 32 and 29 output toggles; it has no overclocked run.</p>
<p>{{model}} The latency annotation is pipeline depth times the fixed lane clock of the selected design point, which comes from the
yield model; 0.45 V was not evaluated under the fixed clock. It describes this stand-in chain and not NC-4's datapath, whose lane depth
is not available. Every macro in the tile as placed carries NC-1's weights.</p>
<p>The tile belongs to the earlier lane layouts, which the Layout tab draws. Macros with each design point's own trained weights have
since been built, and the lanes were rebuilt with them: the NC-4 lane tile is 340.4 × 2,963.5 µm and the NC-5 lane tile 708.1 ×
3,628.8 µm, both placed and routed. In timing simulation the rebuilt NC-4 lane passes at 1.00 GHz with a clean clock and fails with
clock and input noise applied, and the NC-5 lane passes at 0.50 GHz at 0.70 V. Both are below the fixed lane clocks of 1.427 and
1.432 GHz. The layout data of this explorer does not record how the rebuilt lanes group their matrix macros.</p>"""),
        diagram={"nc4 nc5": G["x-matvec-tile"]}, layout=fixed_status([TILE], TILE_STATUS, "Matrix macro"),
        mono=[("cir-macros", "Hardened macros"), ("signoff-physical", "Physical implementation")],
        facts=[("Tiles in one lane", "matvec-tile.n.{dp}"), ("Outline", "matvec-tile.size"), ("Covered by the 12 macros", "matvec-tile.fill"),
               ("Routed wire length", "matvec-tile.wl"), ("Clock skew after the repair", "matvec-tile.skew"),
               ("Chain depth", "matvec-tile.depth"), ("Chain at the lane clock", "matvec-tile.lat.{dp}.{v}", "modelled: fixed lane clock from the yield model")],
        dp_dependent=True, v_dependent=True)
    tile.missing = {
        "diagram": "In the earlier lane layouts NC-1, NC-2 and NC-3 place their 48 × 96 matrix-vector macros directly in the lane: 1, 12 "
                   "and 16 copies. The 12-macro tile is used by NC-4 and NC-5, whose lanes hold 84 and 288.",
        "layout": "In the earlier lane layouts NC-1, NC-2 and NC-3 place their 48 × 96 matrix-vector macros directly in the lane. The "
                  "12-macro tile is used by NC-4 and NC-5."}
    N.append(tile)

    stack = Node(
        "matvec-stack", "48-macro matrix stack", "cir", parent="lane", crumb="48× stack",
        lede=P("Four 12-macro tiles stacked and routed as one block of 48 matrix-vector macros. The earlier NC-5 lane layout places six "
               "of these in each lane."),
        plain=P(r"""
<p>NC-5's lane layout holds 288 copies of the 48 × 96 macro. They are assembled in two steps: twelve macros make a
[[matvec-tile|tile]], four tiles make this stack, and the lane places six stacks.</p>
<p>The four tiles are chained in the same way as the macros inside a tile, output to input, which makes a pipeline of 192 stages. The
stack is a way to measure the area, wiring and clock distribution of that much matrix logic. It does not compute NC-5's matrices, and
every macro in it carries NC-1's weights. Macros with NC-5's own trained weights have since been built, 412 of them, and the NC-5
lane was rebuilt with them as a tile of 708.1 × 3,628.8 µm.</p>"""),
        logic=P(r"""
<p>The stack has the same ports as a tile: a clock, 192 input bits and 192 output bits. Its own logic is ten clock buffers. Everything
else is inside the four tiles.</p>"""),
        circuit=P(r"""
<p>The stack is 333.5 × 1,019.5 µm and the four tiles cover 92.2% of it, at a vertical pitch of 250.56 µm. Top-level routing adds
32.9 mm of wire and 5.26 pF, and the stack holds 221.2 thousand ternary weights.</p>
<p>As first routed, the longest clock wire had 629.6 ps of delay and a hold failure of 537 ps was flagged. The repair added the tree
of ten buffers with all pins kept in place and cut the clock wire delay to 44.67 ps as reported by the layout run, or 32.79 ps as
extracted for timing simulation. After the repair the skew between tiles is 63 to 66 ps at the three corners simulated. That simulation
annotates only the ten buffers, with the tiles as stubs. Static timing of the stack, with the tiles as timing abstracts and 100 ps
assumed at every port, gives +111.12 ps of setup slack and −229.36 ps of hold slack at 0.70 V and 2.00 GHz (−263.90 ps at 0.50 V,
−213.64 ps at the fast corner). The negative hold figure means the inputs must stay valid long after the clock edge at the stack's pin,
because the clock reaches the tiles 272 to 335 ps later. The earlier lane that would have had to guarantee this was not routed.</p>"""),
        notes=P(r"""
<p>{{meas}} Placed and routed with no design-rule violations; the geometry shown is the placement that was routed.
After the clock repair, timing simulation annotates only the stack's own ten cells, with the tiles as behavioural stubs.</p>
<p>{{model}} The latency annotation is pipeline depth, four tiles of 48 stages, times the fixed lane clock of NC-5 from the yield
model; 0.45 V was not evaluated under the fixed clock. It describes the stand-in chain and not NC-5's datapath.</p>
<p>{{none}} The earlier NC-5 lane that would hold six stacks was placed and its routing did not close. The NC-5 lane has since been
rebuilt from macros with trained weights and is placed and routed; it passes timing simulation at 0.50 GHz at 0.70 V with a clean
clock, below its fixed lane clock of 1.432 GHz. No NC-5 bank or chip is built.</p>"""),
        diagram={"nc5": G["x-matvec-stack"]}, layout=fixed_status([STACK], STACK_STATUS, "12-macro tile"),
        mono=[("cir-macros", "Hardened macros"), ("signoff-physical", "Physical implementation")],
        facts=[("Stacks in one lane", "matvec-stack.n.{dp}"), ("Outline", "matvec-stack.size"), ("Covered by the 4 tiles", "matvec-stack.fill"),
               ("Top-level wire length", "matvec-stack.wl"), ("Clock skew after the repair", "matvec-stack.skew"),
               ("Chain depth", "matvec-stack.depth"), ("Chain at the lane clock", "matvec-stack.lat.{dp}.{v}", "modelled: fixed lane clock from the yield model")],
        dp_dependent=True, v_dependent=True)
    stack.missing = {
        "diagram": "Only NC-5 uses the 48-macro stack. NC-4 places seven 12-macro tiles directly in its lane, and NC-1 to NC-3 place single "
                   "macros.",
        "layout": "Only NC-5 uses the 48-macro stack. NC-4 places seven 12-macro tiles directly in its lane, and NC-1 to NC-3 place single "
                  "macros."}
    N.append(stack)

    # ------------------------------------------------------------ variation margining
    N.append(Node(
        "variation", "Variation: fixed clock and boot-time clamp", "cir", parent="bank", crumb="Variation",
        lede=P("Every chip runs from one fixed supply and one clock. The clock is set fast enough that a few matrix rows on a slow "
               "chip miss it; a self-test at boot finds those rows and clamps them to zero. The clock periods come from a yield model, "
               "and the self-test and clamp are built as one pilot macro."),
        plain=P(r"""
<p>No two transistors leave the factory alike. Some chips are faster or slower as a whole, and inside one chip the individual
transistors scatter around that chip's average. A clock period has to cover the slowest path that matters. Covering every path of
every chip costs a long clock period, and at low supply voltage, where the scatter grows, the margin becomes most of the period. A
slower lane clock means more lanes for the same throughput, and so more area.</p>
<p>The design uses one fixed supply voltage and one synchronous clock for every chip. Nothing on the chip measures its speed and
nothing adjusts the supply or the clock. The saving comes from one property of the predictor: a matrix row whose output is forced to
zero costs a little compression and breaks nothing. Compression and decompression run on the same lanes with the same rows switched
off, so they compute the same probabilities and the data is recovered exactly.</p>
<p>So the clock is set with full margin for the chip-to-chip part of variation and a smaller margin for the row-to-row part. On most
chips every row meets it. On a slow chip a few percent of rows do not. At every boot a self-test times each row against the clock
plus a guardband and sets a clamp latch for each row that is too slow. That row's output is zero from then on. The models were
fine-tuned with rows clamped so that the loss stays small.</p>
<p>Only matrix rows can be clamped. The softmax, the entropy coder, the normaliser and the controller have to be right on every chip,
and they are timed with the full margin.</p>"""),
        math=P(r"""
<p>The target is that 99.95% of chips meet timing in every lane of all 32 channels. Path delay is modelled as lognormal with a
chip-wide part and a row-to-row part. The row-to-row spread in the logarithm of delay is 0.0614 at 0.70 V, 0.1056 at 0.55 V and
0.1410 at 0.50 V.</p>
<p>For the matrix rows the clock period covers the chip-wide part at 3.2905σ, which is the 99.95% point, and the row-to-row part at
2.0σ. A row beyond 2.0σ on a slow chip is clamped. On a chip at the edge of the chip-wide margin a row is clamped with probability
\(\Phi(-2.0) = 2.275\%\), and on a typical chip far less often, because the chip-wide margin is unused there. Logic that
cannot be clamped is timed at 4.8σ. Meeting the same yield without the clamp needs an effective margin of 5.19 to 5.82σ on the matrix
rows, because every one of many thousands of rows must pass.</p>
<p>The self-test compares each row's result at one clock period with its result at two periods. To leave room for supply droop in
use, the test clock is shortened by a guardband: 20 ps at 0.70 V, 35 ps at 0.55 V and 80 ps at 0.50 V.</p>
<p>Area follows from frequency. The number of lanes needed for 1 TB/s is inversely proportional to the lane clock, rounded up to
whole lanes per channel. For NC-1 at 0.70 V the clock is 1.745 GHz with the clamp and 1.599 GHz without, which is 9 lanes per channel
against 10.</p>"""),
        logic=P(r"""
<p>The diagram shows the scheme and what is built. The pilot macro is the first-layer matrix of NC-1 with its trained weights, 96 rows
of 48 inputs, plus the self-test and clamp. Each row gains one clamp latch, four AND gates on the four bits of its output, and a
four-bit reference latch. The macro gains four pins: a reset, a strobe that captures the reference, a strobe that compares, and a
flag that reports whether any row failed.</p>
<p>The test needs no stored answers. With the clock at two periods per step, each row's settled result is captured in its reference
latch. The same input transition is then applied at one period per step, and the result is compared with the reference. A row that
differs sets its clamp latch, and the AND gates hold its output at zero until the next reset. All 96 rows are tested in parallel in
about 192 clock cycles.</p>
<p>A row slower than two clock periods would miss both captures and pass by mistake. One extra OR gate per row, which checks that the
reference did change, removes that case. The reports describe this gate as an enhancement and do not say whether the hardened pilot
macro contains it.</p>
<p>The clamp is not in any routed lane, bank or top. Those hold matrix macros without it, and the lane areas do not include its
cells.</p>"""),
        circuit=P(r"""
<p>The pilot macro is 71.82 × 71.82 µm with 15,756 cells and no design-rule violations: 96 clamp latches, 384 AND gates and 96
four-bit reference latches on top of the matrix. It adds 400.6 µm² of cells to the matrix macro without the clamp, which is 2.03% of
the area of the NC-1 lane's macros and 0.62% of the routed lane, and 1.58 pJ per cycle at 0.70 V. It closes timing at 2.792 GHz at
0.70 V and 1.211 GHz at 0.50 V at the typical corner.</p>
<p>The fixed lane clocks from the yield model are in the table below. With the clamp, NC-1 runs at 1.745, 0.786 and 0.431 GHz at 0.70,
0.55 and 0.50 V, and needs 9, 20 and 37 lanes per channel. Without the clamp the same yield needs 10, 24 and 45 lanes. Across the
five design points the clamp saves 5.6 to 7.4% of chip area at 0.70 V, 11.9 to 15.0% at 0.55 V and 14.9 to 24.6% at 0.50 V. These
are savings in a modelled roll-up; no chip was built both ways.</p>
<p>On the chip at the 99.95th percentile, 1.0 to 3.9% of rows are clamped, depending on design point and supply. Chips at the
nominal point, the median and the 95th percentile clamp no rows. With the 1024ths coder on 512 B blocks, the 99.95th-percentile chip
costs +0.0075 to +0.0316 bits per byte on CPU workloads seen in training and +0.0071 to +0.0197 on GPU workloads. On the
99.99th-percentile chip about 10% of rows are clamped and the cost is +0.013 to +0.100 bits per byte on CPU workloads.</p>
<p>The margin choice is a trade. A model of that trade finds that a row-to-row margin of 1.0σ in place of 2.0σ clamps 15.87% of rows
and costs +0.18 bits per byte on CPU data.</p>"""),
        notes=P(r"""
<p>{{meas}} The pilot macro is placed and routed. Gate-level simulation of its routed netlist with back-annotated delays ran the boot
test at three corners, with three checks at each, and passed 9 of 9: a clean run clamps nothing; a row slowed on purpose is clamped and
no other row is; and a timing violation that appears with the row unclamped is gone with it clamped. Each run slowed the same single
row, the slowest row of the macro, so no run exercised several rows clamping at once.</p>
<p>{{meas}} SPICE covers one extracted matrix row with its comparator and clamp latch, 27,910 transients. With guardbands of 20 ps at
0.70 V and 35 ps at 0.55 V no row escaped in 2,000 importance samples. At 0.50 V the guardband that was simulated under the same
droop is 65 ps, and it let 1 row in 2,000 escape. The 80 ps used by the yield model at 0.50 V is a recommendation; no run of it is
shown. Under a harsher droop of 15 mV, 80 ps at 0.55 V and 165 ps at 0.50 V gave no escape in 2,000.</p>
<p>{{model}} The clock periods, lane counts, areas, clamp fractions and the figure of no escape in 42,624 rows come from the yield
model, which samples rows from fitted distributions. They are not SPICE or gate-level results. Timing simulation of the routed lanes
reaches 1.00 GHz for NC-1 to NC-4 and 0.50 GHz for NC-5 at 0.70 V, below the fixed lane clocks of 1.43 to 1.75 GHz. The compression
costs are from a bit-exact software model of the hardware arithmetic. They use the clamped rows of the 0.55 V operating point for all
three supplies, although the clamp fractions differ by supply. A larger sweep clamped randomly chosen rows; real slow rows follow a
row's fan-in and placement. Fine-tuning for clamping does not help every model. On the fold with held-out workloads it gains up to
0.112 bits per byte on the 99.95th-percentile chip (NC-5, CPU) and loses 0.017 (NC-2, CPU) and 0.021 (NC-1, GPU).</p>
<p>Two reports of the same date disagree on NC-1 at 0.50 V: 37 lanes per channel and 32.7 mm² projected at 3 nm in the yield table used
here, against 34 lanes and 26.29 mm², or 28.44 mm² with the softmax limit, in the trade-off model. The trade-off model still assumes
the first controller. They also differ on the clamp fraction of NC-5 at 0.50 V, 1.8% against 2.27%.</p>
<p>{{none}} No routed lane, bank or 32-channel top contains the self-test or the clamp. The built NC-1 bank and top have 8 lanes per
channel, where the yield model has 9 at 0.70 V. All yield numbers are models on a predictive 7 nm kit, all 3 nm numbers are
projections, and no silicon exists. 0.45 V was not evaluated under the fixed clock.</p>
<p>An earlier scheme set each channel's clock from a replica delay line and reported its code to the controller. It is no longer the
design. The reports do not say that the replica's placeholder outline was removed from the built bank and top. The supply voltages
are static operating points evaluated one at a time, and no voltage or frequency scaling loop exists.</p>"""),
        diagram=G["x-variation"],
        mono=[("cir-variation", "Variation-aware margining"), ("cir-spice", "Transistor-level transient validation"),
              ("cir-ntv", "Near-threshold operating points")],
        facts=[("Fixed lane clock, with the clamp", "variation.sync.{dp}.{v}", "yield model, 99.95% of chips"),
               ("Fixed lane clock, no clamp", "variation.rep.{dp}.{v}", "same yield target"),
               ("Chip area saved by the clamp", "variation.save.{dp}.{v}", "modelled roll-up"),
               ("Rows clamped, 99.95th-percentile chip", "variation.rows.{dp}.{v}", "chip average"),
               ("Compression cost of clamping", "variation.cost.{dp}", "CPU corpus, seen, 512 B, 99.95th-percentile chip"),
               ("Self-test guardband", "variation.gb.{v}"),
               ("Hardware that exists", "variation.hw")],
        dp_dependent=True, v_dependent=True, stage_extra=var_extra()))
    return N


# ================================================================ facts and annotations
def _mv_facts():
    inst, sh = {}, {}
    for dp in DPS:
        w1, hd, pw, ph, how = lane_use(dp)
        inst[dp] = f"{w1:,} of the 48 × 96 macro{how}, {hd} head macros"
        sh[dp] = f"{pw:.1f}% for the 48 × 96 macros, {ph:.1f}% for the head macros"
    a = MV[W1]
    return {
        "inst": inst, "share": sh,
        "fmax": {"070": T("2.889 GHz"), "055": "no library corner at 0.55 V", "050": T("1.315 GHz"), "045": T("0.759 GHz, interpolated")},
        "fprop": {"070": T("2.417 GHz"), "050": T("1.366 GHz")},
        "e": {"070": T("12.22 pJ"), "055": "no library corner at 0.55 V", "050": T("5.42 pJ"), "045": T("4.36 pJ, interpolated")},
        "etrace": {"070": T("13.27 pJ at 2.00 GHz"), "050": T("6.45 pJ at 0.595 GHz")},
        "clk": {dp: {v: T(f"{lclk(dp, v):.3f} GHz") if lclk(dp, v) else NOT_EVAL for v in VOLTS} for dp in DPS},
        "lat": {dp: {v: T(f"{4 / lclk(dp, v):.2f} ns") if lclk(dp, v) else NOT_EVAL for v in VOLTS} for dp in DPS},
    }


def _tile_facts():
    out = {"tile": {"n": {}, "lat": {}}, "stack": {"n": {}, "lat": {}}}
    for dp in DPS:
        S = area_shares(dp, "lane")
        nt = S.get(TILE, {}).get("n", 0) + 4 * S.get(STACK, {}).get("n", 0)
        ns = S.get(STACK, {}).get("n", 0)
        out["tile"]["n"][dp] = (f"{nt}, inside {ns} stacks of 4" if ns else str(nt)) if nt else "none: single macros are placed"
        out["stack"]["n"][dp] = str(ns) if ns else "none"
    for dp in DPS:
        out["tile"]["lat"][dp] = {v: T(f"{48 / lclk(dp, v):.1f} ns") if lclk(dp, v) else NOT_EVAL for v in VOLTS}
        out["stack"]["lat"][dp] = {v: T(f"{192 / lclk(dp, v):.1f} ns") if lclk(dp, v) else NOT_EVAL for v in VOLTS}
    return out


_TF = _tile_facts()
_TG = tile_geom("nc4", TILE)       # (percent covered, percent per macro, count)
_SG = tile_geom("nc5", STACK)

FACTS = {
    "ternary-matvec": _mv_facts(),
    "popcount-tree": {"in": "68, in four columns of 17", "cuts": "32, 19 and 13", "pop": "768", "fa": "2,547, of which 384 in stage 1",
                      "dpop": lib_fact("pop7"), "dfa": lib_fact("fa2")},
    "cell-full-adder": {"tx": "24: 10 in the carry stage, 14 in the sum stage", "fp": T("0.756 × 0.27 µm, 0.204 µm²"),
                        "use": "2,547 cells, 10.4% of the die", "d": lib_fact("fa2"),
                        "lk": T("7.5 nW at 0.70 V and 25 °C, SLVT devices")},
    "cell-compressor-42": {"tx": "54: two full adders and three inverters", "fp": T("0.918 × 0.54 µm, 0.496 µm²"),
                           "use": "not used", "d": lib_fact("c42")},
    "cell-pop7": {"tx": "100: four full adders and two inverters", "fp": T("1.512 × 0.54 µm, 0.816 µm²"),
                  "use": "768 cells, 12.5% of the die", "d": lib_fact("pop7"), "lk": T("23.6 nW at 0.70 V and 25 °C, SLVT devices")},
    "cell-flop": {"tx": "16 per bit, 66 per four-bit cell", "fp": T("1.134 × 0.54 µm, 0.153 µm² per bit"),
                  "use": "1,628 cells, 6,512 bits, 20.0% of the die", "d": lib_fact("ffq"), "su": lib_fact("ffq_su"),
                  "lk": T("19.2 nW per four-bit cell at 0.70 V and 25 °C, SLVT devices")},
    "cell-inverter": {"tx": "2", "fp": T("0.162 × 0.27 µm, 0.044 µm²"), "use": "1,395 cells, 1.2% of the die", "d": lib_fact("inv2"),
                      "lk": T("2.9 nW at 0.70 V and 25 °C, SLVT devices")},
    "cell-ppgen": {"tx": "16", "fp": T("0.648 × 0.27 µm, 0.175 µm²"), "use": "not used", "d": lib_fact("ppgen")},
    "cell-sram8t": {"tx": "8: six RVT for storage and write, two LVT for read", "fp": T("0.108 × 0.351 µm, 0.037908 µm² per bit"),
                    "bank": T("1.300 times its 0.02916 µm²"),
                    "mem": {dp: T(mem_names(dp)) for dp in DPS},
                    "d": {"070": T("at least 4.26 GHz"), "055": "not in the reports", "050": T("at least 1.41 GHz"),
                          "045": "not in the reports"},
                    "wm": {"070": T("5.91σ at 55 °C, boost off"), "055": "not in the reports",
                           "050": T("6.09σ at 55 °C, 6.27σ at 90 °C, with the boost"), "045": "not in the reports"}},
    "cell-power-gate": {"tx": "8 pMOS fingers, 16 fins", "fp": T("0.54 × 0.27 µm, 0.146 µm²"), "use": "none",
                        "cut": {"070": "142.6×", "055": "not characterised; 130.1× at 0.40 V", "050": "not characterised; 130.1× at 0.40 V",
                                "045": "not characterised; 130.1× at 0.40 V"},
                        "wake": {"070": T("0.113 ns"), "055": T("not characterised; 1.93 ns at 0.40 V"),
                                 "050": T("not characterised; 1.93 ns at 0.40 V"), "045": T("not characterised; 1.93 ns at 0.40 V")}},
    "matvec-tile": {"n": _TF["tile"]["n"], "size": T("324.0 × 241.92 µm"), "fill": f"{_TG[0]:.1f}% of the outline",
                    "wl": T("409.5 mm"), "skew": T("3.0 ps at 0.70 V"), "depth": "48 pipeline stages", "lat": _TF["tile"]["lat"]},
    "matvec-stack": {"n": _TF["stack"]["n"], "size": T("333.5 × 1,019.5 µm"), "fill": f"{_SG[0]:.1f}% of the outline",
                     "wl": T("32.9 mm"), "skew": T("63 to 66 ps between tiles"), "depth": "192 pipeline stages",
                     "lat": _TF["stack"]["lat"]},
    "variation": {
        "sync": {dp: {v: T(f"{FIXED[v][dp][0]:.3f} GHz, {FIXED[v][dp][3]} lanes per channel") if v in FIXED else NOT_EVAL for v in VOLTS}
                 for dp in DPS},
        "rep": {dp: {v: T(f"{FIXED[v][dp][2]:.3f} GHz, {FIXED[v][dp][4]} lanes per channel") if v in FIXED else NOT_EVAL for v in VOLTS}
                for dp in DPS},
        "save": {dp: {v: FIXED[v][dp][8] if v in FIXED else NOT_EVAL for v in VOLTS} for dp in DPS},
        "rows": {dp: {v: f"{CLAMP_PCT[v][i]:.1f}%" if v in CLAMP_PCT else NOT_EVAL for v in VOLTS} for i, dp in enumerate(NCS)},
        "cost": {dp: sgn(BPB["CPU corpus, workloads seen in training"][i][1] - BPB["CPU corpus, workloads seen in training"][i][0])
                 + " bits per byte" for i, dp in enumerate(NCS)},
        "gb": {"070": T("+20 ps, simulated"), "055": T("+35 ps, simulated"),
               "050": T("+80 ps recommended; +65 ps simulated, with 1 escape in 2,000"), "045": NOT_EVAL},
        "hw": "one pilot macro with self-test and clamp; not in any routed lane",
    },
}


def _mv_ann():
    q = lambda bits: -(-bits // 4)          # four-bit flop cells for a register of that many bits
    a_ff, a_pop, a_fa = area("ffq"), area("pop7"), area("fa2")
    pc = lambda um2: round(100 * um2 / DIE[W1], 1)
    areas = {"s1": pc(768 * a_pop + 384 * a_fa), "s2": pc(1585 * a_fa), "s3": pc(578 * a_fa),
             "r1": pc(q(3072) * a_ff), "r2": pc(q(1790) * a_ff), "r3": pc(q(1261) * a_ff), "r4": pc(q(384) * a_ff)}
    clk_power = {"nc1": {"070": 41.4, "050": 41.1}}
    out = {}
    for dp in DPS:
        out[dp] = {}
        for v in VOLTS:
            e = {}
            for k in ("s1", "s2", "s3", "s4"):
                e[k] = {"lat": f"1 cycle · {1 / lclk(dp, v):.2f}{NB}ns"} if lclk(dp, v) else {}
            for k in ("r1", "r2", "r3", "r4"):
                e[k] = {"lat": NB}
            e["clk"] = {}
            for k, a in areas.items():
                e[k]["area"] = a
            if v == "070":
                e["clk"]["lat"] = f"skew 14.09{NB}ps"
            p = clk_power.get(dp, {}).get(v)
            if p is not None:
                e["clk"]["power"] = p
            out[dp][v] = e
    return out


def _array_ann():
    tile, stack = {}, {}
    for dp in ("nc4", "nc5"):
        tile[dp] = {v: {f"m{i}": dict({"area": round(_TG[1], 1)}, **({"lat": f"4 stages · {4 / lclk(dp, v):.2f}{NB}ns"} if lclk(dp, v) else {}))
                        for i in range(12)} for v in VOLTS}
    stack["nc5"] = {v: {f"t{k}": dict({"area": round(_SG[1], 1)}, **({"lat": f"48 stages · {48 / lclk('nc5', v):.1f}{NB}ns"} if lclk("nc5", v) else {}))
                        for k in range(4)} for v in VOLTS}
    return tile, stack


_TA, _SA = _array_ann()
ANN = {"ternary-matvec": _mv_ann(), "matvec-tile": _TA, "matvec-stack": _SA}
ALIAS = {"cell-mirror-adder": "cell-full-adder", "macro": "ternary-matvec"}
