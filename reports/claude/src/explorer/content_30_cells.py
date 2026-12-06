# -*- coding: utf-8 -*-
"""Circuits group of the explorer: the ternary matrix-vector macro, its compressor tree, the cells at gate and
transistor level, the 8T bit cell, the power-gate header, the hardened matvec arrays and variation margining.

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


# ---------------------------------------------------------------- the two matvec macros
DIE = {W1: 4996.8, HEAD: 3925.3}                       # µm², hardening record
CELLS = {W1: {"ffq": 1628, "pop7": 768, "fa2": 2547, "inv2": 1395, "all": 13352},
         HEAD: {"ffq": 1154, "pop7": 780, "fa2": 1784, "inv2": 326, "all": 7892}}
CLK = {"070": 2.021, "055": 0.879, "050": 0.600, "045": 0.348}       # lane clock per static operating point, GHz (roll-up constant)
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
                      "energies are from gate-level simulation with back-annotated delays at 2.00 GHz (0.70 V) and 0.595 GHz (0.50 V); 0.595 GHz is the "
                      "0.50 V lane clock of the second Monte Carlo study with the replica at 3.0σ, where the roll-up uses 0.600 GHz. "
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
            + sub("Footprints in the lane placement", "The outlines the lane placement uses, with routed cell counts.", foot)
            + sub("Cells in the routed netlists", "The larger cell families and the total, counted from the routed netlists. A stock "
                  "family groups every drive strength of that cell. Smaller families of AND, OR and compound gates are "
                  "not listed (1,824 cells in the 48 × 96 macro and 1,148 in the head macro), and the clock-tree row counts cells that "
                  "are already included in the rows above it.", census))


# ---------------------------------------------------------------- memories (cells fact sheet, section 2B)
# Lane and controller memory models: implied µm² per bit, assumed pJ per cycle and µW leakage at 0.70 V.
MEM = {
    "sram_copy_24kb_6t": ("Direct-copy memory, 24 KB", 0.0451, 4.20, 85.0), "rom_lean_4p75kb": ("Look-up ROM, 4.75 KB", 0.0205, 0.80, 10.0),
    "sram_copy_36kb_6t": ("Direct-copy memory, 36 KB", 0.0403, 6.2, 120.0), "rom_d1_5p5kb": ("Look-up ROM, 5.5 KB", 0.0236, 0.9, 14.0),
    "sram_hfv3_72kb_6t": ("Hash and state memory, 72 KB", 0.0396, 11.5, 240.0), "rom_d2_12kb": ("Look-up ROM, 12 KB", 0.0150, 1.4, 20.0),
    "sram_rec_80kb_6t": ("Hash and state memory, 80 KB", 0.0370, 14.0, 280.0),
    "sram_copy_72kb_6t": ("Direct-copy memory, 72 KB", 0.0380, 12.0, 240.0), "rom_d3_18kb": ("Look-up ROM, 18 KB", 0.0158, 2.1, 30.0),
    "sram_rec_112kb_6t": ("Hash and state memory, 112 KB", 0.0366, 20.0, 400.0), "rom_d5_48kb": ("Look-up ROM, 48 KB", 0.0152, 4.8, 60.0),
    "sram_mtc_9kb_6t": ("Controller: translation cache, 9 KB", 0.0460, 4.20, 45.0),
    "sram_beatbuf_8kb_6t": ("Controller: beat buffer, 8 KB", 0.0456, 3.50, 35.0),
}


def mem_models(dp):
    M = LAYOUT[DPS[dp]["key"]]["macros"]
    rows = []
    for t in sorted(M, key=lambda t: (t.startswith("sram_mtc") or t.startswith("sram_beat"), t.startswith("rom"), t)):
        if t not in MEM:
            continue
        nm, dens, e, lk = MEM[t]
        w, h = M[t]["outline_um"]
        rows.append([nm, (f"{w:g} × {h:g}", "n"), (n(w * h), "n"), (f"{dens:.4f}", "n"),
                     (f"{e:g}", "n"), (f"{lk:g}", "n"), "6T array or ROM, assumed"])
    return table(["Memory model", ("Outline<small>µm</small>", "n"), ("Area<small>µm²</small>", "n"), ("Implied<small>µm² per bit</small>", "n"),
                  ("Energy<small>pJ per cycle, 0.70 V</small>", "n"), ("Leakage<small>µW, 0.70 V</small>", "n"), "Kind"], rows,
                 foot="<b>Status</b> outlines with typed-in energy and leakage; never laid out, extracted or simulated. Density is the "
                      "outline area over the stated capacity, at 8,192 bits per KB. For other supplies the model scales energy with "
                      "the square of the voltage and leakage with the voltage.")


def mem_names(dp):
    M = LAYOUT[DPS[dp]["key"]]["macros"]
    lane = [MEM[t][0].lower() for t in M if t in MEM and not t.startswith(("sram_mtc", "sram_beat"))]
    return ", ".join(sorted(lane)) + ": area models"


SRAM_BANKS = table(
    ["Hardened bank, older chip", "Organisation", ("Size<small>µm</small>", "n"), ("µm² per kbit", "n"), ("Access<small>ps, 0.70 V</small>", "n"),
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
         "storage node during a read as a share of the supply, not a failure rate. The 6T cell is a schematic used for this comparison; "
         "no 6T layout exists in the library.")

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

# ---------------------------------------------------------------- variation (variation fact sheet)
# NC-1 lane clock by policy, GHz: minimum over the ExactNorm, softmax, coder and head macros of the Monte Carlo, all as they stood
# before the clock-tree repair. Tuple: nominal, fixed clock at 4.8 sigma, replica at 4.8 sigma local, 3.0 sigma local, 2.5 sigma local.
# None of the four macros can be row-clamped, so the replica at 4.8 sigma is the figure the plan supports for them.
VAR = {"0.70 V": (2.177, 1.472, 1.914, 2.002, 2.027), "0.62 V": (1.484, 0.910, 1.293, 1.359, 1.378), "0.55 V": (0.964, 0.576, 0.824, 0.871, 0.885),
       "0.50 V": (0.676, 0.348, 0.556, 0.595, 0.606), "0.45 V": (0.413, 0.162, 0.308, 0.345, 0.354)}
VKEY = {"0.70 V": "070", "0.55 V": "055", "0.50 V": "050", "0.45 V": "045"}


def var_policy():
    rows = []
    for vlab, (nom, s48, r48, r30, r25) in VAR.items():
        attrs = f'data-vrow="{VKEY[vlab]}"' if vlab in VKEY else ""
        rows.append((attrs, [vlab, (f"{nom:.3f}", "n"), (f"{s48:.3f}", "n"), (f"{r48:.3f}", "n"), (f"{100 * (1 - s48 / r48):.1f}%", "n"),
                             (f"{r30:.3f}", "n"), (f"{r25:.3f}", "n"), (f"{100 * (1 - s48 / r30):.1f}%", "n")]))
    return table(["Supply", ("Nominal<small>GHz, no margin; below 0.70 V<br>scaled from the 0.70 V clock</small>", "n"),
                  ("Fixed clock<small>GHz, 4.8σ of<br>all variation</small>", "n"), ("Replica<small>GHz, 4.8σ local</small>", "n"),
                  ("Fewer lanes<small>replica at 4.8σ<br>against the fixed clock</small>", "n"),
                  ("3.0σ local<small>GHz, what clamping would allow;<br>none of the four can be clamped</small>", "n"),
                  ("2.5σ local<small>GHz, on the<br>same terms</small>", "n"),
                  ("Fewer lanes<small>at 3.0σ, a relief<br>these macros lack</small>", "n")], rows,
                 foot="<b>Source</b> SPICE Monte Carlo on one critical path in each of the ExactNorm, softmax, entropy-coder and head macros, as "
                      "they stood before the clock-tree repair; the lane clock is the slowest of the four at each supply, and the lane savings "
                      "are frequency ratios against the fixed clock. The four macros cannot be clamped, so the replica at 4.8σ is the policy "
                      "the plan allows them. 0.62 V is not a selectable operating point."
                      '</p><p class="hint">'
                      "<b>3.0σ and 2.5σ columns</b> A reduced guardband is what clamping would allow a block whose rows can be clamped. The "
                      "one such block, the 48 × 96 matvec macro, is not in this Monte Carlo. These columns are shown as the Monte Carlo report "
                      "gives them. They apply the reduced guardband to blocks that the plan does not allow to be clamped and are not a result "
                      "the plan supports."
                      '</p><p class="hint">'
                      "<b>Scaled clocks</b> The clocks at 0.62, 0.55, 0.50 and 0.45 V are not timing results at those supplies. Each is the "
                      "macro's 0.70 V static-timing period multiplied by the SPICE delay ratio of one critical path, and no timing library "
                      "exists at 0.62 or 0.55 V. Where libraries exist the two methods disagree: at 0.50 V, library timing of the same four "
                      "macros gives 0.954 GHz for the slowest against 0.676 GHz here, and at 0.45 V 0.742 GHz, itself interpolated, against "
                      "0.413 GHz. The difference is unresolved."
                      '</p><p class="hint">'
                      "<b>Clock repair</b> All clocks here were computed before the clock-tree repair of the normaliser, the head and the "
                      "48 × 96 macro, from nominal clocks of 2.340 GHz for the normaliser and 2.565 GHz for the head. The repaired normaliser "
                      "reaches 1.930 GHz at 0.70 V with an ideal clock and the uncertainty allowance, or 2.025 GHz with its routed clock tree "
                      "and no allowance. Both are below the 2.177 GHz nominal of this table, and the first is below the 2.00 GHz codec clock "
                      "before any margin for variation. The Monte Carlo was not repeated on the repaired macros, so no row of this table "
                      "describes the lane as built. Applying the same derates to 1.930 GHz would give about 1.21 GHz for the fixed clock, "
                      "1.61 GHz for the replica at 4.8σ and 1.72 GHz at 3.0σ, at 0.70 V; that is arithmetic and not a result."
                      '</p><p class="hint">'
                      "<b>Roll-up</b> The lane clock used throughout the roll-up and the system models, 2.021, 0.879, 0.600 and 0.348 GHz, is "
                      "the 3.0σ column of this table to within 1%.")


VAR_AREA = table(
    ["Supply", ("Fixed clock, 4.8σ<small>mm² per TB/s</small>", "n"), ("Replica, 4.8σ local<small>mm² per TB/s</small>", "n"),
     ("Replica alone<small>against the fixed clock</small>", "n"), ("3.0σ local<small>mm² per TB/s</small>", "n"),
     ("3.0σ on top<small>head rows are<br>not clamped</small>", "n"), ("Both", "n")],
    [('data-vrow="070"', ["0.70 V", ("10.61", "n"), ("9.13", "n"), ("−13.9%", "n"), ("8.51", "n"), ("−6.8%", "n"), ("−19.7%", "n")]),
     ["0.62 V", ("14.65", "n"), ("12.34", "n"), ("−15.8%", "n"), ("11.45", "n"), ("−7.2%", "n"), ("−21.8%", "n")],
     ('data-vrow="055"', ["0.55 V", ("23.27", "n"), ("17.44", "n"), ("−25.1%", "n"), ("16.18", "n"), ("−7.2%", "n"), ("−30.5%", "n")]),
     ('data-vrow="050"', ["0.50 V", ("not in this table", "n"), ("", "n"), ("", "n"), ("", "n"), ("", "n"), ("", "n")]),
     ('data-vrow="045"', ["0.45 V", ("77.86", "n"), ("51.9", "n"), ("−33.3%", "n"), ("45.11", "n"), ("−13.1%", "n"), ("−42.1%", "n")])],
    foot="<b>Scope</b> an earlier roll-up for NC-1 built on the first-generation macros: codec lanes only, with no controller, no I/O and no "
         "replica area, and one head macro's delay ratio applied to the whole lane. It is the only table that attaches an area per TB/s to "
         "each policy. The percentages are frequency ratios; no bank or chip was placed and routed under two policies. The gain labelled "
         "3.0σ on top is the 3.0σ ratio of that one first-generation head macro applied to the whole lane. Head rows are not clamped, so "
         "the three columns on the right show what clamping would allow a block whose rows can be clamped, and not a saving this lane has "
         "been shown to have.")

VAR_COST = table(
    ["Design point", ("Clampable rows", "n"), ("1.2% of rows clamped<small>mean (worst map), bpb</small>", "n"),
     ("4.0% of rows clamped<small>mean (worst map), bpb</small>", "n"), ("1.2%, no fine-tuning<small>mean, bpb</small>", "n")],
    [('data-dp="nc1"', ["NC-1", ("96", "n"), ("+0.0018 (+0.0059)", "n"), ("+0.0068 (+0.0287)", "n"), ("+0.0029", "n")]),
     ('data-dp="nc2"', ["NC-2, 12 KB copy variant", ("384", "n"), ("+0.0029 (+0.0103)", "n"), ("+0.0087 (+0.0222)", "n"), ("+0.0051", "n")]),
     ('data-dp="nc3"', ["NC-3", ("–", "n"), ("not measured", "n"), ("not measured", "n"), ("–", "n")]),
     ('data-dp="nc4"', ["NC-4", ("1,778", "n"), ("+0.0062 (+0.0249)", "n"), ("+0.0354 (+0.0565)", "n"), ("+0.0112", "n")]),
     ('data-dp="nc5"', ["NC-5", ("–", "n"), ("not measured", "n"), ("not measured", "n"), ("–", "n")])],
    foot="<b>Source</b> software model with an exact arithmetic coder on eight 4 KB blocks from each file of the early 29-file general "
         "corpus; 10 random permanent row maps per case; change in bits per byte against the same model with no rows clamped, on the same "
         "blocks. The NC-2 measurement used the variant "
         "with a 12 KB copy memory; the 6 KB design was not tested separately. Some maps score below the unclamped model, so the 1.2% "
         "figures are at the noise level of the map draw.")

VAR_YIELD = table(
    ["Local guardband", "Tracking of the die-wide shift", ("All 220 lanes of the model, 44,000 rows<small>rows clamped</small>", "n"),
     ("Worst single lane, 200 rows<small>rows clamped</small>", "n")],
    [["3.0σ", "ideal replica", ("86 (0.20%)", "n"), ("5 (2.50%)", "n")],
     ["3.0σ", "residual correlation 0.05", ("455 (1.03%)", "n"), ("8 (4.00%)", "n")],
     ["2.5σ", "ideal replica", ("329 (0.75%)", "n"), ("9 (4.50%)", "n")],
     ["2.5σ", "residual correlation 0.05", ("1,583 (3.60%)", "n"), ("16 (8.00%)", "n")],
     ["3.0σ", "none, fixed clock", ("39.9% to 74.9% of rows, by macro", "n"), ("–", "n")]],
    style="max-width:54rem",
    foot="<b>Reading</b> the number of clamped rows that 99.95% of dies stay within, for the model's 220 lanes of 200 rows; the NC-1 chip "
         "as placed has 256 lanes. The model counts 200 rows per lane, while the fine-tuning treats only the 96 hidden-layer rows of NC-1 "
         "as clampable. The 200 rows per lane appear to be the 96 hidden-layer rows plus the 104 rows of the two heads, and head rows "
         "cannot be clamped. These counts take the failure probability of a row from the fitted distribution, 0.135% at 3.0σ, and give "
         "every row the statistics of its macro's one critical path; the observed tails are heavier, so the counts are probably too low.")


def var_extra():
    def chart(v):
        g = G["x-variation-margin" if v == "070" else f"x-variation-margin-{v}"]
        return f'<div class="canvas">{g.svg(mode="explorer")}</div>'
    return (sub("Clock period under each policy", "NC-1 lane, slowest of the four macros analysed, as they stood before the clock-tree "
                "repair; shorter is faster. The chart follows the supply voltage selected above. The dashed line marks the nominal "
                "period. The dashed bar applies a 3.0σ local guardband, which clamping would allow a block whose rows can be clamped; "
                "the four macros analysed cannot be clamped, and the one clampable macro has no Monte Carlo.", by_v(chart))
            + sub("Lane clock by policy and supply", "The row for the selected supply is highlighted. The replica at 4.8σ of local "
                  "variation is the policy the plan supports for these macros.", var_policy())
            + sub("What the saving is a saving of", "", VAR_AREA)
            + sub("How many rows would be clamped", "", VAR_YIELD)
            + sub("Compression cost of clamped rows", "The row for the selected design point is highlighted.", VAR_COST))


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
        "ternary-matvec", "Ternary matrix-vector macro", "cir", parent="lane", crumb="Ternary matvec",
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
the typical corner, at 25 °C for 0.70 V and 55 °C below. No slow-corner timing exists for any codec macro. After the clock tree was
rebuilt, gate-level simulation with back-annotated
delays ran 80 vectors at 2.00 GHz at the typical and the fast corner with no setup or hold violation and no mismatch against the
reference model. The first version of the macro had failed that test with 11,425 hold violations, caused by 82 ps of skew in a hand-built
clock tree and by register-to-register paths with no logic between them. The trace-driven energies are from the same kind of simulation
with recorded activations as stimulus.</p>
<p>{{model}} No library corner exists at 0.55 V, so the macro has no timing or energy at that supply. The 0.45 V values are interpolated
between the 0.50 V and 0.40 V results and fall close to the 0.40 V values for a reason that was not established; treat them as suspect.
The lane clock and the latency in the annotations are the constants of the roll-up and of the system models for each static operating
point, 2.021, 0.879, 0.600 and 0.348 GHz, the same for every design point. These constants are, to within 1%, the clock of the slowest
codec macro under replica margining at 3.0σ of local variation in the second Monte Carlo study, which gives 2.002, 0.871, 0.595 and
0.345 GHz. They presume the replica, which is not built, and a guardband that the plan does not allow the limiting blocks; the
[[variation|variation]] node gives the figures the plan supports. They were set before the clock-tree repair. The repaired normaliser
reaches 1.930 GHz at 0.70 V with an ideal clock and the uncertainty allowance, below the 2.00 GHz of the simulations and trace
energies quoted here, and no lane has been simulated with the repaired macros. The 0.595 GHz of the 0.50 V simulations is the Monte
Carlo figure, where the roll-up uses 0.600 GHz.</p>
<p>The per-stage adder counts on the diagram were obtained by replaying the generator's reduction on the hardened weights; they sum to
the routed totals. An area annotation is a cell count times the measured cell footprint over the die. The 1,395 custom inverters, 1.2% of the die,
are not assigned to a stage; another 587 stock inverters in the tree are counted with the standard cells. The final-adder stage and
the clock tree are standard cells whose area was not reported separately. The
power annotation is the clock network's share of the macro's energy on CPU-trace stimulus in the NC-1 lane, and exists at 0.70 V and
0.50 V only.</p>
<p>Every design point's layout tiles this NC-1 macro, with NC-1's weights, as an area and timing stand-in for its own matrices. Only the
first of the two trained output heads was hardened, and the lane places it twice. In the routed NC-1 lane the wiring between macros
packs bit fields to exercise area and timing, and each macro was checked bit-exactly against its own reference model; that is not the
same as the lane computing the trained network end to end. Three footprints exist for the 48 × 96 macro: 70.688 × 70.688 µm from
hardening, which the area figures here use; 65.075 × 70.688 µm reported after the clock-tree repair; and 66.624 × 70.848 µm
in the lane placement, which the footprint table shows. The head macro differs in the same way, 62.652 against 62.784 µm square.
The differences are unresolved. No silicon exists.</p>"""),
        diagram=G["x-ternary-matvec"],
        mono=[("cir-macros", "Hardened macros"), ("uarch-bitpar", "Bit-parallel versus bit-serial"), ("cir-ntv", "Near-threshold operating points")],
        facts=[("Copies in one lane", "ternary-matvec.inst.{dp}"),
               ("Share of the lane outline", "ternary-matvec.share.{dp}", "footprints used in the lane placement"),
               ("Fastest clock, 48 × 96 macro", "ternary-matvec.fmax.{v}", "typical corner, ideal clock plus uncertainty"),
               ("With the routed clock tree", "ternary-matvec.fprop.{v}", "real clock arrival times, no uncertainty allowance"),
               ("Energy per cycle, activity 0.25", "ternary-matvec.e.{v}"),
               ("Energy per cycle, CPU traces", "ternary-matvec.etrace.{v}", "activations of the NC-1 model"),
               ("Lane clock in the roll-up", "ternary-matvec.clk.{v}", "modelled constant: replica-margined Monte Carlo clock, set before the clock repair"),
               ("Four stages at the lane clock", "ternary-matvec.lat.{v}", "at the roll-up's constant")],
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
<p>Two alternatives were built and set aside. On a first-generation 64 × 128 matvec, built both ways from the same netlist, two-phase
latches were 9.6% smaller and 13.7% lower in energy but ran at 1.43 GHz against 1.97 GHz and needed 50 to 80 ps per cycle of
non-overlap. In Monte Carlo that latch macro showed 1.17 to 1.31 times the local delay spread of a first-generation 48 × 96 flip-flop
macro, a different matrix. The Monte Carlo report lists the same latch macro at 2.56 GHz, and the two clock figures are not
reconciled. The final macros were not built with latches. Pulsed latches failed at the low-voltage corners. In Monte Carlo at the fast
corner a flop-to-flop path with no logic survives 15 ps of clock skew and fails at 40 ps unless one slow buffer is inserted. The
normaliser, softmax and entropy-coder macros were generated with such buffers. The two matvec macros were not, failed timing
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
        lede=P("Turns a 1 into a 0 and a 0 into a 1 with two transistors. In the matvec, inverters supply the inverted input bits for "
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
               "older chip. The ternary matvec has no multiplier and does not use it."),
        plain=P(r"""
<p>Multiplying two binary numbers means adding shifted copies of one of them. Booth's radix-4 method reads the multiplier two bits at a
time and asks, for each pair, for one of five multiples of the other number X: 0, +X, +2X, −X or −2X. That halves the number of rows to
add.</p>
<p>This cell produces one bit of such a row. Three control signals choose the multiple. ONE selects the bit XI itself. TWO selects the
next lower bit XM1, which is the same as doubling X. NEG inverts the result for the negative multiples. With neither ONE nor TWO the
selected value is 0.</p>
<p>With ONE = 1, TWO = 0, NEG = 1 and XI = 1 the selected bit is 1 and the output is its inverse, 0. The extra 1 that turns an inverted
number into its negative is added elsewhere in the multiplier.</p>
<p>The cell sits under the matvec in this explorer as a contrast. A datapath with general weights would need a cell like this for every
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
<p>No routed macro of the codec contains this cell. The matvec macros scale by shifting. The 96 small multipliers in the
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
               "value. The cell was built and characterised for the older chip; the memories in the placed codec lanes are area models and "
               "not arrays of this cell."),
        plain=P(r"""
<p>A static RAM cell stores one bit in a loop of two inverters. Each inverter drives the other, so the loop has two stable states, Q = 1
with QB = 0 or the reverse, and holds either for as long as power is on.</p>
<p>To write, the write word line WWL turns on two access transistors that connect the loop to a pair of bit lines carrying the new value
and its inverse. The bit lines are driven hard enough to flip the loop.</p>
<p>The common six-transistor cell reads through the same two access transistors. That briefly connects the storage nodes to the bit
lines and disturbs them. This cell adds a separate read path. The stored value drives the gate of one transistor, and a second
transistor, switched by the read word line RWL, connects it to a read bit line RBL. The read bit line is charged high beforehand. If the
cell holds 0 it is pulled low, and if the cell holds 1 it stays high. The storage loop only drives a gate, so a read cannot upset it.</p>"""),
        logic=tt(["Operation", "WWL", "RWL", "Bit lines", "Result"],
                 [("Hold", 0, 0, "any", "Q unchanged"), ("Write 1", 1, 0, "BL = 1, BLB = 0", "Q = 1"), ("Write 0", 1, 0, "BL = 0, BLB = 1", "Q = 0"),
                  ("Read", 0, 1, "RBL charged high", "RBL stays high if Q = 1, falls if Q = 0")])
        + P(r"""
<p>Reading and writing use different word lines and different bit lines, so the two ports can be sized and timed separately.</p>"""),
        circuit=P(r"""
<p>The schematic is drawn from the cell generator's netlist. Six nMOS and two pMOS devices fit one 0.594 × 0.27 µm cell, 0.160 µm² per
bit. The four transistors of the loop are 1-fin. The two write-access devices and the two devices of the read stack are 2-fin. The
read stack is gated by QB, so it conducts when the cell holds 0.</p>
<p>At 0.70 V a read leaves RBL at 0.668 V for a stored 1 and pulls it to 0 V for a stored 0 in 41.0 ps, for 0.21 fJ; a write takes
0.05 fJ. At 0.40 V with LVT devices the read takes 536 ps.</p>
<p>The reason for the extra two transistors is margin at low voltage. In a 40-sample Monte Carlo at 0.45 V and at 0.40 V both cells
worked in every sample, but a read moved the storage node of the six-transistor cell by 30.4% and 31.1% of the supply and that of this
cell by 0.0%. At 0.34 V the six-transistor cell worked in 90% of samples and this cell in 97.5%. The gain in yield appears at 0.34 V and
below.</p>
<p>Banks of this cell were laid out for the older chip: 2,368 kbit in 0.517 mm², about 218 µm² per kbit with periphery, with 0.53 ns
access at 0.70 V. Because the memory devices are RVT, access slows about 88 times between 0.70 V and 0.40 V. In array Monte Carlo the
cell reads correctly in every sample at 0.45 V, and the via-programmed ROM beside it, at 98.0 to 99.0%, sets the floor for a single
supply rail at 0.45 V.</p>
<p>None of this is in the codec lanes. The five hardened macros contain no memory, and the lane and controller memories are outlines
sized as six-transistor arrays, 0.037 to 0.051 µm² per bit with periphery. That is 4.2 to 6.0 times denser than the hardened banks of
this cell, and the library holds no six-transistor cell. The early roll-up switches its density assumption to this cell at 0.45 V. In
the 40-sample Monte Carlo above, the six-transistor cell still worked in every sample at 0.45 V and 0.40 V, with a read disturb of about
30% of the supply, and the gain in yield appears only at 0.34 V.</p>"""),
        notes=P(r"""
<p>{{meas}} The cell and the banks of the older chip are laid out, design-rule clean and schematic-matched, with SPICE and Monte Carlo on
extracted layout. The first library copy of the cell had off-track metal straps and a short between a bit line and a storage node; both
were found during chip-level physical verification and fixed in a replacement layout.</p>
<p>{{model}} Every memory in the placed lanes and banks of the codec is an outline with typed-in energy and leakage. None was laid out,
extracted or simulated. The only low-voltage evidence on six-transistor cells is the 40-sample Monte Carlo quoted here
and one schematic-level array simulation.</p>
<p>{{none}} No array of this cell is placed in any codec lane, bank or chip.</p>"""),
        diagram=G["x-cell-sram8t"], mono=[("cir-sram", "Memories"), ("cir-ntv", "Near-threshold operating points")],
        facts=[("Transistors", "cell-sram8t.tx"), ("Cell area", "cell-sram8t.fp"), ("In a hardened bank, with periphery", "cell-sram8t.bank"),
               ("Memories in this design point's lane", "cell-sram8t.mem.{dp}"),
               ("Read delay", "cell-sram8t.d.{v}", "characterised timing library")],
        dp_dependent=True, v_dependent=True,
        stage_extra=(sub("Six transistors against eight at low voltage", "", SRAM_MC)
                     + sub("Where the cell is used: hardened banks of the older chip", "", SRAM_BANKS)
                     + sub("What the codec lanes hold instead", "Memory models of the selected design point's lane and of the controller.",
                           per_dp(mem_models)))))

    # ------------------------------------------------------------ power-gate header
    N.append(Node(
        "cell-power-gate", "Power-gate header", "cir", parent="lane", crumb="Power gate",
        lede=P("A row of pMOS switches between the supply and a block's local supply rail. Turning them off cuts the block's leakage while "
               "it has no work. The cell exists in the library, and no placed block of the codec uses it."),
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
<p>In the codec no placed block instantiates the header. The five compute macros have no enable, no clock gate and no power gate. Their
only control pin is the clock, and the entropy coder adds a reset, a mode pin and a stream number. In each routed lane the enable signal reaches
only the chip-enable pins of the lane's memory models: two in the NC-1, NC-2 and NC-3 lanes and three in the NC-4 lane. The NC-5 lane
is not routed. An idle [[lane|lane]] in the placed design is therefore neither clock-gated nor
power-gated.</p>"""),
        notes=P(r"""
<p>{{meas}} The header is laid out and design-rule clean, and the cell-level numbers are SPICE on the extracted layout.</p>
<p>{{model}} The tile-level droop and break-even figures belong to the older language-model chip. They come from a lumped model, one
extracted header with its share of a tile's load, and not from an extracted power grid. The system-level energy models of the codec
quote a 130.1-fold leakage reduction, which is the RVT header at 0.40 V with an LVT load.</p>
<p>{{none}} No header, sleep control or virtual rail exists in any placed block of the codec, and the codec macros use SLVT devices,
for which only the overdriven option kept the droop under 1% in the model.</p>"""),
        diagram=G["x-cell-power-gate"], mono=[("cir-ntv", "Near-threshold operating points"), ("cir-cells", "Custom cells for a ternary datapath")],
        facts=[("Transistors", "cell-power-gate.tx"), ("Footprint", "cell-power-gate.fp"), ("In placed codec blocks", "cell-power-gate.use"),
               ("Leakage of the gated load falls by", "cell-power-gate.cut.{v}", "extracted cell, 160-fin LVT load"),
               ("Wake time", "cell-power-gate.wake.{v}")],
        v_dependent=True,
        stage_extra=(sub("The cell alone", "", PG_CELL) + sub("Headers on a tile of the older chip", "The trade between rail droop and "
                                                              "leakage reduction that led to the revised header.", PG_TILE))))

    # ------------------------------------------------------------ hardened arrays
    tile = Node(
        "matvec-tile", "12-macro matvec tile", "cir", parent="lane", crumb="12× tile",
        lede=P("Twelve copies of the 48 × 96 matvec macro placed and routed as one block, so that a lane that needs 84 of them can be "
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
clock tree, with every pin kept in place, cut that to 28.35 ps in the layout record or 53.50 ps in the simulation audit; the two
records measure differently and disagree. After the repair the clock skew inside the tile is 3.0 ps at 0.70 V and 2.00 GHz.</p>"""),
        notes=P(r"""
<p>{{meas}} Placed and routed with no design-rule violations; the geometry is from the placement script and matches the closed run.
Before the clock repair, gate-level simulation with back-annotated delays and the real macro netlists, 142,512 annotated cells, ran at
0.50 V and 0.595 GHz with no setup or hold violation in 25 cycles. That run set the delays of the macros' internal clock buffers to
zero, and its outputs did not toggle, so it is not a timing pass: with those delays left in, the matrix macro as it then stood fails
at that corner. After the repair the simulation annotates only the tile's own 1,141 cells, with the macros as behavioural
stubs, and passes at three corners with 32 output toggles. Overclocked on purpose to 1.85 GHz with 0.50 V delays, it reports 921 setup
and 170 hold violations, which shows the checks are live.</p>
<p>{{model}} The latency annotation is pipeline depth times the roll-up's lane clock. It describes this stand-in chain and not NC-4's
datapath, whose lane depth is not available. Every macro in the tile carries NC-1's weights. The NC-4 lane built from seven tiles
passed timing simulation at 1.20 GHz only, and the NC-5 lane is not routed.</p>"""),
        diagram={"nc4 nc5": G["x-matvec-tile"]}, layout=fixed_status([TILE], TILE_STATUS, "Matvec"),
        mono=[("cir-macros", "Hardened macros"), ("signoff-physical", "Physical implementation")],
        facts=[("Tiles in one lane", "matvec-tile.n.{dp}"), ("Outline", "matvec-tile.size"), ("Covered by the 12 macros", "matvec-tile.fill"),
               ("Routed wire length", "matvec-tile.wl"), ("Clock skew after the repair", "matvec-tile.skew"),
               ("Chain depth", "matvec-tile.depth"), ("Chain at the lane clock", "matvec-tile.lat.{v}", "modelled lane clock")],
        dp_dependent=True, v_dependent=True)
    tile.missing = {
        "diagram": "NC-1, NC-2 and NC-3 place their 48 × 96 matvec macros directly in the lane: 1, 12 and 16 copies. The 12-macro tile is "
                   "used by NC-4 and NC-5, whose lanes need 84 and 288.",
        "layout": "NC-1, NC-2 and NC-3 place their 48 × 96 matvec macros directly in the lane. The 12-macro tile is used by NC-4 and NC-5."}
    N.append(tile)

    stack = Node(
        "matvec-stack", "48-macro matvec stack", "cir", parent="lane", crumb="48× stack",
        lede=P("Four 12-macro tiles stacked and routed as one block of 48 matvec macros. NC-5 places six of these in each lane."),
        plain=P(r"""
<p>NC-5's lane layout holds 288 copies of the 48 × 96 macro. They are assembled in two steps: twelve macros make a
[[matvec-tile|tile]], four tiles make this stack, and the lane places six stacks.</p>
<p>The four tiles are chained in the same way as the macros inside a tile, output to input, which makes a pipeline of 192 stages. The
stack is a way to measure the area, wiring and clock distribution of that much matrix logic. It does not compute NC-5's matrices, and
every macro in it carries NC-1's weights.</p>"""),
        logic=P(r"""
<p>The stack has the same ports as a tile: a clock, 192 input bits and 192 output bits. Its own logic is ten clock buffers. Everything
else is inside the four tiles.</p>"""),
        circuit=P(r"""
<p>The stack is 333.5 × 1,019.5 µm and the four tiles cover 92.2% of it, at a vertical pitch of 250.56 µm. Top-level routing adds
32.9 mm of wire and 5.26 pF, and the stack holds 221.2 thousand ternary weights.</p>
<p>As first routed, the longest clock wire had 629.6 ps of delay and a hold failure of 537 ps was flagged. The repair added the tree
of ten buffers with all pins kept in place and cut the clock wire delay to 44.67 ps in the layout record, or 32.79 ps in the simulation
audit. After the repair the skew between tiles is 63 to 66 ps at the three corners simulated, and the stack passes at 0.70 V and
2.00 GHz with 111.12 ps of slack.</p>"""),
        notes=P(r"""
<p>{{meas}} Placed and routed with no design-rule violations; the geometry is from the placement script and matches the closed run.
After the clock repair, timing simulation annotates only the stack's own ten cells, with the tiles as behavioural stubs.</p>
<p>{{model}} The latency annotation is pipeline depth, four tiles of 48 stages, times the roll-up's lane clock. It describes the
stand-in chain and not NC-5's datapath.</p>
<p>{{none}} The NC-5 lane that would hold six stacks is placed and its routing did not close, so nothing above this block is routed for
NC-5.</p>"""),
        diagram={"nc5": G["x-matvec-stack"]}, layout=fixed_status([STACK], STACK_STATUS, "12-macro tile"),
        mono=[("cir-macros", "Hardened macros"), ("signoff-physical", "Physical implementation")],
        facts=[("Stacks in one lane", "matvec-stack.n.{dp}"), ("Outline", "matvec-stack.size"), ("Covered by the 4 tiles", "matvec-stack.fill"),
               ("Top-level wire length", "matvec-stack.wl"), ("Clock skew after the repair", "matvec-stack.skew"),
               ("Chain depth", "matvec-stack.depth"), ("Chain at the lane clock", "matvec-stack.lat.{v}", "modelled lane clock")],
        dp_dependent=True, v_dependent=True)
    stack.missing = {
        "diagram": "Only NC-5 uses the 48-macro stack. NC-4 places seven 12-macro tiles directly in its lane, and NC-1 to NC-3 place single "
                   "macros.",
        "layout": "Only NC-5 uses the 48-macro stack. NC-4 places seven 12-macro tiles directly in its lane, and NC-1 to NC-3 place single "
                  "macros."}
    N.append(stack)

    # ------------------------------------------------------------ variation margining
    N.append(Node(
        "variation", "Variation-aware margining", "cir", parent="bank", crumb="Variation",
        lede=P("A plan for running each die at a clock set by its own speed and switching off the few matrix rows that are too slow. The "
               "statistics and the compression cost were evaluated; the circuits that would carry it out are not built."),
        plain=P(r"""
<p>No two transistors leave the factory alike. Some dies are faster or slower as a whole, and inside one die the individual transistors
scatter around that die's average. A clock period has to cover the slowest path that matters, so the usual practice is to add margin for
both effects at once, sized for a few failures per billion paths. At low supply voltage the scatter grows, and that margin becomes most
of the clock period.</p>
<p>The scheme evaluated here separates the two effects. A replica circuit on each die would measure how fast that die is, and the clock
reference would follow it. The die-wide part of the variation then needs no margin. What remains is the scatter inside the die, which is
smaller.</p>
<p>The second step accepts a few failures on purpose. With less margin for local scatter, a small fraction of matrix rows will be too slow
on a given die. A self-test at power-up would find them and force their outputs to zero from then on. The predictor loses a little
accuracy and nothing breaks, because compression and decompression run on the same lanes with the same rows switched off and so compute
the same probabilities. The model is fine-tuned in advance with random rows removed, which keeps the loss small.</p>"""),
        math=P(r"""
<p>Path delay is modelled as lognormal. Paired Monte Carlo trials split the variance of its logarithm into a die-wide part and a local
part, \(\sigma^2 = \sigma_g^2 + \sigma_\ell^2\). The die-wide share \(\rho = \sigma_g^2/\sigma^2\) is between 0.55 and 0.93 for the macros
analysed. For a guardband of \(k\) standard deviations the clock period is the nominal period times a derate that grows as
\(e^{k\sigma}\) under a fixed clock and as \(e^{k\sigma_\ell}\) when the die-wide part is tracked. For the ExactNorm macro at 0.45 V,
\(\sigma = 0.188\) and \(\sigma_\ell = 0.050\), and the derates are 2.547 for a fixed clock at 4.8σ and 1.196 for a replica at 3.0σ.</p>
<p>With perfect tracking a row fails when its own local deviation exceeds \(k\), with probability \(p_0 = \Phi(-k)\): 0.135% at
\(k = 3.0\), 0.621% at 2.5 and 2.275% at 2.0. If a fraction \(\rho_r\) of the die-wide shift is left untracked, a die at die-wide
deviation \(Z_g\) has</p>
<div class="eqd">\[ p(Z_g) = \Phi\!\left( \frac{\sqrt{\rho_r}\, Z_g - k}{\sqrt{1 - \rho_r}} \right), \]</div>
<p>and its number of clamped rows is binomial in the number of rows. Integrating over \(Z_g\) gives the share of dies that stay within a
given number of clamped rows.</p>
<p>The budget set for this work is that clamping may multiply the failure rate of the assembled HBM system by at most 1.01. With an
assumed package failure rate of 5 to 10%, for which no source is cited, this became the requirement that 99.95% of dies stay within the
clamped-row fraction at which compression was measured.</p>
<p>Area follows from frequency. The number of lanes needed for 1 TB/s is inversely proportional to the lane clock, so the saving of one
policy over another is \(1 - f_{\text{fixed}} / f_{\text{replica}}\).</p>"""),
        logic=P(r"""
<p>The diagram separates the plan from what exists. The plan needs five pieces of hardware: a replica delay line with a converter that
turns its delay into a code, a clock or supply reference that follows the code, a boot self-test, one mask latch per matrix row, and a
gate that forces a masked row to zero. One piece of glue exists. The routed pseudo-channel [[controller|controller]] has an 8-bit input
for the delay code, a one-pole filter on it and an alert flag for codes above a threshold. The filtered value drives nothing, and in
simulation the code is supplied by the test bench.</p>
<p>Only rows of the hidden-layer matrices can be clamped. The output head, the normaliser, the softmax, the entropy coder, the
controller and the memories have to be correct on every die and keep full margin in this plan.</p>
<p>A row that passes the boot test and fails later, through temperature, supply droop or ageing, would corrupt data without notice,
because the two directions would no longer agree. The proposal is to run the boot test with the supply lowered by 30 mV. That margin was
never evaluated.</p>"""),
        circuit=P(r"""
<p>The Monte Carlo ran in SPICE on the critical paths of four of the five routed leaf macros (ExactNorm, softmax, coder and head) and of the
controller, with their extracted wiring, as they stood before their clock trees were repaired: 200 samples and 60 importance
samples per corner, with a die-to-die threshold sigma of 15 mV and a local sigma of 28 mV divided by the square root of the fin count.
Guardbands beyond the sampled range are lognormal extrapolations.</p>
<p>For the NC-1 lane, taking the slowest of the four macros analysed, the clock under a fixed clock with 4.8σ of all variation, under a
replica with 4.8σ of local variation, and under a replica with 3.0σ and clamping is 1.472, 1.914 and 2.002 GHz at 0.70 V; 0.576, 0.824
and 0.871 GHz at 0.55 V; 0.348, 0.556 and 0.595 GHz at 0.50 V; and 0.162, 0.308 and 0.345 GHz at 0.45 V. The last policy needs 26.5%,
33.9%, 41.5% and 53.0% fewer lanes than the first. Most of that comes from removing the die-wide term, and clamping adds the smaller
part.</p>
<p>With ideal tracking and a 3.0σ guardband, 99.95% of dies clamp at most 86 of the 44,000 rows of a 220-lane NC-1 chip, 0.20%, and at
most 5 of the 200 rows of the worst lane. With 5% of the die-wide shift left untracked the figures are 455 rows and 8 rows. With no
tracking at all, 40 to 75% of rows would be clamped at 3.0σ, so the reduced guardband is usable only together with the replica.</p>
<p>The compression cost was measured in software on the early 29-file general corpus with 4 KB blocks. After fault-aware fine-tuning,
clamping 1.2% of rows costs +0.0018 bits per byte on NC-1, +0.0029 on NC-2 in its variant with a 12 KB copy memory, and +0.0062 on
NC-4. At 4.0% of rows the costs are +0.0068, +0.0087 and +0.0354. The fractions 1.2% and 4.0% were taken from an earlier Monte Carlo of
the older chip as the 99.95% points for 3.0σ and 2.5σ. The later analysis of the codec macros gives smaller chip-wide fractions and a
larger fraction in the worst single lane, 2.5 to 4.0% at 3.0σ.</p>"""),
        notes=P(r"""
<p>{{meas}} Three things were carried out: Monte Carlo delay distributions on routed critical paths; the compression cost of clamped rows
in the software model; and a register-transfer simulation in which a behavioural codec applies the same row-mask signature when
encoding and decoding, with 5 of 384 rows masked on 32 channels and no mismatch, and in which a deliberate one-bit difference between
the two masks is detected on 128 of 128 beats.</p>
<p>{{model}} The replica is represented by removing the die-wide term from the paired trials after the fact, with an assumed residual of
0 or 5%. The lane frequencies by policy are the minimum over the ExactNorm, softmax, coder and head macros. The 48 × 96 matvec macro is
not in that Monte Carlo, and the ExactNorm path predates its clock-tree repair. The area percentages are frequency ratios. No bank or
chip was placed and routed under two policies, so no saving in routed area exists. NC-3 has no clamp measurement, and the NC-5 values
used in the roll-up are interpolations.</p>
<p>{{none}} There is no replica delay line, converter, regulator or clock control, and no boot self-test, mask latch or row gate, in any
macro's RTL or layout. The replica appears in the bank layout as an empty outline of 21.6 × 23.76 µm with typed-in energy figures. The
estimated cost of the clamp logic, about 0.4% of matrix area, is not in the area model. The statement that clamping causes no silent
data corruption rests on the behavioural simulation above, which does not exercise the real datapath, a real timing failure or a real
self-test.</p>
<p>The supply voltages are static operating points evaluated one at a time. No voltage or frequency scaling loop was implemented.</p>"""),
        diagram=G["x-variation"],
        mono=[("cir-variation", "Variation-aware margining"), ("cir-spice", "Transistor-level transient validation"),
              ("cir-ntv", "Near-threshold operating points")],
        facts=[("Lane clock, fixed clock at 4.8σ", "variation.sync.{v}", "NC-1 macros, Monte Carlo"),
               ("Lane clock, replica at 3.0σ with clamp", "variation.rep.{v}"),
               ("Fewer lanes for the same throughput", "variation.save.{v}", "a frequency ratio"),
               ("Rows clamped at 3.0σ, 99.95% of dies", "variation.rows"),
               ("Compression cost at 1.2% of rows", "variation.cost.{dp}", "early 29-file corpus, 4 KB blocks"),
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
        "clk": {v: T(f"{CLK[v]:.3f} GHz") for v in VOLTS},
        "lat": {v: T(f"{4 / CLK[v]:.2f} ns") for v in VOLTS},
    }


def _tile_facts():
    out = {"tile": {"n": {}, "lat": {}}, "stack": {"n": {}, "lat": {}}}
    for dp in DPS:
        S = area_shares(dp, "lane")
        nt = S.get(TILE, {}).get("n", 0) + 4 * S.get(STACK, {}).get("n", 0)
        ns = S.get(STACK, {}).get("n", 0)
        out["tile"]["n"][dp] = (f"{nt}, inside {ns} stacks of 4" if ns else str(nt)) if nt else "none: single macros are placed"
        out["stack"]["n"][dp] = str(ns) if ns else "none"
    for v in VOLTS:
        out["tile"]["lat"][v] = T(f"{48 / CLK[v]:.1f} ns")
        out["stack"]["lat"][v] = T(f"{192 / CLK[v]:.1f} ns")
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
    "cell-sram8t": {"tx": "8: six nMOS and two pMOS", "fp": T("0.594 × 0.27 µm, 0.160 µm² per bit"), "bank": T("about 0.218 µm² per bit"),
                    "mem": {dp: mem_names(dp) for dp in DPS}, "d": lib_fact("sram")},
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
        "sync": {VKEY[k]: T(f"{v[1]:.3f} GHz") for k, v in VAR.items() if k in VKEY},
        "rep": {VKEY[k]: T(f"{v[3]:.3f} GHz") for k, v in VAR.items() if k in VKEY},
        "save": {VKEY[k]: f"{100 * (1 - v[1] / v[3]):.1f}%" for k, v in VAR.items() if k in VKEY},
        "rows": "0.20% chip-wide with ideal tracking; up to 2.5% in the worst lane",
        "cost": {"nc1": "+0.0018 bits per byte", "nc2": "+0.0029 bits per byte, 12 KB copy variant", "nc3": "not measured",
                 "nc4": "+0.0062 bits per byte", "nc5": "not measured"},
        "hw": "the controller's code input, filter and alert flag",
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
                e[k] = {"lat": f"1 cycle · {1 / CLK[v]:.2f}{NB}ns"}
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
        tile[dp] = {v: {f"m{i}": {"area": round(_TG[1], 1), "lat": f"4 stages · {4 / CLK[v]:.2f}{NB}ns"} for i in range(12)} for v in VOLTS}
    stack["nc5"] = {v: {f"t{k}": {"area": round(_SG[1], 1), "lat": f"48 stages · {48 / CLK[v]:.1f}{NB}ns"} for k in range(4)} for v in VOLTS}
    return tile, stack


_TA, _SA = _array_ann()
ANN = {"ternary-matvec": _mv_ann(), "matvec-tile": _TA, "matvec-stack": _SA}
ALIAS = {"cell-mirror-adder": "cell-full-adder", "macro": "ternary-matvec"}
