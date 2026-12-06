# -*- coding: utf-8 -*-
"""System group of the explorer: where the codec sits, the 32-channel chip, the pseudo-channel bank, the
multi-lane tile, the controller and its blocks.

Numbers come from src/facts/rollup.json (built from the fact sheets) and from the layout record. Nothing is
computed here beyond formatting, shares of a sourced total and the envelope comparisons the fact sheet itself makes.
"""
import json
import math

from xlib import Node, DPS, LAYOUT, ROOT, VOLTS, VNAMES, area_shares, badge, clean_status, esc, subfig
from xlayout import level_view
import diagrams_system as D

R = json.loads((ROOT / "src" / "facts" / "rollup.json").read_text())
P, PV, C = R["points"], R["per_voltage"], R["controller"]
NAME = {dp: DPS[dp]["name"] for dp in DPS}
MEAS, MODEL, NONE = badge("meas"), badge("model"), badge("none")
KB = {dp: P[dp]["k_bytes_per_cycle"] for dp in DPS}


# ---------------------------------------------------------------- small helpers
def th(label, small="", n=True):
    cls = ' class="n"' if n else ""
    return f"<th{cls}>{label}{'<small>' + small + '</small>' if small else ''}</th>"


def td(x, n=True, small="", wrap=False):
    cls = ' class="wrap"' if wrap else (' class="n"' if n else "")
    return f"<td{cls}>{x}{'<small>' + small + '</small>' if small else ''}</td>"


def table(head, body):
    return f'<div class="dp-table"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def fig(title, note, inner):
    return f'<div class="subfig"><h3>{title}</h3><p>{note}</p>{inner}</div>'


def per_dp(fn, dps=None):
    return "".join(f'<div class="variant" data-dp="{dp}">{fn(dp)}</div>' for dp in (dps or DPS))


def vname(v):
    return VNAMES[v].replace(" ", "&nbsp;")


def vlist(vs):
    if not vs:
        return "at no voltage"
    if len(vs) == len(VOLTS):
        return "at all four voltages"
    names = [vname(v) for v in vs]
    return "at " + (names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1])


def um(x):
    return f"{x:,.3f}".rstrip("0").rstrip(".")


def ratio(x):
    return f"{x:,.2f}×" if x < 10 else f"{x:,.1f}×"


def n1(x):
    return f"{x:,.1f}"


def n2(x):
    return f"{x:,.2f}"


def n3(x):
    return f"{x:,.3f}"


def xr(x):
    """A ratio, always with two decimals."""
    return f"{x:.2f}×"


# The lane counts in the roll-up follow one rule; check it here so the formula in the panel cannot drift from the table.
for _dp in DPS:
    for _v in VOLTS:
        _n = PV["n_subcontrollers"][_v]
        _per = math.ceil((31.25 / _n) / (KB[_dp] * PV["lane_clock_ghz_monte_carlo"][_v]))
        assert _n * _per == P[_dp]["lanes_per_channel"][_v], (_dp, _v, _n, _per)


# ================================================================ system
ENVELOPE = {"7nm": ("area_mm2_per_tbps", "logic_power_w_at_1tbps", "power_density_w_per_mm2", 30, "on_chip_7nm_le_30mm2",
                    "base_die_7nm_le_70mm2_20w", "io_chiplet_7nm_le_400mm2"),
            "3nm": ("area_mm2_per_tbps", "logic_power_w_at_1tbps", "power_density_w_per_mm2", 35, "on_chip_3nm_le_35mm2",
                    "base_die_3nm_le_70mm2_20w", "io_chiplet_3nm_le_400mm2")}


def cost(dp, v, node):
    src = P[dp] if node == "7nm" else P[dp]["scaled_3nm"]
    ka, kw, kd, lim, f_chip, f_base, f_io = ENVELOPE[node]
    a, w, dens = src[ka][v], src[kw][v], src[kd][v]
    fits = P[dp]["fits"]
    why = [word for word, bad in (("area", a > 70), ("power", w > 20)) if bad]
    assert (a <= lim) == fits[f_chip][v] and (not why) == fits[f_base][v] and (a <= 400) == fits[f_io][v], (dp, v, node)
    return {"a": a, "w": w, "dens": dens, "chip": a <= lim, "base": not why, "why": " and ".join(why), "io": a <= 400}


def fit_table(dp, node):
    rows = ""
    for v in VOLTS:
        c = cost(dp, v, node)
        phy = td(ratio(P[dp]["phy_fraction_pct"][v] / 100)) if node == "7nm" else ""
        rows += (f'<tr data-vrow="{v}"><th>{VNAMES[v]}</th>{td(PV["n_subcontrollers"][v])}{td(n1(c["a"]))}{phy}'
                 f'{td(n1(c["w"]))}{td(n2(c["dens"]))}'
                 f'{td("fits" if c["chip"] else "too large", n=False)}{td("fits" if c["base"] else "no: " + c["why"], n=False)}'
                 f'{td("in range" if c["io"] else "above 400 mm<sup>2</sup>", n=False)}</tr>')
    lim = "30" if node == "7nm" else "35"
    head = (th("Supply", n=False) + th("Controllers", "per pseudo-channel") + th("Area", "mm<sup>2</sup> per TB/s")
            + (th("Against PHY", "16 mm<sup>2</sup> assumed") if node == "7nm" else "") + th("Logic power", "W at 1 TB/s")
            + th("Density", "W/mm<sup>2</sup>") + th("Compute die", f"at most {lim} mm<sup>2</sup>", n=False)
            + th("Base die", "at most 70 mm<sup>2</sup>, 20 W", n=False) + th("I/O chiplet", "up to 400 mm<sup>2</sup>", n=False))
    return table(head, rows)


def energy_table(dp):
    S = P[dp]["system_sim"]
    order = [(node, pl) for node in ("7nm", "3nm") for pl in ("on_chip", "base_die", "io_chiplet")]
    rows = ""
    for v in VOLTS:
        cells = td(n3(P[dp]["energy_pj_per_bit_spice_scaled"][v]))
        for node, pl in order:
            e, ref = S[pl][f"net_energy_pj_per_bit_{node}"][v], S[pl]["uncompressed_reference_pj_per_bit"]
            cells += td(f"{e:.2f}", small="saves" if e < ref else "costs")
        rows += f'<tr data-vrow="{v}"><th>{VNAMES[v]}</th>{cells}</tr>'
    refs = "".join(td(f'{S[pl]["uncompressed_reference_pj_per_bit"]:.2f}') for _, pl in order)
    rows += f'<tr class="base"><th>Uncompressed reference</th>{td("–")}{refs}</tr>'
    head = (th("Supply", n=False) + th("Codec logic", "pJ/bit, 0.80 × timing tool")
            + "".join(th(pn, nn) for nn in ("7 nm", "scaled 3 nm") for pn in ("Compute die", "Base die", "I/O chiplet")))
    return table(head, rows)


def system_fits(dp):
    """Which envelopes the 1 TB/s roll-up of this design point stays inside, read from the roll-up file."""
    LABEL = (("chip", "the compute-die limit"), ("base", "the base-die test"), ("io", "the chiplet range"))

    def join(items):
        return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]

    def sentence(node, lead):
        c = {v: cost(dp, v, node) for v in VOLTS}
        ok = {k: [v for v in VOLTS if c[v][k]] for k in ("chip", "base", "io")}
        if not any(ok.values()):
            return f"{lead} it fits none of the three envelopes at any of the four supply voltages."
        if all(len(x) == len(VOLTS) for x in ok.values()):
            return f"{lead} it fits all three envelopes at all four supply voltages."
        yes = [f"{name} {vlist(ok[k])}" for k, name in LABEL if ok[k]]
        no = [name for k, name in LABEL if not ok[k]]
        out = f"{lead} it fits {join(yes)}"
        if len(no) == 1:
            out += f", and does not fit {no[0]} at any voltage"
        elif len(no) == 2:
            out += f", and fits neither {no[0]} nor {no[1]} at any voltage"
        return out + "."
    extra = ""
    if dp == "nc5":
        extra = (" No chip of 32 pseudo-channels is planned for NC-5. The chip planned for it has two pseudo-channels, and its "
                 "1 TB/s figures are roll-up arithmetic.")
    elif dp == "nc3":
        extra = (" The system studies use NC-3 at 0.50&nbsp;V as their 7&nbsp;nm chiplet configuration, at 417&nbsp;mm<sup>2</sup> and "
                 "80&nbsp;W. That is just above the 400&nbsp;mm<sup>2</sup> the tables test against; the assumed range is "
                 "150 to 400&nbsp;mm<sup>2</sup> or more.")
    elif dp == "nc4":
        extra = (" The system studies use NC-4 at 0.50&nbsp;V with the 3&nbsp;nm factors as their largest chiplet configuration, at "
                 "402&nbsp;mm<sup>2</sup> and 146&nbsp;W, against an assumed range of 150 to 400&nbsp;mm<sup>2</sup> or more.")
    return (f"<p>The tables below the drawing compare {NAME[dp]}, sized for 1 TB/s, with each envelope. "
            f"{sentence('7nm', 'At 7&nbsp;nm')} {sentence('3nm', 'With the 3&nbsp;nm scaling factors')}{extra} "
            "No power limit was assumed for the chiplet, so each chiplet verdict should be read together with the power column.</p>")


SYSTEM_PLACEMENTS = table(
    th("Placement", n=False) + th("Wires with compressed data", n=False) + th("Pin amplification", "logical per pin byte, 4 KB") + th("Added latency", n=False)
    + th("Envelope in the tables below", n=False),
    f'<tr><th>Compute die</th>{td("PHY, interposer, TSVs, DRAM", n=False)}<td class="n"><span data-fill="system.pin.{{dp}}.{{v}}"></span></td>'
    f'{td("none", n=False)}'
    f'{td("At most 30 mm<sup>2</sup> at 7 nm and 35 mm<sup>2</sup> at scaled 3 nm. Assumed from a range of 20 to 40 mm<sup>2</sup> per stack, with no cited source.", wrap=True)}</tr>'
    f'<tr><th>HBM4 logic base die</th>{td("TSVs, DRAM", n=False)}{td("1.00×")}{td("none; two buses in series", n=False)}'
    f'{td("At most 70 mm<sup>2</sup> and 20 W. Assumed from 50 to 70 mm<sup>2</sup> of usable logic on a die of about 121 mm<sup>2</sup> and 10 to 25 W, with no cited source.", wrap=True)}</tr>'
    f'<tr><th>I/O chiplet</th>{td("PHY, interposer, TSVs, DRAM", n=False)}<td class="n"><span data-fill="system.pin_io.{{dp}}.{{v}}"></span></td>'
    f'{td("4.0 ns per round trip", n=False)}'
    f'{td("Up to 400 mm<sup>2</sup>, no power limit. Assumed from a range of 150 to 400 mm<sup>2</sup> or more, with no cited source.", wrap=True)}</tr>')

SYSTEM_EXTRA = (
    fig("The three placements side by side",
        "The codec's own area and power are the same in every row. The placement changes which wires see compressed data and "
        "which envelope the codec has to fit. Pin amplification is the simulated ratio of logical bytes to bytes on the pins. "
        "It bounds the bandwidth gain; the gain delivered is lower and depends on how the codec is sized.", SYSTEM_PLACEMENTS)
    + fig("Sized for 1 TB/s at 7 nm, against each envelope",
          "One row per static operating point; the selected voltage is highlighted. Area and power are modelled roll-up constants "
          "scaled from the one routed bank. Each verdict is a comparison of two numbers.", per_dp(lambda dp: fit_table(dp, "7nm")))
    + fig("The same roll-up scaled to 3 nm",
          "Area multiplied by 0.312 and energy by 0.50. Both factors are assumptions; no 3 nm library, layout "
          "or timing stands behind them.", per_dp(lambda dp: fit_table(dp, "3nm")))
    + fig("Net system energy by placement",
          "Energy per logical bit of the whole memory path (codec, PHY, DRAM, background power), from the memory-system simulation "
          "at 250 GB/s offered load with 4 KB blocks. “Saves” marks a cell below the uncompressed reference in the last row. "
          "The HBM energy of 4.0 pJ per physical bit behind every cell is an assumption.", per_dp(energy_table))
    + '<p class="hint"><b>Used in the system studies</b> at 7&nbsp;nm: NC-1 at 0.70&nbsp;V on the compute die, NC-1 at 0.50&nbsp;V in '
      'the base die, NC-3 at 0.50&nbsp;V in a chiplet. With the 3&nbsp;nm factors: NC-2 at 0.55&nbsp;V on the compute die, NC-2 at '
      '0.50&nbsp;V in the base die, NC-3 at 0.50&nbsp;V in a chiplet.</p>')

SYSTEM_PLAIN = r"""
<p>A high-bandwidth memory (HBM) stack is a pile of DRAM dies on a <em>base die</em>, joined from top to bottom by through-silicon
vias (TSVs). The stack sits beside the processor on a silicon <em>interposer</em>, a carrier whose job is fine wiring between
the two. The processor drives those wires through a <em>PHY</em>, the block of drivers, receivers and clocking for the interface pins.</p>
<p>HBM3E divides the interface into 16 channels and each channel into two <em>pseudo-channels</em>, so there are 32 independent
buses. Each has 32 data pins and 4 ECC/DMI pins at 9.6&nbsp;Gb/s per pin and moves data in bursts of 32 bytes.</p>
<p>The codec is a row of 32 banks, one per pseudo-channel. A bank compresses blocks on their way to the DRAM and expands them on
the way back. Wherever the data is compressed, a block occupies fewer bursts. The DRAM then holds more, and the wires that carry
compressed bursts are busy for less time.</p>
<p>The drawing shows the three placements that were evaluated. On the compute die the codec sits behind the PHY, and every wire
from the PHY outward carries compressed data. In the logic base die of an HBM4 stack the codec sits inside the stack, so the
interposer still carries raw data and only the TSVs and the DRAM see compressed data. In an I/O chiplet, a separate small die
on the interposer, the codec is again in front of the PHY, at the price of one more die-to-die hop.</p>
""" + per_dp(system_fits)

SYSTEM_MATH = r"""
<p>Two constraints were set for the codec at the start of this work. The first is area. The codec should take at most half the area of the HBM3E PHY
it serves, and that PHY is taken to be 16&nbsp;mm<sup>2</sup>:</p>
<div class="eqd">\[ A_\text{codec} \le 0.5\,A_\text{PHY} = 8.0\ \text{mm}^2\ \text{per TB/s} \]</div>
<p>The second is energy. The codec should spend no more than it saves. Moving and storing one bit in HBM is taken to cost
\(E_\text{HBM} = 4.0\) pJ. A block compressed to \(b\) bits per byte (bpb) moves only \(b/8\) of its bits, so the saving per
uncompressed bit, and with it the budget, is</p>
<div class="eqd">\[ E_\text{codec} \le E_\text{HBM}\,\Big(1 - \frac{b}{8}\Big) \]</div>
<p>For <span data-dpname></span> this break-even budget is <span data-fill="system.be.{dp}"></span>. It uses
<span data-fill="system.bpb.{dp}"></span> on 4 KB blocks of the clean 21-workload CPU corpus, the mean over 20 workloads seen in
training. Power follows from energy at 1 TB/s, which is 8 Tb/s:
\(P\,[\text{W}] = 8 \times E\,[\text{pJ/bit}]\).</p>
"""

SYSTEM_LOGIC = r"""
<p>The codec's own area and logic power do not depend on the placement. The memory-system simulation charges different things
around it.</p>
<ul>
<li><b>Compute die.</b> No added latency. PHY and DRAM energy scale with the ratio of physical to logical bytes.</li>
<li><b>Base die.</b> The external pins carry raw bursts, so pin bandwidth stays at 1.00×. The PHY is charged at full energy,
the DRAM energy scales, and logic energy is multiplied by 1.03 for leakage at 90&nbsp;°C.</li>
<li><b>I/O chiplet.</b> The link between compute die and chiplet adds 4.0&nbsp;ns per round trip and 0.50&nbsp;pJ per logical
bit. Everything behind the chiplet scales as on the compute die.</li>
</ul>
<p>Two sizings were studied. In the first the codec is sized for 1.0 TB/s of logical traffic, and the compressed stream then
leaves the pins about half loaded. All physical design in this work is for that sizing at 0.70&nbsp;V. In the second, lanes and
controllers are multiplied by 2.0 to 3.0, depending on the design point, so that compressed traffic fills the pins. The second
sizing exists in the simulation only.</p>
"""

SYSTEM_NOTES = f"""
<p>{MODEL} Area and energy per TB/s are roll-up constants scaled from the one placed and routed bank, that of NC-1. No chip of
32 pseudo-channels is routed for any design point, so every mm<sup>2</sup> per TB/s on this page is arithmetic.</p>
<p>{MEAS} NC-1 has stimulus-based power on routed netlists at 0.70&nbsp;V and 0.50&nbsp;V: 4.01 and 1.91 pJ/bit on CPU traces,
against 3.700 and 1.625 in the roll-up used for the power column. Memory power inside those figures is an assumed constant.</p>
<p>{MODEL} The 16&nbsp;mm<sup>2</sup> PHY area, the 4.0&nbsp;pJ/bit HBM energy and all three placement envelopes are assumptions
with no cited source. The half-PHY area limit and the break-even energy limit are design constraints chosen for this
work. No design point meets 8.0&nbsp;mm<sup>2</sup> per TB/s in its routed form.</p>
<p>{MODEL} The 3&nbsp;nm columns multiply the 7&nbsp;nm roll-up by 0.312 in area and 0.50 in energy and leave speed unchanged.</p>
<p>{MODEL} System energy comes from a trace-driven simulation of one HBM3E stack. It does not compress the pages it replays.
Compressed sizes are drawn from per-workload distributions that were measured on test pages with a software arithmetic coder.</p>
"""


# ================================================================ chip
STATE = {
    ("chip", "nc1"): ("model", "placed, routing not closed"), ("chip", "nc2"): ("none", "not placed"),
    ("chip", "nc3"): ("none", "not started"), ("chip", "nc4"): ("none", "not started"), ("chip", "nc5"): ("none", "not started"),
    ("bank", "nc1"): ("meas", "placed and routed"), ("bank", "nc2"): ("meas", "placed and routed"),
    ("bank", "nc3"): ("model", "routing not closed"), ("bank", "nc4"): ("none", "not started"), ("bank", "nc5"): ("none", "not started"),
    ("tile", "nc3"): ("meas", "placed and routed"), ("tile", "nc4"): ("meas", "placed and routed"), ("tile", "nc5"): ("none", "not built"),
}


def pill(lvl, dp):
    kind, words = STATE[(lvl, dp)]
    return f'<span class="badge {kind}">{words}</span>'


def lay(dp, lvl):
    return LAYOUT[DPS[dp]["key"]].get(lvl) or {}


def status(dp, lvl):
    L = lay(dp, lvl)
    return clean_status(L.get("status") or L.get("note") or "")


def outline(dp, lvl):
    return lay(dp, lvl).get("outline_um")


PITCH = R["throughput"]["shoreline_pitch_um"]


def chip_lane_table(k):
    rows = ""
    for v in VOLTS:
        n = PV["n_subcontrollers"][v]
        f = PV["lane_clock_ghz_monte_carlo"][v]
        per = PV["lanes_per_subcontroller"][f"k{k}"][v]
        rows += (f'<tr data-vrow="{v}"><th>{VNAMES[v]}</th>{td(n3(f))}{td(n3(k * f))}{td(n)}{td(per)}{td(n * per)}'
                 f'{td(f"{32 * n * per:,}")}{td(n1(n * per * k * f))}</tr>')
    head = (th("Supply", n=False) + th("Lane clock", "GHz") + th("One lane", "GB/s") + th("Controllers", "per pseudo-channel")
            + th("Lanes", "per controller") + th("Lanes", "per pseudo-channel") + th("Lanes", "on 32 pseudo-channels")
            + th("Lane rate", "GB/s per pseudo-channel"))
    return table(head, rows)


def chip_exists_table():
    rows = ""
    for dp in DPS:
        b, c = outline(dp, "bank"), outline(dp, "chip")
        bank = td(f"{um(b[0])} × {um(b[1])}", small=f"{b[0] / PITCH:.2f} pitches wide") if b else td("–")
        die = td(f"{c[0] / 1000:,.3f} × {c[1] / 1000:,.3f}", small=f"{c[0] * c[1] / 1e6:,.2f} mm<sup>2</sup>") if c else td("–")
        detail = "Not started. The chip planned for NC-5 has two pseudo-channels." if dp == "nc5" else esc(status(dp, "chip"))
        rows += (f'<tr data-dp="{dp}"><th>{NAME[dp]}</th>{bank}{die}{td(pill("chip", dp), n=False)}'
                 f'{td(detail, wrap=True)}</tr>')
    head = (th("Design point", n=False) + th("Bank outline", "µm") + th("Die outline", "mm") + th("Top level", n=False) + th("Detail", n=False))
    return table(head, rows)


T = R["throughput"]
CHIP_1TB = table(
    th("Quantity", n=False) + th("Value", n=False) + th("How it follows", n=False),
    f'<tr><th>Pseudo-channels</th>{td("32", n=False)}{td("16 channels, two pseudo-channels each", n=False)}</tr>'
    f'<tr><th>Pins per pseudo-channel</th>{td("32 data + 4 ECC/DMI", n=False)}{td("9.6 Gb/s per pin", n=False)}</tr>'
    f'<tr><th>Peak rate per pseudo-channel</th>{td("38.4 GB/s", n=False)}{td("32 pins × 9.6 Gb/s ÷ 8", n=False)}</tr>'
    f'<tr><th>Sustained rate used for sizing</th>{td("31.25 GB/s", n=False)}{td("81.38% of the peak rate", n=False)}</tr>'
    f'<tr><th>All 32 pseudo-channels</th>{td("1,000 GB/s sustained", n=False)}{td("32 × 31.25; the peak is 1,228.8 GB/s", n=False)}</tr>'
    f'<tr><th>One beat</th>{td("32 bytes", n=False)}{td("256 bits; 1.20 GHz at the peak rate, 0.977 GHz sustained", n=False)}</tr>'
    f'<tr><th>Shoreline per pseudo-channel</th>{td("343.872 µm", n=False)}{td("11.004 mm for all 32", n=False)}</tr>')

CHIP_EXTRA = (
    fig("What “1 TB/s” is made of",
        "Interface constants used throughout this work. The pin count and pin rate are those of HBM3E; the pitch and the "
        "sustained rate are working values with no cited document.", CHIP_1TB)
    + fig("How many lanes that takes",
          "A lane's rate is its bytes per clock times its clock. Below 0.70&nbsp;V the lane clock falls, so more lanes and more "
          "controllers are needed. Only the 0.70&nbsp;V row has any layout.",
          '<div class="variant" data-dp="nc1 nc2">' + chip_lane_table(2) + '</div><div class="variant" data-dp="nc3 nc4 nc5">'
          + chip_lane_table(1) + "</div>")
    + fig("What exists at this level",
          "The row for the selected design point is highlighted. Outlines without a routed layout are what the placement script "
          "would produce.", chip_exists_table()))


def chip_plain_dp(dp):
    b, c = outline(dp, "bank"), outline(dp, "chip")
    if dp == "nc1":
        return (f"<p>NC-1's bank is {um(b[0])}&nbsp;µm wide and {um(b[1])}&nbsp;µm deep. Thirty-two of them make a die of "
                f"{c[0] / 1000:.3f} × {c[1] / 1000:.3f}&nbsp;mm, {c[0] * c[1] / 1e6:.2f}&nbsp;mm<sup>2</sup>. The banks are placed. Detailed "
                "routing of the top level was started and did not close.</p>")
    if dp == "nc2":
        return (f"<p>NC-2's bank keeps the pitch and is {um(b[1])}&nbsp;µm deep in the current placement script, which gives a die "
                f"outline of {c[0] / 1000:.3f} × {c[1] / 1000:.3f}&nbsp;mm, {c[0] * c[1] / 1e6:.2f}&nbsp;mm<sup>2</sup>. The bank was routed. "
                "The top level was not placed.</p>")
    if dp == "nc3":
        return (f"<p>NC-3's bank holds four four-lane tiles. It is {um(b[0])}&nbsp;µm wide, {b[0] - PITCH:.2f}&nbsp;µm more than the "
                f"pitch, and {um(b[1])}&nbsp;µm deep, so 32 banks span {32 * b[0] / 1000:.2f}&nbsp;mm against a nominal shoreline of "
                f"11.004&nbsp;mm. The planned die is {c[0] / 1000:.3f} × {c[1] / 1000:.3f}&nbsp;mm, {c[0] * c[1] / 1e6:.2f}&nbsp;mm<sup>2</sup>. "
                "The bank did not close routing and the top level was not started.</p>")
    if dp == "nc4":
        return (f"<p>NC-4's lane is itself 340.4&nbsp;µm wide, so a bank of two-lane tiles would be {um(b[0])}&nbsp;µm wide, "
                f"{b[0] / PITCH:.2f} pitches, and {um(b[1])}&nbsp;µm deep. The planned die is {c[0] / 1000:.3f} × {c[1] / 1000:.3f}&nbsp;mm, "
                f"{c[0] * c[1] / 1e6:.2f}&nbsp;mm<sup>2</sup>. Neither the bank nor the top level was started.</p>")
    return ("<p>NC-5 has no plan for 32 pseudo-channels. The chip planned for it has two pseudo-channels and 32 lanes, a 64 GB/s "
            "design, and none of it is built. Its figures at 1 TB/s are roll-up arithmetic.</p>")


CHIP_PLAIN = r"""
<p>The <em>shoreline</em> is the die edge where the bumps of the HBM PHY sit. In the placement scripts each pseudo-channel owns
343.872&nbsp;µm of it, 11.004&nbsp;mm for all 32. A bank that is no wider than its slice can sit directly behind its own pins,
with the HBM signals on its south edge and the host bus on its north edge. Only NC-1 and NC-2 have banks that narrow.</p>
<p>There is no switching between pseudo-channels. A block that arrives for pseudo-channel 7 is compressed in bank 7 and stored
in the DRAM behind pseudo-channel 7. The chip level therefore adds almost no logic of its own.</p>
<p>“1 TB/s” in this work means 1,000 GB/s of uncompressed bytes. The 32 data pins of a pseudo-channel carry 38.4 GB/s at most.
The design target is 31.25 GB/s sustained, and 32 × 31.25 = 1,000.</p>
""" + per_dp(chip_plain_dp)

CHIP_MATH = r"""
<p>A lane that codes \(K\) bytes per clock at \(f\) GHz moves \(K f\) GB/s. With \(N\) controllers per pseudo-channel, the lanes
of each controller must cover \(31.25/N\) GB/s, so the pseudo-channel needs</p>
<div class="eqd">\[ n_\text{lanes} = N \left\lceil \frac{31.25 / N}{K\,f} \right\rceil \]</div>
<p>NC-1 and NC-2 code two bytes per clock, NC-3 to NC-5 one. At 0.70&nbsp;V the lane clock is 2.002&nbsp;GHz and \(N = 1\), which
gives 8 lanes for \(K = 2\) and 16 for \(K = 1\). At 0.50&nbsp;V the clock is 0.595&nbsp;GHz and \(N = 3\). A two-byte lane then
moves 1.19 GB/s, each controller needs 9 lanes, and the pseudo-channel needs 27.</p>
<p>As placed, the 256 lanes of NC-1 at 2.00&nbsp;GHz move \(256 \times 2 \times 2.00 = 1{,}024\) GB/s.</p>
"""

CHIP_LOGIC = r"""
<p>The top level of NC-1 holds the 32 banks in one row, abutted, with a spine 25.92&nbsp;µm deep along the south and north
edges. Its own logic is small. A 5-to-32 decoder steers a configuration write to one bank. One OR tree collects the canary
alerts and another the compaction requests. A buffered clock tree in the south spine runs from the west edge to the middle of
the die, splits in two at each level, and ends at the centre of each bank.</p>
<p>HBM-side pins leave through the south edge and host-side pins through the north edge. Clock, reset and configuration enter
on the west edge.</p>
<p>Global routing of the flat top level ran out of memory at about 69 million routing cells and about 30 GB, so routing guides
were generated directly from the regular structure. Detailed routing then reached 40% of its first iteration with 4,632
violations and was not finished.</p>
"""

CHIP_NOTES = f"""
<p>{MEAS} The NC-1 bank that the chip repeats is placed and routed with no design-rule violations. Outlines and placements come
from the placement scripts and run logs.</p>
<p>{NONE} No top level is routed for any design point. There is no timing, voltage-drop or power result on a routed chip, and
no layout-versus-schematic check at any level.</p>
<p>{MODEL} The outlines of NC-2, NC-3 and NC-4 are what the placement script would produce. Banks abut at their abstract width
of 343.104&nbsp;µm, so the 32 banks of NC-1 span 10.979&nbsp;mm, 25&nbsp;µm less than the nominal shoreline.</p>
<p>{MEAS} The delivered rate is lower than the lanes' combined rate. In RTL simulation of 32 controllers at 1.20&nbsp;GHz, with
a stand-in codec, 4 KB traffic for NC-1 reaches 764 GB/s on reads and 570 GB/s on writes, because one controller handles one
transaction at a time. Pass-through reaches 1,192 GB/s. The 1,024 GB/s sometimes given for compressed traffic is the
lanes' combined rate from a formula, not a simulation result.</p>
"""


# ================================================================ bank
BLOCK_WORDS = {
    "pc_hbm3e_ctrl_cap_bw": ("Controller", "placed and routed macro"),
    "sram_mtc_9kb_6t": ("Translation-cache memory", "area model"),
    "sram_beatbuf_8kb_6t": ("Beat-buffer memory", "area model"),
    "blk_avfs_canary_500": ("Delay canary", "placeholder outline"),
}
BANK_KEY = {"pc_hbm3e_ctrl_cap_bw": "ctrl", "sram_mtc_9kb_6t": "mtc", "sram_beatbuf_8kb_6t": "buf", "blk_avfs_canary_500": "canary"}


def pct(x):
    return f"{x:.2f}" if x < 1 else f"{x:.1f}"


def bank_blocks(dp):
    """[(type, n, w, h, um2, pct)] from the placement record, lanes or tiles first."""
    L = lay(dp, "bank")
    if not L.get("instances"):
        return [], 0.0
    W, H = L["outline_um"]
    seen = {}
    for i in L["instances"]:
        r = seen.setdefault(i["type"], [0, i["w"], i["h"], 0.0])
        r[0] += 1
        r[3] += i["w"] * i["h"]
    out = [(t, r[0], r[1], r[2], r[3], 100 * r[3] / (W * H)) for t, r in seen.items()]
    out.sort(key=lambda r: (r[0] in BLOCK_WORDS, -r[4]))
    return out, W * H


BANK_STATE = {
    "nc1": "Placed and routed with no design-rule violations. No layout-versus-schematic check was run.",
    "nc2": "Routed with no design-rule violations before the clock repair. The repaired bank was routed again and fails simulation "
           "with back-annotated timing at every corner tried.",
    "nc3": "Placed. Detailed routing of the bank did not close.",
    "nc4": "The bank was not started. As planned it would be 732.672 µm wide, 2.13 times the pseudo-channel pitch.",
    "nc5": "The bank was not started. It needs a two-lane tile, and the tile needs a lane that closes routing.",
}


def bank_table(dp):
    blocks, total = bank_blocks(dp)
    if not blocks:
        return f'<div class="notin"><strong>No bank placement exists for {NAME[dp]}.</strong> {BANK_STATE[dp]}</div>'
    rows, used = "", 0.0
    for t, n, w, h, a, p in blocks:
        if t in BLOCK_WORDS:
            name, kind = BLOCK_WORDS[t]
        else:
            name = "Four-lane tile" if "quad" in t else "Codec lane"
            kind = "placed and routed block"
        used += a
        rows += (f'<tr><th>{name}</th>{td(n)}{td(f"{um(w)} × {um(h)}")}{td(f"{a:,.0f}")}{td(pct(p) + "%")}{td(kind, n=False)}</tr>')
    rest = total - used
    rows += (f'<tr><th>Channels, clock spine, bank glue, margins</th>{td("–")}{td("–")}{td(f"{rest:,.0f}")}{td(pct(100 * rest / total) + "%")}'
             f'{td("what the blocks above leave", n=False)}</tr>')
    b = outline(dp, "bank")
    rows += (f'<tr class="base"><th>Bank outline</th>{td("1")}{td(f"{um(b[0])} × {um(b[1])}")}{td(f"{total:,.0f}")}{td("100%")}'
             f'{td(pill("bank", dp), n=False)}</tr>')
    head = (th("Block", n=False) + th("Count") + th("Footprint", "µm") + th("Area", "µm<sup>2</sup>") + th("Share of bank") + th("What it is", n=False))
    return table(head, rows) + f'<p class="prov">{BANK_STATE[dp]}</p>'


BP = R["bank_power_nc1"]


def bank_power_split():
    """Per pseudo-channel, 4 KB blocks, CPU traces. Glue and controller are separated with the per-cycle energies of the same run."""
    out = {}
    pc = BP["per_channel_4kb_cpu_trace"]
    for v, key, lanes_mw, total in (("070", "070", pc["070"]["lanes_mw"], pc["070"]["total_mw"]),
                                    ("050", "050_as_placed", 8 * pc["050_as_placed"]["lane_mw"], None)):
        g = [r for r in BP["glue_vs_controller_pj_per_cycle"][v]["rows"] if r["mode"] == "blocks_4kb"][0]
        gc = pc[key]["glue_and_controller_mw"]
        ctrl = gc * g["controller"] / g["total"]
        glue = gc - ctrl
        sram = pc[key]["sram_assumed_mw"]
        total = total or lanes_mw + gc + sram
        out[v] = {"lanes": lanes_mw, "ctrl": ctrl, "glue": glue, "sram": sram, "total": total}
    return out


BANK_POWER = bank_power_split()
assert abs(BANK_POWER["050"]["total"] * 32 / 1000 - BP["per_channel_4kb_cpu_trace"]["050_as_placed"]["w_32_channels"]) < 0.01


def bank_power_table():
    rows = ""
    for v, clk, what in (("070", "2.00 GHz lanes, 1.20 GHz controller", "8 lanes, 32.0 GB/s"),
                         ("050", "0.595 GHz lanes, 0.342 GHz controller", "8 lanes as placed, 9.5 GB/s")):
        s = BANK_POWER[v]
        cells = "".join(td(n2(s[k]), small=pct(100 * s[k] / s["total"]) + "%") for k in ("lanes", "glue", "ctrl", "sram"))
        rows += f'<tr data-vrow="{v}"><th>{VNAMES[v]}<small>{clk}</small></th>{td(what, n=False)}{cells}{td(n1(s["total"]))}</tr>'
    head = (th("Supply", n=False) + th("Bank as simulated", n=False) + th("Lanes", "mW") + th("Bank glue", "mW") + th("Controller", "mW")
            + th("Both memories", "mW, assumed") + th("Bank total", "mW"))
    return table(head, rows)


BANK_EXTRA = (
    '<p class="hint"><b>At <span data-vname></span></b> the 1 TB/s roll-up for <span data-dpname></span> assumes '
    '<span data-fill="bank.lanes.{dp}.{v}"></span> lanes and <span data-fill="bank.n.{v}"></span> per pseudo-channel. The drawing shows '
    'the arrangement for 0.70&nbsp;V. Arrangements for lower voltages exist as arithmetic only.</p>'
    + fig("What the bank is made of",
          "Footprints from the placement data. A share is a footprint divided by the bank outline; the Area % annotation on the "
          "drawing shows the same shares.", per_dp(bank_table))
    + fig("Where the power goes",
          "Power of one bank while it compresses 4 KB blocks from CPU memory traces.",
          '<div class="variant" data-dp="nc1">' + bank_power_table()
          + '<p class="prov">Stimulus-based power on placed and routed NC-1 netlists with timing annotation. Bank glue and controller were '
            'simulated at 0.40 GHz at 0.70 V and scaled to 1.20 GHz. Memory power is an assumed constant.</p></div>'
          + '<div class="variant" data-dp="nc2 nc3 nc4 nc5"><div class="notin"><strong>No power by block exists for this design point.</strong> '
            'Stimulus-based power was run on NC-1 only. The Power % annotation therefore reads n/a here.</div></div>'))


def bank_plain_dp(dp):
    if dp in ("nc1", "nc2"):
        return (f"<p>A lane of {NAME[dp]} codes two bytes per clock, and eight lanes carry the pseudo-channel at 0.70&nbsp;V. They are "
                "placed in one column above the controller.</p>")
    if dp == "nc3":
        return ("<p>A lane of NC-3 codes one byte per clock, so sixteen are needed at 0.70&nbsp;V. They are grouped into four "
                "four-lane tiles, each with its own clock tree.</p>")
    if dp == "nc4":
        return ("<p>A lane of NC-4 codes one byte per clock, so sixteen are needed at 0.70&nbsp;V, planned as eight two-lane tiles. "
                "One such tile is placed and routed; the bank was not started.</p>")
    return ("<p>A lane of NC-5 codes one byte per clock. The plan is sixteen lanes in eight two-lane tiles. The lane has not closed "
            "routing, so neither tile nor bank exists.</p>")


BANK_PLAIN = r"""
<p>The host sees an ordinary memory port. It sends an address and 32-byte beats and gets beats back. Behind that port the bank
stores each block in fewer bursts than it arrived in. Three kinds of block do the work.</p>
<ul>
<li>The <b>controller</b> decides for every request whether to compress, finds where the block lives in the DRAM, and moves
beats between the host, the lanes and the HBM pins.</li>
<li>The <b>lanes</b> are the codec. Each lane takes one block at a time and turns it into a shorter bit stream, or back. A lane
is slow compared with the pins, so several work side by side on different blocks.</li>
<li>Two small <b>memories</b> serve the controller. The translation cache remembers where recently used blocks are stored. The
beat buffer holds a block while its compressed size is still unknown.</li>
</ul>
<p>A fourth block, the delay canary, stands in for a circuit that would report how fast this corner of the die is. No such
circuit was designed.</p>
<p>On a write, raw beats go from the host through the controller to a lane, and the compressed beats come back and go out to the
HBM. A read runs the other way. In pass-through, beats cross a multiplexer in the controller and the lanes stay idle.</p>
""" + per_dp(bank_plain_dp)

BANK_MATH = r"""
<p>The bank is sized by a rate balance. With \(n\) lanes of \(K\) bytes per clock at \(f_\text{lane}\),</p>
<div class="eqd">\[ n\,K\,f_\text{lane} \ \ge\ 31.25\ \text{GB/s} \]</div>
<p>For NC-1 at 0.70&nbsp;V this is \(8 \times 2 \times 2.00 = 32.0\) GB/s. The controller moves one 32-byte beat per cycle, which
at 1.20&nbsp;GHz is 38.4 GB/s, the peak rate of the pins.</p>
<p>The area annotation on each block is its footprint divided by the bank outline. The power annotation is its power divided
by the power of the whole bank in the same simulation.</p>
"""

BANK_LOGIC = r"""
<p>Between the controller and the lanes sits a small arbiter of about 250 cells with 34 flip-flops. The controller hands it one
block and a lane number. The arbiter passes the raw beats to that lane and returns the lane's compressed beats and their count.</p>
<p>The first routed bank had no arbiter. Its wrapper tied the controller's “codec done” input to the controller's own “input
valid” output and fixed the compressed length at 67 bursts. In gate-level simulation of that netlist every compressed write
stalled, and every 512 B block was stored raw because 67 exceeds the limit of 15. The arbiter is the repair. It was checked on
NC-1 and NC-2, where a 4 KB write then completes with 67 and 63 bursts.</p>
<p>The same bank had no clock tree above the lanes, and the clock reached the farthest lane 4.71&nbsp;ns late. A clock tree,
repeaters and hold buffers brought the skew to 531.5&nbsp;ps and made the bank 69&nbsp;µm deeper. Of the bank's own 11,792
cells, 8,601 are repeaters, 2,917 are hold buffers and 19 are clock buffers.</p>
"""

BANK_CIRCUIT = r"""
<p>In the NC-1 bank the south row holds, from west to east, the translation-cache memory, the controller and the beat buffer,
with the canary above the beat buffer. Eight lanes are stacked above at a pitch of 216&nbsp;µm. Each lane has its pins on its
west edge, facing a corridor 17.28&nbsp;µm wide. The bank's own cells sit in the channel above the south row and in the
channels between lanes.</p>
<p>HBM pins are on the south edge and host pins on the north edge. A pass-through beat therefore crosses the whole bank,
about 1.25&nbsp;ns through repeaters over 2.0&nbsp;mm.</p>
<p>Simulation of the routed bank with back-annotated timing, lanes replaced by stubs, passes at 0.50&nbsp;V and 0.342&nbsp;GHz and
at 0.70&nbsp;V and 0.40&nbsp;GHz. In those runs the models of the host and of the memory take their clock from inside the bank,
where it arrives about 1.27&nbsp;ns after the clock pin. With the stimulus timed from the clock pin the same netlist deadlocks at
both voltages. At 0.70&nbsp;V and 1.20&nbsp;GHz it passes 1 of 5 subtests: pass-through returns no data, the first 512 B write
deadlocks, and 15 hold violations follow on the read path of the beat buffer. It also fails the hold check at the fast corner.
The routed bank therefore has no passing timing simulation at the interface rate at 0.70&nbsp;V, and none at any rate with a
test bench timed from its own pins.</p>
"""

BANK_NOTES = f"""
<p>{MEAS} <b>Area %.</b> Footprint over bank outline, from the placement data. Controller, lanes and tiles are placed and
routed blocks. The two memories and the canary have assumed sizes.</p>
<p>{MEAS} <b>Power %.</b> NC-1 only, at 0.70&nbsp;V and 0.50&nbsp;V, from stimulus-based power on routed netlists while compressing
4 KB blocks from CPU traces. The split between bank glue and controller uses the per-cycle energies of the same run. The
memories have only an assumed constant (0.43% of the bank at 0.70&nbsp;V), so they show n/a.</p>
<p>{MODEL} At 0.50&nbsp;V the shares are for the eight-lane bank as placed. The 1 TB/s roll-up at 0.50&nbsp;V uses 27 lanes per
pseudo-channel with one controller, and there the lanes take 99.3%.</p>
<p>{MODEL} <b>Latency.</b> On the lanes, the modelled time to decode one 512 B block at the selected voltage. On the controller,
the one cycle that pass-through adds. No latency was derived for the memories or the glue.</p>
<p>{NONE} The canary is an outline with no circuit behind it. NC-2 to NC-5 have no power by block at any voltage.</p>
"""


# ================================================================ tile
def tile_plain_dp(dp):
    if dp in ("nc1", "nc2"):
        return f"<p>{NAME[dp]} has no tile level. Its eight lanes are placed directly in the bank.</p>"
    if dp == "nc3":
        return ("<p>NC-3 uses a four-lane tile of 336.96 × 2,298.24&nbsp;µm, with the lanes stacked at a pitch of 570.24&nbsp;µm. "
                "Four tiles make a bank.</p>")
    if dp == "nc4":
        return ("<p>NC-4 uses a two-lane tile of 708.48 × 2,246.4&nbsp;µm. A four-lane version of 708.48 × 4,492.8&nbsp;µm was "
                "abandoned when routing it needed more than the 15 GiB of memory available to the router.</p>")
    return "<p>NC-5 would use a two-lane tile. It was not built, because its lane has not closed routing.</p>"


TILE_PLAIN = r"""
<p>The larger design points need sixteen lanes per pseudo-channel at 0.70&nbsp;V, and each lane is itself a large block.
Placing sixteen of them flat in a bank, with their clock and their pins, is slow to route and hard to time. A tile is an
intermediate step. A few lanes are placed and routed together once, and the bank then places tiles.</p>
<p>The tile adds no function. Every lane keeps its own data pins, which are carried straight out to the tile edge. What the
tile adds is one clock entry and a buffered tree that reaches every lane at nearly the same time.</p>
""" + per_dp(tile_plain_dp)

TILE_LOGIC = r"""
<p>The netlist of the four-lane tile is four lanes and 62 standard cells. Twenty of the cells are clock buffers. Four form a
trunk that enters at the middle of the west edge, and each lane has four branch buffers. The two-lane tile has no cells of its
own.</p>
<p>All 136 pins of the four-lane tile stayed where they were when the clock tree was added. The repaired tile could therefore
replace the old one in the bank floorplan without any change to the bank.</p>
"""

TILE_CIRCUIT = r"""
<p>Before the repair the four-lane tile's clock was one unbuffered wire. Its delay to the farthest lane was 5,680.9&nbsp;ps, and
the lanes saw the clock up to 5,628.7&nbsp;ps apart, more than eleven periods of a 2.00&nbsp;GHz clock. With the tree the wire
delay is 15.71&nbsp;ps and the skew between lanes 82.0&nbsp;ps.</p>
<p>The NC-4 lane inside the two-lane tile passes simulation with back-annotated timing at 1.20&nbsp;GHz only. One repeater hop
of 275&nbsp;ps exceeds the 250&nbsp;ps half-period of a 2.00&nbsp;GHz clock.</p>
"""

TILE_NOTES = f"""
<p>{MEAS} The four-lane tile of NC-3 and the two-lane tile of NC-4 are placed and routed with no design-rule violations. Clock
delays are from extracted parasitics of the routed tile.</p>
<p>{MODEL} The lanes inside these tiles are structural chains of the hardened macros, built to exercise placement and
routing. They are not the bit-exact codec datapath, so timing simulation of a tile covers its glue cells and its clock.</p>
<p>{NONE} The positions of the two lanes inside the NC-4 tile were not recorded, so its Layout tab shows the outline only. The
NC-5 tile does not exist.</p>
"""


def tile_facts():
    out = {"outline": {}, "lanes": {}, "share": {}, "state": {}}
    for dp in DPS:
        o = outline(dp, "tile")
        out["outline"][dp] = f"{um(o[0])} × {um(o[1])} µm" if o else None
        out["lanes"][dp] = {"nc3": "4, stacked", "nc4": "2"}.get(dp)
        sh = area_shares(dp, "tile")
        lane = [v for k, v in sh.items() if k != "_outline"]
        out["share"][dp] = f"{lane[0]['pct']}%" if lane else None
        out["state"][dp] = STATE[("tile", dp)][1] if ("tile", dp) in STATE else "no tile level; the lanes are placed in the bank"
    return out


# ================================================================ controller
RTL = {dp: P[dp]["controller_rtl_sim_1p2ghz"] for dp in DPS}


def ctrl_rtl_table():
    rows = ""
    for dp in DPS:
        r = RTL[dp]
        rows += (f'<tr data-dp="{dp}"><th>{NAME[dp]}</th>{td(r["bursts_4kb"])}{td(r["rd_4kb_cycles"])}{td(r["wr_4kb_cycles"])}'
                 f'{td(n1(r["rd_4kb_gb_s"]))}{td(n1(r["wr_4kb_gb_s"]))}'
                 f'{td(r["bursts_512b"])}{td(r["rd_512b_cycles"])}{td(r["wr_512b_cycles"])}</tr>')
    rows += ('<tr class="base"><th>Pass-through</th><td class="n">128</td><td class="n" colspan="2">132 per transaction</td>'
             '<td class="n" colspan="2">1,191.6 either way</td><td class="n">–</td><td class="n">–</td><td class="n">–</td></tr>')
    head = (th("Design point", n=False) + th("4 KB block", "bursts") + th("4 KB read", "cycles") + th("4 KB write", "cycles")
            + th("Read rate", "GB/s") + th("Write rate", "GB/s") + th("512 B block", "bursts")
            + th("512 B read", "cycles") + th("512 B write", "cycles"))
    return table(head, rows)


MODE_WORDS = {"idle": "Idle", "passthrough": "Pass-through", "blocks_4kb": "4 KB blocks", "blocks_512b": "512 B blocks", "all_modes": "All modes mixed"}


def ctrl_power_table(v):
    S = C["stimulus_power_by_mode"]
    rows = ""
    for r in S[v]["rows"]:
        bit = f'{r["pj_per_host_bit"]:.4f}' if r["pj_per_host_bit"] else "–"
        rows += (f'<tr><th>{MODE_WORDS[r["mode"]]}</th>{td(n3(r["mw"]))}{td(n2(r["pj_per_cycle"]))}{td(n2(r["clock_pj"]))}'
                 f'{td(n2(r["leak_pj"]))}{td(bit)}</tr>')
    est = S["vectorless_same_netlist_pj_per_cycle"][v]
    blank = td("–")
    rows += f'<tr class="base"><th>Estimate without stimulus</th>{blank}{td(n2(est))}{blank * 3}</tr>'
    clk = f'{S[v]["clock_ghz"]:.3f}'.rstrip("0")
    head = (th(f"Traffic at {VNAMES[v]} and {clk if len(clk) > 3 else clk + '0'} GHz", n=False) + th("Power", "mW") + th("Energy", "pJ per cycle")
            + th("of which clock", "pJ") + th("of which leakage", "pJ") + th("Per host bit", "pJ, test window"))
    return table(head, rows)


def ctrl_speed_table():
    rows = ""
    for v in VOLTS:
        nom, mc, clk = PV["ctrl_fmax_nominal_ghz"][v], PV["ctrl_fmax_monte_carlo_ghz"][v], PV["ctrl_clock_ghz"][v]
        kind = "static timing, routed parasitics" if v == "070" else "projected from delay ratios"
        rows += (f'<tr data-vrow="{v}"><th>{VNAMES[v]}</th>{td(f"{nom:.3f}", small=kind)}{td(f"{mc:.3f}")}{td(f"{clk:.3f}")}'
                 f'{td(f"{1 / clk:.2f}")}{td(PV["n_subcontrollers"][v])}</tr>')
    head = (th("Supply", n=False) + th("Fmax, typical", "GHz") + th("After Monte Carlo derating", "GHz, 4.8σ") + th("Clock used", "GHz")
            + th("One cycle", "ns") + th("Controllers", "per pseudo-channel"))
    return table(head, rows)


CTRL_EXTRA = (
    fig("Cycles and rates in RTL simulation",
        "Thirty-two controllers at 1.20 GHz in two-state RTL simulation; rates are totals over the 32 pseudo-channels. The codec "
        "is a stand-in that returns a fixed number of bursts per block for each design point, and codec and memory answer with "
        "no delay, so these are the controller's own beat-moving costs.", ctrl_rtl_table())
    + fig("Speed at each static operating point",
          "Only the 0.70 V figure in the first column is a timing result on the routed macro. The derated column was computed on the "
          "netlist before the reset repair described under Logic.", ctrl_speed_table())
    + fig("Energy per cycle by kind of traffic",
          "Stimulus-based power on the routed controller netlist with timing annotation, at the two operating points that were "
          "simulated. The clock network is not gated and takes most of the energy in every mode. The per-bit column divides by the "
          "host bits moved in the test window, idle cycles included.", ctrl_power_table("070") + ctrl_power_table("050")))

CTRL_PLAIN = r"""
<p>A memory interface promises that address A holds exactly one block of a fixed size. Compression breaks that promise. The
same 4 KB block may need 3 bursts today and 90 after the next write. Something has to remember where each block went and how
long it is, find room for a block that grew, and do both without the host noticing.</p>
<p>The controller does this with four parts. A table holds one entry per block, giving its place and its length in bursts. A
small cache of that table lets most requests proceed without an extra memory access. An allocator hands out space in the DRAM.
A buffer holds a block while the codec works on it. In front of all four, a mode resolver decides for each request whether the
block is compressed at all.</p>
<p>The strips under the drawing give the order of events. A write looks up the block, takes the raw beats in, waits for the
lane, allocates space, updates the table and sends the compressed beats to the HBM. A read looks up the block, fetches its
compressed beats, passes them through a lane and returns raw beats. A pass-through request skips all of that.</p>
"""

CTRL_MATH = r"""
<p>In RTL simulation with an ideal codec and memory, every transaction that was measured fits</p>
<div class="eqd">\[ \begin{aligned} T_\text{read} &= B_\text{raw} + B_\text{comp} + 11 \\ T_\text{write} &= B_\text{raw} + 2\,B_\text{comp} + 14 \end{aligned} \]</div>
<p>Both are in controller cycles. \(B_\text{raw}\) is 128 bursts for a 4 KB block and 16 for a 512 B block, and
\(B_\text{comp}\) is the compressed length in bursts. Every beat crosses the controller in one cycle. A write moves the
compressed beats twice, once from the lane into the buffer and once out to the HBM.</p>
<p>With the 67 bursts used for NC-1, a 4 KB read takes 206 cycles and a write 276, which is 171.7 and 230.0&nbsp;ns at
1.20&nbsp;GHz. Over 32 pseudo-channels the rate is \(32 \times 4096\ \text{B} \times f / T\), which gives 763.5 GB/s for reads
and 569.9 GB/s for writes.</p>
<p>A pass-through transaction of 128 beats takes 132 cycles, which gives 1,191.6 GB/s.</p>
"""

CTRL_LOGIC = r"""
<p>The controller is one finite-state machine with 21 states. It handles one transaction at a time and accepts a new request
only in its idle state.</p>
<p>The routed macro contains standard cells only. They implement an eight-entry region table, the mode resolver, the address
arithmetic, the comparators and replacement bits of the cache, the slab allocator with its dead-burst counter, the buffer
control, a one-entry skid register on the HBM write path, a 256-bit pass-through multiplexer, the pointers that pick a lane
and a stream, a filter for the canary's delay code, and statistics counters. The two memories are separate blocks beside it.</p>
<p>The macro has 2,002 flip-flops. The synthesis tool's flip-flop mapping swapped the reset and set pins on all of them, so
that 1,982 flip-flops meant to reset to 0 came up at 1 and 20 came up the other way. A reset audit in gate-level simulation
found it. The netlist was repaired after mapping and the macro was placed and routed again in the same outline.</p>
<p>An earlier, smaller controller compressed blocks in place and saved pin time only. This one adds the table, the allocator
and pass-through, at a cost of 0.227&nbsp;mm<sup>2</sup> and 0.020&nbsp;pJ/bit over 32 pseudo-channels, and replaced it.</p>
"""

CTRL_CIRCUIT = r"""
<p>The macro is 155.52 × 69.12&nbsp;µm, 10,749.5&nbsp;µm<sup>2</sup>, placed and routed
with no design-rule violations. Synthesis gave 14,975 cells. After placement, buffering and hold repair the routed netlist
has 33,735, of which 2,014 are tie cells, and 344.9&nbsp;mm of wire.</p>
<p>On extracted parasitics at 0.70&nbsp;V and the typical corner it reaches 1.415&nbsp;GHz with the lowest-threshold cells
(SLVT), and 1.208 and 0.933&nbsp;GHz with the two higher-threshold flavours (LVT, RVT). Static-timing leakage is 579, 57 and
6&nbsp;µW for the same three.</p>
<p>The outline grew once. The first version of 142.56 × 62.64&nbsp;µm could not be routed after the 256-bit pass-through buses
were added.</p>
<p>Stimulus-based power on the routed netlist gives 3.3 to 4.2&nbsp;pJ per cycle at 0.70&nbsp;V and 1.20&nbsp;GHz, of which the
clock network takes 2.8&nbsp;pJ. Two estimates without stimulus gave 15.8 and 17.4&nbsp;pJ per cycle, 4.1 to 4.8 times the
measured figures. Per host bit the controller costs 0.014&nbsp;pJ in pass-through at the full pin rate, 0.028&nbsp;pJ for 4 KB
blocks and 0.045&nbsp;pJ for 512 B blocks.</p>
"""

CTRL_NOTES = f"""
<p>{MEAS} Area, cell counts and the 0.70&nbsp;V frequency come from the placed and routed macro. Gate-level simulation with
back-annotated timing passes at 0.70&nbsp;V at 1.20 and 1.415&nbsp;GHz and fails at 1.85&nbsp;GHz. It passes at 0.50&nbsp;V and
0.342&nbsp;GHz. Hold passes at the fast corner and fails on one flip-flop when 30&nbsp;ps of skew is added. The pass at
1.415&nbsp;GHz is the third run at that clock: two earlier runs, with other hand-set launch and reset offsets in the test
bench, passed 1 of 8 subtests.</p>
<p>{MODEL} Frequencies below 0.70&nbsp;V are delay-ratio projections. After Monte Carlo derating at 4.8σ the 0.70&nbsp;V figure
is 1.151&nbsp;GHz, which is below the 1.20&nbsp;GHz the controller is clocked at.</p>
<p>{MEAS} Cycle counts and rates are from two-state RTL simulation with a stand-in codec and carry no timing. The rate of
1,024 GB/s sometimes given for 4 KB traffic is a formula. The simulated rates are the ones in the table.</p>
<p>{NONE} No area or power breakdown of the macro by sub-block exists, so the blocks in the drawing carry no percentages.
The memories beside the macro are area models and the canary is a placeholder.</p>
"""


# ================================================================ block translation table
BTT_PLAIN = r"""
<p>The host addresses memory in blocks of a fixed size. After compression each block has its own length, so it can no longer
be found by multiplying its number by the block size. The translation table replaces that multiplication. It holds one 32-bit
<em>descriptor</em> per block, which names the slab the block is in, the burst where it starts, and the number of 32-byte
bursts it occupies.</p>
<p>The table is stored in the DRAM itself, in a region reserved for it, eight descriptors to a burst. One burst of table
therefore covers 32 KB of host memory in 4 KB mode and 4 KB in 512 B mode.</p>
<p>A worked example in 512 B mode. The host reads block 2,643. The low three bits, 011, select slot 3. The remaining bits give
table line 330. The controller obtains line 330, takes the descriptor in slot 3, and might read slab 41, offset 1,200, length 9.
The block is then the 9 bursts, 288 bytes, that start at burst 1,200 of slab 41.</p>
<p>The same address in 4 KB mode is first divided by eight, because one 4 KB block spans eight 512 B addresses. Block 330 uses
slot 2 of table line 41.</p>
"""

BTT_MATH = r"""
<div class="eqd">\[ \text{descriptor} = \{\ \text{slab}[13{:}0],\ \ \text{offset}[10{:}0],\ \ \text{length}[6{:}0]\ \} \]</div>
<ul>
<li>14 bits of slab number address \(2^{14} = 16{,}384\) slabs of 64 KB, 1 GB per pseudo-channel.</li>
<li>11 bits of offset address \(2^{11} = 2{,}048\) bursts, which is 64 KB in 32-byte bursts.</li>
<li>7 bits of length: 0 means no block is stored, 1 to 126 is the compressed length in bursts, 127 means stored raw.</li>
</ul>
<p>The table costs one 4-byte descriptor per block. That is \(4/4096 = 0.098\%\) of capacity in 4 KB mode, 1.0 MB per
pseudo-channel, and \(4/512 = 0.781\%\) in 512 B mode, 8.0 MB.</p>
<p>A 4 KB block is 128 bursts raw and is stored compressed only if it needs at most 126. A 512 B block is 16 bursts raw and at
most 15 compressed.</p>
"""

BTT_LOGIC = r"""
<p>The address arithmetic is wiring and one adder.</p>
<ol class="steps">
<li>In 4 KB mode the 21-bit address is shifted right by three to give the block number. In 512 B mode it is the block number.</li>
<li>The low three bits of the block number are the slot. The other 18 bits are the line number.</li>
<li>The line's address in the DRAM is the table base plus the line number, with the mode bit placed above it. The two modes
therefore use separate halves of the table region.</li>
<li>The line is requested from the translation cache. Only a miss reads it from the DRAM, with one access of one burst.</li>
<li>The descriptor in the selected slot gives the HBM command: slab and offset form the address, and the length is the burst count.</li>
</ol>
<p>A write changes the descriptor in the cached line and marks the line dirty. The line goes back to the DRAM only when the
cache evicts it.</p>
"""

BTT_NOTES = f"""
<p>{MEAS} Field positions, widths and the address arithmetic are those of the controller RTL, which was simulated at RTL and
at gate level. The table has no hardware of its own: it is data in the DRAM, and its logic is part of the controller macro.</p>
<p>{MODEL} In the capacity simulation the table takes 0.3% of the stored bytes for NC-1 and 0.7% for NC-5 in 4 KB mode, and
2.0% to 3.6% in 512 B mode. A table read on a cache miss is charged one HBM access, taken as 35.0&nbsp;ns.</p>
<p>{NONE} The design has no path that writes modified table lines back other than eviction, and so no answer yet for
loss of power.</p>
"""


# ================================================================ metadata translation cache
TC = R["translation_cache_sim"]


def mtc_tables():
    rows = ""
    for r in TC["replay_32_channels"]:
        built = " (as built)" if r["cache_kb_per_channel"] == 8 else ""
        reach = r["reach_mb_4kb_mode"]
        rows += (f'<tr><th>{r["cache_kb_per_channel"]} KB{built}</th>{td(f"{reach} MB")}'
                 f'{td(n2(r["hit_4kb_avg"]) + "%", small="worst " + str(r["hit_4kb_worst"]) + "%")}'
                 f'{td(f"{reach // 8} MB")}'
                 f'{td(n2(r["hit_512b_avg"]) + "%", small="worst " + str(r["hit_512b_worst"]) + "%")}</tr>')
    a = table(th("Cache per pseudo-channel", n=False) + th("Reach, 4 KB mode", "32 pseudo-channels") + th("Hit rate, 4 KB mode", "20-workload mean")
              + th("Reach, 512 B mode", "32 pseudo-channels") + th("Hit rate, 512 B mode", "20-workload mean"), rows)
    rows = ""
    for r in TC["proportional"]:
        rows += (f'<tr><th>{r["coverage_pct"]}%</th>{td(n2(r["hit_4kb_avg"]) + "%", small="worst " + str(r["hit_4kb_worst"]) + "%")}'
                 f'{td(n2(r["table_traffic_pct_4kb"]) + "%")}{td("+" + n2(r["added_ns_4kb"]) + " ns")}'
                 f'{td(n2(r["hit_512b_avg"]) + "%", small="worst " + str(r["hit_512b_worst"]) + "%")}'
                 f'{td(n2(r["table_traffic_pct_512b"]) + "%")}{td("+" + n2(r["added_ns_512b"]) + " ns")}</tr>')
    b = table(th("Cache reach", "share of the working set", n=False) + th("Hit rate, 4 KB mode") + th("Table traffic", "share of pin bytes")
              + th("Mean added time") + th("Hit rate, 512 B mode") + th("Table traffic", "share of pin bytes") + th("Mean added time"), rows)
    return (fig("Hit rate in the 32-pseudo-channel replay",
                "Trace replay over 32 pseudo-channels. The working sets of these traces are 274 to 787 MB, so the cache as built "
                "reaches 59% of the mean working set in 4 KB mode. “Worst” is the lowest of 21 workloads.", a)
            + fig("Hit rate when the working set is far larger than the reach",
                  "The same study with the cache sized as a fraction of each trace's table. The rows at 0.5% and 1% correspond to a "
                  "stack-sized working set. The traffic and time columns are analytic estimates.", b))


MTC_PLAIN = r"""
<p>Every compressed read or write needs the block's descriptor first. Fetching it from the DRAM each time would add a full
memory access to every request and would spend pin time on traffic the host never asked for. Programs return to nearby blocks
again and again, so a small cache of table lines answers most lookups locally.</p>
<p>The cache holds 256 table lines. A line covers eight neighbouring blocks, so the cache reaches 8 MB of host memory per
pseudo-channel in 4 KB mode and 1 MB in 512 B mode. On a hit the descriptor is ready after a few controller cycles. On a miss
the controller reads the line from the DRAM with one extra access of one burst, puts it in the cache, and carries on.</p>
<p>The cache is four-way set-associative. The line number picks one of 64 sets, and the line may sit in any of the four
entries, called ways, of that set. Line 330, for example, goes to set 10, since 330 = 5 × 64 + 10, and is recognised there by
its tag, 5.</p>
"""

MTC_MATH = r"""
<div class="eqd">\[ \text{set} = \text{line}[5{:}0], \qquad \text{tag} = \text{line}[17{:}6] \]</div>
<div class="eqd">\[ \text{hit} = \bigvee_{w=0}^{3}\ v_w \wedge (\text{tag}_w = \text{tag}) \wedge (\text{mode}_w = \text{mode}) \]</div>
<p>\(v_w\) is the valid bit of way \(w\). The mode bit is compared as well, because the 4 KB and 512 B tables are separate.</p>
<p>The reach is 256 lines × 8 blocks × the block size: 8 MB per pseudo-channel in 4 KB mode and 256 MB over 32
pseudo-channels; 1 MB and 32 MB in 512 B mode.</p>
<p>With hit rate \(h\), a lookup costs on average \(t_\text{hit} + (1 - h)\,t_\text{DRAM}\), where the latency model takes
\(t_\text{DRAM} = 35.0\) ns.</p>
"""

MTC_LOGIC = r"""
<p>Two arrays are read one after the other. The tag array has 64 words of 72 bits, one word per set, each with four entries
of 18 bits: valid, dirty, mode and a 15-bit tag. The data array has 256 words of 256 bits, one table line per word, addressed
by set and way.</p>
<ol class="steps">
<li>The set index reads one tag word.</li>
<li>Four comparators check the four tags against the request. Each result is gated by its valid bit.</li>
<li>On a hit, the number of the matching way and the set index address the data array.</li>
<li>The 256-bit line is captured and the slot bits select one 32-bit descriptor from it.</li>
</ol>
<p>Counted by states of the controller, the HBM command leaves about six cycles after the request is accepted. The latency
models assume two cycles or one. No measurement isolates this interval.</p>
<p>On a miss the controller picks a victim: an empty way if there is one, otherwise the way that three replacement bits per
set point to. The three bits form a tree, with one bit choosing between the two pairs of ways and one bit inside each pair,
and each access turns the bits on its path away from the way just used. If the victim line was modified it is first written
back to the DRAM with one access of one burst.</p>
"""

MTC_CIRCUIT = r"""
<p>The comparators, the hit logic and the 192 replacement flip-flops are standard cells inside the controller macro. The two
arrays are a separate memory block.</p>
<p>That memory was not generated by a memory compiler. Its area is a model: 0.036&nbsp;µm<sup>2</sup> per bit for a 6T cell,
multiplied by 1.27 for periphery, which gives 3,417.7&nbsp;µm<sup>2</sup>. It is drawn in the bank as an outline of 75.6 ×
45.36&nbsp;µm. At 0.45&nbsp;V the model switches to an 8T cell at 0.048&nbsp;µm<sup>2</sup> per bit. The memory has no timing
model and its energy is an assumed constant.</p>
<p>The area model is sized for 9.125 KB, 8.0 KB of data plus 1.125 KB of tags. The tag array in the RTL is 64 × 72 bits, which
is 0.5625 KB, so the RTL needs 8.5625 KB.</p>
"""

MTC_NOTES = f"""
<p>{MODEL} Hit rates come from replaying memory traces through a model of this cache. In the main run the cache as built hits
97.41% of lookups in 4 KB mode and 90.43% in 512 B mode, and table traffic is 0.087% of pin bytes.</p>
<p>{MODEL} Those traces have working sets of a few hundred megabytes. When the same study shrinks the cache to 0.5% or 1% of
the working set, which is the situation of a full stack, the hit rate is 80% to 83%.</p>
<p>{MODEL} Splitting one cache among the two, three or six controllers used at lower voltage changes the 4 KB hit rate by at
most 0.51 percentage points at equal total size.</p>
<p>{MEAS} In gate-level simulation of the routed controller for the power run, with ideal codec and memory, a 512 B read takes
33.6 cycles on a hit and 42.0 on a miss, and a 4 KB read 195.6 and 211.2.</p>
<p>{NONE} The polarity of the replacement bits is not documented, so no truth table is given.</p>
"""


# ================================================================ beat buffer
BUF_PLAIN = r"""
<p>The controller cannot know how small a block will become until the lane has finished with it. Some blocks do not shrink at
all, for example encrypted data or media that is already compressed. If the compressed form needs more bursts than the limit,
the block has to be stored raw. By then the host has sent its beats and moved on.</p>
<p>The beat buffer keeps a copy for that case. As raw beats arrive they are passed to the lane and, at the same time, written
into the upper half of the buffer. The lane's compressed beats are written into the lower half as they come out. When the lane
reports the compressed length, the controller sends one half or the other to the HBM.</p>
<p>The buffer holds one block at a time. It is not used in pass-through.</p>
"""

BUF_MATH = r"""
<p>The memory has 256 words of 256 bits, 65,536 bits or 8 KB. A word holds one beat. The address is one bit for the half
followed by a 7-bit beat number, so each half holds 128 beats, which is one 4 KB block.</p>
<div class="eqd">\[ \text{store raw} \iff B_\text{comp} > B_\text{max}, \qquad B_\text{max} = 126\ \text{(4 KB)}\ \ \text{or}\ \ 15\ \text{(512 B)} \]</div>
<p>A 4 KB block is 128 bursts raw, so it is stored compressed only if compression saves at least two bursts. A 512 B block is
16 bursts raw and must save at least one.</p>
"""

BUF_LOGIC = r"""
<ol class="steps">
<li><b>Ingress.</b> Each raw beat from the host goes to the lane and is written to the upper half at its beat number.</li>
<li><b>Codec wait.</b> Compressed beats from the lane are written to the lower half until the lane signals that it is done and
reports how many bursts it produced.</li>
<li><b>Decision.</b> A comparator checks the count against the limit. The lane can also flag the block as not compressible.</li>
<li><b>Drain.</b> The controller reads the chosen half beat by beat and sends it to the HBM through a one-entry skid register.
A raw block gets length code 127 in its descriptor.</li>
</ol>
<p>The controller handles one transaction at a time, so ingress, codec wait and drain of one block finish before the next block
starts. Using the two halves alternately, so that a new block could arrive while the previous
one drains, has been proposed. No state machine for that exists in the RTL.</p>
"""

BUF_CIRCUIT = r"""
<p>The memory is an area model, 0.036&nbsp;µm<sup>2</sup> per bit for a 6T cell times 1.27 for periphery: 2,996.3&nbsp;µm<sup>2</sup>,
drawn in the bank as 69.12 × 43.2&nbsp;µm. With the 8T cell assumed at 0.45&nbsp;V it is 3,995.1&nbsp;µm<sup>2</sup>. No memory
compiler was run, there is no timing model, and the energy per access is an assumed constant.</p>
<p>The control logic, the comparator, the multiplexer and the skid register are standard cells inside the placed and routed
controller.</p>
<p>In simulation of the routed NC-1 bank with back-annotated timing, the compressed modes pass up to 0.90&nbsp;GHz at
0.70&nbsp;V. At 1.20&nbsp;GHz the path from the buffer's read data into the controller violates hold by 4 to 15&nbsp;ps.</p>
"""

BUF_NOTES = f"""
<p>{MEAS} The behaviour is that of the controller RTL, simulated at RTL and at gate level against a behavioural model of the
memory.</p>
<p>{MODEL} The memory itself is an outline with an assumed size and an assumed energy. In the bank it covers about 0.5% of the
area of NC-1.</p>
<p>{NONE} The two-block, alternating use of the buffer is a proposal and is not built.</p>
"""


# ================================================================ slab allocator
CS, AL = R["capacity_sim"], R["allocator_sim"]


def waterfall_table(mode):
    W = CS[mode]

    def cells(r, held=None):
        a, b = held or (xr(r["unseen_raw"]), xr(r["unseen_net"]))
        return (td(xr(r["raw"])) + td(xr(r["after_32b_rounding"])) + td(xr(r["with_table"])) + td(xr(r["net"]))
                + td(str(r["overhead_pct_slab"]) + "%") + td(a) + td(b))

    rows = "".join(f'<tr data-dp="{dp}"><th>{NAME[dp]}</th>{cells(W[dp])}</tr>' for dp in DPS)
    for name, r in W["baselines"].items():
        rows += f'<tr class="base"><th>{name}, software</th>{cells(r, held=("–", "–"))}</tr>'
    head = (th("Compressor", n=False) + th("Raw ratio", "workloads seen") + th("After rounding", "to 32 B bursts") + th("With the table")
            + th("Net capacity", "after slab losses") + th("Slab loss", "over live bytes") + th("Raw ratio", "workloads held out")
            + th("Net capacity", "workloads held out"))
    return table(head, rows)


def threshold_table():
    T4 = AL["threshold_sweep_4kb"]
    rows = ""
    for dp in ("nc1", "nc3", "nc5"):
        cells = "".join(td(f'{r["net_capacity_x"]:.2f}×', small=f'{r["write_amplification_x"]:.3f}× writes') for r in T4[dp])
        rows += f'<tr data-dp="{dp}"><th>{NAME[dp]}</th>{cells}</tr>'
    head = th("Design point", n=False) + "".join(th(f"Compact at {t}% dead", "net capacity") for t in (15, 25, 50, 75))
    return table(head, rows)


def sizeclass_table():
    S, S5 = AL["size_class_32_uniform_64kb_slab"], AL["size_class_16_exact_512b"]
    rows = ""
    for dp in ("nc1", "nc3", "nc5"):
        s = S[dp]
        log = [r for r in AL["threshold_sweep_4kb"][dp] if r["threshold_pct"] == 50][0]["net_capacity_x"]
        loss = f'{s["overhead_pct"]["total"]:.1f}%'
        rows += (f'<tr data-dp="{dp}"><th>{NAME[dp]}</th>{td(xr(log))}{td(xr(s["steady"]))}{td(xr(s["exact_32_channel_footprint"]))}'
                 f'{td(loss)}{td(xr(S5[dp]["steady"]))}{td(xr(S5[dp]["exact_32_channel_footprint"]))}</tr>')
    head = (th("Design point", n=False) + th("As built", "4 KB, compact at 50%") + th("Size classes", "4 KB, steady state")
            + th("Size classes", "4 KB, exact footprint") + th("Size-class loss", "4 KB, steady state") + th("Size classes", "512 B, steady state")
            + th("Size classes", "512 B, exact footprint"))
    return table(head, rows)


SLAB_EXTRA = (
    fig("From compression ratio to net capacity, 4 KB blocks",
        "Capacity simulation with the allocator as built and compaction at 50% dead bursts. Harmonic mean over 20 CPU workloads, "
        "on-chip placement at 0.70 V. Baselines are software compressors on the same pages with the same allocator. Held out "
        "means the whole workload was excluded from training.", waterfall_table("4kb"))
    + fig("The same in 512 B blocks",
          "Rounding to whole bursts costs more when a block is only 16 bursts long, and slab losses cost less.", waterfall_table("512b"))
    + fig("When to compact",
          "Net capacity in 4 KB mode against the share of dead bursts at which a slab is cleaned up, with the extra writes that "
          "the cleaning causes. The RTL raises its request at 50%.", threshold_table())
    + fig("Size classes instead of a log",
          "The alternative that was simulated and is not in the RTL: 32 slot sizes from 4 to 128 bursts. Steady state leaves out "
          "partly filled slabs; exact footprint counts them.", sizeclass_table()))

SLAB_PLAIN = r"""
<p>Compressed blocks have different lengths, and a block's length changes when the host overwrites it. The allocator has to
put each block somewhere and has to cope with the holes that rewrites leave behind.</p>
<p>The DRAM behind a pseudo-channel is cut into <em>slabs</em> of 64 KB, 2,048 bursts each. The RTL keeps one slab open and a
pointer to its first free burst. Three cases cover every write.</p>
<ol class="steps">
<li>The address lies in a region configured for bandwidth only. The block is written at its fixed, directly mapped place. It
uses fewer bursts on the pins and frees no capacity.</li>
<li>The block was stored before and the new version is no longer than the old one. It is written over the old copy. If it
shrank, the bursts left over are counted as dead.</li>
<li>Otherwise the block is appended at the pointer and the pointer moves on. The old copy, if there was one, is counted as dead.
If the block does not fit in what remains of the slab, the allocator opens the next slab.</li>
</ol>
<p>Dead bursts hold nothing useful until the slab is cleaned up. When 1,024 of them have accumulated, half a slab, the
controller raises a compaction request. Moving the live blocks out is left to something outside the controller.</p>
"""

SLAB_MATH = r"""
<p>Net capacity is what remains of the compression ratio after three losses:</p>
<div class="eqd">\[ \text{net} = \frac{\text{host bytes}}{\text{bursts used} \times 32\ \text{B} + \text{table} + \text{dead and unused slab space}} \]</div>
<p>For NC-1 on 4 KB blocks the ratio of 2.25× falls to 2.23× after rounding each block up to whole bursts, stays at 2.23× with
the table, and falls to 1.76× with the slab space that is dead or not yet filled. That last step is 24.7% on top of the live
bytes and is by far the largest.</p>
<p>The append pointer rolls to the next slab when \(\text{offset} + B > 2048\). The compaction request is raised when the
dead-burst counter reaches 1,024.</p>
"""

SLAB_LOGIC = r"""
<p>The allocator is a 14-bit slab number, an 11-bit burst pointer and a comparator for the end of the slab. The dead-burst
tracker is one 12-bit counter. Both are standard cells in the controller macro.</p>
<p>The RTL stops short of a complete allocator in four ways. It has no relocation engine, so the compaction request is an alert
and nothing more. Its counter follows one slab. It has no list of free space and never returns to a slab it has left. And
table lines reach the DRAM only when the cache evicts them.</p>
<p>The memory-system simulation models the same three cases and adds the missing piece: when a sealed slab passes the
threshold, its live blocks are read and rewritten elsewhere and the slab is freed. Its capacity figures therefore describe
this policy with a working compactor.</p>
"""

SLAB_NOTES = f"""
<p>{MEAS} The three write cases and the request at 1,024 dead bursts are in the controller RTL and were exercised in RTL and
gate-level simulation.</p>
<p>{MODEL} All capacity figures are from simulation. At the 50% threshold 98.7% of NC-1's overwrites land in place, writes grow
by a factor of 1.004, and an average workload sees 642.8 compactions. Two workloads end below 1.0× at that setting, at 0.77×
and 0.87×. Compacting at 15% recovers 2.03× for NC-1 with 1.036× writes.</p>
<p>{MODEL} With 32 slot sizes NC-1 reaches 2.13× in steady state and 2.04× on the exact footprint of 32 pseudo-channels. On
the first, smaller traces the same policy read 0.88×, because 32 pseudo-channels times 32 partly filled 64 KB slabs outweighed
the data. Its write amplification of 1.000 is a constant of that model.</p>
<p>{NONE} The size-class allocator and the relocation engine are not in the RTL.</p>
"""


# ================================================================ Tri-Mode
def trimode_table(dp):
    L = P[dp]["latency_ns"]
    rows = ""
    for v in VOLTS:
        rows += (f'<tr data-vrow="{v}"><th>{VNAMES[v]}</th>{td(n3(PV["lane_clock_ghz_simulator"][v]))}'
                 f'{td(n2(L["passthrough_added"][v]))}{td(n1(L["decode_512b"][v]))}{td(n1(L["decode_4kb_one_lane"][v]))}</tr>')
    c512, c4k = L["cycles_512b"], L["cycles_4kb_one_lane"]
    head = (th("Supply", n=False) + th("Lane clock", "GHz") + th("Pass-through adds", "ns") + th("Decode 512 B", f"ns, {c512} cycles")
            + th("Decode 4 KB on one lane", f"ns, {c4k:,} cycles"))
    return table(head, rows)


def trimode_return_table():
    def cells(a, b):
        return (td("1.00×") + td(xr(a["raw"])) + td(xr(a["net"])) + td(str(a["overhead_pct_rounding"]) + "%")
                + td(xr(b["raw"])) + td(xr(b["net"])) + td(str(b["overhead_pct_rounding"]) + "%"))

    rows = "".join(f'<tr data-dp="{dp}"><th>{NAME[dp]}</th>{cells(CS["512b"][dp], CS["4kb"][dp])}</tr>' for dp in DPS)
    name = "zstd -19"
    rows += f'<tr class="base"><th>{name}, software</th>{cells(CS["512b"]["baselines"][name], CS["4kb"]["baselines"][name])}</tr>'
    head = (th("Design point", n=False) + th("Pass-through") + th("512 B", "raw ratio") + th("512 B", "net capacity") + th("512 B", "lost to rounding")
            + th("4 KB", "raw ratio") + th("4 KB", "net capacity") + th("4 KB", "lost to rounding"))
    return table(head, rows)


def trimode_extra(g):
    return (
        subfig("What each mode costs in time: NC-1 at 0.70 V", g["x-tri-mode-time"],
               "The banking latency model for one read: HBM access, lookup, codec. It assumes a cache hit, 35.0 ns for the HBM access and a "
               "lane pipeline of 15 cycles. The last row cuts the 4 KB block into eight 512 B pieces decoded on eight lanes at once, which "
               "exists in the model only.")
        + fig("Decode time at each static operating point",
              "Codec only, from the roll-up's latency model: bytes divided by bytes per clock, plus the pipeline depth, divided by the "
              "lane clock. This model uses a deeper pipeline than the chart above, so its 512 B figure for NC-1 at 0.70 V is 144.5 ns "
              "where the chart has 134.1 ns.", per_dp(trimode_table))
        + fig("What each mode returns",
              "Capacity simulation on the CPU memory corpus, workloads seen in training, allocator as built. Raw ratio is the "
              "compressor alone; net capacity is after burst rounding, the table and slab losses.", trimode_return_table()))


TRI_PLAIN = r"""
<p>The codec predicts each byte from the bytes before it, so a block is decoded strictly in order, one or two bytes per clock.
The time to decode grows with the block. For <span data-dpname></span> at <span data-vname></span> the latency model gives
<span data-fill="tri-mode.d512.{dp}.{v}"></span> for a 512 B block and <span data-fill="tri-mode.d4k.{dp}.{v}"></span> for a 4 KB
block on one lane. The HBM access itself is taken as 35&nbsp;ns. An uncompressed read pays none of the decode time.</p>
<p>Larger blocks give more back. They compress somewhat better, they need one table entry where eight small blocks need
eight, and they lose less to rounding up to whole bursts. So waiting and saving pull in opposite directions, and the right
balance differs between a latency-critical structure, a cold data page, and a product that wants its memory to behave exactly
as before.</p>
<p>Tri-Mode gives every request one of three treatments.</p>
<ul>
<li><b>Pass-through.</b> The block is stored and read as it is. It costs one controller cycle and returns nothing.</li>
<li><b>512 B blocks.</b> A short decode. Most of the compression ratio is kept, and the table is eight times larger.</li>
<li><b>4 KB blocks.</b> Eight times the decode on one lane, for the highest ratio and the smallest table.</li>
</ul>
<p>The mode is set from outside. Nothing in the controller observes latency or compressibility and changes the mode by itself.
Automatic mode control is future work.</p>
"""

TRI_MATH = r"""
<p>The codec part of a read is the number of clock cycles the block needs, divided by the lane clock:</p>
<div class="eqd">\[ t_\text{decode} = \frac{B/K + D}{f_\text{lane}} \]</div>
<p>\(B\) is the block size in bytes, \(K\) the bytes coded per clock, \(D\) the pipeline depth in cycles and \(f_\text{lane}\)
the lane clock. For NC-1 at 0.70&nbsp;V the roll-up uses \(K = 2\), \(D = 36\) and 2.021&nbsp;GHz: \((256 + 36)/2.021 = 144.5\)
ns for 512 B and \((2048 + 36)/2.021 = 1{,}031\) ns for 4 KB.</p>
<p>Pass-through adds one controller cycle, \(1/f_\text{ctrl}\), which is 0.83&nbsp;ns at 1.20&nbsp;GHz.</p>
<p>Lowering the supply lowers \(f_\text{lane}\) and stretches every decode in proportion. Adding lanes restores throughput and
leaves the time for one block unchanged.</p>
"""

TRI_LOGIC = r"""
<p>The mode resolver is combinational. It takes the first of four sources that applies.</p>
<table class="tt"><thead><tr><th>global pass-through bit</th><th>request carries an override</th><th>mode used</th></tr></thead><tbody>
<tr><td>1</td><td>any</td><td>00, pass-through</td></tr>
<tr><td>0</td><td>yes</td><td>the two mode bits sent with the request</td></tr>
<tr><td>0</td><td>no</td><td>mode of the first matching region; 4 KB if none matches</td></tr></tbody></table>
<p>The global bit is a configuration register for firmware. The override travels with each request on side-band bits of the
host bus. The region table has eight entries of base, mask and mode, and the lowest-numbered matching entry wins. Mode 00 is
pass-through, 01 is 512 B, 10 is 4 KB, and 11 is decoded as 4 KB.</p>
<p>In pass-through the controller registers one HBM command with the block address and a count of 1 to 128 bursts, holds the
codec clock enable low, and passes beats through a 256-bit multiplexer. The translation cache, the beat buffer and the lanes
see no activity.</p>
"""

TRI_CIRCUIT = r"""
<p>The multiplexer is combinational and the path it opens runs from one edge of the bank to the other, about 1.25&nbsp;ns
through repeaters over 2.0&nbsp;mm in the NC-1 bank. Deeper banks lengthen it unless a register is added.</p>
<p>The clock enable leaves the controller as a signal. The clock gate it would drive is outside the macro.</p>
<p>Measured on the routed controller at 0.70&nbsp;V and 1.20&nbsp;GHz, pass-through costs 4.35&nbsp;mW, 3.63&nbsp;pJ per cycle,
which is 0.014&nbsp;pJ per host bit at the full pin rate. With the bank's glue it is 0.036&nbsp;pJ per bit. Over 32
pseudo-channels at 1,228.8 GB/s that is 0.14&nbsp;W for the controllers alone and 0.73&nbsp;W when the idle lanes are clock-gated
and still leak 1.46&nbsp;mW each. If the lanes were power-gated down to 2% of their leakage, an assumption, the total would
be 0.36&nbsp;W.</p>
"""

TRI_NOTES = f"""
<p>{MEAS} Mode selection and pass-through were verified in RTL simulation: one added cycle, and no activity of the clock
enable, the cache, the buffer or the codec over 76,480 pass-through cycles. Pass-through power is stimulus-based, on the
routed netlist.</p>
<p>{MODEL} Decode times are a formula with modelled lane clocks. The pipeline depth is 36 cycles in the roll-up, 15 in the
banking latency model, and 31 in gate-level simulation of the routed NC-1 lane. For NC-2 and NC-3 the roll-up assumes 55 and
38 cycles, and the structural lane netlists that were routed show 87 and 97.</p>
<p>{MODEL} Ratios and capacities come from a software arithmetic coder and a capacity simulation on the CPU memory corpus.
On workloads held out of training the returns are lower: 1.46× net capacity for NC-1 at 4 KB against 1.77× for software
zstd&nbsp;−19 on the same pages.</p>
<p>{MODEL} The default mode when no region matches is 4 KB in the RTL. One results file states 512 B. The RTL is what was
verified.</p>
"""


# ================================================================ N-way interleaving
def nway_table():
    rows = ""
    a1 = P["nc1"]["area_mm2_per_tbps"]
    for v in VOLTS:
        n = PV["n_subcontrollers"][v]
        s = PV["nway_rtl_sim"][v]
        infra = PV["ctrl_infra_mm2_32_channels"][v]
        lanes = f'{PV["lanes_per_subcontroller"]["k2"][v]} or {PV["lanes_per_subcontroller"]["k1"][v]}'
        share = f"{100 * infra / a1[v]:.1f}% of NC-1"
        write = n2(s["wr_4kb_tb_per_s"]) + " write"
        rows += (f'<tr data-vrow="{v}"><th>{VNAMES[v]}</th>{td(n)}{td(n3(PV["ctrl_clock_ghz"][v]))}'
                 f'{td(PV["ctrl_rate_gb_per_s"][v])}{td(PV["lanes_rate_gb_per_s_per_subcontroller"][v])}{td(lanes)}'
                 f'{td(PV["dram_banks_per_subcontroller"][v])}{td(n2(infra), small=share)}{td(PV["nway_glue_cells"][v])}'
                 f'{td(n2(s["passthrough_tb_per_s"]))}{td(n2(s["rd_4kb_tb_per_s"]), small=write)}</tr>')
    head = (th("Supply", n=False) + th("Controllers", "per pseudo-channel") + th("Controller clock", "GHz") + th("One controller moves", "GB/s")
            + th("Its lanes ask for", "GB/s") + th("Lanes per controller", "two-byte or one-byte") + th("DRAM banks", "per controller")
            + th("Controllers and memories", "mm<sup>2</sup>, 32 pseudo-channels") + th("Wrapper glue", "cells, estimate")
            + th("Pass-through", "TB/s, RTL simulation") + th("4 KB read", "TB/s, RTL simulation"))
    return table(head, rows)


NWAY_EXTRA = fig(
    "The arrangement at each static operating point",
    "One row per supply voltage that was evaluated. The number of controllers is fixed for a chip built for that voltage; "
    "nothing changes it at run time. Rates in the last two columns are from two-state RTL simulation of the wrapper, where the "
    "clock frequency is a label.", nway_table())

NWAY_PLAIN = r"""
<p>Lowering the supply saves energy and slows every gate. The lanes cope by multiplying, with more lanes that are each slower.
The controller cannot do the same by itself, because it moves one 32-byte beat per clock and handles one transaction at a time.
At 0.70&nbsp;V it is clocked at 1.20&nbsp;GHz and keeps up with the pins. At 0.50&nbsp;V the same macro is good for
0.342&nbsp;GHz, which is 10.9 GB/s against the 31.25 GB/s that a pseudo-channel must carry.</p>
<p>Three remedies were considered: keep the controller on a separate 0.70&nbsp;V supply with level shifters towards the lanes,
add a pipeline stage, or widen its datapath to 512 bits. Each changes the hardened macro or the power grid. The choice made was
to leave the macro alone and use several per pseudo-channel on the one supply: 2 at 0.55&nbsp;V, 3 at 0.50&nbsp;V, 6 at
0.45&nbsp;V.</p>
<p>Each copy owns some of the pseudo-channel's 16 DRAM banks, its own slabs and its own part of the translation table, so two
copies never touch the same data. A request is steered by a number computed from its block address, and responses are merged
in turn.</p>
<p>These are static operating points. A chip is built for one voltage with the number of controllers that voltage needs.
Nothing switches voltage or controller count at run time.</p>
"""

NWAY_MATH = r"""
<p>A request with block address \(a\) goes to controller</p>
<div class="eqd">\[ s = \big(a[3{:}0] \oplus a[9{:}6]\big) \bmod N \]</div>
<p>The number of controllers must restore the beat rate:</p>
<div class="eqd">\[ N \times 32\ \text{B} \times f_\text{ctrl} \ \ge\ 31.25\ \text{GB/s} \]</div>
<p>With the clocks used, \(2 \times 32 \times 0.540 = 34.6\), \(3 \times 32 \times 0.342 = 32.8\) and
\(6 \times 32 \times 0.179 = 34.4\) GB/s.</p>
<p>Every added controller brings its two memories and a canary. One set is 10,749.5 + 3,417.7 + 2,996.3 + 500 =
17,663.5&nbsp;µm<sup>2</sup>, or 21,196&nbsp;µm<sup>2</sup> with a 20% halo, and 32 sets are 0.678&nbsp;mm<sup>2</sup>:</p>
<div class="eqd">\[ A_\text{controllers} = N \times 0.678\ \text{mm}^2 \]</div>
<p>That is 0.68, 1.36 and 2.03&nbsp;mm<sup>2</sup> for \(N\) = 1, 2 and 3. At 0.45&nbsp;V the area model also switches the
memories to an 8T cell, and \(N = 6\) gives 4.56&nbsp;mm<sup>2</sup>.</p>
"""

NWAY_LOGIC = r"""
<p>The wrapper leaves the controller untouched. It adds a demultiplexer that steers each request by the number above, a
round-robin arbiter that merges the responses, and two offsets per controller: controller \(g\) allocates from slab numbers
starting at \(g \times 1024\) and keeps its table lines \(g \times 4096\) bursts above the table base.</p>
<p>The 16 DRAM banks are divided as evenly as the numbers allow: 8 and 8 for two controllers, 6, 5 and 5 for three, and
3, 3, 3, 3, 2 and 2 for six.</p>
<p>Each controller has its own translation cache. In the trace replay, dividing a fixed cache budget among the controllers
changes the 4 KB hit rate by at most 0.51 percentage points.</p>
<p>The wrapper was simulated as two-state RTL for all four arrangements: 47,844 beats with no data error and no response out of
order. With the unmodified state machine, 4 KB traffic reaches 0.50 to 0.59 TB/s on writes and 0.67 to 0.78 TB/s on reads.</p>
"""

NWAY_CIRCUIT = r"""
<p>Everything stays on one supply rail. There are no level shifters and no second power grid, and the hardened controller
is reused as it is.</p>
<p>The clocks below 0.70&nbsp;V are the controller's frequency after Monte Carlo derating at 4.8σ: 0.540, 0.342 and
0.179&nbsp;GHz. One controller at those clocks moves 17.3, 10.9 and 5.7 GB/s, a little more than the 15.7, 10.7 and 5.5 GB/s
that its 9, 9 and 8 two-byte lanes produce.</p>
<p>The single routed controller passes gate-level simulation with back-annotated timing at 0.50&nbsp;V and 0.342&nbsp;GHz. No
netlist with more than one controller was timed.</p>
<p>The modelled energy of the controllers at the four operating points is 0.103, 0.064, 0.053 and 0.043&nbsp;pJ/bit.</p>
"""

NWAY_NOTES = f"""
<p>{NONE} No layout contains more than one controller. The south row of a bank with two, three or six controllers and their
memories was never floorplanned. In the drawing only the first controller is solid.</p>
<p>{MODEL} The area is arithmetic on the measured macro area and the modelled memory areas. The glue counts of 1, 18, 165 and
197 cells are a generic synthesis estimate.</p>
<p>{MEAS} The wrapper RTL was simulated functionally. Its clock frequency in that simulation is a label.</p>
<p>{NONE} How the slower beat streams of N controllers are merged onto pins that still run at
9.6&nbsp;Gb/s is not designed.</p>
<p>{MODEL} The stimulus-based power roll-up at 0.50&nbsp;V used one controller with 27 lanes. Its controller share is therefore
a lower bound for the arrangement with three.</p>
<p>{MODEL} Two different energy costs were estimated for the rejected level-shifter option, so none is quoted here.</p>
"""


# ================================================================ facts and annotations
def per_v(fn):
    return {v: fn(v) for v in VOLTS}


def _meas(dp, v):
    m = (P[dp].get("energy_measured_pj_per_bit") or {}).get(v)
    if not m:
        return None
    return f'{m["cpu_traces"]:.2f} pJ/bit on CPU traces, {m["gpu_traces"]:.2f} GPU, {m["synthetic"]:.2f} synthetic'


def _fit(dp, v, key):
    c = cost(dp, v, "7nm")
    if key == "chip":
        return "yes" if c["chip"] else "no, above 30 mm²"
    if key == "base":
        return "yes" if c["base"] else "no: " + c["why"]
    return "yes" if c["io"] else "no, above 400 mm²"


def _bank_power(dp, v):
    if dp != "nc1" or v not in BANK_POWER:
        return None
    s = BANK_POWER[v]
    return f'{s["total"]:,.0f} mW, lanes {100 * s["lanes"] / s["total"]:.1f}%'


def _state(lvl, dp):
    return STATE[(lvl, dp)][1]


def _dims(dp, lvl):
    o = outline(dp, lvl)
    return f"{um(o[0])} × {um(o[1])} µm" if o else None


def _mm2(dp, lvl, nd=2):
    o = outline(dp, lvl)
    return f"{o[0] * o[1] / 1e6:,.{nd}f} mm²" if o else None


def _share(dp, key):
    blocks, total = bank_blocks(dp)
    for t, n, w, h, a, p in blocks:
        if (key == "lanes" and t not in BLOCK_WORDS) or BANK_KEY.get(t) == key:
            return pct(p) + "%"
    return None


SP = C["stimulus_power_by_mode"]
FACTS = {
    "system": {
        "area": {dp: per_v(lambda v: f'{P[dp]["area_mm2_per_tbps"][v]:,.1f} mm²') for dp in DPS},
        "phy": {dp: per_v(lambda v: ratio(P[dp]["phy_fraction_pct"][v] / 100)) for dp in DPS},
        "energy": {dp: per_v(lambda v: f'{P[dp]["energy_pj_per_bit_spice_scaled"][v]:.3f} pJ/bit') for dp in DPS},
        "meas": {dp: per_v(lambda v: _meas(dp, v)) for dp in DPS},
        "be": {dp: f'{P[dp]["break_even_pj_per_bit"]:.2f} pJ/bit' for dp in DPS},
        "bpb": {dp: f'{P[dp]["break_even_bpb_used"]:.2f} bpb' for dp in DPS},
        "watts": {dp: per_v(lambda v: f'{P[dp]["logic_power_w_at_1tbps"][v]:,.1f} W') for dp in DPS},
        "fit_chip": {dp: per_v(lambda v: _fit(dp, v, "chip")) for dp in DPS},
        "fit_base": {dp: per_v(lambda v: _fit(dp, v, "base")) for dp in DPS},
        "fit_io": {dp: per_v(lambda v: _fit(dp, v, "io")) for dp in DPS},
        "cap": {dp: f'{CS["4kb"][dp]["net"]:.2f}× ({CS["4kb"][dp]["unseen_net"]:.2f}× on held-out workloads)' for dp in DPS},
        "pin": {dp: per_v(lambda v: f'{P[dp]["system_sim"]["on_chip"]["pin_bandwidth_x"][v]:.2f}×') for dp in DPS},
        "pin_io": {dp: per_v(lambda v: f'{P[dp]["system_sim"]["io_chiplet"]["pin_bandwidth_x"][v]:.2f}×') for dp in DPS},
    },
    "chip": {
        "lanes": {dp: per_v(lambda v: str(P[dp]["lanes_per_channel"][v])) for dp in DPS},
        "total": {dp: per_v(lambda v: f'{P[dp]["lanes_total_32_channels"][v]:,}') for dp in DPS},
        "n": per_v(lambda v: str(PV["n_subcontrollers"][v])),
        "clock": per_v(lambda v: f'{PV["lane_clock_ghz_monte_carlo"][v]:.3f} GHz'),
        "outline": {dp: (lambda o: f"{o[0] / 1000:,.3f} × {o[1] / 1000:,.3f} mm" if o else "none planned at 32 pseudo-channels")(outline(dp, "chip"))
                    for dp in DPS},
        "area": {dp: _mm2(dp, "chip") for dp in DPS},
        "state": {dp: _state("chip", dp) for dp in DPS},
    },
    "bank": {
        "outline": {dp: _dims(dp, "bank") for dp in DPS},
        "area": {dp: _mm2(dp, "bank", 3) for dp in DPS},
        "placed": {dp: {"nc1": "8", "nc2": "8", "nc3": "16, in 4 four-lane tiles", "nc4": "none (16 planned)", "nc5": "none (16 planned)"}[dp] for dp in DPS},
        "lanes": {dp: per_v(lambda v: str(P[dp]["lanes_per_channel"][v])) for dp in DPS},
        "n": per_v(lambda v: "1 controller" if PV["n_subcontrollers"][v] == 1 else f'{PV["n_subcontrollers"][v]} controllers'),
        "lane_share": {dp: _share(dp, "lanes") for dp in DPS},
        "ctrl_share": {dp: _share(dp, "ctrl") for dp in DPS},
        "power": {dp: per_v(lambda v: _bank_power(dp, v)) for dp in DPS},
        "state": {dp: _state("bank", dp) for dp in DPS},
    },
    "tile": tile_facts(),
    "controller": {
        "macro": "155.52 × 69.12 µm",
        "cells": f'{C["cells_post_route"]:,} cells, {C["flops"]:,} flip-flops',
        "fmax": "1.415 GHz",
        "clock": per_v(lambda v: f'{PV["ctrl_clock_ghz"][v]:.3f} GHz'),
        "mc": per_v(lambda v: f'{PV["ctrl_fmax_monte_carlo_ghz"][v]:.3f} GHz'),
        "epc": {v: f'{[r for r in SP[v]["rows"] if r["mode"] == "all_modes"][0]["pj_per_cycle"]:.2f} pJ' for v in ("070", "050")},
        "pt": per_v(lambda v: f'1 cycle, {P["nc1"]["latency_ns"]["passthrough_added"][v]:.2f} ns'),
        "cyc": {dp: f'{RTL[dp]["rd_4kb_cycles"]} / {RTL[dp]["wr_4kb_cycles"]} cycles' for dp in DPS},
        "rate": {dp: f'{RTL[dp]["rd_4kb_gb_s"]:,.1f} / {RTL[dp]["wr_4kb_gb_s"]:,.1f} GB/s' for dp in DPS},
    },
    "tri-mode": {
        "d512": {dp: per_v(lambda v: f'{P[dp]["latency_ns"]["decode_512b"][v]:,.1f} ns') for dp in DPS},
        "d4k": {dp: per_v(lambda v: f'{P[dp]["latency_ns"]["decode_4kb_one_lane"][v]:,.1f} ns') for dp in DPS},
    },
}
for _k in ("045", "055"):
    FACTS["controller"]["epc"][_k] = None


def bank_ann():
    out = {}
    for dp in DPS:
        blocks, total = bank_blocks(dp)
        area = {}
        for t, n, w, h, a, p in blocks:
            area[BANK_KEY.get(t, "lanes")] = pct(p)
        per = {}
        for v in VOLTS:
            boxes = {k: {"area": a} for k, a in area.items()}
            boxes.setdefault("lanes", {})["lat"] = f'512 B block: {P[dp]["latency_ns"]["decode_512b"][v]:,.1f} ns (model)'
            boxes.setdefault("ctrl", {})["lat"] = f'pass-through: 1 cycle, {P[dp]["latency_ns"]["passthrough_added"][v]:.2f} ns'
            if dp == "nc1" and v in BANK_POWER:
                s = BANK_POWER[v]
                for k in ("lanes", "ctrl", "glue"):
                    boxes.setdefault(k, {})["power"] = pct(100 * s[k] / s["total"])
            per[v] = boxes
        out[dp] = per
    return out


ANN = {"bank": bank_ann()}
ALIAS = {"placement": "system", "shoreline": "chip", "pc-bank": "bank", "translation-cache": "mtc", "passthrough": "tri-mode",
         "mode-resolver": "tri-mode", "nway": "interleave", "allocator": "slab-allocator"}


# ================================================================ nodes
def nodes():
    g = D.build()

    def interleave_stage(dp):
        k = KB[dp]
        return "".join(f'<div data-vshow="{v}">{g[f"x-interleave-{v}-k{k}"].svg(mode="explorer")}</div>' for v in VOLTS)

    N = []
    N.append(Node(
        "system", "Where the codec sits", "arch", parent="dp", crumb="System", dp_dependent=True, v_dependent=True,
        lede="The codec can sit in three places between the processor and the memory. The place decides which wires carry "
             "compressed data and how much area and power the codec may spend.",
        plain=SYSTEM_PLAIN, math=SYSTEM_MATH, logic=SYSTEM_LOGIC, notes=SYSTEM_NOTES, diagram=g["x-system"], stage_extra=SYSTEM_EXTRA,
        mono=[("arch-placement", "Where the codec sits"), ("arch-regimes", "Two sizing regimes"), ("arch-hbm3e", "Memory-system evaluation")],
        facts=[("Area per TB/s at 7 nm", "system.area.{dp}.{v}", "modelled roll-up"),
               ("Against an assumed 16 mm² PHY", "system.phy.{dp}.{v}", "the limit set for this work is 0.50×"),
               ("Codec energy, roll-up", "system.energy.{dp}.{v}", "modelled: an estimate without stimulus, times 0.80"),
               ("Codec energy, measured", "system.meas.{dp}.{v}", "stimulus-based, NC-1 at two voltages only"),
               ("Break-even energy", "system.be.{dp}", "at an assumed 4.0 pJ/bit of HBM energy"),
               ("Logic power at 1 TB/s", "system.watts.{dp}.{v}"),
               ("Within the compute-die limit", "system.fit_chip.{dp}.{v}"),
               ("Within the base-die test", "system.fit_base.{dp}.{v}"),
               ("Within the chiplet range", "system.fit_io.{dp}.{v}"),
               ("Net capacity, 4 KB blocks", "system.cap.{dp}", "simulated, allocator as built")]))

    N.append(Node(
        "chip", "Thirty-two banks along the HBM shoreline", "uarch", parent="system", crumb="Chip", dp_dependent=True, v_dependent=True,
        lede="The chip is one bank repeated 32 times along the die edge that faces the memory. The interface fixes its width, "
             "and the design point's lanes set its depth.",
        plain=CHIP_PLAIN, math=CHIP_MATH, logic=CHIP_LOGIC, notes=CHIP_NOTES,
        diagram={"nc1": g["x-chip"], "nc2": g["x-chip-nc2"], "nc3": g["x-chip-nc3"], "nc4": g["x-chip-nc4"], "nc5": g["x-chip-2"]},
        layout=level_view("chip"), stage_extra=CHIP_EXTRA,
        mono=[("uarch-shoreline", "Lane tiles and the 32-channel shoreline"), ("signoff-physical", "Physical implementation")],
        facts=[("Lanes per pseudo-channel", "chip.lanes.{dp}.{v}", "arithmetic for 31.25 GB/s at the lane clock"),
               ("Lanes on 32 pseudo-channels", "chip.total.{dp}.{v}", "1 TB/s roll-up"),
               ("Controllers per pseudo-channel", "chip.n.{v}"),
               ("Lane clock", "chip.clock.{v}", "Monte Carlo of the slowest macro with replica margin (modelled)"),
               ("Die outline", "chip.outline.{dp}"),
               ("Die area", "chip.area.{dp}"),
               ("Top level", "chip.state.{dp}")]))

    N.append(Node(
        "bank", "One pseudo-channel bank", "uarch", parent="chip", crumb="Bank", dp_dependent=True, v_dependent=True,
        lede="A bank holds everything one pseudo-channel needs. A controller speaks the memory interface, two small memories "
             "sit beside it, and a row of codec lanes does the coding.",
        plain=BANK_PLAIN, math=BANK_MATH, logic=BANK_LOGIC, circuit=BANK_CIRCUIT, notes=BANK_NOTES,
        diagram={"nc1 nc2": g["x-bank"], "nc3": g["x-bank-quad"], "nc4": g["x-bank-dual"], "nc5": g["x-bank-dual-unbuilt"]},
        layout=level_view("bank"), stage_extra=BANK_EXTRA,
        mono=[("uarch-shoreline", "Lane tiles and the 32-channel shoreline"), ("signoff-power", "Stimulus-based power"),
              ("signoff-bugs", "Bugs caught before silicon")],
        facts=[("Bank outline", "bank.outline.{dp}"),
               ("Bank area", "bank.area.{dp}"),
               ("Lanes placed, for 0.70 V", "bank.placed.{dp}"),
               ("Lanes in the 1 TB/s roll-up", "bank.lanes.{dp}.{v}", "modelled below 0.70 V"),
               ("Controllers in the roll-up", "bank.n.{v}"),
               ("Lanes' share of bank area", "bank.lane_share.{dp}"),
               ("Controller's share of bank area", "bank.ctrl_share.{dp}"),
               ("Bank power, measured", "bank.power.{dp}.{v}", "4 KB blocks, CPU traces, bank as placed"),
               ("State", "bank.state.{dp}")]))

    tile = Node(
        "tile", "Multi-lane tile", "uarch", parent="bank", crumb="Tile", dp_dependent=True,
        lede="A tile groups a few lanes into one placed and routed block, so that the bank handles four or eight large pieces "
             "and a clock tree is built once per group.",
        plain=TILE_PLAIN, logic=TILE_LOGIC, circuit=TILE_CIRCUIT, notes=TILE_NOTES,
        diagram={"nc3": g["x-tile-quad"], "nc4": g["x-tile-dual"]}, layout=level_view("tile"),
        mono=[("uarch-shoreline", "Lane tiles and the 32-channel shoreline"), ("signoff-physical", "Physical implementation")],
        facts=[("Tile outline", "tile.outline.{dp}"), ("Lanes in a tile", "tile.lanes.{dp}"),
               ("Lanes' share of tile area", "tile.share.{dp}"), ("State", "tile.state.{dp}")])
    tile.missing = {"diagram": "NC-1 and NC-2 place their eight lanes directly in the bank and have no tile level. The NC-5 tile was "
                               "not built, because its lane has not closed routing."}
    N.append(tile)

    N.append(Node(
        "controller", "Pseudo-channel controller", "uarch", parent="bank", crumb="Controller", dp_dependent=True, v_dependent=True,
        lede="The controller makes blocks of unpredictable compressed size look like ordinary fixed-size memory to the host.",
        plain=CTRL_PLAIN, math=CTRL_MATH, logic=CTRL_LOGIC, circuit=CTRL_CIRCUIT, notes=CTRL_NOTES,
        diagram=g["x-controller"], stage_extra=CTRL_EXTRA,
        mono=[("uarch-controller", "The capacity and bandwidth controller"), ("signoff-verif", "Functional verification"),
              ("signoff-gls", "Timing-annotated gate-level simulation")],
        facts=[("Macro outline", "controller.macro", "placed and routed"),
               ("Routed netlist", "controller.cells"),
               ("Fmax at 0.70 V", "controller.fmax", "routed parasitics, typical corner"),
               ("Clock used", "controller.clock.{v}"),
               ("Fmax after Monte Carlo derating", "controller.mc.{v}", "4.8σ, modelled"),
               ("Energy per cycle, measured", "controller.epc.{v}", "all modes mixed; 0.70 V and 0.50 V only"),
               ("Pass-through adds", "controller.pt.{v}"),
               ("4 KB read / write", "controller.cyc.{dp}", "RTL simulation, ideal codec and memory"),
               ("Read / write rate", "controller.rate.{dp}", "32 pseudo-channels at 1.20 GHz, RTL simulation")]))

    N.append(Node(
        "btt", "Block translation table", "uarch", parent="controller", crumb="Translation table",
        lede="A table in the DRAM that records, for every block the host can address, where its compressed bytes are and how "
             "many bursts they take.",
        plain=BTT_PLAIN, math=BTT_MATH, logic=BTT_LOGIC, notes=BTT_NOTES, diagram=g["x-btt"],
        mono=[("uarch-controller", "The capacity and bandwidth controller")]))

    N.append(Node(
        "mtc", "Metadata translation cache", "uarch", parent="controller", crumb="Translation cache",
        lede="A small memory beside the controller that keeps recently used lines of the translation table, so that most "
             "requests find their descriptor without touching the DRAM.",
        plain=MTC_PLAIN, math=MTC_MATH, logic=MTC_LOGIC, circuit=MTC_CIRCUIT, notes=MTC_NOTES, diagram=g["x-mtc"],
        stage_extra=mtc_tables(),
        mono=[("uarch-controller", "The capacity and bandwidth controller"), ("arch-hbm3e", "Memory-system evaluation")]))

    N.append(Node(
        "beat-buffer", "Beat buffer", "uarch", parent="controller", crumb="Beat buffer",
        lede="A memory that holds one block in both its raw and its compressed form until the controller knows which one to store.",
        plain=BUF_PLAIN, math=BUF_MATH, logic=BUF_LOGIC, circuit=BUF_CIRCUIT, notes=BUF_NOTES, diagram=g["x-beat-buffer"],
        mono=[("uarch-controller", "The capacity and bandwidth controller")]))

    N.append(Node(
        "slab-allocator", "Slab allocator", "uarch", parent="controller", crumb="Slab allocator", dp_dependent=True,
        lede="The allocator decides where in the DRAM each compressed block goes. As built it fills 64 KB slabs from front to "
             "back and overwrites in place when it can.",
        plain=SLAB_PLAIN, math=SLAB_MATH, logic=SLAB_LOGIC, notes=SLAB_NOTES, diagram=g["x-slab"], stage_extra=SLAB_EXTRA,
        mono=[("uarch-controller", "The capacity and bandwidth controller"), ("arch-hbm3e", "Memory-system evaluation")]))

    N.append(Node(
        "tri-mode", "Tri-Mode operation", "uarch", parent="controller", crumb="Tri-Mode", dp_dependent=True, v_dependent=True,
        lede="Compression costs time on every read. Tri-Mode lets each request choose between no compression, small blocks "
             "and large blocks.",
        plain=TRI_PLAIN, math=TRI_MATH, logic=TRI_LOGIC, circuit=TRI_CIRCUIT, notes=TRI_NOTES, diagram=g["x-tri-mode"],
        stage_extra=trimode_extra(g),
        mono=[("uarch-trimode", "Tri-Mode operation"), ("outlook-future", "Future work")]))

    N.append(Node(
        "interleave", "N-way bank interleaving", "uarch", parent="controller", crumb="Interleaving", dp_dependent=True, v_dependent=True,
        lede="At low supply voltage one controller is too slow for its pseudo-channel. The design uses several copies of the "
             "same controller on the same supply, each owning a share of the DRAM banks.",
        plain=NWAY_PLAIN, math=NWAY_MATH, logic=NWAY_LOGIC, circuit=NWAY_CIRCUIT, notes=NWAY_NOTES, diagram=interleave_stage,
        stage_extra=NWAY_EXTRA,
        mono=[("uarch-interleave", "Single-rail interleaving at low voltage"), ("cir-variation", "Variation-aware margining")]))
    return N
