# -*- coding: utf-8 -*-
"""System group of the explorer: where the codec sits, the 32-channel chip, the pseudo-channel bank, the
multi-lane tile, the controller and its blocks.

Sizing, area, power and the state of each built block come from the fixed-clock roll-up in xlib.py (SWEEP_*). Tables that
still read src/facts/rollup.json show the earlier roll-up (first controller, replica-set lane clock) and are labelled so.
Nothing is computed here beyond formatting and shares of a sourced total.
"""
import json
import math

from xlib import (Node, DPS, ROOT, VOLTS, VNAMES, STATUS, badge, esc, subfig, SWEEP_VOLTS, SWEEP_NCTRL, SWEEP_CTRL_AREA,
                  SWEEP_ROLL, SWEEP_POWER, SWEEP_LANE, SWEEP_BANK, SWEEP_TILE, SWEEP_TOP)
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


def now(dp, lvl):
    """Reader-facing state of a level as built today (the sentence about the Layout-tab drawing removed)."""
    t = STATUS.get((DPS[dp]["key"], lvl), "Not built.")
    return t.split(". ", 1)[1] if t.startswith("The drawing is") else t


def vv(fn):
    """Per-voltage dict for a fact row; voltages outside the fixed-clock roll-up stay empty and read n/a."""
    return {v: (fn(v) if v in SWEEP_VOLTS else None) for v in VOLTS}


NOT_EVAL = "Not evaluated under the fixed clock."

# The lane counts in the earlier roll-up follow one rule; check it here so that table cannot drift from its file.
for _dp in DPS:
    for _v in VOLTS:
        _n = PV["n_subcontrollers"][_v]
        _per = math.ceil((31.25 / _n) / (KB[_dp] * PV["lane_clock_ghz_monte_carlo"][_v]))
        assert _n * _per == P[_dp]["lanes_per_channel"][_v], (_dp, _v, _n, _per)


# ================================================================ system
def sweep_table(dp):
    rows = ""
    for v in VOLTS:
        if v not in SWEEP_VOLTS:
            rows += f'<tr data-vrow="{v}"><th>{VNAMES[v]}</th><td colspan="8" class="wrap">{NOT_EVAL}</td></tr>'
            continue
        r, w = SWEEP_ROLL[dp][v], SWEEP_POWER[dp][v]
        rows += (f'<tr data-vrow="{v}"><th>{VNAMES[v]}</th>{td(SWEEP_NCTRL[v])}{td(r[2])}'
                 f'{td(n1(r[4]), small=ratio(r[4] / 16) + " the assumed PHY")}{td(n1(r[5]))}'
                 f'{td(n1(w[0]))}{td(n2(w[1]))}{td(n1(w[2]))}{td(n2(w[3]))}</tr>')
    head = (th("Supply", n=False) + th("Controllers", "per pseudo-channel") + th("Lanes", "per pseudo-channel")
            + th("Area", "mm<sup>2</sup>, 7 nm") + th("Area", "mm<sup>2</sup>, projected 3 nm")
            + th("Power", "W, 7 nm") + th("Energy", "pJ/bit, 7 nm") + th("Power", "W, projected 3 nm") + th("Energy", "pJ/bit, projected 3 nm"))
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
    """What the fixed-clock roll-up of this design point comes to, against the reference areas and the power budgets."""
    a, w = SWEEP_ROLL[dp], SWEEP_POWER[dp]
    out = (f"<p>Sized for 1 TB/s, the roll-up of {NAME[dp]} is {n1(a['070'][4])}, {n1(a['055'][4])} and {n1(a['050'][4])}&nbsp;mm<sup>2</sup> "
           f"at 7&nbsp;nm at 0.70, 0.55 and 0.50&nbsp;V, and a projected {n1(a['070'][5])}, {n1(a['055'][5])} and "
           f"{n1(a['050'][5])}&nbsp;mm<sup>2</sup> at 3&nbsp;nm. With every lane active it draws {n1(w['070'][0])}, {n1(w['055'][0])} and "
           f"{n1(w['050'][0])}&nbsp;W at 7&nbsp;nm. ")
    if dp == "nc1":
        out += ("At 0.55&nbsp;V the 60.4&nbsp;mm<sup>2</sup> is inside the 50 to 70&nbsp;mm<sup>2</sup> taken for base-die logic, but it "
                "is a roll-up area, not a routed chip. A power study that switches lanes on only as the traffic needs them, projected to "
                "3&nbsp;nm, keeps NC-1 inside a 15&nbsp;W base-die budget at 0.50&nbsp;V: 8.38&nbsp;W for the worst application on average "
                "and 13.03&nbsp;W at the peak. At 0.55&nbsp;V the peak is 15.09&nbsp;W, just over.")
    elif dp == "nc2":
        out += ("In a power study that switches lanes on only as the traffic needs them, projected to 3&nbsp;nm at 1.5 TB/s per stack, "
                "NC-2 averages 29.37&nbsp;W at 0.50&nbsp;V and 34.54&nbsp;W at 0.55&nbsp;V for the worst application, inside the "
                "40&nbsp;W taken for an interposer die. Its peak cycle is 62.57&nbsp;W and 75.67&nbsp;W.")
    else:
        out += ("Power of this size is outside any package. The power study brings this design point inside a budget only after the "
                "bandwidth target is cut to 128 or 256 GB/s and power is scaled by duty cycle, and on a DDR5 host its peak-cycle power "
                "is still above the 35&nbsp;W budget.")
    return out + " No thermal analysis was run for any placement.</p>"


SYSTEM_PLACEMENTS = table(
    th("Placement", n=False) + th("Regimes, and wires with compressed data", n=False) + th("Pin amplification", "logical per pin byte, 4 KB") + th("Added latency, and parts outside the hardened blocks", n=False)
    + th("Reference area", n=False),
    f'<tr><th>Compute die</th>{td("Both regimes. PHY, interposer, TSVs, DRAM", wrap=True)}<td class="n"><span data-fill="system.pin.{{dp}}.{{v}}"></span></td>'
    f'{td("No link. A 4 MB cache of decompressed blocks for a CPU host; a 512-bit north bus in the bandwidth regime (0.35 to 0.68 mm<sup>2</sup> per stack)", wrap=True)}'
    f'{td("An HBM3E PHY, taken as 16 mm<sup>2</sup> per stack. The NC-1 roll-up at 0.70 V is 28.2 mm<sup>2</sup> at 7 nm and a projected 8.8 mm<sup>2</sup> at 3 nm; the routed top level, with eight lanes per pseudo-channel, is 27.98 mm<sup>2</sup>.", wrap=True)}</tr>'
    f'<tr><th>HBM4 logic base die</th>{td("Capacity regime only. TSVs, DRAM", wrap=True)}{td("1.00×")}{td("No link and no fixed adder; the two buses in series raise the simulated mean 4 KB read from 2,840 ns to 4,111 ns (NC-1, 0.70 V, 25% load; uncompressed 2,995 ns). Thermal limit under the DRAM dies", wrap=True)}'
    f'{td("50 to 70 mm<sup>2</sup> of usable logic on a die of about 121 mm<sup>2</sup>. Assumed, with no cited source. The power study allowed 15 W.", wrap=True)}</tr>'
    f'<tr><th>I/O chiplet, projected 3 nm</th>{td("Both regimes. PHY, interposer, TSVs, DRAM", wrap=True)}<td class="n"><span data-fill="system.pin_io.{{dp}}.{{v}}"></span></td>'
    f'{td("4.0 ns per round trip and 0.50 pJ/bit on the die-to-die link; a 4 MB cache of decompressed blocks", wrap=True)}'
    f'{td("About 100 mm<sup>2</sup> per stack (two chiplets of 297 mm<sup>2</sup> for six stacks in an estimated floorplan). Moving the HBM PHYs to the chiplet returns about 80 mm<sup>2</sup> to a six-stack GPU die.", wrap=True)}</tr>')

SYSTEM_EXTRA = (
    fig("The three placements side by side",
        "The codec's own area and power are the same in every row. The placement changes which wires see compressed data and "
        "which reference area the codec is compared with. Pin amplification and the latency figures come from the memory-system "
        "simulation, which was run with the earlier roll-up: the first controller, fewer lanes and a replica-set lane clock. In "
        "that simulation, with lanes for 1 TB/s of logical data, NC-1 delivered 1.01 to 1.04 times the uncompressed bandwidth at "
        "0.70&nbsp;V and 0.55&nbsp;V and 0.87 to 0.88 times on the base die. It was not repeated for the design in force. The "
        "system runs that use the present controller RTL, with three controllers per pseudo-channel, give a geometric-mean gain of "
        "1.005 to 1.007 times over 16 GPU kernels with one stack's bandwidth and 1.011 to 1.016 times with two; 13 of the 16 kernels "
        "run entirely in pass-through.", SYSTEM_PLACEMENTS)
    + fig("Sized for 1 TB/s, by static operating point",
          "One row per supply voltage that was evaluated; the selected voltage is highlighted. Every figure is modelled. The design "
          "uses one fixed supply and one synchronous clock for every chip. A yield model sets the lane clock, a boot-time self-test "
          "clamps slow matrix rows, and the lane count follows from the clock. No block is built with these lane counts. Power is "
          "for every lane active on GPU data, LVT cells at 90&nbsp;°C, rolled up from activity replays on two to four sampled macros "
          "per design point. The 3&nbsp;nm columns are projections: 7&nbsp;nm × 0.312 in area, × 0.55 in dynamic power and × 0.60 "
          "in leakage.", per_dp(sweep_table))
    + fig("Net system energy by placement, from the earlier roll-up",
          "Energy per logical bit of the whole memory path (codec, PHY, DRAM, background power), from the memory-system simulation "
          "at 250 GB/s offered load with 4 KB blocks. This simulation used the earlier roll-up: codec energy of 0.80 times a "
          "timing-tool estimate, the first controller, and an energy factor of 0.50 for 3&nbsp;nm. It was not rerun with the power "
          "of the table above, which is higher: NC-1 at 0.70&nbsp;V and 7&nbsp;nm is 5.13 pJ/bit there against 3.70 here. The "
          "“saves” and “costs” marks therefore describe the earlier roll-up only. With the present power figures the codec spends "
          "less than the HBM transfer energy it saves in one case: NC-1 on CPU data at 0.55 and 0.50&nbsp;V, projected to "
          "3&nbsp;nm. The HBM energy of 4.0 pJ per physical bit is an assumption.", per_dp(energy_table)))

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
<p>Area is compared with three reference areas: an HBM3E PHY taken as 16&nbsp;mm<sup>2</sup> per stack, 50 to
70&nbsp;mm<sup>2</sup> of logic in an HBM4 base die, and about 100&nbsp;mm<sup>2</sup> per stack in an I/O chiplet. All three are
assumptions used for comparison.</p>
<p>Energy has a break-even test. The codec should spend no more than it saves. Moving and storing one bit in HBM is taken to cost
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
<p>{MODEL} Area, lane counts and power per design point and voltage are a roll-up for one fixed supply and one synchronous
clock. The lane clock comes from a yield model in which 99.95% of chips meet timing, with slow matrix rows clamped by a
boot-time self-test. The clamp exists as one pilot macro and is in no routed lane. No block is built with the lane counts of the
roll-up. For NC-1 at 0.70&nbsp;V the roll-up is 28.2&nbsp;mm<sup>2</sup> with nine lanes and three controllers per
pseudo-channel; the routed top level is 27.98&nbsp;mm<sup>2</sup> with eight lanes and one controller. These are different
designs and do not confirm each other.</p>
<p>{MODEL} For NC-3, NC-4 and NC-5 the routed lane tiles are 14%, 29% and 11% larger than the lane area the roll-up implies.
The roll-up was not redone with the routed tiles. With them, NC-4 at 0.70&nbsp;V projected to 3&nbsp;nm would be nearer
223&nbsp;mm<sup>2</sup> than 174&nbsp;mm<sup>2</sup>.</p>
<p>{MODEL} Power at 1 TB/s is a roll-up from activity replays on two to four sampled macros per design point, scaled by macro
count, with bank and top-level wiring taken from earlier layouts. Only NC-1 has a routed top level to check it against, and that
check was made at 0.18&nbsp;GHz. With every lane active NC-3 to NC-5 draw 247 to 6,402&nbsp;W at 7&nbsp;nm, which is outside any
package.</p>
<p>{MODEL} The 16&nbsp;mm<sup>2</sup> PHY area, the 4.0&nbsp;pJ/bit HBM energy and the three reference areas are assumptions
with no cited source.</p>
<p>{MODEL} The 3&nbsp;nm columns of the sizing table multiply 7&nbsp;nm by 0.312 in area, 0.55 in dynamic power and 0.60 in
leakage and leave speed unchanged. No 3&nbsp;nm library, layout or timing stands behind them.</p>
<p>{MODEL} The net-energy table, the pin amplification and the net capacity come from a trace-driven simulation of one HBM3E
stack that used the earlier roll-up and was not repeated. It does not compress the pages it replays. Compressed sizes are drawn
from per-workload distributions that were measured on test pages with a software arithmetic coder. Held-out capacities do not
use held-out size distributions: each workload's distribution of block sizes from the seen case is scaled by one factor to its
held-out mean.</p>
"""


# ================================================================ chip
STATE = {
    ("chip", "nc1"): ("meas", "placed and routed, eight lanes per pseudo-channel"), ("chip", "nc2"): ("none", "not built"),
    ("chip", "nc3"): ("none", "not built"), ("chip", "nc4"): ("none", "not built"), ("chip", "nc5"): ("none", "not built"),
    ("bank", "nc1"): ("meas", "placed and routed"), ("bank", "nc2"): ("meas", "placed and routed"),
    ("bank", "nc3"): ("meas", "placed and routed"), ("bank", "nc4"): ("none", "not built"), ("bank", "nc5"): ("none", "not built"),
    ("tile", "nc3"): ("meas", "placed and routed"), ("tile", "nc4"): ("meas", "placed and routed"), ("tile", "nc5"): ("none", "not built"),
}


def pill(lvl, dp):
    kind, words = STATE[(lvl, dp)]
    return f'<span class="badge {kind}">{words}</span>'


PITCH = R["throughput"]["shoreline_pitch_um"]


def chip_lane_table(dp):
    k = KB[dp]
    rows = ""
    for v in VOLTS:
        if v not in SWEEP_VOLTS:
            rows += f'<tr data-vrow="{v}"><th>{VNAMES[v]}</th><td colspan="8" class="wrap">{NOT_EVAL}</td></tr>'
            continue
        f, f0, n, n0 = SWEEP_ROLL[dp][v][:4]
        rows += (f'<tr data-vrow="{v}"><th>{VNAMES[v]}</th>{td(n3(f))}{td(n3(f0))}{td(n2(k * f))}{td(n)}{td(n0)}'
                 f'{td(SWEEP_NCTRL[v])}{td(f"{32 * n:,}")}{td(n1(n * k * f))}</tr>')
    head = (th("Supply", n=False) + th("Lane clock", "GHz, yield model, with clamp") + th("Lane clock", "GHz, without clamp")
            + th("One lane", "GB/s") + th("Lanes", "per pseudo-channel, with clamp") + th("Lanes", "without clamp")
            + th("Controllers", "per pseudo-channel") + th("Lanes", "on 32 pseudo-channels") + th("Lane rate", "GB/s per pseudo-channel"))
    return table(head, rows)


def chip_exists_table():
    rows = ""
    for dp in DPS:
        if dp in SWEEP_BANK:
            w, h, a, n, _ = SWEEP_BANK[dp]
            bank = td(f"{w:,.1f} × {h:,.1f}", small=f"{n} lanes; {w / PITCH:.2f} pitches wide")
        else:
            bank = td("–", small="no bank built")
        if dp in SWEEP_TOP:
            w, h, a, n = SWEEP_TOP[dp]
            die = td(f"{w:.3f} × {h:.3f}", small=f"{a:.2f} mm<sup>2</sup>, {n} lanes")
        else:
            die = td("–")
        rows += (f'<tr data-dp="{dp}"><th>{NAME[dp]}</th>{bank}{die}{td(pill("chip", dp), n=False)}'
                 f'{td(esc(now(dp, "chip")), wrap=True)}</tr>')
    head = (th("Design point", n=False) + th("Routed bank", "µm") + th("Routed top level", "mm") + th("Top level", n=False) + th("Detail", n=False))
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
    f'<tr><th>Shoreline per pseudo-channel</th>{td("343.872 µm", n=False)}{td("11.004 mm for all 32; the routed NC-1 die is 11.014 mm wide", n=False)}</tr>')

CHIP_EXTRA = (
    fig("What “1 TB/s” is made of",
        "Interface constants used throughout this work. The pin count and pin rate are those of HBM3E; the pitch and the "
        "sustained rate are working values with no cited document.", CHIP_1TB)
    + fig("How many lanes that takes",
          "A lane's rate is its bytes per clock times its clock. The lane clock is fixed by a yield model for each supply voltage: "
          "99.95% of chips meet it, with a boot-time self-test clamping matrix rows that are too slow. Without the clamp the same "
          "yield needs a slower clock and more lanes. All of this is modelled. The only top level that is built has eight lanes per "
          "pseudo-channel.", per_dp(chip_lane_table))
    + fig("What exists at this level",
          "The row for the selected design point is highlighted. Sizes are those of routed blocks in a 7 nm predictive kit.",
          chip_exists_table()))


def chip_plain_dp(dp):
    m = SWEEP_ROLL[dp]["070"][2]
    if dp == "nc1":
        return ("<p>NC-1's routed bank is 343.1&nbsp;µm wide and 2,445.1&nbsp;µm deep and holds eight lanes and one controller. "
                "Thirty-two of them make the one top level that is built in this work: 11.014 × 2.540&nbsp;mm, 27.98&nbsp;mm<sup>2</sup>, "
                "256 lanes, placed and routed with no design-rule violations. In timing simulation it passes at 0.580&nbsp;GHz at "
                "0.70&nbsp;V and 0.275&nbsp;GHz at 0.50&nbsp;V; in that run the 32 banks are behavioural timing models and about 4,140 "
                "top-level cells are real. The yield model asks for nine lanes per pseudo-channel at 0.70&nbsp;V, 288 in all, and three "
                "controllers. No block with nine lanes exists.</p>")
    if dp == "nc2":
        return (f"<p>NC-2's routed bank is 343.1&nbsp;µm wide and 5,348.2&nbsp;µm deep, 1.8350&nbsp;mm<sup>2</sup>, with eight lanes and "
                f"one controller. The yield model asks for {m} lanes per pseudo-channel at 0.70&nbsp;V. No top level is built.</p>")
    if dp == "nc3":
        return (f"<p>NC-3's routed bank holds sixteen lanes in four four-lane tiles. It is 897.8&nbsp;µm wide, 2.6 pseudo-channel "
                f"pitches, and 7,888.3&nbsp;µm deep, 7.0821&nbsp;mm<sup>2</sup>. Thirty-two such banks side by side would span "
                f"28.73&nbsp;mm against a shoreline of 11.004&nbsp;mm, and the roll-up does not say how they would be arranged. The "
                f"yield model asks for {m} lanes per pseudo-channel at 0.70&nbsp;V. No top level is built.</p>")
    if dp == "nc4":
        return (f"<p>NC-4 has a routed lane, 340.4&nbsp;µm wide, and a routed two-lane tile, 708.1&nbsp;µm wide, 2.06 pseudo-channel "
                f"pitches. No bank and no top level are built. The yield model asks for {m} lanes per pseudo-channel at 0.70&nbsp;V.</p>")
    return (f"<p>NC-5 has a routed lane of 708.1 × 3,628.8&nbsp;µm, 2.06 pseudo-channel pitches wide. No tile, bank or top level is "
            f"built. The yield model asks for {m} lanes per pseudo-channel at 0.70&nbsp;V, which the roll-up turns into "
            f"1,629.7&nbsp;mm<sup>2</sup> and 6,402&nbsp;W at 7&nbsp;nm. NC-5 at 1 TB/s is roll-up arithmetic, outside any package.</p>")


CHIP_PLAIN = r"""
<p>The <em>shoreline</em> is the die edge where the bumps of the HBM PHY sit. In the floorplan each pseudo-channel owns
343.872&nbsp;µm of it, 11.004&nbsp;mm for all 32. A bank that is no wider than its slice can sit directly behind its own pins,
with the HBM signals on its south edge and the host bus on its north edge. Only NC-1 and NC-2 have banks that narrow.</p>
<p>There is no switching between pseudo-channels. A block that arrives for pseudo-channel 7 is compressed in bank 7 and stored
in the DRAM behind pseudo-channel 7. The chip level therefore adds almost no logic of its own.</p>
<p>“1 TB/s” in this work means 1,000 GB/s of uncompressed bytes. The 32 data pins of a pseudo-channel carry 38.4 GB/s at most.
The design target is 31.25 GB/s sustained, and 32 × 31.25 = 1,000.</p>
""" + per_dp(chip_plain_dp)

CHIP_MATH = r"""
<p>A lane that codes \(K\) bytes per clock at \(f\) GHz moves \(K f\) GB/s, so a pseudo-channel needs</p>
<div class="eqd">\[ n_\text{lanes} = \left\lceil \frac{31.25}{K\,f} \right\rceil \]</div>
<p>NC-1 and NC-2 code two bytes per clock, NC-3 to NC-5 one. The clock \(f\) is one fixed, synchronous clock, the same on
every chip. It is set by a yield model, not by a sensor on the die: the global part of the variation is covered at 3.29σ, the
row-to-row part at 2.0σ, and rows slower than that are found by a self-test at boot and clamped to zero. Logic that cannot be
clamped is timed at 4.8σ.</p>
<p>For NC-1 at 0.70&nbsp;V the yield model gives 1.745&nbsp;GHz. A lane then moves 3.49 GB/s and the pseudo-channel needs 9
lanes. At 0.50&nbsp;V the clock is 0.431&nbsp;GHz, a lane moves 0.862 GB/s, and the pseudo-channel needs 37. Without the clamp
the clocks are 1.599 and 0.347&nbsp;GHz and the counts 10 and 45.</p>
<p>The number of controllers is set separately, by the controller's own clock: 3, 6 and 8 per pseudo-channel at 0.70, 0.55 and
0.50&nbsp;V.</p>
<p>These clocks are modelled. Gate-level timing simulation of a routed NC-1 lane passes an encode-then-decode round trip at
1.00&nbsp;GHz at 0.70&nbsp;V and was not run at 1.745&nbsp;GHz; it fails from 2.80&nbsp;GHz. At 1.00&nbsp;GHz the 256 lanes of
the routed top level would move \(256 \times 2 \times 1.00 = 512\) GB/s.</p>
"""

CHIP_LOGIC = r"""
<p>The routed top level of NC-1 holds the 32 banks in one row. HBM-side pins leave through the south edge and host-side pins
through the north edge. A spine 64.80&nbsp;µm deep along the north edge carries the status ports of the banks. The top level's
own logic is small, about 4,140 cells. Clock skew at this level is 273 to 421&nbsp;ps in timing simulation.</p>
<p>Two versions are built. The one with clock gating in every lane is 11.014 × 2.540&nbsp;mm and has no design-rule violations
in routing or in the merged layout. The one without is 11.014 × 2.514&nbsp;mm, 27.69&nbsp;mm<sup>2</sup>, and has one violation
in the merged layout.</p>
<p>An earlier top level, built with the first controller, was 20.93&nbsp;mm<sup>2</sup> and collected an alert from a replica
delay line in each bank. No replica sets the clock in the design now in force. The reports on the present bank and top level do
not say whether those placeholder blocks were removed.</p>
"""

CHIP_NOTES = f"""
<p>{MEAS} The NC-1 top level is placed and routed with no design-rule violations. Its timing simulation covers the top-level
cells with behavioural timing models for the 32 banks, so it does not exercise a full netlist. No layout-versus-schematic
result and no voltage-drop result are reported for a bank or the top level.</p>
<p>{MODEL} Lane clocks, lane counts and areas at each voltage are a roll-up from the yield model. The routed lane tiles of
NC-3, NC-4 and NC-5 are 14%, 29% and 11% larger than the lane area the roll-up implies, and the roll-up was not redone with
them.</p>
<p>{NONE} No top level is built for NC-2 to NC-5 and no bank for NC-4 or NC-5. No block is built with the lane counts of the
roll-up. NC-1 has eight lanes per pseudo-channel built against nine modelled at 0.70&nbsp;V.</p>
<p>{MODEL} Timing simulation does not reach the modelled lane clocks. Lanes pass at 1.00&nbsp;GHz at most (NC-5 at
0.50&nbsp;GHz), and banks at 0.03 to 0.25&nbsp;GHz, because the host path through a bank has no pipeline register.</p>
"""


# ================================================================ bank
CTRL_UM2 = 61585.92                       # second controller, 259.200 × 237.600 µm
MEM_UM2 = {"mtc": 7278.3, "buf": 3583.2, "dbc": 2 * 6998.4, "small": 279.9}     # its five compiled 8T macros
MEM_SET_UM2 = 25138.3
assert abs(sum(MEM_UM2.values()) - MEM_SET_UM2) < 0.2


def pct(x):
    return f"{x:.2f}" if x < 1 else f"{x:.1f}"


def bank_parts(dp):
    """[(key, name, count, size, µm², what)] of the routed bank, from the sizes of its routed blocks."""
    if dp not in SWEEP_BANK:
        return [], 0.0
    w, h, a, n, _ = SWEEP_BANK[dp]
    total = a * 1e6
    if dp in SWEEP_TILE:
        tw, th_, ta, tn = SWEEP_TILE[dp]
        first = ("lanes", "Four-lane tile", n // tn, f"{tw:,.1f} × {th_:,.1f}", (n // tn) * ta * 1e6, "placed and routed block")
    else:
        lw, lh, la = SWEEP_LANE[dp][:3]
        first = ("lanes", "Codec lane", n, f"{lw:,.1f} × {lh:,.1f}", n * la * 1e6, "placed and routed block")
    return [first,
            ("ctrl", "Controller", 1, "259.2 × 237.6", CTRL_UM2, "placed and routed block"),
            ("mem", "Controller memories", 5, "–", MEM_SET_UM2, "compiled 8T macros")], total


def bank_table(dp):
    parts, total = bank_parts(dp)
    if not parts:
        return f'<div class="notin"><strong>No bank is built for {NAME[dp]}.</strong> {esc(now(dp, "bank"))}</div>'
    rows, used = "", 0.0
    for key, name, n, size, a, what in parts:
        used += a
        rows += f'<tr><th>{name}</th>{td(n)}{td(size)}{td(f"{a:,.0f}")}{td(pct(100 * a / total) + "%")}{td(what, n=False)}</tr>'
    rest = total - used
    rows += (f'<tr><th>Channels, clock spine, bank glue, margins</th>{td("–")}{td("–")}{td(f"{rest:,.0f}")}{td(pct(100 * rest / total) + "%")}'
             f'{td("what the blocks above leave", n=False)}</tr>')
    w, h = SWEEP_BANK[dp][:2]
    rows += (f'<tr class="base"><th>Bank outline</th>{td("1")}{td(f"{w:,.1f} × {h:,.1f}")}{td(f"{total:,.0f}")}{td("100%")}'
             f'{td(pill("bank", dp), n=False)}</tr>')
    head = (th("Block", n=False) + th("Count") + th("Size", "µm") + th("Area", "µm<sup>2</sup>") + th("Share of bank") + th("What it is", n=False))
    return table(head, rows) + f'<p class="prov">{esc(now(dp, "bank"))}</p>'


# Clock gating on routed blocks at 0.50 V, from activity replays on the routed netlists.
GATE_LANE = {"nc1": (11.51, 0.551), "nc3": (72.59, 2.336), "nc4": (256.37, 8.449), "nc5": (964.45, 34.002)}     # mW active, mW gated
GATE_BANK = {"nc1": (8, 8.07, 13.66, 54.51), "nc3": (16, 43.94, 113.55, 1168.78)}                                 # lanes, mW with 0 / 1 / all on


def bank_gate_table(dp):
    if dp not in GATE_LANE:
        return (f'<div class="notin"><strong>No clock-gated lane exists for {NAME[dp]}.</strong> Its routed lane and bank have no '
                'clock gating, so no such figures exist.</div>')
    a, g = GATE_LANE[dp]
    rows = f'<tr><th>One lane, coding</th>{td(n2(a))}</tr><tr><th>One lane, clock gated</th>{td(n3(g))}</tr>'
    if dp in GATE_BANK:
        n, b0, b1, ball = GATE_BANK[dp]
        rows += (f'<tr><th>Bank, no lane on</th>{td(n2(b0))}</tr><tr><th>Bank, one lane on</th>{td(n2(b1))}</tr>'
                 f'<tr><th>Bank, all {n} lanes on</th>{td(n2(ball))}</tr>')
    return table(th("Block at 0.50 V", n=False) + th("Power", "mW"), rows)


BANK_EXTRA = (
    '<p class="hint"><b>At <span data-vname></span></b> the 1 TB/s roll-up for <span data-dpname></span> has '
    '<span data-fill="bank.lanes.{dp}.{v}"></span> lanes and <span data-fill="bank.n.{v}"></span> per pseudo-channel; n/a means the '
    'voltage was not evaluated under the fixed clock. The drawing shows the bank as built, or as it was planned where none is built. '
    'No bank is built with the lane or controller counts of the roll-up.</p>'
    + fig("What the routed bank is made of",
          "Areas of the routed blocks inside the routed bank. A share is a block's area divided by the bank outline; the Area % "
          "annotation on the drawing shows the same shares. The placement of the blocks inside this bank is not drawn in the "
          "explorer; the Layout tab shows an earlier bank.", per_dp(bank_table))
    + fig("What clock gating saves",
          "Power at 0.50&nbsp;V from activity replays on the routed netlists. Each clock-gated lane has its own clock gate. The bank "
          "figures were taken at a bank clock of 0.18&nbsp;GHz, not at the lane clock of the roll-up. No split of bank power by "
          "block exists, so the Power % annotation reads n/a.", per_dp(bank_gate_table)))


def bank_plain_dp(dp):
    m = SWEEP_ROLL[dp]["070"][2]
    if dp in ("nc1", "nc2"):
        return (f"<p>A lane of {NAME[dp]} codes two bytes per clock. The routed bank holds eight lanes in one column above the "
                f"controller. The yield model asks for {m} lanes at 0.70&nbsp;V, and no bank with {m} is built.</p>")
    if dp == "nc3":
        return (f"<p>A lane of NC-3 codes one byte per clock. The routed bank holds sixteen lanes in four four-lane tiles and is "
                f"2.6 pseudo-channel pitches wide. The yield model asks for {m} lanes at 0.70&nbsp;V.</p>")
    if dp == "nc4":
        return (f"<p>A lane of NC-4 codes one byte per clock. One lane and one two-lane tile are placed and routed; no bank is built. "
                f"The drawing shows an earlier plan of sixteen lanes in eight tiles. The yield model asks for {m} lanes at 0.70&nbsp;V.</p>")
    return (f"<p>A lane of NC-5 codes one byte per clock. The lane is placed and routed; no tile and no bank are built. The drawing "
            f"shows an earlier plan of sixteen lanes in eight tiles. The yield model asks for {m} lanes at 0.70&nbsp;V.</p>")


BANK_PLAIN = r"""
<p>The host sees an ordinary memory port. It sends an address and 32-byte beats and gets beats back. Behind that port the bank
stores each block in fewer bursts than it arrived in. Three kinds of block do the work.</p>
<ul>
<li>The <b>controller</b> decides for every request whether to compress, finds where the block lives in the DRAM, and moves
beats between the host, the lanes and the HBM pins.</li>
<li>The <b>lanes</b> are the codec. Each lane takes one block at a time and turns it into a shorter bit stream, or back. A lane
is slow compared with the pins, so several work side by side on different blocks.</li>
<li>Five small <b>memories</b> serve the controller. The translation cache remembers where recently used blocks are stored. The
beat buffer holds a block while its compressed size is still unknown. Two data-block cache macros and a 512 B macro serve the
mode in which the HBM stack works as a cache. All five are compiled from an 8T cell.</li>
</ul>
<p>On a write, raw beats go from the host through the controller to a lane, and the compressed beats come back and go out to the
HBM. A read runs the other way. In pass-through, beats cross a multiplexer in the controller and the lanes stay idle.</p>
<p>The bank has one supply and one clock. Nothing in it measures the speed of the die or adjusts the voltage.</p>
""" + per_dp(bank_plain_dp)

BANK_MATH = r"""
<p>The bank is sized by a rate balance. With \(n\) lanes of \(K\) bytes per clock at \(f_\text{lane}\),</p>
<div class="eqd">\[ n\,K\,f_\text{lane} \ \ge\ 31.25\ \text{GB/s} \]</div>
<p>For NC-1 at 0.70&nbsp;V the yield model gives a lane clock of 1.745&nbsp;GHz, and nine lanes move
\(9 \times 2 \times 1.745 = 31.4\) GB/s. The routed bank has eight, which at that clock would move 27.9 GB/s.</p>
<p>The controller moves one 32-byte beat per cycle. At its 0.70&nbsp;V clock of 0.4535&nbsp;GHz that is 14.5 GB/s, so the
roll-up uses three controllers per pseudo-channel. The routed bank has one.</p>
<p>The area annotation on each block is its area divided by the bank outline.</p>
"""

BANK_LOGIC = r"""
<p>This panel describes the earlier bank, built with the first controller. The reports on the bank now built do not describe
its glue logic separately.</p>
<p>Between the controller and the lanes sat a small arbiter of about 250 cells with 34 flip-flops. The controller handed it one
block and a lane number. The arbiter passed the raw beats to that lane and returned the lane's compressed beats and their count.</p>
<p>The first routed bank had no arbiter. Its wrapper tied the controller's “codec done” input to the controller's own “input
valid” output and fixed the compressed length at 67 bursts. In gate-level simulation of that netlist every compressed write
stalled, and every 512 B block was stored raw because 67 exceeds the limit of 15. The arbiter was the repair.</p>
<p>The same bank had no clock tree above the lanes, and the clock reached the farthest lane 4.71&nbsp;ns late. A clock tree,
repeaters and hold buffers were added.</p>
"""

BANK_CIRCUIT = r"""
<p>In the routed NC-1 bank the controller and its memories sit in the south row and the eight lanes are stacked above. HBM pins
are on the south edge and host pins on the north edge, so a host beat crosses the whole bank.</p>
<p>That crossing limits the clock at which the bank passes gate-level timing simulation. The host round trip through the NC-1
bank takes 3.88&nbsp;ns and has no pipeline register. The clock-gated bank passes 7 of 7 runs at 0.22&nbsp;GHz at 0.70&nbsp;V,
0.18&nbsp;GHz at 0.50&nbsp;V and 0.20&nbsp;GHz at the fast corner, with 977,062 cells carrying extracted delays. The version
without clock gating passes at 0.25, 0.20 and 0.26&nbsp;GHz. Both fail at 1.00&nbsp;GHz.</p>
<p>The NC-2 bank passes at 0.050&nbsp;GHz at 0.70&nbsp;V and 0.045&nbsp;GHz at 0.50&nbsp;V; its round trip is 18.1&nbsp;ns. In
that simulation its 144 matrix-vector macros are zero-delay models. The NC-3 bank passes 5 of 7 runs, at 0.030&nbsp;GHz at
0.70&nbsp;V. At 0.50&nbsp;V and 0.025&nbsp;GHz it fails with five hold violations of 4 to 6&nbsp;ps on two bits, and the repair
was not applied; its 544 matrix-vector macros are models.</p>
<p>These clocks are far below the lane clocks of 1.4 to 1.7&nbsp;GHz and the controller clock of 0.4535&nbsp;GHz that the
roll-up assumes at 0.70&nbsp;V. A bank that runs at those clocks needs a pipelined host path, which is not built.</p>
"""

BANK_NOTES = f"""
<p>{MEAS} <b>Area %.</b> Area of a routed block over the area of the routed bank. Lanes, tiles and the controller are placed
and routed blocks, and the memories are compiled 8T macros. Shares are given for NC-1, NC-2 and NC-3, which have a routed
bank.</p>
<p>{NONE} <b>Power %.</b> No split of bank power by block exists for the banks now built. The figures under the drawing are
whole-bank power with none, one or all lanes switched on.</p>
<p>{NONE} <b>Latency.</b> No latency by block was derived for the banks now built.</p>
<p>{MEAS} The banks of NC-1, NC-2 and NC-3 are placed and routed with no design-rule violations. Their timing simulations pass
only at 0.03 to 0.25&nbsp;GHz. No layout-versus-schematic result is reported for a bank.</p>
<p>{NONE} The routed lanes hold the 64ths coder and matrix-vector macros without clamp logic. The 1024ths coder, the
re-pipelined normaliser and the boot-time clamp exist as standalone macros and are in no bank. No bank is built for NC-4 or
NC-5, and none with the lane counts or controller counts of the roll-up.</p>
"""


# ================================================================ tile
def tile_plain_dp(dp):
    if dp in ("nc1", "nc2"):
        return f"<p>{NAME[dp]} has no tile level. Its eight lanes are placed directly in the bank.</p>"
    if dp == "nc3":
        return ("<p>NC-3 uses a four-lane tile of 337.0 × 3,637.4&nbsp;µm, 1.2257&nbsp;mm<sup>2</sup>. Four tiles make the routed "
                "bank.</p>")
    if dp == "nc4":
        return ("<p>NC-4 has a two-lane tile of 708.1 × 2,989.4&nbsp;µm, 2.1168&nbsp;mm<sup>2</sup>. It is 2.06 pseudo-channel "
                "pitches wide. No bank is built from it.</p>")
    return "<p>NC-5 has no tile. Its lane is placed and routed, and is itself 708.1&nbsp;µm wide.</p>"


TILE_PLAIN = r"""
<p>The larger design points need many lanes per pseudo-channel, and each lane is itself a large block. Placing them flat in a
bank, with their clock and their pins, is slow to route and hard to time. A tile is an intermediate step. A few lanes are placed
and routed together once, and the bank then places tiles.</p>
<p>The tile adds no function. Every lane keeps its own data pins, which are carried straight out to the tile edge. What the
tile adds is one clock entry and a buffered tree that reaches every lane at nearly the same time.</p>
""" + per_dp(tile_plain_dp)

TILE_LOGIC = r"""
<p>The cell and pin counts here are those of the earlier four-lane tile. Its netlist was four lanes and 62 standard cells.
Twenty of the cells were clock buffers: four formed a trunk that enters at the middle of the west edge, and each lane had four
branch buffers. The earlier two-lane tile had no cells of its own. The reports on the tiles now built give their size and
timing, not their cell counts.</p>
"""

TILE_CIRCUIT = r"""
<p>The four-lane tile of NC-3 passes gate-level timing simulation with clean clocks. With noise added to the clock and the
inputs it passes at 0.65&nbsp;GHz. The two-lane tile of NC-4 passes with clean clocks, and with noise at 0.275 to
0.35&nbsp;GHz.</p>
<p>Before a clock tree was added, the earlier four-lane tile's clock was one unbuffered wire whose delay to the farthest lane
was 5,680.9&nbsp;ps. That is why the tile carries a buffered tree.</p>
"""

TILE_NOTES = f"""
<p>{MEAS} The four-lane tile of NC-3 and the two-lane tile of NC-4 are placed and routed with no design-rule violations, with
clock-gated lanes, compiled 8T memories and matrix-vector macros generated from the trained weights.</p>
<p>{MODEL} The lanes inside hold the 64ths coder and no clamp logic. The lane clocks of the roll-up, 1.511 and 1.427&nbsp;GHz
at 0.70&nbsp;V, were not reached in timing simulation of a tile.</p>
<p>{NONE} The positions of the two lanes inside the NC-4 tile are not available, so the interior is not drawn and its Layout tab
shows the outline of the earlier tile only. NC-5 has no tile.</p>
"""


def tile_facts():
    out = {"outline": {}, "lanes": {}, "share": {}, "state": {}}
    for dp in DPS:
        t = SWEEP_TILE.get(dp)
        out["outline"][dp] = f"{t[0]:,.1f} × {t[1]:,.1f} µm, {t[2]:.4f} mm²" if t else None
        out["lanes"][dp] = {"nc3": "4, stacked", "nc4": "2"}.get(dp)
        out["share"][dp] = f"{100 * t[3] * SWEEP_LANE[dp][2] / t[2]:.1f}%" if t else None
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


CTRL_CLOCK = {"070": (0.4535, 2.21), "055": (0.1961, 5.10), "050": (0.1419, 7.05)}     # GHz with yield margin, period ns


def ctrl_count_table():
    rows = ""
    for v in VOLTS:
        if v not in SWEEP_VOLTS:
            rows += f'<tr data-vrow="{v}"><th>{VNAMES[v]}</th><td colspan="7" class="wrap">{NOT_EVAL}</td></tr>'
            continue
        f, t = CTRL_CLOCK[v]
        n = SWEEP_NCTRL[v]
        a7, a3 = SWEEP_CTRL_AREA[v]
        typ = {"070": "0.597", "055": "0.332", "050": "0.286"}[v]
        rows += (f'<tr data-vrow="{v}"><th>{VNAMES[v]}</th>{td(typ)}{td(f"{f:.4f}", small=f"{t:.2f} ns")}{td(n1(32 * f))}{td(n)}'
                 f'{td(n1(n * 32 * f))}{td(n2(a7))}{td(n2(a3))}</tr>')
    head = (th("Supply", n=False) + th("Typical corner", "GHz") + th("Clock used", "GHz")
            + th("One moves", "GB/s") + th("Controllers", "per pseudo-channel") + th("Together", "GB/s")
            + th("Area", "mm<sup>2</sup>, 7 nm") + th("Area", "mm<sup>2</sup>, projected 3 nm"))
    return table(head, rows)


def ctrl_corner_table():
    R_ = (("0.70 V, typical, SLVT cells", "0.597", "0.5534", "hold slack +23.1 ps"),
          ("0.55 V, typical", "0.332", "–", "not reported after the repair"),
          ("0.50 V, typical, SLVT cells", "0.286", "0.2608 or 0.277", "the two newest reports differ"),
          ("0.70 V, typical, LVT cells", "–", "0.479", ""),
          ("0.70 V, typical, RVT cells", "–", "0.381", ""),
          ("0.50 V, typical, LVT cells", "–", "0.212", ""),
          ("0.63 V, slow, 100 °C, SLVT / LVT / RVT", "–", "0.4178 / 0.3465 / 0.2567", "below the 0.4535 GHz clock used at 0.70 V"),
          ("0.50 V, slow, 85 °C, SLVT", "–", "0.1859", ""),
          ("0.50 V, slow, LVT", "–", "0.1311", "below the 0.1419 GHz clock used at 0.50 V"),
          ("0.77 V, fast", "–", "0.6708", "hold slack −1.8 ps on two flip-flops"))
    rows = "".join(f"<tr><th>{a}</th>{td(b)}{td(c)}{td(d, wrap=True)}</tr>" for a, b, c, d in R_)
    return table(th("Corner", n=False) + th("Before the last repair", "GHz") + th("After it", "GHz") + th("Note", n=False), rows)


def ctrl_power_table():
    R_ = (("One controller per pseudo-channel, 0.70 V, LVT, 90 °C, 0.580 GHz", "0.44 to 0.49 W", "activity replay, before the last repair"),
          ("The same, 0.50 V, 0.275 GHz", "0.12 to 0.13 W", "activity replay, before the last repair"),
          ("One per pseudo-channel, SLVT, 90 °C", "0.91 to 0.97 W at 0.70 V; 0.27 to 0.28 W at 0.50 V", "activity replay"),
          ("After the repair, 0.70 V, LVT, 90 °C, 0.54 GHz", "0.43 to 0.48 W", "activity replay"),
          ("After the repair, 0.50 V, 0.27 GHz", "0.13 to 0.14 W", "activity replay"),
          ("Three per pseudo-channel, 0.70 V, LVT, 90 °C", "1.21 W, 0.151 pJ/bit", "scaled from one controller, not measured with three"),
          ("Eight per pseudo-channel, 0.50 V, LVT, 90 °C", "0.69 W, 0.086 pJ/bit", "scaled from one controller"),
          ("Three per pseudo-channel, 0.70 V, SLVT, 55 °C", "1.68 W, 0.211 pJ/bit", "scaled from one controller"),
          ("Eight per pseudo-channel, 0.50 V, SLVT, 55 °C", "0.98 W, 0.123 pJ/bit", "scaled from one controller"))
    rows = "".join(f"<tr><th>{a}</th>{td(b)}{td(c, n=False)}</tr>" for a, b, c in R_)
    return table(th("Case, 32 pseudo-channels", n=False) + th("Controller power") + th("How it was obtained", n=False), rows)


def ctrl_verif_table():
    R_ = (("RTL tests", "21 of 21, before and after layout, with unknown values propagated"),
          ("Gate-level timing simulation, before the last repair", "21 of 21 at 0.70 V and 0.580 GHz and at 0.50 V and 0.275 GHz, with clean and with noisy "
           "clocks. Failed hold at the fast corner at 0.620 GHz."),
          ("Gate-level timing simulation, after the repair", "8 of 8 at 0.70 V and 0.54 GHz, 0.50 V and 0.27 GHz, and the fast corner at 0.62 GHz. "
           "The clocks are lower than before the repair. One of the two newest reports carries this result."),
          ("Data integrity", "1,644 of 1,644 beats of 256 bits, on 9 of 9 paths"),
          ("Activity windows", "7 windows, 13,617 cycles per corner"),
          ("Application replays", "74 of 74 windows of 1,500 cycles"),
          ("Co-simulation with a processor model", "1,848 of 1,848 requests completed"),
          ("Formal equivalence, RTL against the routed netlist", "proven on 33,660 of 33,660 compare points"),
          ("Layout versus schematic", "clean, 196,193 instances"),
          ("Supply drop", "3.60% at 0.70 V in one report and 4.51% in the other, for the same netlist; 0.80% and 1.45% at 0.50 V"),
          ("Antenna", "not clean: 505 nets above the ratio by one check, 191 nets by the other"),
          ("Scan", "not inserted"))
    rows = "".join(f"<tr><th>{a}</th>{td(b, wrap=True)}</tr>" for a, b in R_)
    return table(th("Check", n=False) + th("Result", n=False), rows)


CTRL_EXTRA = (
    fig("How many controllers a pseudo-channel needs",
        "A controller moves one 32-byte beat per cycle, so its clock sets its rate. The clock with yield margin is the typical-corner "
        "timing of the routed netlist divided by 1.3165, 1.6946 and 2.0154 at the three voltages. It comes from the netlist before "
        "its last repair. Every lane count, area and system run in this work uses these clocks. The areas are modelled: one "
        "controller and its five memories, times the count, for 32 pseudo-channels. A pseudo-channel needs 31.25 GB/s.", ctrl_count_table())
    + fig("Timing of the routed controller, corner by corner",
          "Static timing on extracted parasitics. The last repair fixed hold violations and added tap cells and antenna diodes; "
          "it made the netlist slower. With the same margins the repaired netlist gives about 0.420&nbsp;GHz at 0.70&nbsp;V and "
          "0.129 to 0.137&nbsp;GHz at 0.50&nbsp;V, 7% to 9% below the clocks used. Nothing downstream was recomputed.",
          ctrl_corner_table())
    + fig("Controller power",
          "From activity replays of gate-level timing simulation on the routed netlist with its memories. The clock tree takes "
          "about 10 to 11.4&nbsp;mW of the 14 to 15&nbsp;mW per pseudo-channel. Three clock-gated domains hold 24% of the clock tree, "
          "and gating them saves 0.6% to 12.5% of clock-tree power, depending on the traffic.", ctrl_power_table())
    + fig("How it was checked", "Every result is on the controller alone or on a simulation that contains it. No silicon exists.",
          ctrl_verif_table())
    + fig("The first controller: cycles and rates in RTL simulation",
          "These figures belong to the first controller, which the second replaced. Thirty-two of them at 1.20 GHz in two-state RTL "
          "simulation; rates are totals over the 32 pseudo-channels. The codec is a stand-in that returns a fixed number of bursts "
          "per block for each design point, and codec and memory answer with no delay. Burst counts are constants from the 29-file "
          "general corpus, not from the memory corpora. The measurement was not repeated for the second controller.",
          ctrl_rtl_table()))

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
<p>The controller on this page is the second one that was built, and it is the one every bank, roll-up and system run now uses.
It keeps the path above and adds a mode in which the HBM stack works as a four-way compressed cache in front of DDR5 or CXL
memory. So that one slow request does not hold up the rest, it tracks up to 32 outstanding misses, keeps four evicted blocks in
a victim buffer, merges up to four misses on the same block, and returns the word the host asked for before the rest of the
block. The cache mode has its own page.</p>
"""

CTRL_MATH = r"""
<p>The cycle counts below were measured on the first controller in RTL simulation at 1.20&nbsp;GHz. They were not repeated for
the second controller, whose clock at 0.70&nbsp;V is 0.4535&nbsp;GHz.</p>
<p>In RTL simulation with an ideal codec and memory, every transaction that was measured fits</p>
<div class="eqd">\[ \begin{aligned} T_\text{read} &= B_\text{raw} + B_\text{comp} + 11 \\ T_\text{write} &= B_\text{raw} + 2\,B_\text{comp} + 14 \end{aligned} \]</div>
<p>Both are in controller cycles. \(B_\text{raw}\) is 128 bursts for a 4 KB block and 16 for a 512 B block, and
\(B_\text{comp}\) is the compressed length in bursts. Every beat crosses the controller in one cycle. A write moves the
compressed beats twice, once from the lane into the buffer and once out to the HBM.</p>
<p>For the second controller the rate that matters is beats per second. One controller moves 32 bytes per cycle, which is
\(32 \times 0.4535 = 14.5\) GB/s at 0.70&nbsp;V. A pseudo-channel needs 31.25 GB/s, or 0.977 beats per nanosecond, so the roll-up
uses three controllers at 0.70&nbsp;V, six at 0.55&nbsp;V and eight at 0.50&nbsp;V.</p>
"""

CTRL_LOGIC = r"""
<p>The routed netlist has 15,365 flip-flops. Of these, 11,964 (77.87%) are clocked all the time. The other 3,401 sit in three
clock-gated domains: 1,600 in the table of outstanding misses, 1,465 in the cache queue and 336 in the victim buffer.</p>
<p>The cache mode uses a data-block cache of 32 KB in two banks, held in two compiled memories. The translation cache, the beat
buffer and a 512 B macro complete the set of five memories beside the controller.</p>
<p>Synthesis gave 161,871 cells. The RTL was simulated with 21 tests before and after layout, and the routed netlist is proven
equivalent to the RTL.</p>
<p><b>The first controller.</b> The controller that this one replaced was a single finite-state machine with 21 states that
handled one transaction at a time. It was 155.52 × 69.12&nbsp;µm with 25,509 cells and 4,473 flip-flops and reached
1.451&nbsp;GHz at the typical corner. It had the table, the translation cache, the allocator, the beat buffer and the three
modes, and no cache mode. It also took a delay code from a replica delay line, which the design no longer has. The pages for the
translation table, the translation cache, the beat buffer, the allocator and Tri-Mode describe those parts as the first
controller's RTL defines them. A first cache controller was also built on its own, 110.592 × 144.720&nbsp;µm with 6,516
flip-flops at 0.754&nbsp;GHz, before the two were merged into the present block.</p>
"""

CTRL_CIRCUIT = r"""
<p>The block is 259.200 × 237.600&nbsp;µm, 61,585.92&nbsp;µm<sup>2</sup>, placed and routed with no design-rule violations.
Thirty-two of them take 1.9707&nbsp;mm<sup>2</sup>, or 2.3649&nbsp;mm<sup>2</sup> with a halo. Cell area is
24,405&nbsp;µm<sup>2</sup>, a utilisation of 40%, and the block has 5,600 pins. After the last repair the netlist has 177,449
cells by one audit and 177,653 by another, plus 18,540 antenna diodes and 100,280 tap cells. The layout-versus-schematic check
counts 196,193 instances and 1,890,208 transistors.</p>
<p>Its five memories are compiled from an 8T cell and take 25,138.3&nbsp;µm<sup>2</sup> per pseudo-channel, 0.8044&nbsp;mm<sup>2</sup>
for 32, which is 1.24 times the area of the 6T versions they replaced. They leak 348.93&nbsp;µW per pseudo-channel at
0.70&nbsp;V and 90&nbsp;°C and 119.87&nbsp;µW at 0.50&nbsp;V.</p>
<p>At the typical corner at 0.70&nbsp;V the repaired netlist reaches 0.5534&nbsp;GHz. Before the repair it reached
0.597&nbsp;GHz, and the clocks used everywhere else are derived from that earlier figure. The repair raised wire capacitance
from 376.74 to 392.86&nbsp;pF.</p>
<p>The supply drop at 0.70&nbsp;V is 25.20&nbsp;mV (3.60%) in one report and 31.60&nbsp;mV (4.51%) in the other, on 30 bumps at
a pitch of 55&nbsp;µm. At the fast corner two flip-flops miss hold by 1.8&nbsp;ps. The antenna check is not clean.</p>
"""

CTRL_NOTES = f"""
<p>{MEAS} Size, cell counts, timing, supply drop and the checks in the table come from the placed and routed block. Power comes
from activity replays of timing simulation on that block. No silicon exists.</p>
<p>{MODEL} The clock the rest of the work uses is stale. All system runs, lane counts and areas assume 0.4535, 0.1961 and
0.1419&nbsp;GHz, derived from typical-corner timing of 0.597, 0.332 and 0.286&nbsp;GHz before the last repair. The repaired
netlist closes at 0.5534&nbsp;GHz at 0.70&nbsp;V and at 0.2608 or 0.277&nbsp;GHz at 0.50&nbsp;V, depending on the report. With
the same margins that is about 0.420 and 0.129 to 0.137&nbsp;GHz, 7% to 9% lower. Three controllers at 0.420&nbsp;GHz move 1.26
beats per nanosecond and eight at 0.129&nbsp;GHz move 1.04, against 0.977 needed, so the counts of three and eight probably
hold with less headroom. Nothing downstream was recomputed.</p>
<p>{MODEL} Two further gaps. The slow corners, 0.4178&nbsp;GHz at 0.63&nbsp;V and 0.1859&nbsp;GHz at 0.50&nbsp;V, are below the
clocks used. And the power figures are for LVT cells while the clock is that of the faster SLVT cells: an LVT controller
reaches 0.479&nbsp;GHz at the typical corner at 0.70&nbsp;V, barely above 0.4535 and with no margin.</p>
<p>{MODEL} Controller power and area for three, six or eight per pseudo-channel are scaled from one. No bank with more than
one controller is laid out.</p>
<p>{NONE} No area or power breakdown of the block by sub-block exists, so the blocks in the drawing carry no percentages. Scan
was not inserted.</p>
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
<li>The low three bits of the block number are the slot. The remaining bits are the line number: 18 bits in 512 B mode and 15
in 4 KB mode.</li>
<li>The line's address in the DRAM is the table base plus the line number, with the mode bit placed above it. The two modes
therefore use separate halves of the table region.</li>
<li>The line is requested from the translation cache. Only a miss reads it from the DRAM, with one access of one burst.</li>
<li>The descriptor in the selected slot gives the HBM command: slab and offset form the address, and the length is the burst count.</li>
</ol>
<p>A write changes the descriptor in the cached line and marks the line dirty. The line goes back to the DRAM only when the
cache evicts it.</p>
"""

BTT_NOTES = f"""
<p>{MEAS} Field positions, widths and the address arithmetic are those of the first controller's RTL, which was simulated at
RTL and at gate level. The table has no hardware of its own: it is data in the DRAM, and its logic is part of the controller macro.</p>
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
              + th("Mean added time", "unloaded: miss rate × 35 ns") + th("Hit rate, 512 B mode") + th("Table traffic", "share of pin bytes")
              + th("Mean added time", "unloaded: miss rate × 35 ns"), rows)
    return (fig("Hit rate in the 32-pseudo-channel replay",
                "Trace replay over 32 pseudo-channels. The working sets of these traces are 274 to 787 MB, so the cache as built "
                "reaches 59% of the mean working set in 4 KB mode. “Worst” is the lowest of 21 workloads.", a)
            + fig("Hit rate when the working set is far larger than the reach",
                  "The same study with the cache sized as a fraction of each trace's table. The rows at 0.5% and 1% correspond to a "
                  "stack-sized working set. The traffic and time columns are analytic estimates. In the timing simulation at 25% "
                  "load the table component averages 53.8 ns per read at a 2.6% miss rate, about 2 µs per miss.", b))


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
<p>The comparators, the hit logic and the replacement flip-flops are standard cells inside the controller. The arrays are a
separate memory beside it.</p>
<p>In the bank now built that memory is a compiled macro of 16 KB with an 8T cell, 7,278.3&nbsp;µm<sup>2</sup>. A 9 KB macro
of 4,735.6&nbsp;µm<sup>2</sup> was compiled as well. The cell is 0.037908&nbsp;µm<sup>2</sup>, 1.300 times the 6T cell it
replaced, and the macros pass layout versus schematic. Their margins come from circuit simulation, not from silicon.</p>
<p>The arrays described under Logic, 64 × 72 bits of tags and 256 × 256 bits of data, are those of the first controller's
RTL, which needed 8.5625 KB. The first sizing of this memory was an area model of 9.125 KB with a 6T cell.</p>
"""

MTC_NOTES = f"""
<p>{MODEL} Hit rates come from replaying memory traces through a model of the first controller's cache of 256 lines. They were
not repeated for the 16 KB memory of the controller now built. In the main run the cache as built hits
97.41% of lookups in 4 KB mode and 90.43% in 512 B mode, and table traffic is 0.087% of pin bytes.</p>
<p>{MODEL} Those traces have working sets of a few hundred megabytes. When the same study shrinks the cache to 0.5% or 1% of
the working set, which is the situation of a full stack, the hit rate is 80% to 83% in 4 KB mode and 78.9% to 82.6% in 512 B
mode.</p>
<p>{MODEL} Splitting one cache among the two, three or six controllers used at lower voltage changes the 4 KB hit rate by at
most 0.36 percentage points at the built total size of 8 KB, and by at most 0.51 at half that size.</p>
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
<p>The memory is a compiled macro of 256 words × 256 bits with an 8T cell, 3,583.2&nbsp;µm<sup>2</sup>. It replaced a 6T
version that was first sized as an area model of 2,996.3&nbsp;µm<sup>2</sup>. The macro passes layout versus schematic; its
margins come from circuit simulation, not from silicon.</p>
<p>The control logic, the comparator, the multiplexer and the skid register are standard cells inside the placed and routed
controller.</p>
<p>In gate-level timing simulation the NC-1 bank now built passes at 0.22&nbsp;GHz at 0.70&nbsp;V, limited by the host path
through the bank.</p>
"""

BUF_NOTES = f"""
<p>{MEAS} The behaviour described is that of the first controller's RTL, simulated at RTL and at gate level against a
behavioural model of the memory. The second controller keeps a beat buffer of the same size.</p>
<p>{MEAS} The memory is a compiled 8T macro. In the routed NC-1 bank it covers 0.43% of the area.</p>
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
    head = (th("Design point", n=False) + th("Log policy", "4 KB, modelled compaction at 50%") + th("Size classes", "4 KB, steady state")
            + th("Size classes", "4 KB, exact footprint") + th("Size-class loss", "4 KB, steady state") + th("Size classes", "512 B, steady state")
            + th("Size classes", "512 B, exact footprint"))
    return table(head, rows)


SLAB_EXTRA = (
    fig("From compression ratio to net capacity, 4 KB blocks",
        "Capacity simulation of the log-structured write policy with a modelled compactor that cleans a slab at 50% dead bursts; "
        "compaction is not implemented in hardware. Harmonic mean over 20 CPU workloads, "
        "on-chip placement at 0.70 V. Baselines are software compressors on the same pages with the same allocator. Held out "
        "means the whole workload was excluded from training. Held-out capacities do not use held-out size distributions: each "
        "workload's distribution of block sizes from the seen case is scaled by one factor to its held-out mean.", waterfall_table("4kb"))
    + fig("The same in 512 B blocks",
          "Rounding to whole bursts costs more when a block is only 16 bursts long, and slab losses cost less.", waterfall_table("512b"))
    + fig("When to compact",
          "Net capacity in 4 KB mode against the share of dead bursts at which a slab is cleaned up, with the extra writes that "
          "the cleaning causes. The RTL raises its request at 50%.", threshold_table())
    + fig("Size classes instead of a log",
          "The size-class policy: 32 slot sizes from 4 to 128 bursts for 4 KB blocks and 16 exact sizes of 1 to 16 bursts for "
          "512 B blocks. It is implemented in the placed and routed first controller; the capacities here are simulated. Steady "
          "state leaves out partly filled slabs; exact footprint counts them.", sizeclass_table()))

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
<p>{MEAS} The three write cases and the request at 1,024 dead bursts are in the first controller's RTL and were exercised in
RTL and gate-level simulation.</p>
<p>{MODEL} All capacity figures are from simulation. At the 50% threshold 98.7% of NC-1's overwrites land in place, writes grow
by a factor of 1.004, and an average workload sees 642.8 compactions. Two workloads end below 1.0× at that setting, at 0.77×
and 0.87×. Compacting at 15% recovers 2.03× for NC-1 with 1.036× writes.</p>
<p>{MODEL} With 32 slot sizes NC-1 reaches 2.13× in steady state and 2.04× on the exact footprint of 32 pseudo-channels. On
the first, smaller traces the same policy read 0.88×, because 32 pseudo-channels times 32 partly filled 64 KB slabs outweighed
the data. Its write amplification of 1.000 is a constant of that model.</p>
<p>{MEAS} A size-class allocator was added to the controller within its existing outline, after the capacity study found it raises net capacity for NC-1 at 4 KB from 1.68× to 2.13×. It keeps about 256 B of state per channel, uses 32 classes at 4 KB and 16 at 512 B, and stores each block's exact transfer length. It is in the placed and routed first controller, which passes gate-level timing simulation. Compaction exists in the model only. The reports on the second controller do not describe its allocator separately.</p>
"""


# ================================================================ Tri-Mode
def decode_ns(dp, v, key):
    """Decode time of the latency formula: the roll-up's cycle count over the yield-model lane clock."""
    return P[dp]["latency_ns"][key] / SWEEP_ROLL[dp][v][0]


def trimode_table(dp):
    L = P[dp]["latency_ns"]
    rows = ""
    for v in VOLTS:
        if v not in SWEEP_VOLTS:
            rows += f'<tr data-vrow="{v}"><th>{VNAMES[v]}</th><td colspan="4" class="wrap">{NOT_EVAL}</td></tr>'
            continue
        rows += (f'<tr data-vrow="{v}"><th>{VNAMES[v]}</th>{td(n3(SWEEP_ROLL[dp][v][0]))}'
                 f'{td(n2(CTRL_CLOCK[v][1]))}{td(n1(decode_ns(dp, v, "cycles_512b")))}{td(n1(decode_ns(dp, v, "cycles_4kb_one_lane")))}</tr>')
    c512, c4k = L["cycles_512b"], L["cycles_4kb_one_lane"]
    head = (th("Supply", n=False) + th("Lane clock", "GHz, yield model") + th("One controller cycle", "ns") + th("Decode 512 B", f"ns, {c512} cycles")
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
        subfig("What each mode costs in time: NC-1 at 0.70 V, earlier model", g["x-tri-mode-time"],
               "The earlier bank-level latency model for one read: HBM access, lookup, codec. It was made for the first controller with a "
               "lane clock of 2.021 GHz, and assumes a cache hit, 35.0 ns for the HBM access and a lane pipeline of 15 cycles. It was not "
               "redone for the fixed clock. The last row cuts the 4 KB block into eight 512 B pieces decoded on eight lanes at once, which "
               "exists in the model only.")
        + fig("Decode time at each static operating point",
              "Codec only, from a formula: bytes divided by bytes per clock, plus the pipeline depth, divided by the lane clock of the "
              "yield model. It uses a slower clock and a deeper pipeline than the chart above, so its 512 B figure for NC-1 at 0.70 V is "
              "167.3 ns where the chart has 134.1 ns. The clocks are modelled; no lane was simulated at them.", per_dp(trimode_table))
        + fig("What each mode returns",
              "Capacity simulation on the CPU memory corpus, workloads seen in training, with the log-structured write policy and a "
              "modelled compactor that is not implemented in hardware. Raw ratio is the "
              "compressor alone; net capacity is after burst rounding, the table and slab losses.", trimode_return_table()))


TRI_PLAIN = r"""
<p>The codec predicts each byte from the bytes before it, so a block is decoded strictly in order, one or two bytes per clock.
The time to decode grows with the block. For <span data-dpname></span> at <span data-vname></span> the latency formula gives
<span data-fill="tri-mode.d512.{dp}.{v}"></span> for a 512 B block and <span data-fill="tri-mode.d4k.{dp}.{v}"></span> for a 4 KB
block on one lane. The HBM access itself is taken as 35&nbsp;ns. An uncompressed read pays none of the decode time.</p>
<p>Larger blocks give more back. They compress somewhat better, they need one table entry where eight small blocks need
eight, and they lose less to rounding up to whole bursts. So waiting and saving pull in opposite directions, and the right
balance differs between a latency-critical structure, a cold data page, and a product that wants its memory to behave exactly
as before.</p>
<p>Tri-Mode gives every request one of three treatments.</p>
<ul>
<li><b>Pass-through.</b> The block is stored and read as it is. In RTL simulation of the first controller it cost one
controller cycle and returned nothing. One cycle of the present controller is 2.21&nbsp;ns at 0.70&nbsp;V. The host round trip
through the routed NC-1 bank takes 3.88&nbsp;ns and has no pipeline register, which is why that bank passes timing simulation
only at 0.22&nbsp;GHz.</li>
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
the lane clock. For NC-1 at 0.70&nbsp;V the formula uses \(K = 2\), \(D = 36\) and the yield-model clock of 1.745&nbsp;GHz: \((256 + 36)/1.745 = 167.3\)
ns for 512 B and \((2048 + 36)/1.745 = 1{,}194\) ns for 4 KB.</p>
<p>Pass-through adds one controller cycle, \(1/f_\text{ctrl}\), which is 2.21&nbsp;ns at 0.4535&nbsp;GHz.</p>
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
<p>The multiplexer is combinational and the path it opens runs from one edge of the bank to the other. In the routed NC-1
bank the host round trip takes 3.88&nbsp;ns. Deeper banks lengthen it unless a register is added: the NC-2 bank's round trip is
18.1&nbsp;ns.</p>
<p>In pass-through the lanes are clock gated. A clock-gated NC-1 lane draws 0.551&nbsp;mW at 0.50&nbsp;V against 11.51&nbsp;mW
when it codes. On the routed NC-1 top level with no lane switched on, an activity replay at 0.50&nbsp;V and 0.18&nbsp;GHz gives
0.270&nbsp;W for all 32 pseudo-channels. In the power roll-up at 1 TB/s the NC-1 chip in pass-through draws 2.42 to
2.51&nbsp;W at 0.70&nbsp;V and 7&nbsp;nm, of which the three controllers per pseudo-channel are 1.21&nbsp;W.</p>
"""

TRI_NOTES = f"""
<p>{MEAS} Mode selection and pass-through were verified in RTL simulation of the first controller: one added cycle, and no
activity of the clock enable, the cache, the buffer or the codec over 76,480 pass-through cycles. The clock-gating figures are
from activity replays on routed netlists.</p>
<p>{MODEL} Decode times are a formula with modelled lane clocks. The system runs on GPU kernels assume shorter decode
latencies, 14, 22, 30, 34 and 42&nbsp;ns for NC-1 to NC-5, than this formula gives for a 512 B block. The two were not
reconciled. The pipeline depth is 36 cycles in the formula, 15 in the earlier bank-level latency model, and 31 in gate-level
simulation of the earlier routed NC-1 lane. For NC-2 and NC-3 the roll-up assumes 55 and
38 cycles, and the structural lane netlists that were routed show 87 and 97.</p>
<p>{MODEL} Ratios and capacities come from a software arithmetic coder and a capacity simulation on the CPU memory corpus.
On workloads held out of training the returns are lower: 1.46× net capacity for NC-1 at 4 KB against 1.77× for software
zstd&nbsp;−19 on the same pages. Held-out capacities do not use held-out size distributions: each workload's distribution of
block sizes from the seen case is scaled by one factor to its held-out mean.</p>
<p>{MODEL} No policy for choosing among the three modes was evaluated. In the earlier processor-system study with the stack as
main memory, run with the first controller, the mode was picked for each workload after the runs. With the working set inside the memory, that choice ran 11% faster
than uncompressed memory for NC-1 in the larger sizing, and the same choice over LZ4 or zstd&nbsp;−3 gave 10%. 512 B was never
the pick, every fixed compressed mode was slower than uncompressed memory (best 0.94 times), and pass-through cost 1.4%.
Compression paid when the working set was larger than the memory: 2.20 times for NC-1 at 4 KB with a 72 GB working set.</p>
<p>{MODEL} The default mode when no region matches is 4 KB in the RTL. One summary of the design states 512 B. The RTL is what
was verified.</p>
"""


# ================================================================ N-way interleaving
NWAY_EXTRA = fig(
    "The arrangement at each static operating point",
    "One row per supply voltage that was evaluated. The number of controllers is fixed for a chip built for that voltage; "
    "nothing changes it at run time. The clocks come from the controller netlist before its last repair, divided by the yield "
    "margin. The areas are modelled: one controller and its five memories, times the count, for 32 pseudo-channels. A "
    "pseudo-channel needs 31.25 GB/s. The routed banks hold one controller.",
    ctrl_count_table())

NWAY_PLAIN = r"""
<p>Lowering the supply saves energy and slows every gate. The lanes cope by multiplying, with more lanes that are each slower.
The controller cannot do the same by itself, because it moves one 32-byte beat per clock. The present controller is clocked at
0.4535&nbsp;GHz at 0.70&nbsp;V, which is 14.5 GB/s against the 31.25 GB/s that a pseudo-channel must carry. One controller is
therefore not enough at any supply voltage.</p>
<p>The design uses several controllers per pseudo-channel on the one supply: 3 at 0.70&nbsp;V, 6 at 0.55&nbsp;V and 8 at
0.50&nbsp;V. Three other remedies were considered for the first controller: a separate 0.70&nbsp;V supply with level shifters
towards the lanes, another pipeline stage, or a datapath of 512 bits. Each changes the hardened block or the power grid.</p>
<p>Each copy owns some of the pseudo-channel's 16 DRAM banks, its own slabs and its own part of the translation table, so two
copies never touch the same data. A request is steered by a number computed from its block address, and responses are merged
in turn.</p>
<p>These are static operating points. A chip is built for one voltage with the number of controllers that voltage needs.
Nothing switches voltage, clock or controller count at run time.</p>
"""

NWAY_MATH = r"""
<p>The number of controllers must restore the beat rate:</p>
<div class="eqd">\[ N \times 32\ \text{B} \times f_\text{ctrl} \ \ge\ 31.25\ \text{GB/s} \]</div>
<p>With the clocks used, \(3 \times 32 \times 0.4535 = 43.5\), \(6 \times 32 \times 0.1961 = 37.7\) and
\(8 \times 32 \times 0.1419 = 36.3\) GB/s.</p>
<p>The controllers and their memories take 6.72, 12.63 and 16.57&nbsp;mm<sup>2</sup> over 32 pseudo-channels at 7&nbsp;nm for
\(N\) = 3, 6 and 8, and a projected 2.10, 3.94 and 5.17&nbsp;mm<sup>2</sup> at 3&nbsp;nm.</p>
<p>In the wrapper written for the first controller, a request with block address \(a\) went to controller</p>
<div class="eqd">\[ s = \big(a[3{:}0] \oplus a[9{:}6]\big) \bmod N \]</div>
"""

NWAY_LOGIC = r"""
<p>The wrapper was written and simulated for the first controller. It leaves the controller untouched. It adds a demultiplexer
that steers each request by the number above, a round-robin arbiter that merges the responses, and two offsets per controller
for its slabs and its table lines. It was simulated as two-state RTL for one, two, three and six copies: 47,844 beats with no
data error and no response out of order.</p>
<p>The system runs of the present design instantiate three copies of the present controller's RTL per pseudo-channel: six
instances for two simulated channels in the CPU runs, and eight channels in the GPU runs.</p>
<p>Each controller has its own translation cache. In the earlier trace replay, dividing a fixed cache budget among the
controllers changed the 4 KB hit rate by at most 0.36 percentage points at a total size of 8 KB.</p>
"""

NWAY_CIRCUIT = r"""
<p>Everything stays on one supply rail. There are no level shifters and no second power grid, and the hardened controller
is reused as it is.</p>
<p>The clocks are the controller's typical-corner timing divided by a yield margin of 1.3165, 1.6946 and 2.0154 at 0.70, 0.55
and 0.50&nbsp;V. They come from the netlist before its last repair. The repaired netlist is 7% to 9% slower, and the counts were
not recomputed. By the same arithmetic three controllers at 0.70&nbsp;V would still exceed the rate needed with the
repaired timing, and so would eight at 0.50&nbsp;V, with less headroom.</p>
<p>Scaled from one controller, three per pseudo-channel draw 1.21&nbsp;W at 0.70&nbsp;V and eight draw 0.69&nbsp;W at
0.50&nbsp;V, for 32 pseudo-channels with LVT cells at 90&nbsp;°C. That is 0.151 and 0.086&nbsp;pJ/bit.</p>
<p>No netlist with more than one controller was timed.</p>
"""

NWAY_NOTES = f"""
<p>{MEAS} Glue that merges N controllers onto one channel is placed and routed as four macros, for N of 2, 3, 4 and 6, with no rule violations. They were built for the first controller. No glue macro exists for eight, the count the roll-up uses at 0.50&nbsp;V.</p>
<p>{NONE} No layout contains more than one controller. The south row of a bank with three, six or eight controllers and their memories is not floorplanned. In the drawing only one controller is solid.</p>
<p>{MODEL} Controller counts, area and power per pseudo-channel are arithmetic on one routed controller and its memories.</p>
<p>{MEAS} The wrapper RTL of the first controller was simulated functionally. The system runs with three copies of the present controller are co-simulations of its RTL.</p>
<p>{NONE} How the slower beat streams of N controllers are merged onto pins that still run at
9.6&nbsp;Gb/s is not designed.</p>
"""


# ================================================================ facts and annotations
def per_v(fn):
    return {v: fn(v) for v in VOLTS}


def _share(dp, key):
    parts, total = bank_parts(dp)
    for k, name, n, size, a, what in parts:
        if k == key:
            return pct(100 * a / total) + "%"
    return None


def _gate(dp):
    if dp in GATE_BANK:
        n, b0, b1, ball = GATE_BANK[dp]
        return f"{b0:.2f} mW with no lane on, {ball:,.2f} mW with all {n}"
    return None


FACTS = {
    "system": {
        "area": {dp: vv(lambda v: f"{SWEEP_ROLL[dp][v][4]:,.1f} mm²") for dp in DPS},
        "area3": {dp: vv(lambda v: f"{SWEEP_ROLL[dp][v][5]:,.1f} mm²") for dp in DPS},
        "phy": {dp: vv(lambda v: ratio(SWEEP_ROLL[dp][v][4] / 16)) for dp in DPS},
        "lanes": {dp: vv(lambda v: f"{SWEEP_ROLL[dp][v][2]} lanes, {SWEEP_NCTRL[v]} controllers") for dp in DPS},
        "watts": {dp: vv(lambda v: f"{SWEEP_POWER[dp][v][0]:,.1f} W ({SWEEP_POWER[dp][v][2]:,.1f} W projected to 3 nm)") for dp in DPS},
        "energy": {dp: vv(lambda v: f"{SWEEP_POWER[dp][v][1]:,.2f} pJ/bit ({SWEEP_POWER[dp][v][3]:,.2f} projected to 3 nm)") for dp in DPS},
        "be": {dp: f'{P[dp]["break_even_pj_per_bit"]:.2f} pJ/bit' for dp in DPS},
        "bpb": {dp: f'{P[dp]["break_even_bpb_used"]:.2f} bpb' for dp in DPS},
        "cap": {dp: f'{CS["4kb"][dp]["net"]:.2f}× ({CS["4kb"][dp]["unseen_net"]:.2f}× on held-out workloads)' for dp in DPS},
        "pin": {dp: per_v(lambda v: f'{P[dp]["system_sim"]["on_chip"]["pin_bandwidth_x"][v]:.2f}×') for dp in DPS},
        "pin_io": {dp: per_v(lambda v: f'{P[dp]["system_sim"]["io_chiplet"]["pin_bandwidth_x"][v]:.2f}×') for dp in DPS},
    },
    "chip": {
        "lanes": {dp: vv(lambda v: f"{SWEEP_ROLL[dp][v][2]} ({SWEEP_ROLL[dp][v][3]} without the clamp)") for dp in DPS},
        "total": {dp: vv(lambda v: f"{32 * SWEEP_ROLL[dp][v][2]:,}") for dp in DPS},
        "n": vv(lambda v: str(SWEEP_NCTRL[v])),
        "clock": {dp: vv(lambda v: f"{SWEEP_ROLL[dp][v][0]:.3f} GHz ({SWEEP_ROLL[dp][v][1]:.3f} GHz without the clamp)") for dp in DPS},
        "area": {dp: vv(lambda v: f"{SWEEP_ROLL[dp][v][4]:,.1f} mm² ({SWEEP_ROLL[dp][v][5]:,.1f} mm² projected to 3 nm)") for dp in DPS},
        "built": {dp: (lambda t: f"{t[0]:.3f} × {t[1]:.3f} mm, {t[2]:.2f} mm², {t[3]} lanes" if t else "none")(SWEEP_TOP.get(dp)) for dp in DPS},
        "state": {dp: STATE[("chip", dp)][1] for dp in DPS},
    },
    "bank": {
        "outline": {dp: (lambda b: f"{b[0]:,.1f} × {b[1]:,.1f} µm" if b else "no bank built")(SWEEP_BANK.get(dp)) for dp in DPS},
        "area": {dp: (lambda b: f"{b[2]:.4f} mm²" if b else None)(SWEEP_BANK.get(dp)) for dp in DPS},
        "placed": {dp: {"nc1": "8", "nc2": "8", "nc3": "16, in 4 four-lane tiles", "nc4": "none", "nc5": "none"}[dp] for dp in DPS},
        "lanes": {dp: vv(lambda v: str(SWEEP_ROLL[dp][v][2])) for dp in DPS},
        "n": vv(lambda v: f"{SWEEP_NCTRL[v]} controllers"),
        "lane_share": {dp: _share(dp, "lanes") for dp in DPS},
        "ctrl_share": {dp: _share(dp, "ctrl") for dp in DPS},
        "gate": {dp: _gate(dp) for dp in DPS},
        "state": {dp: STATE[("bank", dp)][1] for dp in DPS},
    },
    "tile": tile_facts(),
    "controller": {
        "macro": "259.2 × 237.6 µm, 61,585.92 µm²",
        "cells": "177,449 cells and 18,540 antenna diodes; 15,365 flip-flops",
        "mem": "five 8T macros, 25,138.3 µm²",
        "fmax": "0.5534 GHz (0.597 GHz before the last repair)",
        "clock": vv(lambda v: f"{CTRL_CLOCK[v][0]:.4f} GHz, {CTRL_CLOCK[v][1]:.2f} ns"),
        "n": vv(lambda v: f"{SWEEP_NCTRL[v]}, moving {SWEEP_NCTRL[v] * 32 * CTRL_CLOCK[v][0]:.1f} GB/s together"),
        "area": vv(lambda v: f"{SWEEP_CTRL_AREA[v][0]:.2f} mm² ({SWEEP_CTRL_AREA[v][1]:.2f} mm² projected to 3 nm)"),
    },
    "tri-mode": {
        "d512": {dp: vv(lambda v: f'{decode_ns(dp, v, "cycles_512b"):,.1f} ns') for dp in DPS},
        "d4k": {dp: vv(lambda v: f'{decode_ns(dp, v, "cycles_4kb_one_lane"):,.1f} ns') for dp in DPS},
    },
}


def bank_ann():
    out = {}
    for dp in DPS:
        parts, total = bank_parts(dp)
        if not parts:
            continue
        boxes = {k: {"area": pct(100 * a / total)} for k, name, n, size, a, what in parts if k != "mem"}
        for k in ("mtc", "buf", "dbc"):
            boxes[k] = {"area": pct(100 * MEM_UM2[k] / total)}
        out[dp] = {"*": boxes}
    return out


ANN = {"bank": bank_ann()}
ALIAS = {"placement": "system", "shoreline": "chip", "pc-bank": "bank", "translation-cache": "mtc", "passthrough": "tri-mode",
         "mode-resolver": "tri-mode", "nway": "interleave", "allocator": "slab-allocator"}


CACHE_PLAIN = r"""
<p>The first controller treats the HBM stack as main memory and compresses every block that is written. The second controller
can also run the stack as a <em>cache</em> in front of slower DDR5 or CXL memory. The operating system does not see it.</p>
<p>The cache compresses nothing on the way in. A 64 B line that misses is fetched from the backing store and stored raw. Only
when a set of the cache runs out of room is its oldest raw block compressed, in the background, so that the set can hold more
pages. A set holds eight 4 KB pages raw and up to 64 when they are compressed.</p>
<p>Each 512 B block keeps one valid bit and one dirty bit per 64 B line. A miss fetches one line, not the whole block, and an
eviction writes back only the lines that changed. A small filter keeps pages that have missed fewer than K times out of the
cache and serves them from the backing store directly.</p>
<p>Compression is not always worth its cost. The stack is divided into 64 MB chunks, and a small circuit decides for each chunk
whether it runs in this compressed mode or as a plain direct-mapped cache of 64 B lines with the codec lanes clock-gated.</p>
"""

CACHE_MATH = r"""
<p>The mode of a chunk is chosen by comparing one cost for each mode, measured on two leader chunks that are held one in each
mode. The cost is the largest of three terms:</p>
<div class="eqd">\[ \text{cost} = \max\left( \frac{\bar{t}_{\text{read}}}{\text{overlapping misses}},\;
\frac{N_{\text{cores}}\,\bar{b}_{\text{HBM}}}{B_{\text{HBM}}},\; \frac{N_{\text{cores}}\,\bar{b}_{\text{backing}}}{B_{\text{backing}}} \right) \]</div>
<p>The first term is latency, the second is HBM traffic against HBM bandwidth (tag probes included), the third is backing-store
traffic against its bandwidth. The other chunks move toward the cheaper mode one at a time. The filter threshold K is chosen
the same way, by set duelling between K = 1 and K = 4.</p>
<p>In the cycle model of the second controller, on DDR5 with a working set twice the HBM, the compressed-mode organisation with
the codec off runs at 0.81× of the direct-mapped cache, 1.03× with NC-3, and 1.11× with the mode choice. The RTL gives the
opposite ordering for the first two, and the two have not been reconciled.</p>
"""

CACHE_LOGIC = r"""
<p>Tags live in the HBM itself: 1,024 B per set, made of a 128 B vector of 15-bit hashes and a 16 B descriptor per page. A
512-entry metadata cache per channel (16 KB of SRAM) answers most lookups in 2 ns; on its miss the controller reads four
bursts and then one from HBM. Tags and slab tails take 4.0% of the stack.</p>
<p>A decoded-block cache of two 16 KB banks per channel holds blocks that have already been decoded and takes writes. The
second controller keeps 32 requests outstanding per channel, compresses victims from a queue of four, and returns the missed
line before the rest of its block. The first controller served one request at a time, which is why its RTL ran slower than the
uncompressed cache when every chunk was compressed.</p>
"""

CACHE_NOTES = f"""
<p>{MEAS} With the RTL of the second controller compiled into the processor simulation, every design point is 1.24× to 1.25× faster
than the direct-mapped mode of the same RTL on 21 CPU workloads in front of DDR5, with a working set twice the HBM, and
1.93× to 1.96× on CXL. These runs use the final controller at 0.4535 GHz, three per channel, and the 1024ths coder's
ratios. These runs compress every chunk; the mode choice was not on. The same cache organisation with its codec switched off is
faster: the design points reach 0.87× of it on DDR5 and 0.91× to 0.92× on CXL. With the mode choice on, run only on an
earlier RTL for NC-3, the result is 0.88× of the codec-off organisation on DDR5 and 1.01× on CXL. The mode choice selects
between the compressed mode and the direct-mapped mode and cannot select the codec-off organisation. A scoreboard compared 1,644 beats returned by that RTL with a reference
memory over nine data paths and found no mismatch; the codec in that test is a bus model.</p>
<p>{MODEL} The table on this page, the sweeps and the comparison with classical compressors are from a behavioural model
or a cycle model, which show a gain from compression that the RTL does not. With ratios from models that never saw the workload, NC-3 keeps 1.06× on DDR5 and 1.16×
on CXL at that size, and every design point is below 1.0× at three times the HBM.</p>
<p>{MODEL} The traces touch about 4 MB each, and the cache and its structures are scaled down to match. Figures with the mode
choice from the behavioural model are projected from 32 simulated chunks to 576. The second controller is not laid out yet.</p>
"""

CACHE_EXTRA = (
    fig("Speedup over the direct-mapped cache, mode chosen per chunk",
        "Geometric mean of 21 CPU workloads. Working set as a multiple of the HBM. Behavioural model of the first controller with "
        "the codec held to the capacity regime; ratios of workloads seen in training.",
        table("".join([th("Design point and place", n=False), th("DDR5", "1.0×"), th("DDR5", "2.0×"), th("DDR5", "3.0×"),
               th("CXL", "1.0×"), th("CXL", "2.0×"), th("CXL", "3.0×")]),
              "".join("<tr>" + td(r[0], n=False) + "".join(td(x) for x in r[1:]) + "</tr>" for r in [
                  ("NC-1, compute die, 0.70 V", "1.13×", "1.15×", "1.00×", "1.97×", "1.52×", "1.02×"),
                  ("NC-2, base die, 0.50 V", "1.14×", "1.14×", "1.04×", "1.95×", "1.52×", "1.14×"),
                  ("NC-3, I/O chiplet, 0.70 V", "1.15×", "1.16×", "1.09×", "2.08×", "1.58×", "1.26×")])))
)

# ================================================================ nodes
def nodes():
    g = D.build()

    def interleave_stage(dp):
        return "".join(
            f'<div data-vshow="{v}">' + (g[f"x-interleave-{v}-{dp}"].svg(mode="explorer") if v in SWEEP_VOLTS else
                                         f'<div class="notin"><strong>{VNAMES[v]}.</strong> {NOT_EVAL}</div>') + "</div>" for v in VOLTS)

    N = []
    N.append(Node(
        "system", "Where the codec sits", "arch", parent="dp", crumb="System", dp_dependent=True, v_dependent=True,
        lede="The codec can sit in three places between the processor and the memory. The place decides which wires carry "
             "compressed data and how much area and power the codec may spend.",
        plain=SYSTEM_PLAIN, math=SYSTEM_MATH, logic=SYSTEM_LOGIC, notes=SYSTEM_NOTES, diagram=g["x-system"], stage_extra=SYSTEM_EXTRA,
        mono=[("arch-placement", "Where the codec sits"), ("arch-regimes", "Two sizing regimes"), ("arch-hbm3e", "Memory-system evaluation")],
        facts=[("Area for 1 TB/s at 7 nm", "system.area.{dp}.{v}", "modelled roll-up: fixed clock, boot-time clamp"),
               ("Area projected to 3 nm", "system.area3.{dp}.{v}", "7 nm × 0.312"),
               ("Against an assumed 16 mm² PHY", "system.phy.{dp}.{v}", "7 nm area over 16 mm²"),
               ("Per pseudo-channel", "system.lanes.{dp}.{v}", "modelled; not built with these counts"),
               ("Power at 1 TB/s, 7 nm", "system.watts.{dp}.{v}", "every lane active, GPU data; roll-up from sampled macros"),
               ("Codec energy, 7 nm", "system.energy.{dp}.{v}", "the same roll-up"),
               ("Break-even energy", "system.be.{dp}", "at an assumed 4.0 pJ/bit of HBM energy"),
               ("Net capacity, 4 KB blocks", "system.cap.{dp}", "earlier capacity simulation: log-structured write policy with a modelled compactor that is not implemented in hardware")]))

    N.append(Node(
        "chip", "Thirty-two banks along the HBM shoreline", "uarch", parent="system", crumb="Chip", dp_dependent=True, v_dependent=True,
        lede="The chip is one bank repeated 32 times along the die edge that faces the memory. The interface fixes its width, "
             "and the design point's lanes set its depth.",
        plain=CHIP_PLAIN, math=CHIP_MATH, logic=CHIP_LOGIC, notes=CHIP_NOTES,
        diagram={"nc1": g["x-chip"], "nc2": g["x-chip-nc2"], "nc3": g["x-chip-nc3"], "nc4": g["x-chip-nc4"], "nc5": g["x-chip-2"]},
        layout=level_view("chip"), stage_extra=CHIP_EXTRA,
        mono=[("uarch-shoreline", "Lane tiles and the shoreline of 32 pseudo-channels"), ("signoff-physical", "Physical implementation")],
        facts=[("Lanes per pseudo-channel", "chip.lanes.{dp}.{v}", "modelled: 31.25 GB/s over the lane's rate"),
               ("Lanes on 32 pseudo-channels", "chip.total.{dp}.{v}", "modelled"),
               ("Controllers per pseudo-channel", "chip.n.{v}", "modelled"),
               ("Lane clock", "chip.clock.{dp}.{v}", "yield model for a fixed clock; no lane was simulated at it"),
               ("Area for 32 pseudo-channels, 7 nm", "chip.area.{dp}.{v}", "modelled roll-up"),
               ("Routed top level", "chip.built.{dp}", "7 nm predictive kit"),
               ("Top level", "chip.state.{dp}")]))

    N.append(Node(
        "bank", "One pseudo-channel bank", "uarch", parent="chip", crumb="Bank", dp_dependent=True, v_dependent=True,
        lede="A bank holds everything one pseudo-channel needs. A controller speaks the memory interface, its memories "
             "sit beside it, and a row of codec lanes does the coding.",
        plain=BANK_PLAIN, math=BANK_MATH, logic=BANK_LOGIC, circuit=BANK_CIRCUIT, notes=BANK_NOTES,
        diagram={"nc1 nc2": g["x-bank"], "nc3": g["x-bank-quad"], "nc4": g["x-bank-dual"], "nc5": g["x-bank-dual-unbuilt"]},
        layout=level_view("bank"), stage_extra=BANK_EXTRA,
        mono=[("uarch-shoreline", "Lane tiles and the shoreline of 32 pseudo-channels"), ("signoff-power", "Stimulus-based power"),
              ("signoff-bugs", "Bugs caught before silicon")],
        facts=[("Routed bank", "bank.outline.{dp}"),
               ("Bank area", "bank.area.{dp}", "7 nm"),
               ("Lanes in the routed bank", "bank.placed.{dp}"),
               ("Lanes in the 1 TB/s roll-up", "bank.lanes.{dp}.{v}", "modelled; no bank is built with this count"),
               ("Controllers in the roll-up", "bank.n.{v}", "the routed bank has one"),
               ("Lanes' share of bank area", "bank.lane_share.{dp}"),
               ("Controller's share of bank area", "bank.ctrl_share.{dp}"),
               ("Bank power at 0.50 V", "bank.gate.{dp}", "activity replay on the routed bank at 0.18 GHz"),
               ("State", "bank.state.{dp}")]))

    tile = Node(
        "tile", "Multi-lane tile", "uarch", parent="bank", crumb="Tile", dp_dependent=True,
        lede="A tile groups a few lanes into one placed and routed block, so that the bank handles four or eight large pieces "
             "and a clock tree is built once per group.",
        plain=TILE_PLAIN, logic=TILE_LOGIC, circuit=TILE_CIRCUIT, notes=TILE_NOTES,
        diagram={"nc3": g["x-tile-quad"], "nc4": g["x-tile-dual"]}, layout=level_view("tile"),
        mono=[("uarch-shoreline", "Lane tiles and the shoreline of 32 pseudo-channels"), ("signoff-physical", "Physical implementation")],
        facts=[("Routed tile", "tile.outline.{dp}"), ("Lanes in a tile", "tile.lanes.{dp}"),
               ("Lanes' share of tile area", "tile.share.{dp}"), ("State", "tile.state.{dp}")])
    tile.missing = {"diagram": "NC-1 and NC-2 place their eight lanes directly in the bank and have no tile level. NC-5 has a routed "
                               "lane and no tile."}
    N.append(tile)

    N.append(Node(
        "controller", "The controller", "uarch", parent="bank", crumb="Controller", v_dependent=True,
        lede="The controller makes blocks of unpredictable compressed size look like ordinary fixed-size memory to the host.",
        plain=CTRL_PLAIN, math=CTRL_MATH, logic=CTRL_LOGIC, circuit=CTRL_CIRCUIT, notes=CTRL_NOTES,
        diagram=g["x-controller"], stage_extra=CTRL_EXTRA,
        mono=[("uarch-rev2", "The second controller"), ("uarch-controller", "The capacity and bandwidth controller"),
              ("signoff-verif", "Functional verification"), ("signoff-gls", "Timing-annotated gate-level simulation")],
        facts=[("Block outline", "controller.macro", "placed and routed"),
               ("Routed netlist", "controller.cells", "after the last repair"),
               ("Memories", "controller.mem", "per pseudo-channel"),
               ("Fastest clock at 0.70 V", "controller.fmax", "typical corner, extracted parasitics"),
               ("Clock used", "controller.clock.{v}", "with yield margin, from the netlist before the last repair"),
               ("Controllers per pseudo-channel", "controller.n.{v}", "modelled; 31.25 GB/s needed"),
               ("Controllers and memories, 32 pseudo-channels", "controller.area.{v}", "modelled, 7 nm")]))

    N.append(Node(
        "btt", "Block translation table", "uarch", parent="controller", crumb="Translation table",
        lede="A table in the DRAM that records, for every block the host can address, where its compressed bytes are and how "
             "many bursts they take.",
        plain=BTT_PLAIN, math=BTT_MATH, logic=BTT_LOGIC, notes=BTT_NOTES, diagram=g["x-btt"],
        mono=[("uarch-controller", "The capacity and bandwidth controller")]))

    N.append(Node(
        "mtc", "Translation cache", "uarch", parent="controller", crumb="Translation cache",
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
        lede="The allocator decides where in the DRAM each compressed block goes. In the first controller's RTL it fills 64 KB "
             "slabs from front to back and overwrites in place when it can.",
        plain=SLAB_PLAIN, math=SLAB_MATH, logic=SLAB_LOGIC, notes=SLAB_NOTES, diagram=g["x-slab"], stage_extra=SLAB_EXTRA,
        mono=[("uarch-controller", "The capacity and bandwidth controller"), ("arch-hbm3e", "Memory-system evaluation")]))

    N.append(Node(
        "hbm-cache", "HBM as a compressed cache", "arch", parent="controller", crumb="Compressed cache",
        lede="The second controller can run the HBM stack as a cache in front of DDR5 or CXL memory and compress only the "
             "blocks that would otherwise be evicted.",
        plain=CACHE_PLAIN, math=CACHE_MATH, logic=CACHE_LOGIC, notes=CACHE_NOTES, diagram=g["x-hbm-cache"], stage_extra=CACHE_EXTRA,
        mono=[("arch-cache", "HBM as a compressed cache"), ("uarch-rev2", "The second controller")]))

    N.append(Node(
        "tri-mode", "Tri-Mode operation", "uarch", parent="controller", crumb="Tri-Mode", dp_dependent=True, v_dependent=True,
        lede="Compression costs time on every read. Tri-Mode lets each request choose between no compression, small blocks "
             "and large blocks.",
        plain=TRI_PLAIN, math=TRI_MATH, logic=TRI_LOGIC, circuit=TRI_CIRCUIT, notes=TRI_NOTES, diagram=g["x-tri-mode"],
        stage_extra=trimode_extra(g),
        mono=[("uarch-trimode", "Tri-Mode operation"), ("outlook-future", "Future work")]))

    N.append(Node(
        "interleave", "N-way interleaving", "uarch", parent="controller", crumb="Interleaving", dp_dependent=True, v_dependent=True,
        lede="One controller is too slow for its pseudo-channel at every supply voltage. The design uses three, six or eight "
             "copies of the same controller on the same supply, each owning a share of the DRAM banks.",
        plain=NWAY_PLAIN, math=NWAY_MATH, logic=NWAY_LOGIC, circuit=NWAY_CIRCUIT, notes=NWAY_NOTES, diagram=interleave_stage,
        stage_extra=NWAY_EXTRA,
        mono=[("uarch-interleave", "Single-rail interleaving at low voltage"), ("uarch-rev2", "The second controller")]))
    return N
