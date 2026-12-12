# -*- coding: utf-8 -*-
"""Home (the frontier) and the per-design-point summary."""
import json

from xlib import (Node, DPS, ROOT, VOLTS, VNAMES, STATUS, esc, SWEEP_VOLTS, SWEEP_NCTRL, SWEEP_ROLL, SWEEP_POWER, SWEEP_LANE,
                  SWEEP_BANK, SWEEP_TILE, SWEEP_TOP, SWEEP_CODER, SWEEP_CODER_HELD, SWEEP_CLAMP_BPB)
from lib.diagram import Dg

F = json.loads((ROOT / "src" / "facts" / "frontier.json").read_text())
# The cost side of the frontier file is the earlier roll-up (first controller, replica-set lane clock). Replace it with the
# roll-up of the design in force. The compression side and the earlier decode-time model are kept as they are.
for _dp, _P in F["points"].items():
    _P["lanes"] = {v: SWEEP_ROLL[_dp][v][2] for v in SWEEP_VOLTS}
    _P["lanes_noclamp"] = {v: SWEEP_ROLL[_dp][v][3] for v in SWEEP_VOLTS}
    _P["clock"] = {v: SWEEP_ROLL[_dp][v][0] for v in SWEEP_VOLTS}
    _P["area"] = {v: SWEEP_ROLL[_dp][v][4] for v in SWEEP_VOLTS}
    _P["area3"] = {v: SWEEP_ROLL[_dp][v][5] for v in SWEEP_VOLTS}
    _P["watts"] = {v: SWEEP_POWER[_dp][v][0] for v in SWEEP_VOLTS}
    _P["energy"] = {v: SWEEP_POWER[_dp][v][1] for v in SWEEP_VOLTS}
    _P["watts3"] = {v: SWEEP_POWER[_dp][v][2] for v in SWEEP_VOLTS}
    _P["energy3"] = {v: SWEEP_POWER[_dp][v][3] for v in SWEEP_VOLTS}
    _P.pop("energy_vcd", None)
    _P.pop("lat512", None)
F["nway"] = dict(SWEEP_NCTRL)
F["volts"] = list(SWEEP_VOLTS)
F.pop("clock", None)
F["budget"].pop("area_mm2_per_tbps", None)


def seg(legend, key, opts):
    b = "".join(f'<button type="button" data-home="{key}:{v}">{lab}</button>' for v, lab in opts)
    return f'<fieldset class="seg"><legend>{legend}</legend><div class="opts">{b}</div></fieldset>'


def home_stage():
    ctl = (seg("Memory corpus", "corpus", [("cpu", "CPU"), ("gpu", "GPU")])
           + seg("Workloads", "proto", [("seen", "Seen in training"), ("unseen", "Held out")])
           + seg("Block size", "blk", [("4k", "4 KB"), ("512", "512 B")])
           + seg("Cost axis", "cost", [("area", "Area for 1 TB/s"), ("energy", "Energy per bit"), ("params", "Parameters")]))
    a3 = ", ".join(f"{SWEEP_ROLL[d]['070'][5]:,.1f}" for d in DPS)
    return f"""
<p class="home-intro">Five ternary neural codecs, NC-1 to NC-5, trade silicon for compression. Pick a point to open its
architecture, then click into any block: system, chip, bank, lane, pipeline stage, macro, cell.</p>
<div class="home-ctl">{ctl}</div>
<p class="home-cap" id="home-cap"></p>
<p class="hint" id="home-proto" hidden></p>
<div class="fig-body"><ul class="legend"><li><i class="dot b-nc1"></i><i class="dot b-nc3"></i><i class="dot b-nc5"></i>NC-1 to NC-5 (this work)</li>
<li><i class="line b-mute"></i>Baseline compressors: ratio only, no cost on this axis</li></ul><div id="home-chart"></div></div>
<p class="hint"><b>Read this as</b> lossless compression ratio (uncompressed over compressed size, software arithmetic coder) against what the
codec costs when sized for 1 TB/s. The cost is a modelled roll-up for the design now in force: one fixed supply and one synchronous clock for
every chip. A yield model sets the lane clock so that 99.95% of chips meet it, with a boot-time self-test that clamps slow matrix rows to zero.
The lane count follows from that clock, and three, six or eight controllers serve each pseudo-channel at 0.70, 0.55 and 0.50&nbsp;V. No block is
built with these lane counts, and no silicon exists. 0.45&nbsp;V was not evaluated under the fixed clock.</p>
<p class="hint"><b>Area</b> For NC-1 at 0.70&nbsp;V the roll-up is 28.2 mm² at 7 nm with nine lanes and three controllers per pseudo-channel.
The one routed top level is 27.98 mm² with eight lanes and one controller per pseudo-channel. These are two different designs, so the routed
figure does not confirm the roll-up. For NC-3 to NC-5 the routed lane tiles are 11% to 29% larger than the lane area the roll-up implies. Projected to
3 nm (area × 0.312) the 0.70&nbsp;V roll-up is {a3} mm² for NC-1 to NC-5. The dashed markers are three reference areas: an HBM3E PHY taken as
16 mm², HBM4 base-die logic at 50 to 70 mm², and an I/O chiplet at about 100 mm² a stack.</p>
<p class="hint"><b>Power and energy</b> are for 1 TB/s with every lane active on GPU data, from activity replays on sampled macros scaled by macro
count. NC-1 is 41 W at 0.70&nbsp;V and 22 W at 0.50&nbsp;V at 7 nm. NC-2 is 79 to 155 W. NC-3 to NC-5 are 247 W to 6,402 W, hundreds to
thousands of watts, which is outside any package. The break-even curve is 4.0 pJ per bit of HBM transfer energy times the share of bits that
compression removes. With the GPU-data energy plotted here no design point is left of it at 7 nm. Projected to 3 nm, NC-1 on CPU data at
0.55 and 0.50&nbsp;V is the only case in which the codec spends less than the transfer energy it saves.</p>
<div class="dp-table" style="margin-top:1rem"><table>
<thead><tr><th>Codec</th><th class="n">Ternary<small>parameters</small></th><th class="n">Bits per byte</th><th class="n">Ratio</th>
<th class="n">Against the best<small>baseline, no dictionary</small></th><th class="n">Lanes<small>per pseudo-channel, modelled</small></th>
<th class="n">Area<small>mm² for 1 TB/s, 7 nm roll-up</small></th><th class="n">Area<small>mm², projected 3 nm</small></th>
<th class="n">Power<small>W at 1 TB/s, 7 nm, all lanes active</small></th><th class="n">Energy<small>pJ per bit, 7 nm</small></th></tr></thead>
<tbody id="home-rows"></tbody></table></div>
<p class="hint"><b>Baselines</b> run per block on the same test pages, and none uses a trained dictionary. zstd −19 with a dictionary trained on the
same workloads reaches 1.87× at 512 B on the CPU corpus for workloads seen in training, against 1.80× without; on held-out CPU workloads the dictionary
does not help. On the CPU corpus the hardware compressors (BDI, BPC, HyComp as a best-of oracle) exist at 4 KB only. Lanes, area, power and energy follow
the supply voltage selected above.</p>
<p class="hint"><b>Hardware coder</b> The ratios above use a software arithmetic coder. In a bit-exact evaluation of the hardware arithmetic on
4 KB CPU blocks seen in training, the 1024ths coder gives 2.23× for NC-1 and 3.44× for NC-5, and the 64ths coder gives 2.05× and 2.81×. The routed
lanes hold the 64ths coder; the 1024ths coder exists as standalone macros. Each design-point page has the full table.</p>
"""


# ------------------------------------------------------------ design-point page
def hierarchy(dp):
    """The click-in map for one design point: nested outlines, every level a link."""
    P = F["points"][dp]
    lean = dp in ("nc1", "nc2")
    lanes = P["lanes"]["070"]
    built = f"{SWEEP_BANK[dp][3]} in the routed bank" if dp in SWEEP_BANK else "no bank built"
    d = Dg(880, 322, f"Hierarchy of {DPS[dp]['name']}: system, chip, bank, lane, pipeline blocks, macros and cells", min_w=640)
    d.group(8, 8, 864, 306, "System: host, codec, HBM stack")
    d.box("system", 24, 34, 150, 62, "Placement", "PHY, base die or I/O chiplet", node="system")
    d.group(196, 30, 664, 272, "Chip: 32 pseudo-channel banks along the shoreline")
    d.box("chip", 212, 54, 130, 56, "Chip", "1 TB/s target", node="chip")
    d.group(360, 52, 486, 238, f"Bank: {lanes} lanes modelled at 0.70 V, {built}")
    d.box("bank", 376, 78, 104, 50, "Bank", "31.25 GB/s", node="bank")
    d.box("ctrl", 376, 142, 104, 58, "Controller", "translation, slabs, modes", node="controller")
    d.box("var", 376, 214, 104, 58, "Boot-time clamp", "pilot macro only", cls="ghost", node="variation")
    d.group(498, 74, 336, 204, "Lane: one codec pipeline")
    d.box("lane", 512, 98, 96, 50, "Lane", f"{P['k']} byte{'s' if P['k'] > 1 else ''} per step", cls="hot", node="lane")
    if lean:
        d.box("b1", 622, 98, 96, 50, "Embedding", None, node="embedding")
        d.box("b2", 728, 98, 96, 50, "Direct copy", None, node="direct-copy")
    else:
        d.box("b1", 622, 98, 96, 50, "Hash attention", None, node="hash-attention")
        d.box("b2", 728, 98, 96, 50, "MinGRU", None, node="mingru")
    d.box("mv", 512, 160, 96, 50, "Matrix-vector", "macro", node="ternary-matvec")
    d.box("sm", 622, 160, 96, 50, "Nibble softmax" if lean else "Softmax", "macro", node="nibble-softmax")
    d.box("ec", 728, 160, 96, 50, "Entropy coder", "macro", node="entropy-coder")
    d.box("pt", 512, 222, 96, 44, "Compressor tree", None, node="popcount-tree")
    d.box("fa", 622, 222, 96, 44, "Adder cell", "transistors", node="cell-full-adder")
    d.box("ff", 728, 222, 96, 44, "Flop cell", "transistors", node="cell-flop")
    d.edge("system.r", "chip.l")
    d.edge("chip.r", "bank.l")
    d.edge("bank.r", "lane.l")
    d.edge("lane.b", "mv.t")
    d.edge("mv.b", "pt.t")
    d.edge("pt.r", "fa.l")
    return d


LEVELS = [("lane", "Lane"), ("tile", "Multi-lane tile"), ("bank", "Bank"), ("chip", "Chip of 32 pseudo-channels")]
CODER_ROWS = [(("cpu", "512"), "CPU memory, 512 B"), (("cpu", "4k"), "CPU memory, 4 KB"), (("gpu", "512"), "GPU memory, 512 B"),
              (("gpu", "4k"), "GPU memory, 4 KB")]


def built_rows(dp):
    """What is placed and routed for this design point: (level, word, size, area, lanes inside) or None."""
    key = DPS[dp]["key"]
    out = []
    w, h, a, gated, _ = SWEEP_LANE[dp]
    out.append(("lane", "Lane", f"{w:,.1f} × {h:,.1f} µm", f"{a:.4f}", "1"))
    if dp in SWEEP_TILE:
        w, h, a, n = SWEEP_TILE[dp]
        out.append(("tile", "Multi-lane tile", f"{w:,.1f} × {h:,.1f} µm", f"{a:.4f}", str(n)))
    elif dp == "nc5":
        out.append(("tile", "Multi-lane tile", None, None, None))
    if dp in SWEEP_BANK:
        w, h, a, n, _ = SWEEP_BANK[dp]
        out.append(("bank", "Bank", f"{w:,.1f} × {h:,.1f} µm", f"{a:.4f}", str(n)))
    else:
        out.append(("bank", "Bank", None, None, None))
    if dp in SWEEP_TOP:
        w, h, a, n = SWEEP_TOP[dp]
        out.append(("chip", "Chip of 32 pseudo-channels", f"{w:.3f} × {h:.3f} mm", f"{a:.2f}", str(n)))
    else:
        out.append(("chip", "Chip of 32 pseudo-channels", None, None, None))
    rows = ""
    for lvl, word, size, area, n in out:
        st = STATUS.get((key, lvl), "Not built.")
        if st.startswith("The drawing is"):
            st = st.split(". ", 1)[1]
        pill = '<span class="badge meas">placed and routed</span>' if size else '<span class="badge none">not built</span>'
        rows += (f'<tr><th><button type="button" class="lk" data-go="{lvl}">{word}</button></th><td class="n">{size or "–"}</td>'
                 f'<td class="n">{area or "–"}</td><td class="n">{n or "–"}</td><td>{pill}</td><td class="wrap">{esc(st)}</td></tr>')
    return rows


def dp_stage(dp):
    P = F["points"][dp]
    name = DPS[dp]["name"]

    def cell(corpus, proto, blk):
        b = P["bpb"][corpus][proto][blk]
        return f'<td class="n">{8 / b:.2f}×<small>{b:.3f} bpb</small></td>'

    def base(corpus, blk):
        bs = F["baselines"][corpus][blk]
        best = max(bs, key=lambda b: b.get("ratio") or 8 / b["bpb"])
        r = best.get("ratio") or 8 / best["bpb"]
        return f'<td class="n">{r:.2f}×<small>{esc(best["name"])}</small></td>'

    def bp(b):
        return f'<td class="n">{b:.3f}<small>{8 / b:.2f}×</small></td>'

    comp = f"""<div class="subfig"><h3>Compression</h3>
<p>Mean over workloads, adversarial workload excluded. Held-out numbers use the {P['unseen_protocol']} protocol. All ratios come from a software arithmetic coder. The best baseline is the best one
without a trained dictionary: zstd −19 with a dictionary trained on the same workloads reaches 1.87× on 512 B blocks of the CPU corpus for workloads seen in
training, against 1.80× without.</p>
<div class="dp-table"><table><thead><tr><th>Corpus and block</th><th class="n">Seen in training</th><th class="n">Held out</th><th class="n">Best baseline<small>no trained dictionary</small></th></tr></thead><tbody>
<tr><th>CPU memory, 512 B</th>{cell('cpu', 'seen', '512')}{cell('cpu', 'unseen', '512')}{base('cpu', '512')}</tr>
<tr><th>CPU memory, 4 KB</th>{cell('cpu', 'seen', '4k')}{cell('cpu', 'unseen', '4k')}{base('cpu', '4k')}</tr>
<tr><th>GPU memory, 512 B</th>{cell('gpu', 'seen', '512')}{cell('gpu', 'unseen', '512')}{base('gpu', '512')}</tr>
<tr><th>GPU memory, 4 KB</th>{cell('gpu', 'seen', '4k')}{cell('gpu', 'unseen', '4k')}{base('gpu', '4k')}</tr>
</tbody></table></div></div>"""

    crow = "".join(f'<tr><th>{lab}, seen</th>{"".join(bp(x) for x in SWEEP_CODER[k][dp])}</tr>' for k, lab in CODER_ROWS)
    for c, lab in (("cpu", "CPU memory, 512 B, held out (estimate)"), ("gpu", "GPU memory, 512 B, held out (estimate)")):
        crow += f'<tr><th>{lab}</th><td class="n">–</td><td class="n">–</td>{"".join(bp(x) for x in SWEEP_CODER_HELD[c][dp])}</tr>'
    cn, cc = SWEEP_CLAMP_BPB["cpu"][dp]
    gn, gc = SWEEP_CLAMP_BPB["gpu"][dp]
    coder = f"""<div class="subfig"><h3>With the hardware coder</h3>
<p>Bits per byte from a bit-exact software model of the hardware arithmetic, with the ratio 8 / bpb under it and no metadata reserve. The
columns step from a floating-point model with an arithmetic coder to the integer look-up tables of the hardware, and then to the hardware
entropy coder with probabilities in 64ths, 256ths and 1024ths. The routed lanes hold the 64ths coder. The 1024ths softmax and coder exist as
standalone macros and are not in any routed lane. Held-out rows are estimates: the floating-point result between workloads plus the coder cost
measured on one fold. This table and the one above come from different evaluation runs, and their arithmetic-coder figures differ in the second
decimal.</p>
<div class="dp-table"><table><thead><tr><th>Corpus and block</th><th class="n">Arithmetic coder<small>floating point</small></th>
<th class="n">Arithmetic coder<small>integer tables</small></th><th class="n">64ths coder<small>in the routed lanes</small></th>
<th class="n">256ths coder</th><th class="n">1024ths coder<small>standalone macros</small></th></tr></thead><tbody>{crow}</tbody></table></div>
<p class="prov">With the boot-time clamp, 512 B blocks and the 1024ths coder, on models fine-tuned for clamping: {cn:.4f} bpb with no row clamped and
{cc:.4f} on the 99.95th-percentile chip for CPU data seen in training; {gn:.4f} and {gc:.4f} for GPU data. The clamp is one pilot macro and is not in
any routed lane.</p></div>"""

    vrows = ""
    for v in VOLTS:
        if v not in SWEEP_VOLTS:
            vrows += (f'<tr data-vrow="{v}"><th>{VNAMES[v]}</th><td colspan="9" class="wrap">Not evaluated under the fixed clock. The earlier '
                      f'roll-up had a 0.45&nbsp;V point that relied on a replica-set clock; it is not shown.</td></tr>')
            continue
        r, w = SWEEP_ROLL[dp][v], SWEEP_POWER[dp][v]
        vrows += (f'<tr data-vrow="{v}"><th>{VNAMES[v]}</th><td class="n">{r[0]:.3f}</td><td class="n">{r[2]}<small>{r[3]} without clamp</small></td>'
                  f'<td class="n">{SWEEP_NCTRL[v]}</td><td class="n">{r[4]:,.1f}</td><td class="n">{r[5]:,.1f}<small>{r[6]:,.1f} without clamp</small></td>'
                  f'<td class="n">{w[0]:,.1f}</td><td class="n">{w[1]:,.2f}</td><td class="n">{w[2]:,.1f}</td><td class="n">{w[3]:,.2f}</td></tr>')
    lw, lh, la, gated, lroll = SWEEP_LANE[dp]
    k = 2 if dp in ("nc1", "nc2") else 1
    if dp == "nc1":
        chk = ("The yield model gives nine lanes per pseudo-channel at 0.70&nbsp;V. The routed bank and the routed top level hold eight, with one "
               "controller per pseudo-channel, and are 27.98 mm² for 32 pseudo-channels. The 28.2 mm² of the roll-up is a different design, "
               "nine lanes and three controllers, so the two do not confirm each other. A third figure, 30.69 mm², is the same roll-up with the "
               "routed lane footprint. At 0.55 and 0.50&nbsp;V the clock of NC-1 is limited by the softmax macro at 4.8σ, not by the matrix rows.")
    else:
        rel = "larger" if la > lroll else "smaller"
        chk = (f"The roll-up implies a lane of {lroll:.4f} mm² at 7 nm. The routed lane tile is {la:.4f} mm², {abs(la / lroll - 1) * 100:.0f}% "
               f"{rel}. The roll-up was not redone with the routed tile, so its chip areas are "
               f"{'low by about that share of the lane area' if la > lroll else 'close to the routed lane'}.")
    pw = SWEEP_POWER[dp]
    if dp == "nc1":
        pwr = ("At 7 nm this is 41 W at 0.70&nbsp;V and 22 W at 0.50&nbsp;V with every lane active. In pass-through the whole NC-1 chip is "
               "2.4 to 2.5 W at 0.70&nbsp;V.")
    elif dp == "nc2":
        pwr = (f"At 7 nm this is {pw['050'][0]:,.0f} to {pw['070'][0]:,.0f} W with every lane active, and {pw['050'][2]:,.0f} to "
               f"{pw['070'][2]:,.0f} W projected to 3 nm. That is above the 15 to 40 W budgets used for a base die or an interposer die in the "
               "power study.")
    else:
        pwr = (f"At 7 nm this is {pw['050'][0]:,.0f} to {pw['070'][0]:,.0f} W with every lane active, and {pw['050'][2]:,.0f} to "
               f"{pw['070'][2]:,.0f} W projected to 3 nm. Power of this size at 1 TB/s is outside any package. {name} is a point on the "
               "compression curve; it is not a codec that can be run at 1 TB/s.")
    roll = f"""<div class="subfig"><h3>Sized for 1 TB/s, by static operating point</h3>
<p>One row per supply voltage that was evaluated; the row for the voltage selected above is highlighted. Every figure is modelled. The design
uses one fixed supply and one synchronous clock for every chip: nothing adjusts the supply per chip, and no replica or canary sets the clock. A yield
model fixes the lane clock so that 99.95% of chips meet it. Matrix rows that are too slow on a given chip are found by a boot-time self-test and
clamped to zero; all other logic is timed at 4.8σ. The lane count is 31.25 GB/s divided by the lane's rate of {k} byte{'s' if k > 1 else ''}
per clock, rounded up. “Without clamp” is the same yield target met by a slower clock.</p>
<p>{chk}</p>
<p>Power is for 1 TB/s with every lane active on GPU data, LVT cells at 90&nbsp;°C. It is a roll-up from activity replays on two to four sampled
macros per design point, scaled by macro count, with bank and top-level wiring taken from earlier layouts. {pwr} The 3 nm columns multiply 7 nm
by 0.312 in area, 0.55 in dynamic power and 0.60 in leakage; they are projections with no 3 nm library behind them.</p>
<div class="dp-table"><table><thead><tr><th>Supply</th><th class="n">Lane clock<small>GHz, yield model, with clamp</small></th>
<th class="n">Lanes<small>per pseudo-channel</small></th><th class="n">Controllers<small>per pseudo-channel</small></th>
<th class="n">Area<small>mm², 32 pseudo-channels, 7 nm</small></th><th class="n">Area<small>mm², projected 3 nm</small></th>
<th class="n">Power<small>W, 7 nm</small></th><th class="n">Energy<small>pJ/bit, 7 nm</small></th>
<th class="n">Power<small>W, projected 3 nm</small></th><th class="n">Energy<small>pJ/bit, projected 3 nm</small></th></tr></thead><tbody>{vrows}</tbody></table></div></div>"""

    phys = f"""<div class="subfig"><h3>What exists physically</h3>
<p>Placed, routed and extracted layouts in a 7 nm predictive kit. No silicon exists. The routed lanes hold the 64ths coder and matrix-vector
macros without clamp logic; the 1024ths coder, the re-pipelined normaliser and the clamp exist as standalone macros. No block is built with the
lane counts of the table above. The Layout tabs of the explorer draw an earlier placement of each level.</p>
<div class="dp-table"><table><thead><tr><th>Level</th><th class="n">Size</th><th class="n">Area<small>mm², 7 nm</small></th><th class="n">Lanes inside</th>
<th>State</th><th>Detail</th></tr></thead><tbody>{built_rows(dp)}</tbody></table></div></div>"""

    head = (f'<p class="home-intro"><strong>{name}</strong>: {P["params"]:,} ternary parameters. {esc(P["shape"])}. '
            f'{esc(P["state"])}</p>')
    return (f'<div class="variant" data-dp="{dp}">{head}<div class="canvas">{hierarchy(dp).svg(mode="explorer")}</div>'
            f'<p class="hint">Every box opens that level. Use the design-point buttons above to compare the same view across the five codecs.</p>'
            f'{comp}{coder}{roll}{phys}</div>')


def nodes():
    home = Node("home", "Five codecs on one frontier", "meth", crumb="Frontier",
                lede="Where the five design points sit against classical compressors, and what each costs in silicon.",
                plain=("<p>A memory compressor is judged on two things at once: how much it shrinks the data, and what it costs to run "
                       "at the speed of the memory interface. Classical hardware compressors are cheap and reach well under 2× on "
                       "most memory contents. Neural compressors reach much more but have run on GPUs, at speeds and energies far "
                       "from a memory interface.</p><p>The five points here are neural predictors built to be hard-wired: ternary "
                       "weights, four-bit activations, no multipliers, constant-time memory look-ups. NC-1 is small enough to "
                       "think about placing beside the HBM interface. NC-5 has 128 times the parameters and compresses the CPU "
                       "corpus 1.5 times harder on workloads seen in training and 1.16 times harder on workloads held out "
                       "(4 KB blocks).</p>"),
                notes=("<p>Compression numbers are exact coded sizes from a software arithmetic coder on held-back test pages. "
                       "Seen means the workload contributed other pages to training; held out means the whole workload was "
                       "excluded. Switch between them: the gap is large, and on held-out CPU workloads at 4 KB no design point "
                       "beats zstd −19.</p><p>Held-out numbers come from two protocols. For NC-1 to NC-3 each workload is held "
                       "out in turn. For NC-4 and NC-5 there are five folds, with a fifth of the workloads held out at a time. For "
                       "NC-1 the five-fold protocol gives 4.31 bits per byte against 4.28 on 4 KB blocks of the CPU corpus, a "
                       "larger difference than the one between NC-3 and NC-5 there.</p><p>Area, power and energy are not layouts of "
                       "five chips. They are a modelled roll-up for one fixed supply and one synchronous clock, with lane clocks from "
                       "a yield model and a boot-time self-test that clamps slow matrix rows. The clamp is built as one pilot macro and "
                       "is in no routed lane. Only NC-1 has a routed chip of 32 pseudo-channels, with eight lanes per pseudo-channel "
                       "where the roll-up has nine. Power is rolled up from activity replays on sampled macros. The 3 nm figures are "
                       "projections. The break-even curve assumes HBM costs 4.0 pJ per physical bit and the PHY marker assumes "
                       "16 mm²; neither assumption has a cited source.</p>"),
                mono=[("intro-task", "Introduction"), ("ml-ladder", "How the five points were chosen"), ("ml-results", "Compression results")])
    home.stage_html = home_stage()
    dp = Node("dp", "Design point", "meth", parent="home", dp_dependent=True, v_dependent=True,
              lede="One codec, from its compression results down to what is placed and routed.",
              plain=("<p>The map on the left is the whole design at once. The outermost outline is the system the codec sits in. "
                     "Inside it is the chip: 32 identical banks, one for each HBM pseudo-channel. A bank holds a controller and a "
                     "row of lanes. A lane is one complete codec: it predicts the next byte, turns the prediction into bits, and "
                     "repeats. Inside the lane are hardened macros, and inside those, cells.</p><p>The tables under the map give "
                     "this design point's compression against the best baseline, its cost at each supply voltage when enough "
                     "lanes are instantiated to carry 1 TB/s, and the physical state of each level.</p>"),
                notes=("<p>The roll-up table is modelled. Lane clocks come from a yield model for a fixed supply and one "
                       "synchronous clock, with a boot-time self-test that clamps slow matrix rows; lane counts follow from the "
                       "clock. Controller counts assume the controller clock of the netlist before its last repair; the repaired "
                       "netlist is 7% to 9% slower and the counts were not recomputed. Power is a roll-up from activity replays on "
                       "sampled macros. The hardware-coder table is a bit-exact software evaluation. The table of what exists "
                       "lists placed and routed blocks; none of them contains the 1024ths coder or the clamp.</p>"),
                mono=[("ml-ladder", "The five-point ladder"), ("uarch-rollup", "Area, power and latency roll-up"), ("signoff-ledger", "Signoff ledger")])
    dp.stage_html = "".join(dp_stage(k) for k in DPS)
    dp.stage_title = 'Design point <span data-dpname></span>'
    return [home, dp]


FACTS = {"frontier": {k: v for k, v in F.items() if not k.startswith("_")}}
ALIAS = {"nc1": "dp", "nc2": "dp", "nc3": "dp", "nc4": "dp", "nc5": "dp", "frontier": "home", "pareto": "home"}
