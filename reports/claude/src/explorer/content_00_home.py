# -*- coding: utf-8 -*-
"""Home (the frontier) and the per-design-point summary."""
import json

from xlib import Node, DPS, LAYOUT, ROOT, VOLTS, VNAMES, clean_status, esc
from lib.diagram import Dg

F = json.loads((ROOT / "src" / "facts" / "frontier.json").read_text())


def seg(legend, key, opts):
    b = "".join(f'<button type="button" data-home="{key}:{v}">{lab}</button>' for v, lab in opts)
    return f'<fieldset class="seg"><legend>{legend}</legend><div class="opts">{b}</div></fieldset>'


def home_stage():
    ctl = (seg("Memory corpus", "corpus", [("cpu", "CPU"), ("gpu", "GPU")])
           + seg("Workloads", "proto", [("seen", "Seen in training"), ("unseen", "Held out")])
           + seg("Block size", "blk", [("4k", "4 KB"), ("512", "512 B")])
           + seg("Cost axis", "cost", [("area", "Area per TB/s"), ("energy", "Energy per bit"), ("params", "Parameters")]))
    return f"""
<p class="home-intro">Five ternary neural codecs, NC-1 to NC-5, trade silicon for compression. Pick a point to open its
architecture, then click into any block: system, chip, bank, lane, pipeline stage, macro, cell.</p>
<div class="home-ctl">{ctl}</div>
<p class="home-cap" id="home-cap"></p>
<p class="hint" id="home-proto" hidden></p>
<div class="fig-body"><ul class="legend"><li><i class="dot b-nc1"></i><i class="dot b-nc3"></i><i class="dot b-nc5"></i>NC-1 to NC-5 (this work)</li>
<li><i class="line b-mute"></i>Baseline compressors: ratio only, no cost on this axis</li></ul><div id="home-chart"></div></div>
<p class="hint"><b>Read this as</b> lossless compression ratio (uncompressed over compressed size, software arithmetic coder) against what the
codec costs when sized for 1 TB/s. Area and energy are fixed roll-up constants adopted for the system studies; they are not derived from a routed
layout. For NC-1 at 0.70 V the constant is 18.3 mm² per TB/s, 32 copies of the routed bank take 20.35 mm², and the placed die is 20.94 mm². At lower
voltages the constants grow with the number of lanes. The energy is the timing-tool estimate without stimulus; the system page uses 0.80 of it.
No chip of 32 pseudo-channels is routed for any point, and NC-1 alone has stimulus-based power. The dashed markers are the 8 mm² area limit set for
this work and the assumed 16 mm² PHY it is half of. No design point is below either at any voltage.</p>
<div class="dp-table" style="margin-top:1rem"><table>
<thead><tr><th>Codec</th><th class="n">Ternary<small>parameters</small></th><th class="n">Bits per byte</th><th class="n">Ratio</th>
<th class="n">Against the best<small>baseline, no dictionary</small></th><th class="n">Area<small>mm² per TB/s, constant</small></th><th class="n">Energy<small>pJ per bit, timing tool</small></th>
<th class="n">Decode, 512 B<small>ns, codec only,<br>system-model clock</small></th></tr></thead>
<tbody id="home-rows"></tbody></table></div>
<p class="hint"><b>Baselines</b> run per block on the same test pages, and none uses a trained dictionary. zstd −19 with a dictionary trained on the
same workloads reaches 1.87× at 512 B on the CPU corpus for workloads seen in training, against 1.80× without; on held-out CPU workloads the dictionary
does not help. On the CPU corpus the hardware compressors (BDI, BPC, HyComp as a best-of oracle) exist at 4 KB only. Area, energy and decode time follow
the supply voltage selected above. Decode time uses the system-model lane clock, the constant of the roll-up (2.021 GHz at 0.70 V).</p>
"""


# ------------------------------------------------------------ design-point page
def hierarchy(dp):
    """The click-in map for one design point: nested outlines, every level a link."""
    P = F["points"][dp]
    lean = dp in ("nc1", "nc2")
    lanes = P["lanes"]["070"]
    tile = {"nc3": "4 quad tiles", "nc4": "8 dual tiles", "nc5": "8 dual tiles"}.get(dp)
    d = Dg(880, 322, f"Hierarchy of {DPS[dp]['name']}: system, chip, bank, lane, pipeline blocks, macros and cells", min_w=640)
    d.group(8, 8, 864, 306, "System: host, codec, HBM stack")
    d.box("system", 24, 34, 150, 62, "Placement", "PHY, base die or I/O chiplet", node="system")
    d.group(196, 30, 664, 272, "Chip: 32 pseudo-channel banks along the shoreline")
    d.box("chip", 212, 54, 130, 56, "Chip", "1 TB/s target", node="chip")
    d.group(360, 52, 486, 238, f"Bank: one pseudo-channel, {lanes} lanes at 0.70 V" + (f" in {tile}" if tile else ""))
    d.box("bank", 376, 78, 104, 50, "Bank", "31.25 GB/s", node="bank")
    d.box("ctrl", 376, 142, 104, 58, "Controller", "translation, slabs, modes", node="controller")
    d.box("var", 376, 214, 104, 58, "Replica margining", "modelled", cls="ghost", node="variation")
    d.group(498, 74, 336, 204, "Lane: one codec pipeline")
    d.box("lane", 512, 98, 96, 50, "Lane", f"{P['k']} byte{'s' if P['k'] > 1 else ''} per step", cls="hot", node="lane")
    if lean:
        d.box("b1", 622, 98, 96, 50, "Embedding", None, node="embedding")
        d.box("b2", 728, 98, 96, 50, "Direct copy", None, node="direct-copy")
    else:
        d.box("b1", 622, 98, 96, 50, "Hash attention", None, node="hash-attention")
        d.box("b2", 728, 98, 96, 50, "MinGRU", None, node="mingru")
    d.box("mv", 512, 160, 96, 50, "Ternary matvec", "macro", node="ternary-matvec")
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


def status_pill(text):
    t = (text or "").lower()
    if not text:
        return '<span class="badge none">no data</span>'
    if t.startswith("pre-bug-05 version closed"):   # the NC-2 bank: a first version routed clean, the rebuilt one fails timing simulation
        return '<span class="badge model">routed; fails timing simulation</span>'
    if t.startswith("placed + routed") or "closed 0 drc" in t[:60]:
        return '<span class="badge meas">placed and routed</span>'
    if t.startswith("placed;") or t.startswith("placed "):
        return '<span class="badge model">placed, not routed</span>'
    if "not closed" in t[:20] or "in progress" in t[:60]:
        return '<span class="badge model">routing not closed</span>'
    return '<span class="badge none">not built</span>'


def dp_stage(dp):
    P = F["points"][dp]
    name = DPS[dp]["name"]
    D = LAYOUT[DPS[dp]["key"]]

    def cell(corpus, proto, blk):
        b = P["bpb"][corpus][proto][blk]
        return f'<td class="n">{8 / b:.2f}×<small>{b:.3f} bpb</small></td>'

    def base(corpus, blk):
        bs = F["baselines"][corpus][blk]
        best = max(bs, key=lambda b: b.get("ratio") or 8 / b["bpb"])
        r = best.get("ratio") or 8 / best["bpb"]
        return f'<td class="n">{r:.2f}×<small>{esc(best["name"])}</small></td>'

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

    vrows = ""
    for v in VOLTS:
        vcd = P["energy_vcd"].get(v)
        vrows += (f'<tr data-vrow="{v}"><th>{VNAMES[v]}</th><td class="n">{F["clock"][v]:.3f}</td><td class="n">{P["lanes"][v]}</td>'
                  f'<td class="n">{F["nway"][v]}</td><td class="n">{P["area"][v]:,.1f}</td><td class="n">{P["energy"][v]:.2f}</td>'
                  f'<td class="n">{f"{vcd:.2f}" if vcd else "n/a"}</td><td class="n">{P["lat512"][v]:,.0f}</td></tr>')
    roll = f"""<div class="subfig"><h3>Sized for 1 TB/s, by static operating point</h3>
<p>One row per supply voltage that was evaluated; the row for the voltage selected above is highlighted. Area and energy are fixed roll-up constants
adopted for the system studies; they are not derived from a routed layout. For NC-1 at 0.70 V the constant is 18.3 mm² per TB/s, 32 copies of the
routed bank take 20.35 mm², and the placed die is 20.94 mm². At lower voltages the constants grow with the number of lanes. The system models take
0.80 of the timing-tool energy.</p>
<p>The stimulus-based column exists for NC-1 only and is a sum, not one measurement: activity-based power of the routed NC-1 macros and of the routed
controller, driven by 256-byte blocks from six held-out CPU workloads, plus assumed memory power. The macro energies are replayed at a 2.00 GHz lane
clock. No lane was simulated for power as a netlist and the bank was simulated with its lanes as stubs, the bank's own cells at 0.70 V are scaled
from a 0.40 GHz run, and the 0.50 V figure counts one controller per pseudo-channel where this table shows three. GPU traces give 4.51 and 2.13
pJ/bit.</p>
<p>Two lane clocks are behind this table. The clock column and the decode time use the system-model clock, the constant of the roll-up and of the
system models (2.021, 0.879, 0.600 and 0.348 GHz), which assumes the replica and clamp scheme. The lane counts follow the Monte Carlo limit, about 1%
lower (2.002, 0.871, 0.595 and 0.345 GHz, from the second Monte Carlo study with the replica at 3.0σ). That study was run before the macros' hold
repair and was not repeated. After the repair the slowest macro's typical-corner limit at 0.70 V is 1.93 GHz with clock uncertainty (2.03 GHz
without), so 2.00 GHz with a variation margin is not shown for the routed macros.</p>
<div class="dp-table"><table><thead><tr><th>Supply</th><th class="n">Lane clock<small>GHz, system model</small></th><th class="n">Lanes per pseudo-channel<small>at the Monte Carlo limit</small></th>
<th class="n">Interleaved<small>controllers</small></th><th class="n">Area<small>mm² per TB/s, constant</small></th><th class="n">Energy<small>pJ/bit, timing tool</small></th>
<th class="n">Energy<small>pJ/bit, stimulus-based sum</small></th><th class="n">Decode, 512 B<small>ns, codec only,<br>system-model clock</small></th></tr></thead><tbody>{vrows}</tbody></table></div></div>"""

    srows = ""
    for lvl, word in LEVELS:
        L = D.get(lvl) or {}
        if lvl == "tile" and not L:
            continue
        o = L.get("outline_um")
        dims = f"{o[0]:,.1f} × {o[1]:,.1f} µm" if o else "–"
        st = clean_status(L.get("status") or L.get("note") or "")
        srows += (f'<tr><th><button type="button" class="lk" data-go="{lvl}" data-view="layout">{word}</button></th><td class="n">{dims}</td>'
                  f'<td>{status_pill(L.get("status"))}</td><td class="wrap">{esc(st)}</td></tr>')
    phys = f"""<div class="subfig"><h3>What exists physically</h3>
<p>From the layout data. Memories and the replica canary are area models inside every block listed here.</p>
<div class="dp-table"><table><thead><tr><th>Level</th><th class="n">Outline</th><th>State</th><th>Detail</th></tr></thead><tbody>{srows}</tbody></table></div></div>"""

    head = (f'<p class="home-intro"><strong>{name}</strong>: {P["params"]:,} ternary parameters. {esc(P["shape"])}. '
            f'{esc(P["state"])}</p>')
    return (f'<div class="variant" data-dp="{dp}">{head}<div class="canvas">{hierarchy(dp).svg(mode="explorer")}</div>'
            f'<p class="hint">Every box opens that level. Use the design-point buttons above to compare the same view across the five codecs.</p>'
            f'{comp}{roll}{phys}</div>')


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
                       "larger difference than the one between NC-3 and NC-5 there.</p><p>Area and energy are not layouts of "
                       "five chips. They are fixed roll-up constants adopted for the system studies and are not derived from a "
                       "routed layout: for NC-1 at 0.70 V the constant is 18.3 mm² per TB/s, and 32 copies of its routed bank "
                       "take 20.35 mm². Below 0.70 V the constants grow with the number of lanes as the lane clock falls. The "
                       "energy axis is the timing-tool estimate without stimulus; the system page uses 0.80 of it. "
                       "The break-even curve assumes HBM costs 4.0 pJ per physical bit and the area limit assumes a 16 mm² "
                       "PHY; neither assumption has a cited source.</p>"),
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
                notes=("<p>The roll-up table holds modelled constants. Lane counts follow the Monte Carlo limit of the lane clock at "
                       "each voltage. Area and energy are fixed constants adopted for the system studies and are not derived from "
                       "a routed layout. The stimulus-based energy column exists for NC-1 only and is a sum of activity-based "
                       "power of routed macros and of the routed controller plus assumed memory power; no lane was simulated for "
                       "power as a netlist. Decode time is steps plus pipeline depth divided by the system-model lane clock, and "
                       "excludes the controller and the memory access.</p>"),
                mono=[("ml-ladder", "The five-point ladder"), ("uarch-rollup", "Area, power and latency roll-up"), ("signoff-ledger", "Signoff ledger")])
    dp.stage_html = "".join(dp_stage(k) for k in DPS)
    dp.stage_title = 'Design point <span data-dpname></span>'
    return [home, dp]


FACTS = {"frontier": {k: v for k, v in F.items() if not k.startswith("_")}}
ALIAS = {"nc1": "dp", "nc2": "dp", "nc3": "dp", "nc4": "dp", "nc5": "dp", "frontier": "home", "pareto": "home"}
