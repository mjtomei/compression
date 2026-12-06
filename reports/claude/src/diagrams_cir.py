# -*- coding: utf-8 -*-
"""Diagrams for Chapter 3, Circuits."""
from lib.diagram import Dg

# ------------------------------------------------------------------ pipelines
# One strip per macro on a common grid: column k is pipeline stage k.
LX, LW = 8, 112            # label column
X0, CW_, CH = 128, 78, 62  # first stage cell, cell pitch, cell height


def _strip(d, key, y, cells, ghost=()):
    for k, lab in enumerate(cells):
        d.box(f"{key}{k + 1}", X0 + k * CW_, y, CW_, CH, lab, cls="ghost" if k in ghost else "box", fs=11, bold=False)


def pipelines():
    d = Dg(920, 398, "Pipeline stages of the five hardened macros on a common grid: four in the matrix-vector macros, "
                     "six in the normaliser, ten in the softmax and seven in the entropy coder", min_w=780)
    for k in range(10):
        d.text(X0 + k * CW_ + CW_ / 2, 16, f"stage {k + 1}", "t-m t-2", "middle", 10.5)

    # ---- matrix-vector macros
    y = 26
    d.box("lmv", LX, y, LW, CH, "Matrix-vector", "hidden layer and output head", cls="box2", node="ternary-matvec", fs=12)
    _strip(d, "mv", y, ["7:3 counters\non each\nbit plane", "row constant\nand adders,\n4 bits high",
                        "adders,\n3 bits high", "final adder,\nshift, clamp\nand square"])
    for k, lab in enumerate(("3,072 / 2,340", "1,790 / 1,257", "1,261 / 704", "384 / 312")):
        d.text(X0 + k * CW_ + CW_ / 2, y + CH + 14, lab, "t-2", "middle", 11)
    d.text(X0 + 4 * CW_ + 16, y + 20, "Under each stage: flip-flop bits at its output,", "t-2", fs=11.5)
    d.text(X0 + 4 * CW_ + 16, y + 35, "hidden layer / output head. A hidden-layer row", "t-2", fs=11.5)
    d.text(X0 + 4 * CW_ + 16, y + 50, "leaves stage 1 as 32 bits and stage 4 as 4.", "t-2", fs=11.5)

    # ---- normaliser
    y = 122
    d.box("lno", LX, y, LW, CH, "Normaliser", "exact, 96 channels", cls="box2", node="exactnorm", fs=12)
    _strip(d, "no", y, ["square and\nsum 96 → 24", "sum 24 → 3", "sum 3 → 1,\nnormalise,\nroot table",
                        "96 small\nmultiplies", "96 shifts\nand clamp", "one more\ncut, place\nnot recorded"], ghost=(5,))
    d.text(X0 + 6 * CW_ + 16, y + 20, "The routed macro has six stages. Only a five-stage", "t-2", fs=11.5)
    d.text(X0 + 6 * CW_ + 16, y + 35, "arrangement is documented; where the sixth cut", "t-2", fs=11.5)
    d.text(X0 + 6 * CW_ + 16, y + 50, "falls is not.", "t-2", fs=11.5)

    # ---- softmax
    y = 204
    d.box("lsm", LX, y, LW, CH, "Nibble softmax", "16 logits to 16 frequencies", cls="box2", node="nibble-softmax", fs=12)
    _strip(d, "sm", y, ["maximum\n16 → 4", "maximum\n4 → 1", "subtract,\nexponent\ntable", "sum\n16 → 4",
                        "sum 4 → 1,\nreciprocal\ntable", "16 split\nmultiplies", "add, shift,\npair sums",
                        "sum 8 → 1,\nresidual", "frequencies,\nrunning\nsums 1–2", "running\nsums 3–5"])

    # ---- entropy coder
    y = 286
    d.box("lec", LX, y, LW, CH, "Entropy coder", "16 interleaved states", cls="box2", node="entropy-coder", fs=12)
    _strip(d, "ec", y, ["read state,\nfind symbol", "select\nfrequency,\nsize test", "reciprocal\ntable,\npre-shift",
                        "partial\nproducts", "quotient,\ndecoder\nstate", "multiply\nback, refill",
                        "remainder,\nnew state,\nwrite back"])
    yb = y + CH
    d.wire([(X0 + 6.5 * CW_, yb), (X0 + 6.5 * CW_, yb + 24), (X0 + 0.5 * CW_, yb + 24), (X0 + 0.5 * CW_, yb)],
           label="one stream's state is written back seven cycles after it is read",
           cls="hotln", arrow="end", lp=(X0 + 3.5 * CW_, yb + 40, "middle"), lfs=11.5)
    d.text(X0 + 7 * CW_ + 16, y + 20, "Sixteen streams take turns, so", "t-2", fs=11.5)
    d.text(X0 + 7 * CW_ + 16, y + 35, "a state is next needed 16 cycles", "t-2", fs=11.5)
    d.text(X0 + 7 * CW_ + 16, y + 50, "later and the loop never waits.", "t-2", fs=11.5)
    return d


# ------------------------------------------------------------------ variation flow
XS = [10, 196, 382, 568, 754]
BW = 156


def varflow():
    d = Dg(920, 322, "The variation-aware flow: Monte Carlo on the routed macros sets a timing policy and a lane clock, "
                     "a failure budget sets how many rows may be clamped, and training for clamped rows gives the "
                     "compression cost. The replica, its control, the boot test and the mask latches are not built.",
           min_w=780)
    # ---- row A: circuit analysis
    d.group(4, 4, 912, 100, "Simulated on the routed macros")
    ya, h = 30, 64
    d.box("mc", XS[0], ya, BW, h, "Monte Carlo", "critical path of each macro, 200 trials per supply")
    d.box("split", XS[1], ya, BW, h, "Split the spread", "die-to-die part and device-to-device part")
    d.box("pol", XS[2], ya, BW, h, "Timing policy", "clock follows a per-die replica; 3.0σ of local margin",
          cls="hot", node="variation")
    d.box("clk", XS[3], ya, BW, h, "Lane clock", "2.00 GHz at 0.70 V, 0.60 GHz at 0.50 V")
    d.box("lanes", XS[4], ya, BW, h, "Lanes for 1 TB/s", "lane count and area follow 1 / clock rate")
    for a, b in (("mc", "split"), ("split", "pol"), ("pol", "clk"), ("clk", "lanes")):
        d.edge(f"{a}.r", f"{b}.l")

    # ---- row B: requirement and model
    d.group(4, 214, 912, 100, "Requirement, yield model and training")
    yb = 240
    d.box("bud", XS[0], yb, BW, h, "Failure budget", "HBM system failure rate times 1.01 at most")
    d.box("yld", XS[1], yb, BW, h, "Yield target", "99.95% of dies inside the trained clamp fraction")
    d.box("rows", XS[2], yb, BW, h, "Rows clamped", "0.135% miss the clock; 1.2% allowed for")
    d.box("ft", XS[3], yb, BW, h, "Fault training", "random rows held at zero while the model trains")
    d.box("cost", XS[4], yb, BW, h, "Compression cost", "+0.004 to +0.010 bpb, CPU memory corpus")
    for a, b in (("bud", "yld"), ("yld", "rows"), ("rows", "ft"), ("ft", "cost")):
        d.edge(f"{a}.r", f"{b}.l")

    # ---- the link between the two rows
    xm = XS[2] + BW / 2
    d.edge((xm, ya + h), (xm, yb), cls="hotln")
    d.text(xm - 7, 206, "slow rows", "t-2", "end", 11, halo=True)

    # ---- not built
    yg, hg = 124, 50
    d.text(XS[0], yg - 7, "NOT BUILT: ASSUMED BY THE POLICY", "t-m t-2", fs=10.5)
    d.box("rep", XS[0], yg, BW, hg, "Replica delay line", "one per channel", cls="ghost", bold=False)
    d.box("ctl", XS[1], yg, BW, hg, "Timing reference", "follows the replica", cls="ghost", bold=False)
    d.edge("rep.r", "ctl.l", cls="wire2", dash=True)
    d.wire([(XS[1] + BW, yg + hg / 2), (XS[2] + 20, yg + hg / 2), (XS[2] + 20, ya + h)], cls="wire2", arrow="end", dash=True)

    d.text(XS[3], yg - 7, "NOT BUILT: ASSUMED BY THE CLAMP", "t-m t-2", fs=10.5)
    d.box("lat", XS[3], yg, BW, hg, "Mask latch per row", "holds a slow row at zero", cls="ghost", bold=False)
    d.box("bist", XS[4], yg, BW, hg, "Boot-time row test", "at reduced supply", cls="ghost", bold=False)
    d.edge("bist.l", "lat.r", cls="wire2", dash=True)
    d.wire([(XS[3], yg + hg / 2), (XS[2] + BW - 20, yg + hg / 2), (XS[2] + BW - 20, yb)], cls="wire2", arrow="end", dash=True)
    return d


def build():
    return {"cir-pipelines": pipelines(), "cir-varflow": varflow()}
