# -*- coding: utf-8 -*-
"""Diagrams drawn for Chapter 2 (ML architecture).

ml-path         the route from a language-model compressor to the memory codec
ml-hash-worked  the cost of softmax attention beside a bit-level trace of one hash-attention head

The standard block views (lane data path, hash-attention data path, direct-copy cache) are the shared
explorer diagrams x-lane-hash, x-hash-attention and x-direct-copy, embedded from the chapter.
"""
from lib.diagram import Dg

MONO = 10.5      # font size of the bit-pattern trace
CW = 6.3         # advance of the mono face at that size
NOTE = 11.5


def _path():
    d = Dg(920, 196, "Five steps from a language model used as a compressor to the hard-wired memory codec, "
                     "with the measurement that ended each step", min_w=720)
    w, h, gap, y = 160, 86, 28, 12
    steps = [
        ("llm", "Language model as the predictor", "prose at 0.79 bpb\nzstd −19: 2.41 bpb", "box2",
         "41 s to decode one 4 KB\nblock, about 1,000× too slow"),
        ("rnn", "Small recurrent network", "one byte per clock cycle\nMinGRU, ternary weights", "box",
         "MinGRU with a convolution no\nworse than GRU; ternary at\nequal storage within 0.04 bpb\nof the 8-bit model"),
        ("lut", "Logic-gate and LUT networks", "3.50 to 6.46 bpb\nternary, other slice: 2.89", "ghost",
         "rejected: 1.24 bpb lost going\nfrom relaxed to hard gates"),
        ("hash", "Hash-indexed attention", "2.88 bpb at 1.9 M weights\nsame net, no memory: 3.06", "box",
         "one SRAM write and one\nread per head per byte"),
        ("nc", "Memory codec, NC-1 to NC-5", "14.6 K to 1.86 M weights\none or two bytes per cycle", "hot",
         "sized by PHY area and\nbreak-even energy"),
    ]
    for i, (id_, label, sub, cls, note) in enumerate(steps):
        x = 4 + i * (w + gap)
        d.box(id_, x, y, w, h, label, sub, cls=cls)
        d.text(x + w / 2, y + h + 26, note, "t-2", "middle", 11)
        if i:
            d.edge(steps[i - 1][0] + ".r", id_ + ".l")
    return d


def _mono(d, x, y, s, cls=""):
    d.text(x, y, s, ("t-m " + cls).strip(), "start", MONO)


def _projection(d, x, y, vals):
    """Eight projection outputs on a four-character pitch with the sign bit of each one underneath."""
    for i, v in enumerate(vals):
        _mono(d, x + i * 4 * CW, y, ("+" if v > 0 else "−") + str(abs(v)))
        _mono(d, x + i * 4 * CW + CW, y + 17, "1" if v > 0 else "0", "t-b")


def _bits(d, x, y, bits):
    for i, b in enumerate(bits):
        _mono(d, x + i * 4 * CW + CW, y, b, "t-b")


def _hash_worked():
    d = Dg(920, 356, "Left: softmax attention compares the query with every earlier key, so its work grows with the position in "
                     "the block. Right: three steps of one hash-attention head at the widths of NC-3. Steps 41 and 97 produce "
                     "projection outputs with the same signs, 1011 0010, so both address slot 178. The 16-bit value written there at "
                     "step 42 is returned by the read at step 97.", min_w=780)
    # ---------------------------------------------------------------- left: softmax attention
    d.group(4, 4, 326, 348, "Softmax attention, work for byte t")
    d.box("q", 20, 34, 124, 50, "Query", "d floating-point values", cls="box2")
    d.box("kv", 176, 34, 138, 50, "Key and value cache", "one entry per earlier byte", cls="box2", shape="mem")
    d.box("dot", 20, 114, 294, 46, "t dot products", "the query against every stored key")
    d.box("sm", 20, 186, 294, 46, "Softmax over t scores", "t exponentials and one normalisation")
    d.box("ws", 20, 258, 294, 46, "Weighted sum of t values", "t × d multiplications")
    d.edge("q.b", (82, 114))
    d.edge("kv.b", (245, 114))
    d.edge("dot.b", "sm.t")
    d.edge("sm.b", "ws.t")
    d.text(20, 326, "t reaches 4,095 in a 4 KB page. The work per byte\nand the cache both grow with position.", "t-2", "start", NOTE)

    # ---------------------------------------------------------------- right: a trace of one head
    d.group(344, 4, 572, 348, "Hash-indexed memory, one head at the widths of NC-3: three steps")
    xs, xl, xv, xn = 360, 422, 500, 716           # step, row label, values, notes
    lab = lambda y, s: d.text(xl, y, s, "t-2", "start", 11)
    step = lambda y, s: d.text(xs, y, s, "t-b", "start", 12)

    step(46, "step 41")
    lab(46, "projection")
    _projection(d, xv, 46, (3, -1, 5, 2, -4, -2, 6, -1))
    lab(63, "sign bits")
    _mono(d, xn, 63, "→ address 178", "t-b")
    lab(80, "read")
    _mono(d, xv, 80, "[178] → 0000 0000 0000 0000")
    d.text(xn, 80, "not yet written", "t-2", "start", 11)

    step(114, "step 42")
    lab(114, "sign bits")
    _bits(d, xv, 114, "01000111")
    _mono(d, xn, 114, "→ address 71", "t-b")
    lab(131, "write")
    _mono(d, xv, 131, "[178] ← 0110 1001 1100 0011", "t-acc t-b")
    d.text(xn, 131, "value(42) filed at key(41)", "t-2", "start", 11)
    lab(148, "read")
    _mono(d, xv, 148, "[71]  → 0000 0000 0000 0000")
    d.text(xn, 148, "not yet written", "t-2", "start", 11)

    d.text(xs, 174, "⋮", "t-b", "start", 12)
    d.text(xl, 174, "steps 43 to 96: no key equals 178, so slot 178 is left alone", "t-2", "start", 11)

    step(200, "step 97")
    lab(200, "projection")
    _projection(d, xv, 200, (1, -4, 2, 6, -1, -3, 2, -5))
    lab(217, "sign bits")
    _mono(d, xn, 217, "→ address 178", "t-b")
    lab(234, "write")
    d.text(xv, 234, "at the key of step 96, another slot", "t-2", "start", 11)
    lab(251, "read")
    _mono(d, xv, 251, "[178] → 0110 1001 1100 0011", "t-acc t-b")
    d.wire([(678, 127), (704, 127), (704, 247), (678, 247)], cls="hotln", arrow="end")

    d.text(xs, 286, "Only the signs of the projection are kept. Steps 41 and 97 give different numbers with\n"
                    "the same signs, so they address the same slot, and the read at step 97 returns the value\n"
                    "filed after the earlier visit. One write and one read per head per byte, whatever t is.",
           "t-2", "start", NOTE)
    return d


def build():
    return {"ml-path": _path(), "ml-hash-worked": _hash_worked()}
