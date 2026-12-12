# -*- coding: utf-8 -*-
"""Diagrams for the explorer's codec-lane group: the lane pipeline and each of its blocks.

Conventions used in every diagram of this file:
  - a box with a ruled left edge (shape "mem") holds state or a table;
  - a dashed box (class "ghost") is an outline with an assumed area and energy, or a block that exists
    only as a standalone macro;
  - a thick line is a bundle of signals; a number on a wire is a count of values, and "4 b" under it
    marks a bus that carries 4-bit quantised values;
  - copper (class "hot") marks the block the node is about.
build() returns the diagrams the monograph embeds. The lane functions also serve one variant per
design point to the explorer (with the strip of placed macros that carries the live annotations).
"""
from lib.diagram import Dg, gate, esc

W = 880
NAME = {None: "", "nc1": "NC-1", "nc2": "NC-2", "nc3": "NC-3", "nc4": "NC-4", "nc5": "NC-5"}


# ---------------------------------------------------------------- helpers
def plus(d, id, cx, cy, r=9):
    """An adder node on a wire; registers a box so that edges can attach to it."""
    d.boxes[id] = (cx - r, cy - r, 2 * r, 2 * r)
    d.raw(f'<circle cx="{cx:g}" cy="{cy:g}" r="{r:g}" class="sym"/>'
          f'<path d="M{cx - 4.5:g},{cy:g}h9M{cx:g},{cy - 4.5:g}v9" class="wire"/>')


def tick(d, x, y):
    d.raw(f'<path d="M{x - 3:g},{y + 4:g}L{x + 3:g},{y - 4:g}" class="wire"/>')


def hbus(d, a, b, n=None, q=None, cls="wire", fs=10.5, arrow="end", dx=0):
    """A straight horizontal wire with its width above (n) and a qualifier below (q)."""
    x1, y1, _ = d.port(a)
    x2, y2, _ = d.port(b)
    d.wire([(x1, y1), (x2, y2)], cls=cls, arrow=arrow)
    mx = (x1 + x2) / 2 - (3 if arrow == "end" else 0) + dx
    if n is not None:
        tick(d, mx, y1)
        d.text(mx, y1 - 7, str(n), "t-2", "middle", fs, halo=True)
    if q:
        d.text(mx, y1 + 14, q, "t-2", "middle", fs, halo=True)


def vtext(d, x, y, s, cls="t-2", fs=10.5):
    d.raw(f'<text transform="translate({x:g},{y:g}) rotate(-90)" text-anchor="middle" font-size="{fs:g}" '
          f'class="{cls}">{esc(s)}</text>', "front")


def cells(d, x, y, w, h, labels, hot=(), cls="box2", hot_cls="hot", fs=10.5, tcls="t-m"):
    """A strip of equal cells with one centred label each."""
    for i, lab in enumerate(labels):
        c = hot_cls if i in hot else cls
        d.raw(f'<rect x="{x + i * w:g}" y="{y:g}" width="{w:g}" height="{h:g}" class="{c}"/>')
        if lab not in ("", None):
            d.text(x + i * w + w / 2, y + h / 2 + fs * 0.36, lab, tcls, "middle", fs)


def cell(d, x, y, w, h, text="", cls="box2", fs=10.5, tcls="t-m"):
    d.raw(f'<rect x="{x:g}" y="{y:g}" width="{w:g}" height="{h:g}" class="{cls}"/>')
    if text:
        d.text(x + w / 2, y + h / 2 + fs * 0.36, text, tcls, "middle", fs)


def dot_wire(d, pts, arrow="end", cls="wire"):
    """A branch that leaves an existing wire: a junction dot at the first point."""
    d.dot(pts[0][0], pts[0][1])
    d.wire(pts, cls=cls, arrow=arrow)


# ---------------------------------------------------------------- strip of placed macros (explorer only)
T_MV = ("Hardened ternary matrix-vector macro, 48 inputs × 96 outputs, 4 pipeline stages, 4,608 hard-wired weights.")
T_HD = "Hardened ternary head macro, 96 inputs × 52 outputs, 4 pipeline stages, 4,992 hard-wired weights."
T_EN = "Hardened ExactNorm macro for 96 channels, 6 pipeline stages."
T_SM = "Hardened 16-way nibble softmax macro, 10 pipeline stages, probabilities in 64ths. A 1024ths version exists as a standalone macro."
T_EC = "Hardened coder macro: one range-ANS step, 7 pipeline stages, 16 interleaved states, probabilities in 64ths. A 1024ths version exists as a standalone macro."
T_GL = "The part of the tile outline not covered by a macro footprint: routing channels, power grid and the tile's own standard cells."
T_AM = " Outline as first placed, with an assumed area and energy."
T_8T = (" Since built as a compiled 8T memory macro, which the current lane tile holds. The area share shown is that of the "
        "outline in the earlier placement.")

BAND = {
    "nc1": [("p_mv", "Matrix 48×96", "1 macro", "ternary-matvec", "logic", T_MV + " As first routed it held the hidden layer of the model trained on the general file corpus. The current tile holds the hidden layer of the GPU-corpus model."),
            ("p_en", "ExactNorm", "1 macro", "exactnorm", "logic", T_EN),
            ("p_hd", "Head 96×52", "2 macros", "ternary-matvec", "logic", T_HD + " As first routed the same macro was placed twice. The current tile holds both halves of the head."),
            ("p_sm", "Nibble softmax", "4 macros", "nibble-softmax", "logic", T_SM),
            ("p_ec", "Coder", "4 macros", "entropy-coder", "logic", T_EC),
            ("p_cp", "Copy SRAM", "24 KB, 8T macro", "direct-copy", "sram", "Copy-table memory for 16 streams × 1.5 KB." + T_8T),
            ("p_rom", "ROM", "4.75 KB outline", "embedding", "mem", "Byte table and the two hi→lo tables at 4 bits per value." + T_AM),
            ("p_glue", "Channels, glue", "outside the macros", None, "glue", T_GL)],
    "nc2": [("p_mv", "Matrix 48×96", "12 macros", "ternary-matvec", "logic", T_MV + " As first routed, twelve copies stood in for the two hidden layers. The current tile holds macros generated from NC-2's own weights."),
            ("p_en", "ExactNorm", "3 macros", "exactnorm", "logic", T_EN),
            ("p_hd", "Head 96×52", "4 macros", "ternary-matvec", "logic", T_HD),
            ("p_sm", "Nibble softmax", "4 macros", "nibble-softmax", "logic", T_SM),
            ("p_ec", "Coder", "4 macros", "entropy-coder", "logic", T_EC),
            ("p_cp", "Copy SRAM", "36 KB, 8T macro", "direct-copy", "sram", "Copy-table memory for 6 streams × 6 KB." + T_8T),
            ("p_rom", "ROM", "5.5 KB outline", "embedding", "mem", "Byte table and the two hi→lo tables at 4 bits per value." + T_AM),
            ("p_glue", "Channels, glue", "outside the macros", None, "glue", T_GL)],
    "nc3": [("p_mv", "Matrix 48×96", "16 macros", "ternary-matvec", "logic", T_MV + " As first routed, sixteen copies stood in for the eight non-head matrices. The current tile holds macros generated from NC-3's own weights."),
            ("p_en", "ExactNorm", "2 macros", "exactnorm", "logic", T_EN),
            ("p_hd", "Head 96×52", "2 macros", "ternary-matvec", "logic", T_HD),
            ("p_sm", "Nibble softmax", "2 macros", "nibble-softmax", "logic", T_SM),
            ("p_ec", "Coder", "2 macros", "entropy-coder", "logic", T_EC),
            ("p_st", "Hash + copy SRAM", "72 KB, 8T macro", "state-memory", "sram", "One memory for the hash tables and the copy tables of all streams." + T_8T),
            ("p_rom", "ROM", "12 KB outline", "embedding", "mem", "Embedding tables." + T_AM),
            ("p_glue", "Channels, glue", "outside the macros", None, "glue", T_GL)],
    "nc4": [("p_mv", "12× matrix tile", "7 tiles = 84 macros", "matvec-tile", "logic", "Hardened super-tile: a 4 × 3 array of the 48×96 matrix-vector macro. As first routed, seven tiles stood in for the eight non-head matrices. The current lane holds macros generated from NC-4's own weights. The latency shown is for one macro inside a tile (4 stages)."),
            ("p_en", "ExactNorm", "3 macros", "exactnorm", "logic", T_EN),
            ("p_hd", "Head 96×52", "4 macros", "ternary-matvec", "logic", T_HD),
            ("p_sm", "Nibble softmax", "2 macros", "nibble-softmax", "logic", T_SM),
            ("p_ec", "Coder", "2 macros", "entropy-coder", "logic", T_EC),
            ("p_st", "State SRAM", "80 KB, 8T macro", "state-memory", "sram", "Hash tables (64 KB) and convolution plus MinGRU state (16 KB) for 8 streams." + T_8T),
            ("p_cp", "Copy SRAM", "72 KB, 8T macro", "direct-copy", "sram", "Copy tables for 8 streams × 9 KB." + T_8T),
            ("p_rom", "ROM", "18 KB outline", "embedding", "mem", "Embedding tables." + T_AM),
            ("p_glue", "Channels, glue", "outside the macros", None, "glue", T_GL)],
    "nc5": [("p_mv", "48× matrix stack", "6 tiles = 288 macros", "matvec-stack", "logic", "Hardened super-tile: four stacked 12× tiles, 48 matrix-vector macros. As first placed, six of them stood in for the eight non-head matrices. The current lane holds macros generated from NC-5's own weights. The latency shown is for one macro inside a tile (4 stages)."),
            ("p_en", "ExactNorm", "3 macros", "exactnorm", "logic", T_EN),
            ("p_hd", "Head 96×52", "8 macros", "ternary-matvec", "logic", T_HD),
            ("p_sm", "Nibble softmax", "2 macros", "nibble-softmax", "logic", T_SM),
            ("p_ec", "Coder", "2 macros", "entropy-coder", "logic", T_EC),
            ("p_st", "State SRAM", "112 KB, 8T macro", "state-memory", "sram", "Hash tables (64 KB) and convolution plus MinGRU state (48 KB) for 8 streams." + T_8T),
            ("p_cp", "Copy SRAM", "72 KB, 8T macro", "direct-copy", "sram", "Copy tables for 8 streams × 9 KB." + T_8T),
            ("p_rom", "ROM", "48 KB outline", "embedding", "mem", "Embedding tables." + T_AM),
            ("p_glue", "Channels, glue", "outside the macros", None, "glue", T_GL)],
}


def placed_band(d, y, dp):
    items = BAND[dp]
    n = len(items)
    gap = 6
    w = (868 - 16 - gap * (n - 1)) / n
    d.group(6, y, 868, 96, f"The {NAME[dp]} lane tile in its earlier placement · share of tile area, share of lane power, latency through one instance")
    for i, (bid, label, sub, node, kind, tip) in enumerate(items):
        x = 14 + i * (w + gap)
        if kind == "mem":
            d.box(bid, x, y + 22, w, 66, label, sub, cls="ghost", shape="mem", node=node, ann=True, fs=12, tip=tip)
        elif kind == "sram":
            d.box(bid, x, y + 22, w, 66, label, sub, cls="mem", shape="mem", node=node, ann=True, fs=12, tip=tip)
        elif kind == "glue":
            d.box(bid, x, y + 22, w, 66, label, sub, cls="box2", ann=True, fs=12, tip=tip)
        else:
            d.box(bid, x, y + 22, w, 66, label, sub, node=node, ann=True, fs=12, tip=tip)


# ---------------------------------------------------------------- the lane, lean family (NC-1, NC-2)
LEAN = {
    None: dict(name="NC-1 and NC-2", n="48|96", h="96|192", out="104|112", dnb="6|12", ncp="4|8", two=True,
               copy="2 or 4 n-gram lengths × 2 ways", l1="n → h, then ReLU²", l2="NC-2 only: 192 → 192, ReLU²", hd="ternary h → 2 × p"),
    "nc1": dict(name="NC-1", n="48", h="96", out="104", dnb="6", ncp="4", two=False,
                copy="n-grams (2, 4) · 128 sets × 2 ways", l1="48 → 96, then ReLU²", l2="", hd="ternary 96 → 104"),
    "nc2": dict(name="NC-2", n="96", h="192", out="112", dnb="12", ncp="8", two=True,
                copy="n-grams (2, 3, 4, 6) · 256 sets × 2 ways", l1="96 → 192, then ReLU²", l2="192 → 192, ReLU²", hd="ternary 192 → 112"),
}
TIP = {
    "hist": "The lane keeps the most recent bytes of the block it is coding. Every other block reads its inputs from here.",
    "emb": "Turns context bytes into a vector of small numbers by table look-up.",
    "norm": "ExactNorm rescales a vector so that its root-mean-square is 1.",
    "tern": "A matrix of weights in {−1, 0, +1} applied to 4-bit inputs, then max(0, y) squared.",
    "head": "The last ternary matrix. It emits the logits and one gate per candidate.",
    "cp": "A small tagged memory: the last few bytes are hashed to a set, and what followed them last time becomes a guess.",
    "loc": "Sixteen guesses computed from nearby bytes with wires and adders only.",
    "add": "Each guess adds its gate value to the logit of the byte value it proposes.",
    "ec": "Turns the probabilities and the actual byte into bits. Compression was measured with a software arithmetic coder and with "
          "bit-exact software models of the hardware range-ANS coder at 64ths, 256ths and 1024ths.",
}


def lane_lean(dp=None):
    P = LEAN[dp]
    band = dp is not None
    d = Dg(W, 474 if band else 372,
           f"Data path of one {P['name']} lane step: history, byte embedding, ExactNorm, ternary hidden layer"
           f"{'s' if P['two'] else ''}, output head, candidate votes from the copy cache and from local guesses, two 16-way "
           "softmaxes per byte and the entropy coder. Two bytes are predicted and coded per step.", min_w=740)
    d.group(6, 6, 868, 358, "Data path of the trained network · one step predicts and codes two bytes (K = 2)")
    n, h = P["n"], P["h"]
    vtext(d, 18, 96, "raw bytes in (encode)")
    d.wire([(12, 168), (30, 168)], arrow="end")
    d.box("hist", 30, 32, 70, 244, "History", "last 32 bytes of this block", cls="mem", shape="mem", node="embedding", tip=TIP["hist"])
    d.box("head", 748, 32, 104, 56, "Output head", P["hd"], node="ffn", tip=TIP["head"])
    if not P["two"]:
        d.box("emb", 122, 32, 92, 56, "Embedding", f"8 bytes → 8 × {P['dnb']} values", cls="mem", shape="mem", node="embedding", tip=TIP["emb"])
        d.box("n0", 292, 36, 46, 48, "Norm", node="exactnorm", fs=12, tip=TIP["norm"])
        d.box("w1", 424, 32, 104, 56, "Ternary layer", P["l1"], node="ffn", tip=TIP["tern"])
        d.box("n1", 614, 36, 46, 48, "Norm", node="exactnorm", fs=12, tip=TIP["norm"])
        hbus(d, "emb.r", "n0.l", n)
        hbus(d, "n0.r", "w1.l", n, "4 b")
        hbus(d, "w1.r", "n1.l", h)
        hbus(d, "n1.r", "head.l", h, "4 b")
    else:
        d.box("emb", 122, 32, 88, 56, "Embedding", f"8 bytes → 8 × {P['dnb']} values", cls="mem", shape="mem", node="embedding", tip=TIP["emb"])
        d.box("n0", 236, 36, 46, 48, "Norm", node="exactnorm", fs=12, tip=TIP["norm"])
        d.box("w1", 310, 32, 96, 56, "Ternary layer", P["l1"], node="ffn", tip=TIP["tern"])
        d.box("n1", 434, 36, 46, 48, "Norm", node="exactnorm", fs=12, tip=TIP["norm"])
        d.box("w2", 516, 98, 96, 46, "Ternary layer", P["l2"], node="ffn", fs=12, cls="box" if dp else "box2", tip=TIP["tern"])
        d.box("n2", 638, 98, 46, 46, "Norm", node="exactnorm", fs=12, cls="box" if dp else "box2", tip=TIP["norm"])
        plus(d, "a0", 712, 60)
        fs = 10.5 if dp else 9.5
        hbus(d, "emb.r", "n0.l", n, fs=fs)
        hbus(d, "n0.r", "w1.l", n, "4 b", fs=fs)
        hbus(d, "w1.r", "n1.l", h, fs=fs)
        d.wire([(480, 60), (703, 60)], arrow="end")
        d.text(600, 53, f"{h} values" if dp else "hidden vector", "t-2", "middle", 10.5, halo=True)
        dot_wire(d, [(496, 60), (496, 121), (516, 121)])
        d.text(491, 100, "4 b", "t-2", "end", 10.5, halo=True)
        hbus(d, "w2.r", "n2.l", "192")
        d.wire([(684, 121), (712, 121), (712, 69)], arrow="end")
        hbus(d, "a0.r", "head.l", h if dp else None, "4 b", fs=fs)
    # prediction and coding column
    d.box("add", 748, 116, 104, 56, "Add candidate votes", node="direct-copy", tip=TIP["add"])
    d.box("sm", 748, 200, 104, 52, "Nibble softmax", "2 × 16-way per byte", node="nibble-softmax",
          tip="Per byte: a 16-way distribution for the high nibble, then one for the low nibble given the high nibble.")
    d.box("ec", 748, 280, 104, 52, "Entropy coder", "arithmetic, or range-ANS", node="entropy-coder", tip=TIP["ec"])
    d.edge("head.b", "add.t")
    d.text(806, 107, P["out"], "t-2", "start", 10.5, halo=True)
    d.edge("add.b", "sm.t")
    d.text(794, 191, "4 × 16 logits", "t-2", "end", 10.5, halo=True)
    d.edge("sm.b", "ec.t")
    d.text(794, 271, "4 × 16 probabilities", "t-2", "end", 10.5, halo=True)
    d.box("lut", 590, 200, 110, 52, "Hi→lo table", "2 × 256 rows × 16", cls="mem", shape="mem", node="nibble-softmax",
          tip="A look-up that shifts the low-nibble logits according to the high nibble of this byte and of the last byte before the pair.")
    d.edge("lut.r", "sm.l")
    # candidate sources
    d.box("cp", 122, 186, 150, 48, "Copy cache", P["copy"], cls="mem", shape="mem", node="direct-copy", fs=12, tip=TIP["cp"])
    d.box("loc", 296, 186, 150, 48, "Local candidates", "16 per byte, wires and adders", node="direct-copy", fs=12, tip=TIP["loc"])
    d.wire([(100, 172), (371, 172), (371, 186)], arrow="end")
    dot_wire(d, [(197, 172), (197, 186)])
    d.wire([(197, 234), (197, 248), (560, 248), (560, 160), (737, 160)], cls="bus")
    d.wire([(371, 234), (371, 248)], cls="bus")
    d.wire([(737, 160), (748, 160)], arrow="end")
    d.text(378, 263, f"candidates per byte: {P['ncp']} copied + 16 local, each a byte value with a valid bit", "t-2", "middle", 10.5, halo=True)
    # decode loop and output
    d.wire([(748, 306), (65, 306), (65, 276)], arrow="end", dash=True)
    d.text(122, 300, "decode only: the two decoded bytes return to the history, and the next step waits for them", "t-2", "start", 10.5, halo=True)
    d.wire([(800, 332), (800, 351)], arrow="end")
    d.text(792, 349, "compressed bits", "t-b", "end", 11.5)
    if dp is None:
        d.text(122, 349, "a|b = NC-1|NC-2.  p = 16 + 16 logits + 16 + (4|8) gates per byte.", "t-2", "start", 10.5)
    if band:
        placed_band(d, 372, dp)
    return d


# ---------------------------------------------------------------- the lane, hash family (NC-3, NC-4, NC-5)
HASHP = {
    None: dict(name="NC-3, NC-4 and NC-5", d="d", f="f", kb="b", slots="2^b", sets="256 or 512"),
    "nc3": dict(name="NC-3", d="78", f="256", kb="8", slots="256", sets="256"),
    "nc4": dict(name="NC-4", d="162", f="768", kb="9", slots="512", sets="512"),
    "nc5": dict(name="NC-5", d="384", f="1536", kb="10", slots="1,024", sets="512"),
}


def lane_hash(dp=None):
    P = HASHP[dp]
    band = dp is not None
    D, F = P["d"], P["f"]
    d = Dg(W, 570 if band else 466,
           f"Data path of one {P['name']} lane step: history, six summed embedding tables, a recurrent stage (ExactNorm, causal "
           "convolution, MinGRU state) added back to the vector, then hash attention and a feed-forward network in parallel, "
           "the output head, candidate votes, a 256-way softmax and the entropy coder. One byte is predicted and coded per step.",
           min_w=740)
    d.group(6, 6, 868, 452, "Data path of the trained network · one step predicts and codes one byte (K = 1)")
    vtext(d, 18, 110, "raw bytes in (encode)")
    d.wire([(12, 200), (30, 200)], arrow="end")
    d.box("hist", 30, 26, 70, 358, "History", "last 32 bytes of this block", cls="mem", shape="mem", node="embedding", tip=TIP["hist"])
    # stage 1: recurrent
    d.box("emb", 122, 26, 92, 48, "Embedding", "6 tables, summed", cls="mem", shape="mem", node="embedding", fs=12, tip=TIP["emb"])
    d.wire([(100, 50), (122, 50)], arrow="end")
    plus(d, "a0", 636, 50)
    d.wire([(214, 50), (627, 50)], arrow="end")
    d.text(420, 43, f"x: {D} values" if dp else "x: d values", "t-2", "middle", 10.5, halo=True)
    d.box("nr", 248, 70, 46, 44, "Norm", node="exactnorm", fs=12, tip=TIP["norm"])
    d.box("conv", 322, 68, 104, 48, "Causal conv", "kernels 4, 8, 16", node="causal-conv", fs=12,
          tip="Each channel takes a weighted sum of its own last 4, 8 or 16 inputs.")
    d.box("gru", 456, 68, 150, 48, "MinGRU state", f"3 ternary layers {D} → {D}", node="mingru", fs=12,
          tip="One running value per channel, blended with a new candidate at every byte.")
    dot_wire(d, [(232, 50), (232, 92), (248, 92)])
    hbus(d, "nr.r", "conv.l", D)
    hbus(d, "conv.r", "gru.l", D, "4 b")
    d.wire([(606, 92), (636, 92), (636, 59)], arrow="end")
    d.wire([(571, 116), (571, 127), (491, 127), (491, 116)], arrow="end")
    d.text(531, 140, "state s, one value per channel", "t-2", "middle", 10.5, halo=True)
    # wrap to stage 2
    d.wire([(645, 50), (672, 50), (672, 148), (110, 148), (110, 180), (585, 180)], arrow="end")
    # stage 2: parallel
    plus(d, "a1", 594, 180)
    plus(d, "a2", 626, 180)
    d.wire([(603, 180), (617, 180)])
    d.box("no", 652, 156, 46, 48, "Norm", node="exactnorm", fs=12, tip=TIP["norm"])
    d.wire([(635, 180), (652, 180)], arrow="end")
    d.box("np", 118, 198, 46, 48, "Norm", node="exactnorm", fs=12, tip=TIP["norm"])
    dot_wire(d, [(141, 180), (141, 198)])
    d.box("att", 190, 198, 104, 48, "Hash attention", "8 keys, 8 values", cls="hot", node="hash-attention", fs=12,
          tip="Turns the vector into 8 short keys and 8 values. Each key is the address of one table slot.")
    d.box("tab", 334, 198, 104, 48, "Hash tables", f"8 × {P['slots']} × 16 b", cls="mem", shape="mem", node="state-memory", fs=12,
          tip="Per head: write the new value at the previous step's key, then read the slot at this step's key.")
    d.box("ho", 478, 198, 96, 48, "Read-out", f"ternary 128 → {D}", node="hash-attention", fs=12,
          tip="The 8 values that were read are scaled and projected back to the vector width.")
    d.box("f1", 190, 256, 104, 48, "Feed-forward 1", f"{D} → {F}, ReLU², norm", node="ffn", fs=12, tip=TIP["tern"])
    d.box("zs", 334, 256, 104, 48, "Zero-skip", "all-zero chunks of 32", node="zero-skip", fs=12,
          tip="Most hidden values are zero after ReLU². A chunk of 32 that is all zero needs no work in the next matrix.")
    d.box("f2", 478, 256, 96, 48, "Feed-forward 2", f"ternary {F} → {D}", node="ffn", fs=12, tip=TIP["tern"])
    d.wire([(164, 222), (190, 222)], arrow="end")
    dot_wire(d, [(177, 222), (177, 280), (190, 280)])
    hbus(d, "att.r", "tab.l", f"8×{P['kb']}b", "8×16b", fs=10)
    hbus(d, "tab.r", "ho.l", "8×16b", fs=10)
    hbus(d, "f1.r", "zs.l", F, "4 b", fs=10)
    hbus(d, "zs.r", "f2.l", F, "4 b", fs=10)
    d.wire([(574, 222), (594, 222), (594, 189)], arrow="end")
    d.wire([(574, 280), (626, 280), (626, 189)], arrow="end")
    # prediction and coding column
    d.box("head", 748, 154, 104, 52, "Output head", f"ternary {D} → 288", node="ffn", tip=TIP["head"])
    hbus(d, "no.r", "head.l", D, "4 b")
    d.box("add", 748, 230, 104, 52, "Add candidate votes", node="direct-copy", tip=TIP["add"])
    d.box("sm", 748, 306, 104, 48, "Softmax", "256-way", node="nibble-softmax", tip="Turns 256 logits into the probability of each byte value.")
    d.box("ec", 748, 378, 104, 52, "Entropy coder", "arithmetic, or range-ANS", node="entropy-coder", tip=TIP["ec"])
    d.edge("head.b", "add.t")
    d.text(806, 223, "288", "t-2", "start", 10.5, halo=True)
    d.edge("add.b", "sm.t")
    d.text(806, 299, "256", "t-2", "start", 10.5, halo=True)
    d.edge("sm.b", "ec.t")
    d.text(806, 371, "256", "t-2", "start", 10.5, halo=True)
    # candidate sources
    d.box("cp", 122, 330, 150, 48, "Copy cache", f"4 n-gram tables · {P['sets']} sets × 4 ways", cls="mem", shape="mem", node="direct-copy",
          fs=12, tip=TIP["cp"])
    d.box("loc", 296, 330, 150, 48, "Local candidates", "16 per byte, wires and adders", node="direct-copy", fs=12, tip=TIP["loc"])
    d.wire([(100, 317), (371, 317), (371, 330)], arrow="end")
    dot_wire(d, [(197, 317), (197, 330)])
    d.wire([(197, 378), (197, 392), (724, 392), (724, 264), (737, 264)], cls="bus")
    d.wire([(371, 378), (371, 392)], cls="bus")
    d.wire([(737, 264), (748, 264)], arrow="end")
    d.text(585, 385, "candidates per byte: 16 copied + 16 local", "t-2", "middle", 10.5, halo=True)
    # decode loop and output
    d.wire([(748, 420), (65, 420), (65, 384)], arrow="end", dash=True)
    d.text(122, 436, "decode only: the decoded byte returns to the history, and the next step waits for it", "t-2", "start", 10.5, halo=True)
    d.wire([(800, 430), (800, 448)], arrow="end")
    d.text(792, 447, "compressed bits", "t-b", "end", 11.5)
    if dp is None:
        d.text(462, 317, "d = 78 | 162 | 384,  f = 256 | 768 | 1,536,  b = 8 | 9 | 10  (NC-3 | NC-4 | NC-5)", "t-2", "start", 10)
    if band:
        placed_band(d, 466, dp)
    return d


# ---------------------------------------------------------------- embedding
def embedding_lean(dp=None):
    dnb = {None: "6|12", "nc1": "6", "nc2": "12"}[dp]
    n = {None: "48|96", "nc1": "48", "nc2": "96"}[dp]
    d = Dg(W, 300, "Context embedding of the lean models: eight bytes of the history, at distances 1, 2, 3, 4, 6, 8, 12 and 16 before "
                   "the pair being predicted, each look up one row of the same byte table; the eight rows are concatenated.", min_w=720)
    d.text(14, 22, "Step t predicts bytes 2t and 2t + 1. Eight earlier bytes are the context.", "t-b", "start", 12.5)
    x0, cw = 104, 38
    d.text(x0 - 8, 58, "distance", "t-2", "end", 11)
    dist = list(range(16, 0, -1))
    taps = (16, 12, 8, 6, 4, 3, 2, 1)
    hot = [i for i, v in enumerate(dist) if v in taps]
    cells(d, x0, 40, cw, 28, [str(v) for v in dist], hot=hot)
    cell(d, x0 + 16 * cw + 10, 40, cw, 28, "2t", cls="ghost")
    cell(d, x0 + 17 * cw + 10, 40, cw + 8, 28, "2t+1", cls="ghost")
    d.text(x0 + 17 * cw + 10, 84, "being predicted", "t-2", "middle", 10.5)
    d.box("tbl", x0, 112, 16 * cw, 52, f"Byte table: 257 rows × {dnb} values", "one ROM, read once per tap; row 256 answers a tap that falls before the start of the block",
          cls="mem", shape="mem", fs=12.5)
    for i in hot:
        cx = x0 + i * cw + cw / 2
        d.wire([(cx, 68), (cx, 112)], arrow="end")
    sw = 16 * cw / 8
    for j, t in enumerate(taps):
        cell(d, x0 + j * sw, 206, sw, 30, f"row for −{t}", cls="hot", fs=10.5, tcls="")
        d.wire([(x0 + j * sw + sw / 2, 164), (x0 + j * sw + sw / 2, 206)], arrow="end")
    d.dim(x0, 258, x0 + 16 * cw, 258, f"concatenated: 8 × {dnb} = {n} values")
    d.box("nm", 756, 197, 60, 48, "Norm", node="exactnorm", fs=12)
    d.wire([(x0 + 16 * cw, 221), (756, 221)], arrow="end")
    d.text(734, 213, n, "t-2", "middle", 10.5, halo=True)
    d.wire([(816, 221), (866, 221)], arrow="end")
    d.text(866, 262, "to the first", "t-2", "end", 10.5)
    d.text(866, 275, "ternary layer", "t-2", "end", 10.5)
    if dp is None:
        d.text(14, 290, "a|b = NC-1|NC-2", "t-2", "start", 10.5)
    return d


def embedding_hash(dp=None):
    D = HASHP[dp]["d"]
    d = Dg(W, 356, "Context embedding of the hash models: six indices are computed from the bytes at distances 1, 2, 3, 4, 8 and 16; "
                   "each index reads one row of its own table; the six rows are added element by element.", min_w=760)
    d.text(14, 22, "Step t predicts byte t. b1 is the byte just before it, b2 the one before that, and so on.", "t-b", "start", 12.5)
    x0, cw = 104, 38
    lab = [f"b{v}" for v in range(16, 0, -1)]
    taps = (16, 8, 4, 3, 2, 1)
    hot = [i for i, v in enumerate(range(16, 0, -1)) if v in taps]
    cells(d, x0, 36, cw, 26, lab, hot=hot)
    cell(d, x0 + 16 * cw + 10, 36, cw, 26, "t", cls="ghost")
    d.wire([(408, 62), (408, 96)], cls="bus")
    d.text(418, 84, "six taps: b1, b2, b3, b4, b8, b16", "t-2", "start", 10.5)
    idx = [("Byte", "b1", "257 rows", "8 b"),
           ("Pair hash", "(131·b1 + 17·b2) mod 512", "513 rows", "9 b"),
           ("Triple hash", "(37·b1 xor 13·b2 xor 3·b3) mod 512", "513 rows", "9 b"),
           ("Difference 2", "(b2 − b4) mod 256", "257 rows", "8 b"),
           ("Difference 4", "(b4 − b8) mod 256", "257 rows", "8 b"),
           ("Difference 8", "(b8 − b16) mod 256", "257 rows", "8 b")]
    bw, gap = 134, 10
    d.wire([(13 + bw / 2, 96), (13 + 5 * (bw + gap) + bw / 2, 96)], cls="bus")
    for i, (name, f, rows, aw) in enumerate(idx):
        x = 13 + i * (bw + gap)
        d.wire([(x + bw / 2, 96), (x + bw / 2, 108)], arrow="end")
        d.box(f"i{i}", x, 108, bw, 52, name, f, cls="box2", fs=12)
        d.box(f"t{i}", x, 196, bw, 50, f"{rows} × {D}", "table (ROM)", cls="mem", shape="mem", fs=12)
        d.wire([(x + bw / 2, 160), (x + bw / 2, 196)], arrow="end")
        d.text(x + bw / 2 + 6, 182, aw, "t-2", "start", 10.5)
        d.wire([(x + bw / 2, 246), (x + bw / 2, 282)], arrow="end")
        d.text(x + bw / 2 + 6, 268, D, "t-2", "start", 10.5)
    d.box("sum", 13, 282, 854, 30, "Add the six rows, element by element", fs=12.5)
    d.wire([(440, 312), (440, 338)], arrow="end")
    d.text(450, 334, f"x: {D} values, the vector the layer works on" if dp else "x: d values, the vector the layer works on", "t-2", "start", 11)
    if dp is None:
        d.text(14, 350, "d = 78 | 162 | 384 (NC-3 | NC-4 | NC-5)", "t-2", "start", 10.5)
    return d


# ---------------------------------------------------------------- causal convolution
def causal_conv(dp=None):
    third = {None: "d/3", "nc3": "26", "nc4": "54", "nc5": "128"}[dp]
    rng = {None: ("first third", "second third", "last third"),
           "nc3": ("channels 1–26", "channels 27–52", "channels 53–78"),
           "nc4": ("channels 1–54", "channels 55–108", "channels 109–162"),
           "nc5": ("channels 1–128", "channels 129–256", "channels 257–384")}[dp]
    stored = {None: "d/3 × (3 + 7 + 15)", "nc3": "26 × (3 + 7 + 15) = 650", "nc4": "54 × (3 + 7 + 15) = 1,350",
              "nc5": "128 × (3 + 7 + 15) = 3,200"}[dp]
    d = Dg(W, 318, "Multi-scale causal convolution: every channel takes a weighted sum of its own most recent inputs. One third of the "
                   "channels look back 4 steps, one third 8 steps and one third 16 steps. A SiLU function follows.", min_w=720)
    d.text(14, 22, "One channel of each group, seen along time. Copper cells are the inputs that channel uses at step t.", "t-b", "start", 12.5)
    x0, cw = 250, 28
    for i in range(16):
        d.text(x0 + i * cw + cw / 2, 50, "t" if i == 15 else f"−{15 - i}", "t-2 t-m", "middle", 9.5)
    for r, k in enumerate((4, 8, 16)):
        y = 58 + r * 62
        d.text(14, y + 13, rng[r].capitalize(), "t-b", "start", 12)
        d.text(14, y + 28, f"window of {k} steps; keeps {k - 1} past inputs", "t-2", "start", 11)
        cells(d, x0, y, cw, 30, [""] * 16, hot=range(16 - k, 16))
        d.box(f"s{r}", 720, y - 5, 84, 40, "Weighted sum", f"{k} weights", cls="box2", fs=11)
        d.wire([(x0 + 16 * cw, y + 15), (720, y + 15)], arrow="end")
        d.wire([(804, y + 15), (822, y + 15)], arrow="end")
    d.box("silu", 822, 54, 46, 162, "SiLU", cls="hot", fs=12)
    d.wire([(845, 216), (845, 246)], arrow="end")
    d.text(838, 262, "to the MinGRU", "t-2", "end", 11)
    d.text(838, 276, "projections", "t-2", "end", 11)
    d.box("dl", x0, 248, 16 * cw, 44, f"Delay line: {stored} stored values per stream", "the past inputs of every channel; all zero at the start of a block",
          cls="mem", shape="mem", node="state-memory", fs=12)
    d.text(14, 262, "State", "t-b", "start", 12)
    d.text(14, 277, f"each third is {third} channels wide", "t-2", "start", 11)
    return d


# ---------------------------------------------------------------- MinGRU
def mingru(dp=None):
    D = HASHP[dp]["d"]
    d = Dg(W, 318, "MinGRU recurrent state: two ternary projections of the current input give a gate z between 0 and 1 and a candidate c; "
                   "each channel's state moves a fraction z of the way toward c; the state is normalised, projected and added to the vector.",
           min_w=740)
    d.text(14, 150, "hc", "t-b", "start", 12.5)
    d.text(14, 164, f"{D} × 4 b", "t-2", "start", 10.5)
    d.wire([(38, 146), (64, 146)])
    d.dot(64, 146)
    d.wire([(64, 146), (64, 77), (90, 77)], arrow="end")
    d.wire([(64, 146), (64, 215), (90, 215)], arrow="end")
    d.box("rk", 90, 50, 138, 54, "Gate projection", f"ternary {D} → {D}, plus a bias", node="ternary-matvec", fs=12)
    d.box("sg", 258, 57, 80, 40, "sigmoid", shape="round", cls="box2", fs=12)
    d.box("rv", 90, 188, 138, 54, "Candidate projection", f"ternary {D} → {D}", node="ternary-matvec", fs=12)
    d.box("sp", 258, 195, 80, 40, "softplus", shape="round", cls="box2", fs=12)
    d.edge("rk.r", "sg.l")
    d.edge("rv.r", "sp.l")
    d.box("bl", 396, 108, 176, 76, "Blend, per channel", "s = (1 − z) · s_prev + z · c", cls="hot")
    d.wire([(338, 77), (368, 77), (368, 130), (396, 130)], arrow="end")
    d.text(258, 46, "z: the share to replace, 0 to 1", "t-2", "start", 10.5, halo=True)
    d.wire([(338, 215), (368, 215), (368, 162), (396, 162)], arrow="end")
    d.text(258, 252, "c: the new candidate", "t-2", "start", 10.5, halo=True)
    d.box("st", 414, 232, 140, 46, "State register", f"s: {D} values per stream", cls="mem", shape="mem", node="state-memory", fs=12)
    d.wire([(524, 184), (524, 232)], arrow="end")
    d.wire([(444, 232), (444, 184)], arrow="end")
    d.text(438, 212, "s_prev", "t-2", "end", 10.5, halo=True)
    d.text(530, 212, "s", "t-2", "start", 10.5, halo=True)
    d.box("nm", 606, 122, 54, 48, "Norm", node="exactnorm", fs=12)
    d.box("ro", 690, 119, 118, 54, "Output projection", f"ternary {D} → {D}", node="ternary-matvec", fs=12)
    plus(d, "a", 846, 146)
    d.edge("bl.r", "nm.l")
    hbus(d, "nm.r", "ro.l", None, "4 b")
    d.edge("ro.r", "a.l")
    d.wire([(846, 60), (846, 137)], arrow="end")
    d.text(840, 54, "x from the embedding", "t-2", "end", 10.5)
    d.wire([(846, 155), (846, 250)], arrow="end")
    d.text(840, 266, "x + recurrent term,", "t-2", "end", 10.5)
    d.text(840, 279, "on to hash attention and feed-forward", "t-2", "end", 10.5)
    d.text(14, 302, "The gate and the candidate depend only on the current input, so the loop contains one multiply-add and no matrix.", "t-2", "start", 11)
    return d


# ---------------------------------------------------------------- hash attention
def hash_attention(dp=None):
    P = HASHP[dp]
    D, kb = P["d"], P["kb"]
    nk = {None: "8 × b", "nc3": "64", "nc4": "72", "nc5": "80"}[dp]
    d = Dg(W, 396, "Hash attention data path: a ternary projection and a sign give 8 keys; a second projection and a sign give 8 values of "
                   "16 bits. Each head writes its value at the address held from the previous step and then reads the slot addressed by "
                   "the current key. The 8 read values are scaled and projected back to the vector width.", min_w=760)
    d.text(14, 160, "hp", "t-b", "start", 12.5)
    d.text(14, 174, f"{D} × 4 b", "t-2", "start", 10.5)
    d.wire([(36, 156), (60, 156)])
    d.dot(60, 156)
    d.wire([(60, 156), (60, 86), (84, 86)], arrow="end")
    d.wire([(60, 156), (60, 260), (84, 260)], arrow="end")
    d.box("q", 84, 60, 150, 52, "Key projection", f"ternary {D} → {nk}, plus a bias", node="ternary-matvec", fs=12)
    d.box("sgq", 258, 66, 64, 40, "sign", shape="round", cls="box2", fs=12)
    d.box("v", 84, 234, 150, 52, "Value projection", f"ternary {D} → 128", node="ternary-matvec", fs=12)
    d.box("sgv", 258, 240, 64, 40, "sign", shape="round", cls="box2", fs=12)
    d.edge("q.r", "sgq.l")
    d.edge("v.r", "sgv.l")
    d.box("tab", 560, 108, 172, 184, "Hash tables", f"one per head: {P['slots']} slots × 16 bits; 8 heads", cls="hot", shape="mem", node="state-memory")
    d.box("kd", 374, 178, 100, 44, "Hold one step", "key(t − 1)", cls="mem", shape="mem", fs=12)
    d.wire([(322, 86), (500, 86), (500, 140), (560, 140)], arrow="end")
    d.text(424, 79, f"key(t): 8 heads × {kb} bits", "t-2", "middle", 10.5, halo=True)
    d.text(554, 133, "read at", "t-m t-2", "end", 9.5, halo=True)
    dot_wire(d, [(350, 86), (350, 200), (374, 200)])
    d.wire([(474, 200), (560, 200)], arrow="end")
    d.text(554, 193, "write at", "t-m t-2", "end", 9.5, halo=True)
    d.wire([(322, 260), (560, 260)], arrow="end")
    d.text(420, 253, "value(t): 8 heads × 16 bits, each +1 or −1", "t-2", "middle", 10.5, halo=True)
    d.text(554, 276, "write data", "t-m t-2", "end", 9.5, halo=True)
    d.box("ho", 768, 174, 100, 52, "Read-out", f"scale, then ternary 128 → {D}", node="ternary-matvec", fs=12)
    d.wire([(732, 200), (768, 200)], arrow="end")
    d.text(749, 193, "r", "t-2 t-i", "middle", 11, halo=True)
    d.wire([(818, 226), (818, 292)], arrow="end")
    d.text(866, 308, f"ao: {D} values, added to the vector", "t-2", "end", 10.5)
    d.text(84, 330, "Every step, in every head, in this order:", "t-b", "start", 12)
    for y, num, verb, expr, why in ((350, "1", "write", "table[ key(t − 1) ] ← value(t)", "the previous state is filed together with what came after it"),
                                    (368, "2", "read", "r = table[ key(t) ]", "all zeros if this key has not been written in this block")):
        d.text(84, y, num, "t-m t-b", "start", 10.5)
        d.text(104, y, verb, "t-m t-b", "start", 10.5)
        d.text(150, y, expr, "t-m", "start", 10.5)
        d.text(368, y, why, "t-2", "start", 11)
    if dp is None:
        d.text(84, 388, "d = 78 | 162 | 384 and b = 8 | 9 | 10 key bits for NC-3 | NC-4 | NC-5", "t-2", "start", 10.5)
    return d


def hash_trace():
    d = Dg(W, 404, "Worked trace of one hash-attention head with a toy table of 8 slots. The key at step 3 equals the key at step 0, so the "
                   "read at step 3 returns the value that was written one step after step 0.", min_w=760)
    d.text(14, 20, "One head, a toy table of 8 slots (3-bit keys). Real tables have 256 to 1,024 slots.", "t-b", "start", 12.5)
    keys = [5, 2, 7, 5, 2]
    cols = [150 + i * 146 for i in range(5)]
    table = {}
    rows_y = {"step": 46, "key": 68, "val": 90, "wr": 112, "rd": 322}
    for name, y, lab in (("step", 46, "step t"), ("key", 68, "key(t)"), ("val", 90, "value(t)"), ("wr", 112, "1  write"), ("rd", 322, "2  read")):
        d.text(14, y, lab, "t-b" if name in ("wr", "rd") else "t-2", "start", 11.5)
    d.text(14, 150, "table after", "t-2", "start", 11)
    d.text(14, 164, "the write", "t-2", "start", 11)
    for s in range(8):
        d.text(140, 141 + s * 21, f"slot {s}", "t-m t-2", "end", 9.5)
    for i, x in enumerate(cols):
        k = keys[i]
        d.text(x + 58, 46, str(i), "t-b", "middle", 12)
        d.text(x + 58, 68, f"{k}  =  {k:03b}", "t-m", "middle", 11)
        d.text(x + 58, 90, f"v{i}", "t-m", "middle", 11)
        if i == 0:
            d.text(x + 58, 112, "nothing yet", "t-2", "middle", 10.5)
            wslot = None
        else:
            wslot = keys[i - 1]
            table[wslot] = f"v{i}"
            d.text(x + 58, 112, f"slot {wslot} ← v{i}", "t-m", "middle", 10.5)
        for s in range(8):
            cls = "hot" if s == wslot else "box2"
            cell(d, x + 8, 127 + s * 21, 100, 21, table.get(s, ""), cls=cls, fs=10.5)
        d.raw(f'<rect x="{x + 5:g}" y="{124 + k * 21:g}" width="106" height="27" class="zone" style="fill:none"/>', "front")
        got = table.get(k)
        d.text(x + 58, 322, f"slot {k}", "t-m", "middle", 10.5)
        d.text(x + 58, 337, f"returns {got}" if got else "empty: returns zeros", "t-m" if got else "t-2", "middle", 10.5)
    d.text(cols[3] + 58, 353, "v1 followed key 5 last time", "t-acc", "middle", 10.5)
    d.text(cols[4] + 58, 353, "v2 followed key 2 last time", "t-acc", "middle", 10.5)
    cell(d, 150, 372, 22, 14, "", cls="hot")
    d.text(178, 383, "slot written at this step (address = the key of the step before)", "t-2", "start", 10.5)
    d.raw('<rect x="520" y="372" width="22" height="14" class="zone" style="fill:none"/>', "front")
    d.text(548, 383, "slot read at this step (address = this step's key)", "t-2", "start", 10.5)
    d.text(150, 398, "At step 4 the write replaces v1 in slot 5 with v4. Each slot keeps only the most recent value.", "t-2", "start", 10.5)
    return d


def hash_vs_softmax():
    d = Dg(W, 250, "Cost of one step of softmax attention compared with hash attention. Softmax attention scores the query against every "
                   "earlier position and stores all of them. Hash attention uses the key as a memory address: one write and one read "
                   "per head, in a table of fixed size.", min_w=740)
    d.group(8, 8, 424, 234, "Softmax attention, step t")
    d.group(448, 8, 424, 234, "Hash attention, step t")
    # left
    d.box("lq", 20, 36, 76, 40, "query(t)", cls="box2", fs=11.5)
    xs = [124 + i * 30 for i in range(8)]
    d.wire([(96, 56), (xs[-1] + 13, 56)], cls="wire2")
    d.text(124, 48, "compared with the stored key of every earlier step", "t-2", "start", 10.5)
    for i, x in enumerate(xs):
        cell(d, x, 92, 26, 26, ". ." if i == 6 else "", cls="ghost" if i == 6 else "box2", tcls="t-2")
        d.wire([(x + 13, 56), (x + 13, 92)], arrow="end", cls="wire2")
        d.wire([(x + 13, 118), (x + 13, 146)], arrow="end", cls="wire2")
    d.text(20, 102, "stored keys of", "t-2", "start", 10.5)
    d.text(20, 115, "steps 1 … t − 1", "t-2", "start", 10.5)
    d.box("ls", 124, 146, 236, 34, "t − 1 scores, exponentials, one division", cls="box2", fs=11)
    d.box("lo", 376, 144, 46, 38, "sum", cls="box2", fs=11.5)
    d.edge("ls.r", "lo.l")
    d.text(20, 210, "Work and storage grow with the number of earlier bytes:", "t-2", "start", 10.5)
    d.text(20, 224, "4,095 comparisons for the last byte of a 4 KB block.", "t-2", "start", 10.5)
    # right
    d.box("rq", 460, 76, 76, 40, "key(t)", cls="hot", fs=11.5)
    for sl in range(6):
        cell(d, 604, 36 + sl * 24, 120, 24, ". . ." if sl == 4 else "", cls="hot" if sl == 2 else "box2", tcls="t-2")
    d.wire([(536, 96), (604, 96)], arrow="end")
    d.text(568, 89, "address", "t-2", "middle", 10.5, halo=True)
    d.box("ro", 764, 76, 96, 40, "value", cls="box2", fs=11.5)
    d.wire([(724, 96), (764, 96)], arrow="end")
    d.text(664, 194, "one slot of a fixed table", "t-2", "middle", 10.5)
    d.text(460, 210, "One write and one read per head and per byte, whatever the", "t-2", "start", 10.5)
    d.text(460, 224, "position in the block. Storage is the table: 2^b slots per head.", "t-2", "start", 10.5)
    return d


# ---------------------------------------------------------------- hash and state memory
STATE = {
    "nc3": dict(slots="256", hash="8 × 256 × 16 b = 4,096 B", copy="4,096 entries × 17 b = 8,704 B", conv="650 values", gru="78 values",
                placed=[("8T memory, 72 KB", "hash and copy tables of all streams; 28,615.7 µm²", 150)]),
    "nc4": dict(slots="512", hash="8 × 512 × 16 b = 8,192 B", copy="8,192 entries × 17 b = 17,408 B", conv="1,350 values", gru="162 values",
                placed=[("State memory, 80 KB", "64 KB hash tables + 16 KB convolution and MinGRU state; 8T macro, 31,352.8 µm²", 112),
                        ("Copy memory, 72 KB", "8 streams × 9 KB; 8T macro, 28,615.7 µm²", 92)]),
    "nc5": dict(slots="1,024", hash="8 × 1,024 × 16 b = 16,384 B", copy="8,192 entries × 17 b = 17,408 B", conv="3,200 values", gru="384 values",
                placed=[("State memory, 112 KB", "64 KB hash tables + 48 KB convolution and MinGRU state; 8T macro, 43,110.1 µm²", 112),
                        ("Copy memory, 72 KB", "8 streams × 9 KB; 8T macro, 28,615.7 µm²", 92)]),
}


def state_memory(dp="nc3"):
    P = STATE[dp]
    last = P["slots"].replace(",", "")
    d = Dg(W, 330, f"Hash and state memory of {NAME[dp]}. Left: the table of one attention head, with a write port addressed by the previous "
                   "key and a read port addressed by the current key. Middle: everything one stream keeps. Right: the memories of the "
                   "lane tile, which are compiled 8T macros.", min_w=760)
    d.text(14, 22, "The table of one head", "t-b", "start", 12.5)
    rows = ["slot 0", "slot 1", "slot 2", ". . .", f"slot {int(last) - 2}", f"slot {int(last) - 1}"]
    for r, lab in enumerate(rows):
        cell(d, 150, 40 + r * 28, 150, 28, lab, cls="hot" if r == 1 else "box2", tcls="t-m t-2", fs=10)
    d.raw('<rect x="147" y="149" width="156" height="34" class="zone" style="fill:none"/>', "front")
    d.raw('<path d="M156,40v168" class="wire"/>')
    d.text(112, 78, "write value(t)", "t-2", "end", 11)
    d.text(112, 92, "at key(t − 1)", "t-2", "end", 11)
    d.wire([(118, 82), (150, 82)], arrow="end")
    d.text(112, 170, "read at key(t)", "t-2", "end", 11)
    d.wire([(118, 166), (150, 166)], arrow="end")
    d.wire([(300, 166), (336, 166)], arrow="end")
    d.text(340, 170, "r, 16 bits", "t-2", "start", 11)
    d.dim(150, 226, 300, 226, "16 bits per slot", off=17)
    d.text(150, 262, "× 8 heads, each with its own address", "t-2", "start", 11)
    d.box("bit", 150, 274, 150, 46, "8T bit cell", "separate read port", cls="box2", node="cell-sram8t", fs=12,
          tip="A write and a read at two different addresses in one step need two ports. An 8T cell has a read port of its own. "
              "The lane memories are compiled from an 8T cell.")
    d.text(420, 22, "What one stream keeps", "t-b", "start", 12.5)
    items = [("Hash tables", P["hash"], "hot", "hash-attention"), ("Copy tables", P["copy"], "mem", "direct-copy"),
             ("Convolution delay line", P["conv"], "mem", "causal-conv"), ("MinGRU state", P["gru"], "mem", "mingru"),
             ("History", "32 bytes", "mem", "embedding")]
    for k, (lab, sub, cls, node) in enumerate(items):
        d.box(f"k{k}", 420, 36 + k * 52, 210, 44, lab, sub, cls=cls, shape="mem", node=node, fs=12)
    d.text(700, 22, "Placed in the lane tile", "t-b", "start", 12.5)
    y = 36
    for k, (lab, sub, hh) in enumerate(P["placed"]):
        d.box(f"p{k}", 700, y, 166, hh, lab, sub, cls="mem", shape="mem", fs=12)
        y += hh + 12
    d.wire([(630, 110), (700, 110)], arrow="end", cls="wire2")
    d.text(665, 103, "× streams", "t-2", "middle", 10.5, halo=True)
    d.text(700, y + 12, "Compiled 8T macros, layout checked", "t-2", "start", 10.5)
    d.text(700, y + 25, "against schematic. No silicon.", "t-2", "start", 10.5)
    return d


# ---------------------------------------------------------------- feed-forward network
def _chain(d, y, items, x0=56, gap=26):
    """Lay boxes left to right; items = (id, label, sub, w, cls, node, above, below). Returns the right edge."""
    x = x0
    prev = None
    for bid, lab, sub, w, cls, node, above, below in items:
        tall = cls == "hot"
        d.box(bid, x, y - (28 if tall else 24), w, 56 if tall else 48, lab, sub, cls=cls, node=node, fs=12)
        if prev:
            hbus(d, prev[0] + ".r", bid + ".l", prev[1], prev[2])
        prev = (bid, above, below)
        x += w + gap
    return x - gap, prev


def _worked_row(d, y):
    d.text(14, y, "One output of a ternary matrix, with numbers", "t-b", "start", 12.5)
    xs, w = 170, 46
    d.text(14, y + 32, "inputs, 4-bit codes", "t-2", "start", 11)
    cells(d, xs, y + 14, w, 26, ["3", "−2", "0", "5", "−7", "1", "0", "4"])
    d.text(14, y + 64, "weights of this row", "t-2", "start", 11)
    cells(d, xs, y + 46, w, 26, ["+1", "0", "−1", "0", "−1", "+1", "0", "0"], hot=(0, 2, 4, 5))
    d.text(xs + 8 * w + 16, y + 32, "add what sits under +1:  3 + 1 = 4", "t-2", "start", 11)
    d.text(xs + 8 * w + 16, y + 48, "subtract what sits under −1:  0 + (−7) = −7", "t-2", "start", 11)
    d.text(xs + 8 * w + 16, y + 66, "output = 4 − (−7) = 11, then × the row scale", "t-b", "start", 11.5)


FFNP = {
    None: ("d", "f"), "nc3": ("78", "256"), "nc4": ("162", "768"), "nc5": ("384", "1536"),
}


def ffn(dp=None):
    """Feed-forward network of the hash models, or the hidden layers of the lean models."""
    if dp == "nc1":
        d = Dg(W, 232, "Hidden layer of NC-1: the 48 normalised inputs are quantised to 4 bits, multiplied by a 96 × 48 ternary matrix, "
                       "passed through ReLU and squared, and normalised before the output head.", min_w=720)
        d.text(14, 66, "from the", "t-2", "start", 10.5)
        d.text(14, 79, "norm", "t-2", "start", 10.5)
        end, prev = _chain(d, 70, [("q1", "Quantise", "15 levels", 84, "box2", None, "48", "4 b"),
                                   ("m1", "Ternary matrix", "96 rows × 48 inputs, 65% zeros", 150, "hot", "ternary-matvec", "96", None),
                                   ("r1", "ReLU²", "max(0, y)²", 84, "box2", None, "96", None),
                                   ("n1", "Norm", None, 60, "box", "exactnorm", "96", None)], x0=70, gap=44)
        d.wire([(40, 70), (70, 70)], arrow="end")
        d.wire([(end, 70), (end + 60, 70)], arrow="end")
        d.text(end + 66, 74, "to the output head", "t-2", "start", 11)
        _worked_row(d, 140)
        return d
    if dp == "nc2":
        d = Dg(W, 306, "Hidden layers of NC-2: a 192 × 96 ternary layer with ReLU squared and a norm, then a 192 × 192 ternary layer with "
                       "ReLU squared and a norm whose output is added to its own input.", min_w=760)
        d.text(14, 56, "from the", "t-2", "start", 10.5)
        d.text(14, 69, "norm", "t-2", "start", 10.5)
        end, prev = _chain(d, 60, [("q1", "Quantise", "15 levels", 76, "box2", None, "96", "4 b"),
                                   ("m1", "Ternary matrix", "192 rows × 96 inputs", 124, "hot", "ternary-matvec", "192", None),
                                   ("r1", "ReLU²", "max(0, y)²", 76, "box2", None, "192", None),
                                   ("n1", "Norm", None, 56, "box", "exactnorm", None, None)], x0=62, gap=30)
        d.wire([(40, 60), (62, 60)], arrow="end")
        plus(d, "a", 824, 60)
        d.wire([(end, 60), (815, 60)], arrow="end")
        d.text(680, 53, "u: 192 values", "t-2", "middle", 10.5, halo=True)
        d.wire([(833, 60), (866, 60)], arrow="end")
        d.text(866, 46, "to the head", "t-2", "end", 10.5)
        end2, _ = _chain(d, 152, [("q2", "Quantise", "15 levels", 76, "box2", None, "192", "4 b"),
                                  ("m2", "Ternary matrix", "192 rows × 192 inputs", 124, "hot", "ternary-matvec", "192", None),
                                  ("r2", "ReLU²", "max(0, y)²", 76, "box2", None, "192", None),
                                  ("n2", "Norm", None, 56, "box", "exactnorm", None, None)], x0=372, gap=30)
        dot_wire(d, [(end + 20, 60), (end + 20, 104), (346, 104), (346, 152), (372, 152)])
        d.wire([(end2, 152), (824, 152), (824, 69)], arrow="end")
        d.text(62, 132, "The second layer adds to its own input:", "t-2", "start", 11)
        d.text(62, 148, "u ← u + norm( ReLU²( W2 · u ) )", "t-m", "start", 10.5)
        _worked_row(d, 214)
        return d
    D, F = FFNP[dp]
    d = Dg(W, 232, "Feed-forward network of the hash models: quantise, a ternary matrix that widens the vector, ReLU squared, a norm, "
                   "quantise again, zero-skip, and a ternary matrix that narrows the vector back.", min_w=780)
    d.text(14, 66, "hp", "t-b", "start", 12.5)
    end, prev = _chain(d, 70, [("q1", "Quantise", "15 levels", 70, "box2", None, D, "4 b"),
                               ("m1", "Ternary matrix", f"{F} rows × {D} inputs", 116, "hot", "ternary-matvec", F, None),
                               ("r1", "ReLU²", "max(0, y)²", 70, "box2", None, F, None),
                               ("n1", "Norm", None, 50, "box", "exactnorm", F, None),
                               ("q2", "Quantise", "15 levels", 70, "box2", None, F, "4 b"),
                               ("z", "Zero-skip", "chunks of 32", 80, "box", "zero-skip", F, "4 b"),
                               ("m2", "Ternary matrix", f"{D} rows × {F} inputs", 116, "hot", "ternary-matvec", None, None)], x0=50, gap=30)
    d.wire([(34, 70), (50, 70)], arrow="end")
    d.wire([(end, 70), (868, 70)], arrow="end")
    d.text(868, 112, f"{D} values," if dp else "d values,", "t-2", "end", 10.5)
    d.text(868, 125, "added to the vector", "t-2", "end", 10.5)
    _worked_row(d, 140)
    if dp is None:
        d.text(14, 226, "d = 78 | 162 | 384 and f = 256 | 768 | 1,536 for NC-3 | NC-4 | NC-5", "t-2", "start", 10.5)
    return d


# ---------------------------------------------------------------- zero-skip
def zero_skip(dp=None):
    nch = {None: "f / 32", "nc3": "8", "nc4": "24", "nc5": "48"}[dp]
    d = Dg(W, 352, "Zero-skip: the hidden vector is cut into chunks of 32 values. One enable bit per chunk says whether any of its values "
                   "is non-zero. AND gates hold the chunk's inputs at zero when the enable is low, so the 32 matrix columns the chunk "
                   "feeds do not switch.", min_w=740)
    d.text(14, 22, "The hidden vector after ReLU², the norm and the 4-bit quantiser, in chunks of 32 values", "t-b", "start", 12.5)
    pat = [1, 0, 1, 0, 0, 1, 0, 0]
    for i, nz in enumerate(pat):
        cell(d, 72 + i * 92, 38, 92, 34, "some non-zero" if nz else "all zero", cls="hot" if nz else "box2", tcls="" if nz else "t-2", fs=11)
        d.text(72 + i * 92 + 46, 86, f"{i * 32}–{i * 32 + 31}", "t-m t-2", "middle", 9.5)
    note = {None: "8 chunks shown; the pattern is an illustration", "nc3": "NC-3 has 8 chunks; the pattern is an illustration",
            "nc4": "NC-4 has 24 chunks, 8 shown; the pattern is an illustration",
            "nc5": "NC-5 has 48 chunks, 8 shown; the pattern is an illustration"}[dp]
    d.text(72, 104, note, "t-2", "start", 10.5)
    d.text(14, 142, "Inside one chunk, as built in the two bit-serial proof macros", "t-b", "start", 12.5)
    o = 18
    d.box("vals", 40, 190 + o, 118, 52, "32 values × 4 b", "of one chunk", cls="box2", fs=12)
    # enable path (top)
    g1 = gate(d, "or", 250, 158 + o, n_in=3, w=44, h=40)
    d.wire([(99, 190 + o), (99, 178 + o), (226, 178 + o)], cls="bus")
    for k in ("i0", "i1", "i2"):
        d.wire([(226, 178 + o), g1[k]])
    d.text(272, 150 + o, "any value non-zero? (outside the macro)", "t-2", "middle", 10.5)
    d.box("ff", 352, 160 + o, 76, 36, "Register", cls="mem", shape="mem", fs=11.5)
    d.wire([g1["o"], (352, 178 + o)], arrow="end")
    d.text(323, 171 + o, "enable", "t-2", "middle", 10.5, halo=True)
    g2 = gate(d, "and", 520, 196 + o, n_in=2, w=46, h=44)
    d.wire([(428, 178 + o), (470, 178 + o), (470, g2["i0"][1]), g2["i0"]], arrow="end")
    d.text(476, 171 + o, "enable, in step with the data", "t-2", "start", 10.5, halo=True)
    # data path (bottom)
    d.wire([(158, 229 + o), (500, 229 + o)], cls="bus")
    d.wire([(500, 229 + o), (510, 229 + o), (510, g2["i1"][1]), g2["i1"]], arrow="end")
    d.text(310, 222 + o, "32 wires, one bit of each value per cycle", "t-2", "middle", 10.5, halo=True)
    d.text(543, 258 + o, "32 AND gates,", "t-2", "middle", 10.5)
    d.text(543, 271 + o, "one per input", "t-2", "middle", 10.5)
    d.box("cols", 648, 190 + o, 196, 56, "32 columns of the next ternary matrix", "all inputs 0: its adders do not switch", node="ternary-matvec", fs=12)
    d.wire([g2["o"], (648, g2["o"][1])], arrow="end")
    d.text(607, g2["o"][1] - 7, "0 if skipped", "t-2", "middle", 10.5, halo=True)
    d.text(14, 320, f"Chunks in this design point: {nch}." if dp else "Chunks per design point: 8 | 24 | 48 (NC-3 | NC-4 | NC-5).", "t-2", "start", 11)
    d.text(14, 336, "The enable is an input port of the proof macros. The bit-parallel macros placed in the lanes have no enable input.",
           "t-2", "start", 11)
    return d


# ---------------------------------------------------------------- ExactNorm
def exactnorm():
    d = Dg(W, 292, "ExactNorm macro data path: square the 96 inputs, add the squares, find the leading one of the sum, look up a 5-bit "
                   "reciprocal square root, multiply every input by it, shift and clamp to 4 bits.", min_w=760)
    d.text(14, 60, "x", "t-b", "start", 12.5)
    d.text(14, 74, "96 × 4 b", "t-2", "start", 10.5)
    d.wire([(14, 82), (64, 82)], arrow="end")
    items = [("sq", "Square", "96 look-ups", 86, "box", None), ("su", "Add", "96 → 24 → 3 → 1, a 13-bit sum", 118, "box", None),
             ("ld", "Leading one", "exponent e, mantissa m", 110, "box", None), ("lu", "1/√ table", "32 entries × 5 b", 96, "mem", None),
             ("mu", "Multiply", "96 × (4 b × 5 b)", 100, "hot", None), ("sh", "Shift, clamp", "by 3 + ⌊e/2⌋, to −8…7", 110, "box", None)]
    x = 64
    prev = None
    edges = {}
    for bid, lab, sub, w, cls, node in items:
        d.box(bid, x, 54, w, 56, lab, sub, cls=cls, shape="mem" if cls == "mem" else "rect", fs=12)
        edges[bid] = (x, x + w)
        if prev:
            d.wire([(edges[prev][1], 82), (x, 82)], arrow="end")
        prev = bid
        x += w + 22
    d.wire([(edges["sh"][1], 82), (868, 82)], arrow="end")
    d.text(868, 72, "y", "t-b", "end", 12.5)
    d.text(868, 104, "96 × 4 b", "t-2", "end", 10.5)
    mx = (edges["mu"][0] + edges["mu"][1]) / 2
    dot_wire(d, [(48, 82), (48, 150), (mx, 150), (mx, 110)])
    d.text(300, 143, "the 96 inputs wait in registers until the gain is ready", "t-2", "middle", 10.5, halo=True)
    d.text(edges["lu"][1] + 11, 46, "gain, 5 b", "t-2", "middle", 10.5, halo=True)
    for lab, a, b in (("stage 1", edges["sq"][0], edges["su"][0] + 60), ("2", edges["su"][0] + 60, edges["su"][1]),
                      ("stage 3", edges["ld"][0], edges["lu"][1]), ("stage 4", edges["mu"][0], edges["mu"][1]),
                      ("stage 5", edges["sh"][0], edges["sh"][1])):
        d.dim(a, 196, b, 196, lab)
    d.text(64, 228, "Stage split of the five-stage version. The placed macro has six stages, and where its sixth register cut lies is not known.",
           "t-2", "start", 11)
    d.text(64, 252, "Example: 12 of the 96 inputs are 4, the rest 0. The sum of squares is 192 = 1.5 × 2^7, so e = 7 and m = 8. The table returns 18,",
           "t-2", "start", 11)
    d.text(64, 268, "the shift is 3 + 3 = 6 bits, and each 4 leaves as (4 × 18) >> 6 = 1. With only 3 such inputs the sum is 48, the shift 5 bits, and each leaves as 2.",
           "t-2", "start", 11)
    return d


# ---------------------------------------------------------------- direct copy
COPY = {
    None: dict(k=1, ngs="2, 3, 4 and 6", nt="four", sets="256 or 512", ways=4, ng=3, kb="8 or 9", cand="4 tables × 4 ways = up to 16 candidates per byte"),
    "lean": dict(k=2, ngs="2 and 4 (NC-1) or 2, 3, 4 and 6 (NC-2)", nt="two or four", sets="128 or 256", ways=2, ng=2, kb="7 or 8",
                 cand="tables × 2 ways = up to 4 (NC-1) or 8 (NC-2) candidates per byte"),
    "nc1": dict(k=2, ngs="2 and 4", nt="two", sets="128", ways=2, ng=2, kb="7", cand="2 tables × 2 ways = up to 4 candidates per byte"),
    "nc2": dict(k=2, ngs="2, 3, 4 and 6", nt="four", sets="256", ways=2, ng=2, kb="8", cand="4 tables × 2 ways = up to 8 candidates per byte"),
    "nc3": dict(k=1, ngs="2, 3, 4 and 6", nt="four", sets="256", ways=4, ng=3, kb="8", cand="4 tables × 4 ways = up to 16 candidates per byte"),
    "nc4": dict(k=1, ngs="2, 3, 4 and 6", nt="four", sets="512", ways=4, ng=3, kb="9", cand="4 tables × 4 ways = up to 16 candidates per byte"),
    "nc5": dict(k=1, ngs="2, 3, 4 and 6", nt="four", sets="512", ways=4, ng=3, kb="9", cand="4 tables × 4 ways = up to 16 candidates per byte"),
}


def direct_copy(dp=None):
    P = COPY[dp]
    k2 = P["k"] == 2
    ng, ways = P["ng"], P["ways"]
    unit = "byte pair" if k2 else "byte"
    d = Dg(W, 420 if k2 else 404, f"Direct copy: the last {ng} bytes are hashed to a set number and an 8-bit tag. The set holds {ways} "
           f"entries, each a tag and a {unit}. Every entry whose tag matches proposes its {unit} as a candidate. One step later the "
           f"same set receives the {unit} that came next.", min_w=760)
    d.text(14, 22, f"One of the {P['nt']} tables: the one keyed by the last {ng} bytes. "
                   + ("Step t predicts bytes 2t and 2t + 1." if k2 else "Step t predicts byte t."), "t-b", "start", 12.5)
    cw = 40
    labs = [f"2t−{v}" for v in range(6, 0, -1)] if k2 else [f"t−{v}" for v in range(6, 0, -1)]
    cells(d, 40, 40, cw, 28, labs, hot=range(6 - ng, 6), fs=9.5)
    if k2:
        cell(d, 288, 40, 40, 28, "2t", cls="ghost", fs=9.5)
        cell(d, 328, 40, 44, 28, "2t+1", cls="ghost", fs=9.5)
        wx = 330
    else:
        cell(d, 288, 40, 40, 28, "t", cls="ghost", fs=9.5)
        wx = 308
    hx = 40 + (6 - ng / 2) * cw
    d.box("hs", 40, 108, 250, 56, f"Hash the last {ng} bytes", f"one mix gives the set number ({P['kb']} bits), a second mix an 8-bit tag",
          cls="box", fs=12.5)
    d.wire([(hx, 68), (hx, 108)], arrow="end")
    # the table
    gx, gy, gw, rh = 436, 84, 264, 26
    d.text(gx - 6, 52, f"One table: {P['sets']} sets × {ways} ways", "t-b", "start", 11.5)
    d.text(gx - 6, 67, f"an entry holds a valid bit, an 8-bit tag and a {unit}", "t-2", "start", 10.5)
    d.raw(f'<rect x="{gx - 6}" y="{gy}" width="6" height="{5 * rh}" class="mem"/>')
    wcw = gw / ways
    ex = (["A7 · 20 61", "3C · 6F 6E"] if k2 else ["A7 · 20", "3C · 6F", "A7 · 72", "empty"])
    match = (0,) if k2 else (0, 2)
    for r in range(5):
        for w_ in range(ways):
            sel = r == 2
            txt = ex[w_] if sel else (". . ." if (r in (1, 3) and w_ == 0) else "")
            cls = ("hot" if w_ in match else "box2") if sel else "box2"
            cell(d, gx + w_ * wcw, gy + r * rh, wcw, rh, txt, cls=cls, fs=10, tcls="t-m" if sel else "t-m t-2")
    for w_ in range(ways):
        d.text(gx + w_ * wcw + wcw / 2, gy + 5 * rh + 13, f"way {w_}", "t-m t-2", "middle", 9.5)
    ry = gy + 2 * rh + rh / 2
    d.wire([(290, 124), (372, 124), (372, ry + 6), (gx - 6, ry + 6)], arrow="end")
    d.text(331, 117, "set", "t-2", "middle", 10.5, halo=True)
    d.wire([(wx, 68), (wx, 88), (400, 88), (400, ry - 6), (gx - 6, ry - 6)], arrow="end", dash=True, cls="wire2")
    d.text(wx + 8, 82, "written one step later", "t-2", "start", 10.5, halo=True)
    d.box("cmp", 454, 250, 228, 44, "Compare stored tags with this tag", f"{ways} ways at once", cls="box2", fs=12)
    d.wire([(290, 148), (352, 148), (352, 272), (454, 272)], arrow="end")
    d.text(358, 265, "tag A7", "t-2", "start", 10.5, halo=True)
    d.wire([(gx + gw / 2, gy + 5 * rh), (gx + gw / 2, 250)], arrow="end")
    d.box("cand", 726, 246, 140, 52, "Candidates", ("the pair 20 61" if k2 else "20 and 72"), cls="hot", fs=12)
    d.edge("cmp.r", "cand.l")
    d.box("vote", 726, 126, 140, 76, "Vote", "each candidate adds its gate to the logit of the value it proposes", node="nibble-softmax", fs=12)
    d.edge("cand.t", "vote.b")
    d.wire([(760, 96), (760, 126)], arrow="end")
    d.text(786, 62, "one gate per way,", "t-2", "end", 10.5)
    d.text(786, 75, "from the head", "t-2", "end", 10.5)
    d.text(760, 90, "", "t-2", "middle", 10.5)
    d.wire([(836, 126), (836, 96)], arrow="end")
    d.text(866, 75, "to the softmax", "t-2", "end", 10.5)
    y = 320
    wr = ("one step later the set stores (tag, the pair that came) in way 0; the older entry moves back or is dropped" if k2 else
          "once byte t is known, the set stores (tag, byte t) in way 0; older entries move back one way and the last is dropped")
    for num, verb, why in (("1", "read", f"hash the last {ng} bytes; every way of that set whose tag matches proposes its {unit}"),
                           ("2", "write", wr)):
        d.text(40, y, num, "t-m t-b", "start", 10.5)
        d.text(58, y, verb, "t-m t-b", "start", 10.5)
        d.text(104, y, why, "t-2", "start", 11)
        y += 16
    d.text(104, y, "an entry that already holds the same tag and " + unit + " only moves to the front", "t-2", "start", 11)
    y += 20
    d.text(40, y, f"Tables: one for each n-gram length ({P['ngs']}). " + P["cand"][0].upper() + P["cand"][1:] + ".", "t-2", "start", 11)
    y += 16
    d.text(40, y, "All tables are cleared at the start of every block, so a block can be decoded on its own. Set and tag values here are illustrative.",
           "t-2", "start", 11)
    if k2:
        y += 16
        d.text(40, y, "The pair in an entry supplies one candidate for byte 2t and one for byte 2t + 1. Pairs at both byte alignments are stored.",
               "t-2", "start", 11)
    return d


def local_candidates():
    d = Dg(W, 236, "Local candidates: sixteen guesses for the next byte taken from the last 32 bytes. Ten are earlier bytes as they are, "
                   "two are the constants 0x00 and 0xFF, and four continue a straight line through two earlier bytes.", min_w=740)
    d.text(14, 22, "Sixteen guesses for byte t, made from nearby bytes with wires and four small subtractors", "t-b", "start", 12.5)
    taps = (32, 24, 16, 12, 8, 6, 4, 3, 2, 1)
    x0, cw = 64, 22
    dist = list(range(32, 0, -1))
    cells(d, x0, 38, cw, 24, [str(v) if v in taps else "" for v in dist], hot=[i for i, v in enumerate(dist) if v in taps], fs=9.5)
    cell(d, x0 + 32 * cw + 8, 38, 30, 24, "t", cls="ghost", fs=10)
    d.text(x0 - 6, 54, "distance", "t-2", "end", 10.5)
    d.box("a", 64, 112, 250, 52, "Ten bytes as they are", "at distances 1, 2, 3, 4, 6, 8, 12, 16, 24 and 32", cls="box", fs=12)
    d.box("b", 334, 112, 170, 52, "Two constants", "0x00 and 0xFF, always valid", cls="box", fs=12)
    d.box("c", 524, 112, 290, 52, "Four straight-line guesses", "2 · b[s] − b[2s], modulo 256, for s = 1, 2, 4, 8", cls="box", fs=12)
    for x in (189, 669):
        d.wire([(x, 62), (x, 100)], cls="bus")
        d.wire([(x, 100), (x, 112)], arrow="end")
    d.wire([(419, 96), (419, 112)], arrow="end")
    d.text(419, 90, "fixed values", "t-2", "middle", 10.5)
    d.box("o", 64, 196, 750, 30, "16 candidates, each with a valid bit; a guess is not valid if a byte it needs lies before the start of the block", cls="hot", fs=11.5)
    for x in (189, 419, 669):
        d.wire([(x, 164), (x, 196)], arrow="end")
    return d


# ---------------------------------------------------------------- nibble softmax
def nibble_softmax():
    d = Dg(W, 366, "Nibble softmax. Top: a byte is coded as its high nibble and then its low nibble; the low-nibble logits receive a "
                   "correction read from a table addressed by the high nibble of this byte and of the last byte before the pair. Bottom: the data "
                   "path of one 16-way softmax macro, from 16 logits to 16 integer frequencies that add to 64.", min_w=780)
    d.text(14, 22, "One byte is coded as two nibbles: the high four bits first, then the low four bits given the high ones", "t-b", "start", 12.5)
    d.box("hl", 14, 44, 126, 48, "16 logits, high nibble", "head + candidate votes", cls="box2", fs=11.5)
    d.box("s1", 174, 44, 112, 48, "Softmax, 16-way", cls="hot", fs=12)
    d.box("c1", 320, 44, 112, 48, "Coder", "codes the high nibble", node="entropy-coder", fs=12)
    d.box("lut", 478, 44, 126, 48, "Hi→lo table", "256 rows × 16 values", cls="mem", shape="mem", fs=12)
    d.edge("hl.r", "s1.l")
    hbus(d, "s1.r", "c1.l", "16")
    d.edge("c1.r", "lut.l")
    d.text(455, 37, "high nibble", "t-2", "middle", 10.5, halo=True)
    d.wire([(650, 68), (604, 68)], arrow="end")
    d.text(656, 65, "high nibble of the", "t-2", "start", 10.5)
    d.text(656, 78, "byte before the pair", "t-2", "start", 10.5)
    d.box("ll", 320, 126, 126, 48, "16 logits, low nibble", "head + candidate votes", cls="box2", fs=11.5)
    plus(d, "a", 541, 150)
    d.box("s2", 586, 126, 112, 48, "Softmax, 16-way", cls="hot", fs=12)
    d.box("c2", 732, 126, 112, 48, "Coder", "codes the low nibble", node="entropy-coder", fs=12)
    d.edge("lut.b", "a.t")
    d.text(547, 116, "16 corrections", "t-2", "start", 10.5, halo=True)
    d.edge("ll.r", "a.l")
    d.edge("a.r", "s2.l")
    hbus(d, "s2.r", "c2.l", "16")
    d.wire([(844, 150), (870, 150)], arrow="end")
    d.text(14, 212, "Inside one 16-way softmax macro (10 pipeline stages)", "t-b", "start", 12.5)
    d.text(14, 254, "16 logits", "t-2", "start", 10.5)
    d.text(14, 267, "6 b each", "t-2", "start", 10.5)
    items = [("mx", "Find max", "16 → 4 → 1", 80, "box"), ("sb", "Subtract", "d = max − logit", 88, "box"),
             ("ex", "Power table", "63 · 2^(−d/4)", 92, "mem"), ("su", "Add", "16 terms, 10 b", 80, "box"),
             ("rc", "Reciprocal", "shift + 16-entry table", 104, "mem"), ("ml", "Multiply", "16 × (6 b × 7 b)", 88, "box"),
             ("fx", "Floor and fix", "each ≥ 1, sum = 64", 100, "hot")]
    x = 74
    span = {}
    prev = None
    for bid, lab, sub, w, cls in items:
        d.box(bid, x, 230, w, 56, lab, sub, cls=cls, shape="mem" if cls == "mem" else "rect", fs=12)
        span[bid] = (x, x + w)
        if prev:
            d.wire([(span[prev][1], 258), (x, 258)], arrow="end")
        prev = bid
        x += w + 20
    d.wire([(60, 258), (74, 258)], arrow="end")
    for lab, a, b in (("stages 1–2", span["mx"][0], span["mx"][1]), ("3", span["sb"][0], span["ex"][1]), ("4–5", span["su"][0], span["rc"][1]),
                      ("6–7", span["ml"][0], span["ml"][1]), ("8–10", span["fx"][0], span["fx"][1])):
        d.dim(a, 312, b, 312, lab)
    d.wire([(span["fx"][0] + 50, 286), (span["fx"][0] + 50, 330)], arrow="end")
    d.text(866, 346, "16 frequencies of 6 bits and their running sums, to the coder", "t-2", "end", 11)
    d.text(14, 346, "One logit unit is a quarter of a factor of two.", "t-2", "start", 11)
    d.text(14, 360, "NC-1 and NC-2 code two bytes per step: four of these macros and four coders per lane.", "t-2", "start", 11)
    return d


def softmax256(dp=None):
    d = Dg(W, 236, "Output coding of the hash models. The floating-point reference uses a 256-way softmax, a conversion to eight bit "
                   "probabilities and a software binary arithmetic coder. The lane tile places two nibble softmax macros and two coder "
                   "macros in 64ths, whose arithmetic was evaluated with a bit-exact software model.", min_w=740)
    d.text(14, 22, "Floating-point reference", "t-b", "start", 12.5)
    d.box("lg", 14, 38, 150, 52, "256 logits", "head + candidate votes", cls="box2", fs=12)
    d.box("sm", 200, 38, 150, 52, "Softmax, 256-way", "in software, floating point", cls="hot", fs=12)
    d.box("bt", 386, 38, 176, 52, "Eight bit probabilities", "one yes/no question per bit, top bit first", cls="box2", fs=12)
    d.box("ac", 598, 38, 176, 52, "Binary arithmetic coder", "software, 32-bit range", node="entropy-coder", fs=12)
    d.edge("lg.r", "sm.l")
    hbus(d, "sm.r", "bt.l", "256")
    hbus(d, "bt.r", "ac.l", "8")
    d.wire([(774, 64), (866, 64)], arrow="end")
    d.text(820, 57, "bits", "t-2", "middle", 10.5, halo=True)
    d.text(14, 132, "What is placed in the lane tile", "t-b", "start", 12.5)
    d.box("nb", 200, 148, 150, 56, "2 nibble softmax macros", "16-way each, 64ths", fs=12)
    d.box("tc", 386, 148, 176, 56, "2 coder macros", "one range-ANS step each, 64ths", node="entropy-coder", fs=12)
    d.edge("nb.r", "tc.l", cls="wire2")
    d.text(598, 166, "Their cost in bits was measured with a bit-exact", "t-2", "start", 11)
    d.text(598, 182, "software model. A 1024ths version exists as two", "t-2", "start", 11)
    d.text(598, 198, "standalone macros and is not in any routed lane.", "t-2", "start", 11)
    return d


# ---------------------------------------------------------------- entropy coder
def entropy_coder():
    d = Dg(W, 368, "Entropy coder. Top: the software reference path, a binary arithmetic coder fed with eight bit "
                   "probabilities per byte. Bottom: the hardened coder macro, one range-ANS step in seven pipeline stages around a file "
                   "of sixteen 12-bit states that take turns.", min_w=780)
    d.text(14, 22, "Reference: the software arithmetic coder", "t-b", "start", 12.5)
    d.box("p", 14, 36, 150, 48, "Probabilities", "of each byte or nibble value", cls="box2", fs=12)
    d.box("bp", 200, 36, 176, 48, "Eight bit probabilities", "one yes/no question per bit", cls="box2", fs=12)
    d.box("ac", 412, 36, 200, 48, "Binary arithmetic coder", "32-bit range, 28-bit probabilities", cls="hot", fs=12)
    d.edge("p.r", "bp.l")
    d.edge("bp.r", "ac.l")
    d.wire([(612, 60), (680, 60)], arrow="end")
    d.text(688, 64, "bits (reference sizes)", "t-2", "start", 11)
    d.text(14, 128, "Hardened, and placed in every lane: one range-ANS step per nibble, in 64ths", "t-b", "start", 12.5)
    d.box("st", 14, 168, 96, 100, "State file", "16 states × 12 b, in flip-flops", cls="mem", shape="mem", fs=12)
    stages = [("S1", "read this stream's state"), ("S2", "pick f and CDF, test for overflow"), ("S3", "1/f from a table"),
              ("S4", "partial products"), ("S5", "quotient q"), ("S6", "q · f"), ("S7", "new state")]
    x = 134
    for i, (lab, sub) in enumerate(stages):
        d.box(f"s{i}", x, 190, 92, 56, lab, sub, cls="hot" if i == 6 else "box", fs=12)
        if i:
            d.wire([(x - 12, 218), (x, 218)], arrow="end")
        x += 104
    d.wire([(110, 218), (134, 218)], arrow="end")
    d.wire([(804, 246), (804, 292), (62, 292), (62, 268)], arrow="end")
    d.text(134, 286, "written back 7 cycles after it was read; 16 streams take turns, so a state is not needed again for 16 cycles", "t-2", "start", 10.5, halo=True)
    d.wire([(284, 158), (284, 190)], arrow="end")
    d.text(134, 152, "symbol (4 b), its frequency f and running sum CDF (6 b each), from the softmax", "t-2", "start", 10.5)
    d.wire([(804, 190), (804, 160)], arrow="end")
    d.text(866, 152, "6 bits out when the state would overflow", "t-2", "end", 10.5)
    d.text(14, 322, "Encode:", "t-b", "start", 11.5)
    d.text(74, 322, "x ← (x div f) · 64 + (x mod f) + CDF", "t-m", "start", 11)
    d.text(14, 342, "Decode:", "t-b", "start", 11.5)
    d.text(74, 342, "slot = x mod 64 picks the symbol;  x ← f · (x div 64) + slot − CDF", "t-m", "start", 11)
    d.text(14, 360, "Sizes with this coder come from a bit-exact software model. A 1024ths version is a standalone macro.", "t-2", "start", 11)
    return d


def build():
    g = {}
    g["x-lane-lean"] = lane_lean(None)
    g["x-lane-hash"] = lane_hash(None)
    for dp in ("nc1", "nc2"):
        g[f"x-lane-{dp}"] = lane_lean(dp)
    for dp in ("nc3", "nc4", "nc5"):
        g[f"x-lane-{dp}"] = lane_hash(dp)
    g["x-embedding"] = embedding_hash(None)
    g["x-embedding-lean"] = embedding_lean(None)
    g["x-causal-conv"] = causal_conv(None)
    g["x-mingru"] = mingru(None)
    g["x-hash-attention"] = hash_attention(None)
    g["x-hash-trace"] = hash_trace()
    g["x-hash-vs-softmax"] = hash_vs_softmax()
    g["x-state-memory"] = state_memory("nc3")
    g["x-ffn"] = ffn(None)
    g["x-ffn-lean"] = ffn("nc1")
    g["x-zero-skip"] = zero_skip(None)
    g["x-exactnorm"] = exactnorm()
    g["x-direct-copy"] = direct_copy(None)
    g["x-direct-copy-lean"] = direct_copy("lean")
    g["x-local-candidates"] = local_candidates()
    g["x-nibble-softmax"] = nibble_softmax()
    g["x-softmax-256"] = softmax256()
    g["x-entropy-coder"] = entropy_coder()
    return g
