# -*- coding: utf-8 -*-
"""Diagrams for Chapter 4, Microarchitecture.

Floorplans are drawn to scale from src/facts/layout_data.json, the placement coordinates the explorer
also uses. Hatched blocks are memory area models. Dashed outlines are budgets, assumptions, or blocks
that exist only as RTL and arithmetic.
"""
import json
import pathlib

from lib.diagram import Dg, esc

SRC = pathlib.Path(__file__).resolve().parent
LAY = json.loads((SRC / "facts" / "layout_data.json").read_text())
KEY = {"nc1": "U0_K2_1L", "nc2": "D1_K2_2L_6KB", "nc3": "D2_Dense_1L_HFV3", "nc4": "D3_Dense_1L_d162",
       "nc5": "D5_Dense_1L_d384"}

FILL = {"mv": "s1", "head": "s3", "small": "s4", "mem": "s2", "ctrl": "mute", "hier": "nc1"}
WHAT = {"mv": "Matrix-vector macro, 48 × 96", "head": "Head macro, 96 × 52", "mem": "Memory area model",
        "ctrl": "Controller or canary placeholder", "hier": "Lane"}


def kind(t):
    t = t.lower()
    if t.startswith("sram") or t.startswith("rom"):
        return "mem"
    if t.startswith("wg_w1"):
        return "mv"
    if t.startswith("wg_head"):
        return "head"
    if t.startswith("blk_exactnorm") or t.startswith("blk_nibble") or t.startswith("blk_tans"):
        return "small"
    if t.startswith("bitpar_matvec"):
        return "tile"
    if t.startswith("pc_hbm3e_ctrl") or t.startswith("blk_avfs"):
        return "ctrl"
    return "hier"


def small_name(t):
    t = t.lower()
    if "exactnorm" in t:
        return "ExactNorm macro"
    if "softmax" in t:
        return "Nibble softmax macro"
    return "Entropy coder macro"


class Plan:
    """Maps layout micrometres to canvas pixels. rot turns the block 90 degrees clockwise (layout up goes right)."""

    def __init__(self, W, H, ox, oy, sc, rot=False):
        self.W, self.H, self.ox, self.oy, self.sc, self.rot = W, H, ox, oy, sc, rot

    def rect(self, x, y, w, h):
        s = self.sc
        if self.rot:
            return self.ox + y * s, self.oy + x * s, h * s, w * s
        return self.ox + x * s, self.oy + (self.H - y - h) * s, w * s, h * s

    @property
    def size(self):
        return (self.H * self.sc, self.W * self.sc) if self.rot else (self.W * self.sc, self.H * self.sc)


def draw_insts(d, P, insts, macros, offx=0.0, offy=0.0, tips=True, hier_fill=None):
    for i in insts:
        k = kind(i["type"])
        x, y = offx + i["x"], offy + i["y"]
        px, py, pw, ph = P.rect(x, y, i["w"], i["h"])
        if k == "tile":
            d.raw(f'<rect x="{px:.1f}" y="{py:.1f}" width="{pw:.1f}" height="{ph:.1f}" class="grp2"/>')
            draw_insts(d, P, macros[i["type"]]["instances"], macros, x, y, tips)
            continue
        fill = hier_fill if (k == "hier" and hier_fill) else FILL[k]
        tip = ""
        if tips:
            name = small_name(i["type"]) if k == "small" else WHAT[k]
            tip = f' data-tip="{esc(name)}, {i["w"]:g} × {i["h"]:g} µm"'
        d.raw(f'<rect x="{px:.1f}" y="{py:.1f}" width="{max(pw, 1):.1f}" height="{max(ph, 1):.1f}" class="f-{fill} lay"{tip}/>')
        if k == "mem":
            d.raw(f'<rect x="{px:.1f}" y="{py:.1f}" width="{pw:.1f}" height="{ph:.1f}" fill="url(#h-lay)" pointer-events="none"/>')


def swatch(d, x, y, fill, label, hatch=False, cls=None, w=16):
    c = cls or f"f-{fill} lay"
    d.raw(f'<rect x="{x:g}" y="{y:g}" width="{w:g}" height="12" class="{c}"/>', "front")
    if hatch:
        d.raw(f'<rect x="{x:g}" y="{y:g}" width="{w:g}" height="12" fill="url(#h-lay)"/>', "front")
    d.text(x + w + 7, y + 10.5, label, "t-2", "start", 11.5)


def cell(d, x, y, w, h, text, cls="box2", tcls="", fs=11):
    d.raw(f'<rect x="{x:g}" y="{y:g}" width="{w:g}" height="{h:g}" class="{cls}"/>')
    if text:
        d.text(x + w / 2, y + h / 2 + fs * 0.35, text, tcls, "middle", fs)


# ---------------------------------------------------------------- the lane as a pipeline
def lane_pipe():
    d = Dg(920, 380, "One NC-1 lane as a pipeline: context gather, a matrix-vector macro, a normaliser, two heads, four "
                     "softmax macros and four entropy coders, 31 register stages in all, with the decode loop that returns "
                     "decoded bytes to the stream's history and the rotation over sixteen streams that hides it.", min_w=780)
    d.group(6, 8, 908, 342, "One NC-1 lane · two bytes per step · 31 register stages = 4 + 6 + 4 + 10 + 7, measured on the routed tile")
    y, h = 66, 70
    d.box("ctx", 16, y, 132, h, "Context gather", "8 history taps, embedding look-up, candidates", cls="box2", node="embedding")
    d.box("w1", 170, y, 120, h, "Matvec W1", "48 → 96, ternary\n4 stages", node="ternary-matvec")
    d.box("nrm", 312, y, 120, h, "ExactNorm", "RMS, 96 channels\n6 stages", node="exactnorm")
    d.box("hd", 454, y, 120, h, "2 heads", "96 → 52 each\n4 stages", node="ternary-matvec")
    d.box("sm", 596, y, 120, h, "4 softmaxes", "16-way, sum to 64\n10 stages", node="nibble-softmax")
    d.box("ec", 738, y, 166, h, "4 entropy coders", "16 interleaved states each\n7 stages", cls="hot", node="entropy-coder")
    for a, b in (("ctx", "w1"), ("w1", "nrm"), ("nrm", "hd"), ("hd", "sm"), ("sm", "ec")):
        d.edge(f"{a}.r", f"{b}.l")
    # encode input: bytes to the context and, delayed, to the coders
    d.wire([(48, 44), (48, y)], arrow="end")
    d.wire([(48, 44), (872, 44), (872, y)], cls="wire2", arrow="end")
    d.dot(48, 44)
    d.text(58, 39, "encode: the two bytes of this step enter the history now and reach the coders with their probabilities", "t-2", "start", 11)
    # per-stream state and tables
    d.group(10, 168, 144, 172, None, cls="grp2")
    d.text(18, 184, "PER STREAM", "t-m t-2 cap", "start", 10)
    d.box("hist", 18, 190, 128, 40, "History", "33 raw bytes", shape="mem", fs=12)
    d.box("copy", 18, 236, 128, 40, "Copy cache", "1.5 KB, two tables", shape="mem", fs=12, node="direct-copy")
    d.text(18, 289, "SHARED", "t-m t-2 cap", "start", 10)
    d.box("rom", 18, 293, 128, 44, "ROM, 4.75 KB", "embeddings and nibble tables", shape="mem", fs=12, cls="box2", node="embedding")
    d.wire([(82, y + h), (82, 168)], arrow="both")
    # decode loop
    d.wire([(804, y + h), (804, 210), (146, 210)], cls="hotln", arrow="end")
    d.text(470, 204, "decode: the two decoded bytes return to this stream's history and copy cache", "t-acc", "middle", 11.5, halo=True)
    # coder state loop
    d.wire([(774, y + h), (774, 158), (750, 158), (750, y + h)], cls="wire2", arrow="end")
    d.text(744, 162, "coder state, a 7-stage loop", "t-2", "end", 11)
    # compressed bits
    d.wire([(884, y + h), (884, 228)], arrow="both")
    d.text(898, 244, "compressed bits: out when encoding,", "t-2", "end", 11)
    d.text(898, 258, "in when decoding", "t-2", "end", 11)
    # stream rotation
    x0, yy = 186, 288
    d.text(x0, yy - 10, "SIXTEEN STREAMS TAKE TURNS, ONE PER CLOCK", "t-m t-2 cap", "start", 10)
    for i in range(16):
        cell(d, x0 + i * 30, yy, 28, 22, str(i), "hot" if i == 0 else "box2", "t-m", 10.5)
    d.wire([(x0 + 14, yy + 22), (x0 + 14, yy + 36), (x0 + 16 * 30 + 6, yy + 36), (x0 + 16 * 30 + 6, yy + 11),
            (x0 + 16 * 30 - 2, yy + 11)], cls="wire2", arrow="start")
    d.text(x0 + 16 * 30 + 18, yy + 4, "Stream 0 enters on clock 0 and again", "t-2", "start", 11)
    d.text(x0 + 16 * 30 + 18, yy + 18, "on clock 16. Sixteen was chosen for", "t-2", "start", 11)
    d.text(x0 + 16 * 30 + 18, yy + 32, "a loop estimated at 12 to 15 clocks.", "t-2", "start", 11)
    d.text(10, 368, "Encoding has no loop. Memories are area models. No simulation runs data through a whole lane; the leaf macros are verified one by one.",
           "t-2", "start", 11)
    return d


# ---------------------------------------------------------------- five lane tiles at one scale
def lanes():
    sc = 0.25
    d = Dg(920, 548, "The five lane tiles drawn at one scale from their placement coordinates, from NC-1 at 324 by 199 micrometres "
                     "to NC-5 at 702 by 3,456 micrometres. NC-2 to NC-5 are tilings of the same matrix-vector macro.", min_w=780)

    def one(dp, ox, oy):
        L = LAY[KEY[dp]]["lane"]
        W, H = L["outline_um"]
        P = Plan(W, H, ox, oy, sc, rot=True)
        pw, ph = P.size
        d.raw(f'<rect x="{ox:g}" y="{oy:g}" width="{pw:.1f}" height="{ph:.1f}" class="die"/>')
        draw_insts(d, P, L["instances"], LAY[KEY[dp]]["macros"])
        return pw, ph

    y1 = 40
    labels = {
        "nc1": ("NC-1", "324 × 198.72 µm", "routed, 0 violations"),
        "nc2": ("NC-2", "324 × 501.12 µm", "routed, 0 violations"),
        "nc3": ("NC-3", "324 × 561.6 µm", "routed, 0 violations"),
    }
    x = 24
    for dp in ("nc1", "nc2", "nc3"):
        pw, ph = one(dp, x, y1)
        n, dim, st = labels[dp]
        d.text(x, y1 - 9, n, "t-b", "start", 12.5)
        d.text(x, y1 + ph + 15, dim, "t-m t-2", "start", 10.5)
        d.text(x, y1 + ph + 29, st, "t-2", "start", 11)
        x += max(pw, 104) + 44
    # legend
    lx, ly = 560, 34
    d.text(lx, ly, "ALL FIVE AT ONE SCALE, TURNED 90° CLOCKWISE", "t-m t-2 cap", "start", 10)
    swatch(d, lx, ly + 10, "s1", "matrix-vector macro, 48 × 96 (66.6 × 70.8 µm)")
    swatch(d, lx, ly + 29, "s3", "head macro, 96 × 52")
    swatch(d, lx, ly + 48, "s4", "normaliser, softmax, entropy coder")
    swatch(d, lx, ly + 67, "s2", "memory: area model, no layout inside", hatch=True)
    swatch(d, lx, ly + 86, None, "hardened tile of 12 matrix-vector macros", cls="grp2")
    d.text(lx, ly + 119, "White space is routing channel, clock tree and glue cells.", "t-2", "start", 11)
    # NC-4
    y2 = 200
    pw, ph = one("nc4", 24, y2)
    d.text(24, y2 - 9, "NC-4", "t-b", "start", 12.5)
    tx = 24 + pw + 18
    d.text(tx, y2 + 16, "340.416 × 2,229.12 µm", "t-m t-2", "start", 10.5)
    d.text(tx, y2 + 32, "routed, 0 violations", "t-2", "start", 11)
    d.text(tx, y2 + 48, "7 tiles of 12 macros, chained", "t-2", "start", 11)
    d.text(tx, y2 + 64, "84 matrix-vector macros in all", "t-2", "start", 11)
    d.text(tx, y2 + 80, "timing check of its own cells passes at 1.20 GHz only", "t-2", "start", 11)
    # NC-5
    y3 = 336
    pw, ph = one("nc5", 24, y3)
    d.text(24, y3 - 9, "NC-5", "t-b", "start", 12.5)
    d.text(74, y3 - 9, "701.568 × 3,456 µm · placed, routing not closed · 6 stacks of 4 tiles, 288 matrix-vector macros", "t-2", "start", 11)
    # scale bar
    yb = y3 + ph + 20
    d.raw(f'<path d="M24,{yb:g}h{500 * sc:g}" class="k-ink" style="fill:none;stroke-width:2"/>', "front")
    d.text(24 + 500 * sc + 8, yb + 4, "500 µm", "t-m t-2", "start", 10.5)
    return d


# ---------------------------------------------------------------- the 32-channel strip against the area budgets
def strip():
    C = LAY[KEY["nc1"]]["chip"]
    B = LAY[KEY["nc1"]]["bank"]
    W, H = C["outline_um"]
    sc = 700 / W
    ox, oy = 30, 54
    P = Plan(W, H, ox, oy, sc)
    pw, ph = P.size
    d = Dg(920, 268, "The NC-1 32-channel floorplan to scale, 11.014 by 1.901 millimetres, with horizontal lines at the depths "
                     "that correspond to the 8 square-millimetre budget, the 9.49 square-millimetre analytic roll-up and the "
                     "assumed 16 square-millimetre PHY along the same shoreline.", min_w=780)
    d.raw(f'<rect x="{ox:g}" y="{oy:g}" width="{pw:.1f}" height="{ph:.1f}" class="die"/>')
    for b in C["instances"]:
        draw_insts(d, P, B["instances"], LAY[KEY["nc1"]]["macros"], b["x"], b["y"], tips=False)
    # edges
    d.text(ox, oy - 26, "HOST SIDE (NORTH): ONE 256-BIT BEAT INTERFACE PER PSEUDO-CHANNEL", "t-m t-2 cap", "start", 10)
    d.text(ox, oy + ph + 46, "HBM3E SIDE (SOUTH): 32 PSEUDO-CHANNELS, ONE BANK EACH, 343.872 µm NOMINAL PITCH", "t-m t-2 cap", "start", 10)
    d.dim(ox, oy + ph + 12, ox + pw, oy + ph + 12, "11.014 mm", off=16)
    d.dim(ox - 10, oy, ox - 10, oy + ph, "1.901 mm")
    # one bank bracket
    bw = 343.104 * sc
    bx = ox + 17.28 * sc
    d.raw(f'<path d="M{bx:.1f},{oy - 5:g}v-6h{bw:.1f}v6" class="dim"/>', "front")
    d.text(bx + bw + 6, oy - 7, "one bank: 8 lanes above a controller row", "t-2", "start", 11)
    # depth lines: area / shoreline
    lx = ox + pw
    for depth, lab, dy in ((1454.0, "16 mm²: assumed HBM3E PHY", 4), (862.4, "9.49 mm²: analytic roll-up", -3),
                           (727.0, "8 mm²: the 50% area budget", 11)):
        yy = oy + (H - depth) * sc
        d.raw(f'<path d="M{ox:g},{yy:.1f}H{lx + 14:.1f}" class="k-ink" style="fill:none;stroke-width:1.3" stroke-dasharray="6 3"/>', "front")
        d.text(lx + 18, yy + dy, lab, "", "start", 11.5)
    d.text(lx + 18, oy + 4, "20.94 mm²: this floorplan", "t-b", "start", 11.5)
    d.text(lx + 18, oy + ph - 2, "0: the shoreline", "t-2", "start", 11.5)
    # legend
    yl = 240
    swatch(d, ox, yl, "nc1", "lane, 321.8 × 195.9 µm as placed")
    swatch(d, ox + 250, yl, "mute", "controller")
    swatch(d, ox + 350, yl, "s2", "cache and buffer memories (area models)", hatch=True)
    d.text(ox + 640, yl + 10.5, "Placed. Routing not closed.", "t-b", "start", 11.5)
    return d


# ---------------------------------------------------------------- translation: descriptor, look-up, slab
def translate():
    d = Dg(920, 386, "How a block address becomes a location in the HBM: the 32-bit descriptor with slab, offset and length fields, "
                     "the look-up through the translation cache with the table in the HBM behind it, and a 64 KB slab with "
                     "live blocks, dead space and the bump pointer.", min_w=780)
    # band 1: descriptor
    d.text(10, 20, "ONE DESCRIPTOR PER BLOCK: 32 BITS, EIGHT TO A 32-BYTE BURST", "t-m t-2 cap", "start", 10.5)
    x0, y0, bit = 10, 30, 16
    fields = [(14, "slab", "bits 31 to 18", ["one of 16,384 slabs of 64 KB"]),
              (11, "offset", "bits 17 to 7", ["start in the slab, 32 B bursts"]),
              (7, "length", "bits 6 to 0", ["0 empty · 127 raw", "1 to 126: bursts"])]
    x = x0
    for n, name, bits, mean in fields:
        w = n * bit
        cell(d, x, y0, w, 30, f"{name}, {n} bits", "hot" if name == "length" else "box", "t-b", 12)
        d.text(x + 2, y0 + 44, bits, "t-m t-2", "start", 10.5)
        for j, m in enumerate(mean):
            d.text(x + 2, y0 + 58 + 14 * j, m, "t-2", "start", 11)
        x += w
    d.text(548, y0 + 12, "4 KB block: 128 bursts raw, at most 126 compressed.", "t-2", "start", 11.5)
    d.text(548, y0 + 28, "512 B block: 16 bursts raw, at most 15 compressed.", "t-2", "start", 11.5)
    d.text(548, y0 + 44, "A block that does not fit is stored raw, code 127.", "t-2", "start", 11.5)
    d.text(548, y0 + 60, "One burst is 32 bytes, one beat of the HBM bus.", "t-2", "start", 11.5)
    # band 2: look-up
    yb, hb = 140, 58
    d.text(10, yb - 10, "LOOK-UP ON EVERY COMPRESSED READ OR WRITE", "t-m t-2 cap", "start", 10.5)
    d.box("addr", 10, yb, 150, hb, "Block address", "21 bits, 512 B units\n1 GB per channel", cls="box2")
    d.box("line", 196, yb, 150, hb, "Table line", "address ÷ 8: one burst of 8 descriptors", node="btt")
    d.box("mtc", 382, yb, 170, hb, "Translation cache", "64 sets × 4 ways, 2,048 descriptors (SRAM model)", shape="mem", node="mtc")
    d.box("desc", 640, yb, 120, hb, "Descriptor", "slab, offset, length", cls="hot")
    d.box("hbm", 790, yb, 120, hb, "HBM command", "address and burst count", cls="box2")
    d.edge("addr.r", "line.l")
    d.edge("line.r", "mtc.l", "set, tag", lp=(364, yb + 22, "middle"), lfs=10)
    d.edge("mtc.r", "desc.l", "hit", lp=(596, yb + 22, "middle"))
    d.edge("desc.r", "hbm.l")
    d.box("btt", 382, yb + 86, 170, 46, "Table in the HBM", "1 MB per channel at 4 KB", cls="box2", node="btt")
    d.wire([(440, yb + hb), (440, yb + 86)], arrow="end")
    d.wire([(500, yb + 86), (500, yb + hb)], arrow="end")
    d.text(432, yb + 76, "miss", "t-2", "end", 11, halo=True)
    d.text(508, yb + 76, "one burst back, one line filled", "t-2", "start", 11, halo=True)
    d.text(566, yb + 104, "A dirty line is written back only when it is evicted.", "t-2", "start", 11)
    d.text(566, yb + 119, "Cache reach: 8 MB per channel at 4 KB, 1 MB at 512 B.", "t-2", "start", 11)
    # band 3: slab
    ys = 314
    d.text(10, ys - 12, "ONE 64 KB SLAB = 2,048 BURSTS, FILLED FROM THE LEFT", "t-m t-2 cap", "start", 10.5)
    x = 10
    for w, lab, cls in ((92, "block A", "box"), (60, "dead", "ghost"), (118, "block C", "box"), (74, "block D", "box"),
                        (46, "dead", "ghost"), (104, "block B, rewritten", "hot")):
        cell(d, x, ys, w, 30, lab, cls, "t-2" if cls == "ghost" else "", 11)
        x += w
    d.raw(f'<rect x="{x:g}" y="{ys:g}" width="{900 - x:g}" height="30" class="box2"/>')
    d.text((x + 900) / 2, ys + 19, "free", "t-2", "middle", 11)
    d.wire([(x, ys + 50), (x, ys + 30)], arrow="end")
    d.text(x + 8, ys + 50, "bump pointer: a rewrite that grew is appended here and its old slot is counted as dead", "t-2", "start", 11)
    d.text(10, ys + 50, "A rewrite that fits its old slot stays in place.", "t-2", "start", 11)
    d.text(10, ys + 66, "At 1,024 dead bursts (half a slab) the controller raises a compaction request. The RTL has no engine that moves blocks.", "t-2", "start", 11)
    return d


# ---------------------------------------------------------------- N-way interleaving
def nway():
    d = Dg(920, 388, "One pseudo-channel at each of the four static supply points for a two-byte-per-step design: one controller "
                     "and 8 lanes at 0.70 volts, two controllers with 9 lanes each at 0.55, three with 9 each at 0.50, six with "
                     "8 each at 0.45. Only the first arrangement is placed and routed.", min_w=780)
    panels = [("0.70 V", 1, 8, "lane 2.002 · controller 1.200 GHz", "16 DRAM banks", True),
              ("0.55 V", 2, 9, "lane 0.871 · controller 0.540 GHz", "8 + 8 DRAM banks", False),
              ("0.50 V", 3, 9, "lane 0.595 · controller 0.342 GHz", "6 + 5 + 5 DRAM banks", False),
              ("0.45 V", 6, 8, "lane 0.345 · controller 0.179 GHz", "3 + 3 + 3 + 3 + 2 + 2", False)]
    pw, gap = 212, 16
    for p, (v, n, per, clocks, banks, built) in enumerate(panels):
        x0 = 12 + p * (pw + gap)
        d.group(x0, 8, pw, 322, f"{v} · N = {n}")
        d.text(x0 + 8, 40, "placed and routed" if built else "RTL and arithmetic only", "t-b" if built else "t-2", "start", 11.5)
        d.text(x0 + 8, 56, clocks, "t-2", "start", 10.5)
        cell(d, x0 + 8, 66, pw - 16, 20, "host bus, 256-bit beats", "box2", "t-2", 10.5)
        cw = (pw - 16 - (n - 1) * 4) / n
        for c in range(n):
            cx = x0 + 8 + c * (cw + 4)
            cls = "box" if built else "ghost"
            d.wire([(cx + cw / 2, 86), (cx + cw / 2, 108)], cls="wire2", arrow="both")
            cell(d, cx, 108, cw, 26, "controller" if n <= 2 else ("ctrl" if n == 3 else "c"), cls, "t-b", 11)
            for r in range(per):
                d.raw(f'<rect x="{cx + 2:.1f}" y="{142 + r * 14:g}" width="{cw - 4:.1f}" height="11" class="{cls}"/>')
            d.wire([(cx + cw / 2, 142 + per * 14), (cx + cw / 2, 286)], cls="wire2", arrow="both")
        cell(d, x0 + 8, 286, pw - 16, 20, "HBM pseudo-channel: " + banks, "box2", "t-2", 10.5)
        d.text(x0 + 8, 322, f"{n} × {per} = {n * per} lanes at two bytes per step", "t-2", "start", 11)
    d.text(12, 348, "Each small bar is one lane. A one-byte-per-step design point (NC-3, NC-4, NC-5) needs twice as many: 16, 36, 54 and 96 per pseudo-channel.", "t-2", "start", 11)
    d.text(12, 364, "Dashed: exists as a wrapper in RTL and as area arithmetic. Every bank that was placed has one controller and the 0.70 V lane count.", "t-2", "start", 11)
    d.text(12, 380, "Lane clocks: second Monte Carlo study, replica at 3.0σ. Controller clocks: those of the RTL runs; below 0.70 V they assume the replica, which is not built.", "t-2", "start", 11)
    return d


def build():
    return {
        "uarch-lane-pipe": lane_pipe(),
        "uarch-lanes": lanes(),
        "uarch-strip": strip(),
        "uarch-translate": translate(),
        "uarch-nway": nway(),
    }
