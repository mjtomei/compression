# -*- coding: utf-8 -*-
"""Diagrams for Chapter 4, Microarchitecture.

Lane and top outlines are drawn to scale from the routed sizes in the layout report (interiors are not drawn:
the placement data in src/facts/layout_data.json predates the current layouts). Dashed outlines are reference
areas, or arrangements that exist only as a model.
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
    d = Dg(920, 396, "One NC-1 lane as a pipeline: context gather, a matrix-vector macro, a normaliser, two heads, four "
                     "softmax macros and four entropy coders. The routed lane has 31 register stages and a coder that works "
                     "in 64ths; the specified lane has 34 stages and a coder that works in 1024ths. The decode loop returns "
                     "decoded bytes to the stream's history, and a rotation over sixteen streams hides it.", min_w=780)
    d.group(6, 8, 908, 342, "One NC-1 lane · two bytes per step · routed: 31 register stages = 4 + 6 + 4 + 10 + 7 · specified: 34 = 4 + 7 + 4 + 11 + 8")
    y, h = 66, 70
    d.box("ctx", 16, y, 132, h, "Context gather", "8 history taps, embedding look-up, candidates", cls="box2", node="embedding")
    d.box("w1", 170, y, 120, h, "Matrix-vector", "48 → 96, trained ternary weights\n4 stages", node="ternary-matvec")
    d.box("nrm", 312, y, 120, h, "Normaliser", "RMS, 96 channels\n6 stages (7 specified)", node="exactnorm")
    d.box("hd", 454, y, 120, h, "2 heads", "96 → 52 each\n4 stages", node="ternary-matvec")
    d.box("sm", 596, y, 120, h, "4 softmaxes", "16-way, sum to 64\n10 stages (11, sum to 1024)", cls="hot", node="nibble-softmax")
    d.box("ec", 738, y, 166, h, "4 entropy coders", "16 interleaved states each\n7 stages (8 specified)", cls="hot", node="entropy-coder")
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
    d.box("copy", 18, 236, 128, 40, "Copy cache", "1.5 KB, 8T memory", shape="mem", fs=12, node="direct-copy")
    d.text(18, 289, "SHARED", "t-m t-2 cap", "start", 10)
    d.box("rom", 18, 293, 128, 44, "ROM, 4.75 KB", "embeddings and nibble tables", shape="mem", fs=12, cls="box2", node="embedding")
    d.wire([(82, y + h), (82, 168)], arrow="both")
    # decode loop
    d.wire([(804, y + h), (804, 210), (146, 210)], cls="hotln", arrow="end")
    d.text(470, 204, "decode: the two decoded bytes return to this stream's history and copy cache", "t-acc", "middle", 11.5, halo=True)
    # coder state loop
    d.wire([(774, y + h), (774, 158), (750, 158), (750, y + h)], cls="wire2", arrow="end")
    d.text(744, 162, "coder state loop inside the coder", "t-2", "end", 11)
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
    d.text(10, 368, "Highlighted: the blocks whose specified version differs from the routed one. Routed lanes hold the 64ths softmax and coder and the 6-stage normaliser.",
           "t-2", "start", 11)
    d.text(10, 384, "The 1024ths softmax and coder and the 7-stage normaliser are placed and routed as standalone blocks and are in no lane.",
           "t-2", "start", 11)
    return d


# ---------------------------------------------------------------- five lane tiles at one scale
def lanes():
    sc = 0.24
    d = Dg(920, 566, "Outlines of the five routed lane tiles at one scale, from NC-1 at 324 by 207 micrometres to NC-5 at "
                     "708 by 3,629 micrometres, with the 344 micrometre pitch of one pseudo-channel marked. The NC-5 lane "
                     "is 2.06 pitches wide.", min_w=780)
    PITCH = 343.872
    tiles = {
        "nc1": ("NC-1", 324.0, 207.4, "0.0672 mm²", "3 trained matrix macros", "clock-gated"),
        "nc2": ("NC-2", 324.0, 570.2, "0.1848 mm²", "18 trained matrix macros", "not clock-gated"),
        "nc3": ("NC-3", 324.0, 898.6, "0.2911 mm²", "33 trained matrix macros", "clock-gated"),
        "nc4": ("NC-4", 340.4, 2963.5, "1.0088 mm²", "118 trained matrix macros", "clock-gated"),
        "nc5": ("NC-5", 708.1, 3628.8, "2.5695 mm²", "412 trained matrix macros", "clock-gated"),
    }

    def one(dp, ox, oy):
        n, w, hgt, area, mac, gate = tiles[dp]
        pw, ph = hgt * sc, w * sc
        d.raw(f'<rect x="{ox:g}" y="{oy:g}" width="{pw:.1f}" height="{ph:.1f}" class="f-{dp} lay" '
              f'data-tip="{n} lane tile, {w:g} × {hgt:g} µm, {area}"/>')
        # the pitch of one pseudo-channel, drawn across the tile
        yp = oy + PITCH * sc
        d.raw(f'<path d="M{ox - 6:g},{yp:.1f}H{ox + pw + 6:.1f}" class="k-ink" style="fill:none;stroke-width:1.1" stroke-dasharray="5 3"/>', "front")
        return pw, ph

    y1 = 46
    x = 24
    for dp in ("nc1", "nc2", "nc3"):
        n, w, hgt, area, mac, gate = tiles[dp]
        pw, ph = one(dp, x, y1)
        d.text(x, y1 - 9, n, "t-b", "start", 12.5)
        d.text(x, y1 + 104, f"{w:g} × {hgt:g} µm", "t-m t-2", "start", 10.5)
        d.text(x, y1 + 119, area, "t-m t-2", "start", 10.5)
        d.text(x, y1 + 134, mac, "t-2", "start", 11)
        d.text(x, y1 + 149, gate, "t-2", "start", 11)
        x += max(pw, 150) + 30
    # legend
    lx, ly = 652, 40
    d.text(lx, ly, "ONE SCALE, TURNED 90° CLOCKWISE", "t-m t-2 cap", "start", 10)
    d.raw(f'<path d="M{lx:g},{ly + 18:g}h28" class="k-ink" style="fill:none;stroke-width:1.1" stroke-dasharray="5 3"/>', "front")
    d.text(lx + 36, ly + 22, "343.872 µm: one channel pitch", "t-2", "start", 11.5)
    d.text(lx, ly + 44, "All five are placed and routed with no", "t-2", "start", 11.5)
    d.text(lx, ly + 59, "rule violations, with 8T memories and", "t-2", "start", 11.5)
    d.text(lx, ly + 74, "matrix macros that carry the trained weights.", "t-2", "start", 11.5)
    d.text(lx, ly + 89, "Each holds the 64ths coder. Interiors not drawn.", "t-2", "start", 11.5)
    # NC-4
    y2 = 232
    n, w, hgt, area, mac, gate = tiles["nc4"]
    pw, ph = one("nc4", 24, y2)
    d.text(24, y2 - 9, "NC-4", "t-b", "start", 12.5)
    d.text(76, y2 - 9, f"{w:g} × {hgt:g} µm · {area} · {mac} · {gate} · clock skew 641 ps", "t-2", "start", 11)
    # NC-5
    y3 = 358
    n, w, hgt, area, mac, gate = tiles["nc5"]
    pw, ph = one("nc5", 24, y3)
    d.text(24, y3 - 9, "NC-5", "t-b", "start", 12.5)
    d.text(76, y3 - 9, f"{w:g} × {hgt:g} µm · {area} · {mac} · {gate} · 2.06 pitches wide · clock skew 1,849 ps", "t-2", "start", 11)
    # scale bar
    yb = y3 + ph + 20
    d.raw(f'<path d="M24,{yb:g}h{500 * sc:g}" class="k-ink" style="fill:none;stroke-width:2"/>', "front")
    d.text(24 + 500 * sc + 8, yb + 4, "500 µm", "t-m t-2", "start", 10.5)
    return d


# ---------------------------------------------------------------- the 32-channel strip against reference areas
def strip():
    W, H = 11013.888, 2540.0
    sc = 700 / W
    ox, oy = 30, 54
    pw, ph = W * sc, H * sc
    d = Dg(920, 340, "The routed NC-1 32-channel top to scale, 11.014 by 2.540 millimetres, 27.98 square millimetres, with "
                     "32 banks of eight lanes above a controller row. A dashed line marks the depth at which the same "
                     "shoreline would enclose an HBM3E PHY of 16 square millimetres.", min_w=780)
    d.raw(f'<rect x="{ox:g}" y="{oy:g}" width="{pw:.1f}" height="{ph:.1f}" class="die"/>')
    bw, bh = 343.104, 2445.1
    x0 = (W - 32 * bw) / 2
    ctrl_h, lane_h = 400.0, 207.4
    pitch = (bh - ctrl_h) / 8
    for b in range(32):
        bx = ox + (x0 + b * bw) * sc
        by = oy + ph - (H - bh) / 2 * sc           # south edge of the bank
        d.raw(f'<rect x="{bx + 0.8:.1f}" y="{by - ctrl_h * sc:.1f}" width="{bw * sc - 1.6:.1f}" height="{ctrl_h * sc - 2:.1f}" class="f-mute lay"/>')
        for i in range(8):
            ly = by - (ctrl_h + i * pitch + lane_h + 12) * sc
            d.raw(f'<rect x="{bx + 0.8:.1f}" y="{ly:.1f}" width="{bw * sc - 1.6:.1f}" height="{lane_h * sc:.1f}" class="f-nc1 lay"/>')
    # edges
    d.text(ox, oy - 26, "HOST SIDE (NORTH): ONE 256-BIT BEAT INTERFACE PER PSEUDO-CHANNEL", "t-m t-2 cap", "start", 10)
    d.text(ox, oy + ph + 46, "HBM3E SIDE (SOUTH): 32 PSEUDO-CHANNELS, ONE BANK EACH, 343.872 µm NOMINAL PITCH", "t-m t-2 cap", "start", 10)
    d.dim(ox, oy + ph + 12, ox + pw, oy + ph + 12, "11.014 mm", off=16)
    d.dim(ox - 10, oy, ox - 10, oy + ph, "2.540 mm")
    # one bank bracket
    bx = ox + x0 * sc
    d.raw(f'<path d="M{bx:.1f},{oy - 5:g}v-6h{bw * sc:.1f}v6" class="dim"/>', "front")
    d.text(bx + bw * sc + 6, oy - 7, "one bank: 8 lanes above one controller and its memories", "t-2", "start", 11)
    # depth line: area / shoreline
    lx = ox + pw
    yy = oy + (H - 1454.0) * sc
    d.raw(f'<path d="M{ox:g},{yy:.1f}H{lx + 14:.1f}" class="k-ink" style="fill:none;stroke-width:1.3" stroke-dasharray="6 3"/>', "front")
    d.text(lx + 18, yy + 4, "16 mm²: an HBM3E PHY", "", "start", 11.5)
    d.text(lx + 18, oy + 4, "27.98 mm²: this routed top", "t-b", "start", 11.5)
    d.text(lx + 18, oy + ph - 2, "0: the shoreline", "t-2", "start", 11.5)
    # legend
    yl = oy + ph + 62
    swatch(d, ox, yl, "nc1", "lane, 324.0 × 207.4 µm, clock-gated")
    swatch(d, ox + 270, yl, "mute", "controller, 259.2 × 237.6 µm, and its five 8T memories")
    d.text(ox, yl + 30, "Placed and routed with no rule violations. Bank and lane positions inside a bank are schematic; outline, bank width and lane size are to scale.", "t-2", "start", 11)
    d.text(ox, yl + 46, "Built with 8 lanes and 1 controller per channel. The 1 TB/s roll-up at 0.70 V assumes 9 lanes and 3 controllers per channel.", "t-b", "start", 11.5)
    return d


# ---------------------------------------------------------------- translation: descriptor, look-up, slab
def translate():
    d = Dg(920, 386, "How a block address becomes a location in the HBM: the 32-bit descriptor with slab, offset and length fields, "
                     "the look-up through the translation cache with the table in the HBM behind it, and a 64 KB slab with "
                     "live blocks, dead space and the bump pointer of the first controller.", min_w=780)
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
    d.text(548, y0 + 12, "512 B block: 16 bursts raw, at most 15 compressed.", "t-2", "start", 11.5)
    d.text(548, y0 + 28, "A 4 KB block (first controller only): 128 raw, 126.", "t-2", "start", 11.5)
    d.text(548, y0 + 44, "A block that does not fit is stored raw, code 127.", "t-2", "start", 11.5)
    d.text(548, y0 + 60, "One burst is 32 bytes, one beat of the HBM bus.", "t-2", "start", 11.5)
    # band 2: look-up
    yb, hb = 140, 58
    d.text(10, yb - 10, "LOOK-UP ON EVERY COMPRESSED READ OR WRITE", "t-m t-2 cap", "start", 10.5)
    d.box("addr", 10, yb, 150, hb, "Block address", "21 bits, 512 B units\n1 GB per channel", cls="box2")
    d.box("line", 196, yb, 150, hb, "Table line", "address ÷ 8: one burst of 8 descriptors", node="btt")
    d.box("mtc", 382, yb, 170, hb, "Translation cache", "512 lines of 8 descriptors, 16 KB 8T memory", shape="mem", node="mtc")
    d.box("desc", 640, yb, 120, hb, "Descriptor", "slab, offset, length", cls="hot")
    d.box("hbm", 790, yb, 120, hb, "HBM command", "address and burst count", cls="box2")
    d.edge("addr.r", "line.l")
    d.edge("line.r", "mtc.l", "set, tag", lp=(364, yb + 22, "middle"), lfs=10)
    d.edge("mtc.r", "desc.l", "hit", lp=(596, yb + 22, "middle"))
    d.edge("desc.r", "hbm.l")
    d.box("btt", 382, yb + 86, 170, 46, "Table in the HBM", "one 32-bit entry per 512 B block", cls="box2", node="btt")
    d.wire([(440, yb + hb), (440, yb + 86)], arrow="end")
    d.wire([(500, yb + 86), (500, yb + hb)], arrow="end")
    d.text(432, yb + 76, "miss", "t-2", "end", 11, halo=True)
    d.text(508, yb + 76, "one burst back, one line filled", "t-2", "start", 11, halo=True)
    d.text(566, yb + 104, "A dirty line is written back only when it is evicted.", "t-2", "start", 11)
    d.text(566, yb + 119, "Cache reach: 4,096 blocks of 512 B, 2 MB per channel.", "t-2", "start", 11)
    # band 3: slab
    ys = 314
    d.text(10, ys - 12, "ONE 64 KB SLAB = 2,048 BURSTS UNDER THE BUMP POINTER OF THE FIRST CONTROLLER", "t-m t-2 cap", "start", 10.5)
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
    d.text(10, ys + 66, "At 1,024 dead bursts (half a slab) the first controller raised a compaction request. Size classes with free lists replaced this allocator.", "t-2", "start", 11)
    return d


# ---------------------------------------------------------------- controllers and lanes per channel
def nway():
    d = Dg(920, 396, "One NC-1 pseudo-channel in four arrangements. Built: one controller and 8 lanes. Modelled for 1 terabyte "
                     "per second with one fixed supply and clock: three controllers and 9 lanes at 0.70 volts, six and 20 at "
                     "0.55, eight and 37 at 0.50. Only the first is placed and routed.", min_w=780)
    panels = [("Built bank", 1, 8, "simulated: lane 1.00 · bank 0.18 to 0.25 GHz", True),
              ("0.70 V roll-up", 3, 9, "lane 1.745 · controller 0.4535 GHz", False),
              ("0.55 V roll-up", 6, 20, "lane 0.786 · controller 0.1961 GHz", False),
              ("0.50 V roll-up", 8, 37, "lane 0.431 · controller 0.1419 GHz", False)]
    pw, gap = 212, 16
    for p, (v, n, lanes_n, clocks, built) in enumerate(panels):
        x0 = 12 + p * (pw + gap)
        d.group(x0, 8, pw, 322, v)
        d.text(x0 + 8, 40, f"placed and routed · {n} controller · {lanes_n} lanes" if built else f"modelled, not built · {n} controllers · {lanes_n} lanes", "t-b" if built else "t-2", "start", 10.5)
        d.text(x0 + 8, 56, clocks, "t-2", "start", 10.5)
        cell(d, x0 + 8, 66, pw - 16, 20, "host bus, 256-bit beats", "box2", "t-2", 10.5)
        cw = (pw - 16 - (n - 1) * 4) / n
        cls = "box" if built else "ghost"
        for c in range(n):
            cx = x0 + 8 + c * (cw + 4)
            d.wire([(cx + cw / 2, 86), (cx + cw / 2, 104)], cls="wire2", arrow="both")
            cell(d, cx, 104, cw, 26, "controller" if n == 1 else ("ctrl" if n == 3 else "c"), cls, "t-b", 11)
        # lanes: bars in columns of ten
        cols = (lanes_n + 9) // 10
        lw = (pw - 16 - (cols - 1) * 4) / cols
        for i in range(lanes_n):
            c, r = divmod(i, 10)
            d.raw(f'<rect x="{x0 + 8 + c * (lw + 4):.1f}" y="{140 + r * 13:g}" width="{lw:.1f}" height="10" class="{cls}"/>')
        cell(d, x0 + 8, 282, pw - 16, 20, "HBM pseudo-channel, 31.25 GB/s", "box2", "t-2", 10.5)
        d.text(x0 + 8, 322, f"{lanes_n} lanes × 2 bytes per clock", "t-2", "start", 11)
    d.text(12, 350, "Each small bar is one NC-1 lane. Dashed: counts from the yield model and the roll-up. No bank with more than one controller, and no bank with 9, 20 or 37 lanes, is built.", "t-2", "start", 11)
    d.text(12, 366, "Lane clocks carry the yield margin and assume boot-time clamping of slow matrix rows. Controller clocks carry a 4.8σ margin on timing from before the last layout change.", "t-2", "start", 11)
    d.text(12, 382, "Lanes are drawn in one group because the reports do not say how lanes are shared among the controllers of a channel.", "t-2", "start", 11)
    return d


def build():
    return {
        "uarch-lane-pipe": lane_pipe(),
        "uarch-lanes": lanes(),
        "uarch-strip": strip(),
        "uarch-translate": translate(),
        "uarch-nway": nway(),
    }
