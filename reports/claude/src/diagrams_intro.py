# -*- coding: utf-8 -*-
"""Figures drawn for the introduction: the four levels and what crosses between them, and to-scale
floorplans of the routed NC-1 lane and bank taken from the same placement data the explorer uses."""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "explorer"))
import xlib      # noqa: E402
import xlayout   # noqa: E402
from lib.diagram import Dg  # noqa: E402


class LayoutFig:
    """Adapts the explorer's layout renderer to the monograph: blocks open the explorer's layout view."""

    def __init__(self, dp, level, max_w=880, max_h=380):
        self.dp, self.level, self.max_w, self.max_h = dp, level, max_w, max_h

    def svg(self, mode="page", page_prefix="explorer.html"):
        L = xlib.LAYOUT[xlib.DPS[self.dp]["key"]][self.level]

        def resolve(t):
            n = xlayout.resolve(t)
            if not n:
                return None
            return f"{self.dp}-{n}" + ("-layout" if n in ("lane", "tile", "bank", "chip", "matvec-tile", "matvec-stack") else "")

        name = xlib.DPS[self.dp]["name"]
        return xlib.layout_svg(L, resolve, f"{name} {self.level} placement, drawn to scale from the placement script",
                               max_w=self.max_w, max_h=self.max_h)


def levels():
    d = Dg(920, 476, "The four levels of the design, the key techniques at each, and the constraints that cross between adjacent levels", min_w=720)
    bands = [
        ("ML architecture", "h-ml", [
            ("ml1", "Ternary weights", "four-bit activations, no multipliers", "ternary-matvec", "box"),
            ("ml2", "Hash attention", "exact-match memory, one read per byte", "hash-attention", "hot"),
            ("ml3", "MinGRU and causal convolution", "running state per stream", "mingru", "box"),
            ("ml4", "Copy cache and nibble coding", "candidates and output distribution", "direct-copy", "box")]),
        ("Circuits", "h-cir", [
            ("c1", "Ternary matvec macro", "hard-wired weights, four stages", "ternary-matvec", "box"),
            ("c2", "Compressor tree and cells", "7:3 counters, mirror adders, flops", "popcount-tree", "box"),
            ("c3", "Static supply points", "0.70, 0.55, 0.50, 0.45 V", None, "box"),
            ("c4", "Replica margining, row clamp", "modelled, not built", "variation", "ghost")]),
        ("Microarchitecture", "h-uarch", [
            ("u1", "Lane", "one codec, 1 or 2 bytes per cycle", "lane", "box"),
            ("u2", "Bank", "controller and 8 to 96 lanes", "bank", "box"),
            ("u3", "Tri-Mode controller", "pass-through, 512 B, 4 KB", "tri-mode", "box"),
            ("u4", "32-channel shoreline", "sized for 1 TB/s", "chip", "box")]),
        ("Computer architecture", "h-arch", [
            ("a1", "Placement", "PHY, base die or I/O chiplet", "system", "box"),
            ("a2", "HBM3E memory system", "capacity, bandwidth, energy", None, "box"),
            ("a3", "CPU with HBM and CXL", "64 cores", None, "box"),
            ("a4", "GPU serving and training", "capacity cliffs", None, "box")]),
    ]
    gaps = [
        ("layers are ternary matrix × 4-bit vector; attention is one table read",
         "65% zero weights, power-of-two scales, rows that timing may clamp"),
        ("macro area, clock rate and energy at each supply point",
         "bit-parallel datapath, 344 µm channel pitch, one supply rail"),
        ("mm² per TB/s, pJ per bit, decode time, three access modes",
         "1 TB/s in order, 512 B and 4 KB blocks, area and energy budgets"),
    ]
    bh, gh, y = 84, 44, 8
    for i, (label, hatch, boxes) in enumerate(bands):
        d.group(10, y, 900, bh, label, hatch=hatch)
        for j, (bid, lab, sub, node, cls) in enumerate(boxes):
            d.box(bid, 26 + j * 222, y + 24, 200, 50, lab, sub, cls=cls, node=node)
        if i < len(gaps):
            down, up = gaps[i]
            y1, y2 = y + bh + 4, y + bh + gh - 4
            d.wire([(40, y1), (40, y2)], arrow="end")
            d.text(50, (y1 + y2) / 2 + 4, down, "t-2", fs=11)
            d.wire([(470, y2), (470, y1)], arrow="end")
            d.text(480, (y1 + y2) / 2 + 4, up, "t-2", fs=11)
        y += bh + gh
    return d


def build():
    return {
        "intro-levels": levels(),
        "intro-lane-layout": LayoutFig("nc1", "lane", max_w=560, max_h=330),
        "intro-bank-layout": LayoutFig("nc1", "bank", max_w=860, max_h=220),
    }
