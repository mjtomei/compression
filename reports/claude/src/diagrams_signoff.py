# -*- coding: utf-8 -*-
"""Diagrams for Chapter 7, Full-chip signoff."""
from lib.diagram import Dg

XS = [16, 168, 320, 472, 624, 776]   # six columns on the 920 px grid
BW = 128


def flow():
    d = Dg(920, 396, "The signoff flow: a build chain repeated at each level of the hierarchy, "
                     "the checks of the flow, and the checks added later or not run", min_w=760)
    # ---- build chain
    d.group(6, 8, 908, 122, "Build, one block at a time, leaf macros first")
    y, h = 52, 62
    d.box("in", XS[0], y, BW, h, "RTL and cells", "ASAP7 7.5-track, 21 custom cells", cls="box2")
    d.box("syn", XS[1], y, BW, h, "Synthesis", "Yosys 0.33")
    d.box("pnr", XS[2], y, BW, h, "Place, clock tree, route", "OpenROAD, M2 to M7")
    d.box("rcx", XS[3], y, BW, h, "Extraction", "OpenRCX, 3-D parasitics")
    d.box("sta", XS[4], y, BW, h, "Static timing", "OpenSTA, typical corners")
    d.box("abs", XS[5], y, BW, h, "Abstract", "pin-accurate outline for the parent")
    for a, b in (("in", "syn"), ("syn", "pnr"), ("pnr", "rcx"), ("rcx", "sta"), ("sta", "abs")):
        d.edge(f"{a}.r", f"{b}.l")
    d.edge("abs.t", "pnr.t", "repeat one level up: lane, tile, bank, 32-channel top",
           via=[(XS[5] + BW / 2, 34), (XS[2] + BW / 2, 34)], cls="wire2")
    # ---- checks
    d.group(6, 150, 908, 122, "Checks")
    y2 = 186
    d.box("fn", XS[0], y2, 280, h, "Functional simulation",
          "RTL in 2-state and 4-state; routed netlists at zero delay")
    d.box("drc", XS[2], y2, BW, h, "Design rules", "router check; KLayout on custom cells")
    d.box("spice", XS[3], y2, BW, h, "Transistor level", "Monte Carlo and transients", node="variation")
    d.box("sdf", XS[4], y2, BW, h, "Timing-annotated gate simulation", "4-state, X at reset", cls="hot")
    d.box("pwr", XS[5], y2, BW, h, "Stimulus-based power", "replay of every transition", cls="hot")
    d.edge("in.b", (XS[0] + BW / 2, y2), "RTL", lp=(XS[0] + BW / 2 + 6, 144, "start"))
    d.edge("syn.b", (XS[1] + BW / 2, y2), "gates", lp=(XS[1] + BW / 2 + 6, 144, "start"))
    d.edge("pnr.b", "drc.t")
    d.edge("rcx.b", "spice.t", "paths", lp=(XS[3] + BW / 2 + 6, 144, "start"))
    d.edge("sta.b", "sdf.t", "delays", lp=(XS[4] + BW / 2 + 6, 144, "start"))
    d.edge("sdf.r", "pwr.l", "VCD", lp=(XS[4] + BW + 12, y2 + h / 2 - 6, "middle"))
    # ---- not run
    d.group(6, 292, 908, 96, "Added later on the controller and a sample of blocks (solid), and not run (dashed)")
    y3, h3 = 326, 46
    for x, (lab, done) in zip(XS, (("Logic equivalence", True), ("Layout versus schematic", True), ("IR drop", True),
                                   ("Antenna audit", True), ("Scan and memory test", False), ("ESD, pads, PHY analog", False))):
        d.box("nr" + str(x), x, y3, BW, h3, lab, cls="box2" if done else "ghost", bold=False)
    return d


def hier():
    d = Dg(920, 268, "The physical hierarchy from leaf macro to 32-channel top, with the blocks that are "
                     "area models and the level that no design point has routed drawn dashed", min_w=760)
    y, h = 46, 78
    d.box("leaf", XS[0], y, BW, h, "Leaf macro", "five types\n3 K to 25 K cells\n25 to 71 µm a side", node="ternary-matvec")
    d.box("mv", XS[1], y, BW, h, "Matvec super-tile", "12 or 48 macros\n324 × 242 µm (12×)", node="nc4-matvec-tile-layout")
    d.box("lane", XS[2], y, BW, h, "Lane tile", "one codec pipeline\n324 × 199 µm, NC-1", node="nc1-lane-layout", cls="hot")
    d.box("tile", XS[3], y, BW, h, "Multi-lane tile", "2 or 4 lanes\n337 × 2,298 µm, NC-3", node="nc3-tile-layout")
    d.box("bank", XS[4], y, BW, h, "Pseudo-channel bank", "controller and lanes\n344 × 1,849 µm, NC-1", node="nc1-bank-layout", fs=12)
    d.box("top", XS[5], y, BW, h, "32-channel top", "32 banks in one row\n11.0 × 1.9 mm, NC-1", node="nc1-chip-layout", cls="ghost")
    for a, b, lab in (("leaf", "mv", None), ("mv", "lane", None), ("lane", "tile", None), ("tile", "bank", None), ("bank", "top", None)):
        d.edge(f"{a}.r", f"{b}.l")
    # bypasses for the design points that skip a level
    # (explicit points: the port parser cannot take a fractional position such as "lane.t:0.25")
    d.edge("leaf.t", (XS[2] + BW * 0.25, y), "NC-1, NC-2, NC-3: macros placed directly",
           via=[(XS[0] + BW / 2, 26), (XS[2] + BW * 0.25, 26)], cls="wire2")
    d.edge((XS[2] + BW * 0.75, y), "bank.t", "NC-1, NC-2: lanes placed directly",
           via=[(XS[2] + BW * 0.75, 26), (XS[4] + BW / 2, 26)], cls="wire2")
    # what joins at lane and bank level
    y2, h2 = 172, 54
    d.box("lmem", XS[2], y2, BW, h2, "Lane memories", "SRAM and ROM area models", cls="ghost", bold=False)
    d.box("ctrl", 566, y2, 122, h2, "Controller", "routed, 33.7 K cells", node="controller")
    d.box("bmem", 716, y2, 188, h2, "Cache and buffer SRAM, canary", "area models", cls="ghost", bold=False)
    d.edge("lmem.t", "lane.b")
    d.edge("ctrl.t", (XS[4] + BW * 0.25, y + h), via=[(627, 148), (XS[4] + BW * 0.25, 148)])
    d.edge("bmem.t", (XS[4] + BW * 0.75, y + h), via=[(810, 148), (XS[4] + BW * 0.75, 148)])
    d.text(16, 250, "Dashed outline: an area model with pins and no internal layout, or a level that no design point has routed.",
           "t-2", fs=11.5)
    return d


def build():
    return {"signoff-flow": flow(), "signoff-hier": hier()}
