# -*- coding: utf-8 -*-
"""Package-level floorplan diagrams for Chapter 5: 6-stack H200-class Regime 2 CoWoS-S vs. CoWoS-L layouts."""
from lib.diagram import Dg


def pkg_layouts():
    d = Dg(920, 315,
           "Floorplans of a six-stack H200-style GPU package in the bandwidth regime: Layout A, with strips of NC-1 projected to 3 nm on the compute die, "
           "and Layout B, with two I/O chiplets that take 96 mm² of HBM PHY off the die and free about 80 mm² net.",
           min_w=760)

    # ==================== LEFT: LAYOUT A (CoWoS-S ~50 x 35 mm) ====================
    d.group(8, 8, 434, 298, "A. Codec on the GPU die, package about 50 × 35 mm")
    for i, y in enumerate((52, 118, 184)):
        d.box(f"ahw{i}", 18, y, 66, 50, f"HBM #{i}", "11×11 mm", cls="box2", fs=11)
        d.box(f"ahe{i}", 366, y, 66, 50, f"HBM #{i+3}", "1 TB/s", cls="box2", fs=11)

    # GPU compute die
    d.group(102, 36, 246, 212, "GPU Die (~28×33 mm, 814 mm²)")
    d.box("acw", 110, 60, 56, 176, "3 nm", "NC-1", cls="hot", node="chip", fs=10.5)
    d.box("acore", 174, 60, 102, 176, "GPU Core", "132 SMs · L2", cls="box", fs=11)
    d.box("ace", 284, 60, 56, 176, "3 nm", "NC-1", cls="hot", node="chip", fs=10.5)
    d.text(225, 168, "12–16 TB/s L2", "t-2", "middle", 9.5)
    d.text(225, 184, "512-bit buses", "t-b", "middle", 9.5)
    d.text(225, 198, "0.67 µm pitch", "t-2", "middle", 9.5)
    d.text(225, 215, "106 mm² at 0.70 V", "t-2", "middle", 9)

    for y in (77, 143, 209):
        d.wire([(84, y), (110, y)], cls="hotln", arrow="both")
        d.wire([(340, y), (366, y)], cls="hotln", arrow="both")
    d.wire([(166, 143), (174, 143)], arrow="both")
    d.wire([(276, 143), (284, 143)], arrow="both")

    d.text(225, 272, "No chiplet and no link; HBM3E pins at 0.11 TB/s per mm, 1 TB/s per stack", "t-2", "middle", 10.5)
    d.text(225, 288, "Inward on upper metal at 2.0 TB/s per stack; 226 mm² (27.7%) at 0.55 V", "t-2", "middle", 10.5)

    # ==================== RIGHT: LAYOUT B (CoWoS-L ~65 x 35 mm) ====================
    d.group(456, 8, 456, 298, "B. Codec in two I/O chiplets, package about 65 × 35 mm")
    for i, y in enumerate((52, 118, 184)):
        d.box(f"bhw{i}", 464, y, 50, 50, f"H#{i}", "1T", cls="box2", fs=10.5)
        d.box(f"bhe{i}", 854, y, 50, 50, f"H#{i+3}", "1T", cls="box2", fs=10.5)

    # West / East I/O Chiplets
    d.box("bcw", 528, 52, 72, 182, "West I/O", "33×9 mm", cls="hot", node="chip", fs=10.5)
    d.text(564, 166, "297 mm²", "t-2", "middle", 9.5)
    d.text(564, 180, "3 × NC-1", "t-2", "middle", 9)
    d.text(564, 194, "+ HBM PHYs", "t-2", "middle", 9)

    d.box("bce", 768, 52, 72, 182, "East I/O", "33×9 mm", cls="hot", node="chip", fs=10.5)
    d.text(804, 166, "297 mm²", "t-2", "middle", 9.5)
    d.text(804, 180, "3 × NC-1", "t-2", "middle", 9)
    d.text(804, 194, "+ HBM PHYs", "t-2", "middle", 9)

    # GPU Compute Die (NO HBM PHYs!)
    d.group(622, 36, 124, 212, "GPU die")
    d.box("bcore", 630, 60, 108, 176, "Compute Die", "−96 HBM PHY", cls="box", fs=10.5)
    d.text(684, 168, "+15 link PHY", "t-2", "middle", 9.5)
    d.text(684, 186, "net about 80 mm²", "t-b", "middle", 10)
    d.text(684, 200, "returned to die", "t-b", "middle", 9.5)

    for y in (77, 143, 209):
        d.wire([(514, y), (528, y)], cls="hotln", arrow="both")
        d.wire([(840, y), (854, y)], cls="hotln", arrow="both")
    for y in (108, 176):
        d.wire([(600, y), (630, y)], arrow="both")
        d.wire([(738, y), (768, y)], arrow="both")
    d.text(615, 146, "2.0T", "t-b", "middle", 9.5)
    d.text(753, 146, "2.0T", "t-b", "middle", 9.5)

    d.text(684, 272, "Die-to-die link at 0.23 TB/s per mm, under 20% of its density", "t-2", "middle", 10.5)
    d.text(684, 288, "Each chiplet is 35% of a reticle; about 83 mm² per stack beside the PHYs", "t-2", "middle", 10.5)
    return d


def cache_paths():
    d = Dg(920, 392,
           "Read path and write path of the compressed HBM cache in its compressed mode. A read passes the bypass filter and the "
           "metadata cache and is served from a zero marker, the decoded-block cache, a raw line in HBM, a compressed block in HBM "
           "through a codec lane, or the backing store. A write lands raw; blocks are compressed only when a set runs out of room.",
           min_w=760)

    # ---------------- read path ----------------
    d.group(8, 8, 904, 206, "Read of one 64 B line")
    d.box("rh", 20, 86, 66, 46, "Host", "64 B read", cls="box2", fs=11)
    d.box("rf", 112, 86, 104, 46, "Bypass filter", "count below K?", cls="box", fs=11)
    d.box("rm", 242, 86, 112, 46, "Metadata cache", "hit: 2 ns", cls="box", fs=11)
    d.wire([(86, 109), (112, 109)], arrow="end")
    d.wire([(216, 109), (242, 109)], arrow="end")
    d.text(298, 150, "miss: tag probe in HBM,", "t-2", "middle", 9.5)
    d.text(298, 163, "4 + 1 bursts", "t-2", "middle", 9.5)

    ys = (36, 78, 120, 162)
    d.box("rz", 400, ys[0], 138, 34, "Zero block", "no HBM, no codec", cls="box2", fs=10.5)
    d.box("rd", 400, ys[1], 138, 34, "Decoded-block cache", "hit: 4 ns", cls="box", fs=10.5)
    d.box("ru", 400, ys[2], 138, 34, "HBM, raw 64 B line", "2 bursts, 24 ns", cls="box2", fs=10.5)
    d.box("rc", 400, ys[3], 138, 34, "HBM, compressed 512 B", "block read", cls="box2", fs=10.5)
    for y in ys:
        d.wire([(354, 109), (376, 109), (376, y + 17), (400, y + 17)], arrow="end")
    d.box("rl", 574, ys[3], 112, 34, "Codec lane", "decode 14 to 30 ns", cls="hot", fs=10.5)
    d.wire([(538, ys[3] + 17), (574, ys[3] + 17)], cls="hotln", arrow="end")
    d.wire([(630, ys[3]), (630, ys[1] + 17), (538, ys[1] + 17)], cls="hotln", arrow="end")
    d.text(694, 183, "installed, line returned", "t-2", "start", 9.5)

    d.box("rb", 744, 86, 156, 46, "DDR5 or CXL", "100 ns or 300 ns", cls="box2", fs=11)
    d.wire([(164, 86), (164, 24), (822, 24), (822, 86)], arrow="end", dash=True)
    d.text(493, 19, "cold block: line served from the backing store and not installed", "t-2", "middle", 9.5)
    d.wire([(538, ys[2] + 6), (706, ys[2] + 6), (706, 109), (744, 109)], arrow="both")
    d.text(748, 150, "block miss or missing line:", "t-2", "start", 9.5)
    d.text(748, 163, "fetch 64 B, install raw", "t-2", "start", 9.5)

    # ---------------- write / eviction path ----------------
    d.group(8, 226, 904, 158, "Write, compression of a victim, eviction")
    d.box("wh", 20, 282, 66, 46, "Host", "64 B write", cls="box2", fs=11)
    d.box("wr", 112, 282, 150, 46, "Raw way or block cache", "dirty bit per line", cls="box", fs=11)
    d.box("wq", 300, 282, 112, 46, "Victim queue", "4 per channel", cls="box", fs=11)
    d.box("wl", 450, 282, 112, 46, "Codec lane", "encode", cls="hot", fs=11)
    d.box("ws", 600, 282, 124, 46, "HBM slab", "16 size classes", cls="box2", fs=11)
    d.box("wb", 762, 282, 138, 46, "DDR5 or CXL", "dirty lines only", cls="box2", fs=11)
    d.wire([(86, 305), (112, 305)], arrow="end")
    d.wire([(262, 305), (300, 305)], arrow="end")
    d.wire([(412, 305), (450, 305)], cls="hotln", arrow="end")
    d.wire([(562, 305), (600, 305)], cls="hotln", arrow="end")
    d.wire([(724, 305), (762, 305)], arrow="end")
    d.text(281, 262, "set over its 32 KB:", "t-2", "middle", 9.5)
    d.text(281, 275, "oldest raw block", "t-2", "middle", 9.5)
    d.text(506, 348, "in the background;", "t-2", "middle", 9.5)
    d.text(506, 361, "below 1.15×: kept raw", "t-2", "middle", 9.5)
    d.text(743, 262, "set still full:", "t-2", "middle", 9.5)
    d.text(743, 275, "evict", "t-2", "middle", 9.5)
    d.text(187, 348, "nothing is compressed", "t-2", "middle", 9.5)
    d.text(187, 361, "on the way in", "t-2", "middle", 9.5)
    return d


def build():
    return {
        "arch-pkg-layouts": pkg_layouts(),
        "arch-cache-paths": cache_paths(),
    }
