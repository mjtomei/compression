# -*- coding: utf-8 -*-
"""Diagram for Chapter 6, Methodology: where each kind of evidence comes from and which model consumes it."""
from lib.diagram import Dg

LX, LW = 14, 186          # left column: sources
BX, BW = 282, 164         # codec scoring
GX = 486                  # left edge of the system-model group
CX, CW = 506, 170         # simulators
DX, DW = 736, 156         # analytical cluster model


def chain():
    d = Dg(920, 456, "Evidence chain: memory traces and tensor dumps are scored once by the codecs; the resulting "
                     "block sizes and ratios, together with circuit results and assumed constants, feed three "
                     "simulators and one analytical model", min_w=760)
    # ---- sources
    d.box("cpu", LX, 24, LW, 56, "CPU memory traces", "cache-miss records with data, 21 workloads", cls="box2")
    d.box("gpu", LX, 100, LW, 56, "GPU tensor dumps", "19 workloads, 4 KB pages", cls="box2")
    d.box("ker", LX, 226, LW, 56, "GPU kernel traces", "8 synthetic, 8 recorded", cls="box2")
    d.box("sil", LX, 312, LW, 56, "Layout, timing, SPICE", "per design point and supply", cls="box2")
    d.box("asm", LX, 384, LW, 56, "Assumed constants", "no cited source", cls="ghost")

    # ---- scoring
    d.box("score", BX, 52, BW, 86, "Codec scoring", "coded size of 64 test pages per workload",
          cls="hot", node="home")

    # ---- system models
    d.group(GX, 10, 420, 436, "System models")
    d.box("mem", CX, 24, CW, 58, "HBM3E memory system", "trace-driven simulator", node="controller")
    d.box("cpusim", CX, 120, CW, 58, "64-core CPU with CXL", "closed-loop, same traces")
    d.box("gpusim", CX, 220, CW, 58, "GPU kernels", "cycle-level, 6-SM slice")
    d.box("clus", DX, 220, DW, 58, "GPU cluster", "analytical model", cls="ghost")

    # sources -> scoring
    d.wire([(LX + LW, 66), (BX, 66)], label="page contents", arrow="end", lp=((LX + LW + BX) / 2, 61, "middle"))
    d.wire([(LX + LW, 128), (BX, 128)], arrow="end")

    # trace addresses -> memory-system simulator
    d.wire([(LX + LW, 38), (CX, 38)], label="addresses and instruction counts", arrow="end",
           lp=(343, 33, "middle"))

    # scoring -> simulators
    d.wire([(BX + BW, 66), (CX, 66)], arrow="end")
    d.text(466, 61, "sizes", "t-2", "middle", 11, halo=True)
    d.wire([(BX + BW, 95), (470, 95), (470, 149), (CX, 149)], arrow="end")
    d.wire([(BX + BW, 124), (456, 124), (456, 296), (DX + DW / 2, 296), (DX + DW / 2, 278)],
           label="one ratio per kernel or tensor type", arrow="end", lp=(634, 311, "middle"))
    d.wire([(456, 236), (CX, 236)], arrow="end")
    d.dot(456, 236)

    # kernel traces -> GPU kernel simulator
    d.wire([(LX + LW, 254), (CX, 254)], arrow="end")

    # between models
    d.wire([(CX + CW / 2, 82), (CX + CW / 2, 120)], arrow="end")
    d.text(CX + CW / 2 + 8, 105, "net capacity, hit rates", "t-2", "start", 11, halo=True)
    d.wire([(CX + CW, 249), (DX, 249)], arrow="end")
    d.text((CX + CW + DX) / 2, 243, "2 constants", "t-2", "middle", 11, halo=True)

    # what each model reports
    d.text(CX + CW + 12, 49, "capacity, bandwidth,", "t-2", fs=11)
    d.text(CX + CW + 12, 63, "latency, energy", "t-2", fs=11)
    d.text(CX + CW + 12, 145, "instructions per cycle,", "t-2", fs=11)
    d.text(CX + CW + 12, 159, "spill to CXL", "t-2", fs=11)
    d.text(CX + CW / 2, 211, "kernel run time", "t-2", "middle", 11)
    d.text(DX + DW / 2, 211, "GPU count, batch, energy", "t-2", "middle", 11)

    # constants into every model
    d.wire([(LX + LW, 340), (GX, 340)], label="decode latency, clock rate, energy, area", arrow="end",
           lp=(343, 335, "middle"))
    d.wire([(LX + LW, 412), (GX, 412)], label="HBM and baseline constants, 3 nm scaling", arrow="end",
           lp=(343, 407, "middle"), cls="wire2", dash=True)
    d.text(GX + 14, 344, "constants in all four models", "t-2", fs=11)
    d.text(GX + 14, 416, "constants in all four models", "t-2", fs=11)

    # key
    d.text(DX, 372, "Dashed: analytical model", "t-2", fs=11)
    d.text(DX, 386, "or assumed input", "t-2", fs=11)
    return d


def build():
    return {"meth-chain": chain()}
