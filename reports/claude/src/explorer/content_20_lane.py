# -*- coding: utf-8 -*-
"""The codec lane and its pipeline blocks: lane, embedding, causal convolution, MinGRU, hash attention, hash and
state memory, feed-forward layers, zero-skip, ExactNorm, direct copy, nibble softmax and entropy coder.

Numbers come from the fact sheets: the code-verified codec specification (forward passes, parameter breakdown,
per-stream state), the macro catalogue (stages, area, timing and energy by voltage), the placement geometry
(layout_data.json through xlib.LAYOUT) and the stimulus-based power run on the routed NC-1 macros.
"""
import re

from xlib import Node, DPS, LAYOUT, VOLTS, area_shares, badge, esc, layout_svg, long_name, provenance
from xlayout import level_view, resolve, footprint_table
import diagrams_lane as D

LEAN, HASH = ("nc1", "nc2"), ("nc3", "nc4", "nc5")
ALL = LEAN + HASH
NB = " "
NOT_HERE = "not in this design point"


# ---------------------------------------------------------------- small authoring helpers
def T(s):
    """Expand the shorthand used in the prose below:
    [[only nc1 nc2]] … [[/only]]  text shown for those design points only
    [[go node|text]]              a link to another explorer node
    [[f path]]                    a value filled in for the selected design point and voltage
    [[meas]] [[model]] [[none]]   provenance badges
    """
    s = re.sub(r"\[\[only ([a-z0-9 ]+)\]\]", r'<div class="variant" data-dp="\1">', s)
    s = s.replace("[[/only]]", "</div>")
    s = re.sub(r"\[\[go ([a-z0-9-]+)\|([^\]]+)\]\]", r'<a href="#\1" data-go="\1">\2</a>', s)
    s = re.sub(r"\[\[f ([^\]]+)\]\]", r'<span data-fill="\1"></span>', s)
    for k in ("meas", "model", "none"):
        s = s.replace(f"[[{k}]]", badge(k))
    if "[[" in s:
        raise ValueError("unexpanded shorthand in: " + s[s.index("[["):][:60])
    return s


def per(fn, dps):
    return lambda dp: fn(dp) if dp in dps else None


def by_dp(values, dps=ALL, default=NOT_HERE):
    """A FACTS leaf: one string per design point; design points that lack the block say so."""
    out = {dp: default for dp in ALL}
    out.update(dict(zip(dps, values)))
    return out


def u(s):
    """Plain-text fact with non-breaking spaces before units (write them as '~')."""
    return s.replace("~", NB)


# ---------------------------------------------------------------- sourced constants
# Lane clock under the fixed supply and one synchronous clock, GHz, per design point: the yield model's clock at which
# 99.95% of chips meet timing when slow matrix rows are clamped by the boot-time self-test (modelled). 0.45 V was not
# evaluated under the fixed clock, so it has no entry. The earlier roll-up used 2.021 / 0.879 / 0.600 / 0.348 GHz for all
# five design points; that series assumed an adaptive scheme which is no longer part of the design.
YCLK = {
    "nc1": {"070": 1.745, "055": 0.786, "050": 0.431}, "nc2": {"070": 1.438, "055": 0.667, "050": 0.385},
    "nc3": {"070": 1.511, "055": 0.701, "050": 0.405}, "nc4": {"070": 1.427, "055": 0.662, "050": 0.383},
    "nc5": {"070": 1.432, "055": 0.664, "050": 0.384},
}
NO_045 = "not evaluated under the fixed clock"
# Lanes per pseudo-channel at that clock, with the clamp and (second number) without it; same model.
LANES_FIXED = {"nc1": ((9, 10), (20, 24), (37, 45)), "nc2": ((11, 12), (24, 28), (41, 54)), "nc3": ((21, 23), (45, 54), (78, 103)),
               "nc4": ((22, 24), (48, 58), (82, 111)), "nc5": ((22, 24), (48, 58), (82, 112))}
# Pipeline stages of the hardened leaf macros (design facts).
STAGES = {"p_mv": 4, "p_en": 6, "p_hd": 4, "p_sm": 10, "p_ec": 7}
# Share of NC-1 lane energy per cycle, percent, stimulus-based on routed macros with back-annotated delays
# (each macro simulated alone for 80 cycles of vectors computed in software from the general-corpus NC-1 weights on excerpts
# of six CPU-memory workloads, an approximation of the trained network); SRAM and ROM are assumed constants, wires are
# computed from extracted capacitance. Exists at 0.70 V, 2.00 GHz and at 0.50 V, 0.595 GHz only. These runs used the first
# NC-1 macros and the clocks of the earlier roll-up.
POWER_NC1 = {
    "070": {"p_mv": "20.9", "p_en": "16.0", "p_hd": "19.5", "p_sm": "22.7", "p_ec": "8.1", "p_cp": "6.7", "p_rom": "1.3", "p_glue": "4.8"},
    "050": {"p_mv": "21.2", "p_en": "15.7", "p_hd": "20.1", "p_sm": "21.8", "p_ec": "8.1", "p_cp": "6.8", "p_rom": "1.3", "p_glue": "4.9"},
}
# Placement instance type -> annotated box of the lane diagram.
BOX = (("wg_w1", "p_mv"), ("bitpar_matvec", "p_mv"), ("blk_exactnorm", "p_en"), ("wg_head", "p_hd"), ("blk_nibble_softmax", "p_sm"),
       ("blk_tans", "p_ec"), ("sram_copy", "p_cp"), ("sram_hfv3", "p_st"), ("sram_rec", "p_st"), ("rom", "p_rom"))
# Leaf macros: static timing on the routed macro (ideal clock; energy at an assumed switching activity of 0.25),
# and stimulus-based energy per instance in the NC-1 lane (vectors computed in software from the general-corpus NC-1 weights
# on excerpts of six CPU-memory workloads). 0.45 V is interpolated; no 0.55 V corner.
MACRO = {
    "exactnorm": dict(box="p_en", fmax={"070": "1.930", "050": "1.047", "045": "0.817"}, e={"070": "10.40", "050": "4.11", "045": "3.27"},
                      vcd={"070": "10.15", "050": "4.78"}),
    "nibble-softmax": dict(box="p_sm", fmax={"070": "2.216", "050": "0.966", "045": "0.746"}, e={"070": "4.12", "050": "1.64", "045": "1.30"},
                           vcd={"070": "3.60", "050": "1.66"}),
    "entropy-coder": dict(box="p_ec", fmax={"070": "2.177", "050": "0.954", "045": "0.742"}, e={"070": "1.58", "050": "0.64", "045": "0.51"},
                          vcd={"070": "1.28", "050": "0.61"}),
}
VCD_CLK = {"070": "2.00", "050": "0.595"}
# What the stimulus of those runs is (note under the stimulus-based energy of each macro).
STIM_NOTE = ("vectors computed in software from the general-corpus NC-1 model on excerpts of six CPU-memory workloads, 80 cycles; "
             "run at 0.70 V and 0.50 V only")
# Assumed energy per cycle and leakage of the memory outlines of the earlier placement at 0.70 V.
MEM = {
    "sram_copy_24kb_6t": ("Copy tables, 24 KB", "4.2 pJ", "85 µW"), "rom_lean_4p75kb": ("ROM, 4.75 KB", "0.8 pJ", "10 µW"),
    "sram_copy_36kb_6t": ("Copy tables, 36 KB", "6.2 pJ", "120 µW"), "rom_d1_5p5kb": ("ROM, 5.5 KB", "0.9 pJ", "14 µW"),
    "sram_hfv3_72kb_6t": ("Hash and copy tables, 72 KB", "11.5 pJ", "240 µW"), "rom_d2_12kb": ("ROM, 12 KB", "1.4 pJ", "20 µW"),
    "sram_rec_80kb_6t": ("Hash tables and recurrent state, 80 KB", "14.0 pJ", "280 µW"),
    "sram_copy_72kb_6t": ("Copy tables, 72 KB", "12.0 pJ", "240 µW"), "rom_d3_18kb": ("ROM, 18 KB", "2.1 pJ", "30 µW"),
    "sram_rec_112kb_6t": ("Hash tables and recurrent state, 112 KB", "20.0 pJ", "400 µW"), "rom_d5_48kb": ("ROM, 48 KB", "4.8 pJ", "60 µW"),
}


def box_of(t):
    for prefix, box in BOX:
        if t.startswith(prefix):
            return box
    return None


def lane_box_area(dp):
    """Percent of the lane outline covered by each annotated box (placement footprints); 'p_glue' is the remainder."""
    sh = area_shares(dp, "lane")
    if not sh:
        return {}
    outline = sh["_outline"]["um2"]
    um2 = {}
    for t, r in sh.items():
        b = box_of(t) if t != "_outline" else None
        if b:
            um2[b] = um2.get(b, 0.0) + r["um2"]
    out = {b: 100.0 * v / outline for b, v in um2.items()}
    out["p_glue"] = 100.0 - sum(out.values())
    return out


def build_ann():
    ann = {}
    for dp in ALL:
        area = lane_box_area(dp)
        if not area:
            continue
        per_v = {}
        for v in VOLTS + ["*"]:
            boxes = {}
            for b, pct in area.items():
                e = {"area": f"{pct:.1f}"}
                if b in STAGES and v in YCLK[dp]:
                    e["lat"] = f"{STAGES[b] / YCLK[dp][v]:.2f} ns"
                if dp == "nc1" and v in POWER_NC1:
                    e["power"] = POWER_NC1[v][b]
                boxes[b] = e
            per_v[v] = boxes
        ann[dp] = per_v
    return {"lane": ann}


ANN = build_ann()

# ---------------------------------------------------------------- facts tables (plain text; filled in by the page)
def _area_fact(box):
    out = {}
    for dp in ALL:
        a = lane_box_area(dp).get(box)
        out[dp] = u(f"{a:.1f}% of the lane outline") if a is not None else None
    return out


def _macro_facts(key):
    m = MACRO[key]
    n = STAGES[m["box"]]
    f = {
        "fmax": {v: u(f"{m['fmax'][v]}~GHz" + (" (interpolated)" if v == "045" else "")) for v in m["fmax"]},
        "e": {v: u(f"{m['e'][v]}~pJ" + (" (interpolated)" if v == "045" else "")) for v in m["e"]},
        "vcd": {v: u(f"{m['vcd'][v]}~pJ at {VCD_CLK[v]}~GHz") for v in m["vcd"]},
        "lat": {dp: {v: (u(f"{n / YCLK[dp][v]:.2f}~ns ({n} stages at {YCLK[dp][v]:.3f}~GHz)") if v in YCLK[dp] else NO_045)
                     for v in VOLTS} for dp in ALL},
        "share": _area_fact(m["box"]),
    }
    return f


def _lanes(dp):
    out = {v: f"{a} with the clamp, {b} without" for v, (a, b) in zip(VOLTS, LANES_FIXED[dp])}
    out["045"] = NO_045
    return out


def _clock(dp):
    return {v: (u(f"{YCLK[dp][v]:.3f}~GHz") if v in YCLK[dp] else NO_045) for v in VOLTS}


def _decode(dp, cycles):
    """Cycles of one block (steps plus the assumed pipeline depth) divided by the modelled lane clock."""
    return {v: (u(f"{cycles / YCLK[dp][v]:,.1f}~ns ({cycles:,} cycles)") if v in YCLK[dp] else NO_045) for v in VOLTS}


def _pj(vals):
    out = {v: u(f"{x:g}~pJ per bit") for v, x in zip(VOLTS, vals)}
    out["045"] = NO_045
    return out


def _w(vals):
    out = {v: u(f"{x:,.2f}~W") for v, x in zip(VOLTS, vals)}
    out["045"] = NO_045
    return out


FACTS = {
    "lane": {
        "k": by_dp(["2 (K = 2)", "2 (K = 2)", "1 (K = 1)", "1 (K = 1)", "1 (K = 1)"]),
        "params": by_dp(["14,592", "76,800", "105,612", "427,356", "1,861,632"]),
        "cap": by_dp(["14,592 (100%)", "75,264 (98.0%)", "83,712 (79.3%)", "407,040 (95.2%)", "1,367,040 (73.4%)"]),
        "placed": by_dp(["1 matrix-vector macro, 1 ExactNorm, 2 heads, 4 softmax, 4 coders; 2 memory outlines",
                         "12 matrix-vector macros, 3 ExactNorm, 4 heads, 4 softmax, 4 coders; 2 memory outlines",
                         "16 matrix-vector macros, 2 ExactNorm, 2 heads, 2 softmax, 2 coders; 2 memory outlines",
                         "84 matrix-vector macros in 7 matrix tiles, 3 ExactNorm, 4 heads, 2 softmax, 2 coders; 3 memory outlines",
                         "288 matrix-vector macros in 6 matrix stacks, 3 ExactNorm, 8 heads, 2 softmax, 2 coders; 3 memory outlines"]),
        "outline": by_dp([u("324.0 × 207.4~µm, 0.0672~mm²; routed with no design-rule violations; lane clock gate"),
                          u("324.0 × 570.2~µm, 0.1848~mm²; routed with no design-rule violations; no lane clock gate"),
                          u("324.0 × 898.6~µm, 0.2911~mm²; routed with no design-rule violations; lane clock gate"),
                          u("340.4 × 2,963.5~µm, 1.0088~mm²; routed with no design-rule violations; lane clock gate"),
                          u("708.1 × 3,628.8~µm, 2.5695~mm²; routed with no design-rule violations; lane clock gate")]),
        "rollup_area": by_dp([u("0.0746~mm² in the roll-up; the routed tile is 0.90 of that"),
                              u("0.1766~mm² in the roll-up; the routed tile is 1.05 times that"),
                              u("0.2551~mm² in the roll-up; the routed tile is 1.14 times that"),
                              u("0.7825~mm² in the roll-up; the routed tile is 1.29 times that"),
                              u("2.3054~mm² in the roll-up; the routed tile is 1.11 times that")]),
        "sim": by_dp([u("1.00~GHz at 0.70~V and 0.342~GHz at 0.50~V, also with clock and input noise; fails at 2.80~GHz"),
                      u("1.00~GHz at 0.70~V and 0.342~GHz at 0.50~V, also with clock and input noise; fails at 2.80~GHz"),
                      u("1.00~GHz at 0.70~V and 0.342~GHz at 0.50~V, also with clock and input noise; fails at 2.80~GHz"),
                      u("1.00~GHz at 0.70~V and 0.342~GHz at 0.50~V with a clean clock; with clock and input noise 0.5~GHz at 0.70~V "
                        "and 0.3~GHz at 0.50~V; fails at 1.80~GHz"),
                      u("0.50~GHz at 0.70~V and 0.342~GHz at 0.50~V with a clean clock; with clock and input noise 0.275~GHz at "
                        "0.70~V and 0.25~GHz at 0.50~V; fails at 1.80~GHz")]),
        "p050": by_dp([u("32.0~pJ per cycle and 11.51~mW active; 0.551~mW with the lane clock gated"), None,
                       u("205.4~pJ per cycle and 72.59~mW active; 2.336~mW with the lane clock gated"),
                       u("724.9~pJ per cycle and 256.37~mW active; 8.449~mW with the lane clock gated"),
                       u("2,720.6~pJ per cycle and 964.45~mW active; 34.002~mW with the lane clock gated")], default=None),
        "depth": by_dp(["31 cycles (4 + 6 + 4 + 10 + 7)", "87 cycles, chain of stand-in macros", "97 cycles, chain of stand-in macros", None, None], default=None),
        "depth_model": by_dp(["36 cycles", "55 cycles", "38 cycles", "38 cycles", "40 cycles"]),
        "streams": by_dp(["16", "6", "not specified", "8", "8"]),
        "clock": {dp: _clock(dp) for dp in ALL},
        "lanes": {dp: _lanes(dp) for dp in ALL},
        "d512": {"nc1": _decode("nc1", 292), "nc2": _decode("nc2", 311), "nc3": _decode("nc3", 550), "nc4": _decode("nc4", 550),
                 "nc5": _decode("nc5", 552)},
        "d4k": {"nc1": _decode("nc1", 2084), "nc2": _decode("nc2", 2103), "nc3": _decode("nc3", 4134), "nc4": _decode("nc4", 4134),
                "nc5": _decode("nc5", 4136)},
        "e_meas": {"nc1": {"070": u("3.96~pJ per bit with vectors from CPU-memory workloads, 4.46 with vectors from GPU-memory workloads (2.00~GHz)"),
                           "050": u("1.90~pJ per bit with vectors from CPU-memory workloads, 2.12 with vectors from GPU-memory workloads (0.595~GHz)")}},
        "e_model": {"nc1": _pj((5.13, 3.09, 2.64)), "nc2": _pj((19.12, 11.59, 9.79)), "nc3": _pj((63.22, 37.17, 30.50)),
                    "nc4": _pj((214.06, 131.29, 110.16)), "nc5": _pj((793.77, 483.18, 402.81))},
        "w_model": {"nc1": _w((41.29, 24.87, 21.58)), "nc2": _w((154.86, 95.03, 79.22)), "nc3": _w((513.64, 300.29, 246.69)),
                    "nc4": _w((1720.39, 1068.15, 884.49)), "nc5": _w((6402.25, 3945.31, 3245.32))},
    },
    "embedding": {
        "taps": by_dp(["8, at distances 1, 2, 3, 4, 6, 8, 12 and 16"] * 2 + ["6, at distances 1, 2, 3, 4, 8 and 16"] * 3),
        "tables": by_dp(["1 table, 257 rows × 6 values", "1 table, 257 rows × 12 values", "6 tables, 2,054 rows × 78 values",
                         "6 tables, 2,054 rows × 162 values", "6 tables, 2,054 rows × 384 values"]),
        "dnb": by_dp(["6", "12"], LEAN), "n": by_dp(["48", "96"], LEAN),
        "out": by_dp(["48 values (8 rows of 6, end to end)", "96 values (8 rows of 12, end to end)", "78 values (6 rows added)",
                      "162 values (6 rows added)", "384 values (6 rows added)"]),
        "vals": by_dp(["1,542", "3,084", "160,212", "332,748", "788,736"]),
        "b4": by_dp([u("771~B"), u("1,542~B"), u("80,106~B"), u("166,374~B"), u("394,368~B")]),
        "romvals": by_dp(["9,734", "11,276"], LEAN), "romkb": by_dp([u("4.753~KB"), u("5.506~KB")], LEAN),
        "rom": by_dp([u("4.75~KB, 19.44 × 41.04~µm; also holds the hi→lo tables"), u("5.5~KB, 25.92 × 41.04~µm; also holds the hi→lo tables"),
                      u("12~KB, 32.4 × 45.36~µm"), u("18~KB, 43.2 × 54~µm"), u("48~KB, 86.4 × 69.12~µm")]),
    },
    "causal-conv": {
        "groups": by_dp(["26 channels each", "54 channels each", "128 channels each"], HASH),
        "weights": by_dp(["728, plus 78 offsets", "1,512, plus 162 offsets", "3,584, plus 384 offsets"], HASH),
        "stored": by_dp(["650 values", "1,350 values", "3,200 values"], HASH),
        "macro": by_dp(["none"] * 3, HASH),
    },
    "mingru": {
        "state": by_dp(["78 values", "162 values", "384 values"], HASH),
        "mats": by_dp(["3 of 78 × 78: 18,252 weights", "3 of 162 × 162: 78,732 weights", "3 of 384 × 384: 442,368 weights"], HASH),
        "horizon": by_dp(["1.5 to 512 bytes, spaced logarithmically"] * 3, HASH),
        "macro": by_dp(["none for the blend; the matrices map onto matrix-vector macros"] * 3, HASH),
    },
    "hash-attention": {
        "heads": by_dp(["8"] * 3, HASH),
        "kb": by_dp(["8 bits", "9 bits", "10 bits"], HASH),
        "slots": by_dp(["256", "512", "1,024"], HASH),
        "val": by_dp(["16 bits, each standing for +1 or −1"] * 3, HASH),
        "bytes": by_dp([u("4,096~B (8 × 256 × 16 bits)"), u("8,192~B (8 × 512 × 16 bits)"), u("16,384~B (8 × 1,024 × 16 bits)")], HASH),
        "q": by_dp(["64 × 78: 4,992 weights", "72 × 162: 11,664 weights", "80 × 384: 30,720 weights"], HASH),
        "v": by_dp(["128 × 78: 9,984 weights", "128 × 162: 20,736 weights", "128 × 384: 49,152 weights"], HASH),
        "o": by_dp(["78 × 128: 9,984 weights", "162 × 128: 20,736 weights", "384 × 128: 49,152 weights"], HASH),
        "acc": by_dp(["8 writes, then 8 reads"] * 3, HASH),
    },
    "state-memory": {
        "hash": by_dp([u("4,096~B"), u("8,192~B"), u("16,384~B")], HASH),
        "copy": by_dp([u("8,704~B (4,096 entries × 17 bits)"), u("17,408~B (8,192 entries × 17 bits)"), u("17,408~B (8,192 entries × 17 bits)")], HASH),
        "rec": by_dp(["78 state values and 650 delay-line values", "162 state values and 1,350 delay-line values",
                      "384 state values and 3,200 delay-line values"], HASH),
        "hist": by_dp(["32 bytes"] * 3, HASH),
        "placed": by_dp([u("one 72~KB memory for hash and copy tables, 28,615.7~µm²"),
                         u("80~KB state memory, 31,352.8~µm², and 72~KB copy memory, 28,615.7~µm²"),
                         u("112~KB state memory, 43,110.1~µm², and 72~KB copy memory, 28,615.7~µm²")], HASH),
        "streams": by_dp(["not specified", "8", "8"], HASH),
    },
    "ffn": {
        "mats": by_dp(["hidden 96 × 48; head 104 × 96", "hidden 192 × 96 and 192 × 192; head 112 × 192", "256 × 78 and 78 × 256; head 288 × 78",
                       "768 × 162 and 162 × 768; head 288 × 162", "1,536 × 384 and 384 × 1,536; head 288 × 384"]),
        "weights": by_dp(["4,608 + 9,984", "18,432 + 36,864 + 21,504", "19,968 + 19,968 + 22,464", "124,416 + 124,416 + 46,656",
                          "589,824 + 589,824 + 110,592"]),
        "wz": by_dp(["65% of every row (64.6 to 65.4% realised)"] * 5),
        "az_cpu": by_dp(["86.7%", "86.6% after layer 1, 92.0% after layer 2", "96.3%", "98.7%", "99.4%"]),
        "az_gpu": by_dp(["80.1%", "81.3% after layer 1, 89.1% after layer 2", "92.5%", "99.2%", "99.7%"]),
        "scale": by_dp(["powers of two (shifts)"] * 2 + ["exact values"] * 3),
    },
    "zero-skip": {
        "chunks": by_dp(["8 (256 values)", "24 (768 values)", "48 (1,536 values)"], HASH),
        "cz_cpu": by_dp(["37.9%", "71.0%", "84.8%"], HASH),
        "cz_gpu": by_dp(["36.3%", "80.6%", "93.1%"], HASH),
        "lam": by_dp(["0.012"] * 3, HASH, default="0 (no chunk penalty)"),
        "en": by_dp(["none"] * 5),
    },
    "exactnorm": dict(_macro_facts("exactnorm"), **{
        "inst": by_dp(["2 (48 and 96 channels)", "3 (96, 192 and 192 channels)", "5 (four of 78 channels, one of 256)",
                       "5 (four of 162 channels, one of 768)", "5 (four of 384 channels, one of 1,536)"]),
        "placed": by_dp(["1", "3", "2", "3", "3"]),
        "area": u("hardened in a die of 65.227 × 65.227~µm (4,254.6~µm²); placed in the lanes with a footprint of 65.28 × 65.28~µm "
                  "(4,261~µm²); 24,711 cells"),
        "p7": u("7 stages, 71.82 × 71.82~µm (5,158~µm²), 24,483 cells; 2.689~GHz at 0.70~V and 1.202~GHz at 0.50~V in static timing; "
                "1.962~GHz at 0.70~V at 4.8σ, against 1.408~GHz for the six-stage macro"),
    }),
    "direct-copy": {
        "ng": by_dp(["2 and 4 bytes", "2, 3, 4 and 6 bytes", "2, 3, 4 and 6 bytes", "2, 3, 4 and 6 bytes", "2, 3, 4 and 6 bytes"]),
        "shape": by_dp(["128 sets × 2 ways", "256 sets × 2 ways", "256 sets × 4 ways", "512 sets × 4 ways", "512 sets × 4 ways"]),
        "entry": by_dp(["a byte pair, an 8-bit tag, a valid bit"] * 2 + ["a byte, an 8-bit tag, a valid bit"] * 3),
        "cand": by_dp(["4 copied + 16 local", "8 copied + 16 local", "16 copied + 16 local", "16 copied + 16 local", "16 copied + 16 local"]),
        "bytes": by_dp([u("1,536~B (512 entries of 3 bytes; valid bits not counted)"), u("6,144~B (2,048 entries of 3 bytes; valid bits not counted)"), u("8,704~B (4,096 entries)"), u("17,408~B (8,192 entries)"),
                        u("17,408~B (8,192 entries)")]),
        "hit_cpu": by_dp(["59.2%", "61.9%", "66.9%", "68.0%", "68.0%"]),
        "hit_gpu": by_dp(["26.4%", "29.8%", "36.7%", "39.7%", "39.7%"]),
        "placed": by_dp([u("24~KB, 298.08 × 34.56~µm (10,301.6~µm²), for 16 streams"), u("36~KB, 14,929.9~µm², for 6 streams"),
                         u("inside the 72~KB memory shared with the hash tables (28,615.7~µm²)"),
                         u("72~KB, 28,615.7~µm², for 8 streams of 9~KB"), u("72~KB, 28,615.7~µm², for 8 streams of 9~KB")]),
    },
    "nibble-softmax": dict(_macro_facts("nibble-softmax"), **{
        "used": by_dp(["two 16-way softmaxes per byte, in floating point"] * 2 + ["one 256-way softmax, in floating point"] * 3),
        "m1024": u("11 stages, 64.26 × 64.26~µm (4,129~µm²), 19,633 cells; 16 frequencies of 10 bits that add to 1,024; "
                   "2.760~GHz at 0.70~V and 1.441~GHz at 0.50~V in static timing"),
        "placed": by_dp(["4", "4", "2", "2", "2"]),
        "area": u("hardened in a die of 42.77 × 42.77~µm (1,829.3~µm²); placed in the lanes with a footprint of 40.704 × 39.744~µm "
                  "(1,618~µm²); 8,655 cells"),
        "out": "16 frequencies of 6 bits that add to 64, each at least 1",
    }),
    "entropy-coder": dict(_macro_facts("entropy-coder"), **{
        "used": "software binary arithmetic coder",
        "m1024": u("8 stages, 37.80 × 37.80~µm (1,429~µm²), 5,292 cells; 16 states of 16 bits; 2.736~GHz at 0.70~V and "
                   "1.320~GHz at 0.50~V in static timing"),
        "placed": by_dp(["4", "4", "2", "2", "2"]),
        "area": u("hardened in a die of 28.606 × 28.606~µm (818.3~µm²); placed in the lanes with a footprint of 27.648 × 24.96~µm "
                  "(690~µm²); 3,185 cells"),
        "state": "16 streams × 12 bits, in flip-flops",
    }),
}

# ---------------------------------------------------------------- stage tables and layout views
def table(head, rows, widths=None, row_dp=None):
    """A stage table with wrapping cells. head: column titles; rows: lists of cell html (first cell is the row header)."""
    cols = ""
    if widths:
        cols = "<colgroup>" + "".join(f'<col style="width:{w}">' for w in widths) + "</colgroup>"
    th = "".join(f'<th style="white-space:normal">{h}</th>' for h in head)
    body = ""
    for i, r in enumerate(rows):
        attr = f' data-dp="{row_dp[i]}" data-dp-set="{row_dp[i]}"' if row_dp else ""
        cells = f'<th style="white-space:normal;vertical-align:top">{r[0]}</th>'
        cells += "".join(f'<td style="white-space:normal;vertical-align:top">{c}</td>' for c in r[1:])
        body += f"<tr{attr}>{cells}</tr>"
    return f'<div class="dp-table"><table>{cols}<thead><tr>{th}</tr></thead><tbody>{body}</tbody></table></div>'


def ptable(head, rows):
    """A small table for the side pane: wrapping cells, rows that do not react to the pointer."""
    c = 'style="white-space:normal;vertical-align:top;padding:.3rem .45rem"'
    th = "".join(f"<th {c}>{h}</th>" for h in head)
    body = "".join(f'<tr class="base"><th {c}>{r[0]}</th>' + "".join(f"<td {c}>{x}</td>" for x in r[1:]) + "</tr>" for r in rows)
    return f'<div class="dp-table" style="font-size:.9rem"><table style="font-size:inherit"><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table></div>'


def section(title, note, body):
    """A titled block under the main diagram that holds html, not a drawing."""
    return f'<div class="subfig"><h3>{title}</h3><p>{note}</p>{body}</div>'


def fig(title, note, dg):
    return f'<div class="subfig"><h3>{title}</h3><p>{note}</p><div class="canvas">{dg.svg(mode="explorer")}</div></div>'


CODING_LEAN = ("Output coding", "two 16-way softmaxes per byte and a binary arithmetic coder, both in software",
               "4 nibble softmax macros and 4 range-ANS coder macros",
               "The 64ths versions. Their cost in bits was measured with a bit-exact software model. The 1024ths versions are "
               "standalone macros.")
CODING_HASH = ("Output coding", "one 256-way softmax and a binary arithmetic coder, both in software",
               "2 nibble softmax macros and 2 range-ANS coder macros",
               "A different output format: each byte is coded as two nibbles. Its cost in bits was measured with a bit-exact "
               "software model. The 1024ths versions are standalone macros.")
ABSENT_LEAN = ("History register, candidate logic, hi→lo addition", "needed by the codec", "not in the tile netlist",
               "Not laid out. For NC-1 this logic exists in the test bench of the round-trip simulation.")
ABSENT_HASH = ("History register, convolution, MinGRU blend, hash addressing, candidate logic, 256-way softmax", "needed by the codec",
               "not in the tile netlist", "Not laid out.")
STAND_IN = ("As first routed, copies of one NC-1 macro stood in by area and timing. The current tile holds macros generated from "
            "this design point's own trained weights.")
PLACED = {
    "nc1": [
        ("Hidden layer", "96 × 48 ternary matrix, 4,608 weights", "1 matrix-vector macro, 48 inputs × 96 outputs, 4,608 weights",
         "As first routed, the weights of a model trained on the general file corpus. The current tile holds the hidden layer of the "
         "model trained on the GPU-memory corpus (1,632 non-zero weights). No macro carries the weights of the CPU-corpus model."),
        ("Output head", "104 × 96 ternary matrix, 9,984 weights", "2 head macros, 96 inputs × 52 outputs, 9,984 weights in all",
         "As first routed, both macros held rows 0 to 51, the first byte's half. The current tile holds rows 0 to 51 in one macro "
         "and rows 52 to 103 in the other."),
        ("ExactNorm", "2 instances: 48 and 96 channels", "1 macro, 96 channels", "The norm on the 48 embedding values is not placed."),
        CODING_LEAN,
        ("Copy tables", "1,536 B per stream", "24 KB outline, for 16 streams", "Earlier an outline with an assumed size. The current tile holds a compiled 8T memory macro of 10,301.6 µm²."),
        ("Byte table and hi→lo tables", "9,734 values in floating point", "4.75 KB outline: 4 bits per value",
         "ROM outline. Tables rounded to 4 bits cost 0.016 to 0.038 bits per byte on 512 B blocks of the CPU corpus (NC-1 and NC-2)."),
        ABSENT_LEAN],
    "nc2": [
        ("Two hidden layers", "192 × 96 and 192 × 192 ternary matrices, 55,296 weights", "12 matrix-vector macros, 48 × 96, 55,296 weights in all",
         STAND_IN + " The weight count matches."),
        ("Output head", "112 × 192 ternary matrix, 21,504 weights", "4 head macros, 96 × 52, 19,968 weights in all",
         "Stand-in. The count is that of an earlier variant with 104 head outputs."),
        ("ExactNorm", "3 instances: 96, 192 and 192 channels", "3 macros, 96 channels each", "Stand-in by count. Two of the trained norms are twice as wide."),
        CODING_LEAN,
        ("Copy tables", "6,144 B per stream", "36 KB outline, for 6 streams", "Earlier an outline with an assumed size. The current tile holds a compiled 8T memory macro of 14,929.9 µm²."),
        ("Byte table and hi→lo tables", "11,276 values in floating point", "5.5 KB outline: 4 bits per value",
         "ROM outline. Tables rounded to 4 bits cost 0.016 to 0.038 bits per byte on 512 B blocks of the CPU corpus (NC-1 and NC-2)."),
        ABSENT_LEAN],
    "nc3": [
        ("Eight ternary matrices before the head", "83,148 weights", "16 matrix-vector macros, 48 × 96, 73,728 weights in all", STAND_IN + " The stand-ins had 89% of the weight count."),
        ("Output head", "288 × 78 ternary matrix, 22,464 weights", "2 head macros, 96 × 52, 9,984 weights in all", "Stand-in. 44% of the weight count."),
        ("ExactNorm", "5 instances: four of 78 channels, one of 256", "2 macros, 96 channels each", "Stand-in."),
        CODING_HASH,
        ("Hash tables and copy tables", "4,096 B + 8,704 B per stream", "one 72 KB outline", "Earlier an outline with an assumed size. The current tile holds a compiled 8T memory macro of 28,615.7 µm². The number of streams is not given."),
        ("Recurrent state", "78 state values and 650 delay-line values per stream", "not itemised", "Where it is counted is not specified."),
        ("Six embedding tables", "160,212 values in floating point", "12 KB outline",
         "ROM outline. At 4 bits per value the tables need 80,106 B. The bit-exact evaluation used 8-bit tables for this design point. "
         "How they fit is not specified."),
        ABSENT_HASH],
    "nc4": [
        ("Eight ternary matrices before the head", "380,700 weights", "84 matrix-vector macros in seven 12-macro matrix tiles, 387,072 weights in all",
         STAND_IN + " The stand-ins had 102% of the weight count."),
        ("Output head", "288 × 162 ternary matrix, 46,656 weights", "4 head macros, 96 × 52, 19,968 weights in all", "Stand-in. 43% of the weight count."),
        ("ExactNorm", "5 instances: four of 162 channels, one of 768", "3 macros, 96 channels each", "Stand-in."),
        CODING_HASH,
        ("Hash tables", "8,192 B per stream", "64 KB of the 80 KB state outline", "Earlier an outline with an assumed size. The current tile holds a compiled 8T memory macro of 31,352.8 µm². Matches 8 streams."),
        ("Recurrent state", "162 state values and 1,350 delay-line values per stream", "16 KB of the 80 KB state outline", "In the same memory."),
        ("Copy tables", "17,408 B per stream", "72 KB outline: 8 streams of 9 KB",
         "Compiled 8T memory macro of 28,615.7 µm² in the current tile, sized for 2 ways. The trained 4-way tables need 136 KB for 8 streams."),
        ("Six embedding tables", "332,748 values in floating point", "18 KB outline",
         "ROM outline. At 4 bits per value the tables need 166,374 B. The bit-exact evaluation used 8-bit tables for this design point. "
         "How they fit is not specified."),
        ABSENT_HASH],
    "nc5": [
        ("Eight ternary matrices before the head", "1,751,040 weights", "288 matrix-vector macros in six 48-macro matrix stacks, 1,327,104 weights in all",
         STAND_IN + " The stand-ins had 76% of the weight count."),
        ("Output head", "288 × 384 ternary matrix, 110,592 weights", "8 head macros, 96 × 52, 39,936 weights in all", "Stand-in. 36% of the weight count."),
        ("ExactNorm", "5 instances: four of 384 channels, one of 1,536", "3 macros, 96 channels each", "Stand-in."),
        CODING_HASH,
        ("Hash tables", "16,384 B per stream", "64 KB of the 112 KB state outline",
         "Compiled 8T memory macro of 43,110.1 µm² in the current tile, sized for 9-bit keys. The trained 10-bit keys need 128 KB for 8 streams."),
        ("Recurrent state", "384 state values and 3,200 delay-line values per stream", "48 KB of the 112 KB state outline", "In the same memory."),
        ("Copy tables", "17,408 B per stream", "72 KB outline: 8 streams of 9 KB",
         "Compiled 8T memory macro of 28,615.7 µm² in the current tile, sized for 2 ways. The trained 4-way tables need 136 KB for 8 streams."),
        ("Six embedding tables", "788,736 values in floating point", "48 KB outline",
         "ROM outline. At 4 bits per value the tables need 394,368 B. The bit-exact evaluation used 8-bit tables for this design point. "
         "How they fit is not specified."),
        ABSENT_HASH],
}


def placed_table():
    out = ""
    for dp in ALL:
        t = table(["Block", "Trained network, as evaluated", "Placed in the lane tile as first routed", "Relation, and what the current tile holds"],
                  [list(r) for r in PLACED[dp]],
                  widths=["17%", "26%", "27%", "30%"])
        out += f'<div class="variant" data-dp="{dp}">{t}</div>'
    return section("What is placed, against what was trained",
                   "The upper part of the diagram is the network whose compression was measured in software. The strip below it is "
                   "what the lane tile held when it was first routed, and the Layout tab draws that earlier placement. This table sets "
                   "the two side by side for the selected design point and says what has changed. Since then every 48 × 96 and "
                   "96 × 52 slice of every matrix of the five GPU-corpus models has been built as its own macro (587 macros in all, 412 "
                   "of them for NC-5), the memories have been built as compiled 8T macros, and all five lane tiles have been routed "
                   "again with them. The current tiles are larger than the earlier ones: their sizes are in the facts beside the "
                   "diagram. They hold the 64ths softmax and coder and the six-stage normaliser.", out)


def hash_sizes():
    rows = [["NC-3", "8", "256", "8 × 16 bits", "4,096 B", "64 × 78", "128 × 78", "78 × 128", "24,960"],
            ["NC-4", "9", "512", "8 × 16 bits", "8,192 B", "72 × 162", "128 × 162", "162 × 128", "53,136"],
            ["NC-5", "10", "1,024", "8 × 16 bits", "16,384 B", "80 × 384", "128 × 384", "384 × 128", "129,024"]]
    t = table(["Design point", "Key bits per head", "Slots per head", "Heads × value width", "Table storage per stream", "Key projection",
               "Value projection", "Read-out", "Ternary weights in the three matrices"], rows, row_dp=list(HASH))
    return section("Sizes at the three design points",
                   "Matrix sizes are outputs × inputs. A table holds 2 to the power of the key width in slots. Click a row to select that design point.", t)


def mem_rows(dp, prefixes):
    key = DPS[dp]["key"]
    lane = LAYOUT[key].get("lane") or {}
    sh = area_shares(dp, "lane")
    rows = []
    for t, m in LAYOUT[key]["macros"].items():
        if not t.startswith(prefixes) or t not in sh or t not in MEM:
            continue
        w, h = m["outline_um"]
        name, e, leak = MEM[t]
        rows.append([name, f"{w:g} × {h:g} µm", f"{w * h:,.0f} µm²", f"{sh[t]['pct']:.1f}%", e, leak])
    return rows, lane


# Cell types of the routed leaf macros: the custom cells and the buffer groups are named in words; stock cell families keep
# their library names.
CELL_NAME = {"TCFF_1F_QUAD_CUST": "4-bit flip-flop cell (custom)", "INV_2F_CUST": "inverter (custom)", "HB4*": "hold buffers",
             "clkbuf/clkload (CTS)": "clock-tree buffers"}


def cell_types(dp, t):
    """Cell counts of one routed leaf macro by type. The layout data itemises the main types only, so the remainder is
    shown as a row of its own and the rows add up to the total."""
    m = LAYOUT[DPS[dp]["key"]]["macros"].get(t)
    if not m or not m.get("cells_by_type"):
        return ""
    listed = m["cells_by_type"]
    rows = ""
    for k, v in listed.items():
        name = CELL_NAME[k] if k in CELL_NAME else f"<code>{esc(k)}</code>"
        rows += f'<tr><th>{name}</th><td class="n">{v:,}</td></tr>'
    other = m["cells_total"] - sum(listed.values())
    if other > 0:
        rows += f'<tr><th>Other cell types</th><td class="n">{other:,}</td></tr>'
    return ('<div class="dp-table" style="max-width:26rem"><table><thead><tr><th>Cell type in the routed netlist</th>'
            f'<th class="n">Count</th></tr></thead><tbody>{rows}<tr><th>Total</th><td class="n">{m["cells_total"]:,}</td></tr>'
            '</tbody></table></div>')


def block_layout(prefixes, memory=False):
    """Layout view of one block: the lane placement with the block's instances outlined, then its footprint."""
    def f(dp):
        key = DPS[dp]["key"]
        lane = LAYOUT[key].get("lane") or {}
        insts = lane.get("instances") or []
        types = []
        for i in insts:
            if i["type"].startswith(prefixes) and i["type"] not in types:
                types.append(i["type"])
        if not types or not lane.get("outline_um"):
            return None
        t = types[0]
        n = sum(1 for i in insts if i["type"] == t)
        name = DPS[dp]["name"]
        what_is = f"{MEM[t][0]} (outline of the earlier placement)" if t in MEM else long_name(t)
        svg = layout_svg(lane, resolve, f"{name} lane placement. Outlined: {what_is}", max_h=420, selected=t)
        what = "outline" if memory else "macro"
        out = (f'<p class="hint"><b>Where it sits</b> The {name} lane tile in its earlier placement, with the {n} {what}{"s" if n > 1 else ""} '
               'of this block edged in copper. The current routed tile is larger and holds 8T memories; its placement is not drawn. '
               'Every other block opens its own page.</p>'
               f'<div class="canvas lay">{svg}</div>{provenance(lane)}')
        if memory:
            rows, _ = mem_rows(dp, prefixes)
            if rows:
                out += table(["Outline in the earlier placement", "Size", "Area", "Share of that lane outline",
                              "Assumed energy per cycle at 0.70 V", "Assumed leakage at 0.70 V"], rows)
                if "rom" in prefixes:
                    out += ('<p class="prov"><b>Outline</b> A rectangle with an assumed size, energy and leakage, as first placed.</p>')
                else:
                    out += ('<p class="prov"><b>Earlier outline</b> A rectangle with an assumed size, energy and leakage, as first placed. '
                            'The memory has since been built as a compiled 8T macro of a different size, given in the text beside '
                            'this view.</p>')
        else:
            out += (footprint_table(dp, [t]) or "") + cell_types(dp, t)
        return out
    return f


# ================================================================ the lane
LANE = dict(
    lede="A lane is one complete compressor. It predicts each byte from the bytes before it and spends fewer bits on the bytes it predicted well.",
    plain=T(r"""
<p>A lossless compressor of this kind has two halves. A <b>predictor</b> looks at the bytes of the block that have already gone by and gives
every value the next byte could take a probability. An <b>entropy coder</b> then writes the byte that arrives using about
log<sub>2</sub>(1/p) bits, where p is the probability the predictor gave it. A predictor that knows nothing gives each of the 256 values
p = 1/256, and the byte costs 8 bits. If it gives the right value p = 1/4 the byte costs 2 bits, and at p = 0.9 it costs 0.15 bits.
The predictor is where the compression comes from.</p>
<p>The diagram follows one step from left to right. The <b>history</b> holds the last few bytes of the block. The <b>embedding</b> turns some
of them into a vector, a list of small numbers. <b>Ternary layers</b>, matrices whose entries are −1, 0 or +1, mix that vector, and a
<b>norm</b> between layers keeps every number inside a 4-bit range. The <b>output head</b> produces one score, called a logit, for each
value the next byte could take. Two side paths propose specific values. The <b>copy cache</b> recalls what followed the same few bytes
earlier in the block, and the <b>local candidates</b> are nearby bytes and simple extrapolations of them. Each proposal adds a learned
amount to the logit of the value it proposes. A <b>softmax</b> turns the logits into probabilities, and the coder turns the probability of
the actual byte into bits.</p>
[[only nc1 nc2]]<p>NC-1 and NC-2 handle two bytes per step (K = 2). Both bytes of the pair are predicted from the same context, so the
second is predicted without seeing the first. Each byte is coded as two 4-bit halves, called nibbles.</p>[[/only]]
[[only nc3 nc4 nc5]]<p>NC-3, NC-4 and NC-5 handle one byte per step (K = 1) and add two blocks that carry information across the whole
block. The <b>MinGRU state</b> is a running summary updated at every byte. <b>Hash attention</b> files what it sees in small tables and reads
it back when the same context returns.</p>[[/only]]
<p>Decompression runs the same predictor. The decoder computes the same probabilities, uses them to read the byte back from the bits, and
feeds that byte into the history, which is the dashed loop in the diagram. Every block of 4&nbsp;KB or 512&nbsp;B starts from empty state, so any
block can be decoded alone.</p>
"""),
    math=T(r"""
<p>For a block \(x_0, \dots, x_{n-1}\) the coded length is close to</p>
<div class='eqd'>\[ L = \sum_{t=0}^{n-1} -\log_2 P(x_t \mid x_0, \dots, x_{t-1}) \ \ \text{bits} \]</div>
<p>The figure of merit is bits per byte (bpb), \(L / n\), and the compression ratio is 8 divided by it.</p>
[[only nc1]]<p>Step t predicts bytes 2t and 2t + 1 from the bytes up to 2t − 1. With the distances
\(D = (1, 2, 3, 4, 6, 8, 12, 16)\):</p>
<div class='eqd'>\[ \begin{aligned}
h &= \big[\,E[x_{2t-d}]\,\big]_{d \in D} \\
u &= N_1\big(\operatorname{ReLU}^2(W_1\,A_4(N_0(h)))\big) \\
o &= W_{\text{head}}\,A_4(u)
\end{aligned} \]</div>[[/only]]
[[only nc2]]<p>Step t predicts bytes 2t and 2t + 1 from the bytes up to 2t − 1. With the distances
\(D = (1, 2, 3, 4, 6, 8, 12, 16)\):</p>
<div class='eqd'>\[ \begin{aligned}
h &= \big[\,E[x_{2t-d}]\,\big]_{d \in D} \\
u &= N_1\big(\operatorname{ReLU}^2(W_1\,A_4(N_0(h)))\big) \\
u &\leftarrow u + N_2\big(\operatorname{ReLU}^2(W_2\,A_4(u))\big) \\
o &= W_{\text{head}}\,A_4(u)
\end{aligned} \]</div>[[/only]]
[[only nc3 nc4 nc5]]<p>Step t predicts byte t from the bytes up to t − 1. With \(s_t\) the recurrent state and \(a_t\) the output of
hash attention:</p>
<div class='eqd'>\[ \begin{aligned}
x &= \textstyle\sum_{j=1}^{6} E_j[\,i_j\,] \\
x &\leftarrow x + W_o\,A_4(N(s_t)) \\
p &= N(x) \\
f &= W_2\,A_4\big(N(\operatorname{ReLU}^2(W_1\,A_4(p)))\big) \\
x &\leftarrow x + a_t + f \\
o &= W_{\text{head}}\,A_4(N(x))
\end{aligned} \]</div>[[/only]]
<p>The logit of value v is the head output plus the votes of \(C_v\), the valid candidates that propose v. A softmax gives the
probability:</p>
<div class='eqd'>\[ \begin{aligned}
z_v &= o_v + \sum_{c \in C_v} \operatorname{softplus}(g_c) \\
P(v) &= \frac{e^{z_v}}{\sum_{v'} e^{z_{v'}}}
\end{aligned} \]</div>
<p>\(E\) are embedding tables, \(W\) ternary matrices, \(A_4\) the 4-bit quantiser, \(N\) ExactNorm, \(\operatorname{ReLU}^2(y) = \max(0, y)^2\)
and \(g_c\) the gate that the head emits for candidate c. Each symbol is defined in the block it belongs to.</p>
"""),
    logic=T(r"""
[[only nc1]]<p>NC-1 carries 48 values out of the embedding, 96 out of the hidden layer and 104 out of the head. For each of the two bytes
the head gives 16 logits for the high nibble, 16 for the low nibble, 16 gates for local candidates and 4 gates for copy candidates.</p>[[/only]]
[[only nc2]]<p>NC-2 carries 96 values out of the embedding, 192 out of each hidden layer and 112 out of the head. For each of the two bytes
the head gives 16 logits for the high nibble, 16 for the low nibble, 16 gates for local candidates and 8 gates for copy candidates.</p>[[/only]]
[[only nc3]]<p>NC-3 works on a vector of 78 values. The feed-forward network widens it to 256 and narrows it back. The head gives 288 values:
256 logits, 16 gates for local candidates and 16 gates for copy candidates.</p>[[/only]]
[[only nc4]]<p>NC-4 works on a vector of 162 values. The feed-forward network widens it to 768 and narrows it back. The head gives 288 values:
256 logits, 16 gates for local candidates and 16 gates for copy candidates.</p>[[/only]]
[[only nc5]]<p>NC-5 works on a vector of 384 values. The feed-forward network widens it to 1,536 and narrows it back. The head gives 288
values: 256 logits, 16 gates for local candidates and 16 gates for copy candidates.</p>[[/only]]
<p>Every bus into a ternary matrix carries 4-bit values, 15 levels from −7 to +7. The numbers on the wires of the diagram count values, and
"4 b" marks a bus that has been through the quantiser.</p>
[[only nc1 nc2]]<p>Per stream the predictor keeps a 32-byte history and the copy tables, and nothing else carries over from one step to
the next.</p>[[/only]]
[[only nc3 nc4 nc5]]<p>Per stream the lane keeps a 32-byte history, the copy tables, the hash tables, the MinGRU state and the past inputs
of the convolution. [[go state-memory|Hash and state memory]] adds them up.</p>[[/only]]
<p>Every hardened block is pipelined: registers cut it into stages of one clock period each. A ternary matrix macro has 4 stages, ExactNorm
6, the head 4, the nibble softmax 10 and the coder 7, which is the 31-cycle depth of the routed NC-1 tile. Compression only flows forward,
so depth delays the output and nothing else. Decompression has two loops: the decoded byte returns to the history, and the coder's state
returns to the coder. The lane sizing interleaves independent streams in one lane (16 in NC-1, 6 in NC-2, 8 in NC-4 and NC-5), each with its
own tables, so that a stream's next step can start after its previous byte has left the pipeline. How a 31-stage
pipeline fits a 16-stream interleave has not been worked out, and every compression number was measured on blocks coded one after another in software.</p>
"""),
    circuit=T(r"""
<p>A lane tile is built from leaf macros hardened in a 7&nbsp;nm predictive process kit (ASAP7): ternary matrix-vector macros and head
macros generated from the trained weights, ExactNorm, the nibble softmax and the coder, with compiled 8T memories for the tables. All
five lane tiles are placed and routed with no design-rule violations. No silicon exists.</p>
[[only nc1]]<p>The NC-1 tile is 324.0 × 207.4&nbsp;µm (0.0672&nbsp;mm²) and has a clock gate for the whole lane. It holds 12 leaf
macros with 98,607 cells, a 24&nbsp;KB copy memory and a ROM. The tile as first routed was 324 × 198.72&nbsp;µm with memory outlines,
and the Layout tab draws that earlier placement.</p>[[/only]]
[[only nc2]]<p>The NC-2 tile is 324.0 × 570.2&nbsp;µm (0.1848&nbsp;mm²). It has no lane clock gate; a gated NC-2 lane was not built.
The tile as first routed was 324 × 501.12&nbsp;µm with memory outlines, and the Layout tab draws that earlier placement.</p>[[/only]]
[[only nc3]]<p>The NC-3 tile is 324.0 × 898.6&nbsp;µm (0.2911&nbsp;mm²) and has a clock gate for the whole lane. A tile of four
lanes is also built, 337.0 × 3,637.4&nbsp;µm (1.2257&nbsp;mm²). The tile as first routed was 324 × 561.6&nbsp;µm with a memory
outline, and the Layout tab draws that earlier placement.</p>[[/only]]
[[only nc4]]<p>The NC-4 lane is 340.4 × 2,963.5&nbsp;µm (1.0088&nbsp;mm²) and has a clock gate for the whole lane. Its matrices are
laid out as [[go matvec-tile|12-macro matrix tiles]]. A tile of two lanes is also built, 708.1 × 2,989.4&nbsp;µm (2.1168&nbsp;mm²).
The lane as first routed was 340.416 × 2,229.12&nbsp;µm, and the Layout tab draws that earlier placement.</p>[[/only]]
[[only nc5]]<p>The NC-5 lane is 708.1 × 3,628.8&nbsp;µm (2.5695&nbsp;mm²) and has a clock gate for the whole lane. Its matrices are
laid out as [[go matvec-stack|48-macro matrix stacks]]. It is 2.06 times as wide as one pseudo-channel (343.872&nbsp;µm), and no
multi-lane tile or bank was built for it. The Layout tab draws an earlier placement of 701.568 × 3,456&nbsp;µm, which was not routed.</p>[[/only]]
<p>Every chip runs from one fixed supply and one synchronous clock. No loop adjusts the supply, and no on-chip monitor sets the clock.
The lane clock is fixed by a yield model so that 99.95% of chips meet timing: [[f lane.clock.{dp}.{v}]] for this design point at the
selected supply. The model covers chip-to-chip variation at 3.29σ and the variation between rows inside the matrix macros at 2.0σ. A row
slower than that is to be found by a [[go variation|boot-time self-test]] and clamped to zero. The softmax, the coder and the other logic
that cannot be clamped are timed at 4.8σ. The supplies are static operating points. At a lower supply a lane is slower and more lanes
are needed for the same throughput. 0.45&nbsp;V was not evaluated under the fixed clock.</p>
[[only nc1]]<p>At 0.70&nbsp;V the NC-1 clock is limited by the matrix rows. At 0.55 and 0.50&nbsp;V it is limited by the softmax macro
at 4.8σ.</p>[[/only]]
<p>This clock is modelled, and three things it assumes are not in the routed lanes. The clamp exists as one pilot macro. The lane
clocks at 0.70&nbsp;V (1.427 to 1.745&nbsp;GHz over the five design points) need the [[go exactnorm|re-pipelined normaliser]], which
reaches 1.962&nbsp;GHz at 4.8σ; the six-stage normaliser in the routed lanes reaches 1.408&nbsp;GHz. The compression figures quoted
for the design need the [[go entropy-coder|1024ths coder]]; the routed lanes hold the 64ths coder. The timing simulations of the
routed lanes ran below the modelled clock.</p>
<p>The roll-up to 1&nbsp;TB/s uses a lane area of [[f lane.rollup_area.{dp}]]. For NC-3, NC-4 and NC-5 the routed tiles are 11% to
29% larger than the roll-up assumes, and the difference is not reconciled.</p>
[[only nc1]]<p>Two kinds of power figure exist for this lane. On the routed lane with the clock gate, simulation with back-annotated
delays at 0.50&nbsp;V and 0.342&nbsp;GHz gives 32.0&nbsp;pJ per cycle and 11.51&nbsp;mW while the lane runs, and 0.551&nbsp;mW with its
clock gated, 95.2% less. An earlier figure is a sum over the first NC-1 macros, each simulated alone: 63.3&nbsp;pJ per cycle at
0.70&nbsp;V and 2.00&nbsp;GHz with input vectors derived from six CPU-memory workloads, which is 3.96&nbsp;pJ per bit and
126.7&nbsp;mW, and 30.4&nbsp;pJ per cycle at 0.50&nbsp;V and 0.595&nbsp;GHz. The clock networks inside the 12 macros took 38.8% of
that sum at 0.70&nbsp;V. Its clocks are those of the earlier roll-up, and it leaves out the logic that the codec needs and the tile
lacks: the history register, the candidate logic, the copy hash, tag compare and vote adders, and the hi→lo addition.</p>[[/only]]
[[only nc2]]<p>No power figure from a routed NC-2 lane exists. Its energy in the roll-up is scaled from activity replays on a sample
of its macros.</p>[[/only]]
[[only nc3 nc4 nc5]]<p>On the routed lane, simulation with back-annotated delays at 0.50&nbsp;V and 0.342&nbsp;GHz gives
[[f lane.p050.{dp}]]. The energy in the roll-up is scaled from activity replays on a sample of two to four of this design point's
macros.</p>[[/only]]
"""),
    notes=T(r"""
<p>[[meas]] <b>Compression.</b> The reference bits-per-byte figures come from the trained network evaluated in software, with
floating-point tables and a software binary arithmetic coder. A second evaluation is bit-exact to the hardware arithmetic: integer
tables, the integer softmax and the range-ANS coder with probabilities in 64ths, 256ths or 1024ths. It encoded and decoded 27,658,998
blocks (25.18&nbsp;GB) with no mismatch. The [[go entropy-coder|coder page]] gives the cost of each coder. Both evaluations are
software. The routed lanes hold the 64ths coder.</p>
<p>[[model]] <b>How the routed lane relates to the codec.</b> A lane tile is an integration tile. The macros and memories are placed,
clocked and wired so that placement, routing, extraction and timing simulation have a connected design. The logic that joins them
into the codec is not laid out: the history register, the candidate logic, the copy hash, tag compare and vote adders and the hi→lo
addition. The table under the diagram lists, block by block, what was trained, what was first placed and what the tile holds now.</p>
[[only nc1]]<p>The NC-1 macros carry the weights of the model trained on the GPU-memory corpus: the 96 × 48 hidden layer and both
halves of the 104-row head. The model behind the CPU-memory results has the same shape and different weights, and no macro was
generated from it. The tile as first routed carried the weights of a model trained on the general file corpus and only the first
half of the head.</p>[[/only]]
[[only nc2 nc3 nc4 nc5]]<p>The current tile holds macros generated from this design point's GPU-corpus weights. The model behind the
CPU-memory results has the same shape and different weights, and no macro was generated from it. The tile as first routed reused one
NC-1 macro as a stand-in, with room for [[f lane.cap.{dp}]] of the [[f lane.params.{dp}]] trained weights.</p>[[/only]]
<p>Across the five design points 587 weight-carrying macros were built. Gate-level simulation of the routed macros matched the
weight files directly in 27 of 27 checks on NC-1 to NC-3 and in 42 of 42 checks on six NC-5 matrix tiles.</p>
<p>[[meas]] <b>Timing simulation.</b> All runs use routed netlists with delays back-annotated from extraction.</p>
[[only nc1]]<p>An encode-then-decode round trip was simulated for NC-1. Six 512&nbsp;B pages went through the 12 routed macros, the
8T copy memory and a ROM model, and every one of the 24,576 bits came back at 0.70&nbsp;V and 1.00&nbsp;GHz. The decoder had no
access to the original page. One page also passed at 0.50&nbsp;V and 0.342&nbsp;GHz, at the fast corner and with clock and input
noise. The simulation fails at 2.80&nbsp;GHz. The logic that joins the macros in this simulation is test-bench RTL, and the coder is
the 64ths one.</p>[[/only]]
<p>The routed lane tile of this design point passes at [[f lane.sim.{dp}]]. These runs start from unknown register values, check
that no timing check fires and compare the outputs across corners. They do not compare the outputs with a reference model.</p>
[[only nc4 nc5]]<p>For this design point the outputs do not agree across corners. The clock skew measured inside the built lane is
641.4&nbsp;ps for NC-4 and 1,848.9&nbsp;ps for NC-5. The NC-5 figure is longer than the 698&nbsp;ps period of its modelled
1.432&nbsp;GHz clock.</p>[[/only]]
<p>[[none]] No lane was simulated at its modelled clock, and no lane, bank or chip was built with the 1024ths coder, the
re-pipelined normaliser or the clamp. Those four blocks were simulated alone: the re-pipelined macros and the clamp pilot pass at
2.40&nbsp;GHz at 0.70&nbsp;V and 1.00&nbsp;GHz at 0.50&nbsp;V, and the 1024ths macros at 2.40&nbsp;GHz and 1.15 to 1.20&nbsp;GHz.</p>
[[only nc1]]<p>[[meas]] <b>Other checks on the NC-1 lane.</b> The routed netlist is formally equivalent to its RTL. Static timing of
the lane gives 3.958, 3.455 and 3.083&nbsp;GHz at the typical 0.70&nbsp;V, slow 0.63&nbsp;V and slow 0.50&nbsp;V corners. The
lane's top level passes layout-versus-schematic (481 instances), and its supply drop is 3.60% at 0.70&nbsp;V and 2.17% at
0.50&nbsp;V. An antenna check leaves 2,171 nets above the ratio limit, down from 2,252, so it is not clean.</p>[[/only]]
[[only nc3]]<p>[[meas]] <b>Other checks on the NC-3 lane.</b> The routed netlist is formally equivalent to its RTL. Static timing of
the lane gives 1.056, 0.967 and 0.753&nbsp;GHz at the typical 0.70&nbsp;V, slow 0.63&nbsp;V and slow 0.50&nbsp;V corners. The
first is below the 1.511&nbsp;GHz of the modelled lane clock, and the two were not reconciled. The lane's top level passes
layout-versus-schematic (2,649 instances), and its supply drop is 3.83% at 0.70&nbsp;V and 2.26% at 0.50&nbsp;V. An antenna check
leaves 7,997 nets above the ratio limit, down from 8,793, so it is not clean.</p>[[/only]]
[[only nc2 nc4 nc5]]<p>[[none]] No formal equivalence, layout-versus-schematic, antenna or voltage-drop result is reported for this
lane.</p>[[/only]]
<p><b>The annotations.</b> [[meas]] Area is the summed placement footprint of a block's instances divided by the lane outline, in
the earlier placement that the Layout tab draws, and "Channels, glue" is the remainder. It does not change with voltage. The
current tiles are larger and hold 8T memories, and their shares were not extracted.
[[meas]] Power is a share of the earlier NC-1 sum at 0.70&nbsp;V and 2.00&nbsp;GHz or at 0.50&nbsp;V and 0.595&nbsp;GHz, and exists
nowhere else. That sum adds 12 macro energies, an assumed constant for the memories (8.0%) and a wire term computed from extracted
capacitance (4.8%). Each macro energy comes from simulating a first NC-1 macro alone for 80 clock cycles. The vectors were computed
in software from the general-corpus weights on 32 bytes from each of six CPU-memory workloads, and that computation approximates
the trained network. [[model]] Latency is a block's pipeline stage count divided by the modelled lane clock of this design point at
the selected voltage, for one instance. On the matrix tiles of NC-4 and NC-5 it is for one macro inside the tile. The memories
carry no latency here.</p>
<p>[[model]] <b>Depth and decode time.</b> The NC-1 tile is 31 cycles deep. With the re-pipelined normaliser and the 1024ths softmax
and coder it would be 34 (4 + 7 + 4 + 11 + 8). The system model assumes 36, 55, 38, 38 and 40 cycles for NC-1 to NC-5. The decode
times in the table add the block's steps to that assumed depth and divide by the modelled lane clock; they leave out the controller
and the memory access. None of these is a measured end-to-end latency.</p>
<p>[[model]] <b>Power at 1&nbsp;TB/s.</b> The chip-level figure in the table is a roll-up at 7&nbsp;nm with all lanes active on
GPU data, at 90&nbsp;°C: lane power from activity replays on a sample of macros, scaled by macro counts, with wiring taken from
older bank and chip layouts. It includes the controllers.</p>
"""),
    facts=[("Bytes predicted per step", "lane.k.{dp}"),
           ("Ternary weights in the trained network", "lane.params.{dp}"),
           ("Routed lane tile", "lane.outline.{dp}", "7 nm predictive kit; no silicon"),
           ("Lane area used by the roll-up", "lane.rollup_area.{dp}", "roll-up chip area less the controllers, divided by the lane count"),
           ("In the tile as first routed", "lane.placed.{dp}", "the current tile holds macros with this design point's own weights and compiled 8T memories"),
           ("Weight capacity of the macros as first routed", "lane.cap.{dp}", "share of the trained weight count"),
           ("Streams interleaved per lane", "lane.streams.{dp}", "assumption of the lane sizing"),
           ("Pipeline depth of the tile as first routed", "lane.depth.{dp}"),
           ("Pipeline depth assumed by the system model", "lane.depth_model.{dp}"),
           ("Lane clock", "lane.clock.{dp}.{v}", "modelled: fixed supply, one synchronous clock, 99.95% of chips, slow matrix rows clamped at boot"),
           ("Timing simulation of the routed lane passes at", "lane.sim.{dp}", "below the modelled lane clock"),
           ("Lanes per pseudo-channel", "lane.lanes.{dp}.{v}", "modelled; no bank was built with these counts, and the routed NC-1 bank holds 8"),
           ("Decode time, 512 B block", "lane.d512.{dp}.{v}", "model; codec only; cycles ÷ the modelled lane clock"),
           ("Decode time, 4 KB block in one lane", "lane.d4k.{dp}.{v}", "model; codec only; cycles ÷ the modelled lane clock"),
           ("Routed lane at 0.50 V and 0.342 GHz", "lane.p050.{dp}", "simulated on the routed netlist; includes leakage"),
           ("Lane energy, earlier stimulus sum", "lane.e_meas.{dp}.{v}", "sum of 12 separate simulations of the first NC-1 macros (80 cycles each) with assumed memory and wire terms; 0.70 V and 0.50 V only"),
           ("Chip power at 1 TB/s, 7 nm", "lane.w_model.{dp}.{v}", "modelled roll-up; all lanes active; GPU data; includes the controllers"),
           ("Chip energy at 1 TB/s, 7 nm", "lane.e_model.{dp}.{v}", "the same roll-up, per bit")],
)

# ================================================================ embedding
EMBEDDING = dict(
    lede="The embedding turns a few recent bytes into the list of numbers that the layers work on.",
    plain=T(r"""
<p>A byte value is a label. Byte 0x41 is not twice byte 0x20 in any sense that helps prediction, so the network does no arithmetic on
byte values directly. It keeps a table with one row for each byte value, and each row is a short list of numbers set during training.
Replacing a byte by its row is called embedding it. In hardware it is one read of a read-only memory.</p>
[[only nc1 nc2]]<p>NC-1 and NC-2 look up eight bytes in the same table: the bytes 1, 2, 3, 4, 6, 8, 12 and 16 positions before the pair
being predicted. Each look-up returns [[f embedding.dnb.{dp}]] numbers, and the eight rows are placed end to end to form a vector of
[[f embedding.n.{dp}]] numbers. A position that falls before the start of the block reads a reserved row.</p>
<p><b>Example.</b> At the step that predicts bytes 40 and 41 of a block, the eight look-ups use bytes 39, 38, 37, 36, 34, 32, 28 and 24.</p>[[/only]]
[[only nc3 nc4 nc5]]<p>NC-3, NC-4 and NC-5 make six look-ups in six tables and add the six rows element by element. The first table is
indexed by the previous byte. The second and third are indexed by a hash of the last two and of the last three bytes, folded into 512 rows,
so that frequent pairs and triples get rows of their own; pairs that hash alike share a row. The last three are indexed by the difference
between the bytes 2 and 4, 4 and 8, and 8 and 16 positions back. A constant difference at a fixed spacing is what counters and arrays of
equally spaced records look like in memory.</p>
<p><b>Example.</b> With the last two bytes b1 = 0x10 and b2 = 0x20, the pair index is (131 × 16 + 17 × 32) mod 512 = 80. If the bytes 2 and
4 positions back are 0x38 and 0x30, the first difference index is 0x08.</p>[[/only]]
"""),
    math=T(r"""
[[only nc1 nc2]]<p>With one table \(E\) of 257 rows:</p>
<div class='eqd'>\[ h_t = \big[\,E[x_{2t-d}]\,\big]_{d \,\in\, (1,2,3,4,6,8,12,16)} \]</div>
<p>Each row has 6 values in NC-1 and 12 in NC-2, so \(h_t\) has 48 or 96. Row 256 is read when \(2t - d &lt; 0\). ExactNorm follows.</p>[[/only]]
[[only nc3 nc4 nc5]]<p>With \(b_k = x_{t-k}\), the byte k positions back:</p>
<div class='eqd'>\[ \begin{aligned}
i_1 &= b_1 \\
i_2 &= (131\,b_1 + 17\,b_2) \bmod 512 \\
i_3 &= (37\,b_1 \oplus 13\,b_2 \oplus 3\,b_3) \bmod 512 \\
i_4 &= (b_2 - b_4) \bmod 256 \\
i_5 &= (b_4 - b_8) \bmod 256 \\
i_6 &= (b_8 - b_{16}) \bmod 256 \\
x_t &= \textstyle\sum_{j=1}^{6} E_j[\,i_j\,]
\end{aligned} \]</div>
<p>\(\oplus\) is bitwise exclusive-or. Tables 1, 4, 5 and 6 have 257 rows and tables 2 and 3 have 513. The last row of each answers a tap
that falls before the start of the block.</p>[[/only]]
"""),
    logic=T(r"""
[[only nc1 nc2]]<p>One table of 257 rows × [[f embedding.dnb.{dp}]] values, read eight times per step. The eight addresses are bytes taken straight from
the history, so there is no index arithmetic. Together with the two hi→lo tables of the output stage (2 × 256 rows × 16 values) the lane's
ROM holds [[f embedding.romvals.{dp}]] values. At 4 bits per value that is [[f embedding.romkb.{dp}]], the size of the ROM outline in the
lane.</p>[[/only]]
[[only nc3 nc4 nc5]]<p>Six tables with 2,054 rows in all and [[f embedding.vals.{dp}]] values. The index arithmetic is small.
Multiplying by the constants 131, 17, 37, 13 and 3 reduces to shifts and adds, the exclusive-or is one gate per bit, the three differences
are 8-bit subtractors, and "mod 512" or "mod 256" keeps the low 9 or 8 bits. Adding the six rows takes five additions per element.</p>[[/only]]
"""),
    circuit=T(r"""
<p>The ROM in the lane tile is an outline with an assumed read energy: 0.8&nbsp;pJ per cycle at 0.70&nbsp;V for the NC-1
outline and 4.8&nbsp;pJ for the NC-5 outline. The assumed density, 0.015 to 0.024&nbsp;µm² per bit, is in
line with the via-programmed ROM that was hardened for an earlier chip (0.0196&nbsp;µm² per bit). In the timing simulations the ROM is
a behavioural model with a read delay. The lane's other memories were rebuilt as compiled 8T macros; no layout check of a lane ROM
is reported.</p>
"""),
    notes=T(r"""
<p>[[meas]] The tables are 32-bit floating point in training and in the reference evaluation. The bit-exact evaluation of the
hardware arithmetic uses integer tables: 4 bits per value for NC-1 and NC-2, 8 bits for NC-3, NC-4 and NC-5. With the same
arithmetic coder, 4-bit tables cost 0.016 to 0.038 bits per byte on 512&nbsp;B blocks of the CPU corpus and 0.011 to 0.022 on the
GPU corpus (workloads seen in training). 8-bit tables cost at most 0.0005. [[model]] The ROM sizes assume 4 bits per value.</p>
[[only nc1 nc2]]<p>The ROM outline of this design point matches the table sizes at 4 bits per value.</p>[[/only]]
[[only nc3 nc4 nc5]]<p>[[none]] At 4 bits per value the six tables of NC-3, NC-4 and NC-5 would need 80,106, 166,374 and 394,368 bytes,
and the evaluation used 8 bits per value. The ROM outlines in the lanes are 12, 18 and 48&nbsp;KB. How the hashed pair, triple and
difference tables would be realised in hardware is not specified, and the gap is unexplained.</p>[[/only]]
"""),
    facts=[("Context bytes read", "embedding.taps.{dp}"), ("Tables", "embedding.tables.{dp}"), ("Vector produced", "embedding.out.{dp}"),
           ("Table values", "embedding.vals.{dp}", "floating point in the reference evaluation"),
           ("Size at 4 bits per value", "embedding.b4.{dp}"),
           ("ROM outline in the lane", "embedding.rom.{dp}", "outline of the earlier placement, with an assumed energy")],
)

# ================================================================ causal convolution
CONV = dict(
    lede="The causal convolution gives each channel a short memory of its own recent values.",
    plain=T(r"""
<p>The embedding describes the last few bytes at one position. A convolution along time lets each of the numbers in the vector, called
channels, also depend on what that same channel held at earlier steps. Its output is a weighted sum of the channel's current value and its
values at the steps before. "Causal" means the sum uses the present and the past only, which a decoder needs because later bytes do not
exist yet.</p>
<p>The channels are split in three groups with windows of 4, 8 and 16 steps, so some channels follow fast changes and others average over
a longer stretch. Each channel has its own weights, and channels are not mixed here. The result passes through SiLU, a smooth function that
leaves large positive values almost unchanged and pushes negative values toward zero.</p>
<p><b>Example</b>, with weights chosen for illustration. A channel with a 4-step window and weights 0.5, 0.25, 0.125 and 0.125 holds the
values 2, 0, 4 and −8 at steps t, t − 1, t − 2 and t − 3. The sum is 1 + 0 + 0.5 − 1 = 0.5, and SiLU(0.5) = 0.31.</p>
"""),
    math=T(r"""
<div class='eqd'>\[ y_c[t] = \beta_c + \sum_{j=0}^{k_c - 1} w_{c,j}\; u_c[t-j] \qquad k_c \in \{4, 8, 16\} \]</div>
<div class='eqd'>\[ hc_c[t] = \operatorname{SiLU}(y_c[t]) = \frac{y_c[t]}{1 + e^{-y_c[t]}} \]</div>
<p>\(u\) is the embedding after ExactNorm, c runs over the channels, and inputs from before the start of the block are zero. The window
\(k_c\) is 4 for the first third of the channels, 8 for the second third and 16 for the last.</p>
"""),
    logic=T(r"""
<p>The block stores each channel's past inputs, 3, 7 or 15 values depending on its group: [[f causal-conv.stored.{dp}]] per stream. It has
[[f causal-conv.weights.{dp}]] weights. They are floating-point numbers in the trained model and are not counted among the ternary
parameters. One step costs one multiplication per weight.</p>
"""),
    circuit=T(r"""
<p>No macro was hardened for the convolution or for SiLU, and the lane tiles do not contain them. How the weights
would be quantised and which circuit would evaluate them is not specified. The past inputs are part of the per-stream state: the state outline of NC-4 sets
aside 16&nbsp;KB for the convolution and MinGRU state of 8 streams, and that of NC-5 sets aside 48&nbsp;KB.</p>
"""),
    notes=T(r"""
<p>[[meas]] The block is evaluated in software as trained, in floating point, and every compression number of NC-3, NC-4 and NC-5 includes
it. [[none]] No hardware form of it exists.</p>
<p>The reason for a recurrent stage ahead of hash attention comes from an early sweep on a predecessor network of about 6.7&nbsp;million
weights (1,200 training steps, 4&nbsp;KB blocks). A single stage whose hash keys saw one byte reached 2.997 bits per byte. With a
convolution and a MinGRU first, so that the keys depend on context, the same budget reached 2.449. The figures are means over four held-out files (source code, a high-resolution image, prose and a database) from single short
runs. They are not comparable with the 29-file benchmark or with the memory-page corpora.</p>
"""),
    facts=[("Channels per window (4, 8 and 16 steps)", "causal-conv.groups.{dp}"), ("Weights", "causal-conv.weights.{dp}", "floating point; not ternary"),
           ("Past inputs stored per stream", "causal-conv.stored.{dp}"), ("Hardened macro", "causal-conv.macro.{dp}")],
)

# ================================================================ MinGRU
MINGRU = dict(
    lede="The MinGRU keeps one running number per channel and moves it part of the way toward a new value at every byte.",
    plain=T(r"""
<p>A recurrent state is a memory that the network updates at every step. It can carry something learned early in a block, such as what
kind of data the block holds, to every later byte. The simplest update is a running blend: new state = (1 − z) × old state + z × candidate.
With z near 0 the channel keeps what it had. With z near 1 it takes the new value.</p>
<p>In a MinGRU the share z and the candidate are both computed from the current input alone, each by one ternary matrix. A standard gated
recurrent unit also feeds the old state into those two computations, which puts matrix multiplications inside the feedback loop. Here the
loop holds one multiply and one add per channel, and the matrices sit outside it where they can be pipelined.</p>
<p><b>Example.</b> A channel holds 2.0, the candidate is 6.0 and z = 0.25. The new state is 0.75 × 2.0 + 0.25 × 6.0 = 3.0. With z = 1/512
the same step moves the state by 0.2% of the gap, so that channel remembers for hundreds of bytes. Training starts the channels with
horizons spread from 1.5 to 512 bytes.</p>
"""),
    math=T(r"""
<div class='eqd'>\[ \begin{aligned}
k_t &= W_k\,A_4(hc_t) + b_k \\
v_t &= W_v\,A_4(hc_t) \\
z_t &= \sigma(k_t) \\
c_t &= \operatorname{softplus}(v_t) + 10^{-4} \\
s_t &= (1 - z_t)\odot s_{t-1} + z_t \odot c_t \\
x_t &\leftarrow x_t + W_o\,A_4\big(N(s_t)\big)
\end{aligned} \]</div>
<p>The state starts at zero in every block. \(\sigma(a) = 1/(1 + e^{-a})\), \(\operatorname{softplus}(a) = \ln(1 + e^{a})\) and \(\odot\)
multiplies element by element. \(hc\) is the output of the convolution, \(A_4\) the 4-bit quantiser and \(N\) ExactNorm. The bias \(b_k\)
starts each channel at z = 1/horizon, with the horizons spaced logarithmically from 1.5 to 512 steps.</p>
"""),
    logic=T(r"""
<p>Three ternary matrices, [[f mingru.mats.{dp}]]. The state is [[f mingru.state.{dp}]] per stream and is cleared at the start of every
block. The sigmoid and the softplus are functions of one number each. No hardware form was designed for them, for the blend
or for the number format of the state.</p>
"""),
    circuit=T(r"""
<p>The three matrices would map onto [[go ternary-matvec|ternary matrix-vector macros]]. The current lanes hold macros generated from every matrix of
the GPU-corpus model, these three among them. No macro implements the blend, and no MinGRU was simulated at gate level as a block. The
state belongs to the state memory described under [[go state-memory|hash and state memory]].</p>
"""),
    notes=T(r"""
<p>[[meas]] The block is evaluated in software as trained. [[none]] No hardware form of the blend exists.</p>
<p>In the early sweep that fixed the block order (a predecessor of about 6.7&nbsp;million weights, 1,200 training steps, 4&nbsp;KB blocks),
one layer built as a recurrent stage followed by hash attention and a feed-forward network in parallel reached 2.449 bits per byte. Two
purely parallel layers of the same total size reached 2.494. The figures are means over four held-out files (source code, a high-resolution image, prose and a database) from single short
runs. They are not comparable with the 29-file benchmark or with the memory-page corpora.</p>
"""),
    facts=[("State per stream", "mingru.state.{dp}"), ("Ternary matrices", "mingru.mats.{dp}"),
           ("Forgetting horizons at the start of training", "mingru.horizon.{dp}"), ("Hardened macro", "mingru.macro.{dp}")],
)

# ================================================================ hash attention
HASHATT = dict(
    lede="Hash attention lets the network recall what followed the last time it was in the same situation, for one memory write and one "
         "memory read per head.",
    plain=T(r"""
<p>Attention is the mechanism that lets a network look back over earlier positions and pull forward what was stored at the ones that
resemble the present. In its usual form, softmax attention, every position stores a key and a value. At step t the network forms a query,
scores it against the key of every earlier position, and returns an average of their values weighted by the scores. The work and the
storage grow with the position, and the last byte of a 4&nbsp;KB block needs 4,095 comparisons per head. A codec that must finish a byte in a
fixed number of clock cycles cannot scan.</p>
<p>Hash attention replaces the scan by an address. The network multiplies its vector by a ternary matrix and keeps only the signs of the
results. Eight sign bits (9 in NC-4, 10 in NC-5) form a <b>key</b>, and the key is used directly as the address of one slot in a small
table. Two positions whose vectors give the same sign pattern are treated as the same situation.</p>
<p>What the slot holds is the value of the step after. At step t the head writes the <b>value</b> computed at step t into the slot
addressed by the key of step t − 1, and then reads the slot addressed by the key of step t. A slot therefore holds what came right after
the most recent occurrence of its key, and when that key occurs again the read returns it. A slot that has not been written in this block
returns zeros.</p>
<p>The key is <b>tied</b>: one projection gives both the address read now and, one step later, the address written. This removes a
matrix, and the write address is always the address that was read one step earlier, so the memory needs one read port and one write port
and the write address is known a step ahead.</p>
<p><b>Example</b>, the trace under the diagram: one head, a toy table of 8 slots, keys 5, 2, 7, 5, 2 at steps 0 to 4. Step 1 writes its
value v1 into slot 5, the key of step 0. Step 2 writes v2 into slot 2. Step 3 writes v3 into slot 7 and reads slot 5, which returns v1, the
value that followed key 5 the last time. Step 4 overwrites slot 5 with v4 and reads slot 2, which returns v2.</p>
<p>Eight heads do this side by side with eight projections and eight tables, so each position is filed under eight addresses. The eight
16-bit values that are read, each bit standing for +1 or −1, are scaled, joined into 128 numbers and projected back to the vector width by
a ternary matrix.</p>
"""),
    math=T(r"""
<p>With \(p_t\) the vector after ExactNorm, 8 heads and a key of \(b\) bits per head:</p>
<div class='eqd'>\[ \begin{aligned}
q_t &= W_q\,A_4(p_t) + b_q \\
\text{key}_t^{(h)} &= \operatorname{signbits}\big(q_t^{(h)}\big) \\
\text{val}_t &= \operatorname{sign}\big(W_v\,A_4(p_t)\big)
\end{aligned} \]</div>
<p>\(q_t\) has 8 × b entries, and the b signs that belong to head h, read as a binary number, are its key, between 0 and
\(2^b - 1\). \(\text{val}_t\) has 8 × 16 entries, each +1 or −1. Then, for each head h, in this order:</p>
<div class='eqd'>\[ \begin{aligned}
&\text{write} & T^{(h)}\big[\text{key}_{t-1}^{(h)}\big] &\leftarrow \text{val}_t^{(h)} \\
&\text{read} & r_t^{(h)} &= T^{(h)}\big[\text{key}_t^{(h)}\big]
\end{aligned} \]</div>
<p>The write is skipped at t = 0, and a slot that was never written reads as zeros. The read follows the write, so the most recent write
to a slot wins. The eight values are scaled, joined and projected:</p>
<div class='eqd'>\[ a_t = W_o\,A_4\big(\big[\alpha_1 r_t^{(1)}, \dots, \alpha_8 r_t^{(8)}\big]\big) \]</div>
<p>\(\alpha_h\) is a learned scale per head, started at 0.35, and \(a_t\), a vector as wide as \(p_t\), is added to the vector.</p>
<p>Softmax attention computes instead</p>
<div class='eqd'>\[ r_t = \sum_{s &lt; t} \frac{e^{\,q_t \cdot k_s / \tau}}{\sum_{s' &lt; t} e^{\,q_t \cdot k_{s'} / \tau}}\; v_s \]</div>
<p>which reads every earlier position. A table look-up has no gradient, so training begins with a soft version of this sum over the earlier
positions, scored by \((q_t \cdot k_s + 1.20\, s/(L-1))/\tau\) with a bonus for recent positions and an extra "nothing found" option, and
switches to picking the single best position after 55% of the steps. Evaluation always uses the table.</p>
"""),
    logic=T(r"""
<p>For the selected design point each of the 8 heads has a table of [[f hash-attention.slots.{dp}]] slots of 16 bits, addressed by a key of
[[f hash-attention.kb.{dp}]]. One stream needs [[f hash-attention.bytes.{dp}]], cleared at the start of every block.</p>
<ol class="steps">
<li>The key projection gives 8 × b numbers. The sign of each is its top bit, so forming a key costs no logic beyond the matrix.</li>
<li>A register holds the key of the previous step. It is the write address.</li>
<li>Write the 16 sign bits of this step's value at that address.</li>
<li>Read the slot at this step's key. If the two addresses are equal the read must return the value just written.</li>
<li>Scale the eight values, quantise to 4 bits and apply the read-out matrix.</li>
</ol>
<p>One step costs 8 writes and 8 reads, wherever the byte sits in the block. Steps 3 and 4 touch different addresses in the same step,
which is why the table wants separate write and read ports.</p>
"""),
    circuit=T(r"""
<p>The three matrices would map onto [[go ternary-matvec|ternary matrix-vector macros]]. The table is a small memory with one write port
and one read port per head, which is what an [[go cell-sram8t|8T SRAM cell]] provides. A bank of eight such tables was hardened
for an earlier language-model chip (8 × 4,096 slots × 16 bits, 318.8 × 349.9&nbsp;µm, 529&nbsp;ps access at 0.70&nbsp;V, 1.46&nbsp;pJ per
read and 1.00&nbsp;pJ per write). Giving each head its own address cost 0.27% more area than sharing one address port in turn, and takes
1 cycle where sharing takes 8.</p>
<p>In the lanes of this codec the tables sit in a compiled 8T memory macro, described under [[go state-memory|hash and state memory]].
The current NC-3, NC-4 and NC-5 lanes also hold a hash-table control macro of 5,798, 8,511 and 11,664 cells. Alone, it passes timing
simulation at 2.00&nbsp;GHz at 0.70&nbsp;V and at 0.595&nbsp;GHz at 0.50&nbsp;V. How much of the addressing and read-out path it
covers is not documented here.</p>
"""),
    notes=T(r"""
<p>[[meas]] Every reported number uses the exact table: integer addresses from the sign bits, one table per head, cleared per block. The
collisions and overwrites of a table this small are therefore inside the measured compression.</p>
<p>[[meas]] Tying the keys was tested in an early sweep on a predecessor network of about 6.7&nbsp;million weights (1,500 training steps,
4&nbsp;KB blocks, 512 slots per head). It improved 2.2434 to 2.2207 bits per byte, raised the number of slots in use from 371.8 to 410.1 of
512, and removed one projection matrix. The figures are means over four held-out files (source code, a high-resolution image, prose and a database) from single short
runs. They are not comparable with the 29-file benchmark or with the memory-page corpora.</p>
<p>[[model]] The memory that holds the tables in the lanes is sized by assumption. For NC-5 it sets aside 64&nbsp;KB for hash tables, which
corresponds to 9-bit keys for 8 streams; the trained model uses 10-bit keys and would need 128&nbsp;KB. [[none]] No simulation at gate
level writes and reads a hash table as the codec would and compares the result with the software model.</p>
"""),
    facts=[("Heads", "hash-attention.heads.{dp}"), ("Key width per head", "hash-attention.kb.{dp}"), ("Slots per head", "hash-attention.slots.{dp}"),
           ("Value stored in a slot", "hash-attention.val.{dp}"), ("Table storage per stream", "hash-attention.bytes.{dp}"),
           ("Key projection", "hash-attention.q.{dp}", "ternary, outputs × inputs, plus a bias"),
           ("Value projection", "hash-attention.v.{dp}", "ternary"), ("Read-out", "hash-attention.o.{dp}", "ternary"),
           ("Memory accesses per byte", "hash-attention.acc.{dp}")],
)

# ================================================================ hash and state memory
STATEMEM = dict(
    lede="Everything a stream has to remember between bytes: the hash tables, the copy tables, the recurrent state and a short history.",
    plain=T(r"""
<p>A lane holds state for each stream it is coding. Part of it is tables that are written and read by address: the hash tables of
[[go hash-attention|hash attention]] and the copy tables of [[go direct-copy|direct copy]]. Part of it is plain registers: the MinGRU
state, the past inputs of the convolution and the last 32 bytes. All of it is cleared at the start of every block.</p>
<p>The hash table is the unusual one. In every step each head writes one slot and reads another, so the memory needs a write port and a
separate read port. An ordinary 6T SRAM cell has one port for both. An 8T cell adds two transistors that form a read port of its own.
All lane memories are now built from an [[go cell-sram8t|8T cell]], which also keeps its read and write margins at 0.50&nbsp;V where
the 6T cell does not.</p>
<p><b>Example</b> for NC-3. One stream keeps 8 heads × 256 slots × 16 bits = 4,096 bytes of hash tables and 4 tables × 256 sets × 4 ways ×
17 bits = 8,704 bytes of copy tables, together 12.5&nbsp;KB, plus 78 state values, 650 past inputs and 32 bytes of history.</p>
"""),
    math=T(r"""
<p>With key width \(b\), 8 heads and 16-bit values, the hash tables of one stream take</p>
<div class='eqd'>\[ 8 \times 2^{b} \times 16 \ \text{bits} = 2^{b+4} \ \text{bytes} \]</div>
<p>which is 4,096, 8,192 and 16,384 bytes for b = 8, 9 and 10. The copy tables take 4 tables × sets × 4 ways × 17 bits (a byte, an 8-bit tag
and a valid bit). A lane that interleaves S streams needs S times the per-stream state.</p>
"""),
    logic=T(r"""
<p>Each head's table has one write port, addressed by the key of the previous step, and one read port, addressed by the key of this step.
The read is defined to come after the write, so when the two addresses are equal the read must return the new data. The eight heads
have independent addresses.</p>
<p>For the selected design point one stream keeps [[f state-memory.hash.{dp}]] of hash tables, [[f state-memory.copy.{dp}]] of copy tables,
[[f state-memory.rec.{dp}]] and a history of 32 bytes. The evaluation code clears the tables in software, and no hardware clear was designed for this codec.</p>
"""),
    circuit=T(r"""
[[only nc3]]<p>The NC-3 lane holds one 72&nbsp;KB memory for the hash tables and the copy tables, a compiled 8T macro of
28,615.7&nbsp;µm². The earlier placement, which the Layout tab draws, had a 216 × 108&nbsp;µm outline in its place.</p>[[/only]]
[[only nc4]]<p>The NC-4 lane holds an 80&nbsp;KB state memory of 31,352.8&nbsp;µm², counted as 64&nbsp;KB of hash tables and
16&nbsp;KB of convolution and MinGRU state, and a 72&nbsp;KB copy memory of 28,615.7&nbsp;µm². Both are compiled 8T macros. The
earlier placement, which the Layout tab draws, had outlines of 224.64 × 108&nbsp;µm and 216 × 103.68&nbsp;µm in their place.</p>[[/only]]
[[only nc5]]<p>The NC-5 lane holds a 112&nbsp;KB state memory of 43,110.1&nbsp;µm², counted as 64&nbsp;KB of hash tables and
48&nbsp;KB of convolution and MinGRU state, and a 72&nbsp;KB copy memory of 28,615.7&nbsp;µm². Both are compiled 8T macros. The
earlier placement, which the Layout tab draws, had outlines of 288 × 116.64&nbsp;µm and 216 × 103.68&nbsp;µm in their place.</p>[[/only]]
<p>The macros are compiled from a custom [[go cell-sram8t|8T bit cell]] of 0.108 × 0.351&nbsp;µm, 0.0379&nbsp;µm², which is 1.300
times the 6T cell of 0.0292&nbsp;µm² used before. The twelve macros of the codec total 180,851&nbsp;µm², 1.262 times their 6T
versions. At low supply a capacitor raises the word line during a write.</p>
<p>In circuit simulation the memories run at 1.41&nbsp;GHz or more at 0.50&nbsp;V and at 4.26&nbsp;GHz or more at 0.70&nbsp;V, above
every modelled lane clock.</p>
"""),
    notes=T(r"""
<p>[[meas]] The memory macros are layouts, and all 13 compiled macros pass layout-versus-schematic. The routed lane tiles hold
them. No figure for the area of a whole lane before and after the change of cell exists.</p>
<p>[[model]] The margins are circuit simulation with importance sampling (120,000 trials) on a custom cell, not silicon and not a
foundry cell. Read stability is 9.37σ at 0.50&nbsp;V and 90&nbsp;°C. Write margin is 6.09σ at 0.50&nbsp;V and 55&nbsp;°C with the
word line raised by 120 to 127&nbsp;mV, and 5.91σ at 0.70&nbsp;V and 55&nbsp;°C with the boost off, which is 99.29% yield on 4&nbsp;Mb.
The 6T cell at 0.50&nbsp;V has 1.38σ of read margin and 2.04σ of write margin.</p>
[[only nc3]]<p>The 72&nbsp;KB outline of NC-3 compares with 12.5&nbsp;KB of hash and copy tables per stream. The
number of streams it is meant to serve is not specified.</p>[[/only]]
[[only nc4]]<p>For NC-4 the 64&nbsp;KB of hash tables matches 8 streams of 8,192 bytes. The 72&nbsp;KB copy outline is 8 streams of 9&nbsp;KB,
the size of a 2-way table; the trained 4-way tables need 17,408 bytes per stream, 136&nbsp;KB for 8 streams.</p>[[/only]]
[[only nc5]]<p>For NC-5 the 64&nbsp;KB of hash tables corresponds to 9-bit keys; the trained 10-bit keys need 16,384 bytes per stream,
128&nbsp;KB for 8 streams. The 72&nbsp;KB copy outline is 8 streams of 9&nbsp;KB, the size of a 2-way table; the trained 4-way tables need
136&nbsp;KB.</p>[[/only]]
"""),
    facts=[("Hash tables per stream", "state-memory.hash.{dp}"), ("Copy tables per stream", "state-memory.copy.{dp}"),
           ("Recurrent state per stream", "state-memory.rec.{dp}"), ("History per stream", "state-memory.hist.{dp}"),
           ("In the lane", "state-memory.placed.{dp}", "compiled 8T macros"),
           ("Streams per lane", "state-memory.streams.{dp}", "assumption of the lane sizing")],
)

# ================================================================ feed-forward layers and head
FFN_MACROS = ptable(
    ["Macro", "Hidden layer, 48 × 96", "Head, 96 × 52"],
    [["Weights", "4,608", "4,992"],
     ["Die as hardened", "4,996.8&nbsp;µm²", "3,925.3&nbsp;µm²"],
     ["Footprint in the lanes", "66.624 × 70.848&nbsp;µm (4,720&nbsp;µm²)", "62.784 × 62.784&nbsp;µm (3,942&nbsp;µm²)"],
     ["Cells", "13,352", "7,892"],
     ["Static timing, 0.70&nbsp;V", "2.889&nbsp;GHz, 12.22&nbsp;pJ", "2.671&nbsp;GHz, 4.84&nbsp;pJ"],
     ["Static timing, 0.50&nbsp;V", "1.315&nbsp;GHz, 5.42&nbsp;pJ", "1.386&nbsp;GHz, 2.29&nbsp;pJ"],
     ["With stimulus, 0.70&nbsp;V", "13.27&nbsp;pJ", "6.16&nbsp;pJ"],
     ["With stimulus, 0.50&nbsp;V", "6.45&nbsp;pJ", "3.06&nbsp;pJ"]])

FFN = dict(
    lede="The feed-forward layers are ternary matrices with a squaring step between them. They mix the vector, and the last one, the head, "
         "produces the scores for the next byte.",
    plain=T(r"""
<p>A layer multiplies the vector by a matrix. Each output is a weighted sum of all the inputs, and the weights are what training sets.
In a ternary matrix every weight is −1, 0 or +1, so an output is the sum of the inputs that sit under a +1 minus the sum of the inputs
that sit under a −1. This needs adders and no multiplier, and a zero weight needs no wire at all. Training keeps 65% of the weights of
every row at zero.</p>
<p>Before each matrix the inputs are rounded to 15 levels, the integers −7 to +7 times one scale shared by the whole vector. That is
4 bits per value.</p>
<p>After the matrix comes ReLU²: a negative sum becomes zero and a positive sum is squared. A network needs a step of this kind between two
matrices, because two matrices applied in a row without it compute nothing that a single matrix could not. ReLU² needs no table of a smooth
function, and it leaves most outputs at exactly zero, which saves switching in the matrix that follows.
[[go exactnorm|ExactNorm]] then brings the values back into the 4-bit range.</p>
[[only nc1]]<p>NC-1 has one hidden layer with 96 outputs. The head is one more ternary matrix. It turns the 96 hidden values into 104
numbers, the logits and candidate gates for the two bytes of the pair.</p>[[/only]]
[[only nc2]]<p>NC-2 has two hidden layers with 192 outputs each. The second adds its result to its own input, which is called a residual
connection. The head is one more ternary matrix. It turns the 192 hidden values into 112 numbers, the logits and candidate gates for the two
bytes of the pair.</p>[[/only]]
[[only nc3 nc4 nc5]]<p>In NC-3, NC-4 and NC-5 the feed-forward network widens the vector, applies ReLU² and the norm, and narrows it back
with a second matrix. Its result is added to the vector together with the output of [[go hash-attention|hash attention]]. The head is one
more ternary matrix, from the final vector to 288 numbers.</p>[[/only]]
<p><b>Example</b>, the row drawn under the diagram. The inputs are 3, −2, 0, 5, −7, 1, 0, 4 and the weights of the row are +1, 0, −1, 0,
−1, +1, 0, 0. The inputs under a +1 add to 3 + 1 = 4. The inputs under a −1 add to 0 + (−7) = −7. The output is 4 − (−7) = 11, which is
then multiplied by the row's scale. A negative result would leave ReLU² as zero.</p>
"""),
    math=T(r"""
<p>The 4-bit quantiser \(A_4\) uses one scale per vector:</p>
<div class='eqd'>\[ \begin{aligned}
s &= \tfrac{1}{7}\max\big(\max_j |x_j|,\ 10^{-4}\big) \\
A_4(x)_j &= s \cdot \operatorname{clamp}\!\big(\operatorname{round}(x_j / s),\,-7,\,7\big)
\end{aligned} \]</div>
<p>A ternary matrix is derived from a real-valued matrix \(W\) that training updates. For each output row i with n inputs, \(\theta_i\) is
the k-th smallest \(|W_{ij}|\) with \(k = \operatorname{round}(0.65\,n)\), and</p>
<div class='eqd'>\[ \begin{aligned}
\hat W_{ij} &= \operatorname{sign}(W_{ij})\,\big[\,|W_{ij}| &gt; \theta_i\,\big] \\
\gamma_i &= \operatorname{mean}_{\,j:\,\hat W_{ij} \neq 0}\ |W_{ij}| \\
y_i &= \gamma_i \textstyle\sum_j \hat W_{ij}\, A_4(x)_j
\end{aligned} \]</div>
<p>so each row has its own scale \(\gamma_i\). The non-linearity is \(\operatorname{ReLU}^2(y) = \max(0, y)^2\). With \(N\) for ExactNorm,
the layers of the selected design point are:</p>
[[only nc1]]<div class='eqd'>\[ \begin{aligned}
u &= N_1\big(\operatorname{ReLU}^2(W_1\,A_4(N_0(h)))\big) \\
o &= W_{\text{head}}\,A_4(u)
\end{aligned} \]</div>[[/only]]
[[only nc2]]<div class='eqd'>\[ \begin{aligned}
u &= N_1\big(\operatorname{ReLU}^2(W_1\,A_4(N_0(h)))\big) \\
u &\leftarrow u + N_2\big(\operatorname{ReLU}^2(W_2\,A_4(u))\big) \\
o &= W_{\text{head}}\,A_4(u)
\end{aligned} \]</div>[[/only]]
[[only nc3 nc4 nc5]]<div class='eqd'>\[ \begin{aligned}
f &= W_2\,A_4\big(N(\operatorname{ReLU}^2(W_1\,A_4(p)))\big) \\
x &\leftarrow x + a_t + f \\
o &= W_{\text{head}}\,A_4(N(x))
\end{aligned} \]</div>
<p>\(p\) is the vector after ExactNorm and \(a_t\) the output of hash attention.</p>[[/only]]
"""),
    logic=T(r"""
<p>For the selected design point the matrices are [[f ffn.mats.{dp}]], written as outputs × inputs. A weight needs no storage. A +1 is a
connection into the adder tree that collects the row's positive terms, a −1 is a connection into the tree for its negative terms, and a 0
is no connection. The row's result is the difference of the two trees.</p>
[[only nc1 nc2]]<p>In NC-1 and NC-2 the row scales and the quantiser scale are rounded to powers of two during training, so both
multiplications are shifts.</p>[[/only]]
[[only nc3 nc4 nc5]]<p>NC-3, NC-4 and NC-5 keep exact row scales and an exact quantiser scale. No circuit was designed for these
multiplications.</p>[[/only]]
<p>The hardened hidden-layer macro takes 48 values of 4 bits and gives 96 values of 4 bits in 4 pipeline stages. Its last stage holds the
non-linearity: the sum is clamped to the range 0 to 7 and squared by a look-up table that also divides by four (0, 1, 2, 3, 4, 5, 6, 7 →
0, 0, 1, 2, 4, 6, 9, 12). The head macro takes 96 values of 3 bits and gives 52 signed values of 6 bits, also in 4 stages, and ends with a
clamp. [[go ternary-matvec|The matrix-vector macro's page]] shows the adder trees.</p>
"""),
    circuit=T(r"""
<p>Two macros realise these layers, both placed and routed with no design-rule violations. Static timing here uses an ideal clock, and
its energy figures assume a switching activity of 0.25 for the hidden-layer macro and 0.05 for the head.</p>
""") + FFN_MACROS + T(r"""
<p>Energies are per clock cycle. The stimulus runs use 2.00&nbsp;GHz at 0.70&nbsp;V and 0.595&nbsp;GHz at 0.50&nbsp;V. Their input vectors
were computed in software from the general-corpus NC-1 weights on short excerpts of six CPU-memory workloads. In those vectors 86.8% of
the hidden values are zero. That is a different measurement from the 86.7% listed on this page for the CPU-memory corpus, which is the
CPU-corpus model on the corpus's 4&nbsp;KB pages. The zeros cut the toggling at the head's inputs from 0.253 to 0.065 and the head's
energy by 39.1% against the same macro driven by random vectors that toggle a quarter of the input bits per cycle (6.16 against
10.12&nbsp;pJ per cycle). A static estimate at an assumed activity of 0.25 gives 8.51&nbsp;pJ, and the stimulus figure is 27.6% below it.
The estimate in the table assumed 0.05 for the head (4.84&nbsp;pJ), and the stimulus figure is 27% above that one.</p>
<p>Each macro has two sizes in the table. The die is the one it was hardened in, the footprint is what the lanes place, and the lane area
shares use the footprint. The two sizes were not reconciled.</p>
<p>The NC-1 lane places one hidden-layer macro and two head macros. As first routed, the other four lanes placed copies of the same two
macros as stand-ins. The current lanes hold macros generated from each design point's own weights, as the [[go lane|lane page]]
explains. The [[go matvec-tile|12-macro matrix tile]] and the [[go matvec-stack|48-macro matrix stack]] are the units that NC-4 and
NC-5 are tiled from. The figures in the table above are for the first two macros and the clocks of the earlier roll-up.</p>
"""),
    notes=T(r"""
<p>[[meas]] The trained matrices have 64.6 to 65.4% zero weights. The share of hidden values that are exactly zero was measured on 4&nbsp;KB
pages of both corpora and is in the table below.</p>
<p>[[meas]] The first two macros carried the weights of the NC-1 configuration trained on the general file corpus. After their clock trees were
rebuilt they matched their RTL description bit for bit on 80 test vectors in simulation with back-annotated delays. The current macros
carry the weights of the GPU-corpus models, and gate-level simulation of the routed macros matched the weight files in 27 of 27 checks
on NC-1 to NC-3 and in 42 of 42 on six NC-5 matrix tiles. In the NC-1 round-trip simulation six 512&nbsp;B pages pass through the
routed macros and decode without error. [[none]] It is not established that a corpus-wide compression number uses the integer
arithmetic of the matrix macros. The reference numbers come from the software model, which applies the ternary weights and the
15-level quantiser in floating-point arithmetic.</p>
<p>[[meas]] ReLU² replaced an earlier gated non-linearity (SwiGLU) in a sweep on a predecessor network of about 6.7&nbsp;million weights
(1,500 training steps, 4&nbsp;KB blocks). With a hidden layer 1.5 times as wide it cost 0.012 bits per byte (2.2434 → 2.2556), removed a
look-up table and a multiplication per value, and raised the share of hidden values at exactly zero from 83.1% to 96.5%. The figures are means over four held-out files (source code, a high-resolution image, prose and a database) from single short
runs. They are not comparable with the 29-file benchmark or with the memory-page corpora.</p>
<p>[[none]] No macro was generated from the matrices of NC-2, NC-3, NC-4 or NC-5 for the lanes.</p>
"""),
    facts=[("Matrices (outputs × inputs)", "ffn.mats.{dp}"), ("Ternary weights", "ffn.weights.{dp}", "layers, then head"),
           ("Zero weights", "ffn.wz.{dp}"), ("Hidden values that are zero, CPU-memory corpus", "ffn.az_cpu.{dp}", "measured, 4 KB pages"),
           ("Hidden values that are zero, GPU-memory corpus", "ffn.az_gpu.{dp}", "measured, 4 KB pages"),
           ("Row and quantiser scales", "ffn.scale.{dp}")],
)

# ================================================================ zero-skip
ZEROSKIP = dict(
    lede="Most values that leave ReLU² are exactly zero. Zero-skip keeps a group of 32 zeros from switching the matrix that follows.",
    plain=T(r"""
<p>After ReLU², the norm and the 4-bit quantiser, most of the hidden values are exactly zero: 96.3% in NC-3, 98.7% in NC-4 and 99.4% in
NC-5 on CPU-memory pages. A zero input adds nothing to any output of the next matrix, so the result does not depend on whether the circuit
looks at it.</p>
<p>The energy does depend on it. A logic circuit spends energy when its wires change value. Zero-skip cuts the hidden vector into chunks
of 32 values and computes one enable bit per chunk, which says whether any value in the chunk is non-zero. When the bit is low, a row of
AND gates holds the chunk's wires at zero, and the 32 columns of the matrix that they feed stay still.</p>
<p>Zeros scattered at random would rarely fill a whole chunk. Training therefore adds a penalty that pushes the 32 values of a chunk
toward zero together, so that chunks switch off as a unit.</p>
<p><b>Example.</b> NC-4 has 768 hidden values, which is 24 chunks. On CPU-memory pages 71.0% of the chunks are all zero, so about 17 of the
24 are held still at a typical byte and 7 are computed.</p>
[[only nc1 nc2]]<p>NC-1 and NC-2 were trained without the chunk penalty and have no zero-skip. Their zero activations still reduce
switching, as the [[go ffn|feed-forward page]] reports for the NC-1 head.</p>[[/only]]
"""),
    math=T(r"""
<p>With \(u\) the hidden vector after ReLU² and the norm, and \(G\) its aligned groups of 32 channels, training adds to the loss</p>
<div class='eqd'>\[ R = \lambda \cdot \operatorname{mean}_{g \in G} \sqrt{\textstyle\sum_{j \in g} u_j^2 + 10^{-8}} \qquad \lambda = 0.012 \]</div>
<p>The square root of a sum of squares shrinks a whole group at once, where a penalty on single values would produce scattered zeros.
In hardware the enable of chunk g and the next matrix are</p>
<div class='eqd'>\[ \begin{aligned}
en_g &= \bigvee_{j \in g} \big[\,A_4(u)_j \neq 0\,\big] \\
y &= \sum_{g} en_g \cdot W_2^{(g)}\, A_4(u)^{(g)}
\end{aligned} \]</div>
<p>where \(W_2^{(g)}\) are the 32 columns that chunk g feeds. A skipped chunk contributes zero either way, so \(y\) is unchanged and
zero-skip is exact.</p>
"""),
    logic=T(r"""
<p>The enable of a chunk is an OR over its 32 values of 4 bits. A register delays the enable so that it arrives in step with the data it
guards, and one AND gate per input forces that input to zero while the enable is low.</p>
<p>The gating was built in two proof macros that process one bit of every value per clock cycle, called bit-serial. Their enable is an input
port with one bit per chunk, and the logic that detects an all-zero chunk is outside the macro.</p>
[[only nc3 nc4 nc5]]<p>The selected design point has [[f zero-skip.chunks.{dp}]] chunks.</p>[[/only]]
"""),
    circuit=T(r"""
<p>The two proof macros are bit-serial ternary matrices with 256 inputs, one with 80 outputs (8,102.5&nbsp;µm², 0.92&nbsp;GHz at
0.70&nbsp;V in static timing) and one with 162 outputs (17,465.2&nbsp;µm², 0.71&nbsp;GHz). Each chunk adds one 4-bit
[[go cell-flop|flip-flop cell]] that delays its enable, and each input adds one AND gate.</p>
<p>On the earlier language-model chip the same gating cut the energy of the corresponding matrix by 62.3%, from 1.618 to
0.609&nbsp;pJ, on one English text, where 63.6% of the chunks were all zero (an earlier note gives 66.2%).</p>
<p>The bit-parallel 48 × 96 macro that the lanes are tiled from has no enable input.</p>
"""),
    notes=T(r"""
<p>[[meas]] The share of all-zero chunks was measured in software on 4&nbsp;KB pages of both corpora and is in the table below. An earlier
study on the 29-file general benchmark gave 48.6% for NC-4 and 66.0% for NC-5.</p>
<p>[[model]] The lane energy constants of the earlier roll-up (28.5, 104 and 347&nbsp;pJ per bit at 0.70&nbsp;V for NC-3, NC-4 and NC-5) were
stated to include ReLU² sparsity and chunk gating. Without gating and with uniform activity the same model gave 33.7, 149 and 485&nbsp;pJ per bit.
No per-block data exists for the saving. The current roll-up, scaled from activity replays on sampled macros with all lanes active on
GPU data, gives 63.2, 214 and 794&nbsp;pJ per bit for the whole chip at 0.70&nbsp;V and 7&nbsp;nm.</p>
<p>[[none]] No routed lane contains chunk gating. The matrix macros in the lanes have no enable input, and the logic that would detect
all-zero chunks was not built. The clock gate that the routed lanes do have stops a whole lane.</p>
"""),
    facts=[("Chunks of 32 hidden values", "zero-skip.chunks.{dp}"),
           ("All-zero chunks, CPU-memory corpus", "zero-skip.cz_cpu.{dp}", "measured, 4 KB pages"),
           ("All-zero chunks, GPU-memory corpus", "zero-skip.cz_gpu.{dp}", "measured, 4 KB pages"),
           ("Weight of the chunk penalty in training", "zero-skip.lam.{dp}"),
           ("Enable inputs on the macros placed in the lane", "zero-skip.en.{dp}")],
)

# ================================================================ ExactNorm
EXACTNORM = dict(
    lede="ExactNorm rescales a vector so that its values fill the 4-bit range, whatever size they had.",
    plain=T(r"""
<p>After a matrix and a squaring the values of a vector can be large or small, depending on the input. The next layer sees them through
a quantiser with 15 levels. A vector that is too small would round to all zeros, and one that is too large would saturate. A norm divides
every value by the overall size of the vector, so the result has the same size every time.</p>
<p>The size used here is the root mean square: square every value, average the squares, take the square root. The trained norm divides by it
and then multiplies each channel by a gain that training sets. The name ExactNorm separates it from a cheaper norm tried earlier, which
rounded the divisor to a power of two so that the division became a shift.</p>
<p>The macro works on integers. It adds the squares of its 96 inputs, finds a 5-bit approximation of one over the square root of that
sum in a table, multiplies every input by it and shifts the product down to 4 bits.</p>
<p><b>Example</b>, as under the diagram. If 12 of the 96 inputs are 4 and the rest are 0, the sum of squares is 192 and each 4 leaves as 1.
If only 3 inputs are 4, the sum is 48 and each leaves as 2. In both cases the squares of the outputs add to 12. The exact value would be
16, and the difference comes from rounding down.</p>
"""),
    math=T(r"""
<p>The trained norm, with a learned gain \(w_i\) per channel:</p>
<div class='eqd'>\[ y_i = w_i \cdot \frac{x_i}{\sqrt{\tfrac{1}{n}\sum_{j} x_j^2 + 10^{-6}}} \]</div>
<p>The macro, on 96 signed 4-bit inputs:</p>
<div class='eqd'>\[ \begin{aligned}
S &= \textstyle\sum_{j} x_j^2 \approx (1 + m/16)\cdot 2^{e} \\
g &= \min\!\left(31,\ \operatorname{round}\!\left(\frac{32}{\sqrt{(1 + m/16)\cdot 2^{\,e \bmod 2}}}\right)\right) \\
k &= 3 + \lfloor e/2 \rfloor \\
y_i &= \operatorname{clamp}\!\big((x_i \cdot g) \gg k,\,-8,\,7\big)
\end{aligned} \]</div>
<p>\(S\) has 13 bits, since the largest possible sum is 96 × 64 = 6,144. \(e\) is the position of its leading one and \(m\) the four
bits below it. The gain \(g\) is read from a table of 32 entries, addressed by \(m\) and the lowest bit of \(e\), with values from 16 to 31.
Since \(g / 2^{k} \approx 4/\sqrt{S}\), the macro computes \(y_i \approx 4\,x_i/\sqrt{S}\), and the squares of the outputs add to about
16 whatever the size of the input.</p>
"""),
    logic=T(r"""
<p>The version described here has five pipeline stages:</p>
<ol class="steps">
<li>96 squares by look-up, and the first level of the sum (96 terms to 24).</li>
<li>The sum continues (24 terms to 3).</li>
<li>The sum finishes. A leading-one detector gives the exponent e and the mantissa m, and the table gives the gain, which is copied into
24 registers to drive the 96 multipliers.</li>
<li>96 multiplications of a 4-bit value by the 5-bit gain.</li>
<li>96 shifts by 3 + ⌊e/2⌋ bits and clamps to the range −8 to 7.</li>
</ol>
<p>The 96 inputs travel through registers alongside the sum, so that each meets its own gain in stage 4. The placed macro has six stages.
Where the sixth register cut lies is not known, so the sixth stage is not placed in the diagram.</p>
<p>A re-pipelined version has seven stages. It splits the multiplication across two stages and uses a carry-save step in the sum.
It exists as a standalone macro and is not in any routed lane.</p>
"""),
    circuit=T(r"""
<p>The macro was hardened in a square die of 65.2&nbsp;µm on a side (4,254.6&nbsp;µm²), with 24,711 cells, placed and routed with no
design-rule violations. The lanes place it with a footprint of 65.28 × 65.28&nbsp;µm (4,261&nbsp;µm²), and the lane area shares use that
footprint. The two sizes were not reconciled.
1,440 of the cells are hold buffers, needed because the inputs pass through a register at every stage. The registers are 879 instances of
the 4-bit [[go cell-flop|flip-flop cell]], and the arithmetic is built from the kit's standard cells.</p>
<p>The six-stage macro is the slowest of the five leaf macros at 0.70&nbsp;V: 1.930&nbsp;GHz in static timing at the typical corner,
with an ideal clock and the flow's allowance for clock uncertainty. The normaliser cannot be clamped, so under the fixed clock it is
timed at 4.8σ, where it reaches 1.408&nbsp;GHz at 0.70&nbsp;V and 0.369&nbsp;GHz at 0.50&nbsp;V. That is below every modelled lane clock
at 0.70&nbsp;V (1.427 to 1.745&nbsp;GHz).</p>
<p>The re-pipelined normaliser removes that limit. It was hardened as a standalone macro of 71.82 × 71.82&nbsp;µm (5,158&nbsp;µm²)
with 24,483 cells and no design-rule violations. Static timing gives 2.689&nbsp;GHz at 0.70&nbsp;V and 1.202&nbsp;GHz at
0.50&nbsp;V, and at 4.8σ it reaches 1.962&nbsp;GHz at 0.70&nbsp;V and 0.514&nbsp;GHz at 0.50&nbsp;V. In timing simulation of the
routed macro alone it passes at 2.40&nbsp;GHz at 0.70&nbsp;V and at 1.00&nbsp;GHz at 0.50&nbsp;V, and fails at 3.80&nbsp;GHz. Its
static energy estimate is 11.48&nbsp;pJ per cycle at 0.70&nbsp;V, against 10.40 for the six-stage macro. The modelled lane clocks
assume this version. The routed lanes hold the six-stage macro.</p>
<p>In the earlier stimulus runs, whose input vectors were computed in software from the general-corpus NC-1 model on excerpts of six
CPU-memory workloads and whose clocks are those of the earlier roll-up, the six-stage macro uses 10.15&nbsp;pJ per cycle at 0.70&nbsp;V and
2.00&nbsp;GHz, which is 16.0% of the lane, and 4.78&nbsp;pJ at 0.50&nbsp;V and 0.595&nbsp;GHz. Its clock network takes 29.3% of its energy at
0.70&nbsp;V. Glitches, transitions that settle before the next clock edge and carry no information, take 17.5%.</p>
<p>At the selected supply one pass through the six-stage macro takes [[f exactnorm.lat.{dp}.{v}]].</p>
"""),
    notes=T(r"""
<p>[[meas]] After its clock tree was rebuilt the macro matches its RTL description bit for bit on 80 test vectors in simulation with
back-annotated delays. Area and
timing come from the routed macro.</p>
<p>[[meas]] The exact norm was chosen on the 29-file general benchmark (4&nbsp;KB blocks; not comparable with the memory-page corpora).
On the NC-1 configuration, with the same 14,592 weights and the same copy cache, it improved 4.3353 to 4.1934 bits per byte against the
shift-only norm. In a two-layer model the share of zero outputs of the second layer fell from 94.5% with the shift-only norm (no copy cache) to 90% with
the exact norm (with the copy cache), on the same 29-file benchmark. The two runs differ in more than the norm.
[[model]] In the analytic model of that time the exact norm raised the energy from 75.1 to 81.3&nbsp;pJ per byte.</p>
<p>[[meas]] In the NC-1 round-trip simulation six 512&nbsp;B pages pass through the routed six-stage macro and decode without error.
[[none]] The macro has no per-channel gain, and where the trained gains go in hardware is not specified. It is not established that
any corpus-wide compression number uses the macro's 5-bit gain or its integer rounding. The macro has 96 channels. The trained norms have between 48 and 1,536 channels, and
no macro of another width was built.</p>
"""),
    facts=[("Norms in the trained network", "exactnorm.inst.{dp}"), ("Macros placed in the lane", "exactnorm.placed.{dp}", "96 channels each"),
           ("Share of lane area", "exactnorm.share.{dp}", "placement footprints"), ("Macro", "exactnorm.area"),
           ("Time through the macro", "exactnorm.lat.{dp}.{v}", "model: 6 stages ÷ the modelled lane clock of this design point"),
           ("Re-pipelined version", "exactnorm.p7", "standalone macro; not in any routed lane"),
           ("Fastest clock, static timing", "exactnorm.fmax.{v}",
            "after the clock-tree repair; ideal clock with the flow's allowance for clock uncertainty; no 0.55 V corner exists"),
           ("Energy per cycle, static estimate", "exactnorm.e.{v}", "assumed switching activity 0.25"),
           ("Energy per cycle, with stimulus", "exactnorm.vcd.{v}", STIM_NOTE)],
)

# ================================================================ direct copy
DIRECTCOPY = dict(
    lede="Direct copy remembers which bytes followed each short sequence earlier in the block and proposes them when the sequence returns.",
    plain=T(r"""
<p>Memory contents repeat. The same pointer, word or record header shows up several times in a block, and the cheapest way to predict a
byte is to recall what followed the same few bytes last time. A run of n consecutive bytes is called an n-gram. For each n-gram length it
uses, the copy cache keeps a small table that maps the last n bytes to what came next.</p>
<p>The table is too small to hold every n-gram, so the n bytes are hashed, scrambled into a short number, and that number selects a
<b>set</b> in the table. Different n-grams can land in the same set. To tell them apart each entry also stores an 8-bit <b>tag</b>, a second
hash of the same bytes, and a read proposes an entry only if its tag matches. A set has 2 or 4 entries, called ways, so it can hold several
different continuations with the most recent first.</p>
<p>Nothing in the cache is learned. It is the network that learns how far to trust it: the head emits one gate per candidate slot, and
each candidate adds its gate to the logit of the value it proposes. Two candidates that propose the same value add up.</p>
[[only nc3 nc4 nc5]]<p><b>Example.</b> The last three bytes are "the". Earlier in the block "the" was followed once by a space (0x20) and
once by "r" (0x72). The table keyed by three bytes finds both entries in the set, their tags match, and both values become candidates. If
their gates are large, the probabilities of a space and of "r" rise and every other value falls.</p>[[/only]]
[[only nc1 nc2]]<p>NC-1 and NC-2 predict two bytes per step, so an entry holds a pair of bytes: the first is a candidate for the first byte
of the pair being predicted and the second for the second byte.</p>
<p><b>Example.</b> The last two bytes are "of". Earlier in the block "of" was followed by a space and "a" (0x20 0x61). The table keyed by
two bytes returns that pair, and a space becomes a candidate for the first byte and "a" for the second.</p>[[/only]]
<p>A second source needs no table. The <b>local candidates</b> in the lower figure are ten earlier bytes as they are, the two constants
0x00 and 0xFF, and four straight-line guesses. If the byte one position back is 0x34 and the byte two back is 0x30, the guess is
2 × 0x34 − 0x30 = 0x38, which is right for a counter that goes up by 4.</p>
"""),
    math=T(r"""
<p>The hash folds the n bytes into a 32-bit number one byte at a time, using shifts, additions and exclusive-ors:</p>
<div class='eqd'>\[ h \leftarrow h \oplus \big(x + \mathtt{0x9e3779b9} + (h \ll 6) + (h \gg 2)\big) \]</div>
<p>The set number is the low bits of one such hash, and the tag is bits 8 to 15 of a second hash of the same bytes.</p>
[[only nc3 nc4 nc5]]<p>Write \(a_t\) for the set and tag hashed from the n bytes \(x_{t-n}, \dots, x_{t-1}\). At step t each table
does, in this order:</p>
<div class='eqd'>\[ \begin{aligned}
&\text{write} & T[a_{t-1}] &\leftarrow x_{t-1} \\
&\text{read} & c_w &= T[a_t]_w
\end{aligned} \]</div>
<p>The write puts the byte at the front of its set under the tag of \(a_{t-1}\). The read returns one candidate \(c_w\) for every way w
of the set that is valid and holds the tag of \(a_t\).</p>[[/only]]
<p>With \(C_v\) the valid candidates that propose the value v, from the copy tables and from the local guesses, and \(g_c\) the gate
of candidate c:</p>
<div class='eqd'>\[ \begin{aligned}
z_v &\leftarrow z_v + \sum_{c \in C_v} \operatorname{softplus}(g_c) \\
\operatorname{softplus}(g) &= \ln(1 + e^{g})
\end{aligned} \]</div>
[[only nc1 nc2]]<p>With two nibbles per byte the vote is split. A candidate adds its gate to the high-nibble logit of its own high nibble.
It adds to the low-nibble logit of its own low nibble only if its high nibble equals the high nibble that was actually coded.</p>[[/only]]
"""),
    logic=T(r"""
<p>For the selected design point there is one table for each n-gram length ([[f direct-copy.ng.{dp}]]), each with
[[f direct-copy.shape.{dp}]], and an entry holds [[f direct-copy.entry.{dp}]]. One stream needs [[f direct-copy.bytes.{dp}]].</p>
<ol class="steps">
<li><b>Read.</b> Hash the last n bytes to a set and a tag. Compare the tag with the tags of all ways of the set at once. Each valid way
that matches yields a candidate.</li>
<li><b>Write.</b> Once the next byte is known, store it with the tag at the front of the same set. The older entries move back one way and
the last is dropped. An entry that already holds the same tag and byte only moves to the front.</li>
</ol>
[[only nc1 nc2]]<p>With two bytes per step the tables store the byte pairs that start at both byte alignments, each under the hash of the
n bytes before it, so a repeat is found whether or not it lines up with the pair boundary.</p>[[/only]]
[[only nc1 nc2]]<p>Each step makes two writes per table, one for the pair that starts at each byte alignment. One goes to the set that the
previous step read and the other to the set addressed by the context one byte earlier. Both addresses are known one step ahead.</p>[[/only]]
[[only nc3 nc4 nc5]]<p>The write of step t uses the set that step t − 1 read, so the write address is known one step ahead.</p>[[/only]]
<p>The hash needs no multiplier. The tables are cleared at the start of every block.</p>
"""),
    circuit=T(r"""
<p>The copy tables sit in a memory compiled from the [[go cell-sram8t|8T cell]]. For the selected design point it
is [[f direct-copy.placed.{dp}]]. In the NC-1 lane the macro is about 15% of the routed tile, more than any logic block, and 1.16
times the 6T version it replaced. The Layout tab draws the earlier placement, where an outline of 164.16 × 54&nbsp;µm stood in its
place for NC-1.</p>
<p>The hash, the tag comparators, the move-to-front logic and the vote adders are not in the tile netlists. The local candidates need a
32-byte history register, four subtractors and wiring, which are not in the tile netlists either.</p>
[[only nc1]]<p>For NC-1 that logic exists as test-bench RTL in the round-trip simulation, where the decoder updates the copy memory
as it recovers each byte.</p>[[/only]]
"""),
    notes=T(r"""
<p>[[meas]] The copy cache is part of every reported compression number, evaluated in software exactly as specified: integer hashes, tags,
ways and the clear at each block start. The hit rates in the table are the share of bytes for which at least one way matched.</p>
<p>[[meas]] On the 29-file general benchmark (4&nbsp;KB blocks; not comparable with the memory-page corpora) the one-layer two-byte model
scored 4.954 bits per byte without a copy cache and 4.335 with the 1,536-byte cache of NC-1. For the two-layer model, growing the cache from
1.5 to 6 and 12&nbsp;KB per stream gave 4.169, 3.938 and 3.852 bits per byte. The gain is concentrated in repetitive text and logs.</p>
<p>[[model]] The memory sizes are assumptions. Those of NC-4 and NC-5 hold 9&nbsp;KB per stream, the size of a 2-way table, and the trained
4-way tables need 17,408 bytes per stream.</p>
<p>[[none]] No hash, compare or vote logic was laid out for this codec.</p>
"""),
    facts=[("n-gram lengths", "direct-copy.ng.{dp}"), ("Each table", "direct-copy.shape.{dp}"), ("An entry holds", "direct-copy.entry.{dp}"),
           ("Candidates per byte", "direct-copy.cand.{dp}"), ("Storage per stream", "direct-copy.bytes.{dp}"),
           ("Bytes with a copy hit, CPU-memory corpus", "direct-copy.hit_cpu.{dp}", "measured, 4 KB pages"),
           ("Bytes with a copy hit, GPU-memory corpus", "direct-copy.hit_gpu.{dp}", "measured, 4 KB pages"),
           ("Memory in the lane", "direct-copy.placed.{dp}", "compiled 8T macro")],
)

# ================================================================ nibble softmax
NIBBLE = dict(
    lede="The softmax turns the scores for the next symbol into probabilities. The hardened macro does it for 16 values at a time, in integers.",
    plain=T(r"""
<p>The head gives one score, a logit, for each value the next symbol could take. A softmax turns the scores into probabilities. It raises
a fixed base to the power of each score and divides the results by their sum, so the outputs are positive and add to 1. A difference
between two scores becomes a ratio between two probabilities.</p>
<p>A byte has 256 possible values. NC-1 and NC-2 split it into two halves of 4 bits, called nibbles, and predict the high nibble first and
then the low nibble given the high one. Each needs a softmax over 16 values, and the probability of the byte is the product of the two.
A table adds a correction to the low-nibble scores that depends on the high nibble just coded, because the head produced those scores
before the high nibble was known.</p>
<p>The macro computes one 16-way softmax in integer arithmetic. Its output is 16 whole numbers, called frequencies, that add to exactly 64,
and a value's probability is its frequency divided by 64. Every frequency is at least 1, because a value with frequency 0 could not be
coded at all.</p>
<p><b>Example</b>, following the macro's arithmetic. One logit unit is a quarter of a factor of two. The top logit is 20, two others are 12
and 8, and the remaining thirteen are far lower. The power table gives the weights 63, 16 and 8, and 0 for the rest. Each of the 16 values
first receives 1, and the other 48 are shared out in proportion to the weights, which gives 35, 9 and 4. The frequencies are 36, 10, 5
and thirteen 1s, which add to 64. The top value gets 36/64 = 0.56. An exact softmax of the same scores would give it 0.73, and the
difference went to the thirteen values that hold the minimum of 1.</p>
<p>Sixty-four is coarse. The largest frequency the macro can give is 49, so the most certain prediction still costs
log<sub>2</sub>(64/49) = 0.39 bits per nibble. A second version of the macro gives frequencies that add to 1,024. Its largest
frequency is 1,009, and the same prediction costs 0.02 bits.</p>
[[only nc3 nc4 nc5]]<p>NC-3, NC-4 and NC-5 were trained with a single 256-way softmax, shown in the diagram. Their lanes place
two nibble softmax macros, and the hardware codes each byte as two nibbles.</p>[[/only]]
"""),
    math=T(r"""
<p>The softmax of logits \(z\), and the split of a byte into its high nibble h and low nibble l:</p>
<div class='eqd'>\[ \begin{aligned}
P(v) &= \frac{e^{z_v}}{\sum_{v'} e^{z_{v'}}} \\
P(\text{byte}) &= P_{\text{hi}}(h)\cdot P_{\text{lo}}(l \mid h)
\end{aligned} \]</div>
<p>The low-nibble logits are the head's 16 outputs plus a row of a learned table \(T\) with 256 rows, addressed by h and by the high
nibble \(h^{-}\) of the last byte before the pair:</p>
<div class='eqd'>\[ z^{\text{lo}} = o^{\text{lo}} + T\big[\,16\,h^{-} + h\,\big] \]</div>
<p>The macro takes 16 signed 6-bit logits \(a_i\). With \(d_i = a_{\max} - a_i\) and \(i^{*}\) the index of the largest logit, it
computes</p>
<div class='eqd'>\[ \begin{aligned}
w_i &= \operatorname{round}\!\big(63 \cdot 2^{-d_i/4}\big) \\
r_i &\approx \Big\lfloor \frac{48\, w_i}{\sum_j w_j} \Big\rfloor \\
f_i &= r_i + 1 + [\,i = i^{*}\,]\,\big(48 - \textstyle\sum_j r_j\big)
\end{aligned} \]</div>
<p>so that \(\sum_i f_i = 64\) and \(f_i \ge 1\). The weight \(w_i\) is 0 when \(d_i &gt; 27\). The division is done as a multiplication
by a 7-bit reciprocal. With \(s = \sum_j w_j\), \(q\) the position of the leading one of \(s\) and \(m\) the four bits below it,</p>
<div class='eqd'>\[ r_i = \big(w_i \cdot \operatorname{round}\big(\tfrac{1536}{16 + m}\big)\big) \gg (q + 1) \]</div>
<p>The macro also outputs the running sums of the \(f_i\), which the coder needs.</p>
"""),
    logic=T(r"""
<p>The macro has ten pipeline stages:</p>
<ol class="steps">
<li>Stages 1 and 2 find the largest of the 16 logits (16 to 4, then 4 to 1).</li>
<li>Stage 3 subtracts each logit from the largest and reads the power table, 28 entries of 6 bits.</li>
<li>Stages 4 and 5 add the 16 weights into a 10-bit sum, find its leading one and read the reciprocal table.</li>
<li>Stages 6 and 7 multiply each weight by the 7-bit reciprocal and shift the product down.</li>
<li>Stage 8 adds the 16 results and finds what is left of the 48.</li>
<li>Stages 9 and 10 add the minimum of 1 to every value and the remainder to the largest, and form the 16 running sums.</li>
</ol>
[[only nc1 nc2]]<p>A lane that codes two bytes per step needs four of these, a high and a low nibble for each byte. The hi→lo table has
256 rows of 16 values for each of the two bytes and is part of the lane's ROM.</p>[[/only]]
<p>The 1024ths version has eleven stages. Its power table has 44 entries and its reciprocal table 32. Every value first receives 1
and the other 1,008 are shared out, so the 16 frequencies add to exactly 1,024. The product of weight and reciprocal is kept in
carry-save form for one stage, and the running sums are formed in three stages.</p>
"""),
    circuit=T(r"""
<p>The macro was hardened in a square die of 42.8&nbsp;µm on a side (1,829.3&nbsp;µm²), with 8,655 cells, placed and routed with no
design-rule violations. The lanes place it with a footprint of 40.704 × 39.744&nbsp;µm (1,618&nbsp;µm²), and the lane area shares use
that footprint. The two sizes were not reconciled.
In static timing with an ideal clock it reaches 2.216&nbsp;GHz at 0.70&nbsp;V and 0.966&nbsp;GHz at 0.50&nbsp;V. This is the
ten-stage 64ths macro, and it is the one in the routed lanes.</p>
<p>Two later versions exist as standalone macros and are in no routed lane. The softmax cannot be clamped, so under the fixed clock
it is timed at 4.8σ. A re-pipelined 64ths macro with eleven stages (45.36 × 45.36&nbsp;µm, 8,722 cells) raises the 4.8σ clock at
0.70&nbsp;V from 1.641 to 2.040&nbsp;GHz. The 1024ths macro, also eleven stages, is 64.26 × 64.26&nbsp;µm (4,129&nbsp;µm², twice the
area) with 19,633 cells and no design-rule violations. Static timing gives 2.760&nbsp;GHz at 0.70&nbsp;V and 1.441&nbsp;GHz at
0.50&nbsp;V, and 2.043&nbsp;GHz at 4.8σ at 0.70&nbsp;V. In timing simulation of the routed macro alone it matches a software reference
on 64 vectors at 2.40&nbsp;GHz at 0.70&nbsp;V and at 1.20&nbsp;GHz at 0.50&nbsp;V, and fails at 3.80&nbsp;GHz. Its static energy
estimate is 8.39&nbsp;pJ per cycle at 0.70&nbsp;V, against 4.20 for the eleven-stage 64ths macro. At 0.55 and 0.50&nbsp;V the softmax
at 4.8σ, not the matrix rows, sets the NC-1 lane clock.</p>
<p>In the earlier stimulus runs, whose input vectors were computed in software from the general-corpus NC-1 model on excerpts of six
CPU-memory workloads and whose clocks are those of the earlier roll-up, each ten-stage macro uses 3.60&nbsp;pJ per cycle at 0.70&nbsp;V and 2.00&nbsp;GHz. The softmax inputs in those runs are head
outputs without the candidate votes or the hi→lo correction. The four of the NC-1 lane together use
14.4&nbsp;pJ, which is 22.7% of the lane and its largest share. At 0.50&nbsp;V and 0.595&nbsp;GHz each uses 1.66&nbsp;pJ. The clock network
takes 39.7% of the macro's energy at 0.70&nbsp;V and glitches take 17.7%.</p>
<p>At the selected supply one pass through the ten-stage macro takes [[f nibble-softmax.lat.{dp}.{v}]], the longest of the five leaf macros.</p>
"""),
    notes=T(r"""
<p>[[meas]] The reference compression numbers use a softmax computed in software in floating point and a software binary arithmetic coder.
NC-1 and NC-2 use two 16-way softmaxes per byte, and NC-3, NC-4 and NC-5 use one 256-way softmax.</p>
<p>[[meas]] The ten-stage macro matches its RTL description bit for bit on 80 test vectors in simulation with back-annotated delays.</p>
<p>[[meas]] What the integer frequencies cost was measured with a software model that is bit-exact to the hardware arithmetic, on
all five design points. With 64ths a byte costs at least 0.7705 bits, however sure the predictor is, and the measured cost on
512&nbsp;B blocks of the CPU corpus is 0.33 to 0.56 bits per byte over the arithmetic coder with the same integer tables. With
1024ths the cost falls to 0.04 to 0.05. The table on the [[go entropy-coder|coder page]] has every figure.</p>
<p>[[none]] The 1024ths softmax is in no routed lane, bank or chip. Every compression figure that uses it describes hardware that is
specified and hardened as a macro, and not integrated.</p>
"""),
    facts=[("In the reference numbers", "nibble-softmax.used.{dp}"), ("Macros placed in the lane", "nibble-softmax.placed.{dp}", "64ths, 10 stages"),
           ("Share of lane area", "nibble-softmax.share.{dp}", "placement footprints"), ("Macro", "nibble-softmax.area"),
           ("Output", "nibble-softmax.out"),
           ("Time through the macro", "nibble-softmax.lat.{dp}.{v}", "model: 10 stages ÷ the modelled lane clock of this design point"),
           ("1024ths version", "nibble-softmax.m1024", "standalone macro; not in any routed lane"),
           ("Fastest clock, static timing", "nibble-softmax.fmax.{v}", "ideal clock; no 0.55 V corner exists"),
           ("Energy per cycle, static estimate", "nibble-softmax.e.{v}", "assumed switching activity 0.25"),
           ("Energy per cycle, with stimulus", "nibble-softmax.vcd.{v}", STIM_NOTE)],
)

# ================================================================ entropy coder
CODER = dict(
    lede="The entropy coder writes each symbol in a number of bits that matches its probability. The reference sizes come from an "
         "arithmetic coder in software. The lanes place a hardened range-ANS coder in 64ths, and a 1024ths version exists as a macro.",
    plain=T(r"""
<p>An entropy coder turns probabilities into bits. A symbol that the predictor gave probability p costs about log<sub>2</sub>(1/p) bits,
which can be a fraction of a bit. Fractions are possible because the coder does not write each symbol separately. It keeps a state that
many symbols share and writes bits only when the state fills up.</p>
<p>The reference numbers use a <b>binary arithmetic coder</b> in software. It keeps an interval of numbers. Each yes-or-no decision splits
the interval in proportion to the two probabilities and keeps the part that belongs to what happened. A likely outcome shrinks the interval
a little and costs little. At the end the coder writes enough bits to name one number inside the interval. A byte is coded as eight such
decisions, top bit first.</p>
<p>The hardened macro uses an <b>asymmetric numeral system</b> (ANS). Its state is one integer x. Coding a symbol with frequency f out
of 64 makes x larger by a factor of about 64/f, so a likely symbol makes it grow slowly. When x would no longer fit in 12 bits, its low
6 bits are written out first. The decoder runs the same steps backwards and returns the symbols in reverse order, last one first.</p>
<p><b>Example</b>, with the frequencies of the softmax example. Symbol A has f = 36 and symbol B has f = 10, and their slots are 0 to 35
and 36 to 45. Start at x = 1,000. Coding A gives (1,000 div 36) × 64 + (1,000 mod 36) = 27 × 64 + 28 = 1,756. To code B the state is too
large (1,756 ≥ 10 × 64), so its low 6 bits, the value 28, are written and x becomes 27. Then x = (27 div 10) × 64 + (27 mod 10) + 36 = 171.
The decoder starts at 171. 171 mod 64 = 43 lies in B's slots, so the symbol is B and x = 10 × 2 + 43 − 36 = 27. That is below 64, so it
reads 6 bits back: x = 27 × 64 + 28 = 1,756. 1,756 mod 64 = 28 lies in A's slots, so the symbol is A and x = 36 × 27 + 28 = 1,000.</p>
<p>The <b>1024ths coder</b> is the same scheme with finer probabilities. Frequencies are out of 1,024, the state is 16 bits (1,024 to
65,535), and a step writes or reads zero, one or two 6-bit groups. It was built because 64ths cost a third to a half of a bit per
byte on real data, as the table under the diagram shows.</p>
"""),
    math=T(r"""
<p>The software coder asks eight questions per byte. With \(S\) the set of byte values that agree with the bits coded so far and
\(S_1 \subset S\) those whose next bit is 1, the probability it uses is</p>
<div class='eqd'>\[ P(\text{bit} = 1) = \frac{\sum_{v \in S_1} P(v)}{\sum_{v \in S} P(v)} \]</div>
<p>The eight probabilities of the bits that occur multiply to \(P(\text{byte})\), so nothing is lost by coding bits. The coder has a 32-bit
range and probabilities scaled to \(2^{28}\).</p>
<p>The macro's state is an integer \(64 \le x &lt; 4096\). A symbol has a frequency \(f\) and a running sum \(c\), the frequencies
of the symbols before it. To encode it, the macro first tests whether \(x \ge 64 f\). If so it writes the 6 bits \(x \bmod 64\) and replaces
\(x\) by \(\lfloor x/64 \rfloor\). Then</p>
<div class='eqd'>\[ x \leftarrow \lfloor x/f \rfloor \cdot 64 + (x \bmod f) + c \]</div>
<p>To decode, \(s = x \bmod 64\) picks the symbol, the one with \(c \le s &lt; c + f\). Then</p>
<div class='eqd'>\[ x \leftarrow f \cdot \lfloor x/64 \rfloor + s - c \]</div>
<p>and if \(x &lt; 64\) the decoder reads 6 bits \(b\) back and sets \(x \leftarrow 64x + b\). A symbol costs about \(\log_2(64/f)\)
bits.</p>
"""),
    logic=T(r"""
<p>The macro performs one such step per clock cycle in seven pipeline stages:</p>
<ol class="steps">
<li>Read the state of the stream whose turn it is (a 16-to-1 selection). For decoding, find the symbol whose slots contain x mod 64.</li>
<li>Select the symbol's frequency and running sum. For encoding, test whether 6 bits must be written first.</li>
<li>Read an 8-bit reciprocal of f from a table.</li>
<li>Form the partial products of x and the reciprocal.</li>
<li>Add them into an estimate of the quotient x div f. For decoding, form the new state.</li>
<li>Multiply the quotient by f.</li>
<li>Subtract to get the remainder, correct the quotient if the estimate was one too small, form the new state and write it back.</li>
</ol>
<p>The division by f is the hard part of the encoder, and stages 3 to 7 exist for it. The reciprocal method was checked against true
division for all 262,144 pairs of state and frequency.</p>
<p>A state is read in stage 1 and written in stage 7. The macro holds 16 states and serves them in turn, so a state is not needed again
until 16 cycles later and the seven-cycle loop causes no conflict. The states are 16 × 12 bits in flip-flops, reset to 64.</p>
"""),
    circuit=T(r"""
<p>The macro is the smallest of the five. It was hardened in a square die of 28.6&nbsp;µm on a side (818.3&nbsp;µm²), with 3,185 cells,
placed and routed with no design-rule violations. The lanes place it with a footprint of 27.648 × 24.96&nbsp;µm (690&nbsp;µm²), and the
lane area shares use that footprint. The two sizes were not reconciled. In static timing with an ideal clock it reaches 2.177&nbsp;GHz at 0.70&nbsp;V and 0.954&nbsp;GHz at 0.50&nbsp;V.
This is the seven-stage 64ths macro, and it is the one in the routed lanes.</p>
<p>Two later versions exist as standalone macros and are in no routed lane. The coder cannot be clamped, so under the fixed clock
it is timed at 4.8σ. A re-pipelined 64ths macro with eight stages (34.02 × 34.02&nbsp;µm, 3,197 cells) raises the 4.8σ clock at
0.70&nbsp;V from 1.629 to 2.021&nbsp;GHz. The 1024ths coder, also eight stages, is 37.80 × 37.80&nbsp;µm (1,429&nbsp;µm²) with 5,292
cells and no design-rule violations. Static timing gives 2.736&nbsp;GHz at 0.70&nbsp;V and 1.320&nbsp;GHz at 0.50&nbsp;V, and
2.048&nbsp;GHz at 4.8σ at 0.70&nbsp;V. In timing simulation of the routed macro alone, 256 encode steps and 256 decode steps over
16 streams return every state to its start, at 2.40&nbsp;GHz at 0.70&nbsp;V and at 1.15&nbsp;GHz at 0.50&nbsp;V; it fails at
3.80&nbsp;GHz.</p>
<p>One 1024ths softmax and one 1024ths coder together take 2,343&nbsp;µm² more than the eleven-stage and eight-stage 64ths pair
(5,558 against 3,215&nbsp;µm²), and 5.01&nbsp;pJ more per nibble at 0.70&nbsp;V (1.83&nbsp;pJ at 0.50&nbsp;V) by static estimate.
The source states this as about 3.5% of the NC-1 lane tile and as 10.26&nbsp;W at 0.70&nbsp;V and 3.74&nbsp;W at 0.50&nbsp;V over a
whole chip at 1,024&nbsp;GB/s. The area figure counts one softmax and one coder per lane; an NC-1 or NC-2 lane holds four of each
and the other lanes two. The routed lane areas do not include it, and whether the 1&nbsp;TB/s power roll-up includes the energy is
not stated.</p>
<p>In the earlier stimulus runs, whose input vectors were computed in software from the general-corpus NC-1 model on excerpts of six
CPU-memory workloads and whose clocks are those of the earlier roll-up, each seven-stage macro uses 1.28&nbsp;pJ per cycle at 0.70&nbsp;V and 2.00&nbsp;GHz. The coder's inputs in those runs come from a
software softmax of those vectors. The four of the NC-1 lane use
5.11&nbsp;pJ together, 8.1% of the lane. At 0.50&nbsp;V and 0.595&nbsp;GHz each uses 0.61&nbsp;pJ. The clock network takes 54.1% of the
macro's energy at 0.70&nbsp;V, because most of the macro is registers, and glitches take 8.0%.</p>
<p>At the selected supply one pass through the seven-stage macro takes [[f entropy-coder.lat.{dp}.{v}]].</p>
<p>The data path is not a table-based ANS coder. Table-based ANS looks the next state up in a
table. This data path computes it with a division, which is the range variant of ANS.</p>
"""),
    notes=T(r"""
<p>[[meas]] The reference sizes are the output of the software binary arithmetic coder, whose decoder reproduces the input exactly. The
size of a block is the smaller of the coder's output and the raw block, plus a header.</p>
<p>[[meas]] The cost of the hardware coder was measured with a software model that is bit-exact to the hardware arithmetic: integer
tables, the integer softmax and the range-ANS step, with probabilities in 64ths, 256ths or 1024ths. It encoded and decoded
27,658,998 blocks (25.18&nbsp;GB) on all five design points with no mismatch. The table under the diagram gives the results. The
64ths coder has a floor of 0.7705 bits per byte. On workloads held out of training the sizes are estimates, built from the
floating-point result and the coder's cost measured on one fold.</p>
<p>[[meas]] The seven-stage macro matches its RTL description bit for bit on 100 test vectors in simulation with back-annotated
delays. In the NC-1 round-trip simulation, four of these routed macros encode six 512&nbsp;B pages and decode them again without
error, at 0.70&nbsp;V and 1.00&nbsp;GHz. That simulation is the only one above macro level that compresses and decompresses data,
and it uses the 64ths coder.</p>
<p>[[none]] The 1024ths coder is in no routed lane, bank or chip. Every compression figure that uses it describes hardware that is
specified and hardened as a macro, and not integrated.</p>
"""),
    facts=[("In the reference numbers", "entropy-coder.used"), ("Macros placed in the lane", "entropy-coder.placed.{dp}", "64ths, 7 stages"),
           ("Share of lane area", "entropy-coder.share.{dp}", "placement footprints"), ("Macro", "entropy-coder.area"),
           ("State", "entropy-coder.state"),
           ("Time through the macro", "entropy-coder.lat.{dp}.{v}", "model: 7 stages ÷ the modelled lane clock of this design point"),
           ("1024ths version", "entropy-coder.m1024", "standalone macro; not in any routed lane"),
           ("Fastest clock, static timing", "entropy-coder.fmax.{v}", "ideal clock; no 0.55 V corner exists"),
           ("Energy per cycle, static estimate", "entropy-coder.e.{v}", "assumed switching activity 0.25"),
           ("Energy per cycle, with stimulus", "entropy-coder.vcd.{v}", STIM_NOTE)],
)

# Bits per byte with each coder, from the bit-exact software model of the hardware arithmetic (no rows clamped, original models,
# workloads seen in training). Columns: floating point + arithmetic coder, integer tables + arithmetic coder, 64ths, 256ths, 1024ths.
LADDER = {
    "CPU-memory corpus, 512 B blocks": [("3.6849", "3.7226", "4.0558 (1.97×)", "3.8019 (2.10×)", "3.7639 (2.13×)"),
                                        ("3.3968", "3.4125", "3.7986 (2.11×)", "3.4903 (2.29×)", "3.4493 (2.32×)"),
                                        ("2.8836", "2.8839", "3.3635 (2.38×)", "2.9938 (2.67×)", "2.9333 (2.73×)"),
                                        ("2.5800", "2.5805", "3.1116 (2.57×)", "2.7003 (2.96×)", "2.6326 (3.04×)"),
                                        ("2.3997", "2.3999", "2.9595 (2.70×)", "2.5285 (3.16×)", "2.4546 (3.26×)")],
    "GPU-memory corpus, 512 B blocks": [("5.8758", "5.8978", "6.1511 (1.30×)", "5.9468", "5.9348 (1.35×)"),
                                        ("5.7248", "5.7356", "6.0129 (1.33×)", "5.7989", "5.7765 (1.38×)"),
                                        ("5.3299", "5.3301", "5.7019 (1.40×)", "5.4076", "5.3761 (1.49×)"),
                                        ("5.1847", "5.1847", "5.5785 (1.43×)", "5.2691", "5.2327 (1.53×)"),
                                        ("5.0922", "5.0922", "5.4997 (1.45×)", "5.1787", "5.1412 (1.56×)")],
    "CPU-memory corpus, 4 KB blocks": [("3.5372", "3.5713", "3.9028 (2.05×)", "3.6377", "3.5893 (2.23×)"),
                                       ("3.2315", "3.2449", "3.6298", "3.3105", "3.2583 (2.46×)"),
                                       ("2.7499", "2.7502", "3.2283", "2.8511", "2.7781 (2.88×)"),
                                       ("2.4568", "2.4573", "2.9862", "2.5676", "2.4875 (3.22×)"),
                                       ("2.2913", "2.2917", "2.8454", "2.4093", "2.3237 (3.44×)")],
}


def coder_ladder():
    head = ["Design point", "Floating point, arithmetic coder", "Integer tables, arithmetic coder", "64ths coder (in the routed lanes)",
            "256ths coder", "1024ths coder (standalone macros)"]
    out = ""
    for title, rows in LADDER.items():
        t = table(head, [[DPS[dp]["name"]] + list(r) for dp, r in zip(ALL, rows)], row_dp=list(ALL))
        out += f'<p class="hint" style="margin-top:.9rem"><b>{title}</b></p>{t}'
    return section("What each coder costs in bits per byte",
                   "Bits per byte from a software model that is bit-exact to the hardware arithmetic, on workloads seen in training, with "
                   "no rows clamped. The ratio in brackets is 8 divided by the bits per byte, with no reserve for metadata. The routed lanes "
                   "hold the 64ths coder. The 1024ths softmax and coder exist as standalone macros and are in no routed lane. Click a row to "
                   "select that design point.", out)


# ================================================================ nodes
G = D.build()

M = {  # monograph sections these nodes point to
    "ml-ternary": "Ternary weights and four-bit activations", "ml-hash-attn": "Hash-indexed attention in constant time",
    "ml-layer": "The recurrent-then-parallel layer", "ml-coding": "Output coding, zero-skip and direct copy",
    "ml-origin": "From a language model to a hard-wired predictor", "cir-macros": "Hardened macros", "cir-sram": "Memories",
    "uarch-lane": "The lane pipeline", "uarch-bitpar": "Bit-parallel versus bit-serial", "uarch-rollup": "Area, power and latency roll-up",
    "signoff-gls": "Timing-annotated gate-level simulation", "signoff-power": "Stimulus-based power", "signoff-bugs": "Five bugs caught before silicon",
}


def mono(*ids):
    return [(i, M[i]) for i in ids]


HASH_ONLY = "{} is part of NC-3, NC-4 and NC-5 only. Select one of them above to see it."
NO_OUTLINE = "The lane of this design point places no outline for this block."


def nodes():
    N = []

    N.append(Node(
        "lane", "One codec lane", "uarch", parent="bank", crumb="Lane", dp_dependent=True, v_dependent=True,
        diagram=lambda dp: G[f"x-lane-{dp}"], layout=level_view("lane"), stage_extra=placed_table(),
        mono=mono("uarch-lane", "uarch-rollup", "signoff-gls", "signoff-power"), **LANE))

    n = Node("embedding", "Context embedding", "ml", parent="lane", dp_dependent=True,
             diagram=lambda dp: D.embedding_lean(dp) if dp in LEAN else D.embedding_hash(dp),
             layout=block_layout(("rom",), memory=True), mono=mono("ml-layer", "cir-sram"), **EMBEDDING)
    N.append(n)

    n = Node("causal-conv", "Causal convolution", "ml", parent="lane", dp_dependent=True, diagram=per(D.causal_conv, HASH),
             mono=mono("ml-layer", "ml-origin"), **CONV)
    n.missing = {"diagram": HASH_ONLY.format("The causal convolution")}
    N.append(n)

    n = Node("mingru", "MinGRU recurrent state", "ml", parent="lane", dp_dependent=True, diagram=per(D.mingru, HASH),
             mono=mono("ml-layer", "ml-origin"), **MINGRU)
    n.missing = {"diagram": HASH_ONLY.format("The MinGRU state")}
    N.append(n)

    n = Node("hash-attention", "Hash attention", "ml", parent="lane", dp_dependent=True, diagram=per(D.hash_attention, HASH),
             stage_extra=(fig("A worked trace", "Five steps of one head with a toy table of 8 slots. At each step the head writes this step's value "
                              "at the previous step's key and then reads at this step's key. The read at step 3 returns the value that followed "
                              "key 5 the last time it occurred.", D.hash_trace())
                          + fig("Against softmax attention", "Softmax attention compares the query with every earlier position, so its work grows "
                                "along the block. Hash attention makes one write and one read per head at every position.", D.hash_vs_softmax())
                          + hash_sizes()),
             mono=mono("ml-hash-attn", "ml-layer", "cir-sram"), **HASHATT)
    n.missing = {"diagram": HASH_ONLY.format("Hash attention")}
    N.append(n)

    n = Node("state-memory", "Hash and state memory", "cir", parent="lane", dp_dependent=True, diagram=per(D.state_memory, HASH),
             layout=block_layout(("sram_hfv3", "sram_rec"), memory=True), mono=mono("cir-sram", "ml-hash-attn"), **STATEMEM)
    n.missing = {"diagram": "NC-1 and NC-2 keep only copy tables and a 32-byte history per stream, shown under direct copy. "
                            "Select NC-3, NC-4 or NC-5 above to see the hash and state memory.",
                 "layout": "NC-1 and NC-2 place no hash or state memory. Their copy tables are shown under direct copy."}
    N.append(n)

    N.append(Node("ffn", "Feed-forward network", "ml", parent="lane", dp_dependent=True, diagram=D.ffn,
                  mono=mono("ml-ternary", "cir-macros", "uarch-bitpar"), **FFN))

    n = Node("zero-skip", "Zero-skip", "ml", parent="lane", dp_dependent=True, diagram=per(D.zero_skip, HASH),
             mono=mono("ml-coding", "uarch-bitpar"), **ZEROSKIP)
    n.missing = {"diagram": "NC-1 and NC-2 were trained without the chunk penalty and have no zero-skip. Select NC-3, NC-4 or NC-5 above to see it."}
    N.append(n)

    N.append(Node("exactnorm", "Normaliser (ExactNorm)", "cir", parent="lane", dp_dependent=True, v_dependent=True, diagram=D.exactnorm(),
                  layout=block_layout(("blk_exactnorm",)), mono=mono("cir-macros", "ml-layer", "signoff-power"), **EXACTNORM))

    n = Node("direct-copy", "Direct copy", "ml", parent="lane", dp_dependent=True, diagram=D.direct_copy,
             layout=block_layout(("sram_copy", "sram_hfv3"), memory=True),
             stage_extra=fig("Local candidates", "A second source of candidates that needs no table. They vote in the same way as copy "
                             "candidates, each with its own gate from the head. The figure shows the guesses for one byte t. For the second byte of an "
                             "NC-1 or NC-2 pair the ten bytes are the same and the straight-line guesses use spacings 2, 4, 8 and 16 counted "
                             "from that byte.", D.local_candidates()),
             mono=mono("ml-coding", "cir-sram"), **DIRECTCOPY)
    n.missing = {"layout": NO_OUTLINE}
    N.append(n)

    N.append(Node("nibble-softmax", "Nibble softmax", "cir", parent="lane", dp_dependent=True, v_dependent=True,
                  diagram=lambda dp: D.nibble_softmax() if dp in LEAN else D.softmax256(dp),
                  layout=block_layout(("blk_nibble_softmax",)), mono=mono("ml-coding", "cir-macros", "signoff-power"), **NIBBLE))

    N.append(Node("entropy-coder", "Entropy coder", "cir", parent="lane", dp_dependent=True, v_dependent=True, diagram=D.entropy_coder(),
                  stage_extra=coder_ladder(), layout=block_layout(("blk_tans",)), mono=mono("ml-coding", "cir-macros", "signoff-bugs"), **CODER))
    return N
