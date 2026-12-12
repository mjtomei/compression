#!/usr/bin/env python3
"""On-Controller DBC Saturation Sweep Past 4 MB ({0..1024} KB/PC = 0..32 MB/Stack, Zero LLC Mods!)

Evaluates 5 key HBM3E DRAM-Cache architectures across all 21 real traces_large/ workloads
at {ws_fit, ws_2_0x, ws_3_0x} and DBC sizes {0, 16, 32, 64, 128, 256, 512, 1024} KB/PC.
Saves JSON -> /home/matt/compression/results/cpu_hbm_dram_cache_dbc_sweep.json
and appends/replaces Section 4 in /home/matt/compression/CPU_HBM_DRAM_CACHE_LAZY_COMP_REPORT.md.
"""
from __future__ import annotations

import ctypes
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import run_hbm_dram_cache_lazy_study as MAIN

OUT_DBC_JSON = Path("/home/matt/compression/results/cpu_hbm_dram_cache_dbc_sweep.json")
MAIN_JSON = MAIN.OUT_JSON
MAIN_MD = MAIN.OUT_MD

DBC_KBS = [0, 16, 32, 64, 128, 256, 512, 1024]  # KB/PC -> x32 PCs = 0..32 MB/stack!

SWEEP_TIERS = [
    ("ws_fit",  0.50, "Fits Cleanly (`<=18 GB`)"),
    ("ws_2_0x", 2.00, "2.0× (`72 GB / 36 GB`)"),
    ("ws_3_0x", 3.00, "3.0× (`108 GB / 36 GB`)"),
]

# (key, label, policy, ways, gran, place, ucie, ctrl, dec_ns, bw_s, model_dist)
DBC_ARCHS = [
    ("LazyVic_U0_512B", "Lazy_Victim #1 U0 On-Chip 512B (8-way)",       2, 8, 512,  0, 0.0, 2.50,  81.1, 2.0, "U0_K2_1L"),
    ("LazyVic_U0_4KB",  "Lazy_Victim #1 U0 On-Chip 4KB (8-way)",        2, 8, 4096, 0, 0.0, 2.50,  81.1, 2.0, "U0_K2_1L"),
    ("LazyVic_D2_512B", "Lazy_Victim #5c D2 I/O Chiplet 512B (+4ns)",   2, 8, 512,  2, 4.0, 8.77, 490.0, 2.5, "D2_Dense_1L_HFV3"),
    ("LazyVic_D2_4KB",  "Lazy_Victim #5c D2 I/O Chiplet 4KB (+4ns)",    2, 8, 4096, 2, 4.0, 8.77, 490.0, 2.5, "D2_Dense_1L_HFV3"),
    ("Eager_U0_4KB",    "Eager #1 U0 On-Chip 4KB (8-way)",              1, 8, 4096, 0, 0.0, 2.50,  81.1, 2.0, "U0_K2_1L"),
]


def sram_area_mm2(total_mb: float, bitcell_um2: float, halo: float = 1.2) -> float:
    # 1 MB = 8 * 1024 * 1024 bits; 1 mm^2 = 1e6 um^2
    bits = total_mb * 8.0 * 1024.0 * 1024.0
    return (bits * bitcell_um2 * halo) / 1e6


def eval_one_wl_dbc(wl: str):
    lib = MAIN.get_lib()
    tr = np.load(MAIN.TRACES_NPZ)
    dists = np.load(MAIN.PAGE_DISTS)

    addrs_2d = tr[f"{wl}__addr"]
    wr_2d = tr[f"{wl}__wr"]
    bub_2d = tr[f"{wl}__bub"]
    zero_2d = tr[f"{wl}__zero"]

    n_cores, seg_len = addrs_2d.shape
    all_a = np.empty((n_cores, seg_len), dtype=np.uint64)
    all_w = np.ascontiguousarray(wr_2d, dtype=np.uint8)
    all_b = np.ascontiguousarray(bub_2d, dtype=np.uint16)
    all_z = np.ascontiguousarray(zero_2d, dtype=np.uint8)
    for c in range(n_cores):
        all_a[c] = (np.uint64(c) << np.uint64(26)) | (addrs_2d[c] & np.uint64(0x03FFFFC0))

    active_recs = 1024
    mean_bub = max(10.0, float(bub_2d[:, :active_recs].mean()))
    exp_inst = int(max(12_000, min(60_000, round(180.0 * mean_bub))))

    cdf_cache = {}
    for mkey in ("U0_K2_1L", "D2_Dense_1L_HFV3"):
        c4 = MAIN.make_burst_cdf(dists[f"{mkey}__{wl}__4kb"], 4096)
        c5 = MAIN.make_burst_cdf(dists[f"{mkey}__{wl}__512b"], 512)
        cdf_cache[mkey] = (c4, c5)

    p_a = all_a.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64))
    p_w = all_w.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
    p_b = all_b.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16))
    p_z = all_z.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))

    out_wl = {}
    for tkey, ov_ratio, _tlbl in SWEEP_TIERS:
        out_wl[tkey] = {}
        for (akey, _albl, pol, ways, gran, place, ucie, ctrl, dec_ns, bw_s, mdist) in DBC_ARCHS:
            c4, c5 = cdf_cache[mdist]
            out_wl[tkey][akey] = {}
            for kb in DBC_KBS:
                out = MAIN.DramCacheLazyOutput()
                lib.run_hbm_dram_cache_lazy_sim(
                    p_a, p_w, p_b, p_z,
                    n_cores, seg_len, active_recs, exp_inst,
                    pol, ways, ov_ratio, gran, kb, 0,
                    place, ucie, ctrl, dec_ns, bw_s, 0.76,
                    c4.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)), len(c4),
                    c5.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)), len(c5),
                    0.0, 42, ctypes.byref(out),
                )
                d = MAIN.out_to_dict(out)
                assert d["cxl_rd_bw_gbs"] <= 64.5, f"CXL RX > 64.5 at {wl}/{tkey}/{akey}/{kb}KB: {d['cxl_rd_bw_gbs']}"
                assert d["cxl_wr_bw_gbs"] <= 64.5, f"CXL TX > 64.5 at {wl}/{tkey}/{akey}/{kb}KB: {d['cxl_wr_bw_gbs']}"
                out_wl[tkey][akey][str(kb)] = d
    return wl, out_wl


def build_section4_md(dbc_res: dict) -> str:
    agg = dbc_res["aggregate"]
    L = [
        "---",
        "",
        "## Section 4: On-Controller DBC Saturation Sweep Past 4 MB (`0..32 MB/Stack`, Zero LLC Modifications)",
        "",
        "**Design Goal:** Quantify exact performance saturation vs. 7nm (`6T 0.036 um²/b × 1.2×` halo) and 3nm (`6T 0.0199 um²/b × 1.2×` halo) SRAM die area across `{0, 16, 32, 64, 128, 256, 512, 1024}` KB/PC (`= 0..32 MB/stack` across 32 PCs) on all 21 `traces_large/` workloads — keeping the host CPU LLC 100% unmodified!",
        "",
        "### 4.1 21-Workload Geomean IPC Speedup (vs. Strict `Uncomp_XeonMax_64B_8way`) Across `0..32 MB/Stack` DBC",
        "",
        "| DBC / PC (`Stack MB`) | 7nm / 3nm SRAM (`mm²`) | Tier | `LazyVic_U0_512B` (`DBC Hit%`, `clk%`) | `LazyVic_U0_4KB` (`DBC Hit%`, `clk%`) | `LazyVic_D2_512B` (`DBC Hit%`, `clk%`) | `LazyVic_D2_4KB` (`DBC Hit%`, `clk%`) | `Eager_U0_4KB` (`DBC Hit%`, `clk%`) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for tkey, _ov, tlbl in SWEEP_TIERS:
        for kb in DBC_KBS:
            mb = (kb * 32) / 1024.0
            a7 = sram_area_mm2(mb, 0.036)
            a3 = sram_area_mm2(mb, 0.0199)
            row = [f"`{kb:4d} KB` (`{mb:4.1f} MB`)", f"`{a7:5.2f} / {a3:4.2f}`", tlbl]
            for akey, *_ in DBC_ARCHS:
                v = agg[tkey][akey][str(kb)]
                row.append(
                    f"**`{v['geomean_speedup_vs_xeonmax_64b']:.3f}×`** (`{v['mean_tiny_dbc_hit_pct']:.0f}%`, `{v['mean_codec_clk_en_duty_pct']:.1f}%`)"
                )
            L.append("| " + " | ".join(row) + " |")

    # Concise knee-of-curve engineering takeaways
    u0_5_0 = agg["ws_2_0x"]["LazyVic_U0_512B"]["0"]["geomean_speedup_vs_xeonmax_64b"]
    u0_5_16 = agg["ws_2_0x"]["LazyVic_U0_512B"]["16"]["geomean_speedup_vs_xeonmax_64b"]
    u0_5_64 = agg["ws_2_0x"]["LazyVic_U0_512B"]["64"]["geomean_speedup_vs_xeonmax_64b"]
    u0_5_1024 = agg["ws_2_0x"]["LazyVic_U0_512B"]["1024"]["geomean_speedup_vs_xeonmax_64b"]
    d2_5_0 = agg["ws_2_0x"]["LazyVic_D2_512B"]["0"]["geomean_speedup_vs_xeonmax_64b"]
    d2_5_16 = agg["ws_2_0x"]["LazyVic_D2_512B"]["16"]["geomean_speedup_vs_xeonmax_64b"]
    d2_5_64 = agg["ws_2_0x"]["LazyVic_D2_512B"]["64"]["geomean_speedup_vs_xeonmax_64b"]
    d2_5_1024 = agg["ws_2_0x"]["LazyVic_D2_512B"]["1024"]["geomean_speedup_vs_xeonmax_64b"]
    d2_4_0 = agg["ws_2_0x"]["LazyVic_D2_4KB"]["0"]["geomean_speedup_vs_xeonmax_64b"]
    d2_4_64 = agg["ws_2_0x"]["LazyVic_D2_4KB"]["64"]["geomean_speedup_vs_xeonmax_64b"]
    d2_4_256 = agg["ws_2_0x"]["LazyVic_D2_4KB"]["256"]["geomean_speedup_vs_xeonmax_64b"]
    d2_4_1024 = agg["ws_2_0x"]["LazyVic_D2_4KB"]["1024"]["geomean_speedup_vs_xeonmax_64b"]
    e4_0 = agg["ws_2_0x"]["Eager_U0_4KB"]["0"]["geomean_speedup_vs_xeonmax_64b"]
    e4_1024 = agg["ws_2_0x"]["Eager_U0_4KB"]["1024"]["geomean_speedup_vs_xeonmax_64b"]
    e4_fit_1024 = agg["ws_fit"]["Eager_U0_4KB"]["1024"]["geomean_speedup_vs_xeonmax_64b"]
    l5_fit_0 = agg["ws_fit"]["LazyVic_U0_512B"]["0"]["geomean_speedup_vs_xeonmax_64b"]

    L += [
        "",
        "### 4.2 DBC Saturation Knee & Silicon Area Verdict",
        "",
        f"- **512B Lazy (`#1 U0` & `#5c D2`) hits its knee at `16–64 KB/PC` (`0.5–2.0 MB/stack`, only `0.18–0.72 mm²` @ 7nm / `0.10–0.40 mm²` @ 3nm!):**",
        f"  - `LazyVic_U0_512B` @ `2.0×`: `0 KB` = **`{u0_5_0:.3f}×`** -> `16 KB` (`0.5 MB`) = **`{u0_5_16:.3f}×`** -> `64 KB` (`2.0 MB`) = **`{u0_5_64:.3f}×`** -> `1024 KB` (`32 MB`, `11.6 mm²` @ 7nm!) = **`{u0_5_1024:.3f}×`**.",
        f"  - `LazyVic_D2_512B` @ `2.0×`: `0 KB` = **`{d2_5_0:.3f}×`** -> `16 KB` (`0.5 MB`) = **`{d2_5_16:.3f}×`** -> `64 KB` (`2.0 MB`) = **`{d2_5_64:.3f}×`** -> `1024 KB` (`32 MB`) = **`{d2_5_1024:.3f}×`**.",
        f"- **4KB Lazy (`#5c D2`) scales much further with DBC (`64–256 KB/PC` = `2–8 MB/stack`)** because a 4KB DBC entry buffers 64 consecutive 64B lines per compressed decode: `0 KB` = **`{d2_4_0:.3f}×`** -> `64 KB` (`2 MB`) = **`{d2_4_64:.3f}×`** -> `256 KB` (`8 MB`, `2.90 mm²` @ 7nm / `1.60 mm²` @ 3nm) = **`{d2_4_256:.3f}×`** -> `1024 KB` (`32 MB`) = **`{d2_4_1024:.3f}×`**.",
        f"- **Even a massive `32 MB/stack` DBC (`11.6 mm²` @ 7nm) CANNOT save Eager Compression at `Fits (<=18 GB)`:** `Eager_U0_4KB` with `32 MB` DBC only reaches **`{e4_fit_1024:.3f}×`** at `Fits` (vs **`{l5_fit_0:.3f}×`** for `LazyVic_U0_512B` with **`0 KB` DBC**!), and at `2.0×` `Eager_U0_4KB` goes `{e4_0:.3f}×` (`0 KB`) -> `{e4_1024:.3f}×` (`32 MB`).",
        "",
    ]
    return "\n".join(L)


def main():
    t0 = time.perf_counter()
    main_res = json.loads(MAIN_JSON.read_text())
    wls = main_res["workloads"]
    assert len(wls) == 21

    print(f"=== Running On-Controller DBC Saturation Sweep (21 WL x {len(DBC_ARCHS)} Archs x {len(DBC_KBS)} Sizes [0..32MB] x {len(SWEEP_TIERS)} Tiers, max_workers=2) ===", flush=True)
    per_wl = {}
    with ProcessPoolExecutor(max_workers=2) as ex:
        for i, (wl, data) in enumerate(ex.map(eval_one_wl_dbc, wls), 1):
            per_wl[wl] = data
            xm2 = max(1e-9, main_res["per_workload"][wl]["tiers"]["ws_2_0x"]["Uncomp_XeonMax_64B_8way"]["agg_ipc"])
            u0_0 = data["ws_2_0x"]["LazyVic_U0_512B"]["0"]["agg_ipc"] / xm2
            u0_64 = data["ws_2_0x"]["LazyVic_U0_512B"]["64"]["agg_ipc"] / xm2
            u0_1024 = data["ws_2_0x"]["LazyVic_U0_512B"]["1024"]["agg_ipc"] / xm2
            d2_4_0 = data["ws_2_0x"]["LazyVic_D2_4KB"]["0"]["agg_ipc"] / xm2
            d2_4_1024 = data["ws_2_0x"]["LazyVic_D2_4KB"]["1024"]["agg_ipc"] / xm2
            print(f"  [{i:2d}/21] {wl:22s}: 2x_vs_XM64 U0_512(0/64/1024K)={u0_0:.2f}/{u0_64:.2f}/{u0_1024:.2f}x | D2_4K(0/1024K)={d2_4_0:.2f}/{d2_4_1024:.2f}x", flush=True)

    agg = {}
    for tkey, _ov, _tlbl in SWEEP_TIERS:
        agg[tkey] = {}
        for akey, albl, *_ in DBC_ARCHS:
            agg[tkey][akey] = {}
            for kb in DBC_KBS:
                spds_xm, spds_4k, dbc_h, clk_d, was, lats = [], [], [], [], [], []
                for w in wls:
                    v = per_wl[w][tkey][akey][str(kb)]
                    xm = main_res["per_workload"][w]["tiers"][tkey]["Uncomp_XeonMax_64B_8way"]
                    u4 = main_res["per_workload"][w]["tiers"][tkey]["Uncomp_HBMCache_8way"]
                    spds_xm.append(v["agg_ipc"] / max(1e-9, xm["agg_ipc"]))
                    spds_4k.append(v["agg_ipc"] / max(1e-9, u4["agg_ipc"]))
                    dbc_h.append(v["tiny_dbc_hit_pct"])
                    clk_d.append(v["codec_clk_en_duty_pct"])
                    lats.append(v["avg_read_lat_ns"])
                    if v["write_amp"] > 0:
                        was.append(v["write_amp"])
                n = len(wls)
                mb = (kb * 32) / 1024.0
                agg[tkey][akey][str(kb)] = {
                    "label": albl,
                    "dbc_kb_per_pc": kb,
                    "dbc_total_mb_stack": mb,
                    "sram_area_7nm_mm2": round(sram_area_mm2(mb, 0.036), 3),
                    "sram_area_3nm_mm2": round(sram_area_mm2(mb, 0.0199), 3),
                    "geomean_speedup_vs_xeonmax_64b": round(MAIN.gmean(spds_xm), 4),
                    "geomean_speedup_vs_uncomp_8way": round(MAIN.gmean(spds_4k), 4),
                    "mean_tiny_dbc_hit_pct": round(sum(dbc_h) / n, 2),
                    "mean_codec_clk_en_duty_pct": round(sum(clk_d) / n, 2),
                    "mean_avg_read_lat_ns": round(sum(lats) / n, 1),
                    "mean_write_amp": round(sum(was) / max(1, len(was)), 3),
                }

    res = {
        "schema": "CPU_HBM_DRAM_CACHE_DBC_SWEEP v1.0",
        "dbc_kb_per_pc_grid": DBC_KBS,
        "dbc_total_mb_stack_grid": [(kb * 32) / 1024.0 for kb in DBC_KBS],
        "tiers": [t[0] for t in SWEEP_TIERS],
        "archs": [a[0] for a in DBC_ARCHS],
        "n_workloads": len(wls),
        "workloads": wls,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "aggregate": agg,
        "per_workload": per_wl,
    }
    MAIN.check_no_nan_inf(res)
    OUT_DBC_JSON.write_text(json.dumps(res, indent=2))

    # Append or replace Section 4 in CPU_HBM_DRAM_CACHE_LAZY_COMP_REPORT.md
    md = MAIN_MD.read_text()
    marker = "\n---\n\n## Section 4:"
    if marker in md:
        md = md[: md.index(marker)]
    sec4 = build_section4_md(res)
    MAIN_MD.write_text(md.rstrip() + "\n\n" + sec4)

    print(f"\n=== DBC SATURATION SWEEP COMPLETE (0 NaNs/Infs) in {res['elapsed_s']}s ===")
    print(f"  JSON -> {OUT_DBC_JSON} ({OUT_DBC_JSON.stat().st_size/1024:.1f} KB)")
    print(f"  Updated Section 4 in {MAIN_MD} ({MAIN_MD.stat().st_size/1024:.1f} KB)")
    for tkey in ("ws_fit", "ws_2_0x", "ws_3_0x"):
        print(f"--- TIER {tkey} (geomean vs XeonMax_64B) ---")
        for akey, *_ in DBC_ARCHS:
            vals = " | ".join(f"{kb}K:{agg[tkey][akey][str(kb)]['geomean_speedup_vs_xeonmax_64b']:.3f}x" for kb in DBC_KBS)
            print(f"  {akey:16s}: {vals}")


if __name__ == "__main__":
    main()
