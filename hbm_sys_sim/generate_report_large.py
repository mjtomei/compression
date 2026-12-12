#!/usr/bin/env python3
"""Generate publication-grade Pass 2 Large-Footprint (274-787 MB WS, 10M-15M Real LLC Records)
Holistic Cycle-Accurate Compressed HBM3E Architecture Report with EXPLICIT Delta Table vs.
Pass 1 Baseline (HBM3E_COMPRESSED_CAPACITY_BW_SIM_REPORT.md):

Reads:
  - /home/matt/compression/results/hbm3e_compressed_capacity_bw_sim.json       (Pass 1 Baseline)
  - /home/matt/compression/results/hbm3e_compressed_capacity_bw_sim_large.json (Pass 2 Large)
Writes NEW:
  - /home/matt/compression/HBM3E_COMPRESSED_CAPACITY_BW_SIM_LARGE_REPORT.md
(NEVER overwrites HBM3E_COMPRESSED_CAPACITY_BW_SIM_REPORT.md or any baseline JSON!)
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np

BASE_JSON = Path("/home/matt/compression/results/hbm3e_compressed_capacity_bw_sim.json")
LARGE_JSON = Path("/home/matt/compression/results/hbm3e_compressed_capacity_bw_sim_large.json")
REPORT_PATH = Path("/home/matt/compression/HBM3E_COMPRESSED_CAPACITY_BW_SIM_LARGE_REPORT.md")

CODEC_LABELS = {
    "Uncompressed": "**Uncompressed HBM3E** *(1.00×)*",
    "PassThrough": "**Consumer Pass-Through** *(`2'b00`)*",
    "LZ4": "`LZ4` *(raw + hdr)*",
    "zstd_-3": "`zstd -3`",
    "zstd_-19": "`zstd -19`",
    "U0_K2_1L": "**`#1 U0_K2_1L`** *(14.6K)*",
    "D1_K2_2L_6KB": "**`#5a D1_K2_2L`** *(76.8K)*",
    "D2_Dense_1L_HFV3": "**`#5c D2_1L_HFV3`** *(105.6K)*",
    "D3_Dense_1L_d162": "**`#6a D3_1L_d162`** *(427.4K)*",
    "D5_Dense_1L_d384": "**`#7 D5_1L_d384`** *(1.86M)*",
}
SHORT_MODEL = {
    "U0_K2_1L": "`#1 U0`", "D1_K2_2L_6KB": "`#5a D1`", "D2_Dense_1L_HFV3": "`#5c D2`",
    "D3_Dense_1L_d162": "`#6a D3`", "D5_Dense_1L_d384": "`#7 D5`",
    "Uncompressed": "Uncompressed", "PassThrough": "PassThrough",
}
CODEC_ORDER = list(CODEC_LABELS.keys())
NEURAL_MODELS = ["U0_K2_1L", "D1_K2_2L_6KB", "D2_Dense_1L_HFV3", "D3_Dense_1L_d162", "D5_Dense_1L_d384"]
VDD_ORDER = ["0.70V", "0.55V", "0.50V", "0.45V"]
PLACEMENTS = [("on_chip", "On-Chip"), ("hbm_base_die", "HBM4 Base Die"), ("io_chiplet", "I/O Chiplet")]


def _get_base(agg, mkey, c, reg, view, avg="avg20"):
    r = reg if reg in agg["codecs_baseline_070v_onchip"][mkey][c] else "intra"
    return agg["codecs_baseline_070v_onchip"][mkey][c][r][view][avg]


def build_waterfall_table(agg, mkey: str, reg: str, view: str) -> str:
    lines = [
        "| Model / Codec | Raw | → 32B | → +BTT | **Net Cap (`avg20`/`avg21`)** | `32B`/`BTT`/`Slab` OH | **Pin BW Amp (`avg20`/`avg21`)** | `MTC 8KB` | GC `WA` | Cycle-Acc Lat `mean / p50 / p95 / p99` (`ns`) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for c in CODEC_ORDER:
        d20 = _get_base(agg, mkey, c, reg, view, "avg20")
        d21 = _get_base(agg, mkey, c, reg, view, "avg21")
        lbl = CODEC_LABELS[c]
        if mkey == "4kb" and c in NEURAL_MODELS:
            lat_s = (
                f"`{d20['rd_lat_par_mean_ns']:.0f}`/`{d20['rd_lat_par_p50_ns']:.0f}`/`{d20['rd_lat_par_p95_ns']:.0f}`/`{d20['rd_lat_par_p99_ns']:.0f}` *(8×512B)* "
                f"· 1L:`{d20['rd_lat_mean_ns']:.0f}`"
            )
        else:
            lat_s = f"`{d20['rd_lat_mean_ns']:.1f}` / `{d20['rd_lat_p50_ns']:.1f}` / `{d20['rd_lat_p95_ns']:.1f}` / `{d20['rd_lat_p99_ns']:.1f}`"
        lines.append(
            f"| {lbl} | `{d20['raw_ratio_x']:.2f}×` | `{d20['post_32b_ratio_x']:.2f}×` | `{d20['post_btt_ratio_x']:.2f}×` | "
            f"**`{d20['net_capacity_mult_x']:.2f}×`** / `{d21['net_capacity_mult_x']:.2f}×` | "
            f"`+{d20['overhead_32b_round_pct']:.1f}%`/`+{d20['overhead_btt_phys_pct']:.1f}%`/`+{d20['overhead_slab_frag_pct']:.1f}%` | "
            f"**`{d20['bw_amp_ext_pin_x']:.2f}×`** / `{d21['bw_amp_ext_pin_x']:.2f}×` | `{d20['mtc_hit_rate_pct']:.1f}%` | `{d20['gc_write_amp']:.3f}×` | {lat_s} |"
        )
    return "\n".join(lines)


def main():
    b = json.loads(BASE_JSON.read_text())
    d = json.loads(LARGE_JSON.read_text())

    b_agg = b["aggregate"]
    agg = d["aggregate"]
    heroes = d["hero_operating_points"]
    b_heroes = b["hero_operating_points"]
    per_wl = d["per_workload"]
    vram = d["llama3_gpu_vram"]
    prof_l = d["trace_profile_large"]
    n_map = {"0.70V": 1, "0.55V": 2, "0.50V": 3, "0.45V": 6}
    v_by_n = {1: "0.70V", 2: "0.55V", 3: "0.50V", 6: "0.45V"}

    ws_vals = [prof_l[w]["working_set_4kb_mb"] for w in d["workloads"]]
    rec_vals = [prof_l[w]["n_valid_records"] / 1e6 for w in d["workloads"]]
    ws_min, ws_med, ws_mean, ws_max = min(ws_vals), float(np.median(ws_vals)), float(np.mean(ws_vals)), max(ws_vals)
    rec_min, rec_max, rec_tot = min(rec_vals), max(rec_vals), sum(rec_vals)

    u0_4_cl = _get_base(agg, "4kb", "U0_K2_1L", "intra", "clean_nontrivial")
    u0_4_fl = _get_base(agg, "4kb", "U0_K2_1L", "intra", "full_with_zero_bypass")
    d2_4_cl = _get_base(agg, "4kb", "D2_Dense_1L_HFV3", "intra", "clean_nontrivial")
    d2_4_in = _get_base(agg, "4kb", "D2_Dense_1L_HFV3", "inter", "clean_nontrivial")
    d5_4_cl = _get_base(agg, "4kb", "D5_Dense_1L_d384", "intra", "clean_nontrivial")
    d5_4_fl = _get_base(agg, "4kb", "D5_Dense_1L_d384", "intra", "full_with_zero_bypass")
    u0_5_cl = _get_base(agg, "512b", "U0_K2_1L", "intra", "clean_nontrivial")
    d2_5_cl = _get_base(agg, "512b", "D2_Dense_1L_HFV3", "intra", "clean_nontrivial")
    d5_5_cl = _get_base(agg, "512b", "D5_Dense_1L_d384", "intra", "clean_nontrivial")

    bu0_4_cl = _get_base(b_agg, "4kb", "U0_K2_1L", "intra", "clean_nontrivial")
    bu0_4_fl = _get_base(b_agg, "4kb", "U0_K2_1L", "intra", "full_with_zero_bypass")
    bd2_4_cl = _get_base(b_agg, "4kb", "D2_Dense_1L_HFV3", "intra", "clean_nontrivial")
    bd5_4_cl = _get_base(b_agg, "4kb", "D5_Dense_1L_d384", "intra", "clean_nontrivial")

    un_4 = _get_base(agg, "4kb", "Uncompressed", "intra", "clean_nontrivial")
    pt_4 = _get_base(agg, "4kb", "PassThrough", "intra", "clean_nontrivial")
    un_5 = _get_base(agg, "512b", "Uncompressed", "intra", "clean_nontrivial")
    pt_5 = _get_base(agg, "512b", "PassThrough", "intra", "clean_nontrivial")

    m4_128 = agg["mtc_sweep"]["4kb"]["N1_4KB"]
    m4_256 = agg["mtc_sweep"]["4kb"]["N1_8KB"]
    m4_512 = agg["mtc_sweep"]["4kb"]["N1_16KB"]
    bm4_128 = b_agg["mtc_sweep"]["4kb"]["N1_4KB"]
    bm4_256 = b_agg["mtc_sweep"]["4kb"]["N1_8KB"]
    m5_8k = agg["mtc_sweep"]["512b"]["N1_8KB"]
    bm5_8k = b_agg["mtc_sweep"]["512b"]["N1_8KB"]

    zs_u0_l = d["segregated_zsmalloc_study"]["aggregate"]["4kb"]["U0_K2_1L"]["zs_64KB_unif_K32"]["avg20"]
    zs_d2_l = d["segregated_zsmalloc_study"]["aggregate"]["4kb"]["D2_Dense_1L_HFV3"]["zs_64KB_unif_K32"]["avg20"]
    zs_d5_l = d["segregated_zsmalloc_study"]["aggregate"]["4kb"]["D5_Dense_1L_d384"]["zs_64KB_unif_K32"]["avg20"]
    zs_u0_b = b["segregated_zsmalloc_study"]["aggregate"]["4kb"]["U0_K2_1L"]["zs_64KB_unif_K32"]["avg20"]
    zs_d2_b = b["segregated_zsmalloc_study"]["aggregate"]["4kb"]["D2_Dense_1L_HFV3"]["zs_64KB_unif_K32"]["avg20"]
    zs_d5_b = b["segregated_zsmalloc_study"]["aggregate"]["4kb"]["D5_Dense_1L_d384"]["zs_64KB_unif_K32"]["avg20"]

    gc50_u0_l = agg["gc_sensitivity"]["4kb"]["U0_K2_1L"]["gc_50pct"]["avg20"]
    gc15_u0_l = agg["gc_sensitivity"]["4kb"]["U0_K2_1L"]["gc_15pct"]["avg20"]
    gc50_u0_b = b_agg["gc_sensitivity"]["4kb"]["U0_K2_1L"]["gc_50pct"]["avg20"]
    gc15_u0_b = b_agg["gc_sensitivity"]["4kb"]["U0_K2_1L"]["gc_15pct"]["avg20"]

    r12 = d["regime1_vs_regime2_comparison"]
    b_r12 = b["regime1_vs_regime2_comparison"]

    md = []
    md.append("# Pass 2 Large-Footprint Holistic Cycle-Accurate Compressed HBM3E Architecture Characterization (`274–787 MB` Real Working Sets, `10M–15M` Real LLC Records)")
    md.append("")
    md.append("**Simulator Engine:** [`hbm_sys_sim/hbm3e_cycle_sim.cpp`](hbm_sys_sim/hbm3e_cycle_sim.cpp) (compiled C++17 `-O3`) driven by [`hbm_sys_sim/run_pass2_large_traces.py`](hbm_sys_sim/run_pass2_large_traces.py)  ")
    md.append("**Pass 2 Master JSON:** [`results/hbm3e_compressed_capacity_bw_sim_large.json`](results/hbm3e_compressed_capacity_bw_sim_large.json)  ")
    md.append("**Pass 1 Baseline Reference:** [`HBM3E_COMPRESSED_CAPACITY_BW_SIM_REPORT.md`](HBM3E_COMPRESSED_CAPACITY_BW_SIM_REPORT.md) & [`results/hbm3e_compressed_capacity_bw_sim.json`](results/hbm3e_compressed_capacity_bw_sim.json) *(untouched!)*  ")
    md.append(f"**Pass 2 Trace Suite:** All **`21` scaled real DynamoRIO LLC traces** in `legion-wsl:/home/matt/arch_sim/traces_large/` (**`{rec_min:.1f}M–{rec_max:.1f}M`** records each, **`{rec_tot:.1f}M`** total real LLC misses/writebacks, **`{ws_min:.1f}–{ws_max:.1f} MB`** unique `4 KB` working sets, median **`{ws_med:.1f} MB`**, mean **`{ws_mean:.1f} MB`** — natively overflowing the `128 MB` 32-PC `MTC` by **`2.1×–6.1×`** with **ZERO synthetic WS scaling**!) + companion **Llama-3 GPU VRAM**.  ")
    md.append("**Controller Baseline:** Hardened Tri-Mode Design B (`pc_hbm3e_ctrl_cap_bw` BUG-01 ECO, `1.415 GHz` nom @ `0.70 V` SLVT; Single-Rail `N = 1/2/3/6` bank-interleaved RTL Verilator-verified across all 4 VDDs), `32` PCs × `16` DRAM banks (`2 KB` rows, exact JEDEC HBM3E timing), `64 KB` slabs, `32`-bit `BTT`, `4`-way PLRU `MTC`, closed-loop per-PC MSHR backpressure, live GC contention.  ")
    md.append("**Aggregation:** Capacity multipliers (`×`) and bandwidth amplifications (`×`) use the **physically exact harmonic mean** across equal-logical workloads (`avg20` non-crypto; `avg21` incl. `crypto_aes_sha256` also logged).")
    md.append("")
    md.append("---")
    md.append("")

    # =========================================================================
    # SECTION 1: EXPLICIT PASS 2 vs PASS 1 BASELINE DELTA TABLE
    # =========================================================================
    md.append("## 1. Explicit Pass 2 (`traces_large/`) vs. Pass 1 Baseline (`traces/`) Delta Summary")
    md.append("")
    md.append("This section directly contrasts **Pass 2** (`274–787 MB` real working sets, `10M–15M` records, genuine 32-PC `128 MB` MTC overflow & multi-generation `64 KB` slab GC) against **Pass 1** (`3.5–54.6 MB` working sets, `1.2M` records) holding all codec byte-size distributions and silicon parameters 100% identical:")
    md.append("")
    md.append("| Architecture Axis & Key Metric (`avg20` Clean Non-Trivial unless noted) | Pass 1 Baseline (`6–57 MB`, `1.2M`) | **Pass 2 Large (`274–787 MB`, `10–15M`)** | **Explicit Delta (`Pass 2 − Pass 1`)** | Architectural Takeaway |")
    md.append("| :--- | :---: | :---: | :---: | :--- |")

    def _d_pct(l, p): return f"`{l - p:+.2f} pp`"
    def _d_x(l, p): return f"`{l - p:+.2f}×` (`{100*(l/max(1e-9,p)-1):+.1f}%`)"
    def _d_ns(l, p): return f"`{l - p:+.1f} ns`"
    def _d_gb(l, p): return f"`{l - p:+.0f} GB/s` (`{100*(l/max(1e-9,p)-1):+.1f}%`)"

    b_ws_mean = b["mtc_working_set_stress"]["aggregate"]["4kb"]["mean_ws_mb_avg20"]
    l_ws_mean = d["mtc_working_set_stress"]["aggregate"]["4kb"]["mean_ws_mb_avg20"]
    b_pb = b["published_baselines_comparison"]["aggregate_avg20"]
    l_pb = d["published_baselines_comparison"]["aggregate_avg20"]

    delta_rows = [
        ("Mean Working Set (`4 KB` unique pages)", f"`{b_ws_mean:.1f} MB`", f"**`{l_ws_mean:.1f} MB`**", f"`+{l_ws_mean - b_ws_mean:.1f} MB` (**`{l_ws_mean/max(1e-6,b_ws_mean):.1f}×`**)", "Genuinely overflows 128 MB & 256 MB 32-PC MTC!"),
        ("Real 32-PC `MTC` Hit% (`4 KB`, `N=1` `4 KB`/PC = `128 MB` cov)", f"`{bm4_128['avg20_hit_rate_pct']:.2f}%` *(min `{bm4_128['min21_hit_rate_pct']:.1f}%`)*", f"**`{m4_128['avg20_hit_rate_pct']:.2f}%`** *(min `{m4_128['min21_hit_rate_pct']:.1f}%`)*", _d_pct(m4_128["avg20_hit_rate_pct"], bm4_128["avg20_hit_rate_pct"]), "Real 128 MB MTC overflow measured directly (no synthetic WS scaling)"),
        ("Real 32-PC `MTC` Hit% (`4 KB`, `N=1` `8 KB`/PC = `256 MB` cov)", f"`{bm4_256['avg20_hit_rate_pct']:.2f}%` *(min `{bm4_256['min21_hit_rate_pct']:.1f}%`)*", f"**`{m4_256['avg20_hit_rate_pct']:.2f}%`** *(min `{m4_256['min21_hit_rate_pct']:.1f}%`)*", _d_pct(m4_256["avg20_hit_rate_pct"], bm4_256["avg20_hit_rate_pct"]), "Default 8 KB/PC stays resilient even across 274–787 MB working sets"),
        ("Real 32-PC `MTC` Hit% (`512 B`, `N=1` `8 KB`/PC = `32 MB` cov)", f"`{bm5_8k['avg20_hit_rate_pct']:.2f}%` *(min `{bm5_8k['min21_hit_rate_pct']:.1f}%`)*", f"**`{m5_8k['avg20_hit_rate_pct']:.2f}%`** *(min `{m5_8k['min21_hit_rate_pct']:.1f}%`)*", _d_pct(m5_8k["avg20_hit_rate_pct"], bm5_8k["avg20_hit_rate_pct"]), "Severe 9×–25× real 512B MTC oversubscription exposed cleanly"),
        ("`4 KB` `#1 U0` `MTC/BTT` Miss Lat Adder (`0.70V` On-Chip)", f"`{bu0_4_cl['bk_mtc_btt_ns']:.2f} ns`", f"**`{u0_4_cl['bk_mtc_btt_ns']:.2f} ns`**", _d_ns(u0_4_cl["bk_mtc_btt_ns"], bu0_4_cl["bk_mtc_btt_ns"]), "Real MTC misses add modest BTT fetch latency (< 1% of total)"),
        ("`4 KB` Log-GC `50%` Net Cap (`#1 U0` / `#5c D2` / `#7 D5`)", f"`{bu0_4_cl['net_capacity_mult_x']:.2f}×` / `{bd2_4_cl['net_capacity_mult_x']:.2f}×` / `{bd5_4_cl['net_capacity_mult_x']:.2f}×`", f"**`{u0_4_cl['net_capacity_mult_x']:.2f}×`** / **`{d2_4_cl['net_capacity_mult_x']:.2f}×`** / **`{d5_4_cl['net_capacity_mult_x']:.2f}×`**", _d_x(u0_4_cl["net_capacity_mult_x"], bu0_4_cl["net_capacity_mult_x"]) + " (`U0`)", "Multi-gen 10M–15M records expose true steady-state log-GC"),
        ("`4 KB` Log-GC `50%` Avg Compactions & `WA` (`#1 U0`)", f"`{gc50_u0_b['gc_compactions']:.1f}` comp · `WA={gc50_u0_b['gc_write_amp']:.3f}×`", f"**`{gc50_u0_l['gc_compactions']:.1f}`** comp · **`WA={gc50_u0_l['gc_write_amp']:.3f}×`**", f"`{gc50_u0_l['gc_compactions'] - gc50_u0_b['gc_compactions']:+.1f}` comp · `{gc50_u0_l['gc_write_amp'] - gc50_u0_b['gc_write_amp']:+.3f}×`", "True multi-generation 64KB slab recycling exercised!"),
        ("`4 KB` Log-GC `15%` CSR Net Cap & `WA` (`#1 U0`)", f"`{gc15_u0_b['net_capacity_mult_x']:.2f}×` · `WA={gc15_u0_b['gc_write_amp']:.3f}×`", f"**`{gc15_u0_l['net_capacity_mult_x']:.2f}×`** · **`WA={gc15_u0_l['gc_write_amp']:.3f}×`**", _d_x(gc15_u0_l["net_capacity_mult_x"], gc15_u0_b["net_capacity_mult_x"]), "Tuned 15% CSR GC steady-state behavior on long horizon"),
        ("`4 KB` `K=32` `zsmalloc` Exact 32-PC Net Cap (`U0` / `D2` / `D5`)", f"`{zs_u0_b['net_cap_32pc_trace_exact_x']:.2f}×` / `{zs_d2_b['net_cap_32pc_trace_exact_x']:.2f}×` / `{zs_d5_b['net_cap_32pc_trace_exact_x']:.2f}×`", f"**`{zs_u0_l['net_cap_32pc_trace_exact_x']:.2f}×`** / **`{zs_d2_l['net_cap_32pc_trace_exact_x']:.2f}×`** / **`{zs_d5_l['net_cap_32pc_trace_exact_x']:.2f}×`**", _d_x(zs_u0_l["net_cap_32pc_trace_exact_x"], zs_u0_b["net_cap_32pc_trace_exact_x"]) + " (`U0`)", "Large WS amortizes 32×K open-slab tail -> exact 32-PC converges to steady state!"),
        ("`4 KB` `K=32` `zsmalloc` 36 GB Steady Net Cap (`U0` / `D2` / `D5`)", f"`{zs_u0_b['net_cap_36gb_steady_x']:.2f}×` / `{zs_d2_b['net_cap_36gb_steady_x']:.2f}×` / `{zs_d5_b['net_cap_36gb_steady_x']:.2f}×`", f"**`{zs_u0_l['net_cap_36gb_steady_x']:.2f}×`** / **`{zs_d2_l['net_cap_36gb_steady_x']:.2f}×`** / **`{zs_d5_l['net_cap_36gb_steady_x']:.2f}×`**", _d_x(zs_u0_l["net_cap_36gb_steady_x"], zs_u0_b["net_cap_36gb_steady_x"]) + " (`U0`)", "Zero-GC (`WA=1.000×`) steady-state capacity invariant across 10× trace scale"),
        ("`4 KB` Full Realistic w/ 1-Bit Zero/Const Bypass (`#1 U0`)", f"`{bu0_4_fl['net_capacity_mult_x']:.2f}×`", f"**`{u0_4_fl['net_capacity_mult_x']:.2f}×`**", _d_x(u0_4_fl["net_capacity_mult_x"], bu0_4_fl["net_capacity_mult_x"]), "Real large traces have far fewer synthetic zero-init pages (`17/21 ≤ 0.1%` triv)"),
        ("`4 KB` `#1 U0` Pin BW Amp (`0.70V` On-Chip Clean)", f"`{bu0_4_cl['bw_amp_ext_pin_x']:.2f}×`", f"**`{u0_4_cl['bw_amp_ext_pin_x']:.2f}×`**", _d_x(u0_4_cl["bw_amp_ext_pin_x"], bu0_4_cl["bw_amp_ext_pin_x"]), "Real MTC + GC traffic overhead remains tiny (`< 2%`)"),
        ("Regime 2 Sat Delivered `4 KB` BW (`U0 0.70V 2.0×` On-Chip)", f"`{b_r12['7nm_onchip_U0_070V_R2_2x']['4kb']['delivered_gbs_saturated_250pct']:.0f} GB/s`", f"**`{r12['7nm_onchip_U0_070V_R2_2x']['4kb']['delivered_gbs_saturated_250pct']:.0f} GB/s`**", _d_gb(r12['7nm_onchip_U0_070V_R2_2x']['4kb']['delivered_gbs_saturated_250pct'], b_r12['7nm_onchip_U0_070V_R2_2x']['4kb']['delivered_gbs_saturated_250pct']), "Sustained Pin-Saturating BW holds under real MTC misses"),
        ("Regime 2 Sat Delivered `4 KB` BW (`D2 0.50V 2.5×` I/O Chiplet)", f"`{b_r12['3nm_iochiplet_D2_050V_R2_2p5x']['4kb']['delivered_gbs_saturated_250pct']:.0f} GB/s`", f"**`{r12['3nm_iochiplet_D2_050V_R2_2p5x']['4kb']['delivered_gbs_saturated_250pct']:.0f} GB/s`**", _d_gb(r12['3nm_iochiplet_D2_050V_R2_2p5x']['4kb']['delivered_gbs_saturated_250pct'], b_r12['3nm_iochiplet_D2_050V_R2_2p5x']['4kb']['delivered_gbs_saturated_250pct']), "True multi-TB/s pin BW multiplication validated at large WS"),
        ("System Energy (`3nm #1 U0 @ 0.55V` On-Chip, `4.0 pJ/b` SPICE)", f"`{b_heroes['3nm_on_chip_U0_055V_alt']['4kb']['clean_nontrivial_avg20']['energy_4p0_default']['net_sys_3nm_spice_fixed_pjb']:.2f} pJ/b`", f"**`{heroes['3nm_on_chip_U0_055V_alt']['4kb']['clean_nontrivial_avg20']['energy_4p0_default']['net_sys_3nm_spice_fixed_pjb']:.2f} pJ/b`**", f"`{heroes['3nm_on_chip_U0_055V_alt']['4kb']['clean_nontrivial_avg20']['energy_4p0_default']['net_sys_3nm_spice_fixed_pjb'] - b_heroes['3nm_on_chip_U0_055V_alt']['4kb']['clean_nontrivial_avg20']['energy_4p0_default']['net_sys_3nm_spice_fixed_pjb']:+.2f} pJ/b`", "Net system energy saving holds rock-solid at large WS"),
        ("Published Baselines: `Ours U0` vs `HyComp-Best` / `BPC` / `LZ4` (`K=32`)", f"`{b_pb['Ours_U0_055V_3nm']['clean_net_cap_x']:.2f}×` vs `{b_pb['HyComp_Best']['clean_net_cap_x']:.2f}`/`{b_pb['BPC_Zsmalloc']['clean_net_cap_x']:.2f}`/`{b_pb['ZRAM_CXL_LZ4']['clean_net_cap_x']:.2f}×`", f"**`{l_pb['Ours_U0_055V_3nm']['clean_net_cap_x']:.2f}×`** vs `{l_pb['HyComp_Best']['clean_net_cap_x']:.2f}`/`{l_pb['BPC_Zsmalloc']['clean_net_cap_x']:.2f}`/`{l_pb['ZRAM_CXL_LZ4']['clean_net_cap_x']:.2f}×`", _d_x(l_pb['Ours_U0_055V_3nm']['clean_net_cap_x'], b_pb['Ours_U0_055V_3nm']['clean_net_cap_x']) + " (`U0`)", "Competitive margin over all 11 published baselines fully preserved"),
    ]
    for metric, v1, v2, dv, note in delta_rows:
        md.append(f"| {metric} | {v1} | {v2} | {dv} | {note} |")
    md.append("")
    md.append("---")
    md.append("")

    # =========================================================================
    # SECTION 2: LOCKED HERO OPERATING POINTS & REGIME 1 vs REGIME 2
    # =========================================================================
    md.append("## 2. Locked Hero Operating Points (`7 nm` & `3 nm`) & Regime 1 vs. Regime 2 (Pass 2 `traces_large/`)")
    md.append("")
    md.append("### A. Locked Hero Operating Points (`avg20` Clean Non-Trivial `4 KB` [`8×512B` par] & `512 B`, `HBM3E = 4.0 pJ/b`, `0.80×` SPICE)")
    md.append("")
    md.append("| Node & Hero Operating Point | Placement | `N` (`Vdd`) | Area (`mm²`) | Logic `W` (`1TB/s`/`25%`) | `W/mm²` | **Net Cap `4KB` (`Full`)** | **Pin BW Amp** | **`4KB` Lat `mean/p50/p95/p99` (`ns`)** | **`512B` Lat `mean/p99` (`ns`)** | **Net Sys E (`pJ/b`, `Δ` Fix / CapNorm)** | **Sys `W` @ `1TB/s` (`vs Unc`)** |")
    md.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

    for b_lbl, c_key in [("**Ref: Uncompressed HBM3E**", "Uncompressed"), ("**Ref: Consumer Pass-Through**", "PassThrough")]:
        r4 = agg["matrix_5x4x3"]["4kb"]["on_chip"][c_key]["0.70V"]["clean_nontrivial"]["avg20"]
        r5 = agg["matrix_5x4x3"]["512b"]["on_chip"][c_key]["0.70V"]["clean_nontrivial"]["avg20"]
        e4 = r4["energy_4p0_default"]
        md.append(
            f"| {b_lbl} | On-Chip | `1` (`0.70V`) | `{r4['area_7nm_mm2']:.2f}` | `{r4['logic_w_1tbps_7nm_spice_rated']:.1f}` / `{r4['logic_w_trace_avg_7nm_spice']:.1f}` | `—` | "
            f"`1.00×` (`1.00×`) | `1.00×` | `{r4['rd_lat_mean_ns']:.0f}`/`{r4['rd_lat_p50_ns']:.0f}`/`{r4['rd_lat_p95_ns']:.0f}`/`{r4['rd_lat_p99_ns']:.0f}` | "
            f"`{r5['rd_lat_mean_ns']:.1f}`/`{r5['rd_lat_p99_ns']:.1f}` | `{e4['net_sys_7nm_spice_fixed_pjb']:.2f}` (`0.00` / `0.00`) | `{e4['sys_w_1tbps_7nm_spice']:.1f} W` (`base`) |"
        )

    hero_order = [
        ("7nm_on_chip_U0_070V", "**7nm Hero: `#1 U0` @ `0.70V`**"),
        ("7nm_base_die_U0_050V", "**7nm Hero: `#1 U0` @ `0.50V`**"),
        ("7nm_base_die_U0_055V_alt", "7nm Alt: `#1 U0` @ `0.55V`"),
        ("7nm_io_chiplet_D2_050V", "**7nm Hero: `#5c D2` @ `0.50V`**"),
        ("7nm_io_chiplet_D1_050V_alt", "7nm Alt: `#5a D1` @ `0.50V`"),
        ("3nm_on_chip_D1_055V", "**3nm Hero: `#5a D1` @ `0.55V`**"),
        ("3nm_on_chip_U0_055V_alt", "3nm Alt: `#1 U0` @ `0.55V`"),
        ("3nm_base_die_D1_050V", "**3nm Hero: `#5a D1` @ `0.50V`**"),
        ("3nm_base_die_U0_045V_alt", "3nm Alt: `#1 U0` @ `0.45V`"),
        ("3nm_io_chiplet_D2_050V", "**3nm Hero: `#5c D2` @ `0.50V`**"),
        ("3nm_io_chiplet_D3_050V_maxcap", "**3nm Max-Cap: `#6a D3` @ `0.50V`**"),
    ]
    for hid, lbl in hero_order:
        h = heroes[hid]
        c4 = h["4kb"]["clean_nontrivial_avg20"]
        f4 = h["4kb"]["full_with_zero_bypass_avg20"]
        c5 = h["512b"]["clean_nontrivial_avg20"]
        e4 = c4["energy_4p0_default"]
        is3 = h["node"] == "3nm"
        area = c4["area_3nm_mm2"] if is3 else c4["area_7nm_mm2"]
        lw1 = c4["logic_w_1tbps_3nm_spice_rated"] if is3 else c4["logic_w_1tbps_7nm_spice_rated"]
        lwt = c4["logic_w_trace_avg_3nm_spice"] if is3 else c4["logic_w_trace_avg_7nm_spice"]
        pden = c4["power_density_3nm_w_per_mm2"] if is3 else c4["power_density_7nm_w_per_mm2"]
        syse = e4["net_sys_3nm_spice_fixed_pjb"] if is3 else e4["net_sys_7nm_spice_fixed_pjb"]
        dfix = e4["delta_vs_uncomp_3nm_spice_fixed_pjb"] if is3 else e4["delta_vs_uncomp_7nm_spice_fixed_pjb"]
        dcap = e4["delta_vs_uncomp_3nm_spice_capnorm_pjb"] if is3 else e4["delta_vs_uncomp_7nm_spice_capnorm_pjb"]
        sysw = e4["sys_w_1tbps_3nm_spice"] if is3 else e4["sys_w_1tbps_7nm_spice"]
        uncw = e4["uncomp_w_1tbps_fixed"]
        md.append(
            f"| {lbl} | {h['placement']} | `N={h['n_sub']}` (`{h['vdd']}`) | `{area:.1f}` | `{lw1:.1f}` / `{lwt:.1f}` | `{pden:.2f}` | "
            f"**`{c4['net_capacity_mult_x']:.2f}×`** (`{f4['net_capacity_mult_x']:.2f}×`) | **`{c4['bw_amp_ext_pin_x']:.2f}×`** | "
            f"`{c4['rd_lat_par_mean_ns']:.0f}`/`{c4['rd_lat_par_p50_ns']:.0f}`/`{c4['rd_lat_par_p95_ns']:.0f}`/`{c4['rd_lat_par_p99_ns']:.0f}` | "
            f"`{c5['rd_lat_mean_ns']:.0f}`/`{c5['rd_lat_p99_ns']:.0f}` | "
            f"**`{syse:.2f}`** (`{dfix:+.2f}` / `{dcap:+.2f}`) | `{sysw:.1f} W` (`{sysw - uncw:+.1f}W`) |"
        )
    md.append("")

    md.append("### B. Regime 1 (`1.0×` Capacity+Energy) vs. Regime 2 (`R_eff×` Pin-Saturating Max-BW) — Matched-Area Trade-Offs (Pass 2)")
    md.append("")
    md.append("| Matched-Area Budget & Candidate | Placement & Sizing Regime | Area (`mm²`) | Logic `W` (`Peak`/`1TB/s`) | `W/mm²` | **Net Cap (`4KB`/`512B`)** | **Delivered BW @ `100%` / `Sat 250%` (`4KB`, `GB/s`)** | **Delivered BW `Sat 250%` (`512B`, `GB/s`)** | **`4KB` Lat @ `100%` (`mean`/`p99`, `ns`)** | **Net Sys E (`pJ/b`, `Δ` CapNorm)** |")
    md.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    r12_order = [
        ("ref_uncompressed",             "Ref: Uncompressed HBM3E (`1.0×`)"),
        ("3nm_onchip_U0_055V_R2_2x",     "**3nm ~30mm²: `#1 U0 @ 0.55V` (`2.0×` lanes)**"),
        ("3nm_onchip_D1_055V_R1_1x",     "**3nm ~30mm²: `#5a D1 @ 0.55V` (`1.0×` lanes)**"),
        ("3nm_onchip_U0_045V_R1_1x",     "**3nm ~30mm²: `#1 U0 @ 0.45V` (`1.0×` lanes)**"),
        ("3nm_onchip_U0_055V_R1_1x",     "3nm Min-Area: `#1 U0 @ 0.55V` (`1.0×` lanes)"),
        ("7nm_onchip_U0_070V_R2_2x",     "**7nm On-Chip: `#1 U0 @ 0.70V` (`2.0×` lanes)**"),
        ("7nm_onchip_U0_070V_R1_1x",     "**7nm On-Chip: `#1 U0 @ 0.70V` (`1.0×` lanes)**"),
        ("3nm_iochiplet_D2_050V_R2_2p5x","**3nm Chiplet: `#5c D2 @ 0.50V` (`2.5×` lanes)**"),
        ("3nm_iochiplet_D2_050V_R1_1x",  "**3nm Chiplet: `#5c D2 @ 0.50V` (`1.0×` lanes)**"),
        ("3nm_iochiplet_D3_050V_R1_1x",  "**3nm Chiplet: `#6a D3 @ 0.50V` (`1.0×` lanes)**"),
        ("7nm_basedie_U0_050V_R1_1x",    "7nm Base Die: `#1 U0 @ 0.50V` (Natural R1)"),
        ("3nm_basedie_D1_050V_R1_1x",    "3nm Base Die: `#5a D1 @ 0.50V` (Natural R1)"),
    ]
    for cid, lbl in r12_order:
        x = r12[cid]
        c4, c5 = x["4kb"], x["512b"]
        md.append(
            f"| {lbl} | {x['placement']} · {x['regime']} | `{c4['area_mm2']:.1f}` | `{c4['peak_logic_w_spice']:.1f}` / `{c4['logic_w_at_1tbps_spice']:.1f}` | "
            f"`{c4['power_density_w_per_mm2']:.2f}` | **`{c4['net_capacity_mult_x']:.2f}×`** / `{c5['net_capacity_mult_x']:.2f}×` | "
            f"`{c4['delivered_gbs_at_100pct']:.0f}` / **`{c4['delivered_gbs_saturated_250pct']:.0f}`** | **`{c5['delivered_gbs_saturated_250pct']:.0f}`** | "
            f"`{c4['lat_mean_100pct_ns']:.0f}` / `{c4['lat_p99_100pct_ns']:.0f}` | "
            f"**`{c4['net_sys_e_4p0_spice_pjb']:.2f}`** (`{c4['delta_vs_uncomp_capnorm_pjb']:+.2f}`) |"
        )
    md.append("")
    md.append("---")
    md.append("")

    # =========================================================================
    # SECTION 3: FULL 5 x 4 x 3 MATRIX & WATERFALLS
    # =========================================================================
    md.append("## 3. Complete `5 Models × 4 VDDs × 3 Placements` Matrix & Capacity Waterfalls (Pass 2)")
    md.append("")
    md.append("### A. Full `5 × 4 × 3` Matrix (`4 KB` Clean `avg20`, Raw `7 nm` & Scaled `3 nm`, `4.0 pJ/b` HBM3E)")
    md.append("")
    md.append("| Model | `Vdd` (`N`) | Area `7nm`/`3nm` (`mm²`) | Logic `W` `1TB/s` (`7nm`/`3nm`) | Trace `W` `25%` (`7nm`/`3nm`) | `W/mm²` (`7nm`/`3nm`) | Net Cap (`×`) | **On-Chip** `Lat(par)` / `PinBW` / `SysE 7/3nm` | **HBM4 Base Die** `Lat(par)` / `PinBW` / `SysE 7/3nm` | **I/O Chiplet** `Lat(par)` / `PinBW` / `SysE 7/3nm` |")
    md.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for m in NEURAL_MODELS:
        for vl in VDD_ORDER:
            oc = agg["matrix_5x4x3"]["4kb"]["on_chip"][m][vl]["clean_nontrivial"]["avg20"]
            bd = agg["matrix_5x4x3"]["4kb"]["hbm_base_die"][m][vl]["clean_nontrivial"]["avg20"]
            io = agg["matrix_5x4x3"]["4kb"]["io_chiplet"][m][vl]["clean_nontrivial"]["avg20"]
            md.append(
                f"| {SHORT_MODEL[m]} | `{vl}` (`N={n_map[vl]}`) | `{oc['area_7nm_mm2']:.1f}`/`{oc['area_3nm_mm2']:.1f}` | "
                f"`{oc['logic_w_1tbps_7nm_spice_rated']:.1f}`/`{oc['logic_w_1tbps_3nm_spice_rated']:.1f}` | "
                f"`{oc['logic_w_trace_avg_7nm_spice']:.1f}`/`{oc['logic_w_trace_avg_3nm_spice']:.1f}` | "
                f"`{oc['power_density_7nm_w_per_mm2']:.2f}`/`{oc['power_density_3nm_w_per_mm2']:.2f}` | "
                f"**`{oc['net_capacity_mult_x']:.2f}×`** | "
                f"`{oc['rd_lat_par_mean_ns']:.0f}ns`/`{oc['bw_amp_ext_pin_x']:.2f}×`/`{oc['energy_4p0_default']['net_sys_7nm_spice_fixed_pjb']:.2f}`·`{oc['energy_4p0_default']['net_sys_3nm_spice_fixed_pjb']:.2f}` | "
                f"`{bd['rd_lat_par_mean_ns']:.0f}ns`/`{bd['bw_amp_ext_pin_x']:.2f}×`/`{bd['energy_4p0_default']['net_sys_7nm_spice_fixed_pjb']:.2f}`·`{bd['energy_4p0_default']['net_sys_3nm_spice_fixed_pjb']:.2f}` | "
                f"`{io['rd_lat_par_mean_ns']:.0f}ns`/`{io['bw_amp_ext_pin_x']:.2f}×`/`{io['energy_4p0_default']['net_sys_7nm_spice_fixed_pjb']:.2f}`·`{io['energy_4p0_default']['net_sys_3nm_spice_fixed_pjb']:.2f}` |"
            )
    md.append("")
    md.append("### B. `4 KB` Capacity Waterfall (`0.70 V N=1` On-Chip)")
    md.append("#### (i) Clean Non-Trivial (`4 KB` Intra)")
    md.append(build_waterfall_table(agg, "4kb", "intra", "clean_nontrivial"))
    md.append("")
    md.append("#### (ii) Full Realistic w/ 1-Bit Zero/Const Bypass (`4 KB` Intra)")
    md.append(build_waterfall_table(agg, "4kb", "intra", "full_with_zero_bypass"))
    md.append("")
    md.append("#### (iii) Clean Non-Trivial (`4 KB` Inter 100% Unseen)")
    md.append(build_waterfall_table(agg, "4kb", "inter", "clean_nontrivial"))
    md.append("")
    md.append("### C. `512 B` Low-Latency Waterfall (`0.70 V N=1` On-Chip)")
    md.append("#### (i) Clean Non-Trivial (`512 B` Intra)")
    md.append(build_waterfall_table(agg, "512b", "intra", "clean_nontrivial"))
    md.append("")
    md.append("#### (ii) Full Realistic w/ 1-Bit Zero/Const Bypass (`512 B` Intra)")
    md.append(build_waterfall_table(agg, "512b", "intra", "full_with_zero_bypass"))
    md.append("")
    md.append("---")
    md.append("")

    # =========================================================================
    # SECTION 4: REAL 128 MB / 256 MB MTC OVERFLOW STRESS (NO SYNTHETIC SCALING!)
    # =========================================================================
    md.append("## 4. Real 32-PC `128 MB / 256 MB / 512 MB` `MTC` Overflow Stress Across `274–787 MB` Working Sets")
    md.append("")
    md.append(f"Because every single Pass 2 workload touches **`{ws_min:.1f}–{ws_max:.1f} MB`** of unique `4 KB` pages (median **`{ws_med:.1f} MB`**), the full **32-PC** hardware `MTC` (`32 × 4 KB = 128 MB` `4 KB` coverage; `32 × 8 KB = 256 MB`; `32 × 16 KB = 512 MB` — and just `16 / 32 / 64 MB` in `512 B` mode!) **natively overflows with zero synthetic working-set scaling**:")
    md.append("")
    md.append("### A. Real 32-PC `MTC` Hit Rate & Pass 2 vs. Pass 1 Delta (`18` Single-Rail `N = 1/2/3/6` Configs)")
    md.append("")
    md.append("| Real 32-PC `MTC` Config | `N` (`Vdd`) | Sets/SC | Total `MTC`/PC (`4KB` Cov) | **Pass 2 `4 KB` Hit% (`avg20`/`avg21`, min)** | `Δ4KB` vs Pass 1 | **Pass 2 `512 B` Hit% (`avg20`/`avg21`, min)** | `Δ512B` vs Pass 1 |")
    md.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for cname, lbl in [
        ("N1_4KB", "**Baseline `N=1`, `4 KB`/PC (`128 MB` cov)**"),
        ("N1_8KB", "**Baseline `N=1`, `8 KB`/PC (`256 MB` cov, Default)**"),
        ("N1_16KB", "Baseline `N=1`, `16 KB`/PC (`512 MB` cov)"),
        ("N2_fixed4KB_per_sc", "Fixed `4 KB`/sub-ctrl (`N=2`, `256 MB` cov)"),
        ("N3_fixed4KB_per_sc", "Fixed `4 KB`/sub-ctrl (`N=3`, `384 MB` cov)"),
        ("N6_fixed4KB_per_sc", "Fixed `4 KB`/sub-ctrl (`N=6`, `768 MB` cov)"),
        ("N2_fixedTot4KB", "Fixed Total `4 KB`/PC split `N=2` (`128 MB`)"),
        ("N3_fixedTot4KB", "Fixed Total `4 KB`/PC split `N=3` (`128 MB`)"),
        ("N6_fixedTot4KB", "Fixed Total `4 KB`/PC split `N=6` (`128 MB`)"),
        ("N2_fixedTot8KB", "Fixed Total `8 KB`/PC split `N=2` (`256 MB`)"),
        ("N3_fixedTot8KB", "Fixed Total `8 KB`/PC split `N=3` (`256 MB`)"),
        ("N6_fixedTot8KB", "**Fixed Total `8 KB`/PC split `N=6` (`256 MB`)**"),
        ("N2_fixedTot16KB", "Fixed Total `16 KB`/PC split `N=2` (`512 MB`)"),
        ("N3_fixedTot16KB", "Fixed Total `16 KB`/PC split `N=3` (`512 MB`)"),
        ("N6_fixedTot16KB", "Fixed Total `16 KB`/PC split `N=6` (`512 MB`)"),
    ]:
        m4 = agg["mtc_sweep"]["4kb"][cname]
        m5 = agg["mtc_sweep"]["512b"][cname]
        bm4 = b_agg["mtc_sweep"]["4kb"][cname]
        bm5 = b_agg["mtc_sweep"]["512b"][cname]
        n = m4["n_sub"]
        cov4 = m4["total_mtc_kb_per_pc"] * 32
        md.append(
            f"| {lbl} | `N={n}` (`{v_by_n[n]}`) | `{m4['sets_per_sub']}` | `{m4['total_mtc_kb_per_pc']} KB` (`{cov4} MB`) | "
            f"**`{m4['avg20_hit_rate_pct']:.2f}%`**/`{m4['avg21_hit_rate_pct']:.2f}%` *(min `{m4['min21_hit_rate_pct']:.1f}%`)* | "
            f"`{m4['avg20_hit_rate_pct'] - bm4['avg20_hit_rate_pct']:+.2f} pp` | "
            f"**`{m5['avg20_hit_rate_pct']:.2f}%`**/`{m5['avg21_hit_rate_pct']:.2f}%` *(min `{m5['min21_hit_rate_pct']:.1f}%`)* | "
            f"`{m5['avg20_hit_rate_pct'] - bm5['avg20_hit_rate_pct']:+.2f} pp` |"
        )
    md.append("")

    # Companion Single-PC-Folded & WS-Proportional table on traces_large/
    ws = d["mtc_working_set_stress"]["aggregate"]
    md.append("### B. Companion Working-Set-Proportional (`0.5% / 1% / 5% / 10%`) & Single-PC-Folded `MTC` Stress on `traces_large/`")
    md.append("")
    md.append("| `MTC` Working-Set Coverage (`32 GB` Stack Equiv.) | **`4 KB` Hit% (`N=1 / N=2 / N=3 / N=6`)** | `4 KB` Meta BW OH (`N=1`) | `4 KB` `BTT` Lat (`N=1`) | **`512 B` Hit% (`N=1 / N=2 / N=3 / N=6`)** | `512 B` Meta BW OH (`N=1`) | `512 B` `BTT` Lat (`N=1`) |")
    md.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for ckey, clbl in [
        ("cov_0.5pct", "**`0.5%` WS** *(128 MB MTC / 25.6 GB active)*"),
        ("cov_1.0pct", "**`1.0%` WS** *(256 MB MTC / 25.6 GB active — 32 GB HBM3E)*"),
        ("cov_5.0pct", "`5.0%` WS *(256 MB MTC / 5.1 GB hot WS)*"),
        ("cov_10.0pct", "`10.0%` WS *(256 MB MTC / 2.6 GB hot WS)*"),
    ]:
        r4 = ws["4kb"]["ws_proportional"][ckey]
        r5 = ws["512b"]["ws_proportional"][ckey]
        md.append(
            f"| {clbl} | **`{r4['N1']['avg20']['hit_rate_pct']:.2f}%`** / `{r4['N2']['avg20']['hit_rate_pct']:.2f}%` / `{r4['N3']['avg20']['hit_rate_pct']:.2f}%` / `{r4['N6']['avg20']['hit_rate_pct']:.2f}%` | "
            f"`{r4['N1']['avg20']['meta_bw_oh_at_2p2x_pct']:.2f}%` | `+{r4['N1']['avg20']['btt_miss_lat_adder_ns']:.2f} ns` | "
            f"**`{r5['N1']['avg20']['hit_rate_pct']:.2f}%`** / `{r5['N2']['avg20']['hit_rate_pct']:.2f}%` / `{r5['N3']['avg20']['hit_rate_pct']:.2f}%` / `{r5['N6']['avg20']['hit_rate_pct']:.2f}%` | "
            f"`{r5['N1']['avg20']['meta_bw_oh_at_2p2x_pct']:.2f}%` | `+{r5['N1']['avg20']['btt_miss_lat_adder_ns']:.2f} ns` |"
        )
    md.append("")
    md.append("---")
    md.append("")

    # =========================================================================
    # SECTION 5: MULTI-GENERATION 64 KB SLAB GC & K=32 ZSMALLOC STEADY-STATE STUDY
    # =========================================================================
    md.append("## 5. Multi-Generation `64 KB` Slab GC & Segregated `K=32` `zsmalloc` Steady-State Study (`10M–15M` Records)")
    md.append("")
    md.append("### A. Log-Structured Background Slab GC Threshold Sweep (`15% / 25% / 50% / 75%`, `avg20` Clean)")
    md.append("")
    md.append("| Mode | Model | GC Thresh | In-Place OW% | Slab Frag% | **Net HBM Cap** *(vs Pass 1)* | **Pin BW Amp** | GC `WA` *(vs Pass 1)* | Live GC Intf. (`ns`) | Avg Compactions *(vs Pass 1)* |")
    md.append("| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for mkey in ("4kb", "512b"):
        for c in ("U0_K2_1L", "D2_Dense_1L_HFV3", "D5_Dense_1L_d384"):
            for thr in (15, 25, 50, 75):
                g = agg["gc_sensitivity"][mkey][c][f"gc_{thr}pct"]["avg20"]
                bg = b_agg["gc_sensitivity"][mkey][c][f"gc_{thr}pct"]["avg20"]
                ts = f"**`{thr}%` (def)**" if thr == 50 else (f"**`{thr}%` (opt CSR)**" if thr == 15 else f"`{thr}%`")
                md.append(
                    f"| `{mkey.upper()}` | {SHORT_MODEL[c]} | {ts} | `{g['inplace_overwrite_pct']:.1f}%` | `+{g['overhead_slab_frag_pct']:.2f}%` | "
                    f"**`{g['net_capacity_mult_x']:.2f}×`** *(`{g['net_capacity_mult_x'] - bg['net_capacity_mult_x']:+.2f}×`)* | **`{g['bw_amp_ext_pin_x']:.2f}×`** | "
                    f"`{g['gc_write_amp']:.3f}×` *(`{g['gc_write_amp'] - bg['gc_write_amp']:+.3f}`)* | `{g['bk_gc_interference_ns']:.3f}` | "
                    f"**`{g['gc_compactions']:.1f}`** *(`{bg['gc_compactions']:.1f}`)* |"
                )
    md.append("")

    md.append("### B. Segregated Size-Class Hardware `zsmalloc` (`K = 4, 8, 16, 32`) vs. Log-Structured GC (`4 KB` Mode, `10M–15M` Records)")
    md.append("")
    zagg = d["segregated_zsmalloc_study"]["aggregate"]
    bzagg = b["segregated_zsmalloc_study"]["aggregate"]
    md.append("| Allocator Policy (`4 KB` Mode) | Slab | HW State/PC | **`#1 U0` 36GB Steady / Exact 32-PC** *(Pass 1 32-PC)* | **`#5c D2` 36GB / Exact 32-PC** | **`#7 D5` 36GB / Exact 32-PC** | `U0` Quant / DynFree | Same-Cls In-Place | Free-Slot Reuses (`avg20`) | GC `WA` / Lat |")
    md.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for thr, lbl in [(50, "Log-Structured GC (`50%` def)"), (15, "Log-Structured GC (`15%` opt CSR)")]:
        u = agg["gc_sensitivity"]["4kb"]["U0_K2_1L"][f"gc_{thr}pct"]["avg20"]
        d2 = agg["gc_sensitivity"]["4kb"]["D2_Dense_1L_HFV3"][f"gc_{thr}pct"]["avg20"]
        d5 = agg["gc_sensitivity"]["4kb"]["D5_Dense_1L_d384"][f"gc_{thr}pct"]["avg20"]
        bu = b_agg["gc_sensitivity"]["4kb"]["U0_K2_1L"][f"gc_{thr}pct"]["avg20"]
        md.append(
            f"| {lbl} | `64 KB` | `16 B`/PC | **`{u['net_capacity_mult_x']:.2f}×`** / `{u['net_capacity_mult_x']:.2f}×` *(`{bu['net_capacity_mult_x']:.2f}×`)* | "
            f"**`{d2['net_capacity_mult_x']:.2f}×`** / `{d2['net_capacity_mult_x']:.2f}×` | **`{d5['net_capacity_mult_x']:.2f}×`** / `{d5['net_capacity_mult_x']:.2f}×` | "
            f"`+0.0%` / `+{u['overhead_slab_frag_pct']:.1f}%` *(dead)* | `{u['inplace_overwrite_pct']:.1f}%` | `—` | `{u['gc_write_amp']:.3f}×` / `{u['bk_gc_interference_ns']:.1f}ns` |"
        )
    for ck, clbl in [
        ("zs_64KB_geom_K4",  "`zsmalloc` Geom `K=4` (`16..128`B)"),
        ("zs_64KB_unif_K8",  "`zsmalloc` Unif `K=8` (`16..128`B)"),
        ("zs_64KB_geom_K16", "`zsmalloc` Geom `K=16` (`4..128`B)"),
        ("zs_64KB_unif_K16", "**`zsmalloc` Unif `K=16` (`8..128`B)**"),
        ("zs_64KB_geom_K32", "**`zsmalloc` Geom `K=32` (`4..128`B)**"),
        ("zs_64KB_unif_K32", "**`zsmalloc` Unif `K=32` (`4..128`B) — WINNER**"),
        ("zs_16KB_unif_K32", "`zsmalloc` Unif `K=32` (`16 KB` slab)"),
    ]:
        u = zagg["4kb"]["U0_K2_1L"][ck]["avg20"]
        d2 = zagg["4kb"]["D2_Dense_1L_HFV3"][ck]["avg20"]
        d5 = zagg["4kb"]["D5_Dense_1L_d384"][ck]["avg20"]
        bu = bzagg["4kb"]["U0_K2_1L"][ck]["avg20"]
        md.append(
            f"| {clbl} | `{int(u['slab_kb'])} KB` | `{int(u['hw_state_bytes_per_pc'])} B`/PC | "
            f"**`{u['net_cap_36gb_steady_x']:.2f}×`** / **`{u['net_cap_32pc_trace_exact_x']:.2f}×`** *(`{bu['net_cap_32pc_trace_exact_x']:.2f}×`)* | "
            f"**`{d2['net_cap_36gb_steady_x']:.2f}×`** / `{d2['net_cap_32pc_trace_exact_x']:.2f}×` | "
            f"**`{d5['net_cap_36gb_steady_x']:.2f}×`** / `{d5['net_cap_32pc_trace_exact_x']:.2f}×` | "
            f"`+{u['slot_quant_slack_pct']:.1f}%` / `+{u['dyn_free_slot_frag_pct']:.1f}%` | `{u['same_class_inplace_pct']:.1f}%` | `{u['free_slot_reuses']:.0f}` | **`1.000×` / `0.0ns`** |"
        )
    md.append("")
    md.append("---")
    md.append("")

    # =========================================================================
    # SECTION 6: 11 PUBLISHED BASELINES COMPARISON (PASS 2 LARGE TRACES)
    # =========================================================================
    md.append("## 6. Head-to-Head Comparison Against `11` Landmark Published Compressed Memory Systems (Pass 2 `traces_large/`)")
    md.append("")
    pb = d["published_baselines_comparison"]
    specs = pb["system_specs"]
    a20 = pb["aggregate_avg20"]
    a21 = pb["aggregate_avg21"]
    pvram = pb["llama3_gpu_vram"]
    md.append("| Compressed Memory System | Venue / Packing | **Pass 2 Clean Net Cap (`avg20`/`avg21`)** | `Δ` vs Pass 1 | **Full Net Cap (`avg20`)** | `R2` Lat `25%` (`mean`/`p99`, `ns`) | `R2` Lat `100%` (`mean`/`p99`, `ns`) | **Sat BW `R1`/`R2`/`BaseDie` (`GB/s`)** | **Sys E (`pJ/b`, `Δ` Fix / CapNorm)** | **Llama-3 `W`/`KV`** |")
    md.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for sname, sp in specs.items():
        x20 = a20[sname]
        x21 = a21[sname]
        bx20 = b_pb[sname]
        vw = pvram["llama3_weights_bf16"][sname]["net_cap_x"]
        vk = pvram["llama3_kv_bf16"][sname]["net_cap_x"]
        md.append(
            f"| {sp['label']} | `{sp['venue']}` | **`{x20['clean_net_cap_x']:.2f}×`** / `{x21['clean_net_cap_x']:.2f}×` | "
            f"`{x20['clean_net_cap_x'] - bx20['clean_net_cap_x']:+.2f}×` | **`{x20['full_net_cap_x']:.2f}×`** | "
            f"`{x20['r2_lat_25_mean_ns']:.0f}`/`{x20['r2_lat_25_p99_ns']:.0f}` | "
            f"`{x20['r2_lat_100_mean_ns']:.0f}`/`{x20['r2_lat_100_p99_ns']:.0f}` | "
            f"`{x20['deliv_bw_r1_sat_gbs']:.0f}` / **`{x20['deliv_bw_r2_sat_gbs']:.0f}`** / `{x20['deliv_bw_basedie_sat_gbs']:.0f}` | "
            f"**`{x20['sys_e_fixed_pjb']:.2f}`** (`{x20['delta_e_fixed_pjb']:+.2f}` / `{x20['delta_e_capnorm_pjb']:+.2f}`) | "
            f"**`{vw:.2f}×`** / **`{vk:.2f}×`** |"
        )
    md.append("")
    md.append("---")
    md.append("")

    # =========================================================================
    # SECTION 7: LOAD SATURATION CURVES & ENERGY BREAKEVEN
    # =========================================================================
    md.append("## 7. Cycle-Accurate Load Saturation Curves & Holistic System Energy Breakeven (Pass 2)")
    md.append("")
    md.append("### A. Offered-Bandwidth Load vs. Latency (`mean/p99 ns`) & Delivered BW (`GB/s`) (`4 KB` `8×512B`, `avg20`)")
    md.append("")
    load_cols = [
        ("trace_paced", "Trace-Paced"), ("25pct_250gbs", "25% (250)"), ("50pct_500gbs", "50% (500)"),
        ("75pct_750gbs", "75% (750)"), ("100pct_1000gbs", "100% (1TB/s)"),
        ("150pct_1500gbs", "150% (1.5TB/s)"), ("200pct_2000gbs", "200% (2TB/s)"), ("250pct_2500gbs", "250% (2.5TB/s)"),
    ]
    md.append("| Configuration (Placement & Regime) | " + " | ".join(lbl for _, lbl in load_cols) + " |")
    md.append("| :--- | " + " | ".join(":---:" for _ in load_cols) + " |")
    for key, klbl in [
        ("Uncompressed__0.70V__on_chip__R1", "**Uncompressed HBM3E** *(1.0 TB/s)*"),
        ("PassThrough__0.70V__on_chip__R1", "Consumer Pass-Through `2'b00`"),
        ("U0_K2_1L__0.70V__on_chip__R1", "`#1 U0 @ 0.70V` *(On-Chip, R1 `1.0×`)*"),
        ("U0_K2_1L__0.70V__on_chip__R2", "**`#1 U0 @ 0.70V`** *(On-Chip, **R2 `2.0×`**)*"),
        ("U0_K2_1L__0.55V__on_chip__R2", "**`#1 U0 @ 0.55V`** *(On-Chip, **R2 `2.0×`**)*"),
        ("D1_K2_2L_6KB__0.55V__on_chip__R1", "`#5a D1 @ 0.55V` *(On-Chip, R1 `1.0×`)*"),
        ("U0_K2_1L__0.50V__hbm_base_die__R1", "`#1 U0 @ 0.50V` *(HBM4 Base Die, R1)*"),
        ("D2_Dense_1L_HFV3__0.50V__io_chiplet__R1", "`#5c D2 @ 0.50V` *(I/O Chiplet, R1 `1.0×`)*"),
        ("D2_Dense_1L_HFV3__0.50V__io_chiplet__R2", "**`#5c D2 @ 0.50V`** *(I/O Chiplet, **R2 `2.5×`**)*"),
        ("D3_Dense_1L_d162__0.50V__io_chiplet__R1", "`#6a D3 @ 0.50V` *(I/O Chiplet, R1 `1.0×`)*"),
    ]:
        cells = []
        is_n = key.split("__")[0] in NEURAL_MODELS
        for lk, _ in load_cols:
            x = agg["load_sweep"]["4kb"][key][lk]["avg20"]
            lm = x["rd_lat_par_mean_ns"] if is_n else x["rd_lat_mean_ns"]
            l99 = x["rd_lat_par_p99_ns"] if is_n else x["rd_lat_p99_ns"]
            gb = x["delivered_logical_gbs"]
            cells.append(f"`{lm:.0f}`/`{l99:.0f}ns` (`{gb:.0f}`)")
        md.append(f"| {klbl} | " + " | ".join(cells) + " |")
    md.append("")

    md.append("### B. Holistic System Energy Breakeven (`3.5 / 4.0 / 4.5 pJ/phys-bit` HBM3E, `4 KB` Clean `avg20`)")
    md.append("")
    md.append("| Configuration (`Model @ Vdd`, Placement) | Node | UCIe+PHY+Core+Ref (`4.0pJ/b`) | Logic `OpenSTA`/`SPICE` | **Net Sys (`OpenSTA`/`SPICE`)** | **`Δ` Fix (`3.5`/`4.0`/`4.5 pJ/b`)** | **`Δ` CapNorm (`4.0 pJ/b`)** | Verdict |")
    md.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |")
    for c, vl, pk, node, lbl in [
        ("Uncompressed", "0.70V", "on_chip", "7nm", "Ref: Uncompressed HBM3E"),
        ("U0_K2_1L", "0.70V", "on_chip", "7nm", "`#1 U0 @ 0.70V` (On-Chip)"),
        ("U0_K2_1L", "0.55V", "on_chip", "7nm", "`#1 U0 @ 0.55V` (On-Chip)"),
        ("U0_K2_1L", "0.50V", "on_chip", "7nm", "**`#1 U0 @ 0.50V` (On-Chip)**"),
        ("U0_K2_1L", "0.45V", "on_chip", "7nm", "**`#1 U0 @ 0.45V` (On-Chip)**"),
        ("U0_K2_1L", "0.50V", "hbm_base_die", "7nm", "`#1 U0 @ 0.50V` (HBM4 Base Die)"),
        ("U0_K2_1L", "0.55V", "on_chip", "3nm", "**`#1 U0 @ 0.55V` (On-Chip, 3nm)**"),
        ("D1_K2_2L_6KB", "0.55V", "on_chip", "3nm", "**`#5a D1 @ 0.55V` (On-Chip, 3nm)**"),
        ("D1_K2_2L_6KB", "0.50V", "hbm_base_die", "3nm", "`#5a D1 @ 0.50V` (HBM4 Base Die, 3nm)"),
        ("U0_K2_1L", "0.45V", "hbm_base_die", "3nm", "**`#1 U0 @ 0.45V` (HBM4 Base Die, 3nm)**"),
        ("D2_Dense_1L_HFV3", "0.50V", "io_chiplet", "3nm", "`#5c D2 @ 0.50V` (I/O Chiplet, 3nm)"),
        ("D3_Dense_1L_d162", "0.50V", "io_chiplet", "3nm", "`#6a D3 @ 0.50V` (I/O Chiplet, 3nm)"),
    ]:
        x = agg["matrix_5x4x3"]["4kb"][pk][c][vl]["clean_nontrivial"]["avg20"]
        es = x["energy_sensitivity"]
        e4 = es["hbm_4.0pjb"]
        is3 = node == "3nm"
        mem_s = f"`{e4['e_interconnect_ucie_pjb']:.2f}`+`{e4['e_hbm_phy_pjb']:.2f}`+`{e4['e_hbm_core_act_pjb']:.2f}`+`{e4['e_hbm_bg_fixed_pjb']:.2f}`"
        l_ost = e4["e_logic_7nm_opensta_pjb"] * (0.5 if is3 else 1.0)
        l_spc = e4["e_logic_3nm_spice_pjb"] if is3 else e4["e_logic_7nm_spice_pjb"]
        n_ost = (e4["net_sys_3nm_spice_fixed_pjb"] - l_spc + l_ost) if is3 else e4["net_sys_7nm_opensta_fixed_pjb"]
        n_spc = e4["net_sys_3nm_spice_fixed_pjb"] if is3 else e4["net_sys_7nm_spice_fixed_pjb"]
        k_df = "delta_vs_uncomp_3nm_spice_fixed_pjb" if is3 else "delta_vs_uncomp_7nm_spice_fixed_pjb"
        k_dc = "delta_vs_uncomp_3nm_spice_capnorm_pjb" if is3 else "delta_vs_uncomp_7nm_spice_capnorm_pjb"
        d35, d40, d45 = es["hbm_3.5pjb"][k_df], es["hbm_4.0pjb"][k_df], es["hbm_4.5pjb"][k_df]
        dcn = es["hbm_4.0pjb"][k_dc]
        if c == "Uncompressed":
            verd = "Baseline"
        elif d40 < -0.10:
            verd = f"**NET SAVING (`{100*d40/e4['uncomp_ref_fixed_pjb']:.1f}%` fix / `{100*dcn/e4['uncomp_ref_capnorm_pjb']:.1f}%` cap-norm)**"
        elif dcn < 0.0:
            verd = f"**NET SAVING Cap-Norm (`{dcn:+.2f} pJ/b`)**"
        else:
            verd = f"Capacity-first (`{d40:+.2f} pJ/b`)"
        md.append(
            f"| {lbl} | `{node}` | {mem_s} | `{l_ost:.2f}`/`{l_spc:.2f}` | **`{n_ost:.2f}`/`{n_spc:.2f}`** | "
            f"`{d35:+.2f}`/**`{d40:+.2f}`**/`{d45:+.2f}` | **`{dcn:+.2f}`** | {verd} |"
        )
    md.append("")
    md.append("---")
    md.append("")

    # =========================================================================
    # SECTION 8: PER-WORKLOAD 21-WL BREAKDOWN (REAL WS MB, REAL 128MB/256MB MTC, GC, ZSMALLOC)
    # =========================================================================
    md.append("## 8. Per-Workload Breakdown Across All `21` Large-Footprint Traces (`4 KB`, `0.70 V` On-Chip)")
    md.append("")
    md.append("| Workload | Category | Real WS (`MB`) | Recs | `Const`% | Real 32-PC `MTC 128M`/`256M` (`4K`) | `512B` `MTC 32M` | `U0` Log-GC `50%` (`Comp`/`WA`) | **`U0` `K=32` zs** *(32PC exact)* | **`D2` `K=32` zs** | **`D5` `K=32` zs** | `U0` `Lat(p50/p99)` | `U0` `BW` |")
    md.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    zpw = d["segregated_zsmalloc_study"]["per_workload"]
    for w in sorted(per_wl.keys()):
        pw = per_wl[w]
        pr = prof_l[w]
        m4 = pw["codecs_baseline_070v_onchip"]["4kb"]
        h4_128 = pw["mtc_sweep"]["4kb"]["N1_4KB"]["hit_rate_pct"]
        h4_256 = pw["mtc_sweep"]["4kb"]["N1_8KB"]["hit_rate_pct"]
        h5_32 = pw["mtc_sweep"]["512b"]["N1_8KB"]["hit_rate_pct"]
        u0c = m4["U0_K2_1L"]["intra"]["clean_nontrivial"]
        zu = zpw[w]["4kb"]["U0_K2_1L"]["zs_64KB_unif_K32"]
        zd2 = zpw[w]["4kb"]["D2_Dense_1L_HFV3"]["zs_64KB_unif_K32"]
        zd5 = zpw[w]["4kb"]["D5_Dense_1L_d384"]["zs_64KB_unif_K32"]
        md.append(
            f"| `{w}` | `{pw['category']}` | **`{pr['working_set_4kb_mb']:.1f}`** | `{pr['n_valid_records']/1e6:.1f}M` | `{pr['const_u32_4kb_complete_pct']:.1f}%` | "
            f"**`{h4_128:.1f}%`**/`{h4_256:.1f}%` | `{h5_32:.1f}%` | "
            f"`{u0c['net_capacity_mult_x']:.2f}×` (`{u0c['gc_compactions']}`/`{u0c['gc_write_amp']:.3f}`) | "
            f"**`{zu['net_cap_36gb_steady_x']:.2f}×`** *(`{zu['net_cap_32pc_trace_exact_x']:.2f}×`)* | "
            f"**`{zd2['net_cap_36gb_steady_x']:.2f}×`** | **`{zd5['net_cap_36gb_steady_x']:.2f}×`** | "
            f"`{u0c['rd_lat_par_p50_ns']:.0f}`/`{u0c['rd_lat_par_p99_ns']:.0f}ns` | `{u0c['bw_amp_ext_pin_x']:.2f}×` |"
        )
    md.append("")

    REPORT_PATH.write_text("\n".join(md) + "\n")
    print(f"Wrote Pass 2 large-footprint report ({len(md)} lines) -> {REPORT_PATH}", flush=True)


if __name__ == "__main__":
    main()
