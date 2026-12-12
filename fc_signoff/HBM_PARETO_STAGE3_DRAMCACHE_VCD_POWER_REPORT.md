# Stage-3 CPU DRAM-Cache Real 3D-SPEF SDF-VCD Power, di/dt, Glitch & 55°C/90°C Thermal Audit

**Date:** 2026-12-07 | **Pane:** `%57` (`power-vcd`) | **Priority #1:** Zero-Black-Box CPU DRAM-Cache Signoff
**Primary JSON:** `/home/matt/compression/results/stage3_dramcache_vcd_power_audit.json` (**32/32 replays**, **0 NaNs/Infs**, **100.00% VCD net coverage**)
**Source SDF-GLS VCDs (`%55`):** `/home/matt/compression/results/dramcache_stage2_windows/sdf_gls_ctrl_dc_*.vcd` (**8/8 VCDs**, `7,196/7,196` cycles, `0/0/0` mismatch vs Verilator, `V=0/0/0`, `0` SDF errors)

---

## 1. Executive Summary & 100% Final Silicon Linkage

This audit replays all **8 FINAL 3D-SPEF SDF-GLS Stage-2 CPU DRAM-Cache VCDs** (`win1`–`win4` × `0.70V @ 1.00 GHz` & `0.50V @ 0.342 GHz`) across the full `(SLVT, LVT) × (55°C, 90°C)` matrix using our C++17 event-driven power engine (`vcd_timebased_power`):

- **Controller (`%50` FINAL `pc_hbm3e_ctrl_dramcache`):** `51,315` stdcells, `6,516` FFs, `53,488` 3D-SPEF nets (`105.55 pF` wire cap / `219.69 pF` net cap), **`183,669 / 183,669`** exact OpenSTA `2.3.1` post-`.spef` pin slews (**0 missing cells, 0 warnings, 100.00% VCD net coverage**). OpenSTA leakage cross-check: `0.00–0.05%` agreement across all 4 `(0.70V/0.50V × SLVT/LVT)` corners.
- **5 Compiled BSIM4 Macros (`%53` FINAL 72-Corner `ngspice-42` BSIM4):**
  - `sram_mtc_16kb_6t`, `sram_dbc_16kb_6t`, `sram_mbpf_512b_6t`, `sram_beatbuf_8kb_6t`, and `blk_avfs_canary_500`
  - Loaded natively at `TT_0700_55C`, `TT_0700_90C`, `TT_0500_55C`, and `TT_0500_90C` (`0` warnings, `0.000000%` error vs `dramcache_3_srams_signoff.json`), clocked on the exact CTS-matched `clk_sram` domain with live per-cycle **CE-gated active vs. standby** array energy.

### Headline Silicon Findings
1. **CPU DRAM-Cache Hardware Is Power-Free on the HBM3E/HBM4 Base Die:**
   - At **`0.70V @ 1.00 GHz`**, the entire `pc_hbm3e_ctrl_dramcache` + 5 BSIM4 SRAM/AVFS subsystem consumes just **`10.18–10.55 mW/PC`** (`SLVT 55°C`) → **`12.24–12.61 mW/PC`** (`SLVT 90°C`, `32-PC = 0.392–0.404 W`), dropping **`30.7–31.5%`** in **`LVT 90°C`** to **`8.38–8.73 mW/PC`** (**`32-PC = 0.268–0.279 W`**; total leakage cut **`6.11×`** from `3.46 mW` to `0.567 mW/PC`).
   - At **`0.50V @ 0.342 GHz`**, total power is **`2.14–2.20 mW/PC`** (`SLVT 55°C`) → **`2.83–2.89 mW/PC`** (`SLVT 90°C`, `32-PC = 90.5–92.5 mW`), and **`1.65–1.72 mW/PC`** in **`LVT 90°C`** (**`32-PC = 52.9–54.9 mW`**, **`−40.7% to −41.5%`** vs SLVT, leakage cut **`5.09×`** from `1,145 µW` to `225 µW/PC`).
   - All **5 `%53` BSIM4 SRAM/AVFS macros combined** draw only **`0.73–0.90 mW/PC`** dynamic (`0.13–0.16 mW/PC` at `0.50V`) and **`22.1 µW` (`55°C`) → `69.9 µW` (`90°C`)** static leakage at `0.70V` (**just `2.24 mW` across all 32 PCs at `90°C`!**).
   - Compared to `%50`'s earlier K=32 `zsmalloc` controller (`pc_hbm3e_ctrl_cap_bw`: `10.0–11.5 mW/PC` @ `0.70V 90°C SLVT`), adding the full CPU DRAM-Cache (16 KB MTC + 16 KB DBC + 512 B MBPF + 3-Wall Roofline + Drain FSM = `+23,888` cells) adds only **`+1.1–2.4 mW/PC`** (`+0.04–0.08 W` across all 32 PCs!).
2. **Exact Architectural Mode Verification Inside SDF-GLS Waveforms:**
   - `win1` (`DDR5 2× GAPBS PR Q4 Active`): `codec_clk_en = 13.80%`, `mtc_16kb = 2.01%`, `dbc_16kb = 1.11%`, `mbpf_512b = 0.70%`, `buf_8kb = 13.80%` (`2,336` active SRAM accesses / `7,594` standby edges).
   - `win3` (`DDR5 3× Crypto AES Mode 00 1w64`): **`codec_clk_en = 0.000%`** (strict zero codec wake!).
   - `win4` (`Dynamic Switch Q4 → 1w64 + Drain`): `codec_clk_en = 10.25%`, `buf_8kb = 17.39%`, **`bk_cmd_drain = 44`** (exact match to Verilator golden!).
3. **Idle-Bubble Clock-Tree Burn & Rev-2 ICG Opportunity:**
   - Because DDR5/CXL3 backing-store latency produces `65.2%` (`win1`), `69.2%` (`win4`), `94.0%` (`win3`), and `97.2%` (`win2`) true transaction-idle cycles, the ungated `6,516`-FF clock tree (`8.01 mW` @ `0.70V`) accounts for **`41.4%–63.6%`** of total window energy (`34.9%–53.2%` at `0.50V`). Coarse-grain ICG gating on idle DRAM-Cache sub-FSMs would cut controller power by **~2×** in Rev 2.

---

## 2. `0.70V @ 1.00 GHz` CPU DRAM-Cache Power, Telemetry, Glitch & `di/dt` Matrix

| Stage-2 Window (`100.00%` VCD Cov) | Cyc | `codec_en` | `mtc`/`dbc`/`mbpf`/`buf` CE% | Idle Clk Burn% | SLVT `55°C` (mW) | SLVT `90°C` (mW) | SLVT `90°C` Leak (µW) | LVT `55°C` (mW) | LVT `90°C` (mW) | LVT `90°C` Leak (µW) | 5-Macro Dyn (mW) | `.sdf` Glitch% (nc) | Peak Cyc (mW) | PAPR | Peak `di/dt` (mA/ns) |
| :--- | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `win1_ddr5_2x_gapbs_pr_q4_active` | 1,986 | 13.80% | `2.0 / 1.1 / 0.7 / 13.8` | 41.4% | 10.550 | **12.609** | 3,465 | 8.355 | **8.734** | 567 | 0.896 | 13.95% | 16.76 | 1.33× | 1,589.7 |
| `win2_cxl3_2x_gapbs_bfs_sparse_mbpf` | 1,590 | 0.00% | `0.3 / 0.0 / 0.5 / 0.0` | 63.6% | 10.184 | **12.242** | 3,463 | 8.002 | **8.381** | 567 | 0.730 | 9.63% | 14.29 | 1.17× | 1,588.7 |
| `win3_ddr5_3x_crypto_aes_mode00_1w64` | 1,590 | **0.00%** | `0.0 / 0.0 / 1.3 / 2.4` | 61.1% | 10.266 | **12.321** | 3,455 | 8.083 | **8.461** | 566 | 0.748 | 10.85% | 17.37 | 1.41× | 1,588.9 |
| `win4_dynamic_switch_q4_to_1w64_drain` | 1,990 | 10.25% | `0.8 / 0.0 / 1.4 / 17.4` | 44.0% | 10.534 | **12.591** | 3,459 | 8.342 | **8.720** | 566 | 0.894 | 9.92% | 17.43 | 1.38× | 1,589.2 |

*Native `0.70V` 5-macro BSIM4 leakage (`sram_mtc_16kb_6t` + `sram_dbc_16kb_6t` + `sram_mbpf_512b_6t` + `sram_beatbuf_8kb_6t` + `blk_avfs_canary_500`) = `22.1 µW` (`55°C`) → `69.9 µW` (`90°C`).*

---

## 3. `0.50V @ 0.342 GHz` Near-Threshold HBM4 Base Die Matrix & 32-PC Rollup

| Stage-2 Window | `0.50V` SLVT `55°C` (mW) | `0.50V` SLVT `90°C` (mW) | `0.50V` LVT `55°C` (mW) | `0.50V` LVT `90°C` (mW) | LVT `90°C` Savings | `.sdf` Glitch% (nc) | 32-PC `0.70V 90°C` (SLVT / LVT) | 32-PC `0.50V 90°C` (SLVT / LVT) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `win1_ddr5_2x_gapbs_pr_q4_active` | 2.198 | 2.891 | 1.563 | **1.715** | **−40.7%** | 11.61% | `0.404 W` / **`0.279 W`** | `92.5 mW` / **`54.9 mW`** |
| `win2_cxl3_2x_gapbs_bfs_sparse_mbpf` | 2.135 | 2.829 | 1.502 | **1.654** | **−41.5%** | 7.61% | `0.392 W` / **`0.268 W`** | `90.5 mW` / **`52.9 mW`** |
| `win3_ddr5_3x_crypto_aes_mode00_1w64` | 2.151 | 2.844 | 1.517 | **1.668** | **−41.4%** | 10.13% | `0.394 W` / **`0.271 W`** | `91.0 mW` / **`53.4 mW`** |
| `win4_dynamic_switch_q4_to_1w64_drain` | 2.196 | 2.890 | 1.562 | **1.713** | **−40.7%** | 9.67% | `0.403 W` / **`0.279 W`** | `92.5 mW` / **`54.8 mW`** |

*Native `0.50V` 5-macro BSIM4 leakage = `7.3 µW` (`55°C`) → `23.8 µW` (`90°C`).*

---

## 4. Stage-3 CPU DRAM-Cache Power & Thermal Audit Figure

![Stage-3 CPU DRAM-Cache SDF-VCD Audit](/home/matt/compression/fc_signoff/hbm_pareto_power/fig_stage3_dramcache_vcd_audit.png)
