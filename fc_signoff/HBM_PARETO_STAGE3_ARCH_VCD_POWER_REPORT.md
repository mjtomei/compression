# Stage-3 Real Arch-Driven SDF-VCD Power, di/dt, Glitch & Thermal Leakage Audit

**Date:** 2026-12-06 | **Pane:** `%57` (`power-vcd`) | **Spec:** `POST_SIGNOFF_COSIM_SPEC.md` (Stage 3)
**Primary JSON:** `/home/matt/compression/results/stage3_arch_vcd_power_audit.json` (**120** event-driven replays, **0 NaNs/Infs**)
**Source GLS Manifest (`%55`):** `/home/matt/compression/fc_signoff/hbm_pareto_gls/stage2_arch_driven_sdf_gls.json` (**32/32 PASS**, `0` ctrl/data/X-prop mismatches across `12,227` real arch-driven cycles)

---

## 1. Executive Summary & Final Silicon Linkage

This audit replays **100% FINAL signed-off silicon artifacts** against **30 real 3D-SPEF SDF-GLS VCD waveforms** (`16` arch-driven Stage-2 windows from `%39`→`%55` + `14` bonus real-4KB-page windows from `%54`→`%55`) using our C++17 streaming event-driven engine (`vcd_timebased_power`):

- **Controller (`%50` FINAL K=32 `zsmalloc`):** `pc_hbm3e_ctrl_cap_bw` (`27,427` stdcells, `4,473` FFs, `50.09 pF` 3D-SPEF wire cap, `90,430/90,430` exact OpenSTA `2.3.1` post-`.spef` pin slews, **99.997% VCD net coverage**).
- **Compiled SRAMs & AVFS (`%53` FINAL 60-Corner `ngspice-42` BSIM4):** `sram_mtc_9kb_6t`, `sram_beatbuf_8kb_6t`, and `blk_avfs_canary_500` loaded natively at `TT_0700_55C`, `TT_0700_90C`, `TT_0500_55C`, and `TT_0500_90C` (`0` warnings, `0.00000%` error vs `hbm_pareto_compiled_srams_signoff.json`), with live per-cycle **CE-gated active vs. standby** array energy.
- **Thermal & VT Calibration (`ngspice-42` BSIM4):** Exact ASAP7 BSIM4 stdcell thermal leakage multipliers (`SLVT`: `0.70V 55°C/25°C = 2.5845×`, `90°C/25°C = 6.3421×`, `0.50V 90°C/55°C = 2.5230×`; `LVT`: `0.70V 55°C/25°C = 3.1506×`, `90°C/25°C = 9.3986×`, `0.50V 90°C/55°C = 3.0641×`), while BSIM4 SRAM/AVFS macros always use their native `55°C` / `90°C` `.lib`s directly.

### Headline Silicon Findings
1. **90°C Stacked HBM4 Base Die Thermal Leakage & SLVT vs. LVT:**
   - At **`0.70V @ 1.20 GHz` (`90°C`)**, SLVT leakage surges `2.45×` from `55°C` (`0.93 mW`) to **`2.30 mW`** (`20.0–23.3%` of total sub-controller power), whereas **LVT cuts total leakage `6.18×` to `0.372 mW`** (including `42.5 µW` native BSIM4 SRAM/AVFS leakage), lowering total controller+SRAM power by **22.8%–26.6%** (`7.19–8.86 mW` vs `9.79–11.48 mW`).
   - At **`0.50V @ 0.342 GHz` (`90°C`)**, SLVT leakage reaches **36.4–41.1% of total power** (`0.792 mW` out of `1.925–2.178 mW`). **LVT closes timing with `+786.8 ps` positive setup margin** while slashing leakage **`5.21×`** (`152 µW` vs `792 µW`) and cutting total power by **35.2%–40.0%** (`1.156–1.411 mW` per PC → **`37.0–45.1 mW` for an entire 32-PC Base Die controller+SRAM subsystem!**).
2. **Idle-Bubble Clock-Tree Burn (Actionable Rev-2 ICG Opportunity):**
   - The ungated `4,473`-FF controller clock tree burns **`6.77 mW`** continuously at `0.70V @ 1.20 GHz` (`73.7–90.2%` of dynamic power).
   - On sparse/irregular workloads, true transaction-idle bubbles reach **`44.1%`** (`cpu_gapbs_bfs`), **`38.2%`** (`cpu_mode00_pt`), and **`15.4%`** (`gpu_spmv`), wasting **`29.8%`**, **`26.4%`**, and **`10.0%`** of total window energy purely on idle-bubble clock-tree switching!
   - By contrast, dense GPU streaming workloads (`gpu_adamw` `98.4%`, `gpu_sdpa_kv` `97.9%`, `gpu_gemv_bf16` `97.0%` active) have only `1.6–3.0%` idle bubbles (`0.9–1.9%` idle clock burn), while `gpu_adamw` drives `buf_sram_ce` to `82.0%` (`1.39 mW` BSIM4 macro dynamic power vs `0.498 mW` in Pass-Through).
3. **Exact `.sdf` Intra-Cycle Glitch % & Peak `di/dt`:**
   - Non-clock combinational logic `.sdf` glitch share is **`0.86%–1.82%`** on dense GPU streaming (`adamw`, `sdpa_kv`, `gemv_bf16`), rising to **`5.89%`** (`gpu_spmv`), **`8.58%`** (`cpu_gapbs_bfs`), and **`15.02%`** (`cpu_mode00_pt`) on bursty/sparse control transitions (`< 0.47%` of total dynamic power including clock tree everywhere).
   - Peak sub-cycle (`50 ps` bin) `di/dt` is **`1,735–1,754 mA/ns`** per sub-controller at `0.70V` (`1,250–1,260 mA/ns` at `0.50V`), dominated by the synchronous clock-edge current impulse (`PAPR = 1.25×–1.50×` per cycle).

---

## 2. Arch-Driven Stage-2 Power & Telemetry Matrix (`0.70V @ 1.20 GHz`)

| Workload (`arch_driven`) | Cyc | Txn Act% | True Idle% | Idle Clk Burn% | SLVT 55°C (mW) | SLVT 90°C (mW) | SLVT 90°C Leak (µW) | LVT 55°C (mW) | LVT 90°C (mW) | LVT 90°C Leak (µW) | Macro Dyn (mW) | Glitch% (non-clk) | Peak Cyc (mW) | PAPR | Peak di/dt (mA/ns) | Win pJ/b |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gpu_gemv_bf16` | 1,490 | 97.0% | 3.0% | 1.9% | 8.714 | **10.078** | 2,298 | 7.228 | **7.475** | 372 | 0.733 | 1.82% | 14.16 | 1.40× | 1,737.5 | 0.0637 |
| `gpu_sdpa_kv` | 1,444 | 97.9% | 2.1% | 1.2% | 9.646 | **11.013** | 2,302 | 8.146 | **8.394** | 373 | 1.202 | 1.13% | 14.66 | 1.33× | 1,737.5 | 0.0809 |
| `gpu_adamw` | 1,636 | 98.4% | 1.6% | 0.9% | 10.115 | **11.479** | 2,297 | 8.610 | **8.858** | 372 | 1.390 | 0.86% | 14.30 | 1.25× | 1,737.5 | 0.0956 |
| `gpu_spmv` | 1,575 | 84.6% | 15.4% | 10.0% | 9.016 | **10.382** | 2,300 | 7.518 | **7.766** | 373 | 0.819 | 5.89% | 14.68 | 1.41× | 1,753.8 | 0.0876 |
| `gpu_mode00_pt` | 1,552 | 93.3% | 6.7% | 4.1% | 9.505 | **10.870** | 2,298 | 7.998 | **8.245** | 372 | 0.779 | 1.66% | 14.20 | 1.31× | 1,734.7 | 0.0568 |
| `cpu_gapbs_bfs` | 1,484 | 55.9% | 44.1% | **29.8%** | 8.638 | **10.000** | 2,293 | 7.147 | **7.394** | 372 | 0.640 | 8.58% | 15.05 | 1.50× | 1,739.4 | 0.0889 |
| `cpu_duckdb` | 1,649 | 90.3% | 9.7% | 5.9% | 9.707 | **11.064** | 2,284 | 8.211 | **8.458** | 370 | 1.309 | 2.63% | 14.61 | 1.32× | 1,748.8 | 0.0554 |
| `cpu_mode00_pt` | 1,317 | 61.8% | 38.2% | **26.4%** | 8.435 | **9.791** | 2,283 | 6.945 | **7.191** | 370 | 0.498 | 15.02% | 13.92 | 1.42× | 1,751.6 | 0.0675 |

*Notes: Native BSIM4 macro leakage (`sram_mtc_9kb_6t` + `sram_beatbuf_8kb_6t` + `blk_avfs_canary_500`) = `15.75 µW` (`55°C`) → `42.47 µW` (`90°C`) at `0.70V`. Bonus pure `real_4kb_page/mode00_passthrough` confirmed `codec_clk_en = 0.0%`, `mtc_ce = 0.0%`, `buf_ce = 0.0%`, `P_tot = 9.800 mW` (`SLVT 90°C`).*

---

## 3. Near-Threshold HBM4 Base Die Matrix (`0.50V @ 0.342 GHz`, `55°C` vs `90°C`)

| Workload (`arch_driven`) | SLVT 55°C (mW) | SLVT 90°C (mW) | SLVT 90°C Leak (µW) | LVT 55°C (mW) | LVT 90°C (mW) | LVT 90°C Leak (µW) | LVT Total Savings (90°C) | Glitch% (non-clk) | PAPR | Peak di/dt (mA/ns) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gpu_gemv_bf16` | 1.490 | 1.969 | 792 | 1.099 | **1.202** | 152 | **−39.0%** | 1.05% | 1.29× | 1,257.5 |
| `gpu_sdpa_kv` | 1.628 | 2.108 | 792 | 1.238 | **1.340** | 152 | **−36.4%** | 0.85% | 1.22× | 1,257.8 |
| `gpu_adamw` | 1.699 | 2.178 | 792 | 1.308 | **1.411** | 152 | **−35.2%** | 0.66% | 1.19× | 1,257.3 |
| `gpu_spmv` | 1.532 | 2.011 | 792 | 1.140 | **1.243** | 152 | **−38.2%** | 4.17% | 1.31× | 1,257.5 |
| `gpu_mode00_pt` | 1.611 | 2.090 | 792 | 1.218 | **1.321** | 152 | **−36.8%** | 1.63% | 1.24× | 1,257.1 |
| `cpu_gapbs_bfs` | 1.476 | 1.955 | 792 | 1.085 | **1.187** | 152 | **−39.3%** | 6.26% | 1.38× | 1,255.0 |
| `cpu_duckdb` | 1.637 | 2.116 | 792 | 1.246 | **1.348** | 152 | **−36.3%** | 1.92% | 1.25× | 1,259.5 |
| `cpu_mode00_pt` | 1.445 | 1.925 | 792 | 1.053 | **1.156** | 152 | **−39.9%** | 13.44% | 1.31× | 1,249.8 |

*Native `0.50V` BSIM4 macro leakage (`sram_mtc_9kb_6t` + `sram_beatbuf_8kb_6t` + `blk_avfs_canary_500`) = `5.11 µW` (`55°C`) → `14.41 µW` (`90°C`).*

---

## 4. 32-PC Chip-Level Controller + SRAM Subsystem Rollup (`90°C`)

| Workload | 0.70V R1 (32×1) SLVT | 0.70V R1 (32×1) LVT | 0.70V R2 GPU (32×2 + Glue) SLVT | 0.50V R1 (32×1) SLVT | 0.50V R1 (32×1) LVT |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `gpu_gemv_bf16` | 0.323 W (lk 0.073 W) | 0.239 W (lk 0.012 W) | **0.649 W** | 63.0 mW | **38.5 mW** |
| `gpu_sdpa_kv` | 0.352 W (lk 0.074 W) | 0.269 W (lk 0.012 W) | **0.709 W** | 67.4 mW | **42.9 mW** |
| `gpu_adamw` | 0.367 W (lk 0.073 W) | 0.283 W (lk 0.012 W) | **0.739 W** | 69.7 mW | **45.1 mW** |
| `gpu_spmv` | 0.332 W (lk 0.074 W) | 0.248 W (lk 0.012 W) | **0.668 W** | 64.4 mW | **39.8 mW** |
| `cpu_gapbs_bfs` | 0.320 W (lk 0.073 W) | 0.237 W (lk 0.012 W) | 0.644 W | 62.6 mW | **38.0 mW** |
| `cpu_duckdb` | 0.354 W (lk 0.073 W) | 0.271 W (lk 0.012 W) | 0.712 W | 67.7 mW | **43.1 mW** |
| `cpu_mode00_pt` | 0.313 W (lk 0.073 W) | 0.230 W (lk 0.012 W) | 0.630 W | 61.6 mW | **37.0 mW** |

*Codec-lane + top-level bank/chip SPEFs (`%49` final BUG-06-clean U0..D5 banks/tops + `%33` Waves 4–5 D3/D5 macros) will be layered directly onto this controller+SRAM foundation in the final full-chip rollup.*

---

## 5. Stage-3 Power & Audit Figures

![Stage-3 Arch-Driven P(t) Waveforms](/home/matt/compression/fc_signoff/hbm_pareto_power/fig_stage3_arch_pt_waveforms.png)

![Stage-3 Thermal 55C vs 90C & SLVT vs LVT Breakdown](/home/matt/compression/fc_signoff/hbm_pareto_power/fig_stage3_thermal_vt_leakage_55c_90c.png)

![Stage-3 Idle-Bubble Burn, .sdf Glitch %, and Peak di/dt](/home/matt/compression/fc_signoff/hbm_pareto_power/fig_stage3_glitch_didt_idle_burn.png)

---

## 6. FINAL #1 U0 (`hbm3e_u0_1tbs_cap_bw`) 32-PC 1.024 TB/s Full-Chip Hierarchical SDF-VCD Power Rollup

**JSON:** `/home/matt/compression/results/stage3_u0_fullchip_sdf_vcd_power.json` (**0 NaNs/Infs**, **0 SDF errors**, **0 timing violations**)
**Physical Die (`%49` FINAL):** `11.014 × 1.901 mm = 20.935 mm²`, `32` PCs (`256` lanes, `3,712` hardened leaf macros), `38,320` top 3D-SPEF nets (`377.80 pF` top wire / `608.42 pF` net cap, `1,775` top stdcells), `11,778` bank nets/PC (`328.10 pF`, `8,809` bank stdcells/PC), `3,663` lane nets/lane (`53.77 pF`, `1,507` lane stdcells/lane), `28,284.6 pF` total hierarchical cap, `163.2 m` hierarchical wirelength.

### 6.1 `%33` FINAL GPU-Weight-Baked U0 Leaf Macros (Live `iverilog -gspecify` + C++17 SDF-VCD)
| Macro (`%33` FINAL Baked) | GPU Trace (`0.70V` SDF) | CPU Trace (`0.70V` SDF) | Synth α=0.25 (`0.70V` SDF) | Diff `.sdf` Glitch% (GPU) | SLVT `55°C`→`90°C` Leak | LVT `90°C` Leak | ReLU² Sparsity vs α=0.25 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `u0_gpu_w1_0` (`12,188` cells) | **14.42 pJ/cyc** | 13.38 pJ/cyc | 13.54 pJ/cyc | **+5.1%** | `437 → 969 µW` | `142 µW` | +6.5% (BF16 dense input) |
| `u0_gpu_head_0` (`7,667` cells) | **7.27 pJ/cyc** | 7.02 pJ/cyc | 10.31 pJ/cyc | **+4.8%** | `284 → 619 µW` | `91 µW` | **−29.5%** (ReLU² sparse!) |
| `u0_gpu_head_1` (`7,675` cells) | **7.04 pJ/cyc** | 6.87 pJ/cyc | 10.33 pJ/cyc | **+5.1%** | `292 → 641 µW` | `95 µW` | **−31.8%** (ReLU² sparse!) |

### 6.2 Complete 4-Level 32-PC Full-Chip Rollup vs `%49` OpenSTA α=0.25 Baselines
| Operating Point / Workload | SLVT `55°C` | SLVT `90°C` (Leak) | LVT `55°C` | LVT `90°C` (Leak) | SLVT `90°C` pJ/b | LVT `90°C` pJ/b | vs `%49` OpenSTA α=0.25 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **`0.70V @ 2.00 GHz` (1.024 TB/s)** | | | | | | | Ref: **`35.50 W` (`4.33 pJ/b`)** |
| — GPU Active (`gpu_adamw`) | 39.00 W | **40.36 W** (2.34 W) | 35.79 W | **36.01 W** (0.35 W) | 4.93 pJ/b | **4.40 pJ/b** | `1.10×` (`55°C`, incl. `+5%` `.sdf` glitches) |
| — CPU Active (`cpu_duckdb`) | 34.98 W | **36.34 W** (2.33 W) | 32.06 W | **32.29 W** (0.35 W) | 4.44 pJ/b | **3.94 pJ/b** | `0.99×` (`55°C`) |
| — **Mode=00 Pass-Through** | **1.67 W** | **3.02 W** (2.33 W) | **0.78 W** | **1.01 W** (0.35 W) | 0.37 pJ/b | **0.12 pJ/b** | **0.05×** (all 256 lanes clock-gated!) |
| **`0.70V @ 1.20 GHz` (614 GB/s)** | | | | | | | Stage-2 signed-off ctrl-matched |
| — GPU Active (`gpu_adamw`) | 23.79 W | **25.15 W** (2.34 W) | 21.53 W | **21.75 W** (0.35 W) | 5.12 pJ/b | **4.42 pJ/b** | `30.76 W` peak cycle (`90°C SLVT`) |
| — Mode=00 Pass-Through | 1.39 W | **2.74 W** (2.33 W) | 0.51 W | **0.74 W** (0.35 W) | 0.56 pJ/b | **0.15 pJ/b** | — |
| **`0.50V @ 0.489 GHz` (250 GB/s)** | | | | | | | Ref: **`7.53 W` (`3.76 pJ/b`)** |
| — GPU Active (`gpu_adamw`) | 4.56 W | **5.01 W** (0.80 W) | 4.14 W | **4.24 W** (0.16 W) | 2.50 pJ/b | **2.12 pJ/b** | **−33.5% to −43.7% BELOW OpenSTA!** |
| — CPU Active (`cpu_duckdb`) | 4.14 W | **4.59 W** (0.79 W) | 3.74 W | **3.84 W** (0.16 W) | 2.29 pJ/b | **1.92 pJ/b** | **−39.0% to −49.0% BELOW OpenSTA!** |
| — **Mode=00 Pass-Through** | **0.43 W** | **0.88 W** (0.79 W) | **0.14 W** | **0.24 W** (0.16 W) | 0.44 pJ/b | **0.12 pJ/b** | **0.03–0.12×** |
| **`0.50V @ 0.342 GHz` (175 GB/s)** | | | | | | | Stage-2 Base Die ctrl-matched (`LVT` `+787ps` WNS!) |
| — GPU Active (`gpu_adamw`) | 3.29 W | **3.74 W** (0.80 W) | 2.92 W | **3.02 W** (0.16 W) | 2.67 pJ/b | **2.15 pJ/b** | `4.29 W` peak cycle (`90°C SLVT`) |

**4-Level Power Breakdown (`0.70V 2.00 GHz` / `0.50V 0.489 GHz`, GPU Active `SLVT 90°C`):**
- `256` Codec Lanes (leaf macros + BSIM4 SRAM/ROM + `53.8 pF`/lane SPEF): `36.45 W` dyn + `2.14 W` leak (`0.70V`) | `4.02 W` dyn + `0.72 W` leak (`0.50V`)
- `32` PC Bank Fabrics (`8,809` stdcells + `328.1 pF`/PC SPEF): `1.01 W` dyn + `0.13 W` leak (`0.70V`) | `0.125 W` dyn + `0.045 W` leak (`0.50V`)
- `32` K=32 `zsmalloc` Controllers + BSIM4 MTC/BeatBuf/AVFS: `0.49 W` dyn + `0.074 W` leak (`0.70V`) | `0.063 W` dyn + `0.025 W` leak (`0.50V`)
- `1` Top-Level 32-PC Die Fabric (`38,320` nets, `377.8 pF` wire / `608.4 pF` net, `1,775` stdcells): `0.077 W` dyn + `0.0013 W` leak (`0.70V`) | `0.010 W` dyn + `0.0005 W` leak (`0.50V`)

![FINAL U0 32-PC Full-Chip Rollup](/home/matt/compression/fc_signoff/hbm_pareto_power/fig_stage3_u0_fullchip_32pc_rollup.png)

