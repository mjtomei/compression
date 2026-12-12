# HBM3E Pareto Compiled Compact Decoupled-Read 8T HD SRAMs (+125 mV Cap WL-Boost) — Monograph P0 B11 Closure Report (v2 Compact)

**Generated:** `2026-12-08T03:03:45Z`
**Signoff JSON:** [hbm_pareto_compiled_srams_8t_signoff.json](file:///home/matt/compression/results/hbm_pareto_compiled_srams_8t_signoff.json)
**Baseline 6T Report (Preserved Untouched):** [HBM_PARETO_COMPILED_SRAMS_REPORT.md](file:///home/matt/compression/fc_signoff/HBM_PARETO_COMPILED_SRAMS_REPORT.md)
**WSL Deliverable Root:** `windows-wsl:/home/matt/eda/fc_signoff/sram/hbm_pareto_srams_8t/<macro>/`
**WSL 6T/ROM/AVFS Baseline Root (100% Untouched):** `windows-wsl:/home/matt/eda/fc_signoff/sram/hbm_pareto_srams/`

---

## Executive Summary — Compact `1.30×-6T` 8T Silicon Closing Monograph P0 B11 (`1.26×` Total Macro Area!)

Following Matt's physical compaction & lane-aspect directive, we upgraded `SRAM8T_HD_BIT` from our initial `4-CPP × 10-fin` (`0.05832 µm² = 2.00× 6T`) prototype to a **true 7nm FinFET `2-CPP × 13-fin` (`0.108 × 0.351 = 0.037908 µm²/bit = 1.300× 6T`)** butterfly bitcell — matching the **exact `2-CPP` X-pitch of 6T**, sharing `k=1` poly (`Q`) straight into `M_rd_q` and `x=432` `LISD` (`VSS`) directly with `M_pd2`, cutting bitcell area by **`-35.0%`**, halving `C_rbl` (`0.02832 → 0.01443 fF/row`, **`-49%`**) and `R_bl` (`6.415 → 3.208 Ω/row`, **`-50%`**), and re-laying out all **6 lane SRAMs wide & short (`288.00–302.40 µm`)** to match `%49`'s `324 µm` lane tile width!

| Signoff Gate | 6T HD Baseline (`0.50 V 90 °C`) | v1 8T (`2.00×` cell) | **NEW v2 Compact Dual-Vt 8T (`1.30×` cell)** | Status |
|---|---|---|---|---|
| **Bitcell Area (`0/48` DRC, `8/8` LVS, M1–M3)** | `0.02916 µm²` (`2×10` fins) | `0.05832 µm²` (`2.00×`) | **`0.03791 µm²`** (`2×13` fins = **`1.300× 6T`**, `-35%`!) | **PASS** |
| **Total 12-Macro Silicon Area** | `143,304 µm²` (`1.00×`) | `306,354 µm²` (`2.14×`) | **`180,851 µm²` (`1.262× 6T`, `-41.0%` vs v1!)** | **PASS** |
| **U0 Lane `sram_copy_24kb_8t` Footprint** | `164.16 × 54.00` (`8,865 µm²`) | `164.16 × 116.64` (`2.16×`) | **`298.08 × 34.56 µm` (`10,302 µm² = 1.16× 6T`!)** | **PASS** |
| **Unified Rev-2 5× Bank SRAMs (32-PC)** | `0.649 mm²` (`20.3k µm²/PC`) | `1.30 mm²` (`2.00×`) | **`0.804 mm²` (`25.1k µm²/PC = 1.24× 6T`, `6/6` exact 6T X!)** | **PASS** |
| **Read SNM (`0.50 V 90 °C`, Single-Rail!)** | `1.38σ` (`0%` 4MbY) | `9.37σ` (`100%`) | **`9.37σ`** `[9.35, 9.38]` (**`100.00%` 4MbY**) | **PASS** |
| **256-Row 2T-Read LVT RBL (`0.50 V 90 °C`)** | N/A | `10.19σ` (`100%`) | **`11.77σ`** `[11.76, 11.78]` (**`100.00%` 4MbY**, `-49% C_rbl`!) | **PASS** |
| **Write Margin (`0.50 V 55/90 °C`, Real Cap WLB)** | `2.04σ` / `3.74σ` | `6.16σ / 6.32σ` | **`6.09σ` (55 °C) / `6.27σ` (90 °C)** (**`99.77% / 99.92%` 4MbY**) | **PASS** |
| **Read Speed / Energy (`mtc_16kb_8t @ 0.50 V`)** | `418 ps / 0.65 pJ` | `564.8 ps / 0.784 pJ` | **`464.8 ps` (`1.72 GHz`!) / `0.628 pJ` (`-20%` vs v1!)** | **PASS** |
| **DRC / OpenSTA / `iverilog` Gates** | 12/12 untouched | 12/12 PASS | **12/12 `0`-DRC, `0` int `M4–M6`, 48/48 `.lib`, 12/12 `iverilog` `0`-warn** | **PASS** |

---

## 1. Compact `1.300×-6T` Leaf Cells & Extracted 2.5D PEX (`SRAM8T_HD_BIT` & `SRAM_WLB_CAP_DRV`)

Built by [build_sram8t_hd_leafs.py](file:///home/matt/compression/fc_signoff/sram/scripts/build_sram8t_hd_leafs.py) into `windows-wsl:/home/matt/eda/fc_signoff/sram/hbm_pareto_srams_8t/_leaf_cells/`:

| Leaf Cell | Dimensions (`µm`) | Area (`µm²`) | Metal Stack | ASAP7 48-Rule DRC | LVS / FinFETs | Extracted Electrical / PEX |
|---|---|---|---|---|---|---|
| **`SRAM8T_HD_BIT` (v2 Compact)** | `0.108 × 0.351` (`2 CPP × 13 fins`) | **`0.03791`** (`310.5 µm²/KB` core, **`1.300× 6T`**) | **M1–M3 only** | **`0 / 48`** | **Strict `8/8` FinFETs, `0` shorts** | `6` RVT latch + `2` LVT read (`M_rd_q`, `M_rd_wl` on isolated `y=[1188..1296]` stripe; `C_q` dropped `0.145 → 0.100 fF`!) |
| **`SRAM8T_TILE_4x4`** (MY/MX butterfly) | `0.432 × 1.404` | `0.60653` | **M1–M3 only** | **`0 / 48`** | **`128/128` FinFETs** | **`C_rbl=0.01443 fF/r` (`-49%`!)**, `C_wbl=0.02138 fF/r`, `C_wwl=0.04195 fF/c`, **`C_rwl=0.02450 fF/c` (`-20%`!)**, **`R_bl=3.208 Ω/r` (`-50%`!)**, `R_wl=10.986 Ω/c` |
| **`SRAM_WLB_CAP_DRV`** | `0.864 × 0.270` (`16 CPP × 1 row`) | `0.23328` | **M1–M3 only** | **`0 / 48`** | **`28` FinFETs** | 8-fin PMOS header (`k=0,1`) + 8-fin boost driver (`k=2,3`) + 11-finger × 8-fin MOS+MOM cap (`C_boost_unit = 1.772 fF`) |

---

## 2. All 12 Compiled Compact `*_8t` R/W SRAM Macros — Physical & Aspect-Ratio Table

Compiled by [compile_and_char_8t_srams.py](file:///home/matt/compression/fc_signoff/sram/scripts/compile_and_char_8t_srams.py) into `windows-wsl:/home/matt/eda/fc_signoff/sram/hbm_pareto_srams_8t/<macro>/`:
- **All 6/6 Bank/Ctrl SRAMs** keep their **EXACT 6T X-width** (even `sram_mbpf_512b_8t` returns to `10.800 µm`!) while shrinking Y by `37–40%` vs v1.
- **All 6/6 Lane SRAMs** use a **wide, short (`288.00–302.40 µm`) aspect ratio** matching `%49`'s `324 µm` lane tile width — **5 of 6 lane SRAMs are now SHORTER in Y than the original 6T macros** (`sram_copy_24kb_8t`: `34.56 µm` vs `54.00 µm` 6T / `116.64 µm` v1!), completely eliminating the `15,000 µm²` U0 dead zone!

| Macro (`*_8t`) | Group | `W × H` (`µm`) | Fit Strategy | Area (`µm²`, vs 6T) | Phys Cap (Util) | Subarray Tiling | `WLB` Units | Total FinFETs | BEOL DRC / Int `M4–M6` |
|---|---|---:|:---:|---:|---:|---|---:|---:|:---:|
| `sram_mtc_16kb_8t` | bank_ctrl | `129.600 × 56.160` | EXACT 6T X | 7,278.3 (1.24×) | 17.50 KB (74.7%) | `4x2x(256r x 70c)` | 32 | 1,158,048 | 0 / 0 |
| `sram_dbc_16kb_8t` | bank_ctrl | `129.600 × 54.000` | EXACT 6T X | 6,998.4 (1.25×) | 16.50 KB (73.2%) | `4x2x(256r x 66c)` | 32 | 1,092,032 | 0 / 0 |
| `sram_beatbuf_8kb_8t` | bank_ctrl | `69.120 × 51.840` | EXACT 6T X | 3,583.2 (1.20×) | 8.00 KB (69.3%) | `2x2x(256r x 64c)` | 16 | 529,552 | 0 / 0 |
| `sram_mbpf_512b_8t` | bank_ctrl | `10.800 × 25.920` | EXACT 6T X | 279.9 (1.20×) | 0.50 KB (55.5%) | `1x1x(64r x 64c)` | 4 | 33,740 | 0 / 0 |
| `sram_mtc_9kb_8t` | bank_ctrl | `75.600 × 62.640` | EXACT 6T X | 4,735.6 (1.38×) | 10.25 KB (67.2%) | `2x2x(256r x 82c)` | 16 | 674,640 | 0 / 0 |
| `sram_ltag_2kb_8t` | bank_ctrl | `19.440 × 54.000` | EXACT 6T X | 1,049.8 (1.25×) | 2.12 KB (62.9%) | `2x2x(64r x 68c)` | 16 | 143,392 | 0 / 0 |
| `sram_copy_24kb_8t` | lane | `298.080 × 34.560` | WIDE-SHORT LANE | 10,301.6 (1.16×) | 24.00 KB (72.3%) | `12x1x(256r x 64c)` | 48 | 1,581,552 | 0 / 0 |
| `sram_copy_36kb_8t` | lane | `288.000 × 51.840` | WIDE-SHORT LANE | 14,929.9 (1.25×) | 36.00 KB (74.9%) | `9x2x(256r x 64c)` | 72 | 2,382,984 | 0 / 0 |
| `sram_hfv3_72kb_8t` | lane | `288.000 × 99.360` | WIDE-SHORT LANE | 28,615.7 (1.23×) | 72.00 KB (78.1%) | `9x4x(256r x 64c)` | 144 | 4,765,968 | 0 / 0 |
| `sram_copy_72kb_8t` | lane | `288.000 × 99.360` | WIDE-SHORT LANE | 28,615.7 (1.28×) | 72.00 KB (78.1%) | `9x4x(256r x 64c)` | 144 | 4,765,968 | 0 / 0 |
| `sram_rec_80kb_8t` | lane | `302.400 × 103.680` | WIDE-SHORT LANE | 31,352.8 (1.29×) | 80.00 KB (79.2%) | `10x4x(256r x 64c)` | 160 | 5,295,520 | 0 / 0 |
| `sram_rec_112kb_8t` | lane | `302.400 × 142.560` | WIDE-SHORT LANE | 43,110.1 (1.28×) | 112.50 KB (81.0%) | `10x4x(256r x 90c)` | 160 | 7,439,040 | 0 / 0 |
| **TOTAL (12 R/W Macros)** | **6 Bank + 6 Lane** | — | **6/6 Bank X, 6/6 Wide Lane** | **180,851.1 (1.26×)** | **451.375 KB** | — | **844** | **29,862,436** | **0 / 0** |

**Bank Macro Rollups (for `%49` & `%57`):**
- **CPU DRAM-Cache 4× Bank SRAMs** (`mtc_16kb + dbc_16kb + beatbuf_8kb + mbpf_512b`): **`18,139.9 µm²/PC`** (`0.5805 mm²` / 32-PC, **`1.23× 6T`**, only `+3,443.2 µm²/PC` / `+0.1102 mm²` over 32 PCs!).
- **Unified Rev-2 5× Bank SRAMs** (`1× mtc_16kb + 2× dbc_16kb + 1× beatbuf_8kb + 1× mbpf_512b`): **`25,138.3 µm²/PC`** (`0.8044 mm²` / 32-PC, **`1.24× 6T`**, only `+0.1550 mm²` over all 32 PCs!).

---

## 3. 4-Corner `ngspice-42` BSIM4 Characterization (48/48 OpenSTA `.lib`s)

Characterized directly on the compacted `0.03791 µm²` Dual-Vt PEX (`-49% C_rbl`, `-50% R_bl`, `-20% C_rwl`, `-31% C_q`), delivering **18–25% faster reads and lower read energy** than v1 while preserving honest Dual-Vt standby leakage:
- **CPU DRAM-Cache 4× Bank SRAM Leakage:** `82.90 / 251.34 µW/PC` (`0.70 V` 55/90 °C → `8.04 mW` / 32-PC); **`27.52 / 86.34 µW/PC`** (`0.50 V` 55/90 °C → **`2.76 mW` / 32-PC**).
- **Unified Rev-2 5× Bank SRAM Leakage:** `115.09 / 348.93 µW/PC` (`0.70 V` → `11.17 mW` / 32-PC); **`38.20 / 119.87 µW/PC`** (`0.50 V` → **`3.84 mW` / 32-PC**).

### 3.1 `0.70 V` Corners (`TT_0700_55C` / `TT_0700_90C`, Native WL, Boost Gated OFF)

| Macro (`*_8t`) | `t_rd / t_wr` @ 55°C (ps) | `t_rd` @ 90°C (ps) | `F_max` 55°C (GHz) | `E_rd / E_wr` (pJ) | Leak 55°C / 90°C (µW) |
|---|---:|---:|---:|---:|---:|
| `sram_mtc_16kb_8t` | 149.4 / 119.5 | 153.7 | 5.36 | 1.227 / 2.056 | 34.14 / 103.50 |
| `sram_dbc_16kb_8t` | 148.6 / 118.4 | 152.9 | 5.38 | 1.304 / 2.192 | 32.19 / 97.58 |
| `sram_beatbuf_8kb_8t` | 139.7 / 109.4 | 143.9 | 5.73 | 0.705 / 1.350 | 15.61 / 47.31 |
| `sram_mbpf_512b_8t` | 107.1 / 92.1 | 109.5 | 7.47 | 0.021 / 0.023 | 0.97 / 2.96 |
| `sram_mtc_9kb_8t` | 144.0 / 115.2 | 148.5 | 5.56 | 0.986 / 1.819 | 19.99 / 60.62 |
| `sram_ltag_2kb_8t` | 112.6 / 98.1 | 115.0 | 7.10 | 0.466 / 0.708 | 4.14 / 12.57 |
| `sram_copy_24kb_8t` | 169.3 / 139.0 | 173.6 | 4.73 | 0.398 / 0.559 | 46.81 / 141.94 |
| `sram_copy_36kb_8t` | 170.3 / 140.0 | 174.6 | 4.70 | 0.212 / 0.293 | 70.22 / 212.90 |
| `sram_hfv3_72kb_8t` | 176.9 / 146.7 | 181.2 | 4.52 | 0.452 / 0.614 | 140.45 / 425.81 |
| `sram_copy_72kb_8t` | 176.9 / 146.7 | 181.2 | 4.52 | 0.452 / 0.614 | 140.45 / 425.81 |
| `sram_rec_80kb_8t` | 179.6 / 149.3 | 183.8 | 4.46 | 0.471 / 0.632 | 156.05 / 473.12 |
| `sram_rec_112kb_8t` | 187.8 / 159.7 | 192.3 | 4.26 | 0.510 / 0.673 | 219.45 / 665.32 |

### 3.2 `0.50 V` Base-Die Corners (`TT_0500_55C` / `TT_0500_90C`, Real Laid-Out `+120–127 mV` Cap WL-Boost)

| Macro (`*_8t`) | Boost `WWL / RWL` (mV) | `t_rd / t_wr` @ 55°C (ps) | `t_rd` @ 90°C (ps) | `F_max` 55°C (GHz) | `E_rd / E_wr` (pJ) | Leak 55°C / 90°C (µW) |
|---|---:|---:|---:|---:|---:|---:|
| `sram_mtc_16kb_8t` | +122 / +117 | 464.8 / 357.6 | 481.5 | 1.72 | 0.628 / 1.048 | 11.33 / 35.55 |
| `sram_dbc_16kb_8t` | +121 / +119 | 462.4 / 353.9 | 479.0 | 1.73 | 0.668 / 1.119 | 10.68 / 33.52 |
| `sram_beatbuf_8kb_8t` | +120 / +120 | 438.4 / 329.2 | 454.9 | 1.82 | 0.361 / 0.689 | 5.18 / 16.25 |
| `sram_mbpf_512b_8t` | +120 / +120 | 343.4 / 294.5 | 352.4 | 2.33 | 0.011 / 0.012 | 0.32 / 1.02 |
| `sram_mtc_9kb_8t` | +125 / +116 | 451.8 / 350.5 | 469.0 | 1.77 | 0.505 / 0.925 | 6.64 / 20.82 |
| `sram_ltag_2kb_8t` | +122 / +118 | 358.4 / 311.5 | 367.5 | 2.23 | 0.239 / 0.352 | 1.38 / 4.32 |
| `sram_copy_24kb_8t` | +120 / +120 | 517.0 / 407.7 | 533.4 | 1.55 | 0.204 / 0.285 | 15.54 / 48.76 |
| `sram_copy_36kb_8t` | +120 / +120 | 519.6 / 410.4 | 536.1 | 1.54 | 0.109 / 0.150 | 23.31 / 73.14 |
| `sram_hfv3_72kb_8t` | +120 / +120 | 537.2 / 428.0 | 553.7 | 1.49 | 0.231 / 0.313 | 46.62 / 146.28 |
| `sram_copy_72kb_8t` | +120 / +120 | 537.2 / 428.0 | 553.7 | 1.49 | 0.231 / 0.313 | 46.62 / 146.28 |
| `sram_rec_80kb_8t` | +120 / +120 | 544.2 / 435.0 | 560.7 | 1.47 | 0.241 / 0.323 | 51.80 / 162.53 |
| `sram_rec_112kb_8t` | +127 / +118 | 568.7 / 471.0 | 586.2 | 1.41 | 0.260 / 0.343 | 72.84 / 228.56 |

*(Every macro now closes **`>= 1.41 GHz` @ `0.50 V`** [>4.1× headroom vs `0.342 GHz` base-die target] and **`>= 4.26 GHz` @ `0.70 V`**!)*

---

## 4. Verification Gates (100% PASS)

1. **KLayout 48-Rule ASAP7 DRC & LVS:** Compact `SRAM8T_HD_BIT` (`0/48` DRC, `8/8` LVS, `0` shorts), `SRAM8T_TILE_4x4` (`0/48` DRC, `128/128` FETs), `SRAM_WLB_CAP_DRV` (`0/48` DRC, `28` FETs), and **12/12 compiled `*_8t` macros (`0` BEOL DRC, `0` interior `M4–M6` shapes)**.
2. **OpenSTA / OpenROAD Signoff:** **48/48 corner `.lib`s + 12/12 `.lef`s** loaded cleanly (`0` errors).
3. **Icarus Verilog 12.0 (`-g2012 -Wall`):** **12/12 `*_8t.v` PASS (`0` warnings)**, identical port lists to `*_6t.v`, BUG-07 clean.
4. **Baseline Isolation:** All 18 baseline directories in `windows-wsl:/home/matt/eda/fc_signoff/sram/hbm_pareto_srams/` (12 `*_6t`, 5 Via-ROMs `[13.1–16σ]`, `blk_avfs_canary_500`) verified **100% untouched**.

---

## 5. Foundry-Grade High-N (`N=2,000`) + MPFP IS (`N_IS=2,000`) Proof on Compacted PEX (`120,000` Real `ngspice-42` Trials)

Executed by [run_highn_is_mc_8t.py](file:///home/matt/compression/fc_signoff/sram/scripts/run_highn_is_mc_8t.py) across `30` total cases (`120,000` real `ngspice-42` BSIM4 simulations, including direct re-verification on the compacted `0.03791 µm²` 2.5D PEX `C_rbl = 3.694 fF`, `C_wwl = 2.685 fF`, `R_wl = 762.5 Ω`, with `σ_global = 15 mV`, `σ_local_1fin = 28 mV`, `σ_drv_8fin = 9.9 mV`, and **`σ_C = 5%` boost-cap mismatch**):

| Case ID | Failure Mode & Corner (Compacted `1.30×-6T` Dual-Vt Silicon) | Crude `N=2k` Mean ± σ | Skew / Kurt | MPFP IS `σ_eff` [95% CI] | `P_fail` | ESS | `1 Mb / 4 Mb` Array Yield |
|---|---|---:|---:|---:|---:|---:|---:|
| `8t_rsnm_070_55c` | **(a) Read/Hold SNM** `0.70V 55°C` | 228.5 ± 9.8 mV | -0.85 / +0.91 | **13.61σ** [13.59, 13.64] | `1.78e-42` | 39.2 | 100.00% / 100.00% |
| `8t_rsnm_070_90c` | **(a) Read/Hold SNM** `0.70V 90°C` | 220.6 ± 9.9 mV | -0.73 / +0.59 | **13.31σ** [13.29, 13.33] | `1.06e-40` | 69.1 | 100.00% / 100.00% |
| `8t_rsnm_050_55c` | **(a) Read/Hold SNM** `0.50V 55°C` | 149.0 ± 9.4 mV | -0.93 / +1.05 | **9.58σ** [9.56, 9.60] | `5.05e-22` | 122.6 | 100.00% / 100.00% |
| `8t_rsnm_050_90c` | **(a) Read/Hold SNM** `0.50V 90°C` | 143.1 ± 9.8 mV | -0.97 / +1.07 | **9.37σ** [9.35, 9.38] | `3.80e-21` | 158.0 | 100.00% / 100.00% |
| `8t_rbl256_lvt_cmp_070_55c` | **(b) 256r LVT RBL** `0.70V 55°C` (`C_rbl=3.69fF`) | 703.9 ± 1.9 mV | -3.07 / +16.22 | **10.06σ** [10.04, 10.07] | `4.24e-24` | 157.0 | 100.00% / 100.00% |
| `8t_rbl256_lvt_cmp_070_90c` | **(b) 256r LVT RBL** `0.70V 90°C` (`C_rbl=3.69fF`) | 699.3 ± 2.9 mV | -2.48 / +14.33 | **9.96σ** [9.94, 9.98] | `1.15e-23` | 137.4 | 100.00% / 100.00% |
| `8t_rbl256_lvt_cmp_050_55c` | **(b) 256r LVT RBL** `0.50V 55°C` (`C_rbl=3.69fF`, Cap RWL) | 502.7 ± 1.7 mV | -3.97 / +34.32 | **12.77σ** [12.76, 12.79] | `1.16e-37` | 128.0 | 100.00% / 100.00% |
| `8t_rbl256_lvt_cmp_050_90c` | **(b) 256r LVT RBL** `0.50V 90°C` (`C_rbl=3.69fF`, Cap RWL) | 497.8 ± 3.9 mV | -2.38 / +15.76 | **11.77σ** [11.76, 11.79] | `2.77e-32` | 141.3 | 100.00% / 100.00% |
| `8t_wlb8f_wr_070_55c` | **(c) Write Margin** `0.70V 55°C` (Native, Boost OFF) | 191.1 ± 31.6 mV | -0.00 / +0.13 | **5.91σ** [5.88, 5.94] | `1.71e-09` | 111.3 | 99.82% / 99.29% |
| `8t_wlb8f_wr_070_55c_bst` | **(c) Write Margin** `0.70V 55°C` (Opt Fractional Boost) | 302.4 ± 31.0 mV | -0.07 / -0.06 | **9.06σ** [8.99, 9.23] | `6.78e-20` | 6.1 | 100.00% / 100.00% |
| `8t_wlb8f_wr_070_90c` | **(c) Write Margin** `0.70V 90°C` (Native, Boost OFF) | 194.1 ± 31.1 mV | -0.06 / +0.10 | **6.07σ** [6.05, 6.09] | `6.44e-10` | 169.7 | 99.93% / 99.73% |
| `8t_wlb8f_wr_cmp_050_55c` | **(c) Write Margin** `0.50V 55°C` (**8f LVT Cap WLB, 5% C**) | 178.5 ± 28.3 mV | -0.00 / +0.14 | **6.09σ** [6.07, 6.12] | `5.55e-10` | 190.8 | 99.94% / 99.77% |
| `8t_wlb8f_wr_cmp_050_90c` | **(c) Write Margin** `0.50V 90°C` (**8f LVT Cap WLB, 5% C**) | 181.7 ± 29.6 mV | -0.04 / +0.17 | **6.27σ** [6.25, 6.29] | `1.82e-10` | 151.9 | 99.98% / 99.92% |

---

## 6. Sync Action Items for `%49`, `%57`, `%55`, `%54`, and `%35`

- **`%49` (Floorplan / GDS):** Re-rsync `windows-wsl:/home/matt/eda/fc_signoff/sram/hbm_pareto_srams_8t/` (`.gds/.lef/.lib/.v`) to `arch-home`! All 6 Bank SRAMs keep **EXACT 6T X-widths** (`129.60, 129.60, 69.12, 10.80, 75.60, 19.44 µm`) with `-38%` shorter Y (`51.84–62.64 µm`), and all 6 Lane SRAMs are now **wide & short (`288.00–302.40 µm`)** (`sram_copy_24kb_8t = 298.08 × 34.56 µm`, `copy_36kb_8t = 288.00 × 51.84 µm`, `hfv3/copy_72kb_8t = 288.00 × 99.36 µm`, `rec_80kb_8t = 302.40 × 103.68 µm`, `rec_112kb_8t = 302.40 × 142.56 µm`)!
- **`%57` (Power / VCD):** Refresh `stage3_final_cache/sram_libs_8t/` from `windows-wsl:/home/matt/eda/fc_signoff/sram/hbm_pareto_srams_8t/` — active read energies dropped **`-18%` to `-25%`** (`mtc_16kb_8t` `0.50V` `E_rd = 0.628 pJ`, `beatbuf_8kb_8t` `E_rd = 0.361 pJ`), while leakage is identical (`4.07 mW` / 32-PC @ `0.50 V 90 °C` for 5× Rev-2 + AVFS)!
- **`%55` / `%54` (GLS / Verification):** All 12 `*_8t.v` port lists are 100% unchanged; `.lib` `t_rd` improved `~18–20%` (`mtc_16kb_8t` `149.4 ps @ 0.70V`, `464.8 ps @ 0.50V`).
- **`%35` (Coordinator / Monograph P0 B11):** Compaction complete — **`1.300× 6T` bitcell**, **`1.262× 6T` 12-macro total area**, **`1.16× 6T` U0 lane `copy_24kb_8t`**, and **`120,000`-trial `>= 6.09σ` single-rail `0.50 V` proof**!
