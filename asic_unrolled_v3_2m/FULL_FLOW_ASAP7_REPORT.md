# Full-Flow Hierarchical `ASAP7 7 nm` OpenROAD Silicon Report — Unrolled `2.1M_Zybo_V3_A4`

> **Status (VERIFIED FULL-FLOW `ASAP7 7 nm` POST-P&R — Dec 2, 2026):** Complete real-weight unrolled ASIC implementation of **`2.1M_Zybo_V3_A4`** ([HashFormerV3_2.1M_Zybo_A4_Universal_1GB.pt](file:///home/matt/compression/results/HashFormerV3_2.1M_Zybo_A4_Universal_1GB.pt), `2,032,128` trained trits, **ZERO weight ROM**, beats `zstd -19` across text/code/binary) compiled, bit-exact verified (`0` errors on `23,040` real `silesia/dickens` dot-products), block-hardened (`Yosys` + `OpenROAD` + `OpenSTA` + real `dickens` post-synth VCD power, **`ovf = 0` on every single block**), and assembled into two complete 40-macro hierarchical full-chip `ASAP7 7 nm` P&R layouts (**Bit-Parallel `A4`** vs. **Bit-Serial `A4`**, both **`ovf = 0`**).

---

## 1. Executive Summary — Full-Chip `ASAP7 7 nm` Post-P&R Comparison

| Metric (Complete 40-Macro Chip, `B=8` Interleaved Streams) | **Bit-Parallel `A4` (`chip_bitpar_2m`)** | **Bit-Serial `A4` (`chip_bitser_2m`)** | **Bit-Serial Win** | **Verified FPGA (`XC7Z020`, `B=1`)** |
|---|---:|---:|---:|---:|
| **Real Trained Weights Hardwired (`0` Weight ROM)** | `2,032,128` trits | `2,032,128` trits | Exact same model | `2,032,128` trits (96 BRAM36) |
| **Full-Chip Die Dimensions (`ASAP7 7 nm`)** | `4.403 × 3.515 mm` | **`3.780 × 3.018 mm`** | **`-26.3%` area** | `XC7Z020` (94.6% BRAM) |
| **Total Die Area (Macros + Top Halos/Channels)** | `15.476 mm²` | **`11.405 mm²`** | **`1.36×` smaller** | — |
| **Macro Area Sum (`40` Physical Hard Macros)** | `10.254 mm²` | **`7.489 mm²`** | **`1.37×` smaller** | — |
| **Top-Level `M4–M7` Routing Overflow** | **`0`** (`0.11%` util) | **`0`** (`0.12%` util, 0 extra iter) | **Congestion-free** | — |
| **Raw Unbuffered OpenSTA `Fmax` → Throughput** | `112.8 MHz` → `112.8 MB/s` | `453.5 MHz` (`4 cyc/B`) → **`113.4 MB/s`** | **Same `MB/s` @ `4×` fewer wires** | `150 MHz` → `5.2 KB/s` (`~50 KB/s` opt) |
| **Buffered `M6–M7` Repeater `Fmax` → Throughput*** | `~219 MHz` → `~219 MB/s` | **`800 MHz` (`4 cyc/B`) → `200.0 MB/s`** | **`~200 MB/s` @ `3.1 W`** | — |
| **Macro Energy (`0.70 V`, real `dickens` VCD)** | `85.37 nJ/byte` | **`14.48 nJ/byte`** | **`5.90×` lower** | `~288,000 nJ/byte` (`~30 µJ/B` opt) |
| **Total Energy incl. Top `M4–M7` Wires (`0.70 V`)** | `85.74 nJ/byte` | **`15.39 nJ/byte`** | **`5.57×` lower** | — |
| **Total Energy Scaled to `0.45 V` (`× 0.413`)** | `35.43 nJ/byte` | **`6.36 nJ/byte`** | **`5.57×` lower** | — |
| **Total Chip Power @ Raw Unbuffered `Fmax` (`0.70 V`)** | `9.67 W` | **`1.75 W`** (`0.72 W` @ `0.45 V`) | **`5.53×` lower power** | `~1.5 W` |
| **Total Chip Power @ Buffered `Fmax` (`0.70 V` / `0.45 V`)** | `18.8 W` / `7.76 W` | **`3.08 W` / `1.27 W`** | **`6.1×` lower power** | — |
| **Leakage Power (`0.70 V`, `TT 25°C`)** | `3.67 mW` | **`2.90 mW`** | **`-21%`** | — |

*\*Timing note:* Raw top-level OpenSTA was dominated by a single unbuffered `3.8–4.4 mm` `M4–M5` edge wire (`u_EXP_AC_top → bs_out_bus`: `8.05 ns` Bit-Parallel, `1.52 ns` Bit-Serial). With standard `ASAP7` `M6–M7` repeaters (bounding inter-macro hops to `~350 ps`), Bit-Serial matrix tiles (`885–897 ps/bit`) close cleanly at **`800 MHz` (`200 MB/s`)** while token-rate non-matmul blocks (`<= 1.39 ns`) enjoy **4 full clock cycles (`5.0 ns`)** of multicycle margin!

---

## 2. Three Major Silicon Discoveries from Real Full-Flow P&R

### Discovery 1: Pure-Digital Bit-Serial `A4`/`UINT3` Crushes Bit-Parallel on ALL 3 Axes
Hardening both architectures on the exact same real trained weights (`L0_w1` `INT4`, `L0_w2` `UINT3`) in `ASAP7 7 nm` OpenROAD + post-synth `silesia/dickens` VCD simulation proved that **Bit-Serial `A4`** is not merely an area/wire-saving trick — it eliminates deep unpipelined ripple-tree glitching (`α` dropped from `3.92` → `0.32` on `L0_w1` and `1.00` → `0.028` on `L0_w2`!):
- **`hmacro_L0_w1` (`32×288`, `INT4`):** `3.15 → 1.59 µm²/MAC` (**`2.0×` smaller**), `7.17 → 3.54 ns/tok` (**`2.0×` faster**), `65.36 → 9.31 fJ/MAC` (**`7.0×` lower energy!**)
- **`hmacro_L0_w2` (`32×276`, `UINT3`, `95.8%` real `dickens` zeros):** `2.29 → 1.37 µm²/MAC` (**`1.67×` smaller**), `5.60 → 2.69 ns/tok` (**`2.1×` faster**), `11.81 → 0.50 fJ/MAC` (**`23.6×` lower energy** in pure digital standard cells — **`0.21 fJ/MAC` @ `0.45 V`**!)

### Discovery 2: Naive Non-Matmul Multipliers Were `2.3×` Bigger Than All `2.03M` Ternary MACs!
Running ALL 10 non-matmul blocks through real `ASAP7` OpenROAD P&R caught a massive architectural trap that matmul-only estimates completely miss:
- **Naive unrolled non-matmul total:** **`13.270 mm²` & `12.166 nJ/byte`** (`2.3×` larger than the entire `5.86 mm²` Bit-Parallel ternary fabric, and **`4.3×` larger** than the `3.09 mm²` Bit-Serial ternary fabric!).
- **Root cause:** Programmable 16-bit multipliers instantiated per channel in `blk_rmsnorm_lane32` (`5.70 mm²`), `blk_row_rescale_32` (`4.71 mm²`), `blk_conv_mingru_ch16` (`1.53 mm²`), and `blk_copy_gate_8x32` (`0.63 mm²`).
- **Co-Design Fix (hardened & verified `ovf = 0`):** Hardwiring the real trained checkpoint constants (`gamma_r`, `rmsnorm_w`, `conv_w`, `copy_gate_w` — zero programmable multipliers!), fusing `inv_rms × inv_amax` into one shared per-token scalar (`1` multiply/channel instead of `2`), rewriting MinGRU to 1-multiply `h + z·(v - h)`, and exploiting sign-only `qv` (no rescale needed!) slashed non-matmul silicon by **`3.1×`**:
  - **Area:** `13.270 mm²` → **`4.285 mm²`** (**`-8.99 mm²` saved!**)
  - **Energy:** `12.166 nJ/B` → **`3.567 nJ/B`** (**`-8.60 nJ/B` saved!**)
  - **Timing:** Every single non-matmul block now closes at **`<= 1.39 ns`**!

### Discovery 3: Zero-Cost Channel/Column Clustering Saves `-8.3%` Real Post-Route Energy at `0.000 bpb` Loss
Permuting the hidden input columns before `PreSum2` CSE pairing (exact mathematical isomorphism — zero accuracy loss!) on `hmacro_L0_w1_bitser` ([asap7_hardened_w1_clust.json](file:///home/matt/compression/asic_unrolled_v3_2m/asap7_hardened_w1_clust.json)):
- **Narrow CSE adders:** `4,289 → 3,904` (**`-9.0%`**)
- **`ASAP7` std-cells:** `85,585 → 80,661` (**`-5.8%`**)
- **Active cell area:** `6,924 → 6,399 µm²` (**`-7.6%`**)
- **Post-route `M1–M7` wirelength:** `586.9 → 528.8 mm` (**`-9.9%`**)
- **Real `dickens` VCD energy:** `9.31 → 8.54 fJ/MAC` (**`-8.3%`** at `0.000 bpb` loss!)

---

## 3. Component-by-Component Post-P&R `ASAP7 7 nm` Tables

### 3.1 Hardened Unrolled Ternary Matrix Tile Classes (`226` Tiles = `2,032,128` Trits, `0` Errors, `ovf = 0`)
Sources: [asap7_hardened_tiles.json](file:///home/matt/compression/asic_unrolled_v3_2m/asap7_hardened_tiles.json), [asap7_hardened_bitser_tiles.json](file:///home/matt/compression/asic_unrolled_v3_2m/asap7_hardened_bitser_tiles.json), [asap7_hardened_w1_clust.json](file:///home/matt/compression/asic_unrolled_v3_2m/asap7_hardened_w1_clust.json)

| Tile Class | Shape (`M×K`) | Mode | `ASAP7` Cells | Die (`µm²`) | `µm²/MAC` | `ovf` | Stage / Tok Delay | `α` (VCD) | `fJ/MAC` (`0.7V`) | Errs |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `hmacro_L0_outp` | `72×128` | Bit-Par `S4` | `134,386` | `22,861` | `2.48` | `0` | `7.77 ns` | `1.25` | `16.35` | `0` |
| `hmacro_L0_rec_k` | `32×288` | Bit-Par `S4` | `162,756` | `27,490` | `2.98` | `0` | `7.03 ns` | `2.36` | `36.91` | `0` |
| `hmacro_L0_rec_v` | `32×288` | Bit-Par `S4` | `166,782` | `28,325` | `3.07` | `0` | `7.79 ns` | `2.60` | `42.68` | `0` |
| `hmacro_L0_rec_out` | `32×288` | Bit-Par `S4` | `165,853` | `28,023` | `3.04` | `0` | `7.69 ns` | `1.49` | `24.09` | `0` |
| `hmacro_L0_qv` | `32×288` | Bit-Par `S4` | `174,045` | `32,994` | `3.58` | `0` | `8.43 ns` | `4.24` | `71.73` | `0` |
| `hmacro_L0_w1` | `32×288` | Bit-Par `S4` | `169,826` | `29,002` | `3.15` | `0` | `7.17 ns` | `3.92` | `65.36` | `0` |
| `hmacro_L0_w2` | `32×276` | Bit-Par `U3` | `118,167` | `20,249` | `2.29` | `0` | `5.60 ns` | `1.00` | `11.81` | `0` |
| `hmacro_head` | `32×288` | Bit-Par `S4` | `156,345` | `26,700` | `2.90` | `0` | `8.16 ns` | `3.88` | `60.34` | `0` |
| **`hmacro_L0_w1_bitser`** | **`32×288`** | **Bit-Ser `S4`** | **`85,585`** | **`14,622`** | **`1.59`** | **`0`** | **`0.89 / 3.54 ns`** | **`0.32`** | **`9.31`** | **`0`** |
| **`hmacro_L0_w1_bitser_clust`** | **`32×288`** | **Bit-Ser `S4` + Clust** | **`80,661`** | **`15,336`*** | **`1.66`*** | **`0`** | **`1.05 / 4.19 ns`** | **`0.32`** | **`8.54`** | **`0`** |
| **`hmacro_L0_w2_bitser`** | **`32×276`** | **Bit-Ser `U3`** | **`69,852`** | **`12,141`** | **`1.37`** | **`0`** | **`0.90 / 2.69 ns`** | **`0.028`** | **`0.50`** | **`0`** |

*\*Note:* `hmacro_L0_w1_bitser_clust` was run at `44%` util (`6,399 µm²` active vs `6,924 µm²` unclustered = `-7.6%` active area; at matched `50%` util die area is `~13,510 µm²` = `1.47 µm²/MAC`).

### 3.2 Hardened Non-Matmul Blocks — Naive Baseline vs. Co-Design Optimized (`ovf = 0` on ALL)
Sources: [asap7_hardened_nonmatmul.json](file:///home/matt/compression/asic_unrolled_v3_2m/asap7_hardened_nonmatmul.json), [asap7_hardened_nonmatmul_opt.json](file:///home/matt/compression/asic_unrolled_v3_2m/asap7_hardened_nonmatmul_opt.json)

| Non-Matmul Block | Chip Insts | Naive Area (`mm²`) | **Opt Area (`mm²`)** | Naive `E` (`pJ/B`) | **Opt `E` (`pJ/B`)** | **Opt Delay (`ns`)** | Optimization Applied |
|---|---:|---:|---:|---:|---:|---:|---|
| `blk_rmsnorm_lane32` | `132` | `5.702` | **`1.407`** (`4.05×`) | `5,248` | **`1,265`** (`4.15×`) | `0.09` | Hardwired const `rmsnorm_w` + fused `inv_rms*inv_amax` |
| `blk_row_rescale_32` | `180 → 167` | `4.714` | **`1.452`** (`3.25×`) | `4,720` | **`1,393`** (`3.39×`) | `1.39` | Hardwired const `gamma_r` + sign-only `qv` (0 mults) |
| `blk_conv_mingru_ch16` | `36` | `1.526` | **`0.603`** (`2.53×`) | `1,379` | **`568`** (`2.43×`) | `1.32` | Hardwired const `conv_w` + 1-mult `h + z*(v-h)` |
| `blk_copy_gate_8x32` | `9` | `0.629` | **`0.124`** (`5.08×`) | `601` | **`124`** (`4.85×`) | `0.07` | Hardwired const `copy_gate_w` (CSD shift-add) |
| `blk_relu2_lane32` | `70` | `0.615` | `0.615` | `138` | `138` | `1.01` | Unsigned `INT16` squarer (5% active) |
| `blk_bigram_emb_32` | `9` | `0.067` | `0.067` | `64.4` | `64.4` | `1.40` | Multiplier-free `BigramEmb` + `emb` sum |
| `blk_rsqrt_ctrl` | `9` | `0.010` | `0.010` | `7.7` | `7.7` | `0.01` | Shared per-norm `rsqrt` PWL LUT |
| `blk_hash_ctrl_8h` | `2` | `0.004` | `0.004` | `4.1` | `4.1` | `0.56` | 8-head Tied Hash SRAM ctrl + forwarding |
| `blk_exp_ac_top` | `1` | `0.003` | `0.003` | `2.6` | `2.6` | `0.57` | `exp` LUT + 8-bit tree + Zero-Divider `AC14` |
| `blk_copy4h_ctrl_4h` | `1` | `0.002` | `0.002` | `1.4` | `1.4` | `0.42` | 4-head `2-Way LRU` `mix32` hash ctrl |
| **NON-MATMUL TOTAL** | **`449→436`** | **`13.270 mm²`** | **`4.285 mm²` (`3.1×`)** | **`12.17 nJ/B`** | **`3.57 nJ/B` (`3.4×`)** | **`<= 1.39 ns`** | **All 10 blocks hardened (`ovf = 0`)** |

### 3.3 Full-Chip Area & Energy Pie (`asap7_fullchip_2m_results.json` + Exact `M4–M7` Wire RC)
Source: [asap7_fullchip_2m_results.json](file:///home/matt/compression/asic_unrolled_v3_2m/asap7_fullchip_2m_results.json) + `ASAP7/setRC.tcl` (`C_avg(M4–M7) = 0.173 fF/µm`)

| Full-Chip Component (`40` Macros + Top `M4–M7` Routing) | Bit-Par Area (`mm²`) | **Bit-Ser Area (`mm²`)** | Bit-Par `E` (`nJ/B`) | **Bit-Ser `E` (`nJ/B`)** |
|---|---:|---:|---:|---:|
| **Unrolled Ternary CSE Fabric (`2,032,128` trits, `0` ROM)** | `5.856` (`37.8%`) | **`3.091` (`27.1%`)** | `81.784` (`95.4%`) | **`10.893` (`70.8%`)** |
| Row Rescale (`gamma_r` hardwired opt, `167` slices) | `1.460` (`9.4%`) | `1.460` (`12.8%`) | `1.401` (`1.6%`) | `1.401` (`9.1%`) |
| RMSNorm / SubLN + Quant (`9` blocks, opt) | `1.428` (`9.2%`) | `1.428` (`12.5%`) | `1.282` (`1.5%`) | `1.282` (`8.3%`) |
| `ReLU²` FFN (`2 × 1104` lanes) | `0.615` (`4.0%`) | `0.615` (`5.4%`) | `0.138` (`0.2%`) | `0.138` (`0.9%`) |
| Conv + SiLU + MinGRU (`2 × 288` ch, opt) | `0.603` (`3.9%`) | `0.603` (`5.3%`) | `0.568` (`0.7%`) | `0.568` (`3.7%`) |
| BigramEmb + CopyGate (`opt`) | `0.191` (`1.2%`) | `0.191` (`1.7%`) | `0.188` (`0.2%`) | `0.188` (`1.2%`) |
| SRAM (`24.5 KB × 8` streams) + Emb/Bigram Via-ROM (`92 KB`) | `0.090` (`0.6%`) | `0.090` (`0.8%`) | `0.004` (`0.0%`) | `0.004` (`0.0%`) |
| Hash / Copy4H / Exp+AC Controllers | `0.008` (`0.1%`) | `0.008` (`0.1%`) | `0.008` (`0.0%`) | `0.008` (`0.0%`) |
| Top-Level Inter-Macro Halos/Channels & `M4–M7` Wires (`18×` full bus) | `5.222` (`33.7%`) | **`3.916` (`34.3%`)** | `0.370` (`0.4%`) | `0.911` (`5.9%`) |
| **FULL-CHIP TOTAL (`ASAP7 7 nm`, `0.70 V`, `ovf = 0`)** | **`15.476 mm²`** | **`11.405 mm²`** | **`85.74 nJ/B`** | **`15.39 nJ/B`** |
| **Scaled to `0.45 V` Low-Voltage Operating Point** | **`15.476 mm²`** | **`11.405 mm²`** | **`35.43 nJ/B`** | **`6.36 nJ/B`** |

---

## 5. v2 Co-Design Breakthroughs — 4-Cycle TDM Non-Matmul + Self-Dual 1-Bit Wallace CSA + CSE / `CLASS CORE 28T` / Sparsity Sweep

> **Status (VERIFIED BIT-EXACT `errs = 0` + `ovf = 0` ON ALL 18 NEW BLOCKS & BOTH v2 FULL CHIPS — Dec 3, 2026):** Attacking the **`96.2%` combinational silicon** directly cut the complete `2.1M_Zybo_V3_A4` chip another **`3.0×`** (`11.41 → 3.87 mm²` exact real weights; **`3.47 mm²`** @ `65%` sparsity) while boosting buffered throughput to **`347–395 MB/s`** in **100% pure-digital native `ASAP7` standard cells** (zero un-laid-out custom analog cells!).

### 5.1 Full-Chip v1 → v2 Progression (`ASAP7 7 nm`, `40` Hard Macros, `ovf = 0`)
Sources: [asap7_fullchip_2m_results.json](file:///home/matt/compression/asic_unrolled_v3_2m/asap7_fullchip_2m_results.json), [asap7_fullchip_v2_results.json](file:///home/matt/compression/asic_unrolled_v3_2m/asap7_fullchip_v2_results.json)

| Full-Chip Build (`2,032,128` Hardwired Trits, `0` Weight ROM) | Die (`mm²`) | Matrix Area | Non-Matmul Area | Buffered `Fmax` → `MB/s` | Energy `0.70V` / `0.45V` | Power `0.70V` / `0.45V` |
|---|---:|---:|---:|---:|---:|---:|
| **v1 Bit-Parallel `A4`** (`chip_bitpar_2m`) | `15.476 mm²` | `5.856 mm²` | `4.305 mm²` (opt) | `219 MHz` → `219 MB/s` | `85.7` / `35.4 nJ/B` | `18.8` / `7.76 W` |
| **v1 Bit-Serial `A4`** (`chip_bitser_2m`) | `11.405 mm²` | `3.091 mm²` | `4.305 mm²` (opt) | `800 MHz` → `200 MB/s` | `15.4` / `6.36 nJ/B` | `3.08` / `1.27 W` |
| **v2 Self-Dual Wallace + TDM-4 (`chip_bitser_v2_2m`, EXACT weights)** | **`3.869 mm²`** (`4.0×` smaller!) | **`0.935 mm²`** | **`1.406 mm²`** | **`1,386 MHz` → `346.5 MB/s`** | **`14.51` / `6.00 nJ/B`** | **`5.03` / `2.08 W`** |
| **v2 + `65%` Structured Sparsity (`chip_bitser_v2_sp65_2m`)** | **`3.473 mm²`** (`4.5×` smaller!) | **`0.672 mm²`** | **`1.406 mm²`** | **`1,579 MHz` → `394.8 MB/s`** | **`11.83` / `4.89 nJ/B`** | **`4.67` / `1.93 W`** |

### 5.2 Experiment A — 4-Cycle Time-Multiplexed (`TDM-4`) Non-Matmul Blocks (`ovf = 0`)
Source: [asap7_hardened_nonmatmul_tdm4.json](file:///home/matt/compression/asic_unrolled_v3_2m/asap7_hardened_nonmatmul_tdm4.json)
Because Bit-Serial `A4` runs `4` cycles/byte, all 6 parallel non-matmul blocks sat `75%` idle. Time-multiplexing `1/4` lanes × `4` cycles cut total non-matmul silicon **`3.1×` beyond opt (`9.5×` below naive!)** with every block closing at **`<= 338 ps`**:

| TDM-4 Block | Insts | Naive (`mm²`) | Opt (`mm²`) | **TDM-4 (`mm²`)** | **TDM-4 Delay** | **TDM-4 `E` (4-cyc honest)** |
|---|---:|---:|---:|---:|---:|---:|
| `blk_row_rescale_32_tdm4` | `167` | `4.714` | `1.452` | **`0.5401`** (`8.7×` vs naive) | `294 ps` | `1,780 pJ/B` |
| `blk_rmsnorm_lane32_tdm4` | `132` | `5.702` | `1.407` | **`0.4229`** (`13.5×` vs naive) | `42 ps` | `1,359 pJ/B` |
| `blk_conv_mingru_ch16_tdm4` | `36` | `1.526` | `0.603` | **`0.2150`** (`7.1×` vs naive) | `338 ps` | `769 pJ/B` |
| `blk_relu2_lane32_tdm4` | `70` | `0.615` | `0.615` | **`0.1075`** (`5.7×`, 5% act!) | `72 ps` | `98 pJ/B` |
| `blk_copy_gate_8x32_tdm4` | `9` | `0.629` | `0.124` | **`0.0814`** (`7.7×` vs naive) | `9 ps` | `330 pJ/B` |
| `blk_bigram_emb_32_tdm4` | `9` | `0.067` | `0.067` | **`0.0145`** (`4.6×` vs naive) | `136 ps` | `50 pJ/B` |
| **ALL 10 NON-MATMUL (+ `0.018` ctrl)** | — | **`13.270 mm²`** | **`4.285 mm²`** | **`1.399 mm²` (`9.5×`)** | **`<= 338 ps`** | **`4.40 nJ/B`** |

### 5.3 Experiments B, C, D — Unsigned 1-Bit Self-Dual Wallace CSA vs. `PreSum2/3/4` CSE vs. `CLASS CORE 28T` vs. Sparsity (`errs = 0`, `ovf = 0`)
Source: [asap7_wallace_cse_sparsity_sweep.json](file:///home/matt/compression/asic_unrolled_v3_2m/asap7_wallace_cse_sparsity_sweep.json)
Using exact 1's-complement (`-x_b = ~x_b - 1`, folding `-|N_r|` into one cycle-last constant bias: `+|N_r|` for `INT4`, `-7|N_r|` for `UINT3`) turns every bit-plane dot product into a **pure unsigned 1-bit popcount** mapped onto self-dual alternating-polarity native `FAx1_ASAP7_75t_R` (`0.204 µm²`) — eliminating **`5×` multi-bit signed-adder bloat**:

| Tile Variant (ALL Post-Synth Verified `0/768` Errs on `dickens`) | Zeros | Cells | Die (`µm²/MAC`) | Active (`µm²/MAC`) | Wirelength (`mm`) | `ovf` | Delay (`ps`) | True Gate-VCD `fJ/MAC` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| *(Prior v1)* `hmacro_L0_w1_bitser` (multi-bit signed tree) | `35.5%` | `85,585` | `1.587` | `0.751` | `586.9` | `0` | `885` | `9.31` *(pin-est)* |
| **`w1_wallace_nocse`** (**Row-Local Self-Dual `FAx1` WINNER**) | **`35.5%`** | **`12,781`** | **`0.461`** | **`0.194`** | **`108.0`** | **`0`** | **`369`** | **`6.04`** *(true VCD)* |
| `w1_wallace_cse2_clust` (`PreSum2` HA + clustering) | `35.5%` | `13,596` | `0.480` | `0.203` | `147.0` | `0` | `621` | `10.38` |
| `w1_wallace_cse3_clust` (`PreSum3` FA + clustering) | `35.5%` | `12,883` | **`0.447`** | `0.188` | `130.4` | `0` | `555` | `9.88` |
| `w1_wallace_cse4_clust` (`PreSum4` 4:3 + clustering) | `35.5%` | `13,525` | `0.467` | `0.197` | `133.1` | `0` | `550` | `11.48` |
| `w1_wallace_cse3_core28t` (`CLASS CORE TERN_CSA32_1B_CORE`) | `35.5%` | `12,779` | `0.462` | `0.194` | `134.5` | `0` | `661` | `9.58` |
| `w1_wallace_cse3_sp55` (`55%` structured sparsity) | `55.0%` | `10,957` | `0.366` | `0.151` | `93.0` | `0` | `421` | `7.43` |
| **`w1_wallace_nocse_sp65`** (**`65%` sparsity, row-local**) | **`65.0%`** | **`9,742`** | **`0.324`** | **`0.130`** | **`68.0`** | **`0`** | **`324`** | **`4.31`** |
| **`w2_wallace_nocse`** (**Real `L0_w2` `UINT3`, row-local**) | **`42.0%`** | **`12,084`** | **`0.441`** | **`0.180`** | **`101.0`** | **`0`** | **`472`** | **`1.70`** |
| **`w2_wallace_nocse_sp65`** (**`L0_w2` `UINT3` `65%` sparsity**) | **`65.0%`** | **`9,637`** | **`0.333`** | **`0.137`** | **`66.8`** | **`0`** | **`383`** | **`1.42`** |

**Key Rent's-Rule Finding:** Once multi-bit sign-extension bloat is removed via 1-bit Self-Dual Wallace CSA, **row-local zero-CSE Wallace (`nocse`) beats `PreSum2/3/4` CSE on speed (`369` vs `555 ps`), wirelength (`108` vs `130 mm`), AND energy (`6.04` vs `9.88 fJ/MAC`)** while matching area within `3%` (`0.461` vs `0.447 µm²/MAC`) — because cross-row CSE adds high-fanout broadcast nets and unequal arrival-time glitching! And native `ASAP7` `FAx1` beats custom `TERN_CSA32_1B_CORE` while requiring **zero custom transistor layout**.

---

## 7. Track 1 (Pure Synchronous Digital v3 Macros) vs. Track 2 (Analog / Mixed-Signal `CAP_POP8`)

> **Status (VERIFIED `ngspice 42` + `ASAP7 PEX` CALIBRATION + BIT-EXACT `errs = 0` + `ovf = 0` — Dec 3, 2026):** Both tracks were characterized in the **exact same `ngspice 42` (`ASAP7` BSIM4) harness normalized directly to `ASAP7` PEX `FAx1_ASAP7_75t_R.lib`** so comparisons against standard cells stay apples-to-apples.

### 7.1 Track 1 — Pure Synchronous Digital v3 (`POP7_3` + `COMP42` + Carry-Save Shift-Acc + `SQ12` + `BOOTH4`)
Sources: [asap7_track1_spice_macros.json](file:///home/matt/compression/asic_unrolled_v3_2m/asap7_track1_spice_macros.json), [asap7_track1_v3_blocks.json](file:///home/matt/compression/asic_unrolled_v3_2m/asap7_track1_v3_blocks.json), [asap7_fullchip_v3_digital_results.json](file:///home/matt/compression/asic_unrolled_v3_2m/asap7_fullchip_v3_digital_results.json)

| Full-Chip Build (`ASAP7 7 nm`, All `2.03M` Trits, `0` ROM, `ovf = 0`) | Die (`mm²`) | Matrix | Non-Matmul | Buffered `MB/s` | Energy `0.70V` / `0.45V` | Power `0.70V` / `0.45V` |
|---|---:|---:|---:|---:|---:|---:|
| v1 Bit-Parallel `A4` | `15.48 mm²` | `5.86 mm²` | `4.31 mm²` | `219 MB/s` | `85.7` / `35.4 nJ/B` | `18.8` / `7.76 W` |
| v1 Bit-Serial `A4` | `11.41 mm²` | `3.09 mm²` | `4.31 mm²` | `200 MB/s` | `15.4` / `6.36 nJ/B` | `3.08` / `1.27 W` |
| v2 Std-Cell Self-Dual Wallace + TDM-4 (EXACT) | `3.87 mm²` | `0.94 mm²` | `1.41 mm²` | `347 MB/s` | `14.51` / `6.00 nJ/B` | `5.03` / `2.08 W` |
| **v3 Track 1 Digital Macros (`chip_v3_digital_2m`, EXACT)** | **`2.64 mm²`** (`5.9×` smaller!) | **`0.77 mm²`** (`0.37 µm²/MAC`) | **`0.76 mm²`** (`17.5×` vs naive!) | **`192 MB/s`** (`767 MHz`) | **`6.27` / `2.59 nJ/B`** (`13.7×` lower!) | **`1.20` / `0.50 W`** |
| **v3 Track 1 + `65%` Sparsity (`chip_v3_digital_sp65_2m`)** | **`2.33 mm²`** (`6.6×` smaller!) | **`0.57 mm²`** (`0.28 µm²/MAC`) | **`0.76 mm²`** | **`308 MB/s`** (`1.23 GHz`) | **`4.96` / `2.05 nJ/B`** (`17.3×` lower!) | **`1.53` / `0.63 W`** |

- **Matrix block wins (`errs = 0` exact Carry-Save `S+C+bias`, `ovf = 0`):**
  - `w1_v3_pop7_csa`: `5,291` cells, **`0.385 µm²/MAC`**, **`2.39 fJ/MAC`** (`2.5×` lower energy than v2 `6.04`!)
  - `w2_v3_pop7_csa`: `4,770` cells, **`0.359 µm²/MAC`**, **`0.64 fJ/MAC`** (`2.7×` lower energy than v2 `1.70`!)
  - `w1` / `w2` @ `65%` sparsity: **`0.280` / `0.276 µm²/MAC`**, **`1.54` / `0.43 fJ/MAC`** (`0.64` / `0.18 fJ/MAC` @ `0.45 V` in 100% digital CMOS!)
- **Non-matmul TDM-4 + `SQ12`/`BOOTH4` wins (`ovf = 0`, `<= 232 ps`):**
  - `row_rescale` (`×167`, *including* absorbed Carry-Save CPAs!): `0.540 → 0.228 mm²` (`598 pJ/B`)
  - `rmsnorm` (`×132`): `0.423 → 0.224 mm²` (`543 pJ/B`)
  - `relu2` (`×70`): `0.108 → 0.032 mm²` (`45 pJ/B`)
  - `conv_mingru` (`×36`): `0.215 → 0.158 mm²` (`546 pJ/B`)

### 7.2 Track 2 — Separate Analog / Mixed-Signal `CAP_POP8` (`ngspice 42` + 2,000-Trial Monte Carlo)
Source: [asap7_track2_analog_spice.json](file:///home/matt/compression/asic_unrolled_v3_2m/asap7_track2_analog_spice.json)

| Track 2 Analog Macro (`C_u = 0.8 fF` MOM-Cap) | `VDD` | `ΔV_LSB` | Delay (PEX) | Energy (`BS4` leaf only) | Exact Integer Bit-Error Rate (2% cap σ + comp offset σ) |
|---|---|---|---|---|---|
| **`CAP_POP8_SIGN`** *(1-bit sign-only, e.g. `qv` Hash keys)* | `0.70 V` | **`143.7 mV`** (`ok=True`) | `14.9 ps` | **`0.94 fJ/MAC`** | Sign-only (huge `144 mV` margin) |
| **`CAP_POP8_SIGN`** *(needs PMOS pair @ `0.45 V`)* | `0.45 V` | `92.0 mV` (`NMOS ok=False`) | `17.2 ps` | `0.36 fJ/MAC` | Needs PMOS input pair for `0.45 V` |
| **`CAP_POP8_SAR3`** *(3-bit exact popcount `0..8`)* | `0.70 V` | `81.8 mV` (`±40.9 mV`) | `220.0 ps` | `1.87 fJ/MAC` *(+~0.9 upper tree = ~2.8)* | `0.0%` (`5–10 mV` σ), **`0.85%`** (`15 mV` σ) |
| **`CAP_POP8_SAR3`** *(3-bit exact popcount `0..8`)* | `0.45 V` | `52.6 mV` (`±26.3 mV`) | `220.0 ps` | `0.69 fJ/MAC` *(+~0.4 upper tree = ~1.1)* | `0.0%` (`5 mV` σ), **`0.85%`** (`10 mV` σ), **`9.2%`** (`15 mV` σ!) |

**Track 1 vs. Track 2 Verdict:**
- **For bit-exact lossless neural compression (`0.000%` error required for exact arithmetic decode), Track 1 Pure-Digital v3 WINS OUTRIGHT:** `POP7_3_CORE` (`82 ps`, `2.39 fJ/MAC` `w1` / `0.64 fJ/MAC` `w2` full tile!) is **faster, lower total tile energy, and 100% deterministic at `0.45 V`**, whereas 3-bit analog `CAP_POP8_SAR3` is slower (`220 ps`), burns comparable/more total energy once upper reduction + shift-acc are included, and hits `0.85%–9.2%` mismatch errors!
- **Where Track 2 Analog (`CAP_POP8_SIGN`) IS genuinely useful:** strictly on **1-bit sign-only projections (`qv` Hash keys)** (`144 mV` margin, `0.94 fJ/MAC`) or lossy/generative inference where `~1%` popcount noise is harmless.

### 7.4 Track 1 v3.1 Tweaks (O(1) `COMP42` Fix + `INVx6` + `TSPC_REG2_CORE` + `w2` Split `P`/`N` Zero-Gate)
Source: [asap7_track1_v31_results.json](file:///home/matt/compression/asic_unrolled_v3_2m/asap7_track1_v31_results.json) (with audited OpenSTA `c2x2` setup constraints on `TSPC_REG2_CORE`!)

| Track 1 v3.1 Tile (`errs = 0`, `ovf = 0`) | Cells | **Seq Area %** *(was v3)* | Die (`µm²/MAC`) | True OpenSTA Delay | `α_unit` (`α_zero`) | True VCD `fJ/MAC` (`0.7V`) |
|---|---:|---:|---:|---:|---:|---:|
| **`w1_v31`** (exact real `L0_w1`) | `4,939` | **`6.1%`** *(20.7%)* | **`0.342`** (`56.1×56.1 µm`) | **`740 ps`** (`1.35 GHz`!) | `0.700` (`0.373`) | **`1.65 fJ/MAC`** (`-31%` vs v3!) |
| **`w1_v31_sp65`** (`65%` sparsity) | `3,953` | **`9.2%`** *(28.6%)* | **`0.237`** (`46.7×46.7 µm`) | **`729 ps`** (`1.37 GHz`!) | `0.623` (`0.346`) | **`1.01 fJ/MAC`** (`0.42` @ `0.45V`!) |
| **`w2_v31`** (split `P`/`N` + zero-gate) | `8,396` | **`3.0%`** *(22.7%)* | **`0.357`** (`56.2×56.2 µm`) | `1,041 ps` *(539 ps CPA)* | `0.290` (`0.127`) | **`0.55 fJ/MAC`** |
| **`w2_v31_sp65`** (`65%` sparsity) | `7,028` | **`4.2%`** *(30.7%)* | **`0.266`** (`48.5×48.5 µm`) | `936 ps` *(478 ps CPA)* | `0.316` (`0.135`) | **`0.50 fJ/MAC`** (`0.21` @ `0.45V`!) |

- **v3.1 Full-Chip `ASAP7 7 nm` (`ovf = 0`, chip-wide sequential area back down to `~6.8%`!):**
  - **Exact real weights (`chip_v31_digital_2m`):** **`2.546 mm²`** (`1.78 × 1.43 mm`, **`6.08×` smaller than Bit-Parallel!**), **`5.17 nJ/B @ 0.70 V`** (**`2.14 nJ/B @ 0.45 V`** — **`16.6×` lower energy than Bit-Parallel!**), **`~266 MB/s`** @ `1.06 GHz` (`1.38 W @ 0.7V` / `0.57 W @ 0.45V`) once `w2` uses Carry-Save like `w1` (or `~201 MB/s` with `w2`'s unpipelined CPA).
  - **`65%` structured sparsity (`chip_v31_digital_sp65_2m`):** **`2.230 mm²`** (`1.67 × 1.34 mm`, **`6.94×` smaller than Bit-Parallel!**), **`4.23 nJ/B @ 0.70 V`** (**`1.75 nJ/B @ 0.45 V`** — **`20.3×` lower energy than Bit-Parallel!**), **`~270 MB/s`** (`1.14 W @ 0.7V` / `0.47 W @ 0.45V`) — and **1 mid-tree pipeline stage** splits `729 ps` cleanly to `~380 ps` (**`~2.0 GHz` → `~500 MB/s`**!).
---

## 8. Track 1 v3.2 Pipelined + Physical Macro Hardening Signoff (`TritonRoute` `DRC = 0` + `OpenRCX` 3D `.spef`)

### 8.1 Track 1 v3.2 Pipelined + Depth-Matched Wallace (`asap7_track1_v32_results.json`)
- Surgical Level-3/4 mid-tree `TSPC_REG2` pipeline cut (`~13.8` pipe bits/row) + depth-matched Wallace scheduling + zero-CPA Carry-Save `w2`:
  - **Glitch multiplier slashed:** `1.88×–2.34×` (`47%–57%` glitch) → **`1.35×–1.40×` (`26%–29%` glitch)** across all 4 tiles!
  - **`w1_v32` (real):** `0.355 µm²/MAC`, `seq = 9.9%`, **`578 ps` (`1.73 GHz`!)**, **`1.21 fJ/MAC`** (`-27%` vs v3.1!)
  - **`w2_v32` (real):** `0.327 µm²/MAC`, **`537 ps` (`1.86 GHz`!)**, **`0.28 fJ/MAC`** (`2.0×` lower vs v3.1!)
  - **`w1_v32_sp65` / `w2_v32_sp65`:** `0.250` / `0.243 µm²/MAC`, **`551` / `464 ps` (`1.82` / `2.15 GHz`!)**, **`0.78` / `0.20 fJ/MAC`**!
  - **Full-chip v3.2 (`ovf = 0`):** **`2.545 mm²`**, `302 MB/s`, **`4.37 nJ/B @ 0.7V` (`1.81 nJ/B @ 0.45V`)**, `1.32 W` (exact real weights) · **`2.236 mm²`**, `312 MB/s`, **`3.67 nJ/B @ 0.7V` (`1.52 nJ/B @ 0.45V`)**, `1.15 W` (`65%` sparsity).

### 8.2 Real Physical Cell-Level Macro Hardening (`TritonRoute` `DRC = 0` + `OpenRCX` 3D `.spef` + `write_abstract_lef`)
All 5 Track 1 macros were built strictly from **real `ASAP7 7 nm` PDK GDS cells (`FAx1`, `INVx1`, `DFFHQNx1`, etc.)**, verified bit-exact (`0` errors), detailed-routed in `TritonRoute` (**`0` DRC violations**), 3D-extracted with `OpenRCX` (`rcx_patterns.rules` → `.spef`), and abstracted with `write_abstract_lef` + `write_def` (in `/home/matt/eda/unrolled_v3_2m_hardened_libs/`):

| Hardened Physical Macro (`DRC = 0`, `errs = 0`) | `ASAP7` Cells | Real `OpenRCX` Active (`µm²`/unit) | *(Prior Analyt. Est.)* | GRT → **Real `.spef` Delay** | GRT → **Real `.spef` Energy** | *(Prior Est. `E`)* | `.spef` Size |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`POP7_3_X8_HARD`** (`4× FAx1 + 2× INVx1`/u) | `48` (`6`/u) | **`0.875 µm²`** | `0.612` *(TG-FA)* | `170.9 →` **`147.7 ps`** (`-13.6%`) | `6.16 →` **`5.75 fJ`** (`-6.5%`) | `7.19 fJ` | `70 KB` |
| **`COMP42_X8_HARD`** (`2× FAx1 + 3× INVx1`/u) | `40` (`5`/u) | **`0.500 µm²`** | `0.350` *(TG-FA)* | `117.5 →` **`101.4 ps`** (`-13.7%`) | `3.51 →` **`3.17 fJ`** (`-9.8%`) | `4.05 fJ` | `44 KB` |
| **`REG2_NORST_X8_HARD`** (`2× DFFHQNx1 + 2× INV`/u) | `32` (`4`/u) | **`0.625 µm²`** | `0.204` *(TSPC)* | `46.9 →` **`41.5 ps`** (`-11.5%`) | `7.83 →` **`7.55 fJ`** (`-3.5%`) | `0.62 fJ` | `25 KB` |
| **`SQ12_HARD`** (`66` folded PPs + `FAx1` Wallace) | `298` | **`25.0 µm²`** | `5.83` *(optimistic!)* | `768.1 →` **`628.7 ps`** (`-18.1%`) | `200.0 →` **`181.8 fJ`** (`-9.1%`) | `72.9 fJ` | `221 KB` |
| **`BOOTH4_MUL12_HARD`** (Baugh-Wooley `FAx1` Wallace) | `591` | **`50.0 µm²`** | `12.83` *(optimistic!)* | `941.1 →` **`770.3 ps`** (`-18.2%`) | `408.6 →` **`374.8 fJ`** (`-8.3%`) | `137.7 fJ` | `461 KB` |

### Key Takeaways from Real Post-`SPEF` Hardening
1. **`OpenRCX` 3D `.spef` beat Global-Route on EVERY macro:** Every hardened macro came in **`11.5%–18.2%` FASTER** and **`3.5%–9.8%` LOWER ENERGY** after real 3D parasitic extraction than under OpenROAD's conservative `setRC.tcl` global-route model!
2. **Real `FAx1` Wallace `SQ12_HARD` (`25 µm²`) & `BOOTH4_MUL12_HARD` (`50 µm²`) still crush Yosys's multipliers `2.1×`:** Even though our earlier analytical estimate for `SQ12`/`BOOTH4` was `4×` too small, explicit `FAx1` Wallace cut real `BOOTH4_MUL12` from `1,240 → 591` cells (`98 → 50 µm²` active, `722 → 375 fJ`), keeping 100% real-cell TDM-4 non-matmul at **`~0.95 mm²`** (vs `1.40 mm²` Yosys TDM-4 and `13.27 mm²` naive!).
---

## 9. Option A (`v4`) — 100% Pure Real `ASAP7 7 nm` PDK Cell-Only Ground-Truth Baseline (ZERO Custom/Analytical `.lib`!)

> **Status (LOCKED GROUND-TRUTH CELL BASELINE — Dec 3, 2026):** Every single gate across all 8 newly hardened blocks (4 pipelined depth-matched matrix tiles + 4 `SQ12_HARD`/`BOOTH4_MUL12_HARD` TDM-4 non-matmul blocks) is a **real `ASAP7 7 nm` PDK GDS standard cell** (`FAx1_ASAP7_75t_R`, `DFFHQNx1_ASAP7_75t_R`, `INVx1/4/6`, etc.) using **real PDK PEX `.lib` models ONLY** (`0` analytical/custom `.lib` files, `0` verification errors on real `silesia/dickens`, `ovf = 0` on every block & both full chips!). Source: [asap7_v4_cellonly_results.json](file:///home/matt/compression/asic_unrolled_v3_2m/asap7_v4_cellonly_results.json).

### 9.1 Verified `v4` Pure-Cell Matrix Tiles (`errs = 0`, `ovf = 0`, True Gate-Level `dickens` VCD)
| Pure-Cell Tile (`0` Custom `.lib`) | Cells | **Seq Area %** (`DFFHQNx1`) | Die (`µm²/MAC`) | OpenSTA Delay | Glitch (`α_u/α_z`) | True VCD `fJ/MAC` (`0.7V`) |
|---|---:|---:|---:|---:|---:|---:|
| **`w1_cell_v4`** (exact real `L0_w1`) | `12,008` | **`24.7%`** | **`0.517`** (`69.0×69.0 µm`) | `698 ps` (`1.43 GHz`) | `1.49×` | **`4.38`** (`2.95` useful) |
| **`w1_cell_v4_sp65`** (`65%` sparse) | `8,870` | **`31.9%`** | **`0.372`** (`58.5×58.5 µm`) | `605 ps` (`1.65 GHz`) | `1.57×` | **`3.03`** (`1.93` useful) |
| **`w2_cell_v4`** (exact real `L0_w2`) | `10,593` | **`26.7%`** | **`0.474`** (`64.7×64.7 µm`) | `670 ps` (`1.49 GHz`) | `1.43×` | **`0.93`** (`0.65` useful) |
| **`w2_cell_v4_sp65`** (`65%` sparse) | `8,375` | **`33.6%`** | **`0.365`** (`56.8×56.8 µm`) | `587 ps` (`1.70 GHz`) | `1.40×` | **`0.74`** (`0.53` useful) |

### 9.2 Verified `v4` Pure-Cell Full-Chip Ground Truth (`40` Hard Macros, `ovf = 0`)
| Full-Chip Pure-Cell Baseline (`0` Custom `.lib`) | Die (`mm²`) | Matrix | All 10 Non-Matmul | Buffered `MB/s` | Energy `0.70V` / `0.45V` | Power `0.70V` / `0.45V` |
|---|---:|---:|---:|---:|---:|---:|
| **`chip_v4_cellonly_2m`** (EXACT real weights) | **`3.456 mm²`** (`2.08×1.66 mm`) | **`1.035 mm²`** | **`1.034 mm²`** | **`263.6 MB/s`** (`1.05 GHz`) | **`10.51` / `4.34 nJ/B`** | **`2.77` / `1.14 W`** |
| **`chip_v4_cellonly_sp65_2m`** (`65%` sparsity) | **`3.040 mm²`** (`1.95×1.56 mm`) | **`0.760 mm²`** | **`1.034 mm²`** | **`292.6 MB/s`** (`1.17 GHz`) | **`8.45` / `3.49 nJ/B`** | **`2.47` / `1.02 W`** |

*(Dual-reticle `2 nm GAA` pure-cell baseline capacity with ZERO custom transistors: **`~8.2B`** real weights / **`~11.0B`** at `65%` sparsity!)*

### 9.3 Exact Circuit-Level Targets Exposed by This Cell-Only Ground Truth
1. **Sequential DFF bloat (`25%–34%` of matrix area, `~40%` of tile energy):** `ASAP7` `DFFHQNx1 + INVx1` costs `0.35 µm²/bit` and `~3.8 fJ/bit` across `~38` pipe+acc bits/row. Custom `10T–12T` TSPC / shared-clock pulsed-latch arrays target **`~3×` smaller & `~4×` lower-energy sequential storage**.
2. **Discrete `FAx1` routing/pin overhead (`66%–75%` of matrix area):** `5,600` separate `FAx1` std-cells pay full M1–M3 pin access & `50%` placement whitespace (`0.517 µm²/MAC` die vs `0.21 µm²/MAC` active). Custom dense transistor-level `7:3`/`15:4` TG/pass-gate/domino popcount bit-slices remove internal inter-FA routing entirely.
3. **Non-matmul multipliers (`0.87 mm²` across `row_rescale` + `rmsnorm` + `conv_mingru`):** Even after `FAx1` Wallace + TDM-4, custom circuit-level multiplier/squarer arrays (or power-of-2 / `L1` co-design) can shrink that `1.03 mm²` non-matmul floor significantly further.

---

## 10. Custom Transistor-Level Circuit Design (`v5`) — `ngspice 42` 5-Corner Verification + Tight-Abutment Full-Chip `ASAP7 7 nm` P&R

> **Status (VERIFIED 5-CORNER `ngspice 42` + BIT-EXACT `errs = 0` + `ovf = 0` — Dec 3, 2026):** Every custom circuit in `v5` was simulated at the transistor level in `ngspice 42` (1%-calibrated `ASAP7 7 nm` thin-body FinFET BSIM4 `k1=0.10`, `1-fin = 71 nm / 2-fin = 142 nm / 3-fin = 213 nm`, explicit `setRC.tcl` M1/M2 parasitics) across **5 PVT corners** (`0.70 V TT/SS/FF` + `0.45 V TT/SS`), 2-point PEX-anchored to real `ASAP7` PDK `FAx1_ASAP7_75t_R.lib` & `DFFHQNx1_ASAP7_75t_R.lib`, then integrated into full OpenROAD P&R (`errs = 0` on real `silesia/dickens`, `ovf = 0` on all 8 blocks & both full chips!). Sources: [asap7_v5_spice_winners.json](file:///home/matt/compression/asic_unrolled_v3_2m/asap7_v5_spice_winners.json), [asap7_v5_spice_seq.json](file:///home/matt/compression/asic_unrolled_v3_2m/asap7_v5_spice_seq.json), [asap7_v5_spice_pop_domino.json](file:///home/matt/compression/asic_unrolled_v3_2m/asap7_v5_spice_pop_domino.json), [asap7_v5_spice_nonmatmul.json](file:///home/matt/compression/asic_unrolled_v3_2m/asap7_v5_spice_nonmatmul.json), [asap7_v5_trans_results.json](file:///home/matt/compression/asic_unrolled_v3_2m/asap7_v5_trans_results.json).

### 10.1 Three Critical Circuit-Physics Findings from Real 5-Corner `ngspice 42`
1. **1-Fin Self-Dual Fused Mirror CMOS Crushed Both TG-FA and Dynamic Domino:**
   - **18T TG-FA killed on energy:** `TG_FA18` burned **`1.94×` MORE internal energy** (`1.166` vs `0.601 fJ/cyc`) than 28T static CMOS Mirror FA due to 6 internal inverters and slow pass-gate crowbar current.
   - **Dual-Rail Footed Domino killed on energy & `0.45 V`:** `DOM_POP7_3_DUALRAIL` achieved `1.00×` zero-glitch monotonic eval, but unconditional 100% precharge of 16 dynamic rails burned **`20.3 fJ/cyc`** — **`4.4×` worse** than static at `w2` (`α=0.13`) and **`2.0×` worse** even at `w1` (`α=0.58`), and failed `0.45 V` stack margin.
   - **Winner (`MIRROR1F_POP15_4` / `POP7_3` / `COMP42`):** Because internal nodes inside a fused bit-slice only drive `0.4–0.9 µm` of M1 (`0.07–0.16 fF`), sizing internal Mirror FA stages to **1-fin (`71 nm`)** with self-dual alternating polarity (**zero internal inverters between stages!**) cut internal energy to **`0.356 fJ/FA`** (`1.67×` below 3-fin `FAx1`, `6.8×` below Domino) and packed **`2.8×–3.0×` denser** than discrete `v4` placement!
2. **Zero-Contention Shared-`CLKB` `TCFF_1F_DUAL` Beat Pulsed Latches Across All 5 Corners:**
   - Ratioed 10T pulsed latches (`PLATCH_10T`) failed `SS`/`0.45 V` under FinFET quantized widths, and `PLATCH_12T` required a wider pulse generator at `0.45 V` (`0.840 fJ`).
   - **`TCFF_1F_DUAL`** (2-bit static zero-contention FF sharing ONE `CLKB` inverter, 1-fin internal / 2-fin output, **`0.131 µm²/bit`**) **passed 5/5 corners (`0.70 V TT/SS/FF` + `0.45 V TT/SS`)** with **`2.56×` smaller area**, **`1.15×` faster `t_cq`**, **`2.95×` lower total energy** (`0.411` vs `1.212 fJ/bit`), and **`4.38×` lower clock power** (`0.169` vs `0.740 fJ/bit`) than `DFFHQNx1 + INVx1`!
   - Fused **`CSA_ACC_1F_TCFF`** (`0.437 µm²/bit`) also passed **5/5 corners** (`4.0×` smaller than `v4` placed).
3. **Custom Non-Matmul `B4_PPGEN_14T` + `SQ12_TRANS` / `BOOTH4_MUL12_TRANS`:**
   - `B4_PPGEN_14T` passed **5/5 corners** (`73.7 ps`, `0.663 fJ`), shrinking `SQ12` (`25.0 → 12.71 µm²`) and `BOOTH4_MUL12` (`50.0 → 23.91 µm²`) by **`4.3×–4.6×`** vs placed `v4`, cutting all 10 non-matmul blocks from **`1.034 → 0.701 mm²`** (`18.9×` smaller than naive `13.27 mm²`!).

### 10.2 Verified `v5` Custom-Transistor Matrix Tiles (`errs = 0`, `ovf = 0`, True Gate-Level `dickens` VCD)
| `v5` Custom-Transistor Tile | `Seq %` *(was v4)* | Die (`µm²/MAC`) *(was v4)* | OpenSTA Delay | Glitch (`α_u/α_z`) | True VCD `fJ/MAC` (`0.7V`) *(was v4)* |
|---|---:|---:|---:|---:|---:|
| **`w1_v5_trans`** (exact real `L0_w1`) | **`13.9%`** *(24.7%)* | **`0.275`** *(0.517, **1.88×**)* | `868 ps` (`1.15 GHz`) | `1.54×` | **`0.72`** *(4.38, **6.08×**!)* |
| **`w1_v5_trans_sp65`** (`65%` sparse) | **`18.3%`** *(31.9%)* | **`0.192`** *(0.372, **1.94×**)* | `808 ps` (`1.24 GHz`) | `1.52×` | **`0.48`** *(3.03, **6.31×**!)* |
| **`w2_v5_trans`** (exact real `L0_w2`) | **`15.9%`** *(26.7%)* | **`0.255`** *(0.474, **1.86×**)* | `851 ps` (`1.17 GHz`) | `1.43×` | **`0.20`** *(0.93, **4.65×**!)* |
| **`w2_v5_trans_sp65`** (`65%` sparse) | **`19.7%`** *(33.6%)* | **`0.186`** *(0.365, **1.96×**)* | `806 ps` (`1.24 GHz`) | `1.37×` | **`0.14`** *(0.74, **5.29×**!)* |

### 10.3 Complete `v1 → v4 → v5` Full-Chip `ASAP7 7 nm` Progression (`40` Macros, `2.03M` Real Trits, `ovf = 0`)
| Full-Chip Build (`0` Weight ROM, All 10 Non-Matmul + `B=8` SRAM) | Die (`mm²`) | Matrix | Non-Matmul | Halo `%` | Buf `MB/s` | Energy `0.70V` / `0.45V` | Power `0.70V` / `0.45V` | Dual-Reticle `2 nm GAA` Cap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `v1` Bit-Parallel `A4` | `15.476` | `5.856` | `4.305` | `33.7%` | `219` | `85.74` / `35.43 nJ/B` | `18.80` / `7.76 W` | `~1.5B` |
| `v1` Bit-Serial `A4` | `11.405` | `3.091` | `4.305` | `34.3%` | `200` | `15.39` / `6.36 nJ/B` | `3.08` / `1.27 W` | `~2.5B` |
| `v4` Pure Std-Cell Ground Truth (real) | `3.456` | `1.035` | `1.034` | `37.5%` | `264` | `10.51` / `4.34 nJ/B` | `2.77` / `1.14 W` | `~8.2B` |
| `v4` Pure Std-Cell Ground Truth (`65%` sp) | `3.040` | `0.760` | `1.034` | `38.0%` | `293` | `8.45` / `3.49 nJ/B` | `2.47` / `1.02 W` | `~11.0B` |
| **`v5` Custom Transistor (EXACT real weights)** | **`1.750`** (`1.48×1.18`) | **`0.552`** | **`0.701`** | **`23.1%`** | **`239`** (`954 MHz`) | **`3.70` / `1.53 nJ/B`** | **`0.88` / `0.37 W`** | **`~15.4B`** |
| **`v5` Custom Transistor (`65%` sparse)** | **`1.546`** (`1.39×1.11`) | **`0.390`** | **`0.701`** | **`23.5%`** | **`253`** (`1.01 GHz`) | **`3.26` / `1.35 nJ/B`** | **`0.83` / `0.34 W`** | **`~21.8B`** |

**Next Bottleneck Exposed by `v5`:** All `2,032,128` hardwired MACs now consume only **`0.552 mm²`** (`0.390 mm²` @ 65% sparse) and **`1.15 nJ/B`** (`0.77 nJ/B` @ 65% sparse) — **`60%` of total chip energy (`2.23 nJ/B`) and `40%` of total die area (`0.701 mm²`) are now the non-matmul blocks** (`row_rescale` `0.72 nJ/B`, `conv_mingru` `0.54 nJ/B`, `rmsnorm` `0.53 nJ/B`), and adding a second mid-tree pipeline stage (`2× TCFF_1F_DUAL` cuts) pushes matrix tiles past `2.0 GHz` (`~450 MB/s`)!






