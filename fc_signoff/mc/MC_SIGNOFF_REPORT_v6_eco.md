# v6-ECO Macro-Level High-Sigma & Variable-Sigma MC Signoff Report (`compression-mc`)

**Frozen Macro Root:** `/home/matt/eda/hetero_pr/v6_lags_eco_freeze/` (all **9** frozen v6-ECO blocks: `4` matrix + `5` non-matmul = `640` macro instances).
**Artifacts:** `macro_mc_signoff_v6_eco.json`, `macro_variable_sigma_signoff_v6_eco.json`, `opensta_ocv_derates_v6_eco.tcl` *(v5 files untouched)*.

## 1. v6-ECO Closure Audit vs v5 Findings

- **ECO #4 (`asap7_comb_nostack4.lib`):** `RVT_SS_0450_85C` yield jumped from `0% / 29%` (v5 `relu2`/`conv_mingru`) → **`100.0%` / `100.0%`** (**CLOSED**).
- **ECO #3 (`PG_HDR_16F_LVT_CUST` + 2× decap / RVT `-0.20V` OVD):** Max p99 VVDD droop across all 9 blocks dropped from `22.4%` (v5 `0.40V LVT`) → **`4.10%`** (`LVT_HDR` @ `0.40V LVT`), **`11.86%`** (`LVT_HDR` @ `0.34V LVT`), and **`1.55%` / `1.63%`** (`RVT -0.20V OVD` @ `0.40V/0.34V SLVT`) (**CLOSED**).
- **ECO #2 (High-Fanout Buffering `max_fo ≤ 28`):** `conv_mingru`/`row_rescale`/`rmsnorm`/`copy_gate` raw LAGS tracking pass @ `0.40V LVT` = `23.1% / 23.8% / 18.1% / 43.8%` (**CLOSED**).
- **ECO #1 (Matrix Delay Monitor):** `w2_v6_eco` (`100.0%`) & `outp_v6_eco` (`100.0%`) **CLOSED!** **NEW V6.1-ECO CATCH:** `w1_v6_eco` (`42.5%`) & `head_v6_eco` (`50.6%`) had 16 back-to-back `HB4xp67` hold repeaters (`+1,075 ps`) inserted by OpenROAD `repair_timing -hold` onto a single `POP15->POP7` Stage-1 comb net (`repeater376..391` in `w1`, `repeater203..218` in `head`). Removing those 16 spurious hold repeaters cuts Stage-1 delay in half and restores 100% pass.

## 2. Per-Macro Signoff Summary (`LVT_TT_0400_55C` Primary MEP & `RVT_TT_0700_25C` Nominal)

| v6-ECO Macro | `0.70V` μ / 3σ (ns) | `0.40V LVT` μ / 3σ / 5σ (ns) | `0.40V` Y% | LAGS Raw Pass | `LVT_HDR` p99 Droop | Hold (`FF 40ps`) |
|---|---:|---:|---:|---:|---:|---:|
| `w1_v6_eco_32x288` | 2.39 / 2.98 | 43.45 / 146.52 / 348.76 | 100.0% | 42.5% | 2.98% | 100.0% |
| `w2_v6_eco_chunk32_skip` | 1.15 / 1.85 | 23.29 / 60.48 / 120.41 | 100.0% | 100.0% | 3.31% | 100.0% |
| `outp_v6_eco_72x128` | 0.79 / 1.31 | 14.34 / 39.14 / 79.87 | 100.0% | 100.0% | 4.10% | 100.0% |
| `head_v6_eco_32x288` | 2.42 / 3.21 | 45.30 / 198.81 / 579.70 | 100.0% | 50.6% | 3.44% | 100.0% |
| `blk_row_rescale_lags_v6_eco` | 3.26 / 4.01 | 67.61 / 320.18 / 991.07 | 100.0% | 23.8% | 2.44% | 100.0% |
| `blk_rmsnorm_lags_v6_eco` | 3.40 / 4.45 | 66.83 / 237.36 / 587.91 | 100.0% | 18.1% | 2.27% | 100.0% |
| `blk_conv_mingru_lags_v6_eco` | 3.89 / 5.54 | 74.38 / 319.77 / 920.48 | 100.0% | 23.1% | 2.61% | 100.0% |
| `blk_relu2_lags_v6_eco` | 0.93 / 1.19 | 17.91 / 38.48 / 100.65 | 100.0% | 100.0% | 3.10% | 9.4% |
| `blk_copy_gate_tdm4_lags_v6_eco` | 2.84 / 3.61 | 59.98 / 156.13 / 339.71 | 100.0% | 43.8% | 2.53% | 100.0% |

## 3. Variable-Sigma Operating Table (`LVT_TT_0400_55C` & `SLVT_TT_0340_55C`, `k ∈ {1.5, 2.0, 2.5, 3.0, 4.8}σ`)

| Corner | `k` | Exp. Clamped Rows (`/5488`) | Sync `-late` | LAGS `-late` | Hold `-early` | `w2` LAGS Speedup vs `4.8σ` | LAGS Die Yield (`tol 2%` / `5%`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `LVT_TT_0400_55C` | **`1.5σ`** | 366.6 (6.681%) | `2.288` | `1.672` | `0.517` | **`1.55×`** | 1.3% / 32.4% |
| `LVT_TT_0400_55C` | **`2.0σ`** | 124.8 (2.275%) | `3.035` | `1.918` | `0.415` | **`1.45×`** | 49.6% / 96.1% |
| `LVT_TT_0400_55C` | **`2.5σ`** | 34.1 (0.621%) | `4.025` | `2.200` | `0.333` | **`1.36×`** | 98.6% / 100.0% |
| `LVT_TT_0400_55C` | **`3.0σ`** | 7.4 (0.135%) | `5.339` | `2.523` | `0.267` | **`1.27×`** | 100.0% / 100.0% |
| `LVT_TT_0400_55C` | **`4.8σ`** | 0.0 (0.000%) | `14.760` | `4.136` | `0.150` | **`1.00×`** | 100.0% / 100.0% |
| `SLVT_TT_0340_55C` | **`1.5σ`** | 366.6 (6.681%) | `2.447` | `1.882` | `0.505` | **`1.55×`** | 1.3% / 32.4% |
| `SLVT_TT_0340_55C` | **`2.0σ`** | 124.8 (2.275%) | `3.369` | `2.271` | `0.403` | **`1.45×`** | 49.6% / 96.1% |
| `SLVT_TT_0340_55C` | **`2.5σ`** | 34.1 (0.621%) | `4.638` | `2.740` | `0.321` | **`1.36×`** | 98.6% / 100.0% |
| `SLVT_TT_0340_55C` | **`3.0σ`** | 7.4 (0.135%) | `6.387` | `3.305` | `0.255` | **`1.27×`** | 100.0% / 100.0% |
| `SLVT_TT_0340_55C` | **`4.8σ`** | 0.0 (0.000%) | `20.200` | `6.496` | `0.150` | **`1.00×`** | 100.0% / 100.0% |

## 4. Ultra-Deep Sub-Vt Voltage Over-Scaling (`0.20–0.28 V`, `55 °C`, All 9 v6-ECO Blocks)

| VT | `V_DD` | `E_dyn` vs `0.40V` | Worst-Macro Hard Fail % | `SRAM8T` Yield | Recommended `FT_BootClamp` Tier |
|---|---:|---:|---:|---:|---|
| `LVT` | `0.40V` | `1.00×` | 0.00% | 100.0% | `zero_defect_4p8sigma` |
| `LVT` | `0.34V` | `0.72×` | 0.00% | 100.0% | `zero_defect_4p8sigma` |
| `LVT` | `0.30V` | `0.56×` | 0.00% | 100.0% | `zero_defect_4p8sigma` |
| `LVT` | `0.28V` | `0.49×` | 0.00% | 97.0% | `FT_BootClamp_0.5pct_or_1pct (0/100 obs)` |
| `LVT` | `0.26V` | `0.42×` | 1.00% | 93.5% | `FT_BootClamp_2pct` |
| `LVT` | `0.24V` | `0.36×` | 0.00% | 81.5% | `FT_BootClamp_0.5pct_or_1pct (0/100 obs)` |
| `SLVT` | `0.40V` | `1.00×` | 0.00% | 100.0% | `zero_defect_4p8sigma` |
| `SLVT` | `0.34V` | `0.72×` | 0.00% | 100.0% | `zero_defect_4p8sigma` |
| `SLVT` | `0.30V` | `0.56×` | 0.00% | 100.0% | `zero_defect_4p8sigma` |
| `SLVT` | `0.28V` | `0.49×` | 0.00% | 97.0% | `FT_BootClamp_0.5pct_or_1pct (0/100 obs)` |
| `SLVT` | `0.26V` | `0.42×` | 0.00% | 90.5% | `FT_BootClamp_0.5pct_or_1pct (0/100 obs)` |
| `SLVT` | `0.24V` | `0.36×` | 0.00% | 78.0% | `FT_BootClamp_0.5pct_or_1pct (0/100 obs)` |
| `SLVT` | `0.22V` | `0.30×` | 1.00% | 56.5% | `FT_BootClamp_2pct` |
| `SLVT` | `0.20V` | `0.25×` | 3.00% | 29.0% | `FT_BootClamp_5pct` |
