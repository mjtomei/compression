# Macro-Level High-Sigma MC & Sub-Vt Yield Signoff Report (`compression-mc`)

**Target:** `HashFormerV3 2.1M_Zybo_V3_A4` (ASAP7 7 nm) — all 6 hardened LAGS blocks (`226` matrix tiles + `436` non-matmul slices = `662` macro instances).
**Artifacts:** `macro_mc_signoff.json`, `opensta_ocv_derates.tcl`

## 1. OpenSTA OCV Derates & Full-Chip 4.8σ Correlated Yield

| Corner Tag | Chip Yield (4.8σ) | Sync Global `-late` | LAGS Self-Timed `-late` | Hold `-early` |
|---|---:|---:|---:|---:|
| `RVT_TT_0700_25C` | 100.00% | `1.407` | `1.226` | `0.724` |
| `RVT_SS_0630_85C` | 99.55% | `1.542` | `1.192` | `0.821` |
| `RVT_FF_0770_0C` | 99.55% | `1.216` | `1.192` | `0.824` |
| `RVT_TT_0450_55C` | 80.16% | `4.182` | `2.485` | `0.332` |
| `LVT_TT_0450_55C` | 100.00% | `3.863` | `2.485` | `0.332` |
| `LVT_TT_0400_55C` | 100.00% | `4.002` | `2.375` | `0.332` |
| `LVT_TT_0340_55C` | 100.00% | `5.108` | `2.724` | `0.332` |
| `SLVT_TT_0400_55C` | 100.00% | `3.180` | `2.052` | `0.332` |
| `SLVT_TT_0340_55C` | 100.00% | `4.237` | `2.647` | `0.353` |

## 2. Joint Single-Rail Functional `V_min` (All 6 Macros + `SRAM8T`)

| VT Flavor | Logic All-6 `V_min` | `SRAM8T` Bitcell `V_min` | Joint Single-Rail `V_min` |
|---|---:|---:|---:|
| **`RVT`** | `0.40 V` | `0.45 V` | **`0.45 V`** |
| **`LVT`** | `0.34 V` | `0.30 V` | **`0.45 V`** |
| **`SLVT`** | `0.30 V` | `0.30 V` | **`0.45 V`** |

## 3. Per-Macro Signoff Summary (`LVT_TT_0400_55C` Primary MEP & `RVT_TT_0700_25C` Nominal)

| Macro | Inst | `0.70V` Nom / 3σ (ns) | `0.40V LVT` Nom / 3σ / 5σ (ns) | `0.40V LVT` Y% | LAGS Track 4.8σ Margin | `PG_HDR` p99 Droop | Hold Pass (`FF 0.77V 15ps`) | `V_min` (LVT/SLVT) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `w1_v5_lags_trim_32x288` | 113 | 0.91 / 1.11 | 14.95 / 43.07 / 96.61 | 100.0% | +171.1% | 10.89% | 100.0% | 0.30V / 0.30V |
| `w2_v5_lags_chunk32_skip` | 113 | 0.86 / 1.06 | 14.20 / 37.51 / 89.45 | 100.0% | +150.0% | 22.39% | 100.0% | 0.30V / 0.30V |
| `blk_relu2_lags` | 101 | 1.16 / 1.55 | 20.34 / 65.07 / 137.49 | 100.0% | +111.9% | 16.52% | 100.0% | 0.30V / 0.30V |
| `blk_row_rescale_lags` | 167 | 3.36 / 8.32 | 81.30 / 409.25 / 1001.86 | 100.0% | +225.4% | 14.54% | 100.0% | 0.30V / 0.30V |
| `blk_rmsnorm_lags` | 132 | 4.49 / 10.77 | 84.56 / 521.65 / 1270.68 | 100.0% | +182.7% | 11.90% | 100.0% | 0.30V / 0.30V |
| `blk_conv_mingru_lags` | 36 | 8.12 / 13.44 | 135.49 / 533.16 / 1215.80 | 100.0% | +329.7% | 14.89% | 100.0% | 0.34V / 0.30V |

## 4. Critical Silicon Signoff Findings & Required ECOs for `compression-fc`

- **`MC-FINDING-1` [CRITICAL_ECO]** (w1_v5_lags_trim_32x288, w2_v5_lags_chunk32_skip): **Stage-1 LAGS FA24_2F_CUST 6-stage delay monitor is ~2x faster than real .spef POP15/COMP42 datapath**  
  *Action:* Resize Stage-1 matched delay monitor in w1/w2 from 6 stages of FA24_2F_CUST to >=16 stages (or 2x POP15+COMP42 replica stages) so LAGS bundled-data tracking hits 0 premature latching at 5.5-sigma.
- **`MC-FINDING-2` [CRITICAL_ECO]** (blk_conv_mingru_lags, blk_row_rescale_lags, blk_rmsnorm_lags): **Unbuffered high-fanout 1-fin NAND2xp33/INVx1 nets (fo=192..353, C=132..272fF) dominate delay & sub-Vt variation**  
  *Action:* Insert 2-level INVx4->INVx8 buffer trees on phase[0] (blk_conv_mingru_lags) and evalb_s1 (row_rescale/rmsnorm/conv_mingru) via OpenROAD repair_design; cuts 3-6ns at 0.70V and restores blk_conv_mingru LAGS completion > datapath.
- **`MC-FINDING-3` [HOLD_CONSTRAINT]** (blk_rmsnorm_lags, blk_conv_mingru_lags, blk_relu2_lags, w1_v5_lags_trim_32x288, w2_v5_lags_chunk32_skip): **Short latch-to-latch / input-to-latch paths require strict 2-phase non-overlap or hold buffers under b1_wave_mode**  
  *Action:* Enforce >=45ps non-overlap between LAT_H/LAT_L enable phases at 0.70V (>=400ps at 0.40V) and insert 2x BUFx2/INVx2 min-delay buffers on zero-logic LAT_L->LAT_H feedback arcs in blk_rmsnorm_lags & w1/w2 ctrl latches.
- **`MC-FINDING-4` [VT_ASSIGNMENT_RULE]** (blk_relu2_lags, blk_conv_mingru_lags): **5-stack NOR5xp2 (blk_relu2_lags) & 4-stack A2O1A1O1Ixp25 (blk_conv_mingru_lags) collapse under RVT sub-Vt (<=0.45V SS / 0.34V TT)**  
  *Action:* Restrict RVT to >=0.45V TT / 0.63V SS (always-on SRAM8T/Via-ROM/PG_HDR) and synthesize/map all sub-Vt datapath macros (<=0.40V) strictly in LVT or SLVT (100% yield down to 0.30V SLVT / 0.34V LVT), ideally banning >=4-stack cells (NOR5xp2, NAND4xp25) during Yosys sub-Vt synthesis.
- **`MC-FINDING-5` [CRITICAL_ECO]** (w2_v5_lags_chunk32_skip, w1_v5_lags_trim_32x288, blk_relu2_lags, blk_row_rescale_lags, blk_rmsnorm_lags, blk_conv_mingru_lags): **RVT PG_HDR_16F_CUST PMOS header array is severely undersized for <=0.40V LVT (w2 p99 droop=22.4%) and SLVT (p99 droop=27-66%)**  
  *Action:* 1) At 0.70V and 0.45V LVT, current RVT PG_HDR_16F_CUST arrays are clean (0.2-2.9% at 0.70V; 5.8-9.2% p99 at 0.45V). 2) For 0.40V LVT MEP, double w2_v5_lags_chunk32_skip headers (197 -> 400) and add 2x local VVDD decap to cap p99 droop <=5%. 3) For SLVT islands or <=0.36V operation, replace RVT PMOS headers with LVT PMOS headers (or bypass PG / use negative sleep gate overdrive -0.2V), because an RVT PMOS has 100-2000x weaker drive than SLVT loads at 0.34-0.40V.

## 5. Variable-Sigma Characterization for Failure-Tolerant Training (`FT_BootClamp` & `HWFaultConfigV3`)

Full variable-sigma dataset: `macro_variable_sigma_signoff.json` (`k ∈ {1.0..6.0}σ`, deep sub-Vt `0.20–0.45 V`, mismatch scales `0.50×–1.50×`).

### 5A. Operating Target Sigma Sweep (`LVT_TT_0400_55C` Primary MEP, `sigma_mult = 1.0×`)

| Target Sigma `k` | Path Exceed Rate | Exp. Clamped Rows (`/5488`) | Sync `-late` | LAGS `-late` | Hold `-early` | `w1` LAGS Speedup vs `4.8σ` | LAGS Die Yield (`tol 2%` / `5%` rows) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| **`1.5σ`** | 6.68e-02 | 366.6 (6.681%) | `2.036` | `1.627` | `0.577` | **`2.02×`** | 1.3% / 32.4% |
| **`2.0σ`** | 2.27e-02 | 124.8 (2.275%) | `2.547` | `1.846` | `0.480` | **`1.81×`** | 49.6% / 96.1% |
| **`2.5σ`** | 6.21e-03 | 34.1 (0.621%) | `3.185` | `2.094` | `0.399` | **`1.63×`** | 98.6% / 100.0% |
| **`3.0σ`** | 1.35e-03 | 7.4 (0.135%) | `3.984` | `2.376` | `0.332` | **`1.47×`** | 100.0% / 100.0% |
| **`3.5σ`** | 2.33e-04 | 1.3 (0.023%) | `4.984` | `2.696` | `0.277` | **`1.32×`** | 100.0% / 100.0% |
| **`4.0σ`** | 3.17e-05 | 0.2 (0.003%) | `6.234` | `3.058` | `0.230` | **`1.19×`** | 100.0% / 100.0% |
| **`4.8σ`** | 7.93e-07 | 0.0 (0.000%) | `8.918` | `3.743` | `0.172` | **`1.00×`** | 100.0% / 100.0% |
| **`5.5σ`** | 1.90e-08 | 0.0 (0.000%) | `12.199` | `4.467` | `0.150` | **`0.86×`** | 100.0% / 100.0% |

### 5B. Ultra-Deep Sub-Vt Voltage Over-Scaling Curve (`0.20 V – 0.40 V`, `55 °C`, Direct `ngspice` PEX)

| VT | `V_DD` | `E_dyn` vs `0.40 V` | Worst-Macro Hard Fail % | Eff. Hard Sigma | `SRAM8T` Yield | Recommended `FT_BootClamp` Tier |
|---|---:|---:|---:|---:|---:|---|
| `LVT` | `0.40V` | `1.00×` | 0.00% | `5.20σ` | 100.0% | `zero_defect_4p8sigma` |
| `LVT` | `0.34V` | `0.72×` | 0.00% | `5.20σ` | 100.0% | `zero_defect_4p8sigma` |
| `LVT` | `0.30V` | `0.56×` | 1.00% | `2.33σ` | 100.0% | `FT_BootClamp_2pct` |
| `LVT` | `0.28V` | `0.49×` | 0.00% | `2.33σ` | 97.0% | `FT_BootClamp_0.5pct_or_1pct (0/100 obs)` |
| `LVT` | `0.26V` | `0.42×` | 0.00% | `2.33σ` | 93.5% | `FT_BootClamp_0.5pct_or_1pct (0/100 obs)` |
| `LVT` | `0.24V` | `0.36×` | 0.00% | `2.33σ` | 81.5% | `FT_BootClamp_0.5pct_or_1pct (0/100 obs)` |
| `SLVT` | `0.40V` | `1.00×` | 0.00% | `5.20σ` | 100.0% | `zero_defect_4p8sigma` |
| `SLVT` | `0.34V` | `0.72×` | 0.00% | `5.20σ` | 100.0% | `zero_defect_4p8sigma` |
| `SLVT` | `0.30V` | `0.56×` | 0.00% | `5.11σ` | 100.0% | `zero_defect_4p8sigma` |
| `SLVT` | `0.28V` | `0.49×` | 0.00% | `2.33σ` | 97.0% | `FT_BootClamp_0.5pct_or_1pct (0/100 obs)` |
| `SLVT` | `0.26V` | `0.42×` | 0.00% | `2.33σ` | 90.5% | `FT_BootClamp_0.5pct_or_1pct (0/100 obs)` |
| `SLVT` | `0.24V` | `0.36×` | 0.00% | `2.33σ` | 78.0% | `FT_BootClamp_0.5pct_or_1pct (0/100 obs)` |
| `SLVT` | `0.22V` | `0.30×` | 0.00% | `2.33σ` | 56.5% | `FT_BootClamp_0.5pct_or_1pct (0/100 obs)` |
| `SLVT` | `0.20V` | `0.25×` | 4.00% | `1.75σ` | 29.0% | `FT_BootClamp_5pct` |

### 5C. Variable Process Mismatch Severity (`sigma_mult = 0.50× .. 1.50×`, `N=100` Direct `ngspice`)

| Corner | `0.50×` (`14mV/√F`) | `0.75×` (`21mV/√F`) | `1.00×` (`28mV/√F`) | `1.25×` (`35mV/√F`) | `1.50×` (`42mV/√F`) |
|---|---:|---:|---:|---:|---:|
| `LVT_TT_0400_55C` (mean `σ_ln` ratio) | `0.491×` | `0.743×` | `1.000×` | `1.196×` | `1.623×` |
| `SLVT_TT_0340_55C` (mean `σ_ln` ratio) | `0.530×` | `0.749×` | `1.000×` | `1.354×` | `1.566×` |
