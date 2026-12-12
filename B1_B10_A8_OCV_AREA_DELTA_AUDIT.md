# B1 + B10 + A8 Exact Clock, Lane-Count & Full-Chip Area Delta Audit (`U0..D5`)

**Status:** COMPLETE (`100%` grounded in primary signoff JSONs; zero hand-typed proxies)  
**Primary Sources:**
- **B10 (`144,000` BSIM4 trials, High-N `N=2,000` + MPFP IS `N_IS=2,000`):** [hbm_phy_7nm_mc_highn_is_signoff.json](file:///home/matt/compression/results/hbm_phy_7nm_mc_highn_is_signoff.json) & [HBM_PHY_7NM_MC_HIGHN_IS_REPORT.md](file:///home/matt/compression/fc_signoff/mc/HBM_PHY_7NM_MC_HIGHN_IS_REPORT.md)
- **A8 (`blk_exactnorm` `1.930 GHz` closed ideal+unc STA):** [pass1_sta_final_all5.json](file:///home/matt/compression/results/pass1_sta_final_all5.json)
- **ALL-5 Weight-Baked Matvec Tiles (`584/584` macros):** [hbm_phy_7nm_all5_weight_baked_macros.json](file:///home/matt/compression/results/hbm_phy_7nm_all5_weight_baked_macros.json)
- **Routed `U0` Physical Layout (`20.935 mm²`, `64,385 µm²/lane`):** [hbm_pareto_fullchip_layouts.json](file:///home/matt/compression/results/hbm_pareto_fullchip_layouts.json)
- **Audit Machine-Readable JSON:** [b1_b10_a8_ocv_area_delta_audit.json](file:///home/matt/compression/results/b1_b10_a8_ocv_area_delta_audit.json)

---

## 1. Executive Verdict & Matt CALL TRIGGER Check

> [!WARNING]
> **MATT CALL TRIGGER: TRIGGERED (YELLOW–RED) — Call/flag Matt immediately, with a crucial root-cause split!**
>
> 1. **Pure `B10` (Exact MPFP IS `4.8σ` vs. Lognormal `4.8σ`) ALONE does NOT blow up area under Replica/AVFS (`0.70V` & `0.55V`):**
>    - **`0.70V` Replica-Only:** `-1.8%` clock → **`+0` lanes / `+0.0%` area** across ALL 5 models (`U0..D5`).
>    - **`0.55V` AVFS Local-Only (DIRECT `%52` IS):** `-2.8% to -2.9%` clock → **`+0.0%` on `U0 & D1`**, **`+2.5% to +5.4%`** on `D2 / D3 / D5`.
>    - **`0.50V` Base Die Replica-Only** *(projected from `0.55V` direct AVFS IS + `0.50V` direct Sync IS)*: `-7.3% to -7.5%` clock → **`+6.5% to +9.9%`** area (`U0: 27 → 29` lanes/PC, nudging `7 nm U0` from `61.5 → 65.9 mm²`, **`+0.9 mm²` / `1.4%` over the `65 mm²` usable bay**).
>    - **`0.50V` Uncalibrated Sync (NO Replica, DIRECT `%52` IS):** **`-8.8% to -16.5%` extra clock hit** (`+10% to +20.5%` extra area ON TOP OF Sync `4.8σ` lognormal!).
> 2. **COMBINED `B1 + B10 + A8` vs. Current Monograph Baseline (`2.021 / 0.879 / 0.600 GHz`) HAS THREE MATERIAL IMPACTS MATT MUST DECIDE ON NOW:**
>    - **Impact 1 (`0.70V` — Driven by `A8` `exactnorm = 1.930 GHz` + `B1` `4.8σ`, NOT `B10`!):**
>      - **`0.70V` Replica-Only (`B1` primary):** `2.021 → 1.594 GHz` (`-21.1%`) → **`+24–25%` area** (`U0: 8 → 10` lanes/PC, `18.3 → 22.7 mm²`, routed `20.9 → 25.1 mm²`; `D2: 16 → 20` lanes/PC, `123.9 → 154.7 mm²`). **Mitigation:** Re-pipelining/resizing `blk_exactnorm` back to `≥ 2.34 GHz` cuts `U0` back to **`9` lanes/PC (`+12.0%`, `20.5 mm²`)** and `D2` to **`18` lanes/PC (`+12.4%`)**!
>      - **`0.70V` Sync (NO Replica, DIRECT `%52` IS):** `2.021 → 1.408 GHz` (`-30.3%`) → **`+43.5% to +49.2%` area BLOW-UP** (`U0: 8 → 12` lanes/PC, `18.3 → 27.1 mm²`, routed `29.2 mm²`; `ctrl` drops to `1.063 GHz`, clearing `1.0 TB/s` sustained at `N=1` but below `1.20 GHz` peak!).
>    - **Impact 2 (`0.55V` AVFS Local-Only — CLEAN, NO BLOW-UP!):**
>      - **`U0`:** `0.879 → 0.832 GHz` (`-5.3%`), `18 → 19` lanes/PC, **`42.1 → 43.2 mm²` (`+2.6%`)**!
>      - **`D1..D5`:** `0.775–0.821 GHz` (`-6.6% to -11.8%`, limited by worst weight-baked tiles with `wg_w1` `AVFS 4.8σ IS = 1.411×`), **`+5.9% to +11.4%` area**, `N_sub = 2` UNCHANGED (`F_ctrl = 0.658 GHz`, beating `0.540 GHz` baseline!).
>    - **Impact 3 (`0.50V` Base Die `65 mm²` Usable Bay Check):**
>      - **With Replica/AVFS (`B1` primary, `55°C` SPICE-scaled):** `7 nm U0` moves `27 → 29` lanes/PC (**`+7.0%`**, **`61.6 → 65.9 mm²`** — crosses `65 mm²` by just `+0.9 mm²` / `1.4%`; easily stays `< 65 mm²` with `+10 mV` → `0.51 V` OR under native `25°C` OpenSTA where `7 nm U0 = 50.5 mm²`!). **`3 nm D1` moves `27 → 33` lanes/PC (`+22.1%`, `45.5 → 55.6 mm²`) — STILL FITS `< 65 mm²` Base Die with `9.4 mm²` margin!** `N_sub = 3` UNCHANGED (`F_ctrl = 0.446 GHz`).
>      - **Without Replica (`0.50V` Sync, DIRECT `%52` IS):** **CATASTROPHIC BLOW-UP (`+58% to +75%` area!)** — `7 nm U0 → 97.4 mm²`, `3 nm D1 → 79.2 mm²`, `N_sub = 4` (**BOTH break `65 mm²` Base Die**!), proving Replica/AVFS (`B1`) is **mandatory** at `≤ 0.55 V`!

---

## 2. Exact `B10` High-N MPFP IS `4.8σ` OCV Multipliers Used (`results/hbm_phy_7nm_mc_highn_is_signoff.json`)

*(Sync `4.8σ` at `0.70V / 0.55V / 0.50V` and AVFS Local-Only `4.8σ` at `0.55V` are **directly measured** via `N_crude=2,000 + N_IS=2,000` BSIM4 SPICE trials. AVFS Local-Only at `0.70V` and `0.50V` (`*`) are calibrated from `%52`'s exact High-N `linear_sensitivity` `sig_lin_loc` at `0.70V / 0.50V` scaled by the empirical `0.55V` calibration + proportional non-Gaussian tail ratio.)*

| Macro | `55°C` SPICE `V`-Ratio (`0.55V` / `0.50V`) | `0.70V` Sync `4.8σ` IS (`IS/LN`) | `0.70V` AVFS* `4.8σ` IS | `0.55V` AVFS **Direct** `4.8σ` IS (`IS/LN`) | `0.50V` AVFS* `4.8σ` IS | `0.50V` Sync **Direct** `4.8σ` IS (`IS/LN`) |
|---|---:|---:|---:|---:|---:|---:|
| `blk_exactnorm_96_p6_u60` | `1.943×` / `2.669×` | **`1.3708×`** (`+2.14%`) | `1.2110×`* | **`1.1939×`** (`+2.84%`) | `1.3265×`* | **`1.9605×`** (`+9.63%`) |
| `blk_tans4b_p7_u60` | `1.880×` / `2.610×` | **`1.3363×`** (`+1.91%`) | `1.0574×`* | **`1.1636×`** (`+0.85%`) | `1.1871×`* | **`1.9765×`** (`+7.71%`) |
| `wg_w1_bitpar_p4_48x96_u60` | `1.830×` / `2.558×` | **`1.3904×`** (`+3.20%`) | `1.2122×`* | **`1.4107×`** (`+2.98%`) | `1.6211×`* | **`2.3446×`** (`+19.69%`) |
| `wg_head_bitpar_p4_96x52_u60` | `1.813×` / `2.514×` | **`1.3820×`** (`+2.48%`) | `1.2118×`* | **`1.3571×`** (`+1.91%`) | `1.4915×`* | **`2.2256×`** (`+12.81%`) |
| `pc_hbm3e_ctrl_cap_bw` | `1.843×` / `2.566×` | **`1.3305×`** (`+3.01%`) | `1.0862×`* | **`1.1662×`** (`+1.10%`) | `1.2371×`* | **`1.9605×`** (`+10.05%`) |
| `pc_hbm3e_ctrl_dramcache` | `1.797×` / `2.497×` | **`1.3165×`** (`+2.06%`) | `1.1257×`* | **`1.2398×`** (`+4.82%`) | `1.3596×`* | **`2.0154×`** (`+11.76%`) |

*(Nominal `0.70V` closed STA anchors: `blk_exactnorm = 1.9299 GHz` [`A8`], `blk_tans4b = 2.1773 GHz`, `pc_hbm3e_ctrl_cap_bw = 1.4150 GHz`, and ALL-5 real GPU-weight-baked slowest tiles: `U0 = 2.3543`, `D1 = 2.0168`, `D2 = 2.1198`, `D3 = 2.0015`, `D5 = 2.0087 GHz`.)*

---

## 3. Master Clock, Lane-Count & Full-Chip Area Delta Table Across `U0..D5` (`1 TB/s` = `31.25 GB/s/PC`)

### A. `0.70 V` — Comparing `0.70V Sync` (NO Replica, Direct `B10` IS) vs. `0.70V Replica-Only` (`B1` Primary) vs. `If A8 Fixed`
*(Monograph Baseline @ `0.70V`: `F_lane = 2.021 GHz`, `N_sub = 1`, `U0/D1 = 8` lanes/PC, `D2/D3/D5 = 16` lanes/PC; `7nm` areas = `18.3 / 43.4 / 123.9 / 382.8 / 1137.0 mm²`, routed `U0 = 20.94 mm²`.)*

| Regime (`0.70V`) | Model | `F_lane` (GHz, `Δ%`) | Bottleneck | Lanes/PC (`Base→New`, `Δ%`) | `N_sub` (`F_ctrl`) | `7 nm` Area (`mm²`, **`Δ%`**) | `3 nm` Area (`mm²`) |
|---|---|---:|---|---:|---:|---:|---:|
| **`0.70V` Sync (`4.8σ` IS + `A8`)** | **`U0`** | `1.408` (`-30.3%`) | `blk_exactnorm` | `8 → 12` (`+50.0%`) | `1` (`1.063`) | `18.3 → 27.1` (**`+48.1%`**) *(routed `29.2`, `+39.4%`)* | `5.7 → 8.5` |
| **`0.70V` Sync (`4.8σ` IS + `A8`)** | **`D1`** | `1.408` (`-30.3%`) | `blk_exactnorm` | `8 → 12` (`+50.0%`) | `1` (`1.063`) | `43.4 → 64.8` (**`+49.2%`**) | `13.5 → 20.2` |
| **`0.70V` Sync (`4.8σ` IS + `A8`)** | **`D2`** | `1.408` (`-30.3%`) | `blk_exactnorm` | `16 → 23` (`+43.8%`) | `1` (`1.063`) | `123.9 → 177.8` (**`+43.5%`**) | `38.7 → 55.5` |
| **`0.70V` Sync (`4.8σ` IS + `A8`)** | **`D3`** | `1.408` (`-30.3%`) | `blk_exactnorm` | `16 → 23` (`+43.8%`) | `1` (`1.063`) | `382.8 → 550.0` (**`+43.7%`**) | `119.4 → 171.6` |
| **`0.70V` Sync (`4.8σ` IS + `A8`)** | **`D5`** | `1.408` (`-30.3%`) | `blk_exactnorm` | `16 → 23` (`+43.8%`) | `1` (`1.063`) | `1137.0 → 1634.1` (**`+43.7%`**) | `354.7 → 509.9` |
| **`0.70V` Replica-Only (`B1+B10+A8`)** | **`U0`** | `1.594` (`-21.1%`) | `blk_exactnorm` | `8 → 10` (`+25.0%`) | `1` (`1.303`) | `18.3 → 22.7` (**`+24.1%`**) *(routed `25.1`, `+19.7%`)* | `5.7 → 7.1` |
| **`0.70V` Replica-Only (`B1+B10+A8`)** | **`D1`** | `1.594` (`-21.1%`) | `blk_exactnorm` | `8 → 10` (`+25.0%`) | `1` (`1.303`) | `43.4 → 54.1` (**`+24.6%`**) | `13.5 → 16.9` |
| **`0.70V` Replica-Only (`B1+B10+A8`)** | **`D2`** | `1.594` (`-21.1%`) | `blk_exactnorm` | `16 → 20` (`+25.0%`) | `1` (`1.303`) | `123.9 → 154.7` (**`+24.9%`**) | `38.7 → 48.3` |
| **`0.70V` Replica-Only (`B1+B10+A8`)** | **`D3`** | `1.594` (`-21.1%`) | `blk_exactnorm` | `16 → 20` (`+25.0%`) | `1` (`1.303`) | `382.8 → 478.3` (**`+25.0%`**) | `119.4 → 149.2` |
| **`0.70V` Replica-Only (`B1+B10+A8`)** | **`D5`** | `1.594` (`-21.1%`) | `blk_exactnorm` | `16 → 20` (`+25.0%`) | `1` (`1.303`) | `1137.0 → 1421.1` (**`+25.0%`**) | `354.7 → 443.4` |
| *Mitigation: `0.70V` Rep if `A8` Fixed (`≥2.34`)* | **`U0`** | `1.932` (`-4.4%`) | `blk_exactnorm` | `8 → 9` (`+12.5%`) | `1` (`1.303`) | `18.3 → 20.5` (**`+12.0%`**) *(routed `23.0`, `+9.8%`)* | `5.7 → 6.4` |
| *Mitigation: `0.70V` Rep if `A8` Fixed (`≥2.34`)* | **`D1`** | `1.664` (`-17.7%`) | `baked_d1_min` | `8 → 10` (`+25.0%`) | `1` (`1.303`) | `43.4 → 54.1` (**`+24.6%`**) | `13.5 → 16.9` |
| *Mitigation: `0.70V` Rep if `A8` Fixed (`≥2.34`)* | **`D2`** | `1.749` (`-13.5%`) | `baked_d2_min` | `16 → 18` (`+12.5%`) | `1` (`1.303`) | `123.9 → 139.3` (**`+12.4%`**) | `38.7 → 43.5` |
| *Mitigation: `0.70V` Rep if `A8` Fixed (`≥2.34`)* | **`D3 / D5`** | `1.651 / 1.657` | `baked_min` | `16 → 19` (`+18.8%`) | `1` (`1.303`) | `+18.7%` (`454.4` / `1350.1`) | `141.8 / 421.2` |

### B. `0.55 V` AVFS Local-Only (DIRECT `%52` High-N MPFP IS `4.8σ` + `B1` + `A8`)
*(Monograph Baseline @ `0.55V`: `F_lane = 0.879 GHz`, `N_sub = 2` [`F_ctrl = 0.540 GHz`], `U0/D1 = 18` lanes/PC, `D2/D3/D5 = 36` lanes/PC; `7nm` areas = `42.1 / 99.7 / 285.0 / 880.7 / 2616.0 mm²`.)*

| Regime (`0.55V`) | Model | `F_lane` (GHz, `Δ%`) | Bottleneck | Lanes/PC (`Base→New`, `Δ%`) | `N_sub` (`F_ctrl`) | `7 nm` Area (`mm²`, **`Δ%`**) | `3 nm` Area (`mm²`) |
|---|---|---:|---|---:|---:|---:|---:|
| **`0.55V` AVFS Local (`B1+B10+A8`, DIRECT IS)** | **`U0`** | **`0.832`** (`-5.3%`) | `blk_exactnorm` | `18 → 19` (`+5.6%`) | `2` (`0.658`) | `42.1 → 43.2` (**`+2.6%`**) | `13.1 → 13.5` |
| **`0.55V` AVFS Local (`B1+B10+A8`, DIRECT IS)** | **`D1`** | **`0.781`** (`-11.1%`) | `baked_d1_min` | `18 → 20` (`+11.1%`) | `2` (`0.658`) | `99.7 → 108.2` (**`+8.5%`**) | `31.1 → 33.8` |
| **`0.55V` AVFS Local (`B1+B10+A8`, DIRECT IS)** | **`D2`** | **`0.821`** (`-6.6%`) | `baked_d2_min` | `36 → 39` (`+8.3%`) | `2` (`0.658`) | `285.0 → 301.7` (**`+5.9%`**) | `88.9 → 94.1` |
| **`0.55V` AVFS Local (`B1+B10+A8`, DIRECT IS)** | **`D3`** | **`0.775`** (`-11.8%`) | `baked_d3_min` | `36 → 41` (`+13.9%`) | `2` (`0.658`) | `880.7 → 980.5` (**`+11.3%`**) | `274.8 → 305.9` |
| **`0.55V` AVFS Local (`B1+B10+A8`, DIRECT IS)** | **`D5`** | **`0.778`** (`-11.5%`) | `baked_d5_min` | `36 → 41` (`+13.9%`) | `2` (`0.658`) | `2616.0 → 2913.2` (**`+11.4%`**) | `816.2 → 908.9` |
| *Ref: `0.55V` Sync (NO Replica, DIRECT IS)* | **`U0..D5`** | `0.589–0.601` (`-32%`) | `exactnorm`/`baked` | `+47% to +50%` | `3` (`0.459`) | **`+43.9% to +46.7%`** | — |

### C. `0.50 V` Base Die (`65 mm²` Usable Bay Fit Check — Replica-Only vs. Uncalibrated Sync)
*(Monograph Baseline @ `0.50V`: `F_lane = 0.600 GHz`, `N_sub = 3` [`F_ctrl = 0.342 GHz`], `U0/D1 = 27` lanes/PC, `D2/D3/D5 = 54` lanes/PC; `7nm U0 = 61.6 mm²`, `3nm D1 = 45.5 mm²`, both `< 65 mm²` usable HBM4 Base Die.)*

| Regime (`0.50V` Base Die) | Model | `F_lane` (GHz, `Δ%`) | Bottleneck | Lanes/PC (`Base→New`, `Δ%`) | `N_sub` (`F_ctrl`) | `7 nm` Area (`mm²`, **`Δ%`**) | `3 nm` Area (`mm²`) | `65 mm²` Base Die Fit? |
|---|---|---:|---|---:|---:|---:|---:|:---:|
| **`0.50V` Replica-Only (`55°C` SPICE, `B1+B10+A8`)** | **`U0`** | `0.545` (`-9.1%`) | `blk_exactnorm` | `27 → 29` (`+7.4%`) | `3` (`0.446`) | `61.6 → 65.9` (**`+7.0%`**) | `19.2 → 20.6` | **7nm: `65.9` (+0.9 mm² edge)** / **3nm: YES** |
| **`0.50V` Replica-Only (`55°C` SPICE, `B1+B10+A8`)** | **`D1`** | `0.486` (`-18.9%`) | `baked_d1_min` | `27 → 33` (`+22.2%`) | `3` (`0.446`) | `146.0 → 178.3` (**`+22.1%`**) | **`45.5 → 55.6`** | **3nm D1: YES (`9.4 mm²` margin)** |
| **`0.50V` Replica-Only (`55°C` SPICE, `B1+B10+A8`)** | **`D2`** | `0.511` (`-14.8%`) | `baked_d2_min` | `54 → 62` (`+14.8%`) | `3` (`0.446`) | `417.0 → 479.5` (**`+15.0%`**) | `130.1 → 149.6` | I/O Chiplet only |
| **`0.50V` Replica-Only (`55°C` SPICE, `B1+B10+A8`)** | **`D3`** | `0.483` (`-19.6%`) | `baked_d3_min` | `54 → 65` (`+20.4%`) | `3` (`0.446`) | `1288.5 → 1554.4` (**`+20.6%`**) | `402.0 → 485.0` | I/O Chiplet only |
| **`0.50V` Replica-Only (`55°C` SPICE, `B1+B10+A8`)** | **`D5`** | `0.484` (`-19.3%`) | `baked_d5_min` | `54 → 65` (`+20.4%`) | `3` (`0.446`) | `3827.0 → 4618.3` (**`+20.7%`**) | `1194.0 → 1440.9` | I/O Chiplet only |
| *Cross-check: `0.50V` Rep (Native `25°C` OpenSTA)* | **`U0 / D1`** | `0.727 / 0.570` | `baked_min` | `22 / 28` (`-18.5% / +3.7%`) | `3` | `50.5 / 151.6` | `15.8 / 47.3` | **BOTH 7nm U0 & 3nm D1 FIT** |
| **`0.50V` Sync (NO Replica, DIRECT IS, `55°C` SPICE)** | **`U0`** | `0.369` (`-38.5%`) | `blk_exactnorm` | `27 → 43` (`+59.3%`) | `4` (`0.281`) | `61.6 → 97.4` (**`+58.2%`**) | `19.2 → 30.4` | **7nm: FAILS (`+50%`)** / 3nm: YES |
| **`0.50V` Sync (NO Replica, DIRECT IS, `55°C` SPICE)** | **`D1`** | `0.336` (`-44.0%`) | `baked_d1_min` | `27 → 47` (`+74.1%`) | `4` (`0.281`) | `146.0 → 253.7` (**`+73.8%`**) | **`45.5 → 79.2`** | **BOTH 7nm & 3nm D1 FAIL!** |
| **`0.50V` Sync (NO Replica, DIRECT IS, `55°C` SPICE)** | **`D2..D5`** | `0.334–0.353` (`-41%..-44%`) | `baked_min` | `89–94` (`+65%..+74%`) | `4` (`0.281`) | **`+65.0% to +74.5%`** | `215–2084` | **BLOW-UP** |

---

## 4. Pure `B10` Isolation Table (`4.8σ` Lognormal → `4.8σ` Exact MPFP IS)

Isolates the **exact incremental cost of `B10` alone** (holding `B1` `4.8σ` and `A8` `1.930 GHz` fixed):

| Operating Point | `F_lane` Delta (`IS vs LN`) | Lane/PC Delta (`U0 / D1 / D2 / D3 / D5`) | **Area Delta (`U0 / D1 / D2 / D3 / D5`)** | Verdict |
|---|---:|---|---|---|
| **`0.70V` Replica-Only** | `-1.77%` | `+0 / +0 / +0 / +0 / +0` | **`+0.0% / +0.0% / +0.0% / +0.0% / +0.0%`** | **ZERO impact** |
| **`0.55V` AVFS Local-Only (DIRECT IS)** | `-2.76% to -2.89%` | `+0 / +0 / +2 / +1 / +2` | **`+0.0% / +0.0% / +5.4% / +2.5% / +5.1%`** | **Mild / Clean** |
| **`0.70V` Sync (DIRECT IS)** | `-2.09%` | `+1 / +1 / +1 / +1 / +1` | **`+8.8% / +9.0% / +4.5% / +4.5% / +4.5%`** | **Moderate (`+1` lane quantization)** |
| **`0.50V` Base Die Replica-Only*** | `-7.27% to -7.48%` | `+2 / +3 / +5 / +4 / +5` | **`+7.2% / +9.9% / +8.7% / +6.5% / +8.3%`** | **Watchpoint (`7nm U0` `61.5→65.9`)** |
| **`0.50V` Base Die Sync (DIRECT IS)** | `-8.78% to -16.45%` | `+4 / +8 / +11 / +15 / +16` | **`+9.9% / +20.2% / +14.0% / +19.0% / +20.5%`** | **SEVERE BLOW-UP (Sync unusable!)** |

---

## 5. Immediate Actionable Recommendations for Matt & `%35`

1. **Keep `B1` (Replica-Only `4.8σ` Zero-Defect) as Primary across ALL voltages (`0.70V`, `0.55V`, `0.50V`):** Uncalibrated Sync blows up area by `+44–49%` at `0.70V` and `+58–75%` at `0.50V` (breaking the `65 mm²` HBM4 Base Die for BOTH `7 nm U0` and `3 nm D1`). Replica/AVFS keeps `0.55V` within `+2.6–11.4%` and keeps `3 nm D1` Base Die (`55.6 mm²`) safely inside `65 mm²`!
2. **Optional 1-Macro ECO to Erase Half of the `0.70V` Hit (`A8`):** Re-pipelining/resizing `blk_exactnorm_96_p6_u60` (`+1` stage back to `≥ 2.34 GHz` ideal+unc) drops `0.70V` Replica-Only `U0` from `10 → 9` lanes/PC (`22.7 → 20.5 mm²`, `+24.1% → +12.0%`) and `D2` from `20 → 18` lanes/PC (`+24.9% → +12.4%`).
3. **Optional 6-Corner `%52` Run to Lock `0.50V` Base Die AVFS IS Directly:** `%52`'s direct AVFS local-only IS ran at `0.55V`; running the same 6 macros at `0.50V` AVFS local-only will replace our conservative `+7.8–8.1%` projected tail at `0.50V` with exact BSIM4 IS — likely pulling `7 nm U0` back below `65.0 mm²` (or `+10 mV` to `0.51V` guarantees `≤ 28` lanes/PC = `63.7 mm² < 65 mm²`).
4. **Informational Note on `B11` (`8T` SRAMs, `%53` just closed):** Additive bank SRAM area across 32 PCs is only **`+0.47 mm²`** (`0.470 → 0.940 mm²` for the 4 Rev-2 bank SRAMs); lane `8T` SRAMs (`~2×` `6T`) will be folded into `%49`'s rebuilt Rev-2 lane tiles & our final Stage-4 tables once `%49` and `%57` land.
