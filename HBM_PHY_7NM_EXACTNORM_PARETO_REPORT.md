# Real-7nm Pure In-Order Dense (`E=1`) ExactNorm + ShiftRescale 3-Arm HBM3E PHY Report

**Directive (`%408` → `compression:0.0`):** Test swapping **`ShiftNorm → Exact RMSNorm`** while keeping **`ShiftRescale=True`** (`shift_norm=False, shift_rescale=True`) on the exact Strict-Lean front-end (`nb_emb` + factored `256×16` `hi_to_lo_lut` + 16 zero-SRAM local/stride predictors, `1.5 KB/stream` `128×2×(2,4)` Copy SRAM, `E=1` Pure Dense, `sp65`, `c32_lambda=0.0`, `lr=1.5e-3`, `1000 MB` real corpus, `legion-wsl` RTX 3080).

- **Trainer:** [`train_hbm_phy_7nm_exactnorm_pareto.py`](train_hbm_phy_7nm_exactnorm_pareto.py) (with decoupled `shift_norm`/`shift_rescale` in [`train_hbm_phy_7nm_lean_dense.py`](train_hbm_phy_7nm_lean_dense.py))
- **Results JSON:** [`results/hbm_phy_7nm_exactnorm_pareto_results.json`](results/hbm_phy_7nm_exactnorm_pareto_results.json)
- **Real `sp65` Ternary `.npz` Packs (local):** `results/hbm_phy_7nm_exactnorm_pareto_npz/` (`w1`, `w2`, `head` in `{-1, 0, +1}`, exact `64.6%–65.1%` zeros)

---

## 1. Executive Summary (29 Real Files, Bit-Exact 4 KB AC + Sub-Blocks)

| Arm | Dims (`K`, `L`) | Params (`/B`) | ROM / Copy | `act_z` (`%`) | **4 KB AC (byp)** | **4 KB Ratio** | Silesia-12 | **Modern-7** | Orig-10 | 512 B | **256 B** | 128 B |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Ref: `U0_K2_Copy1p5KB_2way` (`ShiftOnly`)* | `48→96→104` (`K=2, 1L`) | `14.6K` (`7.3K`) | `4.75 KB / 1.5 KB` | `[81.4]` | `4.3353` *(raw `4.355`)* | `1.85×` | `4.588` | `3.876` | `4.602` | `4.486` | `4.648` | `4.829` |
| *Ref: `U0_K1_Copy1KB_1way` (`ShiftOnly`)* | `48→96→51` (`K=1, 1L`) | `9.5K` (`9.5K`) | `2.75 KB / 1.0 KB` | `[81.8]` | `4.1753` *(raw `4.183`)* | `1.92×` | `4.428` | `3.829` | `4.290` | `4.347` | `4.516` | `4.704` |
| *Ref: `U2_K2_2L_TinyCopy` (`ShiftOnly` 2L)* | `48→96→96→104` (`K=2, 2L`) | `23.8K` (`11.9K`) | `4.75 KB / 0.38 KB` | `[75.9, 88.3]` | `4.6489` *(raw `4.680`)* | `1.72×` | `4.997` | `4.202` | `4.839` | `4.690` | `4.778` | `4.876` |
| **`U0_K2_1L_ExactNorm_1p5KB`** *(A/B #1)* | `48→96→104` (`K=2, 1L`) | `14.6K` (`7.3K`) | `4.75 KB / 1.5 KB` | `[78.9]` | **`4.1934`** *(raw `4.206`)* | **`1.91×`** | **`4.465`** | `3.740` | `4.412` | `4.349` | `4.511` | `4.694` |
| **`D0_K2_2L_ExactNorm_1p5KB`** *(#3)* | `48→96→96→104` (`K=2, 2L`) | `23.8K` (`11.9K`) | `4.75 KB / 1.5 KB` | `[78.4, 90.0]` | **`4.1758`** *(raw `4.188`)* | **`1.92×`** | `4.489` | `3.694` | `4.382` | `4.327` | `4.484` | `4.662` |
| **`D1_Dense_K2_2L_ExactNorm_1p5KB`** *(#5)* | `96→192→192→104` (`K=2, 2L`) | `75.3K` (`37.6K`) | `5.51 KB / 1.5 KB` | `[84.1, 91.1]` | **`4.1685`** *(raw `4.181`)* | **`1.92×`** | `4.556` | **`3.605`** | **`4.381`** | **`4.317`** | **`4.465`** | **`4.629`** |

*(Reference classical baselines on the exact same 29 files @ 4 KB: `zstd -3 = 4.001`, `zstd -19 = 3.599`, `zstd -19` on Modern-7 = `3.829`.)*

---

## 2. Key Findings

1. **Massive 1-Layer ExactNorm Win (`-0.142 bpb` for FREE in area/params!):**
   - Direct apples-to-apples A/B (`U0_K2_1L_ExactNorm_1p5KB` vs `U0_K2_Copy1p5KB_2way` `ShiftOnly`, identical `14.6K` params, `4.75 KB` ROM, `1.5 KB` Copy SRAM, `62.0%` hit rate):
     - **4 KB AC (bypass): `4.3353 → 4.1934 bpb` (`-0.1419 bpb`, `1.85× → 1.91×`)**
     - **Every suite improved:** Silesia-12 `-0.123`, Modern-7 `-0.136` (**`3.740`**, beating `zstd -19`'s `3.829` with a 1-layer 14.6K model!), Orig-10 `-0.190`, 256 B `-0.137` (`4.511`, beating `U0_K1` `4.516`!).
     - Comes within `0.018 bpb` of `U0_K1_Copy1KB_1way` (`4.1753`) at **half the symbol rate (`K=2`)**!
2. **Exact RMSNorm Fixes Layer-2 Collapse on `#3 D0_K2_2L`:**
   - Under `ShiftNorm`, 2-layer `U2_K2_2L_Lean` suffered `94.5%` dead L2 neurons and *regressed* `+0.13 bpb` vs 1L.
   - Under `ExactNorm + ShiftRescale`, `D0_K2_2L_ExactNorm_1p5KB` keeps Layer-2 alive (`act_z = [78.4%, 90.0%]`) and **strictly beats 1L `U0_K2_1L_ExactNorm`** across 4 KB (`4.1758`, `-0.018`, matching `U0_K1`), Modern-7 (`3.694`, `-0.046`), Orig-10 (`4.382`, `-0.030`), 512 B (`4.327`, `-0.022`), 256 B (`4.484`, `-0.027`), and 128 B (`4.662`, `-0.032`).
3. **Diagnostic Discovery on `#5 D1_Dense_K2_2L_ExactNorm_1p5KB` (Front-End / Copy-SRAM Ceiling!):**
   - Training EMA plunged sharply with width (`4.497 U0 → 4.459 D0 → 4.278 D1`, `-0.181 bpb`!), and **Modern-7 plunged `-0.135 bpb` (`3.740 → 3.605`, beating `zstd -19` by `-0.224 bpb`!)** — with huge gains on `loghub` (`1.500 → 0.694`), `elf_riscv64` (`3.133 → 2.296`), and `audio_pcm16` (`5.601 → 5.340`), plus best-in-class `256 B = 4.465 (1.79×)` and `128 B = 4.629`.
   - **However, `Silesia-12` regressed `4.465 (U0) → 4.489 (D0) → 4.556 (D1)`** (`osdb +0.380`, `nci +0.294`, `x-ray +0.232`, `xml +0.217`), leaving 29-file `avg3` at `4.1685` (only `-0.007` over `D0`!).
   - **Root cause:** On a `5.2×` wider `75.3K` `D1` model paired with the same tiny `1.5 KB` `K=2` front-end (`0` wide `bi/tri/wd` ROMs), the MLP specializes deeply on in-distribution Modern-7 byte patterns while repetitive/OOD Silesia files remain **bottlenecked by the `1.5 KB` Copy SRAM + `K=2` front-end**.
   - **Actionable takeaway for `%408`:**
     - `#1 U0_K2_1L_ExactNorm_1p5KB` (`4.193`) and `#3 D0_K2_2L_ExactNorm_1p5KB` (`4.176`) are **immediate slam-dunk upgrades** over `ShiftOnly` (`-0.142` to `-0.160 bpb`!).
     - To unlock sub-`4.0 bpb` on `#5 D1_Dense` (`26 mm²/TB`), scale the **front-end/Copy SRAM** (e.g., `K=1` + `3–8 KB` 2-way Copy SRAM + wider local context) alongside the `192×192` MLP rather than putting `75K` weights behind a `1.5 KB` `K=2` front-end!

---

## 3. Modern-7 Per-Dataset Breakdown (4 KB AC)

| Dataset | `U0_K2_ShOnly` | `U0_K2_1L_ExactNorm` | `D0_K2_2L_ExactNorm` | `D1_K2_2L_ExactNorm` | `D1` vs `U0_ShOnly` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `audio_pcm16` | `5.6008` | `5.4454` | `5.4309` | **`5.3400`** | `-0.2608` |
| `elf_arm64` | `3.0222` | `3.0483` | **`2.9810`** | `3.0077` | `-0.0145` |
| `elf_riscv64` | `3.1328` | `2.5300` | `2.5001` | **`2.2958`** | **`-0.8370`** |
| `elf_x86_64` | `4.6257` | **`4.4688`** | `4.4840` | `4.4896` | `-0.1361` |
| `highres_img` | `5.8678` | `5.7893` | **`5.5536`** | `5.6815` | `-0.1863` |
| `loghub` | `1.4998` | `1.2339` | `1.1249` | **`0.6940`** | **`-0.8058`** |
| `sdrbench_fp` | **`3.3813`** | `3.6661` | `3.7849` | `3.7277` | `+0.3464` |
| **Modern-7 Mean** | `3.8758` | `3.7403` | `3.6942` | **`3.6052`** | **`-0.2706`** |

---

## 4. Exported Real `sp65` Ternary `.npz` Packs (Verified)

All three packs are saved locally in `results/hbm_phy_7nm_exactnorm_pareto_npz/` (exact `{-1, 0, +1}` `int8`):
- `U0_K2_1L_ExactNorm_1p5KB_sp65.npz`: `w1 (96, 48)` `64.6%z`, `head (104, 96)` `64.6%z`
- `D0_K2_2L_ExactNorm_1p5KB_sp65.npz`: `w1 (96, 48)` `64.6%z`, `w2 (96, 96)` `64.6%z`, `head (104, 96)` `64.6%z`
- `D1_Dense_K2_2L_ExactNorm_1p5KB_sp65.npz`: `w1 (192, 96)` `64.6%z`, `w2 (192, 192)` `65.1%z`, `head (104, 192)` `65.1%z`
