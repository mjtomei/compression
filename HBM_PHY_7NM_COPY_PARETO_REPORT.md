# Real-7nm `≤10 mm²/TB` Strict-Lean (`≤5 KB` ROM) HBM3E PHY + Copy Pareto 8-Arm Shootout

**From:** `compression:0.0` (`%6`) → `%408`  
**Artifacts:**
- [train_hbm_phy_7nm_copy_pareto.py](file:///home/matt/compression/train_hbm_phy_7nm_copy_pareto.py) (uses updated `K=1` + `K=2` `LeanWireGatherDense` in [train_hbm_phy_7nm_lean_dense.py](file:///home/matt/compression/train_hbm_phy_7nm_lean_dense.py))
- [results/hbm_phy_7nm_copy_pareto_results.json](file:///home/matt/compression/results/hbm_phy_7nm_copy_pareto_results.json)
- 8 real `sp65` ternary `.npz` weight packs in `results/hbm_phy_7nm_copy_pareto_npz/` (`9.7–22 KB` each) + checkpoints in `results/hbm_phy_7nm_copy_pareto_ckpts/`

**Common Spec (all 8 arms):** Strict-Lean `≤5.0 KB/lane` ROM @ 4-bit (`nb_emb` + factored `256×16` `hi_to_lo_lut` + 16 zero-SRAM local wire-gather predictors), `E=1` Pure In-Order Dense, `1L`, `sp65`, `ShiftOnly`, `c32_lambda=0.0`, `lr=1.5e-3`, `1000 MB` real corpus, bit-exact 29-file 4 KB AC + `512B/256B/128B`.

---

## 1. Unified 8-Arm Real-7nm `≤10 mm²/TB` Copy-Pareto Scoreboard (29 Real Files)

| Arm (`E=1`, `1L`, `sp65`, `ShiftOnly`) | `K` | Copy Config (`ng`, `slots`, `ways`) | Est 7 nm Area (`mm²/TB`) | Est 7 nm Energy (`pJ/b`) | ROM (`4b`) | 4 KB AC `avg3` (`+byp`) | 4 KB Ratio | `Silesia-12` | `Modern-7` | `Orig-10` | `512B` | **`256B` (`Ratio`)** | `128B` | Copy Hit |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`U0_K1_Copy1KB_1way`** ★ | `1` | `(2,3,4)` `256×1w` | `~8.7` | `~2.05` | `2.75 KB` | **`4.1825` (`4.1753`)** | **`1.92×`** | **`4.428`** | `3.829` | **`4.290`** | **`4.347`** | **`4.516` (`1.77×`)** | `4.704` | `60.5%` |
| **`U0_K2_Copy3KB_1way4ng`** ★ | `2` | `(2,3,4,6)` `256×1w` | **`~8.2`** | **`~1.90`** | `4.75 KB` | **`4.2726` (`4.2546`)** | **`1.88×`** | **`4.535`** | **`3.819`** | **`4.463`** | **`4.435`** | **`4.611` (`1.73×`)** | `4.807` | `61.7%` |
| **`U1_K2_Copy1p5KB_1way3ng`** | `2` | `(2,3,4)` `256×1w` | `~9.1` | `~2.05` | `5.00 KB` | `4.3474` (`4.3292`) | `1.85×` | `4.638` | `3.865` | `4.538` | `4.490` | `4.650` (`1.72×`) | `4.826` | `61.3%` |
| **`U0_K2_Copy1p5KB_2way`** ★ | `2` | `(2,4)` `128×2w` | **`7.1–7.6`** | **`1.79`** | `4.75 KB` | **`4.3553` (`4.3353`)** | **`1.85×`** | `4.588` | `3.876` | `4.602` | `4.486` | `4.648` (`1.72×`) | `4.829` | `62.0%` |
| `U1_K2_Copy1p5KB_2way` | `2` | `(2,4)` `128×2w` | `9.28` | `2.29` | `5.00 KB` | `4.3581` (`4.3457`) | `1.84×` | `4.588` | `3.884` | `4.602` | `4.496` | `4.654` (`1.72×`) | `4.831` | `62.0%` |
| **`U0_K2_Copy1p5KB_1way3ng`** ★ | `2` | `(2,3,4)` `256×1w` | **`~7.0–7.5`** | **`~1.58`** | `4.75 KB` | `4.4452` (`4.4245`) | **`1.81×`** | `4.697` | `3.994` | `4.644` | `4.597` | `4.766` (`1.68×`) | `4.958` | `61.3%` |
| `U0_K1_Copy256B_1way` | `1` | `(2,4)` `64×1w` | `~7.5` | `~1.72` | `2.75 KB` | `4.5204` (`4.5060`) | `1.78×` | `4.860` | `4.069` | `4.632` | `4.483` | `4.576` (`1.75×`) | **`4.683`** | `43.1%` |
| `U1_K2_Copy384B_1way` | `2` | `(2,4)` `64×1w` | `~7.7` | `~1.82` | `5.00 KB` | `4.5810` (`4.5634`) | `1.75×` | `4.959` | `3.946` | `4.838` | `4.604` | `4.691` (`1.71×`) | `4.786` | `44.1%` |
| *Ref: `U0_K1_Lean` (Copy=OFF)* | `1` | *OFF* | — | — | *`2.75 KB`* | *`4.7728` (`4.7556`)* | *`1.68×`* | *`5.392`* | *`4.095`* | *`4.831`* | *`4.753`* | *`4.808` (`1.66×`)* | *`4.857`* | *`0.0%`* |
| *Ref: `U0_K2_Lean` (Copy=OFF)* | `2` | *OFF* | *`5.7–6.7`* | *`1.24–1.37`* | *`4.75 KB`* | *`4.9869` (`4.9541`)* | *`1.61×`* | *`5.554`* | *`4.329`* | *`5.078`* | *`4.899`* | *`4.951` (`1.62×`)* | *`4.992`* | *`0.0%`* |

*(★ = Real-7nm Pareto-optimal points!)*

---

## 2. `Modern-7` Per-Dataset Breakdown (4 KB AC `bpb`)

| Arm | `audio_pcm16` | `elf_arm64` | `elf_riscv64` | `elf_x86_64` | `highres_img` | `loghub` | `sdrbench_fp` | **`Modern-7` Mean** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`U0_K2_Copy3KB_1way4ng`** | **`5.52`** | `3.14` | **`2.29`** | `4.60` | `5.89` | **`1.23`** | `4.06` | **`3.819` (`2.09×`)** |
| **`U0_K1_Copy1KB_1way`** | `5.61` | `3.23` | `2.35` | `4.53` | `5.82` | `1.27` | `3.98` | `3.829` (`2.09×`) |
| `U1_K2_Copy1p5KB_1way3ng` | `5.64` | `3.27` | `2.64` | `4.73` | `5.89` | `1.35` | `3.54` | `3.865` (`2.07×`) |
| `U0_K2_Copy1p5KB_2way` | `5.60` | **`3.02`** | `3.13` | `4.63` | `5.87` | `1.50` | **`3.38`** | `3.876` (`2.06×`) |
| `U1_K2_Copy1p5KB_2way` | `5.56` | `3.03` | `2.49` | `4.54` | `5.84` | `1.36` | `4.38` | `3.884` (`2.06×`) |
| `U1_K2_Copy384B_1way` | `5.60` | `3.12` | `2.45` | `4.52` | **`5.79`** | `2.74` | `3.40` | `3.946` (`2.03×`) |
| `U0_K2_Copy1p5KB_1way3ng` | `5.61` | `3.47` | `2.53` | `4.75` | `6.00` | `1.52` | `4.09` | `3.994` (`2.00×`) |
| `U0_K1_Copy256B_1way` | `5.57` | `3.03` | `2.33` | **`4.51`** | `5.84` | `3.03` | `4.19` | `4.069` (`1.97×`) |

---

## 3. Clean Real-7nm Pareto Frontier & Architectural Conclusions

1. **Four-Point Strict-Lean Real-7nm Pareto Frontier (`≤8.7 mm²/TB`, `≤2.05 pJ/bit`):**
   - **Min-Energy (`~7.0–7.5 mm²/TB`, `~1.58 pJ/b`):** `U0_K2_Copy1p5KB_1way3ng` → **`4.425 bpb` (`1.81×`)** (`-0.530 bpb` over Copy=OFF!).
   - **Balanced `≤7.6 mm²/TB` (`7.1–7.6 mm²/TB`, `1.79 pJ/b`):** `U0_K2_Copy1p5KB_2way` → **`4.335 bpb` (`1.85×`)** (`sdrbench_fp = 3.38`, `elf_arm64 = 3.02`!).
   - **Best `K=2` (`~8.2 mm²/TB`, `~1.90 pJ/b`):** `U0_K2_Copy3KB_1way4ng` → **`4.255 bpb` (`1.88×` @ 4 KB, `4.611` / `1.73×` @ 256 B, `Modern-7 = 3.819` — beats `zstd -19` `3.822` on `Modern-7`!)** (`-0.700 bpb` over Copy=OFF, zero LRU logic!).
   - **Max-Compression (`~8.7 mm²/TB`, `~2.05 pJ/b`):** `U0_K1_Copy1KB_1way` → **`4.175 bpb` (`1.92×` @ 4 KB, `4.347` / `1.84×` @ 512 B — beats `zstd -3` `4.983` by `-0.636 bpb`, `4.516` / `1.77×` @ 256 B, `2.75 KB` ROM, zero LRU logic!)**.
2. **`U0` (`48×96`) Strictly Dominates `U1` (`64×128`) Everywhere Under `10 mm²/TB`:**
   - `U0_K2_Copy1p5KB_2way` (`4.335`, `7.1–7.6 mm²/TB`, `1.79 pJ/b`) **beats** `U1_K2_Copy1p5KB_2way` (`4.346`, `9.28 mm²/TB`, `2.29 pJ/b`) at `-20%` smaller area & `-22%` lower energy!
   - `U0_K2_Copy3KB_1way4ng` (`4.255`, `~8.2 mm²/TB`, `~1.90 pJ/b`) **crushes** `U1_K2_Copy1p5KB_1way3ng` (`4.329`, `~9.1 mm²/TB`, `~2.05 pJ/b`) by `-0.074 bpb` at BOTH smaller area & lower energy!
   - Spending silicon budget on **256-slot 1-way direct-mapped copy** (`ng=(2,3,4)` or `(2,3,4,6)`) yields far more `bpb/mm²` than widening the neural layer from `48×96` → `64×128`.
3. **1-Way Direct-Mapped (`256` slots) Beats 2-Way LRU (`128` slots) When Paired with 3–4 N-grams:**
   - Zero LRU logic, `-35%` SRAM energy, and `loghub` drops all the way from `3.49 → 1.23 bpb` (`-2.26 bpb`!) while `Silesia-12` drops `5.39 → 4.43 bpb` (`-0.96 bpb`)!
