# Final Pure In-Order Dense (`E=1`) HBM3E PHY Pareto + `Y_ft = 99.95%` `FT_BootClamp` Report

**Directive (`%408` → `compression:0.0`):** Complete the locked 100% Pure In-Order Dense (`E=1`, ZERO Multi-Stream MoE) 5-point Pareto feature table at `Y_ft = 99.95%` (`≤1.01×` HBM package failure rate → `f = 1.2%` clamped rows @ `3.0σ`, `f = 4.0%` clamped rows @ `2.5σ`):
- **Part (A):** Unlock `#5 D1_K2_2L` midpoint by scaling Copy SRAM to `6 KB/str` (`256×2×4ng`) and `12 KB/str` (`512×2×4ng`) while keeping `E=1`, `sp65`, `ExactNorm + ShiftRescale`, `<=5.5 KB` ROM.
- **Part (B):** Empirical `FT_BootClamp` fine-tuning (`p_row ≤ 5.5%` + `tile32` + `20%` clean) & **10-seed permanent fault-map evaluation** (bit-exact 29-file `4 KB AC` bypass + `512 B` bypass) at BOTH `f = 1.2%` (`3.0σ`) and `f = 4.0%` (`2.5σ`) — comparing **zero-shot clean** vs **post-`FT_BootClamp`** — across `#1 U0_K2_1L`, `#5 D1` winner, and `#6a D3_Dense_HFV3_1L_d162` (alongside already-measured `#7 D5_Dense_FT`).

- **Runner:** [`train_hbm_phy_7nm_final_pareto_ft.py`](train_hbm_phy_7nm_final_pareto_ft.py) (`legion-wsl` RTX 3080, `--compile`)
- **Results JSON:** [`results/hbm_phy_7nm_final_pareto_ft_results.json`](results/hbm_phy_7nm_final_pareto_ft_results.json)
- **Exported `sp65` Ternary `.npz` Packs (local):** `results/hbm_phy_7nm_final_pareto_ft_npz/`

---

## 1. Part (A) — `#5 D1_K2_2L` Copy SRAM Unlock (`ExactNorm + ShiftRescale`, `E=1`, `sp65`, `5.51 KB` ROM)

Scaling Copy SRAM behind `D1_Dense_K2_2L_ExactNorm` (`96→192→192→2×(48+ncopy)`, `K=2`, `76.8K` params / `38.4K/B`) completely broke the `1.5 KB` front-end ceiling, slashing **`-0.317 bpb` (`-0.329 bpb` post-FT)** and beating `zstd -3` (`4.001`) at `K=2` Pure Dense:

| Model (`D1_Dense_K2_2L_ExactNorm`, `5.51 KB` ROM) | Copy SRAM / str | Hit % | **4 KB AC (byp)** | Ratio | Silesia-12 | **Modern-7** | Orig-10 | 512 B | **256 B** | 128 B |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Prev: `D1_Dense_K2_2L_ExactNorm_1p5KB`* | `1.5 KB` (`128×2×2ng`) | `62.0%` | `4.1685` | `1.92×` | `4.556` | `3.605` | `4.381` | `4.317` | `4.465` | `4.629` |
| **`(A1) D1_K2_2L_Copy6KB_2way4ng`** | **`6.0 KB`** (`256×2×4ng`) | `68.5%` | **`3.9378`** *(raw `3.946`)* | **`2.03×`** | `4.222` | `3.465` | `4.151` | `4.174` | `4.357` | `4.549` |
| **`(A2) D1_K2_2L_Copy12KB_2way4ng`** *(Winner)* | **`12.0 KB`** (`512×2×4ng`) | **`71.5%`** | **`3.8516`** *(raw `3.857`)* | **`2.08×`** | `4.073` | **`3.454`** | `4.045` | **`4.136`** | **`4.324`** | **`4.517`** |
| **`(A2+FT) D1_K2_2L_Copy12KB_2way4ng_FT`** | **`12.0 KB`** (`512×2×4ng`) | **`71.5%`** | **`3.8394`** *(raw `3.845`)* | **`2.08×`** | **`4.054`** | `3.486` | **`3.994`** | `4.137` | `4.325` | `4.519` |

- `6 KB` Copy alone gained **`-0.231 bpb`** (`4.169 → 3.938`, breaking `2.0×` and beating `zstd -3` `4.001`!), with `Silesia-12` dropping `-0.334 bpb` and `Modern-7` dropping `-0.140 bpb` (`3.465`, beating `zstd -19`'s `3.829` by `-0.364 bpb`).
- `12 KB` Copy gained another **`-0.086 bpb`** (`3.938 → 3.852`, and **`3.839` post-FT = `2.08×`**!), with `Silesia-12` down `-0.502 bpb` vs `1.5 KB` (`4.556 → 4.054`).

---

## 2. Part (B) — Empirical `Y_ft = 99.95%` `FT_BootClamp` 10-Seed Fault Evaluation

All fault evaluations use **10 independent permanent silicon chip maps** per operating point (`seeds 1000..1009` @ `f = 1.2%` [`3.0σ`], `seeds 2000..2009` @ `f = 4.0%` [`2.5σ`]), measuring **bit-exact 29-file `4 KB Binary AC` (bypass + 4B hdr, 8 blks/file)** and **`512 B` (bypass + 2B hdr, 32 chunks/file)**.

### A. Clean 16-Block 29-File Bit-Exact Summary (`FT_BootClamp` Improved Clean BPB on All 3 Models!)

| Pareto Model (`E=1` Pure Dense, `sp65`) | Pre-FT Clean 4 KB | **Post-FT Clean 4 KB** | Ratio | Silesia-12 | **Modern-7** | Orig-10 | 512 B | 128 B |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`#1 U0_K2_1L_ExactNorm_1p5KB_FT`** | `4.1934` | **`4.1905`** (`-0.003`) | `1.91×` | `4.461` | `3.726` | `4.420` | `4.346` | `4.682` |
| **`#5 D1_K2_2L_Copy12KB_2way4ng_FT`** | `3.8516` | **`3.8394`** (`-0.012`) | `2.08×` | `4.054` | `3.486` | `3.994` | `4.137` | `4.519` |
| **`#6a D3_Dense_HFV3_1L_d162_sp65_FT`** | `3.1354` | **`3.1235`** (`-0.012`) | `2.56×` | `3.329` | `2.945` | `3.097` | `3.427` | `3.799` |
| *Ref: `#7 D5_Dense_HFV3_1L_d384_FT`* *(prev)* | `2.9450` | **`2.9339`** (`-0.011`) | `2.73×` | `3.081` | `2.838` | `2.882` | `3.219` | `3.600` |

### B. 10-Seed Permanent Fault Degradation: Zero-Shot Clean vs. `FT_BootClamp`

| Model | Mode | **`f = 1.2%` (`3.0σ @ Y=99.95%`) 4 KB AC** (`Δmean ± std` \| `Δmax`) | **`f = 1.2%` 512 B** (`Δmean` \| `Δmax`) | **`f = 4.0%` (`2.5σ @ Y=99.95%`) 4 KB AC** (`Δmean ± std` \| `Δmax`) | **`f = 4.0%` 512 B** (`Δmean` \| `Δmax`) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`#1 U0_K2_1L_ExactNorm_1p5KB`** *(96 rows)* | Zero-Shot | `+0.0029 ± 0.0047` \| `+0.0132` | `+0.0034` \| `+0.0163` | `+0.0082 ± 0.0088` \| `+0.0207` | `+0.0075` \| `+0.0179` |
| **`#1 U0_K2_1L_ExactNorm_1p5KB`** *(96 rows)* | **`FT_BootClamp`** | **`+0.0018 ± 0.0022` \| `+0.0059`** | **`+0.0022` \| `+0.0071`** | **`+0.0068 ± 0.0089` \| `+0.0287`** | **`+0.0061` \| `+0.0250`** |
| **`#5 D1_K2_2L_Copy12KB_2way4ng`** *(384 rows)* | Zero-Shot | `+0.0051 ± 0.0087` \| `+0.0279` | `+0.0050` \| `+0.0258` | `+0.0146 ± 0.0144` \| `+0.0526` | `+0.0155` \| `+0.0580` |
| **`#5 D1_K2_2L_Copy12KB_2way4ng`** *(384 rows)* | **`FT_BootClamp`** | **`+0.0029 ± 0.0036` \| `+0.0103`** | **`+0.0028` \| `+0.0085`** | **`+0.0087 ± 0.0066` \| `+0.0222`** | **`+0.0104` \| `+0.0312`** |
| **`#6a D3_Dense_HFV3_1L_d162`** *(1778 rows)* | Zero-Shot | `+0.0112 ± 0.0096` \| `+0.0380` | `+0.0112` \| `+0.0389` | `+0.0491 ± 0.0156` \| `+0.0745` | `+0.0463` \| `+0.0695` |
| **`#6a D3_Dense_HFV3_1L_d162`** *(1778 rows)* | **`FT_BootClamp`** | **`+0.0062 ± 0.0073` \| `+0.0249`** | **`+0.0057` \| `+0.0238`** | **`+0.0354 ± 0.0105` \| `+0.0565`** | **`+0.0334` \| `+0.0555`** |

*(Actual empirical clamped rows across the 10 Bernoulli seeds: `U0` mean `1.35%` [max `3.12%`] @ `1.2%` and `3.96%` [max `7.29%`] @ `4.0%`; `D1` mean `0.96%` [max `1.82%`] @ `1.2%` and `4.01%` [max `5.47%`] @ `4.0%`; `D3` mean `1.16%` [max `1.63%`] @ `1.2%` and `4.08%` [max `5.06%`] @ `4.0%`. Note: `#7 D5_Dense_FT` previously measured `+0.003` @ `0.62%`, `+0.013` @ `2.27%`, `+0.031` @ `5.0%` rows.)*

---

## 3. Bottom-Line Conclusions for Final Locked Feature Table

1. **`3.0σ` @ `Y_ft = 99.95%` (`f = 1.2%` clamped rows) is essentially FREE in compression ratio across the entire Pure-Dense ladder:**
   - `#1 U0_K2_1L`: **`+0.0018 bpb`** (`Δmax = +0.0059`)
   - `#5 D1_K2_2L_Copy12KB`: **`+0.0029 bpb`** (`Δmax = +0.0103`, `2.7×` better worst-chip tail than zero-shot!)
   - `#6a D3_Dense_HFV3_d162`: **`+0.0062 bpb`** (`Δmax = +0.0249`, `1.8×` tighter than zero-shot!)
   - `#7 D5_Dense_HFV3_d384`: **`~+0.006–0.007 bpb`** (interpolated between measured `+0.003` @ `0.62%` and `+0.013` @ `2.27%`)
2. **Even aggressive `2.5σ` (`f = 4.0%` clamped rows) stays under `+0.009 bpb` on the Lean PHY models (`+0.0068` on `#1 U0`, `+0.0087` on `#5 D1`) and `+0.035 bpb` on recurrent `#6a D3` (`+0.025–0.031` on `#7 D5`).**
3. **Final 5-Point Pure In-Order Dense (`E=1`, ZERO MoE) Clean → `3.0σ` (`Y_ft = 99.95%`) Ladder:**
   - **`#1 U0_K2_1L_ExactNorm_1p5KB_FT`**: `4.191 → 4.192 bpb` (`1.91×`, Modern-7 `3.726`)
   - **`#3 D0_K2_2L_ExactNorm_1p5KB`**: `4.176 bpb` (`1.92×`, Modern-7 `3.694`)
   - **`#5 D1_K2_2L_Copy12KB_2way4ng_FT`** *(or `Copy6KB` `3.938`)*: **`3.839 → 3.842 bpb`** (`2.08×`, Modern-7 `3.486`, beats `zstd -3`!)
   - **`#6a D3_Dense_HFV3_1L_d162_sp65_FT`**: **`3.124 → 3.130 bpb`** (`2.56×`, Modern-7 `2.945`, `48.6%` Chunk32 zeros)
   - **`#7 D5_Dense_HFV3_1L_d384_FT`**: **`2.934 → 2.940 bpb`** (`2.73×`, Modern-7 `2.838`, `66.0%` Chunk32 zeros)
