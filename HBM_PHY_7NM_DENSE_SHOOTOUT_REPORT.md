# Pure In-Order Dense (`E=1`, ZERO MoE) Real-7nm HBM3E PHY Shootout + `D5_Dense_FT` Report

**From:** `compression:0.0` (`%6`) → `%408`  
**Data Files:**
- [results/hbm_phy_7nm_dense_shootout_results.json](file:///home/matt/compression/results/hbm_phy_7nm_dense_shootout_results.json) (4 Pure-Dense `E=1` `sp65` `ShiftOnly` PHY arms, 29 real files, 4 KB Binary AC + `512B/256B/128B` sub-blocks, + 4 `.pt` ckpts in `results/hbm_phy_7nm_dense_ckpts/` and 4 real `sp65` `.npz` weight packs in `results/hbm_phy_7nm_dense_npz/`)
- [results/ft_bootclamp_legion.json](file:///home/matt/compression/results/ft_bootclamp_legion.json) (Completed `D5_Dense_HFV3_1L_d384_FT_BootClamp` sub-`1 nJ/B` variation-tolerant Dense compressor + `.pt` & `_sp65.npz` in `results/hbm_moe_v6_ft/`)

---

## 1. Pure In-Order Dense (`E=1`) HBM3E PHY 7nm Shootout (`sp65` + `ShiftOnly` + Nibble Head)

All 4 arms trained identically on `1000 MB` of `_corpus_v2_real_2.5gb.bin` (`c32_lambda=0.0` — we verified `c32_lambda=0.015` hurt single-layer `96/128` hidden width by `+0.18–0.20 bpb` for `<1%` Chunk32 zeros), with `U1_K2` using an exact strictly-causal **2-byte-wide 4-Way LRU DirectByteCopy SRAM** (`exact_byte_copy_nway_k2`, returning `(b_{2t}, b_{2t+1})` from ONE single 16-bit SRAM read!).

| Arm (`E=1`, `sp65`, `ShiftOnly`) | `K` (`B/pass`) | Active / Byte (`Total`) | 4 KB AC `avg3` (`+byp`) | 4 KB Ratio | `Silesia-12` | `Modern-7` | `Orig-10` | `512B` | **`256B` (`Ratio`)** | `128B` | `act_z` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`U0_Dense_K1_ShiftOnly`** (`48×96→96×64`) | `1` | `10,752` (`10.8K`) | **`3.8156` (`3.8096`)** | **`2.10×`** | **`3.925`** | `3.634` | **`3.888`** | **`4.124`** | **`4.318` (`1.85×`)** | **`4.514`** | `84.9%` |
| **`U1_Dense_K1_ShiftOnly`** (`64×128→128×64`) | `1` | `16,384` (`16.4K`) | `3.8478` (`3.8412`) | `2.08×` | `3.939` | `3.691` | `3.914` | `4.147` | `4.333` (`1.85×`) | `4.517` | `84.5%` |
| **`U1_Dense_K2_Indep_ShiftOnly`** (`64×128 + 2×64`) | **`2`** | `12,288` (`24.6K`) | **`3.9000` (`3.8911`)** | **`2.06×`** | `4.090` | **`3.535` (`2.26×`)** | `4.074` | `4.213` | **`4.408` (`1.82×`)** | `4.608` | `81.2%` |
| **`U1_Dense_K2_CondBias_ShiftOnly`** (`+b0→b1 LUT`) | **`2`** | `12,352` (`24.7K`) | `3.9349` (`3.9209`) | `2.04×` | `4.161` | `3.658` | `3.986` | `4.227` | `4.408` (`1.81×`) | `4.589` | `80.3%` |

### `Modern-7` Per-Dataset Breakdown (4 KB AC `bpb` — Real Binary / Scientific HBM Workloads)

| Arm | `audio_pcm16` | `elf_arm64` | `elf_riscv64` | `elf_x86_64` | `highres_img` | `loghub` | `sdrbench_fp` | **`Modern-7` Mean** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `U0_Dense_K1_ShiftOnly` | `5.64` | `3.27` | `2.18` | `4.52` | `5.57` | **`0.57`** | `3.69` | `3.634` (`2.20×`) |
| `U1_Dense_K1_ShiftOnly` | `5.74` | `3.31` | `2.12` | `4.51` | **`5.48`** | **`0.57`** | `4.11` | `3.691` (`2.17×`) |
| **`U1_Dense_K2_Indep_ShiftOnly`** | **`5.48`** | **`2.99`** | `2.16` | **`4.47`** | **`5.48`** | `0.62` | **`3.56`** | **`3.535` (`2.26×`)** |
| `U1_Dense_K2_CondBias_ShiftOnly` | `5.54` | `3.03` | **`2.08`** | `4.51` | `5.69` | `0.58` | `4.18` | `3.658` (`2.19×`) |

### Key Conclusions for Real-7nm HBM3E PHY Architecture
1. **BOTH Pure In-Order Dense Winners Clear `>2.06×` (4 KB) / `1.82×–1.85×` (256 B) with ZERO MoE Overhead:**
   - **`U0_Dense_K1_ShiftOnly` (`48×96 → 96×64`, `10.8K` total params):** Best overall 29-file compression (**`3.810 bpb` / `2.10×` @ 4 KB**, **`4.318 bpb` / `1.85×` @ 256 B**) and smallest single-lane weight footprint (`10.8K` ternary params!).
   - **`U1_Dense_K2_Indep_ShiftOnly` (`64×128 + 2×64` heads, `2B/pass`):** **2× throughput per lane** (cuts PHY lane count in HALF with ZERO serial dependency between `b_{2t}` and `b_{2t+1}`!) at ONLY **`+0.050 bpb`** vs `U1_Dense_K1` (`3.891` vs `3.841`, **`2.06×` @ 4 KB**, **`1.82×` @ 256 B**), AND **BEATS BOTH `K=1` baselines on `Modern-7` (`3.535 bpb` / `2.26×` vs `3.634`/`3.691`)** thanks to the 2-byte-wide LRU copy SRAM aligning with 16-bit/32-bit binary & FP structures!
2. **`CondBias` LUT Not Needed for `K=2`:** Although `CondBias` lowered training `ema` by `-0.125 bpb` (`4.226` vs `4.351`) and improved `Orig-10` (`3.986` vs `4.074`), it slightly overfit held-out `Silesia`/`Modern-7` (`3.921` vs `3.891`). Pure **`U1_Dense_K2_Indep`** is strictly simpler (zero inter-byte serial path!) and wins on `Modern-7` & overall 29-file mean!
3. *(Optimization note: on `ShiftOnly` tiny 1-layer networks, `lr=3.5e-3` caused minor `2^k` `ShiftNorm` gain oscillation after step 3k; a gentler `lr=1.5e-3` or exact RMSNorm on `d_in=48/64` could squeeze another `-0.08 to -0.15 bpb` if desired!)*

---

## 2. Preserved `v6-ECO` `FT_BootClamp` Sub-`1 nJ/B` Dense Result (`D5_Dense_HFV3_1L_d384_FT_BootClamp`)

Finished cleanly on `legion-wsl` before stopping MoE training (`results/ft_bootclamp_legion.json`):
- **Clean 4 KB AC:** **`2.9339 bpb` (`2.73×`)** *(beats clean un-clamped `D5` `2.9450` by `-0.011 bpb`!)*
- **`v6-ECO` 7 nm Signoff:** `4.8σ @ 0.40 V = 1138.1 pJ/B` → **`2.0σ` MEP (`0.38 V`) = `967.9 pJ/B`** (**sub-`1 nJ/B` Dense @ 7 nm!** `48.40 pJ/b @ 3 nm`, `1.70 mm²`)
- **Permanent 5-Chip Fault Grid (`29 files`):**
  - `clean_0pct`: `2.8502`
  - `2.5σ (0.62% rows)`: **`2.8536 ± 0.0013`** (`Δ = +0.0034 bpb`, worst `2.8560`)
  - **`2.0σ (2.27% rows)`**: **`2.8628 ± 0.0055`** (`Δ = +0.0126 bpb`, worst `2.8706` — **well below `< 2.96` target!**)
  - `5.0% rows (0.20 V SLVT)`: **`2.8809 ± 0.0078`** (`Δ = +0.0307 bpb`, worst `2.8954`)
  - `tile32 = 2` (`1.75%` rows): **`2.8624 ± 0.0048`** (`Δ = +0.0122 bpb`)
  - `tile32 = 4` (`3.50%` rows): **`2.8794 ± 0.0123`** (`Δ = +0.0292 bpb`)
