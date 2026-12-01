# HashFormerV2 — Hardware–Software Co-Design for `O(1)` Neural Compression & Hard-Coded Silicon

**Goal:** Co-design zero-multiplier **`W1.58` Ternary × `A5` (`INT5`)** `O(1)`-per-byte neural compressors (`HashFormerV2`) that beat `zstd -19` (+ 112 KB dicts) on cold 4 KB blocks (`32 KB` SRAM, `1.24 MB` ROM) — and scale the same datapath into a **Two-Tier Hard-Coded Silicon** stack (Tier 1: unrolled `0.45 V` local/speculator; Tier 2: zero-HBM via-mask-ROM frontier chip).

---

## 1. Completed Compression & Schedule Results (Bit-Exact `O(1)` 1-Slot 4 KB AC)
- **8-for-8 `6.7M A5` Specialists (`1.24 MB` ROM, `32 KB` SRAM) beat `zstd -19` + specialist `112 KB` dict on every domain:**
  `sdrbench_fp` **`2.515`** vs `5.402` (`2.15×`) · `loghub` **`0.178`** vs `0.375` (`2.11×`) · `audio_pcm16` **`4.513`** vs `6.328` (`1.40×`) · `highres_img` **`4.213`** vs `5.638` (`1.34×`) · `prose` **`2.550`** vs `3.155` (`1.24×`) · `code` **`2.213`** vs `2.739` (`1.24×`) · `real_bf16_w` **`5.222`** vs `6.387` (`1.22×`, beats `Qwen3-0.6B+LoRA 6.036`) · `elf_x86_64` **`3.597`** vs `4.118` (`1.14×`).
- **Universal `6.7M_2L_SubLN` (`1.25 MB` ROM, `32 KB` SRAM, `2` parallel stages, `HardFromStep1 + L=1024`) beats `zstd -19` + specialist dicts on ALL 3 suites — AND beats our `3.4×` larger `23M` (`8L`) model on Modern-7 & Orig-10:** **Silesia-12 `3.408`** vs `zstd_spec 3.426` (`-0.018`), **Modern-7 `2.811`** vs `3.818` (**`-1.007`**, `1.36×` smaller!), **Orig-10 `2.808`** vs `3.551` (**`-0.743`**, `1.26×` smaller!). Adding BitNet b1.58 `SubLN` cured `SwiGLU` `A5` outlier collapse and cut training EMA `-1.07 bpb`.
- **Universal `23M A5` (`4.31 MB` ROM, `96 KB` SRAM, `8L` no SubLN) & `2.1M_Zybo` (`0.38 MB` ROM, `16 KB` SRAM, zero-DDR3 FPGA):** `23M` Ep2 Clean hit **Silesia-12 `3.382` / Modern-7 `2.930` / Orig-10 `2.876`** (3-for-3 vs `zstd_spec`); tiny `2.1M_Zybo` hit **`3.827 / 3.183 / 3.170`** (beating `zstd_spec` by `-0.636` on Modern-7 and `-0.382` on Orig-10!).
- **BF16 LLM Weight Beat Over 16-Bit Empirical Entropy (`Qwen3-0.6B-Base` 528 MB MLP, zero-map Big-Endian `[B1, B0]`):** Beats exact 16-bit $H_0(B_1, B_0) = \mathbf{5.2848\text{ bpb}}$ even in True Lossless Total MDL — **`HashFormerV2`** (`4K` AC, `188 KB` model) hits **`5.2760` Total MDL** (`5.2586` stream), and **`C_Online_BE12`** (`208 KB` W1.58 → FP32 causal online) hits **`5.2582` Total MDL** (`5.2549` stream, **`-0.0266 bpb` below 16-bit $H_0$**, L27 **`5.2491`**).
- **Architecture, Context, & SRAM Wins (`1L_RecThenPar_SubLN` — New Base Architecture):**
  - **`1L_RecThenPar_SubLN`** (`Stage 1: Conv+MinGRU → Stage 2: HashAttn || FFN`, `d=744, 1L, 32H, d_ff=1632`): identical `5`-hop (`2`-stage) critical path to `2L_wide_parallel`, ~`30%` less recurrent state, `+60%` active hash buckets (`360.4/512`), and **`-0.045 bpb` better** (`2.449` vs `2.494`) at `22%` faster training!
  - **`SubLN` (`RMSNorm` before `w3` & `rec_out`):** Mandatory for `W1.58 × A5` stability; gives **`-0.061 bpb`** on `2.1M_Zybo` (`4 KB`) and **`-0.077 bpb`** at `256 B`.
  - **Context `L` & Intra-4 KB Parallelism:** **`L=512`** beats `L=1024` across ALL 4 test sizes (`4KB/1KB/512B/256B`) at `1.47×` faster training (`L=256` gains `-0.035` on `256 B`). Splitting a 4 KB block into **`2 × 2048 B`** parallel sub-blocks costs only **`+0.022 bpb`** across 29 files (already saturates a 2-stage pipeline on a single 4 KB block!).
  - **Iso-SRAM `val_bits` vs. `S`:** Wider values beat deeper tables at equal SRAM — `S=512, vb=32` (`64 KB`, `2.741`) beat `S=1024, vb=16` (`64 KB`, `2.762`) by `-0.020 bpb`; `S=256, vb=16` (`16 KB`, `2.802`) beat `S=512, vb=8` (`16 KB`, `2.813`).
  - **Other Locked-In Wins:** **`V=1,024` HW-BPE** (`1.90×` speedup, `+0.030 bpb`); **100% `HardFromStep1`** (`2.499` vs `2.508`, `21%` faster); exact `B=8` CSE (`1.631M` adders/B, `2.73×`); mild `A5` flip loss (`λ=0.05` improves both `bpb` and Gray flips).

## 2. ASIC Macro & OpenROAD Mixed-Macro P&R + `ngspice 42` Headlines (`54/54` runs, `err=0`)
- **Valid `M4` StrongARM Widths (`ngspice 42`):** `k ∈ {2, 3, 4, 6, 8}` pass `0 mV` & `±15 mV` offset across all sparsity corners on both `ASAP7` (`0.7 V`) and `SKY130HD` (`1.8 V`); `k = 12` fails capacitive-divider margin.
- **`ASAP7` (`7 nm`, `0.7 V`, `0` overflow):** Multi-Scale **`D2_MS_CoreM4K4_BlkM4K8`** (0-halo `CLASS CORE M4_K4` + `CLASS BLOCK M4_K8` + `28T` CSA glue) hits **`1.76 fJ/MAC`** (`0.48` macro + `0.14` wire + `1.14` glue — **`10×` vs flat ternary `17.66`**, **`123×` vs `INT5` MAC**, **`209×` vs `INT8` MAC `368.8`**) and **`2.61 µm²/MAC` die area** (`0.80 µm²/MAC` active, `1,020 ps`). Pure-digital **`B2_Core_PreSum2_CSA28T`** hits **`4.01 fJ/MAC`** (`4.4×` vs flat).
- **`SKY130HD` (`130 nm`, `1.8 V`, metal-limited):** 0-halo `CLASS CORE` **`B4_Core_M4Mini_K4`** wins with **`0` overflow**, **`51.5 fJ/MAC`** (`12.4×` vs flat `637.3`, **`296×` vs `INT8` MAC**), `152.0 µm²/MAC` die (large `BLOCK` macros overflow `925..4,347`). Pure-digital **`B2_Core_PreSum2_CSA28T`** hits **`109.1 fJ/MAC`** (`5.8×` vs flat, `0` ovf).
- **Next P&R Lever:** Once `M4` drops to `~0.44–0.48 fJ/MAC`, inter-macro std-cell reduction glue is **`65–73%`** of total energy → custom `28T` CSA accumulator macro + channel clustering (`k=4/8`).

## 3. Hard-Coded Silicon Napkin Math — Full-Reticle (`858 mm²`) & 2-Reticle (`1,600 mm²`) Ceilings
Anchored to real `7 nm` P&R (`D2`: `2.61 µm²/MAC`, `1.76 fJ/MAC`) + near-threshold `0.45 V` (`~2.4–2.8×` lower $V^2$ energy) + `A5` sparsity/bit-flip min:

| Hard-Coded Silicon Tier & Node / Assumptions | **1-Reticle (`858 mm²`)** | **2-Reticle (`1,600 mm²`)** | Power / Throughput / Notes |
|---|---:|---:|---|
| **Tier 1 — Unrolled CSE** (`7 nm` real `D2` P&R, 30% sparsity) | **`~0.33B`** | **`~0.61B`** | `~95–175 W` @ `0.45 V, 400 MHz` (`400M tok/s`) |
| **Tier 1 — Unrolled CSE** (`3 nm` conservative, custom macros) | **`~5B`** | **`~10B`** | `~200–350 W` @ `0.45 V, 350–450 MHz` (`~400M tok/s`) |
| **Tier 1 — Unrolled CSE Ceiling** (`2 nm`, 65% sparsity, `~4.2T`/p) | **`~16B–32B`** | **`~30B–60B`** | **`~200–350 W` @ `0.45 V, 250 MHz`** (`~250M tok/s`, 0 ROM) |
| **Tier 2 — Via Mask-ROM** (`3 nm`, `~30 MB/mm²`, `1.0 bpw`) | **`~100B–140B`** | **`~200B–280B`** | `500 / 1000 mm²` ROM (`15 / 30 GB`), rolled `INT5`, 0 HBM |
| **Tier 2 — Via Mask-ROM Ceiling** (`2 nm`, `~50 MB/mm²`, `0.7–1.0 bpw`) | **`~200B–285B`** | **`~300B–570B`** | **`50 GB` ROM, `65–260 TB/s` local BW**, 0 HBM, `~$1–2M` via respin |

*Best reasonable expectation on 2 reticles (`2 nm`): **`~30–60B` fully unrolled** (Tier 1 speculator/local) paired with **`~300–570B` via-ROM MoE** (Tier 2 frontier, zero HBM).*

## 4. Failed / Superseded Branches (Quantitative `RESULT` at Head of Each Branch's `README.md`)
- `failed/difflogic-dwn-nand-evo` (DiffLogic `5.09–6.46`, NAND2 `4.30`, DWN LUT-6 `3.50–3.95` vs HashFormer `2.74`) · `failed/sparse-sram-and-ema-hash` (Sparse SRAM `+0.256 bpb`; EMA superseded by `1R1W` overwrite) · `failed/weight-compression-vq` (Hoyer/TV + STE VQ `+0.10–0.29 bpb`, collapsed 23M buckets; unconstrained `6.7M` CSE won) · `failed/soft-mode-and-l4096-schedule` (Soft `L=4096` regressed; `HardFromStep1 + L=1024` won `13.6×` faster).

## 5. The Big Open Question & Planned Next Steps
> **Big Open Question — Hardware-Efficient Attention:** Can a multiplier-free, `O(1)`-state hardware attention/memory mechanism (e.g., banked multi-read set-associative Hash SRAM, tiny XNOR sliding window, or low-rank linear/DeltaNet state) match full quadratic softmax attention in `0.6B+` models — closing the remaining ~`2–3×` prose/code gap vs. `Qwen3-0.6B` while staying fully unrollable on hard-coded silicon? *(Under active investigation in `UNROLLED_06B_HANDOFF_BRIEF.md`.)*

1. **Finalize Architecture, Attention, & `L`/`S`/Block-Size Targeting (BEFORE Full-Corpus Retraining):** Complete hardware-native attention (`UNROLLED_06B_HANDOFF_BRIEF.md`), finalize `1L_RecThenPar_SubLN` architectural upgrades (exact-n-gram byte-copy shortcut, `ReLU²` FFN, `out_proj` `SubLN`, `Multi-L` vs `L=512`, `S`/`val_bits`), and lock in the block-size targeting plan before retraining the full-corpus `2.1M_Zybo`, `6.7M`, and `23M` headline models.
2. **Finalize Epoch 3 Hardware-Aware & Fault-Tolerant Training Flow (`HW_AWARE_TRAINING_HANDOFF_BRIEF.md`):** Complete `A5` bit-flip min + static variance (`±10–20%` gain, stuck-at-trit faults) + dynamic `0.45 V`/SEU bit-flips (`TC5`/`Gray5` + `16`-bit Hash SRAM) locally before exporting to other tracks.
3. **Parallel Tracks & Paper:** Finish Weight-Structure MI study (`W1.58`, `FP8`, `BF16` — `WEIGHT_STRUCTURE_HANDOFF_BRIEF.md`), Zybo Z7-20 RTL (`FPGA_HANDOFF_BRIEF.md`), Ultra-Low-Latency `64 B` / `128 B` Neural Cache-Line Compression (`CACHE_COMPRESSION_HANDOFF_BRIEF.md`), and assemble *"I.I.D. Assumptions Considered Harmful"*.
