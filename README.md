# HashFormerV2 — Hardware–Software Co-Design for `O(1)` Neural Compression & Hard-Coded Silicon

**Goal:** Co-design zero-multiplier **`W1.58` Ternary × `A5` (`INT5`)** `O(1)`-per-byte neural compressors (`HashFormerV2`) that beat `zstd -19` (+ 112 KB dicts) on cold 4 KB blocks (`32 KB` SRAM, `1.24 MB` ROM) — and scale the same datapath into a **Two-Tier Hard-Coded Silicon** stack (Tier 1: unrolled `0.45 V` local/speculator; Tier 2: zero-HBM via-mask-ROM frontier chip).

---

## 1. Completed Compression & Schedule Results (Bit-Exact `O(1)` 1-Slot 4 KB AC)
- **8-for-8 `6.7M A5` Specialists (`1.24 MB` ROM, `32 KB` SRAM) beat `zstd -19` + specialist `112 KB` dict on every domain:**
  `sdrbench_fp` **`2.515`** vs `5.402` (`2.15×`) · `loghub` **`0.178`** vs `0.375` (`2.11×`) · `audio_pcm16` **`4.513`** vs `6.328` (`1.40×`) · `highres_img` **`4.213`** vs `5.638` (`1.34×`) · `prose` **`2.550`** vs `3.155` (`1.24×`) · `code` **`2.213`** vs `2.739` (`1.24×`) · `real_bf16_w` **`5.222`** vs `6.387` (`1.22×`, beats `Qwen3-0.6B+LoRA 6.036`) · `elf_x86_64` **`3.597`** vs `4.118` (`1.14×`).
- **Universal `HashFormerV3` Suite (`W1.58` Ternary × `A4` `INT4 [-7,+7]` + `ReLU²` + `SubLN` + `RecThenPar` + `100% Tied Keys` + `LRU DirectByteCopy` + `BigramEmb`, `Soft 60%→Hard 40%` + `Pure L=512`, Bit-Exact `O(1)` 1-Slot 4 KB AC across 29 Real Files × 16 Blks):**
  - **`23M_4L_vb32_A4`** (`4.14 MB` ROM, `145 KB` SRAM, `4L` 8 stages, `97.6%` FFN zeros): **Silesia-12 `2.875`** (`-0.551` vs `zstd_spec 3.426`), **Modern-7 `2.395`** (`1.59×` smaller than `zstd_spec 3.818`!), **Orig-10 `2.474`** (`1.44×` smaller than `3.551`!) → **`avg3 = 2.581`** (`3.10×` universal ratio, **`-0.481 bpb` better** than old `23M` `3.062`; **`128 B` `32×` par `3.216`** beats `zstd -19 @ 4 KB 3.646`!).
  - **`8.5M_IsoArea_A4`** (`1.60 MB` ROM, `81 KB` SRAM, `2L` 4 stages, `97.8%` FFN zeros — iso-area & ~`30%` less energy than `6.7M A5 SwiGLU`): **Silesia-12 `2.949` / Modern-7 `2.678` / Orig-10 `2.586`** (`avg3 = 2.738`, **`512 B` `8×` par `2.972`**!).
  - **`6.7M_V3_A4`** (`1.34 MB` ROM, `81 KB` SRAM, `2L` 4 stages, `97.6%` FFN zeros): **Silesia-12 `2.975` / Modern-7 `2.784` / Orig-10 `2.614`** (`avg3 = 2.791`, `-0.433` on Silesia vs old `6.7M`!).
  - **`2.1M_Zybo_V3_A4`** (`0.38 MB` ROM, `24.5 KB` SRAM, `2L` 4 stages, `96.5%` FFN zeros — 100% on-chip Zybo Z7-20 FPGA BRAM, 0 FFN DSPs!): **Silesia-12 `3.244` / Modern-7 `3.016` / Orig-10 `2.816`** (`avg3 = 3.025` — **beats `zstd_spec` 3-for-3 AND beats our old `11×` larger `23M` `3.062`!!**).
  - **Cross-Track Lock-In & 64 B Cache-Line Track:** On 29 files (`10k` steps, iso-`81 KB` state), `HashFormerV3` beat zero-mult `HW-GatedDeltaNet` by **`-0.138 bpb` on Silesia-12** (`2.986` vs `3.125`), and `A4 + ReLU²` cost only `+0.024 bpb` (`0.86%`) while saving `~35–45%` energy & `~20–25%` die area (`8.5M_IsoArea` more than `2×` over-recovered it!). Ultra-low-latency `2–15 ns` `64 B` cache-line compression (`3.89 bpb = 2.05×` vs `zstd 7.24`) is tracked in `CACHE_COMPRESSION_HANDOFF_BRIEF.md`.
- **BF16 LLM Weight Beat Over 16-Bit Empirical Entropy (`Qwen3-0.6B-Base` 528 MB MLP, zero-map Big-Endian `[B1, B0]`):** Beats exact 16-bit $H_0(B_1, B_0) = \mathbf{5.2848\text{ bpb}}$ even in True Lossless Total MDL — **`HashFormerV2`** (`4K` AC, `188 KB` model) hits **`5.2760` Total MDL** (`5.2586` stream), and **`C_Online_BE12`** (`208 KB` W1.58 → FP32 causal online) hits **`5.2582` Total MDL** (`5.2549` stream, **`-0.0266 bpb` below 16-bit $H_0$**, L27 **`5.2491`**).

## 2. ASIC Macro & OpenROAD Mixed-Macro P&R + `ngspice 42` Headlines (`54/54` runs, `err=0`)
- **Valid `M4` StrongARM Widths (`ngspice 42`):** `k ∈ {2, 3, 4, 6, 8}` pass `0 mV` & `±15 mV` offset across all sparsity corners on both `ASAP7` (`0.7 V`) and `SKY130HD` (`1.8 V`); `k = 12` fails capacitive-divider margin.
- **`ASAP7` (`7 nm`, `0.7 V`, `0` overflow):** Multi-Scale **`D2_MS_CoreM4K4_BlkM4K8`** (0-halo `CLASS CORE M4_K4` + `CLASS BLOCK M4_K8` + `28T` CSA glue) hits **`1.76 fJ/MAC`** (`0.48` macro + `0.14` wire + `1.14` glue — **`10×` vs flat ternary `17.66`**, **`123×` vs `INT5` MAC**, **`209×` vs `INT8` MAC `368.8`**) and **`2.61 µm²/MAC` die area** (`0.80 µm²/MAC` active, `1,020 ps`). Pure-digital **`B2_Core_PreSum2_CSA28T`** hits **`4.01 fJ/MAC`** (`4.4×` vs flat).
- **`SKY130HD` (`130 nm`, `1.8 V`, metal-limited):** 0-halo `CLASS CORE` **`B4_Core_M4Mini_K4`** wins with **`0` overflow**, **`51.5 fJ/MAC`** (`12.4×` vs flat `637.3`, **`296×` vs `INT8` MAC**), `152.0 µm²/MAC` die (large `BLOCK` macros overflow `925..4,347`). Pure-digital **`B2_Core_PreSum2_CSA28T`** hits **`109.1 fJ/MAC`** (`5.8×` vs flat, `0` ovf).
- **Next P&R Lever:** Once `M4` drops to `~0.44–0.48 fJ/MAC`, inter-macro std-cell reduction glue is **`65–73%`** of total energy → custom `28T` CSA accumulator macro + channel clustering (`k=4/8`).

## 3. Hard-Coded Silicon Napkin Math — Full-Reticle (`858 mm²`) & Dual-Reticle (`1,600 mm²`) Ceilings
Anchored to real `7 nm` P&R (`D2`: `2.61 µm²/MAC`, `1.76 fJ/MAC` @ `0.7 V`, `30.6%` route util) + **`HashFormerV3` `A4` (`INT4` / `UINT3 ReLU²`)** + **Locally Async, Globally Sync (`LAGS`) Bit-Serial `A4`** (`4` local self-timed bit-planes on ONE `47T` 1-bit `M4` + `28T` shift-CSA: `4×` fewer wires, native `M4` completion detect, `97.5%` FFN zero-skip!) + modern datacenter TDP (`500–700 W` 1R / `1,000–1,200 W` 2R):

| Hard-Coded Silicon Tier & Node / Assumptions | **1-Reticle (`858 mm²`)** | **2-Reticle (`1,600 mm²`)** | Power / Throughput / Notes |
|---|---:|---:|---|
| **Tier 1a — Bit-Parallel `A5`** (`7 nm` real `D2` P&R, 80% MAC area) | **`~0.25B`** | **`~0.48B`** | `~75–140 W` `D2` (`~170–320 W` digital `B2`) @ `0.45 V, 400 MHz` (`400M tok/s`) |
| **Tier 1b — Bit-Parallel `A4`** (`3 nm`, CSE + `28T` CSA + `65%` sparse) | **`~2.7B–3.3B`** | **`~5B–6B`** | `~450–900 W` @ `0.45 V, 250–350 MHz` *(wire/routing-limited)* |
| **Tier 1c — Bit-Serial `A4` `LAGS`** (`3 nm`, `4` cyc/tok, `65%` sparse) | **`~6B–10B`** | **`~12B–20B`** | `~450–700 W` (1R) / `~900–1,200 W` (2R) @ `0.45 V, 250–400 MHz` tok (`1.0–1.6 GHz` local bit-pulses) |
| **Tier 1d — Bit-Serial `A4` `LAGS` Ceiling** (`2 nm` GAA, `65%` sparse, `~5–7 T`/p) | **`~14B–22B`** | **`~25B–40B`** | **`~500–700 W` (1R) / `~900–1,200 W` (2R) @ `0.45 V, 250–400 MHz` tok** *(or `~80–150 MHz` @ `300 W`)*, 0 ROM |
| **Tier 2 — Via Mask-ROM** (`3 nm`, `30 MB/mm²`, raw `1.6` / sparse `1.0 bpw`) | **`75B` / `120B`** | **`150B` / `240B`** | `500 / 1000 mm²` ROM (`15 / 30 GB`), rolled `INT4`, 0 HBM |
| **Tier 2 — Via Mask-ROM Ceiling** (`2 nm`, `40 MB/mm²`, raw `1.6` / sparse `0.8 bpw`) | **`100B` / `200B`** | **`200B` / `400B`** | **`40 GB` ROM, `65–260 TB/s` local BW**, 0 HBM, `~$1–2M` via respin |

*Best physically consistent expectation on a dual-reticle datacenter package (`2 nm`, `1,000–1,200 W` TDP): **`~25–40B` fully unrolled Bit-Serial `A4` `LAGS`** (`250–400M tok/s` interleaved) paired with **`~200–400B` via-ROM MoE** (Tier 2 frontier, zero HBM).*

## 4. Failed / Superseded Branches (Quantitative `RESULT` at Head of Each Branch's `README.md`)
- `failed/difflogic-dwn-nand-evo` (DiffLogic `5.09–6.46`, NAND2 `4.30`, DWN LUT-6 `3.50–3.95` vs HashFormer `2.74`) · `failed/sparse-sram-and-ema-hash` (Sparse SRAM `+0.256 bpb`; EMA superseded by `1R1W` overwrite) · `failed/weight-compression-vq` (Hoyer/TV + STE VQ `+0.10–0.29 bpb`, collapsed 23M buckets; unconstrained `6.7M` CSE won) · `failed/soft-mode-and-l4096-schedule` (Soft `L=4096` regressed; `HardFromStep1 + L=1024` won `13.6×` faster).

## 5. The Big Open Question & Planned Next Steps
> **Big Open Question — Hardware-Efficient Attention:** Can a multiplier-free, `O(1)`-state hardware attention/memory mechanism (e.g., banked multi-read set-associative Hash SRAM, tiny XNOR sliding window, or low-rank linear/DeltaNet state) match full quadratic softmax attention in `0.6B+` models — closing the remaining ~`2–3×` prose/code gap vs. `Qwen3-0.6B` while staying fully unrollable on hard-coded silicon? *(Under active investigation in `UNROLLED_06B_HANDOFF_BRIEF.md`.)*

1. **Full-Corpus `HashFormerV3` (`W1.58 × A4 + ReLU²`) Retraining Chain (`train_v3_canonical.py`):** Train full universal checkpoints (`2.1M_Zybo_V3_A4`, `6.7M_V3_A4`, `8.5M_V3_A4_IsoArea`, and `23M_4L_V3_A4`) on `21.9 GB` with `Soft 60%→Hard 40%` + `Pure L=512`, then apply our finalized Epoch 3 HW-aware & Gray4/SEU fault-tolerant pass (`HW_AWARE_TRAINING_HANDOFF_BRIEF.md`).
2. **Finalize Epoch 3 Hardware-Aware & Fault-Tolerant Training Flow (`HW_AWARE_TRAINING_HANDOFF_BRIEF.md`):** Complete `A5` bit-flip min + static variance (`±10–20%` gain, stuck-at-trit faults) + dynamic `0.45 V`/SEU bit-flips (`TC5`/`Gray5` + `16`-bit Hash SRAM) locally before exporting to other tracks.
3. **Parallel Tracks & Paper:** Finish Weight-Structure MI study (`W1.58`, `FP8`, `BF16` — `WEIGHT_STRUCTURE_HANDOFF_BRIEF.md`), Zybo Z7-20 RTL (`FPGA_HANDOFF_BRIEF.md`), Ultra-Low-Latency `64 B` / `128 B` Neural Cache-Line Compression (`CACHE_COMPRESSION_HANDOFF_BRIEF.md`), and assemble *"I.I.D. Assumptions Considered Harmful"*.
