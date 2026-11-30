> **BRANCH RESULT — FAILED / SUPERSEDED (`failed/soft-mode-and-l4096-schedule`)**
>
> **Outcome:** Soft-mode (`hs=0`) pre-training and `L=4096` tail training are both unnecessary / inferior to **100% `HardFromStep1` (`hs=1`) + `L=1024`**.
> - **23M Epoch 1 soft-mode (`hs=0`) `L=4096` tail:** regressed exact 1-Slot eval (`3.402 → 3.446` Silesia, `3.165 → 3.251` Modern-7, buckets `303 → 268`) because soft softmax blends ~8 bucket collisions over 4 KB that do not exist in 1-Slot hardware.
> - **Controlled 2×2 Ablation on GB10 (`6.7M_2L` parallel, exact 1-Slot 4 KB):**
>   - **`HardFromStep1`** beat `SoftToHard` on **all 4 domains** (`2.5149` vs `2.5219` at step 1200; **`2.4985`** vs `2.5080` after `+100 L=1024`) while running **21% faster** (`673s` vs `852s`).
>   - **`+100 L=4096` (`hs=1`)** was **`13.6×` slower** (`818s` vs `60s`) and **worse on 3 of 4 domains** (`code +0.018`, `prose +0.013`, `highres_img +0.007`), helping only `sqlite` (`-0.052`). Canonical recipe switched to `HardFromStep1` + `L=1024` (`l4096_steps=0`).

---

# HashFormerV2 — Hardware–Software Co-Design for `O(1)` Neural Compression & Hard-Coded Silicon

**Goal:** Co-design zero-multiplier **`W1.58` Ternary × `A5` (`INT5`)** `O(1)`-per-byte neural compressors (`HashFormerV2`) that beat `zstd -19` (+ 112 KB dicts) on cold 4 KB blocks (`32 KB` SRAM, `1.24 MB` ROM) — and scale the same datapath into a **Two-Tier Hard-Coded Silicon** stack (Tier 1: unrolled `0.45 V` local/speculator; Tier 2: zero-HBM via-mask-ROM frontier chip).

---

## 1. Completed Compression & Schedule Results (Bit-Exact `O(1)` 1-Slot 4 KB AC)
- **8-for-8 `6.7M A5` Specialists (`1.24 MB` ROM, `32 KB` SRAM) beat `zstd -19` + specialist `112 KB` dict on every domain:**
  `sdrbench_fp` **`2.515`** vs `5.402` (`2.15×`) · `loghub` **`0.178`** vs `0.375` (`2.11×`) · `audio_pcm16` **`4.513`** vs `6.328` (`1.40×`) · `highres_img` **`4.213`** vs `5.638` (`1.34×`) · `prose` **`2.550`** vs `3.155` (`1.24×`) · `code` **`2.213`** vs `2.739` (`1.24×`) · `real_bf16_w` **`5.222`** vs `6.387` (`1.22×`, beats `Qwen3-0.6B+LoRA 6.036`) · `elf_x86_64` **`3.597`** vs `4.118` (`1.14×`).
- **Universal `23M A5` (`4.31 MB` ROM, `96 KB` SRAM, 21.9 GB real corpus):** Epoch 1 hit **Modern-7 `3.096`** vs `zstd_spec 3.818` (`-0.722`), **Orig-10 `3.012`** vs `3.551` (`-0.540`), **Silesia-12 `3.470`** vs `3.426`. Clean Ep2 (`hs=1`) is past 26.5k/32.8k on 3080 Ti (`3.409 / 3.127 / 2.747` on 8-blk check).
- **BF16 LLM Weight Beat Over 16-Bit Empirical Entropy (`Qwen3-0.6B-Base` 528 MB MLP, zero-map Big-Endian `[B1, B0]`):** Beats exact 16-bit $H_0(B_1, B_0) = \mathbf{5.2848\text{ bpb}}$ even in True Lossless Total MDL — **`HashFormerV2`** (`4K` AC, `188 KB` model) hits **`5.2760` Total MDL** (`5.2586` stream), and **`C_Online_BE12`** (`208 KB` W1.58 → FP32 causal online) hits **`5.2582` Total MDL** (`5.2549` stream, **`-0.0266 bpb` below 16-bit $H_0$**, L27 **`5.2491`**).
- **Architecture & Training Wins:** **`2L_wide_parallel`** cuts serial decode stages **`6×`** (`12 → 2`) for `+0.025 bpb`; **`V=1,024` HW-BPE** gives **`1.90×`** speedup for `+0.030 bpb`; **100% `HardFromStep1` + `L=1024`** beats `Soft→Hard` on all 4 domains (`2.499` vs `2.508`, `21%` faster) and beats `L=4096` on 3/4 domains (`13.6×` faster); exact `B=8` CSE cuts `6.7M` to **`1.631M` adders/B** (`2.73×`); mild `A5` flip loss (`λ=0.05`) improves both bpb (`2.757 → 2.744`) and Gray flips (`0.718 → 0.708`).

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

1. **Finish 3080 Ti Chain:** Complete `23M` Ep2 Clean + Universal `6.7M_2L` (`HardFromStep1`, `L=1024`) for the 4-way master table.
2. **Finalize Epoch 3 Hardware-Aware & Fault-Tolerant Training Flow (local first):** Co-train `A5` bit-flip min + static variance (macro gain mismatch, stuck-at-trit faults) + dynamic near-threshold (`0.45 V`) / radiation SEU bit-flips (`A5` + `16`-bit Hash SRAM) across a static/BER sweep before exporting to other tracks.
3. **Parallel Tracks & Paper:** Answer the hardware-attention question (`0.6B` unrollable attention), train real `2.1M_Zybo` weights for Zybo Z7-20 FPGA (`720`-lane zero-DDR3 RTL, `121/140` BRAM36), and assemble *"I.I.D. Assumptions Considered Harmful"*.
