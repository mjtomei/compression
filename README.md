# Inline Neural Memory Compression for HBM (`HashFormerV3`)

> **Main Reviewed Writing (Start Here):**
> - **Full Monograph (HTML):** [**`reports/claude/dist/index.html`**](reports/claude/dist/index.html) — *Inline Neural Memory Compression for HBM* (our primary reviewed technical report covering ML/codec design, 7 nm ASAP7 circuits & custom cells, microarchitecture, full-system CPU/GPU/CXL architecture evaluation, methodology, and physical signoff).
> - **Interactive Architecture & Silicon Explorer (HTML):** [**`reports/claude/dist/explorer.html`**](reports/claude/dist/explorer.html) — *HBM Codec Explorer*.
> - **Open Items & Signoff Audit:** [`reports/claude/WEAKNESSES.md`](reports/claude/WEAKNESSES.md) · **Source & Builder:** [`reports/claude/build.py`](reports/claude/build.py) (`reports/claude/src/`) · **Third-Party Licenses:** [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md).
>
> *Tip:* GitHub does not render standalone HTML files directly in the blob viewer—clone the repo and open `reports/claude/dist/index.html` (or serve via `python3 -m http.server --directory reports/claude/dist`) in a browser.

---

## Earlier Research Notes — HashFormerV3 Hardware–Software Co-Design & Hard-Coded Silicon

**Goal:** Co-design zero-multiplier **`W1.58` Ternary × `A4` (`INT4`, `[-7,+7]`) + `ReLU²`** `O(1)`-per-byte neural compressors (`HashFormerV3`) that beat `zstd -19` (+ 112 KB dicts) on cold 4 KB blocks (`24.5–145 KB` SRAM, `0.38–4.14 MB` ROM) — and scale the same datapath into a **Unified Parameterized `E`-Weight Hard-Coded Silicon** stack (`E = 1` min-energy unrolled local/HBM engine; `E = 4–16` shared-compressor muxed dense/MoE dual-reticle & 300 mm waferscale LLM, superseding the separate Tier 2 Via Mask-ROM design).

---

## 1. Completed Compression & Schedule Results (Bit-Exact `O(1)` 1-Slot 4 KB AC)
- **8-for-8 `6.7M_V3_A4` Specialists (`1.34 MB` ROM, `81 KB` SRAM, `94.5–97.3%` FFN `A4==0`) beat `zstd -19` + specialist `112 KB` dict (and old `6.7M A5`) on every domain:**
  `sdrbench_fp` **`1.761`** vs `5.402` (**`3.07×`**) · `loghub` **`0.165`** vs `0.375` (**`2.28×`**) · `code` **`1.805`** vs `2.739` (**`1.52×`**) · `audio_pcm16` **`4.396`** vs `6.328` (**`1.44×`**) · `highres_img` **`3.938`** vs `5.638` (**`1.43×`**) · `prose` **`2.288`** vs `3.155` (**`1.38×`**) · `real_bf16_w` **`5.221`** vs `6.387` (**`1.22×`**, beats `Qwen3-0.6B+LoRA 6.036`) · `elf_x86_64` **`3.531`** vs `4.118` (**`1.17×`**).
- **Universal `HashFormerV3` Suite (`W1.58 × A4` `INT4 [-7,+7]` + `ReLU²` + `SubLN` + `RecThenPar` + `100%` Tied Keys + `LRU DirectByteCopy` + `BigramEmb`, `Soft 60%→Hard 40%` + `Pure L=512`, Bit-Exact `O(1)` 1-Slot 4 KB AC across 29 Real Files × 16 Blks):**

  | Universal Model / Baseline | ROM | SRAM | Silesia-12 | Modern-7 | Orig-10 | **Avg-3 (Ratio)** | `128 B` (`32×` par) | FFN `A4==0` |
  |---|---:|---:|---:|---:|---:|---:|---:|---:|
  | **`23M_4L_vb32_A4`** (`4L`, 8 stages) | `4.14 MB` | `145 KB` | **`2.875`** | **`2.395`** | **`2.474`** | **`2.581` (`3.10×`)** | **`3.216`** | `97.6%` |
  | **`6.7M_V3_A4`** (`2L`, 4 stages) | `1.34 MB` | `81 KB` | **`2.975`** | **`2.784`** | **`2.614`** | **`2.791` (`2.87×`)** | `3.397` | `97.6%` |
  | **`2.1M_Zybo_V3_A4`** (`2L`, Zybo BRAM, 0 DSPs) | `0.38 MB` | `24.5 KB` | **`3.244`** | **`3.016`** | **`2.816`** | **`3.025` (`2.64×`)** | `3.583` | `96.5%` |
  | `zstd -19` + `112 KB` specialist dict | `112 KB/dom` | — | `3.426` | `3.818` | `3.551` | `3.599` (`2.22×`) | — | — |
  | `zstd -19` (cold 4 KB, no dict) | — | — | `3.538` | `3.822` | `3.877` | `3.746` (`2.14×`) | — | — |

  Even at `128 B` (`32×` parallel), `23M_4L_vb32_A4` (`3.216`) and `6.7M_V3_A4` (`3.397`) beat `zstd -19` + specialist dict at full `4 KB` (`3.599`). On 29 files (`10k` steps, iso-`81 KB` state), `HashFormerV3` beat zero-mult `HW-GatedDeltaNet` by **`-0.138 bpb` on Silesia-12** (`2.986` vs `3.125`), and `A4 + ReLU²` cost only `+0.024 bpb` (`0.86%`) while saving `~35–45%` energy & `~20–25%` die area. Ultra-low-latency `64 B` cache-line compression (`Nano4C-8P`: `2.05–2.21×`, beating `HyComp-CPack-SC2 2.044×`) is tracked in `CACHE_COMPRESSION_HANDOFF_BRIEF.md`.
- **BF16 LLM Weight Beat Over 16-Bit Empirical Entropy (`Qwen3-0.6B-Base` 528 MB MLP, zero-map Big-Endian `[B1, B0]`):** Beats exact 16-bit $H_0(B_1, B_0) = \mathbf{5.2848\text{ bpb}}$ even in True Lossless Total MDL — **`HashFormerV2`** (`4K` AC, `188 KB` model) hits **`5.2760` Total MDL** (`5.2586` stream), and **`C_Online_BE12`** (`208 KB` W1.58 → FP32 causal online) hits **`5.2582` Total MDL** (`5.2549` stream, **`-0.0266 bpb` below 16-bit $H_0$**, L27 **`5.2491`**).

## 2. ASIC Macro & OpenROAD Mixed-Macro P&R + `ngspice 42` Headlines (`100%` Bit-Exact `err = 0`)
- **Valid `M4` StrongARM & `LAGS` Dual-Rail Completion (`ngspice 42`, `0.70 V` & `0.45 V LVT`):** `k ∈ {2, 3, 4, 6, 8}` pass `0 mV` & `±15 mV` offset across all sparsity corners on `ASAP7` (`0.70 V` & `0.45 V` RVT/LVT/SLVT) and `SKY130HD` (`1.80 V`); `k = 12` fails capacitive-divider margin. Self-timed `28T` Shift-CSA (`0.51 fJ @ 0.45 V LVT`), `8b` Self-Timed CCA (`1.7×` speedup), and `vb=32` SRAM replica all pass at `0.45 V`.
- **Bit-Parallel `A5` vs `LAGS` Bit-Serial `A4` (`44/44` OpenROAD runs, `err = 0`, `0` overflow):**
  - *Bit-Parallel `A5` (`D2`):* `2.61 µm²/MAC` die, `1.76 fJ/MAC` (`ASAP7 0.7 V`); `SKY130HD` `B4` `152.0 µm²/MAC`, `51.5 fJ/MAC` (`BLOCK` macros overflowed `528–4,347`).
  - ***`LAGS` Bit-Serial `A4` (`L2_Blk_K8`, `18` pins vs `96`):** Cuts `ASAP7` die **`2.5×` → `0.871 µm²/MAC`** (`0.165 fJ/MAC` on `96%`-zero `w2` @ `0.45 V LVT`) and cures `SKY130HD` overflow (`529 → 0`) while shrinking die **`4.9×` → `31.64 µm²/MAC`**! Once-per-layer boundary macros (`LAGS_PISO_SKIP_K8` + `LAGS_SIPO_SHIFT_ACC_10B`, `err = 0`) add only **`+2.6%–7.3%`** area on `8.5M V3` (`< 1.5%` at `d ≥ 2048`).
- **Two-Track Pure-Digital Bit-Serial Silicon (Unified `~x_j + 1` Carry-Save, Zero Muxes, Zero Extra Weight Pruning — Real `38%` Zero V3 Weights, `Err = 0`, `Ovf = 0`):**
  - **Track A — Max-Density Full-Mask Self-Dual CSE (`BS_FA28` `3→2`, `BS_C42` `5→3`, `BS_POP7` `7→3`, zero HAs, `Q W P` placement):** **`0.095–0.113 µm²/MAC` die @ `7 nm` (`ASAP7`)** (`23×` denser than old Bit-Parallel `D2`!), **`0.24–0.28 fJ/MAC`** @ `0.45 V`, **`-22% to -30%`** smaller die & **`-25% to -28%`** lower energy than NoCSE, with **fewer buffers** at `M=256×64` (`269` vs `303`).
  - **Track B — 100%-Universal Frozen-FEOL Metal-Only ECO (`ECO_ROW32_V1`, fits up to `32/32` dense weights!):** Physically verified Model A (`b1_w1+w2`) → Model B (`b1_rec_k+out`, `66–67%` weights flipped) with **`FEOL_Diff = 0`**, **`Ovf = 0 / 0`**, **`Err = 0 / 0`** using **only `2` upper metal layers**: **`0.220 µm²/MAC` @ `7 nm` (`M4–M5`, `390 → 400 ps`, `0.53 fJ/MAC` @ `0.45 V`)** and **`32.5–44.7 µm²/MAC` @ `130 nm` (`met2–met4` / `met3–met4`)**, with **`6.5×–9.7×`** track margin for **1-via-mask (`VIA3`-only, `~$50–150K`)** model respins!
- **HBM3E Streaming Compressor (`HBM-WireGather-MoE` vs `ASAP7`-Synthesized `Zstd` HW, `Ovf = 0`, `Err = 0`):** Fusing zero-MAC `8`-tap wire-gather + `5` `16b/32b/64b` delta LUTs + `16`-way stride CopyGate + `4-Way LRU DirectByteCopy` (`17 KB` SRAM) + `8`-expert block-routed `ReLU²` MoE (`16.4K` active / `131K` total), **`WG_MoE8_64×128`** hits **`0.28–0.34 pJ/bit` (`7.0%–8.6%` of HBM3E `4.0 pJ/bit`, `0.0103 mm²` @ `3 nm`)** while crushing `zstd -3` (`0.072` dec / `0.152` enc `pJ/bit` P&R) on **BOTH** `bpb` (`4 KB`: **`3.470`** vs `4.001`; `512 B`: **`3.724`** vs `4.983`; `BF16`: **`5.404`** vs `6.374`; `sdrbench_fp`: **`3.707`** vs `6.053`) **AND** total HBM+codec system energy (`2.02–2.98` vs `2.07–3.26 pJ/bit`)!

## 3. Hard-Coded Silicon — Full-Reticle (`858 mm²`) & Dual-Reticle (`1,600 mm²`) Envelopes
Anchored directly to our bit-exact (`Err = 0`, `Ovf = 0`) **`ASAP7 7 nm`** pure-digital Bit-Serial `A4` P&R at **real unconstrained `38%` zero V3 weights (zero extra sparsity pruning required!)** + amortized `PISO`/`SIPO` (`+0.015 µm²/MAC` at `d ≥ 2048`), scaled to `3 nm N3E` (`3.2×`) and `2 nm N2` (`4.8×`), `80%` MAC area budget:

| Hard-Coded Silicon Track & Node | `7 nm` Verified Die | **1-Reticle (`858 mm²`)** | **2-Reticle (`1,600 mm²`)** | Respin Cost / Power / Notes |
|---|---:|---:|---:|---|
| **Track A — Full-Mask Self-Dual CSE** (`7 nm` `ASAP7` direct) | **`~0.120 µm²/MAC`** | **`5.7B`** | **`10.7B`** | `0.24–0.28 fJ/MAC` @ `0.45 V`; full mask set per model |
| **Track A — Full-Mask Self-Dual CSE** (`3 nm N3E`, `3.2×`) | `~0.038 µm²/MAC` | **`~18.3B`** | **`~34.1B`** | `~0.12–0.14 fJ/MAC` @ `0.45 V`; **`~8×` lower dynamic power with MoE (`~150–200 W`!)** |
| **Track A — Full-Mask Self-Dual CSE** (`2 nm N2`, `4.8×`) | `~0.025 µm²/MAC` | **`~27.4B`** | **`~51.2B`** | `250–400M tok/s` interleaved, 0 ROM, 0 HBM weight traffic |
| **Track B — Min-Respin Frozen-FEOL ECO** (`3 nm N3E`, `100%`-dense universal) | `~0.073 µm²/MAC` *(from `0.235` @ `7 nm`)* | **`~9.3B`** | **`~17.4B`** | **`1–2` upper metal/via masks (`~$50–400K`, `50–500×` cheaper respin!)**, `0` FEOL change |
| **Track B — Min-Respin Frozen-FEOL ECO** (`2 nm N2`, `100%`-dense universal) | `~0.049 µm²/MAC` | **`~14.0B`** | **`~26.1B`** | Guaranteed to fit **any** ternary model up to `100%` dense on banked base wafers |
| **Unified `E`-Weight Shared-Compressor (`E = 4–16`, `sp65`)** *(replaces separate Tier 2 Via Mask-ROM)* | **`0.110–0.219 µm²/wt`** (`7 nm` `DRC=0`, `3D .spef`) | **`~15B–47B`** (`3 nm` / `2 nm`) | **`~30B–90B`** (`3 nm` / `2 nm`); **`~350B–1.2T` / 300 mm wafer** | Fuses `E` hardcoded weights into `AOI22` on shared `POP15_4` pins (`0` sense-amps, `0.40 V` Mixed-VT MEP `~0.24–0.38 fJ/MAC`, `2.5×` less leak/wt, `V4`-via compatible, uniform wafer thermals) |

*Best physically consistent expectation on a dual-reticle datacenter package (`3 nm` / `2 nm`): **`~17B–26B` low-respin Track B (1–2 metal/via masks)**, **`~34B–51B` max-density Track A CSE** (`E = 1`, lowest `fJ/MAC`), or **`~30B–90B` dual-reticle / `~350B–1.2T` 300 mm waferscale via parameterized `E = 4–16` shared-compressor muxing** (paired with Mixed-VT `0.40–0.45 V` MEP, power-gated `E = 1` experts for power-bound HBM compression, and `E = 4–16` shared-compressor tiles for area-bound / thermally uniform waferscale LLMs).*

## 4. Failed / Superseded Branches (Quantitative `RESULT` at Head of Each Branch's `README.md`)
- `failed/difflogic-dwn-nand-evo` (DiffLogic `5.09–6.46`, NAND2 `4.30`, DWN LUT-6 `3.50–3.95` vs HashFormer `2.74`) · `failed/sparse-sram-and-ema-hash` (Sparse SRAM `+0.256 bpb`; EMA superseded by `1R1W` overwrite) · `failed/weight-compression-vq` (Hoyer/TV + STE VQ `+0.10–0.29 bpb`, collapsed 23M buckets; unconstrained `6.7M` CSE won) · `failed/soft-mode-and-l4096-schedule` (Soft `L=4096` regressed; `HardFromStep1 + L=1024` beat it on V2, while on V3 `100%`-tied `10k+` runs `Soft 60%→Hard 40%` + `Pure L=512` superseded both).

## 5. Wafer-Scale LLM Attention Validation (`0.6B` Complete) & Planned Next Steps
> **Answered — Hardware-Efficient Long-Context Attention (`30M` 21-arm → `150M` 5-arm → `0.6B` `1.0B`-tok `4K→131K`):** Our **`F3` (`W1.58 × A4 + ReLU² + SubLN`) `Mamba2_YOCO_3Bank_MultiStage_PartRoPE25`** (`567.3M` main, **`98.0%` FFN `A4==0`**, `34.2%` ternary weight zeros, `18×` Mamba-2 SSD + `3` shared `INT4` KV banks = `~5–8%` wafer @ `1M`, `188 MB` total weights / `3.84 KB/tok` KV) lands cleanly between `150M` and `0.6B` `100%` `BF16` at `4K` (`25.51 / 2.34` FW/Code vs. `150M` `BF16` `31.65 / 3.12` and `0.6B` `BF16` `21.92 / 2.29`, while using **`1.6×` less weight memory** and **`12.8×` less KV SRAM** than `150M` `BF16`) and **beats both `150M` and `0.6B` `100%` `BF16` outright at `64K–131K`** (`100% / 80%` zero-stall `bubble_prefetch` paraphrased Needle vs. `30% / 0%` BF16 collapse; `47.0 / 32.5 / 27.1%` `131K` Code Far-Copy vs. `42.3 / 30.9 / 25.2%`). Full tables in [`WAFER_ATTENTION_06B_REPORT.md`](file:///home/matt/compression/WAFER_ATTENTION_06B_REPORT.md); parked silicon spec ready in [`ATTN_MACRO_HANDOFF.md`](file:///home/matt/compression/ATTN_MACRO_HANDOFF.md).

1. **Port Epoch 3 HW-Aware & Fault-Tolerant Training to `HashFormerV3` (`A4`, `Gray4`/SEU):** Apply the verified `A5` Epoch 3 flow (`train_v2_hw_aware.py` — bit-flip min, static `±10–20%` gain & stuck-at-trit faults, dynamic `0.45 V`/SEU bit-flips) to `HashFormerV3` (`6.7M_V3_A4` / `23M_4L_vb32_A4`, `Gray4` + `vb=32` SRAM; `HW_AWARE_TRAINING_HANDOFF_BRIEF.md`).
2. **Hardware Complexity Reduction & FPGA Bring-Up:** Drive full-chip `HashFormerV3` (`A4 + ReLU²`) P&R area/energy down further (bit-serial Track A/B + non-matmul folding) and complete Zybo Z7-20 RTL bring-up on `2.1M_Zybo_V3_A4` (`FPGA_HANDOFF_BRIEF.md`).
3. **Parallel Tracks & Paper:** LLM attention ASIC macro sizing parked until ready (`ATTN_MACRO_HANDOFF.md` / `WAFER_ATTENTION_06B_REPORT.md`), Weight-Structure MI study (`WEIGHT_STRUCTURE_HANDOFF_BRIEF.md`), `64 B` cache-line `Nano4C-8P` (`CACHE_COMPRESSION_HANDOFF_BRIEF.md`), and assemble *"I.I.D. Assumptions Considered Harmful"*.
