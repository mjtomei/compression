# Monograph E1 Closure: Exact Hardware Coder + Integer-Embedding Lossless Round-Trip Evaluation

**Directive (`%35` → `%31`):** Close Monograph E1 by evaluating the exact bit-for-bit hardened hardware entropy coder (`blk_nibble_softmax` + `blk_tans4b_p7`, `M=64` 64ths) and integer-quantized ROM embeddings across **all 5 final Pure In-Order Dense (`E=1, sp65`) models** (`U0_K2_1L`, `D1_K2_2L_6KB`, `D2_Dense_1L_HFV3`, `D3_Dense_1L_d162`, `D5_Dense_1L_d384`) on **100% of the clean CPU (21-WL) and GPU (19-WL) seen + held-out test corpora** at **512 B** (Rev-2 target) and **4 KB** (baseline reference), with actual encode → bitstream → decode lossless round-trip verification (`0` mismatches) and a transparent precision/softmax sensitivity sweep (`M=64 / 256 / 1024` nibble vs. `256-way` byte rANS).

---

## 1. Executive Summary & Headline Verification

- **100% Bit-Exact Lossless Round-Trip Verification — ZERO Mismatches:**
  - Every hardware coder configuration executed **actual reverse-LIFO encode → packed bitstream → forward causal decode → byte-for-byte `memcmp(decoded, orig) == 0` + final state `st == M` + empty stack check** in [hw_tans_coder.c](file:///home/matt/compression/hw_tans_coder.c) via [eval_e1_hw_coder_exact.py](file:///home/matt/compression/eval_e1_hw_coder_exact.py).
  - **Total verified:** **`27,658,998` blocks** / **`25,175,834,624` bytes (`25.18 GB`)** across 100% of CPU seen (`10,946` 4 KB pages = `87,568` 512 B slices), 100% of GPU seen (`30,896` 4 KB pages = `247,168` 512 B slices), 100% of cross-corpus zero-shot, and 100% of held-out Stratified Fold-0 unseen workloads — **`0` mismatches**.
  - `hw_golden_softmax_q6` in C was independently verified **bit-for-bit identical (`0` diffs)** against `golden_softmax()` from [hbm_phy_harden_entropy_fast.py](file:///home/matt/compression/hbm_phy_harden_entropy_fast.py) on `10,007` random and corner-case 6-bit Q4.2 logit vectors.
- **Integer-Quantized ROM Embeddings Are Virtually Lossless:**
  - Per-table symmetric **`INT4 [-7, +7]`** (zero per-row scale ROM) on `U0`/`D1` (`nb_emb` + `hi_to_lo_lut0/1`) adds only **`+0.0157` to `+0.0377 bpb`** (CPU 512 B) and **`+0.0108` to `+0.0220 bpb`** (GPU 512 B).
  - Per-table symmetric **`INT8 [-127, +127]`** on `D2`/`D3`/`D5` (`emb`, `bi_emb`, `tri_emb`, `wd2/4/8_emb`) adds only **`+0.0002` to `+0.0005 bpb`** (CPU) and **`+0.0000` to `+0.0002 bpb`** (GPU) — and even additionally quantizing `dw_conv.conv{4,8,16}` to `INT8` (`int8_all_rom`) remains within **`+0.0005 bpb`**.
- **Exact Hardened RTL Coder (`blk_tans4b_p7`, `M=64`) Penalty — Transparent Root Cause:**
  - Enforcing `freq[i] >= 1` across `16` nibble symbols at `M=64` reserves `15/64 = 23.4%` of probability mass as a mandatory floor, capping peak single-nibble probability at `49/64 = 0.7656` and imposing a hard information floor of **`2 × -log2(49/64) = 0.7705 bpb`** (`~0.80 bpb` at 512 B with 12-bit final state flush + 2 B framing header).
  - Consequently, `blk_tans4b_p7` (`M=64`) adds **`+0.333` to `+0.560 bpb`** on CPU seen 512 B (`+0.253` to `+0.408 bpb` on GPU seen 512 B), and much less (**`+0.181` to `+0.332 bpb`**) on higher-entropy held-out unseen workloads. The `6b` Q4.2 + `EXP2_LUT` + `REC_SM_LUT` fixed-point approximation (`RTL_M64 - LR_M64`) accounts for only `-0.027` to `+0.023 bpb` (CPU) and `+0.038` to `+0.082 bpb` (GPU); >80% of the gap is the `M=64` probability floor itself.
- **Architectural Breakthrough — 16-Way Nibble `M=256` / `M=1024` Strictly Beats 256-Way `M=4096`:**
  - Widening the **same 16-way nibble coder** from `M=64` (`R=6`, 12b state) to **`M=256` (`R=8`, 16b state)** or **`M=1024` (`R=10`, 20b state)** recovers **76%–90%** of the entire `M=64` penalty (dropping total E1 overhead on CPU `D5` from `+0.560` to **`+0.129 bpb`** at `M=256` and **`+0.055 bpb`** at `M=1024`; on held-out CPU `D3`/`D5` to **`+0.010 bpb`**!).
  - **256-way byte rANS is strictly inferior:** `M=256` is mathematically unusable with `freq >= 1` (`256 × 1 = 256` → uniform `8.000 bpb` floor); `M=1024` reserves `255/1024 = 24.9%` floor mass (`0.413 bpb` floor); and even **`256-way M=4096`** (`12b` renorm, `24b` state, 16× wider softmax!) is **strictly beaten by 16-way Nibble `M=1024`** across every single model and corpus by **`-0.022` to `-0.042 bpb`**!

---

## 2. Primary Arch-Sim Reference Tables (512 B Rev-2 Target — 100% Test Corpora)

All values in **bpb** (lower is better; effective ratio `R = 8.0 / bpb`), with exact zero-expansion hardware bypass + 2 B framing header (`16 b / 512 B = 0.03125 bpb`). Primary ROM quantization: `INT4` for `U0`/`D1`, `INT8` for `D2`/`D3`/`D5`.

### 2A. CPU 21-WL Real Memory Traces (Avg-20 Non-Crypto, 100% of `87,568` 512 B Slices, `0` Mismatches)

| Model (ROM Quant) | Float AC | INT+AC (`Δ_emb`) | **INT + RTL `M=64`** (`Δ_tot`, Ratio) | **INT + Nibble `M=256`** (`Δ_tot`, Ratio) | **INT + Nibble `M=1024`** (`Δ_tot`, Ratio) | 256-way `M=1024` | 256-way `M=4096` | 256-way `M=16384` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`#1 U0_K2_1L`** (INT4) | `3.6849` | `3.7226` (`+0.0377`) | **`4.0558`** (`+0.3709`, **1.97×**) | **`3.8019`** (`+0.1170`, **2.10×**) | **`3.7639`** (`+0.0790`, **2.13×**) | — | — | — |
| **`#5a D1_K2_2L_6KB`** (INT4) | `3.3968` | `3.4125` (`+0.0157`) | **`3.7986`** (`+0.4018`, **2.11×**) | **`3.4903`** (`+0.0935`, **2.29×**) | **`3.4493`** (`+0.0525`, **2.32×**) | — | — | — |
| **`#5c D2_Dense_1L_HFV3`** (INT8) | `2.8836` | `2.8839` (`+0.0003`) | **`3.3635`** (`+0.4799`, **2.38×**) | **`2.9938`** (`+0.1102`, **2.67×**) | **`2.9333`** (`+0.0497`, **2.73×**) | `3.1858` | `2.9721` | `2.9359` |
| **`#6a D3_Dense_1L_d162`** (INT8) | `2.5800` | `2.5805` (`+0.0005`) | **`3.1116`** (`+0.5316`, **2.57×**) | **`2.7003`** (`+0.1203`, **2.96×**) | **`2.6326`** (`+0.0526`, **3.04×**) | `2.9000` | `2.6726` | `2.6333` |
| **`#7 D5_Dense_1L_d384`** (INT8) | `2.3997` | `2.3999` (`+0.0002`) | **`2.9595`** (`+0.5598`, **2.70×**) | **`2.5285`** (`+0.1288`, **3.16×**) | **`2.4546`** (`+0.0549`, **3.26×**) | `2.7331` | `2.4962` | `2.4540` |

### 2B. GPU 19-WL Real HBM Payloads (Avg-18 Non-Adversarial, 100% of `247,168` 512 B Slices, `0` Mismatches)

| Model (ROM Quant) | Float AC | INT+AC (`Δ_emb`) | **INT + RTL `M=64`** (`Δ_tot`, Ratio) | **INT + Nibble `M=256`** (`Δ_tot`, Ratio) | **INT + Nibble `M=1024`** (`Δ_tot`, Ratio) | 256-way `M=1024` | 256-way `M=4096` | 256-way `M=16384` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`#1 U0_K2_1L`** (INT4) | `5.8758` | `5.8978` (`+0.0220`) | **`6.1511`** (`+0.2753`, **1.30×**) | **`5.9468`** (`+0.0710`, **1.35×**) | **`5.9348`** (`+0.0590`, **1.35×**) | — | — | — |
| **`#5a D1_K2_2L_6KB`** (INT4) | `5.7248` | `5.7356` (`+0.0108`) | **`6.0129`** (`+0.2881`, **1.33×**) | **`5.7989`** (`+0.0741`, **1.38×**) | **`5.7765`** (`+0.0517`, **1.38×**) | — | — | — |
| **`#5c D2_Dense_1L_HFV3`** (INT8) | `5.3299` | `5.3301` (`+0.0002`) | **`5.7019`** (`+0.3720`, **1.40×**) | **`5.4076`** (`+0.0777`, **1.48×**) | **`5.3761`** (`+0.0462`, **1.49×**) | `5.5276` | `5.3979` | `5.3785` |
| **`#6a D3_Dense_1L_d162`** (INT8) | `5.1847` | `5.1847` (`+0.0000`) | **`5.5785`** (`+0.3938`, **1.43×**) | **`5.2691`** (`+0.0844`, **1.52×**) | **`5.2327`** (`+0.0480`, **1.53×**) | `5.3961` | `5.2568` | `5.2346` |
| **`#7 D5_Dense_1L_d384`** (INT8) | `5.0922` | `5.0922` (`+0.0000`) | **`5.4997`** (`+0.4075`, **1.45×**) | **`5.1787`** (`+0.0865`, **1.54×**) | **`5.1412`** (`+0.0490`, **1.56×**) | `5.3075` | `5.1649` | `5.1422` |

---

## 3. Baseline Reference Tables (4 KB Pages — 100% Test Corpora)

Zero-expansion bypass + 4 B framing header (`32 b / 4096 B = 0.00781 bpb`).

### 3A. CPU 21-WL (Avg-20 Non-Crypto, 100% of `10,946` 4 KB Pages, `0` Mismatches)

| Model | Float AC | INT+AC (`Δ_emb`) | **INT + RTL `M=64`** (`Δ_tot`, Ratio) | `LR M=64` (`Δ_EXP2`) | **INT + Nibble `M=256`** | **INT + Nibble `M=1024`** | 256-way `M=1024` | 256-way `M=4096` | 256-way `M=16384` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`U0_K2_1L`** (INT4) | `3.5372` | `3.5713` (`+0.0341`) | **`3.9028`** (`+0.3656`, **2.05×**) | `3.9235` (`-0.0207`) | `3.6377` (**2.20×**) | `3.5893` (**2.23×**) | — | — | — |
| **`D1_K2_2L_6KB`** (INT4) | `3.2315` | `3.2449` (`+0.0134`) | **`3.6298`** (`+0.3983`, **2.20×**) | `3.6212` (`+0.0086`) | `3.3105` (**2.42×**) | `3.2583` (**2.46×**) | — | — | — |
| **`D2_Dense_1L_HFV3`** (INT8) | `2.7499` | `2.7502` (`+0.0003`) | **`3.2283`** (`+0.4784`, **2.48×**) | `3.2206` (`+0.0077`) | `2.8511` (**2.81×**) | `2.7781` (**2.88×**) | `3.0370` | `2.8148` | `2.7700` |
| **`D3_Dense_1L_d162`** (INT8) | `2.4568` | `2.4573` (`+0.0005`) | **`2.9862`** (`+0.5294`, **2.68×**) | `2.9646` (`+0.0216`) | `2.5676` (**3.12×**) | `2.4875` (**3.22×**) | `2.7604` | `2.5253` | `2.4777` |
| **`D5_Dense_1L_d384`** (INT8) | `2.2913` | `2.2917` (`+0.0004`) | **`2.8454`** (`+0.5541`, **2.81×**) | `2.8239` (`+0.0215`) | `2.4093` (**3.32×**) | `2.3237` (**3.44×**) | `2.6063` | `2.3629` | `2.3128` |

### 3B. GPU 19-WL (Avg-18 Non-Adversarial, 100% of `30,896` 4 KB Pages, `0` Mismatches)

| Model | Float AC | INT+AC (`Δ_emb`) | **INT + RTL `M=64`** (`Δ_tot`, Ratio) | `LR M=64` (`Δ_EXP2`) | **INT + Nibble `M=256`** | **INT + Nibble `M=1024`** | 256-way `M=1024` | 256-way `M=4096` | 256-way `M=16384` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`U0_K2_1L`** (INT4) | `5.8035` | `5.8255` (`+0.0220`) | **`6.0702`** (`+0.2667`, **1.32×**) | `6.0105` (`+0.0597`) | `5.8622` (**1.36×**) | `5.8405` (**1.37×**) | — | — | — |
| **`D1_K2_2L_6KB`** (INT4) | `5.6460` | `5.6568` (`+0.0108`) | **`5.9262`** (`+0.2802`, **1.35×**) | `5.8866` (`+0.0396`) | `5.7081` (**1.40×**) | `5.6756` (**1.41×**) | — | — | — |
| **`D2_Dense_1L_HFV3`** (INT8) | `5.2267` | `5.2267` (`+0.0000`) | **`5.5919`** (`+0.3652`, **1.43×**) | `5.5168` (`+0.0751`) | `5.2939` (**1.51×**) | `5.2510` (**1.52×**) | `5.4063` | `5.2700` | `5.2433` |
| **`D3_Dense_1L_d162`** (INT8) | `5.0821` | `5.0821` (`+0.0000`) | **`5.4676`** (`+0.3855`, **1.46×**) | `5.3933` (`+0.0743`) | `5.1557` (**1.55×**) | `5.1082` (**1.57×**) | `5.2748` | `5.1293` | `5.0998` |
| **`D5_Dense_1L_d384`** (INT8) | `4.9959` | `4.9959` (`+0.0000`) | **`5.3956`** (`+0.3997`, **1.48×**) | `5.3150` (`+0.0806`) | `5.0714` (**1.58×**) | `5.0226` (**1.59×**) | `5.1920` | `5.0433` | `5.0136` |

---

## 4. Held-Out Unseen Workloads (Stratified Fold-0 + Hardware-Accurate Inter-WL Tables)

Stratified Fold-0 trains all 5 models with 5 CPU workloads (`llm_bf16_infer`, `sqlite_olap`, `media_img_proc`, `gapbs_bfs`, `npb_cg` — `1,048` 4 KB pages = `8,384` 512 B slices) or 4 GPU workloads (`gpu_llm_bf16_weights`, `gpu_train_bf16_grads`, `gpu_hpc_fft_fp32`, `gpu_dit_diffusion_fp16` — `6,326` 4 KB pages = `50,608` 512 B slices) completely held out, then applies the exact measured held-out E1 deltas (`Δ_tot`) to the full-corpus Stage-2 Inter-WL (LOO / Strat-5) Float-AC reference.

### 4A. CPU Held-Out Fold-0 & Full 21-WL Inter-WL Hardware-Accurate Projections (512 B & 4 KB)

| Model | Block | Fold-0 Fl AC | Fold-0 INT+RTL64 (`Δ_64`) | Fold-0 M256 (`Δ_256`) | Fold-0 M1024 (`Δ_1K`) | Full Inter Fl AC | **Full Inter RTL `M=64`** (Ratio) | **Full Inter `M=256`** (Ratio) | **Full Inter `M=1024`** (Ratio) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`U0_K2_1L`** | 512 B | `4.9815` | `5.2212` (`+0.2397`) | `5.0412` (`+0.0597`) | `5.0369` (`+0.0554`) | `4.4451` | **`4.6848`** (**1.71×**) | **`4.5048`** (**1.78×**) | **`4.5005`** (**1.78×**) |
| **`D1_K2_2L_6KB`** | 512 B | `4.8988` | `5.1121` (`+0.2133`) | `4.9188` (`+0.0200`) | `4.9231` (`+0.0243`) | `4.4157` | **`4.6290`** (**1.73×**) | **`4.4357`** (**1.80×**) | **`4.4400`** (**1.80×**) |
| **`D2_Dense_1L_HFV3`** | 512 B | `4.7125` | `4.9886` (`+0.2761`) | `4.7489` (`+0.0364`) | `4.7356` (`+0.0231`) | `3.9543` | **`4.2304`** (**1.89×**) | **`3.9907`** (**2.00×**) | **`3.9774`** (**2.01×**) |
| **`D3_Dense_1L_d162`** | 512 B | `4.7631` | `4.9997` (`+0.2366`) | `4.7734` (`+0.0103`) | `4.7731` (`+0.0100`) | `3.9314` | **`4.1680`** (**1.92×**) | **`3.9417`** (**2.03×**) | **`3.9414`** (**2.03×**) |
| **`D5_Dense_1L_d384`** | 512 B | `4.7599` | `5.0021` (`+0.2422`) | `4.7716` (`+0.0117`) | `4.7700` (`+0.0101`) | `3.9889` | **`4.2311`** (**1.89×**) | **`4.0006`** (**2.00×**) | **`3.9990`** (**2.00×**) |
| **`U0_K2_1L`** | 4 KB | `4.8352` | `5.0708` (`+0.2356`) | `4.8848` (`+0.0496`) | `4.8674` (`+0.0322`) | `4.2841` | **`4.5197`** (**1.77×**) | **`4.3337`** (**1.85×**) | **`4.3163`** (**1.85×**) |
| **`D1_K2_2L_6KB`** | 4 KB | `4.7138` | `4.9209` (`+0.2071`) | `4.7179` (`+0.0041`) | `4.7077` (`-0.0061`) | `4.2072` | **`4.4143`** (**1.81×**) | **`4.2113`** (**1.90×**) | **`4.2011`** (**1.90×**) |
| **`D2_Dense_1L_HFV3`** | 4 KB | `4.4949` | `4.7715` (`+0.2766`) | `4.5400` (`+0.0451`) | `4.5030` (`+0.0081`) | `3.6876` | **`3.9642`** (**2.02×**) | **`3.7327`** (**2.14×**) | **`3.6957`** (**2.16×**) |
| **`D3_Dense_1L_d162`** | 4 KB | `4.5098` | `4.7818` (`+0.2720`) | `4.5411` (`+0.0313`) | `4.5126` (`+0.0028`) | `3.6450` | **`3.9170`** (**2.04×**) | **`3.6763`** (**2.18×**) | **`3.6478`** (**2.19×**) |
| **`D5_Dense_1L_d384`** | 4 KB | `4.4901` | `4.7646` (`+0.2745`) | `4.5283` (`+0.0382`) | `4.4964` (`+0.0063`) | `3.6963` | **`3.9708`** (**2.01×**) | **`3.7345`** (**2.14×**) | **`3.7026`** (**2.16×**) |

### 4B. GPU Held-Out Fold-0 & Full 19-WL Inter-WL Hardware-Accurate Projections (512 B & 4 KB)

| Model | Block | Fold-0 Fl AC | Fold-0 INT+RTL64 (`Δ_64`) | Fold-0 M256 (`Δ_256`) | Fold-0 M1024 (`Δ_1K`) | Full Inter Fl AC | **Full Inter RTL `M=64`** (Ratio) | **Full Inter `M=256`** (Ratio) | **Full Inter `M=1024`** (Ratio) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`U0_K2_1L`** | 512 B | `6.7356` | `6.9354` (`+0.1998`) | `6.7791` (`+0.0435`) | `6.7744` (`+0.0388`) | `6.3491` | **`6.5489`** (**1.22×**) | **`6.3926`** (**1.25×**) | **`6.3879`** (**1.25×**) |
| **`D1_K2_2L_6KB`** | 512 B | `6.7212` | `6.9023` (`+0.1811`) | `6.7578` (`+0.0366`) | `6.7545` (`+0.0333`) | `6.3327` | **`6.5138`** (**1.23×**) | **`6.3693`** (**1.26×**) | **`6.3660`** (**1.26×**) |
| **`D2_Dense_1L_HFV3`** | 512 B | `6.2157` | `6.5479` (`+0.3322`) | `6.2894` (`+0.0737`) | `6.2673` (`+0.0516`) | `5.8854` | **`6.2176`** (**1.29×**) | **`5.9591`** (**1.34×**) | **`5.9370`** (**1.35×**) |
| **`D3_Dense_1L_d162`** | 512 B | `6.1927` | `6.5049` (`+0.3122`) | `6.2504` (`+0.0577`) | `6.2346` (`+0.0419`) | `5.8867` | **`6.1989`** (**1.29×**) | **`5.9444`** (**1.35×**) | **`5.9286`** (**1.35×**) |
| **`D5_Dense_1L_d384`** | 512 B | `6.1802` | `6.4913` (`+0.3111`) | `6.2450` (`+0.0648`) | `6.2249` (`+0.0447`) | `5.9474` | **`6.2585`** (**1.28×**) | **`6.0122`** (**1.33×**) | **`5.9921`** (**1.34×**) |
| **`U0_K2_1L`** | 4 KB | `6.6972` | `6.8846` (`+0.1874`) | `6.7269` (`+0.0297`) | `6.7126` (`+0.0154`) | `6.3068` | **`6.4942`** (**1.23×**) | **`6.3365`** (**1.26×**) | **`6.3222`** (**1.27×**) |
| **`D1_K2_2L_6KB`** | 4 KB | `6.6826` | `6.8534` (`+0.1708`) | `6.7057` (`+0.0231`) | `6.6931` (`+0.0105`) | `6.2693` | **`6.4401`** (**1.24×**) | **`6.2924`** (**1.27×**) | **`6.2798`** (**1.27×**) |
| **`D2_Dense_1L_HFV3`** | 4 KB | `6.1716` | `6.4969` (`+0.3253`) | `6.2346` (`+0.0630`) | `6.2015` (`+0.0299`) | `5.8322` | **`6.1575`** (**1.30×**) | **`5.8952`** (**1.36×**) | **`5.8621`** (**1.36×**) |
| **`D3_Dense_1L_d162`** | 4 KB | `6.1422` | `6.4455` (`+0.3033`) | `6.1930` (`+0.0508`) | `6.1631` (`+0.0209`) | `5.8460` | **`6.1493`** (**1.30×**) | **`5.8968`** (**1.36×**) | **`5.8669`** (**1.36×**) |
| **`D5_Dense_1L_d384`** | 4 KB | `6.1182` | `6.4298` (`+0.3116`) | `6.1760` (`+0.0578`) | `6.1424` (`+0.0242`) | `5.9393` | **`6.2509`** (**1.28×**) | **`5.9971`** (**1.33×**) | **`5.9635`** (**1.34×**) |

---

## 5. Integer-Embedding Isolation, Cross-Corpus Zero-Shot & Corpus Sanity Checks

### 5A. Embedding Quantization Isolation (512 B Float AC, 100% Test Corpora)

| Model | CPU Float | CPU INT4 (`Δ`) | CPU INT8 (`Δ`) | CPU INT8+`dw_conv` (`Δ`) | GPU Float | GPU INT4 (`Δ`) | GPU INT8 (`Δ`) | GPU INT8+`dw_conv` (`Δ`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`U0_K2_1L`** | `3.6849` | `3.7226` (`+0.0377`) | `3.6834` (`-0.0015`) | — | `5.8758` | `5.8978` (`+0.0220`) | `5.8764` (`+0.0006`) | — |
| **`D1_K2_2L_6KB`** | `3.3968` | `3.4125` (`+0.0157`) | `3.3966` (`-0.0002`) | — | `5.7248` | `5.7356` (`+0.0108`) | `5.7247` (`-0.0001`) | — |
| **`D2_Dense_1L_HFV3`** | `2.8836` | `2.9671` (`+0.0835`) | `2.8839` (`+0.0003`) | `2.8839` (`+0.0003`) | `5.3299` | `5.3454` (`+0.0155`) | `5.3301` (`+0.0002`) | `5.3301` (`+0.0002`) |
| **`D3_Dense_1L_d162`** | `2.5800` | `2.6631` (`+0.0831`) | `2.5805` (`+0.0005`) | `2.5805` (`+0.0005`) | `5.1847` | `5.1942` (`+0.0095`) | `5.1847` (`+0.0000`) | `5.1847` (`+0.0000`) |
| **`D5_Dense_1L_d384`** | `2.3997` | `2.4445` (`+0.0448`) | `2.3999` (`+0.0002`) | `2.4001` (`+0.0004`) | `5.0922` | `5.0974` (`+0.0052`) | `5.0922` (`+0.0000`) | `5.0921` (`-0.0001`) |

### 5B. Cross-Corpus Zero-Shot (`GPU → CPU` & `CPU → GPU`, 512 B, `0` Mismatches)

Under severe cross-domain shift, the mandatory `freq >= 1` floor of `blk_tans4b` acts as implicit Laplace smoothing against overconfident tail mispredictions — making `Nibble M=256` actually **outperform Float AC** on every single `GPU → CPU` model (`-0.034` to `-0.359 bpb`) and on `CPU → GPU` `D1`/`D3`/`D5`!

| Model | `GPU→CPU` Fl AC | `GPU→CPU` RTL64 (`Δ`) | `GPU→CPU` M256 (`Δ`) | `CPU→GPU` Fl AC | `CPU→GPU` RTL64 (`Δ`) | `CPU→GPU` M256 (`Δ`) |
|---|---:|---:|---:|---:|---:|---:|
| **`U0_K2_1L`** | `4.8840` | `4.8953` (`+0.0113`) | `4.8252` (`-0.0588`) | `6.7536` | `6.8913` (`+0.1377`) | `6.7833` (`+0.0297`) |
| **`D1_K2_2L_6KB`** | `5.3359` | `4.9882` (`-0.3477`) | `4.9772` (`-0.3587`) | `6.8160` | `6.8494` (`+0.0334`) | `6.7627` (`-0.0533`) |
| **`D2_Dense_1L_HFV3`** | `4.5698` | `4.6257` (`+0.0559`) | `4.5008` (`-0.0690`) | `6.5104` | `6.6288` (`+0.1184`) | `6.5309` (`+0.0205`) |
| **`D3_Dense_1L_d162`** | `4.4067` | `4.5205` (`+0.1138`) | `4.3723` (`-0.0344`) | `6.4600` | `6.5784` (`+0.1184`) | `6.4587` (`-0.0013`) |
| **`D5_Dense_1L_d384`** | `4.5742` | `4.6569` (`+0.0827`) | `4.5286` (`-0.0456`) | `6.4591` | `6.5564` (`+0.0973`) | `6.4378` (`-0.0213`) |

### 5C. 100% Test Corpus vs. Prior 64-Page Strided Subset & Adversarial Bypass Verification

- **Sampling Consistency:** Across all 5 models, 100% test corpus Float AC matches the prior 64-page strided subset within `±0.002` to `±0.049 bpb` (`<= 0.006 bpb` on GPU 4 KB!), confirming zero sampling bias.
- **Zero-Expansion Adversarial Bypass:** On `crypto_aes_sha256` (CPU), hardware `RTL M=64` achieves `8.0127–8.0175 bpb` at 512 B and `7.9888–7.9941 bpb` at 4 KB (`0` expansion beyond the 2 B / 4 B bypass header).
- **Framing & Stream-Interleaving Note:** In HBM PHY, `blk_tans4b_p7`'s 16 interleaved streams map across 16 independent 512 B / 4 KB channel blocks (1 stream per block → `12 b` final state flush per block, `0.023 bpb` at 512 B, included in all numbers above). Intra-block 16-stream interleaving would add `15 × 12 = 180 b` (`+0.352 bpb` at 512 B) and is unnecessary given HBM's 16 independent pseudo-channels.

---

## 6. Artifacts & Reproducibility

- Full machine-readable JSON (per-workload, per-category, per-embedding, per-coder, and round-trip verification counts): [results/e1_hw_coder_exact_eval.json](file:///home/matt/compression/results/e1_hw_coder_exact_eval.json)
- Bit-exact C OpenMP hardware codec & round-trip verifier: [hw_tans_coder.c](file:///home/matt/compression/hw_tans_coder.c)
- Evaluation & merge driver: [eval_e1_hw_coder_exact.py](file:///home/matt/compression/eval_e1_hw_coder_exact.py)
