# End-to-End Silicon-to-Arch Step 2: Real BSIM4 BIST-Clamped `M=1024` Hardware Codec Evaluation & Clamp-Sweep Curves

**Directives (`%35` / `%52` → `%31`):**
1. Fault-train all 10 Fold-0 held-out checkpoints (`F0_cpu_{U0..D5}_ft.pt`, `F0_gpu_{U0..D5}_ft.pt`) with the exact Stage-1-matching final-40% `FT_BootClamp` phase (`row_p_max=0.055`, `clean_prob=0.20`, zero held-out leakage) in `results/e1_fold0_ckpts_ft/`, preserving original `ft=False` checkpoints untouched.
2. Evaluate all 5 final Pure In-Order Dense (`E=1, sp65`) models (`U0_K2_1L`, `D1_K2_2L_6KB`, `D2_Dense_1L_HFV3`, `D3_Dense_1L_d162`, `D5_Dense_1L_d384`) using the **repaired bit-exact `M=1024` 16-way nibble rANS + INT-ROM (`INT4` U0/D1, `INT8` D2–D5) hardware codec on 512 B blocks** (`0` lossless decode mismatches) against `%52`'s `v3.1_global_safe` conservative `worst_op_point_envelope[codec]` real BSIM4 BIST clamp bitmaps (`0.55V`, `T_clk_gs=612 ps`, `gb=+35 ps`, ZERO AVFS) + `die_p99_99_ip_avg` (`z_g=3.72σ`) across **Seen (`S1`/`GPU_S1`, `ft=True`)**, **Held-Out Fold-0 (`F0_*_ft`, `ft=True`)**, and **Fold-0 `ft=True` vs `ft=False` ablation** on BOTH CPU (21 WLs) and GPU (19 WLs).
3. Run the 5-seed random-row clamp-fraction sweep (`0.0%`–`77.0%`, 12 exact `z_loc`/wafer-yield points) on fault-trained `U0`, `D3`, and `D5` (CPU & GPU, Seen & Held-Out) to join exact `M=1024` `Δbpb` onto `%52`'s Area-vs-Yield trade-off curves.

---

## 1. Executive Summary & Verification Totals

- **100% Bit-Exact Lossless Round-Trip Verification — ZERO Mismatches:**
  - [results/e1_m1024_bist_clamped_eval.json](file:///home/matt/compression/results/e1_m1024_bist_clamped_eval.json): **`776,752` unique 512 B blocks (`397.70 MB`)** encoded → bit-packed → decoded → `memcmp == 0` verified (`0` mismatches), with per-workload exact 512 B compressed burst sizes (`mean`, `p50`, `p95`, `bypass_pct`) and `bpb` across all 21 CPU WLs and 19 GPU WLs.
  - [results/e1_m1024_clamp_sweep_curves.json](file:///home/matt/compression/results/e1_m1024_clamp_sweep_curves.json): **`1,247,232` 512 B blocks (`638.58 MB`)** round-trip verified (`0` mismatches) across 12 clamp fractions × 5 seeds × `U0`/`D3`/`D5` × CPU & GPU × Seen & Held-Out.
  - **Combined Step-2 verification:** **`2,023,984` 512 B blocks (`1.036 GB`) — `0` mismatches.**
- **Primary P99.95 Whole-Chip Die (`die_p99_95_ip_avg`, `3.1%–3.9%` clamped) Is Virtually Lossless:**
  - **CPU Seen 512 B:** **`+0.0075` to `+0.0316 bpb`** across all 5 models (`D5`: `2.4060 → 2.4367`, `3.28×`; `D3`: `2.5854 → 2.6082`, `3.07×`; `U0`: `3.7419 → 3.7553`, `2.13×`).
  - **GPU Seen 512 B:** **`+0.0071` to `+0.0197 bpb`** across all 5 models (`D5`: `5.1103 → 5.1222`, `1.56×`; `D3`: `5.2019 → 5.2173`, `1.53×`).
  - **Held-Out Unseen Workloads (`F0_*_ft`):** **`-0.0045` to `+0.0079 bpb`** on CPU and **`-0.0023` to `+0.0303 bpb`** on GPU — practically zero degradation on unseen apps!
- **Higher-P Wafer-Yield & Hotspot Corners Degrade Gracefully (All Lossless, `0` Mismatches):**
  - **`die_p99_99_ip_avg` (`~10%` clamped at `z_g=3.72σ`):** `+0.013`–`+0.100 bpb` CPU Seen, `+0.028`–`+0.089 bpb` GPU Seen, `-0.007`–`+0.071 bpb` CPU Held-Out, `-0.015`–`+0.024 bpb` GPU Held-Out.
  - **`wc_spatial_hotspot` (`8.6%–13.0%` clamped, 8–14 contiguous row cluster):** `+0.034`–`+0.139 bpb` CPU Seen, `+0.013`–`+0.086 bpb` GPU Seen (no contiguous-cluster cliff!).
  - **`die_p4p0s` (`26%–29%` clamped):** `+0.094`–`+0.558 bpb` CPU Seen (`D5` still `2.9033 bpb` = `2.76×`!), `+0.093`–`+0.390 bpb` GPU Seen.
  - **`die_p4p8s` (`77%` clamped):** still compresses losslessly with `0` mismatches (`U0` CPU `4.3604` = `1.83×`, `D2` CPU `4.1390` = `1.93×`).
- **`FT_BootClamp` Training Delivers Massive Rescue on Held-Out Silicon (`ft=True` vs `ft=False`):**
  - Rescues up to **`+0.112 bpb`** (`CPU D5`) at `P99.95`, **`+0.299 bpb`** (`GPU D2`) & **`+0.185 bpb`** (`CPU D5`) at `P99.99`, **`+0.221 bpb`** (`CPU D2`) on `wc_spatial_hotspot`, and **`+0.209 bpb`** (`CPU D5`) / **`+0.207 bpb`** (`GPU D3`) at `P4.0σ` — while even improving clean nominal held-out `bpb` on `D5` by `-0.079 bpb` (CPU) and `-0.045 bpb` (GPU)!

---

## 2. Headline BIST-Clamped 512 B Results (`M=1024` + INT-ROM, `v3.1_global_safe` Envelope)

Note: Under `%52`'s Option-1 Global-Safe envelope (`0.55V`, `T_clk_gs=612 ps`, `gb=+35 ps`), **`nominal`, `median`, and `p95` all have `0.00%` clamped rows** (identically equal to `Nominal` below). Values are `bpb` (`Δ vs nominal`).

### 2A. CPU 21-WL Seen (`S1_*`, `ft=True`, Avg-20 Non-Crypto, 512 B)

| Model | `Nominal` / `Med` / `P95` (0%) | **`die_p99_95_ip_avg`** (3.1–3.9%) | **`die_p99_99_ip_avg`** (~10%) | `p99_95_worst_lane` (7.8–11.5%) | `wc_spatial_hotspot` (8.6–13.0%) | `wc_3p0s_droop15mV` (11.5–14.5%) | **`die_p4p0s`** (26–29%) | **`die_p4p8s`** (77%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`#1 U0_K2_1L`** | `3.7419` (2.14×) | **`3.7553`** (`+0.013`) | **`3.7544`** (`+0.013`) | `3.7841` (`+0.042`) | `3.7755` (`+0.034`) | `3.7839` (`+0.042`) | `3.8357` (`+0.094`) | `4.3604` (`+0.619`) |
| **`#5a D1_K2_2L_6KB`** | `3.4279` (2.33×) | **`3.4354`** (`+0.008`) | **`3.5279`** (`+0.100`) | `3.4690` (`+0.041`) | `3.4765` (`+0.049`) | `3.4983` (`+0.070`) | `3.7664` (`+0.339`) | `5.0844` (`+1.657`) |
| **`#5c D2_Dense_1L_HFV3`** | `2.8867` (2.77×) | **`2.9183`** (`+0.032`) | **`2.9746`** (`+0.088`) | `2.9633` (`+0.077`) | `3.0258` (`+0.139`) | `3.0188` (`+0.132`) | `3.4448` (`+0.558`) | `4.1390` (`+1.252`) |
| **`#6a D3_Dense_1L_d162`** | `2.5854` (3.09×) | **`2.6082`** (`+0.023`) | **`2.6849`** (`+0.100`) | `2.6495` (`+0.064`) | `2.6861` (`+0.101`) | `2.7332` (`+0.148`) | `2.9789` (`+0.394`) | `4.2679` (`+1.683`) |
| **`#7 D5_Dense_1L_d384`** | `2.4060` (3.33×) | **`2.4367`** (`+0.031`) | **`2.4874`** (`+0.081`) | `2.4736` (`+0.068`) | `2.4872` (`+0.081`) | `2.5576` (`+0.152`) | `2.9033` (`+0.497`) | `4.8939` (`+2.488`) |

### 2B. GPU 19-WL Seen (`GPU_S1_*`, `ft=True`, Avg-18 Non-Adversarial, 512 B)

| Model | `Nominal` / `Med` / `P95` (0%) | **`die_p99_95_ip_avg`** (3.1–3.9%) | **`die_p99_99_ip_avg`** (~10%) | `p99_95_worst_lane` (7.8–11.5%) | `wc_spatial_hotspot` (8.6–13.0%) | `wc_3p0s_droop15mV` (11.5–14.5%) | **`die_p4p0s`** (26–29%) | **`die_p4p8s`** (77%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`#1 U0_K2_1L`** | `5.9095` (1.35×) | **`5.9166`** (`+0.007`) | **`5.9371`** (`+0.028`) | `5.9379` (`+0.028`) | `5.9223` (`+0.013`) | `5.9297` (`+0.020`) | `6.0030` (`+0.093`) | `6.2946` (`+0.385`) |
| **`#5a D1_K2_2L_6KB`** | `5.7461` (1.39×) | **`5.7591`** (`+0.013`) | **`5.7799`** (`+0.034`) | `5.7871` (`+0.041`) | `5.7718` (`+0.026`) | `5.7982` (`+0.052`) | `5.9299` (`+0.184`) | `7.5881` (`+1.842`) |
| **`#5c D2_Dense_1L_HFV3`** | `5.3462` (1.50×) | **`5.3659`** (`+0.020`) | **`5.4349`** (`+0.089`) | `5.4140` (`+0.068`) | `5.4319` (`+0.086`) | `5.4326` (`+0.086`) | `5.5185` (`+0.172`) | `6.4108` (`+1.065`) |
| **`#6a D3_Dense_1L_d162`** | `5.2019` (1.54×) | **`5.2173`** (`+0.015`) | **`5.2527`** (`+0.051`) | `5.2478` (`+0.046`) | `5.2552` (`+0.053`) | `5.3044` (`+0.102`) | `5.5917` (`+0.390`) | `7.1891` (`+1.987`) |
| **`#7 D5_Dense_1L_d384`** | `5.1103` (1.57×) | **`5.1222`** (`+0.012`) | **`5.1546`** (`+0.044`) | `5.1401` (`+0.030`) | `5.1576` (`+0.047`) | `5.1778` (`+0.068`) | `5.3344` (`+0.224`) | `7.1828` (`+2.072`) |

### 2C. Held-Out Unseen Workloads (`F0_*_ft`, `ft=True`) & Full-Corpus Inter-WL Hardware-Accurate Projections (512 B)

| Corpus & Model | Fold-0 Nom | Fold-0 `P99.95` (`Δ`) | Fold-0 `P99.99` (`Δ`) | Fold-0 `P4.0σ` (`Δ`) | Fold-0 `P4.8σ` (`Δ`) | Full Inter Nom | **Inter `P99.95`** (Ratio) | **Inter `P99.99`** (Ratio) | **Inter `P4.0σ`** | **Inter `P4.8σ`** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **CPU `U0`** | `5.0472` | `5.0469` (`-0.000`) | `5.0417` (`-0.005`) | `5.1282` (`+0.081`) | `5.3143` (`+0.267`) | `4.5005` | **`4.5002`** (1.78×) | **`4.4950`** (1.78×) | `4.5815` | `4.7676` |
| **CPU `D1`** | `5.0050` | `5.0025` (`-0.003`) | `4.9984` (`-0.007`) | `5.1439` (`+0.139`) | `5.7104` (`+0.705`) | `4.4400` | **`4.4375`** (1.80×) | **`4.4334`** (1.80×) | `4.5789` | `5.1454` |
| **CPU `D2`** | `4.7955` | `4.7910` (`-0.004`) | `4.8606` (`+0.065`) | `4.9145` (`+0.119`) | `5.9069` (`+1.111`) | `3.9774` | **`3.9729`** (2.01×) | **`4.0425`** (1.98×) | `4.0964` | `5.0888` |
| **CPU `D3`** | `4.8019` | `4.8098` (`+0.008`) | `4.8642` (`+0.062`) | `4.9868` (`+0.185`) | `6.6405` (`+1.839`) | `3.9414` | **`3.9493`** (2.03×) | **`4.0037`** (2.00×) | `4.1263` | `5.7800` |
| **CPU `D5`** | `4.7434` | `4.7396` (`-0.004`) | `4.8142` (`+0.071`) | `4.8879` (`+0.144`) | `6.0276` (`+1.284`) | `3.9990` | **`3.9952`** (2.00×) | **`4.0698`** (1.97×) | `4.1435` | `5.2832` |
| **GPU `U0`** | `6.8109` | `6.8086` (`-0.002`) | `6.8173` (`+0.006`) | `6.8349` (`+0.024`) | `7.3935` (`+0.583`) | `6.3879` | **`6.3856`** (1.25×) | **`6.3943`** (1.25×) | `6.4119` | `6.9705` |
| **GPU `D1`** | `6.7429` | `6.7732` (`+0.030`) | `6.7275` (`-0.015`) | `6.8678` (`+0.125`) | `7.5218` (`+0.779`) | `6.3660` | **`6.3963`** (1.25×) | **`6.3506`** (1.26×) | `6.4909` | `7.1449` |
| **GPU `D2`** | `6.2639` | `6.2720` (`+0.008`) | `6.2880` (`+0.024`) | `6.4366` (`+0.173`) | `7.5679` (`+1.304`) | `5.9370` | **`5.9451`** (1.35×) | **`5.9611`** (1.34×) | `6.1097` | `7.2410` |
| **GPU `D3`** | `6.2162` | `6.2319` (`+0.016`) | `6.2376` (`+0.021`) | `6.5187` (`+0.302`) | `7.5621` (`+1.346`) | `5.9286` | **`5.9443`** (1.35×) | **`5.9500`** (1.34×) | `6.2311` | `7.2745` |
| **GPU `D5`** | `6.1942` | `6.2018` (`+0.008`) | `6.2043` (`+0.010`) | `6.4543` (`+0.260`) | `7.7167` (`+1.522`) | `5.9921` | **`5.9997`** (1.33×) | **`6.0022`** (1.33×) | `6.2522` | `7.5146` |

---

## 3. Held-Out `FT_BootClamp` Rescue Ablation (`F0_*_ft` vs. Original `F0_*` `ft=False`, 512 B)

Positive rescue (`ft_false - ft_true > 0`) means `FT_BootClamp` training improved compression under BIST clamping.

| Corpus & Model | Nom (`FT` / `NoFT`) | `P99.95` Rescue | `P99.99` Rescue | `Hotspot` Rescue | `P4.0σ` Rescue |
|---|---:|---:|---:|---:|---:|
| **CPU `U0`** | `5.047` / `5.100` | **`+0.053`** | **`+0.033`** | **`+0.067`** | **`+0.036`** |
| **CPU `D1`** | `5.005` / `4.988` | `-0.017` | `-0.011` | **`+0.046`** | **`+0.077`** |
| **CPU `D2`** | `4.795` / `4.792` | `+0.003` | **`+0.047`** | **`+0.221`** | **`+0.086`** |
| **CPU `D3`** | `4.802` / `4.825` | `+0.007` | `+0.005` | **`+0.035`** | **`+0.094`** |
| **CPU `D5`** | `4.743` / `4.822` | **`+0.112`** | **`+0.185`** | **`+0.052`** | **`+0.209`** |
| **GPU `U0`** | `6.811` / `6.790` | `-0.021` | `-0.017` | `-0.013` | `-0.039` |
| **GPU `D1`** | `6.743` / `6.767` | **`+0.015`** | **`+0.061`** | `+0.004` | **`+0.156`** |
| **GPU `D2`** | `6.264` / `6.282` | **`+0.042`** | **`+0.299`** | **`+0.175`** | **`+0.140`** |
| **GPU `D3`** | `6.216` / `6.250` | **`+0.028`** | **`+0.073`** | **`+0.093`** | **`+0.207`** |
| **GPU `D5`** | `6.194` / `6.239` | **`+0.074`** | **`+0.090`** | **`+0.105`** | **`+0.165`** |

---

## 4. 5-Seed Clamp-Fraction Sweep Curves (`Δbpb` vs. `p_clamp` for `%52` Area-vs-Yield Grid)

Exact 5-seed mean `Δbpb` (512 B `M=1024` + INT-ROM, `0` mismatches across `1,247,232` blocks) from [results/e1_m1024_clamp_sweep_curves.json](file:///home/matt/compression/results/e1_m1024_clamp_sweep_curves.json):

| Regime & Codec | Nom bpb | `0.14%` (3.0σ) | `0.62%` (2.5σ) | **`2.30%` (2.0σ)** | **`3.90%` (P99.95)** | `6.70%` (1.5σ) | **`10.0%` (P99.99)** | `11.5%` | `15.9%` (1.0σ) | `25.0%` | `28.0%` (P4.0σ) | `77.0%` (P4.8σ) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **CPU Seen `U0`** | `3.7492` | `+0.0000` | `+0.0005` | **`+0.0070`** | **`+0.0075`** | `+0.0228` | **`+0.0302`** | `+0.0425` | `+0.0656` | `+0.0817` | `+0.1256` | `+0.6445` |
| **CPU Seen `D3`** | `2.6293` | `+0.0013` | `+0.0044` | **`+0.0189`** | **`+0.0390`** | `+0.0623` | **`+0.1021`** | `+0.1175` | `+0.1841` | `+0.3244` | `+0.3875` | `+1.9575` |
| **CPU Seen `D5`** | `2.4537` | `+0.0009` | `+0.0044` | **`+0.0224`** | **`+0.0340`** | `+0.0580` | **`+0.1074`** | `+0.1187` | `+0.1805` | `+0.3817` | `+0.4164` | `+2.3484` |
| **CPU Held-Out `U0`** | `4.9523` | `+0.0000` | `+0.0022` | **`+0.0147`** | **`+0.0126`** | `+0.0078` | **`+0.0179`** | `+0.0359` | `+0.0247` | `+0.0442` | `+0.0613` | `+1.0540` |
| **CPU Held-Out `D3`** | `4.7726` | `+0.0066` | `+0.0016` | **`+0.0117`** | **`+0.0043`** | `+0.1010` | **`+0.0743`** | `+0.0326` | `+0.0729` | `+0.2379` | `+0.4130` | `+1.2469` |
| **CPU Held-Out `D5`** | `4.7322` | `-0.0001` | `+0.0038` | **`+0.0302`** | **`+0.0042`** | `+0.0295` | **`+0.0192`** | `+0.0734` | `+0.0738` | `+0.2864` | `+0.1819` | `+1.3163` |
| **GPU Seen `U0`** | `5.9677` | `+0.0000` | `+0.0003` | **`+0.0023`** | **`+0.0035`** | `+0.0184` | **`+0.0196`** | `+0.0306` | `+0.0432` | `+0.0550` | `+0.0491` | `+0.6661` |
| **GPU Seen `D3`** | `5.2440` | `+0.0013` | `+0.0026` | **`+0.0096`** | **`+0.0269`** | `+0.0398` | **`+0.0717`** | `+0.0772` | `+0.1209` | `+0.2698` | `+0.2551` | `+1.8011` |
| **GPU Seen `D5`** | `5.1481` | `+0.0006` | `+0.0037` | **`+0.0097`** | **`+0.0195`** | `+0.0350` | **`+0.0642`** | `+0.0723` | `+0.1098` | `+0.2167` | `+0.2788` | `+2.0462` |
| **GPU Held-Out `U0`** | `6.8245` | `+0.0012` | `+0.0005` | **`-0.0030`** | **`+0.0039`** | `+0.0035` | **`+0.0127`** | `+0.0121` | `+0.0072` | `+0.0807` | `+0.0595` | `+0.4605` |
| **GPU Held-Out `D3`** | `6.2031` | `-0.0002` | `+0.0070` | **`+0.0088`** | **`+0.0058`** | `+0.0445` | **`+0.0645`** | `+0.0801` | `+0.1022` | `+0.2425` | `+0.2108` | `+1.4395` |
| **GPU Held-Out `D5`** | `6.1804` | `+0.0001` | `+0.0042` | **`+0.0179`** | **`+0.0136`** | `+0.0333` | **`+0.0679`** | `+0.0698` | `+0.1184` | `+0.2271` | `+0.2479` | `+1.3892` |

---

## 5. Deliverables & Arch-Sim Consumption Guide

- **Per-workload 512 B BIST-clamped burst sizes & `bpb` JSON:** [results/e1_m1024_bist_clamped_eval.json](file:///home/matt/compression/results/e1_m1024_bist_clamped_eval.json) (`parts[f"{regime}_{corpus}"]["models"][tag]["dies"][die_key]["per_workload_512b_bursts"][wl]`, plus top-level `summary_tables[corpus][tag]`).
- **5-seed clamp-fraction sweep curves JSON:** [results/e1_m1024_clamp_sweep_curves.json](file:///home/matt/compression/results/e1_m1024_clamp_sweep_curves.json) (`curves[regime][corpus][tag]["points"]`).
- **Scripts:** [train_fold0_ft_bootclamp.py](file:///home/matt/compression/train_fold0_ft_bootclamp.py), [eval_e1_m1024_bist_clamped.py](file:///home/matt/compression/eval_e1_m1024_bist_clamped.py), [eval_e1_m1024_clamp_sweep_curves.py](file:///home/matt/compression/eval_e1_m1024_clamp_sweep_curves.py).
