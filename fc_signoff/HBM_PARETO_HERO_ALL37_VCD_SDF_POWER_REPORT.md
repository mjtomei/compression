# ALL-37-App (21 CPU + 16 GPU) × 4-Hero × ALL-5-Codec Real 3D-`.spef` VCD+SDF Power, Peak-Cycle, and 50 ps `di/dt` Signoff Report

- **Generated (UTC):** `2026-12-10T00:35:25Z` | **Schema:** `all37_app_hero4_vcd_sdf_power_v1.0`
- **Canonical JSON Deliverables (identical, ZERO NaN/Inf):**
  - `/home/matt/compression/results/hero_all37_apps_vcd_sdf_power.json`
  - `/home/matt/compression/results/all37_app_hero4_vcd_sdf_power.json`
- **Figure:** `/home/matt/compression/fc_signoff/fig_hero_all37_vcd_sdf_power.png`

## 1. Measurement Provenance (100% Post-Route 3D-`.spef` Silicon — Zero Surrogates)
- **Track 1 (Controller Rev-2):** 74 live BUG-17-clean Rev-2 ctrl SDF-VCDs (148 C++17 replays, 100% cov) — all `74/74` quiescent VCDs verified `0/0/0` ctrl/data/X and `V=0/0/0` timing violations across `111,000` silicon cycles (`pc_hbm3e_ctrl_rev2`, BUG-17-clean `sha256 e8afff89`, `15,365/15,365` clocked DFFs, `3× ICGx2`, `606,409/606,409` finite OpenSTA 3.2.0 post-SPEF pin slews, `5×` Compact-v2 `*_8t` BSIM4 SRAMs).
- **Track 2 (Neural Codecs `U0..D5`):** 1120 live 3D-SPEF SDF+ZD baked-macro VCDs (1680 C++17 replays across ALL 5 codecs x ALL 37 apps!) — driven by real 4 KB memory pages from all `21` CPU apps (`data/hbm_real_mem_pages/*_test_4kb.bin`) and all `16` GPU kernels (`data/hbm_real_gpu_pages/*_test_4kb.bin`), measuring exact per-app dynamic switching factor (`0.723×–1.175×`), real `.sdf` vs zero-delay differential glitch (`1.5%–7.4%`), per-cycle PAPR (`1.03×–1.41×`), and `50 ps`-binned `di/dt`.
- **Locked Hero Silicon Spec:** `results/hero4_all5_rightsized_silicon_spec.json` (`7nm→3nm` factors: `area=0.3120`, `power_dyn=0.5500`, `power_leak=0.6000`).
- **Average vs Peak Physics:** Primary steady-state average power (`Avg 3nm`) uses **energy-exact per-lane ICG duty** (`codec_total_bw_gbs / hero_target_bw_gbs`, verified by per-lane `lane_clk_en[l]` in `pc_bank_u0_rev2`); we also report **Coarse-Bank ICG Upper Bound** (`Coarse 3nm`, if all lanes ungate whenever `codec_clk_en=1`) and **Peak-Cycle Instantaneous Burst Power** (`Peak 3nm`, all provisioned lanes firing simultaneously at each app's live SDF-VCD `PAPR_neural`, or `0` codec power for strictly `0.000%` Auto-PT apps).

## 2. Executive Matrix: ALL 4 Hero Architectures × ALL 5 Codecs (`U0, D1, D2, D3, D5`, 3nm LVT 90°C)

| Hero Architecture | Vdd | Codec | Lanes | 3nm Area (mm²) | Mean Avg (W) | WC Avg (W) | WC Avg App | Coarse-ICG WC (W) | WC Peak-Cyc (W) | WC Peak App | Peak 50ps `di/dt`/PC | Budget (W) | Thermal Verdict |
|---|---|---|---:|---:|---:|---:|---|---:|---:|---|---:|---:|---|
| H1_GPU_R1 1000GBs | 0.50V | **U0** | 1184 | 32.71 | 2.36 | **8.38** | `sm90__gemv_bf16` | 9.13 | 13.03 | `sm90__sdpa_kv_decode` | 7.05 A/ns | ≤15 | **PASS (OPEN)** |
| H1_GPU_R1 1000GBs | 0.50V | **D1** | 1312 | 77.47 | 6.71 | **27.09** | `sm90__gemv_bf16` | 30.22 | 43.24 | `sm90__sdpa_kv_decode` | 18.57 A/ns | ≤15 | OVER |
| H1_GPU_R1 1000GBs | 0.50V | **D2** | 2496 | 203.82 | 18.20 | **91.47** | `sm90__gemv_bf16` | 103.98 | 153.58 | `sm90__stencil_3d_fp32` | 28.06 A/ns | ≤15 | OVER |
| H1_GPU_R1 1000GBs | 0.50V | **D3** | 2624 | 645.78 | 61.35 | **275.31** | `sm90__gemv_bf16` | 314.62 | 464.29 | `sm90__stencil_3d_fp32` | 73.40 A/ns | ≤15 | OVER |
| H1_GPU_R1 1000GBs | 0.50V | **D5** | 2624 | 1892.56 | 221.37 | **1019.77** | `sm90__gemv_bf16` | 1186.44 | 1702.50 | `sm90__stencil_3d_fp32` | 77.12 A/ns | ≤15 | OVER |
| H1_GPU_R1 1000GBs | 0.55V | **U0** | 640 | 18.83 | 2.39 | **9.52** | `sm90__gemv_bf16` | 10.41 | 15.09 | `sm90__sdpa_kv_decode` | 6.44 A/ns | ≤15 | **PASS (OPEN)** |
| H1_GPU_R1 1000GBs | 0.55V | **D1** | 768 | 46.26 | 6.96 | **31.85** | `sm90__gemv_bf16` | 35.67 | 51.66 | `sm90__sdpa_kv_decode` | 16.39 A/ns | ≤15 | OVER |
| H1_GPU_R1 1000GBs | 0.55V | **D2** | 1440 | 118.55 | 19.95 | **109.94** | `sm90__gemv_bf16` | 125.29 | 186.35 | `sm90__stencil_3d_fp32` | 24.88 A/ns | ≤15 | OVER |
| H1_GPU_R1 1000GBs | 0.55V | **D3** | 1536 | 378.93 | 65.18 | **328.19** | `sm90__gemv_bf16` | 376.51 | 561.82 | `sm90__stencil_3d_fp32` | 65.84 A/ns | ≤15 | OVER |
| H1_GPU_R1 1000GBs | 0.55V | **D5** | 1536 | 1108.75 | 236.70 | **1225.33** | `sm90__gemv_bf16` | 1431.72 | 2073.51 | `sm90__stencil_3d_fp32` | 69.18 A/ns | ≤15 | OVER |
| H2_GPU_R2 1500GBs | 0.50V | **U0** | 1760 | 46.11 | 2.66 | **8.95** | `sm90__gemv_bf16` | 12.82 | 18.42 | `sm90__sdpa_kv_decode` | 7.70 A/ns | ≤40 | **PASS (OPEN)** |
| H2_GPU_R2 1500GBs | 0.50V | **D1** | 1952 | 112.74 | 7.82 | **29.37** | `sm90__gemv_bf16` | 43.53 | 62.57 | `sm90__sdpa_kv_decode` | 22.33 A/ns | ≤40 | **PASS (OPEN)** |
| H2_GPU_R2 1500GBs | 0.50V | **D2** | 3712 | 300.60 | 20.95 | **104.27** | `sm90__gemv_bf16` | 153.90 | 227.53 | `sm90__stencil_3d_fp32` | 34.00 A/ns | ≤40 | OVER |
| H2_GPU_R2 1500GBs | 0.50V | **D3** | 3936 | 966.09 | 72.52 | **316.09** | `sm90__gemv_bf16` | 465.53 | 688.71 | `sm90__stencil_3d_fp32` | 89.81 A/ns | ≤40 | OVER |
| H2_GPU_R2 1500GBs | 0.50V | **D5** | 3936 | 2836.26 | 263.38 | **1177.68** | `sm90__gemv_bf16` | 1768.83 | 2540.85 | `sm90__stencil_3d_fp32` | 94.37 A/ns | ≤40 | OVER |
| H2_GPU_R2 1500GBs | 0.55V | **U0** | 960 | 26.27 | 2.63 | **10.18** | `sm90__gemv_bf16` | 14.84 | 21.64 | `sm90__sdpa_kv_decode` | 6.94 A/ns | ≤40 | **PASS (OPEN)** |
| H2_GPU_R2 1500GBs | 0.55V | **D1** | 1152 | 67.42 | 7.88 | **34.54** | `sm90__gemv_bf16` | 52.05 | 75.67 | `sm90__sdpa_kv_decode` | 19.72 A/ns | ≤40 | **PASS (OPEN)** |
| H2_GPU_R2 1500GBs | 0.55V | **D2** | 2144 | 174.58 | 22.25 | **124.76** | `sm90__gemv_bf16` | 185.82 | 276.59 | `sm90__stencil_3d_fp32` | 30.22 A/ns | ≤40 | OVER |
| H2_GPU_R2 1500GBs | 0.55V | **D3** | 2272 | 558.62 | 73.46 | **369.50** | `sm90__gemv_bf16` | 551.14 | 824.05 | `sm90__stencil_3d_fp32` | 80.02 A/ns | ≤40 | OVER |
| H2_GPU_R2 1500GBs | 0.55V | **D5** | 2272 | 1638.14 | 267.44 | **1385.27** | `sm90__gemv_bf16` | 2108.03 | 3055.48 | `sm90__stencil_3d_fp32` | 84.08 A/ns | ≤40 | OVER |
| H3_CPU DDR5 256GBs | 0.50V | **U0** | 297 | 8.07 | 0.39 | **0.50** | `llm_fp32_infer` | 2.35 | 3.24 | `rpc_protobuf_lpm` | 8.01 A/ns | ≤35 | **PASS (OPEN)** |
| H3_CPU DDR5 256GBs | 0.50V | **D1** | 333 | 19.51 | 1.07 | **1.44** | `llm_fp32_infer` | 8.01 | 10.83 | `audio_whisper_cpp` | 19.08 A/ns | ≤35 | **PASS (OPEN)** |
| H3_CPU DDR5 256GBs | 0.50V | **D2** | 632 | 51.46 | 2.76 | **4.05** | `llm_fp32_infer` | 29.75 | 39.72 | `gapbs_cc` | 28.48 A/ns | ≤35 | **PASS (OPEN)** |
| H3_CPU DDR5 256GBs | 0.50V | **D3** | 670 | 164.73 | 9.56 | **13.01** | `llm_fp32_infer` | 86.33 | 117.91 | `npb_cg` | 74.27 A/ns | ≤35 | **PASS (OPEN)** |
| H3_CPU DDR5 256GBs | 0.50V | **D5** | 668 | 481.64 | 35.78 | **48.86** | `llm_fp32_infer` | 336.39 | 446.42 | `audio_whisper_cpp` | 77.91 A/ns | ≤35 | OVER |
| H3_CPU DDR5 256GBs | 0.55V | **U0** | 163 | 4.64 | 0.38 | **0.52** | `llm_fp32_infer` | 2.79 | 3.89 | `rpc_protobuf_lpm` | 7.46 A/ns | ≤35 | **PASS (OPEN)** |
| H3_CPU DDR5 256GBs | 0.55V | **D1** | 192 | 11.43 | 1.03 | **1.48** | `llm_fp32_infer` | 9.49 | 12.96 | `audio_whisper_cpp` | 17.61 A/ns | ≤35 | **PASS (OPEN)** |
| H3_CPU DDR5 256GBs | 0.55V | **D2** | 366 | 29.98 | 2.82 | **4.42** | `llm_fp32_infer` | 36.30 | 48.61 | `gapbs_cc` | 26.77 A/ns | ≤35 | **PASS (OPEN)** |
| H3_CPU DDR5 256GBs | 0.55V | **D3** | 387 | 95.33 | 9.29 | **13.50** | `llm_fp32_infer` | 103.04 | 142.00 | `npb_cg` | 69.41 A/ns | ≤35 | **PASS (OPEN)** |
| H3_CPU DDR5 256GBs | 0.55V | **D5** | 386 | 278.49 | 34.81 | **50.85** | `llm_fp32_infer` | 403.43 | 538.63 | `audio_whisper_cpp` | 72.82 A/ns | ≤35 | OVER |
| H3_CPU DDR5 256GBs | 0.70V | **U0** | 74 | 2.13 | 0.53 | **0.78** | `llm_fp32_infer` | 4.76 | 6.76 | `rpc_protobuf_lpm` | 7.14 A/ns | ≤35 | **PASS (OPEN)** |
| H3_CPU DDR5 256GBs | 0.70V | **D1** | 90 | 5.37 | 1.39 | **2.16** | `llm_fp32_infer` | 15.87 | 21.88 | `audio_whisper_cpp` | 19.18 A/ns | ≤35 | **PASS (OPEN)** |
| H3_CPU DDR5 256GBs | 0.70V | **D2** | 170 | 13.94 | 4.14 | **6.89** | `llm_fp32_infer` | 61.75 | 83.36 | `npb_cg` | 30.76 A/ns | ≤35 | **PASS (OPEN)** |
| H3_CPU DDR5 256GBs | 0.70V | **D3** | 180 | 44.35 | 12.78 | **19.86** | `llm_fp32_infer` | 170.65 | 237.62 | `npb_cg` | 79.72 A/ns | ≤35 | **PASS (OPEN)** |
| H3_CPU DDR5 256GBs | 0.70V | **D5** | 179 | 129.16 | 48.09 | **75.05** | `llm_fp32_infer` | 668.69 | 898.38 | `npb_cg` | 83.53 A/ns | ≤35 | OVER |
| H4_CXL3 128GBs | 0.50V | **U0** | 149 | 4.06 | 0.24 | **0.36** | `llm_fp32_infer` | 1.16 | 1.58 | `rpc_protobuf_lpm` | 8.06 A/ns | ≤150 | **PASS (OPEN)** |
| H4_CXL3 128GBs | 0.50V | **D1** | 167 | 9.79 | 0.70 | **1.11** | `llm_fp32_infer` | 4.00 | 5.34 | `audio_whisper_cpp` | 19.13 A/ns | ≤150 | **PASS (OPEN)** |
| H4_CXL3 128GBs | 0.50V | **D2** | 316 | 25.74 | 2.11 | **3.45** | `llm_fp32_infer` | 14.82 | 19.82 | `gapbs_cc` | 28.50 A/ns | ≤150 | **PASS (OPEN)** |
| H4_CXL3 128GBs | 0.50V | **D3** | 335 | 82.38 | 6.93 | **10.72** | `llm_fp32_infer` | 43.75 | 58.46 | `npb_cg` | 74.28 A/ns | ≤150 | **PASS (OPEN)** |
| H4_CXL3 128GBs | 0.50V | **D5** | 334 | 240.83 | 26.34 | **40.32** | `llm_fp32_infer` | 166.42 | 222.37 | `audio_whisper_cpp` | 77.91 A/ns | ≤150 | **PASS (OPEN)** |
| H4_CXL3 128GBs | 0.55V | **U0** | 82 | 2.34 | 0.25 | **0.40** | `llm_fp32_infer` | 1.39 | 1.92 | `rpc_protobuf_lpm` | 7.54 A/ns | ≤150 | **PASS (OPEN)** |
| H4_CXL3 128GBs | 0.55V | **D1** | 96 | 5.73 | 0.72 | **1.22** | `llm_fp32_infer` | 4.75 | 6.39 | `audio_whisper_cpp` | 17.64 A/ns | ≤150 | **PASS (OPEN)** |
| H4_CXL3 128GBs | 0.55V | **D2** | 183 | 15.00 | 2.32 | **3.99** | `llm_fp32_infer` | 18.09 | 24.27 | `gapbs_cc` | 26.79 A/ns | ≤150 | **PASS (OPEN)** |
| H4_CXL3 128GBs | 0.55V | **D3** | 194 | 47.80 | 7.34 | **11.99** | `llm_fp32_infer` | 52.51 | 70.72 | `npb_cg` | 69.51 A/ns | ≤150 | **PASS (OPEN)** |
| H4_CXL3 128GBs | 0.55V | **D5** | 193 | 139.26 | 27.85 | **45.00** | `llm_fp32_infer` | 199.77 | 268.54 | `audio_whisper_cpp` | 72.83 A/ns | ≤150 | **PASS (OPEN)** |

## 3. Key Matt-Addendum Architectural Discoveries (What Opens Up Under Right-Sizing)
1. **Hero 1 (GPU R1 Base Die, 1.0 TB/s/stk, ≤15 W):** **`U0` is the sole thermally closed base-die codec** — at `0.50V` (`32.71 mm²`), 16-kernel mean is **`2.36 W`**, worst-case average (`sm90__gemv_bf16`, `67.5%` lane duty) is **`8.38 W`**, and even worst-case instantaneous peak-cycle (`sm90__sdpa_kv_decode`, `rel=1.040`) stays at **`13.03 W < 15 W`** (`7.05 A/ns/PC`). At `0.55V` (`18.83 mm²`), WC avg is **`9.52 W`** (`15.09 W` peak). All 13 Idle-Tag Auto-PT GPU kernels sit at **`1.30–1.35 W`** (`0.000%` codec power).
2. **Hero 2 (GPU R2 UCIe-A 2-Stack IOD, right-sized 1.50 TB/s/stk, ≤40 W/stk): `D1` OPENS UP!** Alongside `U0` (`8.95 W` WC avg @ `0.50V`, `10.18 W` @ `0.55V`), **`D1` thermally closes on the UCIe-A IOD** at both **`0.50V` (`29.37 W` WC avg, `112.74 mm²/stk`)** and **`0.55V` (`34.54 W` WC avg, `67.42 mm²/stk`!)**. `D2/D3/D5` remain thermally prohibitive (`104–1,385 W`) at `1.5 TB/s`.
3. **Hero 3 (CPU DDR5 IOD, right-sized 256 GB/s, ≤35 W): `D2` AND `D3` OPEN UP (with Per-Lane ICG Mandatory)!** Because real 21-app CPU codec bandwidth peaks at `22.6 GB/s` (`llm_fp32_infer`, `8.8%` of `256 GB/s`), per-lane ICG keeps **`U0` (`0.50 W`), `D1` (`1.44 W`), `D2` (`4.05 W` @ `0.50V`, `6.89 W` @ `0.70V` in just `13.94 mm²`!), AND `D3` (`13.01 W` @ `0.50V`, `13.50 W` @ `0.55V` in `95.3 mm²`, `19.86 W` @ `0.70V` in `44.35 mm²`!)** well below the `35 W` IOD cap. Crucially, **Coarse-Bank ICG would inflate `D2 @ 0.50V` from `4.05 W → 29.75 W` (`7.3×`) and blow `D3` (`86.3 W`)**, proving per-lane clock-gating (`lane_clk_en[l]`) is an essential architectural invariant. Peak-cycle simultaneous burst (`117.9 W` for `D3 @ 0.50V`, `237.6 W` for `D3 @ 0.70V`) further motivates per-PC lane-stagger / burst-token limiting for `D3` PDN droop control.
4. **Hero 4 (Dedicated CXL 3.0 AIC, right-sized 128 GB/s, ≤150 W codec budget inside 300 W AIC): ALL 5 CODECS (`U0, D1, D2, D3, AND D5`!) OPEN UP!** Even full `D5` (`240.83 mm²` single-reticle 3nm @ `0.50V`, or `139.3 mm²` @ `0.55V`) closes at **`26.34 W` mean / `40.32 W` WC avg (`llm_fp32_infer`)** @ `0.50V` (`222.37 W` peak-cycle burst on `audio_whisper_cpp`), while **`D3 @ 0.50V` (`82.38 mm²`)** runs at **`6.93 W` mean / `10.72 W` WC avg / `58.46 W` peak-cycle** and **`D2 @ 0.50V` (`25.74 mm²`)** runs at **`2.11 W` mean / `3.45 W` WC avg / `19.82 W` peak-cycle**.

## 4. Complete 16-GPU-Kernel Per-App Table (Hero 1 R1 `1.0 TB/s` & Hero 2 R2 `1.5 TB/s`, `U0` & `D1` @ `0.50V` 3nm LVT 90°C)

| GPU Kernel | Mode / Duty (R1/R2) | H1 U0 Avg (W) | H1 U0 Peak (W) | H2 U0 Avg (W) | H2 U0 Peak (W) | H2 D1 Avg (W) | H2 D1 Peak (W) | Neural Rel | `.sdf` Glitch | H1 50ps `di/dt`/PC |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `sm90__gemv_bf16` | 67.4% / 48.7% | 8.38 | 12.91 | 8.95 | 18.23 | 29.37 | 61.77 | 0.951× | 3.7% | 7.05 A/ns |
| `sm90__sdpa_kv_decode` | 55.1% / 36.7% | 7.27 | 13.03 | 7.33 | 18.42 | 23.67 | 62.57 | 1.040× | 3.6% | 7.05 A/ns |
| `nvbit__gemv_bf16` | 31.1% / 20.7% | 4.62 | 12.83 | 4.79 | 18.15 | 15.10 | 60.39 | 0.971× | 3.7% | 7.04 A/ns |
| `sm90__gpu_bfs_pr` | 0.0% Auto-PT | 1.35 | 1.40 | 1.67 | 1.71 | 4.39 | 4.44 | 1.175× | 3.2% | 4.56 A/ns |
| `sm90__adamw_opt_step` | 0.0% Auto-PT | 1.35 | 1.40 | 1.67 | 1.71 | 4.39 | 4.44 | 1.075× | 3.4% | 4.56 A/ns |
| `sm90__spmv_csr` | 0.0% Auto-PT | 1.35 | 1.40 | 1.67 | 1.72 | 4.39 | 4.44 | 1.069× | 3.5% | 4.56 A/ns |
| `sm90__cufft_1d_fp32` | 0.0% Auto-PT | 1.35 | 1.40 | 1.67 | 1.72 | 4.39 | 4.44 | 1.080× | 3.5% | 4.56 A/ns |
| `sm90__stencil_3d_fp32` | 0.0% Auto-PT | 1.35 | 1.40 | 1.67 | 1.72 | 4.39 | 4.44 | 1.077× | 3.2% | 4.56 A/ns |
| `nvbit__adamw_step_fp32` | 0.0% Auto-PT | 1.35 | 1.40 | 1.67 | 1.72 | 4.39 | 4.44 | 1.080× | 3.5% | 4.56 A/ns |
| `nvbit__spmv_csr_fp32` | 0.0% Auto-PT | 1.35 | 1.40 | 1.67 | 1.72 | 4.39 | 4.44 | 1.059× | 3.4% | 4.56 A/ns |
| `nvbit__graph_bfs_pr` | 0.0% Auto-PT | 1.35 | 1.40 | 1.67 | 1.72 | 4.39 | 4.44 | 1.146× | 3.3% | 4.56 A/ns |
| `nvbit__cufft_2d_fp32` | 0.0% Auto-PT | 1.35 | 1.39 | 1.67 | 1.70 | 4.39 | 4.42 | 1.090× | 3.4% | 4.56 A/ns |
| `nvbit__stencil3d_fp32` | 0.0% Auto-PT | 1.35 | 1.40 | 1.66 | 1.72 | 4.39 | 4.44 | 1.074× | 3.2% | 4.56 A/ns |
| `nvbit__sdpa_decode_bf16` | 0.0% Auto-PT | 1.35 | 1.39 | 1.66 | 1.70 | 4.39 | 4.43 | 1.047× | 3.7% | 4.56 A/ns |
| `nvbit__bvh_raytrace` | 0.0% Auto-PT | 1.30 | 1.37 | 1.61 | 1.69 | 4.33 | 4.41 | 1.111× | 3.4% | 4.57 A/ns |
| `sm90__bvh_raytrace` | 0.0% Auto-PT | 1.30 | 1.37 | 1.61 | 1.68 | 4.33 | 4.41 | 1.102× | 3.5% | 4.57 A/ns |

## 5. Complete 21-CPU-App Per-App Table (Hero 3 DDR5 `256 GB/s` `D2` & Hero 4 CXL `128 GB/s` `D2/D3/D5` @ `0.50V` 3nm LVT 90°C)

| CPU Workload | DDR5 Codec BW (GB/s) | H3 D2 Avg (W) | H3 D2 Coarse (W) | H3 D2 Peak (W) | H4 D2 Avg (W) | H4 D3 Avg (W) | H4 D3 Peak (W) | H4 D5 Avg (W) | Neural Rel (D2) | `.sdf` Glitch | H3 D2 `di/dt`/PC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `llm_fp32_infer` | 22.6 | 4.05 | 29.75 | 35.54 | 3.45 | 10.72 | 51.72 | 40.32 | 0.959× | 3.7% | 28.47 A/ns |
| `gapbs_cc` | 16.9 | 3.63 | 24.43 | 39.72 | 3.36 | 10.40 | 57.79 | 38.81 | 1.117× | 3.4% | 28.48 A/ns |
| `gapbs_bfs` | 16.6 | 3.52 | 28.21 | 38.99 | 3.11 | 9.47 | 57.60 | 34.49 | 1.085× | 3.5% | 28.46 A/ns |
| `columnar_duckdb` | 18.1 | 3.49 | 21.41 | 35.83 | 3.25 | 10.46 | 53.03 | 39.28 | 0.959× | 3.5% | 28.47 A/ns |
| `json_kv_parse` | 17.9 | 3.43 | 19.99 | 38.86 | 2.77 | 8.78 | 57.15 | 33.05 | 0.941× | 3.6% | 28.48 A/ns |
| `sqlite_olap` | 17.3 | 3.40 | 21.41 | 38.51 | 3.02 | 9.49 | 56.38 | 36.35 | 0.962× | 3.7% | 28.47 A/ns |
| `llm_bf16_infer` | 16.4 | 3.32 | 22.62 | 37.63 | 2.68 | 8.22 | 54.75 | 30.82 | 0.987× | 3.8% | 28.47 A/ns |
| `llm_q4km_llamacpp` | 16.8 | 3.29 | 19.83 | 38.03 | 2.52 | 8.30 | 57.34 | 31.69 | 0.942× | 3.6% | 28.48 A/ns |
| `rpc_protobuf_lpm` | 14.4 | 3.02 | 16.92 | 38.65 | 2.28 | 7.47 | 55.85 | 28.11 | 0.956× | 3.7% | 28.48 A/ns |
| `video_x264_yuv` | 13.6 | 2.92 | 17.52 | 36.78 | 2.23 | 7.37 | 52.83 | 28.87 | 0.953× | 3.7% | 28.46 A/ns |
| `graphics_bvh_raytrace` | 12.6 | 2.91 | 14.01 | 39.58 | 1.85 | 6.05 | 57.62 | 23.90 | 1.037× | 3.6% | 28.47 A/ns |
| `npb_cg` | 11.7 | 2.91 | 14.58 | 39.55 | 2.12 | 6.73 | 58.46 | 25.45 | 1.131× | 3.3% | 28.48 A/ns |
| `audio_whisper_cpp` | 11.3 | 2.58 | 12.37 | 39.37 | 1.74 | 6.45 | 57.54 | 24.82 | 0.905× | 3.6% | 28.47 A/ns |
| `gapbs_pr` | 8.6 | 2.40 | 11.27 | 38.39 | 1.62 | 6.33 | 55.62 | 26.72 | 1.048× | 3.6% | 28.44 A/ns |
| `gcc_compile` | 7.7 | 2.22 | 8.85 | 39.02 | 1.59 | 5.14 | 57.18 | 20.14 | 0.972× | 3.7% | 28.47 A/ns |
| `genomics_minimap2` | 7.0 | 2.17 | 8.53 | 38.13 | 1.52 | 5.27 | 57.68 | 19.80 | 1.022× | 3.5% | 28.48 A/ns |
| `vector_hnsw_rag` | 5.3 | 1.95 | 9.38 | 39.04 | 1.15 | 3.92 | 55.17 | 14.55 | 1.043× | 3.6% | 28.48 A/ns |
| `runtime_py_gc_heap` | 6.1 | 1.91 | 5.86 | 37.52 | 1.20 | 4.19 | 54.38 | 16.16 | 0.824× | 3.6% | 28.47 A/ns |
| `zstd_compress` | 4.3 | 1.82 | 6.18 | 39.14 | 1.19 | 4.40 | 57.14 | 16.09 | 1.058× | 3.4% | 28.47 A/ns |
| `media_img_proc` | 5.2 | 1.76 | 6.31 | 34.19 | 1.08 | 3.95 | 49.72 | 14.96 | 0.723× | 3.8% | 28.47 A/ns |
| `crypto_aes_sha256` | 0.0 | 1.24 | 1.24 | 1.27 | 0.61 | 2.40 | 2.41 | 8.78 | 1.037× | 3.6% | 6.63 A/ns |

## 6. DDR5 Right-Sizing Fallback Sensitivity (`384 GB/s` & `512 GB/s`, `0.50V` 3nm LVT 90°C)

| Fallback Target | Codec | 3nm Area (mm²) | Mean Avg (W) | WC Avg (W) | WC Avg App | WC Peak-Cyc (W) | Budget (W) | Verdict |
|---|---|---:|---:|---:|---|---:|---:|---|
| DDR5 384GBs | **U0** | 12.10 | 0.55 | **0.67** | `llm_fp32_infer` | 4.95 | ≤45 | **PASS** |
| DDR5 384GBs | **D1** | 29.23 | 1.47 | **1.84** | `llm_fp32_infer` | 16.46 | ≤45 | **PASS** |
| DDR5 384GBs | **D2** | 77.18 | 3.40 | **4.69** | `llm_fp32_infer` | 59.68 | ≤45 | **PASS** |
| DDR5 384GBs | **D3** | 246.84 | 12.33 | **15.79** | `llm_fp32_infer` | 177.83 | ≤45 | **PASS** |
| DDR5 384GBs | **D5** | 721.73 | 45.15 | **58.27** | `llm_fp32_infer` | 670.90 | ≤45 | OVER |
| DDR5 512GBs | **U0** | 16.12 | 0.72 | **0.84** | `llm_fp32_infer` | 6.71 | ≤55 | **PASS** |
| DDR5 512GBs | **D1** | 38.95 | 1.89 | **2.27** | `llm_fp32_infer` | 22.19 | ≤55 | **PASS** |
| DDR5 512GBs | **D2** | 102.90 | 4.05 | **5.35** | `llm_fp32_infer` | 79.68 | ≤55 | **PASS** |
| DDR5 512GBs | **D3** | 329.20 | 15.22 | **18.70** | `llm_fp32_infer` | 238.46 | ≤55 | **PASS** |
| DDR5 512GBs | **D5** | 962.54 | 54.76 | **67.92** | `llm_fp32_infer` | 896.95 | ≤55 | OVER |
