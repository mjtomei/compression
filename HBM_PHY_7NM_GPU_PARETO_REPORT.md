# Real-7nm Pure In-Order Dense (`E=1`, `sp65`) HBM3E PHY Pareto on Clean 100% Real 19-Workload GPU HBM Corpus

**Clean 19-Workload GPU HBM Corpus (`%441`):** `632.9 MB` = `154,514` content-unique non-trivial `4 KB` physical pages across all 5 GPU workload categories (`18` non-adversarial workloads + `gpu_adversarial_rng_curand` control; `506.3 MB` train / `126.6 MB` test; exact 3-filter hygiene, `0%` SHA-256 content-hash overlap).

- **GPU Retraining Runner:** [`train_hbm_phy_7nm_gpu_pareto.py`](train_hbm_phy_7nm_gpu_pareto.py) (exact same Intra + Option C Inter-Workload strategy as CPU traces!)
- **Master GPU Pareto JSON:** [`results/hbm_phy_7nm_gpu_pareto_results.json`](results/hbm_phy_7nm_gpu_pareto_results.json) (merges all 10 classical/GPU baselines + Stage 1 GPU Intra & 10-seed `FT_BootClamp` + Stage 2 Option C Inter-Workload CV)
- **Exported `sp65` `.npz` Packs (local):** `results/hbm_phy_7nm_gpu_npz/`

---

## 1. Stage 1 — GPU Intra-Workload Pareto (`19` GPU Workloads) + `Y_ft = 99.95%` `FT_BootClamp`

All metrics are **bit-exact Binary AC** (`4 KB` with bypass + `4 B` hdr on `64` strided test pages/workload; `512 B` with bypass + `2 B` hdr on `32 × 8 = 256` slices/workload) and **10-seed permanent fault-map evals** at `f = 1.2%` (`3.0σ @ Y_ft = 99.95%`) and `f = 4.0%` (`2.5σ @ Y_ft = 99.95%`).

| Model / Codec | Params (`sp65`) | **4 KB `avg18`** (`Ratio`) | 4 KB `avg19` | **512 B `avg18`** (`Ratio`) | `3.0σ (1.2%)` `Δ4KB` (`Δmax`) | `2.5σ (4.0%)` `Δ4KB` | `act_z` / `c32_z` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `BDI` / `FPC` | — | `7.791` (`1.027×`) / `7.805` (`1.025×`) | `7.803` / `7.816` | `7.771` (`1.029×`) / `7.798` (`1.026×`) | — | — | — |
| `C-Pack` / `LZ4` | — | `7.327` (`1.092×`) / `7.305` (`1.095×`) | `7.363` / `7.342` | `7.356` (`1.088×`) / `7.431` (`1.077×`) | — | — | — |
| `BPC` / `DFloat11` | — | `6.873` (`1.164×`) / `6.797` (`1.177×`) | `6.907` / `6.838` | `6.825` (`1.172×`) / `6.809` (`1.175×`) | — | — | — |
| `zstd -3` / `zstd -19` | — | `6.135` (`1.304×`) / `6.038` (`1.325×`) | `6.215` / `6.123` | `6.912` (`1.157×`) / `6.763` (`1.183×`) | — | — | — |
| `zstd -19+D` (intra / LOO) | `112 KB` | `6.045` / `6.047` (`1.323×`) | `6.130` / `6.132` | `6.726` / `6.745` (`1.189×`) | — | — | — |
| **`#1 U0_K2_1L`** *(1.5KB Copy)* | `14,592` | **`5.8012`** (`1.379×`) | `5.8902` | **`5.8510`** (`1.367×`) | **`+0.0043`** (`+0.0282`) | `+0.0073` | `80.1%` / — |
| **`#5a D1_K2_2L_6KB`** *(6KB Copy)* | `76,800` | **`5.6410`** (`1.418×`) | `5.7364` | **`5.6948`** (`1.405×`) | **`+0.0023`** (`+0.0059`) | `+0.0098` | `81.3, 89.1%` / — |
| **`#5c D2_Dense_1L_HFV3`** *(d=78, kb=8)* | `105,612` | **`5.2218`** (`1.532×`) | `5.3274` | **`5.2990`** (`1.510×`) | **`+0.0057`** (`+0.0106`) | `+0.0218` | `92.5%` / **`36.3%`** |
| **`#6a D3_Dense_1L_d162`** *(d=162, kb=9)* | `427,356` | **`5.0760`** (`1.576×`) | `5.1882` | **`5.1529`** (`1.553×`) | **`+0.0060`** (`+0.0139`) | `+0.0201` | `99.2%` / **`80.6%`** |
| **`#7 D5_Dense_1L_d384`** *(d=384, kb=10)* | `1,861,632` | **`4.9911`** (`1.603×`) | `5.1073` | **`5.0608`** (`1.581×`) | **`+0.0052`** (`+0.0075`) | `+0.0200` | `99.7%` / **`93.1%`** |

### GPU Per-Category Breakdown (`4 KB` Binary AC, `bpb`)

| Model / Codec | `avg18` | `gpu_llm_infer` (5) | `gpu_llm_train` (4) | `gpu_vision_diff` (2) | `gpu_hpc_graph_vec` (5) | `gpu_graphics` (2) | `gpu_adversarial` (1) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `BDI` | `7.7912` | `7.9991` | `8.0078` | `8.0033` | `7.2386` | `8.0078` | `8.0078` |
| `LZ4` | `7.3051` | `7.9995` | `8.0078` | `8.0078` | `7.0763` | `4.0329` | `8.0078` |
| `BPC` | `6.8728` | `6.9814` | `6.9417` | `7.7205` | `5.9668` | `7.8812` | `7.5188` |
| `DFloat11` | `6.7969` | `6.5456` | `6.5209` | `7.2917` | `7.0820` | `6.7692` | `7.5802` |
| `zstd -3` | `6.1353` | `6.6496` | `6.9436` | `7.4192` | `5.7713` | `2.8594` | `7.6531` |
| `zstd -19` | `6.0376` | `6.6622` | `6.9529` | `7.4162` | `5.5115` | `2.5822` | `7.6520` |
| **`#1 U0_K2_1L`** | **`5.8012`** | `6.3255` | `6.4401` | `7.2638` | `5.2661` | `3.0879` | `7.4917` |
| **`#5a D1_K2_2L_6KB`** | **`5.6410`** | `6.2733` | `6.3526` | `7.1011` | `5.0756` | `2.5905` | `7.4528` |
| **`#5c D2_Dense_1L_HFV3`** | **`5.2218`** | `6.0005` | `6.0517` | `6.7361` | `4.5171` | `1.8631` | `7.2265` |
| **`#6a D3_Dense_1L_d162`** | **`5.0760`** | `5.9548` | `6.0099` | `6.6468` | `4.2382` | `1.5348` | `7.2083` |
| **`#7 D5_Dense_1L_d384`** | **`4.9911`** | **`5.9245`** | **`5.9898`** | **`6.5887`** | **`4.0635`** | **`1.3818`** | **`7.1989`** |

---

## 2. Stage 2 — GPU Inter-Workload Option C CV (`19`-Fold LOO on `U0/D1/D2` + `5`-Fold on `D3/D5`)

Zero data leakage: each fold trains from scratch strictly on the other GPU workloads' `train_4kb.bin` splits and evaluates bit-exact `4 KB` & `512 B` Binary AC on the held-out GPU workload(s)' `20%` test pages.

| Model / Codec | CV Mode | **Unseen 4 KB `avg18`** (`Ratio`) | Unseen 4 KB `avg19` | **Unseen 512 B `avg18`** (`Ratio`) | Intra → Inter `Δ4KB` | `llm_infer` | `llm_train` | `vision_diff` | `hpc_graph` | `graphics` | `adversarial` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `BDI` / `LZ4` | — | `7.791` / `7.305` (`1.10×`) | `7.803` / `7.342` | `7.771` / `7.431` (`1.08×`) | — | `8.00` | `8.01` | `8.01` | `7.08` | `4.03` | `8.01` |
| `BPC` / `DFloat11` | — | `6.873` / `6.797` (`1.18×`) | `6.907` / `6.838` | `6.825` / `6.809` (`1.18×`) | — | `6.55` | `6.52` | `7.29` | `5.97` | `6.77` | `7.58` |
| `zstd -3` / `zstd -19` | — | `6.135` / `6.038` (`1.33×`) | `6.215` / `6.123` | `6.912` / `6.763` (`1.18×`) | — | `6.66` | `6.95` | `7.42` | `5.51` | `2.58` | `7.65` |
| **`#1 U0_K2_1L`** | **19-LOO** | **`6.3068`** (`1.268×`) | `6.3740` | **`6.3491`** (`1.260×`) | `+0.506` | `6.572` | `6.828` | `7.313` | `5.695` | `5.126` | `7.583` |
| *`#1 U0_K2_1L` (sanity)* | *5-Fold* | *`6.3335`* (`1.263×`) | *`6.3951`* | *`6.3795`* (`1.254×`) | *`+0.027 vs LOO`* | *`6.568`* | *`6.870`* | *`7.316`* | *`5.722`* | *`5.220`* | *`7.504`* |
| **`#5a D1_K2_2L_6KB`** | **19-LOO** | **`6.2693`** (`1.276×`) | `6.3358` | **`6.3327`** (`1.263×`) | `+0.628` | `6.558` | `6.751` | `7.285` | `5.731` | `4.915` | `7.533` |
| **`#5c D2_Dense_1L_HFV3`** | **19-LOO** | **`5.8322`** (`1.372×`) | `5.9126` | **`5.8854`** (`1.359×`) | `+0.610` | **`6.320`** | **`6.215`** | **`6.832`** | **`5.403`** | `3.922` | **`7.361`** |
| `#6a D3_Dense_1L_d162` | 5-Fold | *running* | — | *running* | — | — | — | — | — | — | — |
| `#7 D5_Dense_1L_d384` | 5-Fold | *running* | — | *running* | — | — | — | — | — | — | — |

**GPU Batch 1 Key Findings:**
1. **`#5c D2_Dense_1L_HFV3` (`105.6K`) beats `zstd -19` AND `DFloat11` ZERO-SHOT on 100% unseen GPU workloads:** `5.832 (1.372×)` vs `zstd -19 = 6.038` (`-0.205 bpb`) and `DFloat11 = 6.797` (`-0.965 bpb`) at `4 KB`, and **`5.885 (1.359×)` vs `zstd -19 = 6.763` (`-0.877 bpb`!)** at `512 B`, winning 4/5 unseen GPU categories outright (`llm_infer`, `llm_train`, `vision_diff`, `hpc_graph_vec`).
2. **Online adaptation jump (`D1 → D2`):** `-0.437 bpb` on unseen GPU workloads (matching CPU's `-0.520 bpb`).
3. **5-Fold Sanity Check:** `U0` 5-fold (`6.334`) tracks 19-fold LOO (`6.307`) to exact `+0.027 bpb` conservative agreement (matching CPU's `+0.029 bpb`).
