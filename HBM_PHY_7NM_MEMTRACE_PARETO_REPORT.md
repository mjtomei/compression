# Real-7nm Pure In-Order Dense (`E=1`, `sp65`) HBM3E PHY Pareto on 100% Real Hardware Memory Traces

**Scope:** 100% real DynamoRIO LLC memory traces (`22` workloads, `104,477` complete `4 KB` physical pages = `427.9 MB`: `342.4 MB` train / `85.6 MB` test via deterministic `np.random.default_rng(42)` strictly page-disjoint `80/20` split; ZERO general-file corpus mixing). Companion zero-shot GPU-VRAM eval on `Llama-3` BF16 weights & KV cache.

- **Extractor & Classical Baselines:** [`build_hbm_real_mem_pages.py`](build_hbm_real_mem_pages.py)
- **Neural Stage 1 & Stage 2 Runner:** [`train_hbm_phy_7nm_memtrace_pareto.py`](train_hbm_phy_7nm_memtrace_pareto.py)
- **Master JSON:** [`results/hbm_phy_7nm_memtrace_pareto_results.json`](results/hbm_phy_7nm_memtrace_pareto_results.json)
- **Exported `sp65` `.npz` Packs (local):** `results/hbm_phy_7nm_memtrace_npz/`

---

## 1. Stage 1 — Intra-Workload Pareto (`100%` Real Memory Traces) + `Y_ft = 99.95%` `FT_BootClamp`

All metrics are **bit-exact Binary AC** (`4 KB` with bypass + `4 B` hdr on `64` strided test pages/workload; `512 B` with bypass + `2 B` hdr on `256` slices/workload) and **10-seed permanent fault-map evals** at `f = 1.2%` (`3.0σ @ Y_ft = 99.95%`) and `f = 4.0%` (`2.5σ @ Y_ft = 99.95%`).

| Model / Codec | Active Params (`sp65`) | **4 KB `avg21`** (`Ratio`) | 4 KB `avg22` | **512 B `avg21`** (`Ratio`) | `3.0σ (1.2%)` `Δ4KB` (`Δmax`) | `2.5σ (4.0%)` `Δ4KB` | `act_z` / `c32_z` | **Llama-3 VRAM (`4 KB`, zero-shot)** (`W` \| `KV`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `LZ4` (raw + hdr) | — | `3.6334` (`2.20×`) | `3.7128` | `4.1471` (`1.93×`) | — | — | — | `8.008` \| `8.008` |
| `zstd -3` | — | `2.5298` (`3.16×`) | `2.6589` | `3.4594` (`2.31×`) | — | — | — | `6.422` \| `6.406` |
| `zstd -19` | — | `2.3376` (`3.42×`) | `2.4754` | `3.2022` (`2.50×`) | — | — | — | `6.437` \| `6.425` |
| `zstd -19+D` (intra / LOO) | `112 KB` dict | `2.3807` / `2.3854` (`3.36×`) | `2.5166` / `2.5211` | `3.2100` / `3.2236` (`2.49×`) | — | — | — | `6.431` \| `6.422` |
| **`#1 U0_K2_1L`** *(K=2, 1.5KB Copy)* | `14,592` (`7.3K/B`) | **`2.3750`** (`3.37×`) | `2.5113` | **`2.5452`** (`3.14×`) | **`+0.0038`** (`+0.0122`) | `+0.0102` | `85.8%` / — | `5.806` \| `6.910` |
| **`#5a D1_K2_2L_6KB`** *(K=2, 6KB Copy)* | `76,800` (`38.4K/B`) | **`2.1502`** (`3.72×`) | `2.2967` | **`2.3366`** (`3.42×`) | **`+0.0035`** (`+0.0078`) | `+0.0175` | `84.8, 92.6%` / — | `5.868` \| `6.995` |
| **`#5c D2_Dense_1L_HFV3`** *(d=78, kb=8)* | `105,612` | **`1.7815`** (`4.49×`) | `1.9443` | **`1.9370`** (`4.13×`) | **`+0.0067`** (`+0.0150`) | `+0.0158` | `96.3%` / **`43.5%`** | `5.543` \| `6.380` |
| **`#6a D3_Dense_1L_d162`** *(d=162, kb=9)* | `427,356` | **`1.5951`** (`5.01×`) | `1.7663` | **`1.7378`** (`4.60×`) | **`+0.0066`** (`+0.0128`) | `+0.0232` | `98.9%` / **`75.4%`** | **`5.501`** \| **`5.955`** |
| **`#7 D5_Dense_1L_d384`** *(d=384, kb=10)* | `1,861,632` | **`1.4691`** (`5.45×`) | `1.6461` | **`1.6060`** (`4.98×`) | **`+0.0060`** (`+0.0092`) | `+0.0257` | `99.5%` / **`87.3%`** | `5.526` \| `6.199` |

*(Note: `#5c D2_Dense_1L_HFV3` uses `d_model=78, d_ff=256, n_heads=8, key_bits=8, copy_key_bits=8, copy_ways=4` — `d_model=78` is the nearest multiple of 3 to `80` for the 3-branch `MultiScaleCausalConv` [`k=3,7,15`], giving `105,612` active ternary params and `43.5%` Chunk32 zeros.)*

### Per-Category Breakdown (`4 KB` Binary AC, `bpb`)

| Model / Codec | `modern_ai` (4) | `modern_db_cloud` (5) | `modern_media_bio` (5) | `classic_graph` (3) | `classic_fp` (2) | `classic_int` (2) | `adversarial_crypto` (1) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `LZ4` | `4.8180` | `3.7145` | `2.9065` | `5.3182` | `0.6146` | `3.3702` | `5.3800` |
| `zstd -3` | `3.5356` | `2.5240` | `2.1784` | `3.3705` | `0.4127` | `2.2670` | `5.3700` |
| `zstd -19` | `3.3746` | `2.3377` | `1.9684` | `3.0234` | `0.4091` | `2.0858` | `5.3690` |
| **`#1 U0_K2_1L`** | `3.0794` | `2.7101` | `1.9922` | `2.4178` | `0.3598` | `3.0360` | `5.3732` |
| **`#5a D1_K2_2L_6KB`** | `2.9594` | `2.2056` | `1.9080` | `2.3102` | `0.3525` | `2.5565` | `5.3725` |
| **`#5c D2_Dense_1L_HFV3`** | `2.6187` | `1.6206` | `1.6235` | `2.1274` | `0.3302` | `1.8368` | `5.3632` |
| **`#6a D3_Dense_1L_d162`** | `2.4960` | `1.3295` | `1.4932` | `1.9167` | `0.3188` | `1.5059` | `5.3623` |
| **`#7 D5_Dense_1L_d384`** | **`2.4118`** | **`1.1427`** | **`1.4204`** | **`1.7435`** | **`0.3118`** | **`1.2668`** | **`5.3623`** |

---

## 2. Stage 2 — Inter-Workload CV (Option C: 22-Fold LOO on `U0/D1/D2` + 5-Fold on `D3/D5`)

*In progress on `legion-wsl` RTX 3080 — will be populated incrementally upon completion of Batch 1 (`U0` 22-fold LOO + `U0` 5-fold sanity + `D1` 22-fold LOO + `D2` 22-fold LOO) and Batch 2 (`D3` + `D5` Domain-Stratified 5-Fold).*
