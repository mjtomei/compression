# Real-7nm Pure In-Order Dense (`E=1`, `sp65`) HBM3E PHY Pareto on Clean 100% Real Hardware Memory Traces

**Clean Data-Hygiene Dataset (Locked by Matt):** 100% real DynamoRIO LLC memory traces with all 3 mandatory hygiene filters applied before splitting:
1. **Filter A:** Dropped dead 100%-zero `npb_mg` → **`20` clean compressible workloads + `crypto_aes_sha256` = `21` clean workloads**.
2. **Filter B:** Stripped all trivial zero / constant-`uint32` / `≥95%`-single-byte pages (`27,683 / 95,071 = 29.1%` handled in 1 cycle by hardware 1-bit bypass; per-workload `trivial_page_pct` logged in `data/hbm_real_mem_pages/manifest.json`).
3. **Filter C:** Exact content deduplication (`np.unique(nt, axis=0)`) BEFORE deterministic `np.random.default_rng(42)` `80/20` split → **`54,727` content-unique non-trivial `4 KB` pages (`224.2 MB`: `179.3 MB` train / `44.8 MB` test)** with **0% SHA-256 content-hash overlap** between train & test.

Companion zero-shot GPU-VRAM eval on `Llama-3` BF16 weights & KV cache.

- **Extractor & Classical Baselines:** [`build_hbm_real_mem_pages.py`](build_hbm_real_mem_pages.py)
- **Neural Stage 1 & Stage 2 Runner:** [`train_hbm_phy_7nm_memtrace_pareto.py`](train_hbm_phy_7nm_memtrace_pareto.py)
- **Master JSON:** [`results/hbm_phy_7nm_memtrace_pareto_results.json`](results/hbm_phy_7nm_memtrace_pareto_results.json)
- **Exported `sp65` `.npz` Packs (local):** `results/hbm_phy_7nm_memtrace_npz/`

---

## 1. Stage 1 — Clean Intra-Workload Pareto (`21` Clean Workloads) + `Y_ft = 99.95%` `FT_BootClamp`

All metrics are **bit-exact Binary AC** (`4 KB` with bypass + `4 B` hdr on up to `64` strided test pages/workload; `512 B` with bypass + `2 B` hdr on up to `256` slices/workload) and **10-seed permanent fault-map evals** at `f = 1.2%` (`3.0σ @ Y_ft = 99.95%`) and `f = 4.0%` (`2.5σ @ Y_ft = 99.95%`).

| Model / Codec | Active Params (`sp65`) | **4 KB `avg20`** (`Ratio`) | 4 KB `avg21` | **512 B `avg20`** (`Ratio`) | `3.0σ (1.2%)` `Δ4KB` (`Δmax`) | `2.5σ (4.0%)` `Δ4KB` | `act_z` / `c32_z` | **Llama-3 VRAM (`4 KB`, zero-shot)** (`W` \| `KV`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `LZ4` (raw + hdr) | — | `5.2449` (`1.52×`) *(ALL `5.206`)* | `5.3737` | `5.7075` (`1.40×`) | — | — | — | `8.008` \| `8.008` |
| `zstd -3` | — | `3.7917` (`2.11×`) *(ALL `3.746`)* | `3.9894` | `4.7827` (`1.67×`) | — | — | — | `6.422` \| `6.406` |
| `zstd -19` | — | `3.5407` (`2.26×`) *(ALL `3.503`)* | `3.7503` | `4.4490` (`1.80×`) | — | — | — | `6.437` \| `6.425` |
| `zstd -19+D` (intra / 21-LOO) | `112 KB` dict | `3.5368` / `3.5905` (`2.26×`) | `3.7466` / `3.7977` | `4.2855` / `4.4587` (`1.87×`) | — | — | — | `6.431` \| `6.422` |
| **`#1 U0_K2_1L`** *(K=2, 1.5KB Copy)* | `14,592` (`7.3K/B`) | **`3.5557`** (`2.25×`) | `3.7656` | **`3.6620`** (`2.19×`) | **`+0.0054`** (`+0.0142`) | `+0.0124` | `86.7%` / — | `5.840` \| `6.693` |
| **`#5a D1_K2_2L_6KB`** *(K=2, 6KB Copy)* | `76,800` (`38.4K/B`) | **`3.2596`** (`2.45×`) | `3.4835` | **`3.3757`** (`2.37×`) | **`+0.0040`** (`+0.0180`) | `+0.0188` | `86.6, 92.0%` / — | `5.919` \| `6.690` |
| **`#5c D2_Dense_1L_HFV3`** *(d=78, kb=8)* | `105,612` | **`2.7846`** (`2.87×`) | `3.0303` | **`2.8371`** (`2.82×`) | **`+0.0075`** (`+0.0133`) | `+0.0273` | `96.3%` / **`37.9%`** | `5.530` \| `6.200` |
| **`#6a D3_Dense_1L_d162`** *(d=162, kb=9)* | `427,356` | **`2.4905`** (`3.21×`) | `2.7503` | **`2.5330`** (`3.16×`) | **`+0.0102`** (`+0.0228`) | `+0.0335` | `98.7%` / **`71.0%`** | **`5.461`** \| `5.990` |
| **`#7 D5_Dense_1L_d384`** *(d=384, kb=10)* | `1,861,632` | **`2.3228`** (`3.44×`) | `2.5905` | **`2.3508`** (`3.40×`) | **`+0.0084`** (`+0.0103`) | `+0.0320` | `99.4%` / **`84.8%`** | `5.464` \| **`5.976`** |

*(Note: `#5c D2_Dense_1L_HFV3` uses `d_model=78, d_ff=256, n_heads=8, key_bits=8, copy_key_bits=8, copy_ways=4` — `d_model=78` is the nearest multiple of 3 to `80` for the 3-branch `MultiScaleCausalConv` [`k=3,7,15`], giving `105,612` active ternary params and `37.9%` Chunk32 zeros.)*

### Clean Per-Category Breakdown (`4 KB` Binary AC, `bpb`)

| Model / Codec | `modern_ai` (4) | `modern_db_cloud` (5) | `modern_media_bio` (5) | `classic_graph` (3) | `classic_fp` (1: `npb_cg`) | `classic_int` (2) | `adversarial_crypto` (1) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `LZ4` | `6.7479` | `3.8887` | `5.5119` | `5.4787` | `7.9798` | `3.2440` | `7.9495` |
| `zstd -3` | `5.1644` | `2.5900` | `4.3763` | `3.5222` | `5.4216` | `2.1786` | `7.9420` |
| `zstd -19` | `4.9872` | `2.4021` | `4.0054` | `3.1624` | `5.3434` | `1.9987` | `7.9417` |
| **`#1 U0_K2_1L`** | `4.6351` | `2.8472` | `4.0304` | `2.5481` | `4.5102` | `3.0159` | `7.9640` |
| **`#5a D1_K2_2L_6KB`** | `4.5268` | `2.3517` | `3.6959` | `2.4358` | `4.3984` | `2.5700` | `7.9614` |
| **`#5c D2_Dense_1L_HFV3`** | `4.0583` | `1.7279` | `3.1721` | `2.2821` | `4.2975` | `1.9070` | `7.9451` |
| **`#6a D3_Dense_1L_d162`** | `3.9041` | `1.3630` | `2.8093` | `2.0473` | `4.0976` | `1.5468` | `7.9453` |
| **`#7 D5_Dense_1L_d384`** | **`3.8292`** | **`1.1599`** | **`2.6245`** | **`1.8679`** | **`4.0429`** | **`1.2855`** | **`7.9437`** |

---

## 2. Stage 2 — Clean Inter-Workload CV (Option C: 21-Fold LOO on `U0/D1/D2` + 5-Fold on `D3/D5`)

Zero data leakage: each fold trains from scratch strictly on the other workloads' `train_4kb.bin` splits and evaluates bit-exact `4 KB` & `512 B` Binary AC on the held-out workload(s)' `20%` test pages.

| Model / Codec | CV Mode | **Unseen 4 KB `avg20`** (`Ratio`) | Unseen 4 KB `avg21` | **Unseen 512 B `avg20`** (`Ratio`) | Intra → Inter `Δ4KB` | `modern_ai` | `modern_db` | `modern_med` | `graph` | `fp` | `int` | `crypto` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `LZ4` | — | `5.2449` (`1.52×`) | `5.3737` | `5.7075` (`1.40×`) | — | `6.748` | `3.889` | `5.512` | `5.479` | `7.980` | `3.244` | `7.950` |
| `zstd -3` | — | `3.7917` (`2.11×`) | `3.9894` | `4.7827` (`1.67×`) | — | `5.164` | `2.590` | `4.376` | `3.522` | `5.422` | `2.179` | `7.942` |
| `zstd -19` | — | `3.5407` (`2.26×`) | `3.7503` | `4.4490` (`1.80×`) | — | `4.987` | `2.402` | `4.005` | `3.162` | `5.343` | `1.999` | `7.942` |
| `zstd -19+D_loo` | 21-LOO | `3.5905` (`2.23×`) | `3.7977` | `4.4587` (`1.79×`) | `+0.054` | — | — | — | — | — | — | — |
| **`#1 U0_K2_1L`** | **21-LOO** | **`4.2841`** (`1.87×`) | `4.4598` | **`4.4451`** (`1.80×`) | `+0.728` | `5.417` | `3.680` | `4.973` | **`3.000`** | **`4.924`** | `3.414` | `7.973` |
| *`#1 U0_K2_1L` (sanity)* | *5-Fold* | *`4.3132`* (`1.85×`) | *`4.4876`* | *`4.4767`* (`1.79×`) | *`+0.029 vs LOO`* | *`5.467`* | *`3.682`* | *`5.038`* | *`2.996`* | *`4.933`* | *`3.437`* | *`7.977`* |
| **`#5a D1_K2_2L_6KB`** | **21-LOO** | **`4.2072`** (`1.90×`) | `4.3866` | **`4.4157`** (`1.81×`) | `+0.948` | `5.436` | `3.612` | `4.830` | **`2.917`** | **`4.905`** | `3.268` | `7.975` |
| **`#5c D2_Dense_1L_HFV3`** | **21-LOO** | **`3.6876`** (`2.17×`) | `3.8906` | **`3.9543`** (`2.02×`) | `+0.903` | **`4.767`** | `3.108` | `4.207` | **`2.830`** | **`4.596`** | `2.509` | `7.950` |
| `#6a D3_Dense_1L_d162` | 5-Fold | *running* | — | *running* | — | — | — | — | — | — | — | — |
| `#7 D5_Dense_1L_d384` | 5-Fold | *running* | — | *running* | — | — | — | — | — | — | — | — |

**Batch 1 Key Insights:**
1. **`U0` 21-Fold LOO vs 5-Fold Sanity Check:** `4.284` vs `4.313` (`+0.029 bpb` conservative on 5-fold due to 16–17 vs 20 train workloads), confirming Option C's 5-fold CV is an accurate, slightly conservative estimator for `D3`/`D5`.
2. **Online Adaptation (`HashAttn + minGRU`) Shines on 100% Unseen Workloads (`-0.520 bpb` jump!):** Adding online state in `#5c D2_Dense_1L_HFV3` (`105.6K`) drops unseen `4 KB` from `4.207 (D1) → 3.688 (D2)` (**beating `zstd -3` `3.792` zero-shot!**) and unseen `512 B` from `4.416 → 3.954` (**crushing `zstd -19` `4.449` by `-0.495 bpb` zero-shot!**), while beating `zstd -19` outright on unseen `modern_ai`, `classic_graph`, and `classic_fp`.
3. **All 3 models beat `zstd -19` (`4.449`) on 100% unseen `512 B` workloads** (`U0 = 4.445`, `D1 = 4.416`, `D2 = 3.954`).
