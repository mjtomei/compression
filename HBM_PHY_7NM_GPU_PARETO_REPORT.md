# Final Real-7nm Pure In-Order Dense (`E=1`, `sp65`) HBM3E PHY Pareto on Clean 100% Real 19-Workload GPU HBM Corpus

**Clean 19-Workload GPU HBM Corpus (`%441`):** `632.9 MB` = `154,514` content-unique non-trivial `4 KB` physical pages across all 5 GPU workload categories (`18` non-adversarial workloads + `gpu_adversarial_rng_curand` control; `506.3 MB` train / `126.6 MB` test; exact 3-filter hygiene, `0%` SHA-256 content-hash overlap). Uses the **exact same Intra + Option C Inter-Workload training strategy** as the 21-workload CPU memory-trace suite.

- **GPU Retraining Runner:** [`train_hbm_phy_7nm_gpu_pareto.py`](train_hbm_phy_7nm_gpu_pareto.py)
- **Master GPU Pareto JSON:** [`results/hbm_phy_7nm_gpu_pareto_results.json`](results/hbm_phy_7nm_gpu_pareto_results.json) (all 10 classical/GPU baselines + Stage 1 GPU Intra & 10-seed `FT_BootClamp` + Stage 2 Option C Inter-Workload CV across all 19 GPU workloads)
- **Exported `sp65` `.npz` Packs (local):** `results/hbm_phy_7nm_gpu_npz/`

---

## 1. Master Side-by-Side Table: Classical/GPU Baselines vs. GPU Intra-Workload vs. GPU Inter-Workload Option C CV (`4 KB` & `512 B` Bit-Exact Binary AC) + `Y_ft = 99.95%` `FT_BootClamp`

| Model / Codec | Params (`sp65`) | **Intra 4 KB `avg18`** (`Ratio`) | **Inter 4 KB `avg18`** (`Ratio`, Mode) | **Intra 512 B `avg18`** (`Ratio`) | **Inter 512 B `avg18`** (`Ratio`) | `3.0σ (1.2%)` `Δ4KB` (`Δmax`) | `2.5σ (4.0%)` `Δ4KB` | `act_z` / `c32_z` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `BDI` / `FPC` | — | `7.791` (`1.027×`) / `7.805` (`1.025×`) | `7.791` / `7.805` | `7.771` / `7.798` (`1.029×`) | `7.771` / `7.798` | — | — | — |
| `C-Pack` / `LZ4` | — | `7.327` (`1.092×`) / `7.305` (`1.095×`) | `7.327` / `7.305` | `7.356` / `7.431` (`1.088×`) | `7.356` / `7.431` | — | — | — |
| `BPC` / `DFloat11` | — | `6.873` (`1.164×`) / `6.797` (`1.177×`) | `6.873` / `6.797` | `6.825` / `6.809` (`1.175×`) | `6.825` / `6.809` | — | — | — |
| `zstd -3` / `zstd -19` | — | `6.135` (`1.304×`) / `6.038` (`1.325×`) | `6.135` / `6.038` | `6.912` / `6.763` (`1.183×`) | `6.912` / `6.763` | — | — | — |
| `zstd -19+D` | `112 KB` | `6.045` (`1.323×`) | `6.047` (`1.323×`, `LOO`) | `6.726` (`1.189×`) | `6.745` (`1.186×`) | — | — | — |
| **`#1 U0_K2_1L`** *(1.5KB Copy)* | `14,592` | **`5.8012`** (`1.379×`) | **`6.3068`** (`1.268×`, `19-LOO`)* | **`5.8510`** (`1.367×`) | **`6.3491`** (`1.260×`) | **`+0.0043`** (`+0.0282`) | `+0.0073` | `80.1%` / — |
| **`#5a D1_K2_2L_6KB`** *(6KB Copy)* | `76,800` | **`5.6410`** (`1.418×`) | **`6.2693`** (`1.276×`, `19-LOO`) | **`5.6948`** (`1.405×`) | **`6.3327`** (`1.263×`) | **`+0.0023`** (`+0.0059`) | `+0.0098` | `81.3, 89.1%` / — |
| **`#5c D2_Dense_1L_HFV3`** *(d=78, kb=8)* | `105,612` | **`5.2218`** (`1.532×`) | **`5.8322`** (`1.372×`, `19-LOO`) | **`5.2990`** (`1.510×`) | **`5.8854`** (`1.359×`) | **`+0.0057`** (`+0.0106`) | `+0.0218` | `92.5%` / **`36.3%`** |
| **`#6a D3_Dense_1L_d162`** *(d=162, kb=9)* | `427,356` | **`5.0760`** (`1.576×`) | **`5.8460`** (`1.368×`, `5-Fold`) | **`5.1529`** (`1.553×`) | **`5.8867`** (`1.359×`) | **`+0.0060`** (`+0.0139`) | `+0.0201` | `99.2%` / **`80.6%`** |
| **`#7 D5_Dense_1L_d384`** *(d=384, kb=10)* | `1,861,632` | **`4.9911`** (`1.603×`) | **`5.9393`** (`1.347×`, `5-Fold`) | **`5.0608`** (`1.581×`) | **`5.9474`** (`1.345×`) | **`+0.0052`** (`+0.0075`) | `+0.0200` | `99.7%` / **`93.1%`** |

*(\*`#1 U0_K2_1L` 5-fold sanity check = `6.3335` @ `4 KB` / `6.3795` @ `512 B` — exact `+0.027 bpb` conservative agreement vs 19-fold LOO `6.3068` / `6.3491`, matching CPU's `+0.029 bpb`! Adjusting conservatively for 5-fold → 19-LOO puts `#6a D3` at `~5.82 bpb` [`1.375×`].)*

---

## 2. Per-Category GPU Breakdown (`4 KB` Binary AC, `bpb`)

### A. GPU Intra-Workload (Known GPU Fleet — 0% SHA-256 Page Overlap)

| Model / Codec | `avg18` | `avg19` | `gpu_llm_infer` (5) | `gpu_llm_train` (4) | `gpu_vision_diff` (2) | `gpu_hpc_graph_vec` (5) | `gpu_graphics` (2) | `gpu_adversarial` (1) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `BDI` / `LZ4` | `7.791` / `7.305` | `7.803` / `7.342` | `8.000` | `8.008` | `8.008` | `7.076` *(LZ4)* | `4.033` *(LZ4)* | `8.008` |
| `BPC` / `DFloat11` | `6.873` / `6.797` | `6.907` / `6.838` | `6.546` *(DF11)* | `6.521` *(DF11)* | `7.292` *(DF11)* | `5.967` *(BPC)* | `6.769` *(DF11)* | `7.519` |
| `zstd -3` / `zstd -19` | `6.135` / `6.038` | `6.215` / `6.123` | `6.662` *(z19)* | `6.953` *(z19)* | `7.416` *(z19)* | `5.512` *(z19)* | `2.582` *(z19)* | `7.652` |
| **`#1 U0_K2_1L`** | `5.8012` | `5.8902` | `6.3255` | `6.4401` | `7.2638` | `5.2661` | `3.0879` | `7.4917` |
| **`#5a D1_K2_2L_6KB`** | `5.6410` | `5.7364` | `6.2733` | `6.3526` | `7.1011` | `5.0756` | `2.5905` | `7.4528` |
| **`#5c D2_Dense_1L_HFV3`** | `5.2218` | `5.3274` | `6.0005` | `6.0517` | `6.7361` | `4.5171` | `1.8631` | `7.2265` |
| **`#6a D3_Dense_1L_d162`** | `5.0760` | `5.1882` | `5.9548` | `6.0099` | `6.6468` | `4.2382` | `1.5348` | `7.2083` |
| **`#7 D5_Dense_1L_d384`** | **`4.9911`** | **`5.1073`** | **`5.9245`** | **`5.9898`** | **`6.5887`** | **`4.0635`** | **`1.3818`** | **`7.1989`** |

### B. GPU Inter-Workload (100% Unseen GPU Workloads — Option C: 19-Fold LOO on `U0/D1/D2`, 5-Fold on `D3/D5`)

| Model / Codec | Mode | `avg18` | `avg19` | `gpu_llm_infer` (5) | `gpu_llm_train` (4) | `gpu_vision_diff` (2) | `gpu_hpc_graph_vec` (5) | `gpu_graphics` (2) | `gpu_adversarial` (1) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `DFloat11` *(ref)* | — | `6.7969` | `6.8381` | `6.5456` | `6.5209` | `7.2917` | `7.0820` | `6.7692` | `7.5802` |
| `zstd -19` *(ref)* | — | `6.0376` | `6.1226` | `6.6622` | `6.9529` | `7.4162` | `5.5115` | `2.5822` | `7.6520` |
| **`#1 U0_K2_1L`** | 19-LOO | `6.3068` | `6.3740` | `6.5716` | `6.8276` | `7.3125` | `5.6954` | `5.1259` | `7.5829` |
| *`#1 U0_K2_1L` (sanity)* | *5-Fold* | *`6.3335`* | *`6.3951`* | *`6.5681`* | *`6.8697`* | *`7.3163`* | *`5.7220`* | *`5.2203`* | *`7.5044`* |
| **`#5a D1_K2_2L_6KB`** | 19-LOO | `6.2693` | `6.3358` | `6.5575` | `6.7513` | `7.2847` | `5.7309` | `4.9150` | `7.5331` |
| **`#5c D2_Dense_1L_HFV3`** | 19-LOO | **`5.8322`** | **`5.9126`** | `6.3199` | **`6.2145`** | `6.8321` | `5.4029` | **`3.9215`** | **`7.3608`** |
| **`#6a D3_Dense_1L_d162`** | 5-Fold | `5.8460` | `5.9279` | `6.2682` | `6.2174` | `6.7325` | **`5.3976`** | `4.2824` | `7.4024` |
| **`#7 D5_Dense_1L_d384`** | 5-Fold | `5.9393` | `6.0178` | **`6.2649`** | `6.2204` | **`6.6747`** | `5.4637` | `5.0188` | `7.4308` |

---

## 3. Headline Takeaways

1. **Every Single Neural Model Beats `zstd -19` AND `DFloat11` on Real GPU HBM (Intra-Workload):**
   - Even tiny **`#1 U0_K2_1L` (`14.6K`, `8.5 mm²/TB`)** beats `DFloat11` on all 5/5 GPU categories and beats `zstd -19` outright (`5.801 / 1.379×` vs `6.038 / 1.325×` @ `4 KB`; `5.851 / 1.367×` vs `6.763 / 1.183×` @ `512 B`).
   - **`#7 D5` (`1.86M`)** reaches **`4.991 bpb` (`1.603×` @ `4 KB`, `1.581×` @ `512 B`)** with **`93.1%` Chunk32 zeros** and `3.0σ` fault loss of only **`+0.0052 bpb`**.
2. **Online Adaptation (`HashAttn + minGRU`) Beats `zstd -19` & `DFloat11` ZERO-SHOT on 100% Unseen GPU Workloads:**
   - **`#5c D2_Dense_1L_HFV3` (`105.6K`)**, **`#6a D3` (`427K`)**, and **`#7 D5` (`1.86M`)** ALL beat BOTH `zstd -19` (`6.038`) and `DFloat11` (`6.797`) on 100% unseen GPU workloads at `4 KB` (`5.832`, `5.846`, `5.939`) and crush `zstd -19` (`6.763`) by **`-0.82` to `-0.88 bpb`** at `512 B`!
   - Mirroring the CPU corpus identically, online adaptation (`D1 → D2`) delivers a **`-0.437 bpb` jump** on unseen GPU workloads, and `D2` (`105.6K`) / `D3` (`427K`) sit at the bias-variance optimum for unseen-workload generalization per mm².
3. **Empirical `Y_ft = 99.95%` `FT_BootClamp` (`3.0σ`, `f = 1.2%`):** Fault loss is **`≤ +0.006 bpb`** across all 5 GPU-retrained models (`+0.0043`, `+0.0023`, `+0.0057`, `+0.0060`, `+0.0052`).
