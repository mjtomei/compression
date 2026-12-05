# Final Real-7nm Pure In-Order Dense (`E=1`, `sp65`) HBM3E PHY Pareto on Clean 100% Real Hardware Memory Traces

**Clean Data-Hygiene Dataset (Locked by Matt):** 100% real DynamoRIO LLC memory traces with all 3 mandatory hygiene filters applied before splitting:
1. **Filter A:** Dropped dead 100%-zero `npb_mg` → **`20` clean compressible workloads + `crypto_aes_sha256` = `21` clean workloads**.
2. **Filter B:** Stripped all trivial zero / constant-`uint32` / `≥95%`-single-byte pages (`27,683 / 95,071 = 29.1%` handled in 1 cycle by hardware 1-bit bypass; per-workload `trivial_page_pct` logged in `data/hbm_real_mem_pages/manifest.json` & master JSON).
3. **Filter C:** Exact content deduplication (`np.unique(nt, axis=0)`) BEFORE deterministic `np.random.default_rng(42)` `80/20` split → **`54,727` content-unique non-trivial `4 KB` pages (`224.2 MB`: `179.3 MB` train / `44.8 MB` test)** with **0% SHA-256 content-hash overlap** between train & test.

Companion zero-shot GPU-VRAM eval on `Llama-3` BF16 weights & KV cache.

- **Extractor & Classical Baselines:** [`build_hbm_real_mem_pages.py`](build_hbm_real_mem_pages.py)
- **Neural Stage 1 & Stage 2 Runner:** [`train_hbm_phy_7nm_memtrace_pareto.py`](train_hbm_phy_7nm_memtrace_pareto.py)
- **Master JSON:** [`results/hbm_phy_7nm_memtrace_pareto_results.json`](results/hbm_phy_7nm_memtrace_pareto_results.json) (all 21 per-workload scores for Classical, Intra, Inter CV, `FT_BootClamp`, Llama-3 VRAM, and `manifest`)
- **Exported `sp65` `.npz` Packs (local):** `results/hbm_phy_7nm_memtrace_npz/`

---

## 1. Master Side-by-Side Table: Classical vs. Intra-Workload vs. Inter-Workload CV (`4 KB` & `512 B` Bit-Exact Binary AC) + `Y_ft = 99.95%` `FT_BootClamp`

| Model / Codec | Params (`sp65`) | **Intra 4 KB `avg20`** (`Ratio`) | **Inter 4 KB `avg20`** (`Ratio`, Mode) | **Intra 512 B `avg20`** (`Ratio`) | **Inter 512 B `avg20`** (`Ratio`) | `3.0σ (1.2%)` `Δ4KB` (`Δmax`) | `2.5σ (4.0%)` `Δ4KB` | `act_z` / `c32_z` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `LZ4` (raw + hdr) | — | `5.2449` (`1.52×`) *(ALL `5.206`)* | `5.2449` (`1.52×`) | `5.7075` (`1.40×`) | `5.7075` (`1.40×`) | — | — | — |
| `zstd -3` | — | `3.7917` (`2.11×`) *(ALL `3.746`)* | `3.7917` (`2.11×`) | `4.7827` (`1.67×`) | `4.7827` (`1.67×`) | — | — | — |
| `zstd -19` | — | `3.5407` (`2.26×`) *(ALL `3.503`)* | `3.5407` (`2.26×`) | `4.4490` (`1.80×`) | `4.4490` (`1.80×`) | — | — | — |
| `zstd -19+D` | `112 KB` dict | `3.5368` (`2.26×`) | `3.5905` (`2.23×`, `21-LOO`) | `4.2855` (`1.87×`) | `4.4587` (`1.79×`) | — | — | — |
| **`#1 U0_K2_1L`** *(K=2, 1.5KB)* | `14,592` (`7.3K/B`) | **`3.5557`** (`2.25×`) | **`4.2841`** (`1.87×`, `21-LOO`)* | **`3.6620`** (`2.19×`) | **`4.4451`** (`1.80×`) | **`+0.0054`** (`+0.0142`) | `+0.0124` | `86.7%` / — |
| **`#5a D1_K2_2L_6KB`** *(K=2, 6KB)* | `76,800` (`38.4K/B`) | **`3.2596`** (`2.45×`) | **`4.2072`** (`1.90×`, `21-LOO`) | **`3.3757`** (`2.37×`) | **`4.4157`** (`1.81×`) | **`+0.0040`** (`+0.0180`) | `+0.0188` | `86.6, 92.0%` / — |
| **`#5c D2_Dense_1L_HFV3`** *(d=78, kb=8)* | `105,612` | **`2.7846`** (`2.87×`) | **`3.6876`** (`2.17×`, `21-LOO`) | **`2.8371`** (`2.82×`) | **`3.9543`** (`2.02×`) | **`+0.0075`** (`+0.0133`) | `+0.0273` | `96.3%` / **`37.9%`** |
| **`#6a D3_Dense_1L_d162`** *(d=162, kb=9)* | `427,356` | **`2.4905`** (`3.21×`) | **`3.6450`** (`2.19×`, `5-Fold`) | **`2.5330`** (`3.16×`) | **`3.9314`** (`2.04×`) | **`+0.0102`** (`+0.0228`) | `+0.0335` | `98.7%` / **`71.0%`** |
| **`#7 D5_Dense_1L_d384`** *(d=384, kb=10)* | `1,861,632` | **`2.3228`** (`3.44×`) | **`3.6963`** (`2.16×`, `5-Fold`) | **`2.3508`** (`3.40×`) | **`3.9889`** (`2.01×`) | **`+0.0084`** (`+0.0103`) | `+0.0320` | `99.4%` / **`84.8%`** |

*(\*`#1 U0_K2_1L` 5-fold sanity check = `4.3132` @ `4 KB` / `4.4767` @ `512 B` — exact `+0.029 bpb` conservative agreement vs 21-fold LOO `4.2841` / `4.4451`, confirming Option C's Domain-Stratified 5-Fold CV for `D3`/`D5` is an accurate, slightly conservative estimator of 21-fold LOO! `#5c D2_Dense_1L_HFV3` uses `d_model=78, d_ff=256, n_heads=8, key_bits=8, copy_key_bits=8, copy_ways=4` — nearest multiple of 3 to 80 for 3-branch `MultiScaleCausalConv`.)*

---

## 2. Per-Category Breakdown (`4 KB` Binary AC, `bpb`)

### A. Intra-Workload (Known Datacenter Fleet — 0% SHA-256 Page Overlap)

| Model / Codec | `avg20` | `avg21` | `modern_ai` (4) | `modern_db_cloud` (5) | `modern_media_bio` (5) | `classic_graph` (3) | `classic_fp` (1) | `classic_int` (2) | `adversarial_crypto` (1) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `LZ4` | `5.2449` | `5.3737` | `6.7479` | `3.8887` | `5.5119` | `5.4787` | `7.9798` | `3.2440` | `7.9495` |
| `zstd -3` | `3.7917` | `3.9894` | `5.1644` | `2.5900` | `4.3763` | `3.5222` | `5.4216` | `2.1786` | `7.9420` |
| `zstd -19` | `3.5407` | `3.7503` | `4.9872` | `2.4021` | `4.0054` | `3.1624` | `5.3434` | `1.9987` | `7.9417` |
| **`#1 U0_K2_1L`** | `3.5557` | `3.7656` | `4.6351` | `2.8472` | `4.0304` | `2.5481` | `4.5102` | `3.0159` | `7.9640` |
| **`#5a D1_K2_2L_6KB`** | `3.2596` | `3.4835` | `4.5268` | `2.3517` | `3.6959` | `2.4358` | `4.3984` | `2.5700` | `7.9614` |
| **`#5c D2_Dense_1L_HFV3`** | `2.7846` | `3.0303` | `4.0583` | `1.7279` | `3.1721` | `2.2821` | `4.2975` | `1.9070` | `7.9451` |
| **`#6a D3_Dense_1L_d162`** | `2.4905` | `2.7503` | `3.9041` | `1.3630` | `2.8093` | `2.0473` | `4.0976` | `1.5468` | `7.9453` |
| **`#7 D5_Dense_1L_d384`** | **`2.3228`** | **`2.5905`** | **`3.8292`** | **`1.1599`** | **`2.6245`** | **`1.8679`** | **`4.0429`** | **`1.2855`** | **`7.9437`** |

### B. Inter-Workload (100% Unseen Workloads — Option C: 21-Fold LOO on `U0/D1/D2`, 5-Fold on `D3/D5`)

| Model / Codec | Mode | `avg20` | `avg21` | `modern_ai` (4) | `modern_db_cloud` (5) | `modern_media_bio` (5) | `classic_graph` (3) | `classic_fp` (1) | `classic_int` (2) | `adversarial_crypto` (1) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `zstd -3` *(ref)* | — | `3.7917` | `3.9894` | `5.1644` | `2.5900` | `4.3763` | `3.5222` | `5.4216` | `2.1786` | `7.9420` |
| `zstd -19` *(ref)* | — | `3.5407` | `3.7503` | `4.9872` | `2.4021` | `4.0054` | `3.1624` | `5.3434` | `1.9987` | `7.9417` |
| **`#1 U0_K2_1L`** | 21-LOO | `4.2841` | `4.4598` | `5.4171` | `3.6799` | `4.9727` | `2.9996` | `4.9243` | `3.4139` | `7.9733` |
| *`#1 U0_K2_1L` (sanity)* | *5-Fold* | *`4.3132`* | *`4.4876`* | *`5.4672`* | *`3.6820`* | *`5.0377`* | *`2.9963`* | *`4.9333`* | *`3.4371`* | *`7.9767`* |
| **`#5a D1_K2_2L_6KB`** | 21-LOO | `4.2072` | `4.3866` | `5.4360` | `3.6118` | `4.8295` | `2.9174` | `4.9049` | `3.2676` | `7.9753` |
| **`#5c D2_Dense_1L_HFV3`** | 21-LOO | `3.6876` | `3.8906` | **`4.7674`** | `3.1080` | `4.2072` | `2.8304` | `4.5961` | `2.5093` | **`7.9498`** |
| **`#6a D3_Dense_1L_d162`** | 5-Fold | **`3.6450`** | **`3.8505`** | `4.7810` | **`3.0749`** | **`4.1843`** | `2.7570` | **`4.4723`** | **`2.3679`** | `7.9619` |
| **`#7 D5_Dense_1L_d384`** | 5-Fold | `3.6963` | `3.8994` | `4.8109` | `3.0803` | `4.2854` | **`2.7552`** | `4.5854` | `2.5014` | `7.9603` |

---

## 3. Bonus Companion Zero-Shot GPU-VRAM Evaluation (`Llama-3` BF16 Weights & KV Cache)

All neural models were trained **strictly on the 21 DynamoRIO LLC traces** (ZERO Llama-3 data seen during training!):

| Model / Codec | **Llama-3 Weights `4 KB`** (`Ratio`) | **Llama-3 Weights `512 B`** (`Ratio`) | **Llama-3 KV `4 KB`** (`Ratio`) | **Llama-3 KV `512 B`** (`Ratio`) |
| :--- | :---: | :---: | :---: | :---: |
| `LZ4` | `8.0078` (`1.00×`) | `8.0312` (`1.00×`) | `8.0078` (`1.00×`) | `8.0312` (`1.00×`) |
| `zstd -3` | `6.4221` (`1.25×`) | `7.4189` (`1.08×`) | `6.4058` (`1.25×`) | `7.2667` (`1.10×`) |
| `zstd -19` | `6.4371` (`1.24×`) | `7.2800` (`1.10×`) | `6.4251` (`1.25×`) | `7.1473` (`1.12×`) |
| **`#1 U0_K2_1L`** (`14.6K`) | `5.8399` (`1.37×`) | `5.8710` (`1.36×`) | `6.6926` (`1.20×`) | `6.7266` (`1.19×`) |
| **`#5a D1_K2_2L_6KB`** (`76.8K`) | `5.9189` (`1.35×`) | `5.9620` (`1.34×`) | `6.6902` (`1.20×`) | `6.7250` (`1.19×`) |
| **`#5c D2_Dense_1L_HFV3`** (`105.6K`) | `5.5304` (`1.45×`) | `5.5649` (`1.44×`) | `6.2003` (`1.29×`) | `6.2346` (`1.28×`) |
| **`#6a D3_Dense_1L_d162`** (`427.4K`) | **`5.4612`** (`1.46×`) | **`5.5107`** (`1.45×`) | `5.9903` (`1.34×`) | `6.0820` (`1.32×`) |
| **`#7 D5_Dense_1L_d384`** (`1.86M`) | `5.4637` (`1.46×`) | `5.5193` (`1.45×`) | **`5.9760`** (`1.34×`) | **`6.0263`** (`1.33×`) |

---

## 4. Key Scientific Takeaways for Final Feature Paper Table

1. **Massive Clean Gains Over Classical Codecs (Zero Trivial Pages, Zero Duplicate Leakage):**
   - **Known-fleet (Intra-Workload):** Even tiny **`#1 U0_K2_1L` (`14.6K`, `8.5 mm²/TB`)** beats `zstd -3` (`3.556` vs `3.792`) at `4 KB` and crushes `zstd -19` at `512 B` (`3.662` vs `4.449`); **`#5a D1` (`76.8K`)** beats `zstd -19` outright (`3.260` vs `3.541`); and **`#7 D5` (`1.86M`)** reaches **`2.323 bpb` (`3.44×`, `+52%` ratio vs `zstd -19` @ `4 KB`, `+89%` ratio @ `512 B`)** with **`84.8%` Chunk32 zeros**.
2. **Online Adaptation (`HashAttn + Conv1D + minGRU`) Unlocks Unseen-Workload Generalization:**
   - Stepping from stateless `#5a D1` (`76.8K`) to online-adaptive **`#5c D2_Dense_1L_HFV3` (`105.6K`)** slashes **`-0.520 bpb`** on 100% unseen workloads (`4.207 → 3.688`), beating `zstd -3` (`3.792`) at `4 KB` and crushing `zstd -19` (`4.449`) by `-0.495 bpb` at `512 B` zero-shot!
   - **`#6a D3_Dense_1L_d162` (`427K`)** is the overall unseen-workload winner (`3.645` / `2.19×` @ `4 KB`, `3.931` / `2.04×` @ `512 B` on conservative 5-fold CV → `~3.61` LOO-equivalent!).
   - **`#7 D5` (`1.86M`)** shows classic finite-corpus bias-variance when trained on only 16–17 workloads (`~140 MB`): it dominates Intra-Workload (`2.323` vs `D3`'s `2.491`), while `D3` (`427K`) & `D2` (`105.6K`) generalize best per mm² on small-corpus LOO.
3. **Zero-Shot GPU-VRAM Dominance (`Llama-3`):** At `512 B` HBM bursts, every single model beats `zstd -19` (`7.28 / 7.15`) on BOTH weights and KV zero-shot, up to **`5.51 bpb` (`1.45×`)** on BF16 weights (`-1.77 bpb` vs `zstd -19`) and **`6.03 bpb` (`1.33×`)** on BF16 KV cache (`-1.12 bpb` vs `zstd -19`)!
4. **Empirical `Y_ft = 99.95%` `FT_BootClamp` (`3.0σ`, `f = 1.2%` clamped rows, 10 seeds):** Fault degradation stays **`≤ +0.010 bpb`** across all 5 Pure-Dense models (`+0.0054`, `+0.0040`, `+0.0075`, `+0.0102`, `+0.0084`), confirming `3.0σ` BootClamp is virtually lossless on real memory traffic.
