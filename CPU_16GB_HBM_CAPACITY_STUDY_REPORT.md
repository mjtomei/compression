# 16 GB Multi-Core HBM3E Capacity Study (Sealed 10/10 Rev-3 `MIXED_LVT_SLVT` `3.0σ` Silicon)

- **Silicon Lock (`3.0σ`):** `ctrl=fc24591f28e0`, `U0=f7d744c42815`, `D2=9c03221bc9c2`, `32-PC top=b811bf018bf3` (`timing_vt == power_vt == MIXED_LVT_SLVT`, `0` AVFS, explicit `N_VBQ=4` + dirty-DBC reserve, live `%57` `90°C` VCD power).
- **0.70V Clocks & Latencies:** `U0` (`1.50 GHz`) = **195.3 ns** stream / **394.7 ns** AR-16 / **293.0 ns** @ `1.00 GHz` bank-sync; `D2` (`1.40 GHz`) = **393.6 ns** stream / **891.4 ns** AR-16 (`+4 ns` UCIe).
- **0.50V `3.0σ` Clocks & Latencies:** `f_ctrl = 0.3793/0.3897 GHz`, `U0 = 0.6387 GHz` (**458.7 ns**), `D2 = 0.6750 GHz` (**816.3 ns**).
- **Honest Baseline to Beat:** **`Uncomp_2Mode`** (adaptive 64B `DC_1W_64B` + 512B `DC_Q4_UNCOMP`, zero codec).

## 1. Study 1 — 16 GB HBM Multi-Core Capacity Cliff (0.70V Stream + Live `%57` 3nm Watts)

### 1A. CXL 3.0 x16 Backing (`64 GB/s, 300 ns RTT` = `1.0 GB/s/core`)

| Workload (U0/D2 CR) | WS | 2M Hit | 2M 3nm W | Rev3_U0 vs 2M | U0 Hit | U0 3nm W (Duty) | Rev3_D2 vs 2M | D2 Hit | D2 3nm W (Duty) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `columnar_duckdb` (5.8x/7.6x) | 16 GB | 96.7% | 0.92W | **1.40x** | 100.0% | 3.48W (7.6%) | **1.26x** | 100.0% | 12.22W (5.3%) |
| `columnar_duckdb` (5.8x/7.6x) | 24 GB | 90.0% | 0.92W | **3.28x** | 99.7% | 7.37W (22.7%) | **2.30x** | 99.9% | 28.32W (14.8%) |
| `columnar_duckdb` (5.8x/7.6x) | 32 GB | 41.0% | 0.92W | **3.90x** | 98.5% | 9.25W (30.0%) | **2.70x** | 99.1% | 38.82W (20.9%) |
| `columnar_duckdb` (5.8x/7.6x) | 48 GB | 32.5% | 0.92W | **1.33x** | 90.2% | 3.85W (9.0%) | **1.43x** | 90.8% | 20.62W (10.2%) |
| `columnar_duckdb` (5.8x/7.6x) | 64 GB | 26.2% | 0.92W | **1.00x** | 26.2% | 1.53W (0.0%) | **1.00x** | 26.2% | 3.10W (0.0%) |
| `audio_whisper_cpp` (3.0x/4.0x) | 16 GB | 97.2% | 0.92W | **1.22x** | 100.0% | 3.68W (8.4%) | **1.13x** | 100.0% | 12.00W (5.2%) |
| `audio_whisper_cpp` (3.0x/4.0x) | 24 GB | 92.4% | 0.92W | **2.99x** | 99.5% | 7.65W (23.8%) | **2.17x** | 99.8% | 28.09W (14.6%) |
| `audio_whisper_cpp` (3.0x/4.0x) | 32 GB | 88.1% | 0.92W | **3.43x** | 96.7% | 7.87W (24.6%) | **2.88x** | 98.0% | 40.76W (22.0%) |
| `audio_whisper_cpp` (3.0x/4.0x) | 48 GB | 33.2% | 0.92W | **1.18x** | 88.0% | 3.16W (6.3%) | **1.32x** | 89.4% | 15.90W (7.5%) |
| `audio_whisper_cpp` (3.0x/4.0x) | 64 GB | 26.6% | 0.92W | **1.00x** | 26.6% | 1.53W (0.0%) | **1.06x** | 87.1% | 11.28W (4.8%) |
| `llm_q4km_llamacpp` (2.6x/3.6x) | 16 GB | 96.5% | 0.92W | **1.39x** | 99.8% | 4.56W (11.8%) | **1.22x** | 100.0% | 14.97W (6.9%) |
| `llm_q4km_llamacpp` (2.6x/3.6x) | 24 GB | 90.2% | 0.92W | **3.04x** | 98.5% | 8.40W (26.7%) | **2.23x** | 99.4% | 32.06W (16.9%) |
| `llm_q4km_llamacpp` (2.6x/3.6x) | 32 GB | 41.4% | 0.92W | **2.43x** | 95.1% | 6.27W (18.4%) | **2.60x** | 97.1% | 40.18W (21.7%) |
| `llm_q4km_llamacpp` (2.6x/3.6x) | 48 GB | 32.6% | 0.92W | **0.99x** | 86.6% | 3.10W (6.1%) | **1.12x** | 88.2% | 15.91W (7.5%) |
| `llm_q4km_llamacpp` (2.6x/3.6x) | 64 GB | 26.4% | 0.92W | **1.00x** | 26.4% | 1.53W (0.0%) | **1.00x** | 26.4% | 3.10W (0.0%) |
| `gcc_compile` (3.0x/4.1x) | 16 GB | 98.8% | 0.92W | **1.07x** | 100.0% | 2.63W (4.3%) | **1.02x** | 100.0% | 8.10W (2.9%) |
| `gcc_compile` (3.0x/4.1x) | 24 GB | 93.7% | 0.92W | **1.90x** | 99.7% | 5.78W (16.5%) | **1.51x** | 99.8% | 21.10W (10.5%) |
| `gcc_compile` (3.0x/4.1x) | 32 GB | 91.0% | 0.92W | **2.63x** | 99.1% | 8.09W (25.5%) | **1.95x** | 99.7% | 31.12W (16.4%) |
| `gcc_compile` (3.0x/4.1x) | 48 GB | 45.6% | 0.92W | **1.98x** | 94.8% | 7.54W (23.3%) | **2.02x** | 96.1% | 43.43W (23.6%) |
| `gcc_compile` (3.0x/4.1x) | 64 GB | 40.2% | 0.92W | **1.12x** | 89.7% | 4.68W (12.2%) | **1.25x** | 90.9% | 27.53W (14.3%) |
| `gapbs_pr` (2.1x/2.5x) | 16 GB | 95.0% | 0.92W | **1.21x** | 98.9% | 6.95W (21.1%) | **0.93x** | 99.3% | 26.10W (13.5%) |
| `gapbs_pr` (2.1x/2.5x) | 24 GB | 60.2% | 0.92W | **1.42x** | 94.5% | 13.76W (47.5%) | **1.00x** | 60.2% | 3.10W (0.0%) |
| `gapbs_pr` (2.1x/2.5x) | 32 GB | 54.7% | 0.92W | **1.00x** | 54.7% | 1.53W (0.0%) | **1.00x** | 54.7% | 3.10W (0.0%) |
| `gapbs_pr` (2.1x/2.5x) | 48 GB | 46.7% | 0.92W | **1.00x** | 46.7% | 1.53W (0.0%) | **1.00x** | 46.7% | 3.10W (0.0%) |
| `gapbs_pr` (2.1x/2.5x) | 64 GB | 40.6% | 0.92W | **1.00x** | 40.6% | 1.53W (0.0%) | **1.00x** | 40.6% | 3.10W (0.0%) |
| `crypto_aes_sha256` (1.0x/1.0x) | 16 GB | 92.5% | 0.92W | **1.00x** | 92.5% | 1.53W (0.0%) | **0.97x** | 92.4% | 3.10W (0.0%) |
| `crypto_aes_sha256` (1.0x/1.0x) | 24 GB | 50.5% | 0.92W | **1.00x** | 50.5% | 1.53W (0.0%) | **1.00x** | 50.5% | 3.10W (0.0%) |
| `crypto_aes_sha256` (1.0x/1.0x) | 32 GB | 42.2% | 0.92W | **1.00x** | 42.2% | 1.53W (0.0%) | **1.00x** | 42.2% | 3.10W (0.0%) |
| `crypto_aes_sha256` (1.0x/1.0x) | 48 GB | 31.4% | 0.92W | **1.00x** | 31.4% | 1.53W (0.0%) | **1.00x** | 31.4% | 3.10W (0.0%) |
| `crypto_aes_sha256` (1.0x/1.0x) | 64 GB | 25.3% | 0.92W | **1.00x** | 25.3% | 1.53W (0.0%) | **1.00x** | 25.3% | 3.10W (0.0%) |

### 1B. DDR5-4800 8-ch Backing (`128 GB/s, 100 ns RTT` = `2.0 GB/s/core`)

| Workload (U0/D2 CR) | WS | 2M Hit | 2M BkLat | Rev3_U0 vs 2M | U0 3nm W | Rev3_D2 vs 2M | D2 3nm W |
|---|---:|---:|---:|---:|---:|---:|---:|
| `columnar_duckdb` (5.8x/7.6x) | 16 GB | 96.5% | 234 ns | **1.04x** | 3.48W | **0.93x** | 12.17W |
| `columnar_duckdb` (5.8x/7.6x) | 24 GB | 90.0% | 478 ns | **1.72x** | 7.55W | **1.19x** | 28.45W |
| `columnar_duckdb` (5.8x/7.6x) | 32 GB | 41.0% | 435 ns | **2.02x** | 10.13W | **1.32x** | 38.78W |
| `columnar_duckdb` (5.8x/7.6x) | 48 GB | 32.5% | 490 ns | **1.26x** | 6.14W | **1.36x** | 37.67W |
| `columnar_duckdb` (5.8x/7.6x) | 64 GB | 26.2% | 535 ns | **1.00x** | 1.53W | **1.00x** | 3.10W |
| `audio_whisper_cpp` (3.0x/4.0x) | 16 GB | 97.0% | 259 ns | **1.03x** | 3.69W | **0.94x** | 11.99W |
| `audio_whisper_cpp` (3.0x/4.0x) | 24 GB | 92.4% | 477 ns | **1.57x** | 7.90W | **1.12x** | 27.99W |
| `audio_whisper_cpp` (3.0x/4.0x) | 32 GB | 88.1% | 674 ns | **2.24x** | 10.49W | **1.49x** | 41.85W |
| `audio_whisper_cpp` (3.0x/4.0x) | 48 GB | 33.2% | 649 ns | **1.12x** | 4.78W | **1.25x** | 28.66W |
| `audio_whisper_cpp` (3.0x/4.0x) | 64 GB | 26.6% | 713 ns | **1.00x** | 1.53W | **1.00x** | 19.47W |
| `llm_q4km_llamacpp` (2.6x/3.6x) | 16 GB | 96.2% | 246 ns | **0.99x** | 4.60W | **0.85x** | 14.90W |
| `llm_q4km_llamacpp` (2.6x/3.6x) | 24 GB | 90.0% | 511 ns | **1.68x** | 9.08W | **1.15x** | 32.14W |
| `llm_q4km_llamacpp` (2.6x/3.6x) | 32 GB | 41.4% | 481 ns | **1.89x** | 9.88W | **1.32x** | 41.04W |
| `llm_q4km_llamacpp` (2.6x/3.6x) | 48 GB | 32.6% | 549 ns | **0.94x** | 4.68W | **1.07x** | 28.82W |
| `llm_q4km_llamacpp` (2.6x/3.6x) | 64 GB | 26.4% | 601 ns | **1.00x** | 1.53W | **1.00x** | 3.10W |
| `gcc_compile` (3.0x/4.1x) | 16 GB | 98.8% | 188 ns | **1.02x** | 2.67W | **0.96x** | 8.08W |
| `gcc_compile` (3.0x/4.1x) | 24 GB | 93.6% | 288 ns | **1.06x** | 6.01W | **0.84x** | 21.08W |
| `gcc_compile` (3.0x/4.1x) | 32 GB | 91.0% | 424 ns | **1.39x** | 8.42W | **1.00x** | 30.92W |
| `gcc_compile` (3.0x/4.1x) | 48 GB | 45.6% | 368 ns | **1.46x** | 11.12W | **1.00x** | 3.10W |
| `gcc_compile` (3.0x/4.1x) | 64 GB | 40.2% | 399 ns | **1.07x** | 7.85W | **1.00x** | 3.10W |
| `gapbs_pr` (2.1x/2.5x) | 16 GB | 94.8% | 244 ns | **0.90x** | 7.26W | **0.68x** | 26.84W |
| `gapbs_pr` (2.1x/2.5x) | 24 GB | 60.1% | 252 ns | **1.00x** | 1.53W | **1.00x** | 3.10W |
| `gapbs_pr` (2.1x/2.5x) | 32 GB | 54.7% | 276 ns | **1.00x** | 1.53W | **1.00x** | 3.10W |
| `gapbs_pr` (2.1x/2.5x) | 48 GB | 46.7% | 320 ns | **1.00x** | 1.53W | **1.00x** | 3.10W |
| `gapbs_pr` (2.1x/2.5x) | 64 GB | 40.6% | 354 ns | **1.00x** | 1.53W | **1.00x** | 3.10W |
| `crypto_aes_sha256` (1.0x/1.0x) | 16 GB | 90.2% | 268 ns | **1.00x** | 1.53W | **0.98x** | 3.10W |
| `crypto_aes_sha256` (1.0x/1.0x) | 24 GB | 50.5% | 221 ns | **1.00x** | 1.53W | **1.00x** | 3.10W |
| `crypto_aes_sha256` (1.0x/1.0x) | 32 GB | 42.3% | 252 ns | **1.00x** | 1.53W | **1.00x** | 3.10W |
| `crypto_aes_sha256` (1.0x/1.0x) | 48 GB | 31.4% | 294 ns | **1.00x** | 1.53W | **1.00x** | 3.10W |
| `crypto_aes_sha256` (1.0x/1.0x) | 64 GB | 25.3% | 318 ns | **1.00x** | 1.53W | **1.00x** | 3.10W |

### 1C. Dual-CXL 3.0 (`128 GB/s, 300 ns RTT` = `2.0 GB/s/core`)

| Workload | WS | 2M Hit | 2M BkLat | Rev3_U0 vs 2M (3nm W) | Rev3_D2 vs 2M (3nm W) |
|---|---:|---:|---:|---:|---:|
| `columnar_duckdb` | 24 GB | 90.3% | 494 ns | **1.72x** (7.34W) | **1.21x** (28.30W) |
| `columnar_duckdb` | 32 GB | 41.0% | 748 ns | **3.22x** (9.24W) | **2.23x** (38.93W) |
| `columnar_duckdb` | 48 GB | 32.5% | 843 ns | **2.13x** (6.03W) | **2.17x** (35.77W) |
| `columnar_duckdb` | 64 GB | 26.2% | 924 ns | **1.00x** (1.53W) | **1.00x** (3.10W) |
| `audio_whisper_cpp` | 24 GB | 92.5% | 491 ns | **1.56x** (7.68W) | **1.13x** (28.12W) |
| `audio_whisper_cpp` | 32 GB | 88.1% | 680 ns | **1.95x** (9.07W) | **1.46x** (40.72W) |
| `audio_whisper_cpp` | 48 GB | 33.2% | 1142 ns | **1.96x** (4.74W) | **2.17x** (28.38W) |
| `audio_whisper_cpp` | 64 GB | 26.6% | 1277 ns | **1.00x** (1.53W) | **1.77x** (19.35W) |
| `llm_q4km_llamacpp` | 24 GB | 90.2% | 519 ns | **1.59x** (8.46W) | **1.15x** (31.98W) |
| `llm_q4km_llamacpp` | 32 GB | 41.4% | 819 ns | **2.70x** (8.31W) | **2.14x** (40.24W) |
| `llm_q4km_llamacpp` | 48 GB | 32.6% | 951 ns | **1.61x** (4.65W) | **1.82x** (28.62W) |
| `llm_q4km_llamacpp` | 64 GB | 26.4% | 1039 ns | **1.00x** (1.53W) | **1.00x** (3.10W) |
| `gcc_compile` | 24 GB | 93.6% | 399 ns | **1.25x** (5.83W) | **0.99x** (21.17W) |
| `gcc_compile` | 32 GB | 91.0% | 452 ns | **1.37x** (8.12W) | **1.02x** (31.18W) |
| `gcc_compile` | 48 GB | 45.6% | 617 ns | **2.06x** (9.42W) | **1.00x** (3.10W) |
| `gcc_compile` | 64 GB | 40.2% | 676 ns | **1.75x** (7.64W) | **1.00x** (3.10W) |
| `gapbs_pr` | 24 GB | 60.1% | 392 ns | **1.00x** (1.53W) | **1.00x** (3.10W) |
| `gapbs_pr` | 32 GB | 54.8% | 406 ns | **1.00x** (1.53W) | **1.00x** (3.10W) |
| `gapbs_pr` | 48 GB | 46.7% | 428 ns | **1.00x** (1.53W) | **1.00x** (3.10W) |
| `gapbs_pr` | 64 GB | 40.6% | 460 ns | **1.00x** (1.53W) | **1.00x** (3.10W) |
| `crypto_aes_sha256` | 24 GB | 50.5% | 374 ns | **1.00x** (1.53W) | **1.00x** (3.10W) |
| `crypto_aes_sha256` | 32 GB | 42.3% | 379 ns | **1.00x** (1.53W) | **1.00x** (3.10W) |
| `crypto_aes_sha256` | 48 GB | 31.4% | 394 ns | **1.00x** (1.53W) | **1.00x** (3.10W) |
| `crypto_aes_sha256` | 64 GB | 25.3% | 411 ns | **1.00x** (1.53W) | **1.00x** (3.10W) |

## 2. Study 2 — Large 128 MB (3,932-Set, 0.05% DBC/HBM) Scale-Invariance Check

| Workload | WS (16GB equiv) | 8MB Slice Rev3_U0 | 128MB Slice Rev3_U0 | 8MB Slice Rev3_D2 | 128MB Slice Rev3_D2 | 128MB Sets |
|---|---:|---:|---:|---:|---:|---:|
| `llm_q4km_llamacpp` | 32 GB | 2.43x | **2.36x** | 2.60x | **2.10x** | 3,932 |
| `llm_q4km_llamacpp` | 48 GB | 0.99x | **1.00x** | 1.12x | **1.05x** | 3,932 |
| `audio_whisper_cpp` | 32 GB | 3.43x | **2.96x** | 2.88x | **2.41x** | 3,932 |
| `audio_whisper_cpp` | 48 GB | 1.18x | **1.12x** | 1.32x | **1.24x** | 3,932 |

## 3. Study 3 — All 21 Real CPU Traces (Full 4,096-Record Pass 1, 1.0x -> 4.0x)

| Tier | Oversub | Uncomp_2M vs DM | Locked_U0 vs 2M | Rev3_U0 vs 2M (min..max, 3nm W) | Locked_D2 vs 2M | Rev3_D2 vs 2M (min..max, 3nm W) |
|---|---:|---:|---:|---:|---:|---:|
| `cxl3_64gbs` | 1.0x | 1.104x | 1.285x | **1.234x** (1.00..7.36x, 3.75W) | 1.210x | **1.216x** (1.00..6.78x, 10.72W) |
| `cxl3_64gbs` | 2.0x | 1.000x | 0.969x | **1.164x** (1.00..5.84x, 2.40W) | 0.972x | **1.165x** (1.00..5.24x, 9.17W) |
| `cxl3_64gbs` | 3.0x | 1.000x | 0.781x | **1.016x** (1.00..1.40x, 1.64W) | 0.810x | **1.089x** (1.00..2.81x, 5.95W) |
| `cxl3_64gbs` | 4.0x | 1.000x | 0.738x | **1.000x** (1.00..1.00x, 1.53W) | 0.743x | **1.010x** (1.00..1.23x, 3.74W) |
| `ddr5_128gbs` | 1.0x | 1.077x | 0.881x | **1.087x** (0.80..3.41x, 3.11W) | 0.777x | **1.047x** (0.81..3.16x, 7.20W) |
| `ddr5_128gbs` | 2.0x | 1.000x | 0.850x | **1.108x** (1.00..3.33x, 2.75W) | 0.821x | **1.087x** (1.00..2.43x, 8.83W) |
| `ddr5_128gbs` | 3.0x | 1.000x | 0.748x | **1.011x** (1.00..1.25x, 1.75W) | 0.761x | **1.060x** (1.00..2.10x, 7.62W) |
| `ddr5_128gbs` | 4.0x | 1.002x | 0.719x | **1.000x** (1.00..1.00x, 1.53W) | 0.716x | **1.005x** (1.00..1.10x, 4.39W) |

## 4. Study 4 — Post-Signoff Silicon Sensitivities (32 GB Working Set on 16 GB HBM)

### 4A–4C. AR-16 Worst-Case Decode, `1.00 GHz` Bank-Sync, and Sealed `0.50V 3.0σ` Rail

| Corner | Tier | Workload | Rev3_U0 vs 2M | U0 3nm W (IPC/W) | Rev3_D2 vs 2M | D2 3nm W (IPC/W) |
|---|---|---|---:|---:|---:|---:|
| `070v_ar16_worst` | `cxl3_64gbs` | `columnar_duckdb` | **2.68x** | 12.38W (2.8) | **1.39x** | 42.95W (0.4) |
| `070v_ar16_worst` | `cxl3_64gbs` | `audio_whisper_cpp` | **2.82x** | 12.22W (2.4) | **1.49x** | 44.72W (0.3) |
| `070v_ar16_worst` | `cxl3_64gbs` | `llm_q4km_llamacpp` | **2.30x** | 10.65W (2.5) | **1.37x** | 43.47W (0.4) |
| `070v_ar16_worst` | `cxl3_64gbs` | `gcc_compile` | **1.86x** | 10.27W (4.0) | **1.05x** | 35.38W (0.7) |
| `070v_ar16_worst` | `ddr5_128gbs` | `columnar_duckdb` | **1.33x** | 12.38W (2.9) | **1.00x** | 3.10W (8.8) |
| `070v_ar16_worst` | `ddr5_128gbs` | `audio_whisper_cpp` | **1.51x** | 12.76W (2.5) | **1.00x** | 3.10W (6.8) |
| `070v_ar16_worst` | `ddr5_128gbs` | `llm_q4km_llamacpp` | **1.34x** | 12.20W (2.7) | **1.00x** | 3.10W (7.8) |
| `070v_ar16_worst` | `ddr5_128gbs` | `gcc_compile` | **0.96x** | 10.41W (4.0) | **1.00x** | 3.10W (14.0) |
| `070v_1ghz_banksync` | `cxl3_64gbs` | `columnar_duckdb` | **3.24x** | 8.16W (5.2) | **2.09x** | 30.28W (0.9) |
| `070v_1ghz_banksync` | `cxl3_64gbs` | `audio_whisper_cpp` | **3.18x** | 7.70W (4.3) | **2.23x** | 32.11W (0.7) |
| `070v_1ghz_banksync` | `cxl3_64gbs` | `llm_q4km_llamacpp` | **2.38x** | 6.44W (4.3) | **2.04x** | 31.52W (0.8) |
| `070v_1ghz_banksync` | `cxl3_64gbs` | `gcc_compile` | **2.21x** | 6.90W (7.1) | **1.54x** | 24.74W (1.4) |
| `070v_1ghz_banksync` | `ddr5_128gbs` | `columnar_duckdb` | **1.63x** | 8.45W (5.2) | **1.02x** | 30.38W (0.9) |
| `070v_1ghz_banksync` | `ddr5_128gbs` | `audio_whisper_cpp` | **1.84x** | 8.79W (4.4) | **1.14x** | 32.29W (0.7) |
| `070v_1ghz_banksync` | `ddr5_128gbs` | `llm_q4km_llamacpp` | **1.60x** | 8.46W (4.6) | **1.00x** | 3.10W (7.8) |
| `070v_1ghz_banksync` | `ddr5_128gbs` | `gcc_compile` | **1.16x** | 7.01W (7.2) | **1.00x** | 3.10W (14.0) |
| `050v_3p0s_sealed` | `cxl3_64gbs` | `columnar_duckdb` | **2.37x** | 2.66W (11.7) | **1.49x** | 10.17W (1.9) |
| `050v_3p0s_sealed` | `cxl3_64gbs` | `audio_whisper_cpp` | **2.53x** | 2.70W (9.8) | **1.59x** | 10.76W (1.5) |
| `050v_3p0s_sealed` | `cxl3_64gbs` | `llm_q4km_llamacpp` | **2.20x** | 2.56W (10.1) | **1.46x** | 10.60W (1.6) |
| `050v_3p0s_sealed` | `cxl3_64gbs` | `gcc_compile` | **1.67x** | 2.23W (16.5) | **1.12x** | 8.48W (2.9) |
| `050v_3p0s_sealed` | `ddr5_128gbs` | `columnar_duckdb` | **1.19x** | 2.66W (11.9) | **1.00x** | 1.19W (22.5) |
| `050v_3p0s_sealed` | `ddr5_128gbs` | `audio_whisper_cpp` | **1.33x** | 2.78W (10.0) | **1.00x** | 1.19W (17.5) |
| `050v_3p0s_sealed` | `ddr5_128gbs` | `llm_q4km_llamacpp` | **1.19x** | 2.71W (10.6) | **1.00x** | 1.19W (20.3) |
| `050v_3p0s_sealed` | `ddr5_128gbs` | `gcc_compile` | **0.86x** | 2.26W (16.5) | **1.00x** | 1.19W (36.3) |

### 4D. Live 3-Phase Dynamic Global Stack Quorum (`Whisper -> AES -> DuckDB` @ 32 GB)

| Tier | Policy | vs `Uncomp_2Mode_Dyn` | Mode Switches | Time Frac (DM / Comp / Uncomp) | 3nm Power | IPC/W (3nm) |
|---|---|---:|---:|---|---:|---:|
| `cxl3_64gbs` | `Uncomp_2Mode_Dyn` | **1.00x** | 1 | 78% / 0% / 22% | 0.92W | 11.8 |
| `cxl3_64gbs` | `Locked_U0` | **0.87x** | 0 | 0% / 100% / 0% | 3.14W | 3.0 |
| `cxl3_64gbs` | `Rev3_U0_Dyn` | **0.96x** | 5 | 56% / 38% / 5% | 2.15W | 4.9 |
| `cxl3_64gbs` | `Locked_D2` | **0.90x** | 0 | 0% / 100% / 0% | 14.64W | 0.7 |
| `cxl3_64gbs` | `Rev3_D2_Dyn` | **0.96x** | 6 | 55% / 40% / 5% | 7.24W | 1.4 |
| `ddr5_128gbs` | `Uncomp_2Mode_Dyn` | **1.00x** | 1 | 78% / 0% / 22% | 0.92W | 24.3 |
| `ddr5_128gbs` | `Locked_U0` | **0.84x** | 0 | 0% / 100% / 0% | 4.78W | 4.0 |
| `ddr5_128gbs` | `Rev3_U0_Dyn` | **0.94x** | 5 | 56% / 33% / 11% | 2.67W | 7.9 |
| `ddr5_128gbs` | `Locked_D2` | **0.86x** | 0 | 0% / 100% / 0% | 26.02W | 0.7 |
| `ddr5_128gbs` | `Rev3_D2_Dyn` | **0.95x** | 4 | 49% / 40% / 11% | 11.69W | 1.8 |
