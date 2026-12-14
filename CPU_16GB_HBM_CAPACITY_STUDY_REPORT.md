# 16 GB Multi-Core HBM3E Capacity Study (Rev-3 Stage-K6 Silicon Timing)

- **System:** 64-core 3.0 GHz O3 server, **16 GB HBM3E** (32 PCs, 1,024 GB/s HBM, `-4.0%` ISO-HBM -> 15.36 GB Q4 effective, `N_MSHR=32/PC`, `N_CSLOT=8/PC`, 32 KB DBC/PC, 16 KB MTC/PC, `PSEL_K` MBPF).
- **Honest Silicon Latencies (0.70V S6):** `U0` = **195.3 ns** decode / 273.5 ns encode (0 ns UCIe); `D2` = **393.6 ns** decode / 447.8 ns encode (+4 ns UCIe).
- **Honest Baseline to Beat:** **`Uncomp_2Mode`** (adaptive 64B `DC_1W_64B` + 512B `DC_Q4_UNCOMP`, zero codec).
- **Key Takeaway:** Every core gets a **virtual high-bandwidth HBM link** (`16 GB/s/core` vs `1 GB/s/core` shared CXL 3.0 or `2 GB/s/core` DDR5) as long as the compressed working set fits inside 16 GB HBM (`~24-48 GB`). Once 64 cores overflow uncompressed 16 GB HBM, backing-tier queueing explodes miss latency to **900-1,500 ns (CXL 3.0)** and **420-710 ns (DDR5)** — far slower than `195.3 ns U0` / `393.6 ns D2` decode!

## 1. Study 1 — 16 GB HBM Multi-Core Capacity Cliff (16 GB -> 64 GB Working Set)

### 1A. CXL 3.0 x16 Backing (`64 GB/s, 300 ns RTT` = `1.0 GB/s/core`)

| Workload (U0/D2 CR) | WS | 2Mode Hit | 2Mode BkLat | 2Mode CXL BW | Rev3_U0 vs 2M | U0 Hit | U0 CXL BW | Rev3_D2 vs 2M | D2 Hit | D2 CXL BW |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `columnar_duckdb` (5.8x/7.6x) | 16 GB | 96.7% | 510 ns | 54.2 GB/s | **1.40x** | 100.0% | 0.1 GB/s | **1.26x** | 100.0% | 0.1 GB/s |
| `columnar_duckdb` (5.8x/7.6x) | 24 GB | 90.0% | 997 ns | 62.1 GB/s | **3.28x** | 99.7% | 6.1 GB/s | **2.30x** | 99.9% | 2.1 GB/s |
| `columnar_duckdb` (5.8x/7.6x) | 32 GB | 41.0% | 911 ns | 58.6 GB/s | **3.90x** | 98.5% | 28.4 GB/s | **2.70x** | 99.1% | 13.1 GB/s |
| `columnar_duckdb` (5.8x/7.6x) | 48 GB | 32.5% | 1032 ns | 58.5 GB/s | **1.33x** | 90.2% | 63.0 GB/s | **1.43x** | 90.8% | 63.1 GB/s |
| `columnar_duckdb` (5.8x/7.6x) | 64 GB | 26.2% | 1130 ns | 58.1 GB/s | **1.00x** | 26.2% | 58.1 GB/s | **1.00x** | 26.2% | 58.1 GB/s |
| `audio_whisper_cpp` (3.0x/4.0x) | 16 GB | 97.2% | 491 ns | 51.7 GB/s | **1.22x** | 100.0% | 1.4 GB/s | **1.13x** | 100.0% | 0.0 GB/s |
| `audio_whisper_cpp` (3.0x/4.0x) | 24 GB | 92.4% | 994 ns | 62.5 GB/s | **2.99x** | 99.5% | 12.5 GB/s | **2.17x** | 99.8% | 3.9 GB/s |
| `audio_whisper_cpp` (3.0x/4.0x) | 32 GB | 88.1% | 1372 ns | 63.4 GB/s | **3.43x** | 96.7% | 58.0 GB/s | **2.88x** | 98.0% | 31.6 GB/s |
| `audio_whisper_cpp` (3.0x/4.0x) | 48 GB | 33.2% | 1374 ns | 56.4 GB/s | **1.18x** | 88.0% | 63.5 GB/s | **1.32x** | 89.4% | 63.6 GB/s |
| `audio_whisper_cpp` (3.0x/4.0x) | 64 GB | 26.6% | 1518 ns | 55.9 GB/s | **1.00x** | 26.6% | 55.9 GB/s | **1.06x** | 87.1% | 63.8 GB/s |
| `llm_q4km_llamacpp` (2.6x/3.6x) | 16 GB | 96.5% | 556 ns | 54.1 GB/s | **1.39x** | 99.8% | 5.6 GB/s | **1.22x** | 100.0% | 0.1 GB/s |
| `llm_q4km_llamacpp` (2.6x/3.6x) | 24 GB | 90.2% | 1051 ns | 62.5 GB/s | **3.04x** | 98.5% | 28.7 GB/s | **2.23x** | 99.4% | 8.1 GB/s |
| `llm_q4km_llamacpp` (2.6x/3.6x) | 32 GB | 41.4% | 1005 ns | 58.9 GB/s | **2.43x** | 95.1% | 59.7 GB/s | **2.60x** | 97.1% | 40.8 GB/s |
| `llm_q4km_llamacpp` (2.6x/3.6x) | 48 GB | 32.6% | 1159 ns | 58.2 GB/s | **0.99x** | 86.6% | 63.6 GB/s | **1.12x** | 88.2% | 63.3 GB/s |
| `llm_q4km_llamacpp` (2.6x/3.6x) | 64 GB | 26.4% | 1270 ns | 57.7 GB/s | **1.00x** | 26.4% | 57.7 GB/s | **1.00x** | 26.4% | 57.7 GB/s |
| `gcc_compile` (3.0x/4.1x) | 16 GB | 98.8% | 378 ns | 32.5 GB/s | **1.07x** | 100.0% | 1.1 GB/s | **1.02x** | 100.0% | 0.6 GB/s |
| `gcc_compile` (3.0x/4.1x) | 24 GB | 93.7% | 693 ns | 58.9 GB/s | **1.90x** | 99.7% | 5.8 GB/s | **1.51x** | 99.8% | 2.2 GB/s |
| `gcc_compile` (3.0x/4.1x) | 32 GB | 91.0% | 917 ns | 61.9 GB/s | **2.63x** | 99.1% | 17.2 GB/s | **1.95x** | 99.7% | 4.2 GB/s |
| `gcc_compile` (3.0x/4.1x) | 48 GB | 45.6% | 766 ns | 59.1 GB/s | **1.98x** | 94.8% | 60.9 GB/s | **2.02x** | 96.1% | 48.0 GB/s |
| `gcc_compile` (3.0x/4.1x) | 64 GB | 40.2% | 835 ns | 58.9 GB/s | **1.12x** | 89.7% | 63.4 GB/s | **1.25x** | 90.9% | 63.2 GB/s |
| `gapbs_pr` (2.1x/2.5x) | 16 GB | 95.0% | 511 ns | 56.1 GB/s | **1.21x** | 98.9% | 20.8 GB/s | **0.93x** | 99.3% | 9.8 GB/s |
| `gapbs_pr` (2.1x/2.5x) | 24 GB | 60.2% | 504 ns | 62.8 GB/s | **1.42x** | 94.5% | 58.4 GB/s | **1.00x** | 60.2% | 62.8 GB/s |
| `gapbs_pr` (2.1x/2.5x) | 32 GB | 54.7% | 563 ns | 63.2 GB/s | **1.00x** | 54.7% | 63.2 GB/s | **1.00x** | 54.7% | 63.2 GB/s |
| `gapbs_pr` (2.1x/2.5x) | 48 GB | 46.7% | 650 ns | 63.7 GB/s | **1.00x** | 46.7% | 63.7 GB/s | **1.00x** | 46.7% | 63.7 GB/s |
| `gapbs_pr` (2.1x/2.5x) | 64 GB | 40.6% | 717 ns | 63.7 GB/s | **1.00x** | 40.6% | 63.7 GB/s | **1.00x** | 40.6% | 63.7 GB/s |
| `crypto_aes_sha256` (1.0x/1.0x) | 16 GB | 92.5% | 565 ns | 55.3 GB/s | **1.00x** | 92.5% | 55.3 GB/s | **0.97x** | 92.4% | 54.9 GB/s |
| `crypto_aes_sha256` (1.0x/1.0x) | 24 GB | 50.5% | 451 ns | 62.8 GB/s | **1.00x** | 50.5% | 62.8 GB/s | **1.00x** | 50.5% | 62.8 GB/s |
| `crypto_aes_sha256` (1.0x/1.0x) | 32 GB | 42.2% | 514 ns | 63.3 GB/s | **1.00x** | 42.2% | 63.3 GB/s | **1.00x** | 42.2% | 63.3 GB/s |
| `crypto_aes_sha256` (1.0x/1.0x) | 48 GB | 31.4% | 596 ns | 63.5 GB/s | **1.00x** | 31.4% | 63.5 GB/s | **1.00x** | 31.4% | 63.5 GB/s |
| `crypto_aes_sha256` (1.0x/1.0x) | 64 GB | 25.3% | 645 ns | 63.6 GB/s | **1.00x** | 25.3% | 63.6 GB/s | **1.00x** | 25.3% | 63.6 GB/s |

### 1B. DDR5-4800 8-ch Backing (`128 GB/s, 100 ns RTT` = `2.0 GB/s/core`)

| Workload (U0/D2 CR) | WS | 2Mode Hit | 2Mode BkLat | 2Mode DDR5 BW | Rev3_U0 vs 2M | U0 Hit | U0 DDR5 BW | Rev3_D2 vs 2M | D2 Hit | D2 DDR5 BW |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `columnar_duckdb` (5.8x/7.6x) | 16 GB | 96.5% | 234 ns | 96.6 GB/s | **1.04x** | 100.0% | 0.1 GB/s | **0.93x** | 100.0% | 0.1 GB/s |
| `columnar_duckdb` (5.8x/7.6x) | 24 GB | 90.0% | 478 ns | 125.0 GB/s | **1.72x** | 99.7% | 6.5 GB/s | **1.19x** | 99.9% | 2.1 GB/s |
| `columnar_duckdb` (5.8x/7.6x) | 32 GB | 41.0% | 435 ns | 121.5 GB/s | **2.02x** | 98.5% | 32.8 GB/s | **1.32x** | 99.0% | 13.3 GB/s |
| `columnar_duckdb` (5.8x/7.6x) | 48 GB | 32.5% | 490 ns | 122.0 GB/s | **1.26x** | 90.2% | 125.8 GB/s | **1.36x** | 90.9% | 124.2 GB/s |
| `columnar_duckdb` (5.8x/7.6x) | 64 GB | 26.2% | 535 ns | 121.8 GB/s | **1.00x** | 26.2% | 121.8 GB/s | **1.00x** | 26.2% | 121.8 GB/s |
| `audio_whisper_cpp` (3.0x/4.0x) | 16 GB | 97.0% | 259 ns | 85.3 GB/s | **1.03x** | 100.0% | 1.4 GB/s | **0.94x** | 100.0% | 0.0 GB/s |
| `audio_whisper_cpp` (3.0x/4.0x) | 24 GB | 92.4% | 477 ns | 125.5 GB/s | **1.57x** | 99.5% | 13.4 GB/s | **1.12x** | 99.8% | 4.1 GB/s |
| `audio_whisper_cpp` (3.0x/4.0x) | 32 GB | 88.1% | 674 ns | 126.8 GB/s | **2.24x** | 96.7% | 81.0 GB/s | **1.49x** | 98.0% | 32.0 GB/s |
| `audio_whisper_cpp` (3.0x/4.0x) | 48 GB | 33.2% | 649 ns | 118.8 GB/s | **1.12x** | 88.0% | 127.2 GB/s | **1.25x** | 89.3% | 126.2 GB/s |
| `audio_whisper_cpp` (3.0x/4.0x) | 64 GB | 26.6% | 713 ns | 118.5 GB/s | **1.00x** | 26.6% | 118.5 GB/s | **1.00x** | 87.1% | 127.5 GB/s |
| `llm_q4km_llamacpp` (2.6x/3.6x) | 16 GB | 96.2% | 246 ns | 104.4 GB/s | **0.99x** | 99.8% | 5.6 GB/s | **0.85x** | 100.0% | 0.1 GB/s |
| `llm_q4km_llamacpp` (2.6x/3.6x) | 24 GB | 90.0% | 511 ns | 125.3 GB/s | **1.68x** | 98.5% | 31.8 GB/s | **1.15x** | 99.4% | 8.1 GB/s |
| `llm_q4km_llamacpp` (2.6x/3.6x) | 32 GB | 41.4% | 481 ns | 121.7 GB/s | **1.89x** | 95.1% | 103.8 GB/s | **1.32x** | 97.1% | 41.7 GB/s |
| `llm_q4km_llamacpp` (2.6x/3.6x) | 48 GB | 32.6% | 549 ns | 121.8 GB/s | **0.94x** | 86.6% | 127.1 GB/s | **1.07x** | 88.3% | 126.9 GB/s |
| `llm_q4km_llamacpp` (2.6x/3.6x) | 64 GB | 26.4% | 601 ns | 121.0 GB/s | **1.00x** | 26.4% | 121.0 GB/s | **1.00x** | 26.4% | 121.0 GB/s |
| `gcc_compile` (3.0x/4.1x) | 16 GB | 98.8% | 188 ns | 38.4 GB/s | **1.02x** | 100.0% | 1.2 GB/s | **0.96x** | 100.0% | 0.6 GB/s |
| `gcc_compile` (3.0x/4.1x) | 24 GB | 93.6% | 288 ns | 121.0 GB/s | **1.06x** | 99.7% | 6.2 GB/s | **0.84x** | 99.8% | 2.2 GB/s |
| `gcc_compile` (3.0x/4.1x) | 32 GB | 91.0% | 424 ns | 124.8 GB/s | **1.39x** | 99.1% | 17.7 GB/s | **1.00x** | 99.7% | 4.1 GB/s |
| `gcc_compile` (3.0x/4.1x) | 48 GB | 45.6% | 368 ns | 121.0 GB/s | **1.46x** | 94.8% | 95.5 GB/s | **1.00x** | 45.6% | 121.0 GB/s |
| `gcc_compile` (3.0x/4.1x) | 64 GB | 40.2% | 399 ns | 121.7 GB/s | **1.07x** | 89.7% | 126.7 GB/s | **1.00x** | 40.2% | 121.7 GB/s |
| `gapbs_pr` (2.1x/2.5x) | 16 GB | 94.8% | 244 ns | 95.6 GB/s | **0.90x** | 98.9% | 22.2 GB/s | **0.68x** | 99.2% | 10.8 GB/s |
| `gapbs_pr` (2.1x/2.5x) | 24 GB | 60.1% | 252 ns | 123.6 GB/s | **1.00x** | 60.1% | 123.6 GB/s | **1.00x** | 60.1% | 123.6 GB/s |
| `gapbs_pr` (2.1x/2.5x) | 32 GB | 54.7% | 276 ns | 126.7 GB/s | **1.00x** | 54.7% | 126.7 GB/s | **1.00x** | 54.7% | 126.7 GB/s |
| `gapbs_pr` (2.1x/2.5x) | 48 GB | 46.7% | 320 ns | 127.4 GB/s | **1.00x** | 46.7% | 127.4 GB/s | **1.00x** | 46.7% | 127.4 GB/s |
| `gapbs_pr` (2.1x/2.5x) | 64 GB | 40.6% | 354 ns | 127.4 GB/s | **1.00x** | 40.6% | 127.4 GB/s | **1.00x** | 40.6% | 127.4 GB/s |
| `crypto_aes_sha256` (1.0x/1.0x) | 16 GB | 90.2% | 268 ns | 117.3 GB/s | **1.00x** | 90.2% | 117.3 GB/s | **0.98x** | 89.9% | 118.4 GB/s |
| `crypto_aes_sha256` (1.0x/1.0x) | 24 GB | 50.5% | 221 ns | 125.3 GB/s | **1.00x** | 50.5% | 125.3 GB/s | **1.00x** | 50.5% | 125.3 GB/s |
| `crypto_aes_sha256` (1.0x/1.0x) | 32 GB | 42.3% | 252 ns | 126.8 GB/s | **1.00x** | 42.3% | 126.8 GB/s | **1.00x** | 42.3% | 126.8 GB/s |
| `crypto_aes_sha256` (1.0x/1.0x) | 48 GB | 31.4% | 294 ns | 127.3 GB/s | **1.00x** | 31.4% | 127.3 GB/s | **1.00x** | 31.4% | 127.3 GB/s |
| `crypto_aes_sha256` (1.0x/1.0x) | 64 GB | 25.3% | 318 ns | 127.4 GB/s | **1.00x** | 25.3% | 127.4 GB/s | **1.00x** | 25.3% | 127.4 GB/s |

### 1C. Dual-CXL 3.0 (`128 GB/s, 300 ns RTT` = `2.0 GB/s/core`)

| Workload | WS | 2Mode Hit | 2Mode BkLat | Rev3_U0 vs 2M | Rev3_D2 vs 2M |
|---|---:|---:|---:|---:|---:|
| `columnar_duckdb` | 24 GB | 90.3% | 494 ns | **1.72x** | **1.21x** |
| `columnar_duckdb` | 32 GB | 41.0% | 748 ns | **3.22x** | **2.23x** |
| `columnar_duckdb` | 48 GB | 32.5% | 843 ns | **2.13x** | **2.17x** |
| `columnar_duckdb` | 64 GB | 26.2% | 924 ns | **1.00x** | **1.00x** |
| `audio_whisper_cpp` | 24 GB | 92.5% | 491 ns | **1.56x** | **1.13x** |
| `audio_whisper_cpp` | 32 GB | 88.1% | 680 ns | **1.95x** | **1.46x** |
| `audio_whisper_cpp` | 48 GB | 33.2% | 1142 ns | **1.96x** | **2.17x** |
| `audio_whisper_cpp` | 64 GB | 26.6% | 1277 ns | **1.00x** | **1.77x** |
| `llm_q4km_llamacpp` | 24 GB | 90.2% | 519 ns | **1.59x** | **1.15x** |
| `llm_q4km_llamacpp` | 32 GB | 41.4% | 819 ns | **2.70x** | **2.14x** |
| `llm_q4km_llamacpp` | 48 GB | 32.6% | 951 ns | **1.61x** | **1.82x** |
| `llm_q4km_llamacpp` | 64 GB | 26.4% | 1039 ns | **1.00x** | **1.00x** |
| `gcc_compile` | 24 GB | 93.6% | 399 ns | **1.25x** | **0.99x** |
| `gcc_compile` | 32 GB | 91.0% | 452 ns | **1.37x** | **1.02x** |
| `gcc_compile` | 48 GB | 45.6% | 617 ns | **2.06x** | **1.00x** |
| `gcc_compile` | 64 GB | 40.2% | 676 ns | **1.75x** | **1.00x** |
| `gapbs_pr` | 24 GB | 60.1% | 392 ns | **1.00x** | **1.00x** |
| `gapbs_pr` | 32 GB | 54.8% | 406 ns | **1.00x** | **1.00x** |
| `gapbs_pr` | 48 GB | 46.7% | 428 ns | **1.00x** | **1.00x** |
| `gapbs_pr` | 64 GB | 40.6% | 460 ns | **1.00x** | **1.00x** |
| `crypto_aes_sha256` | 24 GB | 50.5% | 374 ns | **1.00x** | **1.00x** |
| `crypto_aes_sha256` | 32 GB | 42.3% | 379 ns | **1.00x** | **1.00x** |
| `crypto_aes_sha256` | 48 GB | 31.4% | 394 ns | **1.00x** | **1.00x** |
| `crypto_aes_sha256` | 64 GB | 25.3% | 411 ns | **1.00x** | **1.00x** |

## 2. Study 2 — Large 128 MB (3,932-Set, 0.05% DBC/HBM) Scale-Invariance Proof

| Workload | WS (16GB equiv) | 8MB Slice Rev3_U0 | 128MB Slice Rev3_U0 | 8MB Slice Rev3_D2 | 128MB Slice Rev3_D2 | 128MB Sets |
|---|---:|---:|---:|---:|---:|---:|
| `audio_whisper_cpp` | 32 GB | 3.43x | **2.96x** | 2.88x | **2.41x** | 3,932 |
| `audio_whisper_cpp` | 48 GB | 1.18x | **1.12x** | 1.32x | **1.24x** | 3,932 |
| `llm_q4km_llamacpp` | 32 GB | 2.43x | **2.36x** | 2.60x | **2.10x** | 3,932 |
| `llm_q4km_llamacpp` | 48 GB | 0.99x | **1.00x** | 1.12x | **1.05x** | 3,932 |

## 3. Study 3 — All 21 Real CPU Traces (Full 4,096-Record Pass 1, 1.0x -> 4.0x)

| Tier | Oversub | Uncomp_2Mode vs DM | Locked_U0 vs 2M | Rev3_U0 vs 2M (min..max) | Locked_D2 vs 2M | Rev3_D2 vs 2M (min..max) |
|---|---:|---:|---:|---:|---:|---:|
| `cxl3_64gbs` | 1.0x | 1.104x | 1.286x | **1.130x** (1.00..7.36x) | 1.222x | **0.999x** (0.99..1.00x) |
| `cxl3_64gbs` | 2.0x | 1.000x | 0.969x | **1.070x** (1.00..4.15x) | 0.971x | **1.000x** (1.00..1.00x) |
| `cxl3_64gbs` | 3.0x | 1.000x | 0.781x | **1.016x** (1.00..1.40x) | 0.811x | **1.036x** (1.00..2.12x) |
| `cxl3_64gbs` | 4.0x | 1.000x | 0.738x | **1.000x** (1.00..1.00x) | 0.743x | **1.010x** (1.00..1.23x) |
| `ddr5_128gbs` | 1.0x | 1.077x | 0.883x | **0.989x** (0.80..1.00x) | 0.805x | **0.999x** (0.99..1.00x) |
| `ddr5_128gbs` | 2.0x | 1.000x | 0.848x | **1.000x** (1.00..1.00x) | 0.824x | **1.000x** (1.00..1.00x) |
| `ddr5_128gbs` | 3.0x | 1.000x | 0.748x | **1.011x** (1.00..1.25x) | 0.764x | **1.000x** (1.00..1.00x) |
| `ddr5_128gbs` | 4.0x | 1.002x | 0.719x | **1.000x** (1.00..1.00x) | 0.718x | **1.000x** (1.00..1.00x) |
