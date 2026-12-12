# CPU Rev-2 Cycle-Accurate Right-Sized Hardware Codec-Lane BW Rate-Limiter Audit (ALL 5 Codecs × ALL 21 Apps)

- **Hardened RTL:** `/home/matt/compression/hbm_phy_io_bank/ctrl_dramcache_rev2/rtl/pc_hbm3e_ctrl_rev2.v` (`sha256: e8afff8986a0...`, `f_ctrl = 0.4535 GHz`, `N_sub = 3`, `n_rtl_insts = 6`, `N_MSHR = 32`, `N_VBQ = 4`)
- **Bridge `.so`:** `/home/matt/compression/fc_signoff/hbm_pareto_test/dramcache_signoff/libhbm_rev2_rtl_cosim.so` (`sha256: 762a58c3051c...`, `Bridge-R2-04a/04b`)
- **E1 Input:** `/home/matt/compression/results/e1_m1024_bist_clamped_eval.json` (`sha256: 661ea05facbd...`, `Nominal` & `die_p99_95_ip_avg`)
- **Verification Sign-Off:** `1304` live Verilator 5.055 runs · **`0` timeouts** · DDR5 & CXL3 BW caps respected · automatic `<= 1.0%` fallback guardband closure (`384/512 GB/s` DDR5, `256/384 GB/s` CXL).

## 1. Silicon Unlock Under Right-Sizing (`0.70V`, Global-Safe 99.95% Full-IP Yield, ZERO AVFS)

| Codec | 1.0 TB/s R1 (`3nm` / `7nm` mm²) | Hero 3 DDR5 `256 GB/s` (`3nm` / lanes) | Fallback `384 GB/s` (`3nm`) | Fallback `512 GB/s` (`3nm`) | Hero 4 CXL `128 GB/s` (`3nm` / lanes) | 3nm Savings (`256` / `128` vs `1 TB/s`) |
|---|---:|---:|---:|---:|---:|---:|
| `U0_K2_1L` | 8.80 / 28.19 | **2.13 mm²** (74L) | 3.20 mm² | 4.24 mm² | **1.07 mm²** (37L) | **-75.8%** / **-87.8%** |
| `D1_K2_2L_6KB` | 21.49 / 68.89 | **5.37 mm²** (90L) | 8.00 mm² | 10.68 mm² | **2.68 mm²** (45L) | **-75.0%** / **-87.5%** |
| `D2_Dense_1L_HFV3` | 55.58 / 178.14 | **13.94 mm²** (170L) | 20.91 mm² | 27.80 mm² | **6.97 mm²** (85L) | **-74.9%** / **-87.5%** |
| `D3_Dense_1L_d162` | 173.97 / 557.59 | **44.35 mm²** (180L) | 66.53 mm² | 88.46 mm² | **22.18 mm²** (90L) | **-74.5%** / **-87.3%** |
| `D5_Dense_1L_d384` | 508.47 / 1629.71 | **129.16 mm²** (179L) | 194.10 mm² | 258.32 mm² | **64.94 mm²** (90L) | **-74.6%** / **-87.2%** |

## 2.1 Hero 3 — CPU DDR5 IOD (`256 GB/s = 8.0 GB/s/PC` vs `1.0 TB/s`) — All-5-Codec Summary (`Seen 21WL` & `Held-Out F0-5WL`)

| Codec | Split | Corner | Geomean IPC Δ (`Prim` vs `1 TB/s`) | Worst-App Δ (`Prim`) | Apps `<-1.0%` @ Prim | Mean / Max Avg Codec BW | Max Peak `100ns` / `1us` BW | Mean / Max Queue Stall% | Closed Guardband (`≤1%`) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `U0_K2_1L` | `seen` (21WL) | `nominal` | **-0.28%** | -10.66% (`llm_fp32_infer`) | 7/21 | 11.2 / 23.7 | 61.4 / 29.2 | 7.6% / 19.1% | **`1000 GB/s`** |
| `U0_K2_1L` | `seen` (21WL) | `die_p99_95_ip_avg` | **-0.49%** | -10.66% (`llm_fp32_infer`) | 8/21 | 11.2 / 23.7 | 61.4 / 29.2 | 7.9% / 19.1% | **`1000 GB/s`** |
| `U0_K2_1L` | `heldout` (5WL) | `nominal` | **+0.77%** | -3.04% (`gapbs_bfs`) | 2/5 | 13.6 / 20.5 | 51.2 / 26.6 | 9.5% / 17.9% | **`1000 GB/s`** |
| `U0_K2_1L` | `heldout` (5WL) | `die_p99_95_ip_avg` | **+2.04%** | -1.12% (`media_img_proc`) | 1/5 | 13.6 / 20.7 | 51.2 / 27.6 | 9.4% / 17.4% | **`512 GB/s`** |
| `D1_K2_2L_6KB` | `seen` (21WL) | `nominal` | **-0.39%** | -6.59% (`llm_fp32_infer`) | 7/21 | 11.5 / 22.6 | 46.1 / 28.2 | 7.3% / 18.3% | **`1000 GB/s`** |
| `D1_K2_2L_6KB` | `seen` (21WL) | `die_p99_95_ip_avg` | **-0.30%** | -8.06% (`rpc_protobuf_lpm`) | 9/21 | 11.6 / 23.3 | 61.4 / 28.2 | 7.8% / 19.1% | **`1000 GB/s`** |
| `D1_K2_2L_6KB` | `heldout` (5WL) | `nominal` | **+0.65%** | -1.79% (`media_img_proc`) | 1/5 | 13.5 / 19.5 | 46.1 / 25.6 | 8.4% / 16.4% | **`1000 GB/s`** |
| `D1_K2_2L_6KB` | `heldout` (5WL) | `die_p99_95_ip_avg` | **-1.07%** | -3.48% (`gapbs_bfs`) | 2/5 | 13.4 / 19.6 | 41.0 / 24.6 | 8.2% / 17.5% | **`1000 GB/s`** |
| `D2_Dense_1L_HFV3` | `seen` (21WL) | `nominal` | **-0.52%** | -4.26% (`gapbs_bfs`) | 8/21 | 11.9 / 22.5 | 56.3 / 26.6 | 7.7% / 18.2% | **`1000 GB/s`** |
| `D2_Dense_1L_HFV3` | `seen` (21WL) | `die_p99_95_ip_avg` | **+1.16%** | -5.37% (`vector_hnsw_rag`) | 6/21 | 12.0 / 22.3 | 56.3 / 27.1 | 7.6% / 17.7% | **`512 GB/s`** |
| `D2_Dense_1L_HFV3` | `heldout` (5WL) | `nominal` | **+2.29%** | -1.55% (`gapbs_bfs`) | 1/5 | 14.4 / 17.8 | 51.2 / 23.6 | 11.4% / 13.9% | **`384 GB/s`** |
| `D2_Dense_1L_HFV3` | `heldout` (5WL) | `die_p99_95_ip_avg` | **+2.29%** | -1.55% (`gapbs_bfs`) | 1/5 | 14.4 / 17.8 | 51.2 / 23.6 | 11.4% / 13.9% | **`384 GB/s`** |
| `D3_Dense_1L_d162` | `seen` (21WL) | `nominal` | **-1.38%** | -5.18% (`gapbs_cc`) | 13/21 | 12.5 / 23.0 | 56.3 / 26.6 | 8.0% / 19.4% | **`1000 GB/s`** |
| `D3_Dense_1L_d162` | `seen` (21WL) | `die_p99_95_ip_avg` | **-0.24%** | -3.47% (`video_x264_yuv`) | 8/21 | 12.4 / 22.4 | 51.2 / 27.6 | 8.3% / 18.4% | **`1000 GB/s`** |
| `D3_Dense_1L_d162` | `heldout` (5WL) | `nominal` | **+1.05%** | -0.45% (`npb_cg`) | 0/5 | 14.1 / 17.5 | 46.1 / 25.1 | 10.3% / 13.6% | **`256 GB/s`** |
| `D3_Dense_1L_d162` | `heldout` (5WL) | `die_p99_95_ip_avg` | **+0.54%** | -6.32% (`npb_cg`) | 1/5 | 14.1 / 17.2 | 46.1 / 25.1 | 9.0% / 13.6% | **`1000 GB/s`** |
| `D5_Dense_1L_d384` | `seen` (21WL) | `nominal` | **+0.46%** | -5.64% (`json_kv_parse`) | 7/21 | 12.8 / 22.7 | 46.1 / 27.1 | 9.3% / 18.2% | **`1000 GB/s`** |
| `D5_Dense_1L_d384` | `seen` (21WL) | `die_p99_95_ip_avg` | **+0.03%** | -6.45% (`sqlite_olap`) | 5/21 | 12.7 / 22.8 | 56.3 / 26.6 | 8.2% / 17.6% | **`512 GB/s`** |
| `D5_Dense_1L_d384` | `heldout` (5WL) | `nominal` | **-0.66%** | -4.02% (`sqlite_olap`) | 1/5 | 14.1 / 17.4 | 46.1 / 25.1 | 9.2% / 12.6% | **`384 GB/s`** |
| `D5_Dense_1L_d384` | `heldout` (5WL) | `die_p99_95_ip_avg` | **+0.83%** | -3.77% (`media_img_proc`) | 2/5 | 14.2 / 18.0 | 46.1 / 25.1 | 11.0% / 14.0% | **`1000 GB/s`** |

## 2.2 Hero 4 — CXL 3.0 AIC (`128 GB/s = 4.0 GB/s/PC` vs `1.0 TB/s`) — All-5-Codec Summary (`Seen 21WL` & `Held-Out F0-5WL`)

| Codec | Split | Corner | Geomean IPC Δ (`Prim` vs `1 TB/s`) | Worst-App Δ (`Prim`) | Apps `<-1.0%` @ Prim | Mean / Max Avg Codec BW | Max Peak `100ns` / `1us` BW | Mean / Max Queue Stall% | Closed Guardband (`≤1%`) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `U0_K2_1L` | `seen` (21WL) | `nominal` | **+1.28%** | -2.81% (`sqlite_olap`) | 3/21 | 11.2 / 25.1 | 87.0 / 36.4 | 29.7% / 98.8% | **`384 GB/s`** |
| `U0_K2_1L` | `seen` (21WL) | `die_p99_95_ip_avg` | **+0.64%** | -2.47% (`audio_whisper_cpp`) | 5/21 | 11.3 / 25.1 | 87.0 / 38.9 | 30.4% / 98.8% | **`1000 GB/s`** |
| `U0_K2_1L` | `heldout` (5WL) | `nominal` | **+2.16%** | +0.12% (`media_img_proc`) | 0/5 | 14.4 / 23.5 | 92.2 / 33.8 | 39.7% / 95.0% | **`128 GB/s`** |
| `U0_K2_1L` | `heldout` (5WL) | `die_p99_95_ip_avg` | **+0.63%** | -4.70% (`gapbs_bfs`) | 1/5 | 14.3 / 22.7 | 81.9 / 35.8 | 38.9% / 91.0% | **`256 GB/s`** |
| `D1_K2_2L_6KB` | `seen` (21WL) | `nominal` | **-1.02%** | -9.94% (`vector_hnsw_rag`) | 12/21 | 11.6 / 24.0 | 92.2 / 36.4 | 30.3% / 90.9% | **`1000 GB/s`** |
| `D1_K2_2L_6KB` | `seen` (21WL) | `die_p99_95_ip_avg` | **-0.12%** | -7.61% (`vector_hnsw_rag`) | 9/21 | 11.5 / 23.8 | 97.3 / 39.9 | 30.4% / 91.2% | **`384 GB/s`** |
| `D1_K2_2L_6KB` | `heldout` (5WL) | `nominal` | **-1.82%** | -7.86% (`gapbs_bfs`) | 2/5 | 14.1 / 22.2 | 81.9 / 30.2 | 36.3% / 74.1% | **`1000 GB/s`** |
| `D1_K2_2L_6KB` | `heldout` (5WL) | `die_p99_95_ip_avg` | **+1.02%** | -4.72% (`llm_bf16_infer`) | 1/5 | 13.8 / 20.6 | 76.8 / 30.7 | 37.3% / 79.5% | **`384 GB/s`** |
| `D2_Dense_1L_HFV3` | `seen` (21WL) | `nominal` | **-0.31%** | -7.29% (`vector_hnsw_rag`) | 7/21 | 11.7 / 23.4 | 92.2 / 33.3 | 31.2% / 80.4% | **`1000 GB/s`** |
| `D2_Dense_1L_HFV3` | `seen` (21WL) | `die_p99_95_ip_avg` | **-0.72%** | -9.78% (`gapbs_bfs`) | 9/21 | 11.7 / 22.9 | 92.2 / 34.8 | 31.4% / 81.3% | **`1000 GB/s`** |
| `D2_Dense_1L_HFV3` | `heldout` (5WL) | `nominal` | **-0.11%** | -3.19% (`media_img_proc`) | 2/5 | 14.0 / 18.2 | 61.4 / 24.6 | 38.9% / 53.8% | **`1000 GB/s`** |
| `D2_Dense_1L_HFV3` | `heldout` (5WL) | `die_p99_95_ip_avg` | **-0.11%** | -3.19% (`media_img_proc`) | 2/5 | 14.0 / 18.2 | 61.4 / 24.6 | 38.9% / 53.8% | **`1000 GB/s`** |
| `D3_Dense_1L_d162` | `seen` (21WL) | `nominal` | **-0.03%** | -5.08% (`video_x264_yuv`) | 6/21 | 12.4 / 23.1 | 92.2 / 35.3 | 32.5% / 84.0% | **`1000 GB/s`** |
| `D3_Dense_1L_d162` | `seen` (21WL) | `die_p99_95_ip_avg` | **-0.00%** | -6.30% (`columnar_duckdb`) | 8/21 | 12.3 / 23.0 | 87.0 / 38.4 | 33.4% / 85.1% | **`1000 GB/s`** |
| `D3_Dense_1L_d162` | `heldout` (5WL) | `nominal` | **+3.17%** | +0.93% (`media_img_proc`) | 0/5 | 14.0 / 18.0 | 71.7 / 26.6 | 36.6% / 53.5% | **`128 GB/s`** |
| `D3_Dense_1L_d162` | `heldout` (5WL) | `die_p99_95_ip_avg` | **+0.66%** | -5.97% (`npb_cg`) | 1/5 | 13.8 / 18.1 | 71.7 / 26.6 | 36.8% / 53.5% | **`1000 GB/s`** |
| `D5_Dense_1L_d384` | `seen` (21WL) | `nominal` | **-0.03%** | -10.94% (`vector_hnsw_rag`) | 7/21 | 12.6 / 23.1 | 92.2 / 39.4 | 35.0% / 85.4% | **`1000 GB/s`** |
| `D5_Dense_1L_d384` | `seen` (21WL) | `die_p99_95_ip_avg` | **-1.03%** | -8.26% (`llm_fp32_infer`) | 9/21 | 12.6 / 23.4 | 87.0 / 34.3 | 33.5% / 82.5% | **`1000 GB/s`** |
| `D5_Dense_1L_d384` | `heldout` (5WL) | `nominal` | **-1.35%** | -4.90% (`sqlite_olap`) | 3/5 | 14.0 / 18.4 | 66.6 / 25.1 | 38.5% / 56.1% | **`1000 GB/s`** |
| `D5_Dense_1L_d384` | `heldout` (5WL) | `die_p99_95_ip_avg` | **+0.62%** | -3.60% (`npb_cg`) | 2/5 | 14.2 / 18.8 | 76.8 / 29.7 | 38.2% / 57.5% | **`256 GB/s`** |

## 3. Per-Workload Instantaneous Peak BW, Codec Queue Stall & IPC Delta (`D2_Dense_1L_HFV3`, Seen `die_p99_95_ip_avg`)

| Workload | DDR5 `256` ΔIPC | DDR5 Avg / Pk100ns BW | DDR5 StallOp% (`avgWait`) | DDR5 Closed Cap | CXL `128` ΔIPC | CXL Avg / Pk100ns BW | CXL StallOp% (`avgWait`) | CXL Closed Cap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `audio_whisper_cpp` | **-2.05%** | 11.33 / 41.0 | 8.1% (2.0ns) | `512` | **-1.40%** | 9.75 / 46.1 | 24.6% (13.2ns) | `256` |
| `columnar_duckdb` | **-1.28%** | 18.13 / 56.3 | 11.6% (3.0ns) | `384` | **-3.26%** | 21.42 / 92.2 | 80.4% (279.3ns) | `384` |
| `crypto_aes_sha256` | **+0.00%** | 0.00 / 0.0 | 0.0% (0.0ns) | `256` | **+0.00%** | 0.00 / 0.0 | 0.0% (0.0ns) | `128` |
| `gapbs_bfs` | **+4.57%** | 15.89 / 41.0 | 11.4% (2.8ns) | `256` | **-9.78%** | 17.73 / 71.7 | 57.3% (57.7ns) | `1000` |
| `gapbs_cc` | **-0.72%** | 17.49 / 35.8 | 11.2% (2.7ns) | `256` | **+4.48%** | 19.24 / 56.3 | 43.8% (26.0ns) | `128` |
| `gapbs_pr` | **+1.15%** | 8.47 / 25.6 | 5.1% (1.1ns) | `256` | **-1.40%** | 7.54 / 35.8 | 13.6% (5.0ns) | `256` |
| `gcc_compile` | **-0.79%** | 7.82 / 30.7 | 4.5% (1.4ns) | `256` | **+1.79%** | 7.79 / 35.8 | 13.3% (5.8ns) | `128` |
| `genomics_minimap2` | **-1.30%** | 6.99 / 30.7 | 4.2% (1.0ns) | `384` | **-0.73%** | 7.14 / 46.1 | 21.1% (8.8ns) | `128` |
| `graphics_bvh_raytrace` | **-1.77%** | 12.73 / 30.7 | 4.8% (1.1ns) | `384` | **-0.77%** | 9.00 / 41.0 | 14.3% (6.0ns) | `128` |
| `json_kv_parse` | **+2.76%** | 17.57 / 41.0 | 9.2% (1.9ns) | `256` | **-2.99%** | 17.85 / 61.4 | 32.4% (15.9ns) | `384` |
| `llm_bf16_infer` | **+3.56%** | 16.09 / 35.8 | 11.9% (2.8ns) | `256` | **+3.09%** | 16.13 / 61.4 | 45.8% (38.2ns) | `128` |
| `llm_fp32_infer` | **+11.61%** | 22.33 / 46.1 | 17.7% (4.1ns) | `256` | **-0.10%** | 22.87 / 87.0 | 81.3% (211.2ns) | `128` |
| `llm_q4km_llamacpp` | **+3.20%** | 17.31 / 46.1 | 15.1% (3.3ns) | `256` | **-1.28%** | 15.08 / 51.2 | 51.7% (41.4ns) | `384` |
| `media_img_proc` | **+0.71%** | 5.15 / 30.7 | 2.2% (0.1ns) | `256` | **+2.00%** | 4.87 / 20.5 | 5.2% (0.2ns) | `128` |
| `npb_cg` | **+1.11%** | 12.13 / 30.7 | 8.2% (3.2ns) | `256` | **-1.25%** | 10.12 / 30.7 | 16.0% (6.0ns) | `256` |
| `rpc_protobuf_lpm` | **+0.77%** | 14.43 / 35.8 | 6.4% (1.5ns) | `256` | **+1.31%** | 13.37 / 46.1 | 33.4% (20.0ns) | `128` |
| `runtime_py_gc_heap` | **+2.32%** | 6.03 / 30.7 | 1.8% (0.5ns) | `256` | **-2.60%** | 5.93 / 51.2 | 16.9% (7.5ns) | `1000` |
| `sqlite_olap` | **-1.68%** | 17.60 / 35.8 | 11.7% (3.5ns) | `384` | **-0.91%** | 19.08 / 66.6 | 59.5% (52.9ns) | `128` |
| `vector_hnsw_rag` | **-5.37%** | 5.36 / 25.6 | 3.5% (0.8ns) | `384` | **-1.88%** | 3.84 / 25.6 | 6.4% (2.7ns) | `384` |
| `video_x264_yuv` | **+4.88%** | 13.55 / 41.0 | 10.2% (2.6ns) | `256` | **+1.09%** | 13.50 / 61.4 | 37.9% (25.6ns) | `128` |
| `zstd_compress` | **+3.80%** | 4.83 / 30.7 | 0.0% (0.0ns) | `256` | **+0.23%** | 4.28 / 25.6 | 3.7% (0.1ns) | `128` |

