# Follow-up Task for `%56` (`hbm-cap-sim`): Add Explicit `Compresso (MICRO '18)` `64 B` Baseline Row

**Owner:** `%56` (`hbm-cap-sim`)  
**Protocol:** Do NOT `tmux send-keys` to `%39`; touch `/home/matt/compression/results/.compresso_row_done` when finished. Do NOT overwrite any existing baseline rows—append new versioned Compresso row(s) cleanly.

## Specification
Add explicit **Compresso (Choukse, Erez & Alameldeen, MICRO '18)** DRAM-Cache baseline(s) on all 21 real workloads × 6 tiers × DDR5 (`100 ns, 256 GB/s`) & CXL 3.0 (`300 ns, 64 GB/s`), matching the exact `100%`-stale pre-fill & `K1/K4` Set-Dueling harness of `hbm_dram_cache_ddr5_cxl_sim.cpp`:
1. **`Prior_Compresso_64B_BPC_SD`** (faithful MICRO'18 architecture):
   - **`64 B` cache-line compression unit** (`ext_fixed_blk_bytes = 64`), **modified BPC** (`8 ns` decode latency, `1.7×` codec BW scale) using **`BPC_Buddy`** (`512 B` page-size bin net capacity from `published_baselines_study_large.json`, avg `1.138×` on our 21 real WLs — also run **`Prior_Compresso_64B_BPC_Zsm_SD`** with `BPC_Zsmalloc` avg `1.241×` as an optimistic zero-binning-waste ceiling!).
   - **`1.6%` `4 KB`-page `64 B` metadata** (cached on-chip at the exact same `76%` MTC hit rate as `Q4`, probing `2` bursts = `64 B` from HBM on metadata-cache miss — give Compresso full credit for its 1-access `4 KB`-page metadata cache!).
   - **`K1/K4` Set-Dueling** miss filter (identical to every other prior baseline!).
2. **`Prior_HyComp_64B_SD`** (fair MICRO'15 `64 B` cache-line correction!):
   - Same `64 B` cache-line granularity (`ext_fixed_blk_bytes = 64`, eliminating the `2×` `128 B` overfetch penalty!), `HyComp_Best` ratio (avg `1.433×`), `10 ns` decode, `1.7×` codec BW scale, `K1/K4` Set-Dueling, and `76%` metadata cache hit rate.
3. **`Q4_4KB_FullPage_SD` (Whole-`4 KB` Compression in `Q4`, NO `512 B` Sub-Blocks — 3-Mode Study!):**
   - Run whole-`4 KB` Lazy_Victim `Q4` with `K1/K4` Set-Dueling (fetch & compress full `4 KB` pages on promotion, zero `512 B` sub-sectors, `16 KB/PC` or `32 KB/PC` `4 KB`-DBC — test `32 KB/PC` = 8 decoded `4 KB` pages/PC, matching our `run_hbm_dram_cache_lazy_study.py`!) using the real `4 KB` distributions from `page_byte_dists.npz` (`__4kb`) for BOTH:
     - **`Q4_4KB_FullPage_SD_U0`** (`#1 U0`, `81.1 ns` `4 KB` decode, `U0_K2_1L__<wl>__4kb`, `32 KB/PC` DBC)
     - **`Q4_4KB_FullPage_SD_D2`** (`#5c D2`, `490.0 ns` `4 KB` decode, `D2_Dense_1L_HFV3__<wl>__4kb`, `32 KB/PC` DBC)
   - Evaluate across ALL 21 workloads × 4 main tiers (`ws_fit_ospage`, `ws_1_0x`, `ws_2_0x`, `ws_3_0x`) × DDR5 & CXL 3.0.
   - Compute per-workload winners and geomean for **3-Mode Oracle `Best(1w_64B+SD, Q4_512B_D2, Q4_4KB_D2)`** (and `Q4_4KB_U0`), reporting **exact count & names of workloads where `Q4_4KB_FullPage` beats BOTH `Q4_512B` and `1w_64B+SD`**!
4. Keep `hbm_dram_cache_ddr5_cxl_sim.cpp` backward-compatible (all 17 prior rows bit-for-bit unchanged; write a clean versioned extension or standalone runner) and output into `/home/matt/compression/results/cpu_hbm_dram_cache_compresso_4kb_addendum.json` + `/home/matt/compression/CPU_HBM_DRAM_CACHE_COMPRESSO_4KB_ADDENDUM.md` so prior JSONs remain 100% intact.
5. Verify `0` NaNs/Infs and backing BW within `<= 257 GB/s` (DDR5) / `<= 64.5 GB/s` (CXL 3.0), then touch `/home/matt/compression/results/.compresso_row_done`.
