# Task Brief for `%56` (`hbm-cap-sim`): Dual-Mode Literature Predictors (`Chunk Set-Dueling` vs `Overfetch-Extended GCP`) with Real `64 MB`-Chunk Flush Overhead

**Owner:** `%56` (`hbm-cap-sim`)  
**Requested by:** Matt via `%39` (`arch-sim-lead`)  
**CRITICAL PROTOCOL:**
- **DO NOT** run `tmux send-keys` into `%39`! When finished, simply touch `/home/matt/compression/results/.dualmode_pred_done` (and print your final summary in your own pane).
- **DO NOT** overwrite any prior `.cpp`, `.so`, `.json`, or `.md` files! Create NEW versioned files listed below.
- Keep CPU usage `<= 4` workers and `< 4 GB` RAM.

---

## Goal
Build and run a hardware-faithful C++ dual-mode HBM3E DRAM-Cache simulator evaluating **Option 2 (Coarse-Grained Dual-Mode: `Q4_SetDuel_K1_K4` `#5c D2` ↔ `Uncomp_HBMCache_64B_1way + SD`)** under **BOTH published literature predictors**, including **real chunk-switch dirty-line writeback flush overhead** and **cold-refill cost after switch**:

1. **Predictor A — Chunk-Level Set-Dueling (`Qureshi et al., ISCA '07 DIP` / `Chou et al., ISCA '15 BEAR`):**
   - Partition the cache into `N_CHUNKS = 32` independent chunks (`chunk_id = splitmix64((addr >> 12) >> 4) % N_CHUNKS`, so every `64 KB` region / `4 KB` page maps cleanly to one exact chunk in both modes, and every chunk has `>= 1` `32 KB` `Q4` set across all 21 WLs × 4 tiers—recall min `Q4` sets at `3.0×` is `37`!).
   - Dedicate `2` permanent Leader Chunks (`ch = 0` locked in `MODE_1W64`, `ch = 1` locked in `MODE_Q4`) and `30` Follower Chunks (`ch = 2..31`) that adopt the winning mode!
   - Also run a scaled-leader-fraction check (`2` leaders out of `N_CHUNKS = 32`, AND record the follower-only / `576`-chunk scaled overhead since real `36 GB` HBM has `2/576 = 0.35%` leader capacity vs `2/32 = 6.25%`!).
   - Drive a single **`10`-bit `PSEL` saturating counter** (`0..1023`, init `512`, hysteresis band e.g. switch to `Q4` when `PSEL >= 544`, switch to `1w_64B` when `PSEL <= 480`) updated on Leader Chunk accesses by **total measured memory service cost** (exact simulated latency contribution in nanoseconds or cycles: `backing_fetch_ns + backing_evict_xfer_ns + decode_ns + tag_probe_ns` on each leader access — normalized per access or per leader event so both leaders are compared apples-to-apples!).
     - *Check carefully:* Because both leaders receive an equal statistical share (`1/32`) of accesses via `splitmix64`, incrementing `PSEL` by `cost_units` on `Leader_1W64` misses/events and decrementing by `cost_units` on `Leader_Q4` misses/decode/events directly measures which mode has **lower total stall time** (capturing capacity misses saved, `512 B` overfetch BW/latency, `68 ns` decode latency, AND DDR5 vs. CXL RTT/BW automatically with ZERO magic `CR` thresholds!).

2. **Predictor B — Overfetch-Extended Global Compression Predictor (`Alameldeen & Wood, ISCA '04 GCP`):**
   - Zero leader chunks! All `32` chunks run in the active mode (`MODE_Q4` or `MODE_1W64`).
   - Implement the classic **Alameldeen & Wood ISCA '04 GCP** saturating counter + shadow-tag avoided-miss tracking, extended for `512 B` vs `64 B` granularity:
     - **When in `MODE_Q4`:**
       - Track an `8`-bit `touched_64b_mask` per resident `512 B` sector (1 byte per `512 B` sector).
       - **Avoided-miss benefit (`+MissPenalty`):** On a hit to a way whose LRU rank exceeds the uncompressed physical capacity (`> 8` uncomp ways / `> used_uncomp_cap`, i.e., a hit that would have missed without compression, or a hit to a `WAY_COMP`/`WAY_ZERO` way), increment `GCP` by `+backing_rtt_ns` (or `+(backing_rtt_ns + 64/bw)`).
       - **Decompression penalty (`-DecompPenalty`):** On a penalized compressed read hit (miss in `16 KB` DBC), decrement `GCP` by `-codec_dec_ns` (`68 ns`).
       - **512 B Overfetch penalty (`-OverfetchPenalty`):** When a `512 B` sector is evicted from `Q4`, count `unused_64b = 8 - popcnt8(touched_64b_mask)`. Decrement `GCP` by `-(unused_64b * 64.0 / backing_bw_gbs) * bw_weight` (plus `512 B` miss-fill RTT/BW queuing penalty when `touched <= 2`).
     - **When in `MODE_1W64` (recovery back to `Q4`):**
       - Maintain a tiny sampled shadow `Q4` tag/metadata tracker (or periodic probe epoch, e.g., `1` sampled `Q4` shadow set per chunk or `2%` shadow sets) so GCP can detect when a workload transitions *back* to a high-compressibility / high-spatial-locality phase and switch `1w_64B → Q4`!
     - Also report **Vanilla GCP (no overfetch term)** as a quick ablation so we can verify quantitatively whether Vanilla ISCA'04 GCP gets fooled by `3.0×` DDR5 `512 B` overfetch!

---

## Real `64 MB`-Chunk Switch & Flush Modeling (NO Cheating!)
- On any Follower Chunk mode transition (`Q4 → 1w_64B` OR `1w_64B → Q4`):
  1. Walk all valid ways in that chunk.
  2. For every dirty line/sector, issue real HBM read bursts (`pcs[pc].issue_dram(...)`), codec decompression if `WAY_COMP`, and real backing-tier writeback (`backing.access(arr_ns, dirty_bytes, true)`), charging `backing_wr_bytes`, `hbm_rd_bursts`, and `chunk_flush_bytes`.
  3. Re-initialize that chunk **EMPTY (cold)** in the target mode so subsequent accesses pay real cold-refill misses!
  4. **Staggered Drain:** Switch at most `1` follower chunk per `drain_stride` accesses (e.g., staggered cleanly across Pass 1 so the other `N_CHUNKS - 1` chunks keep running at full speed with zero global stall!).
- **TWO Evaluation Regimes (both mandatory!):**
  1. **Steady-State Suite (21 real workloads × 4 tiers [`ws_fit_ospage`, `ws_1_0x`, `ws_2_0x`, `ws_3_0x`] × 2 backing tiers [`ddr5`, `cxl3`]):**
     - Match `hbm_dram_cache_ddr5_cxl_sim.cpp` bit-for-bit (`100%` stale pre-filled cache, Pass 0 warmup + Pass 1 timed).
     - Test BOTH initial starting modes: **Start in `Q4`** AND **Start in `1w_64B`** (proving both predictors converge cleanly from *either* starting state, AND measuring exact live mid-Pass-1 flush cost when forced to switch!).
     - Compare side-by-side against locked `Uncomp_HBMCache_64B_1way_SD_K4`, static `Q4_SetDuel_K1_K4_D2`, `Uncomp_4KBTag_SD_K1_K4_Uncomp`, and Oracle `Best(Q4, 1wSD)`.
  2. **Live Dynamic Phase-Change Test (during Pass 1!):**
     - Start Pass 1 with ALL follower chunks initialized in the **WRONG** mode (e.g., `Q4` on `3.0×` DDR5 random/incompressible workloads like `crypto_aes`, `graph_bfs`, `hash_probe`; and `1w_64B` on `1.0×`/`2.0×` CXL compressible workloads like `llm_kv_decode`, `pg_oltp_btree`, `sci_cfd_stencil`).
     - Measure: convergence time (accesses / µs), total flush writeback MB, flush overhead (% IPC loss vs already-converged mode), and final accuracy!

---

## Output Deliverables (New Versioned Files Only)
- Source: `/home/matt/compression/hbm_sys_sim/dram_cache_lazy/hbm_dram_cache_dualmode_pred_sim.cpp` + `.so`
- Runner: `/home/matt/compression/hbm_sys_sim/dram_cache_lazy/run_dualmode_pred_study.py`
- JSON: `/home/matt/compression/results/cpu_hbm_dram_cache_dualmode_pred.json`
- Report: `/home/matt/compression/CPU_HBM_DRAM_CACHE_DUALMODE_PRED_REPORT.md`
- Sentinel: `/home/matt/compression/results/.dualmode_pred_done`

Verify `0` NaNs/Infs, backing BW `<= 257 GB/s` (DDR5) and `<= 64.5 GB/s` (CXL 3.0), and verify static `Q4` & static `1w_64B` inside the chunked sim match `results/cpu_hbm_dram_cache_ddr5_vs_cxl_1way_fair.json` within `~1-2%`!
