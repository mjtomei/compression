# Task for `%56` (`hbm-cap-sim`): Cycle-Accurate Rev-2 Hardware Pipeline Pre-Spec Sweep (CPU DDR5 + CXL 3.0)

**Goal (Matt Directive):** Before sending the unified **Rev-2 Controller Spec** to `%50`, build a **TRUE CYCLE-ACCURATE REV-2 HARDWARE PIPELINE SIMULATOR** (modeling EVERY finite hardware queue, single-port SRAM arbitration, serial `4B+1B` HBM tag probes, real finite `sram_mtc_16kb_6t` / `sram_dbc_16kb_6t` / `sram_mbpf_512b_6t`, strict `-4.0%` ISO-HBM capacity deduction, real `64 MB`-chunk staggered dirty drain, and exact `1 TB/s` Strict Regime-1 codec/bus cap — **ZERO abstract shortcuts, ZERO infinite queues, ZERO free background work!**) and PROVE **EXACTLY** what Rev-2 microarchitecture hits (or beats!) our earlier modeled behavioral performance (`CPU_HBM_DRAM_CACHE_STRICT_R1_REPORT.md`: DDR5 `1.13–1.25×`, CXL 3.0 `1.95–2.55×`, `96–99%` of Oracle!).

## Non-Negotiable Constraints
- **NEVER overwrite prior JSON/MD files** or touch `FULL_FLOW_ASAP7_REPORT.md`!
- Create NEW files ONLY:
  - `/home/matt/compression/hbm_sys_sim/dram_cache_lazy/hbm_dramcache_rev2_cycle_sim.cpp`
  - `/home/matt/compression/hbm_sys_sim/dram_cache_lazy/run_cpu_rev2_prespec_sweep.py`
  - `/home/matt/compression/results/cpu_rev2_prespec_sweep.json`
  - `/home/matt/compression/CPU_REV2_PRESPEC_REPORT.md`
- Host budget: `<= 4` workers, `< 6 GB` RAM (`spark-424d`).
- **DO NOT `tmux send-keys` into `%39`** — touch `/home/matt/compression/results/.cpu_rev2_prespec_done` when complete!

## Exact Cycle-Accurate Rev-2 Hardware Pipeline to Model (Per PC, `32` Real PCs @ `f_ctrl = 1.00 GHz` [`0.70 V` Signed-Off] & `1.20 GHz` Check)

Model EVERY single PC (`p = 0..31`) with exact cycle-level resource occupancy (NOT infinite parallel queues!):
1. **Single-Port SRAM Arbitration per PC (`1` cycle/access):**
   - `sram_mtc_16kb_6t` (`512` entries/PC = `128` sets × `4`-way, exact `16 KB/PC`; scaled cleanly for trace WS so `MTC = 512` total entries across `64` cores OR true `32`-PC `16 KB/PC` — explicitly verify fair trace-scaled `MTC` AND true `32`-PC `DBC` so there is ZERO optimistic cache inflation!).
   - **CRITICAL FAIRNESS CHECK:** Just like our Zero-Shortcut True-Tag v2 (`CPU_HBM_DRAM_CACHE_TRUETAG_V2_DUALMODE_REPORT.md`), keep `MTC` fair (`512` entries total across 64 cores = `8`/core, matching `16 KB/PC × 32 PCs / 64 cores` under full `36 GB` runtime!) AND scale `DBC` honestly (`dbc_entries_total = 32 * (dbc_kb_per_pc * 2)`? NO — a `16 KB/PC` DBC holds `32` `512 B` entries/PC = `1,024` entries across 32 PCs = `16` entries/core; `32 KB/PC` = `2,048` entries across 32 PCs = `32` entries/core! Under a `1.5 MB` trace WS, `1,024 × 512 B = 512 KB` would hold 33% of the trace WS — **SO DO NOT OVER-SIZE DBC RELATIVE TO THE TRACE WS!** Instead, report BOTH:
     - **(a) Strict Trace-Scaled DBC** (`128` entries total = `4×16 KB` = `2` entries/core for `16 KB/PC`, and `256` entries total = `4×32 KB` = `4` entries/core for `32 KB/PC`, matching our Stage-1 Verilator `4`-PC density!), AND
     - **(b) Realistic `8`/core (`512`-entry) vs `16`/core (`1024`-entry) sensitivity** on `audio_whisper`, `gapbs_pr`, `media_img_proc`, `video_x264` so Matt sees ZERO DBC-scaling illusion!).
2. **Split Hit-Under-Miss Pipeline + Finite `N_MSHR` Miss Table per PC:**
   - **Fast Hit Path (`MTC hit` + `DBC hit` / `WAY_UNCOMP hit` / `WAY_ZERO hit`):**
     - `WAY_ZERO` hit: `3` cyc (`0` HBM, `0` codec).
     - `DBC` hit: `4` cyc (`0` HBM, `0` codec; serialized on DBC SRAM port).
     - `WAY_UNCOMP` hit: `MTC (2c)` + serial `4B+1B` HBM tag probe on MTC miss + `2`-burst HBM read (`0` codec).
     - **Non-blocking:** Fast hits execute cleanly even while `1..N_MSHR` DDR5/CXL misses are waiting in flight!
   - **Finite `N_MSHR` Table (`N_MSHR ∈ {1 [Rev-1], 2, 4, 8, 16}` per PC):**
     - When `N_MSHR == 1` (Rev-1 validation anchor!), the PC blocks (`host_req_ready = 0`) until the active miss/decode/lazy-comp finishes — **FIRST verify that `(N_MSHR=1, N_VBQ=0, DBC=16KB, Reheat=OFF)` closely reproduces our real Verilator v2 numbers (`~0.73–1.01×` DDR5, `~1.05–1.32×` CXL)!** That anchors our simulator 100% to real silicon!
     - When `N_MSHR >= 2`, up to `N_MSHR` misses/decodes can be in flight per PC (with exact same-`512B`-block MSHR coalescing/stall, exact HBM3E bank/bus contention, exact DDR5/CXL full-duplex contention, and exact `1 TB/s` = `32 GB/s/PC` Strict Regime-1 codec throughput queue!).
3. **Finite Background Lazy-Victim Compress Queue (`N_VBQ ∈ {0 [Rev-1 sync], 1, 2, 4}` entries/PC) + Critical-Word-First (`CWF`) Serve:**
   - **When `N_VBQ == 0` (Rev-1):** Demanding miss stalls synchronously on `ST_DC_VICTIM_RD → codec_encode → ST_DC_LAZY_HBM_WR` BEFORE serving the CPU!
   - **When `N_VBQ >= 1` + `CWF`:**
     - Each `32 KB` set reserves `1` `512 B` headroom slot (`eff_set_bytes = 32768 - 512`, or triggers background lazy-comp when `free_bytes < 1024 B`).
     - Demanding miss fetches `512 B` from DDR5/CXL, **returns critical `64 B` to CPU immediately on beat 2 (`CWF`)**, writes `512 B` into HBM, and enqueues victim compression into the PC's finite `N_VBQ` queue!
     - Background `VBQ` engine competes for the **EXACT SAME real HBM3E PC bus AND the EXACT SAME real `1 TB/s` (`32 GB/s/PC`) codec pipe** as foreground decodes (with foreground decode priority!).
     - If `VBQ` is full (`vbq_occ >= N_VBQ`), the next pressured miss **MUST stall until a VBQ slot drains** (zero infinite queue cheating!).
4. **Hot-Reheat Policy (`Reheat ∈ {OFF, 2-Hit-DBC-Evict, 2-Hit-Immediate}`):**
   - Compare **OFF** (Rev-1: once `WAY_COMP`, stays `WAY_COMP` forever) vs. **`2-Hit-DBC-Evict`** (add a `2`-bit hit counter per DBC entry; if a `WAY_COMP` block gets `>= 2` hits while in DBC — OR misses DBC twice within an epoch — promote it back to `WAY_UNCOMP` in HBM via background writeback so truly hot blocks stop fighting for DBC & stop burning `1 TB/s` codec BW!).
   - Enforce strict capacity accounting: promoting `WAY_COMP → WAY_UNCOMP` increases `used_bytes` by `512 - comp_bytes` and triggers normal background `VBQ` compression of the cold LRU victim if needed!
5. **Exact `3-Wall Hardware Roofline + 9-Bit PSEL_MODE` + `K=4` MBPF (`BUG-10/11/12/13`-clean!) + Strict `-4.0%` ISO-HBM Deduction:**
   - Include exact `1w_64B+SD` (`mode=00`, `0.000%` codec, also non-blocking with `N_MSHR` so `1w_64B+SD` gets the EXACT SAME fair non-blocking MSHR hardware as `Q4` — **NO UNFAIRLY CRIPPLED BASELINE!**).
   - Verify exact Q8 hardware CSR constants (`cfg_hbm_bw_inv_q8 = 31`, `cfg_bk_bw_inv_q8 = 77` DDR5 / `255` CXL) and DualMode convergence!

## Required Experimental Sweeps (Fast, Clean, Comprehensive)

### Phase 1 — Rev-1 Anchor Verification (`~15s`)
Verify `(N_MSHR=1, N_VBQ=0, CWF=0, DBC=16KB[scaled], Reheat=OFF)` reproduces our Verilator v2 `RTL_Q4_D2` & `RTL_1w_64B_SD` behavior across the 8 representative workloads (`audio_whisper`, `gapbs_pr`, `gapbs_bfs`, `columnar_duckdb`, `llm_q4km`, `crypto_aes`, `json_kv`, `video_x264`) at DDR5 `2.0×` & CXL 3.0 `2.0×` (proving our Rev-2 simulator has zero hidden optimism!).

### Phase 2 — Component-by-Component Ablation & Knob Sweep (Rep-8 Workloads, DDR5 `2.0×` & CXL 3.0 `1.0× / 2.0×`, `#5c D2 @ 0.70V 30ns` Strict R1)
1. **MSHR Sweep (`N_MSHR ∈ {1, 2, 4, 8, 16}`)** with `N_VBQ=2, CWF=1, DBC=16KB, Reheat=OFF` (both `1w_64B+SD` and `Q4` and `DualMode` use the SAME `N_MSHR`!).
2. **VBQ + CWF Sweep (`N_VBQ ∈ {0[sync], 1, 2, 4}` × `CWF ∈ {0, 1}`)** at locked knee `N_MSHR`.
3. **DBC Size × Hot-Reheat Matrix (`DBC ∈ {16 KB/PC, 32 KB/PC}` × `Reheat ∈ {OFF, 2-Hit-DBC-Evict, 2-Hit-Immediate}`)** — report BOTH strict trace-scaled DBC (`128 / 256` total) AND `512`-entry sensitivity!
4. **Codec Duty & Latency Audit:** Report exact `codec_clk_en_wall_pct`, `p99_read_lat_ns`, `vbq_full_stall_pct`, `mshr_full_stall_pct`, `dbc_hit_pct`, `hot_uncomp_hit_pct`, `cold_comp_hit_pct`!

### Phase 3 — Full 21-Workload × 4-Tier (`FitOS, 1.0×, 2.0×, 3.0×`) × {DDR5, CXL 3.0} Validation of the Recommended Rev-2 Config (`#5c D2 @ 0.70V R1`, `#1 U0 @ 0.70V R1`, `#5a D1 @ 0.50V R1`)
- Side-by-side table vs:
  1. **Rev-1 Verilator RTL v2** (`CPU_DRAMCACHE_STAGE1_VERILATOR_COSIM_V2_REPORT.md`), AND
  2. **Old Behavioral Strict-R1** (`CPU_HBM_DRAM_CACHE_STRICT_R1_REPORT.md`),
- Report:
  - Geomean speedup across all 4 tiers (`FitOS / 1.0× / 2.0× / 3.0×`) for DDR5 & CXL 3.0,
  - `< 0.95×` regression count out of `168` runs (`DualMode 3-Wall Start Q4` vs fair non-blocking `1w_64B+SD`),
  - Exact % of old behavioral performance recovered,
  - Exact recommended Rev-2 hardware parameters (`N_MSHR`, `N_VBQ`, `CWF`, `DBC KB/PC`, `Hot-Reheat`, `Q8 CSRs`, `ICG`) ready to hand to `%50`!

## Hard Sanity Assertions
- `0` NaNs/Infs; `DDR5 max RX/TX <= 257.0 GB/s`; `CXL3 max RX/TX <= 64.5 GB/s`; `1w_64B+SD` (`mode=00`) `codec_clk_en == 0.000%` AND gets the exact same `N_MSHR` as `Q4`!
- Touch `/home/matt/compression/results/.cpu_rev2_prespec_done` when all outputs & report are audited!
