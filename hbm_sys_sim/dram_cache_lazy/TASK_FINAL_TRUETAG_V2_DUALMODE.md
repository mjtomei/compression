# Final Verification Task for `%56` (`hbm-cap-sim`): True-Tag v2 (`64T`, `-4.0%` Total HBM Meta, Fair `512`-Entry MTC) + End-to-End Live-MLP Dual-Mode (`Chunk Set-Dueling`)

**Owner:** `%56` (`hbm-cap-sim`)  
**Requested by:** Matt via `%39` (`arch-sim-lead`)  
**CRITICAL PROTOCOL:**
- **DO NOT** run `tmux send-keys` into `%39`! Touch `/home/matt/compression/results/.truetag_v2_dualmode_done` when finished.
- **DO NOT** overwrite any prior `.cpp`, `.so`, `.json`, or `.md` files! Create NEW versioned files listed below.
- Keep CPU usage `<= 4` workers and `< 4 GB` RAM.

---

## Motivation (Two Exact Fixes Identified from True-Tag v1 Audit)
1. **Fix `max_tags = 32` Tag Starvation:** Sparse `512 B`-sectored `4 KB` pages use only `~300–500 B` each after compression; capping at `32` tags left `~60%` of each `32 KB` set empty (`eff` dropped `-25%` to `-30%`). Raising to **`max_tags = 64`** compact tags/set (`64 × 16 B = 1 KB / 32 KB = 3.13%`) + **`0.87%` `zsmalloc` partial-slab tail fragmentation** = strict **`-4.0%` total HBM capacity deduction** (plus `+4 B` back-pointer already in `make_burst_cdf_512`) eliminates tag starvation with zero capacity loopholes!
   - On an MTC miss, charge a **strictly serial `4`-burst (`128 B`) compact hash-tag vector read** (`2 B` partial tag × `64` ways) + **`1`-burst (`32 B`) pointer read on match** (`5` bursts total on MTC-miss hit, `4` bursts on MTC-miss miss, using the bug-free `issue_dram_serial_after(arr_ns, dep_ready_ns, ...)`!).
2. **Fix Artificial `<1`-Entry/Core MTC Thrashing:** In True-Tag v1, `2%` of the tiny scaled `2.0×` cache shrank MTC to `16` entries shared across `64` cores (`0.25`/core). Real `512 KB` silicon holds `16,384` entries (`256`/core), and LCP (MICRO '13) / Compresso (MICRO '18) use `512`–`4,096`-entry MTCs (`~75–88%` hit). Use a **fair finite `4`-way LRU MTC sized at `max(256, 2% of HBM 4K frames)` (`4`/core)** and **`max(512, 4% of HBM 4K frames)` (`8`/core, matching LCP's `512`-entry `32 KB` MTC!)** — applied **identically** to `Compresso 64B`, `HyComp 64B`, and `Q4_512B_D2`!

---

## Part A: True-Tag v2 Standalone Audit (21 WLs × 4 Tiers [`FitOS`, `1.0×`, `2.0×`, `3.0×`] × DDR5 & CXL 3.0, `100%` Stale Cache, `K1/K4` SD)
Evaluate all 9 architectures strictly iso-total-physical-HBM-bytes:
1. **`Uncomp_64B_1way_SD`** (`0.0%` cap deduction, inline ECC `1` HBM access — locked fair baseline)
2. **`Uncomp_64B_8way_SD_SameRow`** (`-12.8%` cap deduction, `0%` MTC, serial `2B` SameRow tag read on EVERY hit & miss)
3. **`Prior_Compresso_64B_MTC512`** (`-2.4%` cap deduction, fair `512`-entry MTC, serial `2B` `64 B` SepRow metadata read on EVERY MTC miss, `BPC_Buddy`, `8 ns`)
4. **`Prior_HyComp_64B_LineTag_MTC512`** (`-12.8%` cap deduction, fair `512`-entry MTC, serial `2B` SepRow tag read, `10 ns`)
5. **`Prior_HyComp_64B_PageMeta_MTC512`** (`-2.4%` cap deduction, fair `512`-entry MTC, serial `2B` SepRow tag read, `10 ns`)
6. **`Q4_64T_D2_MTC0_Floor`** (`max_tags = 64`, `-4.0%` cap deduction, `0%` MTC worst-case floor, serial `4B`+`1B` `SameRow` tag read!)
7. **`Q4_64T_D2_MTC256_SameRow`** (`max_tags = 64`, `-4.0%` cap deduction, `256`-entry MTC [`4`/core], serial `4B`+`1B` `SameRow`!)
8. **`Q4_64T_D2_MTC512_SameRow`** (`max_tags = 64`, `-4.0%` cap deduction, `512`-entry MTC [`8`/core], serial `4B`+`1B` `SameRow` — **primary hardware config**!)
9. **`Q4_64T_D2_MTC512_WayPred`** (Same as #8 + realistic simulated **`16K`-entry (`32 KB`) direct-mapped Way Predictor** predicting way index for `WAY_UNCOMP` hot hits: on WayPred hit during an MTC miss, reads `WAY_UNCOMP` data + `1B` tag-confirm in the **same row** with ZERO serial `4B` tag-vector delay; on WayPred miss, pays full serial `4B+1B`!)

---

## Part B: End-to-End True-Tag v2 + Live-MLP Dual-Mode (`Chunk Set-Dueling`, Real Staggered Dirty Flush!)
Wire **`Q4_64T_D2_MTC512_SameRow`** (`max_tags = 64`, `-4.0%` cap deduction, real `512`-entry MTC, real serial `4B+1B` `SameRow` tag reads!) directly into **`Chunk Set-Dueling` (`N_CHUNKS = 32`, `ch=0` `1w_64B_SD` leader vs `ch=1` `Q4_64T_TrueTag` leader, real staggered dirty-line writeback flush + cold refill)** with TWO clean predictor upgrades:
1. **Live Controller-Measured `MLP_live` (replaces hardcoded `mlp_eff = 12.0`):**
   - Measure live average in-flight outstanding memory requests per active core directly from the controller (`in_flight_sum / active_core_samples`, clamped cleanly to `[2.0, 32.0]`) so pointer-chasing workloads (`MLP ≈ 2–4`) automatically weight latency `3×–6×` higher while streaming workloads (`MLP ≈ 16–32`) weight backing BW!
2. **Cold-Decode ROB-Head Penalty Term (`video_x264` DDR5 `1.0×` fix):**
   - On `#5c D2`, `68 ns` cold compressed hits are common-case hit latency (not miss-MLP latency!), so add a modest cold-decode serial-hit weight to `Leader_Q4`'s `uncong_lat_ns` (e.g., charge `1.5×` on `WAY_COMP` DBC-miss decode latency, or compute `lat_term = common_hit_lat + miss_lat / MLP_live` — i.e., **separate hit latency from miss-overlapped latency**, since hits stall the ROB head at `~1–2×` MLP while backing misses overlap at `MLP_live`!).
   - *Think how clean and principled that Roofline formula is:*
     `lat_stall_m = (avg_hbm_and_decode_hit_lat_m / 2.0) + (avg_backing_miss_lat_m / MLP_live)`
     `bw_stall_m  = (n_cores * avg_backing_bytes_m) / backing_bw_gbs`
     `cost_m      = max(lat_stall_m, bw_stall_m)`
     Zero magic workload hacks — pure first-principles OoO architecture!
3. Evaluate BOTH `Start Q4` and `Start 1w_64B` across all 21 WLs × 4 tiers × DDR5 & CXL 3.0, and report:
   - Full side-by-side table: `1w_64B_SD`, honest `8w_64B_SD`, honest `Compresso 64B`, honest `HyComp 64B`, `Q4_64T_TrueTag` standalone, **End-to-End `DualMode_LiveMLP` (`32`-ch & `576`-ch)**, and **`2-Mode Oracle`**!
   - **Exact count & list of EVERY remaining `>5%` regression (`< 0.95×` vs `1w_64B_SD`) out of `168` cases** at `576`-chunk silicon scale!

---

## Output Deliverables (New Versioned Files Only)
- Source(s): `/home/matt/compression/hbm_sys_sim/dram_cache_lazy/hbm_dram_cache_truetag_v2_sim.cpp` (+ `.so`)
- Runner: `/home/matt/compression/hbm_sys_sim/dram_cache_lazy/run_truetag_v2_dualmode_study.py`
- JSON: `/home/matt/compression/results/cpu_hbm_dram_cache_truetag_v2_dualmode.json`
- Report: `/home/matt/compression/CPU_HBM_DRAM_CACHE_TRUETAG_V2_DUALMODE_REPORT.md`
- Sentinel: `/home/matt/compression/results/.truetag_v2_dualmode_done`

Verify `0` NaNs/Infs, DDR5 `<= 257 GB/s`, CXL 3.0 `<= 64.5 GB/s`, bit-exact `1w_64B_SD` parity, and `issue_dram_serial_after` (zero timeline snowball)!
