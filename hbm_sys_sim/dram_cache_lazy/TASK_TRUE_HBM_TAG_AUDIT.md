# Task Brief for `%56` (`hbm-cap-sim`): Real Finite-MTC & True Serial HBM Tag-Array Overhead Audit

**Owner:** `%56` (`hbm-cap-sim`)  
**Requested by:** Matt via `%39` (`arch-sim-lead`)  
**CRITICAL PROTOCOL:**
- **DO NOT** run `tmux send-keys` into `%39`! Touch `/home/matt/compression/results/.true_tag_audit_done` when finished.
- **DO NOT** overwrite any prior `.cpp`, `.so`, `.json`, or `.md` files! Create NEW versioned files listed below.
- Keep CPU usage `<= 4` workers and `< 4 GB` RAM.

---

## Context (Critical Audit Catch by Matt!)
In `hbm_dram_cache_ddr5_cxl_sim.cpp`, three optimistic shortcuts hid the true cost of storing associative tags in HBM3E DRAM:
1. **`WAY_UNCOMP` hot hits (lines 933–942)** bypassed the MTC and NEVER paid a serial HBM tag-array read on an MTC miss (giving `Q4` and `8w_64B` a free single-access hit just like `1w_64B` inline ECC!).
2. **`forced_mtc_hit_prob = 0.76`** was a hardcoded coin flip rather than a real finite SRAM Tag Cache (MTC) whose hit rate drops on large random working sets.
3. **MTC misses** only charged `1` burst (`32 B`) instead of a realistic multi-burst associative tag vector (`128 B` = `4` bursts for `24–32`-way `4 KB` tags, or `256 B` = `8` bursts).

## Goal
Build a **100% honest, zero-shortcut** versioned C++ simulator (`hbm_dram_cache_true_tag_sim.cpp`) that models:
1. **Real Finite `4`-Way LRU On-Chip SRAM MTC** (NO hardcoded `0.76` coin flip!):
   - Indexed by `4 KB` OS page (`addr >> 12`), caching the page's tag entry (`way_idx`, `valid_mask`, `dirty_mask`, `state`, `slab_ptrs`).
   - Size the finite MTC proportionally to the scaled HBM cache's `4 KB` page count (`n_4k_frames = total_hbm_bytes / 4096`):
     - **`MTC = 0` (`0%`, Pure HBM Tag Array — Worst-Case Floor!)**: Every single access probes the HBM tag array!
     - **`MTC = 2%` of HBM `4 KB` frames** (equivalent to ~`2–4 MB` on-chip SRAM MTC on a `36 GB` stack, `~0.4–0.8 mm²` @ 3nm; min `16` entries).
     - **`MTC = 8%` of HBM `4 KB` frames** (equivalent to ~`8–16 MB` SRAM MTC, `~1.6–3.2 mm²` @ 3nm; min `64` entries).
   - Report the **actual measured MTC hit rate %** for every workload & tier!
2. **Real Serial HBM Tag-Array Reads on EVERY Hit (`WAY_UNCOMP`, `WAY_COMP`, `WAY_ZERO`) AND EVERY Miss (whenever MTC misses!):**
   - On an **MTC hit**: `2 ns` SRAM lookup → issue HBM data read (or backing-tier miss fetch) directly!
   - On an **MTC miss**:
     - FIRST issue a real HBM read (`tag_bursts` bursts) to the tag array address (`t_tag = pc.issue_dram(arr_ns, tag_dram_addr, tag_bursts, false, ...)`), charging `hbm_rd_bursts += tag_bursts`.
     - WAIT until `t_tag` completes (**strictly serial!**), THEN:
       - On a **Hit (`WAY_UNCOMP` or `WAY_COMP`)**: issue the HBM data read starting at **`t_tag`** (`pc.issue_dram(t_tag + hop, data_addr, data_bursts, ...)`), AND insert the `4 KB` page tag into the finite MTC!
       - On a **Miss**: add `tag_probe_ns = t_tag - arr_ns` to the backing-tier fetch/bypass latency!
   - Also model **2 realistic physical tag layouts** for HBM row-buffer behavior:
     - **Separate Tag Array (`SepRow`):** `tag_dram_addr = (set_idx << 12) ^ 0xF0000000ULL` (different HBM bank/row from data → real row miss/conflict!).
     - **Unison / Loh-Hill Same-Row Co-Located Tags (`SameRow`):** `tag_dram_addr` shares the **exact same HBM `(bank, row)`** (`(addr & ~0x7FFFULL)`) as the hot uncompressed ways in that set! So on an MTC miss that hits `WAY_UNCOMP`, reading the tag opens the DRAM row and the subsequent `WAY_UNCOMP` data read is a **real row-buffer hit**! (`WAY_COMP` in `zsmalloc` slabs still uses its separate slab address!)

## Architectures to Evaluate (21 Real WLs × 4 Main Tiers [`ws_fit_ospage`, `ws_1_0x`, `ws_2_0x`, `ws_3_0x`] × DDR5 `100ns/256GBs` & CXL 3.0 `300ns/64GBs`, `100%` Stale Pre-Fill, `K1/K4` Set-Dueling)

**MANDATORY ISO-PHYSICAL-HBM-BYTE TAG CAPACITY DEDUCTION (`target_hbm_bytes *= (1.0 - tag_cap_overhead_frac)`):**
Previously ALL architectures received `100%` of `target_hbm_bytes` for data (giving `8w_64B` a free `+12.8%` extra HBM!). Deduct each architecture's TRUE in-HBM tag/metadata capacity fraction from `target_hbm_bytes` before sizing `n_sets`:
- `Uncomp_64B_1way_SD`: **`0.0%`** (inline ECC bits → `100.0%` usable data)
- `Uncomp_64B_8way_SD` (`SepRow` & `SameRow`): **`12.8%`** (`8 B` tag / `64 B` line → `87.2%` usable data!)
- `Prior_Compresso_64B_TrueTag_MTC2`: **`2.4%`** (`1.6%` `64 B`/4KB metadata + `0.8%` `4 KB` cache tags → `97.6%` usable data)
- `Prior_HyComp_64B_TrueTag_MTC2`: run **BOTH** **`12.8%`** (honest line-tagged `8`-way `64 B` → `87.2%` usable data) AND **`2.4%`** (generous Compresso-style `4 KB`-page metadata → `97.6%` usable data)!
- `Q4_512B_D2` (`8`-way / `32` compressed tags/set × `24 B` = `768 B / 32 KB` set): **`2.34%`** (`97.66%` usable data; note `+4 B` in-slab back-pointer is already included in `make_burst_cdf_512`!)
- `Q4_512B_D2_4Way` (`4`-way / `16` compressed tags/set × `16 B` = `256 B / 16 KB` set): **`1.56%`** (`98.44%` usable data)

1. **`Uncomp_64B_1way_SD`** (Inline ECC: **1 HBM access on hit/miss**, `0` serial tag read, `0.0%` cap deduction — locked fair baseline!)
2. **`Uncomp_64B_8way_SD_SepRow`** (Honest `8w_64B`: `0%` MTC, **serial `2`-burst `64 B` HBM tag read** on EVERY hit & miss, separate row!)
3. **`Uncomp_64B_8way_SD_SameRow`** (Unison/Loh-Hill co-located `8w_64B`: `0%` MTC, serial `2`-burst tag read in **same row** as the 8 ways!)
4. **`Prior_Compresso_64B_TrueTag_MTC2`** (Honest Compresso `64 B` BPC Buddy, `8 ns`, real `2%` finite MTC, serial `2`-burst `64 B` SepRow metadata read on EVERY MTC miss!)
5. **`Prior_HyComp_64B_TrueTag_MTC2`** (Honest HyComp `64 B`, `10 ns`, real `2%` finite MTC, serial `2`-burst `64 B` SepRow metadata read on EVERY MTC miss!)
6. **`Q4_512B_D2_TrueTag_MTC0_Sep4B`** (Worst-case floor! `0%` MTC, **serial `4`-burst `128 B` SepRow tag read** on EVERY hit & miss, `max_tags = 32`!)
7. **`Q4_512B_D2_TrueTag_MTC2_Sep4B`** (Real `2%` finite MTC + serial `4`-burst `128 B` SepRow tag read on MTC miss, `max_tags = 32`!)
8. **`Q4_512B_D2_TrueTag_MTC2_Sep8B`** (Sensitivity: Real `2%` finite MTC + serial `8`-burst `256 B` SepRow tag read on MTC miss, `max_tags = 32`!)
9. **`Q4_512B_D2_TrueTag_MTC2_SameRow4B`** (Unison same-row co-located `4`-burst `128 B` tag vector + real `2%` finite MTC, `max_tags = 32`!)
10. **`Q4_512B_D2_TrueTag_MTC8_SameRow4B`** (Larger `8%` finite MTC + same-row `4`-burst `128 B` tags, `max_tags = 32`!)
11. **`Q4_512B_D2_4Way_SameRow2B_MTC2`** (Lower-associativity **`4`-way uncompressed / `16`-way compressed (`16 KB`/set)** `Q4`: compact **`2`-burst `64 B`** same-row tag vector + real `2%` finite MTC!)
12. **Reference comparison:** Load our old optimistic `Q4_SetDuel_K1_K4_D2` from `cpu_hbm_dram_cache_ddr5_vs_cxl_1way_fair.json` and print the **exact delta (`TrueTag` vs `Old Optimistic`)**, **average read latency delta (ns)**, **measured finite MTC hit %**, AND **honest 2-Mode Oracle `Best(1w_64B_SD, Q4_TrueTag)`**!

## Output Deliverables (New Versioned Files Only)
- Source: `/home/matt/compression/hbm_sys_sim/dram_cache_lazy/hbm_dram_cache_true_tag_sim.cpp` + `.so`
- Runner: `/home/matt/compression/hbm_sys_sim/dram_cache_lazy/run_true_tag_audit.py`
- JSON: `/home/matt/compression/results/cpu_hbm_dram_cache_true_tag_audit.json`
- Report: `/home/matt/compression/CPU_HBM_DRAM_CACHE_TRUE_TAG_AUDIT_REPORT.md`
- Sentinel: `/home/matt/compression/results/.true_tag_audit_done`

Verify `0` NaNs/Infs, DDR5 `<= 257 GB/s`, CXL 3.0 `<= 64.5 GB/s`, and verify `Uncomp_64B_1way_SD` matches `cpu_hbm_dram_cache_ddr5_vs_cxl_1way_fair.json` bit-for-bit (`1.000×`)!
