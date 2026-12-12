# Fast Verification Task for `%56` (`hbm-cap-sim`): 3-Wall Roofline (`Latency`, `HBM Tag+Data BW`, `Full-Duplex Backing BW`) + `9`-Bit `PSEL` + Fair `WayPred` for Default **`Start Q4`**

**Owner:** `%56` (`hbm-cap-sim`)  
**Requested by:** Matt via `%39` (`arch-sim-lead`)  
**CRITICAL PROTOCOL:**
- **DO NOT** run `tmux send-keys` into `%39`! Touch `/home/matt/compression/results/.roofline3wall_done` when finished.
- **DO NOT** overwrite any prior `.cpp`, `.so`, `.json`, or `.md` files! Create NEW versioned files listed below.
- Keep CPU usage `<= 4` workers and `< 4 GB` RAM.

---

## Root Cause Found in `DualMode_LiveMLP (Start Q4)` (`19/168` Regressions)
Direct telemetry audit of the top regressions revealed TWO exact hardware blind spots in the 2-wall Roofline:
1. **Missing HBM Tag+Data Bandwidth Wall:** On `zstd_compress` CXL `FitOS` (`0.517×`, `381 ns` vs `80 ns`) and `gapbs_cc` CXL `FitOS` (`0.797×`), `Q4`'s `4B+1B` serial HBM tag reads drove `Q4 hbmRD` to **`620–799 GB/s` (`500–511 GB/s` pure tag BW!)**, saturating HBM3E queues while `backing_bw` was tiny (`4–7 GB/s`). Because the 2-wall Roofline only checked `backing_bw`, `PSEL` pegged at `1017–1023` (`Q4`)!
2. **Slow `10`-bit `PSEL` Unwind + Summed vs. Full-Duplex Backing BW:** `columnar_duckdb` DDR5 `3.0×` (`psel_p0=1023 → psel_fin=444`) and `llm_fp32` DDR5 `FitOS` (`516 → 460`) were actively moving toward `1w_64B` but ran out of Pass 1 cycles unwinding from `1023`! And `gcc_compile` CXL `3.0×` had `+42%` higher `Q4` RX CXL BW (`60.4` vs `42.5 GB/s`).

## Exact First-Principles 3-Wall Roofline Upgrade (Zero Workload Hacks!)
Copy `hbm_dram_cache_truetag_v2_sim.cpp` → `hbm_dram_cache_3wall_dualmode_sim.cpp` and apply ONLY these 3 clean hardware changes inside `run_hbm_truetag_v2_dualmode`:
1. **Exact 3-Wall Hardware Roofline (`~700` gates):**
   - Track per-leader (`ch=0` and `ch=1`) `hbm_bytes` (`hbm_rd_bursts + hbm_wr_bursts` × `32 B`, **including ALL tag read bursts!**), `bk_rd_bytes`, `bk_wr_bytes` (including dirty evictions!), and `uncong_lat_ns` (including `1.5×` cold-decode ROB-head weight + serial tag-read latency!).
   - Compute exact 3-Wall stall per access (`ns/acc`):
     - `lat_wall = (l_lat_sum / l_cnt) / mlp_live`
     - `hbm_wall = (n_cores * (l_hbm_sum / l_cnt)) / HBM_EFF_BW_GBS`  *(with `HBM_EFF_BW_GBS = 640.0` GB/s — realistic sustained non-HoL random HBM3E bandwidth vs 1024 GB/s peak!)*
     - `bk_wall  = (n_cores * std::max(l_bk_rd_sum, l_bk_wr_sum) / l_cnt) / backing.bw_gbs`  *(exact full-duplex RX/TX backing BW wall!)*
     - `cost_m   = std::max({lat_wall, hbm_wall, bk_wall})`
2. **Faster `9`-bit `PSEL` (`0..511`, init `256`, hysteresis `>= 280 → Q4` / `<= 232 → 1w_64B`, step `±16`, `3%` deadzone):**
   - Cuts worst-case saturation unwind time by `2×` so `duckdb` & `llm_fp32` converge cleanly instead of stalling at `460/444`!
3. **Evaluate BOTH `No WayPred` AND `Fair Scaled WayPred` (`4,096` entries = `8×` MTC density = `256 KB` WayPred vs `512 KB` MTC!) inside `DualMode` (`Start Q4` AND `Start 1w_64B`):**
   - Config 1: `DualMode_3Wall_NoWP_StartQ4` (`Q4_64T`, `-4.0%` cap, `512`-MTC, NO WayPred)
   - Config 2: `DualMode_3Wall_NoWP_Start1W64` (same, Start `1w_64B`)
   - Config 3: `DualMode_3Wall_WP4K_StartQ4` (same + fair `4K`-entry `256 KB`-equiv WayPred!)
   - Config 4: `DualMode_3Wall_WP4K_Start1W64` (same + fair `4K`-entry WayPred, Start `1w_64B`)
   - Reuse static references (`DM_Static_1W64_SD`, `DM_Static_Q4_64T_MTC512`, `Prior_Compresso_64B_MTC512`, `Prior_HyComp_64B_LineTag_MTC512`) from `results/cpu_hbm_dram_cache_truetag_v2_dualmode.json` (plus run `DM_Static_Q4_64T_WP4K` for exact `576`-ch projection of WP4K!) so the entire sweep runs in **~35 seconds**!

## Output Deliverables (New Versioned Files Only)
- Source: `/home/matt/compression/hbm_sys_sim/dram_cache_lazy/hbm_dram_cache_3wall_dualmode_sim.cpp` (+ `.so`)
- Runner: `/home/matt/compression/hbm_sys_sim/dram_cache_lazy/run_3wall_dualmode_study.py`
- JSON: `/home/matt/compression/results/cpu_hbm_dram_cache_3wall_dualmode.json`
- Report: `/home/matt/compression/CPU_HBM_DRAM_CACHE_3WALL_DUALMODE_REPORT.md`
- Sentinel: `/home/matt/compression/results/.roofline3wall_done`

Report full 4-tier DDR5 & CXL 3.0 geomeans (`32`-ch & `576`-ch, `% of Oracle`) AND the **exhaustive `< 0.95×` (`>5%` regression) list out of `168` cases** for all 4 configs! Verify `0` NaNs/Infs and DDR5/CXL BW caps!
