# Fast Verification Task for `%56` (`hbm-cap-sim`): Strict Regime-1 (`1 TB/s` Codec + `1 TB/s` North Bus) Sufficiency Check Across Stage-4 CPU Silicon Tiers

**Owner:** `%56` (`hbm-cap-sim`)  
**Requested by:** Matt via `%39` (`arch-sim-lead`)  
**CRITICAL PROTOCOL:**
- **DO NOT** run `tmux send-keys` into `%39`! Touch `/home/matt/compression/results/.strict_r1_cpu_done` when finished.
- **DO NOT** overwrite any prior `.cpp`, `.so`, `.json`, or `.md` files! Reuse `libhbm_dram_cache_3wall_dualmode.so` (zero C++ changes needed if `placement_id = 1` already enforces the `32 GB/s/PC` R1 bus cap — double-check `ext_bus_free_ns` applies cleanly!).
- Keep CPU usage `<= 4` workers and `< 4 GB` RAM.

---

## Goal
Verify that **Regime 1 (`codec_bw_scale = 1.0` = `32 GB/s/PC = 1,024 GB/s` codec + `1 TB/s` North host bus cap via `placement_id = 1`)** is strictly sufficient for our **3-Wall Roofline `NoWP Start Q4`** CPU HBM3E DRAM-Cache across ALL 21 workloads × 4 tiers (`FitOS`, `1.0×`, `2.0×`, `3.0×`) × DDR5 & CXL 3.0 — especially checking our 3 peak codec-traffic workloads (`gapbs_pr`, `audio_whisper_cpp`, `video_x264_yuv`)!

## 4 Stage-4 Compliant Regime-1 Configurations (All `3-Wall NoWP Start Q4`, `Q4_64T`, `-4.0%` HBM Meta, `512`-MTC, `9`-bit `PSEL`, `codec_bw_scale = 1.0`, `placement_id = 1`)
Also run their matching `Static Q4` reference (`32`-ch) for exact `576`-ch projection, and reuse `DM_Static_1W64_SD` & `DualMode_3Wall_NoWP_StartQ4` (`R2 2.5×, 68 ns`) from `results/cpu_hbm_dram_cache_3wall_dualmode.json` for exact apples-to-apples **R1 vs. R2 delta**!
1. **`R1_U0_070V_OnChip`** (`U0_K2_1L`, `14 ns`, `codec_bw_scale = 1.0`, `placement_id = 1`, `ucie = 0.0`, `ctrl = 2.50`) — `3 nm` On-Chip hero (`~7.5 mm²/stack`)
2. **`R1_D1_050V_BaseDie`** (`D1_K2_2L_6KB`, `42 ns`, `codec_bw_scale = 1.0`, `placement_id = 1`, `ucie = 0.0`, `ctrl = 8.77`) — `3 nm` HBM4 Base Die hero (`~46 mm²/stack`, `0.50 V LVT 90°C`)
3. **`R1_D2_070V_IOChiplet_30ns`** (`D2_Dense_1L_HFV3`, `30 ns` real `0.70 V` decode, `codec_bw_scale = 1.0`, `placement_id = 1`, `ucie = 4.0`, `ctrl = 8.77`) — `3 nm` I/O Chiplet R1 hero (`~40 mm²/stack`)
4. **`R1_D2_Conserv68ns`** (`D2_Dense_1L_HFV3`, `68 ns`, `codec_bw_scale = 1.0`, `placement_id = 1`, `ucie = 4.0`, `ctrl = 8.77`) — exact **R1 (`1.0×`) vs. R2 (`2.5×`)** apples-to-apples comparison!

## Required Audit Outputs
- Report **DDR5 & CXL 3.0 4-tier geomeans (`576`-ch vs `1w_64B_SD`)**, **`R1 vs R2` exact percentage delta** (`R1_D2_Conserv68ns` vs `R2_D2_68ns`), **exhaustive `< 0.95×` regression count out of `168` cases** for all 4 configs, AND a dedicated **Top-5 Codec-Heavy Workloads Table** (`gapbs_pr`, `audio_whisper_cpp`, `video_x264_yuv`, `llm_q4km_llamacpp`, `gapbs_bfs`) comparing `R1 (1.0×)` vs `R2 (2.5×)` IPC, avg read lat, and `codec_clk_en_duty_pct`!
- Output files (new versioned only):
  - `/home/matt/compression/hbm_sys_sim/dram_cache_lazy/run_strict_r1_cpu_check.py`
  - `/home/matt/compression/results/cpu_hbm_dram_cache_strict_r1_check.json`
  - `/home/matt/compression/CPU_HBM_DRAM_CACHE_STRICT_R1_REPORT.md`
  - Sentinel: `/home/matt/compression/results/.strict_r1_cpu_done`
- Verify `0` NaNs/Infs and DDR5 `<= 257 GB/s` / CXL 3.0 `<= 64.5 GB/s`.
