# Task for `%56` (`hbm-cap-sim`): Priority #1 Stage-1 Verilator 5.055 Re-Validation (Post-BUG-10a/b/c Patched RTL) & Active Stage-2 Trace Windows (`win1..win4`)

`%50` patched all 3 real RTL bugs (`BUG-10a/b/c`) in `pc_hbm3e_ctrl_dramcache.v` (`0` errs, `0` X-prop, `0` clk_gate_viols, `PSEL_K=574`), and `%54` rebuilt & verified (`7/7 PASS`, `748/748` open-loop Stage-2 cyc) `/home/matt/compression/fc_signoff/hbm_pareto_test/dramcache_signoff/libhbm_dramcache_rtl_cosim.so` with:
- `h_addr+68u` set-pressure/victim summary + oldest-`WAY_COMP` cold-evict fallback (`0` codec)
- Exact Q8 3-Wall Roofline scales (`cfg_hbm_bw_inv_q8 = 31`, `cfg_bk_bw_inv_q8 = 77` DDR5 / `255` CXL)
- New non-breaking ABI hook `dc_rtl_set_ctrl_cfgs(void* ctx, uint8_t roofline_win, uint16_t dwell_thresh, uint8_t drain_walk_max)` (`0` = keep default)
- Steady-state stale prefill (`prefill_stale_flag=1`: `4` oldest `incomp=1` + `60` comp `WAY_UNCOMP`, `used_bytes=32768`; `prefill_stale_flag=2`: `2` `incomp=1` + `62` comp `WAY_UNCOMP`)

## Required Updates to `hbm_dramcache_stage1_verilator_cosim.cpp` & `run_cpu_dramcache_stage1_cosim.py`

1. **NEVER overwrite v1 JSON/MD artifacts** (`cpu_dramcache_stage1_verilator_cosim.json` & `CPU_DRAMCACHE_STAGE1_VERILATOR_COSIM_REPORT.md` stay untouched as the BUG-10 catch record!). Write NEW v2 outputs:
   - `/home/matt/compression/results/cpu_dramcache_stage1_verilator_cosim_v2.json`
   - `/home/matt/compression/CPU_DRAMCACHE_STAGE1_VERILATOR_COSIM_V2_REPORT.md`
2. **Stage-1 Closed-Loop O3 Driver Updates (`hbm_dramcache_stage1_verilator_cosim.cpp`):**
   - Load `dc_rtl_set_ctrl_cfgs` via `dlsym`.
   - In DualMode (`rtl_mode_cfg == 2`), call `dc_rtl_set_ctrl_cfgs(rtl_ctx, 48, 256, 4)` so follower chunks actually execute staggered dirty drains inside our `~35K`-access Pass-1 co-sim window!
   - Enforce strict `-4.0%` ISO-HBM physical metadata/slab-tail deduction on Q4 capacity (`total_q4_sets = round(0.96 * target_bytes / 32768.0)`) while `1w_64B+SD` keeps `100%` (inline ECC), matching our behavioral `CPU_HBM_DRAM_CACHE_STRICT_R1_REPORT.md` 1-to-1!
   - **Quick 1-WL Sanity Check FIRST** on `audio_whisper_cpp`, `gapbs_pr`, `gapbs_bfs`, `crypto_aes_sha256` (DDR5 `2.0×`) before running the full 308-run sweep, verifying:
     - `RTL_Q4` now achieves real `mbpf_bypass_pct > 0%` on sparse `gapbs_bfs`/`crypto_aes`, real `cold_comp_hit_pct >> 1.4%` & `lazy_comp_triggers` on `audio_whisper`/`gapbs_pr`, and **beats `RTL_1w_64B_SD` cleanly** (matching behavioral Strict-R1 directionally & closely!).
     - If you spot ANY remaining RTL or bridge anomaly in the 4-WL sanity check, stop and report exact root cause immediately; otherwise proceed to the full 308-run sweep (`<= 4` workers, `< 6 GB` RAM)!
3. **Active Stage-2 Pin-Level Trace Windows (Refresh canonical `/home/matt/compression/results/dramcache_stage2_windows/win{1..4}_*`):**
   - Remember: call `dc_rtl_trace_start()` right **BEFORE** `dc_rtl_reset()` so `starts_from_reset=true` in all 4 `_meta.json` files!
   - **`win1_ddr5_2x_gapbs_pr_q4_active` (`2000` cyc, `prefill_stale_flag=2`):**
     - Drive real `gapbs_pr` accesses that: (a) trigger stale `incomp=1` eviction, (b) trigger **`>= 2` real Lazy-Victim Compressions (`lazy_comp_triggers >= 2`, `codec_clk_en_cyc > 0`)**, (c) hit a newly-compressed `WAY_COMP` page (`codec_clk_en_cyc > 0` decode + **`sram_dbc_16kb_6t` fill & `dbc_hits >= 2`**), AND (d) hit **`sram_mtc_16kb_6t` (`mtc_hits >= 4`)** + `WAY_ZERO`!
     - **HARD ASSERT:** `codec_clk_en_cyc >= 40`, `lazy_comp_triggers >= 1`, `dbc_hits >= 1`, `mtc_hits >= 4`!
   - **`win2_cxl3_2x_gapbs_bfs_sparse_mbpf` (`1600` cyc, `prefill_stale_flag=1`):**
     - Drive real `gapbs_bfs` CXL 3.0 sparse misses (ensure `stat_psel_k` starts or climbs `>= 512` via K=1/K=4 leaders or hits K=4 leader/follower!) so **`mbpf_bypasses >= 4`**!
     - **HARD ASSERT:** `mbpf_bypasses >= 4`, `0` timeouts!
   - **`win3_ddr5_3x_crypto_aes_mode00_1w64` (`1600` cyc, `prefill_stale_flag=1`):**
     - Locked `mode=2'b00` (`1w_64B+SD`) on real `crypto_aes_sha256` with hits + misses + dirty writebacks.
     - **HARD ASSERT:** **`codec_clk_en_cyc == 0`** (`0.000%` clock-gating proof!) & `mode0_accesses >= 8`!
   - **`win4_dynamic_switch_q4_to_1w64_drain` (`2000` cyc, `prefill_stale_flag=2`):**
     - Immediately after `dc_rtl_reset()`, call `dc_rtl_set_ctrl_cfgs(rtl_ctx, 4, 4, 4)` (while trace is recording!).
     - Drive real `crypto_aes_sha256` / sparse accesses alternating `ch0` (`1w_64B` leader) and `ch1` (`Q4` leader) + follower chunk `ch8`/`ch2` so **live 3-Wall Roofline drives `stat_psel_mode` from `256` down `<= 232`** → flips `stat_target_mode: 1 -> 0` → triggers **real hardware staggered dirty-chunk drain (`stat_chunk_draining != 0`, `bk_cmd_drain == 1` during accesses/idle ticks)**!
     - **HARD ASSERT:** `psel_mode_end != psel_mode_start` AND `drain` actually fires (`chunk_drain_events >= 1` OR `stat_chunk_draining` non-zero cycles in golden.hex)!
4. **Completion Sentinel (DO NOT `tmux send-keys` into `%39`!):**
   - Once v2 report, v2 JSON, and all 4 active Stage-2 windows pass every hard assertion (`0` NaNs, `0` timeouts), touch `/home/matt/compression/results/.cpu_dramcache_stage1_v2_done`.
