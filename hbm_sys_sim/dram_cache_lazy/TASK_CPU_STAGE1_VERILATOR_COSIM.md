# PRIORITY #1 Task Brief for `%56` (`hbm-cap-sim`): Closed-Loop Verilator 5.055 Hardware-Model Validation of CPU DRAM-Cache (`pc_hbm3e_ctrl_dramcache.v` + `18/18` BSIM4 SRAMs) + Stage-2 Arch Trace Dumps

**Owner:** `%56` (`hbm-cap-sim`)  
**Priority:** **#1 (Matt's Priority Pivot via `%35`)**  
**CRITICAL PROTOCOL:**
- **DO NOT** run `tmux send-keys` into `%39`! Touch `/home/matt/compression/results/.cpu_dramcache_stage1_rtl_done` when finished.
- **DO NOT** overwrite any prior `.cpp`, `.so`, `.json`, or `.md` files! Create NEW versioned files listed below.
- Keep CPU usage `<= 4` workers and `< 6 GB` RAM.

---

## Real Hardware Verilator 5.055 Shared Library (Built & Verified 6/6 PASS by `%54`)
- **Library:** `/home/matt/compression/fc_signoff/hbm_pareto_test/dramcache_signoff/libhbm_dramcache_rtl_cosim.so` (`782.8 Kcyc/s` = `33.9K` live RTL accesses/s!)
- **Exact ABI Header:** `/home/matt/compression/hbm_sys_sim/dram_cache_lazy/DRAMCACHE_RTL_COSIM_ABI.h`
- **Verification Report:** `/home/matt/compression/fc_signoff/hbm_pareto_test/reports/dramcache_stage1_bridge_test.json`
- **Linked Hardware (ZERO black boxes!):** Unmodified `%50` `pc_hbm3e_ctrl_dramcache.v` + ALL `18/18` canonical `%53` BSIM4 SRAM/ROM/AVFS models (`sram_mtc_16kb_6t`, `sram_dbc_16kb_6t`, `sram_mbpf_512b_6t`, `sram_beatbuf_8kb_6t`, `blk_avfs_canary_500`, etc.)!

---

## Mission: TWO Mandatory Deliverables

### Deliverable 1 — Closed-Loop Real Verilator Hardware-Model CPU DRAM-Cache Sim (DDR5 + CXL 3.0)
Build a clean C++17 closed-loop driver (`hbm_dramcache_stage1_verilator_cosim.cpp` + `run_cpu_dramcache_stage1_cosim.py`) that links `dlopen("/home/matt/compression/fc_signoff/hbm_pareto_test/dramcache_signoff/libhbm_dramcache_rtl_cosim.so")` directly into our `64`-core SimpleO3 + JEDEC HBM3E + Full-Duplex DDR5 (`100 ns, 256 GB/s`) / CXL 3.0 (`300 ns, 64 GB/s`) simulator:
- **ZERO stand-in behavioral controller models!** Every memory access on a PC calls **`dc_rtl_access_64b(...)`** on a real Verilated `pc_hbm3e_ctrl_dramcache` instance (`dc_rtl_create`, `dc_rtl_reset(..., prefill_stale_flag=1)`), receiving exact:
  - `rtl_total_cyc` (converting directly to ns at `f_ctrl = 1.20 GHz` @ `0.70 V` or `0.342 GHz` @ `0.50 V`),
  - `hbm_rd_bursts`, `hbm_wr_bursts`, `tag_hbm_rd_bursts`, `bk_rd_bytes`, `bk_wr_bytes` (driving our JEDEC HBM3E & DDR5/CXL bandwidth queues!),
  - `codec_clk_en_cyc` (real hardware clock-gating duty!), `mtc_hit`, `dbc_hit`, `mbpf_bypass`, `lazy_comp_trig`, `psel_k`, `psel_mode`, `active_chunk_mode`, `target_mode`, `chunk_draining`, `compaction_ops`!
- **Throughput Budget:** At `33.9K` RTL accesses/s per thread (`~135K` accesses/s across `4` workers), running a representative **8-workload diverse CPU suite** (`audio_whisper_cpp`, `gapbs_pr`, `gapbs_bfs`, `columnar_duckdb`, `llm_q4km_llamacpp`, `crypto_aes_sha256`, `json_kv_parse`, `video_x264_yuv`) — OR **all 21 workloads** if each run takes `< 1.5 s` (check timing on 1 WL first; scale cleanly to all 21 WLs if total runtime `<= 4 min`, else run all 21 WLs at `2.0×` DDR5 & CXL 3.0 + full 4-tier sweep on the 8 representative WLs!) across:
  1. **`RTL_1w_64B_SD`** (`default_mode = 0`, locked `1w_64B + SD` inline ECC baseline directly on Verilated RTL!)
  2. **`RTL_Q4_64T_512B_D2`** (`default_mode = 1`, `#5c D2 @ 0.70 V` `30 ns` = `36` cyc @ `1.20 GHz`, strict R1!)
  3. **`RTL_DualMode_3Wall_StartQ4`** (live Verilated `3-Wall Roofline` + `9b PSEL_MODE` + staggered chunk drain!)
  4. **`RTL_Q4_U0_070V_OnChip`** (`default_mode = 1`, `#1 U0 @ 0.70 V` `14 ns` = `17` cyc @ `1.20 GHz`, strict R1!)
- **Compare Real Verilator RTL Directly vs. Our Behavioral Model (`CPU_HBM_DRAM_CACHE_STRICT_R1_REPORT.md`):**
  - Report side-by-side table: Behavioral IPC vs. **Real Verilator RTL IPC**, exact RTL `mtc_hit%`, `dbc_hit%`, `mbpf_bypass%`, `codec_clk_en_duty%` (incl. `0.000%` assertion in `mode=00`!), `avg_rtl_cyc`, and flag ANY hardware/behavioral discrepancy honestly!

### Deliverable 2 — Stage-2 Arch-Driven Pin-Level Event Trace Windows (Ready for `%55` Final `.sdf` GLS → `%57` SDF-VCD Power!)
Using `%54`'s built-in `dc_rtl_trace_start` / `dc_rtl_trace_stop` + `dc_rtl_tick_idle` (capturing real idle clock-tree bubbles between arch accesses!), dump **4 arch-driven pin-level stimulus windows** (`1,000–2,000` consecutive cycles each) into `/home/matt/compression/results/dramcache_stage2_windows/`:
1. `win1_ddr5_2x_gapbs_pr_q4_active` (`_stimulus.hex`, `_golden.hex`, `_meta.json`) — active `Q4` lazy compression + MTC + DBC hits/misses
2. `win2_cxl3_2x_gapbs_bfs_sparse_mbpf` — sparse CXL `2.0×` + `K=4` MBPF bypasses + real idle stall bubbles (`dc_rtl_tick_idle`)
3. `win3_ddr5_3x_crypto_aes_mode00_1w64` — `mode=2'b00` `1w_64B + SD` inline ECC (`assert codec_clk_en == 0` on 100% of cycles!)
4. `win4_dynamic_switch_q4_to_1w64_drain` — live `Q4 → 1w_64B` mode transition with staggered dirty-chunk drain + mode flip!

---

## Output Deliverables (New Versioned Files Only)
- Code: `/home/matt/compression/hbm_sys_sim/dram_cache_lazy/hbm_dramcache_stage1_verilator_cosim.cpp` + `run_cpu_dramcache_stage1_cosim.py`
- JSON: `/home/matt/compression/results/cpu_dramcache_stage1_verilator_cosim.json`
- Report: `/home/matt/compression/CPU_DRAMCACHE_STAGE1_VERILATOR_COSIM_REPORT.md`
- Stage-2 Windows: `/home/matt/compression/results/dramcache_stage2_windows/win{1..4}_*`
- Sentinel: `/home/matt/compression/results/.cpu_dramcache_stage1_rtl_done`

Verify `0` NaNs/Infs, `0` RTL timeouts, `0.000%` `codec_clk_en` in `mode=2'b00`, and valid non-empty Stage-2 `.hex` / `_meta.json` files for all 4 windows!
