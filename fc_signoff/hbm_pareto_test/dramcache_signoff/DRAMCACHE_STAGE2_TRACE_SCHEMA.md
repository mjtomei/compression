# CPU DRAM-Cache Stage-2 Pin-Level Trace Schema (`dramcache_stage2_v1`)

**Generator:** `dc_rtl_trace_start` / `dc_rtl_trace_stop` in [libhbm_dramcache_rtl_cosim.so](file:///home/matt/compression/fc_signoff/hbm_pareto_test/dramcache_signoff/libhbm_dramcache_rtl_cosim.so) ([dramcache_stage1_bridge.cpp](file:///home/matt/compression/fc_signoff/hbm_pareto_test/dramcache_signoff/dramcache_stage1_bridge.cpp))  
**Reference Open-Loop Replay TB:** [tb_dramcache_stage2_replay.v](file:///home/matt/compression/fc_signoff/hbm_pareto_test/dramcache_signoff/tb_dramcache_stage2_replay.v) (supports `+STIM=`, `+GOLD=`, `+N_CYC=`, `+VCD_OUT=`)

## 1. Mandatory Dump-From-Reset Rule (Zero Hidden Warmup State)
To guarantee **0-cycle / 0-bit exact** open-loop SDF-GLS replay across `pc_hbm3e_ctrl_dramcache` + `%53`'s 4 real SRAMs (`sram_mtc_16kb_6t`, `sram_dbc_16kb_6t`, `sram_mbpf_512b_6t`, `sram_beatbuf_8kb_6t`) + `blk_avfs_canary_500`:
- Call `dc_rtl_trace_start(ctx, base_path, max_cycles)` **BEFORE** `dc_rtl_reset(ctx, default_mode, prefill_stale_flag)`!
- `dc_rtl_reset()` preserves active trace recording, so **cycle 0 starts at `rst_n = 0`** (`starts_from_reset: true` in `<base>_meta.json`), followed by all 6 synchronous reset cycles, CSR setup (`dc_rtl_set_chunk_mode_csr`), and every workload access + idle bubble cycle.

## 2. File Layout (`<base>_stimulus.hex`, `<base>_golden.hex`, `<base>_meta.json`)
- **`<base>_stimulus.hex`:** **`1,280` bits / line** (`320` hex chars, MSB-first, `$readmemh`-ready):
  - `[255:0]` `host_wdata[255:0]`
  - `[511:256]` `hbm_rdata[255:0]` *(full 256-bit Q4 hash vectors + descriptors + data)*
  - `[767:512]` `bk_rdata[255:0]` *(full 256-bit DDR5 / CXL 3.0 fill/bypass data)*
  - `[1023:768]` `codec_out_data[255:0]` *(full 256-bit codec stream)*
  - `[1055:1024]` `{bk_cmd_ready, hbm_inline_dirty, hbm_inline_tag_hit, hbm_rdata_valid, hbm_wdata_ready, hbm_cmd_ready, host_rdata_ready, host_wdata_valid, host_req_subline[2:0], host_req_chunk_id[4:0], host_req_pt_bursts[7:0], host_req_user_mode[1:0], host_req_user_ovr, host_req_wr, host_req_valid, cfg_passthrough_all, cfg_dramcache_en, rst_n}`
  - `[1087:1056]` `{csr_valid, csr_we, host_inflight_rd_cnt[5:0], csr_chunk_pin, csr_chunk_mode[1:0], csr_chunk_id[4:0], csr_chunk_we, codec_out_bursts[7:0], codec_bypass_flag, codec_done, codec_out_valid, codec_in_ready, codec_cmd_ready, bk_rdata_valid, bk_wdata_ready}`
  - `[1119:1088]` `{5'd0, cfg_roofline_win[5:0], host_req_blk_addr[20:0]}`
  - `[1151:1120]` `{cfg_bk_bw_inv_q8[7:0], cfg_hbm_bw_inv_q8[7:0], host_req_ext_tag[15:0]}`
  - `[1183:1152]` `{1'b0, compact_2to1_req, csr_tier_b, csr_mode[1:0], csr_idx[2:0], cfg_drain_walk_max[7:0], cfg_dwell_thresh[15:0]}`
  - `[1215:1184]` `{3'd0, compact_2to1_cls[3:0], cfg_btt_base_burst[24:0]}`
  - `[1247:1216]` `{1'b0, cfg_mbpf_age_thresh[16:0], cfg_slab_base_id[13:0]}`
  - `[1279:1248]` `{11'd0, csr_base[20:0]}`
- **`<base>_golden.hex`:** **`1,152` bits / line** (`288` hex chars, MSB-first, `$readmemh`-ready):
  - `[255:0]` `host_rdata[255:0]`
  - `[511:256]` `hbm_wdata[255:0]`
  - `[767:512]` `bk_wdata[255:0]`
  - `[1023:768]` `codec_in_data[255:0]`
  - `[1055:1024]` `{hbm_rdata_ready, hbm_wdata_valid, hbm_cmd_is_tag, hbm_cmd_wr, hbm_cmd_valid, codec_out_ready, codec_in_valid, codec_cmd_enc, codec_cmd_valid, codec_clk_en, host_resp_incomp_evict, host_resp_lazy_comp, host_resp_zero_hit, host_resp_bk_bypass, host_resp_dbc_hit, host_resp_hit_type[2:0], host_resp_dc_hit, host_resp_inplace, host_resp_bypass, host_resp_mtc_hit, host_resp_passthrough, host_resp_mode4k, host_resp_mode[1:0], host_resp_wr, host_resp_valid, host_rdata_last, host_rdata_valid, host_wdata_ready, host_req_ready}`
  - `[1087:1056]` `{avfs_alert, bk_rdata_ready, bk_wdata_valid, bk_cmd_drain, bk_cmd_bypass, bk_cmd_wr, bk_cmd_valid, hbm_cmd_addr[24:0]}`
  - `[1119:1088]` `{stat_target_mode[1:0], stat_psel_mode[8:0], host_resp_bursts[7:0], bk_cmd_bursts[4:0], hbm_cmd_bursts[7:0]}`
  - `[1151:1120]` `{obs_buf_ce, obs_mbpf_ce, obs_dbc_ce, obs_mtc_ce, stat_chunk_draining[17:0], stat_psel_k[9:0]}`
