# Unified Rev-2 Controller — Stage-2 Full-Width Trace Schema (`rev2_stage2_v1`)

This schema is produced by `dc_rev2_trace_start()` / `dc_rev2_trace_stop()` in
`libhbm_rev2_rtl_cosim.so` (ABI: `/home/matt/compression/hbm_sys_sim/dram_cache_lazy/REV2_RTL_COSIM_ABI.h`)
and consumed directly by the open-loop 4-state `$readmemh` replay testbench
`tb_rev2_stage2_replay.v` (used by `%54` RTL/zero-delay GLS and `%55`/`%57` SDF-GLS & switching power).

## Mandatory Cycle-0 Rule (`starts_from_reset = true`)
To ensure 100% deterministic internal state across ALL 5 real `%53` BSIM4 SRAMs
(`1× sram_mtc_16kb_6t`, `2× sram_dbc_16kb_6t`, `1× sram_mbpf_512b_6t`, `1× sram_beatbuf_8kb_6t`)
and `pc_hbm3e_ctrl_rev2` (16-entry MSHR, 4-entry VBQ, PSEL/Roofline, GPU Idle-Tag),
always call `dc_rev2_trace_start(ctx, base_path, max_cycles)` **BEFORE** `dc_rev2_reset(ctx)`.
`_meta.json` records `"starts_from_reset": true` when cycle 0 has `rst_n == 0`.

## Files Produced per Window
- `<base>_stimulus.hex`: `N` lines, each 336 hex chars (`1,344` bits = `42 × 32b` words, MSB word `s[41]` first).
- `<base>_golden.hex`: `N` lines, each 304 hex chars (`1,216` bits = `38 × 32b` words, MSB word `g[37]` first).
- `<base>_meta.json`: metadata (`schema_version: "rev2_stage2_v1"`, `pc_id`, `cfg_gpu_flat_mode`, `cycles`, `starts_from_reset`, paths, SRAM manifest).

## Stimulus Bit Layout (`sv[1343:0]`, 42 × 32-bit words)
| Word | Bit Range | Field(s) |
|------|-----------|----------|
| `s[0..7]` | `[255:0]` | `host_wdata[255:0]` |
| `s[8..15]` | `[511:256]` | `hbm_rdata[255:0]` |
| `s[16..23]` | `[767:512]` | `bk_rdata[255:0]` |
| `s[24..31]` | `[1023:768]` | `codec_out_data[255:0]` |
| `s[32]` | `[1055:1024]` | `[0]` `rst_n`, `[1]` `cfg_dramcache_en`, `[2]` `cfg_passthrough_all`, `[3]` `host_req_valid`, `[4]` `host_req_wr`, `[5]` `host_req_user_ovr`, `[7:6]` `host_req_user_mode`, `[15:8]` `host_req_pt_bursts`, `[20:16]` `host_req_chunk_id`, `[23:21]` `host_req_subline`, `[24]` `host_wdata_valid`, `[25]` `host_rdata_ready`, `[26]` `hbm_cmd_ready`, `[27]` `hbm_wdata_ready`, `[28]` `hbm_rdata_valid`, `[29]` `hbm_inline_tag_hit`, `[30]` `hbm_inline_dirty`, `[31]` `bk_cmd_ready` |
| `s[33]` | `[1087:1056]` | `[0]` `bk_wdata_ready`, `[1]` `bk_rdata_valid`, `[2]` `codec_cmd_ready`, `[3]` `codec_in_ready`, `[4]` `codec_out_valid`, `[5]` `codec_done`, `[6]` `codec_bypass_flag`, `[14:7]` `codec_out_bursts`, `[15]` `csr_chunk_we`, `[20:16]` `csr_chunk_id`, `[22:21]` `csr_chunk_mode`, `[23]` `csr_chunk_pin`, `[29:24]` `host_inflight_rd_cnt`, `[30]` `csr_we`, `[31]` `csr_valid` |
| `s[34]` | `[1119:1088]` | `[20:0]` `host_req_blk_addr`, `[26:21]` `cfg_roofline_win`, `[31:27]` `host_req_id` |
| `s[35]` | `[1151:1120]` | `[15:0]` `host_req_ext_tag`, `[23:16]` `cfg_hbm_bw_inv_q8`, `[31:24]` `cfg_bk_bw_inv_q8` |
| `s[36]` | `[1183:1152]` | `[15:0]` `cfg_dwell_thresh`, `[23:16]` `cfg_drain_walk_max`, `[26:24]` `csr_idx`, `[28:27]` `csr_mode`, `[29]` `csr_tier_b`, `[30]` `compact_2to1_req`, `[31]` `cfg_gpu_flat_mode` |
| `s[37]` | `[1215:1184]` | `[24:0]` `cfg_btt_base_burst`, `[28:25]` `compact_2to1_cls`, `[29]` `host_req_is_zero`, `[30]` `bk_rdata_last`, `[31]` `0` |
| `s[38]` | `[1247:1216]` | `[13:0]` `cfg_slab_base_id`, `[30:14]` `cfg_mbpf_age_thresh`, `[31]` `0` |
| `s[39]` | `[1279:1248]` | `[20:0]` `csr_base`, `[25:21]` `hbm_rdata_id`, `[29:26]` `bk_rdata_id`, `[31:30]` `0` |
| `s[40]` | `[1311:1280]` | `[9:0]` `cfg_gpu_win`, `[16:10]` `cfg_gpu_warmup_fills`, `[18:17]` `cfg_bk_bw_inv_q8[9:8]`, `[26:19]` `cfg_psel_hyst`, `[29:27]` `cfg_rf_db_shift`, `[30]` `host_req_id[5]`, `[31]` `hbm_rdata_id[5]` |
| `s[41]` | `[1343:1312]` | `[0]` `bk_rdata_id[4]`, `[31:1]` reserved (`0`) |

## Golden Output Bit Layout (`gv[1215:0]`, 38 × 32-bit words)
Sampled on every cycle just before `posedge clk` (after `negedge clk` stimulus application & combinational settle):

| Word | Bit Range | Field(s) |
|------|-----------|----------|
| `g[0..7]` | `[255:0]` | `host_rdata[255:0]` (checked when `host_rdata_valid == 1`) |
| `g[8..15]` | `[511:256]` | `hbm_wdata[255:0]` (checked when `hbm_wdata_valid == 1`) |
| `g[16..23]` | `[767:512]` | `bk_wdata[255:0]` (checked when `bk_wdata_valid == 1`) |
| `g[24..31]` | `[1023:768]` | `codec_in_data[255:0]` (checked when `codec_in_valid == 1`) |
| `g[32]` | `[1055:1024]` | `[0]` `host_req_ready`, `[1]` `host_wdata_ready`, `[2]` `host_rdata_valid`, `[3]` `host_rdata_last`, `[4]` `host_resp_valid`, `[5]` `host_resp_wr`, `[7:6]` `host_resp_mode`, `[8]` `host_resp_cwf`, `[9]` `host_resp_passthrough`, `[10]` `host_resp_mtc_hit`, `[11]` `host_resp_bypass`, `[12]` `host_resp_inplace`, `[13]` `host_resp_dc_hit`, `[16:14]` `host_resp_hit_type`, `[17]` `host_resp_dbc_hit`, `[18]` `host_resp_bk_bypass`, `[19]` `host_resp_zero_hit`, `[20]` `host_resp_lazy_comp`, `[21]` `host_resp_incomp_evict`, `[22]` `codec_clk_en`, `[23]` `codec_cmd_valid`, `[24]` `codec_cmd_enc`, `[25]` `codec_in_valid`, `[26]` `codec_out_ready`, `[27]` `hbm_cmd_valid`, `[28]` `hbm_cmd_wr`, `[29]` `hbm_cmd_is_tag`, `[30]` `hbm_wdata_valid`, `[31]` `hbm_rdata_ready` |
| `g[33]` | `[1087:1056]` | `[24:0]` `hbm_cmd_addr`, `[25]` `bk_cmd_valid`, `[26]` `bk_cmd_wr`, `[27]` `bk_cmd_bypass`, `[28]` `bk_cmd_drain`, `[29]` `bk_wdata_valid`, `[30]` `bk_rdata_ready`, `[31]` `avfs_alert` |
| `g[34]` | `[1119:1088]` | `[7:0]` `hbm_cmd_bursts`, `[12:8]` `bk_cmd_bursts`, `[20:13]` `host_resp_bursts`, `[29:21]` `stat_psel_mode`, `[31:30]` `stat_target_mode` |
| `g[35]` | `[1151:1120]` | `[9:0]` `stat_psel_k`, `[27:10]` `stat_chunk_draining`, `[28]` `obs_mtc_ce`, `[29]` `obs_dbc0_ce`, `[30]` `obs_dbc1_ce`, `[31]` `obs_buf_ce` |
| `g[36]` | `[1183:1152]` | `[4:0]` `host_resp_id`, `[9:5]` `host_rdata_id`, `[10]` `host_resp_coalesced`, `[15:11]` `hbm_cmd_id`, `[19:16]` `bk_cmd_id`, `[20]` `bk_cmd_cwf`, `[25:21]` `stat_mshr_occ`, `[28:26]` `stat_vbq_occ`, `[29]` `stat_gpu_active_pt`, `[30]` `obs_mbpf_ce`, `[31]` `stat_icg_mshr_en` |
| `g[37]` | `[1215:1184]` | `[0]` `stat_icg_vbq_en`, `[1]` `stat_icg_q4_en`, `[9:2]` `stat_gpu_promotes`, `[17:10]` `stat_gpu_demotes`, `[18]` `host_resp_id[5]`, `[19]` `host_rdata_id[5]`, `[20]` `hbm_cmd_id[5]`, `[21]` `bk_cmd_id[4]`, `[22]` `stat_mshr_occ[5]`, `[31:23]` `0` |

## 6 Required Stage-2 Windows (CPU + GPU)
1. `win1`: CPU `Q4_64T_512B` active (HUM overtake, CWF beat-0 serve, MSHR concurrency, 2-bank DBC, async VBQ lazy-comp)
2. `win2`: CPU `1w_64B+SD` MBPF bypass + inline-ECC hit (`codec_clk_en = 0`)
3. `win3`: CPU `WAY_ZERO` + idle-off ICG gating (`icg_mshr/vbq/q4` & `codec_clk_en = 0`)
4. `win4`: CPU dynamic `3-Wall` PSEL mode switch + background chunk drain
5. `win5`: GPU `512 B` Flat `PT` active (`gpu_pt_active = 1`, `codec_clk_en = 0`, 128B passthrough)
6. `win6`: GPU `512 B` Flat `Idle-Tag` `PT -> Comp 512B` promote + active compressed bursts (`codec_clk_en > 0`)
