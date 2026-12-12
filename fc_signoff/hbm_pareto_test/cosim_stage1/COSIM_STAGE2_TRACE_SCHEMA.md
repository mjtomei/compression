# Stage-2 `$readmemh` Pin-Level Event-Trace Schema (`HBM3E_STAGE2_READMEMH v1.0`)

**Coordinated Between:** `%54` (Stage-1 Verilator C ABI `libhbm_final_rtl_cosim.so`), `%39` / `%42` / `%56` (`Accel-Sim` / Multi-GPU LLM / `cpu_cxl_fullsys_sim.cpp` / `hbm3e_cycle_sim.cpp`), `%55` (FINAL `BUG-06`-clean `.sdf`-annotated `iverilog -gspecify` replay with `noisy_clk_io`), and `%57` (Event-Driven `.vcd + .lib + .spef` Time-Based Power Audit).

---

## 1. Canonical Paths

- **Stage-1 C Shared Library:** `/home/matt/compression/fc_signoff/hbm_pareto_test/cosim_stage1/libhbm_final_rtl_cosim.so`
- **Stage-1 C ABI Header:** `/home/matt/compression/fc_signoff/hbm_pareto_test/cosim_stage1/cosim_stage1_abi.h`
  - `extern "C"` exports: `rtl_pc_create`, `rtl_pc_reset`, `rtl_pc_tick`, `rtl_pc_exec_txn`, `rtl_pc_prog_rmt`, `rtl_pc_set_passthrough_all`, `rtl_pc_set_dyn_comp`, `rtl_pc_trace_open_readmemh`, `rtl_pc_trace_close`, `rtl_pc_get_cycles`, `rtl_pc_destroy`.
- **Stage-2 Trace Windows Root:** `/home/matt/compression/cosim_stage2_traces/<window>/`
  - `gpu_gemv_bf16`, `gpu_sdpa_kv`, `gpu_adamw`, `gpu_spmv`, `cpu_gapbs_bfs`, `cpu_duckdb`, `mode00_passthrough`
  - Each directory contains: `stimulus.hex`, `golden_expected.hex`, `meta.json`.
- **Reference `$readmemh` Replay Testbench:** `/home/matt/compression/fc_signoff/hbm_pareto_test/cosim_stage1/tb_stage2_trace_replay.v`

---

## 2. Direct `$readmemh` Fixed-Width Hex Layouts (1 Line = 1 Rising Clock Cycle)

### `stimulus.hex` — **640 bits (`160` hex digits/line, zero comments)**
```verilog
reg [639:0] stim_mem [0:MAX_CYC-1];
$readmemh("stimulus.hex", stim_mem);
```

| Bit Range | Width | Field(s) (MSB → LSB) |
| :---: | :---: | :--- |
| `[639:624]` | 16b | `{6'd0, rst_n[633], csr_we[632], csr_idx[631:629], csr_mode[628:627], csr_tier_b[626], csr_valid[625], cfg_passthrough_all[624]}` |
| `[623:600]` | 24b | `{3'd0, csr_base[20:0]}` |
| `[599:576]` | 24b | `{3'd0, csr_mask[20:0]}` |
| `[575:560]` | 16b | `{3'd0, host_req_valid[572], host_req_wr[571], host_req_user_ovr[570], host_req_user_mode[569:568], host_req_pt_bursts[567:560]}` |
| `[559:536]` | 24b | `{3'd0, host_req_blk_addr[20:0]}` |
| `[535:528]` |  8b | `{2'd0, cfg_dyn_en[533], host_wdata_valid[532], host_rdata_ready[531], hbm_cmd_ready[530], hbm_wdata_ready[529], hbm_rdata_valid[528]}` |
| `[527:512]` | 16b | `{cfg_dyn_4k[527:520], cfg_dyn_512[519:512]}` |
| `[511:256]` | 256b | `host_wdata[255:0]` (real 4 KB GPU/CPU page bytes!) |
| `[255:  0]` | 256b | `hbm_rdata[255:0]` |

### `golden_expected.hex` — **576 bits (`144` hex digits/line, zero comments)**
```verilog
reg [575:0] exp_mem [0:MAX_CYC-1];
$readmemh("golden_expected.hex", exp_mem);
```

| Bit Range | Width | Golden Expected Output (Sampled after `posedge clk` when `rst_n == 1`) |
| :---: | :---: | :--- |
| `[575:540]` | 36b | `exp_flags`: `{host_req_ready[575], host_wdata_ready[574], host_rdata_valid[573], host_rdata_last[572], host_resp_valid[571], host_resp_wr[570], host_resp_mode[569:568], host_resp_passthrough[567], host_resp_mtc_hit[566], host_resp_bypass[565], host_resp_inplace[564], host_resp_bursts[563:556], hbm_cmd_valid[555], hbm_cmd_wr[554], hbm_cmd_bursts[553:546], hbm_wdata_valid[545], hbm_wdata_last[544], hbm_rdata_ready[543], codec_clk_en[542], avfs_alert[541], compact_req[540]}` |
| `[539:512]` | 28b | `{3'd0, hbm_cmd_addr[24:0]}` (checked whenever `hbm_cmd_valid == 1`) |
| `[511:256]` | 256b | `host_rdata[255:0]` (checked whenever `host_rdata_valid && host_rdata_ready`) |
| `[255:  0]` | 256b | `hbm_wdata[255:0]` (checked whenever `hbm_wdata_valid && hbm_wdata_ready`) |

---

## 3. `%55` SDF-GLS & `%57` VCD Power Integration

```bash
vvp sim_final_sdf_gls \
  +STIM=/home/matt/compression/cosim_stage2_traces/gpu_gemv_bf16/stimulus.hex \
  +EXP=/home/matt/compression/cosim_stage2_traces/gpu_gemv_bf16/golden_expected.hex \
  +NCYC=1420 \
  +VCD_OUT=gpu_gemv_bf16_sdf.vcd
```
Pass criterion: `STAGE2_REPLAY_SUMMARY cycles=N ctrl_mismatches=0 data_mismatches=0 xprop_viols=0`.
