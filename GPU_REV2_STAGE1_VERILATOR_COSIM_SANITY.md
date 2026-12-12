# Stage-1 Verilator 5.055 Unified Rev-2 GPU Co-Simulation Report (`pc_hbm3e_ctrl_rev2.v`)

> **Mode:** `SANITY (4-Kernel Gate)` | **RTL Library:** `/home/matt/compression/fc_signoff/hbm_pareto_test/dramcache_signoff/libhbm_rev2_rtl_cosim.so` | **Hardware Params:** `N_MSHR = 32`, `N_VBQ = 4`, `cfg_gpu_flat_mode = 1` (`512 B`-Only Flat + `2`-Bank `32 KB/PC` DBC + `16 KB/PC` MTC + Idle-Tag 3-Wall + ASAP7 `ICGx*`).
> **Signoff Gate Summary:** `0` NaNs/Infs | `0` RTL Timeouts | Strict R1 `<= 302.0 GB/s <= 1,024 GB/s` | **`win6_gpu_sparse_idletag_pt` `codec_clk_en = 0.0000%` (`0` cyc — HARD-ASSERTED `0.000%`!)** | `R1 D2` Geomean = **`1.0085×`** (`0` `< 0.95×` regressions).

---

## 1. Real Verilator Rev-2 RTL vs. Pre-Spec Behavioral Parity (`Strict R1`, `cfg_gpu_flat_mode = 1`)

| Kernel | `Pre-Spec R1 D2` | **`Verilator RTL R1 D2`** | Parity Delta | `RTL PT%` | `RTL Amp` | `RTL DBC%` | `HUM Overtakes` | `codec_clk_en%` | **`Verilator RTL R1 U0`** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `sm90__gemv_bf16` | 1.0641× | **1.0359×** | -2.65% | 78.0% | 0.952× | 19.0% | 4099 | 29.49% | **1.0214×** |
| `nvbit__gemv_bf16` | 1.0526× | **0.9995×** | -5.04% | 100.0% | 1.000× | 0.0% | 0 | 0.00% | **0.9995×** |
| `nvbit__spmv_csr_fp32` | 0.9999× | **0.9995×** | -0.04% | 100.0% | 1.000× | 0.0% | 0 | 0.00% | **0.9995×** |
| `nvbit__graph_bfs_pr` | 0.9999× | **0.9995×** | -0.04% | 100.0% | 1.000× | 0.0% | 0 | 0.00% | **0.9995×** |

## 2. Cycle-0 GPU Stage-2 Pin-Level Trace Windows (`results/rev2_stage2_windows/`)

| Stage-2 Window (`starts_from_reset = true`) | Kernel | Stepped Cycles | Completed Reqs | `codec_clk_en` (`%` / cyc) | `DBC Hit%` | `HUM Overtakes` | `ICG MSHR / VBQ / Q4 Active%` | Timeouts |
|---|---|---:|---:|---:|---:|---:|---|---:|
| `win5_gpu_gemv_512b_active` | `nvbit__gemv_bf16` | `2000` | `55` | **`99.8500%`** (`1997`) | 60.0% | 55 | 100.0% / 99.8% / 100.0% | `0` |
| `win6_gpu_sparse_idletag_pt` | `nvbit__spmv_csr_fp32` | `2000` | `236` | **`0.0000%`** (`0`) | 0.0% | 0 | 100.0% / 0.0% / 100.0% | `0` |

## 3. Live `Accel-Sim` (`SM90_H200`, `dramid@9`) <-> Real Verilator Rev-2 RTL Closed-Loop Results

| Kernel | Config | `Uncomp` Cycles | `RTL` Cycles | **Speedup** | `PT%` | `Amp` | `codec_clk_en%` | `HUM Overtakes` | Timeouts |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `nvbit__gemv_bf16` | `Uncomp_HBM3E` | `16,793` | `16,793` | **1.0000×** | 0.0% | 1.000× | 0.00% | 0 | `0` |
| `nvbit__gemv_bf16` | `RTL_Rev2_R1_D2` | `16,793` | `16,829` | **0.9979×** | 100.0% | 0.476× | 0.00% | 0 | `0` |
| `nvbit__spmv_csr_fp32` | `Uncomp_HBM3E` | `74,542` | `74,542` | **1.0000×** | 0.0% | 1.000× | 0.00% | 0 | `0` |
| `nvbit__spmv_csr_fp32` | `RTL_Rev2_R1_D2` | `74,542` | `75,519` | **0.9871×** | 100.0% | 0.926× | 0.00% | 0 | `0` |
