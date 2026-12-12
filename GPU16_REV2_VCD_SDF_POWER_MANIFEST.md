# All-16-GPU-Kernel Real VCD+SDF Power Support Package (`e8afff89` / `4561851b`, `U0 P99.95 M=1024`)

> **Target Consumers:** `%55` (Real VCD+SDF Power Rollup) & `%57` (Stage-2 3D-SDF GLS) | **Coordinator:** `%35` | **Producer:** `%42` (`gpu-fullsys-sim`)
> **Locked Hardware Contract:** `pc_hbm3e_ctrl_rev2` (`4561851b` / `e8afff89`), `f_ctrl = 0.4535 GHz` (`2.205 ns/cyc`), `N_sub = 3`, `codec_dec_cyc = 7`, `hbm_lat_cyc = 13`, `U0 die_p99_95_ip_avg` (`M=1024`, `3.125%` clamped, `0` mismatches).
> **Export Scope:** `16/16` Peak-Active Stage-2 RTL Windows (`1500c` busy / `1000c` sparse BVH, `starts_from_reset=true`, exact `rev2_stage2_v1` schema: `3` Active 512B Comp + `13` `0.0000%` Idle-Tag Auto-PT) + `16/16` Real 512B Workload Page Packs (`16 × 512B = 8,192 B` each in `.bin` & `$readmemh` `.hex`).
> **Audit Gate:** `0` NaNs/Infs | `0` RTL Timeouts | `13/13` PT windows HARD-ASSERTED `0.0000% codec_clk_en` | `16/16` Hero-2 `1.50 TB/s/stk` bit-exact parity with R2 `2.5 TB/s` ref | **ZERO overwrites** of `win1..win7` or any prior deliverables!

---

## 1. Per-Kernel Power & Duty-Cycle Table (`HERO_1: 3nm U0 R1 Base Die @ 1.0 TB/s` & `HERO_2: 3nm U0 R2 UCIe-A IOD @ 1.50 TB/s/stk`)

> **How `%55` computes Average vs. Peak real VCD+SDF power per kernel:**
> - **Peak Active Power:** Measure real controller+SRAM SDF-VCD power on `<kid>_peak_stimulus.hex` + real U0 lane SDF-VCD power driven by `<kid>_pages_512b.{bin,hex}` scaled to `peak_phase_codec_duty_pct` (`0%` codec dyn for the 13 `0.0000%` Auto-PT kernels!).
> - **Full-Trace Average Power:** Weight controller SDF-VCD active vs. PT power by `(active_comp_pct, pt_pct)` and scale U0 lane dynamic energy by `codec_duty_pct` (`stack_codec_bw_gbs / 1,000 GB/s` for Hero 1; `stack_codec_bw_gbs / 1,500 GB/s` for Hero 2; `0.00%` for all 13 Auto-PT kernels!), adding static leakage (`SLVT/LVT`, `55°C/90°C`).

| Kernel | Mode | Corpus (`512B BPB` / `cb`) | `PT%` | `ClkEn%` | `R1 BW (GB/s)` | `R1 Duty%` | `R1 Spd` | `R2 1.5T BW` | `R2 1.5T Duty%` | `R2 Spd` | `Peak Win (cyc / ClkEn% / DBC%)` |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `nvbit__adamw_step_fp32` | `AUTO_PT` | `gpu_train_adamw_moments` (7.28 / `15`) | 100.00% | 0.00% | **0.0** | **0.00%** | 0.9995× | **0.0** | **0.00%** | 0.9995× | `1500c` / `0.0%` / `0.0%` |
| `nvbit__bvh_raytrace` | `AUTO_PT` | `gpu_gfx_bvh_raytrace` (4.00 / `9`) | 100.00% | 0.00% | **0.0** | **0.00%** | 1.0000× | **0.0** | **0.00%** | 1.0000× | `1000c` / `0.0%` / `0.0%` |
| `nvbit__cufft_2d_fp32` | `AUTO_PT` | `gpu_hpc_fft_fp32` (7.15 / `15`) | 100.00% | 0.00% | **0.0** | **0.00%** | 0.9995× | **0.0** | **0.00%** | 0.9995× | `1500c` / `0.0%` / `0.0%` |
| `nvbit__gemv_bf16` | **ACTIVE** | `gpu_llm_bf16_weights` (5.83 / `12`) | 59.60% | 51.13% | **311.1** | **31.11%** | 1.0520× | **311.1** | **20.74%** | 1.0520× | `1500c` / `99.8%` / `59.7%` |
| `nvbit__graph_bfs_pr` | `AUTO_PT` | `gpu_graph_bfs_pr` (2.99 / `6`) | 100.00% | 0.00% | **0.0** | **0.00%** | 0.9995× | **0.0** | **0.00%** | 0.9995× | `1500c` / `0.0%` / `0.0%` |
| `nvbit__sdpa_decode_bf16` | `AUTO_PT` | `gpu_llm_bf16_kvcache` (5.89 / `12`) | 100.00% | 0.00% | **0.0** | **0.00%** | 0.9997× | **0.0** | **0.00%** | 0.9997× | `1500c` / `0.0%` / `0.0%` |
| `nvbit__spmv_csr_fp32` | `AUTO_PT` | `gpu_hpc_spmv_csr` (3.25 / `7`) | 100.00% | 0.00% | **0.0** | **0.00%** | 0.9995× | **0.0** | **0.00%** | 0.9995× | `1500c` / `0.0%` / `0.0%` |
| `nvbit__stencil3d_fp32` | `AUTO_PT` | `gpu_hpc_stencil3d_fp32` (6.99 / `14`) | 100.00% | 0.00% | **0.0** | **0.00%** | 0.9995× | **0.0** | **0.00%** | 0.9995× | `1500c` / `0.0%` / `0.0%` |
| `sm90__adamw_opt_step` | `AUTO_PT` | `gpu_train_adamw_moments` (7.28 / `15`) | 100.00% | 0.00% | **0.0** | **0.00%** | 0.9995× | **0.0** | **0.00%** | 0.9995× | `1500c` / `0.0%` / `0.0%` |
| `sm90__bvh_raytrace` | `AUTO_PT` | `gpu_gfx_bvh_raytrace` (4.00 / `9`) | 100.00% | 0.00% | **0.0** | **0.00%** | 1.0000× | **0.0** | **0.00%** | 1.0000× | `1000c` / `0.0%` / `0.0%` |
| `sm90__cufft_1d_fp32` | `AUTO_PT` | `gpu_hpc_fft_fp32` (7.15 / `15`) | 100.00% | 0.00% | **0.0** | **0.00%** | 0.9995× | **0.0** | **0.00%** | 0.9995× | `1500c` / `0.0%` / `0.0%` |
| `sm90__gemv_bf16` | **ACTIVE** | `gpu_llm_bf16_weights` (5.83 / `12`) | 28.87% | 74.65% | **674.5** | **67.45%** | 1.0652× | **730.6** | **48.71%** | 1.1538× | `1500c` / `99.8%` / `70.4%` |
| `sm90__gpu_bfs_pr` | `AUTO_PT` | `gpu_graph_bfs_pr` (2.99 / `6`) | 100.00% | 0.00% | **0.0** | **0.00%** | 0.9997× | **0.0** | **0.00%** | 0.9997× | `1500c` / `0.0%` / `0.0%` |
| `sm90__sdpa_kv_decode` | **ACTIVE** | `gpu_llm_bf16_kvcache` (5.89 / `12`) | 38.50% | 64.44% | **550.7** | **55.07%** | 0.9900× | **550.7** | **36.71%** | 0.9900× | `1500c` / `99.8%` / `70.4%` |
| `sm90__spmv_csr` | `AUTO_PT` | `gpu_hpc_spmv_csr` (3.25 / `7`) | 100.00% | 0.00% | **0.0** | **0.00%** | 0.9998× | **0.0** | **0.00%** | 0.9998× | `1500c` / `0.0%` / `0.0%` |
| `sm90__stencil_3d_fp32` | `AUTO_PT` | `gpu_hpc_stencil3d_fp32` (6.99 / `14`) | 100.00% | 0.00% | **0.0** | **0.00%** | 0.9995× | **0.0** | **0.00%** | 0.9995× | `1500c` / `0.0%` / `0.0%` |

## 2. Exported Stage-2 Peak-Active RTL Windows & Real 512B Workload Page Packs

- **Stage-2 Window Directory:** `/home/matt/compression/results/rev2_stage2_gpu16_power_windows`
- **Real 512B Page Directory:** `/home/matt/compression/results/rev2_stage2_gpu16_power_windows/pages_512b`

| Kernel | `Peak Req Off` | `Win Cyc` | `Win Reqs` | `Win ICG (MSHR/VBQ/Q4)` | `Win HBM Rd/Wr` | `512B Pages (H0 bpb / Zero% / Toggle)` |
|---|---:|---:|---:|---|---:|---|
| `nvbit__adamw_step_fp32` | `0` | `1500` | `329` | `99.9% / 0.0% / 99.9%` | `942 / 0` | `16×512B` (`H0=7.46`, `0B=0.3%`, `α=0.500`) |
| `nvbit__bvh_raytrace` | `0` | `1000` | `18` | `8.7% / 0.0% / 8.6%` | `12 / 32` | `16×512B` (`H0=6.55`, `0B=17.4%`, `α=0.419`) |
| `nvbit__cufft_2d_fp32` | `1728` | `1500` | `305` | `99.9% / 0.0% / 99.9%` | `1155 / 0` | `16×512B` (`H0=7.52`, `0B=0.8%`, `α=0.496`) |
| `nvbit__gemv_bf16` | `0` | `1500` | `72` | `99.9% / 99.8% / 99.9%` | `360 / 0` | `16×512B` (`H0=6.23`, `0B=0.2%`, `α=0.496`) |
| `nvbit__graph_bfs_pr` | `0` | `1500` | `318` | `99.9% / 0.0% / 99.9%` | `1038 / 0` | `16×512B` (`H0=4.09`, `0B=41.5%`, `α=0.215`) |
| `nvbit__sdpa_decode_bf16` | `0` | `1500` | `310` | `99.9% / 0.0% / 99.9%` | `1053 / 0` | `16×512B` (`H0=6.41`, `0B=0.3%`, `α=0.503`) |
| `nvbit__spmv_csr_fp32` | `0` | `1500` | `325` | `99.9% / 0.0% / 99.9%` | `983 / 0` | `16×512B` (`H0=6.95`, `0B=11.2%`, `α=0.459`) |
| `nvbit__stencil3d_fp32` | `1280` | `1500` | `300` | `99.9% / 0.0% / 99.9%` | `1152 / 0` | `16×512B` (`H0=7.58`, `0B=0.3%`, `α=0.501`) |
| `sm90__adamw_opt_step` | `2816` | `1500` | `361` | `99.9% / 0.0% / 99.9%` | `512 / 0` | `16×512B` (`H0=7.53`, `0B=0.3%`, `α=0.500`) |
| `sm90__bvh_raytrace` | `0` | `1000` | `16` | `9.5% / 0.0% / 9.4%` | `64 / 0` | `16×512B` (`H0=6.51`, `0B=18.8%`, `α=0.418`) |
| `sm90__cufft_1d_fp32` | `7744` | `1500` | `345` | `99.9% / 0.0% / 99.9%` | `661 / 0` | `16×512B` (`H0=7.46`, `0B=0.7%`, `α=0.496`) |
| `sm90__gemv_bf16` | `0` | `1500` | `98` | `99.9% / 99.8% / 99.9%` | `360 / 0` | `16×512B` (`H0=6.24`, `0B=0.3%`, `α=0.496`) |
| `sm90__gpu_bfs_pr` | `0` | `1500` | `360` | `99.9% / 0.0% / 99.9%` | `507 / 0` | `16×512B` (`H0=5.27`, `0B=33.5%`, `α=0.310`) |
| `sm90__sdpa_kv_decode` | `0` | `1500` | `98` | `99.9% / 99.8% / 99.9%` | `360 / 0` | `16×512B` (`H0=6.55`, `0B=0.2%`, `α=0.502`) |
| `sm90__spmv_csr` | `0` | `1500` | `348` | `99.9% / 0.0% / 99.9%` | `603 / 0` | `16×512B` (`H0=6.77`, `0B=12.6%`, `α=0.466`) |
| `sm90__stencil_3d_fp32` | `3264` | `1500` | `349` | `99.9% / 0.0% / 99.9%` | `681 / 0` | `16×512B` (`H0=7.51`, `0B=0.3%`, `α=0.503`) |

## 3. Hero Architecture Parity Verification (`Hero 1 @ 1.0 TB/s` vs. `Hero 2 @ 1.50 TB/s/stk Guardbanded`)

- **Hero 1 (`HERO_1_GPU_U0_R1_BASEDIE`):** Peak kernel `sm90__gemv_bf16` = `674.5 GB/s` (`67.45%` of `1.0 TB/s` Base Die ceiling; `1.0652×` speedup); `sm90__sdpa_kv_decode` = `550.7 GB/s` (`55.07%`); `nvbit__gemv_bf16` = `311.1 GB/s` (`31.11%`); all 13 remaining kernels = **`0.0 GB/s` (`0.00%` codec duty, `100.00%` PT)**.
- **Hero 2 (`HERO_2_GPU_U0_R2_UCIE_IOD`, `1.50 TB/s/stk` Guardbanded):** Peak kernel `sm90__gemv_bf16` = `730.6 GB/s` (`48.71%` of `1.50 TB/s/stk` ceiling; `1.1538×` @ `0ns` / `1.1535×` @ `4ns` UCIe-A — **bit-exact parity** with R2 `2.5 TB/s` ref on `16/16` kernels because `730.6 GB/s < 1,500 GB/s`!).
- **Shared RTL Windows:** Because controller frequency (`0.4535 GHz`), `N_sub = 3`, `hbm_lat_cyc = 13`, `codec_dec_cyc = 7`, and `U0 P99.95` `comp_bursts_512b` are identical across Hero 1 and Hero 2, the 16 exported `<kid>_peak_{stimulus,golden}.hex` files serve **BOTH** Hero 1 and Hero 2 without duplication.
