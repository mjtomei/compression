# Task for `%42` (`gpu-fullsys-sim`): Unified Rev-2 Controller Pre-Spec Verification (GPU `512 B` + `32 KB/PC` DBC + `N_MSHR` + Warmup-Gated Adaptive PT)

**Goal (Matt Directive):** We are designing a **SINGLE UNIFIED REV-2 CONTROLLER** (`pc_hbm3e_ctrl_dramcache_v2`) that hits peak performance on **BOTH** CPU DRAM-Cache (`Q4_64T_512B ↔ 1w_64B+SD`) **AND** GPU Flat Compressed Memory (`512 B` + `32 KB/PC` DBC + `16 KB/PC` MTC + Adaptive Pass-Through — dropping `4 KB` mode completely!).

Before we hand the locked Rev-2 spec to `%50`, verify the exact **GPU hardware parameters** under the **EXACT SAME finite cycle-accurate Rev-2 PC pipeline** (`N_MSHR` non-blocking, `16 KB` vs `32 KB/PC` DBC, single-port SRAM arbitration, `512 B` XOR-folded PC hashing, Strict Regime 1 `1 TB/s` + Regime 2 `2.5 TB/s` ref), AND fix the cold-DBC warmup leak we noted in `GPU_CTRL_PARAM_SWEEP_REPORT.md`!

## Non-Negotiable Constraints
- **NEVER overwrite prior JSON/MD files** (`gpu_ctrl_param_sweep.json`, `GPU_CTRL_PARAM_SWEEP_REPORT.md`, Step 1/2 baselines, or `FULL_FLOW_ASAP7_REPORT.md`)!
- Create NEW files ONLY:
  - `/home/matt/compression/results/gpu_rev2_unified_prespec.json`
  - `/home/matt/compression/GPU_REV2_UNIFIED_PRESPEC_REPORT.md`
- Host budget: `<= 4` workers, `< 6 GB` RAM (`spark-424d`).
- **DO NOT `tmux send-keys` into `%39`** — touch `/home/matt/compression/results/.gpu_rev2_prespec_done` when complete!

## Exact 4 GPU Questions to Nail Down for the Unified Rev-2 Spec

1. **Non-Blocking `N_MSHR` Sensitivity on GPU (`N_MSHR ∈ {1 [Rev-1], 2, 4, 8, 16}` per PC):**
   - Model exact finite `N_MSHR` + single-port `sram_mtc_16kb_6t` / `sram_dbc_16kb_6t` arbitration + `1 TB/s` Strict R1 codec pipe (`32 GB/s/PC`) across ALL `16` GPU workloads (`8` real `NVBit 1.8` + `8` `SM90_H200` kernels) at `512 B` + `32 KB/PC` DBC (`2× sram_dbc_16kb_6t`).
   - Does `N_MSHR = 4` or `8` eliminate all GPU Head-of-Line blocking (e.g., DBC hits never stall behind in-flight `512 B` codec decodes / HBM bursts)?
2. **Fix the Cold-DBC Warmup Leak in GPU Adaptive Pass-Through (Recovering the `+6–8%` `gemv_bf16` / `sdpa` Speedup with `0/16` Regressions!):**
   - Remember from `GPU_CTRL_PARAM_SWEEP_REPORT.md`: simple `eff_amp > 1.05` flipped `gemv_bf16` to Pass-Through (`65–95%` PT) during cold-DBC warmup before the `32 KB/PC` DBC had filled, leaving `+6–8%` on the table!
   - Test **3 ultra-simple hardware-only (`< 200` gates, zero workload hacks!) GPU Adaptive Pass-Through policies** at `DBC ∈ {16 KB/PC, 32 KB/PC}` under BOTH Strict R1 (`1 TB/s`) and R2 (`2.5 TB/s`):
     - **Policy A (Baseline from prior sweep):** Raw `eff_amp > 1.05` (no warmup gate).
     - **Policy B (Warmup-Gated Steady-State `eff_amp` + Hysteresis):** Ignore the first `W ∈ {64, 128}` DBC fills per PC (or per region) while DBC warms up, then evaluate rolling `eff_amp` (`256`-access window) with hysteresis (`> 1.10 → PT`, `< 0.95 → Comp`, `512`-access re-probe).
     - **Policy C (3-Wall Roofline Reuse from CPU!):** Reuse the **EXACT SAME `~700`-gate 3-Wall Roofline hardware already in `pc_hbm3e_ctrl_dramcache`** (`lat_wall`, `hbm_wall`, `codec_wall`) comparing Compressed `512 B` vs Pass-Through on sampled leader sets (or rolling steady-state counters)!
   - Report per-kernel speedup, `PT%`, `< 0.95×` regression count (`target: 0 / 16`!), geomean across all 16 kernels, and LLM-inference (`gemv`/`sdpa`/`layernorm`) geomean!
3. **Live `Accel-Sim` Cross-Check on the Winning Unified Rev-2 Config (`512 B` + `32 KB/PC` DBC + `N_MSHR` + Best Adaptive Policy):**
   - Run live `Accel-Sim` on `nvbit_gemv_bf16`, `nvbit_gemm_fp16`, `nvbit_sdpa_attn`, `nvbit_stream_add`, and `nvbit_scatter_gather` (Strict R1 `#5c D2 0.70V` & `#1 U0 0.70V` + R2 ref) to prove real SM90 warp-scheduler speedup + `0` regressions on `stream_add` / `scatter_gather`!
4. **Multi-GPU Capacity & Safety-Buffer Quick Check (`Matt's Locked Rules: 5% KV Safety Buffer + 10% Training Reserve`):**
   - Using the verified `512 B` LLM compression ratios (`98.3–99.6%` of `4 KB` CR!), verify whether **dropping `4 KB` mode completely** preserves our exact Multi-GPU `Llama-3-70B` / `Llama-3-405B` stack/node reduction claims with Matt's mandatory `5%` KV safety buffer and `10%` training reserve!

## Hard Sanity Assertions
- `0` NaNs/Infs; strict `1 TB/s` R1 codec/bus enforcement (`<= 1,024 GB/s`); `0` workload-specific hacks; exact `512 B` block-aligned XOR PC hash!
- Touch `/home/matt/compression/results/.gpu_rev2_prespec_done` when all outputs & report are audited!
