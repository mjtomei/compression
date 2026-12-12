# Handoff Brief: Full-System Cycle-Accurate GPU + Compressed HBM3E Simulation (`gpu-fullsys-sim` in `compression:3`)

**From:** `%408` (Coordinator) → **`gpu-fullsys-sim`** (new pane in `compression:3` `cache` window — sibling to `%420` [CPU `traces_large/`] and `gpu-traces` [GPU trace collector])  
**Goal (from Matt):** Build and execute a **two-tier Full-System GPU + Compressed HBM3E Architecture Evaluation** quantifying **real end-to-end GPU application speedups** (SM IPC, kernel execution time, LLM `Tokens/sec`, `TTFT`, `TPOT`, Max Batch Size, Training Step Time, GPU-count reduction `1` vs `2` vs `4` GPUs, and `J/token` system energy!) across:
- **All `3` Physical Placements:** `On-Chip` (GPU compute die), `HBM4 Logic Base Die` (drop-in stack), and `Disaggregated I/O Chiplet` (UCIe D2D),
- **Both Sizing Regimes:** **Regime 1** (`1.0×` nominal BW, lower `VDD` / higher capacity) vs. **Regime 2** (`R_eff ×` pin-saturating max BW multiplication),
- **Both Raw `7 nm` ASAP7 & Scaled `3 nm`** Hero Operating Points (`#1 U0`, `#5a D1`, `#5c D2`, `#6a D3`, `#7 D5` with `K = 32` `zsmalloc` + Single-Rail `N = 1/2/3/6` verified controllers + `mode = 2'b00` Pass-Through),
- **All Landmark Published GPU / HBM Baselines:** Uncompressed HBM3E, `BPC` (ISCA '16), `Buddy Compression` (ISCA '20 — with real NVLink/PCIe spill!), `HyComp-Best` (ISCA '15), `CXL-LZ4 + zsmalloc`, `zstd -3`, and **`DFloat11 / ZipNN` (NeurIPS '25 — explicitly modeling its GPU SM warp decompression overhead vs. our `0%` SM overhead!)**.

---

## 1. Two-Tier Full-System GPU Simulation Architecture

### Tier A — Kernel-Level Cycle-Accurate GPU Simulation (`Accel-Sim` / `GPGPU-Sim 4.x` + Compressed HBM3E Backend)
1. **Tooling:** Clone & build **`accel-sim-framework` (`GPGPU-Sim 4.x`)** on `windows-wsl` (or `spark-424d` / `legion-wsl` — check `ps` / CPU load first; `spark-424d` has plenty of free ARM64 cores, `legion-wsl` x86_64 has `918 GB` free disk & RTX 3080, `windows-wsl` has 32 cores once `%437` finishes!).
2. **Compressed HBM3E Memory Partition Integration inside `GPGPU-Sim`:**
   - Configure a realistic modern HBM3E GPU target (`H100 / B100`-class SMs: `64` warps/SM, `128 KB` L1/SMEM, `50–64 MB` L2, `HBM3E` `32` PCs/stack × `31.25 GB/s` = `1.0 TB/s`/stack, `4–6` stacks!).
   - Integrate our **exact Design B + `K = 32` `zsmalloc` + `MTC` + `3` placements (`On-Chip`, `HBM4 Base Die`, `I/O Chiplet`) + `Regime 1 / Regime 2` + `mode = 2'b00` Pass-Through** latency & effective burst-length model directly into `GPGPU-Sim`'s DRAM memory partition (`dram_t` / `memory_partition_unit`) — cross-validated against `%440`'s `hbm_sys_sim/hbm3e_cycle_sim.cpp`!
3. **Real GPU Kernels Evaluated (ingesting `gpu-traces`'s `NVBit` SASS + compression-map traces):**
   - `GEMV BF16` (memory-BW-bound LLM decode),
   - `SDPA / FlashAttention Decode` (long-context KV-cache-bound),
   - `AdamW Optimizer Step` (read/write bandwidth + capacity-bound training!),
   - `SpMV CSR` & `GPU BFS / PageRank` (irregular graph/sparse memory!),
   - `3D Stencil FP32` & `cuFFT` (streaming HPC),
   - `BVH Raytrace` / `G-Buffer` (graphics — `BPC` home turf!).
4. **Core Question Answered by Tier A:**
   - **Exact GPU SM IPC & Kernel Speedup (`×`)** — directly proving that GPU warp-level parallelism (`64` warps/SM) **completely hides `+85–136 ns` (`0.70/0.55 V`) codec latency** while turning `1.3–3.2×` HBM burst reduction into **real `+25%` to `+85%` end-to-end GPU kernel speedups**!
   - Also run a sensitivity sweep of **warp occupancy (`4 / 8 / 16 / 32 / 64` active warps/SM)** to map the exact crossover where warp latency hiding absorbs codec latency (`U0 @ 0.70V` vs `U0 @ 0.50V` vs `D2 @ 0.50V`)!

### Tier B — End-to-End Multi-GPU LLM Inference & Training Full-System Simulator (`gpu_fullsys_sim/sim_gpu_llm_system.py`)
1. **Calibrated Directly to Tier A (`Accel-Sim`) + `%440`'s `hbm3e_cycle_sim.cpp` + Real Silicon Power (`%433`/`%437`):**
   - Models complete **`Llama-3-8B`**, **`Llama-3-70B`**, **`Llama-3-405B`**, and **`Mixtral-8×7B` MoE** across:
     - **Inference Decode & Prefill:** `BF16`, `FP8`, and `INT4/Q4` weights + `4K / 32K / 128K` context KV cache + batch sizes `BS = 1, 8, 32, 64, 128`!
     - **LLM Training (Fwd + Bwd + AdamW):** activations + gradients + FP32 master weights + AdamW `m`/`v` states!
   - Explicitly models:
     - **SM Tensor Core compute vs. HBM3E streaming bandwidth + warp-hidden latency** (calibrated to Tier A `Accel-Sim`!),
     - **Multi-GPU Tensor Parallelism (`TP = 1, 2, 4, 8`) + NVLink AllReduce communication overhead** (showing the HUGE real-world win when compressed HBM3E lets `Llama-3-70B` fit on **`1–2` GPUs instead of `2–4` GPUs** — eliminating NVLink AllReduce stalls AND halving GPU cluster power/cost!),
     - **Exact `DFloat11` SM Decompression Penalty** (consuming SM warp cycles + shared memory / L2 bandwidth during GEMV decode) vs. our **zero-SM-overhead hardware HBM3E controller**!
     - **Exact `Buddy Compression` (ISCA '20) PCIe/NVLink Spill Penalty** (since `100%` of BF16 pages exceed its `50%` HBM slot!).
     - **Both Zero-Shot Ratios (already measured) AND GPU-Retrained Ratios (auto-updated once `%6` finishes retraining `U0–D5` on `gpu-traces`'s GPU corpus!)**.
2. **Metrics Reported:**
   - **Throughput (`Tokens/sec` decode, `TTFT ms`, `TPOT ms/tok`, `Samples/sec` training)**,
   - **Max Serving Batch Size & Max Context Length per GPU (`1` stack / `1` GPU)**,
   - **Minimum GPUs Required (`1` vs `2` vs `4` vs `8` GPUs)**,
   - **Total System Energy per Token (`mJ/token` = GPU SMs + HBM3E DRAM/PHY/Refresh + Compressor/Ctrl + NVLink!)** — across all `3` placements (`On-Chip`, `HBM4 Base Die`, `I/O Chiplet`), Regime 1 vs. Regime 2, and `7 nm` vs. `3 nm`!

---

## 2. Immediate Execution Plan (Zero Blocking!)
1. **Start Immediately (Do NOT wait idle for `gpu-traces`!):**
   - Build & verify `Accel-Sim` (`GPGPU-Sim 4.x`) + our Compressed HBM3E DRAM partition hook.
   - Build & run Tier B (`sim_gpu_llm_system.py`) right away using our already-verified `%440` numbers + Llama-3 VRAM ratios (and wire a `--gpu-ratios-json` flag so it re-runs in `5 seconds` the moment `%6` lands GPU-retrained ratios!).
   - Coordinate directly with your sibling pane `gpu-traces` in `compression:3` to pull its `NVBit` SASS + payload traces into Tier A (`Accel-Sim`) as soon as each kernel finishes!

---

## 3. Deliverables
1. Code: `/home/matt/compression/gpu_fullsys_sim/` (`accel_sim_hbm_patch/`, `sim_gpu_llm_system.py`, `run_gpu_fullsys_eval.py`)
2. Master JSON: `/home/matt/compression/results/gpu_fullsys_compressed_hbm3e.json`
3. Report: `/home/matt/compression/GPU_FULLSYS_COMPRESSED_HBM3E_REPORT.md`
4. **DO NOT edit `FULL_FLOW_ASAP7_REPORT.md` or regenerate PDFs.** Notify `%408` via `tmux send-keys -t %408` at major milestones (Tier B complete, Tier A `Accel-Sim` complete, final retrained update)!
