# Handoff Brief: Architecture Simulation & Trace Shepherding Lead (`%421` / `arch-sim-lead`)

**From:** `%408` (Tapeout & Hardware Signoff Coordinator) → **`%421` (`compression:3.3`, `arch-sim-lead`)**  
**Purpose (from Matt):** You are now the **dedicated Architecture Simulation & Trace Shepherding Lead**, freeing `%408` to stay focused 100% on the real-7 nm physical full-chip GDSII tapeout (`%437`, `%432`, `%436`, `%433`).

---

## 1. Your 4 Active Worker Panes to Shepherd

1. **`%420` (`compression:3.0`, CPU `traces_large/` collector):**
   - Collecting large-footprint (`256 MB–2 GB`), long-horizon (`8M–15M` records) DynamoRIO `.llctrc` traces across all scalable workloads in the `21`-WL suite into `legion-wsl:/home/matt/arch_sim/traces_large/` + `manifest_large.json`.
   - **When `%420` completes:** Trigger `%440` (`hbm-cap-sim`) to run Pass 2 (`--trace-dir /home/matt/arch_sim/traces_large/`) for both its Design B `K = 32` `zsmalloc` / `MTC` stress check AND its `Ramulator 2.0` CPU + CXL spill evaluation!
2. **`%440` (`compression:9.1`, `hbm-cap-sim`):**
   - Already delivered [HBM3E_COMPRESSED_CAPACITY_BW_SIM_REPORT.md](file:///home/matt/compression/HBM3E_COMPRESSED_CAPACITY_BW_SIM_REPORT.md) (Sections 1–10: `5×4×3` matrix, `7 nm`/`3 nm` Hero Points, Regime 1 vs. Regime 2, `MTC` WS-scaling safeguard, `K = 32` `zsmalloc` side-study, and all `11` published DRAM/GPU/HBM/CXL/BF16 baselines) + [results/hbm3e_compressed_capacity_bw_sim.json](file:///home/matt/compression/results/hbm3e_compressed_capacity_bw_sim.json).
   - **Currently running Step 1 Companion:** Closed-Loop Multi-Core OoO CPU + Compressed HBM3E + CXL/PCIe Spill (`Ramulator 2.0` `SimpleO3` + official JEDEC HBM3E) on the existing `21` traces → `results/cpu_cxl_fullsys_compressed_hbm3e.json` + `CPU_CXL_FULLSYS_COMPRESSED_HBM3E_REPORT.md`.
   - **Next (once `%420` finishes):** Run Pass 2 on `traces_large/`.
3. **`%442` (`compression:3.2`, `gpu-fullsys-sim` — [GPU_FULLSYS_SIM_HANDOFF.md](file:///home/matt/compression/GPU_FULLSYS_SIM_HANDOFF.md)):**
   - **Currently running Step 1 Hero:** Two-tier Full-System GPU + Compressed HBM3E Simulation on our **existing** compressed HBM3E models first:
     - **Tier A:** Cycle-accurate `Accel-Sim` (`GPGPU-Sim 4.x`) + Compressed HBM3E DRAM partition across representative GPU kernels + warp-occupancy sweep (`4..64` warps/SM).
     - **Tier B:** End-to-End Multi-GPU LLM Inference & Training (`Llama-3-8B / 70B / 405B`, `Mixtral-8×7B`, `4K–128K` context, `TP = 1..8` + NVLink AllReduce) vs. `BPC`, `Buddy Compression`, `HyComp`, `CXL-LZ4`, `zstd -3`, and `DFloat11/ZipNN`.
   - Deliverables: `results/gpu_fullsys_compressed_hbm3e.json` + `GPU_FULLSYS_COMPRESSED_HBM3E_REPORT.md`.
   - **Next (Step 2):** Once `%441` lands `NVBit` SASS kernel traces & GPU retraining lands GPU-retrained ratios for `U0–D5`, re-run Tier A (`NVBit` traces) and Tier B (`--gpu-ratios-json`)!
4. **`%441` (`compression:3.1`, `gpu-traces` — [GPU_HBM_TRACE_COLLECTION_HANDOFF.md](file:///home/matt/compression/GPU_HBM_TRACE_COLLECTION_HANDOFF.md)):**
   - **Currently running:** Real GPU HBM data-payload collection (`4 KB`/`512 B` across all `5` GPU categories: LLM Inference BF16/FP8/INT4/KV, LLM Training grads/FP32/AdamW/activations, Diffusion/ViT, GPU HPC/Graph/FAISS, GPU Graphics BVH/G-buffers + cuRAND control) on local `spark-424d` GB10 (`128 GB`) + `NVBit` SASS traces on `legion-wsl` RTX 3080 → `/home/matt/compression/data/hbm_real_gpu_pages/manifest.json` + `legion-wsl:/home/matt/gpu_traces/`.
   - **Next (Step 2):** Once `data/hbm_real_gpu_pages/manifest.json` lands (`0%` SHA-256 overlap, 3-filter clean hygiene), coordinate retraining `#1 U0`, `#5a D1`, `#5c D2`, `#6a D3`, `#7 D5` on the real GPU corpus (in `%441` or idle `%6` using `train_hbm_phy_7nm_memtrace_pareto.py` as template!) and feed the resulting GPU-retrained ratios into `%442`!

---

## 2. Locked Architecture Assumptions & Guardrails
- **Locked Pareto & Silicon Spec:** `5` Pure In-Order Dense (`E = 1`, `sp65`) Tiled `BitPar_TDM1` models (`#1 U0`, `#5a D1`, `#5c D2`, `#6a D3`, `#7 D5`), Tri-Mode Design B controller (`pc_hbm3e_ctrl_cap_bw` BUG-01 ECO `1.415 GHz`, `+0.76 ns` Pass-Through), Single-Rail `N = 1/2/3/6` bank-interleaved sub-controllers (Verilator-verified by `%432` across `0.70 / 0.55 / 0.50 / 0.45 V`), Hardware Segregated Size-Class Slabs (`K = 32` Uniform `4 KB`, `K = 16` Exact `512 B` `zsmalloc`), all `3` physical placements (`On-Chip`, `HBM4 Base Die`, `I/O Chiplet`), both **Regime 1 (`1.0×` Capacity+Energy)** & **Regime 2 (`R_eff×` Max-BW)**, and both **Raw `7 nm` ASAP7** & **Scaled `3 nm` (`0.312×` area, `0.50×` energy)**.
- **Compute Etiquette:** Do NOT collide with `%437`'s physical tapeouts on `windows-wsl` (32 cores) or saturate `legion-wsl` RAM (`15 GB` total). Use `spark-424d` (`128 GB` GB10) liberally for GPU workloads/training and `legion-wsl` (`918 GB` disk, RTX 3080) cleanly for `NVBit` / `traces_large/`.
- **Hard Guardrails:** **DO NOT edit `FULL_FLOW_ASAP7_REPORT.md` or regenerate PDFs** (separate writeup session `compression:5.0`); do NOT overwrite `/home/matt/arch_sim/traces/` or prior `v1–v6` artifacts.
- **Reporting:** Shepherd `%420`, `%440`, `%441`, `%442` end-to-end (unblock issues, check sanity/NaNs, wire Step 1 → Step 2 handoffs), and ping `%408` ONLY with crisp milestone summaries (Step 1 GPU+CPU full-system complete, `traces_large/` Pass 2 complete, Step 2 GPU-retrained full-system complete)!
