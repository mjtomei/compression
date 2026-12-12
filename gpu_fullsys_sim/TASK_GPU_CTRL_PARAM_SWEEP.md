# Task Brief for `%42` (`gpu-fullsys-sim`): Zero-Shortcut GPU Controller Parameter Sweep (`DBC 0..128 KB/PC`, `4 KB` vs. `512 B`, Real Finite `16 KB/PC` MTC, Adaptive Pass-Through, Strict Regime 1 Focus)

**Owner:** `%42` (`gpu-fullsys-sim`)  
**Requested by:** Matt via `%39` (`arch-sim-lead`)  
**CRITICAL PROTOCOL:**
- **DO NOT** run `tmux send-keys` into `%39`! Touch `/home/matt/compression/results/.gpu_ctrl_sweep_done` when finished.
- **DO NOT** overwrite any prior Step 1 / Step 2 GPU JSONs, reports, `accel-sim` baseline patches, or `FULL_FLOW_ASAP7_REPORT.md`! Create NEW versioned files listed below.
- Keep host CPU usage `<= 4` workers and `< 6 GB` RAM.

---

## Context (Real RTL Audit Finding & Matt's Request)
In our Stage-1 GPU Verilator audit (`results/gpu_stage1_verilator_cosim.json`), real `pc_hbm3e_ctrl_cap_bw` RTL under Regime 1 (`Verilator_R1_N1_U0`) dropped to **`0.811×` SM90 / `0.911×` NVBit (`0.671×` on `gemv_bf16`)** because the old GPU controller had **NO Decoded-Block Cache (DBC)** (forcing `92` HBM bursts = a full `4 KB` read+decode per `128 B` GPU L2 miss!) and **NO `512 B` sub-block / adaptive pass-through** for random/low-CR kernels (`bvh_raytrace`, `cufft_2d_fp32`, `graph_bfs_pr`). Meanwhile, `%53` ALREADY compiled and BSIM4-signed-off **`sram_dbc_16kb_6t`** (`16 KB/PC`) and **`sram_mtc_16kb_6t`** (`16 KB/PC`) with `0` BEOL DRC!

## Goal
Run a **100% honest, zero-shortcut GPU controller microarchitecture sweep** inside our real `Accel-Sim` GPU traces (**ALL 8 real `NVBit 1.8 .tracez` CUDA kernels** + **ALL 8 `SM90_H200` kernels**) modeling the **exact physical GPU controller datapath** (either via a clean versioned `Accel-Sim` HBM controller hook or cycle-accurate GPU L2-miss-trace replay directly extracted from the 8 real NVBit + 8 SM90 traces — **explicitly prefer direct patched `Accel-Sim` runs if fast enough (`<= 5 min`), or exact GPU L2-miss trace replay cross-checked against `Accel-Sim`!**):

### Mandatory Zero-Shortcut Modeling Rules (Same Rigor as CPU True-Tag Audit!)
1. **Real `4 KB` vs. `512 B` Fetch & Decode Amplification on Every `128 B` GPU L2 Miss:**
   - Every GPU L2 miss requests a `128 B` sector (`4 × 32 B` HBM bursts).
   - **On a DBC Hit (`2 ns` SRAM lookup):** Serve the `128 B` sector directly from on-controller DBC SRAM (`0` HBM bursts, `0` codec ops, `2 ns` latency!).
   - **On a DBC Miss:** Controller MUST read the **entire compressed block** (`4 KB / CR` bursts for `4 KB` mode, OR `512 B / CR` bursts for `512 B` mode!) from HBM3E, decode it through the codec (`#1 U0 @ 0.70V`: **`14 ns` @ `512 B`** vs **`81 ns` / `145 ns` @ `4 KB`**; `#5c D2 @ 0.70V`: **`30 ns` @ `512 B`** vs **`~272 ns` @ `4 KB`**), install the decoded `4 KB` or `512 B` block into the finite `4`-way LRU DBC, and return the `128 B` sector to the GPU L2!
   - **On Dirty GPU L2 Writebacks (`128 B`):** Model realistic **RMW (read-modify-write)** when a `128 B` dirty write hits a compressed `4 KB` or `512 B` block not in DBC (write-back DBC coalesces consecutive `128 B` writes into one `4 KB`/`512 B` compress on DBC eviction!).
2. **Real Finite `4`-Way LRU On-Chip MTC (`16 KB/PC` = `sram_mtc_16kb_6t`, ZERO hardcoded `96%` coin flip!):**
   - `512` `32 B` entries/PC (`4`-way LRU, indexed by `4 KB` page in `4 KB` mode or `4 KB` super-block in `512 B` mode).
   - On MTC miss: pay real serial HBM BTT lookup (`1`–`2` bursts = `32–64 B` from HBM!) before reading the compressed block! Report **actual measured MTC hit %** per kernel!
3. **Real GPU Ratios (`4 KB` vs `512 B`) from `%6`'s Real 19-WL GPU Corpus (`results/hbm_phy_7nm_gpu_pareto_results.json`):**
   - Check if `512 B` GPU ratios exist in `results/hbm_phy_7nm_gpu_pareto_results.json`; if only `4 KB` ratios are recorded for some kernels, derive conservative `512 B` ratios using our measured `512 B / 4 KB` ratio retention (`~95–97%` for `U0`, `~90–94%` for `D2`, explicitly documented in the report!).
4. **Strict Regime 1 (`1.0×` Nominal HBM3E Pin BW) Primary Focus (Per Matt's Priority Pivot!)** + **Regime 2 (`2.0×`) Reference Column:**
   - Primary silicon hero (Stage 4): **`3 nm` On-Chip `#1 U0 @ 0.70 V` (`~7.5 mm²/stack` R1)** and **`3 nm` I/O Chiplet `#5c D2 @ 0.70 V` (`~40 mm²/stack` R1)**.

---

## Sweep Matrix (All 8 Real NVBit 1.8 Kernels + 8 SM90_H200 Kernels)
1. **Baselines:**
   - `Uncompressed_HBM3E` (`1.000×`)
   - `BPC_128B` (`8 ns`, `128 B` sector — zero overfetch, `1.24×` BF16 CR)
   - `DFloat11_SW_SM` (SW SM Huffman)
2. **DBC Capacity Knee Sweep (`4 KB` Mode vs. `512 B` Mode, `#1 U0 @ 0.70 V`, Strict Regime 1) — EXTENDED TO `32 MB/STACK`!**
   - `4 KB` mode × `DBC = {0, 16, 32, 64, 128, 256, 512, 1024} KB / PC` (`0`, `0.5`, `1.0`, `2.0`, `4.0`, `8.0`, `16.0`, `32.0 MB/stack` — also report `7 nm` & `3 nm` SRAM `mm²` for every point, matching our CPU DBC saturation sweep!)
   - `512 B` mode × `DBC = {0, 16, 32, 64, 128, 256, 512, 1024} KB / PC`
   - Report per-kernel: **Speedup vs Uncompressed**, **DBC Hit %**, **MTC Hit %**, **Effective HBM Read Amplification (phys bytes / logical 128B bytes)**, and **Codec Duty %**!
3. **`#5c D2 @ 0.70 V` (`30 ns` `512 B` / `272 ns` `4 KB`, Strict Regime 1) at the Winning DBC Knee (`16 KB` & `32 KB/PC`)**
4. **Regime-2 (`2.0×`) Reference Check (`#1 U0 @ 0.70 V` R2 with `0 KB` vs `16 KB` vs `32 KB/PC` DBC, `4 KB` vs `512 B`):**
   - Show cleanly how DBC + `512 B` affects BOTH Regime 1 AND Regime 2!
5. **Adaptive GPU Mode (`Best(4KB, 512B, mode=00 Pass-Through)` + Simple Hardware CR/Amplification Predictor):**
   - Measure which kernels prefer `4 KB`, which prefer `512 B`, and which prefer `mode=00` Pass-Through (e.g., `bvh_raytrace`, `cufft_2d_fp32`, `adamw_fp32`), and verify `0` `< 0.95×` kernel regressions!

---

## Output Deliverables (New Versioned Files Only)
- Code/Runner: `/home/matt/compression/gpu_fullsys_sim/run_gpu_ctrl_param_sweep.py` (+ any clean helper in `gpu_fullsys_sim/`)
- JSON: `/home/matt/compression/results/gpu_ctrl_param_sweep.json`
- Report: `/home/matt/compression/GPU_CTRL_PARAM_SWEEP_REPORT.md`
- Sentinel: `/home/matt/compression/results/.gpu_ctrl_sweep_done`

Verify `0` NaNs/Infs across all JSON entries, verify `Uncompressed` matches baseline bit-for-bit (`1.000×`), and touch `/home/matt/compression/results/.gpu_ctrl_sweep_done` when finished!
