# Locked Post-Signoff Co-Simulation & Final Verification Plan (100% Final Real-Weight Silicon!)

**Trigger & Priority Lock (Updated by Matt 2026-12-07 08:47):**
- **REGIME 2 (`32×2` GPU) IS PAUSED** until the GPU controller update is finalized.
- **PRIORITY #1 RIGHT NOW:** Full signoff of Regime 1 (`32×1`) with the **NEW CPU Hardware Compressed HBM3E DRAM-Cache controller (`pc_hbm3e_ctrl_dramcache`, `%50`)** + **all `18/18` compiled transistor-level BSIM4 SRAMs/ROMs/AVFS (`%53`, incl. `sram_mtc_16kb_6t`, `sram_dbc_16kb_6t`, `sram_mbpf_512b_6t`)** + **all 5 real weight-baked codec models (`%33`, Waves 1–5)** + **validated CPU DRAM-Cache (DDR5 & CXL 3.0) arch sims driven by the real Verilator hardware model** — **ZERO black boxes and ZERO stand-in models anywhere** — before resuming Regime 2!

**NON-NEGOTIABLE FINAL-VERSION REQUIREMENT (Locked by Matt):**
Every final full-chip test (`%54` & `%55`) AND every stage of the architectural co-simulation (`%39` & `%57`) MUST link **100% FINAL silicon artifacts — ZERO pre-baked proxies, ZERO pre-zsmalloc controllers, ZERO black-box SRAMs:**
1. **Real GPU-weight-baked unique leaf macros (`%33`):** `u0_gpu_*`, `d1_gpu_*`, `d2_gpu_*`, `d3_gpu_*`, `d5_gpu_*` + `blk_hfv3_online_ctrl_{d78,d162,d384}` (including end-to-end PyTorch-vs-Silicon bit-exact check on real memory/GPU trace bytes!),
2. **Upgraded `K = 32 / K = 16` `zsmalloc` controller + hardened `N = 2/3/4/6` glue (`%50`, DONE):** `pc_hbm3e_ctrl_cap_bw` (`1.451 GHz`, `0` LEF diff) + `pc_hbm3e_nway_glue_n{2,3,4,6}`,
3. **All `15/15` real compiled transistor-level SRAMs/ROMs + AVFS canary (`%53`, DONE):** real BSIM4 `ngspice-42` `0.70 V / 0.50 V × 55°C / 90°C` `.lib`s (`3–10×` lower SRAM power than old `AUX_SPECS`!) & behavioral/SDF models,
4. **Final `0`-DRC `BUG-05c`-clean PC banks & Stage-3 full-chip tops (`%49`):** Pass-1 Regime 1 (`32×1`) & Pass-2 GPU Regime 2 (`32×2`).

---

## 3-Stage Closed-Loop Co-Simulation Architecture (Approved by Matt)

### Stage 1 — Cycle-Accurate Closed-Loop Delay Feedback (`Arch Sim ↔ Final Verilator RTL`)
- Compile our exact **FINAL** signed-off RTL (`K = 32` `zsmalloc` `pc_hbm3e_ctrl_cap_bw` + `pc_codec_lane_arbiter` + `pc_hbm3e_nway_glue_n{2,3,4,6}` + real GPU-weight-baked codec pipeline + compiled SRAM timing) in **Verilator 5.055** (`> 100K` cyc/s).
- Plug the Verilator C++ model directly into the architectural simulators (`%39` / `%42` `Accel-Sim` & Multi-GPU LLM + `%56` `Ramulator 2.0` / `hbm3e_cycle_sim.cpp`) so every memory transaction receives **exact hardware cycle-accurate delay feedback** (backpressure, `MTC` hit/miss, `zsmalloc` same-class/cross-class reuse, arbiter queuing, `mode = 00` Pass-Through).

### Stage 2 — Architectural Pin-Level Event Trace Windows & Cycle-Accuracy Spot-Check!
- Architectural simulators dump **exact cycle-by-cycle pin-level stimulus windows** (`1,000–2,000` consecutive cycles each, with real `256`-bit trace data beats, real idle/stall gaps, `MTC` misses, and mode transitions) across representative phases:
  1. **GPU peak streaming:** `gemv_bf16`, `sdpa_kv`, `adamw`
  2. **GPU / CPU sparse & stall-heavy:** `spmv`, `gapbs_bfs`, `duckdb` (exposes idle clock-tree + `SLVT` leakage!)
  3. **Consumer Pass-Through (`mode = 2'b00`)**
- **MANDATORY Cycle-Accuracy Spot-Check (Requested by Matt):** Replay those exact arch-generated event traces through **BOTH** the final Verilator model AND **`%55`'s FINAL `.sdf`-annotated `iverilog -gspecify` post-route gate-level netlist (linked with real GPU-weight-baked macros + `zsmalloc` controller + compiled SRAMs!)**, asserting **`0`-cycle / `0`-bit mismatch** on every `host_resp_*`, `hbm_cmd_*`, `codec_clk_en`, and `mtc_hit` cycle AND bit-exact match vs. PyTorch weights!
- **MANDATORY Imperfect-Clock & Noisy-I/O Stress (`noisy_clk_io`, Locked by Matt):** All final SDF-GLS signoffs (`pc_hbm3e_ctrl_cap_bw`, `nway_glue_n{2,3,4,6}`, `BUG-06`-clean PC banks `U0–D5`, Stage-3 `32×1` / `32×2` full-chips, and Stage-2 Co-Sim replays) MUST pass under realistic imperfect external clocking & noisy I/O timing:
  1. **Imperfect external PLL clock:** cycle-to-cycle random period jitter (`±15 ps` @ `0.70 V / FF 1.20 GHz`, `±25 ps` @ `0.50 V 0.342 GHz`) + duty-cycle distortion (`DCD`, `±20 ps` @ `0.70 V / FF`, `±35 ps` @ `0.50 V` stressing ICG latches), reproducible fixed seed;
  2. **Noisy per-pin / per-cycle input arrival delays:** independent randomized launch delays spanning each block's realistic SDC `[t_in_min, t_in_max]` window (stressing both boundary early-hold & late-setup) + randomized `rst_n` deassertion phase jitter;
  3. **Explicit primary output stability window monitor:** asserts every primary output bus/valid/ready is settled and X/Z-free across `[T_edge - t_out_setup, T_edge + t_out_hold]` (`80 ps / 40 ps` @ `0.70 V`, `150 ps / 80 ps` @ `0.50 V`) on every jittered capture edge!

### Stage 3 — Event-Driven Time-Based SDF-VCD Stimulus Power & Leakage Audit (`%57`)
- Feed the `.vcd` waveforms generated directly from Stage 2's arch-trace FINAL SDF-GLS replays into **`%57`'s C++17 event-driven `.vcd + .lib + .spef` time-based power engine** (using **`%53`'s real BSIM4 `60`-corner SRAM/ROM `.lib`s**, **`%50`'s `zsmalloc` controller**, and **`%33`'s real GPU-weight-baked leaf macros**!).
- Measure true workload-driven **`P(t)` waveforms, peak `mW` / `di/dt` (vs. PSM IR-drop!), exact `.sdf` glitch `%`, idle-bubble clock-tree burn, and exact state-dependent static leakage at BOTH `55°C` nominal and `90°C` stacked HBM4 Base Die (`SLVT` vs. `LVT` & power-gating)** — surfacing any real leakage, clock-gating, or thermal issues directly on real workload traffic!

---

## Stage 4 — Locked Realistic Multi-Stack `7 nm` & `3 nm` Final Arch Table Regeneration (`%39`)
When `%49` (final Stage-3 `32×1` & GPU `32×2` areas/Fmax) and `%57` (final 4-level SDF-VCD power across `U0–D5`) close, `%39` MUST regenerate the final holistic CPU/CXL and GPU/LLM tables applying Matt's locked physical realism bounds:
1. **Always report BOTH per-stack (`1 TB/s`) AND full-system (`6`-stack H200 / `8`-stack B200) silicon area** in every table (never hide the `×6` stack multiplier!).
2. **Add `3 nm` On-Chip `#1 U0 @ 0.70 V` (`N = 1`, R1 `~7.5 mm²/stack = 45 mm²/6-stack` & R2 `~19 mm²/stack = 114 mm²/6-stack`, `~90–145 ns`)** as the primary on-chip GPU hero (superseding the oversized `0.55 V N = 2` on-chip `D1` point; note `0.55 V N = 2` on-chip `U0` is strictly for `1–2`-stack / edge GPUs, not `6`-stack H200).
3. **Move `D1` & `D2` GPU Regime 2 (`32×2`, `0.70 V`) cleanly to Dedicated `3 nm` I/O Chiplets** (`2` stacks per MI300X/Rubin-class IOD: `D1 ~82 mm²/IOD`, `D2 ~194 mm²/IOD`).
4. **Use `%57`'s real `90°C LVT` SDF-VCD power for `0.50 V` HBM4 Base Die** (`110 mm²`/stack, `~65 mm²` usable, `< 15 W` ceiling): `#1 U0 @ 0.50 V LVT` (`~22 mm²` R1 / `~44 mm²` R2 @ `3 nm`, `1.91–2.11 pJ/b` measured `7 nm` → `~1.05–1.15 pJ/b` & `< 10 W` peak @ `3 nm`, net `-21%` CPU energy saving & energy-neutral on GPU!) and `#5a D1 @ 0.50 V LVT` (`~46 mm²` R1 @ `3 nm`).
5. **Explicitly label `#6a D3` R2 (`~350 mm²/stack` @ `3 nm`) & `#7 D5` (`~61 mm²` `2×2` `128 GB/s` CXL @ `3 nm`) as CXL expander AIC / single-stack Pareto ceilings** (not `6`-stack monolithic GPU options).
