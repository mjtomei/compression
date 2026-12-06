# Post-Closure Number-Sync Checklist (Side Tracker)

This checklist tracks every physical signoff, stimulus-power, ML, and architectural simulation number that must be refreshed across [abstract.txt](file:///home/matt/compression/abstract.txt), the paper ([reports/monograph/](file:///home/matt/compression/reports/monograph/)), and the interactive explorer ([HBM_Pareto_Interactive_Architecture.html](file:///home/matt/compression/reports/HBM_Pareto_Interactive_Architecture.html)) as each placed-and-routed design finishes closing.

---

## 1. Completed in Current Pass
- [x] **Reconciled `NC-1` (`U0`) 7 nm routed area & 3 nm PHY share:** Replaced the older `9.49 mm²` (`59.3%` of `16 mm²` PHY) analytic estimate with the verified placed-and-routed 32-PC bank area **`20.35 mm²`** (`32 × 0.6358 mm²` from `pc_bank_u0_cap_bw`, `0` DRC), scaling to **`6.35 mm²` (`39.7%` of a `16 mm²` HBM3E PHY at 3 nm)** in `abstract.txt`, `main.tex`, `ch01_intro.tex`, `ch02_ml_arch.tex`, and `ch04_microarch.tex`.
- [x] **Updated `NC-1` energy to stimulus-verified SDF-VCD numbers** (`results/hbm_pareto_sdf_vcd_power.json`): `4.01 pJ/b` (`32.87 W`) at `0.70 V` and `1.91 pJ/b` (`15.75 W`) at `0.50 V` on real CPU 4 KB traces (`4.51` / `2.13 pJ/b` on GPU traces).
- [x] **Hardened Standalone Single-Rail `N`-Way Glue Macros (`hbm_phy_io_bank/nway_glue_hardened.json`):** Closed `pc_hbm3e_nway_glue_n{2,3,4,6}` at `0` DRC and `0` gate-sim/X-prop errors (`n2`: `139.97 µm²/PC = 0.00448 mm²` ×32 PC, `5.44 GHz` @ `0.70 V` / `2.94 GHz` @ `0.55 V`; `n3`: `179.63 µm²`, `1.23 GHz` @ `0.50 V`; `n4`: `223.95 µm²`; `n6`: `272.94 µm²`, `0.70 GHz` @ `0.45 V`) and synced into `ch01_intro.tex`, `ch04_microarch.tex`, and explorer.
- [x] **GPU Stage-2 Unseen Inter-Workload CV (`GPU_FULLSYS_COMPRESSED_HBM3E_STEP2_REPORT.md` §5):** Integrated verified `19-LOO` / `5-Fold` unseen GPU generalization (`NC-3` `1.471×`/`1.456×`, `NC-4` `1.499×`/`1.465×` W/KV; `2→1 GPU` at `-20.8%` E on `3 nm NC-1@0.55V R2`; `MaxBS=21–22`, `1.26–1.28×` tok/s on `NC-3/NC-4`) into `ch01_intro.tex`, `ch02_ml_arch.tex`, and `ch05_comparch.tex`.
- [x] **Three-Version Outside-IP Overhead Budget, CoWoS Package Layouts, Shoreline BW-Density, & Regime-2 I/O BOM (`GPU_REGIME2_PACKAGE_LAYOUT.md`):** Added full 3-version block diagram (Fig. 1.5), 6-stack CoWoS-S Layout A vs. CoWoS-L Layout B package floorplans (Fig. 5.3, highlighting **`~80 mm²` net GPU compute-die area freed** by moving `96 mm²` HBM PHYs off-die and replacing with `~15 mm²` `UCIe-A` PHYs), shoreline BW-density proof (`0.11` HBM3E vs. `1.3–1.8 TB/s/mm` `UCIe-A` vs. `>10 TB/s/mm` M6–M9), itemized Regime-2 I/O BOM (`+0.35–0.68 mm²/stack` North widening, `0` MTC scaling), and explicit R1-only Base Die vs. R1&R2 On-Chip/Chiplet framing across `ch01_intro.tex`, `ch05_comparch.tex`, and explorer.

---

## 2. Pending Physical Place-and-Route & `.sdf` GLS Closures
When each item closes cleanly (`0` TritonRoute DRC + `0` KLayout BEOL errors + `0` `.sdf` GLS setup/hold/X-prop/deadlock violations), update its exact die area (`µm × µm` & `mm²/TB`), post-route `Fmax`, and wire RC in `ch04_microarch.tex`, `ch02_ml_arch.tex` (`tab:ch2-ladder`), and `HBM_Pareto_Interactive_Architecture.html`:

- [ ] **Hardware `K=32` (`4 KB`) / `K=16` (`512 B`) `zsmalloc` 0-LEF-Diff Controller Closure (`hbm_phy_io_bank/harden_zsmalloc_ctrl_0lefdiff.py`):** Paper anticipates the in-place `0`-LEF-diff upgrade inside `155.52 × 69.12 µm`; once P&R + `.sdf` GLS finishes, record exact cell count, post-route `Fmax` (verify `≥ 1.20 GHz` @ `0.70 V` SLVT/LVT), and active `pJ/b` delta in `tab:ch4-ctrl`.
- [ ] **Regime-2 Full-Chip Stacked 2-Bank Stage-3 Closure (`fc_signoff/hbm_pareto_fc/run_regime2_fullchip_stage3.py`):** Record final routed `64`-bank (`32 × 2`) GPU full-chip die dimensions, `0` DRC, and `.sdf` GLS pass across `NC-1`–`NC-4` behind `pc_hbm3e_nway_glue_n2`, and verify exact Regime-2 7 nm / projected 3 nm die areas in `tab:ch5-placements` and `tab:ch5-versions`.
- [ ] **`NC-1` (`U0`) 1-PC Bank `0.70 V @ 1.20 GHz` `.sdf` Hold Fix:** Currently PASS at `0.50 V (0.342 GHz)` and `0.70 V (0.40 GHz)`, FAIL at `0.70 V (1.20 GHz)` (`15` hold violations + deadlock in `results/hbm_pareto_fullchip_sdf_gls.json`). Re-verify `0.70 V` & `ff_hold_min` PASS after CTS/hold ECO.
- [ ] **`NC-1` (`U0`) 32-PC Full-Chip Top Routing:** Currently placed, DRT not closed. Record final routed `32-PC` die size (`mm × mm`), top-level wire cap/length, `0` DRC, and top-level `.sdf` GLS result (compare vs. `32 × 0.6358 = 20.35 mm²`).
- [ ] **`NC-2` (`D1`) 1-PC Bank & 32-PC Top Closure:** Lane tile is `0` DRC / `.sdf` PASS, but `pc_bank_d1_bp_cap_bw` fails `0.50 V / 0.70 V` `.sdf` GLS (`4,039` X-prop / write deadlock). Close bank DRC + `.sdf` GLS + 32-PC top, and replace analytic `27.11 mm²/TB` in `tab:ch2-ladder` with routed `32 × bank_area`.
- [ ] **`NC-3` (`D2`) 1-PC Bank & 32-PC Top Closure:** Lane + dual tiles are `0` DRC / `.sdf` PASS; bank DRT in progress. Replace `~75 mm²/TB` analytic estimate in `tab:ch2-ladder` and explorer with routed bank/top area.
- [ ] **`NC-4` (`D3`) 1-PC Bank & 32-PC Top Closure:** Lane + dual tiles are `0` DRC (`.sdf` PASS @ `1.20 GHz`); bank & chip not started. Replace `229.73 mm²/TB` analytic estimate in `tab:ch2-ladder` and explorer with routed bank/top area (note `~732.7 µm` twin-PC bank pitch).
- [ ] **`NC-5` (`D5`) Lane, Dual Tile, Bank, & Chip Closure:** Lane DRT in progress. Replace `681.02 mm²/TB` analytic estimate with routed area.
- [ ] **Unique Trained-Weight Leaf Macros for `NC-2`–`NC-5` (if replacing stand-ins):** Currently `NC-2`–`NC-5` tiles reuse `NC-1`'s hardened leaf macros as area/timing stand-ins. If dedicated trained-weight macros are hardened for `NC-2`–`NC-5`, update macro counts, `Fmax`, and VCD power.
- [ ] **Physical SRAM / ROM / Canary Replica / Low-V `N`-Way Bank Layouts:** Replace dashed area-model outlines (`sram_copy`, `sram_hfv3`, `rom`, `blk_avfs_canary_500`, and `N=2/3/6` bank layouts at `0.55 / 0.50 / 0.45 V`) once physical SRAM compilers/macros and low-$V$ banks are routed.

---

## 3. Pending Stimulus-Based VCD Power & ML Evaluations
- [ ] **SDF-VCD Power for `NC-2`–`NC-5`:** Extend `results/hbm_pareto_sdf_vcd_power.json` from `NC-1` to `NC-2`–`NC-5` across `0.70 / 0.55 / 0.50 / 0.45 V` (CPU & GPU traces) and refresh `tab:ch2-ladder`, `ch04_microarch.tex`, and explorer `eDyn` tables.
- [ ] **Hardware Nibble `tANS` (`1/64` floor) vs. Software Binary AC Audit:** Quantify the exact bpb delta between software Binary AC and the `1/64`-quantized hardware 4-bit nibble `tANS` coder across `NC-1`–`NC-5` (especially on ultra-compressible workloads like `columnar_duckdb`).
- [x] **GPU Stage-2 Unseen Inter-Workload CV (19-LOO / 5-Fold):** Landed in `GPU_FULLSYS_COMPRESSED_HBM3E_STEP2_REPORT.md` §5 and synced into `ch02_ml_arch.tex` and `ch05_comparch.tex` (optional: add full 19-row unseen column to `appendices.tex` `tab:app-gpu` if full per-workload table is desired).

---

## 4. Architectural Simulator Re-Runs (After Routed Area & VCD Power Lock)
Re-run all three architectural simulators with the finalized routed `mm²/TB`, routed `Fmax`, and SDF-VCD `pJ/b` constants, then sync updated system numbers into `abstract.txt`, `ch01_intro.tex` (`tab:ch1-headline`), `ch05_comparch.tex`, and `HBM_Pareto_Interactive_Architecture.html`:

- [ ] **Model 1 — HBM3E Large-Footprint Capacity/BW Simulator (`tab:ch5-placements`, `tab:ch5-baselines`, `fig:ch5-r1r2`):**
  - Recompute `Regime 1 / Regime 2` areas, power density (`W/mm²`), raw system energy (`pJ/b`), and capacity-normalized energy savings (`-25% raw / -38% cap-norm` currently assume earlier `3 nm` roll-up constants).
  - Verify whether `NC-1` Regime 2 (`2×` lanes) fits inside the `16 mm²` PHY at 3 nm (`~12.7 mm²` routed 3 nm estimate) and check HBM4 Base-Die `≤20 W` thermal headroom with VCD power.
- [ ] **Model 2 — 64-Core OoO CPU + HBM3E + CXL 3.0 (`tab:ch5-cpu`, `fig:ch5-cpu-single`, `fig:ch5-cxl`):**
  - Re-check `IPC/Mem-W` and single-tier/CXL-spill speedups using finalized post-route `Fmax` (e.g., if `ExactNorm` sets `1.93 GHz` vs. `2.02 GHz` at `0.70 V`) and finalized decode latencies.
- [ ] **Model 3 — GPU `Accel-Sim` (`SM90_H200`) + NVBit + Tier-B Multi-GPU LLM (`tab:ch5-gpu-tiera`, `tab:ch5-gpu-tierb`, `fig:ch5-gpu-cliff`, `fig:ch5-gpu-llm`):**
  - Recompute cluster `mJ/tok` energy deltas (`-24.4%` on 70B inference, `-13.1%` on 70B training) with SDF-VCD GPU-trace power (`4.51 pJ/b` @ `0.70 V`, `2.13 pJ/b` @ `0.50 V` at 7 nm).
  - Audit the Tier-B bandwidth-to-speedup calibration factor (`0.62` vs. un-floored `0.56` / 8-kernel `0.50`) and refresh `tok/s` projections if changed.
- [ ] **Interactive Explorer (`HBM_Pareto_Interactive_Architecture.html`):**
  - Sync `PARETO_MODELS[i].v7` and `proj3nm` areas/powers to the final routed bank & VCD power JSONs so the explorer's Pareto plots, L1 badges, and Layout heatmaps stay 100% locked to the PDF.
