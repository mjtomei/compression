# Handoff Brief: Compile Real Transistor-Level `0`-DRC GDSII + BSIM4 `.lib` for ALL HBM3E Pareto SRAMs, ROM & AVFS Canary (`%53` / `compression:8.5`)

**From:** `%35` (Coordinator, was `%408`) → **`%53` (`compression:8.5`, SRAM Compiler — was `%434`)**  
**Goal (directly from Matt):** Replace the `5` black-box `AUX_SPECS` SRAM/ROM proxy models + `blk_avfs_canary_500` in `%49`'s HBM3E Pareto full-chip designs (`U0`, `D1`, `D2`, `D3`, `D5`) with **100% REAL, `0`-DRC, transistor-level compiled ASAP7 GDSII + BSIM4 SPICE-characterized `.lib` (`0.70 V` & `0.50 V` SLVT/RVT) + behavioral/SDF-ready `.v`** using your real SRAM/ROM compiler (`fc_signoff/sram/scripts/`) — **matching `%49`'s exact `AUX_SPECS` die footprints & pin placements (`0` LEF diffs!)** so they drop straight into `%49`'s `merge_hbm_fullchip_gds_drc.py` (ZERO black-box placeholders anywhere on our `11.0 mm` full-chip GDSIIs!).

---

## 1. Exact `6` Drop-In Targets (Must Match `fc_signoff/hbm_pareto_fc/build_hbm_fullchip_layout.py` Lines `642–674` & `hbm_u0_aux.lef`!)

Inspect `/home/matt/compression/fc_signoff/hbm_pareto_fc/build_hbm_fullchip_layout.py` lines `642–687` AND `windows-wsl:/home/matt/eda/fc_signoff/hbm_pareto_fc/u0_k2_1l/clean_lefs/hbm_u0_aux.lef` (and check `run_bitpar_pareto_fullchip.py` for any `D1–D5` hash/copy SRAMs!) to extract the **EXACT die dimensions (`w × h µm`) and exact pin coordinates/layers** (`0` LEF diffs!):

1. **`sram_copy_24kb_6t`** (`164.160 × 54.000 µm`, `2048×64` Copy SRAM — real compiled 8T/6T ASAP7 transistor array + row/col decoders + sense amps + write drivers + WL-boost hook!)
2. **`rom_lean_4p75kb`** (`19.440 × 41.040 µm`, `1024×48` tANS/LUT ROM — real compiled ASAP7 transistor ROM array!)
3. **`sram_beatbuf_8kb_6t`** (`69.120 × 43.200 µm`, `256×256` HBM Beat Buffer SRAM!)
4. **`sram_mtc_9kb_6t`** (`75.600 × 45.360 µm`, `256×328` `4`-Way `MTC` Data + Tag SRAM!)
5. **`sram_ltag_2kb_6t`** (`19.440 × 43.200 µm`, `64×272` optional tag SRAM!)
6. **`blk_avfs_canary_500`** (`21.600 × 23.760 µm` — real synthesized & P&R'd `500`-stage ASAP7 SLVT canary delay line + 8-bit thermometer/code readout + `vdd_trim[7:0]` interface using pinned `Yosys 0.33` + `OpenROAD f12e2f4741`, `0` DRC, `0` ban4!)

*(If any `D2/D3/D5` hash/context SRAM macro names also appear in `run_bitpar_pareto_fullchip.py` or `build_bitpar_pareto_tiles.py`, compile those exact drop-ins too!)*

---

## 2. Signoff & Compute Rules (Pinned Toolchain!)

- **Pinned Toolchain:** Strictly use `KLayout 0.28.16`, `ngspice-42`, `OpenROAD f12e2f4741`, `Yosys 0.33`, `iverilog 12.0` (`windows-wsl` / `legion-wsl` versions).
- **Compute Etiquette (CRITICAL — Watch RAM!):**
  - **`legion-wsl` is at `15/15 GiB` RAM right now** while `%33` finishes Wave 2 `D1` macros — **DO NOT run heavy jobs on `legion-wsl`!**
  - **`windows-wsl` has `39 GiB` FREE RAM** & `4` spare cores, **`arch-home` has `21 GiB` FREE RAM** & `4` spare cores, and **`spark-424d` (local)** has plenty of free RAM/CPU for Python GDS generation (`gdspy`/`klayout`)! Run SRAM GDS compilation + KLayout DRC + `ngspice-42` BSIM4 characterization (`≤ 4` threads) cleanly on `windows-wsl` (or `spark-424d` + `windows-wsl` for KLayout/ngspice)!
- **Strict Verification Gates on EVERY Compiled Macro (`6/6`):**
  1. **Exact `0`-LEF-diff footprint & pin coordinate match** vs. `hbm_u0_aux.lef` (so `%49` drops them straight into `merge_hbm_fullchip_gds_drc.py` with zero re-routing!).
  2. **KLayout DRC = `0` errors** (real ASAP7 FEOL/BEOL layers, real bitcells + periphery, zero empty black boxes!).
  3. **BSIM4 `ngspice-42` `.lib` characterization at `0.70 V` & `0.50 V`** (exact `t_access`, `t_setup/hold`, `E_read`, `E_write`, `P_leak` at `55°C` & `90°C` — comparing against `%49`'s placeholder `AUX_SPECS` estimates so we see if real SRAM energy/timing shifts anything!).
  4. **`iverilog 12.0` functional verification (`0` errors)** of every compiled SRAM/ROM/Canary behavioral model + `WL-boost` / sub-Vt read/write margin check (`0.50 V`).

---

## 3. Deliverables & Notifications
1. Real compiled `.gds`, `.lef`, `.lib`, `.v`, `.sp`, `.drc` files in `/home/matt/eda/fc_signoff/sram/hbm_pareto_srams/<macro>/` (on `windows-wsl` so `%49`, `%55`, and `%57` access them directly!).
2. Manifest & Signoff JSON: `/home/matt/compression/results/hbm_pareto_compiled_srams_signoff.json`
3. Report: `/home/matt/compression/fc_signoff/HBM_PARETO_COMPILED_SRAMS_REPORT.md`
4. **DO NOT edit `FULL_FLOW_ASAP7_REPORT.md` or regenerate PDFs.** Notify **`%35` (Coordinator)**, **`%49` (`fc-layout`)**, **`%55` (`gls`)**, and **`%57` (`power-vcd`)** via `tmux send-keys` when complete!
