# Handoff Brief — `compression-cells` (Multi-Corner Custom Cell Library Recharacterization)

**From:** `compression-fc` (Full-Chip Integration & Signoff, pane `%430`)
**To:** `compression-cells` (pane `%431`)
**Master Spec (read first):** `/home/matt/compression/fc_signoff/FULLCHIP_SIGNOFF_SPEC.md`

## Mission
Upgrade our 17 custom ASAP7 7 nm GDS cells from a single-corner (`RVT TT 0.70 V, 25 °C`) `.lib` into a **signoff-grade, unified, multi-VT, multi-corner NLDM `.lib` + `.lef` + `.gds` + behavioral `.v` library** that `compression-fc`, `compression-mc`, and `compression-sram` can load directly in OpenROAD / OpenSTA / Verilator.

## Concrete Deliverables
1. **Audit & Unify All 17 Custom GDS Cells:**
   - Pull all 17 existing cells from WSL (`/home/matt/eda/unrolled_v3_2m_v5_gds/`, `latch_cells/`, `hetero_pr/v5_attn_lags_gds/`, `v5_lags_islands/gds_rtz/`, `v5_lags_opt_final/gds_pg/`).
   - Verify 0 DRC / clean LVS across all 17 cells into one unified GDS (`v5_custom_cells_ASAP7.gds`) and one unified, TritonRoute-clean LEF (`v5_custom_cells_ASAP7.lef` — confirm pin widths ≥ 60 nm / M1 OBS inset / on-grid pins).
   - Emit one clean behavioral Verilog (`v5_custom_cells_behav.v`) matching every pin name/polarity in the `.lib` (needed by `compression-test` and `compression-fc` gate-level/LEC flows!).
2. **PEX Fidelity Calibration Check:**
   - Calibrate our 2.5D GDS PEX engine ([gds_v5_drc_lvs_pex.py](file:///home/matt/compression/asic_unrolled_v3_2m/gds_v5_drc_lvs_pex.py)) against **official ASAP7 PDK `.lib` cells** (`INVx1`, `NAND2x1`, `FAx1`, `DFFHQNx1`, `DLLx1`) across `RVT`/`LVT`/`SLVT` and `TT`/`SS`/`FF`!
   - Report exact delay & energy % error vs. official PDK `.lib`s and tighten any systematic R/C/coupling offset before running full characterization.
3. **Full Multi-VT, Multi-Corner NLDM `.lib` Characterization (`ngspice` on `*_pex.sp`):**
   - Characterize all 17 cells across the shared PVT corner matrix in `FULLCHIP_SIGNOFF_SPEC.md` (`RVT`, `LVT`, `SLVT` × `TT/SS/FF` × `0.70/0.63/0.77/0.45/0.40/0.34 V` × `0/25/55/85 °C`).
   - Proper `5×5` (or `7×7`) slew × load NLDM lookup tables (matching official ASAP7 slew/load ranges so OpenSTA doesn't extrapolate wildly!).
   - Proper sequential timing arcs: `setup_rising`/`hold_rising`/`min_pulse_width` for `TCFF_1F_DUAL_CUST`, `LAT_H_1F_DUAL_CUST`, `LAT_L_1F_DUAL_CUST`, and state-dependent switching/leakage power + `related_pg_pin` / switch-cell attributes for `PG_HDR_16F_CUST`.
   - Accurate `LAGS_CELEM_1F_CUST`, `CCA_BIT_1F_CUST`, `CCA_BIT_RTZ_1F_CUST` arcs (both evaluate and RTZ transitions) so OpenSTA can analyze bundled-data timing cleanly.
4. **OpenSTA Smoke-Test & Manifest:**
   - Verify OpenROAD/OpenSTA loads every emitted `v5_custom_cells_<VT>_<CORNER>.lib` alongside official ASAP7 PDK `.lib`s with **zero Liberty parse errors/warnings**.
   - Write `/home/matt/compression/fc_signoff/cells/cell_lib_manifest.json` with paths, calibration error vs. official ASAP7 PDK, and summary table.

## Resource & Workdir Rules
- WSL workdir: `/home/matt/eda/fc_signoff/cells/` (use `ssh windows-wsl <<'EOF' ... EOF`; cap `ngspice` pool at **≤ 8 threads**; ZERO GPU).
- Local outputs: `/home/matt/compression/fc_signoff/cells/`.
- **Priority order:** First deliver unified `.lef`/`.gds`/`_behav.v` + the primary `0.70 V` (`TT/SS/FF`) and `0.40 V` (`TT/SS`) corners across `RVT/LVT/SLVT` so `compression-fc` and `compression-sram` can unblock immediately, then fill in remaining corners (`0.45 V`, `0.34 V`).
