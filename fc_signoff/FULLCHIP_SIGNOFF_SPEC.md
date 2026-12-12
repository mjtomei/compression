# Full-Chip Signoff Interface & Shared Contract (`HashFormerV3 2.1M_Zybo_V3_A4`, ASAP7 7 nm)

**Coordinator:** `compression-fc` (tmux `compression:8.0`, pane `%430`)
**Parallel Tracks:**
- `compression-cells` (`compression:8.1`, `%431`) — Multi-corner/multi-VT/multi-voltage custom cell `.lib` recharacterization & PEX audit
- `compression-mc` (`compression:8.2`, `%433`) — Macro-level high-sigma Monte Carlo & sub-Vt variation/yield signoff across all hardened blocks
- `compression-sram` (`compression:8.3`, `%434`) — Real hardened `8T SRAM` & `Via-ROM` bank macro compiler (`.gds`/`.lef`/`.lib`/`.spef`/`.v` + SNM MC)
- `compression-test` (`compression:9.0`, `%432`) — End-to-end unrolled full-chip functional RTL/gate-level verification, LAGS/PG protocol tests, LEC, & DFT/BIST

---

## 1. Execution Environment & Resource Isolation (STRICT)

- **Local host (`spark-424d`)**: Repo at `/home/matt/compression/`. Good for Python, Verilator (`/home/matt/.local/oss-cad-suite/bin/verilator`), `iverilog`, `yosys`, PyTorch CPU golden checks.
- **EDA host (`windows-wsl`)**: 32 CPU threads, 94 GiB RAM. Houses OpenROAD (`/home/matt/eda/openroad_env/bin/openroad`), OpenRCX (`rcx_patterns.rules`), KLayout (`layout_venv`), `ngspice`, Yosys, and ASAP7 PDK (`/home/matt/eda/OpenROAD-flow-scripts/flow/platforms/asap7/` + `/home/matt/eda/asap7_libs/`).
  - **SSH Invocation Rule:** Always use heredoc `ssh windows-wsl <<'EOF' ... EOF` (passing inline args like `ssh windows-wsl "cmd"` hits Windows `cmd.exe` due to `~/.ssh/config`).
- **Isolated Directories (never overwrite existing `asic_unrolled_v3_2m/` or `eda/unrolled_v3_2m_*` dirs):**
  - Local repo outputs: `/home/matt/compression/fc_signoff/{cells,mc,sram,test,fullchip}/`
  - WSL EDA workdirs: `/home/matt/eda/fc_signoff/{cells,mc,sram,test,fullchip}/`
- **Resource Caps:**
  - **ZERO GPU usage** on both `spark-424d` (GB10) and `windows-wsl` (RTX 3080 Ti).
  - **WSL CPU caps:** `compression-cells` ≤ 8 threads, `compression-mc` ≤ 8 threads, `compression-sram` ≤ 6 threads, `compression-test` ≤ 4 threads (prefer local `spark-424d` for RTL sims), `compression-fc` ≤ 6 threads.
  - **Git hygiene:** Never `git checkout` off `main` in `/home/matt/compression/`.

---

## 2. Target Architecture Baseline

- **Model:** `HashFormerV3_2.1M_Zybo_A4_Universal_1GB.pt` (`2,032,128` trained ternary weights, `d=288`, `2L_RecThenPar`, `8H`, `B=8` interleaved streams, `A4` INT4 / `UINT3` bit-serial activations, zero weight ROM).
- **Latest Reference Scripts & Results:**
  - Full-chip LAGS integration: `/home/matt/compression/asic_unrolled_v3_2m/run_v5_phys_lags_fullchip_integration.py`, `asap7_v5_phys_lags_fullchip_results.json`
  - Hardened LAGS macros: `/home/matt/compression/results/v5_lags_opt_final_hardened.json`, `v5_lags_islands_hardened.json`, `v5_lags_pg_breakeven_final.json`
  - Custom GDS cells: `/home/matt/compression/asic_unrolled_v3_2m/{gds_v5_drc_lvs_pex.py,gds_v5_leaf_cells.py,gds_v5_bitslice_macros.py,gds_v5_latch_cells.py,gds_v5_emit_real_lef_lib.py}` and `/home/matt/compression/{gds_v5_attn_lags_cells.py,gds_v5_pg_hdr_cell.py}`
  - Existing deep sub-Vt MC: `/home/matt/compression/asic_unrolled_v3_2m/{run_v5_macro_mc_vt_cooling.py,run_v5_deep_subvt_mc_sweep.py}`, `/home/matt/compression/{subvt_mc_attn_lags.py,subvt_mc_lags_islands.py,subvt_mc_w1_lags_and_pg.py}`
  - Rolled bit-exact FPGA golden reference: `/home/matt/compression/rtl_zybo_v3/`, `/home/matt/compression/zybo_fpga_golden.py`, `/home/matt/compression/asic_unrolled_v3_2m/unrolled_compile_summary.json`

---

## 3. Shared PVT Corner Matrix & Naming Contract

All `.lib` files emitted by `compression-cells` and `compression-sram`, and all MC/STA sweeps run by `compression-mc` and `compression-fc`, MUST use these exact corner tags:

| VT Flavor | Signoff Corners (`<PROC>_<VDD_mV>_<TEMP>C`) | Notes |
|---|---|---|
| **`RVT`** | `TT_0700_25C`, `SS_0630_85C`, `FF_0770_0C`, `TT_0450_55C`, `SS_0450_85C`, `TT_0400_55C`, `TT_0340_55C` | Nominal + Always-on `8T SRAM`, `Via-ROM`, & `PG_HDR_16F_CUST` |
| **`LVT`** | `TT_0700_25C`, `SS_0630_85C`, `FF_0770_0C`, `TT_0450_55C`, `TT_0400_55C`, `SS_0400_85C`, `TT_0340_55C` | Primary MEP datapath VT |
| **`SLVT`** | `TT_0700_25C`, `SS_0630_85C`, `FF_0770_0C`, `TT_0450_55C`, `TT_0400_55C`, `TT_0340_55C`, `SS_0340_85C` | Deep sub-Vt / critical-path mixed-VT |

*(Official ASAP7 PDK `RVT`/`LVT`/`SLVT` `TT`/`SS`/`FF` NLDM `.lib.gz` live at `/home/matt/eda/OpenROAD-flow-scripts/flow/platforms/asap7/lib/NLDM/` on `windows-wsl`.)*

### Standard File Naming Convention
- **Custom Cell Library (`compression-cells`)**:
  - WSL dir: `/home/matt/eda/fc_signoff/cells/lib/`
  - Merged liberty per VT & corner: `v5_custom_cells_<VT>_<CORNER>.lib` (e.g., `v5_custom_cells_LVT_TT_0400_55C.lib`)
  - Unified LEF: `/home/matt/eda/fc_signoff/cells/lef/v5_custom_cells_ASAP7.lef`
  - Unified behavioral Verilog (with timing/UDP or clean synth/sim views): `/home/matt/eda/fc_signoff/cells/verilog/v5_custom_cells_behav.v`
  - Unified GDSII library (all 17 cells): `/home/matt/eda/fc_signoff/cells/gds/v5_custom_cells_ASAP7.gds`
  - Manifest JSON (mirrored to local repo): `/home/matt/compression/fc_signoff/cells/cell_lib_manifest.json`
- **Hardened Memory Banks (`compression-sram`)**:
  - WSL dir: `/home/matt/eda/fc_signoff/sram/macros/<BANK_NAME>/`
  - Per-bank deliverables: `<BANK_NAME>.gds`, `<BANK_NAME>.lef`, `<BANK_NAME>_<CORNER>.lib`, `<BANK_NAME>.spef`, `<BANK_NAME>_behav.v`, `<BANK_NAME>_drc.rpt`, `<BANK_NAME>_lvs.rpt`
  - Manifest JSON (mirrored to local repo): `/home/matt/compression/fc_signoff/sram/sram_manifest.json`
- **Macro MC Signoff (`compression-mc`)**:
  - Manifest JSON (mirrored to local repo): `/home/matt/compression/fc_signoff/mc/macro_mc_signoff.json`
  - Per-macro derate / OCV / `V_min` table consumable by OpenSTA (`set_timing_derate`) in `compression-fc`.
- **Full-Chip Testbench & Verification (`compression-test`)**:
  - Local repo dir: `/home/matt/compression/fc_signoff/test/`
  - Golden vector suite + Verilator/iverilog end-to-end testbench + LEC runner + JSON pass/fail report (`test_signoff_report.json`).

---

## 4. Complete Inventory of All 17 Custom GDS Cells

1. **v5 Physical Leaf & Bitslice Cells** (`/home/matt/eda/unrolled_v3_2m_v5_gds/`):
   `INV_1F_CUST`, `INV_2F_CUST`, `FA24_1F_CUST`, `FA24_2F_CUST`, `TCFF_1F_DUAL_CUST`, `B4_PPGEN_16T_CUST`, `MIRROR1F_COMP42_GDS`, `MIRROR1F_POP7_3_GDS`, `MIRROR1F_POP15_4_GDS`, `CSA_ACC_1F_TCFF_GDS`
2. **2-Phase Latch Cells** (`/home/matt/eda/unrolled_v3_2m_v5_gds/latch_cells/`):
   `LAT_H_1F_DUAL_CUST`, `LAT_L_1F_DUAL_CUST`
3. **LAGS Async & SRAM Bitcell** (`/home/matt/eda/hetero_pr/v5_attn_lags_gds/cells/` + `/home/matt/eda/hetero_pr/v5_lags_islands/gds_rtz/`):
   `LAGS_CELEM_1F_CUST`, `CCA_BIT_1F_CUST`, `CCA_BIT_RTZ_1F_CUST`, `SRAM8T_1F_BIT_CUST`
4. **Power-Gating Header** (`/home/matt/eda/hetero_pr/v5_lags_opt_final/gds_pg/`):
   `PG_HDR_16F_CUST`

---

## 5. Macro Physical & Interface Contract (for Top-Level Integration in `compression-fc`)

- **Grid & Pin Layers:** Macro sizes snapped to `W = k * 0.432 µm`, `H = m * 1.080 µm` (ASAP7 `asap7sc7p5t` row/site multiples). Top-level pins on `M4` (horizontal) / `M5` (vertical) snapped strictly to the safe shifted track grid (`make_tracks_safe.tcl`: M4 `y = 0.060 + 0.048*k`, M5 `x = 0.060 + 0.048*k`, M6/M7 shifted +1 pitch off `x=0`/`y=0` to prevent TritonRoute `DRT-0255`).
- **Obstructions (`OBS`):** Accurate `M1–M4` (or `M1–M3` for standard-cell blocks) `OBS` inset appropriately so top-level `M4–M7` `TritonRoute` hits `DRC = 0`.
- **Power Domains:** Always-on `VDD` rail for `SRAM8T` banks, `Via-ROM`, and `PG_HDR_16F_CUST` sources; switched `VVDD` domain per LAGS island controlled by `pg_en` / wake-ack handshake.
- **LAGS Handshake Convention:** 4-phase bundled-data (`req_in`/`ack_out` upstream, `req_out`/`ack_in` downstream) + `b1_wave_mode` control bit + `chunk_nz` zero-skip vector between `blk_relu2_lags` and `w2_v5_lags_chunk32_skip`.

---

## 6. Communication Protocol Between Sessions

- Write status / deliverables to your manifest JSON under `/home/matt/compression/fc_signoff/<track>/`.
- When a major milestone is ready for integration (e.g., first batch of `.lib`s, SRAM banks, MC derates, or RTL test harness), report back to `compression-fc` (pane `%430`, `compression:8.0`) with the exact manifest path and summary!
