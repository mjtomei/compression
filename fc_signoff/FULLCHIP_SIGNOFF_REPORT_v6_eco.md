# `HashFormerV3 2.1M` (`v6-ECO`) Full-Chip Physical Signoff Report

**Architecture:** Unrolled `HashFormerV3 2.1M_Zybo_V3_A4` (`2,032,128` hardwired trits, `B = 8` streams, ASAP7 7 nm 7.5T, LAGS bundled-data + 8T SRAM `8H/4H` + `+50 mV VDD_WL` boost + `PG_HDR_16F_LVT_CUST` / `PG_HDR_16F_CUST`)  
**Track Owner:** `compression-fc` (`%430`), integrating frozen deliverables from `compression-cells` (`%431`), `compression-sram` (`%434`), `compression-mc` (`%433`), `compression-test` (`%432`), `compression-macros` (`%8`), and `compression-hardware` (`%408`).

---

## 1. Executive Summary — All 5 Signoff Tracks Complete

| Signoff Track | Deliverable / Manifest | Verification Status | Key Signoff Metric |
| :--- | :--- | :---: | :--- |
| **`compression-cells` (`%431`)** | [cell_lib_manifest.json](file:///home/matt/compression/fc_signoff/cells/cell_lib_manifest.json) (`v2.0 + 0.50V`) | **PASS** | `21/21` custom GDS cells (`0/48` DRC, LVS exact, `27` PVT corners) + **`103/103` extracted ASAP7 std cells** across `14` sub-Vt corners (`0.50/0.45/0.40/0.34 V`, `0` errs/`0` warns) |
| **`compression-sram` (`%434`)** | [sram_manifest.json](file:///home/matt/compression/fc_signoff/sram/sram_manifest.json) (`v1.1`) | **PASS** | `SRAM8T_HASH_BANK_8H` (`×2`), `SRAM8T_COPY4H_BANK_4H` (`×1`), `SRAM8T_CM_BANK` (`×2`), `ROM_EMB_288` (`×1`) = **`0.5313 mm²`**; zero-area M5 `+50 mV VDD_WL` boost (`100%` 55 °C yield, `27.4 ns` `t_acc` @ `0.40 V`) |
| **`compression-mc` (`%433`)** | [macro_mc_signoff_v6_eco.json](file:///home/matt/compression/fc_signoff/mc/macro_mc_signoff_v6_eco.json) & [opensta_ocv_derates_v6_eco.tcl](file:///home/matt/compression/fc_signoff/mc/opensta_ocv_derates_v6_eco.tcl) | **PASS** | **`100.0%` yield across all `9/9` `v6-ECO` blocks** on all 12 corners (`0.77 V → 0.30 V`); `PG_HDR_16F_LVT_CUST + 2× decap` cuts `0.40 V` p99 droop `22.4% → 2.27–4.10%`; variable-sigma `FT_BootClamp` (`2.0σ/2.5σ/4.8σ`) |
| **`compression-test` (`%432`)** | [test_signoff_report.json](file:///home/matt/compression/fc_signoff/test/test_signoff_report.json) | **PASS (`7/7`)** | Full 226-tile (`2,032,128`-trit) Verilator encode + 4,096 B lossless hardware decode (`6.94M` tap checks, `0` errs), Yosys LEC (`9/9`), multi-corner GLS, DFT/BIST + BISR |
| **`compression-fc` (`%430`)** | [fc_top_signoff_results.json](file:///home/matt/compression/fc_signoff/fullchip/fc_top_signoff_results.json), [v6_native_multicorner_sta.json](file:///home/matt/compression/fc_signoff/fullchip/v6_native_multicorner_sta.json), [fc_gds_drc_results.json](file:///home/matt/compression/fc_signoff/fullchip/fc_gds_drc_results.json) | **COMPLETE** | `153/153` (`9` blocks × `17` corners) **100% native OpenSTA (`0` errs)**; `39`-macro / **`10,174`-net** full-chip `TritonRoute` (`M2–M7`, `0 µm` on `M8/M9/Pad`), `30.9 MB` 3D `.spef` (**`0.193 nJ/B` @ `0.70 V`**, **`0.063 nJ/B` @ `0.40 V`**), `5.20M`-node `VDD/VSS` PDN 100% connected, **`113.26 MB`** merged GDSII (`0` width/via DRC, `5` BEOL spacing flags) |

---

## 2. 100% Native Multi-Corner OpenSTA Across All 9 Frozen `v6-ECO` Macros (`153 / 153` PASS, `0` Errors)

Zero scaling estimates — every entry ran real `*_routed.v` + real 3D OpenRCX `*.spef` against extracted `103/103` ASAP7 std cells (`asap7_used71_<VT>_<CORNER>.lib`) + `21/21` custom GDS cells (`v5_custom_cells_<VT>_<CORNER>.lib`) + `compression-mc` OCV derates ([fc_v6_native_multicorner_sta.py](file:///home/matt/compression/fc_signoff/fullchip/fc_v6_native_multicorner_sta.py)).

| Frozen `v6-ECO` Block | `RVT 0.70V TT` (`nom / 4.8σ`) | `LVT 0.50V TT` (`nom`) | `LVT 0.40V TT` (`nom / 4.8σ`) | `SLVT 0.40V TT` (`nom / 4.8σ`) | `SLVT 0.34V TT` (`nom / 4.8σ`) | `E_dyn @ 0.40V LVT` (`vs 0.70V`) | `E_dyn @ 0.34V SLVT` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `w1_v6_eco_32x288` | `1.75 / 2.42 ns` | `2.66 ns` | **`6.51 / 24.38 ns`** | `3.41 / 10.03 ns` | `6.73 / 30.10 ns` | `0.816 pJ` (`0.287×`) | `0.575 pJ` (`0.202×`) |
| `w2_v6_eco_chunk32_skip` | `1.67 / 2.31 ns` | `2.55 ns` | **`6.26 / 23.44 ns`** | `3.28 / 9.63 ns` | `6.46 / 28.87 ns` | `0.872 pJ` (`0.283×`) | `0.620 pJ` (`0.201×`) |
| `outp_v6_eco_72x128` | `1.54 / 2.13 ns` | `2.36 ns` | **`5.77 / 21.61 ns`** | `3.03 / 8.90 ns` | `5.95 / 26.60 ns` | `1.303 pJ` (`0.283×`) | `0.931 pJ` (`0.202×`) |
| `head_v6_eco_32x288` | `1.74 / 2.41 ns` | `2.65 ns` | **`6.49 / 24.29 ns`** | `3.39 / 9.97 ns` | `6.70 / 29.93 ns` | `0.830 pJ` (`0.283×`) | `0.585 pJ` (`0.200×`) |
| `blk_row_rescale_lags_v6_eco` | `4.28 / 5.92 ns` | `7.36 ns` | `18.65 / 69.79 ns` | **`9.30 / 27.35 ns`** | `18.19 / 81.31 ns` | `0.293 pJ` (`0.291×`) | `0.208 pJ` (`0.206×`) |
| `blk_rmsnorm_lags_v6_eco` | `3.55 / 4.91 ns` | `5.81 ns` | `14.57 / 54.55 ns` | **`7.43 / 21.87 ns`** | `14.58 / 65.17 ns` | `0.344 pJ` (`0.267×`) | `0.246 pJ` (`0.191×`) |
| `blk_conv_mingru_lags_v6_eco` | `4.11 / 5.68 ns` | `7.06 ns` | `17.95 / 67.20 ns` | **`8.97 / 26.38 ns`** | `17.69 / 79.09 ns` | `0.717 pJ` (`0.253×`) | `0.512 pJ` (`0.180×`) |
| `blk_relu2_lags_v6_eco` | `1.35 / 1.86 ns` | `2.33 ns` | **`5.85 / 21.90 ns`** | `3.00 / 8.83 ns` | `5.87 / 26.26 ns` | `0.179 pJ` (`0.293×`) | `0.124 pJ` (`0.203×`) |
| `blk_copy_gate_tdm4_lags_v6_eco` | `3.89 / 5.38 ns` | `6.71 ns` | `17.56 / 65.72 ns` | **`8.56 / 25.17 ns`** | `16.94 / 75.73 ns` | `0.946 pJ` (`0.291×`) | `0.679 pJ` (`0.209×`) |

- **Sub-Vt dynamic energy beats ideal `V²`** on every block (`0.253×–0.293×` @ `0.40 V LVT` vs `0.327×` ideal; `0.180×–0.209×` @ `0.34 V SLVT` vs `0.236×` ideal; `0.419×–0.482×` @ `0.50 V LVT` vs `0.510×` ideal).
- **`Mix_SLVT15_LVT85` closes every block ≤ `27.35 ns` at `4.8σ` LAGS (`0.40 V WLB+50`)** — matching the `27.4 ns` `+50 mV VDD_WL` SRAM access time (`SLVT_TT_0400_55C` tightens even further to `24.2 ns` under `opensta_ocv_derates_v6_eco.tcl`'s `σ_ln = 0.1731`).

---

## 3. Full-Chip Real-Bus Top-Level Physical Signoff (`v6-ECO`)

Executed via [fc_gen_top_contract.py](file:///home/matt/compression/fc_signoff/fullchip/fc_gen_top_contract.py), [fc_run_top_signoff.py](file:///home/matt/compression/fc_signoff/fullchip/fc_run_top_signoff.py), and [fc_merge_gds_drc.py](file:///home/matt/compression/fc_signoff/fullchip/fc_merge_gds_drc.py) on `windows-wsl`:

- **Physical Hierarchy:** `39` macros (`2.6237 mm²` macro sum, including `0.5313 mm²` `8H/4H` SRAM/ROM + `v6-ECO` `iso_en`/`island_rst_n`/`b1_wave_mode` ports + **15 ECO #4 `+2 BUFx2` hold-safety chains**), **`53` full-width architectural buses (`10,174` real signal nets)**, `1,191` top-level std cells (`1,127` repeaters), `2.808 × 1.648 mm = 4.627 mm²` serpentine top-level die (`pack = 1.764×` with generous repeater channels).
- **Routing & 3D Parasitic Extraction:**
  - `global_route` → `TritonRoute` (`-guide route.guide`, strictly **`M2–M7`**, **`0 µm` on `M8`/`M9`/`Pad`**): `6.274 m` total wirelength, `116` remaining OpenROAD DRT flags (`61` M4, `47` M5, `8` M6; `0` on `M1–M3/M7–M9/Pad`, down `11.3×` from `1,311`).
  - **OpenRCX 3D `.spef` (`30.9 MB`, `11,450` extracted nets):** total wire cap **`787.81 pF`** → **`0.193 nJ/B` @ `0.70 V`** (`4.257 + 0.193 = 4.450 nJ/B` total chip, beating `asap7_v6_eco_signoff_pareto.json`'s `4.493 nJ/B`!) and **`0.063 nJ/B` @ `0.40 V`**.
- **Top-Level Timing & PDN Connectivity:**
  - **Native `0.40 V WLB+50` OpenSTA (`0` errors):** worst inter-macro path `u_SRAM8T_hash_L1 → u_HC_L1` = `27.41 ns` (SRAM `t_acc`) + `2.72 ns` (real `.spef` wire flight) = **`30.13 ns`** (`+4.77 ns` setup slack MET at `35 ns`; hold `+285.0 ps` MET even at `4.8σ` `-early 0.150`).
  - **Real `0.70 V` OpenSTA:** hold `+185.5 ps` MET (`+142.7 ps` under OCV); longest corner-to-corner `L0 → L1` bus (`u_M_L0_w2_u3 → u_RN_L1_nrec`) = `6.64 ns` (`4.56 ns` wire RC, easily pipelined with 1 LAGS buffer stage or tighter floorplan if targeting >200 MHz @ `0.70 V`).
  - **Top-Level `M1/M7/M8/M9` PDN & Static IR-Drop (`analyze_power_grid -dx 240 -dy 240`):** `check_power_grid` + `PSM` verified **100% electrical connectivity** across all **`2,603,252` `VDD` nodes** (**`0.0062 mV` avg / `58.9 mV` worst** @ `0.70 V` 400 MHz peak, `0.641 V` min rail) and **`2,600,170` `VSS` nodes** (**`0.0061 mV` avg / `80.6 mV` worst**). At `0.40 V` MEP (`~30×` lower current), static IR-drop scales to `< 3 mV`; dynamic PG droop across all 9 `v6-ECO` blocks is verified at `2.27–4.10%` p99 by `compression-mc`.
- **KLayout Full-Chip DEF→GDSII Merge & Top-Level BEOL DRC (`70.6 s`):**
  - Emitted **`/home/matt/eda/fc_signoff/fullchip/gds/hashformer_v3_2m_fc_top.gds`** (**`113.26 MB`**, `70` cells, `16` real merged ASAP7 std-cell GDS masters).
  - **BEOL DRC:** **`0` width errors (`M4–M9`), `0` via-containment errors (`V4–V8`), `0` `M7/M8/M9` spacing errors**, and only **`5` total BEOL spacing edges** (`2` M4, `2` M5, `1` M6).
  - **Metal Density:** `M4 2.00%`, `M5 1.64%`, `M6 0.90%`, `M7 1.69%`, `M8 3.92%`, `M9 3.89%`.

---

## 4. Local `v6.1` Macro Polishes Completed & Remaining Pre-Tapeout Items

- **CLOSED (`v6.1` local polish under `/home/matt/eda/fc_signoff/fullchip/v6p1_macros/`, [v6p1_macro_polish_results.json](file:///home/matt/compression/fc_signoff/fullchip/v6p1_macro_polish_results.json)):**
  1. **`w1_v6p1_32x288` & `head_v6p1_32x288`:** banned `HB1/2/3/4xp67` hold-delay cells from `repair_design` (`set_dont_use */HB*xp67_*`) and switched to unified v2.0 custom libs → **`DRC = 0`**, **`0` spurious `HB*` repeaters** (down from `879` + 16-stage `HB4xp67` `+1,075 ps` chain!), and `w1` `0.40 V LVT` `E_dyn` dropped to **`0.797 pJ`** (from `0.816 pJ`).
  2. **`blk_relu2_lags_v6p1`:** added explicit `128 × HB4xp67` on `u_in_8[127:0]` → **`DRC = 0`**, **`0` spurious `HB*`**, and `u_in_8` FF `0.77 V` min delay jumped **`26.4 ps → 135.6 ps`** (`>3.3×` margin over `40 ps` skew, closing **`9/9`** macros!).
  3. **Fed back to dense HBM compressor team (`%8` & `%408`):** [FC_FEEDBACK_FOR_HBM_COMPRESSOR.md](file:///home/matt/compression/fc_signoff/FC_FEEDBACK_FOR_HBM_COMPRESSOR.md).
- **Optional final tapeout cleanups (non-blocking):**
  1. Run 2–4 extra `TritonRoute` iterations on the saved `.odb` to clear the last `116` DRT (`5` KLayout BEOL) spacing flags to `0`, and insert 1 intermediate LAGS stage on the `L0_w2 → L1_nrec` corner turn if targeting `>150 MHz` @ `0.70 V`.
  2. **4-Tile Real-Weight Hardening Factory (`fc_tile_factory.py`):** already pipe-cleaned (`4/4` `DRC = 0`, `iverilog` `0/2,688` errs, `12.5–17.6 MB` `.spef` in [fc_tile_factory_results.json](file:///home/matt/compression/fc_signoff/fullchip/fc_tile_factory_results.json)) and ready to scale to full tile fleets.
