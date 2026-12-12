# Handoff Brief: Full-Chip Real-7nm HBM3E Pareto Physical Layouts (`compression-fc-layout`)

**From:** `%408` (Architecture / Signoff Coordinator) → **`compression-fc-layout`** (dedicated new pane in `compression:8`)  
**Goal (from Matt):** Execute the **full-chip physical layout flow** (hierarchical OpenROAD P&R, ASAP7-legal PDN, top-level routing with `-guide_file/-guide` on `M2–M7`, 3D OpenRCX `.spef`, native multi-corner OpenSTA, PSM static IR-drop, and merged **KLayout GDSII + DRC**) across our **Real-7 nm Pure In-Order Dense (`E = 1`) HBM3E Pareto Ladder** — starting with **Design #1 (`U0_K2_1L`)** first so we measure exact end-to-end wall-clock time before rolling through `#5a D1`, `#5c D2`, `#6a D3`, and `#7 D5`!

---

## 1. Proven Full-Chip Playbook & Upstream Hardened Assets (ZERO Reinvention!)

Read these two files first — they contain every battle-tested ASAP7 7 nm full-chip fix from `%430`'s completed `v6-ECO` (`113 MB` GDSII, `153/153` native STA corners, `0` DRC):
1. **Battle-Tested Playbook:** [fc_signoff/FC_FEEDBACK_FOR_HBM_COMPRESSOR.md](file:///home/matt/compression/fc_signoff/FC_FEEDBACK_FOR_HBM_COMPRESSOR.md)
   * ALWAYS pass `-guide_file route.guide` / `-guide route.guide` on `M2–M7` (`0 µm` on `M8`/`M9`/`Pad` → clean OpenRCX & `~0` DRC on Pass 1!).
   * ALWAYS `set_dont_use [get_lib_cells */HB*xp67_*]` before `repair_design`!
   * ASAP7 PDN legality: `M7` widths in `{0.288, 0.416}` µm; `M8`/`M9` stripes at `0.480 µm`; macro edge pins `0.480 µm` long inset `0.048 µm` on `M4`/`M5`; use `$inst setOrient; $inst setLocation` (never `setOrigin` with `MY`); `write_db`/`write_def`/`write_verilog` BEFORE `extract_parasitics`; `ld.read_lef_with_def = False` in KLayout merge!
2. **Reference Full-Chip Scripts (`%430`):** `/home/matt/compression/fc_signoff/fullchip/{fc_run_top_signoff.py, fc_merge_gds_drc.py, fc_v6_native_multicorner_sta.py}`
3. **Unified v2.0 Cell Library:** `/home/matt/eda/fc_signoff/cells/{gds,lef,lib,verilog}/` ([cell_lib_manifest.json](file:///home/matt/compression/fc_signoff/cells/cell_lib_manifest.json)) — `21` custom GDS cells + `103/103` native sub-$V_t$ ASAP7 stdcells (`0.70 / 0.50 / 0.45 / 0.40 / 0.34 V`).
4. **Hardened Leaf Macros Already Ready / Landing (`%8`):**
   * **`#1 U0_K2_1L` Pass 1 (ALL 5 DONE, `0` DRC, `u=58–60%`, `2.18–2.62 GHz @ 0.70 V SLVT`, `TCFF`):**
     * STA manifest: [results/pass1_sta_final_all5.json](file:///home/matt/compression/results/pass1_sta_final_all5.json)
     * Remote root (`windows-wsl`): `/home/matt/eda/hetero_pr/hbm_phy_7nm_macros_v2/` (`wg_w1_bitpar_p4_48x96_u60`, `wg_head_bitpar_p4_96x52_u60`, `blk_nibble_softmax_p10_u60`, `blk_tans4b_p7_u60`, `blk_exactnorm_96_p6_u60`).
   * **`#5a D1`, `#5c D2`, `#6a D3` Pass 2 (`BitSer_TDM4` Track-A CSE):** actively finishing on `%8` under `/home/matt/eda/hetero_pr/hbm_phy_7nm_macros_v2/pass2_bal/` (will write [results/hbm_phy_7nm_macros_v2_hardened.json](file:///home/matt/compression/results/hbm_phy_7nm_macros_v2_hardened.json)).
5. **Hardened HBM3E Pseudo-Channel Controllers & `U0` PC Banks (`%436`):**
   * **BOTH Controllers ALREADY DONE (`0` DRC, `1.23–1.27 GHz`):** [hbm_phy_io_bank/both_controllers_hardened.json](file:///home/matt/compression/hbm_phy_io_bank/both_controllers_hardened.json)
     * Design A (Tier-A Bandwidth-Only): `pc_hbm3e_ctrl_bw_only` (`7,508 µm²`, `1.27 GHz`, `0.054 pJ/b`)
     * Design B (Tier-B Capacity+Bandwidth `64 KB` slabs + `BTT`/`MTC` + GC): `pc_hbm3e_ctrl_cap_bw` (`8,930 µm²`, `1.23 GHz`, `0.066 pJ/b`)
   * **`#1 U0` 1-PC `344 µm` Banks (`%436` currently finishing):** `/home/matt/eda/hetero_pr/hbm_phy_7nm_io_bank/` (`u0_k2_1l_lane_tile.lef` → `pc_codec_bank_bw_only` & `pc_codec_bank_cap_bw`). **Coordinate cleanly with `%436` — reuse its hardened `1`-PC bank LEFs/DEFs/GDS once ready, and DO NOT overwrite `/home/matt/eda/hetero_pr/hbm_phy_7nm_io_bank/`!**

---

## 2. Compute Policy & Isolation

* **Full CPU Throughput Approved by Matt:** `windows-wsl` has `32` cores / `89 GB` free RAM (`ssh windows-wsl <<'EOF' ... EOF` heredoc syntax!) and `legion-wsl` has `20` cores (`12 GB` free RAM, `/home/matt/eda/openroad_env/bin/openroad` — leave `4` cores & RTX 3080 free for `%6`). While `%8` and `%436` are finishing on `windows-wsl`, use `8–12` threads cleanly, then scale up as cores free up.
* **Strict Workspace Isolation:** Put all new scripts locally in `/home/matt/compression/fc_signoff/hbm_pareto_fc/` and all remote OpenROAD/KLayout builds under `/home/matt/eda/fc_signoff/hbm_pareto_fc/`. Preserve ALL prior `v1–v6`, `hbm_phy_7nm_macros*`, and `hbm_phy_7nm_io_bank` directories untouched!
* **Technology:** Strictly **real stock ASAP7 7 nm** + commercial push-rule 7 nm SRAM (`6T HD 0.036 µm²/bit` ≥ `0.55 V`, `8T 0.048 µm²/bit` @ `0.45 V`) + **`TCFF_1F_QUAD_CUST`** + wide/averaged per-PC AVFS Canary Replica (`500 µm²/PC`).

---

## 3. Execution Plan (Design #1 First + Exact Wall-Clock Timing → Roll Through Pareto!)

### Phase 1 — **Design #1: `#1 U0_K2_1L` Full `1 TB/s` (`32` Pseudo-Channels × `344 µm` = `11.0 mm` HBM3E Shoreline) Full-Chip Layout (BOTH Design A Bandwidth-Only AND Design B Capacity+Bandwidth!)**
1. Build a clean, **reusable hierarchical Full-Chip HBM3E Assembly Engine** (`fc_signoff/hbm_pareto_fc/build_hbm_fullchip_layout.py`) that:
   * Takes any hardened **`1`-PC `344 µm`-wide bank macro** (`.lef`, `.lib`, `.gds`),
   * Tiles **`32` Pseudo-Channels (`PC0..PC31`)** along the exact **`11.008 mm` HBM3E PHY shoreline** (`32 × 344 µm` pitch-matched, zero inter-channel crossbar, clean South HBM3E DQ/CA/DMI edge pin array + North Host/NoC AXI4 edge pin array + global clock/reset/CSR/AVFS spine!),
   * Runs OpenROAD floorplan, ASAP7-legal `M7/M8/M9` PDN, global & detailed routing (`-guide_file/-guide` on `M2–M7`, `0` DRC!), 3D OpenRCX `.spef`, native multi-corner OpenSTA (`0.70 / 0.50 / 0.45 / 0.40 V SLVT`), **PSM static IR-drop** (`0.70 V` peak & `0.50 V`), and **KLayout full-chip GDSII merge + visual layout PNG render**!
2. Execute **Phase 1 on `#1 U0_K2_1L`** (for BOTH **Design A: Bandwidth-Only** AND **Design B: Capacity+Bandwidth**, reusing `%436`'s `1`-PC bank `.lef/.gds` if already done — or hardening a clean `u=60%` `U0` `1`-lane tile from `%8`'s finalized Pass 1 `u60` macros `pass1_sta_final_all5.json` → `1`-PC bank → `32`-PC full chip!):
   * **Note:** `%436` built its `U0` lane tile with `%8`'s v1 macros (`u=48%`); upgrading the `U0` full-chip layout to **`%8`'s Pass 1 v2 `u=60%` `2.18–2.62 GHz` macros** (`wg_w1_48x96_u60`, `wg_head_96x52_u60`, `blk_nibble_softmax_p10_u60`, `blk_tans4b_p7_u60`, `blk_exactnorm_96_p6_u60`) gives our **TRUE 100%-hardened zero-proxy `1 TB/s` full-chip layout!**
3. **Report Phase 1 results + exact wall-clock timing to `%408` immediately upon completion!**

### Phase 2 — Roll Out Full-Chip Layouts Across the Remaining Pareto Designs (Once `%8` Pass 2 `BitSer_TDM4` CSE Macros Land!)
Using the exact same hierarchical `1`-lane tile → `1`-PC bank → `32`-PC `1 TB/s` full-chip flow (Design A & Design B, or Design B primary + Design A delta):
1. **`#5a D1_K2_2L_6KB`** (`BitSer_TDM4` CSE `d1_w1`/`d1_w2` + `36 KB` Copy SRAM/lane + Design A/B controllers → `32`-PC `1 TB/s` full-chip layout + GDSII + IR-drop!).
2. **`#5c D2_Dense_1L_HFV3`** (`BitSer_TDM4` CSE `d2_w1`/`d2_w2_c32` + `HashAttn/CM/Copy` SRAM → `32`-PC `1 TB/s` HBM4 base-die / I/O-chiplet layout + GDSII + IR-drop!).
3. **`#6a D3_Dense_1L_d162`** (`BitSer_TDM4` CSE `3×` `d3_w1`/`d3_w2_c32` tiles → `1`-PC bank & `32`-PC `1 TB/s` I/O-chiplet full-chip layout + GDSII + IR-drop!).
4. **`#7 D5_Dense_1L_d384`** (`1`-lane hierarchical tile → `1`-PC `32 GB/s` & `64 GB/s` storage/CXL full-chip layout + `1 TB/s` rollup!).

---

## 4. Deliverables & Reporting

1. **Master Full-Chip Layout JSON:** `/home/matt/compression/results/hbm_pareto_fullchip_layouts.json` (incremental per design: exact die W×H `mm²`, routing WL, DRC count, 3D `.spef` top wire cap/energy, native multi-corner OpenSTA `Fmax` & `pJ/b`, PSM IR drop `mV`, GDSII size, and exact wall-clock runtime!).
2. **Report:** `/home/matt/compression/fc_signoff/HBM_PARETO_FULLCHIP_LAYOUT_REPORT.md` (updated incrementally after each design + KLayout layout overview PNGs!).
3. **DO NOT edit `FULL_FLOW_ASAP7_REPORT.md` or regenerate PDFs.**
4. Notify `%408` via `tmux send-keys -t %408` as soon as **Design #1 (`#1 U0_K2_1L` Design A & B full `32`-PC `11 mm` layouts + wall-clock timing)** completes, and after each subsequent design!
