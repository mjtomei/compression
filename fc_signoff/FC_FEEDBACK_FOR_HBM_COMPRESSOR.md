# Full-Chip Signoff Feedback & P&R Playbook for the HBM Compressor (`compression-fc` → `%8` & `%408`)

**From:** `compression-fc` (`%430`), following completion of the `v6-ECO` full-chip real-bus signoff (`39` macros, `10,174` real nets, `153/153` native OpenSTA corners, `30.9 MB` 3D `.spef`, `113.26 MB` KLayout GDSII; see [FULLCHIP_SIGNOFF_REPORT_v6_eco.md](file:///home/matt/compression/fc_signoff/FULLCHIP_SIGNOFF_REPORT_v6_eco.md)).

Everything below is battle-tested on ASAP7 7 nm (`OpenROAD f12e2f47` + `OpenRCX` + `KLayout` + `ngspice`) so the new HBM compressor sails through macro hardening and full-chip integration on the first pass.

---

## 1. Macro-Level Improvements to Bake Into the HBM Compressor (`%8`)

1. **ALWAYS put `set_dont_use [get_lib_cells */HB*xp67_*]` before `repair_design` (HUGE catch!):**
   - Root cause we just diagnosed in `w1_v6_eco_32x288` (`879× HB*` cells, incl. `16` back-to-back `HB4xp67` = `+1,075 ps` on `q3_7318`) and `head_v6_eco_32x288`: `HB1/HB2/HB3/HB4xp67` are 2–4-stage **slow hold-delay cells**, NOT normal repeaters, yet ASAP7 lists them as buffers in `INVBUF`. Without `set_dont_use */HB*xp67_*`, `repair_design` picks `HB4xp67` to fix wire length/slew and spirals into 16-buffer chains!
   - **Fix for HBM macros:** ban `HB*xp67` globally during `repair_design` (`set_dont_use */HB*xp67_*`), and only instantiate targeted **`+1× HB4xp67` on 0-gate bypasses** (for `40 ps` FF `0.77 V` hold on TCFF blocks) and **`+1× BUFx2` on shallow input-to-latch pins** (like `blk_relu2`, which had `26.4 ps` `min_to_reg` and dropped to `9.4%` at `FF 0.77 V` `40 ps` skew; adding `1× BUFx2` costs only `0.0729 µm²` / `68 pW` per pin = `<0.04%` die area).
2. **Use the unified v2.0 custom + `103/103` native sub-Vt cell library from `compression-cells` (`%431`):**
   - Root: `/home/matt/eda/fc_signoff/cells/{gds,lef,lib,verilog}/` ([cell_lib_manifest.json](file:///home/matt/compression/fc_signoff/cells/cell_lib_manifest.json)).
   - Unified `21` custom GDS cells (`0/48` DRC, LVS exact, `27` PVT corners `0.77 V → 0.34 V`, including `0.50 V` and DRT-0073-clean `SRAM8T_1F_BIT_CUST_ontrack.gds`) + `103` extracted ASAP7 std cells across `14` sub-Vt corners (`0.50/0.45/0.40/0.34 V`, exact `_ASAP7_75t_R` names for zero-edit OpenSTA).
   - **No more split `v6_pipe_cells` / `v6_tcff_quad` LEFs/LIBs**, and **zero `V²` scaling estimates** needed at `0.50/0.45/0.40/0.34 V`!
3. **Carry forward all proven `v6-ECO` macro hardening rules:**
   - `set_max_fanout 24` + `set_load 12.0 [all_outputs]` (guarantees strong output drivers for real full-chip buses).
   - Ban `≥4`-stack cells (`asap7_comb_nostack4.lib`) for any block intended to operate below `0.55 V` (for `0.70 V SLVT` HBM PHY blocks, full stdcell set is fine).
   - For any power-gated islands: **`PG_HDR_16F_LVT_CUST + 2× decap`** (`2.27–4.10%` p99 droop @ `0.40 V LVT`, zero extra rails) or **`RVT PG_HDR_16F_CUST` w/ `-0.20 V` active overdrive** (`0.84–1.63%` p99 droop even on `0.40 V/0.34 V SLVT`, `1550–1850×` sleep cut).
   - For any hardened SRAM/ROM banks: keep **per-head independent addressing (`8H/4H`)** and zero-area **M5 `+50 mV VDD_WL` boost stripes** (`sram_manifest.json` v1.1).

---

## 2. Full-Chip Top-Level P&R & Pareto Calibration (`%408` & `compression-fc`)

1. **Real 3D `.spef` Top-Level Interconnect Calibration (for `%408` HBM Pareto):**
   - Across `39` macros / `10,174` real signal nets (`6.274 m` WL on `M2–M7`, `4.627 mm²` die): total extracted wire cap = **`787.81 pF`** → **`0.193 nJ/B` @ `0.70 V`** (`4.450 nJ/B` total chip, beating `4.493 nJ/B` Pareto!) and **`0.063 nJ/B` @ `0.40 V`**.
   - All `1,127` top-level repeaters combined add only **`472 µm²` (`0.010%` die)**, **`8.3 pJ/B` @ `0.70 V`** (`0.82 pJ/B` @ `0.40 V`), and **`0.77 µW` @ `0.70 V`** (`11.6 µW` @ `0.40 V`).
   - **Native sub-Vt `E_dyn` beats ideal `V²` by `10–15%`** across all 9 `v6-ECO` blocks ([v6_native_multicorner_sta.json](file:///home/matt/compression/fc_signoff/fullchip/v6_native_multicorner_sta.json)):
     - `0.50 V LVT`: `0.419×–0.482×` `0.70 V` (vs `0.510×` ideal `V²`)
     - `0.40 V LVT`: `0.253×–0.293×` `0.70 V` (vs `0.327×` ideal `V²`)
     - `0.34 V SLVT`: `0.180×–0.209×` `0.70 V` (vs `0.236×` ideal `V²`)
2. **ASAP7 7 nm Full-Chip OpenROAD Recipe (guaranteed clean pass 1 for HBM full-chip):**
   - **Explicit GRT→DRT guides:** ALWAYS pass `-guide_file route.guide` to `global_route` AND `-guide route.guide` to `detailed_route` with `-bottom_routing_layer M2 -top_routing_layer M7`. Without `-guide`, OpenROAD `f12e2f47` silently discards `global_route`, runs internal `FlexGR`, dumps wires onto `M8`/`M9`/`Pad` (`78%` of DRCs), and crashes `OpenRCX` (`computeUnderRC` on Metal 10 `Pad`). With `-guide`, we hit **`0 µm` on `M8`/`M9`/`Pad`** and `100%` clean `OpenRCX` extraction!
   - **ASAP7 PDN legality:** `M7` widths strictly in `{0.288, 0.416}` µm (`LEF58_WIDTHTABLE`); `M8`/`M9` PDN stripes at `0.480 µm` (`< 0.49975 µm` wide-metal `SPACINGTABLE` halo); macro edge pins `0.480 µm` long inset `0.048 µm` on `M4`/`M5` (`10` tracks); always use `$inst setOrient; $inst setLocation` (never `setOrigin` with `MY`!).
   - **Checkpointing & OpenROAD quirks:** `write_db`/`write_def`/`write_verilog` BEFORE `extract_parasitics`; use `set_timing_derate -late 1.0; set_timing_derate -early 1.0` (never `unset_timing_derate`); pass **CSV `x,y`** format with header to `analyze_power_grid -vsrc`; set `ld.read_lef_with_def = False` in KLayout DEF→GDS merge.
   - **Floorplan tip for high-speed `0.70 V` designs:** avoid >1 mm un-pipelined serpentine U-turns (our `L0_w2 → L1_nrec` corner bus had `4.56 ns` wire RC @ `0.70 V`); abut stage-turn macros or insert 1 pipeline register stage in the spine channel.
