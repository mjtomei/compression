# All-5 GPU-Weight-Baked Real-7nm ASAP7 Silicon Macros — Final Signoff Report

> [!IMPORTANT]
> **587 / 587 macros (100.0%) PASSED** all real-7nm ASAP7 physical signoff gates (`0` DRC violations, `0` LEF pin mismatches across all 584 drop-in matvec tiles, `0` `iverilog` simulation errors vs. exact `int8` GPU-trained `.npz` weight slices, `0` banned stack-4 cells, `0` unintended `HB*` cells, positive hold slack across BOTH `0.70 V SLVT TT` and `0.77 V 0°C SLVT FF` corners, `< 25 ps` balanced TritonCTS clock skew, `>= 2.00 GHz` @ `0.70 V` and `>= 0.595 GHz` @ `0.50 V`).
>
> **Total GPU-trained weights baked into real silicon:** **`2,485,992` total weights (`869,472` nonzeros, 100.0% coverage across all 5 Pareto models)** — **`9.72 GB`** of merged KLayout GDSII mirrored and verified on `windows-wsl:/home/matt/eda/hetero_pr/hbm_phy_7nm_macros_v2_baked/{u0,d1,d2,d3,d5}/` (leaving `pass1/` untouched).

---

## 1. Per-Wave Weight-Baked Matvec Signoff Summary (`584 / 584` PASS)

Every matvec macro is an exact pin-for-pin, die-for-die drop-in replacement for the hardened Pass-1 templates (`wg_w1_bitpar_p4_48x96_u60`: `70.688 × 70.688 µm`, `577` FIRM pins; `wg_head_bitpar_p4_96x52_u60`: `62.652 × 62.652 µm`, `601` FIRM pins) with exact 4-cycle pipeline latency and bit-exact post-route `iverilog` verification against the exact `int8 ∈ {-1, 0, +1}` sub-matrix sliced from `results/hbm_phy_7nm_gpu_npz/*_gpu_sp65.npz`.

| Wave & Model | Matvec Tiles (`w1` + `head`) | Total Weights (`nz`) | `0.70 V` SLVT TT Fmax (GHz) | `0.70 V` TT Hold (ps) | `0.77 V 0°C` FF Hold (ps) | CTS Skew (ps) | `0.50 V` SLVT Fmax (GHz) | Total GDSII (MB) | Signoff Gates |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Wave 1: `#1 U0_K2_1L`** | **3 / 3** (`1 + 2`) | `14,592` (`5,168`) | `2.35 – 2.51` | `+14.7 .. +21.9` | `+9.4 .. +17.6` | `9.7 – 15.1` | `1.18 – 1.53` | `42.9` | `0` DRC · `0` diff · `0` err |
| **Wave 2: `#5a D1_K2_2L_6KB`** | **18 / 18** (`12 + 6`) | `76,800` (`26,896`) | `2.02 – 2.79` | `+10.3 .. +29.1` | `+7.2 .. +23.2` | `11.1 – 21.7` | `0.92 – 1.79` | `271.7` | `0` DRC · `0` diff · `0` err |
| **Wave 3: `#5c D2_Dense_1L_HFV3`** | **33 / 33** (`27 + 6`) | `105,612` (`36,719`) | `2.12 – 2.76` | `+14.3 .. +26.6` | `+7.3 .. +19.9` | `8.5 – 23.3` | `1.04 – 1.81` | `392.5` | `0` DRC · `0` diff · `0` err |
| **Wave 4: `#6a D3_Dense_1L_d162`** | **118 / 118** (`106 + 12`) | `427,356` (`150,162`) | `2.00 – 2.71` | `+9.7 .. +40.9` | `+3.1 .. +34.1` | `7.2 – 24.8` | `0.89 – 1.97` | `1,685.9` | `0` DRC · `0` diff · `0` err |
| **Wave 5: `#7 D5_Dense_1L_d384`** | **412 / 412** (`388 + 24`) | `1,861,632` (`650,527`) | `2.01 – 2.71` | `+21.1 .. +46.6` | `+12.4 .. +37.8` | `7.3 – 24.9` | `1.11 – 1.81` | `7,294.9` | `0` DRC · `0` diff · `0` err |
| **ALL-5 MATVEC TOTAL** | **584 / 584** (`534 + 50`) | **`2,485,992` (`869,472`)** | **`2.00 – 2.79`** | **`+9.7 .. +46.6`** | **`+3.1 .. +37.8`** | **`7.2 – 24.9`** | **`0.89 – 1.97`** | **`9,687.9`** | **100% PASS** |

---

## 2. Hardened Zero-Multiplier HFV3 Online Controllers (`3 / 3` PASS)

Real hardened controllers implementing `MultiScaleCausalConv` + `minGRU` (exact 2-term CSD shift-add `z ∈ {1,2,4,8,12,14,15}/16`, zero multipliers) + `HashAttn` + `Chunk32` gating for `D2`, `D3`, and `D5`, bit-exact `iverilog`-verified against the Python golden model.

| Controller Macro | Wave | Die Footprint (µm) | Area (µm²) | `0.70 V` SLVT TT Fmax | `0.70 V` TT / `0.77 V` FF Hold (ps) | CTS Skew (ps) | `0.70 V` Dyn Energy (pJ) | `0.50 V` SLVT Fmax | GDSII (MB) | Signoff |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`blk_hfv3_online_ctrl_d78`** | `d2` | `37.1 × 37.1` | `1,374` | **`2.549 GHz`** | `+23.43 / +25.06` | `19.91` | `3.09` | `1.274 GHz` | `6.48` | `0` DRC · `0` err |
| **`blk_hfv3_online_ctrl_d162`** | `d3` | `45.2 × 45.2` | `2,041` | **`2.629 GHz`** | `+24.62 / +23.08` | `8.39` | `4.53` | `1.319 GHz` | `9.17` | `0` DRC · `0` err |
| **`blk_hfv3_online_ctrl_d384`** | `d5` | `54.4 × 54.4` | `2,959` | **`2.522 GHz`** | `+22.00 / +23.45` | `10.04` | `6.10` | `1.133 GHz` | `12.70` | `0` DRC · `0` err |

---

## 3. Key Physical-Design & RTL Innovations Closing Ultra-Dense (`nz = 2,000–2,451`) GPU Slices

The hardest slices in `#6a D3` (`w2_r0_c4`, `nz = 2,204`) and `#7 D5` (`w2_r3_c25`, `nz = 2,451` — 53.2% nonzero density in a fixed `70.688 × 70.688 µm` footprint) closed cleanly at **`2.10–2.29 GHz`** with `0` DRC and `< 23 ps` skew via six deterministic, bit-exact architectural & P&R upgrades in [hbm_phy_v2_bake_all5.py](file:///home/matt/compression/hbm_phy_v2_bake_all5.py):

1. **Stage-1 `POP7_3` Common Subexpression Elimination (CSE) + Dedicated `BUFx6f` Drivers:** Shares identical 5–7-input ternary weight tuples across `<= 4` rows right before `c1` (cutting `~330–530` `MIRROR1F_POP7_3_GDS` + `~275` `TCFF_1F_QUAD_CUST` cells and `~35%` of `x_in` fanout buffers), with a dedicated `BUFx6f_ASAP7_75t_SL` after shared `c1` outputs so 1-fin `TCFF_1F_QUAD_CUST` never drives multi-row capacitive loads or serial `BUFx2` chains.
2. **Bounded `<= 2`-Level Stage-2 / Stage-3 CSA + Minimal Overflow-Safe `acc_w`:** Eliminates multi-level ripple-carry chains inside carry-save reduction while keeping exact 4-cycle latency and switching RTL directly to `FA24_2F_CUST` (identical `0.204 µm²` footprint to `FA24_1F_CUST`, 2× drive strength).
3. **Per-Row Stage-1 `FA24_2F_CUST` Compression on Ultra-Dense (`nz > 2,350`) Slices:** Cuts `c1` register area and clock sinks on the 6 densest `D5` tiles (`nz = 2,359–2,451`), closing even `d5_gpu_w2_r3_c25` (`nz = 2,451`) at **`2.18 GHz`** (`H+46.6 / +35.2 ps`, `22.6 ps` skew, `DRC = 0`).
4. **ORFS-Ordered Legalization + Pre-CTS `improve_placement`:** Running `detailed_placement` before `repair_design` plus `improve_placement -random_seed {att+1}; detailed_placement` pre-CTS eliminates `~25 µm` post-repair displacement (`-7.5%` HPWL, `+400–510 MHz` real `.spef` Fmax gain on dense tiles).
5. **Upper-Metal Clock Routing (`-clock M4-M7`) + Uniform `BUFx12` CTS on Dense Slices:** Keeps all clock nets off resistive congested M2/M3 tracks, locking clock skew to `7.2–24.9 ps` across all 587 macros.
6. **OpenRCX-Calibrated Stage-2 Clock RC (`3.2e-1 fF/µm`) for Hold Closure:** Ensures `repair_timing -hold` sees true 3D-extracted clock tree latency while keeping `HB*xp67` strictly banned (`set_dont_use */HB*xp67_*`) during all setup optimization (`0` unintended `HB*` cells across all 587 macros).

---

## 4. Pinned Toolchain & Deliverables

- **Pinned Toolchain (100% consistent across `legion-wsl` & `windows-wsl`):** `Yosys 0.33`, `OpenROAD f12e2f4741`, `iverilog 12.0`, `KLayout 0.28.16` / `layout_venv` `klayout.db`, unified v2.0 custom cell library (`v5_custom_cells_ASAP7`) + native sub-Vt ASAP7 SLVT libraries.
- **Hardened Drop-In Macro Library (`587/587` complete `.odb/.def/.lef/_routed.v/.spef/.drc/.gds`):**
  - `windows-wsl:/home/matt/eda/hetero_pr/hbm_phy_7nm_macros_v2_baked/u0/` (`3` matvec)
  - `windows-wsl:/home/matt/eda/hetero_pr/hbm_phy_7nm_macros_v2_baked/d1/` (`18` matvec)
  - `windows-wsl:/home/matt/eda/hetero_pr/hbm_phy_7nm_macros_v2_baked/d2/` (`33` matvec + `blk_hfv3_online_ctrl_d78`)
  - `windows-wsl:/home/matt/eda/hetero_pr/hbm_phy_7nm_macros_v2_baked/d3/` (`118` matvec + `blk_hfv3_online_ctrl_d162`)
  - `windows-wsl:/home/matt/eda/hetero_pr/hbm_phy_7nm_macros_v2_baked/d5/` (`412` matvec + `blk_hfv3_online_ctrl_d384`)
- **Master Signoff JSON:** [hbm_phy_7nm_all5_weight_baked_macros.json](file:///home/matt/compression/results/hbm_phy_7nm_all5_weight_baked_macros.json)
- **Per-Wave Manifests:** [baked_u0_manifest.json](file:///home/matt/compression/results/baked_u0_manifest.json), [baked_d1_manifest.json](file:///home/matt/compression/results/baked_d1_manifest.json), [baked_d2_manifest.json](file:///home/matt/compression/results/baked_d2_manifest.json), [baked_d3_manifest.json](file:///home/matt/compression/results/baked_d3_manifest.json), [baked_d5_manifest.json](file:///home/matt/compression/results/baked_d5_manifest.json)
- **Factory Scripts:** [hbm_phy_v2_bake_all5.py](file:///home/matt/compression/hbm_phy_v2_bake_all5.py), [hbm_phy_v2_bake_hfv3_ctrl.py](file:///home/matt/compression/hbm_phy_v2_bake_hfv3_ctrl.py)
