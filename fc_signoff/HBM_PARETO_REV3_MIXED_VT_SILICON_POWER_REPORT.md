# Rev-3 Physical `MIXED_LVT_SLVT` Silicon SDF-VCD Power Signoff Report

**Status:** `10/10` Rev-3 Silicon Blocks SEALED (`108/108` live `--strict-vt` C++17 SDF-VCD replays + `169/169` leaf macros pre-staged & slew-cached)
**Signoff Owner:** `power-vcd` (`%57`)
**Canonical Data:**
- [rev3_per_lane_icgx4_silicon_vcd_power.json](../results/rev3_per_lane_icgx4_silicon_vcd_power.json) (4 Hero Lanes, 2 Multi-Lane Tiles, 2 PC Banks, 32-PC Top)
- [stage3_rev3_ctrl_vcd_power_audit.json](../results/stage3_rev3_ctrl_vcd_power_audit.json) (`pc_hbm3e_ctrl_rev3` ECO11b 7-window Stage-2 audit)
- [rev3_32pc_top_mixed_vt_power.json](../results/rev3_32pc_top_mixed_vt_power.json) (45.35 mm² 32-PC `hbm3e_u0_1tbs_rev3_icg` L3 3D-.spef + 32× bank rollup)
- [rev3_all169_macros_mixed_vt_prestage.json](../results/rev3_all169_macros_mixed_vt_prestage.json) (all `169/169` Rev-3 `MIXED_LVT_SLVT` leaf macros)

---

## 1. Strict Physical Multi-VT & Rev-3 Methodology Lock

Every single block was audited on the exact physical routed netlist (`*_routed.v` + 1× OpenRCX 3D-`.spef` + local ARM64 OpenSTA 3.2.0 dual-VT pin slews) with zero `windows-wsl` compute:

- **Strict Physical Multi-VT (`--strict-vt` ON, ZERO `--vt-override`):** `vcd_timebased_power` and OpenSTA 3.2.0 load BOTH `_ASAP7_75t_L` (LVT) and `_ASAP7_75t_SL` (SLVT) Liberty libraries simultaneously at BOTH `0.70V` (408 cells) and `0.50V` (collision-free 372 cells in `stage3_final_cache/stdcell_mixed_050v/`). Across all `108/108` live replays: `timing_vt == power_vt == "MIXED_LVT_SLVT"`, `synthetic_vt_remap == False`, `missing_lib_cells == 0`, `lib_warnings == 0`, `NaN/Inf == 0`.
- **Per-VT BSIM4 Thermal Leakage Scaling:** Separate BSIM4 leakage multipliers applied per cell VT class (`0.50V 90°C`: `LVT ×3.0641`, `SLVT ×2.5230`; `0.70V 90°C`: `LVT ×9.3986`, `SLVT ×6.3421`; `0.70V 55°C`: `LVT ×3.1506`, `SLVT ×2.5845`; `0.50V 55°C`: `1.0000`).
- **Rev-3 Architectural Invariants:** `M=1024` coders (`blk_nibble_softmax_p11_m1024`, `blk_tans4b_p8_m1024`), repiped normalizer (`blk_exactnorm_96_p7_u60`), anti-aliased bootclamp (`u0_gpu_w1_r0_c0_bootclamp`), native `ICGx4_ASAP7_75t_SL`, Compact-v2 `*_8t` SRAMs, `0-LVT-DFF` across all 4.8σ-polished blocks, and **ZERO `blk_avfs_canary_500`** everywhere (`avfs_present == False`).

---

## 2. Master 10/10 Rev-3 Silicon Block Signoff Matrix (1-to-1 SHA-Locked)

| # | Tier | Block | Final `routed.v` SHA | Physical VT Mix (Top / Hier) | VCD Replays | VCD Cov | Key Gate |
|---|---|---|---:|---|---:|---:|---|
| 1 | Hero Lane | `u0_k2_1l_lane_tile_rev3_icg` | `f7d744c42815` | `41.10% L` / `92.04% L` | `8/8` | `99.97%` | `33,250×` ICG cut (`≥10K×` PASS) |
| 2 | Hero Lane | `d2_dense_1l_bitpar_lane_tile_rev3_icg` | `9c03221bc9c2` | `61.17% L` / `90.22% L` (VCD) | `8/8` | `99.98%` | `216,770×` ICG cut (`≥50K×` PASS) |
| 3 | Hero Lane | `d3_dense_1l_bitpar_lane_tile_rev3_icg` | `30a3b70c502b` | `67.11% L` / `92.92% L` | `8/8` | `99.98%` | `761,076×` ICG cut (`≥100K×` PASS) |
| 4 | Hero Lane | `d5_dense_1l_bitpar_lane_tile_rev3_icg` | `d512ec061b59` | `77.30% L` / `93.39% L` | `8/8` | `99.98%` | `2,561,712×` ICG cut (`≥500K×` PASS) |
| 5 | Multi-Lane | `d2_quad_4lane_tile_rev3_icg` | `87fc17474f1a` | `31.46% L` / `96.24% L` | `12/12` | `99.98%` | `1/4` dyn ratio `0.25054` (`0.218%` err PASS) |
| 6 | Multi-Lane | `d3_dual_2lane_tile_rev3_icg` | `63f83c28c708` | `89.58% L` / `97.43% L` | `12/12` | `99.98%` | `1/2` dyn ratio `0.50020` (`0.039%` err PASS) |
| 7 | Controller | `pc_hbm3e_ctrl_rev3` (ECO11b) | `fc24591f28e0` | `16.72% L` / `83.28% SL` | `28/28` | `100.00%` | `win3/win7` `codec_clk_en = 0.00%` PASS |
| 8 | PC Bank | `pc_bank_u0_rev3_icg` (ECO1) | `3d4e53be175c` | `62.23% L` / `80.36% L` (4-lvl) | `12/12` | `100.00%` | `-83.05%` PT cut, `1/8` inc `0.12500` PASS |
| 9 | PC Bank | `pc_bank_d2_bp_rev3_icg` (ECO2) | `53290f14d853` | `54.15% L` / `79.76% L` (5-lvl) | `12/12` | `100.00%` | `-93.66%` PT cut, full-bank `1/16` `0.78%` err PASS |
| 10 | 32-PC Top | `hbm3e_u0_1tbs_rev3_icg` (45.35 mm²) | `b811bf018bf3` | `11.76% L` / `80.31% L` (5-lvl) | L3 3D-SPEF | `143,907/143,907` | `0.994 W` PT 7nm (`0.582 W` 3nm), `-82.9%` cut |

---

## 3. Hero Lanes (`ICGx4` Active vs Gated — `90°C`)

| Hero Lane | `0.50V @ 0.342G` Active → Gated | `0.50V` `E_dyn` Active → Gated | `0.50V` Dyn Cut | `0.70V` Active → Gated (`@ f`) | `0.70V` Dyn Cut |
|---|---:|---:|---:|---:|---:|
| **U0** (`f7d744c4`) | `20.249 → 1.592 mW` (`-92.14%`) | `54.564 → 0.00164 pJ` | `33,250×` | `186.546 → 3.922 mW` (`@1.50G`) | `39,301×` |
| **D2** (`9c03221b`) | `72.596 → 3.138 mW` (`-95.68%`) | `203.114 → 0.00094 pJ` | `216,770×` | `614.209 → 7.068 mW` (`@1.40G`) | `252,436×` |
| **D3** (`30a3b70c`) | `256.315 → 10.087 mW` (`-96.06%`) | `719.977 → 0.00095 pJ` | `761,076×` | `1,943.909 → 22.065 mW` (`@1.30G`) | `852,565×` |
| **D5** (`d512ec06`) | `971.901 → 38.854 mW` (`-96.00%`) | `2,728.224 → 0.00107 pJ` | `2,561,712×` | `5,737.199 → 85.908 mW` (`@1.00G`) | `2,873,043×` |

---

## 4. Multi-Lane Partial-Mask Tiles & Controller Stage-2 Windows (`90°C`)

- **`d2_quad_4lane_tile_rev3_icg` (`87fc1747`):**
  - `0.50V @ 0.342G`: `0/4 = 11.676 mW`, `1/4 = 80.891 mW`, `4/4 = 288.571 mW` → `1/4` dyn ratio `0.25054` (inc `0.24997`, `0.218%` raw err PASS).
  - `0.70V @ 1.400G`: `0/4 = 27.647 mW`, `1/4 = 632.203 mW`, `4/4 = 2,448.403 mW` → `1/4` dyn ratio `0.25043` (`0.172%` err PASS).
- **`d3_dual_2lane_tile_rev3_icg` (`63f83c28`):**
  - `0.50V @ 0.342G`: `0/2 = 19.645 mW`, `1/2 = 265.788 mW`, `2/2 = 511.903 mW` → `1/2` dyn ratio `0.50020` (inc `0.50003`, `0.039%` err PASS).
  - `0.70V @ 1.300G`: `0/2 = 43.589 mW`, `1/2 = 1,964.485 mW`, `2/2 = 3,885.177 mW` → `1/2` dyn ratio `0.50021` (`0.042%` err PASS).
- **`pc_hbm3e_ctrl_rev3` ECO11b (`fc24591f28e0`, 7 frozen Stage-2 windows + 5× Compact-v2 8T SRAMs, 0 AVFS, 100.00% VCD cov):**
  - `0.50V @ 0.500G (90°C)`: 1-PC `12.36–13.78 mW` (`dyn=6.00–7.42`, `lk=6.35–6.36 mW`) → **32-PC CPU `0.414–0.439 W` 7nm (`0.238–0.252 W` 3nm)** | **GPU `0.396–0.441 W` 7nm (`0.228–0.253 W` 3nm)**.
  - `0.70V @ 1.000G (90°C)`: 1-PC `42.75–48.67 mW` (`dyn=23.91–29.70`, `lk=18.85–18.97 mW`) → **32-PC CPU `1.445–1.557 W` 7nm (`0.825–0.887 W` 3nm)** | **GPU `1.368–1.554 W` 7nm (`0.783–0.885 W` 3nm)**.

---

## 5. Full PC Banks & 45.35 mm² 32-PC Full-Chip Rollup

### 5.1 Single-PC Banks (`pt` vs `mask_1ofN` vs `neural_NofN`, `100.00%` L1+L2 VCD Cov)

| Bank (Final SHA) | Corner / Temp | `PT (0/N)` | `Mask (1/N)` | `Neural (N/N)` Burst (Win) | PT Bank Cut | Lane / Full-Bank `1/N` Inc Ratio |
|---|---|---:|---:|---:|---:|---|
| **`pc_bank_u0_rev3_icg`** (`3d4e53be`) | `0.50V@0.342G, 90°C` | `30.69 mW` | `48.90 mW` | `181.04 mW` (`96.72 mW`) | **`-83.05%`** | `0.12500` (`0.0001%` err) / `0.1211` |
| **`pc_bank_u0_rev3_icg`** (`3d4e53be`) | `0.50V@0.342G, 55°C` | `17.11 mW` | `35.31 mW` | `167.46 mW` (`83.15 mW`) | **`-89.78%`** | `0.12500` (`0.0002%` err) / `0.1211` |
| **`pc_bank_u0_rev3_icg`** (`3d4e53be`) | `0.70V@1.000G, 90°C` | `109.21 mW` | `228.22 mW` | `1,089.66 mW` (`539.52 mW`) | **`-89.98%`** | `0.12500` (`0.0000%` err) / `0.1214` |
| **`pc_bank_d2_bp_rev3_icg`** (`53290f14`) | `0.50V@0.342G, 90°C` | `75.37 mW` | `144.37 mW` | `1,188.00 mW` (`534.79 mW`) | **`-93.66%`** | `0.06250` (`0.0000%` err) / **`0.06201` (`0.78%` err)** |
| **`pc_bank_d2_bp_rev3_icg`** (`53290f14`) | `0.50V@0.342G, 55°C` | `38.05 mW` | `107.04 mW` | `1,150.68 mW` (`497.47 mW`) | **`-96.69%`** | `0.06250` (`0.0001%` err) / **`0.06201` (`0.78%` err)** |
| **`pc_bank_d2_bp_rev3_icg`** (`53290f14`) | `0.70V@1.000G, 90°C` | `224.62 mW` | `655.69 mW` | `7,170.97 mW` (`3,092.83 mW`) | **`-96.87%`** | `0.06250` (`0.0000%` err) / **`0.06206` (`0.71%` err)** |

### 5.2 45.35 mm² 32-PC Full-Chip `hbm3e_u0_1tbs_rev3_icg` (`b811bf018bf3` / SPEF `994c3843684e`)

- **5-Level Silicon Scope:** `44,940,064` ASAP7 logic cells (`80.31% LVT / 19.69% SLVT`) + custom/SRAM/ROM = `50.14M` silicon-equiv cells; L3 spine = `29,760` stdcells (`11.76% L / 88.24% SL`, `0-LVT-DFF`), `87,278` 3D-.spef nets = `2,057.07 pF` (`709` clk = `15.98 pF`, `753` quorum/ctrl = `21.69 pF`, `1,514` rst = `30.43 pF`, `84,302` data/IO = `1,988.97 pF`).

| Corner / Temp | L3 Spine PT / Act (Clk, Leak) | `PT (0/256)` 7nm (3nm) | `Mask (32/256)` 7nm (3nm) | `Neural (256/256)` Burst 7nm (3nm) | PT Cut |
|---|---:|---:|---:|---:|---:|
| **`0.50V @ 0.342G, 90°C`** | `12.0 / 22.6 mW` (`2.2`, `4.44`) | **`0.994 W`** (`0.582 W`) | `1.587 W` (`0.908 W`) | `5.816 W` (`3.234 W`) | **`-82.9%`** |
| **`0.50V @ 0.342G, 55°C`** | `9.3 / 19.9 mW` (`2.2`, `1.75`) | **`0.557 W`** (`0.320 W`) | `1.150 W` (`0.646 W`) | `5.379 W` (`2.972 W`) | **`-89.7%`** |
| **`0.70V @ 1.000G, 90°C`** | `75.1 / 170.1 mW` (`21.9`, `12.24`) | `3.570 W` (`2.056 W`) | `7.473 W` (`4.202 W`) | `35.039 W` (`19.364 W`) | **`-89.8%`** |
| **`0.70V @ 1.000G, 55°C`** | `67.9 / 162.9 mW` (`21.9`, `4.97`) | `2.439 W` (`1.377 W`) | `6.341 W` (`3.523 W`) | `33.907 W` (`18.685 W`) | **`-92.8%`** |
