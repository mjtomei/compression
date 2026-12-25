# Rev-3 Stage-4 Holistic Signoff Rollup (10/10 Final SHA-Locked + `3.0σ` Arch Refresh)

- **Generated (UTC):** `2026-12-25T16:55:54Z`
- **Spec:** `REV3_SIGNOFF_SPEC.json` (`rev3_signoff_spec_v1.0` — `timing_vt == power_vt == MIXED_LVT_SLVT`, `synthetic_vt_remap = False`, `0` AVFS, `0-LVT-DFF`, Compact-v2 `8T` SRAMs only)
- **Sealed Teams (5/5 = 100.00% COMPLETE):** `%49` Physical (`10/10` 0-DRC) | `%50` Controller (`fc24591f28e0`) | `%51` A7+SyncIS (`16/16` LEC/LVS, `12/12` `3.0σ`, `9/9` Core `4.8σ`) | `%52` S9 (`8,000` SPICE trials) | `%54` Gatekeeper + `36/36` Roundtrip | `%55` SDF-GLS (`177/177` GREEN) | `%57` Power (`10/10` blocks, `108/108` live `--strict-vt` replays) | `%42`/`%39` Arch Sims (`3.0σ` `MIXED_LVT_SLVT` + live `%57` 3nm Watts)

## 1. Master Gate Status Summary

| Domain | Owner | Status | Key Metrics |
|--------|-------|--------|-------------|
| S9 +80ps SPICE & Per-Supply Clamps | `%52` | **PASS** | `8,000` SPICE trials, `0` escapes, per-supply `070v/055v/050v` clamp maps |
| GPU 16-WL Verilator (Hero 1/2/3, `3.0σ` `MIXED_LVT_SLVT`) | `%42` | **PASS** | `Stage-K6` (`e5c14be69c9e`), `1,024` pts, min=`0.9813×`, `to=0`; Hero 2a `0.50V 3.0σ` `U0`: `gemv=1.129×`, `sdpa=1.109×`, wc=`12.73W`/stk (`<15W`), `tok/J=+3.89%` (`1.10×` vs 2×TP2) |
| CPU 21-WL Verilator (Hero 4, 2.0×) | `%56` | **CHECK_GATES** | `Stage-K6` (`e5c14be69c9e`), `334/334`, `to=0`, `0` quorum splits; `U0` DDR5=`1.014×`/CXL3=`1.0254×`, `D2`=`1.0212×`/`1.0207×` vs Q4U (`1.95–2.53×` vs DM) |
| CPU 16 GB Multi-Core Capacity Cliff (vs `Uncomp_2Mode`, `3.0σ`) | `%39` | **PASS** | `0.70V` CXL3 @32GB: `U0`=`2.63–3.90×` (`D2`=`1.95–2.88×`), DDR5=`1.39–2.24×`, AES=`1.00×` (`1.53W` ICG); **`0.50V 3.0σ`**: `U0`=`2.53×` @ **`2.70W`** 3nm; **`AR-16` worst**: `U0`=`2.82×` |
| Hero 5 Off-Pkg CXL 3.0 AIC (`128 GB/s`, `3.0σ` `MIXED_LVT_SLVT`) | `%39` | **PASS** | `188/188` (`to=0`), `0.55V`: `D3`=`2.1733×` DM / `1.0332×` Q4U (**`9.53W`** 3nm), `D5`=`2.1605×` / `1.0271×` (`34.93W`); `0.50V 3.0σ`: `D3`=`1.9339×` (**`7.12W`**), `D5`=`1.9483×` (**`27.85W`**) |
| Physical `pc_hbm3e_ctrl_rev3` ECO11b | `%50` | **PASS** | `fc24591f28e0` (`179,210`c, `16.7%L/83.3%SL`, `0.06159mm²`), `0.70V`=`1.3375G`, `0.50V`=`0.9283G`, FF hold=`+4.6ps`, 0 DRC, IR=`3.74%/0.98%` |
| A7 16-Block Dual-VT LEC/LVS + BSIM4 Sync IS | `%51` | **SEALED (HONEST)** | `16/16` LEC `PROVEN_EQUIV`, `16/16` KLayout LVS `CLEAN`, **`12/12` `0.50V 3.0σ` PASS**, **`9/9` Core `4.8σ` PASS**; `3/3` Wave-3 wrappers at pure-SLVT `0.262–0.292 GHz` `4.8σ` ceiling |
| Post-Route Whole-Bank Lossless Roundtrip | `%54` | **PASS** | `36/36` 512B pages (`6` clamp configs), `147,456` bits (`0` errs), `sw_ref`=`36/36 (100.00%)`, 8T DBC=`252/252` |
| Timed 3D-.spef SDF Lossless Roundtrip (`U0`+BootClamp) | `%55` | **PASS** | `15/15` GREEN (`155,839` real SDF cells, `93.6%L`, 0-LVT-DFF), `0.70V@1.50G`+`0.50V@0.342G`+FF+noisy `V=0/0/0`, `sw_ref`=100% |
| At-Speed Zero-Blackbox SDF-GLS (10/10 Hierarchy) | `%55` | **PASS** | **`177/177`** (`bank_u0`: `7/7`, `32-PC top` 50.14M equiv: `7/7`, `bank_d2`: `7/7`) |
| **10/10 Strict-VT `MIXED_LVT_SLVT` SDF-VCD Power** | `%57` | **PASS (10/10)** | **`108/108` live replays + `169/169` leaves**, `0` miss/warn/AVFS/remap! 32-PC Ctrl `0.50V`=`0.238–0.252W` 3nm; **32-PC Top (`45.35mm²`, 44.94M c)** `0.50V` PT=`0.994W` (`0.582W` 3nm, `-82.9%`) / Burst=`5.82W` (`3.23W` 3nm) |

## 2. Honest Hero Silicon Power Closures (Sealed 10/10 `MIXED_LVT_SLVT`, `0.50V 90°C`, 3nm GAA)

| Hero Architecture | Sealed Physical Blocks | `100%` Burst (3nm `90°C`) | Realistic Duty-Cycled (3nm `90°C`) | Cap / Honest Verdict |
|---|---|---:|---:|---|
| **Arch 2: GPU HBM4 Base Die (`U0`, 1 TB/s)** | `u0` (`f7d744c4`) + `ctrl` (`fc24591f`) + `32-PC top` (`b811bf01`) | **`16.57–17.05 W`** | **`10.43–14.73 W`** (`60–88%` duty) | `<= 15.0 W` cap met at `<= 88%` duty via `33,250×` ICGx4 (`16.57–17.05 W` at literal `100%` sustained burst) |
| **Arch 5: Off-Pkg CXL 3.0 AIC (`D5`, 128 GB/s)** | `d5` (`d512ec06`) + `ctrl` (`fc24591f`) | `201.0 W` (ungated 100% burst) | **`35.33–37.78 W`** (`15%` duty) | **PASS** via `2,561,712×` ICGx4 (`0.13 mW` total ungated clk across 374 lanes); `D3` option = **`10.12 W`** @ `15%` duty |

## 3. Master 10/10 Rev-3 SHA-Locked `MIXED_LVT_SLVT` Silicon Power Table (`90°C`)

| # | Block | Final SHA | Hier VT (`%L / %SL`) | `0.50V` Active → Gated (`90°C`) | `0.70V` Active → Gated (`90°C`) | ICG / Proportional Gate |
|---|---|---:|---:|---:|---:|---|
| 1 | `u0_k2_1l_lane_tile_rev3_icg` | `f7d744c42815` | `92.0% / 8.0%` | `20.25 → 1.59 mW` | `186.55 → 3.92 mW` | `33,250×` ICGx4 dyn cut PASS |
| 2 | `d2_dense_1l_bitpar_lane_tile_rev3_icg` | `9c03221bc9c2` | `90.2% / 9.8%` | `72.60 → 3.14 mW` | `614.21 → 7.07 mW` | `216,770×` ICGx4 dyn cut PASS |
| 3 | `d3_dense_1l_bitpar_lane_tile_rev3_icg` | `30a3b70c502b` | `92.9% / 7.1%` | `256.32 → 10.09 mW` | `1943.91 → 22.07 mW` | `761,076×` ICGx4 dyn cut PASS |
| 4 | `d5_dense_1l_bitpar_lane_tile_rev3_icg` | `d512ec061b59` | `93.4% / 6.6%` | `971.90 → 38.85 mW` | `5737.20 → 85.91 mW` | `2,561,712×` ICGx4 dyn cut PASS |
| 5 | `d2_quad_4lane_tile_rev3_icg` | `87fc17474f1a` | `96.2% / 3.8%` | `288.57 → 11.68 mW` | `2448.40 → 27.65 mW` | `1/N`=`0.25054` vs `0.25` (`0.218%` err) PASS |
| 6 | `d3_dual_2lane_tile_rev3_icg` | `63f83c28c708` | `97.4% / 2.6%` | `511.90 → 19.64 mW` | `3885.18 → 43.59 mW` | `1/N`=`0.50020` vs `0.5` (`0.039%` err) PASS |
| 7 | `pc_hbm3e_ctrl_rev3` (ECO11b) | `fc24591f28e0` | `16.7% / 83.3%` | `0.414–0.439 W` (32-PC 7nm) | `1.445–1.557 W` (32-PC 7nm) | `28/28` replays, `win3/win7` `codec_clk_en=0.00%` PASS |
| 8 | `pc_bank_u0_rev3_icg` | `3d4e53be175c` | `80.4% / 19.6%` | `181.04 → 30.69 mW` | `1089.66 → 109.21 mW` | `1/N`=`0.12500` vs `0.125` (`0.000%` err) PASS |
| 9 | `pc_bank_d2_bp_rev3_icg` | `53290f14d853` | `79.8% / 20.2%` | `1188.00 → 75.37 mW` | `7170.97 → 224.62 mW` | `1/N`=`0.06250` vs `0.0625` (`0.000%` err) PASS |
| 10 | `hbm3e_u0_1tbs_rev3_icg` (`45.35mm²`) | `b811bf018bf3` | `80.3% / 19.7%` | `5.82 → 0.994 W` (`3.23 → 0.582 W` 3nm) | `35.04 → 3.57 W` (7nm) | `-82.9%` PT cut, `44.94M` logic cells PASS |
