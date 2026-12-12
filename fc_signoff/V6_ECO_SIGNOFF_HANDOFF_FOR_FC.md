# Handoff to `compression-fc` (Window 8 / `%430`) — `v6-ECO` Macro Freeze & Full-Chip Signoff Integration

**From:** Full-Chip Architecture & Signoff Pareto Pane (`%408`, integrating frozen `v6-ECO` macros from `compression-macros` `%8` + `sram_manifest.json` v1.1 from `compression-sram` `%434`)  
**Status of Current Window-8 Run:** We checked `fc_gen_top_contract.py` / `fc_tile_factory.py` and saw window 8 is finishing its `v5_phys` full-chip TritonRoute (`task-436`). **Do NOT abort `task-436`** — let it finish cleanly as the `v5` tapeout baseline, then integrate this `v6-ECO` freeze for the final `v6-ECO` full-chip tapeout!

---

## 1. Frozen `v6-ECO` Deliverables (All 7 Signoff ECOs Closed, `DRC = 0`, `0` `iverilog` Errs)

**Remote root (`windows-wsl`):** `/home/matt/eda/hetero_pr/v6_lags_eco_freeze/`  
**Local summary JSONs:**
- `/home/matt/compression/results/v6_eco_signoff_summary.json`
- `/home/matt/compression/results/v6_eco_matrix_hardened.json`
- `/home/matt/compression/results/v6_eco_nonmatmul_hardened.json`
- `/home/matt/compression/results/v6_eco_step1_mc_results.json`
- `/home/matt/compression/asic_unrolled_v3_2m/asap7_v6_eco_signoff_pareto.json` *(new full-chip OpenROAD + `4.8σ` 6-VT signoff Pareto!)*

### A. 9 Hardened `v6-ECO` Macros (`0` banned `≥4`-stack cells, `max_sig_fo ≤ 28`, `iso_en` + `island_rst_n` + `b1_wave_mode`, quad `LAT/TCFF`)
1. **Matrix Tiles (`/home/matt/eda/hetero_pr/v6_lags_eco_freeze/matrix/blocks/<name>/`):**
   - `w1_v6_eco_32x288`: `67.89×67.89 µm = 4,608.5 µm²` (`0.500 µm²/MAC`), `mon=26×2`, `fo_sig=23`, `770× AND2x4` outputs, `Lk=1.040 µW`
   - `w2_v6_eco_chunk32_skip`: `65.68×65.68 µm = 4,313.3 µm²` (`0.488 µm²/MAC`), `mon=24×2`, `fo_sig=24`, `770× AND2x4` outputs, `Lk=0.976 µW`
   - `outp_v6_eco_72x128`: `76.81×76.81 µm = 5,899.8 µm²` (`0.640 µm²/MAC`), `mon=22×2`, `fo_sig=24`, `1580× AND2x4 + 6× BUFx3`, `Lk=1.760 µW`
   - `head_v6_eco_32x288`: `70.42×70.42 µm = 4,958.8 µm²` (`0.538 µm²/MAC`), `mon=26×2`, `fo_sig=24`, `770× AND2x4` outputs, `Lk=1.140 µW`
2. **Non-Matmul Islands (`/home/matt/eda/hetero_pr/v6_lags_eco_freeze/nonmatmul/blocks/<name>/`):**
   - `blk_row_rescale_lags_v6_eco` (`n=167`): `47.66×47.66 µm = 2,272.0 µm²`, `fo=24` (was `192`), `2.02×` faster, **`-20.1%` energy vs `v5`**, `Lk=0.532 µW`
   - `blk_rmsnorm_lags_v6_eco` (`n=132`): `51.07×51.07 µm = 2,607.7 µm²`, `fo=28` (was `194`), **`-11.8%` energy vs `v5`**, `Lk=0.655 µW`
   - `blk_conv_mingru_lags_v6_eco` (`n=36`): `63.78×63.78 µm = 4,068.5 µm²` (`-9.8%` smaller!), `fo=24` (was `136`), `1.56×` faster, **`-23.5%` energy vs `v5`**, uses fixed `96× SRAM8T_1F_BIT_CUST_ontrack`, `Lk=1.340 µW`
   - `blk_relu2_lags_v6_eco` (`n=70`): `26.25×26.25 µm = 688.9 µm²`, `fo=23`, `1.19×` faster, **`-34.4%` energy vs `v5`**, `Lk=0.199 µW`
   - `blk_copy_gate_tdm4_lags_v6_eco` (`n=9`): `61.84×61.84 µm = 3,824.6 µm²`, `fo=24` (was `825`!), `5.07×` faster, **`-92.4%` energy vs `v5`**, `Lk=0.765 µW`
3. **Custom Cells & Libs (`/home/matt/eda/hetero_pr/v6_lags_eco_freeze/phys_libs/`):**
   - `SRAM8T_1F_BIT_CUST_ontrack.gds` & `v5_custom_cells_ASAP7_ontrack.lef` — fixes BOTH legacy BL-Q short AND TritonRoute `DRT-0073` off-grid M3 strap!
   - `v6_pg_hdr_eco_ASAP7.lef` / `_behav.v` — new `PG_HDR_16F_LVT_CUST` (`0.54×0.27 µm`, `0/48` DRC, LVS-exact).
   - `asap7_comb_nostack4.lib` — `≥4`-stack sub-Vt cells banned.
4. **Memory (`sram_manifest.json` v1.1):**
   - Use `SRAM8T_HASH_BANK_8H` (`×2`), `SRAM8T_COPY4H_BANK_4H` (`×1`), `SRAM8T_CM_BANK` (`×2`), `ROM_EMB_288` (`×1`) = **`0.5313 mm²`** exact, with M5 `VDD_WL` (`+50 mV` boost rail) unlocking `0.40 V` joint MEP (`t_acc = 27.4–29.05 ns`, zero SRAM bottleneck!).

---

## 2. Top-Level Integration Requirements for `compression-fc`

1. **Swap in the 9 `v6-ECO` macros + `sram_manifest.json` v1.1 banks** (`SRAM8T_HASH_BANK_8H`, `SRAM8T_COPY4H_BANK_4H`) and wire the new ports (`iso_en`, `island_rst_n`, `b1_wave_mode`).
2. **ECO #4 Bundled-Data Hold Safety:** insert **`+2` top-level `BUFx2` stages** on `req_out` of `1F TCFF` matrix tiles (`w1/w2/rec/outp/head`) to cover the `5.25 ns` `0.40 V` `1F TCFF` `t_cq` tail (`100%` hold pass verified!).
3. **ECO #3 Droop-Safe Power Gating (`400` hdrs + `2×` decap on `w2`, scaled proportionally across islands):**
   - **Single-rail option (`PG_HDR_16F_LVT_CUST`):** `2.44% / 2.80%` p99 droop @ `0.40 V / 0.36 V` LVT, `19.6×` LVT / `145.4×` SLVT sleep cut, `0.64 ns` wake, zero extra rails.
   - **High-cut option (`RVT PG_HDR_16F_CUST` w/ `-0.20 V` active overdrive):** `0.78%` p99 droop even on `0.40 V` SLVT, `130.1×` LVT / `736.3×` SLVT sleep cut, `0.46 ns` wake.

---

## 3. New Full-Chip Signoff Reference Numbers (`asap7_v6_eco_signoff_pareto.json`)

| Build (`ASAP7 7.5T`, `ovf = 0`, `sram_manifest` v1.1 `0.5313 mm²`) | Die (`mm²`) | `E_070` (`nJ/B`) | `Leak_070` (`mW`) | `0.40 V` WLB+50 `U=100%` MEP (`Mix_SLVT15_LVT85`, `55 °C`, `4.8σ`) | `B=1` `D=16 / 64 / 150` (`LVT_HDR` \| `RVT_OVD`, `nJ/B`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`v6-ECO` Real `2M` (`38%z`)** | **`3.438 mm²`** (`2.075×1.657`) | **`4.493`** (`-14.0%` vs `v5` `5.225`, below Sync `5.186`!) | `0.593` (`0.491` logic + `0.102` mem) | **`1.822 nJ/B`** (`-6.9%` vs Sync `1.956`, `16.4 MB/s`, `29.8 mW`, `0.87 W/cm²`) | **`2.37 / 2.86 / 3.58`** \| **`2.39 / 2.48 / 2.65`** (`-89.3%` vs Sync!) |
| **`v6-ECO` `sp65` `2M`** | **`2.884 mm²`** (`1.901×1.517`) | **`3.947`** | `0.536` (`0.434` logic + `0.102` mem) | **`1.602 nJ/B`** (`-9.7%` vs Sync, `16.4 MB/s`) | **`2.08 / 2.52 / 3.17`** \| **`2.11 / 2.19 / 2.35`** |
| **`v6-ECO` Real `2M` (push-rule 7nm SRAM)** | **`2.929 mm²`** (`1.915×1.529`) | **`4.491`** | `0.593` | *(same `1.822 nJ/B`)* | *(same)* |
| *Dual-Rail (`0.38 V` logic / `0.45 V` SRAM)* | `3.438 / 2.884` | — | — | **`1.754`** (`real`) / **`1.543`** (`sp65`) `nJ/B` (`11.0 MB/s`) | **`2.27 / 2.43 / 2.71`** (`real` `RVT_OVD`) |
