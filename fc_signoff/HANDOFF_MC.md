# Handoff Brief — `compression-mc` (Macro-Level High-Sigma Monte Carlo & Sub-Vt Yield Signoff)

**From:** `compression-fc` (Full-Chip Integration & Signoff, pane `%430`)
**To:** `compression-mc` (pane `%433`)
**Master Spec (read first):** `/home/matt/compression/fc_signoff/FULLCHIP_SIGNOFF_SPEC.md`

## Mission
Replace our single-chain (`488-FET` matrix path, `N=20`) Monte Carlo estimate with **macro-level, high-sigma statistical variation & sub-Vt yield signoff across ALL 6 hardened LAGS macro families + `PG_HDR` + LAGS bundled-data delay-line tracking**, producing concrete OpenSTA OCV derate factors and statistically defensible chip-level yield / `V_min` bounds.

## Existing Hardened Blocks to Extract & Simulate (on `windows-wsl`)
All 6 hardened LAGS blocks have real `TritonRoute` (`DRC=0`) `.def` + `OpenRCX` 3D `.spef`:
1. `w1_v5_lags_trim_32x288` (`/home/matt/eda/hetero_pr/v5_lags_opt_final/blocks/w1_v5_lags_trim_32x288/`)
2. `w2_v5_lags_chunk32_skip` (`/home/matt/eda/hetero_pr/v5_lags_opt_final/blocks/w2_v5_lags_chunk32_skip/`)
3. `blk_relu2_lags` (`/home/matt/eda/hetero_pr/v5_lags_opt_final/blocks/blk_relu2_lags/`)
4. `blk_row_rescale_lags` (`/home/matt/eda/hetero_pr/v5_lags_islands/blocks/blk_row_rescale_lags/`)
5. `blk_rmsnorm_lags` (`/home/matt/eda/hetero_pr/v5_lags_islands/blocks/blk_rmsnorm_lags/`)
6. `blk_conv_mingru_lags` (`/home/matt/eda/hetero_pr/v5_lags_islands/blocks/blk_conv_mingru_lags/`)
*(Also coordinate with `compression-sram` once hardened SRAM/ROM bank `.spef`s land for joint single-rail `V_min` signoff.)*

## Concrete Deliverables
1. **Real `.spef`-Backed Critical-Path & Short-Path Extraction per Macro:**
   - Use OpenSTA on each block's actual `.spef` to pull the **top-5 slowest (setup/datapath) paths** AND **top-5 fastest (hold/race) paths** with exact cell instances, fanout loads, and wire π-RC networks.
   - Stitch the corresponding post-PEX `*_pex.sp` transistor netlists (plus official ASAP7 PDK subckts for standard cells along the path) into `ngspice` — not synthetic idealized chains!
2. **High-Sigma Monte Carlo & Failure-Mode Coverage (`0.30 V .. 0.70 V`, `RVT`/`LVT`/`SLVT`, `25/55/85 °C`):**
   - Increase sample size (`N = 200` direct MC at key voltages `0.34 / 0.40 / 0.45 / 0.70 V` + importance sampling / tail-fit for `4.5–5.5σ` full-chip yield across `226` matrix tiles & `436` non-matmul slices).
   - **Four critical failure modes to verify explicitly:**
     1. **Functional `V_min` & rail integrity** across every macro family (including `blk_conv_mingru_lags`, `blk_rmsnorm_lags`, `blk_row_rescale_lags`, `blk_relu2_lags`, not just `w1`).
     2. **LAGS bundled-data delay-line tracking (`req` delay vs. datapath):** Simulate datapath + matched `CCA_BIT_RTZ` / `LAGS_CELEM` completion/delay path under **correlated global + uncorrelated local mismatch** (`Global σ=15 mV`, `Local σ=28 mV/√fins`) to prove zero premature latching / race failures and compute required delay-line margin!
     3. **Hold-time / race violations** on `TCFF_1F_DUAL_CUST` & `LAT_H`/`LAT_L` transparency windows (especially under `b1_wave_mode` bypass and fast-corner `FF` / local mismatch).
     4. **`PG_HDR_16F_CUST` virtual-VDD (`VVDD`) dynamic droop & wake-time spread** under worst-case macro switching currents + local mismatch.
3. **OpenSTA OCV / Derate Table for `compression-fc`:**
   - Output `/home/matt/compression/fc_signoff/mc/macro_mc_signoff.json` containing per-macro, per-VT, per-voltage:
     - `delay_mean`, `delay_p99`, `delay_3sigma`, `delay_5sigma`, `ocv_late_derate`, `ocv_early_derate`
     - `hold_pass_rate`, `lags_tracking_margin_pct`, `pg_droop_p99_pct`, `functional_vmin_v`, `chip_yield_4p8sigma`
     - Recommended `set_timing_derate -late / -early` values for `compression-fc` full-chip STA.

## Resource & Workdir Rules
- Reference prior scripts: `/home/matt/compression/asic_unrolled_v3_2m/run_v5_deep_subvt_mc_sweep.py`, `/home/matt/compression/subvt_mc_w1_lags_and_pg.py`, `subvt_mc_lags_islands.py`.
- WSL workdir: `/home/matt/eda/fc_signoff/mc/` (use `ssh windows-wsl <<'EOF' ... EOF`; cap `ngspice` pool at **≤ 8 threads**; ZERO GPU).
- Local outputs: `/home/matt/compression/fc_signoff/mc/`.
