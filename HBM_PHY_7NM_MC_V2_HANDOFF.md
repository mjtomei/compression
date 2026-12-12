# Handoff Brief: Real-7nm HBM3E Pareto v2.0 SPICE Monte Carlo Signoff (`compression-mc` `%433` on `legion-wsl`)

**From:** `%408` (Architecture / Signoff Coordinator) → **`compression-mc` (`%433`)**  
**Goal (from Matt):** Run real BSIM4 `ngspice` Monte Carlo setup, SS-tail importance sampling, correlated `Y_ft = 99.95%` yield, and `SLVT_FF_0770_0C` hold-race signoff across our newly hardened **v2.0 HBM3E Pareto macros** — specifically closing the two missing architecture families (`ExactNorm_p6` + `p10`/`p7` shallow entropy, AND real `4`-cut `BitSer_TDM4` Track-A CSE + `Chunk32` skip macros for `D1/D2/D3` + Tri-Mode Design B controller!).

---

## 1. Dedicated Compute Host — `legion-wsl` (`16` Idle CPU Cores!)

* We just installed **`ngspice`**, **`iverilog`**, **`yosys`**, and **`klayout`** on **`legion-wsl`** (`Ubuntu 24.04.5 LTS`, `20` CPU cores, `12 GB` free RAM, load `~0.9` — leaving `windows-wsl` completely free for OpenROAD P&R!).
* **Thread Budget on `legion-wsl`:** Use up to **`14–16` parallel `ngspice` workers** (`< 0.5 GB` total RAM; leave `4` CPU cores and the RTX 3080 GPU untouched for `%6`'s PyTorch Stage 2 training!).
* `rsync` the needed `.spef` / `_routed.v` / BSIM4 model cards from `windows-wsl:/home/matt/eda/` into `legion-wsl:/home/matt/eda/fc_signoff/mc_v2/` (preserve ALL prior `v5`, `v6-ECO`, and `hbm_phy_7nm_mc_signoff*` files untouched!).

---

## 2. Exact Macros to Sign Off (Same Rigorous BSIM4 MC Setup as v1!)

Use the exact same calibrated `ngspice` BSIM4 v4.8.2 setup (`σ_global = 15 mV` indep N/P, `σ_loc = 28 mV / sqrt(n_fins)` Pelgrom, `200` direct MC + `60` directional SS-tail IS + `200` hold-race MC @ `SLVT_FF_0770_0C` `0 / 15 / 40 ps` skew) across **`0.70 / 0.62 / 0.55 / 0.50 / 0.45 V SLVT_TT_55C`**:

### Batch A (ALREADY `0`-DRC HARDENED ON `windows-wsl` — START IMMEDIATELY!)
1. **`blk_exactnorm_96_p6_u60`** (`/home/matt/eda/hetero_pr/hbm_phy_7nm_macros_v2/` — new `2.34 GHz` RMSNorm+ShiftRescale macro for `#1 U0_K2_1L`!).
2. **`blk_nibble_softmax_p10_u60`** & **`blk_tans4b_p7_u60`** (upgraded `2.18–2.22 GHz` shallow-pipelined entropy macros — check how deeper `p10`/`p7` cuts shift `σ_loc` vs old `p4`/`p3`!).
3. **`wg_head_bitpar_p4_96x52_u60`** (`2.565 GHz` `u=60%` exact `96×52` `TCFF` head).
4. **`d1_w1_bitser_cse_96x192_p4`** & **`d2_w2_c32_bitser_cse_256x80_p4`** (our FIRST real hardened `4`-cut `BitSer_TDM4` Track-A CSE + `Chunk32` skip macros under `/home/matt/eda/hetero_pr/hbm_phy_7nm_macros_v2/pass2_bal/` or `pass2_fast/` — verify exact `σ_loc`, `Rep 2.5σ / 3.0σ / 4.8σ` vs `Sync 4.8σ` OCV, and `40 ps` hold!).
5. **`pc_hbm3e_ctrl_cap_bw`** (`/home/matt/eda/hetero_pr/hbm_phy_7nm_io_bank/ctrl_both/pc_hbm3e_ctrl_cap_bw/` — upgraded Tri-Mode Design B controller with Consumer Pass-Through; verify **`4.8σ` zero-defect** clears the `1.20 GHz` HBM3E peak @ `0.70 V SLVT` and check `LVT` `4.8σ`!).

### Batch B (Once `%8` Finishes Last 2 `d3` Macros in `pass2_fast`)
6. **`d3_w1_bitser_cse_162x256_p4`** & **`d3_w2_c32_bitser_cse_256x162_p4`** (verify `BitSer_TDM4` CSE OCV scaling at `D3` `162×256` tile scale!).

---

## 3. Deliverables & Reporting

1. **JSON:** `/home/matt/compression/fc_signoff/mc/hbm_phy_7nm_mc_v2_signoff.json`
2. **Report:** `/home/matt/compression/fc_signoff/mc/HBM_PHY_7NM_MC_V2_SIGNOFF_REPORT.md` (with drop-in `Fmax` tables for `#1 U0`, `#5a D1`, `#5c D2`, `#6a D3`, and Design B `pc_hbm3e_ctrl_cap_bw`, `Y_ft = 99.95%` AVFS Replica vs Sync yield table, and `40 ps` hold audit!).
3. **DO NOT edit `FULL_FLOW_ASAP7_REPORT.md` or overwrite prior v1 MC files.**
4. Notify `%408` via `tmux send-keys -t %408` when complete!
