# Handoff Brief: Full-Chip `32`-PC `1.0 TB/s` Post-Route Digital Verification Suite (`compression:9.0 test` `%432`)

**From:** `%408` (Architecture / Signoff Coordinator) → **`compression:9.0 test` (`%432`)**  
**Goal (from Matt):** Own independent, full-chip post-route functional & **`1.0 TB/s` sustained throughput verification** across **ALL FIVE taped-out Real-7 nm HBM3E Pareto designs** (`#1 U0_K2_1L`, `#5a D1_K2_2L`, `#5c D2_1L_HFV3`, `#6a D3_1L_d162`, `#7 D5_1L_d384`), exercising every Tri-Mode Design B feature and proving `0` errors, `0` dropped beats, and `≥ 1.0 TB/s` sustained concurrent throughput!

---

## 1. Upstream Post-Route Netlists & Assets

* **Hardened Tri-Mode Design B Controller (`0` DRC, `1.390 GHz` SLVT):**
  * RTL: `/home/matt/compression/hbm_phy_io_bank/rtl/pc_hbm3e_ctrl_cap_bw.v`
  * Post-route gate-level netlist: `windows-wsl:/home/matt/eda/hetero_pr/hbm_phy_7nm_io_bank/ctrl_both/pc_hbm3e_ctrl_cap_bw/pc_hbm3e_ctrl_cap_bw_routed.v`
  * Existing 1-PC reference testbench: `/home/matt/compression/fc_signoff/hbm_pareto_fc/tb_hbm3e_cap_bw_pt_e2e.v`
* **Full-Chip Hierarchical Layouts (`%437` `compression-fc-layout`):**
  * Remote root (`windows-wsl`): `/home/matt/eda/fc_signoff/hbm_pareto_fc/`
  * Already closed `0`-DRC lane tile: `u0_k2_1l/u0_k2_1l_lane_tile_u60/u0_k2_1l_lane_tile_u60_routed.v`
  * Actively closing (`%437` will ping `%432` as each design finishes):
    1. `u0_k2_1l/` → `pc_bank_u0_cap_bw_routed.v` + `hbm3e_u0_1tbs_cap_bw_routed.v` (`32`-PC `11.0 mm` top!)
    2. `d1_k2_2l_bp/` → Tiled `BitPar_TDM1` `#5a D1` lane + PC bank + `32`-PC top!
    3. `d2_dense_1l_bp/` → Tiled `BitPar_TDM1` `#5c D2` lane + PC bank + `32`-PC top!
    4. `d3_dense_1l_bp/` & `d5_dense_1l_bp/` → Tiled `BitPar_TDM1` `#6a D3` & `#7 D5` lanes + PC banks + `32`-PC tops!
* **Compute:** `iverilog 12.0` / `vvp` is installed on **both** `windows-wsl` (`32` cores) AND `legion-wsl` (`20` cores; note `%433` is running `ngspice` on `legion-wsl`, so run parallel sims politely on `windows-wsl` or local `spark-424d`!).

---

## 2. Required Verification Matrix (Run Independently Across All 5 Designs!)

Build a clean, reusable verification suite in `/home/matt/compression/fc_signoff/hbm_pareto_test/`:

1. **Suite 1 — Adversarial Post-Route Gate-Level Controller Audit (`pc_hbm3e_ctrl_cap_bw_routed.v`):**
   * Verify the actual post-route gate-level netlist (`0` X-propagation after reset, `0` errors) across all Tri-Mode states, corner cases (back-to-back mode switches `4 KB ↔ 512 B ↔ Pass-Through`, global `cfg_passthrough_all` toggle mid-flight, `4`-way `MTC` thrashing + dirty eviction, `64 KB` slab rollover + dead-burst GC trigger, incompressible `bypass = 1`, glitch-free `codec_clk_en` assertion/deassertion).
2. **Suite 2 — Full `32`-PC Concurrent `1.0 TB/s` Post-Route Top-Level Throughput & Bit-Exact Demo (All 5 Designs: `U0`, `D1`, `D2`, `D3`, `D5`):**
   * Instantiate the **actual post-route structural `32`-PC `top_routed.v` + `pc_bank_*_routed.v`** (plus cycle-accurate leaf-macro behavioral wrappers matching each design's verified `BitPar_TDM1` pipeline depth and real-SPEF `Rep 3.0σ` clock frequency: `2.00 GHz` @ `0.70 V`!).
   * Drive **ALL `32` Pseudo-Channels simultaneously** (`256`-bit HBM3E BL8 bursts @ `1.20 GHz` HBM PC cadence = `38.4 GB/s` peak / `≥ 1.0 TB/s` sustained logical bandwidth!) across 5 concurrent stress tests:
     1. **Sustained `4 KB` Cap+BW (`mode = 2'b10`):** Prove **`≥ 1.0 TB/s`** logical host throughput across `32` PCs concurrently + verify compressed HBM pin bandwidth reduction (`2.2×–3.4×`!) + `0` bit-mismatches!
     2. **Sustained `512 B` Low-Latency Cap+BW (`mode = 2'b01`):** Prove **`≥ 1.0 TB/s`** logical throughput + measure exact cycle-accurate `512 B` read/write latency (`ns`)!
     3. **Sustained Consumer Pass-Through (`mode = 2'b00` & `cfg_passthrough_all = 1`):** Prove **`≥ 1.0 TB/s`** raw HBM throughput across all `32` PCs with **`codec_clk_en == 0` on 100% of cycles**, **`0` `MTC`/`BTT` ops**, exact **`+0.83 ns` (1-cycle)** latency, and `0` bit-mismatches across mixed `32 B / 64 B / 512 B / 4 KB` bursts!
     4. **Mixed-Mode Concurrent Multi-PC Stress + Backpressure:** Different PCs & regions running `4 KB`, `512 B`, `Pass-Through`, and incompressible `bypass = 1` simultaneously under random HBM MC backpressure + AVFS Canary Replica alert spine!
     5. **`FT_BootClamp` Permanent Row-Clamp Lossless Round-Trip Check:** Inject `1.2%` (`3.0σ @ Y_ft = 99.95%`) permanent clamped-row fault masks into the codec behavioral model and prove **100% bit-exact lossless encode → HBM store → HBM read → decode round-trip** across all `32` PCs (`0` silent data corruption — encoder & decoder see identical clamped weights!).

---

## 3. Deliverables & Reporting

1. **Master Verification JSON:** `/home/matt/compression/results/hbm_pareto_32pc_verification.json` (updated incrementally per design: exact sustained `TB/s` in `4 KB` / `512 B` / `Pass-Through` / mixed modes, per-mode latency `ns`, total bytes bit-exact checked, `codec_clk_en` violations = `0`, X-prop = `0`, errors = `0`!).
2. **Verification Report:** `/home/matt/compression/fc_signoff/HBM_PARETO_32PC_VERIFICATION_REPORT.md` (clean pass/fail matrix + any real bugs caught for `%437`!).
3. Start immediately on **Suite 1 (`pc_hbm3e_ctrl_cap_bw_routed.v`) + the reusable `32`-PC `1.0 TB/s` testbench on `#1 U0`**, and verify each design (`U0` → `D1` → `D2` → `D3` → `D5`) as `%437` drops each `top_routed.v`!
4. **DO NOT edit `FULL_FLOW_ASAP7_REPORT.md` or regenerate PDFs.** Notify `%408` via `tmux send-keys -t %408` after `#1 U0` `32`-PC verification passes and upon full 5-design completion!
