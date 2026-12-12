# Handoff Brief: End-to-End Stitched Post-Layout Full-Datapath `ngspice-42` Transient Signoff (`compression-mc` `%433` on `legion-wsl`)

**From:** `%408` (Architecture / Signoff Coordinator) → **`compression-mc` (`%433`)**  
**Goal (from Matt):** Run real transistor-level BSIM4 **`ngspice-42` multi-cycle transient simulations** across the **stitched end-to-end post-layout HBM3E datapath** (combining all 7 hardened blocks + real inter-macro routed `.spef` wire RC from `%437` + realistic `PSM` power-grid IR droop!), proving real transistor-level signal integrity, clock-to-Q, setup/hold margin, and rail current waveforms!

---

## 1. Dedicated Compute Host — `legion-wsl` (100% Free — `%6` Finished!)

* `%6` (`compression:0.0`) just finished all GPU/CPU runs — **`legion-wsl` (`20` CPU cores, `12+ GB` free RAM, `ngspice-42` installed) is now 100% dedicated to `%433`** (`16–18` parallel workers)!
* Put all working decks/logs under `legion-wsl:/home/matt/eda/fc_signoff/mc_e2e_transient/` (preserve all prior `mc` & `mc_v2` files untouched!).

---

## 2. Two Real-SPICE Transient Experiments to Run

### Experiment 1: End-to-End Stitched 7-Stage Post-Layout Datapath Transient (`20` Continuous Clock Cycles)
Extract and stitch the real post-layout BSIM4 critical paths + **real inter-macro routed `.spef` RC wires** across **ALL 7 blocks in series** (using our exact calibrated BSIM4 v4.8.2 + `TCFF_1F_QUAD_CUST` + `FA24_2F_CUST` + `HB4xp67` hold bypasses):
1. `pc_hbm3e_ctrl_cap_bw` (Tri-Mode Design B controller critical path, `1.20 GHz` HBM3E domain)
2. `SRAM8T` bitcell + WL/BL PEX (`sram_manifest.json` unit RC for `24 KB` 6T/8T Copy bank)
3. `wg_w1_bitpar_p4_48x96_u60` (Pass 1 hardened `.spef`)
4. `blk_exactnorm_96_p6_u60` (Pass 1 hardened `.spef`)
5. `wg_head_bitpar_p4_96x52_u60` (Pass 1 hardened `.spef`)
6. `blk_nibble_softmax_p10_u60` (Pass 1 hardened `.spef`)
7. `blk_tans4b_p7_u60` (Pass 1 hardened `.spef`)
* **Inter-macro routed wire RC:** Extract the actual worst-case & median inter-macro signal net RC directly from `%437`'s `0`-DRC routed lane tile (`windows-wsl:/home/matt/eda/fc_signoff/hbm_pareto_fc/u0_k2_1l/u0_k2_1l_lane_tile_u60/u0_k2_1l_lane_tile_u60.spef`, `53.7 pF` across `2,455` nets!) and `d1`/`d2` tiled `BitPar` lane tiles if ready!
* **Corners & Conditions (`20` continuous toggling clock cycles each, measuring every stage's launch/capture eye, setup slack `ps`, hold slack `ps`, peak rail current, and dynamic energy per toggle):**
  1. **`SLVT_TT_0700_55C` @ `2.00 GHz`** (nominal `0.700 V` AND **`0.675 V` with `-25 mV` PSM IR droop** AND **`3.0σ` AVFS slow-row local Vth shift**!).
  2. **`SLVT_TT_0550_55C` @ `0.87 GHz`** (nominal `0.550 V` AND **`-12 mV` PSM IR droop** + `3.0σ` local Vth shift!).
  3. **`SLVT_TT_0500_55C` @ `0.59 GHz`** (nominal `0.500 V` AND **`-8 mV` PSM IR droop** + `3.0σ` local Vth shift!).
  4. **`SLVT_TT_0450_55C` @ `0.35 GHz`** (nominal `0.450 V` + `-5 mV` IR droop + `3.0σ` local Vth shift!).
  5. **`SLVT_FF_0770_0C` @ `40 ps` clock skew** (`+1× HB4xp67` on 0/1-gate bypasses — verifying **zero hold glitches** across all 20 continuous cycles!).

### Experiment 2: Multi-Bit Functional Transistor-Level Datapath Slice (`~1,500–2,500` FETs, `8–10` Clock Cycles)
* Instantiate a full multi-bit functional transistor-level slice (`1` complete output neuron channel of `wg_w1_bitpar_p4_48x96_u60` → `blk_exactnorm` lane → `wg_head` output → `TCFF` capture regs with real `.spef` RC loads, `~1,500–2,500` BSIM4 transistors!) driven by a real non-trivial multi-cycle bit vector over **`8–10` clock cycles** at `0.70 V` (`2.0 GHz`) and `0.50 V` (`0.83 GHz`):
  * Verify **100% bit-exact digital output agreement** between the `ngspice-42` transistor-level waveforms and RTL golden vectors!
  * Measure real transistor-level dynamic switching + short-circuit + leakage energy and compare directly against `%8`'s OpenSTA `.spef` energy!

---

## 3. Deliverables & Reporting

1. **JSON:** `/home/matt/compression/fc_signoff/mc/hbm_phy_7nm_e2e_spice_transient.json` (all corners, per-stage setup/hold margins, IR-droop sensitivity, multi-bit functional SPICE-vs-RTL bit-exact verification, and SPICE-vs-OpenSTA energy cross-check!).
2. **Report:** `/home/matt/compression/fc_signoff/mc/HBM_PHY_7NM_E2E_SPICE_TRANSIENT_REPORT.md` (+ clean transient waveform PNGs saved in `fc_signoff/mc/`!).
3. **DO NOT edit `FULL_FLOW_ASAP7_REPORT.md` or overwrite prior MC reports.**
4. Notify `%408` via `tmux send-keys -t %408` when complete!
