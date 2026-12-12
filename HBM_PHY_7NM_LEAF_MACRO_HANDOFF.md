# Handoff to `compression-macros` (`%8`) — Real-7 nm HBM3E PHY `4`-Cut `BitPar_TDM1` Leaf Macro Suite

**From:** Architecture & Signoff Pareto Pane (`%408`, Matt approved)  
**Target:** **Real 7 nm stock ASAP7** (NO 3 nm scaling, NO hypothetical `ULVT` — use stock ASAP7 `SLVT / LVT` `.lib`s in `/home/matt/eda/OpenROAD-flow-scripts/flow/platforms/asap7/lib/NLDM/` + our frozen `v5/v6` custom 1F GDS cells!).  
**System Constraints (1 HBM3E stack = `1,000 GB/s`):**
- **Area:** `≤ 50%` of HBM3E PHY (`≤ 8.0 mm²` per `1 TB/s` → **`≥ 125 GB/s/mm²`** at real 7 nm)
- **Energy:** `≤` HBM3E break-even (**`≤ 2.35 pJ/bit` = `18.8 pJ/Byte`** at `~3.30 bpb`, `4.0 pJ/bit` HBM3E)
- **Clock / Stage Budget:** **`~20–26 FO4` per stage** (`4` internal cuts in `w1`/`head`, `2` cuts in `softmax`/`tANS`) → **`~3.0–3.9 GHz` @ `0.55 V` `SLVT`** (`1 FO4 = 10.3 ps @ 0.55 V SLVT`, `5.8 ps @ 0.70 V SLVT`, `LAT_H_1F` `t_DQ = 3.4 FO4`, verified in `/home/matt/compression/asic_unrolled_v3_2m/asap7_7nm_fo4_critpath_pex.json`).

**Shared Modularity (`K = 1` vs `K = 2`):** Both `K = 1` (`U0` `48×96`, `U1` `64×128`) and `K = 2` (2-byte parallel `U1`, `2×` heads sharing 1 `w1`) use the **exact same 4 leaf macros** below! (`compression:0.0` `%6` is running the `U0_K1` vs `U1_K2` `bpb` shootout in parallel.)

---

## 1. The 4 Leaf Macros to Build, Harden (`DRC = 0`), `.spef`-Extract & Characterize

Isolate all work in **`/home/matt/eda/hetero_pr/hbm_phy_7nm_macros/`** on `windows-wsl` (**`≤ 4` threads** while `%430` finishes `task-436` and `%433` finishes `v6-ECO` Suite C; preserve all `v5`/`v6` directories untouched!). Enforce `0` `iverilog` errors, `DRC = 0`, `0` banned `≥4`-stack cells (`asap7_comb_nostack4.lib`), and `max_sig_fo ≤ 24`.

### Macro 1 — Parameterized `4`-Cut `BitPar_TDM1` Hidden Matvec (`wg_w1_bitpar_p4`)
- **Build 2 sizes from ONE parameterized generator:**
  1. `wg_w1_bitpar_p4_64x128` (`M = 128`, `K_in = 64`, `sp65` `~22.4` nonzeros/row, `4`-bit signed INT4 inputs → **1 byte/cycle bit-parallel!**)
  2. `wg_w1_bitpar_p4_48x96` (`M = 96`, `K_in = 48`, `sp65` `~16.8` nonzeros/row, for `U0`)
- **Architecture (LOCKED `BitPar_TDM1`, NO `TDM-4` accumulator!):**
  - `4` parallel balanced `POP7_3 / FA24 / COMP42` bit-plane trees (eliminates the `7×` glitching of unbalanced bit-parallel AND eliminates `4×` `TCFF` accumulator toggling!).
  - **CRITICAL `FO4` FIX:** Our GDS-PEX `ngspice` benchmark proved `MIRROR1F_POP15_4_GDS` is **`31 FO4`** (too deep for a `22–25 FO4` stage!). **Split the popcount root in half** (`POP7_3` `~15 FO4` → `LAT_H/L_1F_QUAD` cut → `FA/COMP42` `~15 FO4` → cut → `4`-bitplane `COMP42` merge `~16 FO4` → cut → `7`-bit CPA + **`ShiftOnly`** power-of-2 shift + `4b` unsigned **`ReLU²`** `~17 FO4` → registered output!).
  - Use **2-phase transparent `LAT_H_1F_QUAD_CUST` / `LAT_L_1F_QUAD_CUST`** (`3.4 FO4` `t_DQ`, time-borrowing) for all `4` internal cuts (plus compare `TCFF_1F_QUAD_CUST` if helpful for hold simplicity).

### Macro 2 — Parameterized `3–4`-Cut `BitPar_TDM1` Nibble Head (`wg_head_bitpar_p4`)
- **Build 2 sizes:**
  1. `wg_head_bitpar_p4_128x64` (`M = 64` = `32` logits for hi/lo nibble × `2` or `16` hi + `16` lo = `32` outputs? Note: check `WireGatherMoE` nibble head dims: `16` hi-nibble logits + `16` lo-nibble logits = **`32` outputs** or `64` outputs for `2`-hop/conditional! Let's build **`M = 64, K_in = 128`** to match `U1` `16,384` total params = `8,192` `w1` + `8,192` `head`, AND **`M = 32, K_in = 128`** if single `32`-logit nibble head!)
  2. `wg_head_bitpar_p4_96x64` (`M = 64, K_in = 96`, for `U0`)
- **Inputs:** `3`-bit unsigned `ReLU²` activations (`~85%` zeros → realistic activity `α ≈ 0.04–0.06`!), `ShiftOnly` logit scaling (no `BOOTH4_MUL12`!), `3–4` internal cuts matching `w1`'s `~22–26 FO4` stage period.
- **Note:** Instantiated `1×` for `K = 1` or `2×` side-by-side for `K = 2`!

### Macro 3 — `2`-Stage `16`-Way Nibble Softmax → Quantized `CDF` (`blk_nibble_softmax_p2`)
- **Function:** Takes `16` signed `6`-bit nibble logits per cycle → outputs `16` quantized probabilities / `CDF` values summing to `L = 64` (or `128`, min-prob `≥ 1` so lossless!) for `4`-bit `tANS` / range coding.
- **Pipeline (`2` stages of `~16–18 FO4`):**
  - **Stage 1:** Max-subtract (or fixed-scale shift) + `16×` tiny `exp2` piecewise-linear LUT + `16`-input adder tree (`sum_exp`).
  - **Stage 2:** Reciprocal LUT (`L / sum_exp`) + `6b×6b` compact scaling + prefix-sum `CDF[0..15]`.
- **Goal:** Pin down the **real `.spef` area (`µm²`), speed (`GHz @ 0.55/0.70 V SLVT`), and energy (`pJ/nibble`)** — right now `softmax + tANS` is `~50–70%` of our projected `U1` energy budget!

### Macro 4 — `2`-Stage `4`-Bit `tANS` / Range Coder + `16`-Stream Interleaving State (`blk_tans4b_p2`)
- **Function:** `1` nibble/cycle lossless encode & decode (`10`-bit or `12`-bit `tANS` / rANS state) with **`16`-stream interleaved state registers** (`16 × 12b` state regs + `16 × 8 B` context shift-register FIFO option — ZERO SRAM, closes the `12–14`-cycle decompress feedback loop with zero stalls!).
- **Pipeline (`2` stages of `~16–18 FO4`):**
  - **Stage 1:** Symbol `CDF` / `freq` lookup + rANS/tANS state update (`s' = (s/f)*L + (s%f) + cdf` via tiny reciprocal LUT or table-driven `tANS`!).
  - **Stage 2:** Renormalization leading-zero detect + barrel-shift bitstream pack/unpack.
- **Goal:** Prove real `.spef` `µm²`, `GHz @ 0.55/0.70 V SLVT`, and `pJ/nibble` (replacing our `16–54 pJ/B` estimate with hard silicon numbers!).

---

## 2. Required Deliverables

Save unified JSON to **`/home/matt/compression/results/hbm_phy_7nm_macros_hardened.json`** containing for every macro:
- `verify_errs` (`0`), `tritonroute_drc` (`0`), `banned_stack4_cells` (`0`), `max_sig_fo` (`≤ 24`), `util_used`
- `die_w_um`, `die_h_um`, `die_area_um2`, `active_area_um2`, `n_latch_bits`, `clk_buf_area_um2`
- Real OpenRCX `.spef` stage timing (`spef_delay_ps` at `0.70 V RVT`, `0.70 V SLVT`, and `0.55 V SLVT` via OpenSTA / `ngspice`!) + actual worst-stage imbalance
- Real `.spef` dynamic energy (`e_cyc_070v_pj`, `e_cyc_055v_pj`, `e_cyc_045v_pj` at realistic `α`, explicitly including clock-tree buffer power!) and `leakage_070v_uW` (`RVT`, `LVT`, `SLVT`)
- Artifact paths (`def`, `lef`, `spef`, `routed.v`) for full `1 TB/s` HBM-PHY cluster assembly by `%408` / `%430` and `2.0σ` MC by `%433`.

Ping `%408` when done!
