# Handoff to `compression:0.0` (`%6`) — Signoff-Calibrated v2 MoE Compressor Training Directive

**From:** Full-Chip ASIC Architecture & Signoff Pareto Pane (`%408`, backed by `compression-fc` `%430`, `compression-macros` `%8`, `compression-sram` `%434`, `compression-mc` `%433`)  
**Reference JSONs:**
- `/home/matt/compression/asic_unrolled_v3_2m/asap7_v5_signoff_calibrated_pareto.json` (real `7 nm` `4.8σ` OCV full-chip OpenROAD signoff + `sram_manifest.json` v1.1 reconciliation)
- `/home/matt/compression/results/v5_lags_opt_final_hardened.json` (`w1_v5_lags_trim_32x288`, `w2_v5_lags_chunk32_skip`, `blk_relu2_lags`)
- `/home/matt/compression/results/v5_pg_hdr_gds_results.json` (`PG_HDR_16F_CUST`: `130.1×` LVT sleep leakage cut)
- `/home/matt/compression/asic_unrolled_v3_2m/asap7_v5_eweight_mux_results.json` (`E = 1` vs `E = 4–16` shared-compressor energy)

---

## 1. Confirmed: Block-Routed `E = 1` Power-Gated MoE Is `3.5×–13×` Lower Energy Than Dense

Re-evaluating Dense vs. MoE apples-to-apples using our **real OpenROAD 3D `.spef` + `4.8σ` signoff-calibrated `7 nm` ASAP7 (`0.40 V` single-rail + `+50 mV` `VDD_WL` boost, `Mix_SLVT15_LVT85`, `55 °C`, `PG_HDR_16F_CUST` `130×` LVT sleep cut)** unit costs:

| Architecture (`0.40 V, 55 °C, 4.8σ LAGS + PG_HDR`) | Avg-3 `bpb` (`routed / argmin`) | Active / Total Params | **`7 nm` Read (`nJ/B`)** | **`7 nm` Leak (`nJ/B`)** | **`3 nm` Est (`pJ/bit`)** | `7 nm` Die (`mm²`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Dense `HashFormerV3 2.03M` (real `38%z`) | `3.025 / 3.025` | `2.03M / 2.03M` | `2.026` | `0.272` | `101.6` | `3.28` |
| Dense `HashFormerV3 2.03M` (`sp65`) | `~3.040 / 3.040` | `2.03M / 2.03M` | `1.868` | `0.251` | `93.7` | `2.92` |
| Dense `HashFormerV3 6.7M` (real) | `2.791 / 2.791` | `6.70M / 6.70M` | `4.653` | `0.686` | `233.5` | `7.08` |
| **`H4_HFV3_Mini1L_MoE8`** (real, `E=1` PG) | `3.087 / 2.964` | `273k / 2.18M` | **`0.582`** (`3.5×` < 2M) | `0.059` | **`29.2`** | `2.03` |
| **`H4v2_HFV3_Mini1L_MoE16 d160`** (`sp65`, `E=1` PG) | *target `~2.85 / 2.75`* | `445k / 7.12M` | **`0.704`** (`6.6×` < 6.7M) | `0.083` | **`35.3`** | `3.49` |
| `H4v2` Shared-Mux `E=8` (`sp65`, no PG) | *target `~2.85 / 2.75`* | `445k / 7.12M` | `0.997` (`+42%` vs PG) | `0.228` | `50.1` | `2.31` |
| **`H2_WG_MoE16_Wide2L`** (real, `E=1` PG) | `3.272 / ~3.14` | `559k / 8.95M` | **`0.586`** | `0.066` | **`29.4`** | `5.33` |
| **`U2_WG_MoE32_64×128_2Hop`** (real, `E=1` PG) | `3.396 / 3.231` | `32.8k / 1.05M` | **`0.152`** (`13.3×` < 2M) | `0.009` | **`7.6`** | `0.86` |
| **`U2v2_WG_MoE32_96×192_2Hop`** (`sp65`, `E=1` PG) | *target `~3.18 / 3.05`* | `67.6k / 2.16M` | **`0.188`** | `0.015` | **`9.4`** | `1.07` |

**Why MoE wins so overwhelmingly (`3.5×–13×`):**
1. Active MACs drop `7.4×–62×` while **`PG_HDR_16F_CUST` (`130×` LVT cut)** keeps `E - 1` sleeping experts' leakage negligible (`< 2–6%` of active leakage even at `E = 16–32`!).
2. Shrinking `d_model` (`288 → 132–160`) and depth (`2L → 1L` or `0L`) simultaneously shrinks **non-matmul** (`row_rescale`, `rmsnorm`, `conv_mingru`) by `3.5×–15×`.
3. `E = 1` power-gated experts beat `E = 8` shared-compressor mux tiles by **`-30%` energy** (`0.704` vs `0.997 nJ/B`) because `E = 8` muxing multiplies matmul dynamic energy `2.76×`.

---

## 2. CRITICAL New Signoff Energy Numbers (Update `hw_report()`!)

Our real `7 nm` OpenROAD 3D `.spef` signoff (`0.40 V, 55 °C, Mix_SLVT15_LVT85`, `dyn_scale = 0.3343×` vs `0.70 V`, `tput = 16.72 MB/s` @ `4.8σ` LAGS) measured the **exact per-unit silicon energy costs**:

| Silicon Block (`7 nm ASAP7 @ 0.40 V LAGS`) | Measured Unit Cost (`7 nm @ 0.40 V`) | `3 nm` Projected (`0.40×`) | Key Takeaway for Training |
| :--- | :---: | :---: | :--- |
| **Matvec `w1_trim` (real `38%z` / `sp65` `65%z`)** | **`0.245 / 0.173 fJ/MAC`** | `0.098 / 0.069 fJ/MAC` | **Matmul is CHEAP** (`sp65` saves `-30%` energy & area!) |
| **Matvec `w2_chunk32_skip` (`64%` zero chunks, `sp65`)** | **`~0.05 fJ/MAC`** | `~0.02 fJ/MAC` | Push 32-col zero chunks `64% → 80–90%` via group-L1! |
| **`row_rescale_lags` (`BOOTH4_MUL12` per output row)** | **`75.3 fJ / output row`** | `30.1 fJ / row` | **= `435` `sp65` MACs per row!** Huge win if replaced with **power-of-2 shift rescale**! |
| **`rmsnorm_lags` (`SQ12 + BOOTH4_MUL12` per lane)** | **`88.9 fJ / norm lane`** | `35.6 fJ / lane` | **= `514` `sp65` MACs per lane!** Huge win if replaced with **shift-only / L1-absmean / no-SubLN**! |
| **`conv_mingru_lags` (`8`-tap conv + `MinGRU`)** | **`339.5 fJ / channel`** | `135.8 fJ / ch` | **= `1,960` `sp65` MACs per ch!** Keep `1L` narrow `d_model` (or `0L` WireGather)! |
| **`relu2_lags` (emits `chunk_nz`)** | `5.9 fJ / FFN ch` | `2.4 fJ / ch` | Negligible! |
| **Frontend/Backend (`256`-sym + `Copy4H` + `SRAM8T_8H`)** | `0.139 nJ/B` (`~0.070` Nib) | `0.056 nJ/B` (`~0.028` Nib) | `SRAM8T` `0.40 V` leak is only `16.46 µW` (`~0.001 nJ/B` @ `U=100%`) |
| **Top-level `M4–M7` inter-macro wires** | `~8%` of logic `E_dyn` | `~8%` | Scales cleanly with footprint |
| **Sleeping Expert Leakage (`PG_HDR_16F_CUST`)** | `1 / 130.1×` active logic leak | `1 / 130×` | Unlocks `E = 16–64` power-gated experts; use `2×` headers on `w2` (`+3.5%` area) |

> **Important Audit Note:** Old `hbm_moe_models.py` assumed `fixed_3nm_pj_byte = 1.15–2.15 pJ/B` (`0.002 nJ/B`), which **under-counted real `row_rescale + rmsnorm + conv_mingru + copy_gate` by `~7–8×`**! Replacing `BOOTH4_MUL12` rescaling & `SQ12` RMSNorm with **shift-only power-of-2 scales** is now the single highest-leverage co-design optimization (`~-40% to -50%` full-chip energy!).

---

## 3. Concrete v2 MoE Training Directive for `compression:0.0` (`%6`)

1. **Update `hw_report()`** to report BOTH the **exact signoff-calibrated `7 nm` (`0.40 V` LAGS + `PG_HDR_16F_CUST`) `nJ/B`** AND **`3 nm` (`0.40×`) `pJ/bit`** using the per-unit table above (including `sp65` weight sparsity, real `32`-col chunk zero-skip fraction, and `130×` PG sleep leakage).
2. **Add 3 Hardware-Co-Designed Training Upgrades to the v2 MoE Suite**:
   - **`sp65` (`65%` structured ternary weight sparsity)**: e.g., adaptive threshold / L1-to-target-`65%` zero schedule on `StackedBitLinearMoE` weights (`-30%` matmul energy & area).
   - **Chunk32 Group-L1 `ReLU²` Regularizer**: light `λ * mean(||u_chunk32||_2)` penalty on `32`-channel groups after `ReLU²` to push `w2` / layer-2/3 32-col zero chunks from `~64%` → **`80–90%`** (report exact `chunk32_zero_pct` in eval!).
   - **Shift-Only Power-of-2 Rescale & Norm Ablation (HUGE energy lever!)**: test quantizing per-row/norm scales to exact powers of 2 (`2^k`, eliminating `BOOTH4_MUL12` in `row_rescale` & `SQ12` in `rmsnorm` — cutting non-matmul energy `~5×`!) vs. standard `RMSNorm` + `SubLN`.
3. **Train & Evaluate (29-file Bit-Exact 4 KB AC + 512 B / 128 B, BOTH single-pass router AND Top-2 / Full Write-`argmin` + bypass!)**:
   - **Tier 1 (`WireGatherMoE`, ultra-low energy, 100% byte-parallel)**:
     - `U2v2_WG_MoE32_96x192_2Hop_sp65_C32` (`E=32`, `sp65`, Chunk32-L1, nibble head) + **Shift-Only Norm/Rescale** variant!
     - `U5v2_WG_MoE64_64x160_2Hop_sp65_C32` (`E=64` power-gated experts, tests expert count vs width!)
   - **Tier 2 (`HashFormerV3MiniMoE`, sub-`2.80 bpb` target)**:
     - `H4v2_HFV3_Mini1L_MoE16_d160_ff768_sp65_C32` (`E=16`, `d=160, d_ff=768`, `sp65`, Chunk32-L1, Stride LUT) + **Shift-Only Rescale/Norm** variant!
     - `H2v2_WG_MoE32_Wide2L_sp65_C32` (100% byte-parallel `16`-tap `960×640`, `E=32`, zero MinGRU/Hash SRAM!)
   - **Routing/Write-Energy Check**: report `bpb` for (a) 1-pass 64B histogram router (`1×` write), (b) **Top-2 / Top-4 router-filtered write-`argmin`** (`2×–4×` write, `1×` read), and (c) full write-`argmin` (`E×` write, `1×` read, plus `25%` dead-expert self-healing).
4. **GPU Note**: Check `nvidia-smi` before launching — `GB10` (`exp_45m_f3_131k_v2.py`) and `windows-wsl` `3080 Ti` (`exp_45m_f3_bubble_arch.py`) were busy at `12:02`; use Colab GPU or wait/coordinate cleanly with `0.1`!
