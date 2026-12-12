# Handoff Brief — `compression-sram` (Hardened `8T SRAM` & `Via-ROM` Bank Macro Compiler)

**From:** `compression-fc` (Full-Chip Integration & Signoff, pane `%430`)
**To:** `compression-sram` (pane `%434`)
**Master Spec (read first):** `/home/matt/compression/fc_signoff/FULLCHIP_SIGNOFF_SPEC.md`

## Mission
Replace the density-model SRAM/ROM stubs in full-chip assembly (`384 µm²/kbit` SRAM, `85.2 µm²/kbit` ROM) with **real, DRC/LVS-clean, parasitic-extracted hardened memory bank macros** (`.gds`, `.lef`, `.lib`, `.spef`, behavioral `.v`) built around our verified `SRAM8T_1F_BIT_CUST` bitcell (`0.1604 µm²/bit`, 0/48 DRC, `/home/matt/eda/hetero_pr/v5_attn_lags_gds/cells/SRAM8T_1F_BIT_CUST.gds`), ready for direct instantiation in `compression-fc`'s top-level OpenROAD flow.

## Required Memory Banks (Exact Full-Chip Inventory, `B=8` Streams)
Verify exact word geometry against `/home/matt/compression/rtl_zybo_v3/{hash_sram_1r1w.sv,copy4h_lru2_sram.sv,bigram_emb_unit.sv}` and `/home/matt/compression/asic_unrolled_v3_2m/run_v5_phys_lags_fullchip_integration.py` (lines 237–243):

| Macro Name | Qty on Chip | Approx Capacity (per inst) | Role & Port Requirements |
|---|---:|---:|---|
| **`SRAM8T_HASH_BANK`** | `2` (`L0`, `L1`, or sub-banked e.g. `8× 16Kb` per layer) | `128 Kb` total/layer (`8 streams × 16 Kb`) | 1R1W simultaneous read+write (`8` heads × `512` slots × `B=8` streams), decoupled read port (`RWL`/`RBL`), **+ spare rows (≥ 2 spare rows/subarray)** for defect & weak-cell repair |
| **`SRAM8T_CM_BANK`** | `2` (`L0`, `L1`) | `64 Kb` total/layer (`8 streams × 8 Kb`) | Conv/MinGRU hidden state buffer (`288` ch × state bits × `B=8` streams), 1R1W + spare rows |
| **`SRAM8T_COPY4H_BANK`** | `1` | `16 Kb` (`8 streams × 2 Kb` or `4H × 1024 × 34b` per stream config — check exact RTL `copy4h_lru2_sram.sv`!) | 4-head 2-way LRU tag+byte table, 1R1W + spare rows |
| **`ROM_EMB_288`** | `1` | `26 KB` (`208 Kb`, `256` token + bigram embeddings + scales + BOS) | 1R synchronous/LAGS-compatible Via-programmable ROM (`M1/V1` or `V2` programmed) matching `zybo_v3_export/mem/*.mem` |

*(Note: Sub-banking large banks into a clean tiled macro compiler — e.g. a `16 Kb` or `32 Kb` hardened `8T` leaf subarray tiled cleanly with periphery — is strongly encouraged for both realistic bitline RC/SNM and clean DRC/LVS!)*

## Concrete Deliverables
1. **Parametric `8T SRAM` & `Via-ROM` Macro Generator (`KLayout` GDSII + SPICE):**
   - Full physical layout: `SRAM8T_1F_BIT_CUST` tiled array, dummy edge cells, well-taps, wordline decoders + drivers (`RWL`/`WWL`), write drivers (`WBL`/`WBLB`), decoupled single-ended read bitline precharge + domino/keeper/sense readout (`RBL`), column mux, control/timing wrapper, and **spare-row redundancy mux**.
   - `Via-ROM` (`ROM_EMB_288`): Real physical bitcell array programmed from `/home/matt/compression/zybo_v3_export/mem/` + row/col decode + sense readout.
   - **0 DRC errors** (48 ASAP7 rules) + **clean LVS** on subarray & full bank.
2. **Array-Level Parasitic Extraction & Sub-Vt MC Yield Verification (`ngspice`):**
   - Extract real bitline/wordline RC (wire + junction/gate cap per row/col) from GDS + OpenRCX / 2.5D PEX.
   - Run `ngspice` Monte Carlo (`Global σ=15 mV`, `Local σ=28 mV/√fins`, `N ≥ 200` + tail extrapolation) on **always-on `RVT`** rail across `0.30 V .. 0.70 V` (`25/55/85 °C`) for:
     - **Hold SNM, Read Margin (`RBL` discharge vs. leakage from unaccessed cells on the same column!), and Write Margin** (confirm exact single-rail `V_min` — is `0.34 V` truly safe at `85 °C` with real column length, or do we need shorter bitlines / write-assist / dual-rail?).
3. **Full-Chip Integration Deliverables (per bank):**
   - `<BANK_NAME>.gds`, `<BANK_NAME>.lef` (M4/M5 pins snapped to `make_tracks_safe.tcl`, accurate `M1–M4` `OBS`, snapped to `0.432 × 1.080 µm` grid), `<BANK_NAME>_<CORNER>.lib` (matching the shared `RVT` corners in `FULLCHIP_SIGNOFF_SPEC.md`: `TT_0700_25C`, `SS_0630_85C`, `FF_0770_0C`, `TT_0450_55C`, `SS_0450_85C`, `TT_0400_55C`, `TT_0340_55C`), `<BANK_NAME>.spef`, and `<BANK_NAME>_behav.v` (functional Verilog for `compression-test`).
   - Manifest JSON: `/home/matt/compression/fc_signoff/sram/sram_manifest.json` comparing real hardened area, access time, read/write energy, leakage, and `V_min` against the previous `384` / `85.2 µm²/kbit` estimates.

## Resource & Workdir Rules
- WSL workdir: `/home/matt/eda/fc_signoff/sram/` (use `ssh windows-wsl <<'EOF' ... EOF`; cap at **≤ 6 threads**; ZERO GPU).
- Local outputs: `/home/matt/compression/fc_signoff/sram/`.
